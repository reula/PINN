"""Training driver: Adam warm-up followed by an L-BFGS polish.

Usage:
    .venv/bin/python -m stationary.train --steps 2000 --outdir runs/m1_smoke

Long runs (a 20k-step Adam phase takes ~2 h) should write resumable checkpoints,
so that an interrupted session costs minutes rather than the whole run:

    python -m stationary.train --steps 20000 --ckpt-every 500 --outdir runs/m2
    python -m stationary.train --steps 20000 --ckpt-every 500 --outdir runs/m2 --resume auto

`--resume auto` looks for <outdir>/ckpt.pkl and continues the Adam phase from the
step recorded there. Pass the same `--steps` as the original run: the LR schedule
and the resampling cadence are functions of the step index, so changing them would
alter the trajectory instead of continuing it (a mismatch is reported).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import types
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import diagnostics, exact
from .losses import (FIRST_ORDER_PDE_KEYS, GROUP_KEYS, default_weights, equation_keys,
                     group_terms, outer_pin_terms, pde_radial_terms, reference_consistency,
                     total_loss)
from .model import (AxisymHybridNet, FieldNet, HybridNet, StagedCorrection, StagedNet, SymFieldNet, SymHybridNet,
                    point_fields)
from .problem import Config, sample_shell, sample_sphere


def _stage_base_dir(path: str) -> str:
    """The first stage's run directory: as given, or the copy under runs/_remote (a staged run
    brought over from the cluster keeps the path it was trained with)."""
    if os.path.isdir(path):
        return path
    alt = os.path.join(os.path.dirname(os.path.normpath(path)), "_remote",
                       os.path.basename(os.path.normpath(path)))
    if os.path.isdir(alt):
        return alt
    raise SystemExit(f"--stage-base: neither {path} nor {alt} exists")


def make_model(cfg: Config):
    staged = getattr(cfg, "stage_base", None)
    # Second stages: StagedCorrection for the axisymmetric network (static or stationary) and for
    # the 3-D stationary one; the static 3-D StagedNet of the October trial for the rest.
    stage_corr = cfg.arch == "axisym_hybrid" or (cfg.arch == "hybrid" and getattr(cfg, "kerr", False))
    if staged and not stage_corr:
        from .evaluate import load_run
        _, base_model, base_state = load_run(_stage_base_dir(cfg.stage_base))
        base_params = base_state["net"]
        return StagedNet(base=lambda x: base_model.apply(base_params, x), eps=cfg.stage_eps,
                         width=cfg.width, depth=cfg.depth, fourier=cfg.fourier,
                         rho_in=cfg.rho_in, rho_out=cfg.rho_out)
    cls = {"sym": SymFieldNet, "sym_hybrid": SymHybridNet, "hybrid": HybridNet,
           "axisym_hybrid": AxisymHybridNet, "mlp": FieldNet}.get(cfg.arch, FieldNet)
    kw = dict(width=cfg.width, depth=cfg.depth, fourier=cfg.fourier,
              rho_in=cfg.rho_in, rho_out=cfg.rho_out)
    if cfg.arch in ("sym", "sym_hybrid", "axisym_hybrid"):
        kw["decay"] = cfg.decay_feature
    if getattr(cfg, "kerr", False):
        if cfg.arch not in ("axisym_hybrid", "hybrid"):
            raise SystemExit("--kerr (the stationary system) needs --arch axisym_hybrid or hybrid")
        kw["stationary"] = True
    if getattr(cfg, "z_reflect", False):
        if cfg.arch != "axisym_hybrid":
            raise SystemExit("--z-reflect is implemented for --arch axisym_hybrid only")
        if cfg.lam_bc_S1:
            raise SystemExit("--z-reflect needs S1 = 0: a dipole datum is odd under z -> -z")
        ax = getattr(cfg, "lam_bc_axis", None)
        if ax is not None and (abs(ax[0]) > 0 or abs(ax[1]) > 0):
            raise SystemExit("--z-reflect needs the data axis on z")
        kw["reflect"] = True
    if getattr(cfg, "hard_inner_bc", False):
        # The inner data is imposed by construction (model._blend_inner) instead of by a penalty.
        # `load_run` goes through here too, so a loaded run evaluates the same constrained ansatz
        # it trained -- no separate provenance switch to keep in step.
        from .losses import inner_datum_of
        exact = (exact_asset(cfg)
                 if getattr(cfg, "inner_bc", "spherical") == "reference" else None)
        kw["hard_inner"] = inner_datum_of(cfg, exact)
        print("[inner] HARD inner boundary data: the fields ARE the datum on the inner sphere "
              "(blend weight 1 - rho_in/rho), so the inner BC terms of the loss are zero")
    if staged:
        # The second stage (model.StagedCorrection): `kw` built the correction with this run's
        # width/depth and the first stage's structure; its last layer starts at zero.
        if "hard_inner" in kw:
            raise SystemExit("--stage-base with --hard-inner-bc is not implemented "
                             "(the correction would have to vanish on the inner sphere)")
        from .evaluate import load_run
        base_cfg, base_model, base_state = load_run(_stage_base_dir(cfg.stage_base))
        if base_cfg.arch != cfg.arch or bool(getattr(base_cfg, "kerr", False)) != bool(kw.get("stationary", False)):
            raise SystemExit(f"--stage-base: the first stage must be a {cfg.arch} run of the same "
                             "system (static or stationary) as this one")
        base_params = base_state["net"]
        corr = cls(**kw, out_std=float(getattr(cfg, "stage_out_std", 0.0)), raw_lam=True,
                   first_scale=float(getattr(cfg, "stage_first_scale", 1.0)))
        return StagedCorrection(base=lambda x: base_model.apply(base_params, x), corr=corr,
                                eps=cfg.stage_eps, stationary=bool(kw.get("stationary", False)))
    return cls(**kw)


def exact_asset(cfg: Config, n_quad: int | None = None):
    """The exact solution this run uses for its data, or None.

    Three distinct roles, one object each: the outer boundary data of `dirichlet_exact`,
    the manufactured source of a Robin run (`robin_source`), and the reference kept for
    diagnostics (`ref_solution`).  This is the single place that builds it, so that
    training, the report and the comparison tool all see the same reference.

    `n_quad` overrides the Weyl quadrature node count and is for DIAGNOSTICS ONLY: `h_cart`
    runs the quadrature inside the metric, so a twice-differentiated metric costs n_quad times
    a cheap one, and the geometry block of `report.py` -- a few dozen scalars -- took minutes
    at the default 400.  The Gauss-Legendre rule converges exponentially on this integrand, so
    64 nodes is accurate to ~1e-12 away from the rods.  None (the default) means
    `cfg.weyl_n_quad`, so training and every boundary condition are untouched.
    """
    if getattr(cfg, "kerr", False):
        if getattr(cfg, "mn_beta", None) is not None:
            from .manko_novikov import mn_fields
            base = mn_fields(cfg.kerr_M, cfg.kerr_a, cfg.mn_beta, cfg.mn_n_quad)
        else:
            from .kerr import kerr_fields
            base = kerr_fields(cfg.kerr_M, cfg.kerr_a)
        if getattr(cfg, "weyl_rotate_deg", 0.0):
            # the spin axis tilted in the z-x plane (--rotate-deg): no symmetry left for the
            # network, the exact fields rotated with it (geometry.rotated_sfields)
            from .geometry import rotated_sfields
            from .weyl import rotation_matrix
            return rotated_sfields(base, rotation_matrix(cfg.weyl_rotate_deg))
        return base
    if getattr(cfg, "weyl", False):
        from .weyl import Rods, rotated_fields, rotation_matrix
        rot = (rotation_matrix(cfg.weyl_rotate_deg)
               if getattr(cfg, "weyl_rotate_deg", 0.0) else None)
        return rotated_fields(Rods.pair(cfg.weyl_half_length, cfg.weyl_half_length_b,
                                        cfg.weyl_half_gap),
                              cfg.weyl_n_quad if n_quad is None else int(n_quad), rot)
    if cfg.outer_bc == "dirichlet_exact":
        return exact.exact_fields(cfg.R0, exact.k_from_lambda0(cfg.R0, cfg.lam0))
    if cfg.ref_solution or cfg.robin_source:
        if getattr(cfg, "ref_asymptotic", None) is not None:
            fields, _ = exact.reference_fields_asymptotic(
                cfg.R0, cfg.ref_asymptotic, cfg.rho_in, r_areal=cfg.inner_radius)
        else:
            fields, _ = exact.reference_fields(cfg.R0, cfg.lam0, cfg.rho_in,
                                               cfg.inner_h_rr or 1.0,
                                               r_areal=cfg.inner_radius)
        return fields
    return None


def check_formulation(cfg: Config, model, verbose: bool = True) -> None:
    """Refuse a first-order network trained without its compatibility equation.

    A network whose Gamma is an independent output (`derives_gamma = False`: `--arch mlp`, `sym`) is
    tied to its own metric ONLY by the compat residual, Gamma = Christoffel(h).  With
    `eq_weights["compat"] == 0` -- the shared recipe's setting, right for the metric-only networks,
    whose Gamma is h's Christoffel symbol by construction -- Ricci is computed from a Gamma unrelated
    to h, the loss can fall while h is wrong, and the run is meaningless.  Measured: `rot_mlp_ssb`
    (2026-10-19) reached loss 2.6e-4 with the compat residual at 3.2e3 and an h error of 9.4.
    The metric-only networks (`hybrid`, `sym_hybrid`, `axisym_hybrid`) need no compat term and are
    the ones to use; the 3-D `mlp` is kept only to reproduce older runs (it also converged far worse
    than `hybrid` on the rotated quadrupole: 2.8e-3 against 1.6e-6, DSGNAR.md rounds 16-20).
    """
    if getattr(model, "derives_gamma", False):
        return
    w = float(cfg.eq_weights.get("compat", 0.0))
    if not w > 0.0:
        raise SystemExit(
            f"--arch {cfg.arch} has an INDEPENDENT Gamma, tied to h only by the compat equation, and "
            f"its weight is {w:g} (--eq-weights compat=...; the recipes set 0, which is right only "
            f"for the metric-only networks).  Use a metric-only network (--arch hybrid / "
            f"axisym_hybrid / sym_hybrid), or give compat a positive weight.")
    if verbose:
        print(f"[arch] WARNING: --arch {cfg.arch} is the first-order formulation (independent Gamma). "
              f"The metric-only networks are superior here -- use --arch hybrid (3-D) or "
              f"axisym_hybrid; {cfg.arch} is kept for reproducing older runs.", flush=True)


def build(cfg: Config, init_from: str | None = None):
    model = make_model(cfg)
    check_formulation(cfg, model)
    key = jax.random.PRNGKey(cfg.seed)
    k1, k2 = jax.random.split(key)
    x0 = sample_shell(k1, min(cfg.n_coll, 64), cfg)
    if init_from is None:
        params = model.init(k2, x0)
    else:
        with open(init_from, "rb") as fh:
            saved = pickle.load(fh)
        params = saved["net"] if "net" in saved else saved
        print(f"[build] initialised network parameters from {init_from}")

    # exact solution (used for the milestone-1 outer BC and for diagnostics)
    exact_fields = exact_asset(cfg)

    state = {"net": params}
    if cfg.outer_bc == "robin" and cfg.lam_inf is None:
        # learnable asymptotic value (initialised away from lambda_0 on purpose)
        state["lam_inf"] = jnp.array(cfg.lam_inf_init)

    # ---------------------------------------------------------- sanity of the data
    # The exact reference is the outer boundary data (dirichlet_exact) or the source of
    # the manufactured Robin condition.  If it does not also satisfy the INNER data, the
    # two boundary conditions come from different solutions, no metric satisfies both,
    # and the run converges to a compromise instead of the exact solution.  Two seconds
    # here, or a wasted run later.
    # With the inner data fixed, the asymptotic value of the exact solution is k =
    # lambda_0 (rho_g+R0)/(rho_g-R0); the outer Robin condition drives lambda towards
    # lam_inf, so the two must agree or the exact solution is not a solution of the
    # problem being solved.
    k = exact.k_from_lambda0(cfg.R0, cfg.lam0, r_areal=cfg.inner_radius)
    if (cfg.outer_bc == "robin" and cfg.lam_inf is not None
            and abs(cfg.lam_inf - k) > 1e-6 * max(1.0, abs(k))):
        print(f"[build] WARNING: the inner data select the exact solution with "
              f"lambda -> k = {k:.6f} (lambda_0 = {cfg.lam0:.7g} on the areal-radius-"
              f"{cfg.inner_radius:g} sphere, R0 = {cfg.R0:g}), but the outer Robin "
              f"condition drives lambda to lam_inf = {cfg.lam_inf:g}.")
        print(f"[build]   the exact solution does not satisfy that outer condition.  Use "
              f"--lam-inf {k:.6f}, or --lam0 "
              f"{exact.lambda0_from_k(cfg.R0, cfg.lam_inf, cfg.inner_radius):.7f} to keep "
              f"lam_inf (and re-check the inner data).")
    if exact_fields is not None:
        chk = reference_consistency(exact_fields, cfg, exact_fields=exact_fields)
        # The reference enters the loss as boundary data only in these two cases; without
        # them it is a comparison asset and a mismatch is not a convergence problem.
        matters = cfg.outer_bc == "dirichlet_exact" or cfg.robin_source
        bad = {k: v for k, v in chk.items() if v > 1e-10}
        if bad:
            print(f"[build] {'WARNING: the exact reference violates the imposed INNER data' if matters else 'note: the comparison reference does not satisfy the imposed INNER data'}"
                  f": " + "  ".join(f"{k}={v:.3e}" for k, v in bad.items()))
            if matters:
                print("[build]   the inner data and the outer data come from different "
                      "solutions: no metric satisfies both, so this run cannot converge "
                      "to the exact one.")
            if "h_tan" in bad:
                print(f"[build]   h_tan: inner_radius = {cfg.inner_radius:g}, but the "
                      f"canonical-chart reference has areal radius "
                      f"{float(jnp.sqrt(max(cfg.rho_in**2 - cfg.R0**2, 0.0))):.6f} at "
                      f"rho = {cfg.rho_in:.6f}"
                      + ("  -> --inner-radius that value (or --rho-in "
                         f"{exact.rho_in(cfg.R0):.6f})"
                         if cfg.outer_bc == "dirichlet_exact" else
                         "  -> --ref-solution builds a reference for this radius"))
            if "h_rr" in bad:
                print(f"[build]   h_rr: you imposed {cfg.inner_h_rr:g}; the reference has "
                      f"rms {float(jnp.sqrt(chk['h_rr'])):.3e} there.  h_rr over-determines "
                      f"the radial gauge -- drop --inner-h-rr unless you are using "
                      f"--ref-solution, which builds the reference with it.")
            if "lam" in bad:
                if cfg.lam_bc_S1 or cfg.lam_bc_S2:
                    print("[build]   lam: expected -- a spherically symmetric reference "
                          "cannot carry S1/S2; it serves for comparison only.")
                else:
                    print(f"[build]   lam: you imposed lam0 = {cfg.lam0:g} at "
                          f"rho = {cfg.rho_in:g}; the reference has "
                          f"{float(exact_fields(cfg.rho_in * jnp.array([1.0, 0.0, 0.0])).lam):.6f}"
                          f"  -> check --lam0 / --R0 / --rho-in")
    if cfg.pin_lam_robin:
        # No reference involved: say what the condition IS and what it implies, so the log
        # records the pin the run was actually given.
        lam_inf = cfg.lam_inf if cfg.lam_inf is not None else cfg.lam_inf_init
        print(f"[pin] pinning the ORDER-1 ROBIN COMBINATION of the spherical mean of lambda "
              f"at rho_out = {cfg.rho_out:g}:")
        print(f"[pin]   rho d_rho <lambda> + (<lambda> - lambda_inf) = 0   with "
              f"lambda_inf = {lam_inf:g}   w_pin = {cfg.w_pin:g}")
        print(f"[pin]   the mean of the pointwise order-1 condition, so it needs NO reference; "
              f"its own residual on the exact")
        print(f"[pin]   solution is the order-1 floor (6.6e-05 in lambda at shell ratio 100, "
              f"~4e-06 at ratio 400).")
    if cfg.pin_h_robin:
        print(f"[pin] pinning the AVERAGED Robin condition for the METRIC at rho_out = "
              f"{cfg.rho_out:g}   w_pin = {cfg.w_pin:g}")
        b = cfg.h_robin_bases or {}
        b_rr, b_g2 = b.get("h_rr", 3.0), b.get("g2", 2.0)
        print(f"[pin]   rho d_rho <h_rr> + {b_rr:g} (<h_rr> - 1) = 0"
              f"        <h_rr> is the chart scale")
        print(f"[pin]   rho d_rho <g2>   + {b_g2:g} (<g2>   - 1) = 0"
              f"        <g2> is the outer sphere's areal radius")
        print(f"[pin]   bases in use: <h_rr> {b_rr:g}, <g2> {b_g2:g}"
              + ("" if cfg.h_robin_bases else
                 "   (DEFAULTS, measured on the spherical reference: rho^-3.000 and"
                 " rho^-1.998."))
        print(f"[pin]   That measurement is an ASSUMPTION about this problem, whose inner data"
              f" are angular, and its multipole expansion")
        print(f"[pin]   need not match the spherical one.  --h-robin-bases overrides it.")
        print(f"[pin]   NO reference needed.  The MEANS are pinned; the pointwise order-3 "
              f"condition is untouched.")
    if (cfg.pin_lam or cfg.pin_h_tan or cfg.pin_h_rr) and exact_fields is not None:
        # Say what is being pinned, and to what.  A value pin is only meaningful if the
        # number is the one the exact solution has there, so print it and let the report
        # show both it and what the run achieved (`outer_pin_terms` measures the difference).
        xo = cfg.rho_out * jnp.array([0.0, 0.0, 1.0])
        e = exact_fields(xo)
        n = xo / jnp.linalg.norm(xo)
        h_rr = n @ e.h @ n
        g2 = (jnp.trace(e.h) - h_rr) / 2.0
        which = ", ".join(nm for nm, on in (("lam (spherical mean)", cfg.pin_lam),
                                            ("h_tan", cfg.pin_h_tan),
                                            ("h_rr", cfg.pin_h_rr)) if on)
        print(f"[pin] far-field values at rho_out = {cfg.rho_out:g} from the reference: "
              f"lambda = {float(e.lam):.7f}   h_tan = {float(g2):.7f}   "
              f"h_rr = {float(h_rr):.7f}")
        print(f"[pin] pinning {which}   w_pin = {cfg.w_pin:g}   "
              f"(the true solution differs from these by ~|S2|(rho_in/rho_out)^3 = "
              f"{abs(cfg.lam_bc_S2) * (cfg.rho_in / cfg.rho_out) ** 3:.1e}, i.e. far below "
              f"the Robin floors)")
    return model, state, exact_fields


def make_batch(key, cfg: Config):
    """The sampling: collocation in the shell, the inner datum, the outer sphere.

    `outer_extra` carries the SAME Robin condition on a geometric ladder of spheres inside
    `rho_out` (`outer_shells` extra radii, ratio `outer_shell_ratio`).  Why: the condition is
    homogeneous and the exact solution satisfies it identically at EVERY radius, so sampling it at
    several radii is not an approximation -- but sampling it at one radius is gameable.  Measured on
    pq_r100_phihyb025_R0: B_3[h - I3] was 1.30, 0.52, 0.059 at rho = 50, 90, 99 and 4.8e-05 at
    rho = 100.0, i.e. the condition held only in the last 0.1 of the shell, and the metric kept a
    constant l = 2 part of ~6% (h_rr = 1.0288 on the equator, 0.9418 on the axis, against a
    spherical mean of 1.00015).  A ladder of spheres leaves the layer nowhere to hide.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    batch = {
        "coll": sample_shell(k1, cfg.n_coll, cfg),
        "inner": sample_sphere(k2, cfg.n_bnd, cfg.rho_in),
        "outer": sample_sphere(k3, cfg.n_bnd_outer or cfg.n_bnd, cfg.rho_out),
    }
    fracs = tuple(float(f) for f in (getattr(cfg, "outer_shell_fracs", ()) or ()) if float(f) != 1.0)
    if fracs:
        # explicit radii, e.g. (1.0, 0.9, 0.8, 0.7) -> the three shells inside rho_out
        radii = [cfg.rho_out * f for f in fracs]
    else:
        extra = int(getattr(cfg, "outer_shells", 1) or 1) - 1
        ratio = float(getattr(cfg, "outer_shell_ratio", 2.0) or 2.0)
        radii = [cfg.rho_out / ratio ** (i + 1) for i in range(max(extra, 0))]
    if radii:
        keys = jax.random.split(k3, len(radii))
        batch["outer_extra"] = jnp.concatenate([
            sample_sphere(keys[i], cfg.n_bnd_outer or cfg.n_bnd, r) for i, r in enumerate(radii)])
    if getattr(cfg, "shard_coll", False):
        batch["coll"] = shard_points(batch["coll"])
    return batch


def shard_points(x):
    """`x` (N, 3) split along N over every visible device (a 1-D mesh), or `x` unchanged on one.

    The losses reduce over the point axis, so a jitted loss of sharded points is computed as one
    partial sum per device plus an all-reduce; the result (and its gradient) is replicated.
    """
    devs = jax.devices()
    if len(devs) < 2:
        return x
    if x.shape[0] % len(devs):
        raise SystemExit(f"--shard-coll: {x.shape[0]} points do not split over {len(devs)} devices")
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    mesh = Mesh(np.array(devs), ("d",))
    return jax.device_put(x, NamedSharding(mesh, PartitionSpec("d", None)))


CKPT_NAME = "ckpt.pkl"


def residual_weighted_batch(key, cfg: Config, density=None):
    """`make_batch`, with `cfg.rar_frac` of the collocation points selected by their residual.

    `density(points) -> (n,)` is each point's contribution to the interior loss at the CURRENT
    parameters (losses.pde_point_density).  The selected points come from a pool of
    `cfg.rar_pool` times their number drawn from the base distribution (`sample_shell`), without
    replacement, with probability proportional to d/<d> + 1; the remaining points are the base
    draw.  With `rar_frac = 0` or no density this IS `make_batch(key, cfg)`, bit for bit.

    Returns `(batch, info)`; `info` is None without selection, otherwise the measured
    concentration: `gain` = mean density of the selected points over the pool's mean, and the
    median radius of the selected points and of the pool.  The boundary samples are untouched.
    """
    batch = make_batch(key, cfg)
    frac = float(getattr(cfg, "rar_frac", 0.0) or 0.0)
    if frac <= 0.0 or density is None:
        return batch, None
    n = int(cfg.n_coll)
    n_res = min(n, int(round(n * frac)))
    if n_res <= 0:
        return batch, None
    kp, ks = jax.random.split(jax.random.fold_in(key, 0x52A2))
    pool = sample_shell(kp, max(int(getattr(cfg, "rar_pool", 4)), 1) * n_res, cfg)
    # in pieces of at most n_coll points, the size the training step is known to hold: the whole
    # pool at once (2 n_coll at rar_frac 0.5) ran out of device memory on the 3-D second stage
    # (with --shard-coll: of n_coll / devices points, what ONE device holds in training -- the pool
    # is evaluated on the first device)
    sharded = bool(getattr(cfg, "shard_coll", False)) and jax.device_count() > 1
    step = max(n // jax.device_count(), 1) if sharded else n
    d = jnp.concatenate([density(pool[i:i + step]) for i in range(0, pool.shape[0], step)])
    d = jnp.where(jnp.isfinite(d), d, 0.0)
    mean_d = jnp.mean(d)
    p = jnp.where(mean_d > 0.0, d / jnp.where(mean_d > 0.0, mean_d, 1.0), 0.0) + 1.0
    idx = jax.random.choice(ks, pool.shape[0], (n_res,), replace=False, p=p / jnp.sum(p))
    chosen = pool[idx]
    base = batch["coll"]
    if sharded:                    # gathered to the host: the base draw sits split over the devices
        base = jnp.asarray(np.asarray(base))
    coll = jnp.concatenate([jnp.asarray(base)[: n - n_res], chosen])
    batch["coll"] = shard_points(coll) if getattr(cfg, "shard_coll", False) else coll
    info = {"n_selected": n_res,
            "gain": float(jnp.mean(d[idx]) / mean_d) if float(mean_d) > 0.0 else float("nan"),
            "rho_med_selected": float(jnp.median(jnp.linalg.norm(chosen, axis=1))),
            "rho_med_pool": float(jnp.median(jnp.linalg.norm(pool, axis=1)))}
    return batch, info


def _rar_note(info) -> str:
    """The resample line's account of a residual-weighted draw (empty without one)."""
    if not info:
        return ""
    return (f"; {info['n_selected']} residual-selected (their mean residual density "
            f"{info['gain']:.2f}x the pool's, median rho {info['rho_med_selected']:.3g} "
            f"vs {info['rho_med_pool']:.3g})")


def batch_for_step(cfg: Config, step: int):
    """The collocation batch in effect at 1-based Adam step `step`.

    Rebuilt from the seed instead of being stored, so that a resumed run sees
    exactly the same sampling sequence as an uninterrupted one.
    """
    last = 1
    if cfg.resample_every and step > 1:
        last = 1 + ((step - 1) // cfg.resample_every) * cfg.resample_every
    return make_batch(jax.random.PRNGKey(cfg.seed + last), cfg)


def save_checkpoint(path, state, opt_state, weights, history, step, cfg, extra=None):
    """Dump everything needed to continue from where this was called.

    `weights` is included because the gradient-norm reweighting is path
    dependent: it multiplies the previous weights, so it cannot be recomputed
    from the step index alone.

    `extra` carries what the phase-specific caller knows and this function cannot: the
    quasi-Newton phase records `phase="qn"` and its inverse Hessian, which is what lets
    `--resume auto` re-enter that phase instead of rewinding to the end of Adam.  Both
    phases use the same file and the same key, so there is exactly one resume path.
    """
    payload = {
        "state": jax.tree.map(jax.device_get, state),
        "opt_state": jax.tree.map(jax.device_get, opt_state) if opt_state is not None else None,
        "weights": jax.tree.map(jax.device_get, weights),
        "history": history,
        "step": step,
        "config": asdict(cfg),
    }
    if extra:
        payload.update(extra)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(payload, fh)
    os.replace(tmp, path)   # atomic: a kill mid-write cannot corrupt the previous checkpoint
    return path


def write_params(outdir, state, name: str = "params.pkl"):
    """Write the parameter state itself (`params.pkl`, or `params_adam.pkl`), atomically.

    This is the bare tree that `--init-from` reads and that `postprocess.sh` falls back to
    when there is no ckpt.pkl -- so it is the one copy of the trained weights, and it goes
    through a temp file and a rename for the same reason save_checkpoint does: a kill during
    the write must not be able to destroy the previous one.
    """
    path = os.path.join(outdir, name)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(jax.tree.map(jax.device_get, state), fh)
    os.replace(tmp, path)
    return path


def print_config_summary(cfg: Config):
    """The effective physics of this run, first thing in the log.

    Every one of these values is a flag; if a flag did not reach the process (an empty
    shell array in `./run_hub.sh "${COMMON[@]}" ...` is the classic way), the run silently
    becomes the default milestone-1 configuration -- R0 = 1, lambda_0 = 1, rho_out = 20,
    dirichlet_exact -- which is a perfectly valid run of something you did not ask for.
    Printing them makes that visible in the first screen of the log.
    """
    orders = cfg.robin_orders or {k: cfg.robin_order for k in ("h", "G", "lam")}
    k = exact.k_from_lambda0(cfg.R0, cfg.lam0, r_areal=cfg.inner_radius)
    print("=" * 72)
    print("effective configuration (every value below is a flag; check them)")
    print(f"  model       {cfg.arch}   {cfg.width} x {cfg.depth}, fourier {cfg.fourier}"
          f"   (Gamma derived from h)")
    if getattr(cfg, "kerr", False) and getattr(cfg, "mn_beta", None) is not None:
        print(f"  exact data  MANKO-NOVIKOV (stationary system, psi output)   M = {cfg.kerr_M:g}   "
              f"a = {cfg.kerr_a:g}   beta = {cfg.mn_beta:g}   (Weyl-Papapetrou chart)   "
              f"gauge {cfg.gauge_source}")
    elif getattr(cfg, "kerr", False):
        print(f"  exact data  KERR (stationary system, psi output)   M = {cfg.kerr_M:g}   "
              f"a = {cfg.kerr_a:g}   (chart units; J = {cfg.kerr_M * cfg.kerr_a:g})   "
              f"gauge {cfg.gauge_source}")
    else:
        print(f"  exact data  R0 = {cfg.R0:g}   lambda_0 = {cfg.lam0:.7g}"
              f"   S1 = {cfg.lam_bc_S1:g}   S2 = {cfg.lam_bc_S2:g}"
              f"   ->  lambda -> k = {k:.7g}" + ("" if abs(k - 1.0) < 1e-9 else "   (k != 1!)"))
    print(f"  domain      rho in [{cfg.rho_in:g}, {cfg.rho_out:g}]"
          f"   inner sphere areal radius {cfg.inner_radius:g}"
          f"   h_rr {cfg.inner_h_rr if cfg.inner_h_rr is not None else 'free'}"
          + ("   + tangential derivatives of the inner residual"
             if getattr(cfg, "inner_tangential", False) else ""))
    if cfg.outer_bc == "robin":
        # `lam_inf` fixed vs learnable is a real difference -- an optimisable lambda_inf
        # lets the trivial (flat, lambda = const) branch re-select itself -- so the banner
        # must not call a fixed value "learnable".
        exps = {k: (int(v) if float(v).is_integer() else float(v))
                for k, v in (cfg.robin_exps or {}).items()}
        print(f"  outer BC    robin   lambda_inf = "
              f"{cfg.lam_inf if cfg.lam_inf is not None else cfg.lam_inf_init}"
              f" ({'fixed' if cfg.lam_inf is not None else 'learnable'})"
              f"   orders {orders}   base exponents {exps}"
              f"   Gamma condition {cfg.robin_include_G}"
              f"   source {cfg.robin_source}")
        pins = ", ".join(nm for nm, on in (
            ("lam mean (order-1 Robin combination, no reference needed)", cfg.pin_lam_robin),
            ("lam mean (value, from the reference)", cfg.pin_lam),
            ("averaged h Robin: <h_rr> base 3, <g2> base 2 (no reference needed)",
             cfg.pin_h_robin),
            ("h_tan", cfg.pin_h_tan), ("h_rr", cfg.pin_h_rr)) if on)
        if pins:
            print(f"  far-field   PINNED at rho_out: {pins}"
                  f"   w_pin {cfg.w_pin:g}   (values above, '[pin]' line)")
    else:
        print(f"  outer BC    {cfg.outer_bc} (h and lambda from the exact solution)")
    print(f"  weights     w_inner {cfg.w_inner:g}   w_outer {cfg.w_outer:g}"
          f"   reweight every {cfg.reweight_every}   pde ramp {cfg.pde_ramp_steps}"
          + (f"   w_lam_eq_radial {cfg.w_lam_eq_radial:g}"
             if getattr(cfg, 'w_lam_eq_radial', 0.0) else ""))
    print(f"  sampling    n_coll {cfg.n_coll}   n_bnd {cfg.n_bnd} (outer {cfg.n_bnd_outer or cfg.n_bnd})   radial {cfg.radial}"
          f"   decay feature {cfg.decay_feature}")
    prec = ("float64 (x64: ~2x slower, and NOT comparable with the float32 runs)"
            if jax.config.jax_enable_x64 else "float32 (default)")
    print(f"  precision   {prec}")
    print(f"  plan        {cfg.steps} Adam + {cfg.lbfgs_steps} "
          f"{'SSBroyden' if cfg.qn_method == 'ssbroyden' else ('DSGNAR' if cfg.qn_method == 'dsgnar' else 'L-BFGS')}"
          f"   outdir {cfg.outdir}")
    print("=" * 72)


def print_reference_summary(cfg: Config, exact_fields):
    """The numbers the exact reference takes on the two spheres.

    This is the quickest way to see whether the run is on the solution you intended:
    the M2 control reads lambda(rho_in) = 0.333333, lambda(100) = 0.988519 and
    lambda -> k = 1, while the M1 default configuration reads lambda -> phi^2 = 2.618034.
    `k` is what lambda tends to at infinity, and for the exact family it is fixed by the
    inner data: k = lambda_0 (rho_g+R0)/(rho_g-R0) with rho_g = sqrt(inner_radius^2+R0^2).
    """
    lam_in = float(exact_fields(cfg.rho_in * jnp.array([1.0, 0.0, 0.0])).lam)
    lam_out = float(exact_fields(cfg.rho_out * jnp.array([1.0, 0.0, 0.0])).lam)
    if getattr(cfg, "kerr", False):
        pole = float(exact_fields(cfg.rho_in * jnp.array([0.0, 0.0, 1.0])).psi)
        print(f"[ref] {'Manko-Novikov' if getattr(cfg, 'mn_beta', None) is not None else 'Kerr'}: V({cfg.rho_in:g}, equator) = {lam_in:.6f}   psi({cfg.rho_in:g}, pole) = "
              f"{pole:.6f}   V({cfg.rho_out:g}) = {lam_out:.6f}   V -> 1")
        return
    k = exact.k_from_lambda0(cfg.R0, cfg.lam0, r_areal=cfg.inner_radius)
    print(f"[ref] exact reference: lambda({cfg.rho_in:g}) = {lam_in:.6f} "
          f"(imposed {cfg.lam0:g})   lambda({cfg.rho_out:g}) = {lam_out:.6f}   "
          f"lambda -> k = {k:.6f}")
    print(f"[ref]   every run uses the k = 1 branch: this one has k = {k:.6f}"
          + ("" if abs(k - 1.0) < 1e-9 else "  <-- NOT 1: --lam0 was given explicitly"))


# ------------------------------------------------------------------- SSBroyden
def _crunch_candidates(here: str):
    """Everywhere a Crunch checkout is looked for, in order of preference.

    Crunch -- the JAX fork of `jax.scipy.optimize` that adds the self-scaling Broyden, a
    translation of Optim.jl's `SSBroyden` -- is TRACKED in this repository as `Jax/Crunch`
    (it entered in 231e705), so `<repo>/Jax` comes first and an existing checkout behaves
    exactly as before.  A copy inside `Stationary/` itself, in the repo root, or ABOVE the
    repo is found too, and that is not cosmetic: the hub is synced with
    `rsync ... Stationary/ hub:.../Stationary/`, so a machine carrying only `Stationary/` has
    no `<repo>/Jax` at all -- with `<Stationary>/Crunch`, `<Stationary>/Jax/Crunch` or
    `../Crunch` the quasi-Newton phase still gets SSBroyden instead of quietly falling back
    to optax.lbfgs.

    `here` is `<repo>/Stationary`.  The returned paths are the ones to put on `sys.path`: the
    directories that may contain `Crunch/`, and with it the `line_search_backtracking` module
    the fork imports at its top level (`bfgs_backtracking.py` does `from
    line_search_backtracking import backtracking`, so a root without that file cannot work).
    """
    repo = os.path.dirname(os.path.abspath(here))                    # <repo>
    up = os.path.dirname(repo)                                       # above <repo>
    ordered = [os.path.join(repo, "Jax"),                            # tracked here
               os.path.join(here, "Jax"), here,                      # Stationary, and in it
               repo,                                                # the repo root
               os.path.join(up, "Jax"), up]                          # and above the repo
    seen, out = set(), []
    for cand in ordered:
        cand = os.path.normpath(cand)
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def _crunch_minimize(root: str | None = None, linesearch: str = "armijo", impl: str = "legacy"):
    """Crunch's `minimize`, or (None, reason) when it is not available.

    `impl="merged"`: the merged `Optimizers/minimize_backtracking.py` of 2026-10-17, whose
    `minimize(fun_val, fun_val_grad, x0, options)` does both line searches; a copy without its
    `LINE_SEARCHES` / `SCALE_INVARIANT` flags is an older file under the same name and is refused.
    `impl="legacy"`: the SciPy-style `minimize(fun, x0, ...)` -- `Optimizers/minimize.py` (strong
    Wolfe, bfgs.py) or `Optimizers/minimize_backtracking_legacy.py` (Armijo, bfgs_backtracking.py).

    Looks in every location `_crunch_candidates` lists and returns the first that imports;
    the phase prints which one it was.  `CRUNCH_ROOT`, or the `root` argument, overrides the
    search with a SINGLE location -- deliberately, so that a typo is reported rather than
    silently satisfied by some other copy.  The import is lazy and soft in every case: when
    nothing imports, the quasi-Newton phase falls back to optax.lbfgs with a printed reason.
    """
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # <repo>/Stationary
    explicit = root or os.environ.get("CRUNCH_ROOT")
    candidates = [os.path.normpath(explicit)] if explicit else _crunch_candidates(here)
    reasons = []

    def _purge_crunch_modules(except_under: str | None = None) -> None:
        """Drop Crunch/line_search_backtracking from sys.modules unless they live under
        `except_under`.  Both halves matter: a half-imported `Crunch` left by a failed candidate
        would be handed to the NEXT candidate's `import Crunch`, and a `Crunch` imported from a
        DIFFERENT root (a stale sys.path entry, or an earlier `_crunch_minimize` call) would
        make this candidate import successfully without being the one imported at all."""
        keep = os.path.realpath(except_under) + os.sep if except_under else None
        for m in [m for m in list(sys.modules)
                  if m in ("Crunch", "line_search_backtracking") or m.startswith("Crunch.")]:
            f = str(getattr(sys.modules[m], "__file__", "") or "")
            if keep is None or not os.path.realpath(f).startswith(keep):
                sys.modules.pop(m, None)

    for cand in candidates:
        if not os.path.isdir(os.path.join(cand, "Crunch", "Optimizers")):
            reasons.append(f"no Crunch/Optimizers under {cand}")
            continue
        # The candidate goes FIRST, not last.  Appending made the search depend on whatever
        # earlier roots were already on sys.path: a leaked `<repo>/Jax` (or any other copy)
        # then satisfied the import while this candidate was credited for it, so a candidate
        # holding a BROKEN Crunch looked usable.
        inserted = cand not in sys.path
        if inserted:
            sys.path.insert(0, cand)
        _purge_crunch_modules(except_under=cand)
        try:
            if impl == "merged":
                import Crunch.Optimizers.minimize_backtracking as _mb      # both line searches
                if not (getattr(_mb, "SCALE_INVARIANT", False)
                        and linesearch in getattr(_mb, "LINE_SEARCHES", ())):
                    raise ImportError(f"{_mb.__file__} is not the merged Crunch of 2026-10-17")
                minimize = _mb.minimize
            elif linesearch == "wolfe":
                from Crunch.Optimizers.minimize import minimize            # strong Wolfe (bfgs.py)
            else:
                from Crunch.Optimizers.minimize_backtracking_legacy import minimize  # Armijo
        except Exception as exc:                                         # pragma: no cover
            # A root can hold a Crunch that does not import: an incomplete copy, or one whose
            # line_search_backtracking is missing.  Undo what the attempt left behind -- in
            # particular sys.modules, where a half-built `Crunch` would otherwise be returned
            # to the NEXT candidate's `import Crunch` and fail there for the wrong reason.
            reasons.append(f"{cand}: {exc}")
            _purge_crunch_modules()
            if inserted:
                try:
                    sys.path.remove(cand)
                except ValueError:
                    pass
            continue
        # Belt and braces: the module that answered must be the one under this candidate.
        origin = str(getattr(sys.modules.get("Crunch"), "__file__", "") or "")
        if origin and not os.path.realpath(origin).startswith(os.path.realpath(cand) + os.sep):
            reasons.append(f"{cand}: Crunch resolved to {origin} instead")
            _purge_crunch_modules()
            if inserted:
                try:
                    sys.path.remove(cand)
                except ValueError:
                    pass
            continue
        return minimize, cand
    return None, ("; ".join(reasons) if reasons else "no candidate root")


# ------------------------------------------------------------------ reweighting
# Gradient-norm adaptive weighting of the four interior equation groups.  It lives out here,
# outside the optimiser loops, because every phase uses it: the rule used to sit inside the
# Adam loop, so a run that skipped or shortened Adam never reweighted at all.
# `runs/production_quad_quarter_pin_r400` advertised `reweight_every = 1500`, ran 500 Adam +
# 8000 quasi-Newton iterations, and logged no `[reweight]` line -- the period was longer
# than its whole Adam phase.
def _reweight_crosses(cfg: Config, lo: int, hi: int) -> bool:
    """Does the cumulative iteration interval (lo, hi] contain a reweighting point?

    For the two phases that advance one iteration at a time -- Adam and the `optax.lbfgs`
    fallback -- where `(it - 1, it]` crossing a multiple is exactly Adam's old trigger.  The
    SSBroyden phase advances in blocks instead and carries an explicit counter
    (`_first_reweight_after`), so that a block whose line search stops early cannot re-trigger
    on a point it has already passed.  `reweight_every` counts OPTIMISER ITERATIONS on one
    counter that every phase advances, so the schedule is continuous from Adam into the
    quasi-Newton phase.
    """
    e = int(cfg.reweight_every or 0)
    return e > 0 and hi > 1 and hi >= e and hi // e > lo // e


def _first_period_after(every: int, iters: int):
    """First multiple of `every` strictly after `iters`, or None if the period is off."""
    e = int(every or 0)
    return None if e <= 0 else (iters // e + 1) * e


def _newest_resample_point(every: int, next_point, end: int):
    """The NEWEST resampling point in [next_point, end], or None if the span reaches none.

    A quasi-Newton block is planned to span `qn_block` iterations, and that span can cover
    several resampling points: `--resample-every 500` with `--qn-block 1500` covers three.  Only
    the newest of them can be the sample the block runs on, so the phase advances to it and
    draws ONCE.  The old loop drew all of them and kept the last -- the same final batch, since
    the key depends only on the point, but wasted work and a misleading log: the message printed
    the block's endpoint, so three distinct draws at 5500, 6000 and 6500 all read
    "[resample 6500]", and the report's count of `[resample` lines (its OBSERVED refresh count)
    was three times the number of samples the phase actually used.
    """
    e = int(every or 0)
    if e <= 0 or next_point is None or end < int(next_point):
        return None
    return int(next_point) + ((int(end) - int(next_point)) // e) * e


def _first_reweight_after(cfg: Config, iters: int):
    """First reweighting point strictly after `iters` cumulative optimiser iterations.

    This is where the quasi-Newton phase picks the schedule up from the Adam phase: passing
    `cfg.steps` skips any point Adam already consumed, so the two phases never both reweight
    at the same iteration.
    """
    return _first_period_after(cfg.reweight_every, iters)


def _device_memory():
    """(bytes in use, bytes limit) for the default device, or (None, None).

    The companion to `_map_budget` and NOT the same thing: mappings count address-space regions
    (what the CPU backend exhausts), while these are the allocator's own bytes, which is what
    the GPU backend exhausts.  A run that died with every request from 2.00 GiB down to 342 MiB
    refused for `jit_while` needed this number and there was no way to get it after the fact --
    the process is gone and `memory_stats` is not recoverable.
    """
    try:
        st = jax.devices()[0].memory_stats()
        if not st:
            return None, None
        return st.get("bytes_in_use"), st.get("bytes_limit")
    except Exception:
        return None, None


def _rss_mb():
    """This process's resident set in MiB, or None where /proc is not readable.

    The companion to `_map_budget`, and the one that actually kills a long quasi-Newton phase
    on the GPU: every block costs ~1 mapping but ~280 MB of RSS (COMMANDS.md section 5), so a
    run that leaks per block fills the NODE long before it fills the kernel's mapping budget.
    pq_c100_vac reached 32 GB that way while its maps stayed at 3556 of 65530, and the
    first-block warning -- which watched maps only -- never spoke.
    """
    try:
        with open("/proc/self/status") as fh:
            for ln in fh:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return None


def _mem_total_mb():
    """MemTotal in MiB, or None: the headroom an RSS leak is spending."""
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return None


def _dev_str() -> str:
    """`dev=in/limit GiB` for a log line, or "" where the backend does not report it."""
    u, lim = _device_memory()
    if u is None or lim is None:
        return ""
    return f"  dev={u / 2**30:.2f}/{lim / 2**30:.2f}GiB"


def _map_budget():
    """(mapped regions this process holds, the kernel's limit for it), or (None, None).

    Linux only; everywhere else the answer is "not measurable" and every caller must cope.
    This is what the quasi-Newton phase runs out of: `minimize_bfgs` is not jitted and builds
    its line search -- and the whole objective inside it -- afresh on every call, so each
    block compiles a new XLA program whose LLVM section memory is never returned.  Those are
    tiny code mappings, so RSS does not move and no memory limit is ever reached; the count
    climbs by a fixed amount per block until `vm.max_map_count` (65530 by default) refuses the
    next small one, which surfaces as `LLVM ERROR: Unable to allocate section memory!` after
    `allocateMappedMemory failed with error: Cannot allocate memory`.
    """
    try:
        with open("/proc/self/maps") as fh:
            cur = sum(1 for _ in fh)
        with open("/proc/sys/vm/max_map_count") as fh:
            return cur, int(fh.read().split()[0])
    except (OSError, ValueError):
        return None, None


def boundary_number(parts) -> float:
    """The unweighted boundary content the plateau test watches, from BOTH spheres.

    Every `inner_*`, `outer_*` and `pin_*` term, added.  The inner sphere used to be left out,
    which let a run stop on a flat loss and a flat outer boundary while the inner data were
    still being approached: `production_quad_quarter_pin_r400_long` stopped at step 1300 with
    its outer Robin at 1.1e-09 and an inner lambda residual of 1.6e-04, the worst number in
    its own report.  A boundary still being approached is not convergence, wherever it is.
    """
    return sum(v for k, v in parts.items() if k.startswith(("inner_", "outer_", "pin_")))


def _pde_str(parts, pde_keys) -> str:
    """The `pde(...)` fragment of the per-step log, shared by the Adam and quasi-Newton lines.

    Lists only the groups the formulation imposes (`losses.equation_keys`), so a metric-only
    run does not print a `compat` that is not in its loss.  The residual itself is still
    computed and still lands in `report.json` as `pde_compat`: it is the structural check that
    Gamma really is the Christoffel symbol of h, and it would be the first thing to move if the
    derivation broke.
    """
    names = {"lam_eq": "lam"}
    bits = [f"{names.get(k, k)}={float(parts.get(f'pde_{k}', 0.0)):.2e}" for k in pde_keys]
    lam_r = float(parts.get("pde_lam_eq_radial", 0.0))
    if lam_r:
        bits.append(f"lam_rad={lam_r:.2e}")
    return "pde(" + " ".join(bits) + ")"


def _reweighted(cfg: Config, weights, g, when: int, verbose: bool = True, pde_keys=None):
    """One gradient-norm reweighting update; returns the new weight dict.

    Reweights ONLY the interior equation groups the loss actually carries -- `pde_keys`, which
    the caller takes from `losses.equation_keys(model)`.  For a metric-only model that is
    `ricci, gauge, lam_eq`: `compat` holds identically there, so it is not in the loss and must
    not be balanced against terms that are.  (The `reweight_floor` rule below would drop it
    anyway, its gradient sitting at the round-off floor, but a group absent from the loss being
    weighted by a rule that cannot see the loss is exactly the kind of accident this avoids.)

    The boundary terms are data, and w ~ 1/||grad term|| is backwards for them: the condition
    that is most violated has the largest gradient and so receives the SMALLEST weight -- which
    is how an earlier run silenced its outer Robin condition (w_outer fell to 6.25 while
    w_inner rose to 229), let lambda stay at its inner value and drift onto the trivial flat
    branch.
    """
    pde_keys = tuple(pde_keys or FIRST_ORDER_PDE_KEYS)
    # ... and not even all of those: a group that is satisfied identically (compat is, in
    # the metric-only schemes) has a gradient at the round-off floor, and w ~ 1/||grad||
    # then grows it without bound while pushing the others down.  Leave such groups alone
    # and keep them out of the target.
    gmax = max(float(g[i]) for i, k in enumerate(GROUP_KEYS) if k in pde_keys)
    live = [k for k in pde_keys if float(g[GROUP_KEYS.index(k)]) > cfg.reweight_floor * gmax]
    if not live:
        # Every interior group is at the round-off floor (a converged solution, or a state
        # where all four gradients underflow to zero).  There is nothing to balance between,
        # and `jnp.stack` of an empty list raises -- so leave the weights alone.  This was
        # reachable before the rule was extracted from the Adam loop; the guard is new.
        if verbose:
            print(f"[reweight {when}] every interior group is at the gradient floor "
                  f"(max {gmax:.2e}); weights unchanged", flush=True)
        return dict(weights)
    target = jnp.mean(jnp.stack([g[GROUP_KEYS.index(k)] for k in live]))
    w0 = {k: v for k, v in default_weights(cfg).items()}
    new = {}
    for i, k in enumerate(GROUP_KEYS):
        if k not in live:
            new[k] = weights[k]        # boundary data, or nothing to balance
            continue
        ideal = target / (g[i] + 1e-300)
        ratio = jnp.clip(ideal / weights[k], cfg.reweight_max_ratio_inv,
                         1.0 / cfg.reweight_max_ratio_inv)
        lo, hi = w0[k] / cfg.reweight_band, w0[k] * cfg.reweight_band
        new[k] = jnp.clip(weights[k] * jnp.sqrt(ratio), lo, hi)
    if verbose:
        print(f"[reweight {when}] " + " ".join(f"{k}={float(new[k]):.3g}" for k in GROUP_KEYS),
              flush=True)
    return new


def dsgnar_qn_phase(state, batch, cfg: Config, model, exact_fields, weights,
                    verbose: bool = True, start_total: int = 0):
    """The quasi-Newton phase, run by DSGNAR instead of SSBroyden.

    Returns the same `(state, history, weights)` triple as `ssbroyden_phase`, on the same
    cumulative iteration counter, so the log line, `qn_stopped_at`, the report and the
    checkpoints are unchanged.  The objective is `losses.total_loss` in the residual-vector
    form (`flat_objective.FlatObjective`), so the two phases minimise the same function and
    their losses are comparable.

    Two differences, both reported rather than silent:

    * the sample is refreshed from inside the phase through `resample`, on the same
      `--resample-every` counter (the key is `seed + 777 + the cumulative iteration`, exactly
      as in `ssbroyden_phase`, so a rerun draws the same samples);
    * the gradient-norm reweighting is NOT applied during this phase: DSGNAR's trust region and
      its Levenberg-Marquardt regularisation are what handle the scaling, and reweighting
      mid-phase would change the objective its sketched Jacobian describes.
    """
    from .dsgnar import dsgnar_phase
    from .flat_objective import FlatObjective

    obj = FlatObjective(state, batch, cfg, model, exact_fields, weights=weights)
    if cfg.reweight_every and verbose:
        print("[dsgnar] note: --reweight-every is not applied inside the DSGNAR phase "
              "(the trust region does the scaling); the weights stay as configured",
              flush=True)
    calls = [0]

    def resample():
        calls[0] += 1
        point = int(cfg.steps) + start_total + calls[0] * int(cfg.resample_every or 1)
        return FlatObjective(state, make_batch(jax.random.PRNGKey(cfg.seed + 777 + point), cfg),
                             cfg, model, exact_fields, weights=weights)

    # An in-phase checkpoint, because this phase has no iteration-level checkpointing of its own
    # and a long run is worth hours: every `--ckpt-every` iterations the current parameters go to
    # `params_dsgnar.pkl` (atomically, through write_params), so a kill costs at most that many
    # iterations and the next run continues with
    #     --steps 0 --init-from runs/<that run>/params_dsgnar.pkl
    # A distinct name on purpose: `params.pkl` is the run's RESULT and is not written until the
    # phase finishes.
    every = int(cfg.ckpt_every or 0)
    n_ckpt = [0]

    def checkpoint(step, loss_now, flat_now):
        if every and step and step % every == 0:
            write_params(cfg.outdir, obj.unflatten(flat_now), "params_dsgnar.pkl")
            n_ckpt[0] += 1
            if verbose:
                print(f"[dsgnar] checkpoint at iteration {step} (loss {loss_now:.6e}) -> "
                      f"params_dsgnar.pkl", flush=True)

    cycles = max(int(getattr(cfg, "dsgnar_cycles", 1) or 1), 1)
    per = getattr(cfg, "dsgnar_cycle_steps", None)
    cfg_c = cfg if (cycles == 1 and not per) else \
        cfg.__class__(**{**cfg.__dict__, "dsgnar_steps": int(per or cfg.dsgnar_steps)})
    flat, hist, done = obj.flat0, [], 0
    for cyc in range(cycles):
        if cyc:
            # a fresh sample (its own key, after every in-phase resample point) and a fresh
            # trust region: dsgnar_phase starts from delta0 and its initial lambda every call
            point = int(cfg.steps) + start_total + 100000 * cyc
            obj = FlatObjective(obj.unflatten(flat),
                                make_batch(jax.random.PRNGKey(cfg.seed + 991 + point), cfg),
                                cfg, model, exact_fields, weights=weights)
        flat, h, info = dsgnar_phase(obj, flat, cfg_c, verbose=verbose,
                                     step_offset=int(cfg.steps) + start_total + done,
                                     callback=checkpoint, resample=resample)
        hist += h
        done += int(info["iterations"])
        if verbose:
            tag = f"cycle {cyc + 1}/{cycles}: " if cycles > 1 else ""
            print(f"[dsgnar] {tag}{info['iterations']} iteration(s), s={info['sketch']}, "
                  f"{info['accepted']} accepted / {info['rejected']} rejected, "
                  f"stopped: {info['stopped']}", flush=True)
    return obj.unflatten(flat), hist, weights


def ssbroyden_phase(state, batch, weights, loss_fn, cfg: Config, verbose: bool = True,
                    gradnorms=None, history=None, pde_keys=None, start_H=None, start_total=0,
                    rebatch=None):
    """Quasi-Newton phase with Crunch's self-scaling Broyden; None means "use optax.lbfgs".

    Two things make it decline, both reported rather than raised: no Crunch checkout is found
    (see `_crunch_candidates` for where it is looked for), or the dense inverse-Hessian estimate
    would not fit.  That estimate is n_params^2, so the production network (13 828
    parameters) needs 1.53 GB in float64 and 0.76 GB in float32, against `qn_max_H_gb`.

    The optimiser works on a flat vector (`jax.flatten_util`), is given the identity as its
    initial inverse Hessian, and selects the self-scaling Broyden recurrence with
    `update_method="ssbroyden2"` -- `initial_H` and that switch travel inside `options`, which
    is where the SciPy-style wrapper forwards them.  One batch, held fixed: the line search
    needs a single objective.

    `gradnorms(state, batch)` is the jitted per-group gradient-norm function used by the
    Adam phase's reweighting.  Given it, this phase reweights the interior equation groups
    on the same cumulative-iteration schedule (`cfg.reweight_every`), which is what makes
    `--steps 0 --reweight-every 1500` mean something.  A reweight changes the objective, so
    the carried inverse Hessian is dropped and `initial_scale` re-engaged for that block:
    H describes the old function, and the first step of a new objective needs the same
    treatment the first block gets.
    """
    merged = getattr(cfg, "qn_crunch", "merged") == "merged"
    minimize, where = _crunch_minimize(linesearch=getattr(cfg, "qn_linesearch", "armijo"),
                                       impl="merged" if merged else "legacy")
    reuse = [None, None]                 # (sample/weights key, the objective handed to Crunch)
    crunch_bfgs = None
    if minimize is not None and not merged and getattr(cfg, "qn_reuse_objective", False):
        import importlib
        crunch_bfgs = importlib.import_module(
            "Crunch.Optimizers.bfgs" if getattr(cfg, "qn_linesearch", "armijo") == "wolfe"
            else "Crunch.Optimizers.bfgs_backtracking").minimize_bfgs
        # ... and jitted once: Crunch's minimize_bfgs is a plain function around a lax.while_loop,
        # which is traced and compiled anew on every call; with the objective and the options
        # static it compiles once per (objective, options) and every later block is a cache hit
        crunch_bfgs = jax.jit(crunch_bfgs, static_argnames=(
            "fun", "maxiter", "norm", "gtol", "update_method", "initial_scale"))
    if minimize is None:
        # NO silent fallback to L-BFGS (2026-11-09): the project does not use L-BFGS, and the
        # fallback once turned two width-60 runs into L-BFGS runs that stalled at 2e-2 unnoticed.
        raise RuntimeError(f"[qn] SSBroyden unavailable ({where}); refusing to fall back to "
                           f"L-BFGS.  Fix the Crunch import (see HUB.md).")

    flat0, unflatten = jax.flatten_util.ravel_pytree(state)
    n = int(flat0.size)
    import math as _math
    gb = n * n * jnp.dtype(flat0.dtype).itemsize / 2**30
    if gb > cfg.qn_max_H_gb:
        # NO silent fallback to L-BFGS (2026-11-09), see above: stop and say what to change.
        raise RuntimeError(f"[qn] SSBroyden wants a dense {n}x{n} inverse Hessian = {gb:.2f} GB "
                           f"> --qn-max-H-gb {cfg.qn_max_H_gb:g}; refusing to fall back to L-BFGS.  "
                           f"Raise --qn-max-H-gb if the memory is there (an A30 holds ~4 GB of H "
                           f"next to 65536 points at width 60, with XLA_PYTHON_CLIENT_ALLOCATOR="
                           f"platform), or shrink the network.")

    _traces = [0]        # see the resource line: a retrace is a leaked LLVM module

    @jax.jit
    def fun(flat, batch, weights):
        """The objective handed to Crunch -- JITTED, and it has to be.

        Crunch evaluates it as `jax.value_and_grad(fun)(x0)` with no jit of its own
        (`Optimizers/bfgs_backtracking.py:108`), once at the start of every block.  Unjitted,
        JAX traces the function and then executes its primitives ONE AT A TIME: measured
        62.4 s per call against 1.1 s with the jit cache warm, a factor of 56, and it is the
        same pathology as eager dispatch rather than merely a slow one -- a thousand separate
        compilations, each taking its own allocation out of the BFC pool.

        That is what killed `production_quad_quarter_pin_r400_long` at its FIRST block:
        `bfc_allocator.cc:598` refusing 1.27 MiB with the "this may mean fragmentation"
        notice, then the autotuner unable to find 27.39 MiB, the traceback pointing straight
        at `bfgs_backtracking.py:108` -> `fun`.  The pool had grown and fragmented under the
        per-primitive allocations and could not serve the next graph.
        """
        _traces[0] += 1
        value, _ = loss_fn(unflatten(flat), batch, 1.0, weights)
        return value

    # The merged Crunch takes the loss and the loss+gradient as two callables and runs its loop in
    # Python, so these are the only compiled pieces: batch and weights are ARGUMENTS, and a resample
    # or a reweight (same shapes, new values) reuses the same executables.
    fun_vg = jax.jit(jax.value_and_grad(fun)) if merged else None

    @jax.jit
    def loss_value_and_parts(flat, batch, weights):
        """(loss, parts) at these parameters -- COMPILED, and it has to be.

        This has to be jitted.  Called eagerly it runs the whole loss at the collocation
        points op by op under Python: measured at 39.9 s against 0.052 s compiled for
        n_coll 2048 in float64, a factor of 764.  The phase needs it once before the first
        block and once per block (for the plateau test's outer number and the log line), so
        at `--qn-block 100` an eager full-loss evaluation used to land in every hundredth
        iteration -- the right order to account for the 0.69-0.85 s per iteration these runs
        take (`production_quad_quarter_pin_r400` spent 119.8 min on 8001 iterations,
        `production_quad_pin` 185.1 min on 16000) against the 0.048 s per value+gradient the
        tooling reports.

        On a 12 GiB slice it is also what BREAKS them.  Eager dispatch materialises every
        intermediate, including the ones compilation fuses away, and those grow with the
        collocation count -- so `production_quad_quarter_pin_r400_long` (n_coll 32768) died at
        its first quasi-Newton block with the BFC allocator refusing 3.80 MiB, then 1.27 MiB,
        then 432 KiB, and finally failing inside the autotuner on 27.39 MiB.  Those are not
        the sizes a working set fails on; that is a pool already filled and fragmented by the
        two eager evaluations that ran immediately before the compiled gradient.
        """
        return loss_fn(unflatten(flat), batch, 1.0, weights)

    def outer_res(flat, b=None):
        """(unweighted boundary contribution from BOTH spheres, all loss parts) here.

        The plateau test looks at the boundary terms as well as at the total loss: one group
        can dominate the total (the order-2 control's final loss was 97% its lambda-equation
        while its boundary was already at the floor), so "the loss stopped moving" can hide an
        abandoned boundary condition.  The pins are included: a run whose far-field value is
        still moving is not converged, however flat its loss looks.

        BOTH spheres, and the inner terms were missing until this run made the cost visible:
        `production_quad_quarter_pin_r400_long` stopped at step 1300 with its loss and its
        outer Robin flat to 1e-4 relative, while the inner residual was the worst number in
        its own report -- 1.6e-04 in lambda against the 16384-point run's 1.7e-05.  A boundary
        that is still being approached is not convergence, whichever sphere it is on.

        The parts come back too because the per-block checkpoint needs them: they are what
        makes a crashed run's `history.json` a real trajectory rather than a single number.
        """
        parts = {k: float(v) for k, v in loss_value_and_parts(flat, b if b is not None else batch, weights)[1].items()}
        return boundary_number(parts), parts

    def write_progress(row):
        """Append a trajectory row and put it, plus the weights, on disk -- atomically.

        This is what makes a crash cost at most one block instead of the whole phase.  The
        phase runs for hours and has no checkpoint of its own, and with `--steps 0` there is
        no ckpt.pkl either: a run killed inside its first block used to leave ONLY
        `params_adam.pkl` -- the Adam warm-up, none of the work -- and `history.json`, which
        is what makes `report.txt` say how far the run got, was not written until the end.
        A report with no trajectory cannot tell a converged 8000 from an abandoned 800.

        The PDE weights and the curvature estimate are not carried: a continuation
        re-adapts the weights and rebuilds H over its first blocks.
        """
        rows_so_far.append(row)
        tmp = os.path.join(cfg.outdir, "history.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(history_prefix + rows_so_far, fh, indent=2)
        os.replace(tmp, os.path.join(cfg.outdir, "history.json"))
        write_params(cfg.outdir, unflatten(x))
        se = int(getattr(cfg, "snapshot_every", 0) or 0)
        if se > 0 and int(row.get("step", 0)) % se == 0:
            write_params(cfg.outdir, unflatten(x), f"params_it{int(row['step']):06d}.pkl")
        # AND a resume checkpoint, at the same place and under the same key the Adam phase
        # uses, so there is one resume path rather than two.  Before this, `ckpt.pkl` was
        # written only inside the Adam loop, so `--resume auto` on a run that died here --
        # which is where hours are spent -- rewound to the END OF ADAM and threw the whole
        # quasi-Newton phase away.  The step is the cumulative counter, so the Adam loop runs
        # zero iterations on resume and `qn_stopped_at` recovers the iteration count.
        #
        # `carry_H` is the inverse Hessian, n^2 float64.  Worth carrying at 2285 parameters
        # (42 MB, once per block); not at 13828 (1.5 GB per block, 300 blocks).  Above the
        # gate the field and the step are still checkpointed and the phase rebuilds H, which
        # is what `write_progress` re-adapting the weights already assumed.
        save_checkpoint(os.path.join(cfg.outdir, CKPT_NAME), unflatten(x), None, weights,
                        history_prefix + rows_so_far, cfg.steps + total, cfg,
                        extra={"phase": "qn",
                               "qn_H": (jax.device_get(H) if carry_H else None),
                               # where Adam stopped: a resume inside the quasi-Newton phase
                               # skips the Adam loop and could not know it otherwise
                               "adam_stopped_at": getattr(cfg, "_adam_stopped_at", None)})

    # Blocks, not one long call: the inverse Hessian is carried from block to block (that is
    # what makes the quasi-Newton phase work), and the loss is inspected between blocks so
    # the run can stop when it PLATEAUS instead of at a fixed iteration count.
    #
    # On a RESUME this is the Hessian the interrupted phase had reached, when the checkpoint
    # could carry it (it is n^2 floats: free at 2285 parameters, 1.5 GB at 13828, which is why
    # `carry_H` gates it).  Without it the phase restarts from the identity, which costs the
    # first few blocks rather than the whole run -- the field, not the curvature, is what
    # cannot be re-derived cheaply.
    H = (jnp.asarray(start_H, dtype=flat0.dtype) if start_H is not None
         else jnp.eye(n, dtype=flat0.dtype))
    maps_start, maps_limit = _map_budget()
    # Blocks that FAILED the line search and returned the loss unchanged.  Crunch returns the
    # input state on a failed search, so such a block is not slow progress, it is NO progress;
    # a few in a row mean the phase cannot move and should say so instead of grinding out
    # n_blocks (pq_c100_vac: 120 blocks, every one status 3, the loss bit-identical at
    # 2.213840e-02, RSS +268 MB per block to 32 GB).
    fail_streak = 0
    retry_rs, n_retry = False, 0        # a non-finite block: the next one runs on another sample
    retry_why = "non-finite"            # ... or one whose line search ended in rounding (--qn-noise-guard)
    stop_reason = "cap"
    stopped_on_stall = False
    if verbose and maps_start is not None:
        # BEFORE the first block, and that is the point: the phase's first block compiles the
        # objective (jit_fun) and the line search, and a run that dies IN that compile used to
        # leave no resource line at all -- only the post-block one existed.  This is the
        # baseline those compilations start from, and with `maps_limit` it says how much room
        # there was.
        print(f"[qn]   before any block: maps={maps_start} of {maps_limit} "
              f"({100 * maps_start // maps_limit}% of the kernel's limit already in use)",
              flush=True)
    x = flat0
    # ONE compiled call for the opening loss, its parts and the outer number.  This used to
    # be two eager ones (`fun(x)` and `outer_res(x)`), and at n_coll 32768 they are what
    # filled and fragmented the allocator immediately before Crunch compiled its first
    # gradient -- see loss_value_and_parts.  parts_start is evaluated HERE, before any
    # reweighting, so the opening row of the history is measured under the same weights as
    # `losses[0]`; it used to be recomputed at the end, after the loop had reweighted.
    _v0, _p0 = loss_value_and_parts(x, batch, weights)
    f = float(_v0)
    parts_start = {k: float(v) for k, v in _p0.items()}
    o = boundary_number(parts_start)
    block = max(1, int(cfg.qn_block))
    # On a resume, only the iterations still owed: `--lbfgs-steps` is the cap on the CUMULATIVE
    # counter (that is what the per-block line prints, and what the plateau test compares), so
    # resuming a 200-iteration run with --lbfgs-steps 400 must run four more blocks, not eight.
    # It ran eight before this: the cap was recomputed from zero, so every resume bought
    # another full budget and a resumed run overran by exactly what it had already done.
    n_blocks = int(_math.ceil(max(0, int(cfg.lbfgs_steps) - start_total) / block))
    # `--lbfgs-steps 0` (or a resume that owes nothing) leaves the loop with no iterations at
    # all, and the summary after it refers to `b`: bind it here so the phase still REPORTS
    # rather than dying with NameError on the one path that has no blocks to report on.
    b = -1
    # The opening row MEASURES the state the phase starts from.  On a fresh start that is the
    # state after Adam, i.e. step cfg.steps + 1; on a resume it is the state at the iteration
    # the checkpoint carries, so it takes that step rather than one past it -- otherwise a
    # resume that finds nothing left to do reports one iteration more than it has done.
    step0 = cfg.steps + (start_total if start_total > 0 else 1)
    history_prefix = list(history or [])
    rows_so_far = [{"step": step0, "loss": f, **parts_start}]
    losses = [f]
    outers = [o]
    # The plateau DECISION uses a batch that NEVER changes, so consecutive blocks are
    # comparable.  With --resample-every the training loss is measured on a different sample
    # every cadence, so its block-to-block difference is sampling noise -- and the test asks
    # whether the value stopped IMPROVING, so any upward jitter reads as a plateau.  Measured
    # on pq_u100_s2_12: it stopped at 13000 of 30000 with the loss going 3.881211e-06 ->
    # 4.608388e-06 and the outer Robin 7.36e-10 -> 1.47e-09, both RISES produced by the
    # resample and not by the optimiser.  Seeded like `losses`/`outers` above, so that the
    # `[-1 - pat]` indices refer to the same blocks.
    plateau_batch = make_batch(jax.random.PRNGKey(cfg.seed + 31337), cfg)
    _fp0, _ = loss_value_and_parts(x, plateau_batch, weights)
    _op0, _ = outer_res(x, plateau_batch)
    plosses, pouters = [float(_fp0)], [float(_op0)]
    best_f, best_o, best_at, best_x = _fp0, _op0, 0, None
    stopped_on_plateau = False
    total = start_total
    status = -1
    t0 = time.time()
    if verbose:
        print(f"[qn] SSBroyden (ssbroyden2, {getattr(cfg, 'qn_linesearch', 'armijo')} line search, "
              f"{'merged' if merged else 'legacy'} Crunch"
              + (f", scale_invariant={int(bool(getattr(cfg, 'qn_scale_invariant', True)))}"
                 if merged else "") + ") "
              f"from {where}: {n} parameters, {gb:.2f} GB "
              f"inverse Hessian, blocks of {block} up to {cfg.lbfgs_steps} iterations "
              f"({n_blocks} blocks, plateau_tol {cfg.plateau_tol:g} over "
              f"{cfg.plateau_patience} blocks), start loss {f:.6e}", flush=True)
        if cfg.reweight_every and gradnorms is None:
            print(f"[qn] reweight_every = {cfg.reweight_every} was asked for but no "
                  f"gradient-norm function was supplied: the PDE weights stay as configured",
                  flush=True)
    # The reweighting points still to come, on the cumulative iteration counter Adam was
    # advancing.  The first one is the first multiple of `reweight_every` after the Adam
    # phase (so a point Adam already consumed is not used twice here).  A monotone counter
    # rather than a window test: a block may stop early in its line search, and a window
    # would then re-trigger on a point it had already passed.
    e_rs = int(cfg.resample_every or 0)
    next_rs = _first_period_after(e_rs, cfg.steps + total)
    e_rw = int(cfg.reweight_every or 0)
    # The inverse Hessian, in bytes: n^2 float64.  Carried in the per-block checkpoint only
    # while it is small enough that writing it every block is cheaper than rebuilding it.
    carry_H = (n * n * 8 <= 128 * 1024 * 1024)
    next_rw = (_first_reweight_after(cfg, cfg.steps + total)
               if gradnorms is not None else None)
    for b in range(n_blocks):
        # Reweight BEFORE the block, and throw away the curvature estimate: the objective has
        # just changed, so H no longer describes it.  `initial_scale` then re-derives the step
        # length for H = I on this block, exactly as it does for the first one.  The points are
        # consumed against the block's PLANNED span, which is the most a block can cover.
        reweighted = False
        resampled = False
        while next_rw is not None and cfg.steps + total + block >= next_rw:
            weights = _reweighted(cfg, weights, gradnorms(unflatten(x), batch), next_rw,
                                  verbose, pde_keys)
            next_rw += e_rw
            reweighted = True
        # REDRAW the collocation sample, on the same cumulative counter the reweight uses.
        # The inverse Hessian is KEPT: a reweight changes the objective function and H is then
        # describing the old one, but a resample changes only the sample -- the function is the
        # same one, estimated on fresh points -- so H remains a valid approximation to it.
        if next_rs is not None and retry_rs:
            # A REJECTED (non-finite) block does not advance the counter, so the test below would
            # hand the next block the SAME sample and, from the same point, the same failure:
            # kerr_a06_r100_st2_rar (2026-12-09) repeated it three times and the stall rule ended
            # the phase at iteration 900.  Draw another sample for the retry, with its own key.
            n_retry += 1
            resampled = True
            _key_rs = jax.random.PRNGKey(cfg.seed + 777 + int(cfg.steps + total) + 7919 * n_retry)
            if rebatch is not None:
                batch, _rar = rebatch(_key_rs, unflatten(x), weights)
            else:
                batch, _rar = make_batch(_key_rs, cfg), None
            if verbose:
                print(f"[resample retry {n_retry}] new collocation sample of {cfg.n_coll} points "
                      f"after the {retry_why} block{_rar_note(_rar)}", flush=True)
        elif next_rs is not None and cfg.steps + total + block >= next_rs:
            # ONE draw per block, at the newest resampling point its span covers (a block of
            # 1500 with --resample-every 500 covers three: 5500, 6000, 6500).  See
            # `_newest_resample_point` for why the old loop's three draws, all labelled with the
            # block's endpoint, were both wasted and misleading.
            used_rs = _newest_resample_point(e_rs, next_rs, cfg.steps + total + block)
            n_covered = (used_rs - next_rs) // e_rs + 1
            resampled = True
            # `rebatch` (train's closure over the model) selects --rar-frac of the points by the
            # residual at the CURRENT parameters; without it this is make_batch, as before.
            _key_rs = jax.random.PRNGKey(cfg.seed + 777 + used_rs)
            if rebatch is not None:
                batch, _rar = rebatch(_key_rs, unflatten(x), weights)
            else:
                batch, _rar = make_batch(_key_rs, cfg), None
            next_rs = used_rs + e_rs
            if verbose:
                extra = ("" if n_covered == 1 else
                         f" ({n_covered} resampling points in this block; the newest is used)")
                print(f"[resample {used_rs}] new collocation sample "
                      f"of {cfg.n_coll} points{extra}{_rar_note(_rar)}", flush=True)
        retry_rs = False
        if reweighted:
            H = jnp.eye(n, dtype=flat0.dtype)
        if b == 0 and maps_start is not None:
            maps_pre, _ = _map_budget()
            rss_pre = _rss_mb()
            print(f"[qn]   entering block 1 (this is where jit_fun compiles): "
                  f"maps={maps_pre}  rss={rss_pre}MB" + _dev_str(), flush=True)
        # the data-before-shape rule: same shapes, new values, no recompilation
        f_before = f
        if merged and (resampled or reweighted) and cfg.qn_like_for_like:
            # THE BLOCK'S OWN START (the default since 2026-12-09).  `f` is the previous block's
            # loss on the PREVIOUS sample; this block ends on the new one.  The old rule
            # (--qn-old-block-rule) compared the two, so sampling noise (a few per cent) discarded
            # the inverse Hessian whenever the descent per block had fallen below it: 7 to 16% of
            # the blocks of every Kerr run of 2026-12-08/09, and with a redraw every block
            # (kerr_a06_r100_rs100_one) three in a row and the stall rule ended the phase.  Here
            # the block's starting loss on ITS OWN sample is the reference, and what decides is
            # the fraction gained (qn_stuck_tol, below).
            f_before = float(fun_vg(x, batch, weights)[0])
        # The objective HANDED TO CRUNCH is jitted, not only the one inside it: Crunch calls
        # `jax.value_and_grad(fun)(x0)` itself, and a plain lambda there leaves that
        # unjitted from its point of view -- which is the 56x and the fragmented allocator
        # that test_qn_phase.py::test_the_objective_handed_to_crunch_is_jitted is about.
        # It was failing on HEAD for exactly this: the inner objective carried @jax.jit,
        # the wrapper did not, so the property the test asserts did not hold.
        opts = {"maxiter": block, "gtol": cfg.qn_gtol,
                                "initial_H": H,
                                # initial_scale engages SSBroyden's tau_k^A: without it the
                                # first step is -grad with H = I, which the Wolfe line search
                                # cannot bracket when the Adam warm-up has left the gradient
                                # large (measured: zero iterations, status 3 "zoom failed").
                                # Later blocks carry a real H, so it is not needed there --
                                # nor after a reweight, where H has been reset to I.  It IS needed again after a FAILED
                                # block: that is the one case where H is known to be
                                # useless (the guard below refuses the failed call's
                                # estimate), so the phase would otherwise retry with the
                                # same I and the same unscaled first step that failed.
                                "update_method": "ssbroyden2",
                                "initial_scale": (b == 0 or reweighted or fail_streak > 0)}
        ident_c = None
        if merged and getattr(cfg, "qn_identity_scale", "one") == "loss":
            # THE FIRST STEP FROM THE IDENTITY, SCALED BY THE LOSS (2026-12-11).  From H = I the
            # first trial step is -g, which lowers the loss by about |g|^2.  In a second stage the
            # parameters act through eps ~ 1e-9, so |g|^2 ~ 1e-30 next to a loss of 1e-14: below
            # the rounding of the loss, the line search sees nothing and either leaves the region
            # where the network is finite or hands back a far worse point (wr_prod_st2_rar,
            # wr_close35_st2_rar, 2026-12-10).  Here H = c I with c = f/|g|^2, so that the first
            # trial step is predicted to lower the loss by the loss itself (the loss is a sum of
            # squares bounded below by 0) -- the same statement at every loss scale and for every
            # scaling of the parameters.  After the first curvature pair the optimizer rescales
            # c I to (y.s/y.y) I as it does for the plain identity (rescale_carried).
            _n = H.shape[0]
            if (abs(float(jnp.trace(H)) - _n) <= 1e-9 * _n
                    and abs(float(jnp.vdot(H, H)) - _n) <= 1e-9 * _n):
                _f0, _g0 = fun_vg(x, batch, weights)
                _f0, _gg = float(_f0), float(jnp.vdot(_g0, _g0))
                if np.isfinite(_f0) and np.isfinite(_gg) and _f0 > 0.0 and _gg > 0.0:
                    ident_c = _f0 / _gg
        if merged:
            mopts = {"maxiter": block, "gtol": cfg.qn_gtol,
                     "initial_H": H if ident_c is None else ident_c * H,
                     "update_method": "ssbroyden2", "initial_scale": opts["initial_scale"],
                     "line_search": getattr(cfg, "qn_linesearch", "armijo"),
                     "alphamin": 1e-15, "max_iter": int(getattr(cfg, "qn_ls_max", 100)),
                     "scale_invariant": bool(getattr(cfg, "qn_scale_invariant", True)),
                     "rescale_carried": bool(getattr(cfg, "qn_rescale_carried", False))
                                        or ident_c is not None,
                     "first_alpha": bool(getattr(cfg, "qn_first_alpha", False)),
                     "noise_guard": bool(getattr(cfg, "qn_noise_guard", False))}
            r = minimize(lambda w, _b=batch, _w=weights: fun(w, _b, _w),
                         lambda w, _b=batch, _w=weights: fun_vg(w, _b, _w), x, mopts)
            # No status in the merged result: its loop leaves early only when |g| <= gtol, and its
            # line searches never fail (Armijo stops at alphamin and takes that step) -- a block
            # that cannot move shows up as a loss that did not fall, which is what the stall rule
            # and the H rule below test.  0 = converged, 1 = the block's iterations ran out.
            # With --qn-noise-guard the loop also leaves when a line search ends within the
            # rounding of the loss and of the gradient (stats['ls_failed']): status 3.  The block
            # is over, not the phase: the next block gets a new sample (retry_rs, when the run
            # resamples) and THIS block's H, which the failed pair never touched.
            ls_failed = bool((getattr(r, "stats", None) or {}).get("ls_failed", False))
            res = types.SimpleNamespace(x=r.x, fun=r.fun, nit=r.nit,
                                        status=3 if ls_failed else (0 if int(r.nit) < block else 1),
                                        hess_inv=r.hess_inv, stats=r.stats,
                                        nfev=int(getattr(r, "nfev", 0)), njev=int(getattr(r, "njev", 0)))
            if not (np.isfinite(float(r.fun)) and bool(jnp.all(jnp.isfinite(r.x)))):
                # A NON-FINITE BLOCK IS REJECTED, not kept.  The strong-Wolfe search may expand a
                # step up to alphamax (1e3) and, where the network overflows, a NaN loss passes
                # every comparison as False and is accepted: qp_nocom_w1 (2026-10-26) went from
                # 1.07e-10 to NaN in block 31 and the phase then carried the NaN state to the end
                # (and the next stage started from it).  Keep the block's starting point, give the
                # next block the identity (initial_scale re-engages through the stall counter), and
                # let the stall rule stop a phase that cannot get past it.
                if verbose:
                    print(f"[qn] block {b + 1}: non-finite result (loss {float(r.fun)}) -- rejected, "
                          f"the block's starting point is kept", flush=True)
                # WHERE it came from: a gradient that is already non-finite at the starting point
                # is a point of the sample (the loss there can still be finite); a finite one
                # means the line search stepped to where the network overflows.  The starting
                # point and the sample are written out, so the block can be replayed.
                _f0, _g0 = fun_vg(x, batch, weights)
                _nbad = int(jnp.sum(~jnp.isfinite(_g0)))
                _dump = os.path.join(cfg.outdir, f"nonfinite_block{b + 1:04d}.npz")
                try:
                    np.savez(_dump, x=np.asarray(x), H_is_identity=bool(jnp.all(H == jnp.eye(n, dtype=H.dtype))),
                             **{f"leaf{i:02d}": np.asarray(v)
                                for i, v in enumerate(jax.tree_util.tree_leaves((batch, weights)))})
                except OSError as err:
                    _dump = f"(not written: {err})"
                if verbose:
                    print(f"[qn]   at that starting point, on this block's sample: loss "
                          f"{float(_f0):.6e}, gradient norm {float(jnp.linalg.norm(_g0)):.3e} with "
                          f"{_nbad} non-finite components of {n}; "
                          + ("the line search left the region where the network is finite"
                             if _nbad == 0 and np.isfinite(float(_f0)) else
                             "the sample itself has a point where the loss or its gradient is "
                             "not finite") + f".  Written to {_dump}", flush=True)
                retry_rs = True
                res = types.SimpleNamespace(x=x, fun=f_before, nit=0, status=1,
                                            hess_inv=jnp.eye(n, dtype=flat0.dtype), stats=r.stats)
            elif (cfg.qn_like_for_like and getattr(cfg, "qn_reject_increase", True)
                  and float(r.fun) > f_before * (1.0 + 1e-9)):
                # A BLOCK THAT ENDS ABOVE ITS OWN START IS REJECTED TOO (2026-12-10).  f_before is
                # this block's starting loss on this block's sample, so this is not sampling
                # noise: the strong-Wolfe search, when it fails, can hand back a trial point with
                # a HIGHER loss, and the block then ends there.  Seen in 1 to 3 blocks of most long
                # runs (gains of -3 to -190, recovered within a block or two) and at the start of
                # second stages, whose gradients are tiny next to the loss: wr_close4_st2_rar
                # rose 2.5e4 times in its first block, kerr_a06_st2_rar 7e6 times in one block (both
                # recovered), wr_prod_st2_rar went from 9e-15 to 9e3 and never came back.  Same
                # treatment as a non-finite block: starting point kept, identity, another sample.
                if verbose:
                    print(f"[qn] block {b + 1}: ended ABOVE its starting loss on the same sample "
                          f"({f_before:.6e} -> {float(r.fun):.6e}) -- rejected, the block's starting "
                          f"point is kept", flush=True)
                retry_rs = True
                res = types.SimpleNamespace(x=x, fun=f_before, nit=0, status=1,
                                            hess_inv=jnp.eye(n, dtype=flat0.dtype), stats=r.stats)
        elif getattr(cfg, "qn_reuse_objective", False):
            # one objective object per (sample, weights): Crunch's static-argument jit cache hits
            # on every later block instead of compiling (and keeping) a new line search
            key = (id(batch), id(weights))
            if reuse[0] != key:
                if reuse[0] is not None:
                    # a new sample or new weights: the executables compiled for the old objective
                    # are never hit again but stay in JAX's caches (~3 GB of host RSS per resample
                    # on Mendieta, m12_ssbw_rho4_reuse); drop them -- everything recompiles once
                    reuse[1] = None
                    jax.clear_caches()
                reuse[0] = key
                reuse[1] = jax.jit(lambda flat, _b=batch, _w=weights: fun(flat, _b, _w))
            r = crunch_bfgs(fun=reuse[1], x0=x, **opts)
            res = types.SimpleNamespace(x=r.x_k, fun=r.f_k, nit=r.k, status=r.status,
                                        hess_inv=r.H_k)
        else:
            res = minimize(jax.jit(lambda flat: fun(flat, batch, weights)), x, args=(),
                           method="BFGS", options=opts)
        if b == 0 and maps_start is not None:
            m, _ = _map_budget()
            # the delta ACROSS the first minimize call: that one call compiles jit_fun and the
            # line search, and on this problem it is the single largest mapping cost there is
            print(f"[qn]   block 1 compiled and ran: maps={m}  "
                  f"(+{(m or 0) - maps_pre} across the first minimize call, which in total "
                  f"took maps {maps_start} -> {m})" + _dev_str(), flush=True)
        x = res.x
        f = float(res.fun)
        total += int(res.nit)
        status = int(res.status)
        qstats = getattr(res, "stats", None)      # merged Crunch's per-call counters (`res` is reused below)
        qn_evals = int(getattr(res, "nfev", 0)) + int(getattr(res, "njev", 0))   # loss and loss+gradient calls
        # A FAILED BLOCK'S HESSIAN IS NOT INFORMATION.  Crunch returns the state unchanged on a
        # failed line search and hands back a hess_inv with it; accepting that estimate is how
        # pq_c100_vac turned ONE bad block into 120.  Every later block then started from the
        # failed call's H, took ZERO iterations and failed again -- the "49 iterations" on 109
        # consecutive lines is the cumulative counter, frozen at 500 Adam + 49.
        if merged:
            # Carry H whenever the block made progress.  (The legacy rule below carries it only on
            # status 0 = converged, so a block that ran out of iterations -- status 1, the normal
            # case -- dropped its H and the next block started again from the unscaled identity:
            # the carried inverse Hessian was in effect never carried.  Kept there for bitwise
            # reproduction of the older runs.)  A block that did not lower the loss starts the
            # next one from the identity, which initial_scale (fail_streak > 0) rescales.
            # `lowered`: below the reference loss; under --qn-like-for-like with --qn-stuck-tol
            # t > 0, below it by more than the fraction t -- a block that moved the loss by 1e-5 of
            # itself in 250 iterations is STUCK, and restarting from the identity is what
            # releases it (kerr_a06_r100_one, blocks 33-35: the old rule did that by accident,
            # because the stuck block's loss on a new sample came out above the previous one).
            _tol = float(cfg.qn_stuck_tol) if cfg.qn_like_for_like else 0.0
            lowered = (f_before - f) > _tol * abs(f_before)
            keep_h = lowered or (ls_failed and next_rs is not None and res.hess_inv is not None
                                 and not retry_rs)
            H = res.hess_inv if keep_h else jnp.eye(n, dtype=flat0.dtype)
            if ls_failed and next_rs is not None and not retry_rs:
                retry_rs, retry_why = True, "rounding-limited"
            gain = (f_before - f) / abs(f_before) if f_before else 0.0
        elif status == 0 and res.hess_inv is not None:
            H = res.hess_inv
        o, parts_b = outer_res(x)
        losses.append(f)
        outers.append(o)
        fp, _ = loss_value_and_parts(x, plateau_batch, weights)
        op, _ = outer_res(x, plateau_batch)
        plosses.append(float(fp))
        pouters.append(float(op))
        write_progress({"step": cfg.steps + total, "loss": f, **parts_b})
        if b == 0 and maps_start is not None:
            # Self-calibrating: the cost depends on the size of the compiled line search, so
            # it is MEASURED on this run's first block rather than assumed.  Said once, before
            # the run wastes an hour dying at block 23 for the fourth time.
            maps_now, _ = _map_budget()
            rss_now, mem_total = _rss_mb(), _mem_total_mb()
            if rss_now is not None and rss_pre is not None and mem_total:
                rss_cost = rss_now - rss_pre
                if rss_cost > 0 and rss_now + rss_cost * (n_blocks - 1) > 0.9 * mem_total:
                    print(f"[qn] WARNING: RSS grew {rss_cost} MB in this block and is "
                          f"{rss_now} MB of {mem_total} MB; the {n_blocks - 1} blocks still "
                          f"planned project to {rss_now + rss_cost * (n_blocks - 1)} MB.",
                          flush=True)
                    print(f"[qn]   The NODE, not the kernel, is what runs out: the mapping "
                          f"budget is a separate limit and may be nowhere near full.  Fewer, "
                          f"larger blocks do not help RSS the way they help maps -- what helps "
                          f"is fewer blocks: a longer Adam phase, or a larger --qn-block with "
                          f"a smaller --lbfgs-steps.", flush=True)
            cost = (maps_now or 0) - maps_start
            if cost > 0:
                room = (maps_limit - maps_now) // cost
                if n_blocks - 1 > room:
                    safe = max(block, -(-int(cfg.lbfgs_steps) // max(1, int(room))))
                    print(f"[qn] WARNING: {cost} address-space regions leaked per block, and "
                          f"{maps_limit - maps_now} of the kernel's {maps_limit} remain: this "
                          f"process has room for ~{room} more blocks of the {n_blocks - 1} "
                          f"planned.", flush=True)
                    print(f"[qn]   It will die of 'LLVM ERROR: Unable to allocate section "
                          f"memory' near block {1 + int(room)}, after ~"
                          f"{int(room) * block} more iterations.  Use --qn-block {safe} or "
                          f"larger: the leak is per BLOCK, not per iteration, so bigger"
                          f" blocks cost nothing.", flush=True)
        if cfg.log_resources:
            # `jit` is the number of compiled executables this objective holds.  It must stay
            # at 1: it is one jitted function called with one shape, so ANY growth means a
            # retrace, and a retrace is a new LLVM module whose section memory is never freed.
            # `maps` is the kernel's mapping count for this process, against vm.max_map_count.
            res = [f"traces={_traces[0]}"]
            try:
                with open("/proc/self/maps") as fh:
                    res.append(f"maps={sum(1 for _ in fh)}")
            except OSError:
                pass
            _r = _rss_mb()
            if _r is not None:
                res.append(f"rss={_r}MB")
            if (d := _dev_str()):
                res.append(d.strip())
            print(f"[qn]   resources: {'  '.join(res)}", flush=True)
        if verbose:
            # The same breakdown the Adam loop prints, for the same reason: a run that stalls
            # has to be attributed to an equation group WHILE it is running.  With `--steps 0`
            # there is no Adam line to carry it, and the only other number here is the total
            # loss, which cannot tell a stuck lambda-equation from a stuck Ricci group -- a run
            # at 6.2e-03 falling 1% per block looks the same whether the cause is the equation,
            # the gauge, or the radial term.  (`outer=` is gone as a separate item because
            # `bc_out + pin` is the same number, and each part is more use than their sum.)
            pins = sum(v for k, v in parts_b.items() if k.startswith("pin_"))
            print(f"[qn] block {b + 1:3d}: {total:5d} iterations, loss {f:.6e}  "
                  f"{_pde_str(parts_b, pde_keys)}  "
                  f"bc_in={sum(v for k, v in parts_b.items() if k.startswith('inner_')):.2e} "
                  f"bc_out={sum(parts_b[k] for k in parts_b if k.startswith('outer_')):.2e}"
                  + (f"  pin={pins:.2e}" if pins else "")
                  + f"  (status {status})"
                  + (f"  [upd {qstats['n_update']} skip {qstats['n_skip']} "
                     f"first {qstats['n_first']}]" if qstats else "")
                  # the accepted steps (median, smallest) and the evaluations they cost: steps far
                  # below 1 in every block mean an over-scaled H; `scale` is the factor H got at
                  # the block's first pair (shown when it is not 1)
                  + (f"  [step {qstats['alpha_med']:.1e} min {qstats['alpha_min']:.1e}"
                     f" ev {qn_evals}"
                     + (f" scale {qstats['first_scale']:.1e}" if qstats.get('first_scale', 1.0) != 1.0 else "")
                     + "]" if qstats and "alpha_med" in qstats else "")
                  # --qn-noise-guard: the pairs kept out of H, the rounding of the gradient over its
                  # norm at the block's start, and whether the block ended on a line search with
                  # nothing left to resolve
                  # (eps_g: the even part of the gradient over a step of 1e-12 |x|; "4 ulp": the
                  # first version's measure, which re-rounds only part of the computation)
                  + (f"  [noise {qstats.get('n_noise', 0)} eps_g/|g| "
                     f"{qstats.get('eps_g', 0.0) / (qstats.get('g_norm0') or float('nan')):.1e}"
                     f" (4 ulp {qstats.get('eps_g_ulp', 0.0) / (qstats.get('g_norm0') or float('nan')):.1e})"
                     f"{', search ended in rounding' if qstats.get('ls_failed') else ''}]"
                     if qstats and getattr(cfg, "qn_noise_guard", False) else "")
                  # the fraction this block gained on its own sample, and what the rule did with it
                  + (f"  [gain {gain:.1e}{'' if lowered else ', restart'}]"
                     if merged and cfg.qn_like_for_like else "")
                  + (f"  [H0 = {ident_c:.1e} I]" if ident_c is not None else ""),
                  flush=True)
        pat = int(cfg.plateau_patience)
        # A PHASE THAT CANNOT MOVE MUST SAY SO AND STOP, and this is NOT gated by
        # `plateau_min_iters`: a stalled phase is not warm-up.  The plateau rule below misses
        # exactly this case -- it needs `total >= plateau_min_iters`, and `total` is the very
        # counter a failed block does not advance (frozen at 49 of 100 for pq_c100_vac), and it
        # asks for a 1% improvement on a best that a no-op block cannot beat.  So count the
        # blocks that failed AND changed nothing, and stop on those.
        fail_streak = fail_streak + 1 if (status != 0 and not (lowered if merged else f < f_before)) else 0
        if fail_streak >= pat:
            stop_reason = "stall"
            stopped_on_stall = True
            print(f"[qn] STOPPING: {fail_streak} consecutive blocks failed the line search "
                  f"(status {status}) and returned the loss unchanged ({f:.6e}) after {total} "
                  f"iterations in total: this phase cannot move from here.", flush=True)
            print(f"[qn]   Look at the block lines above for the group that dominates the loss "
                  f"-- one boundary group far above the others is what a line search cannot "
                  f"bracket.  More Adam before the phase, a larger --qn-block, or relaxing that "
                  f"group's weight are the levers; relaunching identically reproduces this.",
                  flush=True)
            break
        if status == 0:
            stop_reason = "converged"
            break
        # BEST SO FAR, not "better than `pat` blocks ago".  On a FIXED sample a transient rise
        # is not a plateau, and the previous form stopped on the first one: measured on
        # pq_u100_s2_12 the fixed-sample value went 8.38e-06 -> 1.58e-04 while the training
        # loss fell to 4.21e-06, and the run stopped at 14000 of 30000 on that first rise.  A
        # new best resets the counter; only `pat` blocks without one is a plateau.
        # 1% improvement is a new best.  This USED to be cfg.plateau_tol -- the same value that
        # decides the stop -- and the two pull opposite ways: a tolerance large enough to force
        # a plateau is large enough that no block ever beats the best, so best_x stayed None and
        # the restoration could never fire at all.  Verified by a plateau run printing the
        # restoration line for the first time.
        if fp < best_f - 0.01 * abs(best_f):
            best_f, best_at, best_x = fp, len(plosses), x
        if op < best_o - 0.01 * abs(best_o):
            best_o = op
        # `--plateau-min-iters -1` (or any negative) DISABLES the stop.  Before this the only
        # way to run to the cap was to pass a value larger than it -- 30001 for a 30000 run --
        # which is a footgun with the opposite failure: pass 30000 and the run stops one
        # iteration short, at the cap's own edge, looking like a plateau.
        qw = int(getattr(cfg, "plateau_window", 0) or 0)
        if qw > 0 and len(plosses) > qw:
            b_now, b_then = min(plosses), min(plosses[:-qw])
            if b_now > (1.0 - float(cfg.plateau_frac)) * b_then:
                stopped_on_plateau = True
                stop_reason = "plateau"
                if verbose:
                    print(f"[qn] plateaued (window): best fixed-sample loss {b_then:.6e} -> "
                          f"{b_now:.6e} over the last {qw} blocks ({qw * block} iterations), less "
                          f"than {cfg.plateau_frac:g} relative; stopping after {total} iterations",
                          flush=True)
                break
        if (cfg.plateau_min_iters >= 0 and total >= cfg.plateau_min_iters
                and len(plosses) - 1 - best_at > pat):
                stopped_on_plateau = True
                stop_reason = "plateau"
                if verbose:
                    # The rule needs a 1% improvement to count as a new best -- NOT
                    # cfg.plateau_tol, which this message kept claiming long after 293f328
                    # changed it, and whose clause left an unbalanced ")" behind.
                    print(f"[qn] plateaued: no new best for {pat} blocks"
                          f" (best loss {best_f:.6e} at block {best_at}, best outer Robin "
                          f"{best_o:.6e}; a new best needs a 1% improvement); stopping after "
                          f"{total} iterations", flush=True)
                break

    # RESTORE THE BEST FIELD.  A plateau stop otherwise discards the best parameters the run
    # ever found: measured on pq_u100_s2_12, it stopped with a training loss of 4.419711e-06
    # when block 1 had reached 3.986826e-06, and with pin_h_rr 6.53e-06 against 9.64e-07 at the
    # previous stop.  `best_x` is the field that set the fixed-sample best whose absence the
    # plateau rule detected, so it is the field that rule is about.
    # On a plateau stop AND on a stall: both mean the phase could not improve any further, so
    # the best field it saw is the one to keep -- and in the stalled case (pq_c100_vac) the best
    # field and the frozen one are the same, so this is a no-op there.  NOT at the iteration cap,
    # where the restoration is actively wrong: at ratio 200 it kept block 10 (training loss
    # 1.49e-05) over the cap's 7.45e-06.
    # THE ASSIGNMENT WAS MISSING from be0a904 (2026-10-02) to 2026-12-29: that commit added the
    # `stopped_on_plateau` condition and dropped `x = best_x` with the line it replaced, so every
    # plateau stop since printed the line below and returned the LAST field.  Harmless where a
    # run just stops improving; not where it gets worse before the window notices (the second
    # stages at S2 = -1/24 and -1/12 ran 39 and 35 blocks past their best: NOTES, second-stage
    # section, item 18).  tests/test_qn_stall.py holds it now.
    if best_x is not None and (stopped_on_plateau or stopped_on_stall):
        x = best_x
        if verbose:
            print(f"[qn] restored the best field seen (fixed-sample loss {best_f:.6e}); "
                  f"the last block's was {f:.6e}", flush=True)
    state = unflatten(x)
    # The per-block rows already are the trajectory, and the last of them is the final
    # state; `write_progress` has been putting them on disk as they happened.  One row per
    # block replaces the old two-row summary, which is what lets a crashed run's report show
    # where it stopped -- and costs nothing, since `outer_res` was already evaluating the
    # parts the plateau test needs.
    history = list(rows_so_far)
    if verbose:
        print(f"[qn] SSBroyden: loss {losses[0]:.6e} -> {f:.6e} in {total} iterations "
              f"({time.time() - t0:.1f}s, status {status}, "
              f"converged={status == 0}, stopped={b + 1 < n_blocks}, "
              f"stop={stop_reason})", flush=True)
    return state, history, weights


def train(cfg: Config, verbose: bool = True, init_from: str | None = None,
          resume: str | None = None):
    os.makedirs(cfg.outdir, exist_ok=True)
    # The configuration is known before anything is computed, so record it now rather than
    # at the end: `postprocess.sh` refuses a directory without config.json ("not a run
    # directory"), so writing it last meant a run that died anywhere in the quasi-Newton
    # phase -- which has no checkpoint of its own, and with `--steps 0` no ckpt.pkl either --
    # could not be post-processed AT ALL, whatever had survived in it.  Nothing mutates cfg
    # after this point.
    # NEVER clobber the configuration of a run we are resuming into.  This write happens
    # before `build()`, so a launch whose flags are wrong dies AFTER replacing the run's own
    # config with its own -- and every later post-process then rebuilds the model from the
    # wrong architecture and dies too.  Measured: an attempt with an empty $COMMON left
    # `config.json` saying `arch sym, rho in [2.236, 20], R0 = 1, dirichlet_exact, n_coll 4096`
    # while the checkpoint was `axisym_hybrid, rho in [1, 100], R0 = 0.5773, robin, 32768`, and
    # the run's own report, figures and report.json were all produced against the wrong model.
    # The incoming flags still get recorded, under a name post-processing does not read.
    _res = resume if resume is not None else cfg.resume
    _cfg_path = os.path.join(cfg.outdir, "config.json")
    _keep = _res is not None and os.path.exists(_cfg_path)
    with open(os.path.join(cfg.outdir, "config.resume.json" if _keep else "config.json"),
              "w") as fh:
        json.dump(asdict(cfg), fh, indent=2)
    if _keep:
        print(f"[config] resuming: keeping {_cfg_path} and writing these launch flags to "
              f"config.resume.json instead", flush=True)
    if verbose:
        print_config_summary(cfg)
    model, state, exact_fields = build(cfg, init_from)
    # The gradient-norm loop above now iterates the groups the formulation imposes, so this is
    # safe: it was the loop's GROUP_KEYS that raised KeyError: 'compat' when the key was gone.
    from .geometry import apply_config
    apply_config(cfg, derives_gamma=model.derives_gamma)
    if verbose and exact_fields is not None:
        print_reference_summary(cfg, exact_fields)
    loss_fn = lambda st, batch, sc: total_loss(st, batch, cfg, model, exact_fields, pde_scale=sc)

    # Residual-weighted resampling (--rar-frac): every redraw after the first goes through
    # `rebatch`, in both phases.  None when it is off, and then nothing below changes.
    rebatch = None
    if float(getattr(cfg, "rar_frac", 0.0) or 0.0) > 0.0:
        from .losses import pde_point_density
        _density = jax.jit(lambda st, xs, w: pde_point_density(st, xs, cfg, model, w))

        def rebatch(key, st, w):
            return residual_weighted_batch(key, cfg, lambda xs: _density(st, xs, w))

    batch = make_batch(jax.random.PRNGKey(cfg.seed + 1), cfg)
    schedule = optax.cosine_decay_schedule(cfg.lr, max(cfg.steps, 1), alpha=0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    opt_state = opt.init(state)

    weights = default_weights(cfg)
    # The equation groups this formulation actually imposes: three for a metric-only model,
    # where compatibility holds identically, four for the first-order ones.  The loss, the
    # reweighting and the per-block log all read it from here so they cannot disagree.
    pde_keys = equation_keys(model)
    lam_inf_fixed = None if cfg.lam_inf is None else jnp.asarray(cfg.lam_inf)
    loss_fn = lambda st, b, sc, w: total_loss(st, b, cfg, model, exact_fields,
                                              pde_scale=sc, weights=w, lam_inf=lam_inf_fixed)

    @jax.jit
    def step(state, opt_state, batch, sc, w):
        (loss, parts), grads = jax.value_and_grad(loss_fn, has_aux=True)(state, batch, sc, w)
        updates, opt_state = opt.update(grads, opt_state, state)
        state = optax.apply_updates(state, updates)
        return state, opt_state, loss, parts

    @jax.jit
    def group_gradnorms(state, batch):
        def one(k):
            g = jax.grad(lambda st: group_terms(st, batch, cfg, model, exact_fields)[k])(state)
            return optax.global_norm(g)
        # ONLY the groups this formulation imposes have a term to differentiate: for a
        # metric-only model `group_terms` has no `compat`, and a list comprehension over
        # GROUP_KEYS raised KeyError: 'compat' here even though `pde_keys` was already known
        # (measured on `--arch sym_hybrid`, which is the usual run).  The absent groups get 0,
        # which keeps the vector in GROUP_KEYS order -- that is how `_reweighted` indexes it --
        # and 0 is below `reweight_floor`, so the rule leaves those weights alone.
        zero = jnp.zeros(())
        return jnp.stack([one(k) if k in pde_keys else zero for k in GROUP_KEYS])

    history = []
    resume_step = 0
    if resume is None:
        resume = cfg.resume
    # Defaults for a fresh run, and for any checkpoint written before `phase` existed.
    resume_phase, resume_H, resume_loss = "adam", None, None
    resume_adam_stopped = None
    if resume is not None:
        rpath = os.path.join(cfg.outdir, CKPT_NAME) if resume == "auto" else resume
        if not os.path.exists(rpath):
            raise FileNotFoundError(
                f"--resume {resume!r}: no checkpoint found at {rpath}. If the run was "
                f"interrupted before step --ckpt-every, or --ckpt-every was larger than "
                f"--steps, there is nothing to resume from.")
        with open(rpath, "rb") as fh:
            ck = pickle.load(fh)
        state = ck["state"]
        opt_state = ck["opt_state"]
        weights = ck["weights"]
        history = list(ck.get("history", []))
        resume_step = int(ck["step"])
        # Which phase wrote this.  "adam" (or a checkpoint from before this key existed) means
        # the Adam optimiser state is live and the Adam loop continues; "qn" means the
        # quasi-Newton phase had started, so the Adam loop must run zero iterations and the
        # phase is re-entered with its iteration count -- and its Hessian, when it was small
        # enough to carry.
        resume_phase = ck.get("phase", "adam")
        resume_H = ck.get("qn_H")
        resume_adam_stopped = ck.get("adam_stopped_at")
        # Warn rather than silently change the trajectory: the Adam LR schedule and
        # the resampling/reweighting cadences are all functions of the step index.
        prev = ck.get("config", {})
        for key in ("steps", "lr", "resample_every", "reweight_every", "pde_ramp_steps"):
            if key in prev and prev[key] != getattr(cfg, key):
                print(f"[resume] WARNING: {key}={getattr(cfg, key)!r} differs from the "
                      f"checkpoint's {prev[key]!r}; this will not reproduce the original "
                      f"run", flush=True)
        # The SHAPE keys are a refusal, not a warning: arch/width/depth/fourier decide the
        # parameter pytree, so `model.apply` cannot consume the checkpoint at all -- and
        # without this the failure is a Flax ScopeParamShapeError raised from inside the
        # network ("initializer expected (1, 20), existing parameter has shape (3, 20)"),
        # which names neither the flag nor either architecture, and it arrives only after the
        # run has loaded everything.  Measured: an attempt launched with an empty $COMMON fell
        # back to the default `arch = sym` (one input feature) against a checkpoint written by
        # `axisym_hybrid` (three), and died exactly that way.
        _shape_keys = ("arch", "width", "depth", "fourier")
        _bad = {k: (prev.get(k), getattr(cfg, k)) for k in _shape_keys
                if k in prev and prev[k] != getattr(cfg, k)}
        if _bad:
            raise ValueError(
                f"--resume {resume!r}: the checkpoint was written by a different NETWORK. "
                + "; ".join(f"{k}: checkpoint {a!r}, this run {b!r}"
                            for k, (a, b) in _bad.items())
                + "\n  These decide the parameter shapes, so the checkpoint cannot be loaded "
                  "at all.  Pass the flags that built it -- at least"
                  " --arch/--width/--depth/--fourier -- or start a fresh run in a new"
                  " --outdir.  An empty shell variable in the launch command is the usual"
                  " reason this happens.")
        if resume_step >= cfg.steps:
            print(f"[resume] {rpath} is already at step {resume_step} "
                  f"(steps={cfg.steps}); Adam phase complete", flush=True)
        else:
            print(f"[resume] continuing from {rpath} at step {resume_step}", flush=True)
        if resume_phase == "qn":
            # The field IS the result of the quasi-Newton work, so the report needs a loss for
            # it before the phase gets a chance to print a new one -- and `step` cannot supply
            # it, because that needs an Adam optimiser state this checkpoint does not have.
            resume_loss = float(history[-1]["loss"]) if history else None
            carried = ("carrying its inverse Hessian" if resume_H is not None else
                       "without the inverse Hessian, which that phase rebuilds "
                       "(too large to write every block)")
            print(f"[resume] checkpoint is from the QUASI-NEWTON phase at iteration "
                  f"{max(0, resume_step - cfg.steps)}, {carried}", flush=True)
        batch = batch_for_step(cfg, max(resume_step + 1, 1))

    # `resume_loss` is None for a fresh run and for an Adam checkpoint, so this is the same
    # `loss = None` as before in both of those cases.
    loss = resume_loss
    t0 = time.time()
    adam_losses = []
    adam_outers = []
    # 2026-11-11: a resume inside the quasi-Newton phase runs no Adam iterations, so the stop
    # point comes from the checkpoint (report.json said cfg.steps after such resumes)
    adam_stopped = resume_adam_stopped
    for it in range(resume_step + 1, cfg.steps + 1):
        sc = 1.0 if cfg.pde_ramp_steps <= 0 else min(1.0, it / cfg.pde_ramp_steps)
        if cfg.resample_every and it % cfg.resample_every == 1 and it > 1:
            if rebatch is not None:
                batch, _rar = rebatch(jax.random.PRNGKey(cfg.seed + it), state, weights)
                if verbose:
                    print(f"[resample adam {it}] {cfg.n_coll} points{_rar_note(_rar)}", flush=True)
            else:
                batch = make_batch(jax.random.PRNGKey(cfg.seed + it), cfg)
        if _reweight_crosses(cfg, it - 1, it):
            weights = _reweighted(cfg, weights, group_gradnorms(state, batch), it, verbose,
                                  pde_keys)
        state, opt_state, loss, parts = step(state, opt_state, batch, jnp.asarray(sc), weights)
        # the Adam phase stops on the same plateau rule (it is a warm-up, not the workhorse)
        if it % cfg.log_every == 0:
            # both spheres, exactly as the quasi-Newton phase's plateau test does
            cur_outer = boundary_number(parts)
            adam_losses.append(float(loss))
            adam_outers.append(cur_outer)
            aw = int(getattr(cfg, "adam_plateau_window", 0) or 0)
            if aw > 0 and len(adam_losses) > aw:
                b_now, b_then = min(adam_losses), min(adam_losses[:-aw])
                if b_now > (1.0 - float(cfg.adam_plateau_frac)) * b_then:
                    if verbose:
                        print(f"[adam {it:6d}] plateaued (window): best loss {b_then:.6e} -> "
                              f"{b_now:.6e} over the last {aw * cfg.log_every} steps, less than "
                              f"{cfg.adam_plateau_frac:g} relative; going to the quasi-Newton phase",
                              flush=True)
                    adam_stopped = it
                    break
            pat = int(cfg.plateau_patience)
            if (cfg.plateau_min_iters >= 0 and it >= cfg.plateau_min_iters
                    and len(adam_losses) > pat):
                old_f, old_o = adam_losses[-1 - pat], adam_outers[-1 - pat]
                if ((old_f - float(loss)) < cfg.plateau_tol * max(abs(old_f), 1e-300)
                        and (old_o - cur_outer) < cfg.plateau_tol * max(abs(old_o), 1e-300)):
                    if verbose:
                        print(f"[adam {it:6d}] plateaued: loss {old_f:.6e} -> "
                              f"{float(loss):.6e}, outer Robin {old_o:.6e} -> "
                              f"{cur_outer:.6e}; going to the quasi-Newton phase",
                              flush=True)
                    adam_stopped = it
                    break
        if it % cfg.log_every == 0 or it == 1:
            rec = {"step": it, "loss": float(loss),
                   **{k: float(v) for k, v in parts.items()}}
            history.append(rec)
            if verbose:
                # `pin` is its own field rather than folded into bc_out: the pins are values
                # (data), the Robin terms are decay conditions, and when a run goes to the
                # wrong branch it is precisely bc_out that stays at its floor.
                pins = sum((float(v) for k, v in parts.items() if k.startswith("pin_")), 0.0)
                print(f"[adam {it:6d}] loss={float(loss):.4e}  "
                      f"{_pde_str(parts, pde_keys)}  "
                      f"bc_in={float(sum(v for k, v in parts.items() if k.startswith('inner_'))):.2e} "
                      f"bc_out={float(sum(parts[k] for k in parts if k.startswith('outer_'))):.2e}"
                      + (f"  pin={pins:.2e}" if pins else ""),
                      flush=True)
        if int(getattr(cfg, "snapshot_every", 0) or 0) > 0 and it % int(cfg.snapshot_every) == 0:
            write_params(cfg.outdir, state, f"params_it{it:06d}.pkl")
        if cfg.ckpt_every and it % cfg.ckpt_every == 0:
            save_checkpoint(os.path.join(cfg.outdir, CKPT_NAME), state, opt_state,
                            weights, history, it, cfg)
            if verbose:
                print(f"[ckpt  {it:6d}] wrote {os.path.join(cfg.outdir, CKPT_NAME)}",
                      flush=True)

    if loss is None and opt_state is not None:
        # The Adam phase ran zero iterations (--steps 0, or a resume already at the
        # end of the schedule): evaluate once so the report still carries a loss.
        # `opt_state is None` means a `phase == "qn"` checkpoint, whose loss came with it.
        _, _, loss, parts = step(state, opt_state, batch, jnp.asarray(1.0), weights)

    # ------------------------------------------------------------- quasi-Newton
    if resume_phase != "qn":
        # NOT on a quasi-Newton resume: this would overwrite the Adam warm-up's parameters
        # with the field the quasi-Newton phase has since reached, and `params_adam.pkl` is
        # the record of where that warm-up ended.
        write_params(cfg.outdir, state, "params_adam.pkl")

    # for the quasi-Newton checkpoints (not a Config field: not written to config.json)
    object.__setattr__(cfg, "_adam_stopped_at", adam_stopped if adam_stopped is not None else cfg.steps)
    qn_stopped_at = 0
    if cfg.lbfgs_steps > 0:
        batch = make_batch(jax.random.PRNGKey(cfg.seed + 777), cfg)
        qn = None
        if cfg.qn_method == "ssbroyden":
            qn = ssbroyden_phase(state, batch, weights, loss_fn, cfg, verbose,
                                 gradnorms=group_gradnorms, history=history,
                                 pde_keys=pde_keys, start_H=resume_H,
                                 start_total=max(0, resume_step - cfg.steps), rebatch=rebatch)
        elif cfg.qn_method == "dsgnar":
            qn = dsgnar_qn_phase(state, batch, cfg, model, exact_fields, weights, verbose,
                                 start_total=max(0, resume_step - cfg.steps))
        if qn is not None:
            state, qn_history, weights = qn
            history.extend(qn_history)
            loss = qn_history[-1]["loss"]
            qn_stopped_at = qn_history[-1]["step"] - cfg.steps
        else:
            solver = optax.lbfgs(
                learning_rate=1.0, memory_size=20,
                linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps=30, verbose=False))
            lst = solver.init(state)

            @jax.jit
            def lstep(state, lst, batch, w):
                (value, parts), grads = jax.value_and_grad(loss_fn, has_aux=True)(state, batch, 1.0, w)
                updates, lst = solver.update(
                    grads, lst, state, value=value, grad=grads,
                    value_fn=lambda p: loss_fn(p, batch, 1.0, w)[0])
                return optax.apply_updates(state, updates), lst, value, parts

            prev = None
            for it in range(1, cfg.lbfgs_steps + 1):
                # Same cumulative schedule as Adam and SSBroyden.  A reweight changes the
                # objective, so the L-BFGS memory (the last 20 curvature pairs) describes the
                # old one and is dropped; the step length is recomputed from the new gradient.
                if _reweight_crosses(cfg, cfg.steps + it - 1, cfg.steps + it):
                    weights = _reweighted(cfg, weights, group_gradnorms(state, batch),
                                          cfg.steps + it, verbose, pde_keys)
                    lst = solver.init(state)
                state, lst, loss, parts = lstep(state, lst, batch, weights)
                if it % max(cfg.lbfgs_steps // 20, 1) == 0 or it == 1:
                    history.append({"step": cfg.steps + it, "loss": float(loss),
                                    **{k: float(v) for k, v in parts.items()}})
                    if verbose:
                        print(f"[lbfgs {it:5d}] loss={float(loss):.6e}", flush=True)
                cur = float(loss)
                if prev is not None and abs(prev - cur) < 1e-14 * max(1.0, abs(prev)):
                    break
                prev = cur

    wall = time.time() - t0

    # ------------------------------------------------------------- diagnostics
    pf = point_fields(model, state["net"])
    report = {"wall_seconds": wall, "final_loss": float(loss),
              "steps": cfg.steps, "lbfgs_steps": cfg.lbfgs_steps,
              "adam_stopped_at": adam_stopped if adam_stopped is not None else cfg.steps,
              # what the quasi-Newton phase actually was: the stored run info has to say so,
              # otherwise every report reads "Adam + L-BFGS" whatever was used
              "qn_method": cfg.qn_method, "qn_stopped_at": qn_stopped_at,
              "plateau_tol": cfg.plateau_tol, "plateau_patience": cfg.plateau_patience,
              "qn_block": cfg.qn_block}
    report.update(diagnostics.residual_report(pf, cfg))
    report.update(diagnostics.inner_boundary_report(pf, cfg))
    if exact_fields is not None:
        report.update(diagnostics.exact_comparison(pf, exact_fields, cfg))
    if "lam_inf" in state:
        report["lam_inf"] = float(state["lam_inf"])
    # The far-field pins are the one boundary check that looks at VALUES, so the stored run
    # has to say what they came to: a zero outer Robin residual with an unmet pin is exactly
    # the failure mode the pins exist to expose.
    for k, v in outer_pin_terms(pf, batch["outer"], cfg, exact_fields).items():
        report[f"pin_{k}"] = float(v)
    # ... and the radial-derivative equation term, which is otherwise visible only inside the
    # total loss: an interior term, so it belongs next to the residual_report numbers.
    for k, v in pde_radial_terms(pf, batch["coll"], cfg).items():
        report[f"pde_{k}"] = float(v)
    # Multipole coefficients in the ONE form that is comparable across runs: S_lm, the constant
    # in front of Y_lm/rho^(l+1), with no rho factor (multipoles.multipole_constants).  S_10 is
    # the SPURIOUS DIPOLE: the inner data impose S_1 = 0 and a static source has no dipole about
    # its centre of mass, so a nonzero value is an origin/level artifact, not a property of the
    # source.  Stored for lambda - lambda_inf AND for the Geroch-Hansen mass potential
    # P = (1 - lambda)(1 + lambda)/(4 lambda), whose coefficients are the ones that carry the
    # moments; the two agree only to linear order, so they differ from l = 2 on.
    try:
        from .multipoles import multipole_constants as _mconst
        lam_inf_rep = (float(state["lam_inf"]) if "lam_inf" in state
                       else (cfg.lam_inf if cfg.lam_inf is not None else cfg.lam_inf_init))
        factor_rep = float(getattr(cfg, "vtk_physical_inner", 1.0)) / float(cfg.rho_in)
        rhos_rep = [float(cfg.rho_out)]

        class _P:                      # multipole_constants reads only `.lam`
            __slots__ = ("lam",)

            def __init__(self, lam):
                self.lam = lam

        c_lam = _mconst(pf, rhos_rep, lmax=3, lam_inf=lam_inf_rep, factor=factor_rep)
        c_pot = _mconst(lambda q: _P((1.0 - pf(q).lam ** 2) / (4.0 * pf(q).lam)), rhos_rep,
                        lmax=3, lam_inf=0.0, factor=factor_rep)
        for l in range(4):
            report[f"S_l{l}_lambda"] = float(c_lam["S"][(l, 0)][0])
            report[f"S_l{l}_potential"] = float(c_pot["S"][(l, 0)][0])
        report["spurious_dipole_lambda"] = float(c_lam["S"][(1, 0)][0])
        report["spurious_dipole_potential"] = float(c_pot["S"][(1, 0)][0])
    except Exception as exc:                      # diagnostics must never kill a run
        print(f"[multipoles] failed: {exc}", flush=True)
    if cfg.make_figures:
        try:
            from .multipoles import make_figures
            report["figures"] = make_figures(pf, cfg, cfg.outdir, exact_fields=exact_fields)
        except Exception as exc:                      # plotting must never kill a run
            print(f"[figures] failed: {exc}", flush=True)

    # config.json was already written at the top of this function: it is the record the run
    # is identified by, and postprocess.sh refuses a directory without it, so it must not
    # depend on getting this far.  Rewritten here only so that it cannot go stale if some
    # later change starts mutating cfg mid-run.
    with open(os.path.join(cfg.outdir, "config.json"), "w") as fh:
        json.dump(asdict(cfg), fh, indent=2)
    with open(os.path.join(cfg.outdir, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    with open(os.path.join(cfg.outdir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    write_params(cfg.outdir, state)

    if verbose:
        print("\n=== final diagnostics ===")
        for k in sorted(report):
            v = report[k]
            print(f"  {k:28s} {v:.6e}" if isinstance(v, float) else f"  {k:28s} {v}")
    return state, report, history


# ---------------------------------------------------------------------- CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lbfgs-steps", type=int, default=None)
    p.add_argument("--qn-linesearch", choices=("armijo", "wolfe"), default=None,
                   dest="qn_linesearch",
                   help="SSBroyden's line search: Crunch's Armijo backtracking (default) or the "
                        "strong-Wolfe zoom of Crunch's bfgs.py")
    p.add_argument("--qn-reuse-objective", action="store_true", dest="qn_reuse_objective",
                   help="hand Crunch the same objective object across blocks (no per-block "
                        "recompilation, no per-block memory growth); numerically identical")
    p.add_argument("--qn-crunch", choices=("merged", "legacy"), default=None, dest="qn_crunch",
                   help="which Crunch runs SSBroyden: the merged minimize_backtracking.py of "
                        "2026-10-17 (default) or the legacy lax.while_loop one (bitwise older runs)")
    p.add_argument("--qn-scale-invariant", type=int, choices=(0, 1), default=None,
                   dest="qn_scale_invariant",
                   help="merged Crunch: relative curvature guards and rescaled update (default 1)")
    p.add_argument("--qn-rescale-carried", action="store_true", dest="qn_rescale_carried",
                   help="merged Crunch: rescale a carried H by y.s/y.H.y at each block's first pair")
    p.add_argument("--qn-noise-guard", action="store_true", dest="qn_noise_guard",
                   help="merged Crunch: measure the rounding of the loss and of the gradient at the "
                        "start of each block; a pair whose gradient difference is within 10 times "
                        "that rounding does not update the inverse Hessian, and a line search that "
                        "ends with nothing resolvable ends the block (new sample, same H) instead "
                        "of handing its fallback point to the update.  Without it one such pair "
                        "multiplied H by 1e12 .. 1e15 at the end of the second stages "
                        "(Paper/NOTES.md, second-stage section, item 19).  Default off.")
    p.add_argument("--qn-first-alpha", action="store_true", dest="qn_first_alpha",
                   help="merged Crunch: the first update after H is rescaled (identity -> c I, "
                        "carried -> c H) gets the step in units of the rescaled matrix; without "
                        "it the self-scaling multiplies H by about c once more")
    p.add_argument("--shard-coll", action="store_true", dest="shard_coll",
                   help="split the interior collocation points over every visible GPU")
    p.add_argument("--qn-ls-max", type=int, default=None, dest="qn_ls_max",
                   help="merged Crunch: line-search trials per iteration (default 100)")
    p.add_argument("--qn-method", choices=("ssbroyden", "lbfgs", "dsgnar"), default=None,
                   help="quasi-Newton phase: Crunch's SSBroyden (default), optax.lbfgs, or "
                        "DSGNAR -- the doubly-sketched Gauss-Newton method of "
                        "Evolution_try (stationary/dsgnar.py), which minimises the same "
                        "objective in residual-vector form and sees curvature")
    p.add_argument("--dsgnar-steps", type=int, default=None,
                   help="DSGNAR iterations (each rebuilds a sketched Jacobian, so this is the "
                        "budget: default 200)")
    p.add_argument("--dsgnar-sketch", type=int, default=None,
                   help="sketch size s (DSGNAR's cost knob): 0 = round(n_params/3), the "
                        "reference default, which is far too large for this network; use "
                        "128-512. Each iteration costs s batched JVPs and one s x s SVD")
    p.add_argument("--dsgnar-delta0", type=float, default=None,
                   help="initial trust-region radius (default 1)")
    p.add_argument("--dsgnar-omega", type=float, default=None,
                   help="Levenberg-Marquardt regularisation floor (default 1e-8)")
    p.add_argument("--dsgnar-row-chunk", type=int, default=None, dest="dsgnar_row_chunk",
                   help="rows per block in the CountSketch (default 4096; 0 = all rows at once, "
                        "which builds a rows x s x K workspace and dies of OOM at s=128)")
    p.add_argument("--log-every", type=int, default=None, dest="log_every",
                   help="how often the phases print a progress line (default 200).  The DSGNAR "
                        "phase is otherwise silent between its first three step scans and the "
                        "next multiple of this, which reads as a hang: --log-every 25 gives a "
                        "line about every minute")
    p.add_argument("--outer-shells", type=int, default=None, dest="outer_shells",
                   help="impose the outer Robin condition on N spheres (rho_out, rho_out/ratio, "
                        "...) instead of just rho_out; the exact solution satisfies it at every "
                        "radius, and a single sphere can be satisfied in a thin layer while the "
                        "bulk stays wrong")
    p.add_argument("--outer-shell-ratio", type=float, default=None, dest="outer_shell_ratio",
                   help="spacing of that ladder (default 2: rho_out/2, /4, ...)")
    p.add_argument("--outer-shell-fracs", type=str, default=None, dest="outer_shell_fracs",
                   help="explicit ladder as fractions of rho_out, e.g. 1.0,0.9,0.8,0.7 (the measured "
                        "layer sat between rho = 99 and 100, so keep the shells close in); 1.0 is "
                        "the outer sphere itself and is skipped")
    p.add_argument("--robin-lam-lambda", action="store_false", dest="robin_lam_potential",
                   help="impose the scalar outer condition on lambda itself instead of on the "
                        "Geroch-Hansen potential (legacy behaviour; note lambda's l=0 rho^-2 term "
                        "is the physical 2M^2)")
    p.add_argument("--keep-lam-dipole", action="store_false", dest="robin_lam_drop_dipole",
                   help="keep the dipolar power in the scalar kernel (default: dropped, so P's "
                        "dipole must vanish)")
    p.add_argument("--drop-robin-l", action="append", type=int, default=None, dest="drop_robin_l",
                   help="multipole the outer condition must not act on (e.g. 1 for the dipole); "
                        "repeatable, and a diagnostic: that sector is then left free")
    p.add_argument("--pde-radial", action="store_true", dest="pde_radial",
                   help="also penalise the RADIAL DERIVATIVE of each equation group at the "
                        "collocation points, with the same weight as the group (one extra rho "
                        "for dimensions, no compat).  For residuals the loss cannot see the "
                        "variation of between sampled points; see RADIAL_DERIVATIVES.md")
    p.add_argument("--inner-tangential", action="store_true", dest="inner_tangential",
                   help="also penalise rho times the TANGENTIAL gradient of every inner residual "
                        "(an H^1 norm of the data mismatch on the inner sphere), with the same "
                        "weight as the inner group; per-term overrides: --eq-weights "
                        "inner_lam_dtan=..,inner_h_tan_dtan=..")
    p.add_argument("--stage-base", default=None, dest="stage_base",
                   help="a finished run: train a second-stage correction network on top of its "
                        "frozen solution (model.StagedCorrection; the static 3-D network: the older "
                        "model.StagedNet), with the same loss; --width/--depth/"
                        "--fourier set the correction network.  Give the base run's problem flags.")
    p.add_argument("--config-from", default=None, dest="config_from",
                   help="start from the config.json of this finished run instead of the defaults, "
                        "then apply the flags given here.  For a second stage: the problem (data, "
                        "shell, conditions, weights) is then the first stage's own, and only the "
                        "flags of the stage are written out.  Needs --outdir; the run's own "
                        "second-stage fields are not inherited.")
    p.add_argument("--stage-first-scale", type=float, default=None, dest="stage_first_scale",
                   help="second stage (StagedCorrection): the correction network's first-layer "
                        "weights are multiplied by this (default 1; 3 starts it at shorter "
                        "wavelengths than the first stage)")
    p.add_argument("--stage-out-std", type=float, default=None, dest="stage_out_std",
                   help="second stage (StagedCorrection): standard deviation of the correction "
                        "network's last layer at the start (default 0: the stage starts exactly at "
                        "the first stage; 1e-2 is the random start, as a control)")
    p.add_argument("--stage-eps", type=float, default=None, dest="stage_eps",
                   help="scale of the second-stage correction (default 1e-4): about the first "
                        "stage's error, so the correction network's outputs are O(1)")
    p.add_argument("--no-pin-h-robin", action="store_false", dest="pin_h_robin",
                   help="turn OFF the metric's averaged order-1 Robin pin (it is ON by default): "
                        "without it the amplitude of h is nearly unpinned and it drifts")
    p.add_argument("--drop-inner-l", action="append", type=int, default=None, dest="drop_inner_l",
                   help="multipole the INNER datum must not act on (e.g. 1 for the dipole): the "
                        "inner data have no dipole, so this frees the sector there too")
    p.add_argument("--hard-inner-bc", action="store_true", dest="hard_inner_bc",
                   help="impose the inner boundary data by construction (blend the fields with the "
                        "datum at the same direction, weight 1 - rho_in/rho) instead of penalising "
                        "its violation; the inner BC terms of the loss become identically zero")
    p.add_argument("--dsgnar-radius-floor", type=float, default=None, dest="dsgnar_radius_floor",
                   help="floor for the trust region as a fraction of the radius that last produced "
                        "an accepted step (default 1e-3; 0 lets 32 rejections collapse it to "
                        "delta_min and stop the phase early)")
    p.add_argument("--dsgnar-shrink-on-accept", action="store_true", dest="dsgnar_shrink_ok",
                   help="let an ACCEPTED step shrink the trust region as the paper's radius rule "
                        "does (default: never shrink on success; the model's ratio is not "
                        "trustworthy enough here, and the safeguarded length makes a large radius "
                        "safe)")
    p.add_argument("--dsgnar-paper", action="store_true", dest="dsgnar_paper",
                   help="the paper's settings (arXiv:2607.02194, DSGNAR.md section 9): reweighting "
                        "per condition (alpha 0.05), overshoot rejection, no line scan, no "
                        "calibration, the paper's radius rule (no floor, shrink on accept), "
                        "K = 4, targets 0.075/0.5, delta_min 1e-8.  Flags given explicitly win")
    p.add_argument("--dsgnar-reweight", type=float, default=None, dest="dsgnar_reweight_alpha",
                   help="per-condition reweighting exponent inside the DSGNAR phase (paper 0.05; "
                        "0 = off)")
    p.add_argument("--dsgnar-fixed-sketch", action="store_true", dest="dsgnar_fixed_sketch",
                   help="draw the sketch once for the whole phase (paper section 3.2.2)")
    p.add_argument("--dsgnar-reject-overshoot", action="store_true",
                   dest="dsgnar_reject_overshoot",
                   help="reject steps whose ratio overshoots the target by > 0.1 and expand "
                        "the radius (paper section 3.4)")
    p.add_argument("--dsgnar-no-line-scan", action="store_true", dest="dsgnar_no_line_scan",
                   help="evaluate the step once, no 1, 1/2, ... scan (the paper's rule)")
    p.add_argument("--dsgnar-stage1-ratio", type=float, default=None, dest="dsgnar_stage1_ratio")
    p.add_argument("--dsgnar-stage2-ratio", type=float, default=None, dest="dsgnar_stage2_ratio")
    p.add_argument("--dsgnar-delta-min", type=float, default=None, dest="dsgnar_delta_min")
    p.add_argument("--dsgnar-hashes", type=int, default=None, dest="dsgnar_hashes",
                   help="CountSketch hash functions (default 4).  The row sketch's variance "
                        "falls like 1/K and the sketched model's predicted decrease is measured "
                        "noise-limited on this problem")
    p.add_argument("--dsgnar-no-calibrate", action="store_true", dest="dsgnar_no_calibrate",
                   help="do NOT rescale the sketched model's predicted decrease by the median "
                        "measured/predicted ratio over the probes (default: calibrate)")
    p.add_argument("--dsgnar-backtrack", type=float, default=None, dest="dsgnar_backtrack",
                   help="factor for the safeguarded step length: the lifted step is scanned at "
                        "1, f, f^2, ... and the first length that lowers the loss is taken "
                        "(default 0.5)")
    p.add_argument("--dsgnar-backtrack-steps", type=int, default=None,
                   dest="dsgnar_backtrack_steps",
                   help="how many extra fractions to try (default 4: down to 1/16)")
    p.add_argument("--dsgnar-chunk", type=int, default=None, dest="dsgnar_chunk",
                   help="push the sketch tangents through in blocks of this size (0 = all at "
                        "once).  Peak memory is set by this: s=128 all at once needs a 4.78 GiB "
                        "allocation and dies of OOM; chunk=16 fits.  Arithmetic is unchanged")
    p.add_argument("--vtk", action="store_true",
                   help="write VTK files for VisIt when this run is post-processed")
    p.add_argument("--vtk-n-half", type=int, default=None,
                   help="points per half axis of the VTK grid (geometric grading)")
    p.add_argument("--vtk-physical-inner", type=float, default=None,
                   help="inner radius in the coordinates the VTK files are written in")
    p.add_argument("--h-robin-bases", type=str, default=None, dest="h_robin_bases",
                   help="decay powers for --pin-h-robin, e.g. h_rr=3,g2=2.  The defaults were "
                        "measured on the SPHERICAL reference and are an assumption about this "
                        "problem's own multipole expansion; set them to test it")
    p.add_argument("--qn-block", type=int, default=None,
                   help="iterations per quasi-Newton block (the plateau is checked between blocks)")
    p.add_argument("--log-resources", action="store_true", dest="log_resources",
                   help="append jit-cache size and mapped-region count to every "
                        "per-block line, for diagnosing host allocation failures")
    p.add_argument("--plateau-tol", type=float, default=None,
                   help="relative loss improvement below which the run is said to have plateaued")
    p.add_argument("--plateau-min-iters", type=int, default=None,
                   help="never stop before this many iterations, however flat the loss looks; "
                        "a NEGATIVE value disables the plateau stop entirely, which is the only "
                        "way to run to --lbfgs-steps -- passing a value above the cap also "
                        "works, but passing exactly the cap stops one iteration short")
    p.add_argument("--qn-gtol", type=float, default=None,
                   help="quasi-Newton stop on |grad|_2 <= this, an ABSOLUTE test (default 0 = off: the "
                        "plateau rule and the iteration cap decide)")
    p.add_argument("--plateau-window", type=int, default=None, dest="plateau_window",
                   help="quasi-Newton window rule: stop when the best fixed-sample loss fell by less "
                        "than --plateau-frac over the last N blocks (0 = off)")
    p.add_argument("--plateau-frac", type=float, default=None, dest="plateau_frac")
    p.add_argument("--adam-plateau-window", type=int, default=None, dest="adam_plateau_window",
                   help="Adam window rule: stop when the best training loss fell by less than "
                        "--adam-plateau-frac over the last N log_every checks (0 = off)")
    p.add_argument("--adam-plateau-frac", type=float, default=None, dest="adam_plateau_frac")
    p.add_argument("--plateau-patience", type=int, default=None,
                   help="consecutive blocks (Adam: log_every checks) without improvement")
    p.add_argument("--qn-max-H-gb", type=float, default=None, dest="qn_max_H_gb",
                   help="memory cap for SSBroyden's dense inverse Hessian (n_params^2)")
    p.add_argument("--outdir", type=str, default=None)
    p.add_argument("--R0", type=float, default=None)
    p.add_argument("--lam0", type=float, default=None)
    p.add_argument("--rho-out", type=float, default=None)
    p.add_argument("--n-coll", type=int, default=None)
    p.add_argument("--n-bnd", type=int, default=None)
    p.add_argument("--n-bnd-outer", type=int, default=None, dest="n_bnd_outer",
                   help="points on the OUTER sphere; defaults to --n-bnd.  The outer sphere "
                        "carries the Robin conditions and every pin, the inner only the "
                        "imposed data, so the two do not want the same resolution")
    p.add_argument("--resample-every", type=int, default=None)
    p.add_argument("--qn-like-for-like", action="store_true",
                   help="the restart rule, said explicitly (it is the default since 2026-12-09): "
                        "the inverse Hessian is carried between quasi-Newton blocks, and a block "
                        "is judged by its final loss against its STARTING loss on its own sample")
    p.add_argument("--qn-stuck-tol", "--qn-restart-tol", type=float, default=None, dest="qn_stuck_tol",
                   help="the restart rule's tolerance: a block that lowered its loss by less than "
                        "this fraction is stuck, and the next one restarts from the identity "
                        "(default 1e-3; 0 = never restart)")
    p.add_argument("--qn-identity-scale", choices=("one", "loss"), default=None,
                   help="what a quasi-Newton block that starts from the identity starts from: 'one' "
                        "(default) H = I, first trial step -g; 'loss' H = (f/|g|^2) I, first trial "
                        "step predicted to lower the loss by the loss itself.  'loss' is what a "
                        "second stage needs: its gradient is ~1e-15 and a step -g changes the loss "
                        "by less than its rounding")
    p.add_argument("--no-qn-reject-increase", action="store_false", dest="qn_reject_increase", default=None,
                   help="keep a quasi-Newton block that ended ABOVE its own starting loss on its own "
                        "sample (the behaviour up to 2026-12-10).  By default such a block is rejected "
                        "like a non-finite one: starting point kept, identity, another sample.  Not "
                        "applied under --qn-old-block-rule, whose reference loss is another sample's")
    p.add_argument("--qn-old-block-rule", action="store_true",
                   help="the rule of the runs made up to 2026-12-09: a block's final loss against "
                        "the PREVIOUS block's, also across a redraw of the sample, which drops the "
                        "inverse Hessian on sampling noise (Paper/notes/block_rule_report.md)")
    p.add_argument("--rar-frac", type=float, default=None, dest="rar_frac",
                   help="residual-weighted resampling: this fraction of the collocation points of "
                        "every redraw after the first is selected from a pool of base-distributed "
                        "points with probability ~ d/<d> + 1, d the point's contribution to the "
                        "interior loss (default 0 = off).  With --resample-every N below --qn-block "
                        "only one draw per block is made: lower --qn-block to N too")
    p.add_argument("--rar-pool", type=int, default=None, dest="rar_pool",
                   help="pool size for --rar-frac, in units of the number of selected points "
                        "(default 4)")
    p.add_argument("--lam-inference", type=float, default=None, dest="lam_inf")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--depth", type=int, default=None)
    p.add_argument("--fourier", type=int, default=None)
    p.add_argument("--outer-bc", type=str, default=None)
    p.add_argument("--rho-in", type=float, default=None)
    p.add_argument("--lam-inf", type=float, default=None)
    p.add_argument("--lam-inf-init", type=float, default=None)
    p.add_argument("--robin-exps", type=str, default=None)
    p.add_argument("--robin-order", type=int, default=None)
    p.add_argument("--robin-orders", type=str, default=None,
                   help="per-field orders, e.g. h=4,G=1,lam=4")
    p.add_argument("--no-robin-G", action="store_true")
    p.add_argument("--pin-lam", action="store_true",
                   help="pin the spherical MEAN of lambda at rho_out to the exact "
                        "reference's value there (the monopole, i.e. the branch); the "
                        "l >= 1 content stays free for the Robin conditions")
    p.add_argument("--pin-lam-potential", action="store_true", dest="pin_lam_potential",
                   help="with --pin-lam-robin: pin <(rho d_rho + 1)(P - P_inf)> on the GH potential "
                        "P = (1-lam^2)/(4 lam) instead of on lam, which the exact solution "
                        "satisfies (the lam form costs 4.3e-7 on it at rho_out = 100)")
    p.add_argument("--dsgnar-cycles", type=int, default=None, dest="dsgnar_cycles",
                   help="restart DSGNAR this many times, each on a fresh sample with a fresh "
                        "trust region, from the previous cycle's parameters")
    p.add_argument("--dsgnar-cycle-steps", type=int, default=None, dest="dsgnar_cycle_steps",
                   help="iterations per cycle (default: --dsgnar-steps)")
    p.add_argument("--no-pin-lam", action="store_true", dest="no_pin_lam",
                   help="no averaged outer pin on lambda or P (overrides --pin-lam-robin / "
                        "--pin-lam-potential; for ablations)")
    p.add_argument("--pin-lam-robin", action="store_true", dest="pin_lam_robin",
                   help="pin the same monopole through the ORDER-1 ROBIN COMBINATION "
                        "instead of its value: rho d_rho <lam> + (<lam> - lam_inf) = 0, the "
                        "mean of the pointwise --robin-orders lam=1 condition.  Needs lam_inf "
                        "and NO reference, so unlike --pin-lam it works on a run whose inner "
                        "data are angular (S1/S2), where no spherical solution exists to pin "
                        "against")
    p.add_argument("--pin-h-tan", action="store_true", dest="pin_h_tan",
                   help="pin the tangential metric at rho_out to the reference's, angle "
                        "by angle (the areal-radius content)")
    p.add_argument("--pin-h-rr", action="store_true", dest="pin_h_rr",
                   help="pin h_rr at rho_out as well (the radial gauge component)")
    p.add_argument("--pin-h-robin", action="store_true", dest="pin_h_robin",
                   help="pin the AVERAGED Robin condition for the metric, instead of the "
                        "value pins above: rho d_rho <h_rr> + 3(<h_rr>-1) = 0 and "
                        "rho d_rho <g2> + 2(<g2>-1) = 0, order 1 at each quantity's own "
                        "leading decay power (measured 3 and 2; NOT the pointwise condition's "
                        "base 2).  Needs lam_inf and NO reference.  The means are what is "
                        "pinned -- the pointwise order-3 condition is untouched and is what "
                        "constrains the angular content")
    p.add_argument("--pin-far", action="store_true",
                   help="all three far-field pins (lam mean, h_tan, h_rr)")
    p.add_argument("--w-pin", type=float, default=None,
                   help="weight of the far-field pin group (independent of --w-outer)")
    p.add_argument("--w-lam-eq-radial", type=float, default=None, dest="w_lam_eq_radial",
                   help="weight of the rho-scaled RADIAL DERIVATIVE of the lambda equation "
                        "(0, the default, drops the term and its cost entirely).  The "
                        "lambda-equation is second order, so without this the loss never "
                        "sees lambda''', which is where the order-3 Robin condition can hide "
                        "a wrong far-field level")
    p.add_argument("--inner-radius", type=float, default=None)
    p.add_argument("--lam-bc-S1", type=float, default=None, dest="lam_bc_S1")
    p.add_argument("--lam-bc-S2", type=float, default=None, dest="lam_bc_S2")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--no-inner-h-rr", action="store_true")
    p.add_argument("--ref-solution", action="store_true")
    p.add_argument("--decay-feature", action="store_true")
    p.add_argument("--robin-source", action="store_true")
    p.add_argument("--no-robin-source", action="store_true",
                   help="drop the manufactured Robin source, so the outer condition imposes "
                        "DECAY instead of matching the exact operator.  The loss then has no "
                        "zero whenever the exact solution violates that condition at rho_out "
                        "(it does by 6.3e-02 in lambda for the closest Weyl shell), so this is "
                        "the honest no-exact-solution-available case, not a converged one")
    p.add_argument("--ref-asymptotic", type=float, default=None,
                   help="build the diagnostic reference with this asymptotic lambda")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--snapshot-every", type=int, default=None, dest="snapshot_every",
                   help="also keep params_it<N>.pkl every N iterations (0 = off)")
    p.add_argument("--ckpt-every", type=int, default=None, dest="ckpt_every",
                   help="write a resumable checkpoint every N Adam steps (0 = off)")
    p.add_argument("--resume", type=str, default=None,
                   help="checkpoint to continue from, or 'auto' for <outdir>/ckpt.pkl")
    p.add_argument("--pde-ramp-steps", type=int, default=None)
    p.add_argument("--arch", type=str, default=None)
    p.add_argument("--radial", type=str, default=None,
                   help="radial sampling law: 'log' (default), 'uniform', 'volume' "
                        "(rho^3 uniform: equally dense per unit volume, ~0.19 of 27768 points "
                        "inside rho = 2 at a shell ratio of 100) or 'hybrid' "
                        "(--radial-log-frac of the points log, the rest in volume)")
    p.add_argument("--radial-log-frac", type=float, default=None, dest="radial_log_frac",
                   help="fraction of the collocation points drawn log-uniformly when "
                        "--radial hybrid (default 0.5); the rest are uniform in volume")
    p.add_argument("--axis-floor", type=float, default=None, dest="axis_floor",
                   help="no collocation point closer to the symmetry axis than sin(polar angle) = "
                        "this (points drawn inside the cone are moved onto it); for the cylindrical "
                        "gauge, whose residual grows like 1/rho_cyl next to the axis.  Default 0")
    p.add_argument("--scale-ref", type=float, default=None)
    p.add_argument("--scale-ref-rho-in", action="store_true")
    p.add_argument("--scale-exps", type=str, default=None)
    p.add_argument("--ricci-form", type=str, default=None, dest="ricci_form",
                   choices=("full", "harmonic", "harmonic_direct"),
                   help="'harmonic': the DeTurck reduction R_ij - nabla_(i xi_j), xi = h^ab Gamma_ab "
                        "(elliptic; equal to full Ricci where the gauge holds)")
    p.add_argument("--com-pin", type=str, default=None, dest="com_pin",
                   help="RADII: impose the centre-of-mass gauge d = 0 (the conserved dipole flux, "
                        "COM_GAUGE.md 4b) on the spheres of these chart radii, e.g. 1,2,5,20")
    p.add_argument("--w-com", type=float, default=None, dest="w_com")
    p.add_argument("--rot-pin", type=str, default=None, dest="rot_pin",
                   help="RADII: impose the rotation gauge r = 0 (the conserved flux of the asymptotic "
                        "rotations, losses.rot_flux) on the spheres of these chart radii")
    p.add_argument("--w-rot", type=float, default=None, dest="w_rot")
    p.add_argument("--lam-bc-axis", type=str, default=None, dest="lam_bc_axis",
                   help="axis of the S1/S2 inner data as a vector ax,ay,az (default z)")
    p.add_argument("--z-reflect", action="store_true", dest="z_reflect",
                   help="axisym_hybrid: impose z -> -z reflection symmetry by construction (for "
                        "S1 = 0 data), so the network cannot carry odd-l content")
    p.add_argument("--far-weight", type=str, default=None, dest="far_weight",
                   help="RHO_C[,Q]: loss weight 1 + (rho/rho_c)^Q on the interior equations, on top "
                        "of --scale-exps (Q default 4); keeps the inner equations at their "
                        "dimensionless weight while weighting the far field like rho^Q")
    p.add_argument("--reweight-every", type=int, default=None)
    p.add_argument("--reweight-band", type=float, default=None,
                   help="how far a PDE weight may drift from its configured value")
    p.add_argument("--w-outer", type=float, default=None)
    p.add_argument("--ricci-lam-source", type=float, default=None, dest="ricci_lam_source",
                   help="0 removes lambda's source from the Ricci equation, leaving Ricci = 0 "
                        "with the lambda equation and data untouched")
    p.add_argument("--lam-eq-form", type=str, default=None, choices=("lambda", "log"),
                   help="which lambda equation to impose: 'lambda' (default) is "
                        "Delta_h lam - |d lam|^2/lam, 'log' is the same equation written for "
                        "phi = log lam, i.e. Delta_h phi.  Same zeros, different loss: the "
                        "'lambda' residual is homogeneous in lam, so lam -> 0 makes it vanish, "
                        "while the 'log' form divides by lam and charges for that collapse")
    p.add_argument("--relative-terms", action="store_true", dest="relative_terms",
                   help="divide each group's residual by the sum of the absolute values of the "
                        "terms it is made of: dimensionless, in [-1, 1], no rho^d weight applied "
                        "(the exponents are ignored in this mode), and a residual that is small "
                        "only because its terms are small is charged at its true relative size")
    p.add_argument("--eq-weights", type=str, default=None,
                   help="per-equation loss weights, e.g. compat=0,ricci=0,gauge=0,lam_eq=1.  "
                        "The metric equations have no other switch: they are set in problem.py "
                        "and adjusted only by the reweighting, so an experiment that needs the "
                        "metric undriven could not be expressed before this flag.")
    p.add_argument("--w-inner", type=float, default=None)
    p.add_argument("--inner-bc", type=str, default=None, choices=("spherical", "reference"),
                   help="inner data: the round sphere + polynomial lambda, or the exact "
                        "reference (for a manufactured run whose solution is neither)")
    p.add_argument("--gauge-source", type=str, default=None,
                   choices=("none", "cylindrical", "weighted"),
                   help="harmonic gauge, or the cylindrical source a chart adapted to an "
                        "axisymmetric solution carries (built from the candidate's metric), or "
                        "(stationary) the weighted gauge div(a grad x^i) = 0, a = 1 + psi^2/V^2")
    p.add_argument("--kerr", action="store_true",
                   help="the STATIONARY system with Kerr as the exact solution (stationary/kerr.py): "
                        "implies --ref-solution --robin-source --inner-bc reference --outer-bc robin "
                        "--lam-inf 1 and an axisymmetric network with the twist potential psi")
    p.add_argument("--mn-beta", type=float, default=None, dest="mn_beta",
                   help="Manko-Novikov instead of Kerr (implies --kerr): Kerr (--kerr-M, --kerr-a) plus "
                        "the quadrupole parameter beta, in the Weyl-Papapetrou chart with "
                        "--gauge-source cylindrical (stationary/manko_novikov.py)")
    p.add_argument("--kerr-M", type=float, default=None, dest="kerr_M",
                   help="Kerr mass in CHART units (M_phys / rho_in_phys for rho_in = 1)")
    p.add_argument("--kerr-a", type=float, default=None, dest="kerr_a",
                   help="Kerr spin parameter a = J/M in CHART units")
    p.add_argument("--weyl", action="store_true",
                   help="manufactured run on the Weyl two-black-hole reference; implies "
                        "--inner-bc reference --gauge-source cylindrical --outer-bc robin "
                        "--robin-source --ref-solution, and a rho_in that clears the rods")
    p.add_argument("--weyl-half-length", type=float, default=None, dest="weyl_half_length",
                   help="mass of the upper black hole (the rod length is twice it)")
    p.add_argument("--weyl-half-length-b", type=float, default=None,
                   dest="weyl_half_length_b",
                   help="mass of the lower black hole; omit for equal masses.  Unequal "
                        "masses break z -> -z: the fields gain a dipole, the equations do "
                        "not change")
    p.add_argument("--weyl-half-gap", type=float, default=None, dest="weyl_half_gap")
    p.add_argument("--weyl-n-quad", type=int, default=None, dest="weyl_n_quad")
    p.add_argument("--weyl-rotate-deg", "--rotate-deg", type=float, default=None, dest="weyl_rotate_deg",
                   help="rotate the configuration by this angle in the z-x plane (about +y). "
                        "The inner data and the gauge source rotate with it, and the solution "
                        "loses every symmetry, so this needs the 3-D ansatz (--weyl picks it)")
    # --no-pin-h-robin and --pin-h-robin share a destination, whose default was True: the "on"
    # branch below then ran on every call.  None = neither given, the config's value stands.
    p.set_defaults(pin_h_robin=None)
    a = p.parse_args(argv)
    cfg = Config()
    if getattr(a, "config_from", None):
        if a.outdir is None:
            raise SystemExit("--config-from needs --outdir (it would write into the run it copies)")
        with open(os.path.join(_stage_base_dir(a.config_from), "config.json")) as fh:
            cfg = Config(**json.load(fh))
        _d = Config()
        cfg.stage_base, cfg.stage_eps = None, _d.stage_eps
        cfg.init_from, cfg.resume = None, None      # the copied run's own start is not this run's
        cfg.stage_first_scale, cfg.stage_out_std = _d.stage_first_scale, _d.stage_out_std
        print(f"[config] from {a.config_from}/config.json; the flags given here override it",
              flush=True)
    if a.steps is not None:
        cfg.steps = a.steps
    if a.lbfgs_steps is not None:
        cfg.lbfgs_steps = a.lbfgs_steps
    if a.qn_method is not None:
        cfg.qn_method = a.qn_method
    if getattr(a, "dsgnar_paper", False):
        # the preset first, so that any flag given explicitly below overrides it
        cfg.dsgnar_reweight_alpha = 0.05
        cfg.dsgnar_reject_overshoot = True
        cfg.dsgnar_line_scan = False
        cfg.dsgnar_calibrate = False
        cfg.dsgnar_grow_on_accept = False
        cfg.dsgnar_radius_floor = 0.0
        cfg.dsgnar_hashes = 4
        cfg.dsgnar_stage1_ratio = 0.075
        cfg.dsgnar_stage2_ratio = 0.5
        cfg.dsgnar_delta_min = 1.0e-8
    if a.dsgnar_reweight_alpha is not None:
        cfg.dsgnar_reweight_alpha = a.dsgnar_reweight_alpha
    if a.dsgnar_fixed_sketch:
        cfg.dsgnar_fixed_sketch = True
    if a.dsgnar_reject_overshoot:
        cfg.dsgnar_reject_overshoot = True
    if a.dsgnar_no_line_scan:
        cfg.dsgnar_line_scan = False
    if a.dsgnar_stage1_ratio is not None:
        cfg.dsgnar_stage1_ratio = a.dsgnar_stage1_ratio
    if a.dsgnar_stage2_ratio is not None:
        cfg.dsgnar_stage2_ratio = a.dsgnar_stage2_ratio
    if a.dsgnar_delta_min is not None:
        cfg.dsgnar_delta_min = a.dsgnar_delta_min
    if a.dsgnar_steps is not None:
        cfg.dsgnar_steps = a.dsgnar_steps
    if a.dsgnar_sketch is not None:
        cfg.dsgnar_sketch = a.dsgnar_sketch
    if a.dsgnar_delta0 is not None:
        cfg.dsgnar_delta0 = a.dsgnar_delta0
    if a.dsgnar_omega is not None:
        cfg.dsgnar_omega = a.dsgnar_omega
    if a.dsgnar_chunk is not None:
        cfg.dsgnar_chunk = a.dsgnar_chunk
    if a.log_every is not None:
        cfg.log_every = int(a.log_every)
    if getattr(a, "pde_radial", False):
        cfg.pde_radial = True
    if getattr(a, "inner_tangential", False):
        cfg.inner_tangential = True
    if getattr(a, "stage_base", None):
        cfg.stage_base = a.stage_base
    if getattr(a, "stage_eps", None) is not None:
        cfg.stage_eps = a.stage_eps
    if getattr(a, "stage_first_scale", None) is not None:
        cfg.stage_first_scale = a.stage_first_scale
    if getattr(a, "stage_out_std", None) is not None:
        cfg.stage_out_std = a.stage_out_std
    if getattr(a, "pin_h_robin", None) is False:
        cfg.pin_h_robin = False
    if a.outer_shells is not None:
        cfg.outer_shells = int(a.outer_shells)
    if a.outer_shell_ratio is not None:
        cfg.outer_shell_ratio = float(a.outer_shell_ratio)
    if a.outer_shell_fracs:
        cfg.outer_shell_fracs = tuple(float(x) for x in a.outer_shell_fracs.replace(",", " ").split())
    if getattr(a, "robin_lam_potential", True) is False:
        cfg.robin_lam_potential = False
    if getattr(a, "robin_lam_drop_dipole", True) is False:
        cfg.robin_lam_drop_dipole = False
    if a.drop_inner_l:
        cfg.drop_inner_ls = tuple(int(l) for l in a.drop_inner_l)
    if a.drop_robin_l:
        cfg.drop_robin_ls = tuple(int(l) for l in a.drop_robin_l)
    if a.hard_inner_bc:
        cfg.hard_inner_bc = True
    if a.dsgnar_radius_floor is not None:
        cfg.dsgnar_radius_floor = a.dsgnar_radius_floor
    if a.dsgnar_shrink_ok:
        cfg.dsgnar_grow_on_accept = False
    if a.dsgnar_hashes is not None:
        cfg.dsgnar_hashes = a.dsgnar_hashes
    if a.dsgnar_no_calibrate:
        cfg.dsgnar_calibrate = False
    if a.dsgnar_backtrack is not None:
        cfg.dsgnar_backtrack = a.dsgnar_backtrack
    if a.dsgnar_backtrack_steps is not None:
        cfg.dsgnar_backtrack_steps = a.dsgnar_backtrack_steps
    if a.dsgnar_row_chunk is not None:
        cfg.dsgnar_row_chunk = a.dsgnar_row_chunk
    if a.qn_max_H_gb is not None:
        cfg.qn_max_H_gb = a.qn_max_H_gb
    if a.qn_block is not None:
        cfg.qn_block = a.qn_block
    if a.vtk:
        cfg.make_vtk = True
    if a.vtk_n_half is not None:
        cfg.vtk_n_half = a.vtk_n_half
    if a.vtk_physical_inner is not None:
        cfg.vtk_physical_inner = a.vtk_physical_inner
    if a.plateau_tol is not None:
        cfg.plateau_tol = a.plateau_tol
    if a.plateau_patience is not None:
        cfg.plateau_patience = a.plateau_patience
    for k in ("plateau_window", "plateau_frac", "adam_plateau_window", "adam_plateau_frac"):
        if getattr(a, k, None) is not None:
            setattr(cfg, k, type(getattr(cfg, k))(getattr(a, k)))
    if a.plateau_min_iters is not None:
        cfg.plateau_min_iters = a.plateau_min_iters
    if a.qn_gtol is not None:
        cfg.qn_gtol = a.qn_gtol
    if a.outdir is not None:
        cfg.outdir = a.outdir
    if a.R0 is not None:
        cfg.R0 = a.R0
    if a.lam0 is not None:
        # an explicit lambda_0 wins over the derived k = 1 value: say so, or the final
        # __post_init__() would recompute it
        cfg.lam0 = a.lam0
        cfg.lam0_auto = False
    if a.rho_out is not None:
        cfg.rho_out = a.rho_out
    if a.n_coll is not None:
        cfg.n_coll = a.n_coll
    if a.n_bnd is not None:
        cfg.n_bnd = a.n_bnd
    if a.n_bnd_outer is not None:
        cfg.n_bnd_outer = int(a.n_bnd_outer)
    if a.width is not None:
        cfg.width = a.width
    if a.depth is not None:
        cfg.depth = a.depth
    if a.fourier is not None:
        cfg.fourier = a.fourier
    if a.outer_bc is not None:
        cfg.outer_bc = a.outer_bc
    if a.rho_in is not None:
        cfg.rho_in = float(a.rho_in)
    if a.lam_inf is not None:
        cfg.lam_inf = float(a.lam_inf)
    if a.lam_inf_init is not None:
        cfg.lam_inf_init = float(a.lam_inf_init)
    if a.robin_order is not None:
        cfg.robin_order = a.robin_order
    if a.robin_orders is not None:
        cfg.robin_orders = {k: int(v) for k, v in
                            (kv.split("=") for kv in a.robin_orders.split(","))}
    if a.no_robin_G:
        cfg.robin_include_G = False
    if a.inner_radius is not None:
        cfg.inner_radius = a.inner_radius
    if a.lam_bc_S1 is not None:
        cfg.lam_bc_S1 = a.lam_bc_S1
    if a.lam_bc_S2 is not None:
        cfg.lam_bc_S2 = a.lam_bc_S2
    if a.no_figures:
        cfg.make_figures = False
    if a.robin_exps is not None:
        vals = [float(v) for v in a.robin_exps.split(",")]
        cfg.robin_exps = dict(zip(["h", "G", "lam"], vals))
    if a.pin_far:
        cfg.pin_lam = cfg.pin_h_tan = cfg.pin_h_rr = True
    if a.pin_lam:
        cfg.pin_lam = True
    if a.pin_lam_robin:
        cfg.pin_lam_robin = True
    if a.pin_lam_potential:
        cfg.pin_lam_potential = True
    if getattr(a, "no_pin_lam", False):
        cfg.pin_lam_robin = False
        cfg.pin_lam_potential = False
    if a.dsgnar_cycles is not None:
        cfg.dsgnar_cycles = a.dsgnar_cycles
    if a.dsgnar_cycle_steps is not None:
        cfg.dsgnar_cycle_steps = a.dsgnar_cycle_steps
    if a.pin_h_tan:
        cfg.pin_h_tan = True
    if a.pin_h_rr:
        cfg.pin_h_rr = True
    if a.pin_h_robin:
        cfg.pin_h_robin = True
    if a.h_robin_bases is not None:
        cfg.h_robin_bases = {k: float(v) for k, v in
                             (kv.split("=") for kv in a.h_robin_bases.split(","))}
    if a.log_resources:
        cfg.log_resources = True
    if a.w_pin is not None:
        cfg.w_pin = float(a.w_pin)
    if a.w_lam_eq_radial is not None:
        cfg.w_lam_eq_radial = float(a.w_lam_eq_radial)
    if a.seed is not None:
        cfg.seed = a.seed
    if getattr(a, "init_from", None) is not None:
        cfg.init_from = a.init_from
    if getattr(a, "snapshot_every", None) is not None:
        cfg.snapshot_every = int(a.snapshot_every)
    if getattr(a, "ckpt_every", None) is not None:
        cfg.ckpt_every = a.ckpt_every
    if getattr(a, "resume", None) is not None:
        cfg.resume = a.resume
    if a.pde_ramp_steps is not None:
        cfg.pde_ramp_steps = a.pde_ramp_steps
    if a.arch is not None:
        cfg.arch = a.arch
    if a.reweight_every is not None:
        cfg.reweight_every = a.reweight_every
    if a.eq_weights is not None:
        try:
            # UPDATE, not replace: `--eq-weights inner_h=0` must leave the four equation
            # weights alone.  Replacing them removed compat/ricci/gauge/lam_eq, and
            # default_weights indexes them directly, so the run died with KeyError -- which the
            # first test missed only because it happened to pass all four keys.
            cfg.eq_weights.update({k: float(v) for k, v in
                                   (kv.split("=") for kv in a.eq_weights.split(","))})
        except ValueError as exc:
            raise SystemExit(f"--eq-weights must be key=value pairs separated by commas, "
                             f"e.g. ricci=0,lam_eq=1 (got {a.eq_weights!r})") from exc
    if a.ricci_lam_source is not None:
        cfg.ricci_lam_source = a.ricci_lam_source
    if a.lam_eq_form is not None:
        cfg.lam_eq_form = a.lam_eq_form
    if a.relative_terms:
        cfg.relative_terms = True
    if a.qn_like_for_like:
        cfg.qn_like_for_like = True
    if a.qn_old_block_rule:
        if a.qn_like_for_like:
            raise SystemExit("--qn-old-block-rule and --qn-like-for-like contradict each other")
        cfg.qn_like_for_like = False
    if a.qn_stuck_tol is not None:
        cfg.qn_stuck_tol = a.qn_stuck_tol
    if a.qn_reject_increase is not None:
        cfg.qn_reject_increase = bool(a.qn_reject_increase)
    if a.qn_identity_scale is not None:
        cfg.qn_identity_scale = a.qn_identity_scale
    if a.rar_frac is not None:
        cfg.rar_frac = a.rar_frac
    if a.rar_pool is not None:
        cfg.rar_pool = a.rar_pool
    if a.resample_every is not None:
        # This was MISSING: the flag existed, the Config field existed, and nothing ever set
        # one from the other -- so --resample-every was inert in BOTH phases, and the Adam
        # phase's resampling never fired either.
        cfg.resample_every = a.resample_every
    if a.reweight_band is not None:
        cfg.reweight_band = a.reweight_band
    if a.scale_ref is not None:
        cfg.scale_ref = a.scale_ref
    if a.far_weight is not None:
        v = [float(x) for x in a.far_weight.split(",")]
        cfg.far_weight = (v[0], v[1] if len(v) > 1 else 4.0)
    if a.scale_exps is not None:
        vals = [float(v) for v in a.scale_exps.split(",")]
        cfg.scale_exps = dict(zip(["compat", "ricci", "gauge", "lam_eq"], vals))
    if a.radial is not None:
        cfg.radial = a.radial
    if a.radial_log_frac is not None:
        cfg.radial_log_frac = float(a.radial_log_frac)
    if a.axis_floor is not None:
        cfg.axis_floor = float(a.axis_floor)
    if a.w_outer is not None:
        cfg.w_outer = a.w_outer
    if a.w_inner is not None:
        cfg.w_inner = a.w_inner
    if a.no_inner_h_rr:
        cfg.inner_h_rr = None
    if a.ref_solution:
        cfg.ref_solution = True
    if a.decay_feature:
        cfg.decay_feature = True
    if a.z_reflect:
        cfg.z_reflect = True
    if a.lam_bc_axis:
        cfg.lam_bc_axis = tuple(float(v) for v in a.lam_bc_axis.split(","))
    if a.ricci_form:
        cfg.ricci_form = a.ricci_form
    if a.qn_linesearch:
        cfg.qn_linesearch = a.qn_linesearch
    if a.qn_reuse_objective:
        cfg.qn_reuse_objective = True
    if a.qn_crunch:
        cfg.qn_crunch = a.qn_crunch
    if a.qn_scale_invariant is not None:
        cfg.qn_scale_invariant = bool(a.qn_scale_invariant)
    if a.qn_rescale_carried:
        cfg.qn_rescale_carried = True
    if a.qn_first_alpha:
        cfg.qn_first_alpha = True
    if a.qn_noise_guard:
        cfg.qn_noise_guard = True
    if a.qn_ls_max is not None:
        cfg.qn_ls_max = a.qn_ls_max
    if a.shard_coll:
        cfg.shard_coll = True
    if a.com_pin:
        cfg.com_radii = tuple(float(v) for v in a.com_pin.split(","))
    if a.w_com is not None:
        cfg.w_com = a.w_com
    if getattr(a, "rot_pin", None):
        cfg.rot_radii = tuple(float(v) for v in a.rot_pin.split(","))
    if getattr(a, "w_rot", None) is not None:
        cfg.w_rot = a.w_rot
    if a.robin_source:
        cfg.robin_source = True
    if a.ref_asymptotic is not None:
        cfg.ref_asymptotic = a.ref_asymptotic
    if a.inner_bc is not None:
        cfg.inner_bc = a.inner_bc
    if a.gauge_source is not None:
        cfg.gauge_source = a.gauge_source
    if a.weyl_half_length is not None:
        cfg.weyl_half_length = float(a.weyl_half_length)
    if a.weyl_half_length_b is not None:
        cfg.weyl_half_length_b = float(a.weyl_half_length_b)
    if a.weyl_half_gap is not None:
        cfg.weyl_half_gap = float(a.weyl_half_gap)
    if a.weyl_n_quad is not None:
        cfg.weyl_n_quad = a.weyl_n_quad
    if a.weyl_rotate_deg is not None:
        cfg.weyl_rotate_deg = float(a.weyl_rotate_deg)
    if a.weyl:
        # The reference IS the solution here, so the inner data, the Robin source and the
        # comparison asset all come from it; the only things left to choose are the shell
        # (which must clear the rods -- they reach rho = half_gap + 2*half_length) and how
        # far out to put the outer sphere.  Nothing about the network is special-cased.
        cfg.weyl = True
        cfg.ref_solution = True
        cfg.robin_source = True
        cfg.inner_bc = "reference"
        cfg.gauge_source = "cylindrical"
        if a.arch is None and cfg.weyl_rotate_deg:
            # rotated: no symmetry left, so a general 3-D ansatz is the only correct choice -- the
            # metric-only one (until 2026-10-19 this picked the first-order mlp, which is inferior)
            cfg.arch = "hybrid"
        if a.arch is None:
            # A spherically symmetric ansatz has no angular freedom at all, so it cannot
            # represent a two-black-hole field: it would converge to a compromise and its
            # numbers would mean nothing.  The Weyl field is axisymmetric (rods on the z
            # axis), and AxisymHybridNet's h_ij = (1+a) d_ij + b n_i n_j + c (n_i z_j +
            # z_i n_j) + d z_i z_j with a..d functions of (rho, mu) represents every
            # axisymmetric field content -- with five functions of two variables instead
            # of twenty-five of three, which the optimiser notices.
            cfg.arch = "axisym_hybrid"
        if a.outer_bc is None:
            cfg.outer_bc = "robin"
        if a.rho_in is None:
            # clear the LARGER of the two rods
            biggest = max(cfg.weyl_half_length,
                          cfg.weyl_half_length_b or cfg.weyl_half_length)
            cfg.rho_in = 3.0 * (cfg.weyl_half_gap + 2.0 * biggest)
        if a.rho_out is None:
            cfg.rho_out = 10.0 * cfg.rho_in
        if a.lam_inf is None:
            cfg.lam_inf = 1.0            # lambda -> 1 at infinity for Weyl
    if a.kerr_M is not None:
        cfg.kerr_M = float(a.kerr_M)
    if a.kerr_a is not None:
        cfg.kerr_a = float(a.kerr_a)
    if a.mn_beta is not None:
        cfg.mn_beta = float(a.mn_beta)
        a.kerr = True
    if a.kerr:
        # as --weyl: the exact solution gives the inner data, the Robin source and the reference
        cfg.kerr = True
        cfg.ref_solution = True
        cfg.robin_source = True
        cfg.inner_bc = "reference"
        if a.gauge_source is None:
            # harmonic: Kerr's chart w0 is closed form; Manko-Novikov lives in the Weyl-Papapetrou
            # chart, whose h has the Weyl form, so the cylindrical source makes it exact
            cfg.gauge_source = "none" if cfg.mn_beta is None else "cylindrical"
        if a.arch is None:
            # a tilted spin axis leaves no symmetry: the 3-D metric-only network
            cfg.arch = "hybrid" if cfg.weyl_rotate_deg else "axisym_hybrid"
        elif cfg.weyl_rotate_deg and cfg.arch != "hybrid":
            raise SystemExit("--kerr/--mn-beta with --rotate-deg needs --arch hybrid: the "
                             "axisymmetric network is about the z axis")
        if a.outer_bc is None:
            cfg.outer_bc = "robin"
        if a.lam_inf is None:
            cfg.lam_inf = 1.0
        from .kerr import Kerr
        rho_in = cfg.rho_in if a.rho_in is not None else 1.0
        cfg.rho_in = rho_in
        if a.rho_out is None:
            cfg.rho_out = 10.0 * rho_in
        if cfg.mn_beta is None:
            vmin = Kerr(cfg.kerr_M, cfg.kerr_a).ergo_margin(rho_in)
        else:
            from .manko_novikov import MankoNovikov
            vmin = MankoNovikov(cfg.kerr_M, cfg.kerr_a, cfg.mn_beta).min_V(rho_in)
        if not vmin > 0.0:
            raise SystemExit(f"--kerr: V = {vmin:.3g} on the inner sphere rho = {rho_in:g}: it cuts "
                             f"the ergosphere, where h is not Riemannian.  Move it out.")
    if a.no_robin_source:
        # after the --weyl block, which sets it on: this is the way to ask for the run without
        cfg.robin_source = False
    cfg.__post_init__()
    if a.scale_ref_rho_in:
        cfg.scale_ref = cfg.rho_in
    if cfg.relative_terms and cfg.lam_eq_form != "lambda":
        raise SystemExit(
            "--relative-terms and --lam-eq-form log are alternatives, not composable: "
            "Delta_h(log lam) is a single term, so its relative form is a sign, not a size. "
            "Both charge the lambda -> 0 collapse; pick one.")
    if cfg.relative_terms and (a.scale_exps is not None or a.scale_ref is not None
                               or a.scale_ref_rho_in):
        print("[config] note: --relative-terms makes the residuals dimensionless, so "
              "--scale-exps/--scale-ref are ignored (no rho^d factor is applied).", flush=True)
    return cfg


if __name__ == "__main__":
    a = parse_args()
    train(a, init_from=a.init_from, resume=a.resume)

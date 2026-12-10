#!/usr/bin/env python
"""Grade a stationary run against the exact solution its data came from, in the same chart.

    .venv/bin/python scripts/grade_exact.py runs/<run> [--params params.pkl] [--n 4096] [--nbins 4]

For --kerr and --mn-beta runs, aligned or tilted (--rotate-deg), axisymmetric or 3-D network: the
run's `exact_asset` is the exact solution in the chart the run was posed in (Kerr: harmonic;
Manko-Novikov: Weyl-Papapetrou with the cylindrical gauge source, rotated with the spin axis), so
the pointwise differences ARE errors when the outer condition carries the exact source, and are
errors up to the defect of the source-free condition otherwise (measured by
`homogeneous_robin_defect` below: the residual of the source-free condition on the exact solution).

Reported: rms and max of |dh| (max over components), |dV|, |dpsi| over the shell (4096 points,
log-uniform in rho, fixed seed) and per radial bin (equal in log rho); the surface mass
(1/8 pi) oint (d_nu V / V + psi d_nu psi / V^2) dA_h on five spheres against M; the centre-of-mass
and rotation fluxes on the same spheres (targets: the exact chart's, zero for these solutions).
Writes <run>/grade_exact.json.  scripts/grade_kerr.py adds the chart-independent errors for Kerr.

Manko-Novikov runs also get CHART-INDEPENDENT errors (2026-12-10), valid in any gauge -- the
weighted one included, whose Manko-Novikov chart is not known, so that the pointwise differences
above measure the chart and not an error.  The network's own E = V + i psi names a physical point:
the Weyl-Papapetrou point where the exact solution has the same E (`MankoNovikov.match`, Newton;
for Kerr the same thing is algebraic, r - i a cos(theta) = 2M/(1 - E)).  There the network's
    |dV|^2_h,  |dpsi|^2_h,  dV.dpsi,  h(d_phi, d_phi)
are compared with the exact ones.  With (V, psi, phi) as coordinates these four are every
component of an axisymmetric 3-metric, so they vanish together only for the exact geometry:
    e_VV, e_pp, e_Vp = (network - exact) / |dE|^2_exact,     e_ff = (h(d_phi, d_phi) - rho_W^2) / rho^2
(absolute on the scale of |dE|^2 and of the chart radius, so that they stay well conditioned on
the equator, where dpsi is normal, and on the axis).  Also reported: the distance between the
chart point and its matched point, which is the position error of a run in the exact solution's
chart and the chart difference otherwise.  A tilted run is turned back to the z axis first.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.grade_kerr import surface_mass                 # noqa: E402
from stationary.evaluate import load_run                    # noqa: E402
from stationary.losses import com_flux, outer_bc_raw, rot_flux   # noqa: E402
from stationary.model import point_fields                   # noqa: E402
from stationary.problem import sample_sphere                # noqa: E402
from stationary.train import exact_asset                    # noqa: E402


def grade(pf, ex, cfg, n: int = 4096, nbins: int = 4) -> dict:
    rng = np.random.default_rng(12345)
    rho = np.exp(rng.uniform(np.log(cfg.rho_in), np.log(cfg.rho_out), n))
    d = rng.normal(size=(n, 3))
    xs = jnp.asarray(rho[:, None] * d / np.linalg.norm(d, axis=1, keepdims=True))

    def one(x):
        f, e = pf(x), ex(x)
        return jnp.max(jnp.abs(f.h - e.h)), jnp.abs(f.lam - e.lam), jnp.abs(f.psi - e.psi)

    dh, dV, dp = (np.asarray(v) for v in jax.jit(jax.vmap(one))(xs))
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))
    out = {"shell": {"rms_dh": rms(dh), "rms_dV": rms(dV), "rms_dpsi": rms(dp),
                     "max_dh": float(dh.max()), "max_dV": float(dV.max()), "max_dpsi": float(dp.max())},
           "bins": []}
    edges = np.exp(np.linspace(np.log(cfg.rho_in), np.log(cfg.rho_out), nbins + 1))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rho >= lo) & (rho <= hi)
        out["bins"].append({"rho_lo": float(lo), "rho_hi": float(hi), "n": int(m.sum()),
                            "rms_dh": rms(dh[m]), "rms_dV": rms(dV[m]), "rms_dpsi": rms(dp[m])})
    radii = [float(r) for r in np.exp(np.linspace(np.log(cfg.rho_in), np.log(cfg.rho_out), 5))]
    out["mass"] = {"radii": radii, "M_exact": float(cfg.kerr_M),
                   "M_surface": [surface_mass(pf, r, 24, 48) for r in radii]}
    cc = dataclasses.replace(cfg, com_radii=tuple(radii), rot_radii=tuple(radii))
    out["com_flux"] = np.asarray(com_flux(pf, cc)).reshape(-1, 3).tolist()
    out["rot_flux"] = np.asarray(rot_flux(pf, cc)).reshape(-1, 3).tolist()
    return out


def mn_invariant_errors(pf, mn, x):
    """(e_VV, e_pp, e_Vp, e_ff), the chart displacement and the match residual at chart point x."""
    f = pf(x)
    Hi = jnp.linalg.inv(f.h)
    dV = jax.grad(lambda y: pf(y).lam)(x)
    dP = jax.grad(lambda y: pf(y).psi)(x)
    s, z = mn.match(f.lam, f.psi, x[0] ** 2 + x[1] ** 2, x[2])
    ex = mn.invariants2(s, z)
    kphi = jnp.array([-x[1], x[0], 0.0])
    scale = ex[0] + ex[1]
    e = jnp.array([(dV @ Hi @ dV - ex[0]) / scale, (dP @ Hi @ dP - ex[1]) / scale,
                   (dV @ Hi @ dP - ex[2]) / scale, (kphi @ f.h @ kphi - ex[3]) / (x @ x)])
    rho = jnp.sqrt(x[0] ** 2 + x[1] ** 2)
    disp = jnp.sqrt((jnp.sqrt(jnp.maximum(s, 0.0)) - rho) ** 2 + (z - x[2]) ** 2)
    return e, disp, jnp.abs(mn.ernst2(s, z) - (f.lam + 1j * f.psi))


INV_NAMES = ["e_VV", "e_pp", "e_Vp", "e_ff"]


def grade_invariant(pf, cfg, n: int = 4096, nbins: int = 4, mn=None) -> dict:
    """Chart-independent errors of a Manko-Novikov run (module docstring), same points as `grade`."""
    from stationary.manko_novikov import MankoNovikov
    mn = mn or MankoNovikov(cfg.kerr_M, cfg.kerr_a, cfg.mn_beta)
    tilt = float(getattr(cfg, "weyl_rotate_deg", 0.0) or 0.0)
    if tilt:
        from stationary.geometry import rotated_sfields
        from stationary.weyl import rotation_matrix
        pf = rotated_sfields(pf, rotation_matrix(tilt).T)
    rng = np.random.default_rng(12345)
    rho = np.exp(rng.uniform(np.log(cfg.rho_in), np.log(cfg.rho_out), n))
    d = rng.normal(size=(n, 3))
    xs = jnp.asarray(rho[:, None] * d / np.linalg.norm(d, axis=1, keepdims=True))
    fn = jax.jit(jax.vmap(lambda x: mn_invariant_errors(pf, mn, x)))
    E, D, Rs = [], [], []
    for i in range(0, n, 512):
        e, dd, rr = fn(xs[i:i + 512])
        E.append(np.asarray(e)); D.append(np.asarray(dd)); Rs.append(np.asarray(rr))
    E, D, Rs = np.concatenate(E), np.concatenate(D), np.concatenate(Rs)
    ok = np.isfinite(E).all(axis=1) & (Rs < 1e-11)
    rms = lambda v: float(np.sqrt(np.mean(v ** 2))) if len(v) else float("nan")
    out = {"names": INV_NAMES, "n": int(n), "unmatched": int((~ok).sum()),
           "rms": [rms(E[ok, j]) for j in range(4)],
           "max": [float(np.abs(E[ok, j]).max()) if ok.any() else float("nan") for j in range(4)],
           "displacement_rms": rms(D[ok]), "displacement_max": float(D[ok].max()) if ok.any() else float("nan"),
           "bins": []}
    edges = np.exp(np.linspace(np.log(cfg.rho_in), np.log(cfg.rho_out), nbins + 1))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (rho >= lo) & (rho <= hi)
        out["bins"].append({"rho_lo": float(lo), "rho_hi": float(hi), "n": int(m.sum()),
                            "rms": [rms(E[m, j]) for j in range(4)], "displacement_rms": rms(D[m])})
    return out


def print_invariant(iv: dict, tag: str = "[exact]") -> None:
    print(f"{tag} chart-independent errors at the point of equal Ernst potential (rms / max):  "
          + "   ".join(f"{n} {r:.2e} / {m:.2e}" for n, r, m in zip(iv["names"], iv["rms"], iv["max"]))
          + (f"   ({iv['unmatched']} of {iv['n']} points not matched)" if iv["unmatched"] else ""))
    for b in iv["bins"]:
        print(f"{tag}   rho {b['rho_lo']:7.2f}-{b['rho_hi']:7.2f}  inv " + " ".join(f"{v:.2e}" for v in b["rms"])
              + f"   chart point to matched point {b['displacement_rms']:.2e}")


def homogeneous_robin_defect(ex, cfg, n: int = 512) -> dict:
    """rms residual of the SOURCE-FREE outer condition on the exact solution at rho_out."""
    c0 = dataclasses.replace(cfg, robin_source=False)
    xs = sample_sphere(jax.random.PRNGKey(0), n, cfg.rho_out)
    return {k: float(jnp.sqrt(jnp.mean(v ** 2))) for k, v in outer_bc_raw(ex, xs, c0, ex, 1.0).items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--nbins", type=int, default=4)
    a = ap.parse_args(argv)
    cfg, model, state = load_run(a.run, a.params)[:3]
    if not getattr(cfg, "kerr", False):
        raise SystemExit("grade_exact: a --kerr / --mn-beta run is expected")
    pf, ex = point_fields(model, state["net"]), exact_asset(cfg)
    g = grade(pf, ex, cfg, a.n, a.nbins)
    g["homogeneous_robin_defect"] = homogeneous_robin_defect(ex, cfg)
    what = (f"Manko-Novikov beta = {cfg.mn_beta:g}" if cfg.mn_beta is not None else "Kerr")
    g["what"] = {"solution": what, "M": cfg.kerr_M, "a": cfg.kerr_a, "rotate_deg": cfg.weyl_rotate_deg,
                 "arch": cfg.arch, "rho_out": cfg.rho_out, "robin_source": bool(cfg.robin_source),
                 "gauge": cfg.gauge_source}
    own = "cylindrical" if cfg.mn_beta is not None else "none"
    other_chart = cfg.gauge_source != own
    g["what"]["chart_errors_are_chart_difference"] = bool(other_chart)
    s = g["shell"]
    print(f"[exact] {a.run}: {what}, M {cfg.kerr_M:g}, a {cfg.kerr_a:g}, tilt {cfg.weyl_rotate_deg:g} deg, "
          f"{cfg.arch}, rho_out {cfg.rho_out:g}, outer source {'exact' if cfg.robin_source else 'none'}, "
          f"gauge {cfg.gauge_source}")
    if other_chart:
        print(f"[exact] THE RUN IS IN THE GAUGE '{cfg.gauge_source}', the exact fields in their own chart: the "
              "pointwise differences below are the CHART DIFFERENCE, not errors")
    print(f"[exact] shell: rms |dh| {s['rms_dh']:.2e} (max {s['max_dh']:.2e})   rms |dV| {s['rms_dV']:.2e} "
          f"(max {s['max_dV']:.2e})   rms |dpsi| {s['rms_dpsi']:.2e} (max {s['max_dpsi']:.2e})")
    for b in g["bins"]:
        print(f"[exact]   rho {b['rho_lo']:7.2f}-{b['rho_hi']:7.2f}  dh {b['rms_dh']:.2e}  dV {b['rms_dV']:.2e}  "
              f"dpsi {b['rms_dpsi']:.2e}")
    if cfg.mn_beta is not None:
        g["invariant"] = grade_invariant(pf, cfg, a.n, a.nbins)
        print_invariant(g["invariant"])
    m = g["mass"]
    print("[exact] surface mass / M - 1 on rho = " + ", ".join(f"{r:.3g}" for r in m["radii"]) + ":  "
          + "  ".join(f"{v / m['M_exact'] - 1:+.2e}" for v in m["M_surface"]))
    print("[exact] max |centre-of-mass flux| per sphere: "
          + "  ".join(f"{np.max(np.abs(r)):.1e}" for r in g["com_flux"])
          + "    max |rotation flux|: " + "  ".join(f"{np.max(np.abs(r)):.1e}" for r in g["rot_flux"]))
    print("[exact] source-free outer condition on the exact solution (rms): "
          + "  ".join(f"{k} {v:.1e}" for k, v in g["homogeneous_robin_defect"].items()))
    with open(os.path.join(a.run, "grade_exact.json"), "w") as fh:
        json.dump(g, fh, indent=1, default=float)


if __name__ == "__main__":
    main()

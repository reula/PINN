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
    s = g["shell"]
    print(f"[exact] {a.run}: {what}, M {cfg.kerr_M:g}, a {cfg.kerr_a:g}, tilt {cfg.weyl_rotate_deg:g} deg, "
          f"{cfg.arch}, rho_out {cfg.rho_out:g}, outer source {'exact' if cfg.robin_source else 'none'}, "
          f"gauge {cfg.gauge_source}")
    print(f"[exact] shell: rms |dh| {s['rms_dh']:.2e} (max {s['max_dh']:.2e})   rms |dV| {s['rms_dV']:.2e} "
          f"(max {s['max_dV']:.2e})   rms |dpsi| {s['rms_dpsi']:.2e} (max {s['max_dpsi']:.2e})")
    for b in g["bins"]:
        print(f"[exact]   rho {b['rho_lo']:7.2f}-{b['rho_hi']:7.2f}  dh {b['rms_dh']:.2e}  dV {b['rms_dV']:.2e}  "
              f"dpsi {b['rms_dpsi']:.2e}")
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

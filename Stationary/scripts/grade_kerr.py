#!/usr/bin/env python
"""Grade a Kerr run (--kerr): chart errors and chart-INDEPENDENT errors.

    .venv/bin/python scripts/grade_kerr.py runs/<run> [--params params.pkl] [--n 4096]

1. Chart errors: |h - h_K|, |V - V_K|, |psi - psi_K| against Kerr in the untwisted harmonic chart
   (stationary/kerr.py).  Meaningful only for a run in the harmonic gauge.
2. Chart-independent errors, valid in ANY gauge (the weighted one included, whose Kerr chart is not
   known in closed form).  The network's own Ernst potential E = V + i psi gives Boyer-Lindquist
   coordinates algebraically, r - i a cos(theta) = 2M/(1 - E), so its metric can be compared with
   Kerr's at the same physical point:
       e_rr = (Q/Delta) h^ab d_a r d_b r - 1,     e_cc = Q h^ab d_a c d_b c - sin^2 theta,
       e_rc = Q h^ab d_a r d_b c / sqrt(Delta),   e_pp = h(d_phi, d_phi) / Delta - sin^2 theta,
   with c = cos(theta), d_phi = (-y, x, 0), and Delta, Q, sin(theta) of Kerr at the network's (r, c).
   e_cc and e_pp are absolute on the scale of sin^2 theta (not relative), so that they stay well
   conditioned on the axis; the relative form of e_pp read 4e-4 there for a run whose error is 1e-8.
   All four vanish for Kerr in any chart.
3. The mass from its conserved surface form (1/8 pi) oint (d_nu V / V + psi d_nu psi / V^2) dA_h on
   spheres across the shell: the same on every sphere for any solution, in any gauge.

Writes <run>/grade_kerr.json.  2026-12-08, Paper/NOTES.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stationary.evaluate import load_run                  # noqa: E402
from stationary.kerr import Kerr                          # noqa: E402
from stationary.losses import com_quadrature              # noqa: E402
from stationary.model import point_fields                 # noqa: E402


def invariant_errors(pf, K: Kerr, x):
    """(e_rr, e_cc, e_rc, e_pp) at one chart point x, from the network's fields only."""
    M, a = K.M, K.a

    def zeta(y):
        f = pf(y)
        return 2.0 * M / (1.0 - (f.lam + 1j * f.psi))

    def r_of(y):
        return jnp.real(zeta(y))

    def c_of(y):
        return -jnp.imag(zeta(y)) / a

    h = pf(x).h
    Hi = jnp.linalg.inv(h)
    r, c = r_of(x), c_of(x)
    dr, dc = jax.grad(r_of)(x), jax.grad(c_of)(x)
    Dl = r * r - 2 * M * r + a * a
    s2 = 1.0 - c * c
    Q = Dl - a * a * s2
    kphi = jnp.array([-x[1], x[0], 0.0])
    return jnp.array([Q / Dl * (dr @ Hi @ dr) - 1.0,
                      Q * (dc @ Hi @ dc) - s2,
                      Q * (dr @ Hi @ dc) / jnp.sqrt(Dl),
                      (kphi @ h @ kphi) / Dl - s2])


def surface_mass(pf, radius, n_mu, n_phi):
    mu, w = np.polynomial.legendre.leggauss(n_mu)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    MU, PHI = np.meshgrid(mu, phi, indexing="ij")
    st = np.sqrt(1 - MU ** 2)
    dirs = jnp.asarray(np.stack([st * np.cos(PHI), st * np.sin(PHI), MU], -1).reshape(-1, 3))
    wts = jnp.asarray(np.outer(w, np.full(n_phi, 2 * np.pi / n_phi)).reshape(-1))

    def integrand(x):
        f = pf(x)
        dV = jax.grad(lambda y: pf(y).lam)(x)
        dP = jax.grad(lambda y: pf(y).psi)(x)
        hn = jnp.linalg.solve(f.h, x / jnp.linalg.norm(x))
        return jnp.sqrt(jnp.linalg.det(f.h)) * (hn @ (dV / f.lam + f.psi * dP / f.lam ** 2))

    vals = jax.vmap(integrand)(radius * dirs)
    return float(radius ** 2 * jnp.sum(wts * vals) / (8 * jnp.pi))


def grade(pf, cfg, n: int = 4096, nbins: int = 4) -> dict:
    """The full Kerr grade of the fields `pf` (x -> SFields) on the shell of `cfg` (see the docstring)."""
    K = Kerr(cfg.kerr_M, cfg.kerr_a)
    rng = np.random.default_rng(12345)
    rho = np.exp(rng.uniform(np.log(cfg.rho_in), np.log(cfg.rho_out), n))
    d = rng.normal(size=(n, 3))
    xs = jnp.asarray(rho[:, None] * d / np.linalg.norm(d, axis=1, keepdims=True))

    def chart(x):
        f, e = pf(x), K.fields(x)
        return jnp.array([jnp.max(jnp.abs(f.h - e.h)), jnp.abs(f.lam - e.lam), jnp.abs(f.psi - e.psi)])

    C = np.asarray(jax.vmap(chart)(xs))
    E = np.asarray(jax.vmap(lambda x: invariant_errors(pf, K, x))(xs))
    edges = np.geomspace(cfg.rho_in, cfg.rho_out, nbins + 1)
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rho >= lo) & (rho < hi)
        bins.append(dict(rho_lo=float(lo), rho_hi=float(hi), n=int(m.sum()),
                         chart_rms_dh=rms(C[m, 0]), chart_rms_dV=rms(C[m, 1]), chart_rms_dpsi=rms(C[m, 2]),
                         inv_rms=[rms(E[m, j]) for j in range(4)]))
    n_mu, n_phi = com_quadrature(cfg)
    radii = [float(r) for r in np.geomspace(cfg.rho_in, cfg.rho_out, 5)]
    masses = [surface_mass(pf, r, n_mu, n_phi) for r in radii]
    return dict(M=K.M, a=K.a, gauge=cfg.gauge_source,
                chart=dict(rms_dh=rms(C[:, 0]), rms_dV=rms(C[:, 1]), rms_dpsi=rms(C[:, 2]),
                           max_dh=float(C[:, 0].max()), max_dV=float(C[:, 1].max()),
                           max_dpsi=float(C[:, 2].max())),
                invariant=dict(names=["e_rr", "e_cc", "e_rc", "e_pp"],
                               rms=[rms(E[:, j]) for j in range(4)],
                               max=[float(np.abs(E[:, j]).max()) for j in range(4)]),
                bins=bins, mass=dict(radii=radii, M_surface=masses, M_exact=K.M))


def print_grade(g: dict, label: str, tag: str = "[kerr]") -> None:
    print(f"{tag} {label}: M = {g['M']:g}, a = {g['a']:g} (chart units), gauge {g['gauge']}")
    c = g["chart"]
    print(f"{tag} chart errors (vs the harmonic chart w0):  rms |dh| {c['rms_dh']:.2e} (max {c['max_dh']:.2e})"
          f"   rms |dV| {c['rms_dV']:.2e}   rms |dpsi| {c['rms_dpsi']:.2e}")
    iv = g["invariant"]
    print(f"{tag} chart-independent errors (rms / max):  "
          + "   ".join(f"{n} {r:.2e} / {m:.2e}" for n, r, m in zip(iv["names"], iv["rms"], iv["max"])))
    for b in g["bins"]:
        print(f"{tag}   rho {b['rho_lo']:6.2f}-{b['rho_hi']:6.2f}  chart dh {b['chart_rms_dh']:.2e} "
              f"dV {b['chart_rms_dV']:.2e} dpsi {b['chart_rms_dpsi']:.2e}   inv "
              + " ".join(f"{v:.2e}" for v in b["inv_rms"]))
    ms = g["mass"]
    print(f"{tag} surface mass / M - 1 on rho = " + ", ".join(f"{r:.3g}" for r in ms["radii"]) + ":  "
          + "  ".join(f"{m / ms['M_exact'] - 1:+.2e}" for m in ms["M_surface"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--nbins", type=int, default=4)
    ap.add_argument("--floor", action="store_true",
                    help="instead of the run: (1) the exact solution through this grading (its own "
                         "floor), (2) the exact solution with V and psi shifted by the run's rms dV "
                         "and dpsi of each region (constants: no derivative error at all).  If (2) "
                         "reproduces the run's invariant errors, they are the field errors divided "
                         "by the size of the field there (psi ~ rho^-2), not derivative errors")
    a = ap.parse_args(argv)
    cfg, model, state = load_run(a.run, a.params)[:3]
    if not getattr(cfg, "kerr", False):
        raise SystemExit(f"{a.run} is not a --kerr run")
    if a.floor:
        K = Kerr(cfg.kerr_M, cfg.kerr_a)
        print_grade(grade(K.fields, cfg, a.n, a.nbins), "exact Kerr through the grading", "[floor]")
        g0 = json.load(open(os.path.join(a.run, "grade_kerr.json")))
        edges = jnp.asarray([b["rho_hi"] for b in g0["bins"]][:-1])
        dV = jnp.asarray([b["chart_rms_dV"] for b in g0["bins"]])
        dp = jnp.asarray([b["chart_rms_dpsi"] for b in g0["bins"]])

        def shifted(x):
            f = K.fields(x)
            i = jax.lax.stop_gradient(jnp.searchsorted(edges, jnp.linalg.norm(x)))
            return f._replace(lam=f.lam + dV[i], psi=f.psi + dp[i])
        print_grade(grade(shifted, cfg, a.n, a.nbins),
                    f"exact Kerr + the constants (rms dV, rms dpsi) of {a.run} per region", "[shift]")
        print("[run]   invariants of the run, per region:  "
              + "   ".join(" ".join(f"{v:.2e}" for v in b["inv_rms"]) for b in g0["bins"]))
        return
    g = grade(point_fields(model, state["net"]), cfg, a.n, a.nbins)
    out = dict(run=a.run, params=a.params) | g
    print_grade(g, a.run)
    with open(os.path.join(a.run, "grade_kerr.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

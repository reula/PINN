#!/usr/bin/env python
"""Multipole (Legendre) structure of a Kerr run's error, sphere by sphere.

    .venv/bin/python scripts/kerr_error_multipoles.py runs/<run> [--nr 25] [--nmu 64] [--lmax 10]

On chart spheres rho = const (log-spaced across the shell) the error fields are projected onto the
Legendre polynomials, c_l(rho) = (2l+1)/2 int f(rho, mu) P_l(mu) dmu (Gauss-Legendre in mu, phi = 0;
the runs are axisymmetric, checked at a second phi).  For each l the radial law of |c_l| is fitted as
a power rho^p over the outer decade of the shell.

1. Chart errors (only for a harmonic-gauge run; the weighted chart is not w0):
   dV, dpsi, dh_nn = n.dh.n, and dh_T = (dh_thth + dh_phph)/2 in the flat orthonormal frame.
   A linearised vacuum perturbation that decays has dV_l ~ rho^-(l+1) (an error in the l-th moment);
   anything else is not a moment error.
   The scalar error is then fitted to the exact symmetry and family modes (mode_fit).
2. Chart-independent errors e_rr, e_cc, e_rc, e_pp (scripts/grade_kerr.py), in any gauge.

Kerr itself has V even and psi odd under z -> -z; the network does not impose this (no --reflect), so
the parity of the error is a free outcome.  Writes <run>/error_multipoles.json and .png.
2026-12-09, Paper/NOTES.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as L

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from grade_kerr import invariant_errors                   # noqa: E402
from stationary.evaluate import load_run                  # noqa: E402
from stationary.kerr import Kerr                          # noqa: E402
from stationary.model import point_fields                 # noqa: E402


def frame(x):
    r = jnp.linalg.norm(x)
    n = x / r
    rc = jnp.sqrt(x[0] ** 2 + x[1] ** 2)
    eph = jnp.array([-x[1], x[0], 0.0]) / rc
    eth = jnp.cross(eph, n)
    return n, eth, eph


def chart_errors(pf, K, x):
    f, e = pf(x), K.fields(x)
    d = f.h - e.h
    n, eth, eph = frame(x)
    return jnp.array([f.lam - e.lam, f.psi - e.psi, n @ d @ n, 0.5 * (eth @ d @ eth + eph @ d @ eph)])


def legendre_coeffs(F, mu, w, lmax):
    """F: (nr, nmu) -> (nr, lmax+1) coefficients."""
    P = np.stack([L.legval(mu, np.eye(lmax + 1)[l]) for l in range(lmax + 1)])   # (l, mu)
    return (F * w) @ P.T * ((2 * np.arange(lmax + 1) + 1) / 2.0)


def slope(rho, c, lo, hi):
    m = (rho >= lo) & (rho <= hi) & (np.abs(c) > 0)
    return float(np.polyfit(np.log(rho[m]), np.log(np.abs(c[m])), 1)[0])


def mode_fit(pf, K, X, rho, nmu, C, fit_from):
    """Least-squares fit of the chart error (dV, dpsi) and dh to the exact symmetry / family modes.

    Scalars (dV, dpsi), all modes exact linearised vacuum solutions around Kerr:
      scale   E -> (1+c) E              (dV, dpsi) = c (V, psi)       [Killing-vector normalisation]
      shift   psi -> psi + b            (0, b)                        [Ernst constant]
      mass    d/dM of Kerr at fixed x  (chart and fields move together)
      spin    d/da of Kerr at fixed x
      zshift  -dz d_z (V, psi)          [the centre of mass]
      nut     (0, 1/rho)                [the leading NUT-charge term of psi]
    Metric: dh = eps h_K + beta diag(1,1,-2) (constant scaling of h, a symmetry of the quotient
    equations, and a constant axisymmetric linear map of the chart, pure gauge).
    Fitted on rho >= fit_from (outside the near-hole region, where the error is broadband noise);
    reports the coefficients and the error each fit leaves, by radial bin."""
    def KF(M, a_):
        k = Kerr(M, a_)
        return np.asarray(jax.vmap(lambda x: jnp.array([k.fields(x).lam, k.fields(x).psi]))(X))
    base = KF(K.M, K.a)
    eps = 1e-5
    dM = (KF(K.M + eps, K.a) - KF(K.M - eps, K.a)) / (2 * eps)
    da = (KF(K.M, K.a + eps) - KF(K.M, K.a - eps)) / (2 * eps)
    dz = -np.asarray(jax.vmap(lambda x: jax.jacfwd(lambda y: jnp.array([K.fields(y).lam, K.fields(y).psi]))(x)[:, 2])(X))
    r = np.linalg.norm(np.asarray(X), axis=1)
    nut = np.stack([0 * r, 1 / r], 1)
    shift = np.stack([0 * r, 1 + 0 * r], 1)
    names = ["scale", "shift", "mass", "spin", "zshift", "nut"]
    B = np.stack([base, shift, dM, da, dz, nut], -1).reshape(-1, len(names))      # (2N, nmode)
    y = C[..., :2].reshape(-1)
    use = np.repeat(np.repeat(rho >= fit_from, nmu), 2)
    coef, *_ = np.linalg.lstsq(B[use], y[use], rcond=None)
    res = (y - B @ coef).reshape(len(rho), nmu, 2)
    y = y.reshape(len(rho), nmu, 2)

    hK = np.asarray(jax.vmap(lambda x: K.fields(x).h)(X))
    dh = np.asarray(jax.vmap(lambda x: pf(x).h)(X)) - hK
    Bh = np.stack([hK.reshape(-1), np.broadcast_to(np.diag([1., 1., -2.]), hK.shape).reshape(-1)], -1)
    useh = np.repeat(np.repeat(rho >= fit_from, nmu), 9)
    ch, *_ = np.linalg.lstsq(Bh[useh], dh.reshape(-1)[useh], rcond=None)
    rh = (dh.reshape(-1) - Bh @ ch).reshape(len(rho), nmu, 9)
    dh = dh.reshape(len(rho), nmu, 9)

    edges = np.geomspace(rho[0], rho[-1] * 1.0001, 5)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rho >= lo) & (rho < hi)
        nrm = lambda v: float(np.sqrt(np.mean(v[m] ** 2)))
        bins.append(dict(rho_lo=float(lo), rho_hi=float(hi), scal=nrm(y), scal_left=nrm(res),
                         h=nrm(dh), h_left=nrm(rh)))
    far = rho >= fit_from
    tot = lambda v, w: float(np.sqrt(np.mean(w[far] ** 2) / np.mean(v[far] ** 2)))
    out = dict(scalar_modes=dict(zip(names, map(float, coef))), metric_modes=dict(eps=float(ch[0]), beta=float(ch[1])),
               scalar_left_fraction=tot(y, res), h_left_fraction=tot(dh, rh), bins=bins)
    print("[mp] mode fit (dV, dpsi): " + "  ".join(f"{k} {v:+.2e}" for k, v in out["scalar_modes"].items())
          + f"   ->  left {out['scalar_left_fraction']:.2f} of the rms on rho >= {fit_from:g}")
    print(f"[mp] mode fit (dh): eps {ch[0]:+.2e}  beta {ch[1]:+.2e}   ->  left {out['h_left_fraction']:.2f} of the rms on rho >= {fit_from:g}")
    for b in bins:
        print(f"[mp]   rho {b['rho_lo']:6.2f}-{b['rho_hi']:6.2f}  (dV,dpsi) {b['scal']:.2e} -> {b['scal_left']:.2e}"
              f"   dh {b['h']:.2e} -> {b['h_left']:.2e}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--nr", type=int, default=25)
    ap.add_argument("--nmu", type=int, default=64)
    ap.add_argument("--lmax", type=int, default=10)
    ap.add_argument("--fit-from", type=float, default=3.16, help="inner radius of the mode fit")
    a = ap.parse_args(argv)
    cfg, model, state = load_run(a.run, a.params)[:3]
    pf = point_fields(model, state["net"])
    K = Kerr(cfg.kerr_M, cfg.kerr_a)
    harmonic = cfg.gauge_source in (None, "none")

    rho = np.geomspace(cfg.rho_in, cfg.rho_out, a.nr)
    mu, w = L.leggauss(a.nmu)

    def pts(phi):
        st = np.sqrt(1 - mu ** 2)
        d = np.stack([st * np.cos(phi), st * np.sin(phi), mu], -1)
        return jnp.asarray((rho[:, None, None] * d[None]).reshape(-1, 3))

    X0, X1 = pts(0.0), pts(1.3)
    inv = lambda X: np.asarray(jax.vmap(lambda x: invariant_errors(pf, K, x))(X)).reshape(a.nr, a.nmu, 4)
    E0, E1 = inv(X0), inv(X1)
    groups = {"e_rr": E0[..., 0], "e_cc": E0[..., 1], "e_rc": E0[..., 2], "e_pp": E0[..., 3]}
    phi_var = float(np.max(np.abs(E0 - E1)) / np.max(np.abs(E0)))
    if harmonic:
        C = np.asarray(jax.vmap(lambda x: chart_errors(pf, K, x))(X0)).reshape(a.nr, a.nmu, 4)
        groups = {"dV": C[..., 0], "dpsi": C[..., 1], "dh_nn": C[..., 2], "dh_T": C[..., 3]} | groups
        kV = np.asarray(jax.vmap(lambda x: jnp.array([K.fields(x).lam, K.fields(x).psi]))(X0)).reshape(a.nr, a.nmu, 2)
        kerr_c = {"V": legendre_coeffs(kV[..., 0], mu, w, a.lmax), "psi": legendre_coeffs(kV[..., 1], mu, w, a.lmax)}

    lo, hi = cfg.rho_out / 10 ** 0.999, cfg.rho_out          # the outer decade
    out = dict(run=a.run, gauge=cfg.gauge_source, rho=rho.tolist(), phi_variation=phi_var,
               fit_range=[lo, hi], quantities={})
    coeffs = {}
    print(f"[mp] {a.run}: gauge {cfg.gauge_source}, rho {cfg.rho_in:g}-{cfg.rho_out:g}, "
          f"phi variation of the invariant errors {phi_var:.1e} (relative)")
    for name, F in groups.items():
        c = legendre_coeffs(F, mu, w, a.lmax)
        coeffs[name] = c
        rms = np.sqrt(np.mean(c ** 2, axis=0))
        ev, od = np.sqrt(np.sum(c[:, 0::2] ** 2)), np.sqrt(np.sum(c[:, 1::2] ** 2))
        sl = [slope(rho, c[:, l], lo, hi) for l in range(a.lmax + 1)]
        out["quantities"][name] = dict(coeffs=c.tolist(), rms_over_rho=rms.tolist(), slope_outer=sl,
                                       even_norm=float(ev), odd_norm=float(od))
        print(f"[mp] {name:6s} even/odd {ev:.1e}/{od:.1e}   l: "
              + "  ".join(f"{l}:{rms[l]:.1e}({sl[l]:+.1f})" for l in range(min(a.lmax, 6) + 1)))
    if harmonic:
        out["kerr"] = {k: v.tolist() for k, v in kerr_c.items()}
        out["modes"] = mode_fit(pf, K, X0, rho, a.nmu, C, a.fit_from)
    with open(os.path.join(a.run, "error_multipoles.json"), "w") as fh:
        json.dump(out, fh)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    names = list(groups)
    nc = 4
    fig, axs = plt.subplots(len(names) // nc, nc, figsize=(3.6 * nc, 3.1 * (len(names) // nc)),
                            squeeze=False, sharex=True)
    for ax, name in zip(axs.flat, names):
        c = coeffs[name]
        for l in range(7):
            ax.loglog(rho, np.abs(c[:, l]), color=cols[l], lw=1.6, label=f"l={l}")
        ax.set_title(name, fontsize=10)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel(r"chart radius $\rho$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$|c_\ell(\rho)|$")
    axs[0, -1].legend(fontsize=8, frameon=False, ncol=2)
    fig.suptitle(f"Legendre coefficients of the error: {os.path.basename(a.run)} (gauge {cfg.gauge_source})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.run, "error_multipoles.png"), dpi=130)


if __name__ == "__main__":
    main()

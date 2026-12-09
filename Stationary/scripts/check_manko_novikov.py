#!/usr/bin/env python
"""Check the Manko-Novikov solution (stationary/manko_novikov.py) as an exact test of the code.

    .venv/bin/python scripts/check_manko_novikov.py [--M 0.5] [--a 0.3] [--beta 1.0] [--rho-in 1] [--rho-out 10]

1. The Ernst equation Re(E) Lap E = grad E . grad E (flat cylindrical), relative residual.
2. beta = 0 is Kerr: E against 1 - 2M/(r - i a cos th) at rho = sqrt(Delta) sin th, z = (r - M) cos th.
3. gamma: its derivatives against Ernst's first-order equations (integrability), 0 on the axis.
4. The code's own residual system (geometry.residuals_at) on the exact fields in the
   Weyl-Papapetrou chart with the cylindrical gauge source: ricci, gauge, lam_eq, psi_eq at random
   shell points -> round-off; with the harmonic gauge the gauge group must NOT vanish.
5. Physics of the shell: min V on the inner sphere (ergoregion), the surface mass on spheres, and
   the axis multipoles of xi = (1 - E)/(1 + E) = sum m_n / z^(n+1) (equal to the Geroch-Hansen
   moments for n <= 3, Fodor-Hoenselaers-Perjes): M = m0, J = Im m1, M2 = Re m2.
2026-12-09, Paper/NOTES.md.
"""
from __future__ import annotations

import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stationary.geometry import residuals_at              # noqa: E402
from stationary.manko_novikov import MankoNovikov         # noqa: E402
from stationary.weyl import gauge_source_from_metric      # noqa: E402


def axis_moments(m, zs=None, nmax=4):
    """Fit xi(z) on the upper axis to sum_n m_n z^-(n+1) (complex least squares, large z)."""
    zs = np.geomspace(20.0, 200.0, 40) if zs is None else zs
    E = np.array([complex(m.ernst(1e-12, z)) for z in zs])
    xi = (1 - E) / (1 + E)
    A = np.stack([zs ** -(n + 1.0) for n in range(nmax + 3)], 1)
    c = np.linalg.lstsq(A.astype(complex), xi, rcond=None)[0]
    return c[:nmax + 1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--M", type=float, default=0.5)
    ap.add_argument("--a", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--rho-in", type=float, default=1.0)
    ap.add_argument("--rho-out", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-quad", type=int, default=64, help="gamma quadrature nodes (training uses 64)")
    a = ap.parse_args(argv)
    m = MankoNovikov(a.M, a.a, a.beta, n_quad=a.n_quad)
    print(f"Manko-Novikov M = {a.M}, a = {a.a}, beta = {a.beta}:  alpha = {m.alpha:.6f}, rod half-length "
          f"k = {m.k:.6f}")
    rng = np.random.default_rng(1)
    r = np.exp(rng.uniform(np.log(a.rho_in), np.log(a.rho_out), a.n))
    th = np.arccos(rng.uniform(-1, 1, a.n))
    ph = rng.uniform(0, 2 * np.pi, a.n)
    X = np.stack([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)], 1)
    ok = []

    # 1. Ernst
    er = jax.jit(jax.vmap(lambda rz: (lambda t: jnp.abs(t[0]) / t[1])(m.ernst_residual(rz[0], rz[1]))))
    rel = list(np.asarray(er(jnp.asarray(np.stack([np.hypot(X[:, 0], X[:, 1]), X[:, 2]], 1)))))
    print(f"1. Ernst equation: max relative residual {max(rel):.1e}")
    ok.append(max(rel) < 1e-11)

    # 2. Kerr limit
    k0 = MankoNovikov(a.M, a.a, 0.0)
    err = 0.0
    for rr, t in zip(np.linspace(1.0, 8.0, 7), np.linspace(0.2, 2.9, 7)):
        D = rr * rr - 2 * a.M * rr + a.a ** 2
        EK = 1 - 2 * a.M / (rr - 1j * a.a * np.cos(t))
        err = max(err, abs(complex(k0.ernst(np.sqrt(D) * np.sin(t), (rr - a.M) * np.cos(t))) - EK))
    print(f"2. beta = 0 against Kerr: max |E - E_Kerr| {err:.1e}")
    ok.append(err < 1e-12)

    # 3. gamma
    ge = 0.0
    for x in X[:20]:
        rho, z = float(np.hypot(x[0], x[1])), float(x[2])
        ge = max(ge, abs(float(jax.grad(m.gamma, 0)(rho, z) - m.gamma_rho_formula(rho, z))),
                 abs(float(jax.grad(m.gamma, 1)(rho, z) - m.gamma_z_formula(rho, z))))
    ax = max(abs(float(m.gamma(1e-10, z))) for z in (a.rho_in, -a.rho_in, 3.0, -7.0))
    print(f"3. gamma: max |grad gamma - first-order equations| {ge:.1e};  |gamma| on the axis {ax:.1e}")
    ok.append(ge < 1e-12 and ax < 1e-14)

    # 4. the code's residual system
    src = gauge_source_from_metric(m.h)
    keys = ("ricci", "gauge", "lam_eq", "psi_eq")
    res = jax.jit(jax.vmap(lambda x: jnp.array([jnp.max(jnp.abs(residuals_at(m.fields, x, src)[k])) for k in keys]
                                               + [jnp.max(jnp.abs(residuals_at(m.fields, x)["gauge"]))])))
    Rv = np.asarray(res(jnp.asarray(X[:40])))
    out = dict(zip(keys, Rv[:, :4].max(0)))
    harm = float(Rv[:, 4].max())
    print("4. residual system, WP chart + cylindrical source: "
          + "  ".join(f"{k} {v:.1e}" for k, v in out.items())
          + f";  harmonic gauge instead: gauge {harm:.1e} (must not vanish)")
    ok.append(max(out.values()) < 1e-10 and harm > 1e-4)

    # 5. physics of the shell
    from grade_kerr import surface_mass
    vmin = m.min_V(a.rho_in)
    masses = [surface_mass(m.fields, rr, 24, 4) for rr in np.geomspace(a.rho_in, a.rho_out, 4)]
    c = axis_moments(m)
    ck = axis_moments(k0)
    print(f"5. min V on rho_in = {a.rho_in:g}: {vmin:.4f}  (> 0: outside the ergoregion)")
    print("   surface mass on rho = " + ", ".join(f"{rr:.3g}" for rr in np.geomspace(a.rho_in, a.rho_out, 4))
          + ":  " + "  ".join(f"{v:.12f}" for v in masses))
    print(f"   axis moments  M = {c[0].real:+.6f}   J = {c[1].imag:+.6f}   M2 = {c[2].real:+.6f}"
          f"   (Kerr: {ck[0].real:+.6f} {ck[1].imag:+.6f} {ck[2].real:+.6f};  -M a^2 = {-a.M * a.a ** 2:+.6f})")
    print(f"   extra quadrupole M2 - M2_Kerr = {c[2].real - ck[2].real:+.6f}   (-beta k^3 = {-a.beta * m.k ** 3:+.6f})")
    ok.append(vmin > 0 and max(abs(np.array(masses) / a.M - 1)) < 1e-8)
    print("ALL CHECKS PASS" if all(ok) else f"FAILED: {ok}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())

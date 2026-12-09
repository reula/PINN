"""Manko-Novikov (stationary/manko_novikov.py) and the stationary 4-D geometry layer
(stationary/geometry_stationary.py).  Full checks: scripts/check_manko_novikov.py,
scripts/geometry_stationary_runs.py --check."""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from stationary import geometry_stationary as gs
from stationary.geometry import residuals_at
from stationary.kerr import Kerr
from stationary.manko_novikov import MankoNovikov
from stationary.weyl import gauge_source_from_metric


def test_ernst_equation_holds():
    m = MankoNovikov(0.5, 0.3, 1.0, n_quad=32)
    for rz in [(1.2, 0.3), (0.4, -0.9), (3.0, 2.0)]:
        res, sc = m.ernst_residual(*rz)
        assert abs(complex(res)) / float(sc) < 1e-12


def test_beta_zero_is_kerr():
    m = MankoNovikov(0.5, 0.3, 0.0, n_quad=32)
    M, a = 0.5, 0.3
    for r, th in [(1.3, 0.4), (2.5, 2.0)]:
        D = r * r - 2 * M * r + a * a
        EK = 1 - 2 * M / (r - 1j * a * np.cos(th))
        assert abs(complex(m.ernst(np.sqrt(D) * np.sin(th), (r - M) * np.cos(th))) - EK) < 1e-13


def test_residual_system_vanishes_in_wp_chart():
    m = MankoNovikov(0.5, 0.3, 1.0, n_quad=32)
    src = gauge_source_from_metric(m.h)
    R = residuals_at(m.fields, jnp.array([0.9, 0.5, 0.7]), src)
    for k in ("ricci", "gauge", "lam_eq", "psi_eq"):
        assert float(jnp.max(jnp.abs(R[k]))) < 1e-11, k


def test_extra_quadrupole_is_minus_beta_k3():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from check_manko_novikov import axis_moments
    m, k0 = MankoNovikov(0.5, 0.3, 1.0, n_quad=32), MankoNovikov(0.5, 0.3, 0.0, n_quad=32)
    c, ck = axis_moments(m), axis_moments(k0)
    assert abs(c[0].real - 0.5) < 1e-8 and abs(c[1].imag - 0.15) < 1e-8
    assert abs((c[2].real - ck[2].real) + 1.0 * m.k ** 3) < 1e-7


def test_kerr_geometry_layer():
    M, a = 0.5, 0.3
    K = Kerr(M, a)
    W = gs.twist_W(K.fields, n_quad=32)
    g = gs.metric4(K.fields, W)
    x = jnp.array([1.0, 0.4, 0.8])
    u, c, _ = K.bl(x)
    r = float(u + M)
    c = float(c)
    Sig = r * r + a * a * c * c
    assert abs(float(W(x)) - 2 * M * a * r * (1 - c * c) / (Sig - 2 * M * r)) < 1e-10
    cv = gs.curvature4(g, x)
    Kx, Px = gs.kerr_curvature(M, a, r, c)
    assert abs(float(cv["K"]) / Kx - 1) < 1e-9
    assert abs(float(cv["P"]) - Px) < 1e-9 * abs(Kx)
    I, J, S = gs.invariants(cv)
    assert abs(complex(S) - 1) < 1e-10
    assert float(cv["ric"]) < 1e-10 * np.sqrt(Kx)


def test_gamma_closed_form_is_the_quadrature():
    """The fields use the closed form of gamma; the radial quadrature of Ernst's first-order
    equations is independent of it.  They must agree to round-off, for every parameter regime."""
    pts = [(1.0, 0.2), (0.3, 1.2), (2.0, -1.5), (0.05, 3.0), (5.0, 4.0), (0.9, -0.6), (30.0, 10.0)]
    for M, a, beta in ((0.5, 0.3, 1.0), (0.5, 0.3, 0.0), (0.5, 0.0, 1.0), (0.5, 0.3, -0.7)):
        m = MankoNovikov(M, a, beta, n_quad=200)
        for rho, z in pts:
            gq = float(m.gamma_quad(jnp.asarray(rho), jnp.asarray(z)))
            gc = float(m.gamma(jnp.asarray(rho), jnp.asarray(z)))
            assert abs(gc - gq) < 5e-15, (M, a, beta, rho, z, gc, gq)

"""The stationary system and its Kerr asset (stationary/kerr.py, geometry._residuals_stationary).

Kerr in the untwisted harmonic chart w0 solves the stationary system with the harmonic gauge to
round-off; a = 0 is the paper's spherical solution; the network path (psi output) produces the
stationary residual groups and the loss; the exact solution is a zero of every boundary term; the
centre-of-mass flux vanishes for Kerr and measures M k for a translated one; the weighted gauge
differs from the harmonic one only at O(J^2/rho^5).
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from stationary import geometry  # noqa: E402
from stationary.geometry import SFields, residuals_at  # noqa: E402
from stationary.kerr import Kerr  # noqa: E402
from stationary.losses import (com_flux, equation_keys, gauge_source_of, inner_bc_raw,  # noqa: E402
                               outer_bc_raw, total_loss)
from stationary.problem import Config  # noqa: E402
from stationary.train import exact_asset, make_batch, make_model  # noqa: E402

PTS = jnp.array([[0.7, 0.2, 0.5], [1.5, -0.4, -1.1], [0.3, 0.1, 2.0], [5.0, 3.0, -4.0]])


def _cfg(**kw):
    base = dict(kerr=True, kerr_M=0.5, kerr_a=0.3, rho_in=1.0, rho_out=10.0, arch="axisym_hybrid",
                inner_bc="reference", outer_bc="robin", robin_source=True, ref_solution=True,
                lam_inf=1.0, robin_orders=dict(h=3, lam=3), robin_include_G=False,
                eq_weights=dict(compat=0.0, ricci=1.0, gauge=1.0, lam_eq=1.0),
                scale_exps=dict(compat=3.0, ricci=4.0, gauge=3.0, lam_eq=4.0),
                pin_h_robin=False, n_coll=64, n_bnd=32, n_bnd_outer=32, width=8, depth=2)
    base.update(kw)
    return Config(**base)


def test_kerr_solves_the_stationary_system_in_harmonic_gauge():
    geometry.set_want_compat(False)
    K = Kerr(0.5, 0.3)
    for x in PTS:
        r = residuals_at(K.fields, x)
        assert set(r) == {"ricci", "gauge", "lam_eq", "psi_eq"}
        for k, v in r.items():
            assert float(jnp.max(jnp.abs(v))) < 1e-12, (k, x, v)


def test_static_limit_is_the_spherical_solution():
    M = 0.5
    f = Kerr(M, 0.0).fields(PTS[1])
    rho = jnp.linalg.norm(PTS[1])
    n = PTS[1] / rho
    h = jnp.eye(3) - (M / rho) ** 2 * (jnp.eye(3) - jnp.outer(n, n))
    assert float(jnp.max(jnp.abs(f.h - h))) < 1e-14
    assert abs(float(f.lam - (rho - M) / (rho + M))) < 1e-14
    assert float(f.psi) == 0.0


def test_ernst_potential_and_ergosphere():
    K = Kerr(0.5, 0.3)
    u, c, _ = K.bl(PTS[0])
    V, psi = K.V_psi(PTS[0])
    E = 1 - 2 * K.M / (u + K.M - 1j * K.a * c)
    assert abs(complex(V, psi) - complex(E)) < 1e-14
    assert K.ergo_margin(1.0) > 0.3            # the chart sphere rho = 1 is outside the ergosphere
    assert K.ergo_margin(0.55) < 0.0           # rho = 0.55 cuts it (equator: varpi = A(u=0.5))


def test_network_path_and_loss():
    cfg = _cfg()
    model = make_model(cfg)
    assert model.stationary and equation_keys(model) == ("ricci", "gauge", "lam_eq", "psi_eq")
    params = model.init(jax.random.PRNGKey(0), PTS)
    out = model.apply(params, PTS)
    assert isinstance(out, SFields) and out.psi.shape == (4,)
    batch = make_batch(jax.random.PRNGKey(1), cfg)
    loss, parts = total_loss({"net": params}, batch, cfg, model, exact_asset(cfg))
    assert np.isfinite(float(loss))
    for k in ("pde_psi_eq", "inner_psi", "outer_psi"):
        assert k in parts and np.isfinite(float(parts[k])), k


def test_reflect_parity_makes_psi_odd():
    cfg = _cfg(z_reflect=True)
    model = make_model(cfg)
    params = model.init(jax.random.PRNGKey(0), PTS)
    up = model.apply(params, PTS)
    dn = model.apply(params, PTS * jnp.array([1.0, 1.0, -1.0]))
    assert float(jnp.max(jnp.abs(up.psi + dn.psi))) < 1e-14
    assert float(jnp.max(jnp.abs(up.lam - dn.lam))) < 1e-14


def test_exact_kerr_is_a_zero_of_the_boundary_terms():
    cfg = _cfg()
    ex = exact_asset(cfg)
    key = jax.random.PRNGKey(3)
    xin = 1.0 * jax.random.normal(key, (8, 3))
    xin = xin / jnp.linalg.norm(xin, axis=-1, keepdims=True)
    for k, v in inner_bc_raw(ex, xin, cfg, ex).items():
        assert float(jnp.max(jnp.abs(v))) == 0.0, k
    for k, v in outer_bc_raw(ex, 10.0 * xin, cfg, ex, 1.0).items():
        assert float(jnp.max(jnp.abs(v))) == 0.0, k


def test_com_flux_zero_for_kerr_and_M_k_translated():
    cfg = _cfg(com_radii=(1.5, 3.0, 40.0))
    ex = exact_asset(cfg)
    d0 = np.asarray(com_flux(ex, cfg)).reshape(-1, 3)
    assert np.max(np.abs(d0)) < 1e-12
    k = 0.05
    shifted = lambda x: ex(x - jnp.array([0.0, 0.0, k]))
    d = np.asarray(com_flux(shifted, cfg)).reshape(-1, 3)
    assert np.max(np.abs(d[:, :2])) < 1e-12
    # harmonic gauge: the bare flux is M k up to the volume term (Paper/notes/kerr_fluxes.tex, Dinf)
    assert abs(d[-1, 2] - 0.5 * k) < 1e-3 * 0.5 * k, d[:, 2]


def test_weighted_gauge_differs_from_harmonic_only_far_down():
    cfg = _cfg(gauge_source="weighted")
    K = Kerr(0.5, 0.3)
    src = gauge_source_of(cfg, K.fields)
    J2 = (0.5 * 0.3) ** 2
    for rho in (4.0, 8.0):
        x = rho * jnp.array([0.6, 0.0, 0.8])
        g = residuals_at(K.fields, x, src)["gauge"]      # = -(h^ij d_j ln a) on the harmonic chart
        assert 1e-3 * J2 / rho ** 5 < float(jnp.max(jnp.abs(g))) < 50 * J2 / rho ** 5, (rho, g)

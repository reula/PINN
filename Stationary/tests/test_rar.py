"""Residual-weighted resampling (`Config.rar_frac`, train.residual_weighted_batch).

At every redraw after the first, `rar_frac` of the collocation points are selected from a pool of
base-distributed points with probability proportional to d/<d> + 1, where d is the point's own
contribution to the interior loss.  What is pinned here:

  * off (the recipe) it is `make_batch`, bit for bit;
  * the density it selects by averages to the interior part of the loss, so "large d" means
    "large share of the loss" and nothing else;
  * the selection keeps the point count and the boundary samples, keeps the base part of the
    draw, stays inside the shell, and does concentrate on the large-residual points, by about the
    factor the probability law predicts.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from stationary import train as T
from stationary.losses import default_weights, equation_keys, pde_point_density, total_loss
from stationary.problem import Config


def kerr_cfg(**kw) -> Config:
    base = dict(kerr=True, kerr_M=0.5, kerr_a=0.3, rho_in=1.0, rho_out=10.0, arch="axisym_hybrid",
                inner_bc="reference", outer_bc="robin", robin_source=True, ref_solution=True,
                lam_inf=1.0, robin_orders=dict(h=3, lam=3), robin_include_G=False,
                eq_weights=dict(compat=0.0, ricci=1.0, gauge=1.0, lam_eq=1.0),
                scale_exps=dict(compat=3.0, ricci=4.0, gauge=3.0, lam_eq=4.0),
                pin_h_robin=False, n_coll=256, n_bnd=16, n_bnd_outer=16, width=6, depth=2)
    base.update(kw)
    return Config(**base)


def test_off_is_make_batch():
    cfg = kerr_cfg()
    key = jax.random.PRNGKey(3)
    batch, info = T.residual_weighted_batch(key, cfg, lambda xs: jnp.ones(xs.shape[0]))
    ref = T.make_batch(key, cfg)
    assert info is None
    for k in ref:
        assert np.array_equal(np.asarray(batch[k]), np.asarray(ref[k])), k


def test_density_averages_to_the_interior_loss():
    cfg = kerr_cfg()
    model = T.make_model(cfg)
    state = {"net": model.init(jax.random.PRNGKey(0), jnp.ones((4, 3)))}
    exact = T.exact_asset(cfg)
    batch = T.make_batch(jax.random.PRNGKey(1), cfg)
    w = default_weights(cfg)
    d = pde_point_density(state, batch["coll"], cfg, model, w)
    assert d.shape == (cfg.n_coll,) and bool(jnp.all(d >= 0.0))
    _, parts = total_loss(state, batch, cfg, model, exact_fields=exact)
    interior = sum(float(w[k]) * float(parts[f"pde_{k}"]) for k in equation_keys(model))
    assert abs(float(jnp.mean(d)) - interior) <= 1e-12 * abs(interior)


def test_selection_concentrates_and_keeps_the_rest():
    cfg = kerr_cfg(n_coll=4000, rar_frac=0.5, rar_pool=4)
    key = jax.random.PRNGKey(11)
    density = lambda xs: jnp.linalg.norm(xs, axis=1) ** -6.0      # large next to the inner sphere
    batch, info = T.residual_weighted_batch(key, cfg, density)
    ref = T.make_batch(key, cfg)
    coll = np.asarray(batch["coll"])
    assert coll.shape == (cfg.n_coll, 3)
    for k in ("inner", "outer"):                                    # the boundaries are untouched
        assert np.array_equal(np.asarray(batch[k]), np.asarray(ref[k]))
    assert np.array_equal(coll[:2000], np.asarray(ref["coll"])[:2000])   # the base half
    rho = np.linalg.norm(coll[2000:], axis=1)
    assert rho.min() >= cfg.rho_in - 1e-12 and rho.max() <= cfg.rho_out + 1e-12
    assert len(np.unique(coll[2000:], axis=0)) == 2000              # without replacement
    assert info["n_selected"] == 2000
    # p ~ d/<d> + 1 from a pool of 4x: the selected mean density is well above the pool's (the
    # exact factor depends on the pool being finite; a constant density must give exactly 1)
    assert info["gain"] > 1.5
    assert info["rho_med_selected"] < info["rho_med_pool"]
    _, flat = T.residual_weighted_batch(key, cfg, lambda xs: jnp.ones(xs.shape[0]))
    assert abs(flat["gain"] - 1.0) < 1e-12


def test_a_vanishing_or_bad_density_falls_back_to_a_uniform_choice():
    cfg = kerr_cfg(n_coll=400, rar_frac=0.25)
    key = jax.random.PRNGKey(5)
    for dens in (lambda xs: jnp.zeros(xs.shape[0]),
                 lambda xs: jnp.full(xs.shape[0], jnp.nan)):
        batch, info = T.residual_weighted_batch(key, cfg, dens)
        coll = np.asarray(batch["coll"])
        assert coll.shape == (400, 3) and np.all(np.isfinite(coll))
        assert info["n_selected"] == 100

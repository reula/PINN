"""Kerr and Manko-Novikov with the spin axis tilted (--rotate-deg): the exact solution of the FULL
stationary system, with no symmetry left for the network.

The rotated fields are the same solution in rotated coordinates (geometry.rotated_sfields), so they
must solve the same equations -- with the gauge condition rotated too where it names an axis (the
cylindrical source of the Weyl-Papapetrou chart; harmonic gauge is rotation invariant) -- and be a
zero of every boundary term.  The 3-D stationary network (HybridNet with psi) must build and train
on them.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from stationary import geometry
from stationary.geometry import SFields, residuals_at
from stationary.losses import (com_flux, equation_keys, gauge_source_of, inner_bc_raw, outer_bc_raw,
                               rot_flux, total_loss)
from stationary.model import HybridNet
from stationary.train import build, exact_asset, make_batch, parse_args
from stationary.weyl import rotation_matrix

FLAGS = ["--depth", "2", "--width", "6", "--n-coll", "48", "--n-bnd", "16", "--n-bnd-outer", "16",
         "--no-figures", "--outer-bc", "robin", "--robin-orders", "h=3,lam=3", "--no-robin-G",
         "--eq-weights", "compat=0,ricci=1,gauge=1,lam_eq=1", "--scale-exps", "3,4,3,4",
         "--outer-shell-fracs", "1.0", "--no-pin-h-robin", "--no-pin-lam",
         "--kerr", "--kerr-M", "0.5", "--kerr-a", "0.3", "--rho-in", "1.0", "--rho-out", "10.0",
         "--rotate-deg", "45", "--com-pin", "1,3,10", "--rot-pin", "1,3,10", "--outdir", "/tmp/rotstat"]
PTS = jnp.array([[0.7, 0.2, 0.9], [1.5, -0.4, -1.1], [0.3, 1.1, 2.0], [5.0, 3.0, -4.0]])


def _cfg(extra=()):
    return parse_args(FLAGS + list(extra))


def test_the_tilted_run_is_three_dimensional_and_stationary():
    cfg = _cfg()
    assert cfg.arch == "hybrid" and cfg.kerr and cfg.weyl_rotate_deg == 45.0
    model, state, exact = build(cfg)
    assert isinstance(model, HybridNet) and model.stationary
    assert equation_keys(model) == ("ricci", "gauge", "lam_eq", "psi_eq")
    f = exact(PTS[0])
    assert isinstance(f, SFields)
    # the spin axis: psi is odd about the plane normal to e = R z, V even
    R = np.asarray(rotation_matrix(45.0))
    e = R @ np.array([0.0, 0.0, 1.0])
    x = np.asarray(PTS[1])
    xm = x - 2 * (x @ e) * e
    g = exact(jnp.asarray(xm))
    f = exact(jnp.asarray(x))
    assert abs(float(g.psi) + float(f.psi)) < 1e-14 and abs(float(g.lam) - float(f.lam)) < 1e-14
    assert abs(float(f.psi)) > 1e-3


def test_rotated_kerr_and_manko_novikov_solve_the_system():
    geometry.set_want_compat(False)
    for extra, gauge in (((), "none"), (("--mn-beta", "1.0"), "cylindrical")):
        cfg = _cfg(extra)
        assert cfg.gauge_source == gauge
        ex = exact_asset(cfg)
        src = gauge_source_of(cfg, ex)
        for x in PTS:
            r = residuals_at(ex, x, gauge_src=src)
            for k, v in r.items():
                assert float(jnp.max(jnp.abs(v))) < 2e-11, (extra, k, x, v)
        if gauge == "cylindrical":
            # ... and the UNROTATED cylindrical condition is not satisfied: the gauge was rotated
            from stationary.weyl import gauge_source_from_metric
            bad = gauge_source_from_metric(lambda x: ex(x).h, axis=None)
            assert float(jnp.max(jnp.abs(residuals_at(ex, PTS[0], gauge_src=bad)["gauge"]))) > 1e-3


def test_exact_rotated_fields_are_a_zero_of_the_boundary_terms():
    for extra in ((), ("--mn-beta", "1.0")):
        cfg = _cfg(extra)
        ex = exact_asset(cfg)
        xin = jax.random.normal(jax.random.PRNGKey(3), (8, 3))
        xin = xin / jnp.linalg.norm(xin, axis=-1, keepdims=True)
        for k, v in inner_bc_raw(ex, xin, cfg, ex).items():
            assert float(jnp.max(jnp.abs(v))) == 0.0, k
        for k, v in outer_bc_raw(ex, 10.0 * xin, cfg, ex, 1.0).items():
            assert float(jnp.max(jnp.abs(v))) == 0.0, k


def test_the_loss_vanishes_on_the_exact_fields_and_trains_on_the_network():
    cfg = _cfg(("--mn-beta", "1.0"))
    model, state, exact = build(cfg)
    batch = make_batch(jax.random.PRNGKey(1), cfg)

    class Exact:                              # the exact solution in the place of the network
        derives_gamma = True
        stationary = True

        def apply(self, params, x):
            f = jax.vmap(exact)(jnp.atleast_2d(x))
            return SFields(f.h, f.G, f.lam, f.psi)

    from stationary import model as M
    old = M.point_fields
    try:
        M.point_fields = lambda m, p: exact if isinstance(m, Exact) else old(m, p)
        loss0, parts = total_loss({"net": None}, batch, cfg, Exact(), exact_fields=exact)
    finally:
        M.point_fields = old
    assert float(loss0) < 1e-18, {k: float(v) for k, v in parts.items()}
    assert "com" in parts and "rot" in parts
    g = jax.grad(lambda st: total_loss(st, batch, cfg, model, exact_fields=exact)[0])(state)
    gn = float(jnp.sqrt(sum(jnp.sum(v ** 2) for v in jax.tree_util.tree_leaves(g["net"]))))
    assert np.isfinite(gn) and gn > 0.0


def test_fluxes_of_the_exact_charts():
    """What the centre-of-mass and rotation conditions are driven to (their targets are the exact
    solution's own fluxes): finite, and the centre-of-mass flux of these reflection-symmetric
    solutions vanishes in the tilted frame as it does in the aligned one."""
    for extra in ((), ("--mn-beta", "1.0")):
        cfg = _cfg(extra)
        ex = exact_asset(cfg)
        d = np.asarray(com_flux(ex, cfg)).reshape(-1, 3)
        r = np.asarray(rot_flux(ex, cfg)).reshape(-1, 3)
        assert np.all(np.isfinite(d)) and np.all(np.isfinite(r))
        assert np.max(np.abs(d)) < 1e-9, d

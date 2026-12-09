"""--stage-base on a 3-D stationary run (arch hybrid, the tilted Manko-Novikov case):
model.StagedCorrection with a HybridNet correction.

    h = h_0 + eps (h_c - delta),   lambda = lambda_0 exp(eps u_c),   psi = psi_0 + eps psi_c

with h_c - delta the full symmetric matrix of a second HybridNet whose last layer starts at zero.
Pinned here: the stage starts EXACTLY at the first stage; only the correction is trained, and the
loss (with the rotated gauge source, the centre-of-mass and the rotation conditions) has a
gradient in it; a nonzero correction enters as the formula says; the run is rebuilt from its
config; a first stage of another family is refused.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import dataclasses
import json
import os
import pickle

import jax.numpy as jnp
import numpy as np
import pytest

from stationary.evaluate import load_run
from stationary.losses import total_loss
from stationary.model import HybridNet, StagedCorrection, point_fields
from stationary.problem import sample_shell
from stationary.train import build, make_batch, parse_args

BASE = ["--arch", "hybrid", "--depth", "2", "--width", "6", "--n-coll", "48", "--n-bnd", "16",
        "--n-bnd-outer", "16", "--decay-feature", "--no-figures", "--outer-bc", "robin",
        "--robin-orders", "h=3,lam=3", "--no-robin-G",
        "--eq-weights", "compat=0,ricci=1,gauge=1,lam_eq=1", "--scale-exps", "3,4,3,4",
        "--outer-shell-fracs", "1.0", "--no-pin-h-robin", "--no-pin-lam",
        "--kerr", "--kerr-M", "0.5", "--kerr-a", "0.3", "--mn-beta", "1.0", "--rotate-deg", "45",
        "--rho-in", "1.0", "--rho-out", "10.0", "--com-pin", "1,3,10", "--rot-pin", "1,3,10",
        "--no-robin-source"]
EPS = 1e-3


def _base_run(root, flags=BASE):
    cfg = parse_args(flags + ["--outdir", os.path.join(root, "base")])
    model, state, _ = build(cfg)
    state["net"] = jax.tree_util.tree_map(lambda p: p + 0.05, state["net"])     # not near flat space
    os.makedirs(cfg.outdir, exist_ok=True)
    with open(os.path.join(cfg.outdir, "config.json"), "w") as fh:
        json.dump(dataclasses.asdict(cfg), fh)
    with open(os.path.join(cfg.outdir, "params.pkl"), "wb") as fh:
        pickle.dump(state, fh)
    return cfg, model, state


def _staged(root, extra=()):
    return parse_args(BASE + ["--outdir", os.path.join(root, "stage"), "--stage-base",
                              os.path.join(root, "base"), "--stage-eps", str(EPS),
                              "--width", "8", "--stage-first-scale", "3"] + list(extra))


def test_starts_exactly_at_the_first_stage(tmp_path):
    _, bmodel, bstate = _base_run(str(tmp_path))
    cfg = _staged(str(tmp_path))
    model, state, _ = build(cfg)
    assert isinstance(model, StagedCorrection) and model.stationary and model.derives_gamma
    assert isinstance(model.corr, HybridNet) and model.corr.raw_lam and model.corr.first_scale == 3.0
    fb, fs = point_fields(bmodel, bstate["net"]), point_fields(model, state["net"])
    for x in sample_shell(jax.random.PRNGKey(3), 6, cfg):
        a, b = fb(x), fs(x)
        for k in ("h", "lam", "psi", "G"):
            np.testing.assert_array_equal(np.asarray(getattr(b, k)), np.asarray(getattr(a, k)), err_msg=k)


def test_trains_the_correction_only_and_the_loss_sees_it(tmp_path):
    _, _, bstate = _base_run(str(tmp_path))
    cfg = _staged(str(tmp_path))
    model, state, exact = build(cfg)
    ns = sum(p.size for p in jax.tree_util.tree_leaves(state["net"]))
    assert ns == (4 + 1) * 8 + 9 * 8 + 9 * 8          # features (n, t), 2 x 8, 8 outputs
    assert ns != sum(p.size for p in jax.tree_util.tree_leaves(bstate["net"]))
    batch = make_batch(jax.random.PRNGKey(1), cfg)
    g = jax.grad(lambda st: total_loss(st, batch, cfg, model, exact_fields=exact)[0])(state)
    gn = float(jnp.sqrt(sum(jnp.sum(v ** 2) for v in jax.tree_util.tree_leaves(g["net"]))))
    assert np.isfinite(gn) and gn > 0.0


def test_a_nonzero_correction_enters_as_the_formula_says(tmp_path):
    _, bmodel, bstate = _base_run(str(tmp_path))
    cfg = _staged(str(tmp_path))
    model, state, _ = build(cfg)
    net = jax.tree_util.tree_map(lambda p: p + 0.1, state["net"])
    xs = sample_shell(jax.random.PRNGKey(5), 6, cfg)
    f0 = bmodel.apply(bstate["net"], xs)
    f = model.apply(net, xs)
    fc = model.corr.apply({"params": net["params"]["corr"]}, xs)
    np.testing.assert_allclose(f.h, f0.h + EPS * (fc.h - jnp.eye(3)), rtol=0, atol=1e-15)
    np.testing.assert_allclose(f.lam, f0.lam * jnp.exp(EPS * fc.lam), rtol=1e-14)   # corr hands over u_c
    np.testing.assert_allclose(f.psi, f0.psi + EPS * fc.psi, rtol=0, atol=1e-15)
    d = np.asarray(f.h - f0.h)
    assert np.max(np.abs(d)) > 1e-6                               # it is not zero,
    np.testing.assert_array_equal(d, np.swapaxes(d, -1, -2))      # symmetric,
    assert np.max(np.abs(d[:, 0, 1])) > 1e-7                      # and not of the axisymmetric form


def test_rebuilt_from_its_config_also_from_the_remote_copy(tmp_path):
    root = str(tmp_path / "runs")
    os.makedirs(root)
    _base_run(root)
    cfg = _staged(root)
    model, state, _ = build(cfg)
    os.makedirs(cfg.outdir, exist_ok=True)
    with open(os.path.join(cfg.outdir, "config.json"), "w") as fh:
        json.dump(dataclasses.asdict(cfg), fh)
    net = jax.tree_util.tree_map(lambda p: p + 0.1, state["net"])
    with open(os.path.join(cfg.outdir, "params.pkl"), "wb") as fh:
        pickle.dump({"net": net}, fh)
    xs = sample_shell(jax.random.PRNGKey(9), 4, cfg)
    want = model.apply(net, xs)
    c2, m2, s2 = load_run(cfg.outdir)
    np.testing.assert_array_equal(np.asarray(m2.apply(s2["net"], xs).h), np.asarray(want.h))
    os.makedirs(os.path.join(root, "_remote"))
    os.rename(os.path.join(root, "base"), os.path.join(root, "_remote", "base"))
    c3, m3, s3 = load_run(cfg.outdir)
    np.testing.assert_array_equal(np.asarray(m3.apply(s3["net"], xs).psi), np.asarray(want.psi))


def test_a_first_stage_of_another_family_is_refused(tmp_path):
    ax = [("axisym_hybrid" if f == "hybrid" else f) for f in BASE]
    ax = [f for i, f in enumerate(ax) if f not in ("--rotate-deg", "--rot-pin")
          and ax[i - 1] not in ("--rotate-deg", "--rot-pin")]
    _base_run(str(tmp_path), ax)
    with pytest.raises(SystemExit, match="first stage must be a hybrid run"):
        build(_staged(str(tmp_path)))

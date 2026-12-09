"""--stage-base on an axisymmetric stationary run: model.StagedCorrection.

    h = h_0 + eps (h_c - delta),   lambda = lambda_0 lambda_c^eps,   psi = psi_0 + eps psi_c

with (h_c, lambda_c, psi_c) a second AxisymHybridNet whose last layer starts at zero.  Pinned here:
the stage starts EXACTLY at the first stage; only the correction is trained, and the loss has a
gradient in it; a nonzero correction enters as the formula says and keeps the reflection parity of
psi; a staged run is rebuilt from its config (also from the runs/_remote copy of its base).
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

from stationary.evaluate import load_run
from stationary.losses import total_loss
from stationary.model import StagedCorrection, point_fields
from stationary.problem import sample_shell
from stationary.train import build, make_batch, parse_args

BASE = ["--arch", "axisym_hybrid", "--depth", "2", "--width", "6", "--n-coll", "48", "--n-bnd", "16",
        "--n-bnd-outer", "16", "--decay-feature", "--no-figures", "--outer-bc", "robin",
        "--robin-orders", "h=3,lam=3", "--no-robin-G",
        "--eq-weights", "compat=0,ricci=1,gauge=1,lam_eq=1", "--scale-exps", "3,4,3,4",
        "--outer-shell-fracs", "1.0", "--no-pin-h-robin", "--no-pin-lam",
        "--kerr", "--kerr-M", "0.5", "--kerr-a", "0.3", "--rho-in", "1.0", "--rho-out", "10.0",
        "--com-pin", "1,3,10"]
EPS = 1e-3


def _base_run(root):
    cfg = parse_args(BASE + ["--outdir", os.path.join(root, "base")])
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
    fb, fs = point_fields(bmodel, bstate["net"]), point_fields(model, state["net"])
    for x in sample_shell(jax.random.PRNGKey(3), 6, cfg):
        a, b = fb(x), fs(x)
        for k in ("h", "lam", "psi", "G"):
            np.testing.assert_array_equal(np.asarray(getattr(b, k)), np.asarray(getattr(a, k)), err_msg=k)


def test_the_random_start_is_the_first_stage_plus_a_perturbation_of_order_eps(tmp_path):
    _, bmodel, bstate = _base_run(str(tmp_path))
    cfg = _staged(str(tmp_path), ["--stage-out-std", "1e-2"])
    model, state, _ = build(cfg)
    xs = sample_shell(jax.random.PRNGKey(3), 6, cfg)
    d = float(jnp.max(jnp.abs(model.apply(state["net"], xs).h - bmodel.apply(bstate["net"], xs).h)))
    assert 0.0 < d < EPS                                          # eps times an output of order 1e-2


def test_trains_the_correction_only_and_the_loss_sees_it(tmp_path):
    _, _, bstate = _base_run(str(tmp_path))
    cfg = _staged(str(tmp_path))
    model, state, exact = build(cfg)
    ns = sum(p.size for p in jax.tree_util.tree_leaves(state["net"]))
    assert ns == (3 + 1) * 8 + 9 * 8 + 9 * 6          # features (t, mu, rho_in/rho), 2 x 8, 6 outputs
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
    assert float(jnp.max(jnp.abs(f.h - f0.h))) > 1e-6            # and it is not zero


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
    # the base moved to runs/_remote/base, as after an rsync from the cluster
    os.makedirs(os.path.join(root, "_remote"))
    os.rename(os.path.join(root, "base"), os.path.join(root, "_remote", "base"))
    c3, m3, s3 = load_run(cfg.outdir)
    np.testing.assert_array_equal(np.asarray(m3.apply(s3["net"], xs).psi), np.asarray(want.psi))


# ---- --config-from: the second stage takes the first stage's problem from its config.json ----

STATIC = ["--arch", "axisym_hybrid", "--depth", "2", "--width", "6", "--n-coll", "48", "--n-bnd", "16",
          "--n-bnd-outer", "16", "--decay-feature", "--no-figures", "--outer-bc", "robin",
          "--robin-orders", "h=3,lam=3", "--no-robin-G",
          "--eq-weights", "compat=0,ricci=1,gauge=1,lam_eq=1", "--scale-exps", "3,4,3,4",
          "--outer-shell-fracs", "1.0", "--no-pin-h-robin", "--no-pin-lam",
          "--R0", "0.5773502691896258", "--rho-in", "1.0", "--rho-out", "100.0", "--inner-radius", "1.0",
          "--lam0", "0.33333333333333337", "--lam-inf", "1.0", "--ref-solution", "--ref-asymptotic", "1.0",
          "--com-pin", "1,1.5,3,10,30,100", "--lam-bc-S2", "-0.08333333333333333", "--seed", "3"]
STAGE = ["--stage-eps", str(EPS), "--stage-first-scale", "3", "--width", "8", "--n-coll", "96",
         "--steps", "0", "--resample-every", "100", "--rar-frac", "0.5", "--qn-like-for-like",
         "--qn-stuck-tol", "0"]


def _save_base(root, flags):
    cfg = parse_args(flags + ["--outdir", os.path.join(root, "base")])
    model, state, _ = build(cfg)
    state["net"] = jax.tree_util.tree_map(lambda p: p + 0.05, state["net"])
    os.makedirs(cfg.outdir, exist_ok=True)
    with open(os.path.join(cfg.outdir, "config.json"), "w") as fh:
        json.dump(dataclasses.asdict(cfg), fh)
    with open(os.path.join(cfg.outdir, "params.pkl"), "wb") as fh:
        pickle.dump(state, fh)
    return cfg, model, state


def _from(root, extra=()):
    base = os.path.join(root, "base")
    return parse_args(["--config-from", base, "--stage-base", base,
                       "--outdir", os.path.join(root, "stage")] + STAGE + list(extra))


def test_config_from_gives_the_first_stages_problem_and_the_stages_flags(tmp_path):
    for flags in (STATIC, BASE):                       # the static quadrupole problem, and Kerr
        root = str(tmp_path / ("static" if flags is STATIC else "kerr"))
        bcfg, _, _ = _save_base(root, flags)
        cfg = _from(root)
        same = parse_args(flags + ["--outdir", os.path.join(root, "stage"), "--stage-base",
                                   os.path.join(root, "base")] + STAGE)
        a, b = dataclasses.asdict(cfg), dataclasses.asdict(same)
        assert {k for k in a if json.dumps(a[k]) != json.dumps(b[k])} == set()    # = the flags written out
        d = dataclasses.asdict(bcfg)
        differ = {k for k in a if json.dumps(a[k]) != json.dumps(d[k])}
        assert differ == {"outdir", "stage_base", "stage_eps", "stage_first_scale", "width", "n_coll",
                          "steps", "resample_every", "rar_frac", "qn_stuck_tol"}


def test_a_static_second_stage_starts_exactly_at_its_first_stage(tmp_path):
    _, bmodel, bstate = _save_base(str(tmp_path), STATIC)
    cfg = _from(str(tmp_path))
    model, state, exact = build(cfg)
    assert isinstance(model, StagedCorrection) and not model.stationary
    xs = sample_shell(jax.random.PRNGKey(3), 6, cfg)
    f0, f = bmodel.apply(bstate["net"], xs), model.apply(state["net"], xs)
    np.testing.assert_array_equal(np.asarray(f.h), np.asarray(f0.h))
    np.testing.assert_array_equal(np.asarray(f.lam), np.asarray(f0.lam))
    batch = make_batch(jax.random.PRNGKey(1), cfg)
    g = jax.grad(lambda st: total_loss(st, batch, cfg, model, exact_fields=exact)[0])(state)
    gn = float(jnp.sqrt(sum(jnp.sum(v ** 2) for v in jax.tree_util.tree_leaves(g["net"]))))
    assert np.isfinite(gn) and gn > 0.0


def test_a_stage_is_not_inherited_and_the_outdir_is_required(tmp_path):
    import pytest
    root = str(tmp_path)
    _save_base(root, BASE)
    cfg = _from(root)
    os.makedirs(cfg.outdir, exist_ok=True)
    with open(os.path.join(cfg.outdir, "config.json"), "w") as fh:
        json.dump({**dataclasses.asdict(cfg), "init_from": "runs/earlier_w1/params.pkl",
                   "resume": "auto"}, fh)                    # as the runs made in stages have
    again = parse_args(["--config-from", cfg.outdir, "--outdir", os.path.join(root, "third")])
    assert again.stage_base is None and again.stage_first_scale == 1.0 and again.width == 8
    assert again.init_from is None and again.resume is None
    with pytest.raises(SystemExit, match="needs --outdir"):
        parse_args(["--config-from", os.path.join(root, "base")])

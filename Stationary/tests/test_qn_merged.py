"""The SSBroyden phase on the merged Crunch of 2026-10-17 (`--qn-crunch merged`, the default).

The merged `Crunch/Optimizers/minimize_backtracking.py` (the collaborators' merge, the one SBH uses)
has a different interface from the legacy one: `minimize(fun_val, fun_val_grad, x0, options)`, a
Python loop around two jitted functions, no status code, and line searches that never fail (Armijo
stops at alphamin and takes that step).  What the phase must do with it:

* hand it the loss and the loss+gradient of the SAME objective;
* carry the block's inverse Hessian whenever the block lowered the loss -- the legacy rule
  (`status == 0`, i.e. converged) dropped it after every normal block, so the next one restarted
  from the unscaled identity;
* after a block that did not lower the loss, restart from the identity with initial_scale, and
  stop after `plateau_patience` such blocks (the stall guard);
* never retrace: batch and weights are arguments of the jitted functions, so neither the next block
  nor a resample compiles anything new.
"""
from __future__ import annotations

import re
import types

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from stationary import train as T
from stationary.train import parse_args

TINY = ["--arch", "sym_hybrid", "--n-coll", "32", "--n-bnd", "8",
        "--width", "4", "--depth", "2", "--no-figures", "--qn-crunch", "merged"]
MARK = 0.25            # the H a successful fake block returns


def _fake_run(tmp_path, monkeypatch, improve, nblocks=4, patience=3):
    calls = []
    state = {"f": None}

    def fake_minimize(fun_val, fun_val_grad, x0, options):
        v = float(fun_val(x0))
        vg, g = fun_val_grad(x0)
        calls.append({"H": np.asarray(options["initial_H"]), "scale": options["initial_scale"],
                      "v": v, "vg": float(vg), "g": np.asarray(g), "opts": dict(options)})
        state["f"] = (v if state["f"] is None else state["f"]) * (0.5 if improve else 1.0)
        n = int(np.asarray(x0).size)
        return types.SimpleNamespace(x=x0, fun=state["f"], nit=jnp.array(options["maxiter"]),
                                     hess_inv=MARK * jnp.eye(n),
                                     stats={"n_update": 1, "n_skip": 0, "n_first": 0})

    monkeypatch.setattr(T, "_crunch_minimize", lambda *a, **k: (fake_minimize, "test-fake"))
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0",
                            "--lbfgs-steps", str(10 * nblocks), "--qn-block", "10",
                            "--plateau-patience", str(patience), "--plateau-min-iters", "-1"])
    T.train(cfg, verbose=False)
    return calls


def test_the_two_callables_are_the_same_objective(tmp_path, monkeypatch):
    calls = _fake_run(tmp_path, monkeypatch, improve=True, nblocks=1)
    c = calls[0]
    assert np.isclose(c["v"], c["vg"], rtol=1e-12), "fun_val and fun_val_grad disagree"
    assert c["g"].shape == c["H"].shape[:1] and np.all(np.isfinite(c["g"]))
    o = c["opts"]
    assert o["update_method"] == "ssbroyden2" and o["scale_invariant"] is True
    assert o["line_search"] in ("armijo", "wolfe") and o["max_iter"] == 100


def test_a_block_that_lowered_the_loss_carries_its_hessian(tmp_path, monkeypatch):
    calls = _fake_run(tmp_path, monkeypatch, improve=True)
    assert len(calls) == 4
    assert calls[0]["scale"] is True and np.allclose(calls[0]["H"], np.eye(len(calls[0]["H"])))
    for c in calls[1:]:
        assert np.allclose(c["H"], MARK * np.eye(len(c["H"]))), \
            "a block that ran out of iterations (status 1) did not hand its H to the next"
        assert c["scale"] is False


def test_a_block_that_did_not_move_restarts_from_the_scaled_identity_and_stalls(tmp_path,
                                                                                 monkeypatch):
    calls = _fake_run(tmp_path, monkeypatch, improve=False, nblocks=10, patience=3)
    assert len(calls) == 3, f"{len(calls)} blocks ran; the stall guard should stop after 3"
    for c in calls[1:]:
        assert np.allclose(c["H"], np.eye(len(c["H"]))), "the no-progress block's H was carried"
        assert c["scale"] is True, "the retry must rescale the identity's first step"


def test_the_real_merged_crunch_runs_and_never_retraces(tmp_path, capsys):
    minimize, where = T._crunch_minimize(linesearch="armijo", impl="merged")
    if minimize is None:
        pytest.skip(f"no merged Crunch here: {where}")
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "5",
                            "--lbfgs-steps", "40", "--qn-block", "10", "--resample-every", "10",
                            "--plateau-min-iters", "-1", "--log-resources"])
    T.train(cfg, verbose=True)
    out = capsys.readouterr().out
    traces = [int(t) for t in re.findall(r"resources: traces=(\d+)", out)]
    assert len(traces) == 4, out[-2000:]
    assert len(set(traces)) == 1, f"the objective was retraced across blocks/resamples: {traces}"
    assert "[resample" in out, "the run did not resample, so the test proves nothing"
    m = re.search(r"SSBroyden: loss (\S+) -> (\S+) in", out)
    assert m and float(m.group(2)) < float(m.group(1)), "the merged phase did not lower the loss"


def test_a_non_finite_block_is_rejected(tmp_path, monkeypatch):
    """qp_nocom_w1 (2026-10-26): one block came back NaN (a strong-Wolfe step into overflow) and
    the phase carried the NaN state to the end.  A non-finite block must leave the parameters
    where they were, restart from the scaled identity, and not end the run NaN."""
    calls = []

    def fake_minimize(fun_val, fun_val_grad, x0, options):
        calls.append({"x": np.asarray(x0), "H": np.asarray(options["initial_H"]),
                      "scale": options["initial_scale"]})
        n = int(np.asarray(x0).size)
        if len(calls) == 2:                                   # the second block blows up
            return types.SimpleNamespace(x=x0 * jnp.nan, fun=jnp.nan,
                                         nit=jnp.array(options["maxiter"]),
                                         hess_inv=jnp.eye(n), stats={"n_update": 0, "n_skip": 0, "n_first": 0})
        v = float(fun_val(x0))
        return types.SimpleNamespace(x=x0 * 0.999, fun=0.5 * v, nit=jnp.array(options["maxiter"]),
                                     hess_inv=MARK * jnp.eye(n),
                                     stats={"n_update": 1, "n_skip": 0, "n_first": 0})

    monkeypatch.setattr(T, "_crunch_minimize", lambda *a, **k: (fake_minimize, "test-fake"))
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0",
                            "--lbfgs-steps", "40", "--qn-block", "10", "--plateau-min-iters", "-1",
                            "--resample-every", "0"])
    T.train(cfg, verbose=False)
    assert len(calls) == 4
    assert np.allclose(calls[2]["x"], calls[1]["x"]), "the NaN block's result was kept"
    assert np.allclose(calls[2]["H"], np.eye(len(calls[2]["H"]))) and calls[2]["scale"] is True
    import json
    hist = json.load(open(tmp_path / "run" / "history.json"))
    assert all(np.isfinite(r["loss"]) for r in hist), "a NaN loss reached the history"


def _rising_run(tmp_path, monkeypatch, extra):
    calls = []

    def fake_minimize(fun_val, fun_val_grad, x0, options):
        calls.append({"x": np.asarray(x0), "H": np.asarray(options["initial_H"]), "v": float(fun_val(x0))})
        n = int(np.asarray(x0).size)
        if len(calls) == 2:                                   # the second block ends far above its start
            return types.SimpleNamespace(x=x0 * 1.5, fun=jnp.array(1e4 * calls[-1]["v"]),
                                         nit=jnp.array(options["maxiter"]), hess_inv=MARK * jnp.eye(n),
                                         stats={"n_update": 1, "n_skip": 0, "n_first": 0})
        return types.SimpleNamespace(x=x0 * 0.999, fun=jnp.array(0.5 * calls[-1]["v"]),
                                     nit=jnp.array(options["maxiter"]), hess_inv=MARK * jnp.eye(n),
                                     stats={"n_update": 1, "n_skip": 0, "n_first": 0})

    monkeypatch.setattr(T, "_crunch_minimize", lambda *a, **k: (fake_minimize, "test-fake"))
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0",
                            "--lbfgs-steps", "40", "--qn-block", "10", "--plateau-min-iters", "-1",
                            "--resample-every", "1000"] + extra)
    T.train(cfg, verbose=False)
    return calls


def test_a_block_that_ends_above_its_start_is_rejected(tmp_path, monkeypatch):
    """wr_prod_st2_rar (2026-12-10): a failed strong-Wolfe search handed back a point 1e18 times
    higher and the block was kept.  Such a block must leave the parameters where they were, give
    the next block the identity and another sample."""
    calls = _rising_run(tmp_path, monkeypatch, [])
    assert np.allclose(calls[2]["x"], calls[1]["x"]), "the block that raised the loss was kept"
    assert np.allclose(calls[2]["H"], np.eye(len(calls[2]["H"])))
    assert calls[2]["v"] != calls[1]["v"], "the retry ran on the same sample"


def test_the_rejection_can_be_switched_off(tmp_path, monkeypatch):
    calls = _rising_run(tmp_path, monkeypatch, ["--no-qn-reject-increase"])
    assert np.allclose(calls[2]["x"], 1.5 * calls[1]["x"])
    assert np.allclose(calls[2]["H"], np.eye(len(calls[2]["H"]))), "a block that rose still restarts"


def test_the_block_after_a_non_finite_one_runs_on_another_sample(tmp_path, monkeypatch):
    """kerr_a06_r100_st2_rar (2026-12-09): a rejected block does not advance the iteration
    counter, so the next block was handed the same sample, failed the same way, and three of them
    ended the phase.  The retry must draw another sample, and the rejected block must leave its
    starting point and sample on disk."""
    calls = []

    def fake_minimize(fun_val, fun_val_grad, x0, options):
        calls.append({"x": np.asarray(x0), "v": float(fun_val(x0))})
        n = int(np.asarray(x0).size)
        if len(calls) == 2:
            return types.SimpleNamespace(x=x0 * jnp.nan, fun=jnp.nan,
                                         nit=jnp.array(options["maxiter"]),
                                         hess_inv=jnp.eye(n), stats={"n_update": 0, "n_skip": 0, "n_first": 0})
        return types.SimpleNamespace(x=x0, fun=0.5 * calls[-1]["v"], nit=jnp.array(options["maxiter"]),
                                     hess_inv=MARK * jnp.eye(n),
                                     stats={"n_update": 1, "n_skip": 0, "n_first": 0})

    monkeypatch.setattr(T, "_crunch_minimize", lambda *a, **k: (fake_minimize, "test-fake"))
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0",
                            "--lbfgs-steps", "40", "--qn-block", "10", "--plateau-min-iters", "-1",
                            "--resample-every", "1000"])
    T.train(cfg, verbose=False)
    assert np.allclose(calls[2]["x"], calls[1]["x"])
    assert calls[0]["v"] == calls[1]["v"], "no resampling point was due: blocks 1 and 2 share a sample"
    assert calls[2]["v"] != calls[1]["v"], "the retry ran on the sample that had just failed"
    dump = np.load(tmp_path / "run" / "nonfinite_block0002.npz")
    assert np.allclose(dump["x"], calls[1]["x"])


def _noisy_run(tmp_path, monkeypatch, extra):
    """A phase that redraws its sample every block and lowers the loss by 0.1% per block: far
    less than the sample-to-sample scatter of a 32-point sample."""
    calls = []

    def fake_minimize(fun_val, fun_val_grad, x0, options):
        v = float(fun_val(x0))
        calls.append({"H": np.asarray(options["initial_H"]), "v": v})
        n = int(np.asarray(x0).size)
        return types.SimpleNamespace(x=x0, fun=0.999 * v, nit=jnp.array(options["maxiter"]),
                                     hess_inv=MARK * jnp.eye(n),
                                     stats={"n_update": 1, "n_skip": 0, "n_first": 0})

    monkeypatch.setattr(T, "_crunch_minimize", lambda *a, **k: (fake_minimize, "test-fake"))
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0",
                            "--lbfgs-steps", "120", "--qn-block", "10", "--plateau-min-iters", "-1",
                            "--resample-every", "10"] + extra)
    T.train(cfg, verbose=False)
    return calls


def test_a_redraw_does_not_cost_the_hessian(tmp_path, monkeypatch):
    """Every Kerr run of 2026-12-08/09 dropped its inverse Hessian in 7-16% of its blocks, and
    kerr_a06_r100_rs100_one stopped as "stalled": the block rules compared a block's final loss
    with the previous block's loss ON THE PREVIOUS SAMPLE.  Each block here lowers the loss on its
    own sample, so every one must hand its H on and the phase must run to its cap."""
    calls = _noisy_run(tmp_path, monkeypatch, ["--qn-stuck-tol", "0"])
    assert len(calls) == 12, "the stall rule stopped a phase whose every block lowered the loss"
    vs = [c["v"] for c in calls]
    assert any(b > a for a, b in zip(vs, vs[1:])), "the test needs sample scatter above the descent"
    for c in calls[1:]:
        assert np.allclose(c["H"], MARK * np.eye(len(c["H"]))), "a redraw discarded the Hessian"


def test_the_old_block_rule_compares_across_the_redraw(tmp_path, monkeypatch):
    """The rule of every run made up to 2026-12-09, now behind --qn-old-block-rule: a block's
    final loss against the previous block's on ANOTHER sample, so sample scatter drops H."""
    calls = _noisy_run(tmp_path, monkeypatch, ["--qn-old-block-rule"])
    assert any(np.allclose(c["H"], np.eye(len(c["H"]))) for c in calls[1:])


def test_the_restart_rule_is_the_default():
    """Author's decision, 2026-12-09: keep H, restart after a block that gained less than 0.1%."""
    from stationary.problem import Config
    from stationary.train import parse_args
    import pytest
    c = Config()
    assert c.qn_like_for_like is True and c.qn_stuck_tol == 1e-3
    c = parse_args(["--outdir", "x"])
    assert c.qn_like_for_like is True and c.qn_stuck_tol == 1e-3
    assert parse_args(["--outdir", "x", "--qn-restart-tol", "0"]).qn_stuck_tol == 0.0
    assert parse_args(["--outdir", "x", "--qn-old-block-rule"]).qn_like_for_like is False
    with pytest.raises(SystemExit):
        parse_args(["--outdir", "x", "--qn-old-block-rule", "--qn-like-for-like"])


def test_a_stuck_block_restarts_from_the_identity(tmp_path, monkeypatch):
    """The restart rule with tolerance 1%: every block here lowers its loss by 0.1%, less than the
    tolerance, so every next block starts from the identity and the stall rule ends the phase."""
    calls = _noisy_run(tmp_path, monkeypatch, ["--qn-stuck-tol", "1e-2"])
    assert len(calls) == 3, "three stuck blocks in a row are a stall"
    for c in calls[1:]:
        assert np.allclose(c["H"], np.eye(len(c["H"])))


def test_the_identity_scaled_by_the_loss(tmp_path, monkeypatch):
    """wr_prod_st2_rar (2026-12-10): in a second stage a step -g changes the loss by less than its
    rounding.  With --qn-identity-scale loss a block that starts from the identity is handed
    H = (f/|g|^2) I and the optimizer's rescaling at the first curvature pair; a block that carries
    its inverse Hessian is not touched."""
    calls = []

    def fake_minimize(fun_val, fun_val_grad, x0, options):
        f, g = fun_val_grad(x0)
        calls.append({"H": np.asarray(options["initial_H"]), "f": float(f), "gg": float(jnp.vdot(g, g)),
                      "rescale": options["rescale_carried"]})
        n = int(np.asarray(x0).size)
        return types.SimpleNamespace(x=x0 * 0.999, fun=jnp.array(0.5 * float(f)),
                                     nit=jnp.array(options["maxiter"]), hess_inv=MARK * jnp.eye(n),
                                     stats={"n_update": 1, "n_skip": 0, "n_first": 0})

    monkeypatch.setattr(T, "_crunch_minimize", lambda *a, **k: (fake_minimize, "test-fake"))
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0",
                            "--lbfgs-steps", "20", "--qn-block", "10", "--plateau-min-iters", "-1",
                            "--resample-every", "0", "--qn-identity-scale", "loss"])
    T.train(cfg, verbose=False)
    n = len(calls[0]["H"])
    c = calls[0]["f"] / calls[0]["gg"]
    assert np.allclose(calls[0]["H"], c * np.eye(n), rtol=1e-12) and calls[0]["rescale"] is True
    assert np.allclose(calls[1]["H"], MARK * np.eye(n)) and calls[1]["rescale"] is False


def test_the_real_optimizer_descends_from_the_scaled_identity(tmp_path):
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0", "--qn-method", "ssbroyden",
                            "--qn-linesearch", "wolfe", "--lbfgs-steps", "30", "--qn-block", "10",
                            "--plateau-min-iters", "-1", "--resample-every", "0",
                            "--qn-identity-scale", "loss"])
    T.train(cfg, verbose=False)
    import json
    hist = json.load(open(tmp_path / "run" / "history.json"))
    assert hist[-1]["loss"] < 0.5 * hist[0]["loss"]


def _merged_crunch():
    """The module train.py runs (found by its own search), or skip."""
    import sys
    try:
        T._crunch_minimize(linesearch="wolfe", impl="merged")
    except Exception as exc:                      # no Crunch on this machine
        pytest.skip(f"no merged Crunch: {exc}")
    mod = sys.modules["Crunch.Optimizers.minimize_backtracking"]
    if not getattr(mod, "FIRST_ALPHA", False):
        pytest.skip("this Crunch has no first_alpha")
    return mod


def _eps_quadratic(eps, n=40):
    """A convex quadratic whose parameters act through a factor eps, as a second stage's do."""
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    A = jnp.asarray(Q @ np.diag(np.logspace(0, 3, n)) @ Q.T)
    b = jnp.asarray(rng.standard_normal(n))
    f = jax.jit(lambda x: 0.5 * (eps * x) @ A @ (eps * x) - b @ (eps * x))
    return f, jax.jit(jax.value_and_grad(f)), float(f(jnp.linalg.solve(A, b) / eps)), n


@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-7])
def test_first_alpha_gives_the_first_update_the_step_of_the_rescaled_matrix(eps):
    """The fault found in SBH's second stage (2026-12-25).  At the first pair the identity becomes
    c I, c = y.s / y.y, but the update was told the step length of the OLD matrix, so SSBroyden's
    s.B.s came out c times too large and its self-scaling enlarged H by about c once more.  With
    parameters that act through eps, c ~ 1 / eps^2: every later step is then accepted at a tiny
    fraction of the proposed one.  With first_alpha the run does not depend on eps."""
    Crunch = _merged_crunch()
    f, fg, fmin, n = _eps_quadratic(eps)
    opts = {"maxiter": 40, "gtol": 0.0, "initial_H": jnp.eye(n), "update_method": "ssbroyden2",
            "initial_scale": True, "line_search": "wolfe", "alphamin": 1e-15, "max_iter": 100,
            "scale_invariant": True}
    old = Crunch.minimize(f, fg, jnp.zeros(n), dict(opts))
    new = Crunch.minimize(f, fg, jnp.zeros(n), dict(opts, first_alpha=True))
    assert old.stats["first_scale"] == pytest.approx(new.stats["first_scale"])   # the same first pair
    assert new.stats["first_scale"] > 10.0                                       # c >> 1: the case at issue
    assert new.stats["alpha_med"] == 1.0 and new.stats["n_first"] > 20           # full steps
    assert old.stats["alpha_med"] < 0.1 and old.stats["n_first"] <= 2            # the fault
    # the fixed run is the same at every eps (2e-7 .. 4e-7 above the minimum after 40 iterations);
    # the faulty one is not: 2e-12 at eps = 1e-2 (c = 31, where the over-scaled H happens to help
    # on this quadratic), 1e-2 at 1e-4, and it leaves the minimum altogether at 1e-7
    assert float(new.fun) - fmin < 1e-5
    assert new.nfev + new.njev < old.nfev + old.njev


def test_first_alpha_changes_nothing_when_the_matrix_is_not_rescaled():
    Crunch = _merged_crunch()
    f, fg, _, n = _eps_quadratic(1e-2)
    opts = {"maxiter": 15, "gtol": 0.0, "initial_H": 3.0 * jnp.eye(n), "update_method": "ssbroyden2",
            "initial_scale": False, "line_search": "wolfe", "max_iter": 100, "scale_invariant": True}
    a = Crunch.minimize(f, fg, jnp.zeros(n), dict(opts))
    b = Crunch.minimize(f, fg, jnp.zeros(n), dict(opts, first_alpha=True))
    assert a.stats["first_scale"] == 1.0 and float(a.fun) == float(b.fun)
    assert bool(jnp.all(a.x == b.x))


# ---------------------------------------------------------------------------------------------
# --qn-noise-guard (2026-12-30): pairs within the rounding of the gradient stay out of H
# ---------------------------------------------------------------------------------------------
def _noisy_quadratic_blocks(guard, nblocks, n=20, cond=1e4, sigma=1e-9, block=50):
    """An ill-conditioned quadratic whose gradient carries a rounding-like noise (a new draw
    whenever a bit of x changes), minimised in blocks that carry H and move the minimum a little
    (the redrawn sample).  Returns per block (loss, 2-norm of H, median step, ls_failed)."""
    import zlib
    Crunch = _merged_crunch()
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ np.diag(np.logspace(0, np.log10(cond), n)) @ Q.T

    def noise(x):
        return sigma * np.random.default_rng(zlib.crc32(np.asarray(x).tobytes())).standard_normal(n)

    x, H, out = jnp.asarray(rng.standard_normal(n)), jnp.eye(n), []
    for k in range(nblocks):
        xs = 1e-7 * np.random.default_rng(100 + k).standard_normal(n)
        fv = lambda w, xs=xs: float(0.5 * (np.asarray(w) - xs) @ A @ (np.asarray(w) - xs))
        fvg = lambda w, xs=xs: (fv(w), jnp.asarray(A @ (np.asarray(w) - xs) + noise(w)))
        r = Crunch.minimize(fv, fvg, x, {"maxiter": block, "gtol": 0.0, "initial_H": H,
                                         "update_method": "ssbroyden2", "initial_scale": k == 0,
                                         "line_search": "wolfe", "alphamin": 1e-15, "max_iter": 100,
                                         "scale_invariant": True, "noise_guard": guard})
        x, H = r.x, r.hess_inv
        out.append((float(r.fun), float(jnp.linalg.norm(H, 2)), r.stats["alpha_med"],
                    bool(r.stats["ls_failed"])))
    return out


def test_the_noise_guard_keeps_rounding_pairs_out_of_the_inverse_hessian():
    """The end of the second stages at S2 = -1/24 and -1/12 (NOTES, second-stage section, item
    19): once the gradient is at its rounding, a line search ends at a step of ~1e-15 that
    passes both Wolfe tests by rounding, and its pair (y = noise) multiplies H by 1e12 or more:
    from there on every step is ~1e-15 and the loss rises.  With the guard H stays of order one
    and every block returns to the floor."""
    if "noise_guard" not in (_merged_crunch().minimize.__doc__ or ""):
        pytest.skip("this Crunch has no noise_guard")
    plain = _noisy_quadratic_blocks(False, 40)
    assert max(h for _, h, _, _ in plain if np.isfinite(h)) > 1e6, \
        "the unguarded run was expected to blow its inverse Hessian up on this problem"
    assert not plain[-1][0] < 1e-12
    guarded = _noisy_quadratic_blocks(True, 40)
    assert max(h for _, h, _, _ in guarded) < 1e3
    assert all(f < 1e-12 for f, _, _, _ in guarded[2:]), "a guarded block did not get back to the floor"
    assert any(failed for _, _, _, failed in guarded), "no block ended on a rounding-limited search"


@pytest.mark.parametrize("eps", [1e-2, 1e-4])
def test_the_noise_guard_changes_nothing_far_from_the_rounding(eps):
    """Also at eps = 1e-4, where the first step ends at alphamax with the slope still negative:
    that pair misses the Wolfe curvature condition and is the one that tells H it is far too
    small.  A first version of the guard asked for that condition and threw the pair away; the
    -1/12 second stage then crawled at alphamax with H = I (probe 1202780)."""
    Crunch = _merged_crunch()
    f, fg, _, n = _eps_quadratic(eps)
    opts = {"maxiter": 15, "gtol": 0.0, "initial_H": jnp.eye(n), "update_method": "ssbroyden2",
            "initial_scale": True, "line_search": "wolfe", "max_iter": 100, "scale_invariant": True}
    a = Crunch.minimize(f, fg, jnp.zeros(n) + 0.3, dict(opts))
    b = Crunch.minimize(f, fg, jnp.zeros(n) + 0.3, dict(opts, noise_guard=True))
    assert not b.stats["ls_failed"] and b.stats["n_noise"] == 0
    assert b.stats["first_scale"] == a.stats["first_scale"] and b.stats["n_update"] == 15
    assert float(a.fun) == float(b.fun) and bool(jnp.all(a.x == b.x))
    assert b.njev == a.njev + 5, "the guard costs five loss+gradients per call (the rounding probes)"


def test_the_noise_guard_measures_the_rounding_that_four_ulp_do_not_show():
    """The full -1/12 second stage with the first guard (job 1202787; NOTES, second-stage section,
    items 20 and 21): a change of x by 4 ulp re-rounds only part of the computation, the measured
    eps_g was 10 to 100 times below the rounding a real step meets, and a rounding pair passed
    |y| >= 10 eps_g.  Here the noise of the gradient is a fixed function of x on a lattice of
    1e-12 and x starts at the centre of a cell: 4 ulp never leave it, a step of 1e-12 |x| does."""
    import zlib
    Crunch = _merged_crunch()
    n, sigma, cell = 30, 1e-6, 1e-12
    rng = np.random.default_rng(3)
    A = np.diag(np.linspace(1.0, 3.0, n))
    x0 = jnp.asarray((np.floor((1.0 + rng.random(n)) / cell) + 0.5) * cell)

    def noise(x):
        key = np.floor(np.asarray(x) / cell).astype(np.int64).tobytes()
        return sigma * np.random.default_rng(zlib.crc32(key)).standard_normal(n)

    fv = lambda w: float(0.5 * np.asarray(w) @ A @ np.asarray(w))
    fvg = lambda w: (fv(w), jnp.asarray(A @ np.asarray(w) + noise(w)))
    opts = {"maxiter": 1, "gtol": 0.0, "initial_H": jnp.eye(n), "update_method": "ssbroyden2",
            "initial_scale": True, "line_search": "wolfe", "max_iter": 100, "scale_invariant": True,
            "noise_guard": True}
    r = Crunch.minimize(fv, fvg, x0, dict(opts))
    full = sigma * np.sqrt(n)                       # the norm of one draw of the noise
    assert r.stats["eps_g_ulp"] < 1e-3 * full, "4 ulp were expected to stay inside one cell"
    assert 0.3 * full < r.stats["eps_g"] < 3.0 * full
    old = Crunch.minimize(fv, fvg, x0, dict(opts, noise_delta=0.0))
    assert old.stats["eps_g"] == old.stats["eps_g_ulp"] and old.njev == r.njev - 4


def test_a_rounding_limited_block_ends_the_block_not_the_phase(tmp_path, monkeypatch):
    """A block whose search ended in rounding (stats['ls_failed']) has nit < block.  Without a
    status of its own that read as "converged" and ended the phase.  It must instead hand its H
    (never touched by the failed pair) to the next block, which runs on a new sample; three such
    blocks in a row without any gain are a stall."""
    calls = []

    def fake_minimize(fun_val, fun_val_grad, x0, options):
        v = float(fun_val(x0))
        calls.append({"H": np.asarray(options["initial_H"]), "v": v, "guard": options.get("noise_guard")})
        n = int(np.asarray(x0).size)
        gain = 0.5 if len(calls) <= 2 else 1.0
        return types.SimpleNamespace(x=x0, fun=gain * v, nit=jnp.array(3), hess_inv=MARK * jnp.eye(n),
                                     stats={"n_update": 1, "n_skip": 0, "n_first": 0,
                                            "ls_failed": True, "n_noise": 2, "eps_g": 1e-12})

    monkeypatch.setattr(T, "_crunch_minimize", lambda *a, **k: (fake_minimize, "test-fake"))
    cfg = parse_args(TINY + ["--outdir", str(tmp_path / "run"), "--steps", "0",
                            "--lbfgs-steps", "200", "--qn-block", "10", "--plateau-min-iters", "-1",
                            "--resample-every", "1000", "--qn-noise-guard", "--plateau-patience", "3"])
    T.train(cfg, verbose=False)
    assert all(c["guard"] is True for c in calls)
    # blocks 1 and 2 gained, blocks 3, 4, 5 did not: the stall rule ends the phase after five
    assert len(calls) == 5, f"{len(calls)} blocks ran"
    assert np.allclose(calls[1]["H"], MARK * np.eye(calls[1]["H"].shape[0])), "H was not carried"
    assert np.allclose(calls[3]["H"], MARK * np.eye(calls[3]["H"].shape[0])), \
        "a rounding-limited block without gain dropped its H"
    assert len({c["v"] for c in calls}) == len(calls), \
        "a block after a rounding-limited one ran on the same sample"

#!/usr/bin/env python
"""Fit the network to EXACT Kerr in a Sobolev norm: the ceiling a PINN run is compared with.

    .venv/bin/python scripts/fit_kerr.py --out runs/<name> [--order 2] [--iters 20000] -- <train flags>

The flags after `--` are a Kerr run's training flags (the recipe's), so the network, the shell, the
sampling and the objective are exactly that run's.  The network is fitted, with no PDE in the loss,
to Kerr in the untwisted harmonic chart (stationary/kerr.py) in the dimensionless H^k norm

    L = sum_{m=0..k} mean_x | rho^m D^m (F_net - F_Kerr)(x) |^2,    F = (h packed, V, psi),

with D^m all m-th partial derivatives and x drawn as the run draws its collocation points, redrawn
every block (500 iterations).  k = 2 (the default) controls every term of the field equations, which
are second order; k = 3 also the outer Robin conditions.  Adam (--adam steps), then SSBroyden with the
strong-Wolfe search in blocks, stopped when the best fit loss on a fixed check sample fell by less than
--plateau-frac over --plateau-window blocks (best parameters restored).

Then, with the same tools as the runs: scripts/grade_kerr.py's chart and chart-independent errors and
the surface mass, and the run's own PINN loss (all its terms) on fresh samples.  Reading: the fitted
network's errors are what this network can represent; its PINN loss is what the PINN objective says of
a network that close to Kerr.  A PINN run with a lower loss but larger errors is being led by its
objective, not limited by the network.

Writes <out>/config.json, <out>/params.pkl (the fitted network: grade_kerr.py and --init-from read it)
and <out>/fit_kerr.json.  2026-12-09, Paper/NOTES.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from grade_kerr import grade, print_grade                              # noqa: E402
from stationary.geometry import apply_config, pack_sym                 # noqa: E402
from stationary.kerr import Kerr                                       # noqa: E402
from stationary.losses import OFFW, total_loss                         # noqa: E402
from stationary.model import point_fields                               # noqa: E402
from stationary.problem import sample_shell                             # noqa: E402
from stationary.train import (_crunch_minimize, exact_asset, make_batch, make_model,  # noqa: E402
                              parse_args, write_params)


def field_vec(h, V, psi):
    return jnp.concatenate([pack_sym(h) * OFFW, jnp.stack([V, psi])])


def jets(f, x, order):
    """[F, rho D F, rho^2 D^2 F, ...] of the vector function f at the point x, flattened."""
    rho = jnp.linalg.norm(x)
    out, g = [f(x)], f
    for m in range(1, order + 1):
        g = jax.jacfwd(g)
        out.append(rho ** m * g(x).reshape(-1))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    own, rest = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", type=int, default=2, help="Sobolev order k of the fit norm")
    ap.add_argument("--adam", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--iters", type=int, default=20000, help="SSBroyden iteration cap")
    ap.add_argument("--block", type=int, default=500, help="SSBroyden block = resampling period")
    ap.add_argument("--plateau-window", type=int, default=8)
    ap.add_argument("--plateau-frac", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=None, help="fit points per draw (default: the run's n_coll)")
    ap.add_argument("--samples", type=int, default=3, help="fresh samples for the PINN loss")
    a = ap.parse_args(own)

    cfg = parse_args(rest + ["--outdir", a.out])
    if not cfg.kerr:
        raise SystemExit("the training flags must describe a --kerr run")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w") as fh:
        json.dump(dataclasses.asdict(cfg), fh, indent=1, default=list)
    model = make_model(cfg)
    apply_config(cfg, derives_gamma=True)
    K = Kerr(cfg.kerr_M, cfg.kerr_a)
    n = a.n or cfg.n_coll

    def kerr_vec(x):
        V, psi = K.V_psi(x)
        return field_vec(K.h(x), V, psi)

    targets = jax.jit(jax.vmap(lambda x: jets(kerr_vec, x, a.order)))

    def draw(key):
        xs = sample_shell(key, n, cfg)
        return xs, targets(xs)

    params0 = model.init(jax.random.PRNGKey(cfg.seed), sample_shell(jax.random.PRNGKey(1), 8, cfg))
    flat0, unflat = jax.flatten_util.ravel_pytree(params0)

    def fit_loss(flat, xs, tg):
        p = unflat(flat)

        def net_vec(x):
            f = model.apply(p, x[None, :])
            return field_vec(f.h[0], f.lam[0], f.psi[0])

        J = jax.vmap(lambda x: jets(net_vec, x, a.order))(xs)
        return sum(jnp.mean(jnp.sum((J[m] - tg[m]) ** 2, axis=-1)) for m in range(a.order + 1))

    fv = jax.jit(fit_loss)
    fvg = jax.jit(jax.value_and_grad(fit_loss))
    check = draw(jax.random.PRNGKey(99))          # fixed sample: the plateau rule and the history
    t0 = time.time()
    hist = []

    # ---- Adam, redrawn every block
    opt = optax.adam(a.lr)
    x, st = flat0, opt.init(flat0)

    @jax.jit
    def step(x, st, xs, tg):
        v, g = jax.value_and_grad(fit_loss)(x, xs, tg)
        u, st = opt.update(g, st, x)
        return optax.apply_updates(x, u), st, v

    pts = None
    for it in range(a.adam):
        if it % a.block == 0:
            pts = draw(jax.random.PRNGKey(1000 + it))
        x, st, v = step(x, st, *pts)
        if (it + 1) % 500 == 0:
            c = float(fv(x, *check))
            hist.append((it + 1, c))
            print(f"[fit] adam {it + 1:6d}: fit loss {float(v):.3e}  check {c:.3e}  ({time.time() - t0:.0f}s)",
                  flush=True)

    # ---- SSBroyden, strong Wolfe, one block per draw
    minimize, where = _crunch_minimize(linesearch="wolfe", impl="merged")
    if minimize is None:
        raise SystemExit(f"no merged Crunch: {where}")
    nparam = x.size
    H = jnp.eye(nparam, dtype=x.dtype)
    best_x, best_c = x, float(fv(x, *check))
    bests = [best_c]
    print(f"[fit] SSBroyden (wolfe) from {where}: {nparam} parameters, {n} points, order {a.order}, "
          f"blocks of {a.block} up to {a.iters}", flush=True)
    for b in range(math.ceil(a.iters / a.block)):
        it0 = a.adam + b * a.block
        pts = draw(jax.random.PRNGKey(5000 + it0))
        f_start = float(fv(x, *pts))
        r = minimize(lambda w, _p=pts: fv(w, *_p), lambda w, _p=pts: fvg(w, *_p), x,
                     {"maxiter": a.block, "gtol": 0.0, "initial_H": H, "update_method": "ssbroyden2",
                      "initial_scale": b == 0, "line_search": "wolfe", "alphamin": 1e-15,
                      "max_iter": 100, "scale_invariant": True, "rescale_carried": False})
        ok = np.isfinite(float(r.fun)) and bool(jnp.all(jnp.isfinite(r.x)))
        if ok and float(r.fun) < f_start:
            x, H = r.x, r.hess_inv
        else:
            H = jnp.eye(nparam, dtype=x.dtype)
        c = float(fv(x, *check))
        hist.append((it0 + a.block, c))
        if c < best_c:
            best_x, best_c = x, c
        bests.append(best_c)
        print(f"[fit] block {b + 1:3d}: fit loss {float(r.fun):.3e}  check {c:.3e}  best {best_c:.3e}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
        w = a.plateau_window
        if len(bests) > w and bests[-1] > (1.0 - a.plateau_frac) * bests[-1 - w]:
            print(f"[fit] plateau: best fell by less than {a.plateau_frac:.0%} over {w} blocks", flush=True)
            break

    params = unflat(best_x)
    write_params(a.out, {"net": params})
    pf = point_fields(model, params)
    g = grade(pf, cfg)
    print_grade(g, f"{a.out} (H^{a.order} fit to Kerr)", tag="[fit]")

    ex = exact_asset(cfg)
    lam_inf = jnp.asarray(cfg.lam_inf if cfg.lam_inf is not None else cfg.lam_inf_init)
    floss = jax.jit(lambda bt: total_loss({"net": params}, bt, cfg, model, ex, lam_inf=lam_inf))
    pinn = []
    for i in range(a.samples):
        v, parts = floss(make_batch(jax.random.PRNGKey(424242 + 31 * i), cfg))
        pinn.append((float(v), {k: float(p) for k, p in parts.items()}))
    print(f"[fit] its PINN loss on {a.samples} fresh samples: " + " ".join(f"{v:.3e}" for v, _ in pinn),
          flush=True)
    print("[fit]   parts: " + "  ".join(f"{k}={v:.2e}" for k, v in pinn[0][1].items() if v), flush=True)
    out = dict(order=a.order, n=n, adam=a.adam, fit_check_best=best_c, history=hist,
               train_flags=rest, grade=g, pinn_loss=[v for v, _ in pinn], pinn_parts=pinn[0][1],
               seconds=time.time() - t0)
    with open(os.path.join(a.out, "fit_kerr.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""How much of a gradient difference is signal, as a function of the size of the step.

    .venv/bin/python scripts/gradient_noise.py runs/<run> [--params params.pkl] [--seed 90001]

At the state of a run, on one fresh sample, for steps d of relative size delta = |d| / |x| from
1e-16 to 1e-6 the loss and its gradient are taken at x + d and x - d and split into

    odd  part  (g(x+d) - g(x-d)) / 2        the response to the step (H d for a small step)
    even part  (g(x+d) + g(x-d)) / 2 - g(x)  what is left: rounding (and d.H'.d, negligible here)

both over |g(x)|.  A secant pair (s, y) of a quasi-Newton method carries curvature only where the
odd part is well above the even one.  Three kinds of step: every parameter changed by the
relative amount delta with random signs (what `--qn-noise-guard` measures at 4 units of
rounding), a random direction, and the direction of steepest descent.

Written for the end of Stationary's second stages (Paper/NOTES.md, second-stage section, items
19 to 21), where the inverse Hessian breaks on pairs that are rounding.
"""
import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stationary.evaluate import load_run  # noqa: E402
from stationary.geometry import apply_config  # noqa: E402
from stationary.losses import total_loss  # noqa: E402
from stationary.train import exact_asset, make_batch  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("run")
ap.add_argument("--params", default="params.pkl")
ap.add_argument("--seed", type=int, default=90001)
a = ap.parse_args()

cfg, model, state = load_run(a.run, a.params)[:3]
apply_config(cfg, derives_gamma=getattr(model, "derives_gamma", None))
ex = exact_asset(cfg)
lam_inf = jnp.asarray(cfg.lam_inf if cfg.lam_inf is not None else cfg.lam_inf_init)
b = make_batch(jax.random.PRNGKey(a.seed), cfg)
x0, unflat = jax.flatten_util.ravel_pytree(state)
VG = jax.jit(jax.value_and_grad(lambda x: total_loss(unflat(x), b, cfg, model, ex, lam_inf=lam_inf)[0]))
f0, g0 = VG(x0)
f0, gn, xn = float(f0), float(jnp.linalg.norm(g0)), float(jnp.linalg.norm(x0))
f0b, g0b = VG(x0)
print(f"[noise] {a.run} {a.params}: {x0.size} parameters, loss {f0:.6e}, |g| {gn:.3e}, |x| {xn:.3e}; "
      f"the same point again: |dg|/|g| {float(jnp.linalg.norm(g0b - g0)) / gn:.1e}", flush=True)
rng = np.random.default_rng(0)
sign = jnp.asarray(rng.choice([-1.0, 1.0], x0.size))
rnd = jnp.asarray(rng.standard_normal(x0.size))
kinds = [("every parameter by the relative amount, random signs", sign * jnp.abs(x0)),
         ("random direction", rnd), ("steepest descent", -g0)]
for name, d in kinds:
    d = d / float(jnp.linalg.norm(d)) * xn
    print(f"[noise] {name}\n[noise]   |d|/|x|   odd |dg|/|g|   even |dg|/|g|   odd/even    odd df/f     even df/f", flush=True)
    for k in range(-16, -5):
        delta = 10.0 ** k
        fp, gp = VG(x0 + delta * d)
        fm, gm = VG(x0 - delta * d)
        odd = float(jnp.linalg.norm(gp - gm)) / 2 / gn
        even = float(jnp.linalg.norm((gp + gm) / 2 - g0)) / gn
        print(f"[noise]   {delta:.0e}    {odd:.2e}       {even:.2e}        {odd / even if even > 0 else float('inf'):8.1e}   "
              f"{(float(fp) - float(fm)) / 2 / f0:+.2e}   {((float(fp) + float(fm)) / 2 - f0) / f0:+.2e}", flush=True)

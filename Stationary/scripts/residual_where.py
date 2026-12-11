#!/usr/bin/env python
"""Where does a run's interior loss sit, and how concentrated is it?

    .venv/bin/python scripts/residual_where.py runs/<run> [--n 262144] [--params params.pkl]
    .venv/bin/python scripts/residual_where.py runs/<run> --exact     # the rounding floor instead

Draws n points as training draws them (problem.sample_shell with the run's config, a seed no run
used), evaluates each point's own contribution to the interior loss (losses.pde_point_density: its
mean over a sample IS the interior loss on that sample) and prints

1. how concentrated the loss is: the share of the total carried by the top 0.01%, 0.1%, 1% and
   10% of the points, and the largest single contribution -- a sample of N points represents the
   loss only if no handful of points carries it (for a uniform density the top 1% carries 1%);
2. the loss of a sample of the TRAINING size, as its spread over the draws that fit in n;
3. where it sits: share of the total and mean density per bin of radius (equal in log rho) and of
   |cos(polar angle)| (equal in solid angle; the last bin is next to the axis), and the ten
   largest points.

Written for mn_b1_r100_st2_rar (2026-12-11): a stage whose every block gained 70 to 95% on its own
points and lost it on the next sample.  Writes <run>/residual_where.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stationary.evaluate import load_run                 # noqa: E402
from stationary.geometry import apply_config             # noqa: E402
from stationary.losses import pde_point_density          # noqa: E402
from stationary.problem import sample_shell              # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=262144)
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--nr", type=int, default=8)
    ap.add_argument("--nmu", type=int, default=5)
    ap.add_argument("--exact", action="store_true",
                    help="the run's EXACT solution (a --kerr / --mn-beta / --weyl run) instead of its "
                         "network: the rounding floor of the residual evaluation, point by point")
    a = ap.parse_args(argv)
    cfg, model, state = load_run(a.run, a.params)[:3]
    apply_config(cfg, derives_gamma=getattr(model, "derives_gamma", None))
    xs = np.asarray(sample_shell(jax.random.PRNGKey(424242), a.n, cfg))
    if a.exact:
        # the exact solution through the same residuals: what the evaluation itself contributes
        # (rounding), point by point -- the floor under any network's density
        from stationary.losses import default_weights, equation_keys, pde_raw
        from stationary.train import exact_asset
        ex, w = exact_asset(cfg), default_weights(cfg)

        def dens_exact(x):
            raw = pde_raw(ex, x, cfg)
            return sum(w[k] * jnp.mean(raw[k].reshape(raw[k].shape[0], -1) ** 2, axis=1)
                       for k in equation_keys(model))
        dens = jax.jit(dens_exact)
    else:
        dens = jax.jit(lambda x: pde_point_density(state, x, cfg, model))
    d = np.concatenate([np.asarray(dens(jnp.asarray(xs[i:i + a.chunk]))) for i in range(0, a.n, a.chunk)])
    ok = np.isfinite(d)
    tot = d[ok].sum()
    rho = np.linalg.norm(xs, axis=1)
    tilt = float(getattr(cfg, "weyl_rotate_deg", 0.0) or 0.0)
    axis = np.array([np.sin(np.deg2rad(tilt)), 0.0, np.cos(np.deg2rad(tilt))])
    mu = np.abs(xs @ axis) / rho
    name = os.path.basename(a.run.rstrip("/")) + (" -- THE EXACT SOLUTION, not the network" if a.exact else "")
    print(f"[where] {name}: {a.n} points, interior loss (mean density) {d[ok].mean():.3e}"
          + (f"   {int((~ok).sum())} non-finite points left out" if (~ok).any() else ""))
    srt = np.sort(d[ok])[::-1]
    conc = {}
    for q in (1e-4, 1e-3, 1e-2, 1e-1):
        k = max(1, int(round(q * len(srt))))
        conc[f"{q:g}"] = float(srt[:k].sum() / tot)
    print("[where] share of the loss carried by the top "
          + ",  ".join(f"{100 * float(q):g}% of the points: {100 * v:.1f}%" for q, v in conc.items())
          + f";  the largest point alone: {100 * srt[0] / tot:.2f}%  (median density {np.median(d[ok]):.2e})")
    m = int(cfg.n_coll)
    means = [float(np.mean(d[i:i + m][np.isfinite(d[i:i + m])])) for i in range(0, a.n - m + 1, m)]
    if len(means) > 1:
        print(f"[where] interior loss of {len(means)} samples of the training size ({m}): min {min(means):.3e}  "
              f"median {np.median(means):.3e}  max {max(means):.3e}  (max/min {max(means) / min(means):.1f})")
    re = np.geomspace(cfg.rho_in, cfg.rho_out, a.nr + 1)
    me = np.linspace(0.0, 1.0, a.nmu + 1)
    share = np.zeros((a.nr, a.nmu)); mean = np.zeros((a.nr, a.nmu))
    for i in range(a.nr):
        for j in range(a.nmu):
            sel = ok & (rho >= re[i]) & (rho <= re[i + 1]) & (mu >= me[j]) & (mu <= me[j + 1])
            share[i, j] = d[sel].sum() / tot
            mean[i, j] = d[sel].mean() if sel.any() else np.nan
    print("[where] share of the loss (%) by radius (rows) and |cos(angle from the axis)| (columns; "
          "last = next to the axis), and the row's share:")
    print("[where]   rho            " + "  ".join(f"{me[j]:.1f}-{me[j + 1]:.1f}" for j in range(a.nmu)) + "    row")
    for i in range(a.nr):
        print(f"[where]   {re[i]:6.2f}-{re[i + 1]:6.2f}  " + "  ".join(f"{100 * share[i, j]:7.2f}" for j in range(a.nmu))
              + f"   {100 * share[i].sum():6.2f}")
    print("[where]   column          " + "  ".join(f"{100 * share[:, j].sum():7.2f}" for j in range(a.nmu)))
    top = np.argsort(np.where(ok, d, -1))[::-1][:10]
    print("[where] the ten largest points (rho, |cos|, density / mean):  "
          + "  ".join(f"({rho[t]:.2f}, {mu[t]:.3f}, {d[t] / d[ok].mean():.0f})" for t in top))
    with open(os.path.join(a.run, "residual_where_exact.json" if a.exact else "residual_where.json"), "w") as fh:
        json.dump(dict(n=a.n, interior_loss=float(d[ok].mean()), concentration=conc,
                       largest_point_share=float(srt[0] / tot), sample_means=means,
                       rho_edges=re.tolist(), mu_edges=me.tolist(), share=share.tolist(),
                       mean_density=mean.tolist(),
                       top=[dict(rho=float(rho[t]), mu=float(mu[t]), rel=float(d[t] / d[ok].mean())) for t in top]),
                  fh, indent=1)


if __name__ == "__main__":
    main()

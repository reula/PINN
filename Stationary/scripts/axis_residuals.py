"""The field-equation residuals of a run on the way to the symmetry axis.

    JAX_ENABLE_X64=1 python scripts/axis_residuals.py runs/<run> [--radii 2 30 90]

For each radius it prints the rms of every interior residual (`losses.pde_raw`) at points whose
angle from the z axis has sin = 0.3, 1e-1, ..., 1e-6, for the network and for the exact solution
of the run (`train.exact_asset`: rounding only).

What it is for (Paper/NOTES.md, second-stage section, item 13): with the cylindrical gauge source
(`weyl.gauge_source_from_metric`, Gamma^i = (h_rhorho - 1) h^{ij} d_j ln rho_cyl) a network whose
h_rhorho is not exactly 1 on the axis has a gauge residual that grows like 1/sin(theta) there, at
every radius; its square is not integrable over directions, so the loss on a finite sample has no
finite variance.  A run in a harmonic gauge (no source) is flat.  Aligned runs only (the axis is z).
"""
import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stationary.evaluate import load_run                      # noqa: E402
from stationary.geometry import apply_config                  # noqa: E402
from stationary.losses import equation_keys, pde_raw          # noqa: E402
from stationary.model import point_fields                     # noqa: E402
from stationary.train import exact_asset                      # noqa: E402

SINES = (0.3, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--radii", type=float, nargs="+", default=[2.0, 30.0, 90.0])
    args = ap.parse_args()

    cfg, model, state = load_run(args.run, args.params)[:3]
    if float(getattr(cfg, "weyl_rotate_deg", 0.0) or 0.0) != 0.0:
        sys.exit("axis_residuals.py: the run is tilted; this script walks to the z axis only")
    apply_config(cfg, derives_gamma=getattr(model, "derives_gamma", None))
    pf = point_fields(model, state["net"])
    ex = exact_asset(cfg)
    keys = list(equation_keys(model))

    def rms(raw):
        return "  ".join(f"{float(jnp.sqrt(jnp.mean(raw[k] ** 2))):10.2e}" for k in keys)

    head = "  ".join(f"{k:>10s}" for k in keys)
    print(f"{args.run}: gauge source '{getattr(cfg, 'gauge_source', '?')}'")
    for r in args.radii:
        if not cfg.rho_in <= r <= cfg.rho_out:
            continue
        print(f"r = {r:g}\n  sin(angle)   {head}   | exact solution: {head}")
        for st in SINES:
            x = jnp.array([[r * st, 0.0, r * np.sqrt(1.0 - st * st)]])
            print(f"  {st:10.0e}   {rms(pde_raw(pf, x, cfg))}   |                 {rms(pde_raw(ex, x, cfg))}")


if __name__ == "__main__":
    main()

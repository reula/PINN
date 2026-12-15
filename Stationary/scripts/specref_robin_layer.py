#!/usr/bin/env python
"""How a spectral reference satisfies the outer Robin condition on h: radius by radius.

    JAX_ENABLE_X64=1 .venv/bin/python scripts/specref_robin_layer.py runs/<run> A.npz [B.npz ...]

The outer condition on the metric is prod_{k=2,3,4} (L + k)(h - delta) = 0 at rho_out, L = rho d_rho:
(L^3 + 9 L^2 + 26 L + 24)(h - delta) = 0, which annihilates rho^-2, rho^-3, rho^-4 and multiplies a
constant by 24.  In the basis of stationary.specref the operator acts on each radial function alone
(the angular tensors do not depend on rho), and those are Chebyshev series in
s = 2 log(rho/rho_in)/log(rho_out/rho_in) - 1, so every term is evaluated exactly from the
coefficients, with no sampling.  For the two l = 0 metric functions (h = f1 delta + f2 n n) and the
l = 2 ones the script prints, at a ladder of radii ending on rho_out,

    f,   24 f,   26 L f,   9 L^2 f,   L^3 f,   their sum (the Robin residual of the perturbation)

and the part of f that is not a decaying tail: the constant M of the fit f = M + a rho^-2 +
b rho^-3 + c rho^-4 over 20 <= rho <= 90.  A condition that held as a decay condition would give
M = 0 and a residual that is small at every radius near rho_out; a residual that is 24 M up to the
last Chebyshev cell and zero only on rho_out is the condition met by a boundary layer of the top
modes (Paper/NOTES.md, second-stage section, item 14e.17).  It also counts the collocation points
of the reference's own sample that fall in the layer.  Writes nothing.
"""
from __future__ import annotations

import argparse
import os
import sys

import jax
import numpy as np
from numpy.polynomial import chebyshev as C

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stationary.evaluate import load_run                  # noqa: E402
from stationary.train import make_batch                   # noqa: E402

RADII = (20.0, 50.0, 70.0, 90.0, 95.0, 98.0, 99.0, 99.5, 99.8, 99.9, 99.97, 100.0)
NAMES = {0: ("lambda", "h: delta", "h: n n"),
         2: ("lambda", "h: delta", "h: n n", "h: e n", "h: e e")}


def terms(coef, lo, hi, rho):
    """f, 24 f, 26 L f, 9 L^2 f, L^3 f at the radii rho, for one Chebyshev series in s."""
    s = 2.0 * (np.log(rho) - lo) / (hi - lo) - 1.0
    k = 2.0 / (hi - lo)                                    # L = rho d_rho = k d_s
    d1, d2, d3 = (C.chebder(coef, m) for m in (1, 2, 3))
    f = C.chebval(s, coef)
    return np.stack([f, 24 * f, 26 * k * C.chebval(s, d1), 9 * k ** 2 * C.chebval(s, d2),
                     k ** 3 * C.chebval(s, d3)])


def constant_part(coef, lo, hi):
    """M of the least-squares fit f = M + a rho^-2 + b rho^-3 + c rho^-4 on 20 <= rho <= 90."""
    rho = np.geomspace(20.0, 90.0, 200)
    f = C.chebval(2.0 * (np.log(rho) - lo) / (hi - lo) - 1.0, coef)
    A = np.stack([np.ones_like(rho), rho ** -2, rho ** -3, rho ** -4], axis=1)
    return float(np.linalg.lstsq(A, f, rcond=None)[0][0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--ls", default="0,2", help="blocks to print (default 0,2)")
    a = ap.parse_args(argv)
    cfg = load_run(a.run)[0]
    lo, hi = float(np.log(cfg.rho_in)), float(np.log(cfg.rho_out))
    rho = np.asarray(RADII) * cfg.rho_out / 100.0
    want = [int(v) for v in a.ls.split(",")]
    for path in a.refs:
        z = np.load(path)
        ls, n = [int(v) for v in z["ls"]], int(z["n_radial"])
        c, i, blocks = np.asarray(z["c"]), 0, {}
        for l in ls:
            nf = 3 if l == 0 else 5
            blocks[l] = c[i:i + nf * n].reshape(nf, n)
            i += nf * n
        name = os.path.basename(path).replace("specref_nonlinear_", "").replace(".npz", "")
        # width of the last Chebyshev cell: the outermost interior extremum of T_{n-1}
        s1 = np.cos(np.pi / (n - 1))
        cell = cfg.rho_out * (1.0 - np.exp((s1 - 1.0) * (hi - lo) / 2.0))
        print(f"\n=== {name}: l <= {max(ls)}, {n} radial; last Chebyshev cell = the outer "
              f"{cell:.2f} in rho")
        for l in want:
            for j in range(1, len(NAMES[l])):                  # the metric functions
                coef = blocks[l][j]
                T = terms(coef, lo, hi, rho)
                M = constant_part(coef, lo, hi)
                print(f"--- l = {l}, {NAMES[l][j]}: constant part M = {M:+.3e} (24 M = {24 * M:+.3e}); "
                      f"last coefficients |c_n|, n = {n - 4}..{n - 1}: "
                      + " ".join(f"{abs(v):.1e}" for v in coef[-4:]))
                print("      rho          f        24 f      26 L f    9 L^2 f      L^3 f        sum")
                for r, col in zip(rho, T.T):
                    print(f"   {r:7.2f}  " + "  ".join(f"{v:+.2e}" for v in col)
                          + f"  {col[1:].sum():+.2e}")
    # the reference's own sample (the default seed): how many collocation points see the layer
    batch = make_batch(jax.random.PRNGKey(cfg.seed + 4242),
                       cfg.__class__(**{**cfg.__dict__, "n_coll": 4000, "n_bnd": 600,
                                        "n_bnd_outer": 600}))
    r = np.linalg.norm(np.asarray(batch["coll"]), axis=1)
    print("\ncollocation points of the default sample (4000): "
          + ", ".join(f"{int((r > x * cfg.rho_out / 100.0).sum())} beyond rho = {x:g}"
                      for x in (90.0, 98.0, 99.0, 99.5, 99.9)))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""The difference between two runs of the SAME problem, as an estimate of the error of the coarser one.

    .venv/bin/python scripts/run_difference.py <run N> <run 2N> [--grade grade_rotated_final.json]

Two networks trained on the same problem with N and 2N collocation points (or any other single
refinement: width, a later stage) differ by d = |u_N - u_2N|.  By the triangle inequality
|d - e_N| <= e_2N, so d approximates the error e_N of the coarser run whenever the finer one is clearly
better, and it needs no reference solution.  It fails when the refinement does not improve the
solution, or when both runs carry the same error (a mode the loss does not see is common to both).

The difference is measured exactly as the runs are graded (stationary.specref.compare: the same 4096
points, seed 999, max-norm of dh per point, rms over the shell and per radial region), so it can be set
next to each run's error against the spectral reference when a grading file is present.  Writes
<run 2N>/run_difference_<name of run N>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stationary.evaluate import load_run                  # noqa: E402
from stationary.model import point_fields                 # noqa: E402
from stationary.specref import compare                    # noqa: E402
from stationary.train import exact_asset                  # noqa: E402

SAME = ("R0", "lam0", "rho_in", "rho_out", "inner_radius", "lam_bc_S1", "lam_bc_S2", "lam_bc_axis")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("coarse")
    ap.add_argument("fine")
    ap.add_argument("--grade", default="grade_rotated_final.json",
                    help="each run's grading against the spectral reference, if present")
    a = ap.parse_args(argv)
    ca, ma, sa = load_run(a.coarse, "params.pkl")[:3]
    cb, mb, sb = load_run(a.fine, "params.pkl")[:3]
    for k in SAME:
        va, vb = getattr(ca, k, None), getattr(cb, k, None)
        if (va is None) != (vb is None) or (va is not None and
                                            [float(x) for x in jax.numpy.ravel(jax.numpy.asarray(va))]
                                            != [float(x) for x in jax.numpy.ravel(jax.numpy.asarray(vb))]):
            raise SystemExit(f"the runs differ in {k}: {va} vs {vb} -- not the same problem")
    pa, pb = point_fields(ma, sa["net"]), point_fields(mb, sb["net"])
    d = compare(pa, pb, exact_asset(ca), ca, modes=False)

    def graded(run):
        p = os.path.join(run, a.grade)
        return json.load(open(p))["compare"] if os.path.exists(p) else None

    ea, eb = graded(a.coarse), graded(a.fine)
    na, nb = os.path.basename(a.coarse.rstrip("/")), os.path.basename(a.fine.rstrip("/"))
    print(f"[diff] {na} (width {ca.width}, {ca.n_coll} points)  vs  {nb} (width {cb.width}, {cb.n_coll} points)")
    hdr = "[diff] region          d_h        d_lam"
    if ea and eb:
        hdr += "   | e_h coarse  e_h fine   d_h/e_h | e_lam coarse e_lam fine d_lam/e_lam"
    print(hdr)

    def line(name, dd, xa, xb):
        s = f"[diff] {name:14s} {dd['rms_dh']:.2e}   {dd['rms_dlam']:.2e}"
        if xa and xb:
            s += (f"   | {xa['rms_dh']:.2e}   {xb['rms_dh']:.2e}   {dd['rms_dh'] / xa['rms_dh']:5.2f}"
                  f"   | {xa['rms_dlam']:.2e}    {xb['rms_dlam']:.2e}   {dd['rms_dlam'] / xa['rms_dlam']:5.2f}")
        print(s)

    line("shell", d, ea, eb)
    for i, b in enumerate(d["bins"]):
        line(f"rho {b['rho_lo']:g}-{b['rho_hi']:g}", b, ea["bins"][i] if ea else None,
             eb["bins"][i] if eb else None)
    out = {"coarse": a.coarse, "fine": a.fine, "difference": d, "error_coarse": ea, "error_fine": eb}
    with open(os.path.join(a.fine, f"run_difference_{na}.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()

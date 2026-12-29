#!/usr/bin/env python
"""Training loss against iteration of several runs on one axis, and their ratio to the first.

    .venv/bin/python scripts/plot_loss_compare.py runs/<a>="label a" runs/<b>="label b" \
        --out plots/<name>.png [--title "..."]

Reads each run's history.json (one entry per quasi-Newton block: the loss on that block's sample,
which with --rar-frac is drawn half where the residual is largest and so reads higher than a
uniform sample).  Where a run has fresh_samples.json (scripts/fresh_sample_loss.py, uniform
samples the run never saw) its median is drawn at the last iteration as a filled marker with the
spread as a bar; fresh_samples_it<NNNNNN>.json (the same script on a checkpoint, renamed) is drawn
at iteration NNNNNN.  Lower panel: each run's loss divided by the first run's at the same
iteration.  Colours: the validated categorical palette of scripts/report_figures.py, fixed order.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
INK, MUTED, GRID = "#1f1f1e", "#898781", "#e1e0d9"


def curve(run):
    h = json.load(open(os.path.join(run, "history.json")))
    h = [e for e in h if isinstance(e, dict) and "loss" in e and "step" in e]
    return np.array([e["step"] for e in h]), np.array([e["loss"] for e in h])


def fresh(run, last):
    out = []
    for f in sorted(glob.glob(os.path.join(run, "fresh_samples*.json"))):
        b = os.path.basename(f)
        if b == "fresh_samples.json":
            it = last
        else:
            m = re.fullmatch(r"fresh_samples_it(\d+)\.json", b)
            if not m:
                continue
            it = int(m.group(1))
        d = json.load(open(f))
        out.append((it, float(np.median(d["fresh_losses"])), d["fresh_min"], d["fresh_max"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help='runs/<name>="legend text"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    runs = [r.split("=", 1) if "=" in r else [r, os.path.basename(r.rstrip("/"))] for r in a.runs]
    fig, (ax, ar) = plt.subplots(2, 1, figsize=(9.5, 7.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.07})
    base = None
    for k, (run, lab) in enumerate(runs):
        s, L = curve(run)
        ax.plot(s, L, color=C[k], lw=1.6, label=lab + " (loss on the block's sample)")
        for it, mean, lo, hi in fresh(run, int(s[-1])):
            ax.errorbar([it], [mean], yerr=[[mean - lo], [hi - mean]], fmt="o", ms=7, color=C[k],
                        mec="white", mew=1.5, capsize=3, zorder=5)
        if base is None:
            base = (s, L)
        else:
            n = min(len(L), len(base[1]))
            ar.plot(s[:n], L[:n] / base[1][:n], color=C[k], lw=1.4)
    ax.plot([], [], "o", ms=7, color=MUTED, mec="white", mew=1.5,
            label="median of the fresh uniform samples (bar: their spread)")
    ax.set_yscale("log")
    ax.set_ylabel("loss", color=INK)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ar.axhline(1.0, color=MUTED, lw=0.8)
    ar.set_ylabel("ratio to the first run", color=INK)
    ar.set_xlabel("quasi-Newton iteration", color=INK)
    for x in (ax, ar):
        x.grid(True, which="major", color=GRID, lw=0.6)
        x.tick_params(colors=INK)
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
    if a.title:
        ax.set_title(a.title, color=INK, fontsize=11, loc="left")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"[plot] {a.out}")


if __name__ == "__main__":
    main()

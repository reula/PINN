#!/usr/bin/env python
"""Figure of the block-rule report (Paper/notes/block_rule_report.md).

    .venv/bin/python Paper/fig_block_rule.py        ->  Paper/aux/block_rule.png, block_rule_page.pdf

Three panels of training loss against SSBroyden iteration, from Paper/aux/block_rule_runs.json (the
per-block lines of the Mendieta logs of 2026-12-09):
  left    first stage, kerr_a06_r100, under the three rules;
  middle  the same between iterations 6000 and 14000: where the runs get stuck and what releases them;
  right   second stage on kerr_a06_r100_one.
A ring on an old-rule curve marks a block that ended at or above the previous block's loss: there
the old rule replaced the inverse Hessian by the identity.  (Names in the data file: "recipe" = the
old rule, "like-for-like" = never restart, "stuck-tol 1e-3" = the restart rule.)
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

RULES = {"recipe": ("old rule (block against the previous block's loss)", BLUE),
         "lfl": ("never restart", ORANGE),
         "stuck": ("restart rule (block gained less than 0.1%)", AQUA),
         "rar": ("never restart, half the points selected\nby their residual, redrawn every 100", YELLOW)}


def curve(ax, run, key, runs, drops=False, label=True, xlim=None, dy=0):
    r = runs[run]
    it, loss = np.array(r["iteration"]), np.array(r["loss"])
    name, col = RULES[key]
    ax.semilogy(it, loss, color=col, lw=2, solid_capstyle="round", label=name)
    if drops:
        up = np.where(loss[1:] >= loss[:-1])[0] + 1
        ax.semilogy(it[up], loss[up], "o", ms=7, mfc="white", mec=col, mew=1.6, zorder=3)
    if label:
        m = slice(None) if xlim is None else (it <= xlim[1])
        ax.annotate(f"{loss[m][-1]:.1e}", (it[m][-1], loss[m][-1]), xytext=(5, dy),
                    textcoords="offset points", va="center", fontsize=9, color=INK)


def style(ax, title):
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.set_xlabel("SSBroyden iteration", color=INK2, fontsize=9.5)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)


def main(report=False):
    """report=False: three panels in a row (block_rule.png, for a screen).  report=True: two on
    top and the second stage below (block_rule_page.pdf, for the A4 page of the report)."""
    runs = json.load(open(os.path.join(HERE, "aux", "block_rule_runs.json")))["runs"]
    if report:
        RULES["recipe"] = ("old rule (block against the\nprevious block's loss)", BLUE)
        RULES["stuck"] = ("restart rule (block gained\nless than 0.1%)", AQUA)
        fig = plt.figure(figsize=(10.5, 9.2), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    else:
        fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    a = ax[0]
    curve(a, "kerr_a06_r100_one", "recipe", runs, drops=True)
    curve(a, "kerr_a06_r100_hfix_one", "lfl", runs)
    curve(a, "kerr_a06_r100_hfix_stuck_one", "stuck", runs)
    style(a, "First training: Kerr a/M = 0.6, shell 1 to 100")
    a.set_ylabel("training loss", color=INK2, fontsize=9.5)
    a.set_xlim(0, 43000)
    a.legend(frameon=False, fontsize=9, loc="upper right")

    b = ax[1]
    curve(b, "kerr_a06_r100_one", "recipe", runs, drops=True, label=False)
    curve(b, "kerr_a06_r100_hfix_one", "lfl", runs)
    curve(b, "kerr_a06_r100_hfix_stuck_one", "stuck", runs, label=False)
    style(b, "The same, iterations 6000 to 14000")
    b.set_xlim(6000, 14000)
    b.set_ylim(3e-13, 6e-11)
    b.annotate("stuck: the loss moves\n1e-5 of itself per block,\nto the plateau stop", (10300, 8.6e-12),
               xytext=(10300, 2.3e-11), fontsize=9, color=INK, ha="center",
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    b.annotate("stuck for two blocks; the next\nends higher on new points: H is\nreset and the descent resumes", (8500, 4.86e-12),
               xytext=(7700, 9.0e-13), fontsize=9, color=INK, ha="center",
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

    c = ax[2]
    curve(c, "kerr_a06_r100_st2", "recipe", runs, drops=True, dy=9)
    curve(c, "kerr_a06_r100_st2_hfix", "lfl", runs)
    curve(c, "kerr_a06_r100_st2_rar", "rar", runs)
    style(c, "Second stage (correction network) on the blue run at left")
    c.set_xlim(0, 28500)
    c.legend(frameon=False, fontsize=9, loc="upper right")
    c.annotate("first reset of H:\nthe descent ends", (6000, 5.0e-16), xytext=(9500, 1.2e-14),
               fontsize=9, color=INK, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    c.annotate("one redraw gives 60x\nthe loss (same parameters)", (10500, 8.9e-16), xytext=(13800, 3.0e-15),
               fontsize=9, color=INK, ha="left", va="center",
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

    if report:
        ax[2].set_ylabel("training loss", color=INK2, fontsize=9.5)
        out = os.path.join(HERE, "aux", "block_rule_page.pdf")
        fig.savefig(out, bbox_inches="tight", facecolor="white")
    else:
        fig.text(0.006, -0.035, "Rings: blocks that ended at or above the previous block's loss, where the "
                 "old rule replaced the inverse Hessian H by the identity.  Numbers at the line ends: final "
                 "training loss.", fontsize=9, color=INK2, ha="left")
        out = os.path.join(HERE, "aux", "block_rule.png")
        fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
    main(report=True)

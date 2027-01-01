#!/usr/bin/env python
"""L2 error against the square root of the loss, for every first stage and second stage that has a yardstick.

    .venv/bin/python scripts/plot_error_vs_sqrtloss.py [--roots runs/_cluster runs/_remote runs]
        [--out plots/error_vs_sqrtloss] [--replot]

One point per run: x = sqrt(loss), y = rms error over the shell (the L2 norm of the error over the
sample of the grading), in h and in lambda (V for the stationary runs).  The loss is the MEDIAN of
the run's loss on five fresh samples (`fresh_samples.json`) where that file exists, otherwise the
final training loss (`report.json`); training loss, fresh mean and fresh median are all stored.
Why the median: the training loss of a second stage can sit far below its loss on new points
(wr_close4_st2_rar: 6.9e-17 against 3.7e-15), and the mean of five fresh samples is set by one
sample with a few large residuals (the same run: 3.0e-12).  Over the 40 runs with a resolving
yardstick, error of h / sqrt(loss) has a scatter of 0.27 decades with the median, 0.24 with the
training loss (largest ratio 0.40, that run), 0.42 with the mean.

Which runs: every second stage found under the roots (a `config.json` with `stage_base`) and its
first stage.  Left out: probes and runs kept as failures (`probe`, `nan900` in the name), and the
weighted-gauge Kerr runs, whose chart is not that of the exact solution (their rms_dh is a chart
difference).

The yardstick.  Runs with an exact solution (Weyl two-rod, Kerr, Manko-Novikov): `rms_dh`,
`rms_dlam` of `report.json`, the error against the exact solution.  Quadrupolar data (no exact
solution): `grade_rotated_<tag>.json` of the run, the distance to the spectral reference named in
QUAD below; where that reference does not resolve the run (S2 = -0.30, and every reference a
second stage is not clearly inside of) the point is an UPPER BOUND of the error and is drawn open.

Writes <out>.json (the table), <out>.png and <out>_column.png (the same, laid out for one journal
column: h above lambda).
"""
import argparse
import glob
import json
import os

import numpy as np

# quadrupolar runs: run -> (label, grade tag, resolved by the spectral reference?)
QUAD = {
    # -1/24 and -1/12: the runs of 2026-12-31, whose plateau stop returns the best state on the held
    # sample; `ms_s2h_st2_rar` and `ab_none_st2_rar` hold their last state (Paper/NOTES.md,
    # second-stage section, items 18 and 20) and are no longer drawn
    "ms_s2h_w2": ("-1/24", "l14", True), "ms_s2h_st2_rar_best": ("-1/24", "l14", True),
    "ab_none_w2": ("-1/12", "big_l20", True), "ab_none_st2_rar_best": ("-1/12", "big_l20", True),
    "ms_s2d_w2": ("-1/6", "big_l20_ladder_grid", True), "ms_s2d_st2_rar": ("-1/6", "big_l20_ladder_grid", True),
    "hs_025_n65k_w3": ("-1/4", "l38_r64_ladder_grid", True), "hs_025_n65k_st2_rar": ("-1/4", "l38_r64_ladder_grid", True),
    "hs_030_n65k_w3": ("-0.30", "big_l20", False), "hs_030_n65k_st2_rar": ("-0.30", "big_l20", False),
}
FAMILY = [("wr_", "Weyl two-rod (exact)"), ("kerr_", "Kerr (exact)"), ("mn_", "Manko-Novikov (exact)")]
SKIP = ("probe", "nan900", "_wgt_")


def find(roots, run, name):
    for root in roots:
        p = os.path.join(root, run, name)
        if os.path.exists(p):
            return p
    return None


def collect(roots, quad_dir="runs"):
    stages = {}
    for root in roots:
        for cfg in sorted(glob.glob(os.path.join(root, "*", "config.json"))):
            run = os.path.basename(os.path.dirname(cfg))
            base = json.load(open(cfg)).get("stage_base")
            if base and run not in stages and not any(s in run for s in SKIP):
                stages[run] = os.path.basename(base)
    rows = []
    for run, stage, base in ([(b, "first", None) for b in sorted(set(stages.values()))]
                             + [(r, "second", b) for r, b in sorted(stages.items())]):
        rep = find(roots, run, "report.json")
        if rep is None:
            continue
        rep = json.load(open(rep))
        row = {"run": run, "stage": stage, "base": base, "loss_training": rep["final_loss"], "bound": False}
        fs = find(roots, run, "fresh_samples.json")
        fl = json.load(open(fs))["fresh_losses"] if fs else None
        row["loss_fresh"] = float(np.median(fl)) if fl else None
        row["loss_fresh_mean"] = float(np.mean(fl)) if fl else None
        if run in QUAD:
            label, tag, resolved = QUAD[run]
            g = os.path.join(quad_dir, run, f"grade_rotated_{tag}.json")
            if not os.path.exists(g):
                print(f"[evl] {run}: no {g}, left out")
                continue
            c = json.load(open(g))["compare"]
            row.update(family="quadrupolar data (spectral reference)", case=f"S2 = {label}", yardstick=f"specref {tag}",
                       dh=c["rms_dh"], dlam=c["rms_dlam"], bound=not resolved)
        else:
            fam = [name for pre, name in FAMILY if run.startswith(pre)]
            if not fam or "rms_dh" not in rep:
                continue
            row.update(family=fam[0], case=(base or run), yardstick="exact", dh=rep["rms_dh"], dlam=rep["rms_dlam"])
        rows.append(row)
    return rows


def figure(rows, out, column=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
    COL = {"Weyl two-rod (exact)": "#2a78d6", "Kerr (exact)": "#eb6834", "Manko-Novikov (exact)": "#3a9d5d",
           "quadrupolar data (spectral reference)": "#8a4fc7"}
    MARK = {"first": "o", "second": "s"}
    plt.rcParams.update({"font.size": 8 if column else 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    if column:                                       # one journal column: h above lambda, true size
        fig, axs = plt.subplots(2, 1, figsize=(3.4, 6.3), constrained_layout=True, sharex=True, sharey=True)
    else:
        fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.9), constrained_layout=True, sharex=True, sharey=True)
    ms = 4.5 if column else 6.5
    loss = lambda r: r["loss_fresh"] if r["loss_fresh"] else r["loss_training"]
    for ax, key, name in ((axs[0], "dh", r"rms error of $h$"), (axs[1], "dlam", r"rms error of $\lambda$ (of $V$)")):
        by = {r["run"]: r for r in rows}
        for r in rows:                                   # first stage -> its second stages
            if r["stage"] == "second" and r["base"] in by:
                b = by[r["base"]]
                ax.plot([np.sqrt(loss(b)), np.sqrt(loss(r))], [b[key], r[key]], color=COL[r["family"]], lw=0.7,
                        alpha=0.45, zorder=1)
        for r in rows:
            c = COL[r["family"]]
            ax.plot(np.sqrt(loss(r)), r[key], MARK[r["stage"]], ms=ms, mec=c, mew=1.1 if column else 1.4,
                    mfc="white" if r["bound"] else c, zorder=3 if r["stage"] == "second" else 2)
        x = np.array([3e-12, 1e-3])
        for k, ls in ((0.1, "-"), (0.01, (0, (4, 2))), (0.001, (0, (1, 2)))):
            ax.plot(x, k * x, color=MUTED, lw=0.9, ls=ls, zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3e-12, 1e-3)
        if not column or ax is axs[-1]:
            ax.set_xlabel(r"$\sqrt{\mathrm{loss}}$  (loss on fresh samples, median of five)")
        if column:
            ax.set_ylabel(name)
        else:
            ax.set_title(name, fontsize=10.5)
        ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    if not column:
        axs[0].set_ylabel(r"error, $L^2$ over the shell")
    h = [Line2D([], [], marker="s", ls="", color=c, ms=ms + 0.5, label=f) for f, c in COL.items()]
    h += [Line2D([], [], marker="o", ls="", color=INK, ms=ms, label="first stage"),
          Line2D([], [], marker="s", ls="", color=INK, ms=ms, label="second stage"),
          Line2D([], [], marker="s", ls="", mec=INK, mfc="white", mew=1.1, ms=ms,
                 label="upper bound" if column else "upper bound (spectral reference not resolving)"),
          Line2D([], [], color=MUTED, lw=0.9, label=r"error $=0.1\,\sqrt{\mathrm{loss}}$"),
          Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 2)), label=r"$0.01\,\sqrt{\mathrm{loss}}$"),
          Line2D([], [], color=MUTED, lw=0.9, ls=(0, (1, 2)), label=r"$0.001\,\sqrt{\mathrm{loss}}$")]
    if column:
        fig.legend(handles=h, loc="outside lower center", ncol=2, frameon=False, fontsize=7,
                   columnspacing=1.0, handletextpad=0.4)
        fig.savefig(out + "_column.png", dpi=300)
    else:
        fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.savefig(out + ".png", dpi=150)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--roots", nargs="+", default=["runs/_cluster", "runs/_remote", "runs"])
    ap.add_argument("--out", default="plots/error_vs_sqrtloss")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args(argv)
    if a.replot:
        rows = json.load(open(a.out + ".json"))
    else:
        rows = collect(a.roots)
        json.dump(rows, open(a.out + ".json", "w"), indent=1)
    print(f"{'run':38s} {'stage':6s} {'loss train':>10s} {'loss fresh':>10s} {'dh':>9s} {'dlam':>9s}  dh/sqrt  dlam/sqrt")
    for r in rows:
        L = r["loss_fresh"] if r["loss_fresh"] else r["loss_training"]
        f = f"{r['loss_fresh']:10.2e}" if r["loss_fresh"] else "         -"
        print(f"{r['run']:38s} {r['stage']:6s} {r['loss_training']:10.2e} {f} {r['dh']:9.2e} {r['dlam']:9.2e}"
              f"  {r['dh'] / np.sqrt(L):7.3f}  {r['dlam'] / np.sqrt(L):7.4f}{'  (bound)' if r['bound'] else ''}")
    ok = [r for r in rows if not r["bound"]]
    for key in ("dh", "dlam"):
        q = np.log10([r[key] / np.sqrt(r["loss_fresh"] if r["loss_fresh"] else r["loss_training"]) for r in ok])
        print(f"[evl] {key} / sqrt(loss) over {len(ok)} runs with a resolving yardstick: geometric mean "
              f"{10 ** q.mean():.3g}, from {10 ** q.min():.2g} to {10 ** q.max():.2g}, scatter {q.std():.2f} decades")
    figure(rows, a.out)
    figure(rows, a.out, column=True)
    print(f"[evl] wrote {a.out}.json, {a.out}.png, {a.out}_column.png (one journal column, for the paper)")


if __name__ == "__main__":
    main()

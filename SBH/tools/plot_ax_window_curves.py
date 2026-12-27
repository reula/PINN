"""Is the loss of a window on its plateau? The loss against the iteration INSIDE the window, window by window
(2026-12-27; the user: "I can not see in the graphics whether the losses are plateauing or can still go lower, in
particular in the hard case").

    python tools/plot_ax_window_curves.py OUT.png NAME=RUN_DIR [NAME=RUN_DIR ...] [--windows 3,7,11] [--wmax 27]

RUN_DIR/history.csv of `sing_ax.py` (window, iteration, train, held; one row every --n_change iterations; the
iteration counts inside the window). One panel per run, both axes logarithmic (a power-law fall is a straight line, a
plateau is flat): for each chosen window the best held loss so far (solid; `--keep_best` keeps that state) and the
training loss (thin, dotted), coloured by the window. --windows: the windows drawn (default: six spread over the
windows the run has finished, window 0 - the switch - left out); --wmax: no window after this one.
Printed and written in each panel: the median over ALL finished windows of
best held (end) / best held (3/4 of the window) and best held (end) / best held (half of the window) -
1 means flat, the fall still to be had from more iterations is of that size per equal factor in iterations.
"""
import collections
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out, runs, wsel, wmax = args[0], [], None, 10 ** 9
i = 1
while i < len(args):
    if args[i] == "--windows":
        wsel = [int(s) for s in args[i + 1].split(",")]
        i += 2
    elif args[i] == "--wmax":
        wmax = int(args[i + 1])
        i += 2
    else:
        runs.append(args[i].rsplit("=", 1))
        i += 1

nc = min(3, len(runs))
nr = -(-len(runs) // nc)
fig, axs = plt.subplots(nr, nc, figsize=(6.2 * nc, 4.6 * nr), sharex=True, sharey=True, squeeze=False)
for ax in axs.ravel()[len(runs):]:
    ax.axis("off")
for ax, (lab, d) in zip(axs.ravel(), runs):
    W = collections.defaultdict(list)
    for r in csv.DictReader(open(f"{d}/history.csv")):
        W[int(r["window"])].append((int(float(r["iteration"])), float(r["train"]), float(r["held"])))
    W = {w: np.array(v) for w, v in W.items() if 0 < w <= wmax}
    n_it = max(v[-1, 0] for v in W.values())
    done = sorted(w for w, v in W.items() if v[-1, 0] == n_it or w < max(W))      # the last one may be in training
    done = [w for w in done if W[w][-1, 0] >= 0.99 * max(W[x][-1, 0] for x in done if abs(x - w) <= 1)]
    q34, q12 = [], []
    for w in done:
        it, best = W[w][:, 0], np.minimum.accumulate(W[w][:, 2])
        at = lambda f: best[min(np.searchsorted(it, f * it[-1]), len(it) - 1)]      # noqa: E731
        q34.append(best[-1] / at(0.75))
        q12.append(best[-1] / at(0.5))
    pick = wsel if wsel else [done[int(round(j))] for j in np.linspace(0, len(done) - 1, min(6, len(done)))]
    pick = [w for w in dict.fromkeys(pick) if w in W]
    cols = plt.cm.viridis(np.linspace(0.0, 0.9, len(pick)))
    for w, c in zip(pick, cols):
        it = W[w][:, 0]
        ax.loglog(it, np.minimum.accumulate(W[w][:, 2]), color=c, lw=1.8, label=f"window {w} ({int(it[-1])} iterations)")
        ax.loglog(it, W[w][:, 1], ":", color=c, lw=0.9)
    txt = (f"median over {len(done)} windows:\nbest held, end / at 3/4 of the window: {np.median(q34):.2f}\n"
           f"best held, end / at half the window: {np.median(q12):.2f}")
    ax.text(0.03, 0.04, txt, transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9))
    ax.set_title(lab, fontsize=10)
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.legend(fontsize=7, loc="upper right")
    print(f"{lab}: {len(done)} windows; best held end / 3/4: median {np.median(q34):.2f} (min {min(q34):.2f}, max "
          f"{max(q34):.2f}); end / half: median {np.median(q12):.2f} (min {min(q12):.2f}, max {max(q12):.2f})")
for ax in axs[-1]:
    ax.set_xlabel("iteration inside the window")
for ax in axs[:, 0]:
    ax.set_ylabel("loss: best held so far (solid), training (dotted)")
axs[0, 0].set_ylim(5e-11, 3e-7)
axs[0, 0].set_xlim(250, 20000)
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)

"""Held loss against training loss through the windows of a run, to see where the held loss jumps away
(2026-12-27; the user: the "jumps that occurred in the future with the hard enforcements").

    python tools/plot_ax_held_vs_train.py OUT.png NAME=RUN_DIR [NAME=RUN_DIR ...] [--w0 1] [--dt 0.25] [--t0 4]

RUN_DIR/history.csv of `sing_ax.py`. One panel per run, windows from --w0 on laid side by side: the abscissa is the
window's start time plus its length times the fraction of the window's iterations done (so each window fills its own
time span; --t0 = the run's first time, --dt = the window length). Drawn: the training loss (on the current draw of
points, a new draw every --n_change iterations) and the held loss (on the fixed held points) at every check, not
the best so far. A held loss far above the training loss means the network fits each draw but not the points
between them. Printed per run: the first window whose held / training ratio (median over its second half) passes 2.
"""
import collections
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
opt = {"--w0": 1.0, "--dt": 0.25, "--t0": 4.0}
out, runs = args[0], []
i = 1
while i < len(args):
    if args[i] in opt:
        opt[args[i]] = float(args[i + 1])
        i += 2
    else:
        runs.append(args[i].rsplit("=", 1))
        i += 1
fig, axs = plt.subplots(len(runs), 1, figsize=(13, 3.6 * len(runs)), sharex=True, sharey=True, squeeze=False)
for ax, (lab, d) in zip(axs[:, 0], runs):
    W = collections.defaultdict(list)
    for r in csv.DictReader(open(f"{d}/history.csv")):
        W[int(r["window"])].append((int(float(r["iteration"])), float(r["train"]), float(r["held"])))
    first = None
    for n, w in enumerate(sorted(w for w in W if w >= opt["--w0"])):
        A = np.array(W[w])
        x = opt["--t0"] + opt["--dt"] * (w + A[:, 0] / A[-1, 0])
        ax.semilogy(x, A[:, 2], color="C3", lw=1.0, label="held loss (fixed held points)" if n == 0 else None)
        ax.semilogy(x, A[:, 1], color="C0", lw=1.0, label="training loss (current draw)" if n == 0 else None)
        ax.axvline(opt["--t0"] + opt["--dt"] * w, color="0.85", lw=0.5, zorder=0)
        late = A[A[:, 0] > 0.5 * A[-1, 0]]
        if first is None and np.median(late[:, 2] / late[:, 1]) > 2:
            first = w
    print(f"{lab}: windows {int(opt['--w0'])} .. {max(W)}; first window with held / training above 2 (median of its second "
          f"half): {first if first is not None else 'none'}")
    ax.set_title(lab, fontsize=10)
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", ncol=2)
axs[0, 0].set_ylim(1e-10, 1e-5)
axs[-1, 0].set_xlabel("time (each window laid over its own span, by the fraction of its iterations)")
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)

"""One window of several runs in one panel: the held loss (solid) and the training loss (dotted) against the
iteration inside the window (2026-12-28: the first window of the runs from t = 0 with the new points, 6 x 60,
6 x 80, 8 x 60, against the old points).

    python tools/plot_ax_one_window.py OUT.png "NAME:RUN_DIR" ["NAME:RUN_DIR" ...] [--window 0] [--from 2000]

RUN_DIR/history.csv of `sing_ax.py`. NAME says what the run is, in words, with its points per draw. --from: the
first iteration drawn (the first thousands are far above the rest). Printed: the held loss at every 4000
iterations, the best held loss and its iteration. The held sets of runs with other points differ (size and
distribution): their held losses are not the same measure.
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
opt = {"--window": "0", "--from": "2000"}
for k in list(opt):
    if k in args:
        i = args.index(k)
        opt[k] = args[i + 1]
        del args[i:i + 2]
out, runs = args[0], [a.split(":", 1) for a in args[1:]]
W, I0 = int(opt["--window"]), int(opt["--from"])
fig, ax = plt.subplots(figsize=(11, 6.5))
for j, (name, d) in enumerate(runs):
    rows = [r for r in csv.DictReader(open(d + "/history.csv")) if int(r["window"]) == W]
    it = np.array([int(r["iteration"]) for r in rows])
    held, train = np.array([float(r["held"]) for r in rows]), np.array([float(r["train"]) for r in rows])
    s = it >= I0
    c = f"C{j}"
    ax.semilogy(it[s], held[s], color=c, lw=1.6, label=f"{name}: best held {held.min():.2e} at {it[np.argmin(held)]} of {it[-1]}")
    ax.semilogy(it[s], train[s], color=c, lw=0.8, ls=":")
    print(f"{name}: " + " ".join(f"{i}:{h:.2e}" for i, h in zip(it, held) if i % 4000 == 0)
          + f" | best held {held.min():.3e} at {it[np.argmin(held)]}, last iteration {it[-1]}")
ax.set(xlabel=f"iteration inside window {W}", ylabel="loss (solid: held; dotted: training)", title=f"window {W}")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)

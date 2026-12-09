"""The loss summand q against r, at the first time and averaged over the window, for several --eval_tr files.
(2026-12-09)

    python tools/plot_table_residual.py OUT.png RIN NAME=TR_NPZ [NAME=TR_NPZ ...]

TR_NPZ from `sing_1d.py ... --eval_tr PKL` (a trained window) or `--eval_tr_ref TABLE.npz [--eval_tr_tdeg D]` (the
nodes of a table alone, Lagrange interpolation of degree D in t). q is the point's summand of the einstein + gauge
loss with the loss's own weights. Left: q(r) at the window's first time; middle: the mean over the first tenth of
the window; right: the mean over the whole window. Grey: r < RIN, the exact core. Made to compare the template
table's own residual with that of a trained network next to the core.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, rin = sys.argv[1], float(sys.argv[2])
runs = [s.split("=", 1) for s in sys.argv[3:]]
COLS = ["#222222", "#2a6fdb", "#e8a33d", "#d1495b", "#1b9e77"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True, sharey=True)
for (lab, f), c in zip(runs, COLS):
    z = np.load(f)
    r, t, Q = z["r"], z["t"], z["q"].sum(-1)
    k = (r >= 0.05) & (r <= 1.0)
    n10 = max(len(t) // 10, 1) + 1
    for ax, y in zip(axs, (Q[0], Q[:n10].mean(0), Q.mean(0))):
        ax.loglog(r[k], np.maximum(y[k], 1e-300), color=c, lw=1.4, label=lab)
for ax, ttl in zip(axs, ("at the first time of the window", "mean over the first tenth of the window",
                         "mean over the whole window")):
    ax.axvspan(0.05, rin, color="#dddddd", alpha=0.6, lw=0)
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(1e-16, 1e-6)
    ax.set_xlabel("r")
    ax.set_title(f"loss summand q(r), {ttl}")
    ax.grid(alpha=0.3, which="both")
axs[0].set_ylabel("q")
axs[2].legend(fontsize=7.5, frameon=False, loc="upper right")
fig.suptitle(f"grey: r < {rin:g}, the exact core (the table alone)", fontsize=9)
fig.savefig(out, dpi=130)
print("wrote", out)

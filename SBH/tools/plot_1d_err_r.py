"""Errors of sing_1d.py runs against the 1D reference as functions of the radius, at one time. (2026-12-09)

    python tools/plot_1d_err_r.py OUT.png T [--rin R] NAME=RUN_DIR [NAME=RUN_DIR ...]

RUN_DIR/report.npz (r, fields, t, err (n_t, n_r, 10), mass (n_t, n_r)); T picks the nearest reported time of each
run. Panels: |error| of alpha, chi, Khat, B, g and |m/M - 1| (Misner-Sharp mass against the exact value) against
r, log-log. --rin R shades r < R (the exact core of the template, where the network gives nothing). The first run
is drawn black.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

argv = sys.argv[1:]
rin = 0.0
if "--rin" in argv:
    i = argv.index("--rin")
    rin = float(argv[i + 1])
    del argv[i:i + 2]
out, T = argv[0], float(argv[1])
runs = [s.split("=", 1) for s in argv[2:]]
COLS = ["#222222", "#2a6fdb", "#e8a33d", "#d1495b", "#1b9e77", "#8a5cd0"]
PAN = ["alpha", "chi", "Khat", "B", "g", "mass"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.0), constrained_layout=True, sharex=True)
RLIM = [np.inf, 0.0]
for (lab, d), c in zip(runs, COLS):
    z = np.load(f"{d}/report.npz")
    RLIM = [min(RLIM[0], 0.9 * z["r"].min()), max(RLIM[1], 1.1 * z["r"].max())]
    k = int(np.argmin(np.abs(z["t"] - T)))
    names = [str(n) for n in z["fields"]]
    for ax, p in zip(axs.flat, PAN):
        y = np.abs(z["mass"][k]) if p == "mass" else np.abs(z["err"][k][:, names.index(p)])
        ax.loglog(z["r"], np.maximum(y, 1e-12), color=c, lw=1.3, label=f"{lab} (t = {z['t'][k]:g})")
for ax, p in zip(axs.flat, PAN):
    ax.set_title("|m/M - 1|, Misner-Sharp mass" if p == "mass" else f"|error of {p}| against the 1D reference")
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.set_xlim(RLIM)
    if rin > 0:
        ax.axvspan(RLIM[0], rin, color="#999999", alpha=0.18, lw=0)
for ax in axs[1]:
    ax.set_xlabel("r")
axs[0, 0].legend(fontsize=8, loc="best")
if rin > 0:
    fig.suptitle(f"grey: r < {rin:g}, the template's exact core (no network there)", fontsize=9)
fig.savefig(out, dpi=140)
print("wrote", out)

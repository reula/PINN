"""Loss histories of sing_1d.py runs. (2026-11-06)

    python tools/plot_1d_loss.py OUT.png NAME=RUN_DIR [NAME=RUN_DIR ...]

RUN_DIR/history.csv (window, iteration, seconds, train, held, held_<part>; one row every --n_change iterations).
Left: window 0, train (solid) and held (dashed) loss against iteration. Middle: window 0's held parts Einstein
(solid) and end (dotted). Third: the whole run, train loss against the cumulative iteration. Fourth: the held
loss (the fresh-points loss at every check) against the cumulative iteration, with the best held value per window
as dots; non-finite values are left out. The first run is drawn black. (Fourth panel 2026-11-08: the user asks for
the loss against iteration of every run.)
2026-12-20 (the user): a run that continues another (sing_ax.py --merge_from: the single hole after the collision)
starts in the cumulative panels at the iteration where its parent was when the switch happened (the parent's
iterations up to its window ending at the switch time, from the parent's history.csv next to the run's directory),
not at 0. The first two panels show each run's FIRST window.
"""
import json
import os
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1]
runs = [s.rsplit("=", 1) for s in sys.argv[2:]]   # the label may contain "="
COLS = ["#222222", "#e8a33d", "#2a6fdb", "#d1495b", "#1b9e77", "#8a5cd0", "#7a7a7a", "#17a2b8"]
if len(runs) > len(COLS):  # zip below would silently drop the extra runs (found 2026-11-16)
    sys.exit("plot_1d_loss.py: at most %d runs (got %d)" % (len(COLS), len(runs)))
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
fig, (a1, a2, a3, a4) = plt.subplots(1, 4, figsize=(18.5, 4.2), constrained_layout=True)
for (lab, d), c in zip(runs, COLS):
    rows = list(csv.DictReader(open(f"{d}/history.csv")))
    H = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    w0 = H["window"] == 0
    a1.semilogy(H["iteration"][w0], H["train"][w0], "-", color=c, lw=1.6, label=f"{lab} train")
    a1.semilogy(H["iteration"][w0], H["held"][w0], "--", color=c, lw=1.2, label=f"{lab} held")
    a2.semilogy(H["iteration"][w0], H["held_einstein"][w0], "-", color=c, lw=1.6, label=f"{lab} Einstein")
    a2.semilogy(H["iteration"][w0], H["held_end"][w0], ":", color=c, lw=1.6, label=f"{lab} end")
    # cumulative iteration: windows one after another; a continuation starts where its parent was at the switch
    off0, sf = 0, os.path.join(d, "settings.json")
    S = json.load(open(sf)) if os.path.exists(sf) else {}
    if S.get("merge_from"):
        pd = os.path.join(os.path.dirname(os.path.normpath(d)), S["merge_from"])
        try:
            tr = list(csv.DictReader(open(os.path.join(pd, "trajectory.csv"))))
            nw = sum(1 for r in tr if float(r["t"]) <= float(S["merge_t0"]) + 1e-9)    # parent windows up to the switch
            pr = list(csv.DictReader(open(os.path.join(pd, "history.csv"))))
            last = {}
            for r in pr:
                last[int(r["window"])] = float(r["iteration"])
            off0 = sum(last[w] for w in range(nw))
            print(f"{lab}: continues {S['merge_from']} from t = {S['merge_t0']}: starts at its iteration {off0:.0f}")
        except (OSError, KeyError) as e:
            print(f"{lab}: parent {pd} not readable ({e}); drawn from iteration 0")
    cum, off, last_w, last_it = [], off0, None, 0
    for w, it in zip(H["window"], H["iteration"]):
        if last_w is not None and w != last_w:
            off += last_it
        cum.append(off + it)
        last_w, last_it = w, it
    a3.semilogy(cum, H["train"], "-", color=c, lw=1.0, label=lab)
    cum, held, ok = np.array(cum), H["held"], np.isfinite(H["held"])
    a4.semilogy(cum[ok], held[ok], "-", color=c, lw=0.8, alpha=0.6)
    best = [(cum[(H["window"] == w) & ok][np.argmin(held[(H["window"] == w) & ok])], held[(H["window"] == w) & ok].min())
            for w in np.unique(H["window"]) if ok[H["window"] == w].any()]
    a4.semilogy(*zip(*best), "o", color=c, ms=3.5, label=f"{lab}: best held per window")
for a, t in ((a1, "each run's first window: loss"), (a2, "first window: held Einstein (solid) and end (dotted) parts"),
             (a3, "all windows: train loss, cumulative iteration"),
             (a4, "all windows: held loss (lines) and its best per window (dots)")):
    a.set_title(t)
    a.set_xlabel("iteration")
    a.grid(True, alpha=0.25)
    a.legend(frameon=False, fontsize=8)
a1.set_ylabel("loss")
fig.savefig(out, dpi=130)
print("wrote", out)

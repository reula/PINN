"""Best held loss of every window against time, for sing_ax.py runs side by side. (2026-12-26)

    python tools/plot_ax_window_best.py OUT.png [--dt 0.25] NAME=RUN_DIR [NAME=RUN_DIR ...]

RUN_DIR/history.csv (window, iteration, ..., held[, stage]) and RUN_DIR/settings.json (merge_t0: the time a
single hole starts at; absent or null = 0). One point per window at the window's end time (t0 + (window + 1) dt),
the smallest held loss of the window; a window still in training is drawn hollow. For a run with two stages in
every window (--two_stage: history.csv has the column `stage`) the first stage's best held loss is drawn too, as
small crosses joined by a thin line, so that the gain of the correction is the gap between the two lines of the
same colour. The runs differ in iterations per window, so the cumulative-iteration panels of plot_1d_loss.py do
not line them up; this plot does, window by window. Prints the table it draws.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

args = sys.argv[1:]
dt = 0.25
if "--dt" in args:
    i = args.index("--dt")
    dt = float(args[i + 1])
    del args[i:i + 2]
out, runs = args[0], [s.rsplit("=", 1) for s in args[1:]]
COLS = ["#222222", "#e8a33d", "#2a6fdb", "#d1495b", "#1b9e77", "#8a5cd0"]
plt.rcParams.update({"font.size": 9.5})
fig, ax = plt.subplots(figsize=(9.5, 4.6), constrained_layout=True)
for (lab, d), c in zip(runs, COLS):
    sf = os.path.join(d, "settings.json")
    S = json.load(open(sf)) if os.path.exists(sf) else {}
    t0 = float(S.get("merge_t0") or 0.0)
    best, first, last_it = {}, {}, {}
    for r in csv.DictReader(open(os.path.join(d, "history.csv"))):
        w, h = int(r["window"]), float(r["held"])
        if h != h:
            continue
        best[w] = min(best.get(w, 9e99), h)
        if r.get("stage") in ("1", "1.0"):
            first[w] = min(first.get(w, 9e99), h)
        last_it[w] = float(r["iteration"])
    ws = sorted(best)
    full = max(last_it[w] for w in ws[:-1]) if len(ws) > 1 else 0   # the last window may still be in training
    done = [w for w in ws if w != ws[-1] or (not first and last_it[w] >= full)]
    te = lambda w: t0 + (w + 1) * dt
    ax.semilogy([te(w) for w in done], [best[w] for w in done], "o-", color=c, ms=4, lw=1.3, label=lab)
    for w in ws:
        if w not in done:
            ax.semilogy([te(w)], [best[w]], "o", color=c, ms=5, mfc="none")
    if first:
        fw = [w for w in ws if w in first and (w in done or w in best and best[w] < first[w])]
        ax.semilogy([te(w) for w in fw], [first[w] for w in fw], "x-", color=c, ms=4, lw=0.7, alpha=0.8,
                    label=lab + ": after its first stage")
    print(lab)
    for w in ws:
        print(f"  window {w:3d}  t = {te(w):6.2f}  held {best[w]:.3e}"
              + (f"  (first stage {first[w]:.3e}, gain {first[w] / best[w]:.2f})" if w in first else "")
              + ("" if w in done else "  [in training]"))
ax.set_xlabel("time at the window's end")
ax.set_ylabel("best held loss of the window")
ax.grid(alpha=0.3, which="both", lw=0.4)
ax.legend(fontsize=8, loc="best")
fig.savefig(out, dpi=150)
print("wrote", out)

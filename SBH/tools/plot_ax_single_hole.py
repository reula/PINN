"""The single hole after the collision, long runs compared (2026-12-25; the user: "Produce plots for the longest runs").

    python tools/plot_ax_single_hole.py OUT.png "LABEL=RUN/geom.npz[,M_ADM]" ["LABEL=RUN/geom.npz[,M_ADM]" ...]
                                        [--tmin T] [--tmax T]

--tmin, --tmax (2026-12-27): only the times in [T, T] are drawn, to compare runs of different lengths over the
stretch they share (the mass panel's scale then shows differences of 1e-5).

geom.npz is the file of `sing_ax.py --eval_geom` of a single-hole run (--merge_from; keys t, m_irr, c_polar,
c_equator, hawk_hole, r_hole); the run's trajectory.csv (columns t, mu: the trained mass of the template at each
window's end) is read from the same folder. Four panels, every run in its colour:
  1. irreducible mass of the network's apparent horizon against t (dotted: the ADM mass of the initial data);
  2. |C_polar / C_equator - 1| of the horizon (logarithmic; filled where the ratio is above 1, open where below):
     how round it is. Any cross-section of a Schwarzschild horizon is a round sphere, so a ratio that leaves 1
     again is an error of the solution, not of the slicing;
  3. the trained template mass mu (trajectory.csv; dashed) beside the horizon mass (solid): mu is a parameter of
     the ansatz, not the hole's mass;
  4. Hawking mass of the coordinate spheres r = 5, 12, 20 (solid, dashed, dotted).
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLS = ["#222222", "#e8a33d", "#2a6fdb", "#d1495b", "#1b9e77"]
fig, ax = plt.subplots(2, 2, figsize=(13.5, 8.6), constrained_layout=True)
(a1, a2), (a3, a4) = ax
RH = (5.0, 12.0, 20.0)
TLIM = {}
for key in ("--tmin", "--tmax"):
    if key in sys.argv:
        i = sys.argv.index(key)
        TLIM[key] = float(sys.argv[i + 1])
        del sys.argv[i:i + 2]
TMIN, TMAX = TLIM.get("--tmin", -np.inf), TLIM.get("--tmax", np.inf)
for spec, c in zip(sys.argv[2:], COLS):
    lab, f = spec.rsplit("=", 1)
    f, madm = (f.split(",")[0], float(f.split(",")[1])) if "," in f else (f, None)
    z = np.load(f, allow_pickle=True)
    t = np.asarray(z["t"], float)
    sel, nt = (t >= TMIN - 1e-9) & (t <= TMAX + 1e-9), t.size
    t = t[sel]
    m = np.asarray(z["m_irr"], float).reshape(nt, -1)[sel, 0]
    q = (np.asarray(z["c_polar"], float) / np.asarray(z["c_equator"], float)).reshape(nt, -1)[sel, 0]
    a1.plot(t, m, "-", color=c, lw=1.5, label=lab)
    if madm is not None:
        a1.axhline(madm, color=c, ls=":", lw=1.0)
    up = q >= 1.0
    a2.semilogy(t, np.maximum(np.abs(q - 1.0), 1e-7), "-", color=c, lw=1.0)
    a2.semilogy(t[up], np.abs(q[up] - 1.0), "o", color=c, ms=3.0, label=lab)
    a2.semilogy(t[~up], np.maximum(np.abs(q[~up] - 1.0), 1e-7), "o", color=c, ms=3.0, mfc="white")
    a3.plot(t, m, "-", color=c, lw=1.5, label=f"{lab}: horizon")
    tr = os.path.join(os.path.dirname(f), "trajectory.csv")
    if os.path.exists(tr):
        rows = {int(r["window"]): (float(r["t"]), float(r["mu"])) for r in csv.DictReader(open(tr))}
        tm = np.array([rows[k] for k in sorted(rows) if TMIN - 1e-9 <= rows[k][0] <= TMAX + 1e-9])
        a3.plot(tm[:, 0], tm[:, 1], "--", color=c, lw=1.3, marker=".", ms=3.5)
        print(f"{lab}: template mass {tm[0, 1]:.4f} at t = {tm[0, 0]:g}, {tm[-1, 1]:.4f} at t = {tm[-1, 0]:g}")
    rh, hk = np.asarray(z["r_hole"], float), np.asarray(z["hawk_hole"], float).reshape(nt, -1)[sel]
    for r0, ls in zip(RH, ("-", "--", ":")):
        j = int(np.argmin(np.abs(rh - r0)))
        a4.plot(t, hk[:, j], ls, color=c, lw=1.3)
    j20 = int(np.argmin(np.abs(rh - 20.0)))
    print(f"{lab}: t {t[0]:g} to {t[-1]:g}; M_irr {m[0]:.5f} -> {m[-1]:.5f} (largest {np.nanmax(m):.5f}); "
          f"C_polar/C_equator - 1: {q[0] - 1:+.2e} -> {q[-1] - 1:+.2e}, least |.| {np.nanmin(np.abs(q - 1)):.1e} at "
          f"t = {t[int(np.nanargmin(np.abs(q - 1)))]:.2f}; Hawking mass at r = 20: {hk[0, j20]:.5f} -> {hk[-1, j20]:.5f}")
a1.set_title("irreducible mass of the network's horizon (dotted: M_ADM)")
a1.set_ylabel("M_irr")
a2.set_title("roundness of the horizon: |C_polar / C_equator - 1| (open: ratio below 1)")
a3.set_title("horizon mass (solid) and the trained template mass mu (dashed)")
a3.set_ylabel("mass")
a4.set_title("Hawking mass of the spheres r = 5 (solid), 12 (dashed), 20 (dotted)")
a4.set_ylabel("Hawking mass")
for a_ in ax.ravel():
    a_.set_xlabel("t")
    a_.grid(alpha=0.3)
a1.legend(fontsize=8)
a2.legend(fontsize=8)
fig.savefig(sys.argv[1], dpi=130)
print("wrote", sys.argv[1])

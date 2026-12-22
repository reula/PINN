"""Drift of the individual horizons' irreducible masses, runs compared (2026-12-22; the user: plots comparing the two
core choices).

    python tools/plot_ax_mirr_drift.py OUT.png "LABEL=RUN/geom.npz" ["LABEL=RUN/geom.npz" ...] [--tmax T]

geom.npz is the file of `sing_ax.py --eval_geom` (keys t, m_irr (n_t, 2)). Left: M_irr(t) / M_irr(0) - 1 of each hole
(solid: the hole at z > 0, dashed: the hole at z < 0), every run in its colour. Right: the difference between the two
holes, |M_irr(z > 0) - M_irr(z < 0)| / M_irr(0) (zero by the symmetry z -> -z; what the network breaks). Times after
the individual horizons are lost (nan) are left out.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args, specs, tmax = sys.argv[2:], [], None
i = 0
while i < len(args):
    if args[i] == "--tmax":
        tmax = float(args[i + 1])
        i += 2
    else:
        specs.append(args[i])
        i += 1
COLS = ["#222222", "#e8a33d", "#2a6fdb", "#d1495b", "#1b9e77"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)
for spec, c in zip(specs, COLS):
    lab, f = spec.rsplit("=", 1)
    z = np.load(f, allow_pickle=True)
    t, m = np.asarray(z["t"], float), np.asarray(z["m_irr"], float)
    ok = np.isfinite(m).all(axis=1) & ((t <= tmax + 1e-9) if tmax is not None else True)
    t, m = t[ok], m[ok]
    d = m / m[0] - 1.0
    a1.plot(t, d[:, 0], "-", color=c, lw=1.4, label=f"{lab}, hole at z > 0")
    a1.plot(t, d[:, 1], "--", color=c, lw=1.4, label=f"{lab}, hole at z < 0")
    a2.semilogy(t, np.maximum(np.abs(m[:, 0] - m[:, 1]) / m[0, 0], 1e-12), "-", color=c, lw=1.4, label=lab)
    print(f"{lab}: t <= {t[-1]:g}; max |M_irr / M_irr(0) - 1| {np.abs(d).max():.1e}; max difference between the holes "
          f"{(np.abs(m[:, 0] - m[:, 1]) / m[0, 0]).max():.1e}")
a1.axhline(0, color="k", lw=0.5)
a1.set_xlabel("t")
a1.set_ylabel("M_irr(t) / M_irr(0) - 1")
a1.set_title("drift of each horizon's irreducible mass (the network's horizons)", fontsize=10)
a1.legend(fontsize=8)
a1.grid(alpha=0.25)
a2.set_xlabel("t")
a2.set_ylabel("|M_irr(z > 0) - M_irr(z < 0)| / M_irr(0)")
a2.set_title("difference between the two holes (0 by symmetry)", fontsize=10)
a2.legend(fontsize=8)
a2.grid(alpha=0.25)
fig.savefig(sys.argv[1], dpi=130)
print("wrote", sys.argv[1])

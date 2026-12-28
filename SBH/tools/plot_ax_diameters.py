"""Three measures of the horizon's deformation against time (2026-12-26; the user: "compute the diameter quotient
- 1, with the diameters computed at proper distances").

    python tools/plot_ax_diameters.py OUT.png "LABEL=[PARENT/geom.npz+]RUN/geom.npz" [--tmin 6] [--symlog 2e-3]

PARENT/geom.npz+: the two-hole run before the single hole: its COMMON horizon (about the origin) is drawn before the
single hole's first time, dashed - proper circumferences (common_c_polar, common_c_equator; files since 2026-12-26)
and coordinate diameters (common_coef). No proper radial lengths there: the axis crosses the two punctures.

--symlog V: the left panel's axis is linear within +-V and logarithmic outside (the large early values and the
small late oscillation in one picture).

geom.npz of `sing_ax.py --eval_geom` after 2026-12-26 (key prop_rad), a single hole. A diameter through the centre
does not exist: the puncture is at infinite proper distance and the core r < r_min holds no solution. Drawn, all
of the network's horizon r = h(cos theta):
  1. C_polar / C_equator - 1: proper lengths ALONG the horizon (meridian over equator) - intrinsic to the surface;
  2. (L_north + L_south) / (2 L_equator) - 1, L = proper length of the coordinate ray from the core's sphere
     r = r_min to the horizon: proper, but it starts at a coordinate sphere and crosses the region next to the core;
  3. (h(1) + h(-1)) / (2 h(0)) - 1: the coordinate diameters.
Right: north against south, L_north / L_south - 1 and h(1) / h(-1) - 1 (zero for the exact, z-symmetric solution).
Prints the extrema of each curve after --tmin.
"""
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import legendre as L

args = sys.argv[1:]
tmin = float(args[args.index("--tmin") + 1]) if "--tmin" in args else 6.0
symlog = float(args[args.index("--symlog") + 1]) if "--symlog" in args else None
lab, f = args[1].split("=", 1)
par = None
if "+" in f:
    par, f = f.split("+", 1)
    par = np.load(par, allow_pickle=True)
g = np.load(f, allow_pickle=True)
t, c, pr = np.asarray(g["t"], float), g["coef"][:, 0, :], g["prop_rad"][:, 0, :]
keep = np.r_[np.diff(t) > 1e-9, True]
t, c, pr, cc = t[keep], c[keep], pr[keep], (g["c_polar"] / g["c_equator"] - 1)[keep, 0]
hN, hE, hS = L.legval(1.0, c.T), L.legval(0.0, c.T), L.legval(-1.0, c.T)
curves = [("proper circumferences: C_polar / C_equator - 1", cc, "C0"),
          (f"proper lengths from r = {float(g['r_min']):g} to the horizon: (north + south) / (2 equator) - 1",
           (pr[:, 0] + pr[:, 2]) / (2 * pr[:, 1]) - 1, "C3"),
          ("coordinate diameters: polar / equatorial - 1", (hN + hS) / (2 * hE) - 1, "C2")]
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
s = t >= tmin
for name, v, col in curves:
    ax[0].plot(t[s], v[s], col, label=name)
    i = np.where(s[1:-1] & ((v[1:-1] - v[:-2]) * (v[2:] - v[1:-1]) < 0))[0] + 1
    print(f"{name}: extrema after t = {tmin:g}: " + ", ".join(f"{v[j]:+.3e} at t = {t[j]:.2f}" for j in i))
if par is not None:                                       # the common horizon of the two-hole run, before the single hole
    tp, cp = np.asarray(par["t"], float), np.asarray(par["common_coef"])
    kp = np.r_[np.diff(tp) > 1e-9, True] & np.isfinite(cp[:, 0]) & (tp < t[0] - 1e-9) & (tp >= tmin)
    pN, pE, pS = L.legval(1.0, cp.T), L.legval(0.0, cp.T), L.legval(-1.0, cp.T)
    qc, qx = par["common_c_polar"] / par["common_c_equator"] - 1, (pN + pS) / (2 * pE) - 1
    ax[0].plot(tp[kp], qc[kp], "C0--", label="common horizon of the two holes: proper circumferences")
    ax[0].plot(tp[kp], qx[kp], "C2--", label="common horizon of the two holes: coordinate diameters")
    ax[0].axvline(t[0], color="k", lw=0.6, ls=":")
    print("common horizon: " + ", ".join(f"t = {tp[j]:.2f}: circumferences {qc[j]:+.3f}, coordinates {qx[j]:+.3f}"
                                         for j in np.where(kp)[0][::6]))
ax[0].axhline(0, color="k", lw=0.6)
if symlog:
    ax[0].set_yscale("symlog", linthresh=symlog)
ax[0].set_title("\n".join(textwrap.wrap(f"{lab}: polar over equatorial size of the network's horizon, three measures", 95)), fontsize=10)
ax[1].plot(t[s], (pr[:, 0] / pr[:, 2] - 1)[s], "C3", label="proper lengths from the core's sphere: north / south - 1")
ax[1].plot(t[s], (hN / hS - 1)[s], "C2", label="coordinate radii: north / south - 1")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_title("\n".join(textwrap.wrap(f"{lab}: north against south (zero for the z-symmetric solution)", 95)), fontsize=10)
for a in ax:
    a.set_xlabel("t")
    a.grid(alpha=0.3)
    a.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(args[0], dpi=120)
print("wrote", args[0])

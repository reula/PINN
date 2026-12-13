"""Geometric diagnostics of sing_ax.py runs against time: horizons and quasi-local masses. (2026-12-11)

    python tools/plot_ax_geom.py OUT.png NAME=GEOM.npz [NAME=GEOM.npz ...]

GEOM.npz from `sing_ax.py ... --eval_geom GEOM.npz` (one or two holes): at several times of every window, the apparent
horizon of each hole, r = h(cos theta) about its puncture (Legendre coefficients `coef`), its area and irreducible
mass M_irr = sqrt(A / 16 pi), polar and equatorial circumference; the Hawking mass on coordinate spheres about each
puncture (`hawk_hole`, radii `r_hole`) and, with two holes, about the origin (`hawk_origin`, `r_origin`); the proper
distance between the two horizons along the axis, the punctures' positions (`centres_t`; they change with --move)
and the irreducible mass of a common horizon when there is one (`common_m_irr`).

What is a yardstick and what is not:
  M_irr of each hole must stay constant (the area of an isolated horizon); one hole: M_irr = m, and the Hawking
  mass on every sphere about the puncture is m (it is the Misner-Sharp mass there).
  Two holes: at t = 0 the run is the Brill-Lindquist data exactly, so the t = 0 values are theirs; the Hawking mass
  about the origin at large R tends to the ADM mass 2m. The Hawking mass on a coordinate sphere, the horizon's
  coordinate radius and shape and the proper distance depend on the slicing and the coordinates: they describe the
  network's solution, they are not errors.
Panels: M_irr(t)/M_irr(0) - 1; the horizon's mean coordinate radius; C_polar/C_equator - 1; Hawking mass about each
puncture against the sphere's radius at the first and last time; Hawking mass about the origin minus its t = 0 value
(two holes) or Hawking mass / m - 1 at the last time (one hole); the proper distance between the horizons.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1]
runs = [s.rsplit("=", 1) for s in sys.argv[2:]]   # the label may contain "="
COLS = ["#2a6fdb", "#d1495b", "#1b9e77", "#e8a33d", "#8a5cd0", "#222222"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
fig, axs = plt.subplots(2, 3, figsize=(15.5, 8.0), constrained_layout=True)
ci = 0
for lab, f in runs:
    G = np.load(f)
    t, m, nh = G["t"], float(G["mass"]), G["m_irr"].shape[1]
    two = nh == 2
    for h in range(nh):
        c, ls = COLS[ci % len(COLS)], "-"
        ci += 1
        nm = f"{lab}, hole at z = {G['centres'][h][2]:+g}" if two else lab
        M = G["m_irr"][:, h]
        axs[0, 0].plot(t, M / M[0] - 1.0, color=c, ls=ls, marker="o", ms=3, lw=1.2, label=f"{nm}: M_irr(0) = {M[0]:.7f}")
        axs[0, 1].plot(t, G["coef"][:, h, 0], color=c, marker="o", ms=3, lw=1.2, label=nm)
        axs[0, 2].plot(t, G["c_polar"][:, h] / G["c_equator"][:, h] - 1.0, color=c, marker="o", ms=3, lw=1.2, label=nm)
        axs[1, 0].plot(G["r_hole"], G["hawk_hole"][0, h], color=c, ls=":", marker="s", ms=3, lw=1.0, label=f"{nm}, t = {t[0]:g}")
        axs[1, 0].plot(G["r_hole"], G["hawk_hole"][-1, h], color=c, ls="-", marker="o", ms=3, lw=1.2, label=f"{nm}, t = {t[-1]:g}")
        if not two:
            axs[1, 1].semilogy(G["r_hole"], np.maximum(np.abs(G["hawk_hole"][-1, h] / m - 1.0), 1e-12), color=c, marker="o", ms=3,
                               lw=1.2, label=f"{nm}: |Hawking mass / m - 1| at t = {t[-1]:g} against the sphere's radius")
        print(f"{nm}: M_irr(0) = {M[0]:.8f}" + (f" (holes at rest, Brill-Lindquist: m + m^2/(2d) = {m + m * m / (2 * float(G['d'])):.8f})" if two else f" (m = {m:g})")
              + f"; max |M_irr(t)/M_irr(0) - 1| = {np.nanmax(np.abs(M / M[0] - 1)):.2e}; at the end {M[-1] / M[0] - 1:+.2e}; mean radius "
              f"{G['coef'][0, h, 0]:.4f} -> {G['coef'][-1, h, 0]:.4f}; C_polar/C_equator - 1: {G['c_polar'][0, h] / G['c_equator'][0, h] - 1:+.2e} -> "
              f"{G['c_polar'][-1, h] / G['c_equator'][-1, h] - 1:+.2e}; largest rms expansion on the surface {np.nanmax(G['rms_exp'][:, h]):.1e}")
        print("   Hawking mass about the puncture, r = " + " ".join(f"{r:g}" for r in G["r_hole"]) + "\n      t = "
              + f"{t[0]:g}: " + " ".join(f"{v:.6f}" for v in G["hawk_hole"][0, h]) + f"\n      t = {t[-1]:g}: "
              + " ".join(f"{v:.6f}" for v in G["hawk_hole"][-1, h]))
    if two:
        c = COLS[ci % len(COLS)]
        H0 = G["hawk_origin"]
        for j, R in enumerate(G["r_origin"]):
            if R >= 6:
                axs[1, 1].plot(t, H0[:, j] - H0[0, j], lw=1.2, marker="o", ms=3, label=f"{lab}: R = {R:g} (t = 0: {H0[0, j]:.5f})")
        axs[1, 2].plot(t, G["dist"], color=c, marker="o", ms=3, lw=1.2, label=f"{lab}: proper distance between the horizons")
        if "centres_t" in G.files:                         # the punctures' coordinate distance (it changes with --move)
            sep = G["centres_t"][:, 0, 2] - G["centres_t"][:, 1, 2]
            axs[1, 2].plot(t, sep, color=c, ls="--", lw=1.0, label=f"{lab}: coordinate distance between the punctures")
            print(f"   coordinate distance between the punctures: {sep[0]:.5f} -> {sep[-1]:.5f}")
        if "common_m_irr" in G.files and np.any(np.isfinite(G["common_m_irr"])):
            j0 = int(np.where(np.isfinite(G["common_m_irr"]))[0][0])
            print(f"   a common horizon from t = {t[j0]:g}: M_irr {G['common_m_irr'][j0]:.6f} -> {G['common_m_irr'][-1]:.6f}")
        else:
            print("   no common horizon at any of the times")
        print(f"{lab}: |M_irr(hole 1) - M_irr(hole 2)| / M_irr, max over t: {np.nanmax(np.abs(G['m_irr'][:, 0] - G['m_irr'][:, 1]) / G['m_irr'][:, 0]):.2e}")
        print("   Hawking mass about the origin, R = " + " ".join(f"{r:g}" for r in G["r_origin"]) + f"\n      t = {t[0]:g}: "
              + " ".join(f"{v:.6f}" for v in H0[0]) + f"\n      t = {t[-1]:g}: " + " ".join(f"{v:.6f}" for v in H0[-1])
              + f"\n   proper distance between the horizons: {G['dist'][0]:.5f} -> {G['dist'][-1]:.5f}")
        ci += 1
axs[0, 0].set_title("horizon mass of the network's solution: M_irr(t)/M_irr(0) - 1 (must be 0)")
axs[0, 1].set_title("mean coordinate radius of the apparent horizon")
axs[0, 2].set_title("horizon shape: C_polar / C_equator - 1")
axs[1, 0].set_title("Hawking mass on spheres about each puncture, against the radius")
axs[1, 0].set_xlabel("radius of the sphere")
axs[1, 0].set_xscale("log")
axs[1, 1].set_title("Hawking mass about the origin minus its value at t = 0 (two holes);\none hole: |Hawking mass / m - 1| against the radius (log axes)")
axs[1, 2].set_title("proper distance between the two horizons along the axis\n(dashed: coordinate distance between the punctures)")
for ax in (axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 2]):
    ax.set_xlabel("t")
if not any(np.load(f)["m_irr"].shape[1] == 2 for _, f in runs):
    axs[1, 1].set_xscale("log")
    axs[1, 1].set_xlabel("radius of the sphere")
else:
    axs[1, 1].set_xlabel("t")
for ax in axs.flat:
    ax.grid(alpha=0.3, which="both", lw=0.4)
    if ax.has_data():
        ax.legend(fontsize=7)
axs[0, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
fig.savefig(out, dpi=140)
print("wrote", out)

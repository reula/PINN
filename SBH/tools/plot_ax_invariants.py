"""4D curvature invariants of a sing_ax.py run on the (z, rho) plane and on the horizons. (2026-12-11)

    python tools/plot_ax_invariants.py OUT.png GEOM.npz [TIME ...]

GEOM.npz from `sing_ax.py ... --eval_geom GEOM.npz`: at t = 0 and at the end of every window, on the grid |z| < 8,
rho < 8 (NaN inside the cores): `map_kret`, the Kretschmann scalar R_abcd R^abcd = 8 (E_ij E^ij - B_ij B^ij);
`map_spec`, |27 J^2 / I^3 - 1| (the speciality index minus 1: 0 where the Weyl tensor is of type D, as around one
isolated hole; it measures how far the field is from that of a single hole, tides and radiation); `map_ham`, the
trace of E (the Hamiltonian constraint, for scale); and `kret_hor`, the Kretschmann scalar on each apparent horizon
at the quadrature angles `theta_q` (for Schwarzschild 3 / (4 M^4) everywhere on it). These are scalars of the 4D
spacetime: they do not depend on the slicing or the spatial coordinates, only their place on the plot does.
TIME ...: the map times to draw (nearest available; default: the first and the last). One row per time: log10 of the
Kretschmann scalar, log10 of the speciality index minus 1, the Kretschmann scalar along the axis (rho = 0.05), and
the Kretschmann scalar on the horizons times (4/3) M_irr^4 against theta.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, G = sys.argv[1], np.load(sys.argv[2])
mt = G["map_t"]
want = [float(x) for x in sys.argv[3:]] or [mt[0], mt[-1]]
idx = list(dict.fromkeys(int(np.argmin(np.abs(mt - w))) for w in want))        # each map once
z, rho, cen, t_all = G["z"], G["rho"], G["centres"], G["t"]
ext = [z[0] - 0.05, z[-1] + 0.05, 0.0, rho[-1] + 0.05]
nh = G["m_irr"].shape[1]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
fig, axs = plt.subplots(len(idx), 4, figsize=(20, 4.3 * len(idx)), constrained_layout=True, squeeze=False)
COLS = ["#2a6fdb", "#d1495b", "#1b9e77"]
for row, i in zip(axs, idx):
    kr, sp = G["map_kret"][i], G["map_spec"][i]
    j = int(np.where(np.isclose(t_all, mt[i]))[0][-1])        # the same time in the horizon tables
    if "centres_t" in G.files:                                # sing_ax.py --move: the centres at that time
        cen = G["centres_t"][j]
    for ax, A, title, cmap, lim in ((row[0], np.log10(np.maximum(kr, 1e-16)), "log10 of the Kretschmann scalar", "viridis", (None, None)),
                                    (row[1], np.log10(np.maximum(sp, 1e-12)), "log10 |speciality index - 1|", "magma", (-8, 0.5))):
        im = ax.imshow(A.T, origin="lower", extent=ext, aspect="equal", cmap=cmap, vmin=lim[0], vmax=lim[1])
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(f"{title}, t = {mt[i]:g}")
        ax.set_xlabel("z")
        ax.set_ylabel("rho")
        for h in range(nh):                                   # the apparent horizons
            c = G["coef"][j, h]
            if np.all(np.isfinite(c)):
                th = np.linspace(0, np.pi, 181)
                r = np.polynomial.legendre.legval(np.cos(th), c)
                ax.plot(cen[h][2] + r * np.cos(th), r * np.sin(th), color="w", lw=1.0)
        if "common_coef" in G.files and np.all(np.isfinite(G["common_coef"][j])):
            th = np.linspace(0, np.pi, 181)
            r = np.polynomial.legendre.legval(np.cos(th), G["common_coef"][j])
            ax.plot(r * np.cos(th), r * np.sin(th), color="w", lw=1.0, ls="--")
    row[2].semilogy(z, np.maximum(kr[:, 0], 1e-16), color="#222222", lw=1.3, label="Kretschmann scalar")
    row[2].semilogy(z, np.maximum(np.abs(G["map_ham"][i][:, 0]), 1e-16), color="#999999", lw=1.0, ls=":",
                    label="|Hamiltonian constraint| (for scale)")
    row[2].set_title(f"next to the axis (rho = {rho[0]:g}), t = {mt[i]:g}")
    row[2].set_xlabel("z")
    row[2].legend(fontsize=8)
    row[2].grid(alpha=0.3, which="both", lw=0.4)
    for h in range(nh):
        m = G["m_irr"][j, h]
        row[3].plot(np.rad2deg(G["theta_q"]), G["kret_hor"][j, h] * 4.0 / 3.0 * m ** 4, color=COLS[h], lw=1.3,
                    label=f"horizon about z = {cen[h][2]:+g} (M_irr = {m:.6f})")
    row[3].set_title(f"Kretschmann scalar on the horizons x (4/3) M_irr^4, t = {mt[i]:g}\n(1 for an isolated Schwarzschild hole)")
    row[3].set_xlabel("theta from the +z axis (degrees)")
    row[3].legend(fontsize=8)
    row[3].grid(alpha=0.3)
    s = np.isfinite(kr)
    print(f"t = {mt[i]:g}: Kretschmann scalar on the grid {np.nanmin(kr):.3e} .. {np.nanmax(kr):.3e}; |speciality - 1|: median "
          f"{np.nanmedian(sp):.2e}, max {np.nanmax(sp):.2e}; |E.B| max {np.nanmax(np.abs(G['map_eb'][i])):.2e} (0 by symmetry); "
          f"|Hamiltonian| max {np.nanmax(np.abs(G['map_ham'][i])):.2e}; reflection z -> -z of the Kretschmann scalar, max relative "
          f"{np.nanmax(np.abs(kr - kr[::-1]) / np.abs(kr)):.2e}")
    for h in range(nh):
        v = G["kret_hor"][j, h] * 4.0 / 3.0 * G["m_irr"][j, h] ** 4
        print(f"   horizon about z = {cen[h][2]:+g}: Kretschmann x (4/3) M_irr^4 from {np.nanmin(v):.6f} to {np.nanmax(v):.6f}"
              f" (theta = 0: {v[0]:.6f}, 90: {v[len(v) // 2]:.6f}, 180: {v[-1]:.6f})")
fig.suptitle("white: the apparent horizons (dashed: a common one); white patches: the cores (no points)", fontsize=9)
fig.savefig(out, dpi=120)
print("wrote", out)

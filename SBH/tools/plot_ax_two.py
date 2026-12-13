"""A two-hole sing_ax.py run (--d) on the (z, rho) plane: the network's fields, where the residual sits, the
constraints, the reflection symmetry. (2026-12-11)

    python tools/plot_ax_two.py OUT.png RUN_DIR [WINDOW] [--mid]

RUN_DIR/grid_wNNN.npz of sing_ax.py (cell-centred grid |z| < 8, rho < 8, step 0.1, at the middle and the end of the
window; NaN inside the two cores): val (2, n_z, n_rho, 22) the fields, q the per-point summand of the Einstein +
gauge loss, res (.., 22) the residual rows, chiH and chiM the division-free Hamiltonian and momentum constraints.
WINDOW: default the last one. --mid: the middle of the window instead of its end.
Top: alpha, Khat, beta^z of the network; log10 of the loss summand. Bottom: log10 |chi H|, log10 |chi M|; the
fields on the first row of cells next to the axis (rho = 0.05) against z; |f(z) - f(-z)| there (equal masses: the
solution is symmetric, the network is not told). Prints the loss summand by region and by group of equations.
"""
import glob
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

argv = sys.argv[1:]
mid = "--mid" in argv
argv = [x for x in argv if x != "--mid"]
out, d = argv[0], argv[1]
files = sorted(glob.glob(f"{d}/grid_w*.npz"))
f = files[int(argv[2])] if len(argv) > 2 else files[-1]
G = np.load(f)
it = 0 if mid else 1
z, rho, t = G["z"], G["rho"], float(G["t"][it])
cen = G["centres_t"][it] if "centres_t" in G.files else G["centres"]      # sing_ax.py --move: the centres at that time
V, q, res, cH, cM = G["val"][it], G["q"][it], G["res"][it], G["chiH"][it], G["chiM"][it]
AL, CHI, KH, BZ = 18, 12, 13, 21
ext = [z[0] - 0.05, z[-1] + 0.05, 0.0, rho[-1] + 0.05]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
fig, axs = plt.subplots(2, 4, figsize=(19, 7.2), constrained_layout=True)


def show(ax, A, title, cmap="viridis", sym=False, vmin=None, vmax=None):
    if sym:
        m = np.nanmax(np.abs(A))
        vmin, vmax = -m, m
    im = ax.imshow(A.T, origin="lower", extent=ext, aspect="equal", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, shrink=0.75)
    ax.set_title(title)
    ax.set_xlabel("z")
    ax.set_ylabel("rho")
    for c in cen:
        ax.plot(c[2], 0.0, "k+", ms=7, clip_on=False)


lg = lambda A: np.log10(np.maximum(np.abs(A), 1e-16))
show(axs[0, 0], V[:, :, AL], f"alpha of the network, t = {t:g}")
show(axs[0, 1], V[:, :, KH], "Khat of the network", cmap="RdBu_r", sym=True)
show(axs[0, 2], V[:, :, BZ], "beta^z of the network", cmap="RdBu_r", sym=True)
show(axs[0, 3], lg(q), "log10 of the loss summand (Einstein + gauge, weighted)", cmap="magma")
show(axs[1, 0], lg(cH), "log10 |chi H| (Hamiltonian constraint)", cmap="magma")
show(axs[1, 1], lg(np.sqrt((cM ** 2).sum(axis=2))), "log10 |chi M| (momentum constraint)", cmap="magma")
ax = axs[1, 2]
for i, nm, c in ((AL, "alpha", "#2a6fdb"), (CHI, "chi", "#1b9e77"), (KH, "Khat", "#d1495b"), (BZ, "beta^z", "#e8a33d")):
    ax.plot(z, V[:, 0, i], color=c, lw=1.3, label=nm)
ax.set_title(f"the network's fields next to the axis (rho = {rho[0]:g})")
ax.set_xlabel("z")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax = axs[1, 3]
for i, nm, c, sgn in ((AL, "alpha", "#2a6fdb", 1), (CHI, "chi", "#1b9e77", 1), (KH, "Khat", "#d1495b", 1), (BZ, "beta^z", "#e8a33d", -1)):
    A = V[:, :, i]
    ax.semilogy(z[z > 0], np.maximum(np.nanmax(np.abs(A - sgn * A[::-1]), axis=1)[z > 0], 1e-16), color=c, lw=1.3, label=nm)
ax.set_title("|f(z) - f(-z)|, largest over rho (beta^z: |f(z) + f(-z)|)")
ax.set_xlabel("z")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.suptitle(f"{d.rstrip('/').split('/')[-1]}: {f.split('/')[-1]}, t = {t:g}; crosses: the punctures; white: the cores (no points)", fontsize=9)
fig.savefig(out, dpi=130)
print("wrote", out)

zz, rr = np.meshgrid(z, rho, indexing="ij")
r1 = np.sqrt(rr ** 2 + (zz - cen[0][2]) ** 2)
r2 = np.sqrt(rr ** 2 + (zz - cen[1][2]) ** 2)
rn = np.minimum(r1, r2)
print(f"t = {t:g}; loss summand q on the grid (uniform cells in z and rho, not the training measure): mean {np.nanmean(q):.2e}, "
      f"max {np.nanmax(q):.2e}")
print("distance to the nearest puncture   mean q      max q   rms chi H   rms |chi M|   cells")
for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 12.0)):
    s = (rn >= lo) & (rn < hi) & np.isfinite(q)
    if s.any():
        print(f"   {lo:4.1f} - {hi:4.1f}                  {q[s].mean():.2e}  {q[s].max():.2e}   {np.sqrt((cH[s] ** 2).mean()):.2e}   "
              f"{np.sqrt((cM[s] ** 2).sum(axis=1).mean()):.2e}   {int(s.sum())}")
s = np.isfinite(q)
grp = (("gt (0-5)", slice(0, 6)), ("At (6-11)", slice(6, 12)), ("chi", slice(12, 13)), ("Khat", slice(13, 14)),
       ("Theta", slice(14, 15)), ("Ghat (15-17)", slice(15, 18)), ("alpha", slice(18, 19)), ("beta (19-21)", slice(19, 22)))
print("mean square of the residual rows on the grid (unweighted): " + ", ".join(f"{n} {np.mean(res[s][:, sl] ** 2):.2e}" for n, sl in grp))
for i, nm, sgn in ((AL, "alpha", 1), (CHI, "chi", 1), (KH, "Khat", 1), (BZ, "beta^z", -1)):
    A = V[:, :, i]
    print(f"reflection z -> -z, max over the grid: {nm} {np.nanmax(np.abs(A - sgn * A[::-1])):.2e} (field range {np.nanmin(A):.3g} .. {np.nanmax(A):.3g})")

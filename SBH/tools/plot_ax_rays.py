"""A sing_ax.py run ray by ray: errors against the 1D reference, the non-spherical parts, the mass. (2026-12-10)

    python tools/plot_ax_rays.py OUT.png T [--rin R] AX_RUN_DIR [NAME=RUN_1D_DIR ...]

AX_RUN_DIR/report.npz of sing_ax.py: err_rays (n_t, 5, n_r, 10), the ten radial functions read off along the rays
theta = 0, 45, 90, 135, 180 degrees minus the 1D reference; nonsph (n_t, 5, n_r, 4), the parts of gt, At, Ghat, beta
that a spherical field does not have; mass_rays (n_t, 5, n_r), m/M - 1 by the spherical formula along each ray.
Panels: |error| of alpha, Khat, B, chi on each ray (one colour per ray), the non-spherical parts (largest over the
rays) and |m/M - 1| on each ray. NAME=RUN_1D_DIR adds a sing_1d.py run (its report.npz) as a black dashed line: the
radial network's error at the same time. Prints the rms by band of r. --rin R shades the exact core.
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
out, T, axd = argv[0], float(argv[1]), argv[2]
runs1 = [s.split("=", 1) for s in argv[3:]]
z = np.load(f"{axd}/report.npz")
k = int(np.argmin(np.abs(z["t"] - T)))
r, th, names = z["r"], z["theta"], [str(n) for n in z["fields"]]
E, NS, M = z["err_rays"][k], z["nonsph"][k], z["mass_rays"][k]
COLS = ["#2a6fdb", "#1b9e77", "#e8a33d", "#d1495b", "#8a5cd0"]
DASH = ["--", ":", "-."]
PAN = ["alpha", "Khat", "B", "chi"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.0), constrained_layout=True, sharex=True)
one = []
for lab, d in runs1:
    z1 = np.load(f"{d}/report.npz")
    k1 = int(np.argmin(np.abs(z1["t"] - T)))
    one.append((lab, z1["r"], z1["err"][k1], z1["mass"][k1], [str(n) for n in z1["fields"]], float(z1["t"][k1])))
for ax, p in zip([axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0]], PAN):
    for j, c in enumerate(COLS):
        ax.loglog(r, np.maximum(np.abs(E[j, :, names.index(p)]), 1e-13), color=c, lw=1.2, label=f"ray theta = {th[j]:g}")
    for (lab, r1, e1, m1, n1, t1), ls in zip(one, DASH):
        ax.loglog(r1, np.maximum(np.abs(e1[:, n1.index(p)]), 1e-13), color="#222222", lw=1.3, ls=ls, label=lab)
    ax.set_title(f"|error of {p}| against the 1D reference, t = {z['t'][k]:g}")
ax = axs[1, 1]
for j, (nm, c) in enumerate(zip(z["nonsph_names"], COLS)):
    ax.loglog(r, np.maximum(NS[:, :, j].max(axis=0), 1e-13), color=c, lw=1.2, label=f"{nm}")
ax.set_title("non-spherical parts of the network's fields (largest over the rays)")
ax.legend(fontsize=8)
ax = axs[1, 2]
for j, c in enumerate(COLS):
    ax.loglog(r, np.maximum(np.abs(M[j]), 1e-13), color=c, lw=1.2)
for (lab, r1, e1, m1, n1, t1), ls in zip(one, DASH):
    ax.loglog(r1, np.maximum(np.abs(m1), 1e-13), color="#222222", lw=1.3, ls=ls)
ax.set_title("|m/M - 1| along each ray (Misner-Sharp, spherical formula)")
for ax in axs.flat:
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.set_xlim(0.9 * r.min(), 1.1 * r.max())
    if rin > 0:
        ax.axvspan(0.9 * r.min(), rin, color="#999999", alpha=0.18, lw=0)
for ax in axs[1]:
    ax.set_xlabel("distance r to the puncture")
axs[0, 0].legend(fontsize=7.5, loc="best")
if rin > 0:
    fig.suptitle(f"grey: r < {rin:g}, the template's exact core (no network there)", fontsize=9)
fig.savefig(out, dpi=140)
print("wrote", out)

BANDS = [(max(rin, 0.2), 0.5), (0.5, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 20.0)]
rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
print(f"t = {z['t'][k]:g}; rms over r in the band (and over the 5 rays); spread = max over r of (max - min over the rays)")
hdr = "band        " + "".join(f"{p + ' ax':>11s}{p + ' spread':>14s}" + "".join(f"{p + ' ' + o[0][:12]:>20s}" for o in one) for p in PAN)
print(hdr)
for lo, hi in BANDS:
    s = (r >= lo) & (r < hi)
    line = f"{lo:5.3g}-{hi:<5.3g} "
    for p in PAN:
        i = names.index(p)
        line += f"{rms(E[:, s, i]):11.2e}{np.ptp(E[:, s, i], axis=0).max():14.2e}"
        for lab, r1, e1, m1, n1, t1 in one:
            s1 = (r1 >= lo) & (r1 < hi)
            line += f"{rms(e1[s1, n1.index(p)]):20.2e}"
    print(line)
print("non-spherical parts, max over the band and the rays: " + ", ".join(str(n) for n in z["nonsph_names"]))
for lo, hi in BANDS:
    s = (r >= lo) & (r < hi)
    print(f"{lo:5.3g}-{hi:<5.3g} " + "".join(f"{NS[:, s, j].max():11.2e}" for j in range(4))
          + f"   max |m/M - 1| on the rays {np.abs(M[:, s]).max():.2e}"
          + "".join(f", {o[0]}: {np.abs(o[3][(o[1] >= lo) & (o[1] < hi)]).max():.2e}" for o in one))

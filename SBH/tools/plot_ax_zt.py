"""Constraint violation of the network's solution on the z axis against time (the z-t plane), with the apparent
horizons and the places of the templates, for runs of sing_ax.py.

    python tools/plot_ax_zt.py OUT.png "LABEL=RUN/geom.npz[+RUN2/geom.npz]" ["LABEL=..."] [--zmax 2.5]

geom.npz is the file of `sing_ax.py --eval_geom` (it holds axis_z, axis_chiH, axis_chiM: the division-free
constraints chi H and |chi M| at rho = 0, 601 points in |z| <= --geom_axis_z, at every evaluated time). Several
files joined by "+" are drawn on the same axes (a two-hole run and the single-hole stage that continues it).

One row per LABEL, two panels: log10 |chi H| and log10 |chi M| in colour, z across and t upwards, each window drawn
as its own block (so a jump at a seam shows). On top:
  black solid        the template centres z_c(t) (the punctures; the origin in a single-hole stage); the white band
                     about each is the core |z - z_c| < r_min, where there is no network and no points;
  dotted             |z - z_c| = r_c on both sides of a centre, where THAT template's weight W = exp(-(r / r_c)^2)
                     has fallen to 1/e. One colour per hole (white: the hole at z > 0, with a black centre line;
                     green: the hole at z < 0, centre line green too): with r_c = 1 and holes about 1 apart the
                     inner line of each template lies beside the OTHER hole and moves against that hole;
  cyan solid         where each hole's apparent horizon meets the axis (the trapped region lies between the pair);
  cyan dashed        where the common apparent horizon meets the axis, from the time it exists.
The colour scale of each column is shared by all rows. Prints, per file, the rms of chi H and |chi M| on the axis
outside every horizon and inside the horizons, per window.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

args = sys.argv[1:]
zmax = None
if "--zmax" in args:
    i = args.index("--zmax")
    zmax = float(args[i + 1])
    del args[i:i + 2]
if len(args) < 2 or "=" not in args[1]:
    raise SystemExit(__doc__)
out, specs = args[0], args[1:]
SGN = (-1.0) ** np.arange(64)
HOLE_COL = ("w", "#7CFC00")                                # the hole at z >= 0 (or the single hole), the hole at z < 0


def load(path):
    z = np.load(path, allow_pickle=True)
    if "axis_chiH" not in z:
        raise SystemExit(f"{path}: no axis_chiH (made before 17 Dec 2026): run --eval_geom again")
    G = {k: z[k] for k in ("t", "window", "coef", "centres_t", "axis_z", "axis_chiH", "axis_chiM")}
    G["r_c"], G["r_min"] = float(z["r_c"]), float(z["r_min"])
    n = G["coef"].shape[2]
    zc = G["centres_t"][:, :, 2]                                          # (n_t, n_holes)
    G["zc"] = zc
    G["top"] = zc + G["coef"].sum(axis=2)                                 # horizon on the axis, theta = 0
    G["bot"] = zc - (G["coef"] * SGN[:n]).sum(axis=2)                     # theta = pi
    if "common_coef" in z and z["common_coef"].ndim == 2:
        cc = z["common_coef"]
        G["ctop"], G["cbot"] = cc.sum(axis=1), -(cc * SGN[:n]).sum(axis=1)
    else:
        G["ctop"] = G["cbot"] = np.full(len(G["t"]), np.nan)
    return G


rows = []
for spec in specs:
    label, rest = spec.split("=", 1)
    rows.append((label, [load(p) for p in rest.split("+")]))
lg = lambda v: np.log10(np.maximum(np.abs(v), 1e-300))
lim = []
for key in ("axis_chiH", "axis_chiM"):
    allv = np.concatenate([lg(G[key][np.isfinite(G[key])]) for _, Gs in rows for G in Gs])
    lim.append((np.floor(np.percentile(allv, 2)), np.ceil(np.percentile(allv, 99.8))))
fig, axs = plt.subplots(len(rows), 2, figsize=(14.0, 4.6 * len(rows)), squeeze=False)
for r, (label, Gs) in enumerate(rows):
    for c, (key, name) in enumerate((("axis_chiH", "chi H (Hamiltonian constraint)"),
                                     ("axis_chiM", "|chi M| (momentum constraint)"))):
        ax = axs[r, c]
        ax.set_facecolor("white")
        for G in Gs:
            t, w, z = G["t"], G["window"], G["axis_z"]
            for k in np.unique(w):
                i = np.where(w == k)[0]
                if len(i) < 2:
                    continue
                pm = ax.pcolormesh(z, t[i], lg(G[key][i]), shading="gouraud", cmap="magma", vmin=lim[c][0],
                                   vmax=lim[c][1], rasterized=True)
                for h in range(G["zc"].shape[1]):
                    col = HOLE_COL[int(G["zc"][0, h] < 0)]            # one colour per hole: centre and its W = 1/e pair
                    ax.plot(G["zc"][i, h], t[i], color="k" if col == "w" else col, lw=1.1)
                    for s in (-1.0, 1.0):
                        ax.plot(G["zc"][i, h] + s * G["r_c"], t[i], color=col, lw=1.2, ls=":")
                    ax.plot(G["top"][i, h], t[i], color="cyan", lw=1.3)
                    ax.plot(G["bot"][i, h], t[i], color="cyan", lw=1.3)
                ax.plot(G["ctop"][i], t[i], color="cyan", lw=1.3, ls="--")
                ax.plot(G["cbot"][i], t[i], color="cyan", lw=1.3, ls="--")
        zm = zmax if zmax is not None else float(np.max(np.abs(Gs[0]["axis_z"])))
        ax.set_xlim(-zm, zm)
        ax.set_xlabel("z (on the axis, rho = 0)")
        ax.set_ylabel("t")
        ax.set_title(f"{label}: log10 of the network's {name}", fontsize=10)
        fig.colorbar(pm, ax=ax, pad=0.01)
    for G in Gs:
        t, z = G["t"], G["axis_z"]
        zz = z[None, :]
        inside = np.zeros((len(t), len(z)), bool)
        for h in range(G["zc"].shape[1]):
            inside |= (zz > G["bot"][:, h, None]) & (zz < G["top"][:, h, None])
        cin = (zz > G["cbot"][:, None]) & (zz < G["ctop"][:, None])        # False where there is no common horizon
        inside |= cin
        print(f"{label}: rms on the axis, |z| <= {np.max(np.abs(z)):g}, per window: outside every horizon chi H, "
              f"|chi M| | inside a horizon chi H, |chi M|")
        for k in np.unique(G["window"]):
            i = G["window"] == k
            f = lambda key, m: np.sqrt(np.nanmean(np.where(m[i], G[key][i], np.nan) ** 2))
            print(f"   window {k} (t = {t[i].min():g} - {t[i].max():g}): {f('axis_chiH', ~inside):.2e}, "
                  f"{f('axis_chiM', ~inside):.2e} | {f('axis_chiH', inside):.2e}, {f('axis_chiM', inside):.2e}"
                  + ("   common horizon" if np.isfinite(G["ctop"][i]).any() else ""))
two = any(G["zc"].shape[1] == 2 for _, Gs in rows for G in Gs)
h = [plt.Line2D([], [], color="k", lw=1.1), plt.Line2D([], [], color="0.6", lw=1.2, ls=":")]
lab = ["black: template centre (puncture) of the hole at z > 0, or of the single hole; white band: a core, no points",
       "white dotted: where the weight of THAT template is 1/e (r_c on either side of its centre)"]
if two:
    h += [plt.Line2D([], [], color=HOLE_COL[1], lw=1.1), plt.Line2D([], [], color=HOLE_COL[1], lw=1.2, ls=":")]
    lab += ["green: template centre of the hole at z < 0",
            "green dotted: where the weight of that template is 1/e (r_c on either side of its centre)"]
h += [plt.Line2D([], [], color="c", lw=1.3), plt.Line2D([], [], color="c", lw=1.3, ls="--")]
lab += ["cyan: apparent horizon of each hole on the axis", "cyan dashed: common apparent horizon on the axis"]
fig.legend(h, lab, loc="lower center", ncol=1, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, (0.22 * len(lab) + 0.25) / (4.6 * len(rows)), 1, 1))   # room for the legend, in inches
fig.savefig(out, dpi=130)
print("wrote", out)

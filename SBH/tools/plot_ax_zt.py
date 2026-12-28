"""Quantities of the network's solution on the z axis against time (the z-t plane), with the apparent horizons and
the places of the templates, for runs of sing_ax.py.

    python tools/plot_ax_zt.py OUT.png "LABEL=RUN/geom.npz[+RUN2/geom.npz]" ["LABEL=..."]
                               [--panels chiH,chiM] [--wrap N] [--zmax 2.5]

geom.npz is the file of `sing_ax.py --eval_geom` (rho = 0, 601 points in |z| <= --geom_axis_z, at every evaluated
time). Several files joined by "+" are drawn on the same axes (a two-hole run and the single-hole stage that
continues it). --panels, in the order given (default chiH,chiM):

  chiH, chiM, q         log10 of |chi H|, |chi M| (division-free constraints) and of the loss summand (Einstein +
                        gauge rows, weighted) of the trained solution;
  chiH0, chiM0, q0      the same with the network switched off: the superposed templates alone, with the trained
                        centres and template mass (and the initial data's offset U0 - templates(0)). Where this is
                        large the templates are not a solution and the network has to repair them;
  net_alpha, net_chi    what the network adds: ln(alpha / alpha without the network), the same for chi;
  net_Khat, net_betaz   Khat and beta^z minus their values without the network;
  alpha, chi            log10 of the network's lapse and chi themselves (both go to zero at a puncture: this is how
                        the punctures inside the single hole after the collision were found, 17 Dec);
  W_other               the weight W = exp(-(r / r_c)^2) of the FARTHER template at each point (two holes): how far
                        each template reaches into the other hole's zone (0: not at all, 1: fully).

One row per LABEL and one column per panel; with one LABEL, --wrap N puts the panels in N columns. Each window is
drawn as its own block (so a jump at a seam shows). On top:
  solid in a white band   the template centres z_c(t) (the punctures; the origin in a single-hole stage), black for
                          the hole at z > 0 or the single hole, green for the hole at z < 0; the white band is the
                          core |z - z_c| < r_min, where there is no network and no points;
  dotted, same colour     |z - z_c| = r_c on either side of that centre, where THAT template's weight is 1/e
                          (white for the hole at z > 0). With r_c = 1 and holes about 1 apart the inner line of
                          each template lies beside the OTHER hole and moves against that hole;
  cyan solid              where each hole's apparent horizon meets the axis (the trapped region lies between);
  cyan dashed             where the common apparent horizon meets the axis, from the time it exists.
The colour scale of each panel is shared by all rows. Prints, per file and window, axis means of the panels shown.
"""
import sys
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

args = sys.argv[1:]


def opt(name, default, conv=str):
    if name in args:
        i = args.index(name)
        v = conv(args[i + 1])
        del args[i:i + 2]
        return v
    return default


zmax = opt("--zmax", None, float)
panels = opt("--panels", "chiH,chiM").split(",")
wrap = opt("--wrap", None, int)
if len(args) < 2 or "=" not in args[1]:
    raise SystemExit(__doc__)
out, specs = args[0], args[1:]
SGN = (-1.0) ** np.arange(64)
HOLE_COL = ("w", "#7CFC00")                                # the hole at z >= 0 (or the single hole), the hole at z < 0
LOG = {"chiH": ("axis_chiH", "chi H (Hamiltonian constraint)"), "chiM": ("axis_chiM", "|chi M| (momentum constraint)"),
       "q": ("axis_q", "loss summand"), "chiH0": ("axis_chiH0", "chi H, NETWORK OFF (templates alone)"),
       "chiM0": ("axis_chiM0", "|chi M|, NETWORK OFF (templates alone)"),
       "q0": ("axis_q0", "loss summand, NETWORK OFF (templates alone)")}
FLD = {"alpha": (0, "alpha (lapse)"), "chi": (1, "chi")}      # the network's own fields, log10 (a puncture: both -> 0)
NET = {"net_alpha": (0, True, "what the network adds to ln alpha"), "net_chi": (1, True, "what the network adds to ln chi"),
       "net_Khat": (2, False, "what the network adds to Khat"), "net_betaz": (3, False, "what the network adds to beta^z")}


def load(path):
    z = np.load(path, allow_pickle=True)
    if "axis_fields0" not in z:
        raise SystemExit(f"{path}: no axis_fields0 (made before 17 Dec 2026, 02:00): run --eval_geom again")
    G = {k: z[k] for k in ("t", "window", "coef", "centres_t", "axis_z", "axis_chiH", "axis_chiM", "axis_q",
                           "axis_chiH0", "axis_chiM0", "axis_q0", "axis_fields", "axis_fields0")}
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


def value(G, pn):
    """(array (n_t, n_z), is it a log10 panel)."""
    if pn in LOG:
        return np.log10(np.maximum(np.abs(G[LOG[pn][0]]), 1e-300)), True
    if pn in FLD:
        return np.log10(np.maximum(np.abs(G["axis_fields"][..., FLD[pn][0]]), 1e-300)), True
    if pn in NET:
        i, is_log, _ = NET[pn]
        f, f0 = G["axis_fields"][..., i], G["axis_fields0"][..., i]
        return (np.log(np.abs(f / f0)) if is_log else f - f0), False
    if pn == "W_other":
        W = np.exp(-((G["axis_z"][None, :, None] - G["zc"][:, None, :]) / G["r_c"]) ** 2)
        v = W.min(axis=2) if W.shape[2] == 2 else np.full(W.shape[:2], np.nan)
        return np.where(np.isfinite(G["axis_q"]), v, np.nan), False
    raise SystemExit(f"unknown panel {pn}: one of {', '.join(list(LOG) + list(FLD) + list(NET) + ['W_other'])}")


rows = []
for spec in specs:
    label, rest = spec.split("=", 1)
    Gs = [load(p) for p in rest.split("+")]
    for i in range(len(Gs) - 1):                       # a continuation replaces the run before it from its first time
        keep = Gs[i]["t"] < Gs[i + 1]["t"][0] - 1e-9  # on (2026-12-20); the last row at the switch time is kept
        keep |= np.isclose(Gs[i]["t"], Gs[i + 1]["t"][0]) & (np.cumsum(np.isclose(Gs[i]["t"], Gs[i + 1]["t"][0])) == 1)
        for k_, v_ in Gs[i].items():
            if isinstance(v_, np.ndarray) and v_.shape[:1] == keep.shape:
                Gs[i][k_] = v_[keep]
    rows.append((label, Gs))
lim = {}
for pn in panels:
    allv = np.concatenate([value(G, pn)[0][np.isfinite(G["axis_q"])] for _, Gs in rows for G in Gs])
    allv = allv[np.isfinite(allv)]
    if pn in LOG:
        lim[pn] = (np.floor(2 * np.percentile(allv, 2)) / 2, np.ceil(2 * np.percentile(allv, 99.8)) / 2, "magma")
    elif pn in FLD:
        lim[pn] = (np.floor(2 * np.percentile(allv, 0.2)) / 2, 0.0, "viridis")
    elif pn == "W_other":
        lim[pn] = (0.0, 1.0, "viridis")
    else:
        m = np.percentile(np.abs(allv), 99.5)
        lim[pn] = (-m, m, "RdBu_r")
if len(rows) == 1 and wrap:
    ncol, nrow = wrap, int(np.ceil(len(panels) / wrap))
else:
    ncol, nrow = len(panels), len(rows)
fig, axs = plt.subplots(nrow, ncol, figsize=(7.0 * ncol, 4.6 * nrow), squeeze=False)
for a_ in axs.ravel():
    a_.set_visible(False)
for r, (label, Gs) in enumerate(rows):
    for c, pn in enumerate(panels):
        ax = axs.ravel()[c] if (len(rows) == 1 and wrap) else axs[r, c]
        ax.set_visible(True)
        ax.set_facecolor("white" if lim[pn][2] != "RdBu_r" else "0.8")
        for G in Gs:
            t, w, z = G["t"], G["window"], G["axis_z"]
            v = value(G, pn)[0]
            for k in np.unique(w):
                i = np.where(w == k)[0]
                if len(i) < 2:
                    continue
                pm = ax.pcolormesh(z, t[i], v[i], shading="gouraud", cmap=lim[pn][2], vmin=lim[pn][0],
                                   vmax=lim[pn][1], rasterized=True)
                for h in range(G["zc"].shape[1]):
                    col = HOLE_COL[int(G["zc"][0, h] < 0)]            # one colour per hole: centre and its W = 1/e pair
                    ax.plot(G["zc"][i, h], t[i], color="k" if col == "w" else col, lw=1.1)
                    for s in (-1.0, 1.0):
                        ax.plot(G["zc"][i, h] + s * G["r_c"], t[i], color="k" if (col == "w" and lim[pn][2] == "RdBu_r")
                                else col, lw=1.2, ls=":")
                    ax.plot(G["top"][i, h], t[i], color="cyan", lw=1.3)
                    ax.plot(G["bot"][i, h], t[i], color="cyan", lw=1.3)
                ax.plot(G["ctop"][i], t[i], color="cyan", lw=1.3, ls="--")
                ax.plot(G["cbot"][i], t[i], color="cyan", lw=1.3, ls="--")
        zm = zmax if zmax is not None else float(np.max(np.abs(Gs[0]["axis_z"])))
        ax.set_xlim(-zm, zm)
        ax.set_xlabel("z (on the axis, rho = 0)")
        ax.set_ylabel("t")
        name = ("log10 of the network's " + (LOG[pn][1] if pn in LOG else FLD[pn][1])) if (pn in LOG or pn in FLD) else (
            NET[pn][2] if pn in NET else "weight of the farther template, min(W_1, W_2)")
        ax.set_title("\n".join(textwrap.wrap(f"{label}: {name}", 85)), fontsize=10)
        fig.colorbar(pm, ax=ax, pad=0.01)
    for G in Gs:
        t = G["t"]
        print(f"{label}: per window, on the axis |z| <= {np.max(np.abs(G['axis_z'])):g}: "
              + ", ".join(("rms " if pn in NET else "mean ") + pn for pn in panels))
        for k in np.unique(G["window"]):
            i = G["window"] == k
            vals = []
            for pn in panels:
                v, is_log = value(G, pn)
                v = v[i]
                vals.append(f"{np.nanmean(10.0 ** v):.2e}" if is_log else
                            (f"{np.sqrt(np.nanmean(v ** 2)):.2e}" if pn in NET else f"{np.nanmean(v):.3f}"))
            print(f"   window {k} (t = {t[i].min():g} - {t[i].max():g}): " + ", ".join(vals)
                  + ("   common horizon" if np.isfinite(G["ctop"][i]).any() else ""))
two = any(G["zc"].shape[1] == 2 for _, Gs in rows for G in Gs)
h = [plt.Line2D([], [], color="k", lw=1.1), plt.Line2D([], [], color="0.6", lw=1.2, ls=":")]
lab = ["black: template centre (puncture) of the hole at z > 0, or of the single hole; white band: a core, no points",
       "white dotted (black on the red-blue panels): where the weight of THAT template is 1/e (r_c on either side of its centre)"]
if two:
    h += [plt.Line2D([], [], color=HOLE_COL[1], lw=1.1), plt.Line2D([], [], color=HOLE_COL[1], lw=1.2, ls=":")]
    lab += ["green: template centre of the hole at z < 0",
            "green dotted: where the weight of that template is 1/e (r_c on either side of its centre)"]
h += [plt.Line2D([], [], color="c", lw=1.3), plt.Line2D([], [], color="c", lw=1.3, ls="--")]
lab += ["cyan: apparent horizon of each hole on the axis", "cyan dashed: common apparent horizon on the axis"]
fig.legend(h, lab, loc="lower center", ncol=1, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, (0.22 * len(lab) + 0.25) / (4.6 * nrow), 1, 1))   # room for the legend, in inches
fig.savefig(out, dpi=130)
print("wrote", out)

"""The merger in a two-hole run of sing_ax.py: the apparent horizons in the (z, rho) plane and the horizon masses.

    python tools/plot_ax_merger.py OUT.png "LABEL=RUN/geom.npz[+STAGE/geom.npz][,M_ADM]" ["LABEL=..."]
    (geom.npz of --eval_geom; no "=" inside LABEL)

One row per run. Left: the network's two apparent horizons (solid) and the common horizon (dashed, once it exists)
at six times from the first time with a common horizon on (if none: over the whole run), crosses at the punctures.
Right: the irreducible masses against t: each hole, their sum, and the common horizon; a horizontal line at
M_ADM when it is given (the common horizon's mass must stay below it). Prints the first time with a common
horizon and its mass at every window end. +STAGE/geom.npz: the single hole that continues the run after the
collision (--merge_from): its horizon at four times (dash-dotted, warm colours) over the two-hole outlines, and its
mass on the right, so that the overlap in time shows whether the single hole took over the same horizon.
"""
import sys
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial import legendre as L

if len(sys.argv) < 3 or "=" not in sys.argv[2]:
    raise SystemExit(__doc__)
out, specs = sys.argv[1], sys.argv[2:]
th = np.linspace(0.0, np.pi, 241)
fig, axs = plt.subplots(len(specs), 2, figsize=(13.5, 4.6 * len(specs)), squeeze=False,
                        gridspec_kw={"width_ratios": [1.45, 1.0]})
for row, spec in enumerate(specs):
    label, rest = spec.split("=", 1)
    path, m_adm = (rest.split(",") + [None])[:2]
    path, stage = (path.split("+") + [None])[:2]
    z = np.load(path, allow_pickle=True)
    zs = np.load(stage, allow_pickle=True) if stage else None
    t, cm, cc, co, cen, mi = z["t"], z["common_m_irr"], z["common_coef"], z["coef"], z["centres_t"], z["m_irr"]
    has = np.isfinite(cm)
    ax = axs[row, 0]
    i0 = int(np.argmax(has)) if has.any() else 0
    pick = np.unique(np.round(np.linspace(i0, len(t) - 1, 6)).astype(int))
    cols = plt.cm.viridis(np.linspace(0.0, 0.9, len(pick)))
    for c, i in zip(cols, pick):
        for h in range(co.shape[1]):
            r = L.legval(np.cos(th), co[i][h])
            ax.plot(cen[i][h][2] + r * np.cos(th), r * np.sin(th), color=c, lw=1.4,
                    label=f"t = {t[i]:.2f}" if h == 0 else None)
            ax.plot(cen[i][h][2], 0.0, "+", color=c, ms=7)
        if has[i]:
            r = L.legval(np.cos(th), cc[i])
            ax.plot(r * np.cos(th), r * np.sin(th), color=c, lw=1.4, ls="--")
    if zs is not None:
        ps = np.unique(np.round(np.linspace(0, len(zs["t"]) - 1, 4)).astype(int))
        for c, i in zip(plt.cm.autumn(np.linspace(0.0, 0.75, len(ps))), ps):
            r = L.legval(np.cos(th), zs["coef"][i][0])
            ax.plot(r * np.cos(th), r * np.sin(th), color=c, lw=1.6, ls="-.", label=f"single hole, t = {zs['t'][i]:.2f}")
    ax.set_aspect("equal")
    ax.set_xlabel("z")
    ax.set_ylabel("rho")
    ax.set_title("\n".join(textwrap.wrap(f"{label}: the network's apparent horizons (solid) and common horizon (dashed)", 85)), fontsize=10)
    ax.set_ylim(-0.03, (1.75 if zs is not None else 1.45) * ax.get_ylim()[1])    # head room for the legend
    ax.legend(fontsize=8, ncol=5 if zs is not None else 6, loc="upper center")
    ax.grid(alpha=0.25)
    ax = axs[row, 1]
    for h in range(mi.shape[1]):
        ax.plot(t, mi[:, h], lw=1.2, label=f"hole at z {'>' if cen[0][h][2] > 0 else '<'} 0")
    ax.plot(t, mi.sum(axis=1), lw=1.2, color="0.45", label="sum of the two")
    if has.any():
        ax.plot(t[has], cm[has], "o-", ms=3, lw=1.4, color="k", label="common horizon")
    if zs is not None:
        ax.plot(zs["t"], zs["m_irr"][:, 0], "s-", ms=3, lw=1.4, color="tab:orange", label="the single hole's horizon")
        ts, ms_ = zs["t"], zs["m_irr"][:, 0]
        print(f"{label}: the single hole's horizon: " + ", ".join(
            f"t = {ts[i]:.2f}: {ms_[i]:.6f}" for i in range(len(ts)) if abs(ts[i] * 4 - round(ts[i] * 4)) < 1e-9
            and (i + 1 == len(ts) or ts[i + 1] > ts[i] or i == 0)))
    if m_adm is not None:
        ax.axhline(float(m_adm), color="tab:red", ls=":", lw=1.2, label=f"M_ADM = {float(m_adm):.4f}")
    ax.set_xlabel("t")
    ax.set_ylabel("irreducible mass of the network's horizons")
    ax.set_title("\n".join(textwrap.wrap(f"{label}: horizon masses", 62)), fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    if has.any():
        print(f"{label}: common horizon first found at t = {t[i0]:.3f} (M_irr {cm[i0]:.6f}; none at t = "
              f"{t[i0 - 1]:.3f}); at the window ends: "
              + ", ".join(f"t = {t[i]:.2f}: {cm[i]:.6f}" for i in range(i0, len(t))
                          if abs(t[i] * 4 - round(t[i] * 4)) < 1e-9 and (i + 1 == len(t) or t[i + 1] > t[i]))
              + (f"; M_ADM {float(m_adm):.6f}" if m_adm is not None else ""))
    else:
        print(f"{label}: no common horizon at any of the {len(t)} times")
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)

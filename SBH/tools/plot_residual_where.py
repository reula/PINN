"""Where the residual of a trained 1D window sits: in radius, in time, and in which equations. (2026-12-09)

    python tools/plot_residual_where.py OUT.png NAME=TR_NPZ [NAME=TR_NPZ ...]

TR_NPZ from `sing_1d.py <the run's flags> --eval_tr WINDOW.pkl --eval_tr_out TR_NPZ` (2026-12-09 format): q on a
(t, r) grid and on points of the base distribution (interior and end slice), row by row; q is the point's summand
of the einstein + gauge loss with the loss's own weights, so its mean over the base points is that loss.
Top row, one panel per run: log10 q on the (t, r) plane, shared colour scale; r < r_min (the exact core: the
template table alone, no network and no points) is hatched. Bottom row: (1) the loss per decade of r, interior (solid) and end slice (dashed, times lam_tapa): the
area under a curve is the loss term, and the grey steps (right axis) are the fraction of the points per decade; (2)
the interior loss per unit of time; (3) the share of each group of equations, interior (full bars) and end slice
(hatched); (4) concentration: the fraction of the interior loss carried by the fraction x of the points with the
largest q. Prints the same as tables. The first run is drawn black.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1]
runs = [s.split("=", 1) for s in sys.argv[2:]]
COLS = ["#222222", "#2a6fdb", "#e8a33d", "#d1495b", "#1b9e77"]
GROUPS = [("gt", slice(0, 6)), ("At", slice(6, 12)), ("chi", slice(12, 13)), ("Khat", slice(13, 14)),
          ("Theta", slice(14, 15)), ("Ghat", slice(15, 18)), ("alpha", slice(18, 19)), ("beta", slice(19, 22))]
Z = [(lab, np.load(f)) for lab, f in runs]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})
n = len(Z)
fig = plt.figure(figsize=(max(4.3 * n, 17), 8.2), constrained_layout=True)
gs = fig.add_gridspec(2, 4 * n)
maps = [np.log10(np.maximum(z["q"].sum(-1), 1e-300)) for _, z in Z]
rmin = float(Z[0][1]["r_min"])
RMAX = float(Z[0][1]["r"][-1])                              # the domain radius
BANDS = [(rmin, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 20.0), (20.0, RMAX * 1.0001)]
vis = [m[:, z["r"] >= rmin] for m, (_, z) in zip(maps, Z)]
lo, hi = np.percentile(np.concatenate([v.ravel() for v in vis]), [2, 99.9])
for j, ((lab, z), m) in enumerate(zip(Z, maps)):
    ax = fig.add_subplot(gs[0, 4 * j:4 * j + 4])
    pc = ax.pcolormesh(z["r"], z["t"], m, vmin=lo, vmax=hi, cmap="viridis", shading="auto")
    ax.axvspan(z["r"][0], rmin, facecolor="none", hatch="///", edgecolor="#ffffff", linewidth=0, alpha=0.6)
    ax.axvline(rmin, color="w", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.05, z["r"][-1])
    ax.set_xlabel("r")
    ax.set_ylabel("t")
    ax.set_title(f"{lab}\nlog10 of the loss summand q(t, r); hatched: exact core (the table alone, no points)")
    fig.colorbar(pc, ax=ax, pad=0.01)
w4 = n                                                     # four bottom panels, n grid columns each
a1, a2, a3, a4 = (fig.add_subplot(gs[1, k * w4:(k + 1) * w4]) for k in range(4))
edges = np.geomspace(rmin, RMAX * 1.0001, 41)
dlog = np.diff(np.log10(edges))
cen = np.sqrt(edges[1:] * edges[:-1])
a1b = a1.twinx()
print(f"{'':46s} interior  end term | interior loss by r band " + " ".join(f"{lo_:g}-{hi_:g}" for lo_, hi_ in BANDS))
for (lab, z), c in zip(Z, COLS):
    ri, ti, qi = z["samp_int_r"], z["samp_int_t"], z["samp_int_q"]
    re, qe, lt = z["samp_end_r"], z["samp_end_q"], float(z["lam_tapa"])
    si, se = qi.sum(1), lt * qe.sum(1)
    Li, Le = si.mean(), se.mean()
    hi_, _ = np.histogram(ri, edges, weights=si)
    he_, _ = np.histogram(re, edges, weights=se)
    a1.step(cen, hi_ / len(ri) / dlog, where="mid", color=c, lw=1.5, label=lab)
    a1.step(cen, he_ / len(re) / dlog, where="mid", color=c, lw=1.2, ls="--")
    if c == COLS[0]:
        a1b.step(cen, np.histogram(ri, edges)[0] / len(ri) / dlog, where="mid", color="#aaaaaa", lw=1.0)
    te = np.linspace(ti.min(), ti.max(), 11)
    ht, _ = np.histogram(ti, te, weights=si)
    a2.step(0.5 * (te[1:] + te[:-1]), ht / len(ti) / np.diff(te), where="mid", color=c, lw=1.5, label=lab)
    gi = np.array([qi[:, g].sum(1).mean() for _, g in GROUPS]) / Li
    ge = np.array([lt * qe[:, g].sum(1).mean() for _, g in GROUPS]) / Le
    k = [l for l, _ in Z].index(lab)
    x = np.arange(len(GROUPS))
    a3.bar(x + (k - (n - 1) / 2) * 0.8 / n - 0.2 / n, gi, 0.4 / n, color=c)
    a3.bar(x + (k - (n - 1) / 2) * 0.8 / n + 0.2 / n, ge, 0.4 / n, color=c, alpha=0.45, hatch="///")
    srt = np.sort(si)[::-1]
    a4.plot(np.arange(1, len(srt) + 1) / len(srt), np.cumsum(srt) / srt.sum(), color=c, lw=1.5, label=lab)
    band = [si[(ri >= lo_) & (ri < hi_)].sum() / si.sum() for lo_, hi_ in BANDS]
    bande = [se[(re >= lo_) & (re < hi_)].sum() / se.sum() for lo_, hi_ in BANDS]
    pts = [np.mean((ri >= lo_) & (ri < hi_)) for lo_, hi_ in BANDS]
    print(f"{lab[:46]:46s} {Li:.2e} {Le:.2e} | " + " ".join(f"{b:5.2f}" for b in band))
    print(f"{'  end slice by r band':69s}" + " ".join(f"{b:5.2f}" for b in bande))
    print(f"{'  fraction of the interior points':69s}" + " ".join(f"{b:5.2f}" for b in pts))
    print("  interior by tenth of the window: " + " ".join(f"{v:.2f}" for v in ht / ht.sum()))
    print("  interior by equation: " + " ".join(f"{g} {v:.2f}" for (g, _), v in zip(GROUPS, gi)))
    print("  end slice by equation: " + " ".join(f"{g} {v:.2f}" for (g, _), v in zip(GROUPS, ge)))
    print("  interior loss in the top 0.1% / 1% / 10% of the points: "
          + " / ".join(f"{srt[:max(int(f * len(srt)), 1)].sum() / srt.sum():.2f}" for f in (0.001, 0.01, 0.1))
          + f"; largest q / mean {srt[0] / Li:.0f}")
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xlabel("r"); a1.set_ylabel("loss per decade of r")
a1b.set_ylabel("fraction of the points per decade (grey)", color="#888888")
a1.set_title("where in r: interior (solid), end slice x lam_tapa (dashed)\narea under a curve = the loss term; colours as in the last panel")
a2.set_yscale("log"); a2.set_xlabel("t"); a2.set_ylabel("interior loss per unit time")
a2.set_title("where in t (interior points)")
a3.set_xticks(np.arange(len(GROUPS))); a3.set_xticklabels([g for g, _ in GROUPS])
a3.set_ylabel("share of the loss term"); a3.set_title("which equations: interior (full), end slice (hatched)")
a4.set_xscale("log"); a4.set_xlabel("fraction of the interior points, largest q first")
a4.set_ylabel("fraction of the interior loss"); a4.set_title("concentration"); a4.grid(alpha=0.3, which="both")
a4.legend(fontsize=7, frameon=False)
for ax in (a1, a2):
    ax.grid(alpha=0.3, which="both")
fig.savefig(out, dpi=130)
print("wrote", out)

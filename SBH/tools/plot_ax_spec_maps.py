"""The speciality index in the x-z plane at several times, in one figure (2026-12-22; the user: "add also the
speciality index in xz for different times in a single plot").

    python tools/plot_ax_spec_maps.py OUT.png "LABEL=RUN/geom.npz[+STAGE/geom.npz]" ["LABEL=..."]
                                      [--times 0,1,2,2.5] [--n 6] [--zmax 8] [--quantity spec|kret|ham|eb]

geom.npz is the file of `sing_ax.py --eval_geom` (maps on the grid z, rho at the window ends: map_t, map_spec = the
speciality index S = 27 J^2 / I^3 of the network's Weyl tensor, map_kret, map_ham, map_eb, map_centres). One row per
LABEL, one column per time; the colour is log10 |S - 1| (S = 1: algebraically special, type D or II - a single
stationary hole; away from 1: the field is general, e.g. radiation crossing or two holes). The half plane
(rho, z) is mirrored to x = -rho (axisymmetry), z upwards. "+STAGE": the single hole after the switch replaces the
two-hole run from its first time on. White dots: the punctures (the origin for a single hole); white circles: the
cores of radius r_min (no network inside). --times: the times wanted (the nearest stored one is taken); default
--n times spread evenly over the times all LABELs have. One colour scale for the whole figure.
The maps cover what `--eval_geom` stored: |z|, rho < 8 by default, the whole integration region with
`sing_ax.py --eval_geom ... --geom_map_r 20 --geom_map_h 0.125` (then the outer sphere is drawn as a black circle;
a two-hole file and its "+STAGE" must have the same grid).
--quantity: kret (log10 Kretschmann), ham (log10 |H|) or eb (log10 of the stored map_eb) instead of the speciality
index (map_spec holds |S - 1|).
"""
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out, specs, times, n_t, zmax, qty = args[0], [], None, 6, None, "spec"
i = 1
while i < len(args):
    if args[i] in ("--times", "--n", "--zmax", "--quantity"):
        v = args[i + 1]
        if args[i] == "--times":
            times = [float(x) for x in v.split(",")]
        elif args[i] == "--n":
            n_t = int(v)
        elif args[i] == "--zmax":
            zmax = float(v)
        else:
            qty = v
        i += 2
    else:
        specs.append(args[i])
        i += 1
NAME = {"spec": "log10 |speciality index - 1|", "kret": "log10 Kretschmann", "ham": "log10 |H|", "eb": "log10 |map_eb|"}[qty]


def load(files):
    """(t, maps (n_t, n_z, n_rho), centres, r_min) per time, a stage replacing its parent from its first time on."""
    global R_OUT
    T, V, C, RM, z, rho = [], [], [], [], None, None
    parts = [np.load(f, allow_pickle=True) for f in files.split("+")]
    for k, g in enumerate(parts):
        t = np.asarray(g["map_t"], float)
        keep = np.ones(t.size, bool) if k == len(parts) - 1 else t < float(parts[k + 1]["map_t"][0]) - 1e-9
        z, rho = np.asarray(g["z"]), np.asarray(g["rho"])
        R_OUT = float(g["R_domain"]) if "R_domain" in g else None      # the outer sphere (files since 2026-12-26)
        for j in np.where(keep)[0]:
            T.append(t[j])
            V.append(np.asarray(g["map_" + qty][j], float))
            C.append(np.asarray(g["map_centres"][j], float))
            RM.append(float(g["r_min"]))
    return np.array(T), V, C, RM, z, rho


R_OUT = None
runs = [(s.split("=", 1)[0], load(s.split("=", 1)[1])) for s in specs]
if times is None:
    common = [t for t in runs[0][1][0] if all(np.any(np.isclose(r[1][0], t)) for r in runs)]
    times = [common[j] for j in np.unique(np.round(np.linspace(0, len(common) - 1, min(n_t, len(common)))).astype(int))]
lg = lambda v: np.log10(np.maximum(np.abs(v), 1e-14))
pick = [[int(np.argmin(np.abs(r[1][0] - t))) for t in times] for r in runs]
vals = [[lg(r[1][1][j]) for j in row] for r, row in zip(runs, pick)]   # map_spec is stored as |S - 1|
allv = np.concatenate([v[np.isfinite(v)].ravel() for row in vals for v in row])
vmin, vmax = np.percentile(allv, 1), np.percentile(allv, 99.5)
fig, ax = plt.subplots(len(runs), len(times), figsize=(3.3 * len(times) + 1.2, 3.5 * len(runs) + 0.5), squeeze=False,
                       constrained_layout=True)
for n, ((lab, (T, V, C, RM, z, rho)), row, vrow) in enumerate(zip(runs, pick, vals)):
    zm = zmax or float(np.abs(z).max())
    for c, (j, v) in enumerate(zip(row, vrow)):
        a = ax[n, c]
        x = np.concatenate([-rho[::-1], rho])
        pm = a.pcolormesh(x, z, np.concatenate([v[:, ::-1], v], axis=1), cmap="magma", shading="nearest", vmin=vmin, vmax=vmax)
        for cen in C[j]:
            a.plot(0.0, cen[2], "w.", ms=3)
            a.add_patch(plt.Circle((0.0, cen[2]), RM[j], fill=False, color="w", lw=0.7))
        if R_OUT is not None and R_OUT <= zm * 1.01:               # the outer sphere: the end of the integration region
            a.add_patch(plt.Circle((0.0, 0.0), R_OUT, fill=False, color="k", lw=0.8))
        a.set_aspect("equal")
        a.set_xlim(-zm, zm)
        a.set_ylim(-zm, zm)
        a.set_title(f"t = {T[j]:g}", fontsize=10)
        a.set_xlabel("x")
        a.set_ylabel("\n".join(textwrap.wrap(lab, 42)) + "\nz" if c == 0 else "z", fontsize=9)
    print(f"{lab}: times {[float(T[j]) for j in row]}")
fig.colorbar(pm, ax=ax, shrink=0.8, pad=0.01, label=NAME + " of the network's solution")
fig.savefig(out, dpi=120)
print("wrote", out)

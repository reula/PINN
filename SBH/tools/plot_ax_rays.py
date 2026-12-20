"""z-t and rho-t diagrams of Psi_4, the Hamiltonian constraint and the curvature scalars (2026-12-20, the user:
"give plots on z,t for psi4 and H, and also for the geometrical quantities").

    python tools/plot_ax_rays.py OUT.png "LABEL=RUN/geom_psi4.npz[+STAGE/geom_psi4.npz]" [--tmark T ...]

Needs `sing_ax.py --eval_geom ...` (with or without --psi4_only) after 2026-12-20: the rays ray_axis (161 points on
the axis |z| <= --ray_z), ray_eq and ray_psi4 (200 points on the equator rho <= --ray_r) at every time.
Row 1: on the axis (z, t) log10 Kretschmann and log10 |H| (H = R + K^2 - K_ij K^ij, the Hamiltonian constraint),
on the equator (rho, t) log10 |speciality index - 1| (on the axis the Weyl tensor is of type D by symmetry). Row 2, the equator (rho, t): rho Re Psi_4, rho d/dt Re Psi_4 (the static tidal part
removed: what moves), log10 |H|. Dashed white lines: light rays rho = t - t0 from the origin at the --tmark times
(default: the first and the last time). "+STAGE": the single hole after the switch replaces the two-hole run from
its first time on (horizontal line). At a window seam (two rows at the same t) the later window is kept.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

args, tmarks, specs = sys.argv[2:], [], []
out = sys.argv[1]
i = 0
while i < len(args):
    if args[i] == "--tmark":
        tmarks.append(float(args[i + 1]))
        i += 2
    else:
        specs.append(args[i])
        i += 1


def load(files):
    parts, tsw = [], None
    for k, f in enumerate(files.split("+")):
        z = np.load(f)
        d = {"t": np.asarray(z["t"], float), "ax": np.asarray(z["ray_axis"]), "eq": np.asarray(z["ray_eq"]),
             "p4": np.asarray(z["ray_psi4"]).real}
        parts.append(d)
        Z, R = np.asarray(z["ray_z"]), np.asarray(z["ray_r"])
    if len(parts) == 2:                                    # the stage replaces the parent from its first time on
        tsw = parts[1]["t"][0]
        keep = parts[0]["t"] < tsw - 1e-9
        parts = [{k: v[keep] for k, v in parts[0].items()}, parts[1]]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t = d["t"]
    last = np.r_[np.diff(t) > 1e-9, True]                   # at a seam keep the later window's row
    d = {k: v[last] for k, v in d.items()}
    return d, Z, R, tsw


fig, ax = plt.subplots(2 * len(specs), 3, figsize=(17, 9.5 * len(specs)), squeeze=False)
for n, spec in enumerate(specs):
    lab, files = spec.split("=", 1)
    d, Z, R, tsw = load(files)
    t = d["t"]
    lg = lambda v: np.log10(np.maximum(np.abs(v), 1e-14))
    p4 = R[None] * d["p4"]
    dp4 = np.gradient(p4, t, axis=0)
    panels = [(0, 0, Z, lg(d["ax"][..., 0]), "viridis", "log10 Kretschmann on the axis", "z", None),
              (0, 1, Z, lg(d["ax"][..., 2]), "magma", "log10 |H| (Hamiltonian constraint) on the axis", "z", (-7, -1)),
              (0, 2, R, lg(d["eq"][..., 1]), "magma", "log10 |speciality index - 1| on the equator", "rho", (-6, 0.5)),
              (1, 0, R, p4, "RdBu_r", "rho Re Psi_4 on the equator", "rho", "sym"),
              (1, 1, R, dp4, "RdBu_r", "rho d/dt Re Psi_4 on the equator (what moves)", "rho", "sym"),
              (1, 2, R, lg(d["eq"][..., 2]), "magma", "log10 |H| on the equator", "rho", (-7, -1))]
    for r_, c_, X, V, cm, ti, xl, lim in panels:
        a = ax[2 * n + r_, c_]
        V = np.where(np.isfinite(V), V, np.nan)
        if lim == "sym":
            m = np.nanpercentile(np.abs(V[:, X > 2.0]), 99)
            kw = dict(vmin=-m, vmax=m)
        elif lim is None:
            kw = dict(vmin=np.nanpercentile(V, 2), vmax=np.nanpercentile(V, 99.5))
        else:
            kw = dict(vmin=lim[0], vmax=lim[1])
        pm = a.pcolormesh(X, t, V, cmap=cm, shading="nearest", **kw)
        fig.colorbar(pm, ax=a, pad=0.01)
        for t0 in (tmarks or [t[0], t[-1]]):
            for sgn in ((1,) if xl == "rho" else (1, -1)):
                a.plot(sgn * (t - t0)[t >= t0], t[t >= t0], "w--", lw=0.8)
        if tsw is not None:
            a.axhline(tsw, color="w", lw=1.0)
        a.set_xlim(X.min(), X.max())
        a.set_ylim(t[0], t[-1])
        a.set_xlabel(xl)
        a.set_ylabel("t")
        a.set_title(f"{lab}: {ti}", fontsize=9.5)
    print(f"{lab}: t = {t[0]:g} .. {t[-1]:g}, {t.size} times" + (f", single hole from t = {tsw:g}" if tsw else ""))
fig.tight_layout()
fig.savefig(out, dpi=115)
print("wrote", out)

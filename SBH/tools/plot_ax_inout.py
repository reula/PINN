"""Outgoing against ingoing radiation on the equator, rho - t diagrams (2026-12-26; the user: "I see things like
bounces which shouldn't be there yet").

    python tools/plot_ax_inout.py OUT.png "LABEL=RUN/geom.npz" [--tmark T ...] [--rout 20]

Needs `sing_ax.py --eval_geom ...` (with or without --psi4_only) after 2026-12-26: ray_psi4 and ray_psi0 on the
equator rho <= --ray_r at every time. Psi_4 is the OUTGOING radiation (falls like 1/rho), Psi_0 the INGOING one (for
a purely outgoing wave it falls like 1/rho^5): a reflection at the outer sphere, or anything else that travels
inward, shows as a band of rho Psi_0 along an ingoing ray. Three panels of the network's solution:
rho Re Psi_4, rho Re Psi_0 (its own colour scale), log10 |Psi_0 / Psi_4|.
Guides: white dashed, the outgoing rays rho = t - T from the origin at the --tmark times (default: the first time);
black dashed, the same rays after a reflection at the outer sphere rho = --rout (rho = 2 rout - (t - T)). The rays
are coordinate lines of unit speed: a guide for the eye, exact only far from the hole.
"""
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out, specs, tmarks, rout = args[0], [], [], 20.0
i = 1
while i < len(args):
    if args[i] == "--tmark":
        tmarks.append(float(args[i + 1]))
        i += 2
    elif args[i] == "--rout":
        rout = float(args[i + 1])
        i += 2
    else:
        specs.append(args[i])
        i += 1
fig, ax = plt.subplots(len(specs), 3, figsize=(17, 5.6 * len(specs)), squeeze=False)
for n, spec in enumerate(specs):
    lab, f = spec.split("=", 1)
    z = np.load(f)
    t, R = np.asarray(z["t"], float), np.asarray(z["ray_r"])
    last = np.r_[np.diff(t) > 1e-9, True]                   # at a seam keep the later window's row
    t, p4, p0 = t[last], np.asarray(z["ray_psi4"]).real[last], np.asarray(z["ray_psi0"]).real[last]
    far = R > 2.0
    panels = [(R[None] * p4, "RdBu_r", "rho Re Psi_4 (outgoing)", None),
              (R[None] * p0, "RdBu_r", "rho Re Psi_0 (ingoing)", None),
              (np.log10(np.maximum(np.abs(p0), 1e-16) / np.maximum(np.abs(p4), 1e-16)), "magma", "log10 |Psi_0 / Psi_4|", (-4, 1))]
    for c, (V, cm, ti, lim) in enumerate(panels):
        a = ax[n, c]
        if lim is None:
            m = np.nanpercentile(np.abs(V[:, far]), 99)
            lim = (-m, m)
        pm = a.pcolormesh(R, t, V, cmap=cm, shading="nearest", vmin=lim[0], vmax=lim[1])
        fig.colorbar(pm, ax=a, pad=0.01)
        for t0 in (tmarks or [t[0]]):
            s = t >= t0
            a.plot((t - t0)[s], t[s], "w--", lw=0.9)
            a.plot(2 * rout - (t - t0)[s], t[s], "k--", lw=0.9)
        a.set_xlim(R.min(), R.max())
        a.set_ylim(t[0], t[-1])
        a.set_xlabel("rho (equator)")
        a.set_ylabel("t")
        a.set_title("\n".join(textwrap.wrap((f"{lab}: " if c == 0 else "") + ti + " of the network's solution", 62)), fontsize=10)
    for rr in (5.0, 10.0, 15.0, 19.0):
        j = int(np.argmin(np.abs(R - rr)))
        print(f"{lab}: rho = {R[j]:5.2f}: max |rho Psi_4| = {np.abs(R[j] * p4[:, j]).max():.2e}, max |rho Psi_0| = "
              f"{np.abs(R[j] * p0[:, j]).max():.2e} (at t = {t[np.argmax(np.abs(p0[:, j]))]:g})")
fig.tight_layout()
fig.savefig(out, dpi=115)
print("wrote", out)

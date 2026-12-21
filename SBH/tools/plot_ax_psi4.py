"""Psi_4 modes from `sing_ax.py --eval_geom ... [--psi4_only]` (2026-12-18).

    python tools/plot_ax_psi4.py OUT.png "LABEL=RUN/geom_psi4.npz[+STAGE/geom_psi4.npz]" [...] [--mass M]

Rows: r Re Psi_4^{l=2} against t at every extraction radius (left) and against the retarded time
u = t - r_* (r_* = r + 2M ln(r/2M - 1), M = --mass, default 1.02) (middle), and r Re Psi_4^{l=4} against u (right).
Window seams (a change of window at the same t) show as short jumps. "+STAGE" appends a single-hole stage that
continues the two-hole run (both on the same axes, the stage dashed; the legend names the two line styles).
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out, specs, M = args[0], [], 1.02
i = 1
while i < len(args):
    if args[i] == "--mass":
        M = float(args[i + 1])
        i += 2
        continue
    specs.append(args[i])
    i += 1

fig, ax = plt.subplots(len(specs), 3, figsize=(17, 4.2 * len(specs)), squeeze=False)
for row, spec in enumerate(specs):
    lab, files = spec.split("=", 1)
    for k, f in enumerate(files.split("+")):
        z = np.load(f)
        t, R, md = np.asarray(z["t"]), np.asarray(z["psi4_r"]), np.asarray(z["psi4_modes"])
        cols = plt.cm.viridis(np.linspace(0, 0.9, R.size))
        for j, r in enumerate(R):
            rs = r + 2 * M * np.log(max(r / (2 * M) - 1.0, 1e-12))
            kw = dict(color=cols[j], lw=1.2, ls="-" if k == 0 else "--", label=f"r = {r:g}" if k == 0 else None)
            ax[row, 0].plot(t, r * md[:, j, 0].real, **kw)
            ax[row, 1].plot(t - rs, r * md[:, j, 0].real, **kw)
            ax[row, 2].plot(t - rs, r * md[:, j, 2].real, **kw)
        print(f"{lab} [{f}]: t = {t[0]:g} .. {t[-1]:g}; max |Im| / max |Re| of the l = 2 mode: "
              f"{np.abs(md[..., 0].imag).max() / max(np.abs(md[..., 0].real).max(), 1e-300):.1e}; l = 3 (odd, 0 for equal "
              f"masses) max {np.abs(md[..., 1]).max():.1e}")
    for c, (xl, yl) in enumerate((("t", "r Re Psi_4 (l = 2)"), ("retarded time u = t - r_*", "r Re Psi_4 (l = 2)"),
                                  ("retarded time u = t - r_*", "r Re Psi_4 (l = 4)"))):
        ax[row, c].set_xlabel(xl)
        ax[row, c].set_ylabel(yl)
        ax[row, c].grid(alpha=0.25)
        ax[row, c].axhline(0, color="k", lw=0.5)
        ax[row, c].set_title(f"{lab}: {yl}" + (" against t" if c == 0 else " against u"), fontsize=10)
    if "+" in files:                                       # which run drew which part (the user, 2026-12-21)
        for sty, name in (("-", "two holes"), ("--", "single hole (after the switch)")):
            ax[row, 0].plot([], [], color="k", lw=1.2, ls=sty, label=name)
    ax[row, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=120)
print("wrote", out)

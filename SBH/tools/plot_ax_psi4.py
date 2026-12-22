"""Psi_4 modes from `sing_ax.py --eval_geom ... [--psi4_only]` (2026-12-18).

    python tools/plot_ax_psi4.py OUT.png "LABEL=RUN/geom_psi4.npz[+STAGE/geom_psi4.npz]" [...] [--mass M]

Rows: r Re Psi_4^{l=2} against t at every extraction radius (left) and against the retarded time
u = t - r_* (r_* = r + 2M ln(r/2M - 1), M = --mass, default 1.02) (middle), and r Re Psi_4^{l=4} against u (right).
Window seams (a change of window at the same t) show as short jumps. "+STAGE" appends a single-hole stage that
continues the two-hole run (both on the same axes, the stage dashed; the legend names the two line styles).

--qnm (2026-12-22; the user: "plot the theoretical quasinormal mode of the resulting single black hole"): on the l = 2
panels, dotted in each radius's colour, the fundamental l = 2 quasinormal mode of a Schwarzschild hole of mass M
(--mass), omega M = 0.37367 - 0.08896 i (period 16.8 M, damping time 11.2 M):
    r Psi_4 = exp(-0.08896 (t - t0) / M) [a cos(0.37367 (t - t0) / M) + b sin(0.37367 (t - t0) / M)],
frequency and damping FIXED at the theory's, only a and b fitted (least squares) at every radius, on the times from the
pulse's extremum t0 at that radius (the largest |r Psi_4|) to the end of the data; drawn from t0 to half a period
beyond the data (what the mode predicts next). A radius is left out while it has less than --qnm_min (default 1.5) of
time after its extremum, or while that extremum is below 3 times the initial (static, tidal) value there: the pulse
has not arrived. Prints, per radius, t0, the amplitude sqrt(a^2 + b^2) and the rms misfit over that amplitude.
With less than half a period of data two free numbers fit almost anything: the test is the continuation.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out, specs, M, QNM, QNM_MIN = args[0], [], 1.02, False, 1.5
W_R, W_I = 0.37367, 0.08896                                # l = 2, n = 0 Schwarzschild quasinormal mode, omega M
i = 1
while i < len(args):
    if args[i] == "--mass":
        M = float(args[i + 1])
        i += 2
        continue
    if args[i] == "--qnm_min":
        QNM_MIN = float(args[i + 1])
        i += 2
        continue
    if args[i] == "--qnm":
        QNM = True
        i += 1
        continue
    specs.append(args[i])
    i += 1

fig, ax = plt.subplots(len(specs), 3, figsize=(17, 4.2 * len(specs)), squeeze=False)
for row, spec in enumerate(specs):
    lab, files = spec.split("=", 1)
    joined = None                                          # (t, r Re Psi_4 (l = 2) per radius), a stage replacing its parent
    for k, f in enumerate(files.split("+")):
        z = np.load(f)
        t, R, md = np.asarray(z["t"]), np.asarray(z["psi4_r"]), np.asarray(z["psi4_modes"])
        y2 = R[None, :] * md[:, :, 0].real
        if joined is None:
            joined = (t, y2)
        else:
            keep = joined[0] < t[0] - 1e-9
            joined = (np.concatenate([joined[0][keep], t]), np.concatenate([joined[1][keep], y2]))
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
    if QNM:
        tj, yj = joined
        for j, r in enumerate(R):
            rs = r + 2 * M * np.log(max(r / (2 * M) - 1.0, 1e-12))
            i0 = int(np.argmax(np.abs(yj[:, j])))
            t0 = tj[i0]
            if tj[-1] - t0 < QNM_MIN or abs(yj[i0, j]) < 3.0 * abs(yj[0, j]):   # too little after it / no pulse yet
                continue
            x = (tj[i0:] - t0) / M
            B = np.exp(-W_I * x)[:, None] * np.stack([np.cos(W_R * x), np.sin(W_R * x)], axis=1)
            ab = np.linalg.lstsq(B, yj[i0:, j], rcond=None)[0]
            amp = float(np.hypot(*ab))
            mis = float(np.sqrt(np.mean((B @ ab - yj[i0:, j]) ** 2))) / amp
            tt = np.linspace(t0, tj[-1] + np.pi * M / W_R, 300)
            xx = (tt - t0) / M
            q = np.exp(-W_I * xx) * (ab[0] * np.cos(W_R * xx) + ab[1] * np.sin(W_R * xx))
            ax[row, 0].plot(tt, q, ":", color=cols[j], lw=1.6)
            ax[row, 1].plot(tt - rs, q, ":", color=cols[j], lw=1.6)
            print(f"{lab}: quasinormal mode at r = {r:g}: fitted on t = {t0:g} .. {tj[-1]:g} ({(tj[-1] - t0) * W_R / (2 * np.pi * M):.2f} "
                  f"periods), amplitude {amp:.3e}, rms misfit / amplitude {mis:.1e}")
        ax[row, 0].plot([], [], ":", color="k", lw=1.6, label=f"l = 2 quasinormal mode of M = {M:g} (a, b fitted)")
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
    ax[row, 0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(out, dpi=120)
print("wrote", out)

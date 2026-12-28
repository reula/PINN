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
beyond the data (what the mode predicts next). A radius is left out while it has less than --qnm_min of time after
its extremum (default since 2026-12-25: HALF A PERIOD of the mode, pi M / 0.37367 = 8.6 for M = 1.02; it was 1.5, and
with less than half a period two free numbers fit almost anything - the user, 25 Dec: "The fits don't look right"),
or while that extremum is below 3 times the initial (static, tidal) value there: the pulse has not arrived. The legend
gives the rms misfit over the amplitude. Printed for every radius with 4 or more of time after its extremum: the time
from the extremum to the next zero and to the next extremum (the mode: a quarter and half a period). (A fit with free
frequency and damping was tried and is not printed: on less than a period it has several answers.)
"""
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out, specs, M, QNM, QNM_MIN = args[0], [], 1.02, False, None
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
        qmin = QNM_MIN if QNM_MIN is not None else np.pi * M / W_R
        mis_txt = []
        for j, r in enumerate(R):
            rs = r + 2 * M * np.log(max(r / (2 * M) - 1.0, 1e-12))
            i0 = int(np.argmax(np.abs(yj[:, j])))
            t0 = tj[i0]
            if abs(yj[i0, j]) < 3.0 * abs(yj[0, j]):                          # no pulse yet
                continue
            x = (tj[i0:] - t0) / M
            if tj[-1] - t0 >= 4.0:                         # the pulse's own times and a free fit, printed
                ys_ = yj[i0:, j] * np.sign(yj[i0, j])      # the extremum as a maximum
                zc = np.where(ys_[1:] <= 0)[0]
                t_zero = float(tj[i0 + 1 + zc[0]] - t0) if zc.size else np.nan
                i1 = int(np.argmin(ys_))
                t_ext = float(tj[i0 + i1] - t0) if 0 < i1 < ys_.size - 1 else np.nan
                print(f"{lab}: pulse at r = {r:g}: extremum at t = {t0:g}, {tj[-1] - t0:.2f} of data after it; to the next "
                      f"zero {t_zero:.2f} (mode {0.5 * np.pi * M / W_R:.2f}), to the next extremum {t_ext:.2f} (mode "
                      f"{np.pi * M / W_R:.2f})")
            if tj[-1] - t0 < qmin:                         # too little after the extremum for the fixed mode to mean anything
                continue
            B = np.exp(-W_I * x)[:, None] * np.stack([np.cos(W_R * x), np.sin(W_R * x)], axis=1)
            ab = np.linalg.lstsq(B, yj[i0:, j], rcond=None)[0]
            amp = float(np.hypot(*ab))
            mis = float(np.sqrt(np.mean((B @ ab - yj[i0:, j]) ** 2))) / amp
            tt = np.linspace(t0, tj[-1] + np.pi * M / W_R, 300)
            xx = (tt - t0) / M
            q = np.exp(-W_I * xx) * (ab[0] * np.cos(W_R * xx) + ab[1] * np.sin(W_R * xx))
            ax[row, 0].plot(tt, q, ":", color=cols[j], lw=1.6)
            ax[row, 1].plot(tt - rs, q, ":", color=cols[j], lw=1.6)
            mis_txt.append(f"r = {r:g}: {mis:.2f}")
            print(f"{lab}: quasinormal mode at r = {r:g}: fitted on t = {t0:g} .. {tj[-1]:g} ({(tj[-1] - t0) * W_R / (2 * np.pi * M):.2f} "
                  f"periods), amplitude {amp:.3e}, rms misfit / amplitude {mis:.1e}")
        if mis_txt:
            ax[row, 0].plot([], [], ":", color="k", lw=1.6, label=f"l = 2 quasinormal mode of M = {M:g} (a, b fitted); "
                            "misfit / amplitude: " + ", ".join(mis_txt))
        else:
            ax[row, 0].plot([], [], " ", label=f"no radius has {qmin:.1f} (half a period of the mode) after its pulse yet")
    for c, (xl, yl) in enumerate((("t", "r Re Psi_4 (l = 2)"), ("retarded time u = t - r_*", "r Re Psi_4 (l = 2)"),
                                  ("retarded time u = t - r_*", "r Re Psi_4 (l = 4)"))):
        ax[row, c].set_xlabel(xl)
        ax[row, c].set_ylabel(yl)
        ax[row, c].grid(alpha=0.25)
        ax[row, c].axhline(0, color="k", lw=0.5)
        ax[row, c].set_title("\n".join(textwrap.wrap(f"{lab}: {yl}" + (" against t" if c == 0 else " against u"), 70)), fontsize=10)
    if "+" in files:                                       # which run drew which part (the user, 2026-12-21)
        for sty, name in (("-", "two holes"), ("--", "single hole (after the switch)")):
            ax[row, 0].plot([], [], color="k", lw=1.2, ls=sty, label=name)
    ax[row, 0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=3).set_in_layout(False)  # below the panel: it hid the curves
fig.tight_layout(rect=(0, 0.17 / len(specs), 1, 1), h_pad=7.0)
fig.savefig(out, dpi=120)
print("wrote", out)

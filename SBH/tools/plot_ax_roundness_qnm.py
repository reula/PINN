"""The roundness of the network's horizon against the quasinormal mode of the final hole (2026-12-28; the user:
"Have you fitted the roundness with BH perturbations?").

    python tools/plot_ax_roundness_qnm.py OUT.png "LABEL=RUN/geom.npz" --mass M [--t0 16] [--scan 10,12,14,16,20]

geom.npz of `sing_ax.py --eval_geom` (t, c_polar, c_equator of the single hole's horizon). y(t) = C_polar /
C_equator - 1, fitted on t >= t0 in two ways:
  fixed: the l = 2 fundamental mode of a Schwarzschild hole of mass M (M omega = 0.37367 - 0.08896 i), only the
         amplitude and the phase free (two numbers);
  free:  one damped sinusoid with the frequency and the decay free as well (four numbers) - what the network's
         horizon itself rings at, to be read against the mode.
Panels: (1) y(t) of the network (solid) with the two fits drawn ONLY over the fitted times; (2) |y| on a
logarithmic axis with the fits' envelopes; (3) network minus fit. Printed: for every start time of --scan the
fixed fit's misfit and the free fit's M omega (the label must not contain "=").
"""
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

args = sys.argv[1:]
out, spec = args[0], args[1]
M = float(args[args.index("--mass") + 1])
t0 = float(args[args.index("--t0") + 1]) if "--t0" in args else 16.0
scan = [float(v) for v in args[args.index("--scan") + 1].split(",")] if "--scan" in args else [10, 12, 14, 16, 20]
lab, f = spec.split("=", 1)
WR, WI = 0.37367 / M, 0.08896 / M                          # l = 2, n = 0 of Schwarzschild

g = np.load(f)
k = np.r_[np.abs(np.diff(g["t"])) > 1e-9, True]          # the seams are stored twice
t, y = g["t"][k], g["c_polar"][k, 0] / g["c_equator"][k, 0] - 1


def basis(tt, ts, wr, wi):
    e = np.exp(-wi * (tt - ts))
    return np.array([e * np.cos(wr * (tt - ts)), e * np.sin(wr * (tt - ts))]).T


def fit(ts):
    """-> (fixed: coefficients, rms), (free: wr, wi, coefficients, rms), largest |y| on t >= ts"""
    s = t >= ts
    c, *_ = np.linalg.lstsq(basis(t[s], ts, WR, WI), y[s], rcond=None)
    r_fix = np.sqrt(np.mean((y[s] - basis(t[s], ts, WR, WI) @ c) ** 2))

    def res(p):
        A = basis(t[s], ts, p[0], p[1])
        return y[s] - A @ np.linalg.lstsq(A, y[s], rcond=None)[0]

    best = min((least_squares(res, [w, d]) for w in (0.8 * WR, WR, 1.2 * WR) for d in (0.5 * WI, WI, 1.5 * WI)),
               key=lambda o: o.cost)
    A = basis(t[s], ts, *best.x)
    cf = np.linalg.lstsq(A, y[s], rcond=None)[0]
    return (c, r_fix), (best.x[0], best.x[1], cf, np.sqrt(np.mean(best.fun ** 2))), np.abs(y[s]).max()


print(f"{lab}: C_polar / C_equator - 1 on t = {t[0]:g} .. {t[-1]:g}; mode of M = {M:g}: M omega = 0.37367 - 0.08896 i, "
      f"period {2 * np.pi / WR:.2f}")
for ts in scan:
    (c, rf), (wr, wi, cf, rr), amax = fit(ts)
    print(f"  fit from t = {ts:g} ({(t[-1] - ts) * WR / (2 * np.pi):.2f} periods): mode fixed: amplitude at the start "
          f"{np.hypot(*c):.3e}, rms misfit {rf:.2e} = {rf / amax:.3f} of the largest |y|; free: M omega = {wr * M:.4f} - "
          f"{wi * M:.4f} i (real part {100 * (wr / WR - 1):+.1f} %, decay {100 * (wi / WI - 1):+.1f} %), rms misfit "
          f"{rr:.2e} = {rr / amax:.3f}")

(c, rf), (wr, wi, cf, rr), amax = fit(t0)
s = t >= t0
y_fix, y_free = basis(t[s], t0, WR, WI) @ c, basis(t[s], t0, wr, wi) @ cf
fig, ax = plt.subplots(1, 3, figsize=(19, 5.4))
l_fix = f"l = 2 mode of M = {M:g}, amplitude and phase fitted on t >= {t0:g}"
l_free = f"damped sinusoid, all free: M omega = {wr * M:.3f} - {wi * M:.3f} i (mode 0.374 - 0.089 i)"
ax[0].plot(t, y, "k", lw=1.6, label="network's horizon")
ax[0].plot(t[s], y_fix, ":", color="C3", lw=2.0, label=l_fix)
ax[0].plot(t[s], y_free, "--", color="C0", lw=1.3, label=l_free)
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set(xlabel="t", ylabel="C_polar / C_equator - 1", xlim=(max(t[0], 6), t[-1]),
          ylim=(-1.3 * np.abs(y[t >= 9]).max(), 2.2 * np.abs(y[t >= 9]).max()))
ax[0].legend(fontsize=8, loc="upper right")
ax[0].set_title("\n".join(textwrap.wrap(f"{lab}: roundness of the network's horizon", 75)), fontsize=10)
ax[1].semilogy(t, np.abs(y), "k", lw=1.4, label="network's horizon, |C_polar / C_equator - 1|")
ax[1].semilogy(t[s], np.hypot(*c) * np.exp(-WI * (t[s] - t0)), ":", color="C3", lw=2.0, label="envelope of the mode")
ax[1].semilogy(t[s], np.hypot(*cf) * np.exp(-wi * (t[s] - t0)), "--", color="C0", lw=1.3, label="envelope of the free fit")
ax[1].set(xlabel="t", xlim=(max(t[0], 6), t[-1]), ylim=(1e-5, 2e-2), title="the same, absolute value")
ax[1].legend(fontsize=8, loc="upper right")
ax[2].plot(t[s], y[s] - y_fix, color="C3", label=f"network - mode: rms {rf:.1e} = {rf / amax:.3f} of the largest value")
ax[2].plot(t[s], y[s] - y_free, color="C0", label=f"network - free fit: rms {rr:.1e} = {rr / amax:.3f}")
ax[2].axhline(0, color="k", lw=0.5)
ax[2].set(xlabel="t", title="network minus fit")
ax[2].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out, dpi=115)
print("wrote", out)

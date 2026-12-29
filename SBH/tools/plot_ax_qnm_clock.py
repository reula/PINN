"""The ring-down of the network's horizon and of its outgoing wave fitted in KILLING time instead of the network's
coordinate time (2026-12-29; the user: "On the quasinormal mode fit have you used the same time for both? Different
gauges use different times." - "add the clocks or use proper time along horizon and outer surface. Then redo the fit.").

    python tools/plot_ax_qnm_clock.py OUT.png "LABEL=RUN/geom.npz" --clocks RUN/clocks.npz --mass M
           [--t0 16,20] [--plot_t0 20] [--plot_r 5] [--waves OUT2.png [--waves_delay D]]
           [--two_modes OUT3.png [--hor_t0 12.83,16,20] [--overtones 2]]

geom.npz: the full evaluation of `sing_ax.py --eval_geom` (t, c_polar, c_equator, psi4_modes, psi4_r); clocks.npz:
the same run and times with `--clock_only` (m_irr, hor_kappa, hor_w, sph_gtt, sph_area); a full evaluation made
after 29 Dec 2026 holds both and --clocks may be left out. M: the final hole's mass (the mode is M omega =
0.37367 - 0.08896 i, defined in the Killing time that is proper time far away). The label must not contain "=".

The two clocks, d(Killing time)/dt, neither assumes that the network's gauge is stationary:
  horizon: the horizon is null, it has no proper time. Its generator with l^t = 1 has the non-affinity kappa(t)
           (hor_kappa, averaged over the horizon with the area); the Killing generator d/dv has 1 / (4 M_irr). With
           l = f d/dv:  kappa = f / (4 M_irr) + d ln f / dt,  i.e.  df/dt = f (kappa - f / 4 M_irr), integrated
           forward from f = 4 M_irr kappa at the first time. Every solution tends to the same one like
           exp(-kappa t) (kappa about 1/4): the rate is also integrated from half and from twice that start value
           (the grey band, printed in braces), and where the band is thin the start value does not matter; where
           kappa is slow, f = 4 M_irr (kappa - d ln kappa / dt) (printed in brackets as a check).
  spheres: the observer at rest in the coordinates on the sphere of coordinate radius r has proper time
           sqrt(-g_tt) dt (sph_gtt, averaged over the sphere) and sits at the areal radius R(t) (sph_area). In
           Schwarzschild  -g_tt = F (dT/dt)^2 - (dR/dt)^2 / F,  F = 1 - 2 M / R,  which gives dT/dt; the wave's phase
           is in u = T - r_*(R), r_* = R + 2 M ln(R / 2M - 1), so that the sphere's drift in R is taken out too.
Each quantity (the horizon's C_polar / C_equator - 1; r Psi_4 (l = 2) on each sphere) is fitted over the SAME samples
(t >= t0 at the horizon, t >= t0 + r on a sphere, only where at least 0.75 of a period is left) twice: against t and
against its clock. Fixed: the mode with amplitude and phase free; free: frequency and decay free as well.
Panels: (1) the clocks' rates against t; (2) the horizon's roundness against its Killing time with the two fits from
--plot_t0; (3) r Psi_4 (l = 2) at --plot_r against its Killing retarded time, same; (4) the fitted M omega of every
quantity in the complex plane, in coordinate time (hollow) and in Killing time (filled), and the mode (star).
Printed: the clocks' rates and the table of all fits, with the one-sigma errors of the free fit (free_errors: the
least-squares covariance, widened by the residual's correlation length).
--waves OUT2.png [--waves_delay D]: a second figure, one panel per sphere: r Psi_4 (l = 2) in the sphere's Killing
retarded time, fitted from the trough that follows the main pulse (+ D) to the end, the mode with amplitude and
phase fitted and (where at least half a period is left) the free fit, and under each panel network minus fit as a
fraction of the largest value. Printed for every sphere: the misfits, the free fit's M omega with its error, and
the free fit with the start moved by -1 and by +1.
--two_modes OUT3.png [--hor_t0 12.83,16,20]: the fundamental mode PLUS ITS FIRST OVERTONE (M omega = 0.34671 -
0.27392 i), both frequencies fixed, four amplitudes fitted, in each quantity's Killing time: the horizon's
roundness from each time of --hor_t0, r Psi_4 (l = 2) on every sphere from its main pulse, from midway and from
the trough after it. Figure: the earliest start of each quantity - network, fundamental alone, the pair, the
overtone's part, residuals under each panel - and a last panel with the FUNDAMENTAL REFITTED (frequency and decay
free) beside the fixed overtone, with one-sigma error bars, against the mode. Printed: the table of all starts.
--overtones 2 (with --two_modes): the second overtone (M omega = 0.30105 - 0.47828 i) as well, six amplitudes; the
figure then draws the fits with 0, 1 and 2 overtones and both overtones' parts, the table gives the three misfits
and both amplitude ratios.
"""
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

args = sys.argv[1:]
out, spec = args[0], args[1]


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


M = float(opt("--mass", "nan"))
starts = [float(v) for v in opt("--t0", "16,20").split(",")]
pt0, pr = float(opt("--plot_t0", "20")), float(opt("--plot_r", "5"))
lab, f = spec.split("=", 1)
g = np.load(f)
c = np.load(opt("--clocks", f))
assert np.allclose(g["t"], c["t"]), "the two files are not at the same times"
WR, WI = 0.37367 / M, 0.08896 / M                          # l = 2, n = 0 of Schwarzschild
PERIOD = 2 * np.pi / WR
k = np.r_[np.abs(np.diff(g["t"])) > 1e-9, True]          # the seams are stored twice
t = g["t"][k]
dt = np.median(np.diff(t))
ddt = lambda y: savgol_filter(y, 13, 2, deriv=1, delta=dt)       # derivative over about one unit of time
cum = lambda y: np.r_[0.0, np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))]

# ---- the clocks ----
w = c["hor_w"][k, 0]
kap = (c["hor_kappa"][k, 0] * w).sum(1) / w.sum(1)
kap_rms = np.sqrt(((c["hor_kappa"][k, 0] - kap[:, None]) ** 2 * w).sum(1) / w.sum(1))
mi = c["m_irr"][k, 0]
def killing_rate(f0):
    """df/dt = f (kappa - f / 4 M_irr) from f0 at the first time, exact step by step for kappa constant in the step.
    The start value is forgotten like exp(-kappa t)."""
    fo = np.empty_like(kap)
    fo[0] = f0
    for i in range(len(t) - 1):
        ka, k0 = 0.5 * (kap[i] + kap[i + 1]), 0.25 / (0.5 * (mi[i] + mi[i + 1]))
        e = np.exp(ka * (t[i + 1] - t[i]))
        fo[i + 1] = ka * fo[i] * e / (ka + k0 * fo[i] * (e - 1))
    return fo


fh = killing_rate(4 * mi[0] * kap[0])
fh_lo, fh_hi = killing_rate(2 * mi[0] * kap[0]), killing_rate(8 * mi[0] * kap[0])     # start value halved, doubled
fh_slow = 4 * mi * (kap - ddt(np.log(4 * mi * kap)))       # the same to first order in the slowness of kappa (a check)
v = cum(fh)
xq, wq = np.polynomial.legendre.leggauss(c["sph_gtt"].shape[2])
G = (c["sph_gtt"][k] * wq).sum(2) / 2                      # -g_tt, the sphere's mean
Ra = np.sqrt(c["sph_area"][k] / (4 * np.pi))
F = 1 - 2 * M / Ra
dR = np.stack([ddt(Ra[:, j]) for j in range(Ra.shape[1])], axis=1)
fs = np.sqrt((G + dR ** 2 / F) / F)                        # dT/dt on each sphere
rstar = Ra + 2 * M * np.log(Ra / (2 * M) - 1)
u = np.stack([cum(fs[:, j]) for j in range(fs.shape[1])], axis=1) - (rstar - rstar[-1])
PR = g["psi4_r"]
print(f"{lab}\nclock rates d(Killing time)/dt; mode of M = {M:g}: period {PERIOD:.2f}")
print("     t   horizon {start value halved .. doubled} [slow-kappa formula] (spread of kappa over the horizon)   "
      + "   ".join(f"r = {r:g}" for r in PR))
for tt in (8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, t[-1]):
    i = np.argmin(np.abs(t - tt))
    print(f"  {t[i]:5.2f}   {fh[i]:.4f} {{{fh_lo[i]:.4f} .. {fh_hi[i]:.4f}}} [{fh_slow[i]:.4f}] ({kap_rms[i] / kap[i]:.0e})          " + "   ".join(f"{x:.4f}" for x in fs[i]))

# ---- the fits ----
def basis(x, wr, wi):
    e = np.exp(-wi * (x - x[0]))
    return np.array([e * np.cos(wr * (x - x[0])), e * np.sin(wr * (x - x[0]))]).T


def fit(x, y):
    """y(x) -> fixed mode: (coefficients, rms / max |y|); free: (wr, wi, coefficients, rms / max |y|)"""
    A = basis(x, WR, WI)
    cfix = np.linalg.lstsq(A, y, rcond=None)[0]
    res = lambda p: y - basis(x, *p) @ np.linalg.lstsq(basis(x, *p), y, rcond=None)[0]
    best = min((least_squares(res, [a, b]) for a in (0.8 * WR, WR, 1.2 * WR) for b in (0.5 * WI, WI, 1.5 * WI)),
               key=lambda o: o.cost)
    cfree = np.linalg.lstsq(basis(x, *best.x), y, rcond=None)[0]
    amax = np.abs(y).max()
    return (cfix, np.sqrt(np.mean((y - A @ cfix) ** 2)) / amax), (best.x[0], best.x[1], cfree, np.sqrt(np.mean(best.fun ** 2)) / amax)


def free_errors(x, y, wr, wi):
    """One-sigma errors of (wr, wi) of the free fit: the least-squares covariance sigma^2 (J^T J)^-1 of the four
    parameters, sigma^2 the residual's variance, multiplied by the residual's integrated correlation length in
    samples (the residual is a smooth curve, not noise: neighbouring samples are not independent)."""
    c = np.linalg.lstsq(basis(x, wr, wi), y, rcond=None)[0]
    p0 = np.array([wr, wi, c[0], c[1]])
    model = lambda p: basis(x, p[0], p[1]) @ p[2:]
    J = np.stack([(model(p0 + h) - model(p0 - h)) / (2 * np.linalg.norm(h))
                  for h in np.diag(1e-6 * np.maximum(np.abs(p0), 1e-6))], axis=1)
    r = y - model(p0)
    rho = np.array([np.sum(r[:-j] * r[j:]) for j in range(1, len(r) // 2)]) / np.sum(r * r)
    stop = np.argmax(rho <= 0) if np.any(rho <= 0) else len(rho)
    tau = 1 + 2 * np.sum(rho[:stop])
    cov = np.sum(r * r) / max(len(r) - 4, 1) * tau * np.linalg.inv(J.T @ J)
    return np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])


quant = [("horizon, C_polar / C_equator - 1", g["c_polar"][k, 0] / g["c_equator"][k, 0] - 1, v, 0.0)]
for j, r in enumerate(PR):
    quant.append((f"r Psi_4 (l = 2) at r = {r:g}", r * g["psi4_modes"][k, j, 0].real, u[:, j], float(r)))
rows = []                                                  # (quantity index, start, coordinate fit, Killing fit, sel)
print("fits over the same samples, against the coordinate time t and against the quantity's Killing time:")
print("  quantity, start in t (periods left) | fixed mode: misfit in t -> in Killing time | free M omega in t -> in Killing time")
for q, (name, y, clk, r) in enumerate(quant):
    for ts in starts:
        s = t >= ts + r
        if (t[-1] - ts - r) < 0.75 * PERIOD:
            continue
        a, b = fit(t[s], y[s]), fit(clk[s], y[s])
        rows.append((q, ts, a, b, s))
        print(f"  {name}, t >= {ts + r:g} ({(t[-1] - ts - r) / PERIOD:.2f}) | {a[0][1]:.3f} -> {b[0][1]:.3f} | "
              f"{a[1][0] * M:.4f} - {a[1][1] * M:.4f} i ({100 * (a[1][0] / WR - 1):+.1f} %, {100 * (a[1][1] / WI - 1):+.1f} %) -> "
              f"{b[1][0] * M:.4f} - {b[1][1] * M:.4f} i ({100 * (b[1][0] / WR - 1):+.1f} %, {100 * (b[1][1] / WI - 1):+.1f} %); "
              f"free fits' misfit {a[1][3]:.3f} -> {b[1][3]:.3f}; one sigma in Killing time: +- "
              + "{:.1f} %, +- {:.1f} %".format(*(100 * e / w0 for e, w0 in zip(free_errors(clk[s], y[s], b[1][0], b[1][1]), (WR, WI)))))

# ---- --waves: the outgoing wave on every sphere with its fits and their residuals ----
if "--waves" in args:
    wout, delay = opt("--waves", None), float(opt("--waves_delay", "0"))
    figw = plt.figure(figsize=(21, 12.5))
    gs = figw.add_gridspec(5, 3, height_ratios=[3, 1.2, 0.55, 3, 1.2], hspace=0.12, wspace=0.22)
    print(f"--waves: r Psi_4 (l = 2) on every sphere in its Killing retarded time, fitted from the trough that follows the "
          f"main pulse{f' + {delay:g}' if delay else ''}; errors: one sigma (correlated residual), and the change with the start moved by -1 / +1")
    for j, r in enumerate(PR):
        name, y, clk, _ = quant[j + 1]
        ip = np.argmax(np.where(t >= 6, y, -np.inf))                      # the main pulse
        itr = ip + np.argmin(y[ip:])                                       # the trough after it
        i0 = np.argmin(np.abs(t - t[itr] - delay))
        s = np.arange(len(t)) >= i0
        left = (clk[-1] - clk[i0]) / PERIOD
        (cfix, mfix), (wr, wi, cfree, mfree) = fit(clk[s], y[s])
        ewr, ewi = free_errors(clk[s], y[s], wr, wi)
        alt = [fit(clk[np.arange(len(t)) >= np.argmin(np.abs(t - t[i0] - d))], y[np.arange(len(t)) >= np.argmin(np.abs(t - t[i0] - d))])[1][:2]
               for d in (-1.0, 1.0)]
        print(f"  r = {r:g}: main pulse at t = {t[ip]:.2f}, trough at {t[itr]:.2f}, fit from t = {t[i0]:.2f}, {left:.2f} periods left | "
              f"fixed mode: misfit {mfix:.3f} of the largest value | free: M omega = {wr * M:.4f} +- {ewr * M:.4f} - ({wi * M:.4f} +- "
              f"{ewi * M:.4f}) i = ({100 * (wr / WR - 1):+.1f} +- {100 * ewr / WR:.1f} %, {100 * (wi / WI - 1):+.1f} +- {100 * ewi / WI:.1f} %), "
              f"misfit {mfree:.3f}; start -1 / +1: " + " / ".join(f"{a_ * M:.4f} - {b_ * M:.4f} i" for a_, b_ in alt))
        x = clk - clk[i0] + t[i0]
        a0 = figw.add_subplot(gs[3 * (j // 3), j % 3])
        a1 = figw.add_subplot(gs[3 * (j // 3) + 1, j % 3], sharex=a0)
        a0.tick_params(labelbottom=False)
        a0.plot(x, y, "k", lw=1.6, label="network")
        a0.plot(x[s], basis(clk[s], WR, WI) @ cfix, ":", color="C3", lw=2.0,
                label=f"l = 2 mode, amplitude and phase fitted: misfit {mfix:.3f}")
        if left >= 0.5:                                                    # a free fit only where the data constrain it
            a0.plot(x[s], basis(clk[s], wr, wi) @ cfree, "--", color="C0", lw=1.3,
                    label=f"all free: M omega = ({wr * M:.3f} +- {ewr * M:.3f}) - ({wi * M:.3f} +- {ewi * M:.3f}) i")
            a1.plot(x[s], (y[s] - basis(clk[s], wr, wi) @ cfree) / np.abs(y[s]).max(), color="C0", lw=1.2)
        a1.plot(x[s], (y[s] - basis(clk[s], WR, WI) @ cfix) / np.abs(y[s]).max(), color="C3", lw=1.2)
        a0.axhline(0, color="k", lw=0.5)
        a1.axhline(0, color="k", lw=0.5)
        a0.axvline(x[i0], color="gray", lw=0.8, ls="--")
        lim = np.abs(y[np.arange(len(t)) >= ip]).max()
        a0.set(xlim=(x[max(ip - 40, 0)], x[-1]), ylim=(-1.15 * lim, 1.9 * lim), ylabel=f"r Psi_4 (l = 2) at r = {r:g}",
               title=f"r = {r:g}: fitted from t = {t[i0]:.1f} (dashed line), {left:.2f} of a period"
                     + ("" if left >= 0.5 else ": no free fit"))
        a0.legend(fontsize=8, loc="upper right")
        a1.set(xlabel="Killing retarded time at the sphere (equal to t at the fit's start)", ylabel="(network - fit)\n/ largest value")
        a0.grid(alpha=0.3)
        a1.grid(alpha=0.3)
    figw.suptitle("\n".join(textwrap.wrap(lab + f" - outgoing wave against the l = 2 mode of M = {M:g} (M omega = 0.374 - 0.089 i)", 170)),
                  fontsize=11, y=0.925)
    figw.savefig(wout, dpi=105, bbox_inches="tight")
    print("wrote", wout)

# ---- --two_modes: the fundamental mode and its first overtone(s), all frequencies fixed ----
OVT = [(0.34671 / M, 0.27392 / M), (0.30105 / M, 0.47828 / M)]     # l = 2, n = 1 and n = 2 of Schwarzschild
NOV = int(opt("--overtones", "1"))                         # overtones in the fit of --two_modes: 1 or 2


def basisN(x, wr, wi, nov):
    """columns: the mode (wr, wi) and the first nov overtones, cosine and sine each, all from x[0]"""
    return np.concatenate([basis(x, wr, wi)] + [basis(x, *OVT[n_]) for n_ in range(nov)], axis=1)


def fit_modes(x, y, nov):
    """y(x) fitted from x[0] -> dict: m[k] = misfit of the fundamental + k overtones, all frequencies fixed (k = 0 ..
    nov), c[k] the coefficients, amp = the amplitudes of the nov + 1 modes at x[0] in the largest fit; and with the
    FUNDAMENTAL'S frequency and decay free beside the nov fixed overtones: wr, wi, their one-sigma errors, misfit m3."""
    amax = np.abs(y).max()
    rms = lambda v: np.sqrt(np.mean(v ** 2)) / amax
    c = [np.linalg.lstsq(basisN(x, WR, WI, k_), y, rcond=None)[0] for k_ in range(nov + 1)]
    m = [rms(y - basisN(x, WR, WI, k_) @ c[k_]) for k_ in range(nov + 1)]
    res = lambda p: y - basisN(x, p[0], p[1], nov) @ np.linalg.lstsq(basisN(x, p[0], p[1], nov), y, rcond=None)[0]
    best = min((least_squares(res, [a_, b_]) for a_ in (0.9 * WR, WR, 1.1 * WR) for b_ in (0.7 * WI, WI, 1.3 * WI)),
               key=lambda o: o.cost)
    c3 = np.linalg.lstsq(basisN(x, best.x[0], best.x[1], nov), y, rcond=None)[0]
    p0 = np.r_[best.x, c3]
    model = lambda p: basisN(x, p[0], p[1], nov) @ p[2:]
    J = np.stack([(model(p0 + h) - model(p0 - h)) / (2 * np.linalg.norm(h))
                  for h in np.diag(1e-6 * np.maximum(np.abs(p0), 1e-6))], axis=1)
    r = y - model(p0)
    rho = np.array([np.sum(r[:-j] * r[j:]) for j in range(1, len(r) // 2)]) / np.sum(r * r)
    tau = 1 + 2 * np.sum(rho[:np.argmax(rho <= 0) if np.any(rho <= 0) else len(rho)])
    cov = np.sum(r * r) / max(len(r) - len(p0), 1) * tau * np.linalg.pinv(J.T @ J)
    return dict(m=m, c=c, amp=np.hypot(c[nov][0::2], c[nov][1::2]), wr=best.x[0], wi=best.x[1],
                ewr=np.sqrt(cov[0, 0]), ewi=np.sqrt(cov[1, 1]), m3=rms(r))


if "--two_modes" in args:
    tout = opt("--two_modes", None)
    hstarts = [float(v_) for v_ in opt("--hor_t0", "12.83,16,20").split(",")]
    onames = ["first overtone (0.34671 - 0.27392 i)", "second overtone (0.30105 - 0.47828 i)"][:NOV]
    print(f"--two_modes: fundamental (M omega = 0.37367 - 0.08896 i) + " + " + ".join(onames) + ", all fixed, in each quantity's Killing time")
    print("  quantity | fit from t = (what) | periods | misfit: fundamental alone" + "".join(f" / + {k_} overtone{'s' if k_ > 1 else ''}" for k_ in range(1, NOV + 1))
          + " / one sinusoid all free | amplitudes at the start, overtones / fundamental | fundamental refitted beside the fixed "
          "overtone(s): M omega (one sigma), against the mode | its misfit")
    cases = []                                             # (quantity index, list of (what, i0))
    cases.append((0, [(f"t = {h:g}", int(np.argmin(np.abs(t - h)))) for h in hstarts]))
    for j, r in enumerate(PR):
        y = quant[j + 1][1]
        ip = int(np.argmax(np.where(t >= 6, y, -np.inf)))
        itr = ip + int(np.argmin(y[ip:]))
        cases.append((j + 1, [("main pulse", ip), ("midway", (ip + itr) // 2), ("trough", itr)]))
    figt = plt.figure(figsize=(25, 13))
    gs = figt.add_gridspec(5, 4, height_ratios=[3, 1.2, 0.55, 3, 1.2], hspace=0.12, wspace=0.24)
    summary = []
    fc = ["C3", "C0", "C1"]                                # colours of the fits with 0, 1, 2 overtones
    fl = ["fundamental alone", "+ first overtone", "+ first and second overtone"]
    for n_, (q, lst) in enumerate(cases):
        name, y, clk, r = quant[q]
        for m_, (what, i0) in enumerate(lst):
            s = np.arange(len(t)) >= i0
            left = (clk[-1] - clk[i0]) / PERIOD
            F2 = fit_modes(clk[s], y[s], NOV)
            one = fit(clk[s], y[s])[1]
            print(f"  {name} | {t[i0]:.2f} ({what}) | {left:.2f} | " + " / ".join(f"{v_:.3f}" for v_ in F2["m"]) + f" / {one[3]:.3f} | "
                  + ", ".join(f"{v_ / F2['amp'][0]:.2f}" for v_ in F2["amp"][1:])
                  + f" | ({F2['wr'] * M:.4f} +- {F2['ewr'] * M:.4f}) - ({F2['wi'] * M:.4f} +- {F2['ewi'] * M:.4f}) i, "
                  f"{100 * (F2['wr'] / WR - 1):+.1f} +- {100 * F2['ewr'] / WR:.1f} %, {100 * (F2['wi'] / WI - 1):+.1f} +- "
                  f"{100 * F2['ewi'] / WI:.1f} % | {F2['m3']:.3f}")
            summary.append((q, name, F2, left, m_))
            if m_ == 0:                                     # drawn: the earliest start
                x = clk - clk[i0] + t[i0]
                a0 = figt.add_subplot(gs[3 * (n_ // 4), n_ % 4])
                a1 = figt.add_subplot(gs[3 * (n_ // 4) + 1, n_ % 4], sharex=a0)
                a0.tick_params(labelbottom=False)
                a0.plot(x, y, "k", lw=1.6, label="network")
                for k_ in range(NOV + 1):
                    yk = basisN(clk[s], WR, WI, k_) @ F2["c"][k_]
                    a0.plot(x[s], yk, [":", "--", "-."][k_], color=fc[k_], lw=[1.8, 1.4, 1.4][k_], label=f"{fl[k_]}: misfit {F2['m'][k_]:.3f}")
                    a1.plot(x[s], (y[s] - yk) / np.abs(y[s]).max(), color=fc[k_], lw=1.2)
                for k_ in range(NOV):
                    a0.plot(x[s], basis(clk[s], *OVT[k_]) @ F2["c"][NOV][2 + 2 * k_:4 + 2 * k_], "-", color=["C2", "C4"][k_], lw=0.9,
                            label=f"the {['first', 'second'][k_]} overtone's part of the last fit")
                for a_ in (a0, a1):
                    a_.axhline(0, color="k", lw=0.5)
                    a_.grid(alpha=0.3)
                a0.axvline(x[i0], color="gray", lw=0.8, ls="--")
                lim = np.abs(y[s]).max()
                a0.set(xlim=(x[max(i0 - 40, 0)], x[-1]), ylim=(-1.25 * lim, (1.9 if NOV == 1 else 2.3) * lim), ylabel=name,
                       title=f"{name.split(',')[0] if q == 0 else 'r = %g' % r}: fitted from t = {t[i0]:.1f} ({what}), {left:.2f} periods")
                a0.legend(fontsize=7.5, loc="upper right")
                a1.set(xlabel="Killing time of the quantity (equal to t at the fit's start)", ylabel="(network - fit)\n/ largest value")
    a_ = figt.add_subplot(gs[3:, 3])                       # the fundamental refitted beside the fixed overtone(s)
    cq = ["k"] + [f"C{j}" for j in range(len(PR))]
    for q, name, F2, left, m_ in summary:                  # only fits that are constrained: 1.1 periods, small errors
        if left < 1.1 or F2["ewr"] > 0.05 * WR or F2["ewi"] > 0.25 * WI:
            continue
        a_.errorbar(F2["wr"] * M, F2["wi"] * M, xerr=F2["ewr"] * M, yerr=F2["ewi"] * M, fmt="o" if q == 0 else ["o", "s", "^"][m_],
                    color=cq[q], mfc=cq[q] if m_ == 0 else "none", capsize=3,
                    label=name if m_ == 0 else None)
    a_.plot([], [], "o", color="gray", label="sphere: fit from the main pulse")
    a_.plot([], [], "s", color="gray", mfc="none", label="sphere: from midway to the trough")
    a_.plot([], [], "^", color="gray", mfc="none", label="sphere: from the trough")
    a_.plot([], [], "o", color="k", mfc="none", label="horizon: later starts (hollow)")
    a_.plot(0.37367, 0.08896, "*", color="C3", ms=20, label="Schwarzschild l = 2 fundamental mode")
    a_.set(xlabel="M omega, real part", ylabel="- M omega, imaginary part (decay)",
           title=f"fundamental refitted (frequency, decay free) beside the fixed\novertone{'s' if NOV > 1 else ''}, one sigma; fits with at least 1.1 periods\nand errors below 5 % (frequency), 25 % (decay)")
    a_.legend(fontsize=7, loc="upper right")
    a_.grid(alpha=0.3)
    figt.suptitle("\n".join(textwrap.wrap(lab + f" - fundamental l = 2 mode plus {'first overtone' if NOV == 1 else 'first and second overtones'} "
                                          f"of M = {M:g}, frequencies fixed, {2 * NOV + 2} amplitudes fitted", 190)), fontsize=11, y=0.925)
    figt.savefig(tout, dpi=100, bbox_inches="tight")
    print("wrote", tout)

# ---- the figure ----
fig, ax = plt.subplots(2, 2, figsize=(17, 11))
ax = ax.ravel()
cols = ["k"] + [f"C{j}" for j in range(len(PR))]
ax[0].fill_between(t, fh_lo, fh_hi, color="k", alpha=0.15, lw=0, label="horizon: the same with the start value halved .. doubled")
ax[0].plot(t, fh, "k", lw=1.8, label="horizon: dv/dt from the generator's surface gravity")
for j, r in enumerate(PR):
    ax[0].plot(t, fs[:, j], color=cols[j + 1], lw=1.2, label=f"sphere r = {r:g}: dT/dt from -g_tt and the areal radius")
ax[0].axhline(1, color="k", lw=0.5)
ax[0].set(xlabel="network's coordinate time t", ylabel="d(Killing time) / dt", ylim=(0.68, 1.22),
          title="rate of the Killing clock against the network's time (1 = stationary gauge)")
ax[0].legend(fontsize=8, ncol=2, loc="upper right")


def draw(a_, q, xlabel):
    name, y, clk, r = quant[q]
    hit = [row for row in rows if row[0] == q and row[1] == pt0]
    x = clk - clk[np.argmin(np.abs(t - pt0 - r))] + pt0 + r          # the clock set equal to t at the fit's start
    a_.plot(x, y, color="k", lw=1.6, label="network")
    if hit:
        _, _, _, b, s = hit[0]
        a_.plot(x[s], basis(clk[s], WR, WI) @ b[0][0], ":", color="C3", lw=2.0,
                label=f"l = 2 mode of M = {M:g}, amplitude and phase fitted: misfit {b[0][1]:.3f} of the largest value")
        a_.plot(x[s], basis(clk[s], b[1][0], b[1][1]) @ b[1][2], "--", color="C0", lw=1.3,
                label=f"damped sinusoid, all free: M omega = {b[1][0] * M:.3f} - {b[1][1] * M:.3f} i (mode 0.374 - 0.089 i)")
        lim = np.abs(y[t >= pt0 + r - 8]).max()
        a_.set(xlim=(x[np.argmin(np.abs(t - pt0 - r + 10))], x[-1]), ylim=(-1.3 * lim, 2.0 * lim))
    a_.axhline(0, color="k", lw=0.5)
    a_.set(xlabel=xlabel, ylabel=name)
    a_.legend(fontsize=8, loc="upper right")


draw(ax[1], 0, f"Killing time on the horizon (set equal to t at t = {pt0:g})")
ax[1].set_title("horizon's roundness in the horizon's Killing time", fontsize=10)
jr = int(np.argmin(np.abs(PR - pr))) + 1
draw(ax[2], jr, f"Killing retarded time at the sphere (set equal to t at t = {pt0 + PR[jr - 1]:g})")
ax[2].set_title(f"outgoing wave at r = {PR[jr - 1]:g} in the sphere's Killing retarded time", fontsize=10)
mk = ["o", "s", "^", "D"]
for q, ts, a, b, s in rows:
    m_ = mk[starts.index(ts) % 4]
    ax[3].annotate("", xy=(b[1][0] * M, b[1][1] * M), xytext=(a[1][0] * M, a[1][1] * M),
                   arrowprops=dict(arrowstyle="-", color=cols[q], lw=0.8, alpha=0.6))
    ax[3].plot(a[1][0] * M, a[1][1] * M, m_, mfc="none", mec=cols[q], ms=9)
    ax[3].plot(b[1][0] * M, b[1][1] * M, m_, color=cols[q], ms=9)
for q, (name, *_rest) in enumerate(quant):
    if any(row[0] == q for row in rows):
        ax[3].plot([], [], "o", color=cols[q], label=name)
for i, ts in enumerate(starts):
    ax[3].plot([], [], mk[i % 4], color="gray", label=f"fit from t = {ts:g} (+ r on a sphere)")
ax[3].plot([], [], "o", mfc="none", mec="gray", label="hollow: in coordinate time; filled: in Killing time")
ax[3].plot(0.37367, 0.08896, "*", color="C3", ms=20, label="Schwarzschild l = 2 mode")
ax[3].set(xlabel="M omega, real part", ylabel="- M omega, imaginary part (decay)",
          title="fitted frequency and decay of the network's ring-down (frequency and decay free)")
ax[3].legend(fontsize=8)
for a_ in ax:
    a_.grid(alpha=0.3)
fig.suptitle("\n".join(textwrap.wrap(lab, 150)), fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("wrote", out)

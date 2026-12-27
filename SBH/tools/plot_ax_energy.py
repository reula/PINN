"""Energy balance of a head-on run: the energy radiated through each sphere (from Psi_4) against the masses
(2026-12-27; the user: "measure the outgoing energy and add to the bh mass to see whether we get the adm").

    python tools/plot_ax_energy.py OUT.png "LABEL=[PARENT/geom.npz+]RUN/geom.npz" --madm M [--t0 0] [--relative]

geom.npz of `sing_ax.py --eval_geom` (keys t, psi4 (n, radii, 32 Gauss angles), psi4_mu, psi4_r, m_irr, hawk_hole,
r_hole). "PARENT+": the two-hole run before the switch supplies the times before RUN's first one, so that the news
is integrated from the start. On each sphere r: the news N(t, theta) = int_t0^t Psi_4 dt' (trapezia), the flux
dE/dt = r^2 / (16 pi) x 2 pi int N^2 d cos(theta) (all l; Gauss weights), and E_rad(t; r) its time integral.
Panels: (1) E_rad(t; r) for every r, with M_ADM - M_irr(t) of the network's horizon (dashed) - once the pulse has
passed a sphere the two should agree; (2) M_irr(t) + E_rad(t; r) - M_ADM, where the time on the sphere is t + r_*
- the horizon mass and what has left through the sphere by then: 0 if the energy is accounted for (r_* the tortoise
radius of M_ADM; a rough retardation, the horizon's own delay is ignored); (3) Hawking mass of the sphere r + E_rad(t; r)
- M_ADM for the radii both sets share: 0 if the mass inside the sphere falls by what leaves it.
Not exact tests: Psi_4 at a finite radius is not the asymptotic one (near zone at r = 3, 5), the news keeps any
offset of Psi_4 and of its start, and the Hawking mass of a coordinate sphere crossed by the wave is not the Bondi
mass. Printed: the numbers at a few times.
--relative (the user, 27 Dec: "make the energy differences relative, so that we can estimate whether those small
numbers are significant"): every curve in units of the radiated energy E_tot = M_ADM - the largest M_irr (left
axes: 1 = the whole radiated energy) and, on the right axes, as a fraction of M_ADM; the printed table gives the
differences both ways.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out, spec = args[0], args[1]
madm = float(args[args.index("--madm") + 1])
t0 = float(args[args.index("--t0") + 1]) if "--t0" in args else 0.0
lab, files = spec.rsplit("=", 1)
files = files.split("+")


def load(f):
    g = np.load(f)
    k = np.r_[np.abs(np.diff(g["t"])) > 1e-9, True]          # the seams are stored twice: the later window's is kept
    return g, k


g, k = load(files[-1])
t, pv = g["t"][k], np.real(g["psi4"][k])
if len(files) == 2:
    p, kp = load(files[0])
    s = p["t"][kp] < t[0] - 1e-9
    t, pv = np.concatenate([p["t"][kp][s], t]), np.concatenate([np.real(p["psi4"][kp][s]), pv])
s = t >= t0 - 1e-9
t, pv = t[s], pv[s]
R, mu = g["psi4_r"], g["psi4_mu"]
x, w = np.polynomial.legendre.leggauss(len(mu))
assert np.allclose(np.sort(mu), x)
w = w[np.argsort(np.argsort(mu))]
d = np.diff(t)
N = np.concatenate([np.zeros((1,) + pv.shape[1:]), np.cumsum(0.5 * (pv[1:] + pv[:-1]) * d[:, None, None], axis=0)])
flux = R[None] ** 2 / (16 * np.pi) * 2 * np.pi * (N ** 2 @ w)                     # (nt, nr)
E = np.concatenate([np.zeros((1, len(R))), np.cumsum(0.5 * (flux[1:] + flux[:-1]) * d[:, None], axis=0)])
th, mirr, hawk, rh = g["t"][k], g["m_irr"].reshape(len(g["t"]), -1)[k, 0], g["hawk_hole"][k][:, 0, :], g["r_hole"]
Eh = np.stack([np.interp(th, t, E[:, i]) for i in range(len(R))], axis=1)           # on the single hole's times
REL = "--relative" in args
Etot = madm - mirr.max()
sc = 1.0 / Etot if REL else 1.0                                                     # 1 = the whole radiated energy
fig, ax = plt.subplots(1, 3, figsize=(20, 5.6))
cols = plt.cm.viridis(np.linspace(0, 0.9, len(R)))
for i, r in enumerate(R):
    ax[0].plot(t, sc * E[:, i], color=cols[i], label=f"E_rad through r = {r:g}")
    rs = r + 2 * madm * np.log(r / (2 * madm) - 1)
    ax[1].plot(th, sc * (np.interp(th + rs, t, E[:, i], right=np.nan) + mirr - madm), color=cols[i], label=f"r = {r:g}")
    j = int(np.argmin(np.abs(rh - r)))
    if abs(rh[j] - r) < 1e-9:
        ax[2].plot(th, sc * (hawk[:, j] + Eh[:, i] - madm), color=cols[i], label=f"r = {r:g}")
ax[0].plot(th, sc * (madm - mirr), "k--", label="M_ADM - M_irr of the network's horizon")
ax[0].set(xlabel="t", ylabel="energy" + (" / E_tot" if REL else ""), title="energy radiated through each sphere")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set(xlabel="t at the horizon (the sphere is read at t + r_*)",
          ylabel="[M_irr(t) + E_rad(t + r_*; r) - M_ADM]" + (" / E_tot" if REL else ""),
          title="horizon mass + radiated energy - M_ADM")
ax[2].axhline(0, color="k", lw=0.6)
ax[2].set(xlabel="t", ylabel="[Hawking mass(r, t) + E_rad(t; r) - M_ADM]" + (" / E_tot" if REL else ""),
          title="mass inside the sphere + what left it - M_ADM")
if REL:                                                    # right axes: the same as a fraction of M_ADM
    for a_ in ax:
        a_.secondary_yaxis("right", functions=(lambda y: y * Etot / madm, lambda y: y * madm / Etot)).set_ylabel("fraction of M_ADM")
    ax[0].set_ylim(-0.05, 1.8)                             # the horizon's first moments (M_irr far below) are off the scale
    ax[1].set_ylim(-1.1, 0.5)
for a_ in ax:
    a_.grid(alpha=0.3)
    a_.legend(fontsize=8)
fig.suptitle(lab + (f"\nleft axes: in units of the radiated energy E_tot = M_ADM - largest M_irr = {Etot:.3e} "
                    f"({Etot / madm:.2e} of M_ADM); right axes: fraction of M_ADM" if REL else ""), fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=130)
print(f"{lab}: M_ADM {madm}; M_irr largest {mirr.max():.7f} at t = {th[np.argmax(mirr)]:g}, last {mirr[-1]:.7f}; "
      f"M_ADM - M_irr: {madm - mirr.max():.3e} (largest M_irr), {madm - mirr[-1]:.3e} (last)")
for i, r in enumerate(R):
    print(f"  r = {r:4g}: E_rad at t = " + ", ".join(f"{T:g}: {np.interp(T, t, E[:, i]):.3e}" for T in (12, 16, 20, 24, 28, t[-1])))
if REL:
    print(f"relative: E_tot = M_ADM - largest M_irr = {Etot:.4e} = {Etot / madm:.3e} of M_ADM")
    for T in (16, 24, t[-1]):
        iT = int(np.argmin(np.abs(th - T)))
        for i, r in enumerate(R):
            j = int(np.argmin(np.abs(rh - r)))
            dh = hawk[iT, j] + Eh[iT, i] - madm if abs(rh[j] - r) < 1e-9 else np.nan
            dm = mirr.max() + Eh[iT, i] - madm
            print(f"  t = {th[iT]:5g}, r = {r:4g}: E_rad / E_tot {Eh[iT, i] / Etot:6.3f}; largest M_irr + E_rad - M_ADM: "
                  f"{dm / Etot:+7.3f} of E_tot, {dm / madm:+.2e} of M_ADM; Hawking + E_rad - M_ADM: {dh / Etot:+7.3f} of "
                  f"E_tot, {dh / madm:+.2e} of M_ADM")
print("wrote", out)

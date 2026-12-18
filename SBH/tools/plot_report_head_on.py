"""Figures of docs/head_on_report_2026-12-18 that no other tool draws: the initial data, the template and its
weights, one draw of the points, and the trained trajectory and template mass. (2026-12-18)

    JAX_ENABLE_X64=1 python tools/plot_report_head_on.py OUT_DIR ID.pkl TEMPLATE.npz RUN_DIR
"""
import csv
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import jax
import jax.numpy as jnp
import bbh_id

out, idf, tplf, run = sys.argv[1:5]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})

# ---- 1. initial data ------------------------------------------------------------------------------------
D = bbh_id.load(jnp, idf)
uj = jax.jit(jax.vmap(lambda x: bbh_id.u_value(jnp, D, x)))


def res_one(X):
    uf = lambda Y: bbh_id.u_value(jnp, D, Y)
    A = bbh_id.ahat(jnp, D, X)
    return jnp.trace(jax.jacfwd(jax.grad(uf))(X)) + 0.125 * jnp.sum(A * A) * (bbh_id.psi_bl(jnp, D, X) + uf(X)) ** -7


def src_one(X):
    A = bbh_id.ahat(jnp, D, X)
    return 0.125 * jnp.sum(A * A) * bbh_id.psi_bl(jnp, D, X) ** -7
rj, sj = jax.jit(jax.vmap(res_one)), jax.jit(jax.vmap(src_one))
z = np.linspace(-4, 4, 321)
rho = np.linspace(0.0125, 4, 160)
Z, RH = np.meshgrid(z, rho, indexing="ij")
X = jnp.asarray(np.stack([RH.ravel(), 0 * RH.ravel(), Z.ravel()], axis=1))
U, RES, SRC = (np.asarray(f(X)).reshape(Z.shape) for f in (uj, rj, sj))
za = np.linspace(-6, 6, 1201)
Xa = jnp.asarray(np.stack([0 * za + 1e-6, 0 * za, za], axis=1))
ua = np.asarray(uj(Xa))
psibl = np.asarray(jax.vmap(lambda x: bbh_id.psi_bl(jnp, D, x))(Xa))
fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
pm = ax[0].pcolormesh(z, rho, U.T, shading="auto", cmap="viridis")
ax[0].set_title("u (psi = 1 + sum m/(2 r_i) + u)")
fig.colorbar(pm, ax=ax[0], pad=0.01)
pm = ax[1].pcolormesh(z, rho, np.log10(np.abs(SRC) + 1e-300).T, shading="auto", cmap="magma", vmin=-8, vmax=0)
ax[1].set_title("log10 source (1/8) Ahat^2 psi^-7")
fig.colorbar(pm, ax=ax[1], pad=0.01)
pm = ax[2].pcolormesh(z, rho, np.log10(np.abs(RES) + 1e-300).T, shading="auto", cmap="magma", vmin=-8, vmax=0)
ax[2].set_title("log10 |Hamiltonian residual|")
fig.colorbar(pm, ax=ax[2], pad=0.01)
for a_ in ax[:3]:
    a_.plot(np.asarray(D["cens"])[:, 2], [0.02, 0.02], "w+", ms=9)
    a_.set_xlabel("z")
    a_.set_ylabel("rho")
ax[3].plot(za, ua, "k", lw=1.4, label="u on the axis")
ax[3].set_xlabel("z (rho = 0)")
ax[3].set_ylabel("u")
ax3 = ax[3].twinx()
ax3.semilogy(za, psibl + ua, color="tab:blue", lw=1.0, label="psi on the axis")
ax3.set_ylabel("psi", color="tab:blue")
ax3.set_ylim(1, 50)
ax[3].set_title("on the axis")
ax[3].legend(loc="upper left", fontsize=8)
ax[3].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_initial_data.png"), dpi=130)
plt.close(fig)
S = pickle.load(open(idf, "rb"))
print(f"initial data: d {S['d']}, P {S['P']}, M_ADM {S['M_adm']:.6f}, residual rms {S['res_rms']:.2e} (u = 0: {S['res_rms_u0']:.2e}), "
      f"u at the origin {float(uj(jnp.zeros((1, 3)))[0]):.5f}, max u {U.max():.5f}; max |residual| on the map {np.abs(RES).max():.2e}")

# ---- 2. the template and the weights ---------------------------------------------------------------------
T = np.load(tplf)
r, t, Ut = T["r"], T["t"], T["U"]
names = list(T["fields"]) if "fields" in T.files else ["a", "b", "c", "d", "chi", "Khat", "Theta", "g", "alpha", "B"]
names = [str(n) for n in names]
fig, ax = plt.subplots(1, 5, figsize=(19, 3.7))
times = (0.0, 0.5, 1.0, 2.0, 3.0)
cols = plt.cm.viridis(np.linspace(0, 0.9, len(times)))
for a_, nm, lab in zip(ax[:4], ("alpha", "chi", "Khat", "B"), ("lapse alpha", "chi", "Khat", "radial shift B")):
    i = names.index(nm)
    for c, tt in zip(cols, times):
        a_.plot(r, Ut[int(np.argmin(np.abs(t - tt))), i], color=c, lw=1.3, label=f"tau = {tt:g}")
    a_.set_xlabel("r (table of mass 0.5)")
    a_.set_title("template: " + lab)
    a_.set_xlim(0, 2.0)
    a_.grid(alpha=0.25)
ax[0].legend(fontsize=8)
rr = np.linspace(0, 3, 601)
for rc, ls in ((1.0, "-"), (0.7, "--"), (0.5, ":")):
    ax[4].plot(rr, np.exp(-(rr / rc) ** 2), "k", ls=ls, lw=1.3, label=f"template weight W, r_c = {rc:g}")
    ax[4].plot(rr, rr ** 2 / (rr ** 2 + rc ** 2), "tab:red", ls=ls, lw=1.3, label=f"network weight rho, r_c = {rc:g}")
ax[4].set_xlabel("distance to the puncture")
ax[4].set_title("weights (r_c = 1 in the main run)")
ax[4].legend(fontsize=7)
ax[4].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_template.png"), dpi=130)
plt.close(fig)
print("template table:", {k: float(T[k]) for k in T.files if T[k].ndim == 0}, "r", r[0], r[-1], len(r), "t", t[0], t[-1], len(t))

# ---- 3. one draw of the interior points (the clouds of sing_ax.py's radii() and place(), two holes) ----------
rng = np.random.default_rng(7)
n, R, r_min, hw, zc = 20000, 24.0, 0.05, 0.15, 0.8
sizes = [2 * int(f * n / 2) for f in (0.125, 0.375, 0.25)]
rs = [r_min + hw * np.abs(rng.normal(size=sizes[0])), 0.5 * np.linalg.norm(rng.normal(size=(sizes[1], 3)), axis=1),
      2.0 * np.linalg.norm(rng.normal(size=(sizes[2], 3)), axis=1), R * rng.uniform(size=n - sum(sizes)) ** (1 / 3)]
kind = np.concatenate([np.full(len(x), k) for k, x in enumerate(rs)])
rad = np.minimum(np.concatenate(rs), R)
low = rad < r_min
rad[low] = r_min * (R / r_min) ** rng.uniform(size=low.sum())
mu = rng.uniform(-1, 1, n)
cz = np.where(np.arange(n) % 2 == 0, zc, -zc)
px, pz = rad * np.sqrt(1 - mu ** 2), cz + rad * mu
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
labs = ("inner cloud: half-Gaussian of width 0.15 from the core edge (12.5%)", "core cloud: 3D Gaussian, sigma 0.5 (37.5%)",
        "focus cloud: 3D Gaussian, sigma 2 (25%)", "uniform in the ball of radius 24 (25%)")
for a_, lim in zip(ax[:2], (2.5, 24.0)):
    for k, c in enumerate(("tab:red", "tab:orange", "tab:blue", "0.5")):
        m = kind == k
        a_.plot(pz[m], px[m], ".", ms=1.2, color=c, label=labs[k])
    a_.set_xlim(-lim, lim)
    a_.set_ylim(0, lim)
    a_.set_aspect("equal")
    a_.set_xlabel("z")
    a_.set_ylabel("rho")
ax[0].set_title("one draw of the 20000 interior points, near the holes (t = 0)")
ax[1].set_title("the same draw, the whole domain |x| <= 24")
ax[1].legend(fontsize=7, markerscale=6, loc="upper right")
ax[2].hist(np.log10(rad), bins=80, color="0.4")
ax[2].set_xlabel("log10 of the distance to the point's own puncture")
ax[2].set_ylabel("points")
ax[2].set_title("radial distribution")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_points.png"), dpi=130)
plt.close(fig)

# ---- 4. the trained trajectory and template mass (values at the window ends) --------------------------------
rows = list(csv.DictReader(open(os.path.join(run, "trajectory.csv"))))
tt = np.array([0.0] + [float(x["t"]) for x in rows])
g = lambda k, v0: np.array([v0] + [float(x[k]) for x in rows])
fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
for a_, (k, v0, lab) in zip(ax, (("z_c", 0.8, "puncture position z_c"), ("dz_c_dt", 0.0, "puncture velocity dz_c/dt"),
                                 ("mu", 0.5, "template mass mu"), ("tau", 0.0, "template's own time tau"))):
    a_.plot(tt, g(k, v0), "o-", ms=3, color="k", lw=1.2)
    a_.set_xlabel("t")
    a_.set_title(lab + " (window ends)")
    a_.grid(alpha=0.25)
ax[3].plot(tt, tt, ":", color="0.5")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_trajectory.png"), dpi=130)
print("trajectory:", [(float(x["t"]), round(float(x["z_c"]), 4), round(float(x["dz_c_dt"]), 4), round(float(x["mu"]), 4),
                       round(float(x["tau"]), 4)) for x in rows])

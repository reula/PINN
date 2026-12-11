"""Manko-Novikov runs in two gauges, compared on chart-independent quantities, radius by radius.

    JAX_ENABLE_X64=1 python scripts/compare_mn_gauges.py \
        --pair runs/mn_b1_r100_wgt_one runs/mn_b1_r100_restart_one  [--pair ... ...] \
        --labels "weighted gauge" "cylindrical gauge" --out plots/mn_gauges_profiles

Each pair is (run in the first gauge, run in the second), same seed.  On every sphere of chart
radius r (log-spaced, `--n-r`) and `--n-mu` directions it evaluates, at the point of the exact
solution with the network's Ernst potential E = V + i psi (`MankoNovikov.match`):

    e_VV, e_pp, e_Vp   |dV|^2_h, |dpsi|^2_h, dV.dpsi of the network minus the exact ones, over the
                       exact |dE|^2;
    e_ff               h(d_phi, d_phi) of the network minus the exact one (the square of the
                       matched point's cylindrical radius), over the chart radius squared;
    K                  |K / K_exact - 1|, the 4-D Kretschmann scalar (`gs.curvature4`);

and the surface mass M(r)/M - 1.  The profile of an error is its rms over the directions (the
median for K, as in geometry_stationary_runs.py); directions without a matched point are left out.
Writes <out>.json and <out>.png (one panel per quantity, one colour per gauge, one line per seed).

Beyond rho ~ 10 the matched point is ill-conditioned (psi ~ rho^-2 is as small as its error), so
the invariant errors there measure the matching, not the run: that part is shaded.
"""
import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from stationary import geometry_stationary as gs              # noqa: E402
from stationary.evaluate import load_run                      # noqa: E402
from stationary.manko_novikov import MankoNovikov             # noqa: E402
from stationary.model import point_fields                     # noqa: E402
from grade_exact import mn_invariant_errors                   # noqa: E402
from grade_kerr import surface_mass                           # noqa: E402

QUANT = ["e_VV", "e_pp", "e_Vp", "e_ff", "K", "mass"]
TITLE = {"e_VV": r"$|dV|^2_h$, error / exact $|dE|^2$", "e_pp": r"$|d\psi|^2_h$, error / exact $|dE|^2$",
         "e_Vp": r"$dV\cdot d\psi$, error / exact $|dE|^2$", "e_ff": r"$h(\partial_\varphi,\partial_\varphi)$, error / radius$^2$",
         "K": r"4-D curvature, $|K/K_{\rm exact}-1|$ (median)", "mass": r"surface mass, $|M(r)/M-1|$"}


def profiles(run, n_r, n_mu, params="params.pkl"):
    cfg, model, state = load_run(run, params)[:3]
    pf = point_fields(model, state["net"])
    mn = MankoNovikov(cfg.kerr_M, cfg.kerr_a, cfg.mn_beta)
    r = np.geomspace(cfg.rho_in, cfg.rho_out, n_r)
    mu = np.cos((np.arange(n_mu) + 0.5) * np.pi / n_mu)       # no point on the axis
    xs = np.stack([np.outer(r, np.sqrt(1 - mu ** 2)), np.zeros((n_r, n_mu)), np.outer(r, mu)], -1).reshape(-1, 3)

    inv = jax.jit(jax.vmap(lambda x: mn_invariant_errors(pf, mn, x)))
    g = gs.metric4(pf, gs.twist_W(pf))
    ge = gs.metric4(mn.fields, gs.twist_W(mn.fields))
    kret = jax.jit(jax.vmap(lambda x: gs.curvature4(g, x)["K"]))
    kret_e = jax.jit(jax.vmap(lambda x: gs.curvature4(ge, x)["K"]))

    def matched(x):
        f = pf(x)
        s2, z = mn.match(f.lam, f.psi, x[0] ** 2 + x[1] ** 2, x[2])
        return jnp.array([jnp.sqrt(jnp.maximum(s2, 0.0)), 0.0, z])
    matched = jax.jit(jax.vmap(matched))

    E, RES, XE, K, KE = [], [], [], [], []
    for i in range(0, len(xs), 128):
        x = jnp.asarray(xs[i:i + 128])
        e, _, res = inv(x)
        xe = matched(x)
        E.append(np.asarray(e)); RES.append(np.asarray(res)); XE.append(np.asarray(xe))
        K.append(np.asarray(kret(x))); KE.append(np.asarray(kret_e(xe)))
    E, RES, XE = np.concatenate(E), np.concatenate(RES), np.concatenate(XE)
    K, KE = np.concatenate(K), np.concatenate(KE)
    ok = np.isfinite(E).all(axis=1) & (RES < 1e-11) & (XE[:, 0] > 1e-3 * np.abs(xs[:, 0]))
    E = np.where(ok[:, None], E, np.nan).reshape(n_r, n_mu, 4)
    eK = np.where(ok, np.abs(K / KE - 1), np.nan).reshape(n_r, n_mu)
    out = {"r": r.tolist(), "unmatched": int((~ok).sum()), "n": int(len(xs)),
           "gauge": cfg.gauge_source, "loss": None}
    for j, name in enumerate(QUANT[:4]):
        out[name] = np.sqrt(np.nanmean(E[:, :, j] ** 2, axis=1)).tolist()
    out["K"] = np.nanmedian(eK, axis=1).tolist()
    out["mass"] = [abs(surface_mass(pf, float(rr), 24, 4) / cfg.kerr_M - 1) for rr in r]
    rep = os.path.join(run, "report.json")
    if os.path.exists(rep):
        out["loss"] = json.load(open(rep)).get("final_loss")
    return out


def figure(data, labels, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#f47230", "#257de0"]
    styles = ["-", "--", ":"]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.2), constrained_layout=True, sharex=True)
    for ax, name in zip(axs.ravel(), QUANT):
        for ip, pair in enumerate(data["pairs"]):
            for ig in range(2):
                d = pair["runs"][ig]
                ax.loglog(d["r"], d[name], styles[ip % 3], color=colors[ig], lw=1.8)
        if name != "mass":
            ax.axvspan(10, data["pairs"][0]["runs"][0]["r"][-1], color="#000000", alpha=0.05, lw=0)
        ax.set_title(TITLE[name], fontsize=10.5)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axs[1]:
        ax.set_xlabel("chart radius")
    axs[0, 1].text(0.985, 0.96, "matching ill-conditioned", transform=axs[0, 1].transAxes, fontsize=8.5,
                   color="#555555", ha="right", va="top")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colors[i], lw=2.2, label=labels[i]) for i in range(2)]
    handles += [Line2D([], [], color="#555555", lw=1.8, ls=styles[ip % 3], label=f"seed {pair['seed']}")
                for ip, pair in enumerate(data["pairs"])]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle("Manko-Novikov, the same boundary data in two gauges: errors of chart-independent quantities,\n"
                 "each taken at the exact solution's point with the network's Ernst potential", fontsize=11)
    fig.savefig(out + ".png", dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", nargs=2, action="append", metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--labels", nargs=2, default=["weighted gauge", "cylindrical gauge"])
    ap.add_argument("--n-r", type=int, default=25)
    ap.add_argument("--n-mu", type=int, default=24)
    ap.add_argument("--out", default="plots/mn_gauges_profiles")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from <out>.json")
    a = ap.parse_args()
    if a.replot:
        data = json.load(open(a.out + ".json"))
    else:
        seeds = a.seeds or list(range(len(a.pair)))
        data = {"labels": a.labels, "pairs": []}
        for seed, pair in zip(seeds, a.pair):
            runs = []
            for run in pair:
                print(f"[gauges] {run} ...", flush=True)
                d = profiles(run, a.n_r, a.n_mu)
                d["run"] = os.path.basename(run.rstrip("/"))
                print(f"[gauges]   gauge {d['gauge']}, loss {d['loss']}, {d['unmatched']} of {d['n']} points unmatched")
                runs.append(d)
            data["pairs"].append({"seed": seed, "runs": runs})
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(data, open(a.out + ".json", "w"), indent=1)
    figure(data, data.get("labels", a.labels), a.out)
    print(f"[gauges] wrote {a.out}.json, {a.out}.png")


if __name__ == "__main__":
    main()

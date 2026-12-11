#!/usr/bin/env python
"""Two solutions of the same static axisymmetric problem, compared on chart-independent quantities.

    JAX_ENABLE_X64=1 .venv/bin/python scripts/compare_stage_invariants.py \
        --case "S2 = -1/6" runs/ms_s2d_w2 runs/ms_s2d_st2_rar runs/ms_s2d_w2/specref_nonlinear_l14.npz \
        [--case ...] [--out plots/stage_invariants]

A case is (label, first stage, second stage, spectral reference).  For it three pairs are compared:
first stage against second stage (two networks, no spectral reference involved), and each stage
against the spectral reference.

How two solutions A and B are compared without their charts.  In a static axisymmetric solution
two scalars label the points of the (rho, z) half-plane: lambda, and s = h(d_phi, d_phi), the
squared norm of the axial Killing vector in the conformal metric h (Weyl's rho^2).  At a chart
point x of A the script takes (lambda_A, s_A)(x) and finds the point x' of B with the same two
values (Newton in (rho_cyl^2, z) of B's chart, started at x).  There it compares

    |dlambda|^2_h,   |d sqrt(s)|^2_h,   dlambda . d sqrt(s)    (with (lambda, sqrt(s), phi) as
                     coordinates these are all the components of h^{-1}; h_phiphi = s is the label)
    K                the Kretschmann scalar of g = -lambda dt^2 + h / lambda

as  I_A(x) / I_B(x') - 1  (the mixed product over the geometric mean of the two norms).  Also
printed: |x - x'|, the distance between the two charts.  Profiles: rms over `--n-mu` directions on
`--n-r` spheres (median for K).  Points where the Newton iteration does not reach 1e-11 are left
out and counted.  Writes <out>.json and <out>.png: one row per case, one column per quantity, one
curve per pair.

Reading: where "second stage against spectral reference" lies BELOW "first against second", the
spectral reference resolves the second stage; where it lies ABOVE, on a floor that "first against
second" goes under, that floor is the spectral reference's.
"""
import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stationary.evaluate import load_run                      # noqa: E402
from stationary.geometry_invariants import curvature_at       # noqa: E402
from stationary.model import point_fields                     # noqa: E402
from stationary.specref import SpectralAxisym                 # noqa: E402
from stationary.train import exact_asset                      # noqa: E402

QUANT = ["dlam2", "drho2", "cross", "K"]
TITLE = {"dlam2": r"$|d\lambda|^2_h$", "drho2": r"$|d\sqrt{s}|^2_h$,  $s=h(\partial_\varphi,\partial_\varphi)$",
         "cross": r"$d\lambda\cdot d\sqrt{s}$", "K": r"Kretschmann scalar $K$ (median)",
         "disp": "distance between the two charts"}
PAIRS = [("first", "second", "first stage against second stage"),
         ("first", "ref", "first stage against spectral reference"),
         ("second", "ref", "second stage against spectral reference")]


def solution(run, ref=None):
    """x -> (h, lambda) of a run, or of a spectral reference on that run's problem."""
    cfg, model, state = load_run(run)[:3]
    if ref is None:
        pf = point_fields(model, state["net"])
    else:
        ex = exact_asset(cfg)
        z = np.load(ref)
        pf = SpectralAxisym(cfg, ex, ls=tuple(int(v) for v in z["ls"]),
                            n_radial=int(z["n_radial"])).fields_of(jnp.asarray(z["c"]))
    return cfg, (lambda x: pf(x).h), (lambda x: pf(x).lam)


def labels(h, lam):
    def f(u):                                   # u = (rho_cyl^2, z), the point (sqrt(u0), 0, z)
        x = jnp.array([jnp.sqrt(u[0]), 0.0, u[1]])
        return jnp.array([lam(x), u[0] * h(x)[1, 1]])
    return f


def invariants(h, lam):
    def one(x):
        Hi = jnp.linalg.inv(h(x))
        s_of = lambda y: jnp.array([-y[1], y[0], 0.0]) @ h(y) @ jnp.array([-y[1], y[0], 0.0])
        dl = jax.grad(lam)(x)
        s = s_of(x)
        dr = jax.grad(s_of)(x) / (2.0 * jnp.sqrt(s))
        K = curvature_at(h, lam, x, tetrad=False)["K"]
        return jnp.array([dl @ Hi @ dl, dr @ Hi @ dr, dl @ Hi @ dr, K])
    return one


def compare(A, B, xs, chunk=64):
    """A, B = (h, lam).  Returns the four relative differences, |x - x'| and the match residual."""
    fA, fB = labels(*A), labels(*B)
    iA, iB = invariants(*A), invariants(*B)

    def one(x):
        u0 = jnp.array([x[0] ** 2, x[2]])
        target = fA(u0)
        scale = jnp.array([1.0, u0[0]])

        def step(u, _):
            F = (fB(u) - target) / scale
            J = jax.jacfwd(fB)(u) / scale[:, None]
            return u - jnp.linalg.solve(J, F), None
        u, _ = jax.lax.scan(step, u0, None, length=25)
        res = jnp.max(jnp.abs((fB(u) - target) / scale))
        xb = jnp.array([jnp.sqrt(jnp.maximum(u[0], 0.0)), 0.0, u[1]])
        a, b = iA(x), iB(xb)
        e = jnp.array([a[0] / b[0] - 1.0, a[1] / b[1] - 1.0,
                       (a[2] - b[2]) / jnp.sqrt(b[0] * b[1]), a[3] / b[3] - 1.0])
        return e, jnp.linalg.norm(xb - x), res
    fn = jax.jit(jax.vmap(one))
    E, D, R = [], [], []
    for i in range(0, len(xs), chunk):
        e, d, r = fn(jnp.asarray(xs[i:i + chunk]))
        E.append(np.asarray(e)); D.append(np.asarray(d)); R.append(np.asarray(r))
    return np.concatenate(E), np.concatenate(D), np.concatenate(R)


def profiles(A, B, r, mu):
    n_r, n_mu = len(r), len(mu)
    xs = np.stack([np.outer(r, np.sqrt(1 - mu ** 2)), np.zeros((n_r, n_mu)), np.outer(r, mu)], -1).reshape(-1, 3)
    E, D, R = compare(A, B, xs)
    ok = np.isfinite(E).all(axis=1) & (R < 1e-11)
    E = np.where(ok[:, None], E, np.nan).reshape(n_r, n_mu, 4)
    D = np.where(ok, D, np.nan).reshape(n_r, n_mu)
    out = {"unmatched": int((~ok).sum()), "n": int(len(xs))}
    for j, q in enumerate(QUANT[:3]):
        out[q] = np.sqrt(np.nanmean(E[:, :, j] ** 2, axis=1)).tolist()
    out["K"] = np.nanmedian(np.abs(E[:, :, 3]), axis=1).tolist()
    out["disp"] = np.sqrt(np.nanmean(D ** 2, axis=1)).tolist()
    return out


def figure(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    COLORS = ["#2a78d6", "#eb6834", "#3a9d5d"]
    STYLES = ["-", (0, (4, 2)), "-"]            # dashed, so that the first pair shows where the two coincide
    INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    cols = QUANT + ["disp"]
    cases = data["cases"]
    fig, axs = plt.subplots(len(cases), len(cols), figsize=(3.5 * len(cols), 2.9 * len(cases) + 0.9),
                            constrained_layout=True, sharex=True, squeeze=False)
    for i, case in enumerate(cases):
        for j, q in enumerate(cols):
            ax = axs[i, j]
            for k, (_, _, name) in enumerate(PAIRS):
                ax.loglog(case["r"], case["pairs"][k][q], color=COLORS[k], lw=1.9, ls=STYLES[k],
                          zorder=3 - k)
            ax.grid(True, which="major", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(TITLE[q], fontsize=10.5)
            if i == len(cases) - 1:
                ax.set_xlabel("chart radius")
            if j == 0:
                ax.set_ylabel(case["label"] + "\nrelative difference", fontsize=10)
    handles = [Line2D([], [], color=COLORS[k], lw=2.2, ls=STYLES[k], label=PAIRS[k][2]) for k in range(3)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=10.5)
    fig.suptitle("First and second stage compared on chart-independent quantities, each taken at the point of "
                 r"equal $\lambda$ and equal norm of the axial Killing vector", fontsize=11.5)
    fig.savefig(out + ".png", dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", nargs=4, action="append", metavar=("LABEL", "FIRST", "SECOND", "REF"))
    ap.add_argument("--n-r", type=int, default=21)
    ap.add_argument("--n-mu", type=int, default=12)
    ap.add_argument("--out", default="plots/stage_invariants")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args(argv)
    if a.replot:
        data = json.load(open(a.out + ".json"))
    else:
        data = {"cases": []}
        for label, first, second, ref in a.case:
            cfg, hA, lA = solution(first)
            _, hB, lB = solution(second)
            _, hR, lR = solution(first, ref)
            sol = {"first": (hA, lA), "second": (hB, lB), "ref": (hR, lR)}
            r = np.geomspace(cfg.rho_in, cfg.rho_out, a.n_r)
            mu = np.cos((np.arange(a.n_mu) + 0.5) * np.pi / a.n_mu)
            case = {"label": label, "first": first, "second": second, "ref": ref, "r": r.tolist(), "pairs": []}
            for ka, kb, name in PAIRS:
                print(f"[inv] {label}: {name} ...", flush=True)
                p = profiles(sol[ka], sol[kb], r, mu)
                p["name"] = name
                case["pairs"].append(p)
                mid = (r >= 3.0) & (r <= 30.0)
                print(f"[inv]   {p['unmatched']} of {p['n']} points unmatched;  rms over rho 3-30:  "
                      + "  ".join(f"{q} {np.sqrt(np.nanmean(np.array(p[q])[mid] ** 2)):.2e}" for q in QUANT + ["disp"]),
                      flush=True)
            data["cases"].append(case)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(data, open(a.out + ".json", "w"), indent=1)
    figure(data, a.out)
    print(f"[inv] wrote {a.out}.json, {a.out}.png")


if __name__ == "__main__":
    main()

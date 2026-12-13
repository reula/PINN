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

Where the two labels are not coordinates.  (lambda, s) label the points only where dlambda and ds
are independent.  They are parallel on the equator (both even in z; no sample direction lies on
it) and, for strong inner data, along one more curve that leaves the equator where the level curve
of lambda and that of s have the same curvature (chart radius 1.54 at S2 = -1/6, 2.05 at -1/4;
none in the shell at -1/24, -1/12).  Next to that curve a difference of the labels is divided by the sine of
the angle between the two gradients, and the comparison shows that factor, not the solutions.
Points where the sine (in h, of solution A) is below `--min-sin` are left out and counted;
`--min-sin 0` keeps them.  `--update` recomputes only the cases given and keeps the others of
<out>.json.

Distance to 4-D vacuum.  Each solution on its own, no matching: the 4-D Ricci tensor of
g = -lambda dt^2 + h / lambda in the orthonormal frame of the static observers, its norm over
sqrt|K| (rms over the directions of each sphere).  Zero for an exact solution.  The same quantity
for the spherical (Schwarzschild) reference, which is an exact vacuum solution, gives the roundoff
floor of the evaluation.  Written to <out>_vacuum.png, one panel per case, one curve per solution.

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


def vacuum_distance(h, lam, xs, chunk=64):
    """|R4_ab| / sqrt|K| at the points xs, R4_ab in the orthonormal frame of the static observers."""
    def one(x):
        c = curvature_at(h, lam, x, tetrad=False, frame="orthonormal")
        return jnp.linalg.norm(c["Ric"]) / jnp.sqrt(jnp.abs(c["K"]))
    fn = jax.jit(jax.vmap(one))
    return np.concatenate([np.asarray(fn(jnp.asarray(xs[i:i + chunk]))) for i in range(0, len(xs), chunk)])


def compare(A, B, xs, chunk=64):
    """A, B = (h, lam).  Returns the four relative differences, |x - x'|, the match residual and
    the sine of the angle between dlambda and ds (of A, in h)."""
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
        sin = jnp.sqrt(jnp.maximum(1.0 - a[2] ** 2 / (a[0] * a[1]), 0.0))
        return e, jnp.linalg.norm(xb - x), res, sin
    fn = jax.jit(jax.vmap(one))
    out = [[], [], [], []]
    for i in range(0, len(xs), chunk):
        for o, v in zip(out, fn(jnp.asarray(xs[i:i + chunk]))):
            o.append(np.asarray(v))
    return tuple(np.concatenate(o) for o in out)


def sphere_points(r, mu):
    n_r, n_mu = len(r), len(mu)
    return np.stack([np.outer(r, np.sqrt(1 - mu ** 2)), np.zeros((n_r, n_mu)), np.outer(r, mu)], -1).reshape(-1, 3)


def profiles(A, B, r, mu, min_sin=0.02):
    n_r, n_mu = len(r), len(mu)
    xs = sphere_points(r, mu)
    E, D, R, S = compare(A, B, xs)
    matched = np.isfinite(E).all(axis=1) & (R < 1e-11)
    ok = matched & (S >= min_sin)
    E = np.where(ok[:, None], E, np.nan).reshape(n_r, n_mu, 4)
    D = np.where(ok, D, np.nan).reshape(n_r, n_mu)
    out = {"unmatched": int((~matched).sum()), "degenerate": int((matched & ~ok).sum()), "n": int(len(xs)),
           "min_sin": S.reshape(n_r, n_mu).min(axis=1).tolist(),
           "left_out": (~ok).reshape(n_r, n_mu).sum(axis=1).tolist()}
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


SOLS = [("first", "first stage", "#2a78d6", "-", 2.0), ("second", "second stage", "#eb6834", "-", 2.0),
        ("ref", "spectral reference", "#55534e", (0, (4, 2)), 1.6),
        ("floor", "roundoff floor of the evaluation (spherical reference, exact vacuum)", "#a9a79f", (0, (1, 2)), 1.4)]


def vacuum_figure(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    cases = data["cases"]
    fig, axs = plt.subplots(1, len(cases), figsize=(3.6 * len(cases), 4.3), constrained_layout=True,
                            sharex=True, sharey=True, squeeze=False)
    for i, case in enumerate(cases):
        ax = axs[0, i]
        for k, (key, _, color, ls, lw) in enumerate(SOLS):
            ax.loglog(case["r"], case["vacuum"][key], color=color, lw=lw, ls=ls, zorder=4 - k)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(case["label"], fontsize=10.5)
        ax.set_xlabel("chart radius")
        if i == 0:
            ax.set_ylabel(r"$|R^{(4)}_{ab}|\,/\,\sqrt{|K|}$   (rms over the sphere)")
    handles = [Line2D([], [], color=c, lw=lw + 0.3, ls=ls, label=name) for _, name, c, ls, lw in SOLS]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10.5)
    fig.suptitle(r"Distance to 4-D vacuum: the Ricci tensor of $g=-\lambda\,dt^2+h/\lambda$ over the curvature "
                 "scale, for each solution on its own", fontsize=11.5)
    fig.savefig(out + "_vacuum.png", dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", nargs=4, action="append", metavar=("LABEL", "FIRST", "SECOND", "REF"))
    ap.add_argument("--n-r", type=int, default=21)
    ap.add_argument("--n-mu", type=int, default=12)
    ap.add_argument("--out", default="plots/stage_invariants")
    ap.add_argument("--min-sin", type=float, default=0.02,
                    help="leave out points where the sine of the angle between dlambda and ds is below this")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--update", action="store_true",
                    help="keep the cases already in <out>.json and recompute only those given with --case "
                         "(matched by label; a new label is appended)")
    a = ap.parse_args(argv)
    if a.replot:
        data = json.load(open(a.out + ".json"))
    else:
        data = json.load(open(a.out + ".json")) if a.update else {"cases": []}
        for label, first, second, ref in a.case:
            cfg, hA, lA = solution(first)
            _, hB, lB = solution(second)
            _, hR, lR = solution(first, ref)
            z = np.load(ref)
            flat = SpectralAxisym(cfg, exact_asset(cfg), ls=tuple(int(v) for v in z["ls"]),
                                  n_radial=int(z["n_radial"])).fields_of(jnp.zeros_like(jnp.asarray(z["c"])))
            sol = {"first": (hA, lA), "second": (hB, lB), "ref": (hR, lR),
                   "floor": ((lambda x: flat(x).h), (lambda x: flat(x).lam))}
            r = np.geomspace(cfg.rho_in, cfg.rho_out, a.n_r)
            mu = np.cos((np.arange(a.n_mu) + 0.5) * np.pi / a.n_mu)
            case = {"label": label, "first": first, "second": second, "ref": ref, "r": r.tolist(), "pairs": [],
                    "vacuum": {}}
            xs = sphere_points(r, mu)
            for key, name, *_ in SOLS:
                v = vacuum_distance(*sol[key], xs).reshape(len(r), len(mu))
                case["vacuum"][key] = np.sqrt(np.mean(v ** 2, axis=1)).tolist()
                print(f"[inv] {label}: distance to 4-D vacuum, {name.split(' (')[0]}:  "
                      + "  ".join(f"rho {a:g}-{b:g} {np.sqrt(np.mean(v[(r >= a) & (r <= b)] ** 2)):.2e}"
                                  for a, b in ((1, 3), (3, 10), (10, 30), (30, 100))), flush=True)
            for ka, kb, name in PAIRS:
                print(f"[inv] {label}: {name} ...", flush=True)
                p = profiles(sol[ka], sol[kb], r, mu, a.min_sin)
                p["name"] = name
                case["pairs"].append(p)
                mid = (r >= 3.0) & (r <= 30.0)
                print(f"[inv]   of {p['n']} points {p['unmatched']} unmatched, {p['degenerate']} left out "
                      f"(sine < {a.min_sin:g});  rms over rho 3-30:  "
                      + "  ".join(f"{q} {np.sqrt(np.nanmean(np.array(p[q])[mid] ** 2)):.2e}" for q in QUANT + ["disp"]),
                      flush=True)
            old = [i for i, c in enumerate(data["cases"]) if c["label"] == label]
            if old:
                data["cases"][old[0]] = case
            else:
                data["cases"].append(case)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(data, open(a.out + ".json", "w"), indent=1)
    figure(data, a.out)
    vacuum_figure(data, a.out)
    print(f"[inv] wrote {a.out}.json, {a.out}.png, {a.out}_vacuum.png")


if __name__ == "__main__":
    main()

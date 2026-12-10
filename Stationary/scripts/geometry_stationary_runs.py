#!/usr/bin/env python
"""Gauge-invariant 4-D geometry of the stationary runs (Kerr) and of the Manko-Novikov solution.

    .venv/bin/python scripts/geometry_stationary_runs.py --check            # exact Kerr validation
    .venv/bin/python scripts/geometry_stationary_runs.py runs/<kerr run>     # a Kerr run
    .venv/bin/python scripts/geometry_stationary_runs.py runs/<mn run>       # a Manko-Novikov run,
                         aligned or tilted: against the exact solution through the same pipeline
    .venv/bin/python scripts/geometry_stationary_runs.py runs/<mn run> --match-ernst
                         the exact yardstick at the point of EQUAL ERNST POTENTIAL instead of the
                         same chart point (MankoNovikov.match): chart independent, as the Kerr
                         yardstick is.  Automatic for a run in another gauge than the exact
                         solution's chart (--gauge-source weighted), where the same chart point is
                         another physical point.  Output files get the suffix _matched.
    .venv/bin/python scripts/geometry_stationary_runs.py --exact-mn --out <dir> [--beta 1]

The 4-metric g = -V(dt + omega)^2 + h/V is rebuilt from the network's (h, V, psi), omega = W dphi
from psi by stationary/geometry_stationary.py, and its curvature computed by AD.  Everything plotted
is the NETWORK's; Kerr enters only as the yardstick, evaluated at the network's OWN Boyer-Lindquist
point r - i a cos(th) = 2M/(1 - E) -- so every error panel is chart independent, in any gauge.

geometry_slice.png  (rho_c, z) half-plane, six panels:
    K_net (log);  |K_net/K_Kerr - 1|;  |P_net - P_Kerr| / |K + iP|_Kerr (Pontryagin, zero for a
    static metric);  |W_net/W_Kerr - 1| (frame dragging: W = -g(xi, eta)/g(xi, xi) is a scalar);
    |S - 1| (speciality, 0 = type D: Kerr is D);  |Ric^(4)|/sqrt K (vacuum defect of the rebuilt
    metric).
geometry_profiles.png  the NUT profile W(r, theta = pi) (0 without NUT charge, on every sphere) and
    the surface mass on spheres, against r.
--exact-mn: the same panels for exact Manko-Novikov (no network): what the test contains -- K, P,
    the departure from type D, and the vacuum defect of the rebuilt metric as a check.
2026-12-09, Paper/NOTES.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stationary import geometry_stationary as gs          # noqa: E402
from stationary.kerr import Kerr                          # noqa: E402


def polar_grid(rho_in, rho_out, n_r, n_th, floor=0.1):
    r = rho_in * (rho_out / rho_in) ** np.linspace(0, 1, n_r)
    th = np.linspace(0, np.pi, n_th)
    s = np.maximum(np.sin(th)[None, :], floor * rho_in / r[:, None])
    s = np.minimum(s, 1.0)
    R = r[:, None] * s
    Z = np.sign(np.cos(th))[None, :] * r[:, None] * np.sqrt(1 - s ** 2)
    return R, Z, np.stack([R, 0 * R, Z], -1).reshape(-1, 3)


def point_quantities(pf, M, a):
    W = gs.twist_W(pf)
    g = gs.metric4(pf, W)

    def one(x):
        c = gs.curvature4(g, x)
        f = pf(x)
        zeta = 2 * M / (1 - (f.lam + 1j * f.psi))
        r, cth = jnp.real(zeta), -jnp.imag(zeta) / a
        zk = 48 * M ** 2 / (r + 1j * a * cth) ** 6
        s2 = 1 - cth ** 2
        Sig = r * r + a * a * cth * cth
        Wk = 2 * M * a * r / (Sig - 2 * M * r)                    # Kerr's W / sin^2(theta)
        return (jnp.array([c["K"], c["P"], c["ric"], jnp.real(zk), jnp.imag(zk), W(x) / s2, Wk]),
                c["I"], c["J3"])
    return jax.jit(jax.vmap(one))


def compute(pf, M, a, xs, chunk=256):
    fn = point_quantities(pf, M, a)
    out, Is, Js = [], [], []
    for i in range(0, len(xs), chunk):
        o, I, J3 = fn(jnp.asarray(xs[i:i + chunk]))
        out.append(np.asarray(o)); Is.append(np.asarray(I)); Js.append(np.asarray(J3))
    o = np.concatenate(out)
    I = np.concatenate(Is)
    if gs.J_CAL is None:
        gs.calibrate_J()
    J = gs.J_CAL * np.concatenate(Js)
    S = 27 * J ** 2 / I ** 3
    return dict(K=o[:, 0], P=o[:, 1], ric=o[:, 2], K_kerr=o[:, 3], P_kerr=o[:, 4], W=o[:, 5],
                W_kerr=o[:, 6], S=S)


def slice_figure(q, R, Z, title, out, exact_mn=False, rho_in=1.0, yard="Kerr"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sh = R.shape
    A = lambda v: np.asarray(v).reshape(sh)
    absK = np.abs(q["K_kerr"] + 1j * q["P_kerr"])
    if exact_mn:
        panels = [(np.abs(q["K"]), "Kretschmann |K| (log)"),
                  (np.abs(q["K"] / q["K_kerr"] - 1), "|K / K_Kerr - 1|  (Kerr at the same BL point)"),
                  (np.abs(q["P"]), "Pontryagin |P| (log)"),
                  (np.abs(q["W"] / q["W_kerr"] - 1), "|(W/sin^2) / (W/sin^2)_Kerr - 1|  (frame dragging)"),
                  (np.abs(q["S"] - 1), "|S - 1|  (0 = type D)"),
                  (q["ric"] / np.sqrt(np.abs(q["K"])), r"$|Ric^{(4)}|/\sqrt{K}$  (rebuilt metric)")]
    else:
        panels = [(np.abs(q["K"]), "network: Kretschmann |K| (log)"),
                  (np.abs(q["K"] / q["K_kerr"] - 1), f"|K_net / K_{yard} - 1|"),
                  (np.abs(q["P"] - q["P_kerr"]) / absK, f"|P_net - P_{yard}| / |K + iP|_{yard}"),
                  (np.abs(q["W"] / q["W_kerr"] - 1), f"|(W/sin^2)_net / (W/sin^2)_{yard} - 1|  (frame dragging)"),
                  (np.abs(q["S"] - 1), "|S - 1|  (0 = type D)" if yard == "Kerr" else f"|S_net - S_{yard}|  (speciality)"),
                  (q["ric"] / np.sqrt(np.abs(q["K"])), r"$|Ric^{(4)}|/\sqrt{K}$  (vacuum defect)")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), constrained_layout=True)
    # log-radius map: the half-plane point (R, Z) drawn at s = 1 + log10(r/rho_in) along its own
    # direction, so the inner sphere is the circle s = 1 and every decade gets the same width
    r = np.hypot(R, Z)
    s = 1 + np.log10(r / rho_in)
    XR, XZ = s * R / r, s * Z / r
    for a_, (d, t) in zip(ax.ravel(), panels):
        im = a_.pcolormesh(XR, XZ, np.log10(np.maximum(A(d), 1e-30)), cmap="viridis", shading="gouraud")
        a_.set_title(t, fontsize=10)
        a_.set_aspect("equal")
        a_.set_xlabel(r"$(1 + \log_{10}(r/\rho_{in}))\,\sin\theta$")
        a_.set_ylabel(r"$(1 + \log_{10}(r/\rho_{in}))\,\cos\theta$")
        fig.colorbar(im, ax=a_, shrink=0.85, label="log10")
    fig.suptitle(title, fontsize=11)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[geo] wrote {out}")


def summary(q, R):
    sh = R.shape
    rr = np.sqrt((R ** 2)).reshape(sh)
    absK = np.abs(q["K_kerr"] + 1j * q["P_kerr"])
    e = dict(K=np.abs(q["K"] / q["K_kerr"] - 1), P=np.abs(q["P"] - q["P_kerr"]) / absK,
             W=np.abs(q["W"] / q["W_kerr"] - 1), S=np.abs(q["S"] - 1),
             ric=q["ric"] / np.sqrt(np.abs(q["K"])))
    return {k: dict(median=float(np.median(v)), max=float(np.max(v)),
                    inner_rows_median=float(np.median(v.reshape(sh)[: max(1, sh[0] // 4)])))
            for k, v in e.items()}


def summary_against(q, qe, R):
    """As `summary`, with the yardstick the SAME pipeline on an exact solution at the same chart
    points (Manko-Novikov runs: there is no closed form for its curvature, and the run is in the
    exact solution's chart up to its own error, which this then includes)."""
    sh = R.shape
    absK = np.abs(qe["K"] + 1j * qe["P"])
    e = dict(K=np.abs(q["K"] / qe["K"] - 1), P=np.abs(q["P"] - qe["P"]) / absK,
             W=np.abs(q["W"] / qe["W"] - 1), S=np.abs(q["S"] - qe["S"]),
             ric=q["ric"] / np.sqrt(np.abs(q["K"])))
    out = {k: dict(median=float(np.nanmedian(v)), max=float(np.nanmax(v)),
                   inner_rows_median=float(np.nanmedian(v.reshape(sh)[: max(1, sh[0] // 4)])))
           for k, v in e.items()}
    out["S_exact_minus_1_max"] = float(np.nanmax(np.abs(qe["S"] - 1)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--params", default="params.pkl")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--exact-mn", action="store_true")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--M", type=float, default=0.5)
    ap.add_argument("--a", type=float, default=0.3)
    ap.add_argument("--rho-in", type=float, default=1.0)
    ap.add_argument("--rho-out", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-r", type=int, default=24)
    ap.add_argument("--n-th", type=int, default=37)
    ap.add_argument("--match-ernst", action="store_true",
                    help="Manko-Novikov runs: the exact yardstick at the point of equal Ernst "
                         "potential (automatic when the run's gauge is not the cylindrical one)")
    a = ap.parse_args(argv)

    if a.check:
        K = Kerr(a.M, a.a)
        R, Z, xs = polar_grid(a.rho_in, a.rho_out, 6, 7)
        q = compute(K.fields, a.M, a.a, xs)
        s = summary(q, R)
        nut = gs.nut_profile(K.fields, [1.0, 3.0, 10.0])
        print("[geo] exact Kerr through the stationary geometry layer (max over a 6x7 grid):  "
              + "  ".join(f"{k} {v['max']:.1e}" for k, v in s.items()) + f"   NUT max {np.abs(nut).max():.1e}")
        return

    if a.exact_mn:
        from stationary.manko_novikov import MankoNovikov
        m = MankoNovikov(a.M, a.a, a.beta)
        pf, M, aa, rin, rout = m.fields, a.M, a.a, a.rho_in, a.rho_out
        label = f"exact Manko-Novikov M={a.M} a={a.a} beta={a.beta} (Weyl-Papapetrou chart)"
        out = a.out or "."
        beta = None
    else:
        from stationary.evaluate import load_run
        from stationary.model import point_fields
        cfg, model, state = load_run(a.run, a.params)[:3]
        pf = point_fields(model, state["net"])
        M, aa, rin, rout = cfg.kerr_M, cfg.kerr_a, cfg.rho_in, cfg.rho_out
        label = f"{os.path.basename(a.run.rstrip('/'))}: gauge {cfg.gauge_source}, rho {rin:g}-{rout:g}"
        out = a.out or a.run
        beta = getattr(cfg, "mn_beta", None)
        if beta is not None:
            # A Manko-Novikov run.  A tilted one is first turned back to the chart whose axis is
            # z (the 4-metric is rebuilt with omega = W dphi about z); the yardstick is the exact
            # solution through the same pipeline at the same chart points.
            from stationary.manko_novikov import MankoNovikov
            tilt = float(getattr(cfg, "weyl_rotate_deg", 0.0) or 0.0)
            if tilt:
                from stationary.geometry import rotated_sfields
                from stationary.weyl import rotation_matrix
                pf = rotated_sfields(pf, rotation_matrix(tilt).T)
            pf_exact = MankoNovikov(M, aa, beta).fields
            label += f", Manko-Novikov beta {beta:g}" + (f", tilt {tilt:g} deg (turned back)" if tilt else "")
    os.makedirs(out, exist_ok=True)
    R, Z, xs = polar_grid(rin, rout, a.n_r, a.n_th)
    print(f"[geo] {label}: {len(xs)} points ...", flush=True)
    q = compute(pf, M, aa, xs)
    sfx = ""
    if not a.exact_mn and beta is not None:
        matched = a.match_ernst or cfg.gauge_source != "cylindrical"
        xe = xs
        if matched:
            # the exact solution's point with the network's E = V + i psi (grid points have y = 0)
            mn = MankoNovikov(M, aa, beta)

            def match(x):
                f = pf(x)
                s2, z = mn.match(f.lam, f.psi, x[0] ** 2 + x[1] ** 2, x[2])
                return jnp.array([jnp.sqrt(jnp.maximum(s2, 0.0)), 0.0, z])
            xe = np.array(jax.jit(jax.vmap(match))(jnp.asarray(xs)))
            # a candidate whose psi exceeds the exact axis value has no exact point (rho^2 <= 0):
            # next to the axis far out, where psi ~ rho^-2 is smaller than its error.  Left out.
            bad = ~(xe[:, 0] > 1e-3 * np.abs(xs[:, 0]))
            xe[bad] = xs[bad]
            d = np.linalg.norm(xe - xs, axis=1)
            if bad.all():
                raise SystemExit("[geo] no grid point has a point of equal Ernst potential: not a trained run")
            print(f"[geo]   chart point to matched point: median {np.median(d[~bad]):.2e}  max {d[~bad].max():.2e}"
                  f"   ({bad.sum()} of {len(xs)} points without a matched point, left out)")
            sfx = "_matched"
            label += ", yardstick at equal Ernst potential"
        qe = compute(pf_exact, M, aa, xe)
        if matched and bad.any():
            for k in ("K", "P", "W", "S"):
                q[k] = np.where(bad, np.nan, q[k])
        s = summary_against(q, qe, R)
        print(f"[geo]   against exact Manko-Novikov at the "
              f"{'point of equal Ernst potential' if matched else 'same chart points'} (its own |S - 1| reaches "
              f"{s.pop('S_exact_minus_1_max'):.2f}):")
        # the figure's "Kerr" panels become "exact" panels
        q = dict(q, K_kerr=qe["K"], P_kerr=qe["P"], W_kerr=qe["W"], S=1 + (q["S"] - qe["S"]))
    else:
        s = summary(q, R)
    for k, v in s.items():
        print(f"[geo]   {k:4s} median {v['median']:.2e}  max {v['max']:.2e}  inner quarter median {v['inner_rows_median']:.2e}")
    radii = list(np.geomspace(rin, rout, 8))
    nut = gs.nut_profile(pf, radii)
    from grade_kerr import surface_mass
    masses = [surface_mass(pf, r, 24, 4) for r in radii]
    print("[geo]   NUT profile W(r, pi): " + " ".join(f"{v:+.1e}" for v in nut))
    print("[geo]   surface mass / M - 1: " + " ".join(f"{v / M - 1:+.1e}" for v in masses))
    slice_figure(q, R, Z, label, os.path.join(out, f"geometry_slice{sfx}.png"), exact_mn=a.exact_mn, rho_in=rin,
                 yard="Kerr" if beta is None else "exact")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    ax[0].semilogx(radii, nut, "o-", color="#257de0")
    ax[0].set_title("NUT profile W(r, theta = pi)  (0 without NUT charge)", fontsize=10)
    ax[1].semilogx(radii, np.array(masses) / M - 1, "o-", color="#f47230")
    ax[1].set_title("surface mass / M - 1", fontsize=10)
    for x_ in ax:
        x_.set_xlabel("chart radius")
        x_.grid(True, color="#e6e6e6")
    fig.suptitle(label, fontsize=10)
    fig.savefig(os.path.join(out, f"geometry_profiles{sfx}.png"), dpi=120)
    with open(os.path.join(out, f"geometry_stationary{sfx}.json"), "w") as fh:
        json.dump(dict(label=label, summary=s, radii=radii, nut=nut.tolist(), surface_mass=masses), fh, indent=1)


if __name__ == "__main__":
    main()

"""Initial data for two punctures moving along the z axis: Bowen-York extrinsic curvature, the Hamiltonian
constraint solved by a small network. (2026-12-11)

Why: for a head-on collision at a chosen time the holes need a velocity at t = 0. Brill-Lindquist data (sing_ax.py
--d) are at rest. With momenta the momentum constraint still has a closed solution (Bowen & York 1980), but the
conformal factor has to be solved for (the puncture method of Brandt & Bruegmann 1997).

The data, conformally flat, maximal (K = 0), punctures of bare mass m_i at c_i = (0, 0, z_i), momenta P_i zh:
    Ahat_ij = sum_i 3 / (2 r_i^2) [P_i (zh_i n_j + zh_j n_i) - (delta_ij - n_i n_j) P_i zh.n],   n = (x - c_i) / r_i
    psi = 1 + sum_i m_i / (2 r_i) + u,      Laplace u = -(1/8) Ahat_ij Ahat^ij psi^-7,   u -> 0 at infinity
    gamma_ij = psi^4 delta_ij,   K_ij = psi^-2 Ahat_ij.
u is regular at the punctures (the source vanishes there as r^3 and worse).
In the CCZ4 variables of sing_ax.py: gt = delta, chi = psi^-4, At_ij = psi^-6 Ahat_ij, Khat = Theta = 0, Ghat = 0,
alpha = 1 / psi (the lapse of the template table's data), beta = 0.

The network: u = q0 N(q_1, q_2, mu_1, mu_2), q_i = a / sqrt(r_i^2 + a^2), mu_i = (z - z_i) / sqrt(r_i^2 + a^2),
q0 = (q_1 + q_2) / 2, averaged with its mirror image z -> -z (two equal holes with opposite momenta: u is then
exactly symmetric). The features are smooth in x, y, z, also at the punctures and on the axis; 1/r at large
distance, so u falls as 1/r by construction and no outer condition is needed. Loss: the mean square of the
constraint's residual, Laplace u + (1/8) Ahat^2 (psi_BL + u)^-7 (3D Laplacian by autodiff), times
(1 + (r / r_w)^2)^(3/2) (so that the far field, hence the ADM mass, counts), on points drawn about the two
punctures and in the ball r < R; SSBroyden with a Wolfe line search, the inverse Hessian kept across the
redraws.

    JAX_ENABLE_X64=1 ../Stationary/.venv/bin/python bbh_id.py --d 6 --P 0.1 --out initial_data/bbh_d6_P0.1.pkl
    ... --single --P 0.1      one puncture at the origin with momentum P zh: the check, M_ADM - m -> 5 P^2 / (8 m)

--P is the momentum of each hole TOWARDS the other (the hole at z = +d/2 has P_z = -P). The file holds the network,
the parameters and the diagnostics (residual, ADM mass); sing_ax.py reads it with load() and fields().
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def features(jnp, X, cens, a):
    xi = X[None] - cens                                    # (n_h, 3)
    s = jnp.sqrt(jnp.sum(xi ** 2, axis=1) + a * a)
    return jnp.concatenate([a / s, xi[:, 2] / s]), jnp.mean(a / s)


def _u_one(jnp, D, X):
    f, q0 = features(jnp, X, D["cens"], D["a"])
    h = f
    P = D["params"]
    for i in range(len(P) - 1):
        h = jnp.tanh(h @ P[i][0] + P[i][1])
    return q0 * (h @ P[-1][0] + P[-1][1])[0]


def u_value(jnp, D, X):
    """u at X (3,) from a loaded / training dict D (params, cens, a). D["sym"]: the mean of the network at X and at
    its mirror image z -> -z (equal masses, opposite momenta: the data have that symmetry, and so u has it exactly)."""
    if D.get("sym"):
        return 0.5 * (_u_one(jnp, D, X) + _u_one(jnp, D, X * jnp.array([1.0, 1.0, -1.0])))
    return _u_one(jnp, D, X)


def ahat(jnp, D, X):
    """Bowen-York Ahat_ij (3, 3) at X."""
    out = jnp.zeros((3, 3))
    zh = jnp.array([0.0, 0.0, 1.0])
    for c, p in zip(D["cens"], D["moms"]):
        xi = X - c
        r = jnp.sqrt(jnp.sum(xi ** 2))
        n = xi / r
        out = out + 1.5 * p / r ** 2 * (jnp.outer(zh, n) + jnp.outer(n, zh) - (jnp.eye(3) - jnp.outer(n, n)) * n[2])
    return out


def psi_bl(jnp, D, X):
    return 1.0 + jnp.sum(D["masses"] / (2.0 * jnp.sqrt(jnp.sum((X[None] - D["cens"]) ** 2, axis=1))))


def fields(jnp, pack, flat, idx, D, X):
    """The 22 CCZ4 fields of the data at X. flat: the flat-space vector; idx = (GT, AT, CHI, AL) slices / indices."""
    GT, AT, CHI, AL = idx
    psi = psi_bl(jnp, D, X) + u_value(jnp, D, X)
    return flat.at[AT].set(pack((psi ** -6 * ahat(jnp, D, X))[None])[0]).at[CHI].set(psi ** -4).at[AL].set(1.0 / psi)


def load(jnp, path):
    S = pickle.load(open(path, "rb"))
    S["params"] = [(jnp.asarray(k), jnp.asarray(b)) for k, b in S["params"]]
    for k in ("cens", "moms", "masses"):
        S[k] = jnp.asarray(S[k])
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--d", type=float, default=6.0, help="coordinate separation of the punctures")
    ap.add_argument("--P", type=float, default=0.1, help="momentum of each hole towards the other")
    ap.add_argument("--mass", type=float, default=0.5, help="bare mass of each puncture (the template table's)")
    ap.add_argument("--single", action="store_true", help="check: one puncture at the origin with momentum P zh")
    ap.add_argument("--a", type=float, default=0.5, help="length of the features")
    ap.add_argument("--R", type=float, default=24.0)
    ap.add_argument("--r_w", type=float, default=2.0, help="the loss weights the residual by (1 + (r / r_w)^2)^(3/2)")
    ap.add_argument("--hidden", type=int, default=40)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--n_pts", type=int, default=20000)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--n_change", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    sys.path.insert(0, HERE)
    import jax
    import jax.numpy as jnp
    from jax import flatten_util
    from Crunch.Optimizers import minimize_backtracking as mb

    if a.single:
        cens, moms, masses = np.zeros((1, 3)), np.array([a.P]), np.array([a.mass])
    else:
        cens = np.array([[0.0, 0.0, 0.5 * a.d], [0.0, 0.0, -0.5 * a.d]])
        moms, masses = np.array([-a.P, a.P]), np.array([a.mass, a.mass])
    nh = len(cens)
    out = a.out or os.path.join(HERE, "initial_data", ("single" if a.single else f"bbh_d{a.d:g}") + f"_P{a.P:g}.pkl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    key = jax.random.PRNGKey(a.seed)
    sizes = [2 * nh] + [a.hidden] * a.layers + [1]
    params = []
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        kern = jax.nn.initializers.glorot_normal()(k, (sizes[i], sizes[i + 1]), jnp.float64)
        params.append((jnp.zeros_like(kern) if i == len(sizes) - 2 else kern, jnp.zeros((sizes[i + 1],), jnp.float64)))
    D0 = dict(cens=jnp.asarray(cens), moms=jnp.asarray(moms), masses=jnp.asarray(masses), a=a.a, sym=not a.single)

    def residual(params, X):
        D = dict(D0, params=params)
        uf = lambda Y: u_value(jnp, D, Y)
        A = ahat(jnp, D, X)
        return jnp.trace(jax.jacfwd(jax.grad(uf))(X)) + 0.125 * jnp.sum(A * A) * (psi_bl(jnp, D, X) + uf(X)) ** -7

    def draw(key, n):
        """Half-plane points (x, 0, z): 60% about the punctures (|N(0, s)| in 3D, s = 0.3, 1, 3), 40% in the ball R."""
        k = jax.random.split(key, 5)
        m = n * 6 // 10
        sig = jnp.asarray([0.3, 1.0, 3.0])[jax.random.randint(k[0], (m,), 0, 3)]
        r = sig * jnp.linalg.norm(jax.random.normal(k[1], (m, 3)), axis=1)
        r = jnp.concatenate([r, a.R * jax.random.uniform(k[2], (n - m,)) ** (1 / 3)])
        mu = jax.random.uniform(k[3], (n,), minval=-1.0, maxval=1.0)
        zc = jnp.asarray(cens[:, 2])[jnp.arange(n) % nh] * (jnp.arange(n) < m)        # the ball is about the origin
        return jnp.stack([jnp.maximum(r, 1e-6) * jnp.sqrt(1.0 - mu ** 2), jnp.zeros(n), zc + r * mu], axis=1)

    w, unr = flatten_util.ravel_pytree(params)

    def wres(w, X):
        """The residual times (1 + (r / r_w)^2)^(3/2), r from the origin: far out u ~ M / (2 r) and its second
        derivatives fall as r^-3, so the plain residual does not see a relative error there, and the 1/r tail (the
        ADM mass) came out 6 - 9% low (checked against the Legendre / Picard solution of one puncture)."""
        wt = (1.0 + jnp.sum(X ** 2, axis=1) / a.r_w ** 2) ** 1.5
        return wt * jax.vmap(lambda x: residual(unr(w), x))(X)
    loss = jax.jit(lambda w, X: jnp.mean(wres(w, X) ** 2))
    vg = jax.jit(jax.value_and_grad(lambda w, X: jnp.mean(wres(w, X) ** 2)))
    res_j = jax.jit(lambda w, X: jax.vmap(lambda x: residual(unr(w), x))(X))
    opts = {"maxiter": a.n_change, "gtol": 0.0, "update_method": "ssbroyden2", "initial_scale": True,
            "line_search": "wolfe", "c2": 0.9, "scale_invariant": True, "max_iter": 100, "alphamin": 1e-15}
    key, kh = jax.random.split(key)
    Xh = draw(kh, 4 * a.n_pts)
    l0 = float(loss(w, Xh))
    print(f"{nh} puncture(s): z = {cens[:, 2].tolist()}, P_z = {moms.tolist()}, m = {masses.tolist()}; {w.size} parameters; "
          f"mean square residual with u = 0 (the constraint violation of the plain superposition): {l0:.3e}", flush=True)
    H, it, t0 = None, 0, time.time()
    while it < a.iters:
        key, kd = jax.random.split(key)
        X = draw(kd, a.n_pts)
        o = dict(opts)
        if H is not None:
            o["initial_H"] = jnp.asarray(H)
        r = mb.minimize(lambda v: loss(v, X), lambda v: vg(v, X), w, o)
        w, H = r.x, np.array(r.hess_inv)
        H = 0.5 * (H + H.T)
        it += a.n_change
        print(f"  it {it:5d} {time.time() - t0:6.0f} s  train {float(loss(w, X)):.3e}  held {float(loss(w, Xh)):.3e}", flush=True)
    params = unr(w)
    D = dict(D0, params=params)
    rh = np.asarray(res_j(w, Xh))
    uj = jax.jit(jax.vmap(lambda x: u_value(jnp, D, x)))
    # ADM mass: psi -> 1 + M / (2 r); u's part from r u at large r, on the sphere r = R (mean over the polar angle)
    mu = np.linspace(-1, 1, 201)
    m_u = [2.0 * Rr * float(np.mean(np.asarray(uj(jnp.asarray(np.stack([Rr * np.sqrt(1 - mu ** 2), 0 * mu, Rr * mu], axis=1))))))
           for Rr in (0.5 * a.R, a.R)]
    zz = np.linspace(-0.5 * a.d - 3, 0.5 * a.d + 3, 13) if not a.single else np.linspace(-3, 3, 13)
    ua = np.asarray(uj(jnp.asarray(np.stack([0 * zz, 0 * zz, zz], axis=1))))
    print(f"held residual (unweighted): rms {np.sqrt(np.mean(rh ** 2)):.3e}, max {np.abs(rh).max():.3e}; weighted rms "
          f"{np.sqrt(float(loss(w, Xh))):.3e} (u = 0: {np.sqrt(l0):.3e})")
    print("u on the axis, z = " + " ".join(f"{z:g}" for z in zz) + "\n   " + " ".join(f"{v:.5f}" for v in ua))
    m_x = 2.0 * m_u[1] - m_u[0]                               # 2 r <u> = M_u + c / r (the source falls as r^-4): extrapolated
    print(f"ADM mass = sum m + M_u: 2 r <u> at r = {0.5 * a.R:g}: {m_u[0]:.6f}, at r = {a.R:g}: {m_u[1]:.6f}; extrapolated in 1/r: "
          f"M_u = {m_x:.6f}, M_ADM = {float(masses.sum()) + m_x:.6f}"
          + (f"; M_u: small-P value 5 P^2 / (8 m) = {5 * a.P ** 2 / (8 * a.mass):.6f}" if a.single else ""))
    S = dict(params=[(np.asarray(k), np.asarray(b)) for k, b in params], cens=cens, moms=moms, masses=masses, a=a.a,
             sym=not a.single,
             d=a.d, P=a.P, single=a.single, res_rms=float(np.sqrt(np.mean(rh ** 2))), res_rms_u0=float(np.sqrt(l0)),
             res_max=float(np.abs(rh).max()), M_u=m_x, M_adm=float(masses.sum()) + m_x, config=vars(a))
    pickle.dump(S, open(out, "wb"))
    print("wrote", out)

"""Harmonic vector fields on flat space (Cartesian components) and their symmetrized derivatives.

V_i = S_{i L} x^L or S_{i L} x^L / r^(2l+1), S symmetric trace-free in L only; S = A (STF, rank
l+1) + B (rank l) + C (rank l-1) gives three growing and three decaying families (Paper/NOTES.md,
"Harmonic vector fields and their symmetrized derivative").  For l = 1..4 and random tensors this
checks by automatic differentiation that each family is harmonic, the closed form of d_(i V_j),
its trace and the power of r it goes with.

    .venv/bin/python scripts/check_vector_harmonics.py
"""
import itertools, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
eps = np.zeros((3, 3, 3)); eps[0,1,2] = eps[1,2,0] = eps[2,0,1] = 1; eps[0,2,1] = eps[2,1,0] = eps[1,0,2] = -1; eps = jnp.asarray(eps)

def stf(n):
    """a random symmetric trace-free tensor of rank n, as a harmonic polynomial psi(x)"""
    if n == 0:
        c = rng.standard_normal(); return lambda x: c + 0.0 * x[0]
    # sum of (a.x)^n with null complex a is harmonic; use real parts of random null vectors
    vs = []
    for _ in range(2 * n + 1):
        u = rng.standard_normal(3); u /= np.linalg.norm(u)
        w = np.cross(u, rng.standard_normal(3)); w /= np.linalg.norm(w)
        vs.append((jnp.asarray(u + 1j * w), rng.standard_normal()))
    return lambda x: sum(c * jnp.real(jnp.dot(a, x) ** n) for a, c in vs)

lap = lambda V: (lambda x: jnp.trace(jax.jacfwd(jax.jacfwd(V))(x), axis1=1, axis2=2))
sym = lambda V: (lambda x: 0.5 * (jax.jacfwd(V)(x) + jax.jacfwd(V)(x).T))        # [i, j] = d_(i V_j)
x0 = jnp.asarray([0.7, -1.3, 0.9]); r0 = float(jnp.linalg.norm(x0))
for l in (1, 2, 3, 4):
    out = []
    # ---- growing
    p = stf(l + 1); V = jax.grad(p)
    out.append(("grow A", V, jax.hessian(p)(x0)))
    p = stf(l); V = lambda x, p=p: jnp.cross(x, jax.grad(p)(x))
    H = jax.hessian(p)(x0); T = jnp.einsum("iab,a,jb->ij", eps, x0, H)
    out.append(("grow B", V, 0.5 * (T + T.T)))
    p = stf(l - 1); V = lambda x, p=p: x * p(x) - jnp.dot(x, x) * jax.grad(p)(x) / (2 * l - 1)
    g = jax.grad(p)(x0); xg = 0.5 * (jnp.outer(x0, g) + jnp.outer(g, x0))
    out.append(("grow C", V, jnp.eye(3) * p(x0) + (2 * l - 3) / (2 * l - 1) * xg - r0**2 * jax.hessian(p)(x0) / (2 * l - 1)))
    # ---- decaying
    p = stf(l - 1); chi = lambda x, p=p: p(x) / jnp.dot(x, x) ** ((2 * (l - 1) + 1) / 2); V = jax.grad(chi)
    out.append(("decay C", V, jax.hessian(chi)(x0)))
    p = stf(l); chi = lambda x, p=p: p(x) / jnp.dot(x, x) ** ((2 * l + 1) / 2); V = lambda x, chi=chi: jnp.cross(x, jax.grad(chi)(x))
    H = jax.hessian(chi)(x0); T = jnp.einsum("iab,a,jb->ij", eps, x0, H)
    out.append(("decay B", V, 0.5 * (T + T.T)))
    p = stf(l + 1)                                   # A_{iL} x^L = grad psi_{l+1} / (l+1)
    V = lambda x, p=p: jax.grad(p)(x) / (l + 1) / jnp.dot(x, x) ** ((2 * l + 1) / 2)
    a = jax.grad(p)(x0) / (l + 1)                    # A_{iL} x^L
    f = l * jax.hessian(p)(x0) / (l * (l + 1)) / r0 ** (2 * l + 1) - (2 * l + 1) * 0.5 * (jnp.outer(x0, a) + jnp.outer(a, x0)) / r0 ** (2 * l + 3)
    out.append(("decay A", V, f))
    chi = lambda x, p=p: p(x) / jnp.dot(x, x) ** ((2 * (l + 1) + 1) / 2)
    V2 = lambda x, chi=chi: x * chi(x) + jnp.dot(x, x) * jax.grad(chi)(x) / (2 * l + 3)
    print(f"l = {l}:  decay A as x chi + r^2 grad chi/(2l+3) over A_iL x^L / r^(2l+1): ratio {np.asarray(V2(x0) / V(x0))}  (expected (l+1)/(2l+3) = {(l+1)/(2*l+3):.4f})")
    for name, V, formula in out:
        S = sym(V)(x0)
        # decay rate of the symmetrized derivative along a ray
        rate = float(jnp.log(jnp.linalg.norm(sym(V)(2 * x0)) / jnp.linalg.norm(S)) / jnp.log(2.0)) if float(jnp.linalg.norm(S)) > 1e-12 else float("nan")
        print(f"   {name}: |lap V| {float(jnp.linalg.norm(lap(V)(x0))):.1e}  |sym dV - formula| {float(jnp.linalg.norm(S - formula)):.1e}  |sym dV| {float(jnp.linalg.norm(S)):.2e}  trace {float(jnp.trace(S)):+.2e}  power of r {rate:+.2f}")

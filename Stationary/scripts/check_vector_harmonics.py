"""Harmonic vector fields on flat space (Cartesian components) and their symmetrized derivatives.

V_i = S_{i L} x^L or S_{i L} x^L / r^(2l+1), S symmetric trace-free in L only; S = A (STF, rank
l+1) + B (rank l) + C (rank l-1) gives three growing and three decaying families (Paper/NOTES.md,
"Harmonic vector fields and their symmetrized derivative").  For l = 1..4 and random tensors this
checks by automatic differentiation that each family is harmonic, the closed form of d_(i V_j),
its trace and the power of r it goes with.
Second part: the tangential part of the radial derivative of d_(i V_j) on a sphere.  Third part: the
sphere table of Paper/notes/vector_harmonics.  Fourth part: the translations and rotations that vanish
on a sphere leave the induced metric of every sphere r = const unchanged (so all its normal
derivatives), also for the finite map, with the second fundamental form; and the same question on
the Schwarzschild metric in harmonic coordinates, where the translations change the normal derivative.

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


# ---- the tangential part of the radial derivative of d_(i V_j) on the sphere r = a
def Q(V, x):
    """P [x.grad (d_(i V_j))] P at x, P the projector tangent to the sphere through x."""
    dS = jax.jacfwd(sym(V))(x)                       # [i, j, k] = d_k d_(i V_j)
    T = jnp.einsum("ijk,k->ij", dS, x)
    n = x / jnp.linalg.norm(x); P = jnp.eye(3) - jnp.outer(n, n)
    return P @ T @ P

a = 1.7
pts = [a * v / np.linalg.norm(v) for v in rng.standard_normal((6, 3))]
worst = lambda V: max(float(jnp.linalg.norm(Q(V, jnp.asarray(p)))) for p in pts)
r2 = lambda x: jnp.dot(x, x)
print(f"\n|P x.grad(d_(i V_j)) P| on the sphere r = {a} (largest over six points)")
b = jnp.asarray(rng.standard_normal(3)); M = jnp.asarray(rng.standard_normal((3, 3)))
rows = [("translation, b", lambda x: b + 0.0 * x), ("any linear field, M x", lambda x: M @ x),
        ("b / r", lambda x: b / jnp.sqrt(r2(x))), ("(x × b) / r^3", lambda x: jnp.cross(x, b) / r2(x) ** 1.5),
        ("x / r^3 (gradient of 1/r)", lambda x: x / r2(x) ** 1.5),
        ("zero on the sphere: b (1 - a/r)", lambda x: b * (1 - a / jnp.sqrt(r2(x)))),
        ("zero on the sphere: (x × b)(1 - a^3/r^3)", lambda x: jnp.cross(x, b) * (1 - a**3 / r2(x) ** 1.5)),
        ("zero on the sphere: x (1 - a^3/r^3)  (dilation)", lambda x: x * (1 - a**3 / r2(x) ** 1.5)),
        ("zero on the sphere: shear A x (1 - a^3/r^3)", lambda x: jax.grad(P2)(x) * (1 - a**3 / r2(x) ** 1.5))]
P2 = stf(2)
for j in (1, 2, 3, 4):
    p = stf(j)
    gp = jax.grad(p)
    chi = lambda x, p=p, j=j: p(x) / r2(x) ** ((2 * j + 1) / 2)
    rows.append((f"j = {j}: grad psi_j [1 + (j-2)/(j+1) (a/r)^(2j-1)]",
                 lambda x, gp=gp, j=j: gp(x) * (1 + (j - 2) / (j + 1) * (a * a / r2(x)) ** ((2 * j - 1) / 2))))
    rows.append((f"j = {j}: x psi_j - r^2 grad psi_j/(2j+1) - j a^(2j+3)/((2j+1)(j+3)) grad chi_j",
                 lambda x, p=p, gp=gp, chi=chi, j=j: x * p(x) - r2(x) * gp(x) / (2 * j + 1)
                 - j * a ** (2 * j + 3) / ((2 * j + 1) * (j + 3)) * jax.grad(chi)(x)))
    rows.append((f"j = {j}: (x × grad psi_j) [1 + (j-1)/(j+2) (a/r)^(2j+1)]",
                 lambda x, gp=gp, j=j: jnp.cross(x, gp(x)) * (1 + (j - 1) / (j + 2) * (a * a / r2(x)) ** ((2 * j + 1) / 2))))
    for l in (j,):                                   # zero on the sphere, every part of S of this degree
        for nm, Vg in (("A", jax.grad(stf(l + 1))), ("B", lambda x, q=stf(l): jnp.cross(x, jax.grad(q)(x))),
                       ("C", lambda x, q=stf(l - 1), l=l: x * q(x) - r2(x) * jax.grad(q)(x) / (2 * l - 1))):
            rows.append((f"zero on the sphere, l = {l}, part {nm}",
                         lambda x, Vg=Vg, l=l: Vg(x) * (1 - (a * a / r2(x)) ** ((2 * l + 1) / 2))))
for name, V in rows:
    size = max(float(jnp.linalg.norm(jnp.einsum("ijk,k->ij", jax.jacfwd(sym(V))(jnp.asarray(p)), jnp.asarray(p)))) for p in pts)
    print(f"   {name:78s} {worst(V):.1e}   (unprojected {size:.1e};  |lap V| {float(jnp.linalg.norm(lap(V)(jnp.asarray(pts[0])))):.0e})")


# ---- the tangential part of d_(i V_j) in terms of tensors on the unit sphere (the second table of
# the note): Y the harmonic of order j (psi_j = r^j Y), Z = D_<a D_b> Y, X_ab = eps_{c(a} D_b) D^c Y
# with eps_ab = n^c eps_cab, gamma the metric of the unit sphere; all as Cartesian tensors at x.
print("\n|P d_(i V_j) P - table| at one point (relative to the larger of the two)")
x1 = jnp.asarray([0.7, -1.3, 0.9]); r1 = float(jnp.linalg.norm(x1)); n1 = x1 / r1
P1 = jnp.eye(3) - jnp.outer(n1, n1)
for j in (1, 2, 3, 4):
    p = stf(j); gp = jax.grad(p)
    Yx = lambda x, p=p, j=j: p(x) / r2(x) ** (j / 2)               # degree 0: its Hessian is D D Y / r^2
    DDY = r1 ** 2 * P1 @ jax.hessian(Yx)(x1) @ P1
    Y = float(Yx(x1)); Z = DDY - 0.5 * P1 * jnp.trace(DDY)
    e2 = jnp.einsum("c,cab->ab", n1, eps)
    T = jnp.einsum("ca,bc->ab", e2, DDY); X = 0.5 * (T + T.T)
    chi = lambda x, p=p, j=j: p(x) / r2(x) ** ((2 * j + 1) / 2)
    fams = [("grow A, grad psi_j", gp, r1 ** (j - 2) * (Z - j * (j - 1) / 2 * Y * P1)),
            ("decay A, grad psi_j / (j r^(2j-1))", lambda x, gp=gp, j=j: gp(x) / j / r2(x) ** ((2 * j - 1) / 2),
             r1 ** -(j + 1) * (Z - j * (j - 1) / 2 * Y * P1) / j),
            ("grow C, x psi_j - r^2 grad psi_j/(2j+1)", lambda x, p=p, gp=gp, j=j: x * p(x) - r2(x) * gp(x) / (2 * j + 1),
             -r1 ** j * (Z - (j + 1) * (j + 2) / 2 * Y * P1) / (2 * j + 1)),
            ("decay C, grad chi_j", jax.grad(chi), r1 ** -(j + 3) * (Z - (j + 1) * (j + 2) / 2 * Y * P1)),
            ("grow B, x × grad psi_j", lambda x, gp=gp: jnp.cross(x, gp(x)), r1 ** (j - 1) * X),
            ("decay B, x × grad chi_j", lambda x, chi=chi: jnp.cross(x, jax.grad(chi)(x)), r1 ** -(j + 2) * X)]
    for name, V, table in fams:
        S = P1 @ sym(V)(x1) @ P1
        size = max(float(jnp.linalg.norm(S)), float(jnp.linalg.norm(table)), 1e-300)
        print(f"   j = {j}: {name:42s} {float(jnp.linalg.norm(S - table)) / size:.1e}   (size {size:.2e})")

# ---- the translations and the rotations that vanish on the sphere r = a: the field, the change of
# the induced metric of the spheres, P d_(i V_j) P, and its derivatives along the normal (fourth part).
# P is constant along a ray, so (r d_r)^k of the tangential part is the k-th derivative in s of
# P d_(i V_j)(s x) P at s = 1.
tang = lambda V: (lambda x: (lambda P: P @ sym(V)(x) @ P)(jnp.eye(3) - jnp.outer(x, x) / r2(x)))
def along(F, x, k):
    f = lambda s: F(s * x)
    for _ in range(k): f = jax.jacfwd(f)
    return f(1.0)
big = lambda F, ps: max(float(jnp.linalg.norm(F(jnp.asarray(p)))) for p in ps)
E = jnp.eye(3)
six = [(f"translation e_{i+1} (1 - a/r)", lambda x, i=i: E[i] * (1 - a / jnp.sqrt(r2(x)))) for i in range(3)] \
    + [(f"rotation (x × e_{i+1})(1 - a^3/r^3)", lambda x, i=i: jnp.cross(x, E[i]) * (1 - a**3 / r2(x) ** 1.5)) for i in range(3)]
others = [("dilation x (1 - a^3/r^3)", rows[7][1]), ("shear A x (1 - a^3/r^3)", rows[8][1])]
print(f"\nfields that vanish on r = {a}: largest over six points of the sphere (tangential part also over r = 1.3 a, 2 a, 5 a)")
print(f"   {'':36s} {'|V|':>8s} {'|lap V|':>8s} {'|P dV P|':>9s} {'r d_r':>8s} {'(r d_r)^2':>9s} {'(r d_r)^3':>9s} {'all r':>8s} {'|dV| not projected':>19s}")
far = [s * p for s in (1.3, 2.0, 5.0) for p in pts]
for name, V in six + others:
    T = tang(V)
    print(f"   {name:36s} {big(V, pts):8.1e} {big(lap(V), pts):8.1e} {big(T, pts):9.1e} "
          + " ".join(f"{big(lambda x, k=k: along(T, x, k), pts):{w}.1e}" for k, w in ((1, 8), (2, 9), (3, 9)))
          + f" {big(T, far):8.1e} {big(sym(V), pts):19.2e}")
# the parts that are left, against their closed forms (on the sphere and away from it)
bb = jnp.asarray(rng.standard_normal(3))
Vt = lambda x: bb * (1 - a / jnp.sqrt(r2(x))); Vr = lambda x: jnp.cross(x, bb) * (1 - a**3 / r2(x) ** 1.5)
ft = lambda x: a * 0.5 * (jnp.outer(x, bb) + jnp.outer(bb, x)) / r2(x) ** 1.5
fr = lambda x: 3 * a**3 * 0.5 * (jnp.outer(x, jnp.cross(x, bb)) + jnp.outer(jnp.cross(x, bb), x)) / r2(x) ** 2.5
print(f"   d_(i V_j) - a x_(i b_j)/r^3 (translations): {big(lambda x: sym(Vt)(x) - ft(x), pts + far):.1e};"
      f"   d_(i V_j) - 3 a^3 x_(i (x × b)_j)/r^5 (rotations): {big(lambda x: sym(Vr)(x) - fr(x), pts + far):.1e}")

# the finite map x -> x + V(x): the metric it pulls back is J^T J, J = 1 + dV.  Induced metric of the
# spheres, its normal derivatives, and the second fundamental form of r = a in the pulled-back metric.
def pulled(V):
    return lambda x: (lambda J: J.T @ J)(jnp.eye(3) + jax.jacfwd(V)(x))
def second_form(g, x):
    """tangential part of nabla_i nu_j for the sphere through x, nu the unit normal in the metric g"""
    gx = g(x); gi = jnp.linalg.inv(gx); dg = jax.jacfwd(g)(x)            # dg[i, j, k] = d_k g_ij
    Gam = 0.5 * (jnp.einsum("lm,mji->lij", gi, dg) + jnp.einsum("lm,mij->lij", gi, dg) - jnp.einsum("lm,ijm->lij", gi, dg))
    rr = lambda y: jnp.sqrt(r2(y))
    nu = lambda y: jax.grad(rr)(y) / jnp.sqrt(jax.grad(rr)(y) @ jnp.linalg.inv(g(y)) @ jax.grad(rr)(y))
    cov = jax.jacfwd(nu)(x).T - jnp.einsum("lij,l->ij", Gam, nu(x))      # [i, j] = nabla_i nu_j
    P = jnp.eye(3) - jnp.outer(x, x) / r2(x)
    return P @ cov @ P
print("\nthe finite map x -> x + V: induced metric of the spheres in the pulled-back metric minus the flat one, and the second fundamental form of r = a")
print(f"   {'':36s} {'|P (J^T J - 1) P|':>18s} {'r d_r':>8s} {'(r d_r)^2':>9s} {'all r':>8s} {'|K - P/a|':>10s}")
for name, V in [("translation 0.3 b (1 - a/r)", lambda x: 0.3 * Vt(x)), ("rotation 0.3 (x × b)(1 - a^3/r^3)", lambda x: 0.3 * Vr(x)),
                ("dilation 0.3 x (1 - a^3/r^3)", lambda x: 0.3 * rows[7][1](x)), ("shear 0.02 A x (1 - a^3/r^3)", lambda x: 0.02 * rows[8][1](x))]:
    g = pulled(V)
    D = lambda x, g=g: (lambda P: P @ (g(x) - jnp.eye(3)) @ P)(jnp.eye(3) - jnp.outer(x, x) / r2(x))
    Kd = lambda x, g=g: second_form(g, x) - (jnp.eye(3) - jnp.outer(x, x) / r2(x)) / a
    print(f"   {name:36s} {big(D, pts):18.1e} {big(lambda x: along(D, x, 1), pts):8.1e} {big(lambda x: along(D, x, 2), pts):9.1e} {big(D, far):8.1e} {big(Kd, pts):10.1e}")

# ---- the same on the Schwarzschild metric in harmonic coordinates, h = n n + (1 - M^2/rho^2) P
# (h = d rho^2 + (rho^2 - M^2) d Omega^2).  The fields that keep the chart harmonic have Cartesian
# components that are harmonic functions of h: b f(rho) with (rho^2 - M^2) f' constant, and
# (x × b) F(rho)/rho with F = rho - a Q_1(rho/M)/Q_1(a/M), Q_1 the Legendre function of the second
# kind.  The change of the metric is the Lie derivative of h.
Mh = 1.0
hS = lambda x: (lambda P: jnp.eye(3) - P + (1 - Mh**2 / r2(x)) * P)(jnp.eye(3) - jnp.outer(x, x) / r2(x))
def lap_h(u):
    flux = lambda x: jnp.sqrt(jnp.linalg.det(hS(x))) * jnp.linalg.inv(hS(x)) @ jax.grad(u)(x)
    return lambda x: jnp.trace(jax.jacfwd(flux)(x)) / jnp.sqrt(jnp.linalg.det(hS(x)))
def lie(V):
    def L(x):
        dV = jax.jacfwd(V)(x); hx = hS(x)                                 # dV[k, i] = d_i V^k
        return jnp.einsum("ijk,k->ij", jax.jacfwd(hS)(x), V(x)) + hx @ dV + (hx @ dV).T
    return L
Lg = lambda r: jnp.log((r - Mh) / (r + Mh)); Q1 = lambda r: -0.5 * (r / Mh) * Lg(r) - 1.0
fS = lambda r: 1 - Lg(r) / Lg(a); FS = lambda r: r - a * Q1(r) / Q1(a)
VtS = lambda x: bb * fS(jnp.sqrt(r2(x))); VrS = lambda x: jnp.cross(x, bb) * FS(jnp.sqrt(r2(x))) / jnp.sqrt(r2(x))
tangL = lambda V: (lambda x: (lambda P: P @ lie(V)(x) @ P)(jnp.eye(3) - jnp.outer(x, x) / r2(x)))
print(f"\nSchwarzschild in harmonic coordinates, M = {Mh}, sphere rho = {a}: the change of the metric is the Lie derivative of h")
print(f"   {'':36s} {'|V|':>8s} {'|lap_h V|':>9s} {'|P Lie P|':>9s} {'rho d_rho':>9s} {'all rho':>8s}")
for name, V in (("translation b f(rho)", VtS), ("rotation (x × b) F(rho)/rho", VrS)):
    T = tangL(V)
    lapV = lambda x, V=V: jnp.stack([lap_h(lambda y, i=i: V(y)[i])(x) for i in range(3)])
    print(f"   {name:36s} {big(V, pts):8.1e} {big(lapV, pts):9.1e} {big(T, pts):9.1e} {big(lambda x: along(T, x, 1), pts):9.1e} {big(T, far):8.1e}")
# closed form for the translation: P Lie P = 2 f (b.n) M^2/rho^3 P
cf = lambda x: 2 * fS(jnp.sqrt(r2(x))) * jnp.dot(bb, x) * Mh**2 / r2(x) ** 2 * (jnp.eye(3) - jnp.outer(x, x) / r2(x))
dcf = lambda x: 2 * a * (-2 * Mh / (a**2 - Mh**2) / Lg(a)) * jnp.dot(bb, x) * Mh**2 / a**4 * (jnp.eye(3) - jnp.outer(x, x) / r2(x))
print(f"   translation: |P Lie P - 2 f (b.n) M^2/rho^3 P| {big(lambda x: tangL(VtS)(x) - cf(x), pts + far):.1e} (all rho);"
      f"   on the sphere |rho d_rho (P Lie P) - 2 a f'(a) (b.n) M^2/a^3 P| {big(lambda x: along(tangL(VtS), x, 1) - dcf(x), pts):.1e}")

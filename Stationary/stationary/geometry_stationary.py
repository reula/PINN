"""Gauge-invariant 4-D geometry of a STATIONARY solution (h, V, psi): Kerr, Manko-Novikov runs.

geometry_invariants.py builds the static completion g = -lam dt^2 + h/lam.  The stationary system
(geometry.SFields) has one more piece, the rotation 1-form omega of

    g = -V (dt + omega)^2 + h / V ,

which the code never solves for: it carries the twist potential psi instead, related by

    d omega = -(s / V^2) *_h d psi          (s = -1 for this code's orientation: checked on Kerr,
                                          s = +1 gives the counter-rotating metric, same K, -P).

For an axisymmetric solution omega = W dphi, and since d omega = dW ^ dphi, contracting with the
axial Killing vector k = d_phi = (-y, x, 0) gives grad W LOCALLY:

    d_i W = (d omega)_ij k^j = -(s/V^2) sqrt(det h) (k x h^-1 grad psi)_i .

W itself is the integral of d_theta W along the meridian from the north axis, where W = 0
(regularity of the axis).  That path stays on the chart sphere |x| = r, so it never leaves the
shell -- integrating from infinity instead would evaluate the network outside its domain.  W at the
SOUTH axis is the NUT charge (times 2): W(r, pi) = 0 on a solution without one, on every sphere
(d omega is closed when the psi equation holds), so `nut_profile` is a solution check of its own.

`twist_W` returns W with a custom JVP: the value by quadrature, every derivative from the local
formula (and AD of it), so the 4-D curvature costs the network's third derivatives, not the
quadrature's.

Curvature: `curvature4(g, x)` returns the Kretschmann scalar K, the Pontryagin density
P = C_abcd *C^abcd (zero for a static metric, nonzero for Kerr), the 4-D Ricci norm (a vacuum
check of the reconstructed metric), and the complex invariants I, J with the speciality index
S = 27 J^2 / I^3 (1 for type D: Kerr is D, Manko-Novikov with beta != 0 is not).  The Levi-Civita
TENSOR carries sqrt(-det g) and *C raises its pair with g^-1 -- geometry_invariants.curvature_at
contracts the bare symbol, which is right only in an orthonormal frame.

Validated on exact Kerr (scripts/geometry_stationary_runs.py --check): W against 2 M a r sin^2/(Sigma - 2Mr)
to 1e-12, K and P against 48 M^2 (r + i a cos)^-6 to 1e-10, |Ric| ~ 1e-15, S = 1 to 1e-15, no NUT.
2026-12-09.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .geometry_invariants import christoffel4

jax.config.update("jax_enable_x64", True)


def _grad_W(pf, sign=-1.0):
    def g(x):
        f = pf(x)
        dpsi = jax.grad(lambda y: pf(y).psi)(x)
        v = jnp.linalg.solve(f.h, dpsi)
        k = jnp.array([-x[1], x[0], 0.0])
        return -sign * jnp.sqrt(jnp.linalg.det(f.h)) / f.lam ** 2 * jnp.cross(k, v)
    return g


def twist_W(pf, sign=-1.0, n_quad=48):
    """W(x) (omega = W dphi), with value by meridian quadrature and derivatives from the local form."""
    u, w = np.polynomial.legendre.leggauss(int(n_quad))
    u, w = jnp.asarray(0.5 * (u + 1)), jnp.asarray(0.5 * w)
    gW = _grad_W(pf, sign)

    def meridian(r, ph, th):
        def d_th(t):
            p = r * jnp.array([jnp.sin(t) * jnp.cos(ph), jnp.sin(t) * jnp.sin(ph), jnp.cos(t)])
            e_th = r * jnp.array([jnp.cos(t) * jnp.cos(ph), jnp.cos(t) * jnp.sin(ph), -jnp.sin(t)])
            return e_th @ gW(p)
        return th * jnp.sum(w * jax.vmap(d_th)(th * u))

    @jax.custom_jvp
    def W(x):
        r = jnp.linalg.norm(x)
        th = jnp.arccos(jnp.clip(x[2] / r, -1.0, 1.0))
        return meridian(r, jnp.arctan2(x[1], x[0]), th)

    @W.defjvp
    def _jvp(primals, tangents):
        (x,), (dx,) = primals, tangents
        return W(x), gW(x) @ dx

    W.meridian = meridian
    return W


def nut_profile(pf, radii, sign=-1.0, n_quad=96):
    """W on the south axis, r -> W(r, theta = pi): zero for a solution with no NUT charge."""
    W = twist_W(pf, sign, n_quad)
    return np.array([float(W.meridian(float(r), 0.0, jnp.pi)) for r in radii])


def metric4(pf, W):
    """g(x4), x4 = (t, x, y, z): -V (dt + omega)^2 + h/V with omega_i = W (-y, x, 0)/rho_c^2."""
    def g(x4):
        x = x4[1:]
        f = pf(x)
        V = f.lam
        om = W(x) * jnp.array([-x[1], x[0], 0.0]) / (x[0] ** 2 + x[1] ** 2)
        G = jnp.zeros((4, 4))
        G = G.at[0, 0].set(-V)
        G = G.at[0, 1:].set(-V * om)
        G = G.at[1:, 0].set(-V * om)
        G = G.at[1:, 1:].set(f.h / V - V * jnp.outer(om, om))
        return G
    return g


def _symbol4():
    eps = np.zeros((4, 4, 4, 4))
    import itertools
    for p in itertools.permutations(range(4)):
        eps[p] = np.linalg.det(np.eye(4)[list(p)])
    return jnp.asarray(eps)


EPS4 = _symbol4()
# J = J_CAL * tr(Q^3): fixed once on Schwarzschild (psi2 = -M/r^3, I = 3 psi2^2, J = -psi2^3)
I_CAL = 1.0 / 32.0
J_CAL = None


def curvature4(g, x):
    """K, Pontryagin P, |Ric|, complex I, J and S at the spatial point x (coordinate frame)."""
    x4 = jnp.concatenate([jnp.zeros(1), x])
    G = christoffel4(g, x4)
    dG = jax.jacfwd(lambda y: christoffel4(g, y))(x4)
    Rm = (dG.transpose(0, 1, 3, 2) - dG
          + jnp.einsum("ace,ebd->abcd", G, G) - jnp.einsum("ade,ebc->abcd", G, G))
    G4 = g(x4)
    Gi = jnp.linalg.inv(G4)
    Rl = jnp.einsum("ae,ebcd->abcd", G4, Rm)
    up = lambda T: jnp.einsum("ae,bf,cg,dh,efgh->abcd", Gi, Gi, Gi, Gi, T)
    Ric = jnp.einsum("cbcd->bd", Rm)
    R = jnp.einsum("bd,bd->", Gi, Ric)
    K = jnp.einsum("abcd,abcd->", Rl, up(Rl))
    gaR = jnp.einsum("ac,bd->abcd", G4, Ric)
    C = (Rl - 0.5 * (gaR - gaR.transpose(0, 1, 3, 2) + gaR.transpose(2, 3, 0, 1)
                     - gaR.transpose(2, 3, 1, 0))
         + (R / 6.0) * (jnp.einsum("ac,bd->abcd", G4, G4) - jnp.einsum("ad,bc->abcd", G4, G4)))
    eps = jnp.sqrt(-jnp.linalg.det(G4)) * EPS4
    epsm = jnp.einsum("abgh,ge,hf->abef", eps, Gi, Gi)           # eps_ab^ef
    star = 0.5 * jnp.einsum("abef,efcd->abcd", epsm, C)
    Cu = up(C)
    P = jnp.einsum("abcd,abcd->", star, Cu)
    C2 = jnp.einsum("abcd,abcd->", C, Cu)
    Q = C - 1j * star
    Qm = jnp.einsum("abef,ec,fd->abcd", Q, Gi, Gi)               # Q_ab^cd
    I = I_CAL * jnp.einsum("abcd,cdab->", Qm, Qm)
    J3 = jnp.einsum("abcd,cdef,efab->", Qm, Qm, Qm)
    ric = jnp.sqrt(jnp.abs(jnp.einsum("ab,cd,ac,bd->", Ric, Ric, Gi, Gi)))
    return dict(K=K, P=P, C2=C2, ric=ric, I=I, J3=J3)


def calibrate_J():
    """J_CAL from Schwarzschild (static, harmonic chart) so that J = -psi2^3."""
    global J_CAL
    M, r = 1.0, 3.0

    def g(x4):
        x = x4[1:]
        rr = jnp.linalg.norm(x)
        f = 1 - 2 * M / rr
        n = x / rr
        return jnp.zeros((4, 4)).at[0, 0].set(-f).at[1:, 1:].set(
            jnp.eye(3) - jnp.outer(n, n) + jnp.outer(n, n) / f)
    c = curvature4(g, jnp.array([0.3 * r, 0.4 * r, jnp.sqrt(0.75) * r]))
    psi2 = -M / r ** 3
    J_CAL = complex(-psi2 ** 3 / c["J3"])
    I_ok = abs(complex(c["I"]) - 3 * psi2 ** 2) / (3 * psi2 ** 2)
    return J_CAL, I_ok


def invariants(c):
    """I, J, S from a curvature4 dict (calibrates J on first use)."""
    if J_CAL is None:
        calibrate_J()
    I = c["I"]
    J = J_CAL * c["J3"]
    return I, J, 27 * J ** 2 / I ** 3


def kerr_curvature(M, a, r, cth):
    """Kerr's K and Pontryagin density at Boyer-Lindquist (r, cos theta): K + i P = 48 M^2 (r + i a c)^-6
    (the sign of P is this code's orientation, with omega from twist_W's default sign)."""
    z = 48 * M ** 2 / (r + 1j * a * cth) ** 6
    return np.real(z), np.imag(z)

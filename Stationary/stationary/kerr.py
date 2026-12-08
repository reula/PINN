"""Kerr in the quotient form of the stationary system, in the untwisted h-harmonic chart.

The stationary vacuum metric with timelike Killing vector d_t is

    g = -V (dt + omega)^2 + h / V ,

and the field equations for the quotient metric h, the norm V and the twist potential psi are
(Paper/notes/kerr_fluxes.tex, Eq. eqs; geometry._residuals_stationary)

    R_ab(h)  = (d_a V d_b V + d_a psi d_b psi) / (2 V^2)
    Delta_h V   = (|dV|^2 - |dpsi|^2) / V
    Delta_h psi = 2 dV . dpsi / V .

The code's lambda IS V (for psi = 0 this is the static system the paper solves).  For Kerr, in
Boyer-Lindquist (r, theta, phi),

    h   = Q (dr^2/Delta + dtheta^2) + Delta sin^2 theta dphi^2 ,   Q = Delta - a^2 sin^2 theta,
    V   = 1 - 2 M r / Sigma ,     psi = -2 M a cos theta / Sigma ,
    Delta = r^2 - 2 M r + a^2 ,   Sigma = r^2 + a^2 cos^2 theta ,

and h is Riemannian only outside the ergosphere (V > 0).  Its harmonic coordinates are known in
closed form (scripts/kerr_fluxes.py): with u = r - M, beta = sqrt(M^2 - a^2),
chi(u) = (a / 2 beta) ln((u + beta)/(u - beta)),

    z = u cos theta ,    x + i y = A(u) sin theta e^{i phi} ,    A(u) = u cos chi + a sin chi .

This is the UNTWISTED chart w0 (no phi shift), the one an axisymmetric network without twist
components can represent; it has zero rotation flux.  For a = 0 it is the paper's spherical chart
rho = r - M.  The chart point x is mapped back to (u, theta) by solving
z^2/u^2 + varpi^2/A(u)^2 = 1 for u (Newton), with an implicit-function JVP so that the fields can
be differentiated to any order (the Robin source needs third derivatives of h).

Everything here is in CHART units: to put the inner sphere at physical radius rho_phys with the
chart's rho_in = 1, pass M = M_phys / rho_phys and a = a_phys / rho_phys (the system is scale
covariant).  Verified in tests/test_kerr.py: the residuals of the stationary system, the harmonic
gauge, the static limit a = 0 and the Ernst potential.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .geometry import SFields, christoffel

I3 = jnp.eye(3)
EZ = jnp.array([0.0, 0.0, 1.0])


class Kerr:
    """The Kerr solution of mass M and spin parameter a (J = M a), chart units."""

    def __init__(self, M: float, a: float, newton_iters: int = 40):
        M, a = float(M), float(a)
        if not (M > 0.0 and abs(a) < M):
            raise ValueError(f"need M > 0 and |a| < M (sub-extremal Kerr), got M={M}, a={a}")
        self.M, self.a = M, a
        self.beta = math.sqrt(M * M - a * a)
        self.iters = int(newton_iters)
        self.u_of = self._make_u_of()

    # ------------------------------------------------------------ the radial chart function
    def chi(self, u):
        if self.a == 0.0:
            return jnp.zeros_like(u)
        b = self.beta
        return (self.a / (2.0 * b)) * jnp.log((u + b) / (u - b))

    def A(self, u):
        c = self.chi(u)
        return u * jnp.cos(c) + self.a * jnp.sin(c)

    def A_prime(self, u):
        c = self.chi(u)
        dc = -self.a / (u * u - self.beta ** 2)
        return jnp.cos(c) - u * jnp.sin(c) * dc + self.a * jnp.cos(c) * dc

    def _make_u_of(self):
        A, Ap, beta = self.A, self.A_prime, self.beta
        iters = self.iters

        def F(u, w, z):
            return z * z / (u * u) + w * w / A(u) ** 2 - 1.0

        def F_u(u, w, z):
            return -2.0 * z * z / u ** 3 - 2.0 * w * w * Ap(u) / A(u) ** 3

        @jax.custom_jvp
        def u_of(w, z):
            u0 = jnp.sqrt(w * w + z * z)

            def step(_, u):
                un = u - F(u, w, z) / F_u(u, w, z)
                return jnp.maximum(un, beta + 1e-9 * (1.0 + beta))   # stay outside the horizon

            return jax.lax.fori_loop(0, iters, step, u0)

        @u_of.defjvp
        def _jvp(primals, tangents):
            w, z = primals
            dw, dz = tangents
            u = u_of(w, z)
            Fw = 2.0 * w / A(u) ** 2
            Fz = 2.0 * z / (u * u)
            return u, -(Fw * dw + Fz * dz) / F_u(u, w, z)

        return u_of

    # ------------------------------------------------------------------- the fields
    def bl(self, x):
        """(u, cos theta, sin theta) at the chart point x (one point, shape (3,))."""
        w = jnp.sqrt(x[0] ** 2 + x[1] ** 2)
        z = x[2]
        u = self.u_of(w, z)
        return u, z / u, w / self.A(u)

    def V_psi(self, x):
        u, c, _ = self.bl(x)
        r = u + self.M
        Sig = r * r + self.a ** 2 * c * c
        return 1.0 - 2.0 * self.M * r / Sig, -2.0 * self.M * self.a * c / Sig

    def h(self, x):
        """The quotient metric in the chart's Cartesian components."""
        M, a = self.M, self.a
        w = jnp.sqrt(x[0] ** 2 + x[1] ** 2)
        u, c, s = self.bl(x)
        A, Ap = self.A(u), self.A_prime(u)
        Dl = u * u - self.beta ** 2                       # Boyer-Lindquist Delta
        Q = Dl - a * a * s * s
        # (varpi, z) as functions of (u, theta): J = [[A' s, A c], [c, -u s]]
        det = -u * s * s * Ap - A * c * c
        Ji = jnp.array([[-u * s, -A * c], [-c, Ap * s]]) / det      # d(u, theta)/d(varpi, z)
        G2 = Ji.T @ jnp.diag(jnp.array([Q / Dl, Q])) @ Ji          # metric in (varpi, z)
        e = jnp.array([x[0], x[1], 0.0]) / w
        hpp = Dl * s * s / (w * w)                                  # h_phiphi / varpi^2
        P = I3 - jnp.outer(e, e) - jnp.outer(EZ, EZ)
        return (G2[0, 0] * jnp.outer(e, e) + G2[0, 1] * (jnp.outer(e, EZ) + jnp.outer(EZ, e))
                + G2[1, 1] * jnp.outer(EZ, EZ) + hpp * P)

    def fields(self, x):
        V, psi = self.V_psi(x)
        return SFields(self.h(x), christoffel(self.h, x), V, psi)

    def ergo_margin(self, rho: float, n: int = 181) -> float:
        """min V on the chart sphere of radius rho (must be > 0: outside the ergosphere)."""
        th = jnp.linspace(1e-3, math.pi - 1e-3, n)
        xs = jnp.stack([rho * jnp.sin(th), 0.0 * th, rho * jnp.cos(th)], -1)
        return float(jnp.min(jax.vmap(lambda y: self.V_psi(y)[0])(xs)))


def kerr_fields(M: float, a: float):
    """x (3,) -> SFields of Kerr in the untwisted harmonic chart (see Kerr)."""
    return Kerr(M, a).fields

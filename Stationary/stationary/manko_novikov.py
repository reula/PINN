"""The Manko-Novikov solution (quadrupole member): Kerr with an extra mass quadrupole.

Stationary axisymmetric vacuum in Weyl-Papapetrou form,

    g = -f (dt - w dphi)^2 + f^-1 [ e^{2 gamma} (drho^2 + dz^2) + rho^2 dphi^2 ] ,

so in this code's variables (g = -V(dt + omega)^2 + h/V):

    V = f = Re E ,   psi = Im E ,   h = e^{2 gamma} (drho^2 + dz^2) + rho^2 dphi^2 .

h has exactly the form of the static Weyl family (stationary/weyl.py), so the Weyl chart with the
"cylindrical" gauge source carries over unchanged: no coordinate change is needed.

Ernst potential (Manko & Novikov 1992, the l = 2 case; also Gair, Li & Mandel 2008), in prolate
spheroidal coordinates rho = k sqrt((x^2-1)(1-y^2)), z = k x y:

    E = e^{2 chi} (X - Y) / (X + Y),   X = x(1 + ab) + i y(b - a),   Y = (1 - ia)(1 - ib),
    chi = beta P2(xy/R) / R^3,          R = sqrt(x^2 + y^2 - 1),
    a = -alpha exp(-2 beta (-1 + sum_{l=0}^{2} (x - y) P_l / R^{l+1})),
    b =  alpha exp( 2 beta ( 1 + sum_{l=0}^{2} (-1)^{3-l} (x + y) P_l / R^{l+1})),
    k = M (1 - alpha^2)/(1 + alpha^2),   alpha = (-1 + sqrt(1 - chi_s^2))/chi_s,   chi_s = a_K/M.

beta = 0 is Kerr (mass M, spin a_K); alpha = 0 is the static Schwarzschild + Weyl-quadrupole
(Erez-Rosen-type) solution.  These formulas are quoted from memory of the literature: they are
CHECKED, not trusted -- `ernst_residual` evaluates the Ernst equation, and tests/
scripts/check_manko_novikov.py verifies it to round-off, the Kerr limit and the full residual system.

gamma satisfies Ernst's first-order equations

    gamma_rho = rho/(4 f^2) (|E_rho|^2 - |E_z|^2),     gamma_z = rho/(2 f^2) Re(E_rho conj E_z),

and is available two ways.  `gamma_quad` integrates them along the radial ray from infinity
(gamma -> 0), as weyl.k_of does for the static k (to which this reduces for E = e^{2U}); the path
stays at radius >= the target's, so a target outside the inner sphere never sees the horizon rod.
`gamma` is the closed form of the literature (same sources, also quoted from memory and CHECKED):

    2 gamma = ln[ A / ((x^2 - y^2)(1 - alpha^2)^2) ] + 3 beta^2 (P3^2 - P2^2)/R^6
              + 2 beta ( -2 + sum_{l=0}^{2} (x - y + (-1)^{2-l} (x + y)) P_l / R^{l+1} ),
    A = (x^2 - 1)(1 + ab)^2 - (1 - y^2)(b - a)^2.

The two agree to round-off (3e-16 at beta = 1, 0, -0.7 and at alpha = 0; tests/test_manko_novikov.py),
and the closed form's own derivatives satisfy the first-order equations (check_manko_novikov.py, 3).
The fields use the closed form since 2026-12-09: the quadrature inside the metric made every
derivative of the exact boundary data cost n_quad evaluations (2 s per training step on mn_b1).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .geometry import SFields, christoffel

jax.config.update("jax_enable_x64", True)


def _P(l, t):
    return [jnp.ones_like(t), t, 0.5 * (3 * t * t - 1)][l]


class MankoNovikov:
    def __init__(self, M: float, a: float, beta: float, n_quad: int = 200):
        if not abs(a) < M:
            raise ValueError("needs |a| < M")
        self.M, self.a, self.beta = float(M), float(a), float(beta)
        cs = self.a / self.M
        self.alpha = 0.0 if cs == 0 else (-1.0 + np.sqrt(1.0 - cs * cs)) / cs
        al2 = self.alpha ** 2
        self.k = self.M * (1 - al2) / (1 + al2)
        u, w = np.polynomial.legendre.leggauss(int(n_quad))
        self._u, self._w = jnp.asarray(0.5 * (u + 1)), jnp.asarray(0.5 * w)

    # ------------------------------------------------------------------ Ernst potential
    def ernst(self, rho, z):
        return self.ernst2(rho ** 2, z)

    def ernst2(self, rho2, z):
        """E as a function of rho^2 and z: analytic through the axis rho^2 = 0 (`match`)."""
        k, al, be = self.k, self.alpha, self.beta
        Rp = jnp.sqrt(rho2 + (z + k) ** 2)
        Rm = jnp.sqrt(rho2 + (z - k) ** 2)
        x = (Rp + Rm) / (2 * k)
        y = (Rp - Rm) / (2 * k)
        R = jnp.sqrt(x * x + y * y - 1)
        t = x * y / R
        chi = be * _P(2, t) / R ** 3
        sa = sum((x - y) * _P(l, t) / R ** (l + 1) for l in range(3))
        sb = sum((-1) ** (3 - l) * (x + y) * _P(l, t) / R ** (l + 1) for l in range(3))
        A = -al * jnp.exp(-2 * be * (-1 + sa))
        B = al * jnp.exp(2 * be * (1 + sb))
        X = x * (1 + A * B) + 1j * y * (B - A)
        Y = (1 - 1j * A) * (1 - 1j * B)
        return jnp.exp(2 * chi) * (X - Y) / (X + Y)

    def _dE(self, rho, z):
        re = lambda r, zz: jnp.real(self.ernst(r, zz))
        im = lambda r, zz: jnp.imag(self.ernst(r, zz))
        Er = jax.grad(re, 0)(rho, z) + 1j * jax.grad(im, 0)(rho, z)
        Ez = jax.grad(re, 1)(rho, z) + 1j * jax.grad(im, 1)(rho, z)
        return Er, Ez

    def ernst_residual(self, rho, z):
        """Re(E) Lap E - grad E . grad E (flat cylindrical Laplacian), and its scale."""
        E = self.ernst(rho, z)
        Er, Ez = self._dE(rho, z)
        d2 = lambda i: (jax.grad(lambda r, zz: jnp.real(self._dE(r, zz)[i]), i)(rho, z)
                        + 1j * jax.grad(lambda r, zz: jnp.imag(self._dE(r, zz)[i]), i)(rho, z))
        lap = d2(0) + d2(1) + Er / rho
        res = jnp.real(E) * lap - (Er * Er + Ez * Ez)
        return res, jnp.abs(jnp.real(E) * lap) + jnp.abs(Er * Er + Ez * Ez)

    # ------------------------------------------------------------------ gamma
    def _gamma_rho(self, rho, z):
        E = self.ernst(rho, z)
        Er, Ez = self._dE(rho, z)
        f = jnp.real(E)
        return rho / (4 * f * f) * (jnp.abs(Er) ** 2 - jnp.abs(Ez) ** 2)

    def gamma_rho_formula(self, rho, z):
        return self._gamma_rho(rho, z)

    def gamma_z_formula(self, rho, z):
        E = self.ernst(rho, z)
        Er, Ez = self._dE(rho, z)
        f = jnp.real(E)
        return rho / (2 * f * f) * jnp.real(Er * jnp.conj(Ez))

    def gamma(self, rho, z):
        """gamma in closed form (module docstring); `gamma_quad` is the independent quadrature."""
        return self.gamma2(rho ** 2, z)

    def gamma2(self, rho2, z):
        k, al, be = self.k, self.alpha, self.beta
        Rp = jnp.sqrt(rho2 + (z + k) ** 2)
        Rm = jnp.sqrt(rho2 + (z - k) ** 2)
        x = (Rp + Rm) / (2 * k)
        y = (Rp - Rm) / (2 * k)
        R = jnp.sqrt(x * x + y * y - 1)
        t = x * y / R
        P = [_P(l, t) for l in range(3)]
        P3 = 0.5 * (5 * t ** 3 - 3 * t)
        sa = sum((x - y) * P[l] / R ** (l + 1) for l in range(3))
        sb = sum((-1) ** (3 - l) * (x + y) * P[l] / R ** (l + 1) for l in range(3))
        A_ = -al * jnp.exp(-2 * be * (-1 + sa))
        B_ = al * jnp.exp(2 * be * (1 + sb))
        A = (x * x - 1) * (1 + A_ * B_) ** 2 - (1 - y * y) * (B_ - A_) ** 2
        s = sum((x - y + (-1) ** (2 - l) * (x + y)) * P[l] / R ** (l + 1) for l in range(3))
        return (0.5 * jnp.log(A / ((x * x - y * y) * (1 - al * al) ** 2))
                + 1.5 * be ** 2 * (P3 ** 2 - P[2] ** 2) / R ** 6 + be * (-2 + s))

    def gamma_quad(self, rho, z):
        """gamma by quadrature along the RADIAL ray through (rho, z), from infinity.

        d gamma/dr = sin(th) gamma_rho + cos(th) gamma_z; both carry a factor rho, so the integrand
        vanishes on the axis and gamma = 0 there exactly (elementary flatness, beyond the rod),
        and it is smooth on the scale r.  (A z = const path from infinity has structure on the
        scale of rho near the axis and lost 1e-2 there at 200 nodes.)  s = 1/r maps the ray
        to [0, 1/r0]; the integrand falls like s, as in weyl.k_of.
        """
        r0 = jnp.sqrt(rho * rho + z * z)
        st, ct = rho / r0, z / r0
        smax = 1.0 / r0
        s = smax * self._u
        def dg(r):
            return st * self._gamma_rho(r * st, r * ct) + ct * self.gamma_z_formula(r * st, r * ct)
        g = jax.vmap(dg)(1.0 / s)
        return -jnp.sum(self._w * smax * g / s ** 2)

    # ------------------------------------------------------------------ the code's fields
    def h(self, x):
        rho2 = x[0] ** 2 + x[1] ** 2
        rho = jnp.sqrt(rho2)
        A = jnp.exp(2.0 * self.gamma(rho, x[2]))
        inv = 1.0 / rho2
        hxx = A * x[0] ** 2 * inv + x[1] ** 2 * inv
        hyy = A * x[1] ** 2 * inv + x[0] ** 2 * inv
        hxy = (A - 1.0) * x[0] * x[1] * inv
        zero = jnp.zeros_like(hxx)
        return jnp.array([[hxx, hxy, zero], [hxy, hyy, zero], [zero, zero, A]])

    def V_psi(self, x):
        E = self.ernst(jnp.sqrt(x[0] ** 2 + x[1] ** 2), x[2])
        return jnp.real(E), jnp.imag(E)

    def fields(self, x):
        V, psi = self.V_psi(x)
        return SFields(self.h(x), christoffel(self.h, x), V, psi)

    # ------------------------------------------------------------------ chart-independent grading
    def match(self, V, psi, rho2, z, iters: int = 30):
        """The Weyl-Papapetrou point (rho^2, z) at which this solution has E = V + i psi.

        Newton from the guess (rho2, z), in the variables (rho^2, z): E is analytic in rho^2 and
        the map (rho^2, z) -> (V, psi) is regular on the axis, where (rho, z) -> (V, psi) is not
        (psi is extremal there at fixed V; for Kerr rho^2 ~ 1 - cos^2 theta).  The result may
        have rho^2 slightly negative for a candidate whose psi exceeds the exact axis value;
        `invariants2` is analytic there too.  V and psi are scalars of the 4-geometry (norm and
        twist potential of the Killing field), so the matched point is the same physical point
        in ANY chart: what Boyer-Lindquist r - i a cos(theta) = 2M/(1 - E) is for Kerr.
        """
        def F(u):
            E = self.ernst2(u[0], u[1])
            return jnp.array([jnp.real(E) - V, jnp.imag(E) - psi])

        def step(u, _):
            return u - jnp.linalg.solve(jax.jacfwd(F)(u), F(u)), None

        u, _ = jax.lax.scan(step, jnp.array([rho2, z]), None, length=iters)
        return u[0], u[1]

    def invariants2(self, rho2, z):
        """(|dV|^2, |dpsi|^2, dV.dpsi) in h, and h(d_phi, d_phi) = rho^2, at (rho^2, z).

        With V, psi as coordinates of the half-plane these are all the components of an
        axisymmetric h: a chart-independent description of the 3-metric.  Written in rho^2
        (grad f . grad g = e^{-2 gamma}(4 rho^2 f_s g_s + f_z g_z), s = rho^2), analytic through
        the axis.
        """
        re = lambda s, zz: jnp.real(self.ernst2(s, zz))
        im = lambda s, zz: jnp.imag(self.ernst2(s, zz))
        Vs, Vz = jax.grad(re, 0)(rho2, z), jax.grad(re, 1)(rho2, z)
        Ps, Pz = jax.grad(im, 0)(rho2, z), jax.grad(im, 1)(rho2, z)
        e = jnp.exp(-2.0 * self.gamma2(rho2, z))
        return jnp.array([e * (4 * rho2 * Vs * Vs + Vz * Vz), e * (4 * rho2 * Ps * Ps + Pz * Pz),
                          e * (4 * rho2 * Vs * Ps + Vz * Pz), rho2])

    def min_V(self, radius, n=181):
        """min V on the chart sphere (it must stay > 0: the inner sphere outside the ergoregion)."""
        th = np.linspace(1e-3, np.pi - 1e-3, n)
        return float(np.min([self.V_psi(jnp.array([radius * np.sin(t), 0.0, radius * np.cos(t)]))[0]
                             for t in th]))


def mn_fields(M, a, beta, n_quad=200):
    return MankoNovikov(M, a, beta, n_quad).fields

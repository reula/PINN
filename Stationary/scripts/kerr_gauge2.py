"""Kerr in the weighted gauge div(a grad x^i) = 0 with a = |E|^2/V^2 = 1 + psi^2/V^2, and its weak-field limit.

    python scripts/kerr_gauge2.py [--a 0.6] [--rin 2.5]        (needs sympy, not in .venv)

1. Weak field: E - 1 = -2M/R_c with R_c = sqrt(x^2 + y^2 + (z - i a)^2), x + i y = sqrt(r^2 + a^2) sin th e^{i phi},
   z = r cos th (a point mass at the complex position i a z^: Appell's potential), checked at points.
2. The operator does not separate in Boyer-Lindquist (r, theta), so the coordinates are computed: x^i = x0^i + xi^i,
   x0 the untwisted h-harmonic chart (z0 = (r - M) cos th, x0 + i y0 = (u cos chi + a sin chi) sin th e^{i phi}).
   P x0 is evaluated as the (a - 1) part only (the a = 1 part vanishes identically), to avoid cancellation.
   a. the leading term far away, xi = -J^2 grad(sin^2 th / rho^2), checked against the exact operator;
   b. xi with xi = 0 on r = rin (one choice of chart) by spectral least squares: t = rin/r, basis t T_k(2t - 1) times
      P_l(cos th) (z) or sin th P_l'(cos th) (x), odd l.
2026-12-08, Paper/NOTES.md.
"""
import argparse
import numpy as np, sympy as sp
from numpy.polynomial import legendre as Lg, chebyshev as Ch

ap = argparse.ArgumentParser(); ap.add_argument("--a", type=float, default=0.6); ap.add_argument("--rin", type=float, default=2.5)
A_ = ap.parse_args()
Mv, av, rin = 1.0, A_.a, A_.rin
J = Mv*av

r, th = sp.symbols("r theta", positive=True)
s, c = sp.sin(th), sp.cos(th)
M, a = sp.Rational(1), sp.Rational(str(av))
Dl = r**2 - 2*M*r + a**2; Sg = r**2 + a**2*c**2
V = 1 - 2*M*r/Sg; psi = -2*M*a*c/Sg; Q = Dl - a**2*s**2
w1 = (2*M*a*c/(Sg - 2*M*r))**2                               # a - 1 = psi^2/V^2
w = 1 + w1
beta = sp.sqrt(M**2 - a**2); u = r - M
chi = a/(2*beta)*sp.log((u + beta)/(u - beta))
z0 = u*c
R0 = (u*sp.cos(chi) + a*sp.sin(chi))*s
def P(f, m, wt=w):
    return sp.diff(wt*Dl*sp.diff(f, r), r) + sp.diff(wt*s*sp.diff(f, th), th)/s - m*m*wt*Q/(Dl*s**2)*f

# ---- 1. weak field: the Appell potential
pt = {r: sp.Rational(37, 10), th: sp.Rational(7, 10)}
Rc = sp.sqrt((r**2 + a**2)*s**2 + (r*c - sp.I*a)**2)
print("1. E - 1 + 2M/R_c at a point:", abs(sp.N((V + sp.I*psi - 1 + 2*M/Rc).subs(pt), 30)))
print("   P_1 z0, P_1 R0 (a = 1 operator, must vanish):",
      abs(sp.N(P(z0, 0, 1).subs(pt), 30)), abs(sp.N(P(R0, 1, 1).subs(pt), 30)))

# ---- 2a. the leading term against the exact operator
Sz, SR = -P(z0, 0, w1), -P(R0, 1, w1)                        # sources: P xi = -P x0 = -(a-1 part)
rho = r - M
lz, lR = 4*J**2*s**2*c/rho**3, -2*J**2*s*sp.cos(2*th)/rho**3
Pz, PR = P(lz, 0), P(lR, 1)
print("2a. |P(x0 + xi_lead)| / |P x0| at theta = 0.7 (falls with r if the leading term is right)")
for rv in (10, 20, 40, 80, 160):
    q = {r: rv, th: sp.Rational(7, 10)}
    ez = abs(sp.N((Pz - Sz).subs(q), 40)/sp.N(Sz.subs(q), 40)); eR = abs(sp.N((PR - SR).subs(q), 40)/sp.N(SR.subs(q), 40))
    print(f"    r = {rv:4d}   z: {float(ez):.3e}   x: {float(eR):.3e}")

# ---- 2b. the numerical chart
lam = lambda e: sp.lambdify((r, th), e, "numpy")
cA, cB, cC, cD = lam(w*Dl), lam(sp.diff(w*Dl, r)), lam(w), lam(w*c/s + sp.diff(w, th))
cE = lam(-w*Q/(Dl*s**2))
src = {0: lam(Sz), 1: lam(SR)}
wfun = lam(w)

def radial(t, K):                                           # t T_k(2t-1) and r-derivatives
    out = []
    for k in range(K):
        ck = np.zeros(k + 1); ck[k] = 1
        T, T1, T2 = Ch.chebval(2*t - 1, ck), 2*Ch.chebval(2*t - 1, Ch.chebder(ck)), 4*Ch.chebval(2*t - 1, Ch.chebder(ck, 2))
        g, g1, g2 = t*T, T + t*T1, 2*T1 + t*T2
        out.append((g, -(t**2/rin)*g1, (t**2/rin)**2*g2 + (2*t**3/rin**2)*g1))
    return out
def angular(mu, m, L):
    sn = np.sqrt(1 - mu**2); out = []
    for l in range(1, 2*L, 2):
        cl = np.zeros(l + 1); cl[l] = 1
        if m == 0:
            p, p1, p2 = Lg.legval(mu, cl), Lg.legval(mu, Lg.legder(cl)), Lg.legval(mu, Lg.legder(cl, 2))
            out.append((p, -sn*p1, sn**2*p2 - mu*p1))
        else:
            p, p1, p2 = Lg.legval(mu, Lg.legder(cl)), Lg.legval(mu, Lg.legder(cl, 2)), Lg.legval(mu, Lg.legder(cl, 3))
            out.append((sn*p, mu*p - sn**2*p1, -sn*p - 3*sn*mu*p1 + sn**3*p2))
    return out

def solve(m, K, L):
    nt, nm = 3*K, 3*L
    t = 0.5*(np.cos(np.pi*(np.arange(nt) + 0.5)/nt) + 1)
    mu, _ = Lg.leggauss(2*nm); mu = mu[mu > 0]
    T, MU = np.meshgrid(t, mu, indexing="ij"); T, MU = T.ravel(), MU.ravel()
    rr, tt = rin/T, np.arccos(MU)
    rad, ang = radial(T, K), angular(MU, m, L)
    Amat = np.stack([cA(rr, tt)*g2*p + cB(rr, tt)*g1*p + cC(rr, tt)*g*ptt + cD(rr, tt)*g*pt + (m*m)*cE(rr, tt)*g*p
                     for (g, g1, g2) in rad for (p, pt, ptt) in ang], 1)
    b = src[m](rr, tt)
    sc = rr                                                  # rows of the decaying modes are then O(1)
    Bc = np.stack([g*p for (g, _, _) in radial(np.ones_like(mu), K) for (p, _, _) in angular(mu, m, L)], 1)
    big = 1e2*np.abs(Amat*sc[:, None]).max()
    with np.errstate(all="ignore"):
        co, *_ = np.linalg.lstsq(np.vstack([Amat*sc[:, None], big*Bc]), np.concatenate([b*sc, 0*mu]), rcond=None)
        res = np.abs((Amat@co - b)*sc).max()/np.abs(b*sc).max()
    def xi(rv, thv):
        tv, mv = rin/np.atleast_1d(rv), np.cos(np.atleast_1d(thv))
        with np.errstate(all="ignore"):
            return np.stack([g*p for (g, _, _) in radial(tv, K) for (p, _, _) in angular(mv, m, L)], 1)@co
    return xi, res

ths = np.linspace(0.02, np.pi - 0.02, 181)
radii = (2.5, 3.0, 4.0, 6.0, 10.0, 20.0, 50.0, 200.0)
sol = {}
for (K, L) in ((20, 9), (28, 13)):
    xz, res_z = solve(0, K, L); xR, res_R = solve(1, K, L); sol[(K, L)] = (xz, xR)
    print(f"2b. K = {K}, L = {L}: relative PDE residual z: {res_z:.1e}, x: {res_R:.1e}")
(xz1, xR1), (xz, xR) = sol[(20, 9)], sol[(28, 13)]
print(f"    Kerr M = {Mv}, a = {av}, chart fixed by xi = 0 on r = {rin}")
print("     r    a (pole)   max|xi_z|   max|xi_x|   change with resolution   max|xi|/rho   leading (J^2/rho^3) z, x")
for rv in radii:
    rv_ = np.full_like(ths, rv); rh = rv - Mv
    vz, vR = xz(rv_, ths), xR(rv_, ths)
    dz = max(np.abs(vz - xz1(rv_, ths)).max(), np.abs(vR - xR1(rv_, ths)).max())
    az = np.abs(4*J**2*np.sin(ths)**2*np.cos(ths)/rh**3).max(); aR = np.abs(2*J**2*np.sin(ths)*np.cos(2*ths)/rh**3).max()
    print(f"{rv:7.1f}   {float(wfun(rv, 1e-3)):.4f}    {np.abs(vz).max():.3e}   {np.abs(vR).max():.3e}   {dz:.1e}"
          f"                  {max(np.abs(vz).max(), np.abs(vR).max())/rh:.1e}       {az:.2e}  {aR:.2e}")
# the decaying l = 1 homogeneous part that xi = 0 on rin brings in: xi_z -> cz cos th / rho^2, xi_x -> cx sin th / rho^2
rv = 200.0; rh = rv - Mv
cz = float(xz(np.array([rv]), np.array([1e-3]))[0])*rh**2; cx = float(xR(np.array([rv]), np.array([np.pi/2]))[0])*rh**2
print(f"    far field: xi_z ~ {cz:+.4f} cos th / rho^2, xi_x ~ {cx:+.4f} sin th / rho^2 (homogeneous l = 1, fixed by the inner condition)")

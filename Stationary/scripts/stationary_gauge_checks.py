#!/usr/bin/env python
"""Checks for the stationary equations in the weighted gauge div(a grad x^i) = 0 (needs sympy, not in .venv).

    python scripts/stationary_gauge_checks.py

Kerr: the Ricci equation of h; the two weights a = V^-2 (F = (|E|^2-1)/2 and psi in the kernel) and
a = |E|^2/V^2 (G = ln|E| in the kernel, reduces to the harmonic gauge when psi = 0).  Schwarzschild: the
coordinates of the gauge a = V^-2 are (r - 3M) n.  2026-12-08, Paper/NOTES.md, Paper/notes/kerr_fluxes."""
import sympy as sp
r, th, ph = sp.symbols("r theta phi", real=True)
M, a = sp.symbols("M a", positive=True)
X = (r, th, ph)

def ricci(g):
    gi = g.inv()
    G = [[[sum(gi[i, l]*(sp.diff(g[l, j], X[k]) + sp.diff(g[l, k], X[j]) - sp.diff(g[j, k], X[l])) for l in range(3))/2
           for k in range(3)] for j in range(3)] for i in range(3)]
    R = sp.zeros(3, 3)
    for j in range(3):
        for k in range(3):
            R[j, k] = sum(sp.diff(G[i][j][k], X[i]) - sp.diff(G[i][j][i], X[k])
                          + sum(G[i][i][l]*G[l][j][k] - G[i][k][l]*G[l][j][i] for l in range(3)) for i in range(3))
    return R, gi

# 1. Kerr: R_ab(h) = (dV dV + dpsi dpsi)/(2 V^2)
s, c = sp.sin(th), sp.cos(th)
Dl = r**2 - 2*M*r + a**2; Sg = r**2 + a**2*c**2
V = 1 - 2*M*r/Sg; psi = -2*M*a*c/Sg; Q = Dl - a**2*s**2
h = sp.diag(Q/Dl, Q, Dl*s**2)
R, hi = ricci(h)
num = {M: 1, a: sp.Rational(3, 5), r: sp.Rational(37, 10), th: sp.Rational(9, 10)}
err = 0
for i in range(2):
    for j in range(2):
        T = (sp.diff(V, X[i])*sp.diff(V, X[j]) + sp.diff(psi, X[i])*sp.diff(psi, X[j]))/(2*V**2)
        err = max(err, abs(sp.N((R[i, j] - T).subs(num), 30)))
err = max(err, abs(sp.N(R[2, 2].subs(num), 30)))
print("Kerr: max |R_ab(h) - (dV dV + dpsi dpsi)/(2V^2)| =", err)

# 2. weights: a1 = V^-2 with F = (|E|^2 - 1)/2, a2 = |E|^2/V^2 with G = ln|E|
def Lw(w, f, hh=h):
    hinv = hh.inv(); sq = sp.sqrt(hh.det())
    return sum(sp.diff(sq*w*hinv[i, i]*sp.diff(f, X[i]), X[i]) for i in range(3))/sq
E2 = V**2 + psi**2
for name, w, f in (("a = V^-2,       F = (|E|^2-1)/2", V**-2, (E2 - 1)/2), ("a = V^-2,       psi", V**-2, psi),
                   ("a = |E|^2/V^2, G = ln|E|", E2/V**2, sp.log(E2)/2), ("a = |E|^2/V^2, psi (not zero)", E2/V**2, psi)):
    print(f"Kerr: div(a grad f), {name}: {abs(sp.N(Lw(w, f).subs(num), 25)):.2e}")

# 3. Schwarzschild in the gauge a = V^-2: x^i = (r - 3M) n^i
Vs = 1 - 2*M/r; hs = sp.diag(1, r*(r - 2*M), r*(r - 2*M)*s**2)
print("Schwarzschild: div(V^-2 grad [(r-3M) cos th]) =", sp.simplify(Lw(Vs**-2, (r - 3*M)*c, hs)),
      "   div(grad [(r-M) cos th]) =", sp.simplify(Lw(1, (r - M)*c, hs)))

# 4. Hansen's potentials (the Geroch-Hansen multipole recipe lives on the same h):
#    phi_M = (|E|^2 - 1)/(4V), phi_J = psi/(2V), phi_K = (|E|^2 + 1)/(4V);  Lap phi = 2 R phi,
#    R_ab = 2 (dphi_M dphi_M + dphi_J dphi_J - dphi_K dphi_K)
Rs = sum(hi[i, i]*R[i, i] for i in range(3))
pots = {"phi_M": (E2 - 1)/(4*V), "phi_J": psi/(2*V), "phi_K": (E2 + 1)/(4*V)}
for name, f in pots.items():
    print(f"Kerr: Lap {name} - 2 R {name} = {abs(sp.N((Lw(1, f) - 2*Rs*f).subs(num), 25)):.2e}")
err = 0
for i in range(2):
    for j in range(2):
        d = lambda f: sp.diff(f, X[i])*sp.diff(f, X[j])
        err = max(err, abs(sp.N((R[i, j] - 2*(d(pots["phi_M"]) + d(pots["phi_J"]) - d(pots["phi_K"]))).subs(num), 25)))
print(f"Kerr: max |R_ab - 2(dphi_M dphi_M + dphi_J dphi_J - dphi_K dphi_K)| = {err:.2e}")

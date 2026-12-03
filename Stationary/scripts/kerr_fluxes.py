#!/usr/bin/env python
"""Kerr in the quotient formalism g = -V (dt + omega)^2 + h / V: harmonic coordinates of h, the
centre-of-mass flux D, the mass flux and its volume term, and the rotation flux F_R.  Checks by sympy
(identities at a point) and by quadrature (fluxes on the surfaces r = const).

    python scripts/kerr_fluxes.py      (needs sympy and scipy; sympy is NOT in Stationary/.venv)

2026-12-02, Paper/NOTES.md "Kerr: centre of mass, mass flux and rotation flux".  Not a network run:
preparation for the stationary extension."""
import numpy as np, sympy as sp
from scipy import integrate

r, th, ph = sp.symbols("r theta phi", real=True)
M, a = sp.symbols("M a", positive=True)
s, c = sp.sin(th), sp.cos(th)
Dl = r**2 - 2*M*r + a**2                      # Delta
Sg = r**2 + a**2*c**2                         # Sigma
V = 1 - 2*M*r/Sg
psi = -2*M*a*c/Sg                             # Ernst potential E = V + i psi = 1 - 2M/(r - i a cos th)
U = sp.log(V)/2
Q = Dl - a**2*s**2                            # = Sigma V; h = Q (dr^2/Delta + dth^2) + Delta sin^2 dphi^2

def lap(f):                                   # Laplacian of h
    return (sp.diff(Dl*sp.diff(f, r), r) + sp.diff(s*sp.diff(f, th), th)/s
            + (1/s**2 - a**2/Dl)*sp.diff(f, ph, 2))/Q
def grad2(f, g):
    return (Dl*sp.diff(f, r)*sp.diff(g, r) + sp.diff(f, th)*sp.diff(g, th))/Q

beta = sp.sqrt(M**2 - a**2)
u = r - M
chi = a/(2*beta)*sp.log((u + beta)/(u - beta))          # d chi/dr = -a/Delta
z = u*c
w1 = (u - sp.I*a)*s*sp.exp(sp.I*(ph + chi))              # the usual harmonic coordinates (twisted azimuth)
w2 = (u + sp.I*a)*s*sp.exp(sp.I*(ph - chi))
w0 = (u*sp.cos(chi) + a*sp.sin(chi))*s*sp.exp(sp.I*ph)   # = (w1 + w2)/2: azimuth = Boyer-Lindquist phi

num = {M: 1.0, a: 0.6, r: 3.7, th: 0.9, ph: 0.4}
ev = lambda e: complex(sp.N(e.subs(num), 30))
print("identities at a point (should be 0):")
print("  Lap z                         ", abs(ev(lap(z))))
print("  Lap w1, w2, w0                ", abs(ev(lap(w1))), abs(ev(lap(w2))), abs(ev(lap(w0))))
print("  Lap U + |grad psi|^2/(2V^2)   ", abs(ev(lap(U) + grad2(psi, psi)/(2*V**2))))
print("  Lap psi - 2 grad V.grad psi/V ", abs(ev(lap(psi) - 2*grad2(V, psi)/V)))
print("  Lap V - (|dV|^2-|dpsi|^2)/V   ", abs(ev(lap(V) - (grad2(V, V) - grad2(psi, psi))/V)))

# weighted operator L f = div(V^-2 grad f) (the Laplacian of V^-4 h, up to a factor): psi and
# F = (V^2 + psi^2 - 1)/2 are both in its kernel, since grad F / V^2 is the conserved current J2
def Lw(f):
    return (sp.diff(Dl*sp.diff(f, r)/V**2, r) + sp.diff(s*sp.diff(f, th)/V**2, th)/s)/Q
F = (V**2 + psi**2 - 1)/2
print("  div(V^-2 grad psi)            ", abs(ev(Lw(psi))))
print("  div(V^-2 grad F), F=(|E|^2-1)/2", abs(ev(Lw(F))))
print("  div(V^-2 grad U) (not zero)   ", abs(ev(Lw(U))))

Mv, av = 1.0, 0.6
sub = {M: Mv, a: av}
# on r = const: d_nu f dA_h = Delta sin(th) d_r f dth dphi
f_mass = sp.lambdify((r, th), (Dl*s*sp.diff(U, r)).subs(sub))
f_rho = sp.lambdify((r, th), ((Dl*sp.diff(psi, r)**2 + sp.diff(psi, th)**2)/(2*V**2)*s).subs(sub))  # |dpsi|^2/(2V^2) sqrt h
# the same mass as a pure surface integral: the conserved current J2 = grad V / V + psi grad psi / V^2
f_komar = sp.lambdify((r, th), (Dl*s*(sp.diff(V, r)/V + psi*sp.diff(psi, r)/V**2)/2).subs(sub))
# dipole of psi (angular momentum): oint (z d_nu psi - psi d_nu z) dA_h, not conserved (psi is not harmonic)
f_Jz = sp.lambdify((r, th), (Dl*s*(z*sp.diff(psi, r) - psi*sp.diff(z, r))).subs(sub))
f_Dz = sp.lambdify((r, th), (Dl*s*(z*sp.diff(U, r) - U*sp.diff(z, r))).subs(sub))
def rot(w):   # Im conj(w) d_nu w dA_h, phi-independent
    e = sp.im(sp.simplify((sp.conjugate(w)*sp.diff(w, r)).subs(ph, 0).subs(sub)))*Dl.subs(sub)*s
    return sp.lambdify((r, th), e)
f_r1, f_r2, f_r0 = rot(w1), rot(w2), rot(w0)
print(f"\nKerr M = {Mv}, a = {av} (J = {Mv*av}); surfaces r = const (Boyer-Lindquist), outside the ergosphere")
print("    r    mass flux/4pi   volume term/4pi   difference     D^z/4pi     F_R^z (w1)   F_R^z (w2)   F_R^z (w0)")
for rv in (2.5, 3.0, 5.0, 10.0, 30.0, 100.0):
    I = lambda f: 2*np.pi*integrate.quad(lambda t: f(rv, t), 0, np.pi, epsabs=1e-13, epsrel=1e-13)[0]
    W = 2*np.pi*integrate.dblquad(lambda t, rr: f_rho(rr, t), rv, np.inf, 0, np.pi, epsabs=1e-12, epsrel=1e-12)[0]
    mf = I(f_mass)
    print(f"{rv:6.1f}  {mf/4/np.pi:.10f}   {W/4/np.pi:.3e}        {(mf - W)/4/np.pi:.10f}  {I(f_Dz)/4/np.pi:+.1e}"
          f"   {I(f_r1)/8/np.pi:+.8f}  {I(f_r2)/8/np.pi:+.8f}  {I(f_r0)/8/np.pi:+.1e}")
print("  a M^2 / 3 =", av*Mv**2/3)
print("\n    r    surface mass (1/8pi) oint (d_nu V/V + psi d_nu psi/V^2)    psi dipole (1/8pi) oint (z d_nu psi - psi d_nu z)")
for rv in (2.5, 3.0, 5.0, 10.0, 30.0, 100.0):
    I = lambda f: 2*np.pi*integrate.quad(lambda t: f(rv, t), 0, np.pi, epsabs=1e-13, epsrel=1e-13)[0]
    print(f"{rv:6.1f}  {I(f_komar)/4/np.pi:.10f}                                        {I(f_Jz)/8/np.pi:+.8f}")

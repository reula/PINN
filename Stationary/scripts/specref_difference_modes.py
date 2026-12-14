#!/usr/bin/env python
"""What the spectral references of S2 = -1/4 disagree on, mode by mode.

    JAX_ENABLE_X64=1 .venv/bin/python scripts/specref_difference_modes.py

For `big_l20_n8k_it26`, `l20_r56` and the two stages `hs_025_n65k_w3`, `hs_025_n65k_st2_rar`, each
minus the reference `big_l20` (all in `runs/ms_s2_025_w2`): the l = 0 and l = 2 parts of h_rr, of
the tangential half trace (tr h - h_rr)/2 and of lambda on 13 spheres.  A constant tensor M added
to h shows as equal l = 0 parts of h_rr and the tangential half trace, and l = 2 parts in the ratio
-1/2 (Paper/NOTES.md, second-stage section, item 14e.16).  Prints the table; the numbers also go to
plots/specref_difference_modes.json.
"""
import os, sys, json
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stationary.evaluate import load_run
from stationary.model import point_fields
from stationary.specref import SpectralAxisym, multipole
from stationary.train import exact_asset

D = "runs/ms_s2_025_w2"
cfg = load_run(D)[0]
ex = exact_asset(cfg)
def ref(tag):
    z = np.load(f"{D}/specref_nonlinear_{tag}.npz")
    return SpectralAxisym(cfg, ex, ls=tuple(int(v) for v in z["ls"]), n_radial=int(z["n_radial"])).fields_of(jnp.asarray(z["c"]))
F = {t: ref(t) for t in ("big_l20", "big_l20_n8k_it26", "l20_r56")}
for run in ("runs/hs_025_n65k_w3", "runs/hs_025_n65k_st2_rar"):
    c, m, st = load_run(run)[:3]
    F[os.path.basename(run)] = point_fields(m, st["net"])

def comp(fields, which):
    def f(X):
        def g(x):
            Fx = fields(x); n = x / jnp.linalg.norm(x)
            if which == "lam": return Fx.lam
            hrr = n @ Fx.h @ n
            return hrr if which == "hrr" else (jnp.trace(Fx.h) - hrr) / 2
        return jax.vmap(g)(X)
    return f
radii = [1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0, 70.0, 90.0, 97.0, 100.0]
base = "big_l20"
out = {}
for name in F:
    if name == base: continue
    print(f"\n{name} - {base}:   rho | l=0: h_rr  h_tan  lam | l=2: h_rr  h_tan  lam")
    rows = []
    for r in radii:
        v = [multipole(comp(F[name], w), r, l) - multipole(comp(F[base], w), r, l) for l in (0, 2) for w in ("hrr", "htan", "lam")]
        rows.append([r] + [float(x) for x in v])
        print(f"  {r:6.1f} | " + "  ".join(f"{x:+.2e}" for x in v[:3]) + " | " + "  ".join(f"{x:+.2e}" for x in v[3:]), flush=True)
    out[name] = rows
json.dump(out, open("plots/specref_difference_modes.json", "w"))
print("exit")

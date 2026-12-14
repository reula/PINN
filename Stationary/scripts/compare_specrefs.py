#!/usr/bin/env python
"""Distance between two spectral references of the same problem, region by region.

    JAX_ENABLE_X64=1 .venv/bin/python scripts/compare_specrefs.py runs/<run> A.npz B.npz [C.npz ...]

<run> gives the problem (its config.json; no network is evaluated).  Every pair of the references
given is compared on the 4096 shell points of stationary.specref.compare: rms |dh| and |dlambda|
over the shell and per radial region.  Two references that differ only in the sample of collocation
points (specref.py --seed) measure the spread of the reference itself, which is the floor below
which a network cannot be graded against either.  Writes nothing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stationary.evaluate import load_run                  # noqa: E402
from stationary.specref import SpectralAxisym, compare    # noqa: E402
from stationary.train import exact_asset                  # noqa: E402


def load_ref(path, cfg, ex):
    z = np.load(path)
    info = json.loads(str(z["info"])) if "info" in z.files else {}
    loss = info["steps"][-1]["loss"] if info.get("steps") else float("nan")
    f = SpectralAxisym(cfg, ex, ls=tuple(int(v) for v in z["ls"]),
                       n_radial=int(z["n_radial"])).fields_of(jnp.asarray(z["c"]))
    return f, f"l <= {int(max(z['ls']))}, {int(z['n_radial'])} radial, loss {loss:.2e}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("refs", nargs="+")
    a = ap.parse_args(argv)
    cfg = load_run(a.run)[0]
    ex = exact_asset(cfg)
    refs = [(os.path.basename(p).replace("specref_nonlinear_", "").replace(".npz", ""),
             *load_ref(p, cfg, ex)) for p in a.refs]
    for name, _, what in refs:
        print(f"[refs] {name}: {what}")
    for (na, fa, _), (nb, fb, _) in itertools.combinations(refs, 2):
        cm = compare(fa, fb, ex, cfg, modes=False)
        print(f"[refs] {na} - {nb}: rms |dh| {cm['rms_dh']:.2e} (max {cm['max_dh']:.2e}), "
              f"rms |dlambda| {cm['rms_dlam']:.2e} (max {cm['max_dlam']:.2e})")
        print("[refs]   by region, dh:      " + "  ".join(f"{b['rms_dh']:.2e}" for b in cm["bins"]))
        print("[refs]   by region, dlambda: " + "  ".join(f"{b['rms_dlam']:.2e}" for b in cm["bins"]))


if __name__ == "__main__":
    main()

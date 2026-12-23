"""Can one training run use several tiles of an Intel GPU (several JAX devices)? (2026-12-23, the user: "can we
parallelize on the tiles of a GPU?")

A Clementina job with --gpus=1 sees the two tiles of one Max 1550 card as two JAX devices; sing_ax.py uses the
first. The points of a batch are independent, so the loss and its gradient can be computed half on each tile and
averaged. This probe measures what that gives, on a loss of sing_ax.py's kind (a 6 x WIDTH tanh network of 4
inputs and 16 outputs, its second derivatives in space at every point, float64, gradient in the parameters):

    one tile, N points            the reference
    one tile, N / K points        is a tile full? (if this is not about K times faster, more tiles cannot help)
    K tiles in turn, N / K each   the cost of moving the parameters and the gradient between the tiles
    K tiles at once, N / K each   Python threads, one per tile: the gain

    python tools/oneapi_multi_tile_probe.py [--n 40000] [--width 60] [--reps 20]

Prints the milliseconds per value-and-gradient of each case and whether the K-tile result equals the one-tile one.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

jax.config.update("jax_enable_x64", True)
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=40000)
ap.add_argument("--width", type=int, default=60)
ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args()

DEVS = jax.devices()
K = len(DEVS)
print(f"jax {jax.__version__}, {K} device(s): {DEVS}", flush=True)
if a.n % max(K, 1):
    raise SystemExit(f"--n {a.n} is not divisible by the {K} devices")

sizes = [4] + [a.width] * 6 + [16]
key = jax.random.PRNGKey(0)
P = []
for i in range(len(sizes) - 1):
    key, k = jax.random.split(key)
    P.append((jax.random.normal(k, (sizes[i], sizes[i + 1])) / np.sqrt(sizes[i]), jnp.zeros(sizes[i + 1])))
w0, unr = ravel_pytree(P)
key, k = jax.random.split(key)
Q = jax.random.uniform(k, (a.n, 4), minval=-1.0, maxval=1.0)


def net(P, q):
    h = q
    for W, b in P[:-1]:
        h = jnp.tanh(jnp.sum(h[:, None] * W, axis=0) + b)      # products as a sum: no small matrix-product kernels
    W, b = P[-1]
    return jnp.sum(h[:, None] * W, axis=0) + b


def loss(w, Q):
    P = unr(w)

    def one(q):
        f = lambda X: net(P, jnp.concatenate([q[:1], X]))
        v, vt = jax.jvp(lambda qq: net(P, qq), (q,), (jnp.array([1.0, 0.0, 0.0, 0.0]),))
        H = jax.jacfwd(jax.jacfwd(f))(q[1:])                   # (16, 3, 3)
        return jnp.sum((vt - jnp.trace(H, axis1=1, axis2=2) + v ** 3) ** 2)
    return jnp.mean(jax.vmap(one)(Q))


vg = jax.jit(jax.value_and_grad(loss))


def timed(name, fn):
    t = time.time()
    v, g = fn()
    v = float(v)
    g = np.asarray(g)
    first = time.time() - t
    t = time.time()
    for _ in range(a.reps):
        v, g = fn()
        v = float(v)
        g = np.asarray(g)
    ms = 1e3 * (time.time() - t) / a.reps
    print(f"{name:42s} {ms:9.1f} ms per call   (first call {first:7.1f} s)   value {v:.15e}", flush=True)
    return ms, v, g


t_one, v_one, g_one = timed(f"one tile, {a.n} points", lambda: vg(w0, Q))
if K < 2:
    raise SystemExit("one device only: nothing to parallelise here")
timed(f"one tile, {a.n // K} points", lambda: vg(w0, Q[: a.n // K]))

parts = [jax.device_put(Q[i::K], d) for i, d in enumerate(DEVS)]
print("devices of the parts:", [p.devices() for p in parts], flush=True)


def on_tile(i):
    v, g = vg(jax.device_put(w0, DEVS[i]), parts[i])
    return float(v), np.asarray(g)                             # back on the host


def in_turn():
    out = [on_tile(i) for i in range(K)]
    return np.mean([o[0] for o in out]), np.mean([o[1] for o in out], axis=0)


POOL = ThreadPoolExecutor(K)


def at_once():
    out = list(POOL.map(on_tile, range(K)))
    return np.mean([o[0] for o in out]), np.mean([o[1] for o in out], axis=0)


timed(f"{K} tiles in turn, {a.n // K} points each", in_turn)
t_par, v_par, g_par = timed(f"{K} tiles at once, {a.n // K} points each", at_once)
print(f"speed-up of {K} tiles at once over one tile: {t_one / t_par:.2f}; value differs by {abs(v_par - v_one):.1e}, "
      f"gradient by {np.abs(g_par - g_one).max():.1e} (largest gradient entry {np.abs(g_one).max():.1e})", flush=True)

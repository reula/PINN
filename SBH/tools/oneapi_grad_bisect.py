"""Which float64 gradient forms fail on the Intel oneAPI JAX backend? (Clementina, 2026-12-23)

    JAX_ENABLE_X64=1 python tools/oneapi_grad_bisect.py            # all cases, one subprocess each
    JAX_ENABLE_X64=1 python tools/oneapi_grad_bisect.py --case NAME
    JAX_ENABLE_X64=1 python tools/oneapi_grad_bisect.py --only TEXT   # the cases whose name contains TEXT

tools/oneapi_probe.py shows that the gradient of sum((X@W)^2) in float64 fails there (plugin 0.11.2: IndexError
_Map_base::at; plugin 0.12.1: segmentation fault) and sing_ax.py dies in its first value-and-gradient of the loss,
while a float64 6x20 MLP value_and_grad at batch 2201 ran in October (clementina/smoke.py). This narrows it down:
the transposed product X^T Y written in several ways, the gradient at several shapes, with and without the square,
small MLPs. Every case runs in its own process (a segmentation fault ends only that case) with a time limit, and
prints PASS (with the largest deviation from a NumPy value where there is one) or FAIL with the first error line
or the signal.
"""
import subprocess
import sys

CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


def _setup():
    import jax
    import jax.numpy as jnp
    import numpy as np
    jax.config.update("jax_enable_x64", True)
    key = jax.random.PRNGKey(0)
    r = lambda *s, dt=jnp.float64: jax.random.normal(key, s, dtype=dt)
    return jax, jnp, np, r


def _grad_sq(n, m, k, dt=None, square=True):
    jax, jnp, np, r = _setup()
    dt = dt or jnp.float64
    X, W = r(n, m, dt=dt), r(m, k, dt=dt)
    f = (lambda W, X: jnp.sum((X @ W) ** 2)) if square else (lambda W, X: jnp.sum(jnp.tanh(X @ W)))
    g = jax.jit(jax.grad(f))(W, X)
    Xn, Wn = np.asarray(X, np.float64), np.asarray(W, np.float64)
    ref = 2 * Xn.T @ (Xn @ Wn) if square else Xn.T @ (1 - np.tanh(Xn @ Wn) ** 2)
    return float(np.max(np.abs(np.asarray(g) - ref)) / np.max(np.abs(ref)))


@case
def grad_sq_8000x40_f64():
    return _grad_sq(8000, 40, 40)


@case
def grad_sq_8000x40_f32():
    jax, jnp, np, r = _setup()
    return _grad_sq(8000, 40, 40, dt=jnp.float32)


@case
def grad_sq_2201x20_f64():
    return _grad_sq(2201, 20, 20)


@case
def grad_sq_1000x40_f64():
    return _grad_sq(1000, 40, 40)


@case
def grad_sq_8192x40_f64():
    return _grad_sq(8192, 40, 40)


@case
def grad_sq_8000x32_f64():
    return _grad_sq(8000, 32, 32)


@case
def grad_sq_8000x40x22_f64():
    return _grad_sq(8000, 40, 22)


@case
def grad_tanh_8000x40_f64():
    return _grad_sq(8000, 40, 40, square=False)


def _xty(form, n=8000, m=40, k=40):
    jax, jnp, np, r = _setup()
    X, Y = r(n, m), r(n, k) + 1.0
    out = jax.jit(form(jnp))(X, Y)
    ref = np.asarray(X).T @ np.asarray(Y)
    return float(np.max(np.abs(np.asarray(out) - ref)) / np.max(np.abs(ref)))


@case
def xty_matmul_T():
    return _xty(lambda jnp: lambda X, Y: X.T @ Y)


@case
def xty_einsum():
    return _xty(lambda jnp: lambda X, Y: jnp.einsum("ni,nj->ij", X, Y))


@case
def xty_tensordot():
    return _xty(lambda jnp: lambda X, Y: jnp.tensordot(X, Y, axes=((0,), (0,))))


@case
def xty_broadcast_sum():
    return _xty(lambda jnp: lambda X, Y: jnp.sum(X[:, :, None] * Y[:, None, :], axis=0))


@case
def xty_vmap_columns():
    import jax
    return _xty(lambda jnp: lambda X, Y: jax.vmap(lambda c: c @ Y, in_axes=1)(X))


@case
def xty_as_yTx_T():
    return _xty(lambda jnp: lambda X, Y: (Y.T @ X).T)


@case
def aty_pretransposed():
    jax, jnp, np, r = _setup()
    A, Y = r(40, 8000), r(8000, 40)
    out = jax.jit(lambda A, Y: A @ Y)(A, Y)
    ref = np.asarray(A) @ np.asarray(Y)
    return float(np.max(np.abs(np.asarray(out) - ref)) / np.max(np.abs(ref)))


@case
def ywt_8000x40():
    jax, jnp, np, r = _setup()
    Y, W = r(8000, 40), r(40, 40)
    out = jax.jit(lambda Y, W: Y @ W.T)(Y, W)
    ref = np.asarray(Y) @ np.asarray(W).T
    return float(np.max(np.abs(np.asarray(out) - ref)) / np.max(np.abs(ref)))


# The product sing_ax.py's gradient dies on (oneDNN log, 23 Dec 2026): X^T Y with X 625 x 60, Y 625 x 32 in
# float64 ("matching kernel not found in catalog", then a fallback whose kernel source is missing). Which shapes
# fail, and which way of writing the same product passes?
_FORMS = dict(
    matmul_T=lambda jnp: lambda X, Y: X.T @ Y,
    einsum=lambda jnp: lambda X, Y: jnp.einsum("ni,nj->ij", X, Y),
    as_yTx_T=lambda jnp: lambda X, Y: (Y.T @ X).T,
    broadcast_sum=lambda jnp: lambda X, Y: jnp.sum(X[:, :, None] * Y[:, None, :], axis=0),
    batched=lambda jnp: lambda X, Y: (X.T[None] @ Y[None])[0],
)
for _n, _m, _k in ((625, 60, 32), (625, 60, 60), (625, 32, 60), (625, 32, 32), (625, 40, 40), (8000, 60, 32),
                   (13600, 60, 60), (13600, 60, 16), (13600, 4, 60), (512, 64, 32), (100, 60, 32)):
    CASES[f"xty_{_n}x{_m}_{_n}x{_k}"] = (lambda n=_n, m=_m, k=_k: _xty(_FORMS["matmul_T"], n, m, k))
for _f in ("einsum", "as_yTx_T", "broadcast_sum", "batched"):
    CASES[f"xty_625x60_625x32_{_f}"] = (lambda f=_f: _xty(_FORMS[f], 625, 60, 32))


for _n in (128, 200, 256, 257, 300, 384, 400, 500, 511, 512, 513, 600, 700, 800, 1000, 1023, 1024, 1025, 1200, 1250, 1500,
           2000, 2047, 2048, 2049, 2500, 3000, 4000, 4096, 4800, 5000, 6000):
    CASES[f"scan_rows_{_n}"] = (lambda n=_n: _xty(_FORMS["matmul_T"], n, 60, 60))
for _m in (4, 8, 16, 20, 32, 40, 64, 100, 128):
    CASES[f"scan_cols_{_m}_rows_625"] = (lambda m=_m: _xty(_FORMS["matmul_T"], 625, m, m))


def _grad_layer(n, m, k):
    """The gradient of a tanh layer's weights, as reverse mode writes it."""
    jax, jnp, np, r = _setup()
    X, W = r(n, m), r(m, k)
    g = jax.jit(jax.grad(lambda W, X: jnp.sum(jnp.tanh(X @ W))))(W, X)
    Xn, Wn = np.asarray(X), np.asarray(W)
    ref = Xn.T @ (1 - np.tanh(Xn @ Wn) ** 2)
    return float(np.max(np.abs(np.asarray(g) - ref)) / np.max(np.abs(ref)))


for _n, _m, _k in ((625, 60, 32), (13600, 60, 60), (13600, 60, 16)):
    CASES[f"grad_tanh_{_n}x{_m}x{_k}"] = (lambda n=_n, m=_m, k=_k: _grad_layer(n, m, k))


# Timings (the RESULT is milliseconds per call after the first): the training of sing_ax.py on Clementina spent its
# time in the plugin's radix sort (gdb, 23 Dec 2026), which XLA uses to make scatter-additions deterministic; a
# scatter-addition is what the gradient of an index selection x[:, idx] is.
def _time(f, *args, n=20):
    import time
    jax, jnp, np, r = _setup()
    f = jax.jit(f)
    jax.block_until_ready(f(*args))
    t0 = time.time()
    for _ in range(n):
        out = f(*args)
    jax.block_until_ready(out)
    return 1e3 * (time.time() - t0) / n


_IDX = (0, 3, 5, 6, 9, 11, 12, 15, 17, 20, 21)


@case
def time_grad_of_index_selection():
    jax, jnp, np, r = _setup()
    idx = np.array(_IDX)
    return _time(jax.grad(lambda X: jnp.sum(jnp.tanh(X[:, idx]))), r(20000, 22))


@case
def time_grad_of_index_selection_unique():
    jax, jnp, np, r = _setup()
    idx = np.array(_IDX)
    return _time(jax.grad(lambda X: jnp.sum(jnp.tanh(X.at[:, idx].get(unique_indices=True, indices_are_sorted=True)))), r(20000, 22))


@case
def time_grad_of_selection_matrix():
    jax, jnp, np, r = _setup()
    M = np.zeros((22, len(_IDX)))
    M[np.array(_IDX), np.arange(len(_IDX))] = 1.0
    return _time(jax.grad(lambda X: jnp.sum(jnp.tanh(jnp.sum(X[:, :, None] * M[None], axis=1)))), r(20000, 22))


@case
def time_grad_of_slices_stacked():
    jax, jnp, np, r = _setup()
    return _time(jax.grad(lambda X: jnp.sum(jnp.tanh(jnp.stack([X[:, i] for i in _IDX], axis=1)))), r(20000, 22))


@case
def time_grad_of_tanh_only():
    jax, jnp, np, r = _setup()
    return _time(jax.grad(lambda X: jnp.sum(jnp.tanh(X))), r(20000, 22))


@case
def time_argsort_int32_220000():
    jax, jnp, np, r = _setup()
    k = jax.random.randint(jax.random.PRNGKey(3), (220000,), 0, 1 << 30, dtype=jnp.int32)
    return _time(jnp.argsort, k)


@case
def time_scatter_add_220000():
    jax, jnp, np, r = _setup()
    i = jax.random.randint(jax.random.PRNGKey(3), (220000,), 0, 5000, dtype=jnp.int32)
    return _time(lambda v: jnp.zeros(5000).at[i].add(v), r(220000))


def _mlp(n, width, depth, d_in=4, d_out=22, second=False):
    jax, jnp, np, r = _setup()
    sizes = [d_in] + [width] * depth + [d_out]
    keys = jax.random.split(jax.random.PRNGKey(1), len(sizes))
    params = [(jax.random.normal(k, (a, b), dtype=jnp.float64) / np.sqrt(a), jnp.zeros(b)) for k, a, b in zip(keys, sizes[:-1], sizes[1:])]
    X = r(n, d_in)

    def net(p, x):
        for W, b in p[:-1]:
            x = jnp.tanh(x @ W + b)
        W, b = p[-1]
        return x @ W + b

    if second:                               # a loss with second derivatives in the input, as a PINN residual has
        def loss(p):
            u = lambda x: net(p, x[None])[0]
            lap = jax.vmap(lambda x: jnp.trace(jax.jacfwd(jax.jacfwd(u))(x)[0]))(X)
            return jnp.mean(lap ** 2)
    else:
        loss = lambda p: jnp.mean(net(p, X) ** 2)
    v, g = jax.jit(jax.value_and_grad(loss))(params)
    gn = float(sum(jnp.sum(a ** 2) + jnp.sum(b ** 2) for a, b in g)) ** 0.5
    if not np.isfinite(gn) or not np.isfinite(float(v)):
        raise FloatingPointError(f"value {float(v)} gradient norm {gn}")
    return float(v)


@case
def mlp_6x20_batch2201():
    return _mlp(2201, 20, 6)


@case
def mlp_6x40_batch8000():
    return _mlp(8000, 40, 6)


@case
def mlp_6x60_batch20000():
    return _mlp(20000, 60, 6)


@case
def mlp_6x40_batch2000_second_derivatives():
    return _mlp(2000, 40, 6, second=True)


@case
def mlp_6x60_batch5000_second_derivatives():
    return _mlp(5000, 60, 6, second=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--only":      # all cases whose name contains the text
        CASES = {k: v for k, v in CASES.items() if sys.argv[2] in k}
        sys.argv = sys.argv[:1]
    if len(sys.argv) == 3 and sys.argv[1] == "--case":
        import time
        t0 = time.time()
        val = CASES[sys.argv[2]]()
        print(f"RESULT {val:.3e} in {time.time() - t0:.1f} s", flush=True)
        sys.exit(0)
    import jax
    print("jax", jax.__version__, "| backend", jax.default_backend(), "|", jax.devices(), flush=True)
    limit = 600
    for name in CASES:
        try:
            p = subprocess.run([sys.executable, "-u", __file__, "--case", name], capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            print(f"FAIL  {name}: no answer in {limit} s", flush=True)
            continue
        res = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
        if p.returncode == 0 and res:
            print(f"PASS  {name}: {res[-1][7:]}", flush=True)
        else:
            err = [l for l in p.stderr.splitlines() if l.strip()]
            why = f"signal {-p.returncode}" if p.returncode < 0 else (err[-1][:160] if err else f"exit code {p.returncode}")
            print(f"FAIL  {name}: {why}", flush=True)

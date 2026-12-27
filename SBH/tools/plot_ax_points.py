"""Where the training points of `sing_ax.py` fall (2026-12-27; the user: "let us analyze the point distribution
with plots and then decide").

    python tools/plot_ax_points.py OUT.png [--n_uniform 0,5000,35500,p5000,5000+p5000] [--show CASE] [--n_int 20000]
                                   [--r_min 0.5] [--R 24] [--inner_hw 0.3] [--draws 40] [--plane_r0 4]

The interior points of one draw as `sing_ax.py`'s radii() and place() make them (single hole at the origin), done
again here in numpy with the code's default fractions: 1/8 in the inner cloud (r = r_min + inner_hw |N(0,1)|), 3/8
in the core cloud (0.5 |N_3|), 1/4 in the focus cloud (2.0 |N_3|), the remaining 1/4 uniform in the volume of the
ball r < R (the "open" part); a point that falls inside the core r < r_min is put back log-uniformly in (r_min, R);
cos(theta) uniform. --n_uniform: the cases compared, each = that many MORE points uniform in the volume (the
option of the same name); "pN" = N more points uniform in r between --plane_r0 and R AND uniform in the angle
theta (it covers the axis as well as the equator and does not pile up at R); "A+pB" = both; "h:CASE" = CASE with
every second point of the clouds and of the volume extras drawn with theta uniform instead of cos(theta)
(`sing_ax.py --th_uniform_frac 0.5`, which picks its half at random). --show CASE: the case
drawn by cloud in panel 1 and as the scatter of panels 2 and 3 (default: the first). The solution depends on (t, r, theta) only, so what counts is how densely the meridian
half-plane (rho, z) is covered: the mean distance between neighbouring points there is sqrt(area / number).
Panels: (1) points per draw per unit of ln r, by cloud, and the totals of the cases; (2) one draw in the meridian
half-plane, whole region; (3) the same near the hole; (4) mean distance between points in the meridian plane against
r, per case; (5) the same against the angle from the axis, for 4 < r < 8; (6) points per draw in the tube
rho < 0.3 around the axis per unit length, against |z|. Counts are means over --draws draws. Printed: the table of
points per shell and of the mean distance, per case.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
opt = {"--n_uniform": "0,5000,35500,p5000", "--n_int": "20000", "--r_min": "0.5", "--R": "24", "--inner_hw": "0.3", "--draws": "40",
       "--plane_r0": "4"}
out = args[0]
for i in range(1, len(args), 2):
    opt[args[i]] = args[i + 1]
N, RMIN, R, HW, ND = int(opt["--n_int"]), float(opt["--r_min"]), float(opt["--R"]), float(opt["--inner_hw"]), int(opt["--draws"])
CASES = opt["--n_uniform"].split(",")
PR0 = float(opt["--plane_r0"])
rng = np.random.default_rng(0)
NAMES = ["inner cloud", "core cloud", "focus cloud", "open part (uniform in the volume)", "extra: uniform in the volume",
         "extra: uniform in r and in the angle"]


def draw(n_uni):
    """(r, cos theta, cloud index) of one draw."""
    sizes = [2 * int(f * N / 2) for f in (0.125, 0.375, 0.25)]
    r = [RMIN + HW * np.abs(rng.standard_normal(sizes[0])),
         0.5 * np.linalg.norm(rng.standard_normal((sizes[1], 3)), axis=1),
         2.0 * np.linalg.norm(rng.standard_normal((sizes[2], 3)), axis=1),
         R * rng.random(N - sum(sizes)) ** (1 / 3)]
    lab = np.concatenate([np.full(len(x), k) for k, x in enumerate(r)])
    r = np.minimum(np.concatenate(r), R)
    r = np.where(r < RMIN, RMIN * (R / RMIN) ** rng.random(r.shape), r)
    m = rng.uniform(-1.0, 1.0, r.shape)
    half = n_uni.startswith("h:")                          # "h:CASE": every second point of the clouds and of the
    n_uni = n_uni[2:] if half else n_uni                   # volume extras gets theta uniform instead of cos(theta)
    for part in n_uni.split("+"):
        if part.startswith("p"):
            n = int(part[1:])
            r, m, lab = (np.concatenate([r, PR0 + (R - PR0) * rng.random(n)]), np.concatenate([m, np.cos(np.pi * rng.random(n))]),
                         np.concatenate([lab, np.full(n, 5)]))
        elif int(part):
            n = int(part)
            r, m, lab = (np.concatenate([r, (RMIN ** 3 + (R ** 3 - RMIN ** 3) * rng.random(n)) ** (1 / 3)]),
                         np.concatenate([m, rng.uniform(-1.0, 1.0, n)]), np.concatenate([lab, np.full(n, 4)]))
    if half:
        s_ = (np.arange(len(r)) % 2 == 0) & (lab != 5)
        m = np.where(s_, np.cos(np.pi * rng.random(len(r))), m)
    return r, m, lab


D = {c: [draw(c) for _ in range(ND)] for c in CASES}
cat = lambda c, k: np.concatenate([d[k] for d in D[c]])            # noqa: E731
def name(c):
    if c.startswith("h:"):
        return name(c[2:]).replace(" (now)", "") + ", half of all with the angle uniform"
    return f"{N}" + (" (now)" if c == "0" else "".join(
        f" + {p[1:]} uniform in r > {PR0:g}, angle" if p[0] == "p" else f" + {p} uniform in volume" for p in c.split("+")))
fig, ax = plt.subplots(2, 3, figsize=(19, 11))
eb = np.geomspace(RMIN, R, 49)
ec = np.sqrt(eb[1:] * eb[:-1])
SHOW = opt.get("--show") or CASES[0]                       # the case drawn by cloud and as a scatter
r0, l0 = cat(SHOW, 0), cat(SHOW, 2)
bot = np.zeros(len(ec))
for k in range(6):
    if not np.any(l0 == k):
        continue
    h = np.histogram(r0[l0 == k], eb)[0] / ND / np.diff(np.log(eb))
    ax[0, 0].fill_between(ec, bot, bot + h, step="mid", alpha=0.55, label=NAMES[k])
    bot += h
for c, ls in zip(CASES, ("-", "--", ":", "-.")):
    ax[0, 0].step(ec, np.histogram(cat(c, 0), eb)[0] / ND / np.diff(np.log(eb)), where="mid", color="k", ls=ls, lw=1.4, label=name(c))
ax[0, 0].set(xscale="log", yscale="log", xlabel="r", ylabel="points per draw per unit of ln r", ylim=(30, 3e6),
             title="interior points against the radius")
ax[0, 0].legend(fontsize=7, loc="upper left")
r1, m1, lb1 = D[SHOW][0]
for a_, lim in ((ax[0, 1], R), (ax[0, 2], 4.0)):
    for k in range(6):
        s = lb1 == k
        if not np.any(s):
            continue
        a_.plot(r1[s] * np.sqrt(1 - m1[s] ** 2), r1[s] * m1[s], ".", ms=1.6 if lim == R else 2.5, label=NAMES[k])
    a_.set(xlim=(0, lim), ylim=(-lim, lim), aspect="equal", xlabel="rho", ylabel="z",
           title=f"one draw of {len(r1)} interior points" + ("" if lim == R else " (near the hole)"))
    th = np.linspace(0, np.pi, 200)
    for rr in ((RMIN,) if lim < R else (RMIN, 8, 16, R)):
        a_.plot(rr * np.sin(th), rr * np.cos(th), "k", lw=0.5)
ax[0, 1].legend(fontsize=7, markerscale=5, loc="upper right")
rb = np.geomspace(RMIN, R, 25)
rc = np.sqrt(rb[1:] * rb[:-1])
thb = np.linspace(0, np.pi, 37)
zb = np.linspace(0, R, 49)
cols = ("k", "C0", "C3", "C2")
print("mean distance between neighbouring points in the meridian half-plane, sqrt(area / number); points per draw")
SH = [(RMIN, 1), (1, 2), (2, 5), (5, 8), (8, 12), (12, 16), (16, 20), (20, R)]
for c, col in zip(CASES, cols):
    r, m = cat(c, 0), cat(c, 1)
    n = np.histogram(r, rb)[0] / ND
    ax[1, 0].loglog(rc, np.sqrt(0.5 * np.pi * (rb[1:] ** 2 - rb[:-1] ** 2) / np.maximum(n, 1e-9)), color=col, lw=1.8, label=name(c))
    s = (r > 4) & (r < 8)
    n = np.histogram(np.arccos(m[s]), thb)[0] / ND
    ax[1, 1].semilogy(np.rad2deg(0.5 * (thb[1:] + thb[:-1])), np.sqrt(0.5 * (64 - 16) * np.diff(thb) / np.maximum(n, 1e-9)),
                      color=col, lw=1.8, label=name(c))
    s = r * np.sqrt(1 - m ** 2) < 0.3
    n = np.histogram(np.abs(r[s] * m[s]), zb)[0] / ND / np.diff(zb)
    ax[1, 2].semilogy(0.5 * (zb[1:] + zb[:-1]), n, color=col, lw=1.8, label=name(c))
    row = [(np.sum((r > a_) & (r <= b_)) / ND, np.sqrt(0.5 * np.pi * (b_ ** 2 - a_ ** 2) / max(np.sum((r > a_) & (r <= b_)) / ND, 1e-9)))
           for a_, b_ in SH]
    tube = np.sum((r * np.sqrt(1 - m ** 2) < 0.3) & (np.abs(r * m) > 5) & (np.abs(r * m) < 7)) / ND
    tin = np.sum((r * np.sqrt(1 - m ** 2) < 0.2) & (np.abs(r * m) > 1) & (np.abs(r * m) < 3)) / ND
    rat = [np.sum(s_ & (np.abs(m) > np.cos(np.deg2rad(10)))) / max(np.sum(s_ & (np.abs(m) < np.sin(np.deg2rad(10)))), 1) * 20 / 20
           for s_ in ((r > 1) & (r < 3), (r > 4) & (r < 8))]
    print(f"  {name(c):62s} " + " | ".join(f"r {a_:g}-{b_:g}: {x[0]:.0f}, {x[1]:.3f}" for (a_, b_), x in zip(SH, row))
          + f" | tube rho < 0.3, 5 < |z| < 7 (both poles): {tube:.2f} points | tube rho < 0.2, 1 < |z| < 3: {tin:.0f}"
          + f" | points within 10 deg of the axis / within 10 deg of the equator, 1 < r < 3: {rat[0]:.3f}, 4 < r < 8: {rat[1]:.3f}")
ax[1, 0].set(xlabel="r", ylabel="mean distance between points", title="how finely the meridian plane is covered, against r")
ax[1, 1].set(xlabel="angle from the north axis (degrees)", ylabel="mean distance between points",
             title="the same against the angle, for 4 < r < 8 (cos theta is drawn uniform)")
ax[1, 2].set(xlabel="|z|", ylabel="points per draw per unit length", title="points in the tube rho < 0.3 around the axis")
for a_ in ax[1]:
    a_.grid(alpha=0.3, which="both")
    a_.legend(fontsize=7.5)
ax[0, 0].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(out, dpi=120)
print("wrote", out)

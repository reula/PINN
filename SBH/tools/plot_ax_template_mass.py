"""The trained mass of the single hole's template against time, run by run, beside the mass of the network's
horizon (2026-12-29; the user: "let us go back to the problem of the mass training we had").

    python tools/plot_ax_template_mass.py OUT.png [--madm M] [--zoom LABEL] "LABEL=EVAL_DIR" ["LABEL=EVAL_DIR" ...]

EVAL_DIR/trajectory.csv of `sing_ax.py` (t, mu at every window's end; a run without --tpl_mu has a constant mu) and,
if present, EVAL_DIR/geom.npz (t, m_irr: the irreducible mass of the network's apparent horizon). Left panel: the
template mass of every run (solid, logarithmic axis) and the horizon mass of the same run (dotted, same colour).
Right panel: the run named by --zoom (default: the longest) on a linear axis a few per cent wide, template mass and
horizon mass, with the ADM mass (--madm) as a line. Prints the table it draws. The label must not contain "=".
"""
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out = args.pop(0)
madm = float(args.pop(args.index("--madm") + 1)) if "--madm" in args else None
zoom = args.pop(args.index("--zoom") + 1) if "--zoom" in args else None
args = [v for v in args if v not in ("--madm", "--zoom")]
runs = []
for spec in args:
    lab, d = spec.split("=", 1)
    x = np.genfromtxt(os.path.join(d, "trajectory.csv"), delimiter=",", names=True)
    g = np.load(os.path.join(d, "geom.npz")) if os.path.exists(os.path.join(d, "geom.npz")) else None
    runs.append((lab, x["t"], x["mu"], None if g is None else (g["t"], g["m_irr"][:, 0])))
    at = lambda tt: f"{x['mu'][np.argmin(np.abs(x['t'] - tt))]:.4f}" if tt <= x["t"][-1] + 1e-9 else "-"
    hm = lambda tt: f"{g['m_irr'][np.argmin(np.abs(g['t'] - tt)), 0]:.5f}" if g is not None and tt <= g["t"][-1] + 1e-9 else "-"
    print(f"{lab}\n   template mass at t = 5 / 6 / 8 / 11: {at(5)} / {at(6)} / {at(8)} / {at(11)}; smallest {x['mu'].min():.4f} at t = "
          f"{x['t'][x['mu'].argmin()]:g}, largest {x['mu'].max():.4f} at t = {x['t'][x['mu'].argmax()]:g}, last {x['mu'][-1]:.4f} at "
          f"t = {x['t'][-1]:g}; horizon mass at t = 6 / 8 / 11: {hm(6)} / {hm(8)} / {hm(11)}")
fig, ax = plt.subplots(1, 2, figsize=(19, 6.5))
for j, (lab, t, mu, h) in enumerate(runs):
    s = t <= 11.0 + 1e-9
    ax[0].semilogy(t[s], mu[s], "-o", ms=3, color=f"C{j}", label="\n".join(textwrap.wrap(lab, 80)))
    if h is not None:
        s = h[0] <= 11.0 + 1e-9
        ax[0].semilogy(h[0][s], h[1][s], ":", color=f"C{j}", lw=1.5)
ax[0].plot([], [], "k:", label="dotted: mass of the same run's horizon (all on one line)")
ax[0].set(xlabel="t", ylabel="mass", title="template mass (solid) and the network's horizon mass (dotted), single hole from t = 4")
ax[0].set_yticks([1.0, 1.2, 1.5, 2.0, 2.5])
ax[0].set_yticks([], minor=True)
ax[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax[0].legend(fontsize=8, loc="upper left")
lab, t, mu, h = max(runs, key=lambda r: r[1][-1]) if zoom is None else [r for r in runs if r[0] == zoom][0]
ax[1].plot(t, mu, "-o", ms=2.5, color="C0", label="template mass, trained")
if h is not None:
    ax[1].plot(h[0], h[1], "k", lw=1.6, label="mass of the network's horizon")
if madm is not None:
    ax[1].axhline(madm, color="C3", lw=1.0, ls="--", label=f"ADM mass {madm:g}")
ax[1].set(xlabel="t", ylabel="mass", title="\n".join(textwrap.wrap(lab, 95)))
ax[1].legend(fontsize=9)
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("wrote", out)

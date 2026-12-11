#!/usr/bin/env python
"""First and second stage on one plot: their error against the spectral reference, radius by radius.

    .venv/bin/python scripts/plot_stages_vs_specref.py \
        --pair runs/ms_s2h_w2 runs/ms_s2h_st2_rar "S2 = -1/24" [--pair ... "LABEL@TAG"] [--tag l14] \
        [--out plots/stages_vs_specref]

Reads the angular-rms profiles saved by `stationary.specref` in <run>/specref_nonlinear_<tag>.json
(dlam_rms, dh_rms, pert_lam_rms, pert_h_rms against rho) for both stages of each pair (a pair whose reference has another tag says so as "LABEL@TAG"); makes two
panels (lambda, h), one colour per amplitude, the first stage dashed and the second stage solid,
the size of the perturbation dotted in the same colour.  Writes <out>.png (and <out>.json with the
curves).  No network is evaluated: run `stationary.specref <run> --nonlinear --tag <tag> --reuse`
first for a stage that has no json (copy the first stage's .npz into its directory).
"""
import argparse
import json
import os

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=3, action="append", required=True,
                    metavar=("FIRST", "SECOND", "LABEL"))
    ap.add_argument("--tag", default="l14")
    ap.add_argument("--out", default="plots/stages_vs_specref")
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    COLORS = ["#2a78d6", "#eb6834", "#3a9d5d", "#8a5bd6"]
    INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    out = {"tag": a.tag, "pairs": []}
    for k, (first, second, label) in enumerate(a.pair):
        col = COLORS[k % len(COLORS)]
        tag = a.tag
        if "@" in label:                       # "LABEL@TAG": this pair's reference has another tag
            label, tag = label.split("@", 1)
        profs = []
        for run in (first, second):
            js = os.path.join(run, f"specref_nonlinear_{tag}.json")
            if not os.path.exists(js):
                raise SystemExit(f"no {js}: run stationary.specref {run} --nonlinear --tag {tag} --reuse")
            d = json.load(open(js))
            profs.append({kk: np.asarray(v) for kk, v in d["profiles"].items()})
        rho = profs[0]["rho"]
        for ax, key, pert in ((axs[0], "dlam_rms", "pert_lam_rms"), (axs[1], "dh_rms", "pert_h_rms")):
            ax.loglog(rho, np.maximum(profs[0][key], 1e-18), "--", color=col, lw=1.8,
                      label=f"{label}: first stage")
            ax.loglog(rho, np.maximum(profs[1][key], 1e-18), "-", color=col, lw=2.2,
                      label=f"{label}: second stage")
            ax.loglog(rho, profs[0][pert], ":", color=col, lw=1, alpha=0.8,
                      label=f"{label}: size of the perturbation")
        out["pairs"].append({"label": label, "first": first, "second": second,
                             "rho": rho.tolist(),
                             "first_dlam": profs[0]["dlam_rms"].tolist(),
                             "second_dlam": profs[1]["dlam_rms"].tolist(),
                             "first_dh": profs[0]["dh_rms"].tolist(),
                             "second_dh": profs[1]["dh_rms"].tolist(),
                             "pert_lam": profs[0]["pert_lam_rms"].tolist(),
                             "pert_h": profs[0]["pert_h_rms"].tolist()})
    axs[0].set_ylabel(r"angular rms of $|\delta\lambda|$ on the sphere")
    axs[0].set_title(r"$\lambda$: error against the spectral reference", fontsize=10)
    axs[1].set_ylabel(r"angular rms of $\max_{ij}|\delta h_{ij}|$ on the sphere")
    axs[1].set_title(r"$h$: error against the spectral reference", fontsize=10)
    for ax in axs:
        ax.set_xlabel(r"$\rho$")
        ax.grid(True, which="major", color=GRID, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, ncol=len(a.pair),
               loc="outside lower center")
    title = a.title or (f"First stage (dashed, width 20) and second stage (solid, width 40) against the "
                        f"l <= 14 spectral reference ({a.tag}); dotted: the size of the perturbation")
    fig.suptitle(title, fontsize=10.5)
    fig.savefig(a.out + ".png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    with open(a.out + ".json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[stages] wrote {a.out}.png, {a.out}.json")


if __name__ == "__main__":
    main()

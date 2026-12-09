"""How often a quasi-Newton phase dropped its inverse Hessian at a redraw (the old block rule).

Until 2026-12-09 `train.ssbroyden_phase` carried the inverse Hessian to the next block only if the
block's final loss was below the PREVIOUS block's final loss.  After a redraw of the sample those
are losses on two different samples, so in the slow part of a descent sampling noise decided it.
This reads recipe logs and counts, per run, the blocks whose final loss was not below the previous
one's -- each of those restarted the next block from the identity (and counted towards the stall
rule).  Under the corrected rule (Config.qn_like_for_like) the same count is harmless: it only says
how often the sample scatter exceeded the descent of a block.

    python scripts/count_h_resets.py logs/slurm_recipe_S_1194310.out [more logs ...]
"""
from __future__ import annotations

import re
import sys


def runs_of(path):
    cur, out = None, {}
    for line in open(path, errors="replace"):
        m = re.match(r"--- (\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        m = re.match(r"\[qn\] block\s+(\d+):\s+(\d+) iterations, loss (\S+)", line)
        if m and cur:
            out[cur].append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
    return out


def main(paths):
    for p in paths:
        for name, b in runs_of(p).items():
            if len(b) < 4:
                continue
            n = len(b)
            up = [i for i in range(1, n) if b[i][2] >= b[i - 1][2]]
            q = n // 4
            quarters = [sum(1 for i in up if k * q <= i < (k + 1) * q) for k in range(4)]
            first = f"block {b[up[0]][0]} (iteration {b[up[0]][1]})" if up else "none"
            print(f"{name}: {n} blocks, final loss not below the previous block's in {len(up)} "
                  f"({100 * len(up) / n:.0f}%); by quarter of the run {quarters} of {q} each; "
                  f"first: {first}")


if __name__ == "__main__":
    main(sys.argv[1:])

#!/bin/bash
# ---------------------------------------------------------------------------
# Hub batch (2026-12-20): the single hole switched in from the main two-hole run at t = 4 (core 0.5, 16000 iterations
# per window of 0.25; TRIES row 108) continued to t = 10, the first long evolution for Psi_4 (the user, 18 Dec: see the
# radiating modes). Resumable: relaunching continues (--resume).
#
#   cd ~/serafin/Julia/PINN/SBH && setsid nohup bash jobs/hub/ax_long_t4.sh > logs/ax_long_t4.log 2>&1 < /dev/null &
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."                       # SBH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # hub A30: 18.4 GB
PY=../Stationary/.venv/bin/python
mkdir -p logs
MAIN=ax2_T25_d16_P02_cluster_keepH_opencore_rmin005_move_mu_iters16000
out=axm_from_d16i16000_P02_t4_core05_iters16000
BASEM="--hard_ic --zero_z --w_constraint 0 --res_rin 0.1 --keep_best --w_power 2 --hidden 60 --con_r0 1 --con_q 2 --template_file reference_1d/sing_bl_m0.5_dense_r3_t8.npz --keep_H --open_core"
echo "=== ax_long_t4 batch start $(date -u '+%F %T UTC') HEAD $(git rev-parse --short HEAD)"
"$PY" -u sing_ax.py --out "runs/$out" --resume --settings cluster $BASEM --merge_from "runs/$MAIN" --merge_window 15 \
    --mu_init 1.02 --r_c 2 --merge_rs 0.6 --r_min 0.5 --inner_hw 0.3 --tpl_mu --iters 16000 --N_window 24 --tfinal 10.0 \
    >> "logs/$out.log" 2>&1
echo "--- $out: exit code $? $(date -u '+%F %T UTC')"
echo "=== ax_long_t4 batch finished $(date -u '+%F %T UTC')"

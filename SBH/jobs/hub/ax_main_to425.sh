#!/bin/bash
# ---------------------------------------------------------------------------
# Hub batch (2026-12-18), after jobs/hub/ax_merge_fit.sh (it waits for that batch's "finished" line): the main
# two-hole run (1.6 apart, momentum 0.2, 16000 iterations per window) continued from t = 3 towards t = 4.25 (the
# --stop_sep 0.5 rule ends it near t = 4.2), then the single holes from it at t = 3.5 and t = 4 (core 0.5; TRIES rows
# 107, 108). Moved from Mendieta (jobs 1199480, 1199481, 1199484, 1199485), whose queue held them a day.
# Resumable: relaunching continues each run (--resume).
#
#   cd ~/serafin/Julia/PINN/SBH && setsid nohup bash jobs/hub/ax_main_to425.sh > logs/ax_main_to425.log 2>&1 < /dev/null &
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."                       # SBH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # the hub A30 is capped at 18.4 GB: 0.7 of it ran out (2026-12-18)
PY=../Stationary/.venv/bin/python
mkdir -p logs
echo "=== ax_main_to425 batch start $(date -u '+%F %T UTC'); waiting for ax_merge_fit"
until grep -q "ax_merge_fit batch finished" logs/ax_merge_fit.log 2>/dev/null; do sleep 120; done
echo "=== ax_main_to425: ax_merge_fit done; start $(date -u '+%F %T UTC') HEAD $(git rev-parse --short HEAD)"
MAIN=ax2_T25_d16_P02_cluster_keepH_opencore_rmin005_move_mu_iters16000
BASE2="--hard_ic --zero_z --w_constraint 0 --res_rin 0.1 --keep_best --r_c 1 --w_power 2 --hidden 60 --con_r0 1 --con_q 2 --template_file reference_1d/sing_bl_m0.5_dense_r3_t8.npz --r_min 0.05 --inner_hw 0.15 --keep_H --id_file initial_data/bbh_d1.6_P0.2.pkl --open_core --move --tpl_mu --stop_sep 0.5 --iters 16000"
echo "--- $MAIN to t = 4.25: $(date -u '+%F %T UTC')"
"$PY" -u sing_ax.py --out "runs/$MAIN" --resume --settings cluster $BASE2 --N_window 17 --tfinal 4.25 >> "logs/$MAIN.log" 2>&1
echo "--- $MAIN: exit code $? $(date -u '+%F %T UTC')"
BASEM="--hard_ic --zero_z --w_constraint 0 --res_rin 0.1 --keep_best --w_power 2 --hidden 60 --con_r0 1 --con_q 2 --template_file reference_1d/sing_bl_m0.5_dense_r3_t8.npz --keep_H --open_core"
for item in "13|3.5|4.0|axm_from_d16i16000_P02_t35_core05_iters16000" "15|4.0|4.5|axm_from_d16i16000_P02_t4_core05_iters16000"; do
    IFS="|" read -r K T0 T1 out <<< "$item"
    [ -f "runs/$MAIN/window_$(printf %03d "$K").pkl" ] || { echo "--- $out: no window $K of the main run; skipped"; continue; }
    echo "--- $out (from t = $T0): $(date -u '+%F %T UTC')"
    "$PY" -u sing_ax.py --out "runs/$out" --resume --settings cluster $BASEM --merge_from "runs/$MAIN" --merge_window "$K" \
        --mu_init 1.02 --r_c 2 --merge_rs 0.6 --r_min 0.5 --inner_hw 0.3 --tpl_mu --iters 16000 --N_window 2 --tfinal "$T1" \
        > "logs/$out.log" 2>&1
    echo "--- $out: exit code $? $(date -u '+%F %T UTC')"
done
echo "=== ax_main_to425 batch finished $(date -u '+%F %T UTC')"

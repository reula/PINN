#!/bin/bash
# ---------------------------------------------------------------------------
# Hub batch (2026-12-18): the single hole from the main two-hole run at t = 3 (core 0.5, 16000 iterations per window,
# t = 3 to 3.5), with the template's start fitted (--fit_tpl window, TRIES row 111) and without (row 106), one after
# the other on the hub's A30. Moved from Mendieta, whose queue held them (the user: "If we need to run something
# urgent we can always use the HUB"). Needs runs/ax2_T25_d16_P02_cluster_keepH_opencore_rmin005_move_mu_iters16000
# (window_011.pkl, settings.json) copied in. Resumable: relaunching continues (--resume; a finished run does nothing).
#
#   cd ~/serafin/Julia/PINN/SBH && setsid nohup bash jobs/hub/ax_merge_fit.sh > logs/ax_merge_fit.log 2>&1 < /dev/null &
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."                       # SBH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # the hub A30 is capped at 18.4 GB: 0.7 of it ran out (2026-12-18)
# no JAX_COMPILATION_CACHE_DIR: on the hub its autotune cache in $HOME failed with an I/O error (2026-12-18)
PY=../Stationary/.venv/bin/python
mkdir -p logs
BASEM="--hard_ic --zero_z --w_constraint 0 --res_rin 0.1 --keep_best --w_power 2 --hidden 60 --con_r0 1 --con_q 2 --template_file reference_1d/sing_bl_m0.5_dense_r3_t8.npz --keep_H --open_core"
M="--merge_from runs/ax2_T25_d16_P02_cluster_keepH_opencore_rmin005_move_mu_iters16000 --merge_window 11 --mu_init 1.02 --r_c 2 --merge_rs 0.6 --r_min 0.5 --inner_hw 0.3 --tpl_mu --iters 16000 --N_window 2 --tfinal 3.5"
echo "=== ax_merge_fit batch start $(date -u '+%F %T UTC') HEAD $(git rev-parse --short HEAD) $(nvidia-smi -L | tr '\n' ' ')"
for item in "axm_from_d16i16000_P02_t3_core05_fitw_iters16000|--fit_tpl window --fit_rs 1.05" \
            "axm_from_d16i16000_P02_t3_core05_iters16000|"; do
    out=${item%%|*}; extra=${item#*|}
    echo "--- $out: $(date -u '+%F %T UTC') ARGS: --settings cluster $BASEM $M $extra"
    "$PY" -u sing_ax.py --out "runs/$out" --resume --settings cluster $BASEM $M $extra > "logs/$out.log" 2>&1
    echo "--- $out: exit code $? $(date -u '+%F %T UTC')"
done
echo "=== ax_merge_fit batch finished $(date -u '+%F %T UTC')"

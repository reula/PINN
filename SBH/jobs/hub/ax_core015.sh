#!/bin/bash
# ---------------------------------------------------------------------------
# Hub batch (2026-12-21; the user: "continue the larger core run all the way asap", "prepare the template to reach
# the whole intended run"): the two-hole run with core 0.15 (TRIES row 112: the main run 1.6 apart, momentum 0.2,
# 16000 iterations per window, --r_min 0.15 instead of 0.05) from its saved windows to the collision (t = 4.25; the
# --stop_sep 0.5 rule ends it near t = 4.2), then the single hole from it at t = 4 (core 0.5, as TRIES row 108) to
# t = 20.
# The template table of the single hole: tau starts near 4.24 and advances 0.47 - 0.49 per unit of t.
#   to t = 11   reference_1d/sing_bl_m0.5_dense_r3_t8.npz        (snapshots every 0.02, tau <= 8)
#   from t = 11 reference_1d/sing_bl_m0.5_dense_r3_t24_dt006.npz (every 0.06, tau <= 24; equal to the fine table
#               to 5e-10 for tau >= 7 and NOT to be used below 7, README 14 Dec; the fine table to 24 is three times
#               the size and is a constant inside every compiled routine)
# The change of table happens only if tau at t = 11 lies in [7.0, 7.95]; otherwise the batch stops with a message.
# Resumable: relaunching continues each run (--resume), and from 22 Dec inside the window in training
# (--ckpt_every 1000: the hub stops its server every 12 h; a checkpoint costs about 10 s for the 3 GB matrix).
#
#   cd ~/serafin/Julia/PINN/SBH && setsid nohup bash jobs/hub/ax_core015.sh >> logs/ax_core015.log 2>&1 < /dev/null &
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."                       # SBH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # hub A30: 18.4 GB
PY=../Stationary/.venv/bin/python
mkdir -p logs
T8=reference_1d/sing_bl_m0.5_dense_r3_t8.npz
T24=reference_1d/sing_bl_m0.5_dense_r3_t24_dt006.npz
TWO=ax2_T425_d16_P02_cluster_keepH_opencore_rmin015_move_mu_iters16000
ONE=axm_from_d16c015_P02_t4_core05_iters16000
echo "=== ax_core015 batch start $(date -u '+%F %T UTC') HEAD $(git rev-parse --short HEAD)"
[ -f "$T8" ] && [ -f "$T24" ] || { echo "!!! a template table is missing ($T8, $T24)"; exit 1; }

# 1. two holes, core 0.15, to the collision
BASE2="--hard_ic --zero_z --w_constraint 0 --res_rin 0.1 --keep_best --r_c 1 --w_power 2 --hidden 60 --con_r0 1 --con_q 2 --template_file $T8 --r_min 0.15 --inner_hw 0.15 --keep_H --id_file initial_data/bbh_d1.6_P0.2.pkl --open_core --move --tpl_mu --stop_sep 0.5 --iters 16000"
if [ -f "runs/$ONE/window_000.pkl" ]; then                      # a relaunch: the single hole has begun
    echo "--- $TWO: done before (the single hole has windows)"
else
    echo "--- $TWO to t = 4.25: $(date -u '+%F %T UTC')"
    "$PY" -u sing_ax.py --out "runs/$TWO" --resume --ckpt_every 1000 --settings cluster $BASE2 --N_window 17 --tfinal 4.25 >> "logs/$TWO.log" 2>&1
    echo "--- $TWO: exit code $? $(date -u '+%F %T UTC')"
fi

# 2. single hole from t = 4 (the end of window 15)
[ -f "runs/$TWO/window_015.pkl" ] || { echo "!!! no window 15 of $TWO: no single hole; batch stops"; exit 1; }
BASEM="--hard_ic --zero_z --w_constraint 0 --res_rin 0.1 --keep_best --w_power 2 --hidden 60 --con_r0 1 --con_q 2 --keep_H --open_core --merge_from runs/$TWO --merge_window 15 --mu_init 1.02 --r_c 2 --merge_rs 0.6 --r_min 0.5 --inner_hw 0.3 --tpl_mu --iters 16000"
if [ -f "runs/$ONE/window_027.pkl" ]; then                      # a relaunch after t = 11
    echo "--- $ONE: t = 11 reached before"
else
    echo "--- $ONE to t = 11 (table to tau = 8): $(date -u '+%F %T UTC')"
    "$PY" -u sing_ax.py --out "runs/$ONE" --resume --ckpt_every 1000 --settings cluster $BASEM --template_file "$T8" --N_window 28 --tfinal 11.0 >> "logs/$ONE.log" 2>&1
    echo "--- $ONE to t = 11: exit code $? $(date -u '+%F %T UTC')"
fi
TAU=$("$PY" - "runs/$ONE/trajectory.csv" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
r = [x for x in rows if abs(float(x["t"]) - 11.0) < 1e-6]
print(r[-1]["tau"] if r else "none")
EOF
)
echo "--- $ONE: template time tau at t = 11: $TAU"
"$PY" -c "import sys; t = float('$TAU'); sys.exit(0 if 7.0 <= t <= 7.95 else 1)" 2>/dev/null \
    || { echo "!!! tau at t = 11 is not in [7.0, 7.95]: the coarse table is not taken; batch stops"; exit 1; }
echo "--- $ONE to t = 20 (table to tau = 24, every 0.06): $(date -u '+%F %T UTC')"
"$PY" -u sing_ax.py --out "runs/$ONE" --resume --ckpt_every 1000 --settings cluster $BASEM --template_file "$T24" --N_window 64 --tfinal 20.0 >> "logs/$ONE.log" 2>&1
echo "--- $ONE to t = 20: exit code $? $(date -u '+%F %T UTC')"
echo "=== ax_core015 batch finished $(date -u '+%F %T UTC')"

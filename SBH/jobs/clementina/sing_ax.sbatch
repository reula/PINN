#!/bin/bash
# ---------------------------------------------------------------------------
# One sing_ax.py (or sing_1d.py) run on Clementina XXI: one Intel Data Center GPU Max 1550, JAX oneAPI plugin.
# (2026-12-23, the user: "we can try to run in Clementina ... it should be much faster"; the hub had turned three
# times slower.) The twin of jobs/mendieta/sing1d.sbatch with the Intel set-up of jobs/clementina/bh.sbatch; read
# clementina/README.md first (VPN, proxy, venv ~/venvs/pinn-oneapi, GPU hours only).
#
# Submit from SBH/ on the login node, variables EXPORTED IN THE SHELL (never comma lists in --export):
#   source ~/Julia/PINN/clementina/env.sh && git pull
#   export SCRIPT=sing_ax.py OUTDIR=NAME BASE="<the run's flags>" SING_ARGS="--iters 16000 --N_window 4 --tfinal 1.0"
#   sbatch -J NAME jobs/clementina/sing_ax.sbatch                    # gpunode, limit 48 h
#   sbatch -p testing -t 00:20:00 -J NAME jobs/clementina/sing_ax.sbatch   # probes: at most 20 min
# Runs  $SCRIPT --out runs/OUTDIR --resume --ckpt_every 1000 --settings cluster $BASE $SING_ARGS ; resubmitting
# continues (inside the window in training too). SBH/runs is a link to $CXXI_DATA/SBH/runs
# (/data/contrib/pci_143/pinn/SBH/runs: results do not belong in /home). Needed there, copied by rsync: the
# template tables reference_1d/sing_bl_m0.5_dense_r3_t8.npz (and ..._t24_dt006.npz), the reference
# reference_1d/ref_single_m0.5_dr0.005_t20.npz, and for --resume / --merge_from the run directories.
# PROBE=oneapi runs tools/oneapi_probe.py instead (which float64 operations compile on the Intel backend);
# PROBE=gradbisect runs tools/oneapi_grad_bisect.py (which float64 gradient forms fail, one process per case).
# PROBE=multitile runs tools/oneapi_multi_tile_probe.py (one run on the two tiles of the card; PROBE_ARGS).
# GDB=1 runs the program under gdb and prints the native backtrace where it dies (with PROBE=gradbisect: of CASE).
#
# ON THIS BACKEND sing_ax.py NEEDS  --ew_algebra --chunks 1  (added here; CX_FLAGS replaces them): without them
# the first gradient dies in the plugin's oneDNN, or trains at 10 - 30 s per iteration (SBH/README.md, 23 Dec 2026).
# With them: the core-0.15 two-hole probe, 0.69 s per iteration on one tile; first compile about 25 min.
#
# STATE OF KNOWLEDGE (SBH/README.md, 20 Oct 2026): on this backend the float64 GRADIENT code of the BH loss did not
# compile (IndexError: _Map_base::at; IGC segmentation violation; oneDNN matmul primitive), and a compile takes
# about 20 min with no persistent cache. So: PROBE=oneapi and a 500-iteration probe in `testing` BEFORE any run,
# and a comparison of its first held losses with the same probe on Mendieta or the hub.
# ---------------------------------------------------------------------------
#SBATCH -A pci_143
#SBATCH -p gpunode
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o /home/oreula/Julia/PINN/SBH/jobs/clementina/logs/%x_%j.out
set -uo pipefail
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME
SBH_DIR=${SBH_DIR:-$HOME/Julia/PINN/SBH}
cd "$SBH_DIR"
# jax + plugin 0.12.1 (0.11.2 dies before the first loss). NOT ${CXXI_VENV:-...}: a submission shell that has
# sourced clementina/env.sh exports CXXI_VENV = the 0.11.2 venv into the job (jobs 1606473, 1606474 died of it,
# 23 Dec 2026). Another venv: export CX_VENV.
export CXXI_VENV=${CX_VENV:-$HOME/venvs/pinn-oneapi-012}
source "$HOME/Julia/PINN/clementina/env.sh"
cxxi_pick_data
PY=$(cxxi_python)
cxxi_pin_gpu "$PY"
cxxi_assert_accelerator "$PY" || { echo "ERROR: no Intel GPU visible to JAX" >&2; exit 1; }
export JAX_ENABLE_X64=1 MPLBACKEND=Agg
RUNS="$CXXI_DATA/SBH/runs"
mkdir -p "$RUNS"
[ -e runs ] || ln -s "$RUNS" runs
echo "=== $(hostname) ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-unset} ZE_FLAT_DEVICE_HIERARCHY=${ZE_FLAT_DEVICE_HIERARCHY:-FLAT} python $PY  HEAD $(git rev-parse --short HEAD)  $(date -u '+%F %T UTC')"
"$PY" -c "import jax; d = jax.devices(); print('jax', jax.__version__, jax.default_backend(), d); raise SystemExit(d[0].platform != 'gpu')" \
    || { echo "ERROR: JAX does not see a GPU" >&2; exit 1; }
WRAP=""                                 # GDB=1: under gdb, to get the native backtrace of a segmentation fault
[ "${GDB:-}" = 1 ] && WRAP="gdb -batch -ex run -ex bt --args"
if [ "${PROBE:-}" = oneapi ]; then
    "$PY" -u tools/oneapi_probe.py
    exit $?
fi
if [ "${PROBE:-}" = multitile ]; then           # value-and-gradient on one tile against the tiles of the job at once
    "$PY" -u tools/oneapi_multi_tile_probe.py ${PROBE_ARGS:-}
    exit $?
fi
if [ "${PROBE:-}" = gradbisect ]; then          # all cases, or the one named by CASE
    $WRAP "$PY" -u tools/oneapi_grad_bisect.py ${CASE:+--case $CASE} ${ONLY:+--only $ONLY}
    exit $?
fi
: "${OUTDIR:?export OUTDIR, the name of the run under runs/}"
echo "SCRIPT: ${SCRIPT:-sing_ax.py}  ARGS: ${BASE:-} ${SING_ARGS:-}"
if [ -f "runs/$OUTDIR/FAILED" ]; then
    echo "ERROR: an earlier job of this run failed ($(cat "runs/$OUTDIR/FAILED")); remove runs/$OUTDIR/FAILED to continue" >&2
    exit 1
fi
$WRAP "$PY" -u "${SCRIPT:-sing_ax.py}" --out "runs/$OUTDIR" --resume --ckpt_every 1000 --settings cluster ${CX_FLAGS:---ew_algebra --chunks 1} ${BASE:-} ${SING_ARGS:-}
rc=$?
[ $rc -ne 0 ] && echo "job ${SLURM_JOB_ID:-?} exit code $rc $(date -u '+%F %T UTC')" > "runs/$OUTDIR/FAILED"
echo "=== done $(date -u '+%F %T UTC') exit code $rc"
exit $rc

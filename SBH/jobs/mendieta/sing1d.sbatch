#!/bin/bash
# ---------------------------------------------------------------------------
# One sing_1d.py run on a Mendieta node, both A30 (2026-11-06; the hub's jobs/hub/sing1d_batch.sh items, one job each).
#
#   cd ~/Julia/PINN/SBH && sbatch -J NAME --export=ALL,OUTDIR=NAME,SING_ARGS="..." jobs/mendieta/sing1d.sbatch
#
# Runs  sing_1d.py --out runs/OUTDIR --resume $BASE $SING_ARGS  with BASE as the hub batch's
# ("--hard_ic --no_template --N_window 32 --tfinal 8"); resubmitting the same command continues. Needs
# reference_1d/ref_single_m0.5_dr0.005_t20.npz and sing_bl_m0.5_dense.npz (git-ignored: copy them over), and
# for --stage2 the finished run's window_*.pkl under runs/. Mendieta's /home is not the hub's: results go back
# by rsync. Log: runs/slurm_NAME_JOBID.out.
# 2026-11-18 (the user): the run uses sing_1d.py's CLUSTER settings (--settings cluster: 20000 interior, 5000 end-slice,
# 8000 hand-off points per draw, split over the node's two A30) - never the mini's. A deliberate deviation goes in
# SING_ARGS as explicit --n_int / --n_end / --n_ic / --n_gpus and is logged NON-STANDARD. One GPU only:
# sbatch --gres=gpu:1 --mem=28G ... with --n_gpus 1 in SING_ARGS.
# Quick checks (2026-11-19, the user): Mendieta's `short` partition (1 h limit, higher priority, the same nodes):
#   sbatch -p short -t 0-00:40:00 --gres=gpu:1 --mem=31G -J NAME --export=ALL,OUTDIR=NAME,BASE="... --N_window 1 --iters 500",... 
# Probe there (memory, seconds per iteration, a new flag on a real GPU) BEFORE queueing a full run in multi.
# 2026-12-10: SCRIPT=sing_ax.py in --export runs the axisymmetric twin instead (one GPU: --gres=gpu:1; it has no
# --n_gpus). Default sing_1d.py.
# ---------------------------------------------------------------------------
#SBATCH -p multi
#SBATCH -A ifeg
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH --mem=56G
#SBATCH -t 2-00:00:00
#SBATCH -o runs/slurm_%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.8}
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax_sing1d
PY=../Stationary/.venv/bin/python
BASE=${BASE:---hard_ic --no_template --N_window 32 --tfinal 8}
echo "=== $(hostname) $(nvidia-smi -L | tr '\n' ' ') $OUTDIR  HEAD $(git rev-parse --short HEAD)  $(date -u '+%F %T UTC')"
echo "SCRIPT: ${SCRIPT:-sing_1d.py}  ARGS: $BASE $SING_ARGS"
"$PY" -c "import jax; d = jax.devices(); print('jax', jax.__version__, d); raise SystemExit(d[0].platform != 'gpu')" \
    || { echo "ERROR: JAX does not see a GPU" >&2; exit 1; }
# 2026-12-14: a chain of jobs (--dependency=afterany) must not repeat a crash: a job whose program fails leaves
# runs/OUTDIR/FAILED and exits with the program's code; the jobs behind it stop at once while that file is there
# (a job killed by its time limit leaves none, so the next one continues). Remove the file to go on.
# MEMFRAC (default 0.8): the share of the GPU's memory JAX may take; the rest is for loading compiled routines.
if [ -f "runs/$OUTDIR/FAILED" ]; then
    echo "ERROR: an earlier job of this run failed ($(cat "runs/$OUTDIR/FAILED")); remove runs/$OUTDIR/FAILED to continue" >&2
    exit 1
fi
"$PY" -u "${SCRIPT:-sing_1d.py}" --out "runs/$OUTDIR" --resume --settings cluster $BASE $SING_ARGS
rc=$?
[ $rc -ne 0 ] && echo "job ${SLURM_JOB_ID:-?} exit code $rc $(date -u '+%F %T UTC')" > "runs/$OUTDIR/FAILED"
echo "=== done $(date -u '+%F %T UTC') exit code $rc"
exit $rc

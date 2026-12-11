#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# The paper's runs redone, or added, in ONE recipe (Paper/NOTES.md, "Evidence review", 2026-11-06).
#
# THE RECIPE (the final formulation of the quadrupole runs, ab_none):
#   inner sphere: lambda and the induced metric only (h_rr, h_rA free; current code, after 0773b6a);
#   outer sphere: Robin of order 3 on h and on the Geroch-Hansen potential P, none on Gamma, at
#                 rho_out only (no ladder), no averaged pins;
#   centre of mass: d = (its target) on six spheres spread over the shell, w_com = 100; the target
#                 is 0 for problem data, and the exact solution's own flux for exact data (Weyl):
#                 losses.com_target;
#   loss: rho^4 weights (--scale-exps 3,4,3,4) in a chart with rho_in = 1, w_inner = w_outer = 100;
#   network: metric only, depth 6; axisymmetric width 20 at 16384 + 1024 + 1024 points,
#            3-D width 40 at 32768 + 2048 + 2048;
#   training: ONE run per network (2026-11-09, `one`): Adam up to 5000 steps, stopped when its best loss
#            fell by less than 30% over 1000 steps; then SSBroyden (strong Wolfe) up to 40000
#            iterations, stopped when its best fixed-sample loss fell by less than 10% over 4000
#            (16 blocks), best field restored; points redrawn every 500 throughout; every run checked
#            on 5 fresh samples.  The optimiser's absolute gradient test is OFF (--qn-gtol 0, since
#            2026-12-09: at its old value 1e-9 it ended kerr_a06_one before the plateau rule; runs
#            made before that date had it on, and only kerr_a06_one stopped on it, phase R).
#            Between blocks the inverse Hessian is KEPT, and the next block restarts from the
#            identity only when the block lowered its loss, on its own sample, by less than 0.1%
#            (the restart rule, `RULE`; author's decision, 2026-12-09).  Every run made up to that
#            day used the rule it replaces: H carried only if the block ended below the PREVIOUS
#            block's loss, which across a redraw is a comparison between two samples -- H was lost
#            on sampling noise in 7-16% of the blocks of the Kerr runs, which ended the descent of
#            the second stages and, by accident, released first stages that were stuck
#            (Paper/notes/block_rule_report.md).  BLOCK_RULE=old reproduces those runs; the
#            phases whose runs must stay comparable with earlier ones say so themselves.
#            Phases A-H were run the OLD way (`chain`: Adam 5000, then separate
#            SSBroyden stages of 10000, 2 axisymmetric / 4 in 3-D, no plateau stop), and the paper's
#            numbers so far come from them.  The old way threw the inverse Hessian away at every stage
#            and, since each stage counted its iterations from 0, REPLAYED stage 1's point draws in
#            every later stage (Paper/NOTES.md, "One stage").  Never L-BFGS.
# What a phase tests is the ONLY thing it changes.
#
# Phases, in priority order (each run skipped when its report.json exists, resumed from ckpt.pkl):
#   A  Weyl rods, axisymmetric, in the recipe (they were trained 2026-09 with the full exact h
#      imposed on the inner sphere, 4096 points, Armijo): wr_prod, wr_unequal, wr_close4, wr_close35.
#      Chart rho_in = 1 (rods scaled by 1/rho_in_phys); shells [7.5,75], [4,40], [3.5,35] physical.
#   B  off-axis quadrupole, width or points?  qp_rot3 = width 20 at 16384, qp_rot4 = width 40 at
#      32768 changed both.  rp_w40_n16384 and rp_w20_n32768 separate them.
#   C  the spectral reference at S2 = -1/12: l <= 14, 48 radial (tag l14) on ab_none_w2's problem;
#      A - B of the two references (scripts/compare_refs.py); ab_none_w2, fn_nocom_w2, fn_tan_w2 graded
#      against both (grade_rotated_final / _l14), moments against l14.
#   D  seeds 1 and 2 of ab_none (with COM), fn_nocom (without), fn_tan (with, inner data in H^1).
#   E  the hard end, width 40 at 65536 points redrawn every 250 (the width-40 runs at 32768 overfit:
#      fresh/train 11 at -1/4, 170 at -0.30): hs_025_n65k, hs_030_n65k.
#   F  rotated Weyl (rods of wr_close35 tilted 45 deg) in the 3-D recipe: wr_rot45.
#
#   bash Paper/hub_recipe.sh [PHASES]          detached (setsid nohup); PHASES default ABCDEF
#   bash Paper/hub_recipe.sh --run [PHASES]    the work itself;  log logs/hub_recipe.log
#   SMOKE=1 bash Paper/hub_recipe.sh --run A   tiny points/iterations into runs/_smoke/ (pipeline check)
# Estimated on one A30: A 1.7 h, B 2.5 h, C 2 h, D 2.5 h, E 3 h, F 2.2 h.
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # <repo>/Stationary
cd "$HERE"
mkdir -p logs
if [ "${1:-}" != "--run" ]; then
    setsid nohup bash "$HERE/Paper/hub_recipe.sh" --run "${1:-ABCDEF}" >> logs/hub_recipe.log 2>&1 < /dev/null &
    echo "launched (pid $!); follow with:  tail -F $HERE/logs/hub_recipe.log"
    exit 0
fi
PHASES=${2:-ABCDEF}

PY="$HERE/.venv/bin/python"
export JAX_ENABLE_X64=1 MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=/tmp/jaxcache-$USER

# ----------------------------------------------------------------- the recipe
NUM=(--depth 6 --ckpt-every 500 --resample-every 500 --decay-feature --log-resources --no-figures
     --outer-bc robin --robin-orders h=3,lam=3 --no-robin-G
     --eq-weights compat=0,ricci=1,gauge=1,lam_eq=1 --scale-exps 3,4,3,4
     --outer-shell-fracs 1.0 --no-pin-h-robin --no-pin-lam)
AX=(--arch axisym_hybrid --width 20 --n-coll 16384 --n-bnd 1024 --n-bnd-outer 1024)
TD=(--arch hybrid --width 40 --n-coll 32768 --n-bnd 2048 --n-bnd-outer 2048)
QP=(--R0 0.5773502691896258 --rho-in 1.0 --rho-out 100.0 --inner-radius 1.0 --vtk-physical-inner 1.0
    --lam0 0.33333333333333337 --lam-inf 1.0 --ref-solution --ref-asymptotic 1.0
    --com-pin 1,1.5,3,10,30,100)
S2_Q=-0.08333333333333333
ADAM=(--steps 5000 --plateau-min-iters -1 --lbfgs-steps 0)
SSB=(--steps 0 --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 10000 --plateau-min-iters -1 --qn-gtol 0)
# the single-run scheme (`one`); the windows are calibrated on the histories of phases A-H (NOTES.md)
ONE=(--steps 5000 --adam-plateau-window 5 --adam-plateau-frac 0.3
     --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 40000
     --plateau-window 16 --plateau-frac 0.1 --plateau-min-iters -1 --snapshot-every 1000 --qn-gtol 0)
# the rule between quasi-Newton blocks, written out in every call so that a run does not depend on
# the code's default:  restart = keep H, restart from the identity after a block that gained less
# than 0.1% (the recipe);  keep = never restart;  old = the rule of the runs up to 2026-12-09.
# Since 2026-12-11 the recipe's rule also scales a block that starts from the identity,
# H0 = (f/|g|^2) I (--qn-identity-scale loss), in first trainings as in second stages -- one
# algorithm everywhere (author, 2026-12-11).  Phase q: no harm in a first training (3.75e-14
# against 5.87e-14 with the plain identity).  RULE_RESTART is the rule WITHOUT the scale: the
# phases that name it made their runs with the plain identity and keep it;
# BLOCK_RULE=restart_plain gives it to any other phase (the runs of 2026-12-09 to 2026-12-11).
RULE_RESTART=(--qn-like-for-like --qn-stuck-tol 1e-3)
RULE_KEEP=(--qn-like-for-like --qn-stuck-tol 0)
RULE_OLD=(--qn-old-block-rule)
case ${BLOCK_RULE:-restart} in
    restart) RULE=("${RULE_RESTART[@]}" --qn-identity-scale loss) ;;
    restart_plain) RULE=("${RULE_RESTART[@]}") ;;
    keep)    RULE=("${RULE_KEEP[@]}") ;;
    old)     RULE=("${RULE_OLD[@]}") ;;
    *) echo "BLOCK_RULE must be restart, restart_plain, keep or old"; exit 1 ;;
esac
NFRESH=5
SPEC_L14=(--nonlinear --ls 0,2,4,6,8,10,12,14 --n-radial 48 --n-coll 4000 --n-bnd 600 --iters 14 --tag l14)
R=runs
if [ "${SMOKE:-0}" = "1" ]; then          # the same pipeline, tiny: checks flags and tools only
    ADAM=(--steps 30 --plateau-min-iters -1 --lbfgs-steps 0)
    SSB=(--steps 0 --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 20 --qn-block 10 --plateau-min-iters -1)
    ONE=(--steps 30 --adam-plateau-window 5 --adam-plateau-frac 0.3 --qn-method ssbroyden --qn-linesearch wolfe
         --lbfgs-steps 20 --qn-block 10 --plateau-window 16 --plateau-frac 0.1 --plateau-min-iters -1)
    AX=(--arch axisym_hybrid --width 20 --n-coll 256 --n-bnd 64 --n-bnd-outer 64)
    TD=(--arch hybrid --width 40 --n-coll 256 --n-bnd 64 --n-bnd-outer 64)
    SPEC_L14=(--nonlinear --ls 0,2 --n-radial 6 --n-coll 300 --n-bnd 60 --iters 1 --tag l14smoke)
    NFRESH=1; R=runs/_smoke
fi
REF_FINAL=runs/ab_none_w2/specref_nonlinear_fine.npz      # l <= 10, 36 radial, final formulation
REF_L14=runs/ab_none_w2/specref_nonlinear_l14.npz
[ "${SMOKE:-0}" = "1" ] && REF_L14=runs/ab_none_w2/specref_nonlinear_l14smoke.npz
REF_025=runs/ms_s2_025_w2/specref_nonlinear_damp.npz       # l <= 14, 48 radial
REF_030=runs/ms_s2_030_w2/specref_nonlinear_big_l20.npz    # l <= 20, 48 radial
echo "=== hub_recipe $PHASES $(date -u '+%F %T UTC')  HEAD $(git rev-parse --short HEAD)  smoke=${SMOKE:-0}"
# A batch job whose node has a broken GPU falls back to the CPU without a word from JAX beyond a
# warning (ivb10, 2026-12-09: cuInit failed, recipe_X_s1 spent 1.5 h in its first block).  Stop instead.
if [ -n "${SLURM_JOB_ID:-}" ] && [ "${ALLOW_CPU:-0}" != "1" ]; then
    "$PY" -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform == 'gpu' else 1)" 2>/dev/null || {
        echo "!!! no GPU visible to JAX on $(hostname) (job $SLURM_JOB_ID): stopping.  ALLOW_CPU=1 overrides."
        curl -s -H "Title: hub_recipe $PHASES: no GPU" -d "no GPU visible to JAX on $(hostname), job $SLURM_JOB_ID stopped" \
            https://ntfy.sh/pinn-reula-f0798d1ec301 > /dev/null || true
        exit 1; }
fi

train() {   # train <name> <flags...>
    local name=$1; shift
    if [ -f "$R/$name/report.json" ]; then echo "--- $name: done, skipped"; return; fi
    local res=(); [ -f "$R/$name/ckpt.pkl" ] && res=(--resume auto) && echo "--- $name: resuming"
    echo "--- $name  $(date -u '+%T UTC')"
    "$PY" -u -m stationary.train --outdir "$R/$name" "$@" ${res[@]+"${res[@]}"}
}
chain() {   # chain <tag> <n stages> <flags...>: Adam, then n SSBroyden stages, then the fresh check
    local tag=$1 n=$2; shift 2
    train ${tag}_adam "$@" "${ADAM[@]}"
    local prev=${tag}_adam
    for i in $(seq 1 "$n"); do
        train ${tag}_w$i "$@" "${SSB[@]}" --init-from "$R/$prev/params.pkl"; prev=${tag}_w$i
    done
    [ -f "$R/$prev/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/$prev" --n $NFRESH
}
one() {     # one <tag> <flags...>: Adam + SSBroyden in ONE run (<tag>_one), then the fresh check
    local tag=$1; shift
    train ${tag}_one "$@" "${ONE[@]}" "${RULE[@]}"
    [ -f "$R/${tag}_one/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/${tag}_one" --n $NFRESH
}
grade() {   # grade <run> <ref> <tag>
    "$PY" -u scripts/grade_rotated.py "$1" --ref "$2" --tag "$3" || echo "!!! grade $1 $3 failed"
}
moments() { # moments <run> [<ref> <tag>]
    if [ $# -ge 3 ]; then "$PY" -u scripts/gh_moments_runs.py "$1" --ref "$2" --tag "$3" || echo "!!! moments $1 failed"
    else "$PY" -u scripts/gh_moments_runs.py "$1" || echo "!!! moments $1 failed"; fi
}
note() { curl -s -H "Title: hub_recipe $1" -d "$2" https://ntfy.sh/pinn-reula-f0798d1ec301 > /dev/null || true; }
weyl() {    # weyl <rho_in physical> <rods: half-length a, b, half-gap in physical units>: chart rho_in = 1
    "$PY" - "$@" <<'EOF'
import sys
r, a, b, g = map(float, sys.argv[1:])
print(f"--weyl --weyl-half-length {a/r!r} --weyl-half-length-b {b/r!r} --weyl-half-gap {g/r!r} "
      f"--rho-in 1.0 --rho-out 10.0 --vtk-physical-inner {r!r} --com-pin 1,1.5,3,6,10")
EOF
}

# ----------------------------------------------------------------- A: Weyl, axisymmetric
if [[ $PHASES == *A* ]]; then
    for v in "wr_prod:7.5 1 1 0.5" "wr_unequal:7.5 1 0.1 0.5" "wr_close4:4 1 0.1 0.5" "wr_close35:3.5 1 0.1 0.5"; do
        tag=${v%%:*}; read -r -a W <<< "$(weyl ${v#*:})"
        chain $tag 2 "${NUM[@]}" "${AX[@]}" "${W[@]}"
        moments $R/${tag}_w2
    done
    note A "Weyl rods in the recipe done (wr_prod, wr_unequal, wr_close4, wr_close35)"
fi
# ----------------------------------------------------------------- B: off-axis, width against points
if [[ $PHASES == *B* ]]; then
    ROT=(--lam-bc-axis 1,0,1 --lam-bc-S2 $S2_Q)
    chain rp_w40_n16384 4 "${NUM[@]}" "${QP[@]}" "${ROT[@]}" "${TD[@]}" --n-coll 16384 --n-bnd 1024 --n-bnd-outer 1024
    chain rp_w20_n32768 4 "${NUM[@]}" "${QP[@]}" "${ROT[@]}" "${TD[@]}" --width 20
    for r in rp_w40_n16384_w4 rp_w20_n32768_w4; do grade $R/$r $REF_FINAL final; moments $R/$r $REF_FINAL final; done
    note B "off-axis width/points pair done (rp_w40_n16384, rp_w20_n32768)"
fi
# ----------------------------------------------------------------- C: how good is the yardstick at -1/12?
if [[ $PHASES == *C* ]]; then
    [ -f "$REF_L14" ] || { echo "--- specref l14 on ab_none_w2  $(date -u '+%T UTC')"
                           "$PY" -u -m stationary.specref runs/ab_none_w2 "${SPEC_L14[@]}"; }
    "$PY" -u scripts/compare_refs.py runs/ab_none_w2 --a $REF_FINAL --b $REF_L14 --out fine_vs_l14 || true
    for r in ab_none_w2 fn_nocom_w2 fn_tan_w2; do
        grade runs/$r $REF_FINAL final; grade runs/$r $REF_L14 l14; moments runs/$r $REF_L14 l14
    done
    note C "-1/12 reference l14 and regrades done"
fi
# ----------------------------------------------------------------- D: seeds
if [[ $PHASES == *D* ]]; then
    for s in 1 2; do
        chain sd${s}_ab_none  2 "${NUM[@]}" "${QP[@]}" "${AX[@]}" --lam-bc-S2 $S2_Q --seed $s
        chain sd${s}_fn_nocom 2 "${NUM[@]}" "${QP[@]}" "${AX[@]}" --lam-bc-S2 $S2_Q --seed $s --com-pin ""
        chain sd${s}_fn_tan   2 "${NUM[@]}" "${QP[@]}" "${AX[@]}" --lam-bc-S2 $S2_Q --seed $s --inner-tangential
        for r in sd${s}_ab_none_w2 sd${s}_fn_nocom_w2 sd${s}_fn_tan_w2; do
            grade $R/$r $REF_FINAL final; moments $R/$r $REF_FINAL final
        done
    done
    note D "seeds 1, 2 of ab_none, fn_nocom, fn_tan done"
fi
# ----------------------------------------------------------------- E: the hard end, denser points
if [[ $PHASES == *E* ]]; then
    DENSE=(--width 40 --n-coll 65536 --n-bnd 4096 --n-bnd-outer 4096 --resample-every 250)
    [ "${SMOKE:-0}" = "1" ] && DENSE=(--width 40 --resample-every 250)
    chain hs_025_n65k 3 "${NUM[@]}" "${QP[@]}" "${AX[@]}" --lam-bc-S2 -0.25 "${DENSE[@]}"
    chain hs_030_n65k 3 "${NUM[@]}" "${QP[@]}" "${AX[@]}" --lam-bc-S2 -0.30 "${DENSE[@]}"
    grade $R/hs_025_n65k_w3 $REF_025 damp; moments $R/hs_025_n65k_w3 $REF_025 damp
    grade $R/hs_030_n65k_w3 $REF_030 big_l20; moments $R/hs_030_n65k_w3 $REF_030 big_l20
    note E "hard end at 65536 points done (hs_025_n65k, hs_030_n65k)"
fi
# ----------------------------------------------------------------- F: rotated Weyl, 3-D
if [[ $PHASES == *F* ]]; then
    read -r -a W <<< "$(weyl 3.5 1 0.1 0.5)"
    chain wr_rot45 4 "${NUM[@]}" "${TD[@]}" "${W[@]}" --weyl-rotate-deg 45
    moments $R/wr_rot45_w4
    note F "rotated Weyl in the 3-D recipe done (wr_rot45)"
fi
# ----------------------------------------------------------------- G, H: complete phase B's 2 x 2 (Mendieta)
# width 20 / 40 x 16384 / 32768 points.  qp_rot3 (20, 16384) and qp_rot4_n32768 (40, 32768) have the
# recipe's config exactly (config diff: only the later default fields), but were graded against an
# older reference: G regrades them against REF_FINAL.  H retrains (40, 32768) in the recipe, a
# reproduction check of qp_rot4.  Mendieta: sbatch ... --wrap "bash Paper/hub_recipe.sh --run G".
if [[ $PHASES == *G* ]]; then
    for r in qp_rot3_w4 qp_rot4_n32768_w4; do grade $R/$r $REF_FINAL final; moments $R/$r $REF_FINAL final; done
    note G "qp_rot3, qp_rot4_n32768 regraded against the final reference"
fi
if [[ $PHASES == *H* ]]; then
    ROT=(--lam-bc-axis 1,0,1 --lam-bc-S2 $S2_Q)
    chain rp_w40_n32768 4 "${NUM[@]}" "${QP[@]}" "${ROT[@]}" "${TD[@]}"
    grade $R/rp_w40_n32768_w4 $REF_FINAL final; moments $R/rp_w40_n32768_w4 $REF_FINAL final
    note H "rp_w40_n32768 (width 40, 32768 points, recipe) done"
fi
# ----------------------------------------------------------------- I, J: H^1 inner data off-axis, bigger network
# The author's note: at width 40 (rot_tan) the H^1 inner term slowed training and cost more than it
# gained.  Does a bigger network change that?  Width 60 at 65536 points (G/H: a wider network needs
# more points), without (I) and with (J) --inner-tangential; nothing else differs.  One job each.
# Width 60 has 19027 parameters: the dense SSBroyden inverse Hessian is 2.70 GB, over the default
# 2 GB cap (--qn-max-H-gb), under which train.py silently falls back to L-BFGS -- the first I/J runs
# (2026-11-08, moved to runs/_invalid/) did, and stalled at loss 2e-2.  The cap is raised here.
# Then the second and third attempts died RESOURCE_EXHAUSTED in SSBroyden's first step (a single
# 10-14 GiB request), at JAX's default 75% cap (17.7 GiB) and also at 95% (22.4 GiB): fragmentation of
# the BFC pool, not size.  With the plain CUDA allocator 20 iterations peak at 17.1 GiB (hub, 2026-11-09,
# ~/w60_memtest.sh, logs/w60_memtest.log).  So both settings, for I and J only.
W60=(--width 60 --n-coll 65536 --n-bnd 4096 --n-bnd-outer 4096 --qn-max-H-gb 4)
[[ $PHASES == *[IJL]* ]] && export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_ALLOCATOR=platform
if [[ $PHASES == *I* ]]; then
    ROT=(--lam-bc-axis 1,0,1 --lam-bc-S2 $S2_Q)
    one rp_w60_n65k "${NUM[@]}" "${QP[@]}" "${ROT[@]}" "${TD[@]}" "${W60[@]}"
    grade $R/rp_w60_n65k_one $REF_FINAL final; moments $R/rp_w60_n65k_one $REF_FINAL final
    note I "rp_w60_n65k done"
fi
if [[ $PHASES == *J* ]]; then
    ROT=(--lam-bc-axis 1,0,1 --lam-bc-S2 $S2_Q)
    # 2026-11-10 (author): J also gets the ROTATION gauge condition (losses.rot_flux, NOTES "The
    # off-axis error"), on the centre-of-mass spheres; it resumes its run from the checkpoint at
    # 22000 SSBroyden iterations, where it had crashed (OOM), with the condition added.
    one rp_w60_n65k_tan "${NUM[@]}" "${QP[@]}" "${ROT[@]}" "${TD[@]}" "${W60[@]}" --inner-tangential \
        --rot-pin 1,1.5,3,10,30,100
    grade $R/rp_w60_n65k_tan_one $REF_FINAL final; moments $R/rp_w60_n65k_tan_one $REF_FINAL final
    note J "rp_w60_n65k_tan done"
fi
# ----------------------------------------------------------------- K: Schwarzschild tests with Wolfe
# NOT the paper's Schwarzschild runs: with order 3 and p = (2,1,2) they leave errors ~2e-4 (2026-11-09).
# The paper's are order 2, Paper/commands_schwarzschild.sh (sx_*, on Mendieta).
# Paper/commands_schwarzschild.sh (Armijo, order-2 Robin on h, Gamma and P for all three) redone with
# the strong-Wolfe line search used everywhere else, and the outer conditions of the paper: order 3 on
# h and P; the first-order network, which has Gamma as an output, also gets the order-3 condition on
# Gamma.  Spherical ansatz, 20000 Adam + 2000 SSBroyden as before.
SCHW=(--R0 1.0 --rho-in 2.0 --rho-out 100.0 --outer-bc robin --ref-solution --ref-asymptotic 1.0
      --lam0 0.3819660112501051 --lam-inf 1.0 --width 64 --depth 4 --fourier 8 --decay-feature
      --n-coll 4096 --n-bnd 256 --steps 20000 --pde-ramp-steps 1000 --reweight-every 2000
      --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 2000 --plateau-min-iters -1
      --no-pin-h-robin --resample-every 500 --ckpt-every 500 --no-figures)
if [[ $PHASES == *K* ]]; then
    train sw_first_order "${SCHW[@]}" --arch sym --robin-source --robin-orders h=3,G=3,lam=3
    train sw_metric_manuf "${SCHW[@]}" --arch sym_hybrid --robin-source --robin-orders h=3,lam=3 --no-robin-G
    train sw_metric_real "${SCHW[@]}" --arch sym_hybrid --robin-orders h=3,lam=3 --no-robin-G
    note K "Schwarzschild tests with Wolfe done"
fi
# ----------------------------------------------------------------- L: the rotation condition on I's network
# Phase I's network (rp_w60_n65k_one, loss 1.6e-11) carries the axial l = 1 gauge mode with
# r = (2.2e-3, -1.7e-4, 5.0e-4).  L continues it with the rotation condition added (losses.rot_flux,
# on the centre-of-mass spheres) and nothing else changed: SSBroyden only, the same plateau rule and
# cap, snapshots every 1000.  The author's proposal, 2026-11-10.
if [[ $PHASES == *L* ]]; then
    # ROT is defined per phase: the first L run (2026-11-10 11:48) had it empty and so solved the
    # SPHERICAL problem (S2 = 0) from I's network; moved to runs/_invalid/rp_w60_n65k_rot_noS2.
    ROT=(--lam-bc-axis 1,0,1 --lam-bc-S2 $S2_Q)
    train rp_w60_n65k_rot "${NUM[@]}" "${QP[@]}" "${ROT[@]}" "${TD[@]}" "${W60[@]}" \
        --rot-pin 1,1.5,3,10,30,100 --init-from $R/rp_w60_n65k_one/params.pkl \
        --steps 0 --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 40000 \
        --plateau-window 16 --plateau-frac 0.1 --plateau-min-iters -1 --snapshot-every 1000
    [ -f "$R/rp_w60_n65k_rot/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/rp_w60_n65k_rot" --n $NFRESH
    grade $R/rp_w60_n65k_rot $REF_FINAL final; moments $R/rp_w60_n65k_rot $REF_FINAL final
    note L "rp_w60_n65k_rot (I + rotation condition) done"
fi
# ----------------------------------------------------------------- M: the rotation condition on the rotated Weyl
# wr_rot45_w4 (phase F, no rotation condition) carries the rotation mode at |r| ~ 1e-6, which alone
# gives dh ~ 3e-6 at the inner sphere -- the size of its error (NOTES, "Green identities with the
# Weyl gauge source").  M continues it with the rotation condition on its centre-of-mass spheres,
# target the exact solution's own flux (losses.rot_target, inner_bc = reference), nothing else
# changed: SSBroyden only, the plateau rule, snapshots every 1000.  Author's proposal, 2026-11-10.
if [[ $PHASES == *M* ]]; then
    read -r -a W <<< "$(weyl 3.5 1 0.1 0.5)"
    train wr_rot45_rot "${NUM[@]}" "${TD[@]}" "${W[@]}" --weyl-rotate-deg 45 \
        --rot-pin 1,1.5,3,6,10 --init-from $R/wr_rot45_w4/params.pkl \
        --steps 0 --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 40000 \
        --plateau-window 16 --plateau-frac 0.1 --plateau-min-iters -1 --snapshot-every 1000
    [ -f "$R/wr_rot45_rot/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/wr_rot45_rot" --n $NFRESH
    moments $R/wr_rot45_rot
    note M "wr_rot45_rot (rotated Weyl + rotation condition) done"
fi
# ----------------------------------------------------------------- N: Kerr, the stationary system
# g = -V (dt + omega)^2 + h/V: the network gets the twist potential psi as a sixth output (axisymmetric,
# untwisted metric), the equations gain the psi terms and the psi equation, and the inner data
# (induced metric, V, psi) come from Kerr in its closed-form harmonic chart w0 (stationary/kerr.py,
# Paper/notes/kerr_fluxes.tex).  M = 1, a = 0.6 with the inner sphere at rho = 2M, i.e. chart
# rho_in = 1, M = 0.5, a = 0.3; V >= 0.31 on it (outside the ergosphere).  Recipe network and training.
#   kerr_a06        the Weyl recipe (phase A): exact Robin source, rho_out = 10, harmonic gauge
#   kerr_a06_r100   the quadrupole recipe: homogeneous Robin conditions (no source), rho_out = 100,
#                   harmonic gauge
#   kerr_a06_wgt    kerr_a06_r100 in the weighted gauge div(a grad x^i) = 0, a = 1 + psi^2/V^2;
#                   only the gauge differs.  Its Kerr chart is not closed form, so it is graded by the
#                   chart-independent errors of scripts/grade_kerr.py (2026-12-08).
KERR=(--kerr --kerr-M 0.5 --kerr-a 0.3 --rho-in 1.0 --vtk-physical-inner 2.0)
if [[ $PHASES == *N* ]]; then
    one kerr_a06 "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 10.0 --com-pin 1,1.5,3,6,10
    one kerr_a06_r100 "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 100.0 --no-robin-source \
        --com-pin 1,1.5,3,10,30,100
    one kerr_a06_wgt "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 100.0 --no-robin-source \
        --com-pin 1,1.5,3,10,30,100 --gauge-source weighted
    for r in kerr_a06_one kerr_a06_r100_one kerr_a06_wgt_one; do
        "$PY" -u scripts/grade_kerr.py $R/$r || echo "!!! grade_kerr $r failed"
    done
    note N "Kerr runs done (kerr_a06, kerr_a06_r100, kerr_a06_wgt)"
fi
# ----------------------------------------------------------------- O: the Sobolev fit to Kerr (the ceiling)
# The recipe network fitted to exact Kerr in the H^2 norm (values, rho D, rho^2 D^2 of h, V, psi), no PDE:
# 500 Adam steps, then SSBroyden (Wolfe) in blocks of 500 with the points redrawn each block (16384, the
# run's n_coll).  Graded like the runs, plus each run's PINN loss (scripts/fit_kerr.py), 2026-12-09.
if [[ $PHASES == *O* ]]; then
    for v in "fit_kerr_a06:--rho-out 10.0 --com-pin 1,1.5,3,6,10" \
             "fit_kerr_a06_r100:--rho-out 100.0 --no-robin-source --com-pin 1,1.5,3,10,30,100"; do
        tag=${v%%:*}; read -r -a X <<< "${v#*:}"
        [ -f "$R/$tag/fit_kerr.json" ] && { echo "--- $tag: done, skipped"; continue; }
        echo "--- $tag  $(date -u '+%T UTC')"
        "$PY" -u scripts/fit_kerr.py --out "$R/$tag" -- "${NUM[@]}" "${AX[@]}" "${KERR[@]}" "${X[@]}" \
            || echo "!!! fit $tag failed"
    done
    note O "Sobolev fits to Kerr done"
fi
# ----------------------------------------------------------------- P: Kerr rho_out 100 WITH the Robin source
# kerr_a06_r100 with the exact (Kerr) Robin source kept on: only the source differs from kerr_a06_r100,
# only the shell (and the CoM spheres) from kerr_a06.  Separates the two causes of their 6x (2026-12-09).
if [[ $PHASES == *P* ]]; then
    one kerr_a06_r100_src "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 100.0 \
        --com-pin 1,1.5,3,10,30,100
    "$PY" -u scripts/grade_kerr.py $R/kerr_a06_r100_src_one || echo "!!! grade_kerr kerr_a06_r100_src_one failed"
    "$PY" -u scripts/kerr_error_multipoles.py $R/kerr_a06_r100_src_one || echo "!!! multipoles failed"
    note P "Kerr r100 with source done"
fi
# ----------------------------------------------------------------- Q: Manko-Novikov (Kerr + quadrupole)
# The stationary system on an exact solution that is NOT type D: Kerr (M 0.5, a 0.3) plus the
# Manko-Novikov quadrupole beta = 1 (extra M2 = -beta k^3 = -0.064, Kerr's own -0.045), in the
# Weyl-Papapetrou chart with the cylindrical gauge source (stationary/manko_novikov.py; checked by
# scripts/check_manko_novikov.py).  Same shell and settings as kerr_a06; graded against the exact
# fields in the same chart, and by scripts/geometry_stationary_runs.py (2026-12-09).
if [[ $PHASES == *Q* ]]; then
    one mn_b1 "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --mn-beta 1.0 --rho-out 10.0 --com-pin 1,1.5,3,6,10
    "$PY" -u scripts/grade_exact.py $R/mn_b1_one || echo "!!! grade_exact mn_b1_one failed"
    note Q "Manko-Novikov run done"
fi
# ----------------------------------------------------------------- R: kerr_a06 without the gradient stop
# kerr_a06_one ended at 28564 SSBroyden iterations with "stop=converged": the optimiser's ABSOLUTE
# test |grad|_2 <= qn_gtol = 1e-9, at loss 3.3e-15, and not the plateau rule (the only one of the logged
# runs that did; the curvature guards are already relative, scale_invariant).  kerr_a06_gtol0 is
# kerr_a06 with --qn-gtol 0, so only the plateau rule or the 40000 cap can stop it: was kerr_a06_one cut
# short?  Only the gradient tolerance differs (2026-12-09).  Since the same day --qn-gtol 0 is the
# recipe (ONE, SSB) and the code's default, so this run is simply kerr_a06 in the present recipe; the
# flag is repeated here so that the phase says what it tests.
if [[ $PHASES == *R* ]]; then
    one kerr_a06_gtol0 "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 10.0 --com-pin 1,1.5,3,6,10 --qn-gtol 0
    "$PY" -u scripts/grade_kerr.py $R/kerr_a06_gtol0_one || echo "!!! grade_kerr kerr_a06_gtol0_one failed"
    "$PY" -u scripts/kerr_error_multipoles.py $R/kerr_a06_gtol0_one || echo "!!! multipoles failed"
    note R "kerr_a06_gtol0 (kerr_a06 without the gradient stop) done"
fi
# ----------------------------------------------------------------- S: how the points are redrawn (on kerr_a06_r100)
# Base: kerr_a06_r100 (rho_out 100, homogeneous Robin, base draw log-uniform in rho, redrawn
# every 500, quasi-Newton blocks of 250).  Its error is broadband and sits next to the hole.  Three
# runs, each stating what it changes (2026-12-09):
#   kerr_a06_r100_rar        --rar-frac 0.5: half of every redraw selected by the residual
#                            (probability ~ d/<d> + 1 from a pool of 4x; Config.rar_frac);
#   kerr_a06_r100_rs100      redrawn every 100 instead of 500.  The quasi-Newton phase draws once per
#                            block, so the block is 100 too, and the plateau window is 40 blocks to
#                            keep the rule at 4000 iterations;
#   kerr_a06_r100_rar_rs100  both.
# Is the shorter interval more efficient?  Compare the fixed-sample loss against iterations and the
# wall time of the [qn] line, besides the errors (scripts/grade_kerr.py, kerr_error_multipoles.py).
# With a redraw every block the recipe's block rule (final loss against the previous block's, on
# another sample) is sampling noise: kerr_a06_r100_rs100 lost H in 16 of its last 30 blocks and was
# stopped as "stalled" at 12100 iterations, kerr_a06_r100_rar_rs100 at 11500.  Phase a repeats the
# first with --qn-like-for-like.
B=("${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 100.0 --no-robin-source --com-pin 1,1.5,3,10,30,100)
RS100=(--resample-every 100 --qn-block 100 --plateau-window 40); RSMOKE=()
if [ "${SMOKE:-0}" = "1" ]; then RS100=(--resample-every 5 --qn-block 5); RSMOKE=(--resample-every 10); fi
one_s() {   # one_s <tag> <flags after ONE...>: as `one` on kerr_a06_r100's flags, the extra flags AFTER the scheme's;
            # the block rule is the CALLER's to give (these phases are about it)
    local tag=$1; shift
    train ${tag}_one "${B[@]}" "${ONE[@]}" "$@"
    [ -f "$R/${tag}_one/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/${tag}_one" --n $NFRESH
    "$PY" -u scripts/grade_kerr.py $R/${tag}_one || echo "!!! grade_kerr ${tag}_one failed"
    "$PY" -u scripts/kerr_error_multipoles.py $R/${tag}_one || echo "!!! multipoles ${tag}_one failed"
}
if [[ $PHASES == *S* ]]; then
    one_s kerr_a06_r100_rar "${RULE_OLD[@]}" --rar-frac 0.5 "${RSMOKE[@]}"
    one_s kerr_a06_r100_rs100 "${RULE_OLD[@]}" "${RS100[@]}"
    one_s kerr_a06_r100_rar_rs100 "${RULE_OLD[@]}" --rar-frac 0.5 "${RS100[@]}"
    note S "kerr_a06_r100 with residual-weighted / shorter resampling done"
fi
# ----------------------------------------------------------------- a, b, c, e: the block rule
# --qn-like-for-like (name suffix hfix): a block's final loss is compared with its STARTING loss on
# the same sample, so a redraw never costs the inverse Hessian.  Nothing else changed; the runs
# without the suffix are the controls.
#   a  kerr_a06_r100_hfix            = kerr_a06_r100 (redrawn every 500, blocks of 250)
#        RESULT: stuck from block 29 (loss moving 1e-5 per block), plateau stop at 11250 iterations
#        with 8.6e-12 against 2.1e-13.  kerr_a06_r100_one was stuck the same way at blocks 33-34 and
#        the recipe's rule restarted it from the identity.
#      kerr_a06_r100_hfix_rs100      = kerr_a06_r100_rs100 (redrawn every 100, blocks of 100)
#   b  kerr_a06_r100_hfix_rar, kerr_a06_r100_hfix_rar_rs100 (--rar-frac 0.5)        [not run]
#   c  kerr_a06_hfix, kerr_a06_s1_hfix = kerr_a06_gtol0 (seed 0), kerr_a06_s1 (seed 1) [not run]
#   e  kerr_a06_r100_hfix_stuck      = kerr_a06_r100_hfix with --qn-stuck-tol 1e-3: a block that
#        lowered its loss by less than 0.1% restarts the next one from the identity -- the restart
#        of the recipe's rule, without the ones on sampling noise.
LFL=("${RULE_KEEP[@]}")
if [[ $PHASES == *a* ]]; then
    one_s kerr_a06_r100_hfix "${LFL[@]}" "${RSMOKE[@]}"
    one_s kerr_a06_r100_hfix_rs100 "${LFL[@]}" "${RS100[@]}"
    note a "kerr_a06_r100 with --qn-like-for-like done (hfix, hfix_rs100)"
fi
if [[ $PHASES == *b* ]]; then
    one_s kerr_a06_r100_hfix_rar "${LFL[@]}" --rar-frac 0.5 "${RSMOKE[@]}"
    one_s kerr_a06_r100_hfix_rar_rs100 "${LFL[@]}" --rar-frac 0.5 "${RS100[@]}"
    note b "kerr_a06_r100 with residual-weighted resampling and --qn-like-for-like done"
fi
if [[ $PHASES == *c* ]]; then
    for sd in 0 1; do
        tag=kerr_a06_hfix; [ $sd = 1 ] && tag=kerr_a06_s1_hfix
        RULE_SAVED=("${RULE[@]}"); RULE=("${RULE_KEEP[@]}")
        one $tag "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 10.0 --com-pin 1,1.5,3,6,10 --seed $sd
        RULE=("${RULE_SAVED[@]}")
        "$PY" -u scripts/grade_kerr.py $R/${tag}_one || echo "!!! grade_kerr ${tag}_one failed"
        "$PY" -u scripts/kerr_error_multipoles.py $R/${tag}_one || echo "!!! multipoles ${tag}_one failed"
    done
    note c "kerr_a06 seeds 0 and 1 with --qn-like-for-like done"
fi
if [[ $PHASES == *e* ]]; then
    one_s kerr_a06_r100_hfix_stuck "${RULE_RESTART[@]}" "${RSMOKE[@]}"
    note e "kerr_a06_r100_hfix_stuck (like-for-like, stuck blocks restart) done"
fi
# ----------------------------------------------------------------- T: a second seed of kerr_a06
# kerr_a06_s1 = kerr_a06 with --seed 1 (network initialisation and every point draw).  To compare with
# kerr_a06_gtol0 (seed 0 in the same recipe): are the amplitudes of the symmetry modes of the error
# (scale, shift, dM, da, NUT, the scaling of h; kerr_error_multipoles.py) set by the training path?
if [[ $PHASES == *T* ]]; then
    one kerr_a06_s1 "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 10.0 --com-pin 1,1.5,3,6,10 --seed 1
    "$PY" -u scripts/grade_kerr.py $R/kerr_a06_s1_one || echo "!!! grade_kerr kerr_a06_s1_one failed"
    "$PY" -u scripts/kerr_error_multipoles.py $R/kerr_a06_s1_one || echo "!!! multipoles failed"
    note T "kerr_a06_s1 (kerr_a06, seed 1) done"
fi
# ----------------------------------------------------------------- U, V: a second stage on kerr_a06_r100
# kerr_a06_r100_one (Kerr a = 0.6 M, rho_out 100, homogeneous Robin, harmonic gauge; width 20, 16384
# points; loss 2.1e-13, rms |dh| 2.2e-8, the error broadband at rho < 3) frozen, plus a correction
# network trained on the same loss (model.StagedCorrection, tests/test_staged_axisym.py):
#   h = h_0 + eps (h_c - delta), V = V_0 V_c^eps, psi = psi_0 + eps psi_c,  eps = 1e-8 (the first
#   stage's error), correction of width 40, depth 6, first-layer weights x3, last layer zero (the
#   stage starts exactly at the first stage); TWICE the points (32768 + 2048 + 2048); no Adam,
#   SSBroyden with the recipe's plateau rule.
# The October trial of a second stage (hub_stage.sh, 3-D, 8192 points) overfitted: fresh/training loss
# 95 to 2e5.  What is different here: the point count, a first stage that had stalled, the zero start.
#   U  kerr_a06_r100_st2      the recipe's sampling (log-uniform in rho, redrawn every 500);
#   V  kerr_a06_r100_st2_rar  --rar-frac 0.5, redrawn every 100 (blocks of 100, window 40).
# To read first: the fixed-sample loss after 2000 iterations against its start (a stage that has not
# fallen by then rarely does) and the fresh/training ratio (2026-12-09).
STG=(--steps 0 --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 40000 --plateau-window 16
     --plateau-frac 0.1 --plateau-min-iters -1 --snapshot-every 1000 --qn-gtol 0)
ST_NET=(--width 40 --n-coll 32768 --n-bnd 2048 --n-bnd-outer 2048)
ST_RS=(--rar-frac 0.5 --resample-every 100 --qn-block 100 --plateau-window 40)
if [ "${SMOKE:-0}" = "1" ]; then
    STG=(--steps 0 --qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 20 --qn-block 10 --plateau-window 16
         --plateau-frac 0.1 --plateau-min-iters -1 --qn-gtol 0)
    ST_NET=(--width 8 --n-coll 512 --n-bnd 128 --n-bnd-outer 128)
    ST_RS=(--rar-frac 0.5 --resample-every 5 --qn-block 5)
fi
stage2() {  # stage2 <tag> <extra flags...>: the second stage on kerr_a06_r100_one, then its gradings
    local tag=$1; shift
    [ -f "$R/kerr_a06_r100_one/report.json" ] || { echo "!!! $tag: no first stage $R/kerr_a06_r100_one"; return; }
    train $tag "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --rho-out 100.0 --no-robin-source \
        --com-pin 1,1.5,3,10,30,100 --stage-base $R/kerr_a06_r100_one --stage-eps 1e-8 \
        --stage-first-scale 3 "${ST_NET[@]}" "${STG[@]}" "$@"
    [ -f "$R/$tag/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/$tag" --n $NFRESH
    "$PY" -u scripts/grade_kerr.py $R/$tag || echo "!!! grade_kerr $tag failed"
    "$PY" -u scripts/kerr_error_multipoles.py $R/$tag || echo "!!! multipoles $tag failed"
}
# U and W (the recipe's block rule): kerr_a06_r100_st2 descended to 5.0e-16 by iteration 5750, lost
# its inverse Hessian at block 24 (a redraw) and stayed there; kerr_a06_r100_st2_rnd the same.
# V met a non-finite block at iteration 900 under the recipe's rule (kept as
# kerr_a06_r100_st2_rar_nan900) and was rerun with --qn-like-for-like.
#   d  kerr_a06_r100_st2_hfix = kerr_a06_r100_st2 with --qn-like-for-like, nothing else changed.
if [[ $PHASES == *U* ]]; then
    stage2 kerr_a06_r100_st2 "${RULE_OLD[@]}"
    note U "kerr_a06_r100_st2 (second stage on kerr_a06_r100_one, recipe sampling) done"
fi
if [[ $PHASES == *V* ]]; then
    stage2 kerr_a06_r100_st2_rar "${ST_RS[@]}" "${RULE_KEEP[@]}"
    note V "kerr_a06_r100_st2_rar (second stage, residual-weighted, redrawn every 100) done"
fi
# W: the control for the zero start.  kerr_a06_r100_st2_rnd = kerr_a06_r100_st2 with the correction's last
# layer drawn at random (standard deviation 1e-2, as in the October trial) instead of zero; only the
# initialisation of that layer differs.  Is the zero start better (final loss and error, iterations)?
if [[ $PHASES == *W* ]]; then
    stage2 kerr_a06_r100_st2_rnd "${RULE_OLD[@]}" --stage-out-std 1e-2
    note W "kerr_a06_r100_st2_rnd (second stage, random last layer) done"
fi
if [[ $PHASES == *d* ]]; then
    stage2 kerr_a06_r100_st2_hfix "${RULE_KEEP[@]}"
    note d "kerr_a06_r100_st2_hfix (second stage, --qn-like-for-like) done"
fi
# ----------------------------------------------------------------- X, Y, Z: Manko-Novikov at rho_out 100, aligned and tilted
# The known-solution test of the FULL stationary system.  Manko-Novikov with the same Kerr part as the
# Kerr runs (M 0.5, a 0.3: a/M = 0.6) and beta = 1, on the shell of the quadrupole runs (rho_out 100,
# CoM spheres 1, 1.5, 3, 10, 30, 100), with the outer Robin condition source-free and with its exact
# source.  The source-free condition is violated by the exact solution at 1e-6 on rho_out = 10 and at
# 1e-11 on rho_out = 100 (scripts/grade_exact.py prints it), so the pair is made at 100, where the
# difference to the exact solution is the solver's error in both.  gamma is in closed form since
# 2026-12-09 (stationary/manko_novikov.py), so these cost what a Kerr run costs.
#   X  aligned, axisymmetric network (width 20, 16384 points), the twins of kerr_a06_r100 and
#      kerr_a06_r100_src:  mn_b1_r100 (source-free),  mn_b1_r100_src (exact source);
#   Y  mn_b1_rot45_r100      spin axis tilted 45 deg in the z-x plane (--rotate-deg 45), 3-D network
#                            (width 40, 32768 + 2048 + 2048 points), source-free; the cylindrical gauge
#                            source is rotated with the axis; rotation condition on the CoM spheres;
#   Z  mn_b1_rot45_r100_src  the same with the exact outer source.  Only the source differs from Y.
# Graded by scripts/grade_exact.py (errors against the exact fields in the same chart, by region;
# surface mass; centre-of-mass and rotation fluxes).
MN=("${KERR[@]}" --mn-beta 1.0 --rho-out 100.0 --com-pin 1,1.5,3,10,30,100)
mn_one() {  # mn_one <tag> <flags...>: `one`, then the grading against the exact solution
    one "$@"
    "$PY" -u scripts/grade_exact.py $R/${1}_one || echo "!!! grade_exact ${1}_one failed"
}
# Other seeds of X, Y, Z (network initialisation and every point draw):  SEED=1 bash ... --run X  gives
# mn_b1_r100_s1, mn_b1_r100_src_s1, and likewise mn_b1_rot45_r100_s1, mn_b1_rot45_r100_src_s1 for Y, Z.
# Asked for 2026-12-09: does the outer source lower the error of V and of the mass beyond rho = 10
# (seen in both pairs of seed 0, by 3 to 13), or is that one run's accident?
# These pairs are compared with seed 0, made under the old block rule: they keep it (RULE below).
SFX=""; SEEDF=()
if [ "${SEED:-0}" != "0" ]; then SFX=_s$SEED; SEEDF=(--seed "$SEED"); fi
RULE_SAVED=("${RULE[@]}"); [[ $PHASES == *[XYZ]* ]] && RULE=("${RULE_OLD[@]}")
if [[ $PHASES == *X* ]]; then
    mn_one mn_b1_r100$SFX "${NUM[@]}" "${AX[@]}" "${MN[@]}" --no-robin-source ${SEEDF[@]+"${SEEDF[@]}"}
    mn_one mn_b1_r100_src$SFX "${NUM[@]}" "${AX[@]}" "${MN[@]}" ${SEEDF[@]+"${SEEDF[@]}"}
    note X "aligned Manko-Novikov at rho_out 100 done (mn_b1_r100$SFX, mn_b1_r100_src$SFX)"
fi
if [[ $PHASES == *Y* ]]; then
    mn_one mn_b1_rot45_r100$SFX "${NUM[@]}" "${TD[@]}" "${MN[@]}" --rotate-deg 45 \
        --rot-pin 1,1.5,3,10,30,100 --no-robin-source ${SEEDF[@]+"${SEEDF[@]}"}
    note Y "tilted Manko-Novikov, source-free, done (mn_b1_rot45_r100$SFX)"
fi
if [[ $PHASES == *Z* ]]; then
    mn_one mn_b1_rot45_r100_src$SFX "${NUM[@]}" "${TD[@]}" "${MN[@]}" --rotate-deg 45 \
        --rot-pin 1,1.5,3,10,30,100 ${SEEDF[@]+"${SEEDF[@]}"}
    note Z "tilted Manko-Novikov with the exact outer source done (mn_b1_rot45_r100_src$SFX)"
fi
RULE=("${RULE_SAVED[@]}")
# ----------------------------------------------------------------- f, g: second stages on the tilted Manko-Novikov runs
# The second stage of the 3-D stationary network (model.StagedCorrection with a HybridNet correction,
# tests/test_staged_3d.py), on the two tilted runs of seed 0, each with its own outer condition:
#   f  mn_b1_rot45_r100_st2_rar      on mn_b1_rot45_r100_one      (source-free);
#   g  mn_b1_rot45_r100_src_st2_rar  on mn_b1_rot45_r100_src_one  (exact outer source).
# Everything as in kerr_a06_r100_st2_rar, the second stage that reached 2.5e-11 on Kerr (phase V):
# no Adam, zero last layer, first-layer scale 3, twice the first stage's points, residual-selected
# sampling redrawn every 100 (ST_RS), the same-sample block rule (--qn-like-for-like).  What differs
# is what the 3-D network needs: the correction's width ST3_WIDTH = 60 (19088 parameters, inverse
# Hessian 2.7 GB, --qn-max-H-gb 4) with the points split over TWO cards (--shard-coll; submit with
# --gres=gpu:2; author, 2026-12-09).  The Kerr stage had twice its first stage's width; here 80 is
# out of reach (an inverse Hessian of 9 GB, with its temporaries more than a card), and 60 at 65536
# points did not fit ONE 24 GB card next to the first stage (probe 1194693).  ST3_WIDTH=40 without
# --shard-coll fits one card (probe 1194694).  eps = 3e-7: 0.022 sqrt(first-stage loss) is 3.9e-7
# and 3.5e-7 (phase h's rule).
#   PROBE=<n> bash ... --run f   the first n iterations only, into <tag>_w<width>_probe (timing and
#                                the first blocks, on the short partition, before the full run).
# The rule of the second stages of phases f-i, p: the recipe's (the restart rule), since 2026-12-11
# (author: "there is no reason to have different rules, it is the same algorithm").  Phase m showed
# that it does no harm in a stage: kerr_a06_r100_st2_rar_restart ended where "never restart" had
# (3.2e-19 against 1.6e-19), and the plain stage kerr_a06_r100_st2_restart went below it.  With it,
# a block that starts from the identity starts from (f/|g|^2) I (--qn-identity-scale loss): the
# stages wr_prod_st2_rar and wr_close35_st2_rar could not take their first step from I.
# The stages made up to 2026-12-10 ran with "never restart" and the plain identity;
# ST_OLD=1 keeps that (to resume one of them unchanged).
ST_RULE=("${RULE_RESTART[@]}" --qn-identity-scale loss)
[ "${ST_OLD:-0}" = "1" ] && ST_RULE=("${RULE_KEEP[@]}")
ST3_WIDTH=${ST3_WIDTH:-60}
ST3_NET=(--width $ST3_WIDTH --qn-max-H-gb 4 --n-coll 65536 --n-bnd 4096 --n-bnd-outer 4096)
# Two cards cost time: 4.5 s per iteration at width 60 (probe 1194717, 300 iterations in 1342 s)
# against 1.3 s at width 40 on one (probe 1194694).  The cap is 30000 iterations there, so that the
# run ends inside the 48 h of the partition (the Kerr stage stopped by itself at 24900).
ST3_CAP=(); [ "$ST3_WIDTH" -gt 40 ] && ST3_NET+=(--shard-coll) && ST3_CAP=(--lbfgs-steps 30000)
# width 60: the plain CUDA allocator, as phases I, J, L (fragmentation of the default pool)
[[ $PHASES == *[fgi]* ]] && export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_ALLOCATOR=platform
[ "${SMOKE:-0}" = "1" ] && ST3_NET=(--width 8 --n-coll 512 --n-bnd 128 --n-bnd-outer 128)
stage2_tilted() {  # stage2_tilted <first stage> <tag> <extra flags...>
    local base=$1 tag=$2; shift 2
    local probe=()
    [ "$ST3_WIDTH" != 60 ] && tag=${tag}_w$ST3_WIDTH          # 60 is the stage; other widths say so
    if [ -n "${PROBE:-}" ]; then tag=${tag}_probe; probe=(--lbfgs-steps "$PROBE"); fi
    [ -f "$R/$base/report.json" ] || { echo "!!! $tag: no first stage $R/$base"; return; }
    train $tag "${NUM[@]}" "${TD[@]}" "${MN[@]}" --rotate-deg 45 --rot-pin 1,1.5,3,10,30,100 \
        --stage-base $R/$base --stage-eps 3e-7 --stage-first-scale 3 "${ST3_NET[@]}" "${STG[@]}" \
        "${ST_RS[@]}" "${ST_RULE[@]}" ${ST3_CAP[@]+"${ST3_CAP[@]}"} "$@" ${probe[@]+"${probe[@]}"}
    [ -f "$R/$tag/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/$tag" --n $NFRESH
    "$PY" -u scripts/grade_exact.py $R/$tag || echo "!!! grade_exact $tag failed"
}
if [[ $PHASES == *f* ]]; then
    stage2_tilted mn_b1_rot45_r100_one mn_b1_rot45_r100_st2_rar --no-robin-source
    note f "mn_b1_rot45_r100_st2_rar (second stage on the tilted Manko-Novikov run, source-free) done"
fi
if [[ $PHASES == *g* ]]; then
    stage2_tilted mn_b1_rot45_r100_src_one mn_b1_rot45_r100_src_st2_rar
    note g "mn_b1_rot45_r100_src_st2_rar (second stage on the tilted run with the exact outer source) done"
fi
# ----------------------------------------------------------------- h: a second stage on every axisymmetric first stage
# Author, 2026-12-09: every paper run gets a second stage, the axisymmetric ones first, with the
# settings that are known to work -- those of kerr_a06_r100_st2_rar (phase V: no Adam, zero last
# layer, first-layer scale 3, width 40 at 32768 + 2048 + 2048 points = twice the first stage's,
# residual-selected sampling redrawn every 100, the same-sample block rule).  The first stages all
# have width 20 at 16384 points.  Each stage takes its problem from its first stage's config.json
# (--config-from), so nothing of the problem is retyped here; with these flags on kerr_a06_r100_one
# that gives the config of kerr_a06_r100_st2_rar (checked, 2026-12-09).
#   eps = 0.022 sqrt(final loss of the first stage), to one digit: 1e-8 for kerr_a06_r100_one, and
#   0.4 to 0.5 of the rms error of h in the runs where that is known.
#   ST2_BASE="<first stages>" bash ... --run h   chooses them (default: all thirteen); the stage of
#   <name>_one or <name>_w2 is <name>_st2_rar.
# Not here: the hard end (phase i) and the static 3-D runs.
ST2_ALL="wr_prod_w2 wr_unequal_w2 wr_close4_w2 wr_close35_w2 ab_none_w2 ms_s2h_w2 ms_s2d_w2
         kerr_a06_one kerr_a06_r100_src_one kerr_a06_wgt_one mn_b1_one mn_b1_r100_one mn_b1_r100_src_one"
stage2_of() {  # stage2_of <first stage> [<flags>...]: its second stage, then the gradings of its family
    local base=$1 tag eps; shift
    tag=${base%_one}; tag=${tag%_w2}; tag=${tag%_w3}_st2_rar
    tag=${ST_TAG:-$tag}                                      # a variant of a stage names itself
    local probe=()
    if [ -n "${PROBE:-}" ]; then tag=${tag}_probe; probe=(--lbfgs-steps "$PROBE"); fi
    [ -f "$R/$base/report.json" ] || { echo "!!! $tag: no first stage $R/$base"; return; }
    eps=$("$PY" -c "import json, sys; print('%.0e' % (0.022 * json.load(open(sys.argv[1]))['final_loss'] ** 0.5))" "$R/$base/report.json")
    echo "--- $tag: second stage on $base, eps $eps"
    train $tag --config-from $R/$base --stage-base $R/$base --stage-eps $eps --stage-first-scale 3 \
        "${ST_NET[@]}" "${STG[@]}" "${ST_RS[@]}" "${ST_RULE[@]}" "$@" ${probe[@]+"${probe[@]}"}
    [ -f "$R/$tag/fresh_samples.json" ] || "$PY" -u scripts/fresh_sample_loss.py "$R/$tag" --n $NFRESH
    case $base in
        hs_025*) grade $R/$tag $REF_025 damp; moments $R/$tag $REF_025 damp ;;
        hs_030*) grade $R/$tag $REF_030 big_l20; moments $R/$tag $REF_030 big_l20 ;;
        mn_*)   "$PY" -u scripts/grade_exact.py $R/$tag || echo "!!! grade_exact $tag failed" ;;
        kerr_*) "$PY" -u scripts/grade_kerr.py $R/$tag || echo "!!! grade_kerr $tag failed"
                "$PY" -u scripts/kerr_error_multipoles.py $R/$tag || echo "!!! multipoles $tag failed" ;;
        wr_*)   moments $R/$tag ;;
        *)      # quadrupole data: against the spectral reference of its own amplitude
                grade $R/$tag $R/$base/specref_nonlinear_fine.npz final
                moments $R/$tag $R/$base/specref_nonlinear_fine.npz final ;;
    esac
}
if [[ $PHASES == *h* ]]; then
    for b in ${ST2_BASE:-$ST2_ALL}; do stage2_of $b; done
    note h "second stages done: ${ST2_BASE:-all thirteen axisymmetric runs}"
fi
# ----------------------------------------------------------------- i: second stages on the hard end, two cards
# hs_025_n65k_w3 and hs_030_n65k_w3 (S2 = -1/4, -0.30) are width 40 at 65536 + 4096 + 4096 points.
# Phase h's rule (twice the width, twice the points) gives width 80 at 131072: the points fit split
# over two cards (--shard-coll, --gres=gpu:2; author, 2026-12-09), the width does not -- 33125
# parameters are an inverse Hessian of 8.8 GB, which with the update's temporaries is more than a
# card.  So width 60 (18845 parameters, 2.8 GB), the widest that has run here (phases I, J, L).
# Everything else as phase h.  ST2_BASE chooses one of the two; PROBE=<n> as in phases f, g.
# 3.8 s per iteration (probe 1194718, 300 in 1130 s); cap 30000 iterations as in phases f, g.
HS_NET=(--width 60 --qn-max-H-gb 4 --n-coll 131072 --n-bnd 8192 --n-bnd-outer 8192 --shard-coll
        --lbfgs-steps 30000)
[ "${SMOKE:-0}" = "1" ] && HS_NET=(--width 8 --n-coll 512 --n-bnd 128 --n-bnd-outer 128 --shard-coll)
if [[ $PHASES == *i* ]]; then
    for b in ${ST2_BASE:-hs_025_n65k_w3 hs_030_n65k_w3}; do stage2_of $b "${HS_NET[@]}"; done
    note i "second stages on the hard end done: ${ST2_BASE:-hs_025_n65k_w3 hs_030_n65k_w3}"
fi
# ----------------------------------------------------------------- j, k, m: the restart rule, confirmation runs
# For the report to the colleagues (Paper/notes/block_rule_report.md), 2026-12-09.  So far the restart
# rule has ONE run (kerr_a06_r100_hfix_stuck_one, the lowest loss of the three rules on that
# problem, by 3.6 -- inside the spread between seeds, 13).
#   j  SEED=1|2: kerr_a06_r100 with that seed under the three rules, nothing else differing:
#        kerr_a06_r100_old_s<n>, kerr_a06_r100_keep_s<n>, kerr_a06_r100_restart_s<n>;
#   k  the three aligned Manko-Novikov runs of seed 0 under the restart rule (old rule: mn_b1_one,
#      mn_b1_r100_one, mn_b1_r100_src_one; never restart: the *_hfix_one runs):
#        mn_b1_restart, mn_b1_r100_restart, mn_b1_r100_src_restart;
#   m  the Kerr second stage under the restart rule, everything else as kerr_a06_r100_st2_rar
#      (never restart; 1.6e-19, flat from iteration 20000):  kerr_a06_r100_st2_rar_restart.
#      Does the rule work where it has not run, and was that flat end a stuck state?
if [[ $PHASES == *j* ]]; then
    sd=${SEED:?phase j needs SEED=1 or 2}
    one_s kerr_a06_r100_old_s$sd     --seed $sd "${RULE_OLD[@]}" "${RSMOKE[@]}"
    one_s kerr_a06_r100_restart_s$sd --seed $sd "${RULE_RESTART[@]}" "${RSMOKE[@]}"
    one_s kerr_a06_r100_keep_s$sd    --seed $sd "${RULE_KEEP[@]}" "${RSMOKE[@]}"
    note j "kerr_a06_r100 seed $sd under the three block rules done"
fi
if [[ $PHASES == *k* ]]; then
    RULE_SAVED=("${RULE[@]}"); RULE=("${RULE_RESTART[@]}")
    one mn_b1_restart "${NUM[@]}" "${AX[@]}" "${KERR[@]}" --mn-beta 1.0 --rho-out 10.0 --com-pin 1,1.5,3,6,10
    "$PY" -u scripts/grade_exact.py $R/mn_b1_restart_one || echo "!!! grade_exact mn_b1_restart_one failed"
    mn_one mn_b1_r100_restart "${NUM[@]}" "${AX[@]}" "${MN[@]}" --no-robin-source
    mn_one mn_b1_r100_src_restart "${NUM[@]}" "${AX[@]}" "${MN[@]}"
    RULE=("${RULE_SAVED[@]}")
    note k "aligned Manko-Novikov under the restart rule done"
fi
if [[ $PHASES == *m* ]]; then
    stage2 kerr_a06_r100_st2_rar_restart "${ST_RS[@]}" "${RULE_RESTART[@]}"
    # 2026-12-10: and the plain second stage (uniform points, redrawn every 500) under the restart
    # rule, the partner of kerr_a06_r100_st2 (old rule) and kerr_a06_r100_st2_hfix (never restart)
    stage2 kerr_a06_r100_st2_restart "${RULE_RESTART[@]}"
    note m "kerr_a06_r100_st2_rar_restart, kerr_a06_r100_st2_restart (second stages, restart rule) done"
fi
# ----------------------------------------------------------------- n: Manko-Novikov in the weighted gauge
# Author, 2026-12-10: "a run with the new harmonic condition and the corresponding center of mass ...
# the same boundary data as MN but with the other gauge and then compare geometric quantities".
#   mn_b1_r100_wgt[_s<n>]      mn_b1_r100 (source-free outer conditions, rho_out 100) with
#                              --gauge-source weighted: div(a grad x^i) = 0, a = 1 + psi^2/V^2 (the
#                              harmonic gauge of a^2 h), and its conserved centre-of-mass flux
#                              (losses.com_flux: G/2 = ln|E|/2 with the weight a).  The inner data are
#                              the same: V, psi and the induced metric of the Weyl-Papapetrou sphere.
#   mn_b1_r100_restart[_s<n>]  its partner in the cylindrical gauge, same seed, same block rule (the
#                              recipe's; seed 0 exists from phase k and is only graded again).
# The exact solution is not known in the weighted chart, so both are graded by chart-independent
# quantities: grade_exact.py (metric invariants at the point of equal Ernst potential, surface mass)
# and geometry_stationary_runs.py --match-ernst (4-D curvature against the exact one at that point).
# SEED=<n> for other seeds (kerr_a06_wgt was one run, 10x worse than its harmonic twin: inside the
# spread between seeds or not?).
if [[ $PHASES == *n* ]]; then
    # the runs of this phase were made with the plain identity; a new seed must match them
    RULE_SAVED=("${RULE[@]}"); RULE=("${RULE_RESTART[@]}")
    NS=""; NSF=()
    if [ "${SEED:-0}" != "0" ]; then NS=_s$SEED; NSF=(--seed "$SEED"); fi
    one mn_b1_r100_wgt$NS "${NUM[@]}" "${AX[@]}" "${MN[@]}" --no-robin-source --gauge-source weighted \
        ${NSF[@]+"${NSF[@]}"}
    one mn_b1_r100_restart$NS "${NUM[@]}" "${AX[@]}" "${MN[@]}" --no-robin-source ${NSF[@]+"${NSF[@]}"}
    # 2026-12-11: and the plain harmonic gauge on the same data (mn_b1_r100_harm).  The cylindrical
    # chart is not harmonic, so weighted against cylindrical changes two things; weighted against
    # harmonic changes only the weight a (as kerr_a06_wgt against kerr_a06_r100).  The
    # centre-of-mass flux of this configuration vanishes on every sphere by its symmetries, in
    # either gauge, so the target 0 is exact here too.
    one mn_b1_r100_harm$NS "${NUM[@]}" "${AX[@]}" "${MN[@]}" --no-robin-source --gauge-source none \
        ${NSF[@]+"${NSF[@]}"}
    for r in mn_b1_r100_wgt${NS}_one mn_b1_r100_restart${NS}_one mn_b1_r100_harm${NS}_one; do
        [ -f "$R/$r/geometry_stationary_matched.json" ] && [ -f "$R/$r/grade_exact.json" ] && continue
        "$PY" -u scripts/grade_exact.py $R/$r || echo "!!! grade_exact $r failed"
        "$PY" -u scripts/geometry_stationary_runs.py $R/$r --match-ernst || echo "!!! geometry $r failed"
    done
    RULE=("${RULE_SAVED[@]}")
    note n "Manko-Novikov in the weighted gauge and its cylindrical partner done (seed ${SEED:-0})"
fi
# ----------------------------------------------------------------- p: stages that failed at their start
# wr_prod_st2_rar (9e-15 -> 9e3 in one block) and wr_close35_st2_rar (no step taken), 2026-12-10:
# from H = I the first step -g changes the loss by |g|^2 ~ 1e-30, below its rounding.  Rerun with
# the stages' settings as they now are (ST_RULE: the restart rule and the identity scaled by the
# loss); the failed runs are in runs/_invalid/.  ST2_BASE chooses others.
#   p   <name>_st2_rar for wr_prod_w2 and wr_close35_w2 (ST2_BASE);
#   q   the same start in a FIRST training: kerr_a06_r100 under the restart rule with
#       --qn-identity-scale loss, seed 0 (partner: kerr_a06_r100_hfix_stuck_one, 5.9e-14) -- if it
#       does no harm there, one setting serves every phase.
#   r   mn_b1_r100_st2_rar again (the stage whose loss no longer meant anything: 70-95% gained per
#       block on its own points, undone by the next sample), with the points changed: ST_PTS.
if [[ $PHASES == *p* ]]; then
    for b in ${ST2_BASE:-wr_prod_w2 wr_close35_w2}; do stage2_of $b; done
    note p "stages rerun with the scaled identity: ${ST2_BASE:-wr_prod_w2 wr_close35_w2}"
fi
if [[ $PHASES == *r* ]]; then
    # one thing changed per run against mn_b1_r100_st2_rar_v2 (= the stage with the settings as
    # they now are: restart rule, scaled identity; the run of 2026-12-10 had neither)
    case ${ST_PTS:?phase r needs ST_PTS=base|n65k|axf|uni} in
        base) ST_TAG=mn_b1_r100_st2_rar_v2   stage2_of mn_b1_r100_one ;;
        n65k) ST_TAG=mn_b1_r100_st2_rar_n65k stage2_of mn_b1_r100_one --n-coll 65536 --n-bnd 4096 --n-bnd-outer 4096 ;;
        axf)  ST_TAG=mn_b1_r100_st2_rar_axf  stage2_of mn_b1_r100_one --axis-floor 0.01 ;;
        uni)  ST_TAG=mn_b1_r100_st2_uni      stage2_of mn_b1_r100_one --rar-frac 0 --resample-every 500 \
                  --qn-block 250 --plateau-window 16 ;;
        *) echo "!!! ST_PTS=$ST_PTS unknown" ;;
    esac
    note r "mn_b1_r100 second stage, points variant $ST_PTS, done"
fi
if [[ $PHASES == *q* ]]; then
    one_s kerr_a06_r100_restart_idl "${RULE_RESTART[@]}" --qn-identity-scale loss "${RSMOKE[@]}"
    note q "kerr_a06_r100_restart_idl (first training with the scaled identity) done"
fi
echo "=== hub_recipe $PHASES finished $(date -u '+%F %T UTC')"
note done "phases $PHASES finished"

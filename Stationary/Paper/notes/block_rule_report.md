# The rule between quasi-Newton blocks: what we found and what we changed

Stationary PINN project, 2026-12-10 (first version 2026-12-09). A PDF of this report:
`block_rule_report.pdf`.

## 1. Summary

1. Our quasi-Newton phase (SSBroyden) runs in blocks of a few hundred iterations, with the
   collocation points redrawn between blocks. After each block the driver decides whether the next
   block inherits the inverse Hessian estimate H or restarts from the identity.
2. The rule we had used in every run made that decision by comparing a block's final loss with the
   previous block's final loss. After a redraw the two are measured on different points, so the
   comparison is sampling noise. H was thrown away in about one block in ten late in every run.
3. That had two opposite effects. In a slowly descending run it ended the descent: a second-stage
   run stopped falling at the first such reset, 40 times above where it otherwise got. In a run
   that was stuck it helped, by accident: the reset is what released it.
4. We have removed that rule. The new one: **H is always carried, and the next block restarts
   from the identity only if the block lowered its loss, on its own points, by less than 0.1%.**
5. Tested on Kerr with three seeds under each of the three behaviours (old rule, never restart,
   new rule) and on two Kerr-plus-quadrupole problems, the new rule gave the lowest loss in every
   case but one tie: 3 to 12 times below the old rule on Kerr and 140 times on the first
   quadrupole problem, with errors 1.6 to 14 times smaller. Its results vary least between seeds.
   In a second stage it behaves like never restarting. It costs iterations: the first training no
   longer stops by itself before our cap.

## 2. Setting

1. **Problem.** Stationary vacuum Einstein equations on a spherical shell, in the quotient
   formulation: a 3-metric h, the norm V of the Killing field and its twist potential psi. The test
   case is Kerr with a/M = 0.6, inner sphere at rho = 1 (2M), outer sphere at rho = 100, where the
   exact solution gives the error.
2. **Network.** Metric only, axisymmetric, depth 6, width 20 (2306 parameters), double precision.
3. **Points.** 16384 collocation points, log-uniform in radius, redrawn every 500 iterations.
4. **Training.** Adam (up to 5000 steps), then SSBroyden with a strong-Wolfe line search in blocks
   of 250 iterations, up to 40000. The phase stops when the best loss on a fixed sample has fallen
   by less than 10% over 16 blocks. No L-BFGS anywhere.
5. **Second stage.** A second, wider network (width 40) trained on the same loss as a correction to
   the frozen first one, scaled by the size of the first one's error (multi-stage training).

## 3. The old rule, and why it tosses a coin

After each block the driver asked "did this block lower the loss?" If yes, H went to the next
block. If no, the next block started from the identity, and three such blocks in a row ended the
phase as stalled.

"Lowered" meant: final loss below the **previous block's** final loss. Every second block starts
on new points. The loss of the same network on two samples differs by a few per cent, so once the
descent per block is below a few per cent the answer after a redraw is noise.

How often H was dropped, counted from the logs:

| runs | blocks in which H was dropped |
|---|---|
| Kerr, first training (several runs) | 7 to 16%, all after iteration 7500 |
| static test problems, late 10000-iteration phases | 10 or 11 of 40, about every second redraw |
| Kerr with a redraw every block | 16 of the last 30, then stopped as "stalled" |

## 4. What that did

![training loss against iteration under the three rules](../aux/block_rule.png)

1. **It ended a descent that was going well** (right panel, blue). The second stage was falling by
   a factor 1.2 to 1.5 per block. At block 24, after a redraw, the loss came out 0.3% above the
   previous block's (5.045e-16 against 5.031e-16). H was dropped and the loss never fell again. A
   repeat with a different initialisation of the correction did the same at the same block. With H
   always carried (orange) the same stage went on to 1.6e-17.
2. **It released a run that was stuck, by accident** (left and middle panels). Near 8e-12 the
   first training enters a state in which every curvature pair is accepted, the line search never
   accepts the unit step, and the loss moves by 1e-5 of itself per block. Under the old rule
   (blue) this lasted two blocks: the next block, on new points, happened to end higher, H was
   reset, and the descent resumed down to 2.1e-13. With H always carried (orange) nothing ever
   resets it, and the run sat there until the plateau rule stopped it at 8.6e-12.
3. **It made the redraw interval impossible to test.** With a redraw every block, three "failed"
   blocks in a row are common, and the run was stopped as stalled at 12100 iterations.

So the old rule did one useful thing, restarting a stuck run, but only by chance, and paid for it
by discarding a good H at random.

## 5. The new rule

1. A block is judged against **its own starting loss, on its own points**. When the points have
   just been redrawn this costs one extra evaluation of the loss.
2. Judged that way, a block almost always ends below its own start, because the line search
   accepts only decreases. So "did it lower the loss" is almost never false, and with that test
   alone H is practically never reset. That is the orange curves ("never restart"): good in the
   second stage, stuck in the first training. The exception: when the line search fails it can
   hand back a point with a higher loss, and a block then ends above its start. That happened in
   1 to 3 blocks of most long runs. We now reject such a block (section 8, item 5).
3. The rule therefore asks **by how much**: if the block lowered its loss by less than a fraction
   (0.1% over 250 iterations), the next block starts from the identity. Three such blocks in a row
   still end the phase as stalled.
4. In the first training under this rule (green) about one block in ten was restarted (8 of the
   76 blocks that ran on unchanged points, where the log allows the count). That is as often as
   under the old rule, but each time because the block had gained almost nothing. The run passes
   the place where the others got stuck without a pause and ends at 5.9e-14.

## 6. Results

Errors are rms against the exact solution in the same chart. "cap" means the run was ended by our
limit of 40000 iterations and not by its own stopping rule.

Kerr, first training, three seeds:

| seed | | old rule | never restart | restart rule (0.1%) |
|---|---|---|---|---|
| 0 | loss | 2.1e-13 | 8.6e-12 | 5.9e-14 |
| | error in h | 2.2e-8 | 2.7e-7 | 1.4e-8 |
| | iterations | 31750 | 11250 | 38250 |
| 1 | loss | 8.5e-13 | 1.4e-12 | 6.9e-14 |
| | error in h | 4.3e-8 | 4.9e-8 | 1.8e-8 |
| | iterations | 21500 | 16750 | 39750 (cap) |
| 2 | loss | 4.9e-13 | 1.5e-13 | 1.6e-13 |
| | error in h | 3.5e-8 | 1.5e-8 | 1.8e-8 |
| | iterations | 26250 | 39000 (cap) | 39500 (cap) |

Other problems, one run each:

| problem | | old rule | never restart | restart rule (0.1%) |
|---|---|---|---|---|
| Kerr plus quadrupole (Manko-Novikov), shell 1 to 10 | loss | 2.9e-12 | 8.2e-13 | 2.1e-14 |
| | error in h | 8.6e-8 | 4.2e-8 | 6.3e-9 |
| the same, shell 1 to 100 | loss | 3.3e-11 | 1.4e-11 | 4.4e-12 |
| | error in h | 2.6e-7 | 1.7e-7 | 7.6e-8 |
| Kerr, second stage | loss | 6.1e-16 | 1.6e-17 | 2.7e-20 |
| | error in h | 4.4e-9 | 2.4e-10 | 5.9e-12 |
| Kerr, second stage, residual-selected points | loss | not run | 1.6e-19 | 3.2e-19 |
| | error in h | | 2.5e-11 | 2.8e-11 |

1. **First training, restart rule against the old rule.** Lower in all three seeds: 3.6, 12 and
   3.2 times in loss, 1.6, 2.4 and 2.0 times in error. On the quadrupole problems, 140 times in
   loss and 14 in error (shell 1 to 10), 7.5 and 3.4 (shell 1 to 100).
2. **Against never restarting.** Lower in seeds 0 and 1 (150 and 20 times in loss), equal in
   seed 2, where the run that never restarts did not get stuck. On the quadrupole problems 40
   and 3 times lower in loss.
3. **Reproducibility.** Over the three seeds the restart rule's loss spans a factor 2.6 and its
   error 1.3. The old rule: 4 and 2. Never restarting: 57 and 18.
4. **Second stage.** The restart rule gives what never restarting gave, within a factor 2 in
   loss and 1.1 in error. It triggered once in 213 blocks, and that restart did not move the
   flat end of the run. So it does no harm there, and the flat end near 2e-19 is not a stuck
   state that a restart releases. Second stages on other problems have since gone flat at 1e-20
   to 1e-22, so the level depends on the problem.
   The plain second stage (uniform points) under the restart rule ended at 2.7e-20 in loss and
   5.9e-12 in error, at the limit of 40000 iterations: 600 times below the run that never
   restarts. That difference is not the rule's. The rule restarted twice in 160 blocks, first
   at iteration 14750, and up to iteration 10000 the two runs agree (2.4e-17 and 2.0e-17).
   There the run that never restarts drew a sample on which its loss was 60 times higher (the
   remark below), needed 15 blocks to come back, and was stopped by the plateau rule at 14250;
   the new run met no such sample and went on.
5. **Cost.** Under the restart rule the first training does not stop by itself: four of the five
   runs ran into the cap and the fifth stopped at 38250 iterations, where the old rule stopped at
   21500 to 31750. At the cap the loss was still falling, by about 6% per 3000 iterations.

A remark that is not about the rule. At a loss of 1e-17 the uniform sampling no longer represents
the loss: one redraw gave 60 times the loss at the same parameters (the spike in the orange curve
of the right panel). Selecting half of the points by their residual, redrawn every 100 iterations
(yellow), removes those jumps; that run reached an error of 2.5e-11 in h.

## 7. What is established, and what is open

Established:

1. the old rule drops H at random in the slow part of every run;
2. in a second stage those drops end the descent (two runs against one);
3. a stuck state exists in the first training, and a restart from the identity releases it; a run
   that never restarts may or may not enter it (two seeds of three did);
4. in a first training the restart rule is better than the old one (three seeds and two other
   problems, all in the same direction) and at least as good as never restarting;
5. in a second stage the restart rule does no harm (two pairs of runs);
6. a second stage can be ended by one bad sample: with uniform points, the two plain stages
   differ 600 times in loss for that reason and not for the rule.

Open:

7. whether a higher cap on the iterations still pays in the first training;
8. the start of a second stage can fail on other problems. The correction is scaled by the
   first stage's error (1e-9), so its gradient is tiny next to the loss, a first step from the
   identity changes the loss by less than its rounding, and the line search either leaves the
   region where the network is finite or hands back a far worse point. Two of thirteen stages
   failed that way and two more recovered from a block that raised the loss by 1e4 to 1e7. This
   does not depend on the rule between blocks. Rejecting the block that rises (section 8,
   item 5) limits the damage. Since then the first step of a block that starts from the
   identity is scaled: H0 = (f/|g|^2) I, with f the loss and g its gradient at the block's start,
   so that the first trial step is the one that would bring a linear model of the loss to zero.
   With it the two failed stages start to descend (5.6e-15 to 6.4e-17 in 4000 iterations, and
   8.0e-14 to 1.2e-14 in 3400; both still running).

## 8. What we would pass on

1. If the points are redrawn during a quasi-Newton phase, never judge a block against a loss
   measured on other points. Evaluate the starting loss on the new points.
2. Carry H across redraws. In our runs it survives a redraw without trouble.
3. Restart on stagnation, with an explicit threshold, and print each block's gain so that the
   restarts can be seen in the log.
4. Check how often H is being reset before interpreting a plateau.
5. Do not keep a block that ends above its own starting loss on its own points. Keep the starting
   point, restart from the identity, and draw new points, as for a block that comes back
   non-finite.

## 9. For reproduction

1. Code: `stationary/train.py`, `ssbroyden_phase`. Defaults since 2026-12-09: the restart rule with
   `--qn-stuck-tol 1e-3`; `--qn-stuck-tol 0` never restarts; `--qn-old-block-rule` is the old rule.
   Since 2026-12-10 a block that raised the loss is rejected (`--no-qn-reject-increase` keeps it);
   the runs of this report were made before that, except the plain second stage under the restart rule.
   Tests: `tests/test_qn_merged.py`. Each block's log line ends with `[gain ..., restart]`.
2. Counting the resets of the old rule from a log: `scripts/count_h_resets.py`.
3. Runs (recipe `Paper/hub_recipe.sh`):

   | in this report | run |
   |---|---|
   | Kerr first training: old rule, never restart, restart rule | `kerr_a06_r100_one`, `kerr_a06_r100_hfix_one`, `kerr_a06_r100_hfix_stuck_one` |
   | Kerr second stage: old rule (and its repeat), never restart | `kerr_a06_r100_st2`, `kerr_a06_r100_st2_rnd`, `kerr_a06_r100_st2_hfix` |
   | Kerr second stage, residual-selected points, never restart | `kerr_a06_r100_st2_rar` |
   | Kerr with a redraw every block, old rule | `kerr_a06_r100_rs100_one` |
   | Manko-Novikov shell 1 to 10: old rule, never restart | `mn_b1_one`, `mn_b1_hfix_one` |
   | Manko-Novikov shell 1 to 100: old rule, never restart | `mn_b1_r100_one`, `mn_b1_r100_hfix_one` |
   | Kerr seeds 1, 2 under the three rules | `kerr_a06_r100_{old,keep,restart}_s{1,2}_one` |
   | Manko-Novikov under the restart rule | `mn_b1_restart_one`, `mn_b1_r100_restart_one` |
   | Kerr second stage, residual-selected points, restart rule | `kerr_a06_r100_st2_rar_restart` |
   | Kerr second stage, restart rule | `kerr_a06_r100_st2_restart` |

4. Figure: `Paper/fig_block_rule.py` from `Paper/aux/block_rule_runs.json`.
5. Full record: `Paper/NOTES.md`, sections "The inverse Hessian was dropped at the redraws", "A
   second stage on kerr_a06_r100_one" and "A second stage on every paper run".

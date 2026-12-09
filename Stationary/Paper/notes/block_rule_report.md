# The block rule of the quasi-Newton phase: findings (2026-12-09)

## 1. Summary

1. The SSBroyden phase runs in blocks (250 iterations) and decides after each block whether to keep
   the inverse Hessian H it has built. The rule it has always used makes that decision partly by
   chance: after a redraw of the points it compares losses measured on two different samples.
2. Removing the chance element alone made a first-stage run **40 times worse**, and a second-stage
   run **18 times better** (in error). Both effects are far outside the spread between seeds.
3. The reason is that the old rule does two different things at once:
   - it throws away a good H on sampling noise, which is harmful where the descent is slow and steady;
   - it restarts a run that has got stuck, which is helpful, and happens only by accident.
4. A rule that keeps the second and drops the first exists and has been run once in a first stage:
   it ended 3.6 times lower in loss than the old rule. That is the right direction but inside the
   seed spread, and it has not been run in a second stage.
5. Recommendation: adopt that rule for both stages after the five confirmation runs of section 7.
   Until then the recipe is unchanged.

## 2. What a block is, and the three rules

The quasi-Newton phase is a sequence of calls to the optimiser, each of a fixed number of iterations
(a block). Between blocks the points may be redrawn (every 500 iterations, so every second block of
250). After each block the code asks "did this block lower the loss?". If yes, H is handed to the
next block. If no, the next block starts from the identity, and three such blocks in a row end the
phase ("stalled").

The three rules differ only in what "lowered the loss" is compared with.

| name used here | "lowered" means | flags |
|---|---|---|
| recipe's rule | final loss below the **previous block's** final loss, which after a redraw was measured on other points | none (default) |
| same-sample rule | final loss below the block's **own starting loss**, on the same points | `--qn-like-for-like` |
| same-sample rule with restart of stuck blocks | as the previous one, and lower by **more than 0.1%** | `--qn-like-for-like --qn-stuck-tol 1e-3` |

Under the same-sample rule a block always "lowers the loss" (the line search guarantees a decrease),
so H is never dropped. The third rule drops it only when a whole block of 250 iterations achieved
almost nothing.

How the points are drawn (residual selection, redraw interval) is a separate choice and is not part
of the rule. It appears below only where a run changed both.

## 3. How often the recipe's rule drops H

Counted from the logs (`scripts/count_h_resets.py`): blocks that ended at or above the previous one.

| runs | blocks with H dropped |
|---|---|
| Kerr runs of 2026-12-08/09 (first stage, `one` scheme) | 7 to 16%, all after iteration 7500 |
| the paper's quadrupole and Weyl runs, late 10000-iteration stages | 10 or 11 of 40 (about every second redraw) |
| `kerr_a06_r100_rs100_one` (redraw every block) | 16 of the last 30, then stopped as "stalled" |

So every result in the paper was obtained with H discarded at about half of the late redraws.

## 4. Evidence: pairs of runs in which only the rule differs

All on Kerr with a/M = 0.6, shell 1 to 100, homogeneous outer condition, unless said. One run each.
Errors are rms against the exact solution in the same chart.

| problem | recipe's rule | same-sample rule | same-sample + restart of stuck blocks |
|---|---|---|---|
| **first stage** (`kerr_a06_r100`): loss | 2.1e-13 | 8.6e-12 | 5.9e-14 |
| error in h | 2.2e-8 | 2.7e-7 | 1.35e-8 |
| stopped at iteration | 31750 | 11250 | 38250 |
| run | `kerr_a06_r100_one` | `kerr_a06_r100_hfix_one` | `kerr_a06_r100_hfix_stuck_one` |
| **first stage, redraw every 100**: loss | 7.5e-12 (stalled at 12100) | 4.8e-12 (11700) | not run |
| run | `kerr_a06_r100_rs100_one` | `kerr_a06_r100_hfix_rs100_one` | |
| **first stage, Manko-Novikov** (`mn_b1`, shell 1 to 10, exact source): loss | 2.9e-12 | 8.2e-13 | not run |
| error in h | 8.6e-8 | 4.2e-8 | |
| run | `mn_b1_one` | `mn_b1_hfix_one` | |
| **second stage** on `kerr_a06_r100_one`: loss | 6.1e-16 and 7.8e-16 | 1.6e-17 | not run |
| error in h | 4.4e-9 and 5.6e-9 | 2.4e-10 | |
| stopped at iteration | 10000 | 14250 | |
| run | `kerr_a06_r100_st2`, `kerr_a06_r100_st2_rnd` | `kerr_a06_r100_st2_hfix` | |

Yardstick for "significant": two seeds of the same first-stage run (`kerr_a06`, recipe's rule)
differ by 13 in loss and 5 in error. Against that:

1. significant: same-sample rule in the first stage, 40 times worse in loss, 12 in error;
2. significant: same-sample rule in the second stage, 38 times better in loss, 18 in error;
3. not significant: everything else in the table (factors 1.6 to 3.6).

## 5. The three examples

![loss against iteration under the three rules](../aux/block_rule.png)

Figure made by `Paper/fig_block_rule.py` from `Paper/aux/block_rule_runs.json`.

1. **A run gets stuck, and only a restart releases it** (left and middle panels). Near 8e-12 both
   first-stage runs enter a state in which every update is accepted, the line search never accepts
   the full step, and the loss moves by 1e-5 of itself per block (8.669616e-12 to 8.669273e-12).
   - Under the recipe's rule this lasted two blocks: the next block, on new points, happened to end
     higher, H was replaced by the identity, and the descent resumed down to 2.1e-13.
   - Under the same-sample rule nothing ever replaces H, and the run sat there for the 4000
     iterations the plateau rule needs before stopping.
   - With the restart of stuck blocks the run passes the same place without a pause.
2. **A good H is thrown away, and the descent ends** (right panel, blue). The second stage was
   falling by a factor 1.2 to 1.5 per block. At block 24, a redraw block, the loss came out 0.3%
   higher than the previous one; H was dropped, and the loss stayed between 5e-16 and 6e-16 from
   then on. The random-start control did exactly the same at the same block. The same stage under
   the same-sample rule (orange) kept descending to 1.6e-17.
3. **Redraw every block makes the recipe's rule pure noise.** With one redraw per block, three
   blocks in a row ending "higher" is common, and `kerr_a06_r100_rs100_one` was stopped as stalled
   at 12100 iterations with loss 7.5e-12. Under the recipe's rule the redraw interval cannot be
   tested at all.

A fourth thing the right panel shows is not about the rule. At 1e-17 the standard sampling stops
representing the loss: one redraw gave 60 times the loss on the same parameters (orange spike). The
yellow run, with half the points selected by the residual and redrawn every 100, has no such jumps
and reached 1.6e-19, error in h 2.5e-11. It differs from the orange one in its sampling only.

## 6. What is and is not established

1. Established: the recipe's rule drops H at random in the slow part of every run.
2. Established: never restarting is worse in a first stage; a stuck state exists and an identity
   restart releases it. Seen in three runs (`kerr_a06_r100_hfix_one`, `kerr_a06_r100_hfix_rs100_one`,
   and the end of `mn_b1_hfix_one`).
3. Established: in the second stage the random restarts are what ended the descent (two runs under
   the recipe's rule against one under the same-sample rule).
4. Not established: that the restart of stuck blocks beats the recipe's rule in a first stage. One
   run, a factor 3.6 in loss and 1.6 in error, inside the seed spread.
5. Not established: that the plateaus of the paper's runs are caused by the dropped H. Their late
   stages lost it at every second redraw, but no paper run has been repeated.
6. Not known: whether the floor of the best second stage (1.6e-19, with a few updates refused per
   block from iteration 20000) is the stuck state or double precision.

## 7. Recommendation and the runs that would settle it

Adopt the same-sample rule with restart of stuck blocks (0.1%) as the single rule for both stages.
It removes the chance element and keeps the restart that helps; in the one problem where all three
rules were run it gave the lowest loss. Before changing the recipe, five runs:

1. `kerr_a06_r100`, seeds 1 and 2, under the recipe's rule and under the new rule (4 runs, about
   1 hour each). This decides item 6.4.
2. The second stage on `kerr_a06_r100_one` under the new rule, with the residual-selected sampling
   (1 run, about 2.5 hours). This decides item 6.6 and checks the new rule where it has not run.

If you agree, the redraw interval and the residual selection can then be tested cleanly, one at a
time, which the recipe's rule did not allow.

## 8. Where things are

1. Code: `stationary/train.py`, `ssbroyden_phase` (`qn_like_for_like`, `qn_stuck_tol`); tests in
   `tests/test_qn_merged.py`.
2. Recipe phases: `Paper/hub_recipe.sh`, phases a, d, e (the rule), S (redraw interval), U, V, W
   (second stage), Q (`mn_b1`).
3. Full record with all gradings: `Paper/NOTES.md`, sections "The inverse Hessian was dropped at the
   redraws" and "A second stage on kerr_a06_r100_one".

# SBH handoff, 2026-11-04 (laptop session → Mac mini session)

Written for the Claude Code session on the Mac mini that continues the SBH single-puncture work. It assumes
nothing beyond this repo and the copied notes. Details and every number live in `SBH/README.md`, section 7
(the long `sing_*` part, in chronological order); this file is the map.

## 1. How the user works (also in the memory notes copied to the mini)

1. The user launches every GPU run on the CCAD JupyterHub (one A30, 24 GB) by pasting a complete command you give
   them. You cannot launch there. You monitor over ssh on serafin, which shares the filesystem: the tree is
   `~/Julia/PINN` on serafin, `~/serafin/Julia/PINN` on the hub. The hub's processes are invisible from serafin
   (`pgrep` there sees nothing): judge from log write times. The hub container restarts without warning,
   every day or two. Everything is resumable: relaunching the same command continues.
2. Commit and push before giving a command, since the hub pulls from GitHub. Stage only your own files: other
   sessions edit `Stationary/` and `Mini.md`.
3. Document every tool, run and finding in `SBH/README.md` in the same commit, with the measured numbers;
   plots go to `SBH/plots/<date>/`. The user likes plots more than tables.
4. Comparison runs use the baseline's settings (128000 interior / 8000 end / 12800 IC / 16000 boundary points,
   SSBroyden, windows of 0.25); only the tested idea differs.
5. Number the items in replies (1., 2., 2a). Name references explicitly ("the 1D reference", the
   finite-difference evolution `reference_1d/ref_single_m0.5_dr0.005_t20.npz`). Phone notifications:
   ntfy topic in the memory notes, results only.
6. Command hygiene on the hub: never chain `git pull && cd SBH && ...; ...` (if the pull fails, the `;` part runs
   from the wrong directory). On 2026-11-04 the hub lost its GitHub SSH key for a while; the repo is public, so
   `git remote set-url origin https://github.com/reula/PINN.git` on the hub checkout fixes pulls if it recurs.

## 2. The problem and the chain of results (README section 7)

Single Brill-Lindquist puncture, m = 0.5, vacuum CCZ4 (1+log, Gamma driver, eta = 0.1), r <= 24, windows of
0.25. Graded against the 1D reference (spherical, exact for this problem) and the Misner-Sharp mass on spheres
(exact: M everywhere).

1. Baseline `long_con10` (collaborators' `EEccz4_BH_puncture.py`, 3D MLP 40x6, Theta/Z penalty 10). Sphere files:
   `eval_data/long_con10_w8.npz` (t <= 2), `long_con10_w32.npz` (t <= 8).
2. `sing_pinn.py`: template (the 1D evolution near the puncture, cutoff W) + rho N, hard initial data
   (`--hard_ic`). The 3D MLP version (`sing_bl_hard`) has a fixed error bump at the template seam r = 0.2-0.7.
   Inner networks (`--r_in`), larger r_c, rho^4 did not remove it.
3. 1D twin `sing_1d.py` (same ansatz, radial network, the 3D residual on the axis): no seam error, loss 1e-7.
   So the 3D MLP's representation was the problem.
4. Lifted radial network in 3D (`--radial_net`: an MLP of (t, r) giving 10 radial functions, lifted to the 22
   fields): reaches the 1D level (window 0 loss 4e-8). Without the template (`--no_template`) it is as good.
   The user's conclusion: for binaries the symmetry must not be imposed. Design going forward: no templates,
   exact data as fixed offset, per-hole networks near the holes plus a third network for the rest (not built).
5. To t = 8 (`sing_radial_notpl`, 3D radial, no template; `1d_T8`, 1D): both saturate at 1e-4 to 1e-3. The 1D
   twin shows the windowed scheme itself has a ceiling, and the far-field mass drifts in every run, 1D
   included (+2.5e-2 at r = 10 by t = 8 in 1D).
6. The colleagues' 3 Nov update (`docs/BH_PINN_progress_2026-11-03.pdf`, J. Masso): 6x80 net, soft excision,
   r^2-weighted Hamiltonian/momentum penalty lambda = 30: mass within 1.4 % to t = 10, chi/alpha 4e-4 at r = 1,
   but the lapse peak at t ~ 2 is 20 % low. Our runs track the lapse at r = 0.03 to <= 1e-3 throughout (dense
   sigma = 0.05 cloud), not yet told to them.
7. **Division-free ADM constraint penalty** (the user's idea): `adm_constraints.conformal_constraints_one` gives
   chi H and chi M_i with every 1/chi cancelled by hand (tested in `tools/test_adm_constraints.py`, check 4).
   `sing_1d.py --w_adm L --adm_r_power 2`: L mean(r^2 [(chi H)^2 + |chi M|^2]). Not yet in `sing_pinn.py`.
8. 1D results to t = 8 (`plots/2026-11-04/sing_1d_adm.png`, `tools/plot_1d_runs_t.py`):

| run | mass at r = 0.3 / 1 / 3 / 10 (t = 8) | worst mass, all r >= 0.2, all t | alpha rms r = 1-3 / 3-10 | chi rms r = 0.2-1 |
|---|---|---|---|---|
| `1d_T8` (control) | +2.5e-3 / +2.7e-3 / +1.9e-3 / +2.5e-2 | 3.7e-2 | 3e-4 / 4e-4 | 5e-4 |
| `1d_T8_adm30` | +2.9e-4 / +3.3e-4 / +2.9e-4 / -1.1e-4 | 1.2e-3 | 8e-4 / 1e-3 | 5e-5 |
| `1d_T8_adm100` | -3.9e-4 / -3.6e-4 / -3.5e-4 / -7.2e-4 | 1.6e-3 | 1e-3 / 2e-3 | 3e-4 |

   lambda = 30 fixes the mass (30x on the worst value) at the cost of alpha 2.5x worse in r = 1-10. Rejected or
   unhelpful: slope (Sobolev) hand-off `--ic_d1/--ic_d2` (helps t <= 2, worse later), windows of 0.5 (worse),
   R = 48 (colleagues: a larger domain only spreads the deficit). **The user rejected hard hand-overs.**

## 3. Runs on the hub (as of 2026-11-05 11:30 UTC)

0. **The mini can drive the hub (2026-11-06).** `tools/hub_run.py status` / `run "CMD" [--wait S] [--close]` /
   `close "N ..."` (run with ../Stationary/.venv/bin/python from SBH/): opens a JupyterLab terminal in the user's
   hub server through the Jupyter API and types the command, printing the terminal's output. The hub API lives at
   https://research.labs.ccad.unc.edu.ar (not jupyterhub.ccad.unc.edu.ar, which only redirects); token in
   ~/.config/ccad/hub_token on the mini (user-made, scopes servers!user access:servers!user read:users!user).
   Unlike ssh to serafin, this sees the hub's own processes (ps, nvidia-smi). --start starts a stopped server
   (a new container); never stop or restart a running one. Launch only what the user asked for, and tell them.
1. `jobs/hub/sing1d_batch.sh` runs 1D runs NPAR at a time. One 1D run needs 3.1 GB (the dense SSBroyden matrix,
   8730^2 doubles) and saturates the A30: parallel runs gain nothing, so NPAR 1-2, priority order, and never
   two batches at once (each memory pool keeps what it grows to).
2. Batch of 2026-11-05 07:25 UTC: `1d_T8_adm10`, `1d_T8_adm30_ic`, `1d_T8_adm30_icd1` completed and graded (README).
   Done 2026-11-05 15:20 UTC: `1d_T8_adm30_ic_aw` (`--adm_r0 5 --adm_q 2`) and `1d_T8_adm30_ic_rw` (`--res_r0 5
   --res_q 2`), the outer-boosted weights, single changes against `1d_T8_adm30_ic`. Neither helps the outer fields:
   aw worse everywhere (alpha 3-10 2e-3, larger negative mass drift); rw stops the mass drift (+5e-4, flat) but
   the outer alpha is back at adm30's 1e-3. README. Nothing running on the hub now.
   Done 2026-11-05 21:33 UTC: `1d_T8_adm30_ic_log25` (`--log_frac 0.25`, a quarter of the points log-uniform in r
   down to 1e-3): fails in window 0 (loss stuck at 1.3e-3, errors 1e-2, mass +7e-2, carried to t = 8). Sampling
   r < 0.01 slows the cold start: window 0 was still falling fast when its 4000 iterations ran out (not a
   plateau stop). Batch of 2026-11-06: `1d_T8_adm30_ic_logonly05` (`--log_frac 1 --log_rmin 0.05`, all points
   log-uniform on [0.05, 24]), then `1d_T8_adm30_ic_log25_it0` (`--log_frac 0.25 --iters0 12000`). README.
   The hub server stopped ~09:50 UTC 2026-11-06 (logonly05 at 24 / 32). Relaunched by the mini (tools/hub_run.py)
   as one batch: logonly05 (resume), s2_adm30_ic, 1d_T8_adm30_ic_vol, s2_1d_T8, 1d_T8_adm30_ic_log25_it0 (README:
   the colleagues' recipe, --adm_vol and --stage2). Split the same day (the user's suggestion): the hub keeps
   logonly05 and s2_adm30_ic; `1d_T8_adm30_ic_vol`, `s2_1d_T8`, `1d_T8_adm30_ic_log25_it0` went to Mendieta (jobs
   1185909-11, `jobs/mendieta/sing1d.sbatch`, submitted from the mini; outputs in Mendieta's own
   ~/Julia/PINN/SBH/runs/, rsync them back). The hub batch skips them through runs/NAME/ELSEWHERE markers on
   serafin (`jobs/hub/sing.sh`). Mendieta needed the two git-ignored reference files and runs/1d_T8's windows.
   Status 14:20 UTC 2026-11-06: logonly05 finished (32 / 32, report.npz on serafin). `s2_adm30_ic` died at once
   out of GPU memory (eager SSBroyden update, 5-7 copies of the 2.9 GB inverse Hessian); fixed by jitting the
   update in Crunch (README, same losses, 6 x 60 stage 2 now 9.3 GB). It needs relaunching on the hub (the server
   was stopped at 14:20). Mendieta: `1d_T8_adm30_ic_vol` running (window 24 / 32), `s2_1d_T8` and log25_it0
   pending; pull the fix on Mendieta before s2_1d_T8 starts (the job runs the checkout as it is).
   Later: `s2_adm30_ic` relaunched and done (loss 2.5x down, mass alike, outer alpha 2x worse; README).
   `lo_adm30_ic_w0` (hub, `--loss_orders 3`, window 0 alone, 12000 iterations; the user's loss-vs-error
   experiment): errors ~ sqrt(loss) down to held loss 1e-6, then decoupled; plot
   plots/2026-11-06/loss_vs_error_w0.png, README.
   Mendieta runs done and graded (README): adm30_ic_vol (trade: mass at r = 10 5x better, outer alpha 4-5x
   worse), s2_1d_T8 (mass 7x better than the control, outer alpha 5-8x worse), log25_it0 (dropped). Nothing
   running. Pattern: whatever lowers the mass error or the loss raises outer alpha.
   Per-window second stage built (`--s2_window_iters`, README); `1d_T8_adm30_ic_s2w` (`--w_adm 30 --w_adm_ic 30
   --s2_window_iters 2000`) sent to Mendieta (hub left free for the Stationary recipe, which the hub stop cut at
   wr_prod_w1 iteration 7500; to be resumed from the Stationary session 7692b0d6).
   2026-11-07: `1d_T8_adm30_ic_s2w` FAILED (second stage raised the held loss, damage handed on, NaN from t = 3;
   cancelled; README has the diagnosis and the fixes to try).
   Seams measured (`--eval_seams`, tools/plot_seams.py, README): jumps 5-20x below the error; they add up to the
   error only at r >= 10 (both runs) and for chi in adm30_ic at r = 1-3; icd1 has 2-4x smaller jumps and no
   smaller errors. Warm-start offset ~100x the final jump (time rescaling per window); bias-shift fix
   `--warm_shift` built; `1d_T8_adm30_ic_ws` (adm30_ic + --warm_shift, Mendieta 1185943) done: alike adm30_ic in
   errors, mass and seam jumps (README). The warm-start offset does not matter; adm30_ic stays the base.
   Launched on Mendieta (README): `1d_T8_adm30_ic_s8` (second seed), `1d_T8_adm30_ic_s2wb` (revised per-window
   second stage: fresh N2, keep best held, 3 x 30), `1d_T8_adm30_ic_cold` (`--cold_start`). Graded 2026-11-08
   (README): seed scatter 3-7x in outer alpha at t = 8 (one-seed verdicts there are noise); s2wb alike (stage 2
   gains ~7% held loss); cold start worse (mass 3x). Next cheap fix: keep the best held iterate in stage 1 too.
   The 1D reference is made by reference_1d/sph_reference.py (any dt; command in jobs/mini/fit_ref.sh); the user's
   dt 0.0625 file is the same solution and was not needed (README).
   2026-11-08: all 1D tries in one table with lessons and next candidates: TRIES_1D.md (keep it current).
   Sobolev+dt fits done (README): d_t was the missing constraint (fit converges, PINN loss 10-1e4x below the r-only
   fit), still 1e3-1e7x the trained windows'. `--zero_z` built (Theta = Z = 0); `1d_T8_zz` (Mendieta 1185965,
   `--zero_z --w_constraint 0`) queued: grade vs 1d_T8 (fields) and adm30_ic (mass).
   Then three single changes vs adm30_ic on Mendieta (README): `1d_T8_adm30_ic_kb` (--keep_best), `_6x60` (--hidden 60),
   `_mid` (--n_mid 6000: 4x the points, log-uniform on r = 0.2-24, inner clouds untouched). The user: grade on the mass
   and t <= 4 (or two seeds) before judging outer alpha at t = 8; the outer boundary is ruled out as the error source
   (no incoming front; R = 48 was alike the control: README, TRIES_1D 4); item 6 (3D) waits for a better scheme.
   Results (README, TRIES_1D 40-43): kb mass 2x better and t <= 4 fields 2-4x better at no cost (adopt: the base
   should become adm30_ic + --keep_best); 6x60 mass 2.2x better, early alpha worse, loss floor unmoved; mid loss floor
   2-3x lower, errors alike; zz alike the control to t = 2.5 (no mass gain) then NaN from window 10 (1/r, sqrt(a+b)
   near the puncture). Nothing running.
   On the mini, done: `jobs/mini/fit_ref.sh` (supervised fit to the reference, value-only and Sobolev, 1D and 3D;
   README). A network fitted to the answer has the PINN's field error (1e-4, 1D) but residuals 10^3 - 10^6 x the
   trained runs'; adding r f', r^2 f'' does not lower it (no d_t term). Residual maps on (t, r):
   `plots/2026-11-05/tr_loss_1d.png`, the residual sits at r < 0.01 where the clouds have no points.
3. Stopped on purpose, not to be finished unless asked: `1d_T8_icd12`, `1d_T8_ic100`, `1d_T8_R48`, `1d_T8_far`
   (8-9 windows), `1d_T8_icd1` (27), `1d_T8_w05` (13 / 16).

13. 2026-11-08 ~11:30 UTC, Mendieta, three jobs (the user's decisions on the four results: "1. OK" = keep_best
   adopted; "2. continue with 6x60"; "4. there is a lot to try there" = zero_z with r / chi weights and |a + b|):
   `1d_T8_adm30_ic_kb60` (adm30_ic + `--keep_best --hidden 60`, the new base candidate), `1d_T8_zz_rin` (control +
   `--zero_z --w_constraint 0 --keep_best --res_rin 0.1`), `1d_T8_zz_chi` (same with `--res_chi 1` instead). Grade
   kb60 against adm30_ic, kb and 6x60; the zz runs against the control `1d_T8` and `1d_T8_zz` (which went NaN in
   window 10). Loss plot of every grading: `tools/plot_1d_loss.py` (the user's standing request). Job ids in the
   reply / `squeue`; logs `runs/slurm_NAME_JOBID.out` on Mendieta.

14. 2026-11-08 ~13:00 UTC, Mendieta, the template again (the user's direction: "go back to the runs with a
   spherically symmetric approximation near the origin, and only looking outside that area"): `1d_T8_tpl1`
   (adm30_ic + `--keep_best --r_c 1.0 --w_power 2 --template_file reference_1d/sing_bl_m0.5_dense_r3_t8.npz`,
   BASE `--hard_ic --N_window 32 --tfinal 8`, i.e. without --no_template) and `1d_T8_tpl1_rmin` (+ `--r_min 0.5`,
   no loss points inside r = 0.5). The table `sing_bl_m0.5_dense_r3_t8.npz` (r <= 3, t <= 8, dt 0.02) is
   git-ignored: made on the mini by `reference_1d/sph_reference.py --dr 0.005 --tfinal 8 --snap_dt 0.02 --r_save
   3.0`, copied to Mendieta's reference_1d/. Grade at r >= 1 (bands 1-3, 3-10, mass at r = 1, 3, 10) against
   adm30_ic_kb / kb60; inside r_c the fields are the template's. README "Back to the template".

15. 2026-11-09: items 13 and 14 done and graded (README "Results of the five runs of 8 Nov"). Best: `1d_T8_tpl1_rmin`
   (template r_c 1 + `--r_min 0.5`): fields 2-4x below ic, held floor 60x lower, mass 3.2e-3 flat. tpl1 (points everywhere)
   fails. kb60 not adopted. zz_rin / zz_chi survive but do not fix the mass. Nothing running. Next: second seed and r_min 0.25 / 1
   of tpl1_rmin; the user's call.

16. 2026-11-09: template + Theta = Z = 0 graded (README "Template + Theta = Z = 0"). tplzz60 has the smallest fields of the study but
   the far mass drifts to 5e-2 (no ADM penalty); `--res_r0 1` (tplzz_r1) fixes the mass at 2.8e-3 but costs the outer fields 5-20x.
   Next: the r^2 weight on the Theta and Ghat rows only (not built). Nothing of SBH running.

17. 2026-11-10: `1d_T8_tplzz60_con` graded (README): weighting only the Theta and Ghat rows by 1 + r^2 fixes the far mass (4.5e-3 at
   t = 8 vs 5e-2) and keeps the best fields to t = 6; outer alpha at t = 8 degrades (8e-4 / 2e-3 in r = 1-10). Next: r0 3 - 5 or q 1, second
   seed. Nothing of SBH running.

18. 2026-11-10: `--r_in 0.225` built (template exact for r <= r_in, correction switched on over 0.1, points from r_in; the user's rule that no region where the network gives values stays untrained). Proposed run: tplzz60_con + `--r_in 0.225` (replacing `--r_min 0.5`). Run cold (job 1186577): WORSE (held floor 1e-6 - 1e-4, mass 3.5e-2 at t = 8, fields 2-10x worse; only r < 0.2 better). Cause open: residual map in r of rin vs con; see README.

20. 2026-11-11: scalar-field 1D reference built and validated (README "A dynamical 1D test"): `scalar_field.py`,
   `reference_1d/sph_reference_scalar.py`, `_ccz4_residual_one(matter=)`; A = 0.03 shell: M_AH 0.5078 -> 0.5526.
   Next: `sing_1d.py --scalar` (phi, Pi outputs, sources, KG rows), then the template with trainable mu(t) and
   r_in(t) (the user's plan, 10 Nov).

21. 2026-11-11: `sing_1d.py --scalar` and `--tpl_mu` built (README "The network side"). Launched on Mendieta, cold,
   seed 7, 6x60, recipe of con_rinB: `1d_T8_sc_B` (fixed template), `1d_T8_sc_Bmu` (+ --tpl_mu), `1d_T8_sc_con`
   (--r_min 0.5 control); also pending `1d_T8_tplzz60_con_rinB_s8` (vacuum, seed 8). Grade with
   `tools/plot_scalar_runs.py` + table + loss plot. Needs reference_1d/ref_scalar_m0.5_A0.03_dr0.005_t8.npz
   (copied to Mendieta; remake with sph_reference_scalar.py, 3 min).

22. 2026-11-11: the four runs graded (README "Results (2026-11-11)"). Vacuum B seed 8 reproduces seed 7 (the
   held-loss rise after window 20 is systematic). Scalar: `sc_con` (no core, points r >= 0.5) follows the horizon
   mass to 6e-4 (0.5079 -> 0.5523); `sc_B` (fixed m = 0.5 core) fails from t ~ 1, before any infall; `sc_Bmu`
   moves mu the wrong way (0.500 -> 0.452) and the network's horizon mass equals mu. Reading: the vacuum m = 0.5
   template is not the hole inside the shell even at t = 0 (factor 1 + c = 1.0156 in the conformal factor, its
   inverse in the lapse), and with rho ~ 0.03 at the horizon the correction cannot move the horizon. OPEN, the
   user's decision: (a) template family with mu and the constant factor c; (b) a correction that reaches the
   horizon (smaller r_c in rho, or core well inside); (c) no exact core, points down to the core. Nothing launched.

23. 2026-11-13: `tools/fit_template_family.py` (README "Can a rescaled vacuum puncture..."): the vacuum family
   with (mu, conformal factor, lapse factor, tau) fits the scalar reference's core to 1e-5 before the infall and
   no better than 3e-4 - 3e-3 during and after: an exact core is consistent only while the hole is isolated.

24. 2026-11-13: gauge-error analysis (README "Where do the gauge errors come from?"; `plot_gauge_error_map.py`,
   `plot_far_drift.py`, `--eval_tr` saves `rows`). The dominant late error of ALL vacuum runs is a slicing drift
   born at r = 8-16 from t < 1 (alpha error ~ t^2, 2.6e-3 at t = 8, = -2 alpha int dKhat), spreading inward at
   unit speed; source: a coherent Khat-row residual of -2e-5 (= the held floor) where the true solution is static.
   Not from the origin, not from the boundary. Cause of the fixed sign OPEN. Second systematic: B, g at r -> R.
   Nothing launched; candidates for the user: weight the Khat (and alpha) rows in the far zone, or a penalty on
   d_t Khat where the template says nothing has arrived.

25. 2026-11-13: the user's idea |Khat| in the lapse equation, tested in the FD code (README "The lapse law with
   |Khat|..."; flags `--lapse_K`, `--k_force`, off by default). |Khat|: ill-posed, the unforced run blows up by
   t = 0.5-0.75. max(Khat, 0): stable, removes the alpha drift only where the true Khat = 0 (r >= 12), Khat and chi
   errors unchanged, changes the gauge after t = 8.5. A forcing of -3.5e-5 on d_t Khat reproduces the networks'
   far drift in alpha, Khat, chi within 15%: the Khat-row bias is the whole effect. Nothing launched.

26. 2026-11-13: gauge-invariant grading (README "Gauge-invariant accuracy"; `tools/plot_invariants.py`). In vacuum
   m/M - 1 is the complete invariant error but amplifies metric errors by R/2M (x20-40 at R = 10-20); the
   well-conditioned invariant (grad R)^2 is right to 1e-5 - 7e-5 (t <= 4) and 1e-4 - 3e-4 (t = 8) at all radii;
   M_AH to 1e-5 - 2e-4. The far Khat drift is mostly gauge where uniform, real (momentum constraint) at its edges.

27. 2026-11-13: launched `1d_T8_sc_con_r0225` (job 1187249; sc_con with `--r_min 0.225`). After it: vacuum only
   (the user). "Far weight on all rows" is run 51 and has the same Khat drift as con: withdrawn (README). Without
   far weight (50) the drift is 5-8x smaller but the far geometry 10x worse. Open candidate: the Sommerfeld
   condition at R = 24 is not satisfied by the static solution (chi -4.3e-5); test = condition on f - U0. Not
   launched, the user's decision.

28. 2026-11-13: `--bc_ic` built; launched `1d_T8_tplzz60_con_rinB_bc` (job 1187254; B + --bc_ic, seed 7). Grade
   against B seeds 7 and 8 with table, loss plot, `plot_far_drift.py`, `plot_invariants.py` (mass at r = 20 at
   t = 1-2, Khat drift at r = 12). Also pending `1d_T8_sc_con_r0225` (job 1187249; grade vs sc_con with
   `plot_scalar_runs.py`, `plot_gauge_error_map.py`).
29. 2026-11-13 (the user: hard or soft between windows?): hard in window 0 only; soft (lamg0 = 10, 400 radii,
   values only) at the 31 hand-offs. B's hand-off term grows from window ~16 (rms 3e-6 -> 4e-5, 40-60 % of the
   held loss at windows 24-31), con's stays 2e-6 to 3e-6. Located (`--eval_seams`, `tools/plot_seams_compare.py`,
   plots/2026-11-13/seams_con_vs_rinB.png): r = 0.225-1, alpha and shift, both seeds; jumps ~1e-4, as large as the
   error carried and (shift) opposite to it; r > 3 identical to con. Cause not established (candidate: the far
   lapse drift arriving at a core held exact). README "Hand-offs between windows". The held_ic columns of con and
   B are not on the same radii (con redraws r < 0.5 outside). Hard hand-overs stay rejected (the user).
30. 2026-11-13 (the user): causal weights inside each window built (`--causal_eps`, `--causal_bins`; frozen per
   quasi-Newton segment; README "Causal weights inside a window"). Launched `1d_T8_tplzz60_con_rinB_causal`
   (B seed 7 + `--causal_eps 1e8`). Check window 0 first (baseline held 8.2e-10), then grade against B seeds 7,
   8: table, loss plot, seams (`plot_seams_compare.py`), invariants. eps = 1 does nothing at our loss levels.
31. 2026-11-14, graded (README "Results (2026-11-14)"): (a) `--bc_ic` removes the early +1e-3 mass error at the
   outer edge (it was the boundary condition) but not the Khat drift (-3.4e-5 per unit time, as before); later
   outer mass up to 2.5x worse than the seed pair; no net gain, consistent condition. (b) causal weights with
   eps = 1e8 FAIL (window end never trained in window 0, collapse from window ~20; worst mass 2.5e-2); eps must be
   <~ 1e7 for the window end to open; gentler / annealed eps not tested. (c) scalar `--r_min 0.225` beats 0.5
   near the horizon and late (worst mass 7.7e-3 against 4.3e-2), horizon mass worse before the infall (-1.2e-3).
   Nothing running. Open: cause of the Khat-row bias; B's hand-off growth at r = 0.225-1 (item 29).
32. 2026-11-16 (the user): scan of `--causal_eps` 1e7 ... 1e2 on B seed 7, two windows each
   (`1d_T05_rinB_causal_e7` ... `_e2`, `--N_window 2 --tfinal 0.5`), launched on Mendieta. Grade: weights at the
   end of window 0, held parts of windows 0, 1 and errors at t = 0.25, 0.5 against B seed 7 and eps = 1e8.
   GRADED (README "Result of the scan", plots/2026-11-16/causal_eps_scan.png): the window end opens for every
   eps <= 1e7 (end weight 0.90 at the end of window 0 for 1e7, 1.00 for <= 1e5), later the larger eps (end weight
   > 0.5 from iteration 250 / 500 / 750 / 1250 / 1500 / 2750 for 1e2 ... 1e7); no eps beats the unweighted runs
   (held window 0: 1.2e-9 - 3.3e-9 against 8.2e-10 - 1.1e-9; window 1: 5.4e-10 - 1.1e-9 against 2.9e-10 - 5.8e-10),
   no trend with eps, errors at t = 0.25, 0.5 equal within scatter. eps = 1e2 follows the unweighted run to
   iteration 1750 and then ends 2.7x higher: chance or a small cost of the weighted path is not settled (control:
   two windows with the current code, `--causal_eps 0` and 1e-30; not launched). Two windows do not test B's actual
   problem (hand-offs from window ~16).
33. 2026-11-17 (the user: "let us do both"): launched on Mendieta (a) the control of the scan, two windows each:
   `1d_T05_rinB_causal_e0` (`--causal_eps 0`: the unweighted path of the current code) and
   `1d_T05_rinB_causal_em30` (`--causal_eps 1e-30`: weighted path, all weights exactly 1); (b) the full run
   `1d_T8_tplzz60_con_rinB_causal_e7` (B seed 7 + `--causal_eps 1e7`, 32 windows). Grade (a) against windows 0, 1
   of B seed 7 (held 8.2e-10, 3.5e-10) and of the scan; (b) against B seed 7 / seed 8 / eps 1e8 with the seams by
   band, held loss per window, invariants and far drift. README "Control of the scan and a full run".
   CONTROL GRADED: `--causal_eps 0` and `1e-30` both reproduce B seed 7's windows 0, 1 digit for digit (held
   8.248e-10, 3.548e-10; all 32 history rows): reruns are deterministic and the weighted code path with unit
   weights is the unweighted run. The scan's factor 1.5 - 4 comes from the weights themselves (at eps = 1e2 from
   weights 0.91 - 1.00 in the first 250 iterations only). Open: sensitivity to any early perturbation or a
   systematic cost of training early times first. Still running: `1d_T8_tplzz60_con_rinB_causal_e7` (job
   1189058, node ivb05, which ran the controls 3-4x slower than usual).
   FULL RUN GRADED (README "Result of the full run at eps = 1e7", plots/2026-11-17/): no gain. Window end
   trained in every window but the last (end weight 0.97-0.98 in w1-w14, 0.6-0.75 in w27-w30, 0.10 in w31); held
   loss 2x above B in w0-w3, within the seed pair after, 1.4e-7 against 3.9e-8 / 2.2e-8 in w31; hand-off jumps at
   r = 0.225 - 1 the same curve as B (alpha 0.5-1 at t = 7.75: 5.8e-5 against 1.2e-4, 7.9e-5; shift 2.8e-4
   against 2.1e-4, 1.2e-4); fields and masses within the seed spread (worst mass 6.6e-3 against 5.6e-3, 3.0e-3);
   far Khat drift -5.1e-5 per unit time (unchanged). Weighted runs are not reproducible digit for digit (10% at
   the end of window 0 between two identical eps = 1e7 runs; candidate: GPU scatter-add of the bin losses).
   Causal weights are closed (the `--causal_eps` runs, TRIES_1D rows 61-64) unless a new reason appears. 32-window jobs use 28.2 of 28 GB.
34. 2026-11-18 (the user: 2000 points is far too few, at least 10x): the 1D point counts were the laptop defaults
   of 1 Nov, never tested. Launched `1d_T8_tplzz60_con_rinB_n10` = B seed 7 + `--n_int 20000 --n_end 2500
   --n_ic 4000` (job with `--mem=31G`: the 2000-point runs already used 28.2 of 28 GB). Grade against B seed 7 /
   seed 8: time and memory, held loss, errors, far drift, seams. README "Number of points of the 1D runs".
   Same day (the user: one A30 may not hold it, use two; more points on the time boundaries; mini settings and
   Mendieta / hub settings, never mixed): `sing_1d.py --settings {auto,mini,cluster}` (mini 2000 / 250 / 400,
   cluster 20000 / 5000 / 8000 points; mini refused on a GPU; settings.json per run, a resume with other values
   refused) and `--n_gpus` (points split over two A30); `jobs/mendieta/sing1d.sbatch` asks for 2 GPUs, 56 GB and
   passes `--settings cluster`. Job 1189431 cancelled while pending; launched `1d_T8_tplzz60_con_rinB_cluster`
   (B seed 7 at the cluster settings). ALL 1D tries up to 64 are at the mini sizes. To reproduce an old run on
   Mendieta: `--n_int 2000 --n_end 250 --n_ic 400 --n_gpus 1` in SING_ARGS (logged NON-STANDARD) and
   `sbatch --gres=gpu:1 --mem=28G`. README "Mini settings and cluster settings".
   Later that day (the user: try first with a single card, two take long to get): the two-card job 1189435
   cancelled while pending; `1d_T8_tplzz60_con_rinB_cluster` resubmitted on ONE A30 (`sbatch --gres=gpu:1
   --mem=31G`; --n_gpus then defaults to 1). If it runs out of GPU memory: two cards (plain sbatch).
   Also 18 Nov (the user: the inner bump's points should go near the horizon): `--inner_hi 0.5` (inner cloud
   uniform in r on [0.225, 0.5] instead of the Gaussian that the exact core swallowed; band 0.225-0.5 gets 19%
   of the points instead of 9%); launched `1d_T8_tplzz60_con_rinB_cluster_ih` = the cluster run + that flag.
   Grade the pair against each other (seams, errors near the horizon, outer bands) and both against B seed 7 / 8
   at the mini sizes. plots/2026-11-18/radii_exact_core{,_inner_hi}.png.
   Then (the user): the run with the old placement (job 1189436) cancelled while pending; ONLY
   `1d_T8_tplzz60_con_rinB_cluster_ih` (job 1189437, one A30) is in the queue. It differs from B seed 7 in two
   things (cluster point counts and the inner placement).
   Finally (the user: a half-Gaussian, no sharp edge): `--inner_hw 0.15` (r = 0.225 + 0.15 |N(0, 1)|); job
   1189437 cancelled while pending; THE RUN IN THE QUEUE IS `1d_T8_tplzz60_con_rinB_cluster_hw` (cluster
   settings + `--inner_hw 0.15`, one A30). plots/2026-11-18/radii_exact_core_inner_hw{,_linear}.png.
   Also queued (the user: a run without the hand-over, he thinks it does not help): `1d_T2_rinB_cluster_hw_noic`
   = the same + `-- --lamg0 0`, 8 windows to t = 2. Grade the pair on errors at t = 0.5, 1, 2 and the seam jumps.
   CORRECTED (the user meant the END-slice points, not the initial condition): job 1189441 cancelled; queued
   instead `1d_T8_tplzz60_con_rinB_cluster_hw_noend` = the cluster_hw run + `-- --lam_tapa 0`, 32 windows.
   IN THE QUEUE: `..._cluster_hw` (1189439) and `..._cluster_hw_noend`. Grade the pair on errors, masses,
   seams, far drift. Words: the user says "hand-over" for the end-of-window points too; ask which slice.
   2026-11-18 19:10 UTC (the user: if Mendieta is full, try the hub): both Mendieta jobs still pending (start
   estimated 02:30 - 03:00 UTC on the 19th). THE HUB COULD NOT START A SERVER EITHER: its GPU node is full
   ("CardInsufficientMemory (fat.boogie)", about 19:10 and 19:21 UTC). Nothing was launched there. A retry loop runs on
   the mini (`jobs/mini/hub_retry.sh jobs/hub/cmd_cluster_hw.txt 1189439 ...`, log ~/hub_retry_sbh.log): every
   ~30 min it asks for the server and, if it comes up, launches `1d_T8_tplzz60_con_rinB_cluster_hw` on the hub
   (`NPAR=1 jobs/hub/sing1d_batch.sh`, logs/batch_cluster_hw.log on serafin) and becomes its keepalive; it stops
   when the Mendieta job 1189439 leaves PENDING or after 12 tries, and never cancels anything. IF BOTH END UP
   RUNNING, cancel one copy by hand. The hub tree was fast-forwarded from serafin over HTTPS and
   reference_1d/sing_bl_m0.5_dense_r3_t8.npz copied there from the mini.
   2026-11-19: ALL THREE ATTEMPTS DIED OF GPU MEMORY in the first gradient (hub copy 19:59 - 20:04 UTC on the
   18th; Mendieta 1189439 and 1189443 03:36 - 03:40 UTC): 20000 / 5000 / 8000 points at once do not fit in one
   A30. Fix: `--chunks K` (loss and gradient in K chunks of points, averaged; default 10 in the cluster settings
   on one device; same numbers as unchunked in the smoke test). Both runs relaunched under the same names. First
   thing to read from them: peak memory and seconds per window.
   Chunk size (the user, 19 Nov: if 2000 points used 9.4 GB, chunks of about 6000 points should fit): of the 9.4 GB
   an unknown part is fixed (the dense inverse Hessian, 2.9 GB per copy), so the points' share is not known.
   Two probe jobs measure it: `1d_probe_chunks4` (chunks of 5000 / 1250 / 2000 points) and `1d_probe_chunks5`
   (4000 / 1000 / 1600), window 0 only, 500 iterations, otherwise the cluster_hw flags. Read their peak memory
   and seconds per 250 iterations against the real runs' (10 chunks). The counts allow K = 1, 2, 4, 5, 10, 20, ...
   The probes were moved to Mendieta's `short` partition (the user: short tries can be sent there; 1 h limit,
   higher priority; `sbatch -p short -t 0-00:40:00 ...`, jobs 1189725 / 1189726). RULE FROM NOW ON: probe a new
   setting in `short` before queueing a full run in `multi` (the three runs of 18 Nov waited ~7 h to fail in minutes).
   The mini moved networks on 2026-11-16 (Mini.md).

## 4. Next steps

1. Seed pair graded (2026-11-04): the mass gain of lambda = 30 holds with both seeds (worst 1.2e-3 / 1.4e-3 vs
   3.7e-2 / 4.4e-2); inside r = 3 the fields are within the controls' seed spread (2-3x) or better; in r = 3-10
   both lambda = 30 runs are ~3x worse than both controls from t ~ 5 (alpha 1e-3 / 3e-3 vs 4e-4 / 8e-4 at t = 8).
   Next `1d_T8_adm10` (gentler penalty: keeps the mass, gives back the outer fields?). Grading: scp
   `runs/<name>/report.npz` and `history.csv` from serafin into `SBH/eval_data/<name>/`, then
   `python tools/plot_1d_runs_t.py OUT.png "control=eval_data/1d_T8" "name=eval_data/<name>" ...`
   and band rms from `report.npz` (`err` (n_t, n_r, 10): radial functions a, b, c, d, chi, Khat, Theta, g, alpha, B;
   `mass` m/M - 1).
2. Proposed to the user, waiting for these results before approval: put `--w_adm` (division-free, r^2) into
   `sing_pinn.py` (the same `conformal_constraints_from_derivs` on the interior stacks `u_derivs` gives; add the
   `adm` part as in `sing_1d.py`) and run the 3D version closest to the binary design: plain 3D MLP (no
   `--radial_net`), `--template bl --hard_ic --no_template --w_adm <lambda>`, baseline settings, to t = 8 with
   `--stop_rel 0.02 --stop_patience 1000` (about 15-25 GPU hours with restarts). The 3D runs need the full A30
   (10-15 GB); one at a time.
3. Known weaknesses: the plateau early stop in `sing_pinn.py` keeps a window's last state, not its best
   (`sing_1d.py` has `--keep_best` since 2026-11-08, adopted). The held loss of `sing_1d.py` is one point's residual
   in the windows where the seed's held draw lands a point at r << 0.01 (seed 7: windows 9, 16, 27; seed 8: 11, 13;
   every run, README "Loss histories of the five runs"); `--keep_best` selects on that point there. Proposed, not
   built: a held loss restricted to r >= 0.01. Never read a "held spike" as a property of a run before checking
   the other runs of the same seed.

## 5. Data and environment

1. `SBH/eval_data/` (git-ignored, 25 MB): sphere-evaluation files of every 3D run, the baseline's, and the 1D
   reports. Copied to the mini and to serafin (`~/Julia/PINN/SBH/eval_data`).
2. `SBH/reference_1d/*.npz` (git-ignored): the 1D reference and the template tables, copied to the mini; also on
   serafin. Regenerate with `reference_1d/sph_reference.py` (commands in `jobs/hub/sing.sh`).
3. Run outputs stay on serafin `~/Julia/PINN/SBH/runs/<name>/` (window_*.pkl, sing_history.csv or history.csv,
   report files). 3D sphere evaluation: `JAX_ENABLE_X64=1 python sing_pinn.py --out DIR <the run's flags>
   --eval_spheres OUT.npz`; plots: `tools/plot_sing_mass.py`, `tools/plot_sphere_errors.py`,
   `tools/plot_error_by_radius.py`, `tools/plot_T8_compare.py`.
4. Python: `../Stationary/.venv/bin/python` with `JAX_ENABLE_X64=1` (CPU on the mini; fine for evaluation and
   1D smoke tests, ~2 min per 250 iterations at 500 points).
35. 2026-11-20: both cluster runs graded (README "Results of the two cluster runs"): more points + half-Gaussian
   give no overall gain; dropping the end term (`--lam_tapa 0`) gives 2-6x smaller seam jumps and better inner
   fields but a worse outer-edge mass (8.2e-3). Nothing running. Next runs: 4 chunks (default now).
36. 2026-12-09: FOUND IN OUR CODE: `sing_1d.py`, `sing_pinn.py` and `stage2.py` rebuilt the SSBroyden inverse
   Hessian from the scaled identity at every draw of the points (every `--n_change` = 250 iterations): they kept
   only `.x` of each optimiser call. Every `sing_*` run so far was made that way; the baseline driver carries the
   matrix. `sing_1d.py --keep_H` built (README, last paragraph; not yet in `sing_pinn.py`). One-window test,
   `1d_T025_rinB_cluster_hw_keepH`: window 0 of the full cluster-settings run `1d_T8_tplzz60_con_rinB_cluster_hw`
   (exact core, half-Gaussian inner points; the matrix rebuilt at every draw) + `--keep_H`, on the hub if a server starts, otherwise
   Mendieta `short`. Grade against window 0 of `1d_T8_tplzz60_con_rinB_cluster_hw` (held per 250 iterations,
   errors at t = 0.25, seconds, peak memory, the qn counters). If it gains: the full 32-window run, then the flag
   in `sing_pinn.py`.
   RESULT (README "Result of the one-window test with `--keep_H`", plots/2026-12-09/): held loss 19x lower at iteration 4000 (5.9e-11
   against 1.14e-9), Khat / B / g / mass inside r = 3 better by 15 - 160x at t = 0.25, alpha and chi there
   unchanged (yardstick level), far mass unchanged; reproduced by two cut repeats. NEXT, the user's decision: the
   full 32-window run `--keep_H` on top of the flags of `1d_T8_tplzz60_con_rinB_cluster_hw`; then the flag in `sing_pinn.py`. HUB LESSONS (README, same
   place): the hub culls a server ~22 min after the last terminal command: run the keepalive with INTERVAL=300; the
   bfc_allocator "ran out of memory" line is a warning; never move a run directory while its process may be alive;
   `XLA_PYTHON_CLIENT_ALLOCATOR=platform` avoids the warning at +12% time.
37. 2026-12-09 (the user: "run the full 32-window run on Mendieta"): THE FULL RUN KEEPING THE MATRIX,
   `1d_T8_tplzz60_con_rinB_cluster_hw_keepH` = the command of `1d_T8_tplzz60_con_rinB_cluster_hw` (the full run that
   rebuilds the matrix at every draw) + `--keep_H`, Mendieta job 1194684 (multi, one A30, `--mem=40G`: the run without
   the flag peaked at 27.4 GB of host memory with 31G asked, and the carried matrix adds a few GB while it changes hands). Environment as that run (pooled
   allocator, 0.8 of the A30's 24 GB). The job resumes: if it dies, the same sbatch line continues from the last
   finished window (the matrix is rebuilt at each window anyway). Running since 20:43 UTC on ivb13 with 4 chunks (the
   default since 19 Nov; the run without the flag had 10: rounding, time and memory only); host memory peak 16.8 GB in window 0, watch it
   against the 40G. Log on Mendieta:
   `runs/slurm_1d_T8_tplzz60_con_rinB_cluster_hw_keepH_1194684.out`. WHEN IT ENDS: rsync runs/NAME/{report.npz,
   history.csv,settings.json} to eval_data/, grade against the run without the flag (TRIES_1D row 72 lists what), loss plot of both with
   `tools/plot_1d_loss.py`, error-by-radius plots with `tools/plot_1d_err_r.py`, write the result in README,
   TRIES_1D and here. Then the flag in `sing_pinn.py`.
38. 2026-12-09 (the user: "queue the 100 test and write the residual-weighted sampling"): (a) one window keeping
   the matrix with new points every 100 iterations, `1d_T025_rinB_cluster_hw_keepH_nc100` (`--keep_H --n_change 100`),
   Mendieta short, job 1194695. (b) NEW FLAG `sing_1d.py --rw_frac F` (`--rw_pool 4 --rw_c 1`): a fraction F of the
   interior and end-slice points of every draw chosen with probability q / mean(q) + c among 4x as many candidates
   of the base distribution, q = the point's summand of einstein + gauge; held batch untouched (README, last
   paragraph; mini check: without the flag digit-identical). Its one-window test:
   `1d_T025_rinB_cluster_hw_keepH_rw` (`--keep_H --rw_frac 0.5`, draws every 250). BOTH are graded against window 0
   of the full run keeping the matrix (item 37; held 5.4e-11 at iteration 4000) and the one-window test of item 36
   (5.9e-11): held loss per iteration, errors at t = 0.25 by band (`tools/plot_1d_err_r.py`), seconds. The two ideas
   are kept in separate runs; a run with both comes only after each is graded. Not in the second stages or
   `sing_pinn.py` yet.
   RESULT (README "Result of the two one-window tests", plots/2026-12-09/loss_keepH_interval_rw.png,
   err_r_keepH_interval_rw.png): NEITHER HELPS IN WINDOW 0. Held at iteration 4000: 6.2e-11 (every 100), 6.3e-11
   (half residual-weighted, job 1194696), 5.4e-11 / 5.9e-11 (the two runs at 250 on base points). The interval makes
   no difference; the residual-weighted run is 2x slower between iterations 1250 and 3000 and ends with Khat, B, g
   2 - 4x worse inside r = 3 (one seed). Every run keeping the matrix stops near 6e-11 from iteration ~2750 (half of
   it the end-slice term): THE PLATEAU IS THE OPEN QUESTION (network size? template table? end term?), and whether
   later windows, where the gain of `--keep_H` shrinks (21x in window 0, 3x in window 3), respond differently.
39. 2026-12-09 (the user: "map where the residual sits"): README "Where the residual of the trained window 0
   sits", plots/2026-12-09/residual_where_w0.png, `tools/plot_residual_where.py`, `--eval_tr` now also writes q per
   row on the grid and on base points. WITH THE MATRIX KEPT THE BULK IS NOT THE LIMIT: r = 0.5 - 10 holds 3% of the
   loss (500 - 1000x below the run that rebuilds the matrix). The plateau near 6e-11 is two edges: (a) the shell
   outside the exact core, r = 0.225 - 0.5, Ghat equation, strongest at t < 0.025: it continues the template
   table's own residual (q = 2e-7 inside the core at t = 0, same equation), and at r = 0.23 training does not move
   it; (b) the outer zone r = 20 - 24, chi equation, the same with and without `--keep_H`. Residual-weighted points
   went to those edges, hence no gain. OPEN: why the table has that residual at t ~ 0; the outer zone against the
   boundary condition. Nothing launched for these.
40. 2026-12-09 (the user: "run it"): THE SHELL RESIDUAL OF ITEM 39 IS THE TEMPLATE TABLE'S CUBIC INTERPOLATION IN
   TIME (dt = 0.02). The same nodes with degree 5 in t give 40 - 170x less in r = 0.225 - 0.5 (window mean) and
   3000x less at t < 0.025; degree 3 in t reproduces the spline's level; `--zero_z` changes nothing; the 1D
   solution's nodes are good (README "The residual next to the core...", plots/2026-12-09/table_residual_w0.png,
   `tools/plot_table_residual.py`, eval_data/table_residual/). FIX NOT DONE, the user's choice: (a) degree 5 in
   time in `sing_template.make_radial`, or (b) a table at a finer dt from `reference_1d/sph_reference.py`. After
   it the outer zone r = 10 - 24 (chi equation) is the next limit of window 0.
41. 2026-12-09 (the user: "build the flag and send the test"): `sing_1d.py --tpl_tdeg 5` (degree-5 Lagrange in
   time through 6 snapshots of the template table, cubic spline in r; `sing_template.py`; default 3 unchanged).
   Mini checks in README (last paragraph): the trained window 0 re-evaluated with the flag has interior loss 1.4e-11
   instead of 2.6e-11, end term unchanged (2.3e-11). One-window test `1d_T025_rinB_cluster_hw_keepH_tdeg5`
   (`--keep_H --tpl_tdeg 5`), Mendieta short, job 1194769; grade against window 0 of the full run keeping the matrix
   (held 5.4e-11): held loss per iteration, errors at t = 0.25, and the residual map again
   (`--eval_tr` + `tools/plot_residual_where.py`) to see what is left in the shell and at the end slice.
42. 2026-12-09: RESULT of `1d_T025_rinB_cluster_hw_keepH_tdeg5` (job 1194770; 1194769 died on ivb10, GPU not
   initialised: exclude a node that does that): held 4.7e-11 against 5.4e-11; interior 1.2e-11 from 2.0e-11, END
   TERM UNCHANGED (3.0e-11). The shell's residual that is left equals the table's own through the code's cubic
   spline in r (same values point by point); the nodes at degree 5 in r give 3 - 40x less in the window mean and
   4 - 200x less on the end slice. Errors against the 1D reference unchanged. A feature of the 1D solution's own
   nodes moves outwards and reaches r = 0.225 at t ~ 0.23 (README item 4 of the result). The outer zone r = 10 - 24
   is now 69% of the interior loss. NEXT (the user's decision): quintic spline in r for the table (`--tpl_rdeg 5`,
   not built), then the outer zone. Trick to see the table alone through the code: `--r_in 2.9 --eval_tr PKL`.
43. 2026-12-10: THE FULL RUN KEEPING THE MATRIX FINISHED (`1d_T8_tplzz60_con_rinB_cluster_hw_keepH`, 9 h 41 min,
   34.7 GB of 40G). README "Result of the full run keeping the inverse Hessian", plots/2026-12-10/. Held loss lower
   in all 32 windows (21x in window 0, 2 - 4x in windows 4 - 15, 7 - 215x in 16 - 31; the late rise mostly gone);
   at t = 8 alpha 1.2e-4 (1.6e-3), Khat 1.2e-4 (7.8e-4), B 1.7e-5 (2.2e-4), mass inside r = 3 2e-5 (3e-4); hand-off
   jumps 5 - 30x smaller; mass in r = 10 - 20 unchanged (4.6e-3). `--keep_H` IS THE BASE NOW: every new comparison
   run carries it and is compared with this run. NOTHING RUNNING. Open, in the order found: `--tpl_tdeg 5` helps
   window 0's interior only (item 42); quintic spline in r for the table not built; the outer zone r = 10 - 24; the
   flag in `sing_pinn.py` / `stage2.py`; memory grows 0.6 GB per window (compiled functions kept, not confirmed).
44. 2026-12-10/11 (the user: "Could we make now a head on collision? ... superposed templates; yes, start the
   axisymmetric code with the one-hole check"): `sing_ax.py`, the axisymmetric twin of `sing_1d.py` (network of
   (t, r, z), 16 functions = the 10 radial ones + 6 that vanish for a spherical field; the base ansatz, loss,
   points and optimiser of the 1D run). README "Towards a head-on collision". Checks: `--self_check` (axisymmetry
   1e-12, axis regular, initial data exact); before training equal to `sing_1d.py` to 7 digits at 90 degrees.
   ONE-HOLE CHECK DONE (rows 76 - 77 of TRIES_1D.md, plots/2026-12-10/*_ax_one_hole.png): window 0 at cluster
   settings: held 7.2e-11 (1D 5.4e-11; spherical control 5.7e-11), alpha and chi as 1D, Khat / B / mass 2 - 5x
   higher at the 1e-7 - 1e-6 level, non-spherical parts <= 2e-6, same seconds. STEP 1 OF 3 HOLDS. NEXT, NOT YET
   APPROVED BY THE USER: step 2, two holes at rest for a short time (the two single-hole templates superposed,
   the network correcting them; Brill-Lindquist data at t = 0), then step 3, moving cores. Not tested in
   `sing_ax.py`: several windows, `--z_c` off the origin. NOTHING RUNNING on Mendieta from SBH (the jobs there on
   11 Dec are the Stationary session's).
45. 2026-12-11 (the user: "yes, run the off-centre test and build the two-hole version, and also send the two
   holes"; then "now look at the runs in sbh project"): `sing_ax.py --d` (two holes at rest, superposed templates,
   README "Two holes at rest"). RESULTS GRADED (rows 78 - 80 of TRIES_1D.md, README "Results at cluster settings:
   the hole off the origin for two windows, and two holes at rest", plots/2026-12-11/): the hole at z = 1.5 for
   two windows reproduces the one at the origin and hands off (7.5e-11, 6.2e-11; 1D 5.4e-11, 4.0e-11); two holes
   d = 3 with the cores FROZEN fail (train stalls at 1e-5, the held end term runs away to 0.55: the superposition
   is wrong at the core edges and the network cannot touch them); with `--open_core` the window converges to
   3.6e-10 (one hole 7.2e-11), flat loss summand, constraints 1e-6 - 1e-5, reflection symmetric to 1e-6 without
   being told. No yardstick for the two-hole error. NEXT (not launched): a second seed and a second window of the
   open-core run (`--N_window 2 --tfinal 0.5`), then step 3, moving cores. Outputs in eval_data/<run>/ on the mini
   (grid_w000.npz, report.npz, history.csv); the networks (window_*.pkl) stay on Mendieta under SBH/runs/.
46. 2026-12-13 (the user, 11 Dec: "we should start computing some data where the holes are going against each
   other at a reasonable speed so that we can have a collision at say t = 8 ... compute also the apparent
   horizons and plot some geometrical invariant (4D) quantities"; then "Once it is ok you can launch it on
   Mendieta. Stop near the collision, after that we should switch to a single black hole. The black hole
   punctures should also be trained with the mass."). BUILT: `bbh_id.py` (Bowen-York data, conformal factor by a
   small network; validated against a Legendre/Picard solution for one puncture), `initial_data/bbh_d6_P0.1.pkl`
   (M_irr 0.523099 each, M_ADM 1.015037), `sing_ax.py --id_file / --move / --tpl_mu / --stop_sep` (README "Two
   holes moving towards each other"; self checks 7 - 9), 4D invariants and the common-horizon search in
   `--eval_geom`. GRADED: the at-rest run to t = 1 (row 81): fine to t = 0.75, window 3 fails at one core edge;
   diagnosis: the open core edge at r = 0.225 is an inflow boundary without data until t = 1. IN FLIGHT on
   Mendieta (short, one window per job, chained): rows 82 (at-rest control with points down to r = 0.05) and 83
   (the boosted run, same core setting), windows 0 - 3 each. NEXT: grade both at t = 1 (loss plot, plot_ax_two,
   --eval_geom + plot_ax_geom + plot_ax_invariants; for row 83 pass the run's own flags, `--move --tpl_mu`
   included, to --eval_geom); if the r = 0.05 core holds through t = 1, queue the boosted windows 4 - 31 with the
   same command (the chain stops by itself at separation 1.5: file STOPPED); then build the single-hole stage
   after the common horizon. OPEN: sing_1d.py's `--tpl_mu` does not scale c, d (self check 8); row 56's verdict
   was obtained with it. Long local computations must be started with nohup (background tasks of the session
   were killed twice when the session ended).
47. 2026-12-13, later. (a) Row 82 GRADED: points down to r = 0.05 remove the stall of window 3 (9.5e-8 against
   7.3e-7) but the loss sits at r = 0.05 - 0.1 and grows 2.5 - 6.6 times per window; M_irr to 1.8e-4 at t = 1,
   as with the larger core. Not a cure. (b) Row 83: the boosted window needs ~62 min (timeout in `short`):
   `multi`, 90 min per window, jobs 1198237 - 1198240; windows 0, 1 graded (held 1.6e-7, 2.9e-7; z_c, mu move
   sensibly; Hawking mass at R = 16 loses 1.3e-3 in two windows); windows 2, 3 IN FLIGHT; NOT queued beyond
   t = 1. (c) BUILT: `sing_ax.py --merge_from` (the single hole after the collision: template of trained mass at
   the origin, hand-off only outside `--merge_rs`, interior free; README section), TESTED from a one-hole run
   (rows 84, 85): reproduces the 1D reference outside the horizon (1.5e-6 in alpha) like the normal continuation.
   (d) Table to t = 24: `reference_1d/sing_bl_m0.5_dense_r3_t24.npz` (on Mendieta too), to be used from t = 8 on
   (the t = 8 table would be extrapolated). NEXT: grade boosted windows 2, 3 (`--eval_geom` with the run's flags;
   the scratch script grade_1213.sh shows the commands); then improve the two-hole accuracy before a long run:
   candidates in README "Points down to r = 0.05 at rest" (mirror symmetry in the network, a smaller rho scale at
   the punctures, trained mass at rest) - the user has not chosen yet. plot_ax_geom.py / plot_ax_invariants.py
   have not been run on a `--merge_from` run. A resubmitted window APPENDS to history.csv: remove the rows of a
   timed-out try (done for row 83; its curve is history_timeout_1198195.csv).
48. 2026-12-13, night. The user: "I said I want the boosted run going. We shall build from there." Row 83 graded
   to t = 1 (README table) and QUEUED ON: jobs 1198450 - 1198460 (`multi`, 4 windows per job, afterany chain,
   targets t = 2 .. 12, table to t = 24, `--stop_sep 1.5`). Watcher with phone notifications: scratch
   `watch_boosted.sh` on the mini (nohup; restart it if the mini rebooted). TO DO as windows arrive: rsync, loss
   plot, `plot_ax_two.py`, `--eval_geom` (scratch `geom_boosted.sh`: it takes the number of windows from the
   directory) + `plot_ax_geom.py` + `plot_ax_invariants.py`, README table; watch for the common horizon
   (`common_m_irr` in geom.npz) - the single-hole stage starts from the first window end where it exists, with
   `--merge_rs` inside it, `--mu_init` about the common horizon's mass, `--r_c 2 --r_min 0.1 --inner_hw 0.3`.
   If t = 12 comes without the stop: queue more jobs the same way. Improvements (mirror symmetry, rho scale,
   far-zone hand-off) are to be tested as separate runs beside this one, not instead of it.
49. 2026-12-14. THE CHAIN OF ITEM 48 PRODUCED NOTHING: eleven jobs each trained window 4 and died in its report
   (GPU out of memory loading grid_map) before the window was saved; exit code 0, afterany, so each repeated it.
   Cause: the three-times-larger t <= 24 table (my untested change). FIXED (bd1919a: window saved before the
   report, report routines loaded before training, FAILED marker in sing1d.sbatch, MEMFRAC) and REQUEUED: jobs
   1198525 - 1198536 (t <= 8 table to window 31, then `sing_bl_m0.5_dense_r3_t24_dt006.npz`), to t = 13. FIRST
   THING TO CHECK: that job 1198525 wrote window_004.pkl. If a job with the dt 0.06 table would start a window
   below t = 8 (the chain slipped), cancel it: that table is only good for tau >= 7. The user, 14 Dec: "we need
   to put many more points per window" -> rows 86 (four times the points) and 87 (four times the iterations) on
   window 0, jobs 1198523, 1198524; grade both against window 0 of row 83 (loss plot of the three), then ask /
   apply to the run: the settings file fixes points and iterations per run, so a change means a new run from
   t = 0 (or a deliberate edit of settings.json).
50. 2026-12-14, 20:45. The fix of item 49 worked: job 1198525 saved windows 4 - 7, job 1198526 windows 8 - 10 and is
   on window 11 (row 83 is at t = 2.75; jobs 1198527 - 1198536 behind it). Rows 86, 87 graded: ITERATIONS, NOT
   POINTS (window 0: held 1.59e-7 at 4000 iterations, 8.13e-8 with four times the points, 2.64e-9 with 16000
   iterations, equal cost; README "More points or more iterations per window?"). But in the run the held loss
   climbs from t = 1.5 (2e-7 -> 1.6e-6 in windows 8, 9) and turns noisy there, and window 0 says nothing about
   that. Queued (nice=200, so the first run's chain goes first): row 88 (window 8 again from window 7, 16000
   iterations, job 1198733), row 89 (the same with four times the points, job 1198734), row 90 = THE SECOND
   BOOSTED RUN, 16000 iterations per window from t = 0 (jobs 1198735 - 1198738, three windows each, to t = 3.25).
   Watchers on the mini (nohup, scratch): `watch_boosted.sh` (first run), `watch_second.sh` (rows 88 - 90).
   TO DO when they end: rows 88 / 89 against window 8 of row 83 (loss plot of the three); row 90 against row 83
   window by window (held, z_c, mu, M_irr drift, Hawking mass at the seams); the user has not yet been asked
   whether the first run should be replaced by the second if it proves better (the user's rule: the requested run
   is kept going). `report.npz` of row 83 has eleven duplicate entries at t = 1.25 (README); not edited while the
   chain runs. Geometry to t = 2.75: no common horizon, M_irr drift up to 1.75e-3.
51. 2026-12-14, 23:00. The user, on rows 86 / 87: "So we should use more iterations per window". DECIDED: two-hole
   runs use 16000 iterations per window. Row 90 (the second boosted run, 16000 iterations from t = 0) is now the
   main line: its jobs' nice set back to 0, chain extended to t = 7 (jobs 1198848 - 1198852 after 1198738; three
   windows per job, 11 h limit; t <= 8 table throughout). Beyond window 31 use the dt 0.06 table as in item 49.
   Row 83 (4000 iterations) is kept going as the scout: at 45 min per window it reaches the collision first and
   lets the stop rule and the single-hole stage be exercised before the 16000-iteration run gets there. It was at
   t = 3.0 (window 11 held 5.3e-7: the climb of windows 6 - 9 turned around). Mendieta full on the night of 14 Dec
   (all 36 GPUs): every job pending. Rows 88, 89 (window 8 again) still queued with nice 200.
52. 2026-12-15, 19:30. Row 90 (16000 iterations, the main line) at t = 1: held 2.6e-9 .. 7.5e-9, M_irr within
   2.1e-5: the gain carries through the windows (README item 7, 8 of "More points or more iterations"). Row 83
   (the scout) at t = 4: held back to 2.2e-7, z_c = 2.5297, velocity -0.152, no common horizon, proper distance
   6.66 and falling 0.36 per unit time: the collision is later than t = 13, so the scout's chain (ends at window
   51) will need more jobs with the dt 0.06 table (good to tau = 24). Queue on Mendieta is the bottleneck: the
   16000-iteration run did three windows in 9 h and then waited; rows 88, 89 have not started. At 3 h per window
   the main line needs ~6.5 days of GPU to t = 13: told the user.
53. 2026-12-15, 22:30. The user: "I think we should make a run with the two bh closer and with a bigger speed so
   that they meet at around t=2, at most. That was the run I proposed." THE CLOSE RUNS ARE NOW THE MAIN LINE. The
   data 6 apart with momentum 0.1 were my misjudgement (collision later than t = 13; the critical separation of
   Brill-Lindquist data is 0.767, not 1.5; README "Closer and faster"). New data: holes 1.6 and 1.2 apart, momentum
   0.2 each (`initial_data/bbh_d1.6_P0.2.pkl`, `bbh_d1.2_P0.2.pkl`; no common horizon at t = 0, self-check clean).
   The common-horizon search was checked on Brill-Lindquist data at rest (found at 0.6 and 0.72, none from 0.8).
   Queued on Mendieta (rows 91 - 94): probes 1199011, 1199019 in `short`; 1.6 apart with 4000 iterations
   1199012 - 1199014; 1.2 apart with 4000 iterations 1199020 - 1199022; 1.6 apart with 16000 iterations
   1199015 - 1199018; all to t = 2.5, `--stop_sep 0.5`. The runs 6 apart (rows 83, 90) wait behind with nice 500;
   the user was asked whether to cancel them and has not answered. Mendieta's nodes are draining for a reboot.
   TO DO: look at the probes (held loss at 500 iterations; the templates overlap at these separations, held 1.5e-2
   before training); after each job `--eval_geom` for the first common horizon, then the single-hole stage
   (`--merge_from`, item 47 / README "The single hole after the collision"); grade with the loss plot. Watcher:
   scratch `watch_close.sh` (nohup). Rows 88, 89 (window 8 again) were running at 22:20 (jobs 1198733, 1198734).
   23:25: both probes ended well (held at 500 iterations 3.9e-4 and 6.6e-4, row 83 had 2.8e-4 there): the close
   data train at the rate of the far ones. The chains' first jobs (1199012, 1199015, 1199020) wait by priority.
54. 2026-12-16, 07:30. Both 4000-iteration close runs (rows 92, 93) are at t = 1: held 1e-7 .. 4.6e-7, NO COMMON
   HORIZON yet; proper distance between the horizons 3.04 (1.6 apart) and 2.49 (1.2 apart), falling 0.9 per unit
   time; rough mark for the merger: 2.5 (Brill-Lindquist at rest), i.e. soon for 1.2 apart, t ~ 1.6 for 1.6 apart.
   Next jobs 1199013 and 1199021 (to t = 2) pending; the 16000-iteration close run (row 94) is in window 1 (window
   0 held 1.4e-9). Rows 88, 89 graded: window 8 of the run 6 apart is cured neither by 16000 iterations (4.0e-7,
   noisy) nor by four times the points (1.57e-6, smooth); README. The runs 6 apart are running again (scout in
   window 17, 16000-iteration run in window 4); the user has still not said whether to cancel them.
   TO DO at each job's end: rsync, scratch `geom_close.sh RUN ID_FILE`, plots as in `plots/2026-12-16/`; at the
   first common horizon the single-hole stage.
55. 2026-12-16, 21:10. THE COLLISION IS THERE. Both 4000-iteration close runs reached t = 2.5: common horizon first
   found at t = 2.10 (1.6 apart; M_irr 0.968 -> 0.998 at t = 2.5, M_ADM 1.0201) and at t = 1.25 (1.2 apart; 0.973
   -> 1.0116 at t = 2.25). Window 9 of the run 1.2 apart is wrong (horizon mass 1.0246 > M_ADM 1.0140): trust it to
   t = 2.25. The held loss doubles per window from t = 1 (9e-6 at t = 2.5 in the run 1.6 apart). `--eval_geom`
   corrected: a horizon is accepted only inside its search region (the common-horizon Newton had converged at
   infinity; commit 6950f9f, pulled on Mendieta). New tool `tools/plot_ax_merger.py`. README "Closer and faster".
   QUEUED: the single-hole stage from both (rows 95, 96): probes 1199356 (from 1.2 apart at t = 2) and 1199359
   (from 1.6 apart at t = 2.5), chains 1199357 - 1199358 and 1199360 - 1199361 after them; `--merge_rs 0.6`,
   `--mu_init` = M_ADM. The 16000-iteration run 1.6 apart (row 94) is in window 5 (job 1199016), then 1199017
   (windows 6 - 8: its common horizon), 1199018. The runs 6 apart go on (scout in window 26, t = 6.5, z_c = 2.14;
   16000-iteration run in window 8); the user has not said whether to cancel them.
   TO DO: grade the stage (horizon mass against M_ADM, Kretschmann on the horizon -> 1, loss plot); when row 94 has
   its common horizon, the stage from it (the run to keep); evaluate with `geom_close.sh` (scratch) each time.
56. 2026-12-16, 21:35. The user: "we can cancel the 6 apart and concentrate on this. Notice that even at 16000
   iterations we are not reaching any plateau yet." DONE: every job of rows 83 and 90 cancelled (they ended at
   t = 6.75 and t = 2; final copies in eval_data; README), their two watchers stopped. THE CLOSE RUNS ARE THE ONLY
   LINE NOW. On the plateau: true in windows 0, 1 of row 94 (slope -2.4 at 16000 iterations), not in windows 2 - 4
   (window 4 flat and noisy over its last 4000); README table. Row 97 queued: window 0 with 64000 iterations (job
   1199362). OPEN, for the user: whether the main line goes to more iterations per window (32000 = 6 h per
   window), given that the later windows flatten. The stage probes (1199356, 1199359) started at 21:27.
   21:40: both stage probes ended well (500 iterations: held 2.2e-3 and 3.4e-3, the hand-off term carries it and
   falls: 4.4e-3 -> 1.6e-3, 9.1e-3 -> 2.2e-3); jobs 1199357, 1199360 released. Watcher: scratch `watch_stage.sh`.
57. 2026-12-17, 00:45. The user: "are you also continuing the run with the two holes? It is not clear when to
   switch from the two to the single." It was not being continued; now it is: row 98, the 4000-iteration run 1.6
   apart on to t = 3.5 (jobs 1199366, 1199367). PLAN: evaluate its horizons at t = 3 and 3.5 (`geom_close.sh`),
   start the stage from those times too (`--merge_rs` from the geometry), and compare the stage from t = 2.5 (row
   96) with the two-hole run on t = 2.5 - 3.5 (common horizon mass and shape, Hawking masses): that comparison
   decides the switch time. The stage from the run 1.2 apart at t = 2 (row 95) is slow in its first window (held
   1.3e-4 at iteration 3000). In flight: 1199357 (row 95), 1199362 (row 97, 64000 iterations); pending: 1199360
   (row 96), 1199017 (row 94, windows 6 - 8).
58. 2026-12-17, 01:30. The user approved items 1 - 5 of the switch-time plan ("Good in all points") and asked for
   "a plot on the z-t plane of the constraint violation and the trapped horizon and the places for the templates".
   DONE: `--eval_geom` stores the constraints on the z axis at every time (`axis_*`, `--geom_axis_z`), new tool
   `tools/plot_ax_zt.py` ("+" joins a two-hole run and its stage on one axis), plot
   `plots/2026-12-17/zt_constraints_close_runs.png`, README. Use this plot for the stage too when its windows exist
   (two-hole run + stage in one row), and `geom_zt.sh RUN ID_FILE` (scratch; `--geom_nt 26`) for the fine sampling.
59. 2026-12-17, 03:20. The user: "the white dashed lines are not following the holes" (fixed: one colour per hole;
   each template's inner 1/e line lies beside the other hole), then "I think we are taking too wide templates. Can
   you show other quantities the same way to check that?" DONE: `--eval_geom` stores the network-off residuals and
   four fields with / without the network on the axis; `plot_ax_zt.py --panels ... --wrap N`; plots
   `zt_templates_d16.png`, `zt_templates_d12.png`. FINDING: yes, the overlap zone is where the network works
   (README table: +0.38 in ln alpha at the midpoint by t = 2.5, 6 times the outer side; the same at 16000
   iterations). TEST QUEUED: rows 99, 100, `--r_c 0.5` and `0.7` on the run 1.6 apart (probes 1199370, 1199374;
   chains 1199371 - 1199373, 1199375 - 1199377). To grade against row 92 with the loss plot, the z-t plots
   (`geom_zt.sh` needs `--r_c` of the run: edit BASE2), M_irr drift and the common-horizon time.
60. 2026-12-17, 04:10. FIRST GRADING OF THE SINGLE HOLE (row 95, from the run 1.2 apart at t = 2, to t = 3): its
   horizon mass is 1.0252 at the hand-off against the two-hole run's 1.0060, and above M_ADM (1.0140) throughout
   (1.0328 at t = 3); it relaxes towards a sphere. README table, `merger_stage_from_d12.png`. The horizon search
   took an inner surface (r = 0.29): `find_horizon(outermost=MERGE)` now. Evaluate a stage with scratch
   `geom_stage.sh RUN PARENT MERGE_WINDOW MU_INIT RS [NT] [OUTNAME]`; plot with `plot_ax_merger.py
   "LABEL=PARENT/geom.npz+STAGE/geom.npz,M_ADM"` (no "=" in the label). TEST QUEUED: row 101, 16000 iterations
   (job 1199384). Watcher `watch_rc.sh` (narrow templates, continuation, 64000 test, this job).
61. 2026-12-17, 09:30. STATE. (a) Both single holes graded: horizon too heavy from the hand-off on, +1.9% (from 1.2
   apart at t = 2) and +4.1% (from 1.6 apart at t = 2.5), above M_ADM; the two-hole runs have no surface farther out
   (common search now: continuation and a new outermost search, the larger). README, `merger_stages.png`. (b) The
   64000-iteration window 0: floor 7.5e-10 from iteration 25000; died of NaN at 27000, cancelled; `qn_segment`
   now discards a segment that ends non-finite (both codes). (c) Narrow-template probes done (5.4e-4, 5.6e-4 against
   3.9e-4), chains 1199371 - 1199373, 1199375 - 1199377 pending. (d) Running: 16000-iteration run 1.6 apart in
   window 7 (1199017), two-hole continuation in window 10 (1199366). Pending: 1199018, 1199358, 1199361, 1199367,
   1199384 (16000-iteration single hole). DECIDED by the user (17 Dec): "stay at 16000 iterations per window". OPEN: what to do
   about the hand-off (later switch / smaller sphere / hard hand-off), after rows 98 and 101.
62. 2026-12-17, 12:45. THE HAND-OFF WORKS WITH 16000 ITERATIONS (row 101): single hole from the run 1.2 apart at
   t = 2: horizon 1.0053 against the two-hole 1.0060, same shape, below M_ADM to t = 2.5. The 4000-iteration single
   holes are superseded. Two-hole run 1.6 apart fine to t = 3 (common horizon 1.0107). QUEUED: 1199412, 1199413
   (row 101 to t = 4.5), 1199414 (row 102: from 1.6 apart at t = 2.5), 1199415 -> 1199416 (row 103: from t = 3).
   Watchers: `watch_s16.sh` (these), `watch_rc.sh` (narrow templates, continuation), `watch_stage.sh`. NEXT: grade
   rows 102, 103 with `geom_stage.sh` (parent window 9 / 11, mu 1.02) and `plot_ax_merger.py PARENT+STAGE`; the
   switch-time comparison on t = 3 to 3.5; narrow templates near the collision.
63. 2026-12-17, 19:40. (a) MAIN RUN (1.6 apart, 16000 iterations) at t = 2.5: common horizon from t = 2.15, M_irr
   0.9968 at 2.5, individual drift 2.1e-4; continued to t = 3 (job 1199467). (b) Hand-off at 16000 iterations works
   from the run 1.6 apart too: +0.33% at t = 2.5, +0.07% at t = 3; the 4000-iteration two-hole run degrades after
   t = 3 (common horizon reaches M_ADM). (c) THE PUNCTURES LIVE ON INSIDE THE SINGLE HOLE (chi, lapse -> 0 on their
   continued trajectories; `zt_single_hole_punctures.png`), no core around them: singular residual, held spikes,
   NaN segments. TEST: `--r_min 0.5` (rows 104, 105; probes 1199468, 1199470; runs 1199469, 1199471). (d) Narrow
   templates: 2 to 3 times lower loss, 3 times less drift up to t = 2; collision windows pending. Watcher:
   `watch_core.sh`. NEXT: grade rows 104, 105 against 103, 101 (held spikes gone? horizon unchanged?); then the
   main line's single hole from the 16000-iteration run at t = 3 with the core; decide the template width for
   the main line with the user once the narrow runs pass the collision.
64. 2026-12-17, 21:00. **THE USER'S DIRECTION (verbatim in README): nothing inside the horizon matters; the aim is
   the RADIATION OUTSIDE.** Switch to ONE template (the others forgotten), its core a bit inside the horizon, the
   correct mass, single-hole points; the user would switch when the horizon is spherical to 1%. Measured: 1% at
   t = 5.4 (1.2 apart) / 6.3 (1.6 apart), e-folding time 1.0; the two-hole ansatz ends at t = 4.2 (punctures 0.5
   apart) and degrades from t = 3. So: single hole with a core inside the horizon from t = 2 / 3 (rows 105, 104,
   core 0.5), queued on to t = 5.5 / 6.5 (jobs 1199475 - 1199477, 1199472 - 1199474). Told the user of this
   difference from "wait until 1%"; if they insist on waiting with two holes, the two-hole code needs a core
   over the inside of the common horizon and frozen centres. Job 1199413 cancelled (row 101 beyond t = 3.5).
   TO BUILD: wave diagnostic at fixed radii; re-adjusting the template at 1% (needs `--merge_from` from a
   single-hole run: `load_run` skips the merge flags today).
65. 2026-12-17, 22:30. THE USER: not 1% (not feasible); wait until the new exclusion zone covers both old ones, "until
   4.5 if possible"; "keep evolving the two holes and then try what is best merging at different times". DONE:
   two-hole runs queued on (main 16000: 1199480 to t = 3.5, 1199481 to t = 4; 4000: 1199482 to t = 4.25; the stop
   rule ends them at t = 4.2); single holes with core 0.5 from t = 3, 3.5, 4 of the main run (1199483 - 1199485)
   and from t = 3.5, 4 of the 4000 run (1199487, 1199488): rows 106 - 110, beside 104. README has the table of the
   untrained jump against the hand-off time (curvature part shrinks, gauge part does not). NEXT: grade each with
   `geom_stage.sh RUN PARENT WINDOW 1.02 0.6` (edit its `--r_min 0.1` to 0.5 for the core runs!) and
   `plot_ax_merger.py`; one table of hand-off error against switch time for the user.
66. 2026-12-18, 04:30. THE USER ASKED FOR A REPORT on the head-on collision: `docs/head_on_report_2026-12-18.pdf`
   (tex + figs in `docs/head_on_report_2026-12-18/`, set-up figures by `tools/plot_report_head_on.py`). Gradings
   (README "State of 18 Dec"): main run clean to t = 3 (common horizon 1.0085 < M_ADM, drift 2.1e-4); the
   4000-iteration twin wrong past t = 3.25 (so job 1199488, row 110, CANCELLED); core 0.5 cures the single hole
   (rows 104, 105: 30 - 100 times lower, horizon continuous); narrow templates 2 - 4 times lower through the
   collision. Running: 1199471 (row 105 to t = 3), 1199487 (row 109). Queue: 1199480/81 (main to 3.5/4), 1199483 -
   85 (single holes from the main run at 3, 3.5, 4), 1199472 - 77 (continuations), 1199377 (r_c 0.7, waits for
   nodes). Watcher `watch_core.sh`. NEXT: grade rows 106 - 108 (switch-time table for the user); the radiation
   diagnostic outside the horizon; the template-width decision (user).
67. 2026-12-18, 11:00. (a) `--fit_tpl window` (the user's idea: fit tau, mu to the two-hole state outside the
   horizon): halves the lapse jump, cost -15%; the rest is non-spherical (gt, Ghat, shift at r 2 - 5). Row 111.
   (b) Psi_4 in `--eval_geom --psi4_only` + `tools/plot_ax_psi4.py`: no radiation from the merger reaches r >= 8
   before t of about 10 - 20; needs single-hole evolutions to t = 25 - 45 (the two-hole ansatz ends at t = 4.2).
   (c) RUNS MOVED TO THE HUB: `ax_merge_fit.sh` (row 111 with the fit, then row 106 without), then
   `ax_main_to425.sh` (main run on to t = 4.25, then single holes from it at 3.5, 4); keepalive pid in
   `~/hub_keepalive_axmain.log` (RELAUNCH relaunches both). Results on serafin `~/Julia/PINN/SBH/runs`.
   NEXT: grade 111 vs 106; Psi_4 of every single hole; plan long single-hole runs (longer windows: test 0.5, 1.0).
68. 2026-12-20, 03:40. Hub batches done: main run to t = 4.25 (last two windows troubled, punctures 0.5 apart); the
   later the switch the lower the single hole's loss (t = 4: 7.8e-9, 1.8e-9 vs t = 3: 4.9e-8, 7.2e-9), horizon
   continuous within 0.04%; `--fit_tpl` no gain (dropped). RUNNING on the hub: `ax_long_t4.sh` (single hole from
   t = 4 to t = 10, 24 windows of 0.25, about 34 h; keepalive log `~/hub_keepalive_axlong.log`). Mendieta: the
   continuations of rows 104, 105 resubmitted (1200054 - 59) after the settings-key failure (fixed). NEXT: Psi_4 of
   the long run as windows arrive (`geom_stage.sh ... geom_psi4` with EXTRA=--psi4_only RMIN=0.5); longer windows.
69. 2026-12-20, 05:00. The user asked why the two-hole core (0.05) is so much thinner than the single hole's (0.5):
   history (0.05 from the at-rest stall of a 0.225 open core, 13 Dec; 0.5 to cover the surviving punctures, 17 Dec).
   Proposed one rule (core about half the horizon radius); the user approved the test: row 112, main run with
   `--r_min 0.15`, t = 0 to 1 (Mendieta probe 1200077, run 1200078). Grade against the main run's windows 0 - 3
   (held 1.42e-9, 3.75e-9, 6.36e-9, 8.20e-9; individual M_irr drift) with the loss plot.
70. (20 Dec, 16 UTC) Long single hole on the hub at t = 6.75 of 10: loss falling (1.3e-10 per window), horizon
   1.01908 and round to 0.6%, Psi_4 merger pulse moving out (README "Long single hole to t = 6.5"). Watch: Hawking
   mass at r = 20 falls 4e-3; template mu drifts up (gauge). Core 0.15 probe fine (2.3e-4 vs 3.9e-4), run 1200078
   and the Mendieta continuations 1200054 - 59 wait on priority.
71. (21 Dec, 15 UTC) Long single hole FINISHED at t = 10 (README "Long single hole finished at t = 10"): Psi_4 pulse
   at r = 8; open: Hawking-mass drift outside, template table ends at tau = 8 (t about 12) - a longer run needs a
   longer table; hub idle. Core 0.15 (row 112): 2 - 12 times lower loss than core 0.05 in windows 0 - 2, same
   horizon masses; window 3 running (job 1200078, watcher pid 68879). Continuations resubmitted (BASE=" " rule):
   1200408 - 13; check their first settings line.
72. (21 Dec, 14 UTC) RUNNING on the hub: `jobs/hub/ax_core015.sh` = two holes with core 0.15 to t = 4.25, then
   the single hole from t = 4 to t = 20 (rows 112, 113; README "The core-0.15 run moved to the hub"). The batch
   changes the template table at t = 11 (tau guard). Grade the two-hole part against the main run window by
   window (loss plot, horizons with `RMIN=0.15 RC=1 geom_close.sh`), watching t 0.75 - 1 for a stall. Mendieta:
   only the continuations 1200408 - 13 wait. Not started (the user has not said): the finished long single hole
   (core-0.05 parent) beyond t = 10.
73. (22 Dec, 03 UTC) Core 0.15 at t = 1.75: 2 - 52 times lower loss than the main run, horizons steadier (README
   "Core 0.15 graded to t = 1.75"). Two-hole windows take 2.8 h on the hub: collision about 23 Dec 06 UTC. The hub
   server stopped after 12 h; keepalive relaunched (1 of 8).
74. (22 Dec) Comparison plots of the two cores: `plots/core_compare_latest/` redrawn every 3 h by the mini's loop
   (scratch `compare_cores_loop.sh`, log `compare_cores_loop.log`; if the scratch dir was cleared, the recipe is in
   README "Plots comparing the two cores"). `plot_ax_psi4.py --qnm` overlays the l = 2 quasinormal mode; new
   `tools/plot_ax_mirr_drift.py`. Horizon-mass drift at all times: 1.7e-4 (core 0.05) vs 2.5e-5 (core 0.15).
75. (22 Dec, 15 UTC) Core 0.15 at t = 2.5: loss 1e-9 - 3e-9 through the common horizon's appearance (main run
   1e-7 - 6e-7). Hub server lives 12 h: up to one window lost per stop; keepalive now MAX_RELAUNCH 20. Idea not
   done: a checkpoint inside a window (sing_ax.py saves whole windows only).
76. (22 Dec, 17 UTC) `--ckpt_every` in sing_ax.py (checkpoint inside a window; tested bit-identical on the mini,
   both code paths); the hub batch passes `--ckpt_every 1000` and takes it at the next server stop (about 23 Dec
   02 UTC) - CHECK then that the log shows "checkpoint at it 1000" lines and, after the following stop, "resumed
   inside window". New plots: rays one row per run, `plot_ax_spec_maps.py` (speciality index on x-z at several
   times). README "Checkpoint inside a window, rays in one row, speciality maps".
77. (23 Dec, 15:30 UTC) Core 0.15 at t = 3.5 (50 - 330 times below the main run's loss). `--ckpt_every` verified on
   the hub (resumed inside window 14). OPEN: the hub runs 3 times slower since 23 Dec 09:35 UTC (1.8 s/iteration;
   likely another job on the same card); if it lasts into the single hole, propose Mendieta for it.
78. (23 Dec) The user wants to try Clementina XXI (Intel GPUs). BLOCKED: no VPN client on the mini (the user's
   step: openfortivpn with sudo and the password, or the laptop). `jobs/clementina/sing_ax.sbatch` is ready; the
   order of probes is in README "Clementina XXI asked for". On record: SBH's float64 gradients did not compile
   there in October.
79. (23 Dec, 18 UTC) Clementina: access works (VPN run by the user on the mini; key `~/.ssh/id_cxxi`; venv
   `~/venvs/pinn-oneapi-012` with plugin 0.12.1). sing_ax.py starts (held loss before training equal to
   Mendieta's) and dies in its first gradient: the plugin's oneDNN lacks the fallback kernels for float64 X^T Y
   with 128 - 1024 rows and for products with a fused scalar factor (README "Clementina XXI: access works; ...").
   IN FLIGHT: job 1606331, the two-hole probe with `XLA_FLAGS=--xla_disable_hlo_passes=cublas-gemm-rewriter`
   and a 4 h limit (the 1 h job ended still compiling); scratch `watch_cx_nogemm.sh` sends the outcome. If it
   trains: compare held losses at iterations 250 / 500 with Mendieta's 3.5088e-3 / 2.4249e-4 and the seconds per
   iteration with the hub's 0.62, tell the user BEFORE moving any run. If not: plugin 0.12.2 in a container, or
   upstream report. The hub is back at 0.62 s per iteration (window 15, t 3.75 - 4.0, best held 2.0e-9).
80. (23 Dec, 21 UTC) CLEMENTINA RUNS sing_ax.py with `--ew_algebra --chunks 1` (in the sbatch by default): 0.69 s
   per iteration at width 60 (the A30: 0.65), first compile 25 min. README "Clementina XXI runs sing_ax.py".
   IN FLIGHT there (TRIES 114, 115): control width 60 windows 0 - 1 (job 1606433; compare best held with the hub's
   6.2e-10, 6.2e-10 - if it is far off, STOP the width-80 run and find out why before anything else), width 80 to
   t = 4.25 (1606434, chained 1606435), probe width 100 (1606436). Mendieta `short` 1200938: does `--ew_algebra`
   speed up the A30? (it halves the mini's time) - if yes, propose it for every run. The hub batch is in its last
   two-hole window (t 4.0 - 4.25), the single hole follows by itself. The watcher for Clementina is scratch
   `watch_cx_runs.sh` (needs the user's VPN up on the mini).
81. (23 Dec, 23 UTC) CLEMENTINA CONFIRMED AND 1.8x FASTER; SECOND STAGE BUILT. Control width 60 window 0: best held
   5.74e-10 (hub 6.17e-10), 0.357 s per iteration over the window (hub 0.646; the probe's 0.69 was the first
   iterations). Width 80 is BEHIND width 60 at every iteration of window 0 so far; width 100 does not fit (out of
   memory). `--ew_algebra` gives no speed on the A30 (Mendieta 1200938: 0.66 s). The user: "we can make a second
   stage network run on top of the previous instead of just enlarging the network" -> `sing_ax.py --stage_base
   RUN` (README "a second stage"; N = N1 + eps N2, first stage frozen per window, eps = rms residual, compiled
   once). IN FLIGHT on Clementina (TRIES 116, 117): second stage over the control (1606476, windows 0 - 1), and
   the equal-budget control, 32000 iterations in window 0 (1606477). GRADE: second stage window 0 best held
   against 5.74e-10, against the 32000-iteration run and against width 80; loss plot with `tools/plot_1d_loss.py`
   (histories fetched into scratch `cxh/`; plot so far `plots/2026-12-23/loss_clementina_width60_width80.png`).
   If the second stage wins: run it over the hub's core-0.15 run to t = 4.25 (copy that run to Clementina), then a
   second stage of the single hole. The user expected Clementina 10x an A30: one run uses ONE tile; a several-fold
   gain needs one run spread over the tiles of a node (not written). Width 80 keeps running (requested run).
82. (24 Dec, 16 UTC) `sing_ax.py --tiles K` WRITTEN (one run on the K tiles of the job; README "One run on several
   tiles"): the probe gives exactly 2.00 on the two tiles of one card. Real test `cx_probe_two_holes_width60_tiles2`
   (Clementina 1606481) NOT READ: the VPN dropped 23 Dec 23:45 UTC and was still down 24 Dec 16 UTC (the user's
   step). TO READ when it is back: (a) that probe's s per iteration against 0.35 on one tile; (b) second stage
   (1606476): held 6.21e-10 -> 1.94e-10 by iteration ~4500 of window 0 at the last reading - its end, against the
   32000-iteration control (1606477) and width 80 (window 0 best 6.97e-10, behind width 60's 5.74e-10); (c) the
   control's window 1 (8.55e-10 at iteration 13000; hub 6.2e-10). Fetch histories into scratch `cxh/`, loss plot,
   TRIES 114 - 117. If --tiles 2 holds: make it the sbatch default, and try 4 cards (--gpus=4, --tiles 8 needs the
   outer sphere count a multiple of 8). Hub: two holes with core 0.15 FINISHED to t = 4.25 (best held 1.3e-9 to
   3.7e-9 per window from t = 1); its single hole from t = 4 is in window 11 of 28 (t = 6.75 - 7), best held
   7e-11 to 1e-10 per window since t = 5.75, mu = 1.0203, tau = 5.46 at t = 6.75. Mendieta 1200410 running
   (single hole from the core-0.05 parent at t = 3, window 13); 1200413 done (14 windows).
83. (24 Dec, 20 UTC; VPN back - the user starts it with `clementina/vpn.sh`) READ AND GRADED (README "The second
   stage, graded in window 0"; TRIES 114 - 118; plot `plots/2026-12-24/loss_second_stage_window0.png`): SECOND STAGE
   WINS in window 0: best held 1.56e-10 against 5.74e-10 (first stage), 5.98e-10 (32000 iterations), 6.97e-10
   (width 80); but its held loss jumps at single checks (overfits the draw). IN FLIGHT on Clementina: second stage
   window 1 (1607152, after a sporadic plugin crash of 1606476), second stage with twice the points in window 0
   (1607166, TRIES 118), width 80 (1606434, window 10; chained 1606435). `--tiles 2` in the REAL run is SLOWER
   (0.52 against 0.35 s per iteration) although the probe gave 2.00: four timing probes `cx_time_*` (1607167 -
   1607170, `SING_AX_TIMING=1`, `SING_AX_DENSE`) say where the time goes - read them, fix, and only then use
   --tiles. NEXT if twice the points removes the jumps: the second stage over the hub's core-0.15 run to t = 4.25
   (copy that run to Clementina), then over the single hole. Mendieta: both single-hole continuations done (14
   windows), not graded. Hub single hole: window 14 of 28 on 24 Dec 19:40 UTC, 0.29 s per iteration.
84. (24 Dec, 20:15 UTC) THE USER: "Second stages must be at least with 1.5 number of points" and the number of points
   goes into EVERY table of runs. `--stage_base` defaults to 1.5 times (54000 per draw on the cluster) and refuses
   fewer. The 1.0-times second stage was stopped in window 1 (1607152 cancelled by me); the run at 2.0 times (71000
   per draw) does window 0 (1607166) then window 1 (1607193, chained). TIMING (README "Where the time of an
   iteration goes"): value-and-gradient = 80 % of an iteration; two tiles were slower only because of the
   product-and-sum dense layers (3 times the matrix product per point) - `--tiles` now keeps matrix products, and
   works where each tile's sets keep the cluster counts, i.e. 2.0 times the points on 2 tiles. Probe 1607194
   (second stage, 2.0 times, --tiles 2, 750 iterations) against 1607166's seconds per iteration: if about half,
   run second stages with --tiles 2.
   RESULT (20:30 UTC): 0.36 against 0.58 s per iteration, same numbers -> second stages at 2.0 times the points
   run with `--tiles 2` (window 1 of the 2.0-times run: job 1607209 behind 1607166). OPEN: the second stage's line
   search takes about 4 losses per iteration (first stage 1.2) - half its time; look at the step scale.
85. (25 Dec, 15 UTC) GRADED (README "Second stage at twice the points, and width 80 to t = 4.25"; plots
   `plots/2026-12-25/loss_second_stage_points2x.png`, `loss_width80_to_t425.png`): second stage at 2.0 times the
   points (71000 per draw): best held 1.42e-10 / 2.34e-10 in windows 0 / 1 (first stage 5.74e-10 / 5.48e-10), the
   jumping checks gone but for one or two isolated spikes per window. Width 80 finished to t = 4.25: behind width
   60 to t = 1, level to 2.75, 1.3 - 3.2 times lower in the last six windows (one seed). IN FLIGHT on Clementina
   (TRIES 119): the second stage over the hub's WHOLE two-hole run, `ax2_T425_d16_P02_rmin015_width60_stage2_points2x`
   (jobs 1607582 + chained 1607583; 17 windows, 2.0 times the points, `--tiles 2`; about 1.5 h per window). The
   hub run's window files were copied to Clementina's runs folder for it. GRADE as windows arrive: best held per
   window against the hub run's (README table), then `--eval_geom` (horizons, Psi4) of the staged run against the
   first stage - fetch its window files to the mini for that. Watcher: scratch `watch_cx_runs.sh` (pid 35230).
   Hub single hole from the core-0.15 run: passed t = 11 (tau 7.56, inside the guard) and is in window 28 with the
   thinned table, 0.32 s per iteration, best held 7e-11 to 3e-10 per window; the template mass fell from 1.020
   (t = 6.75) to 0.979 (t = 11) - CHECK against the horizon mass when grading. Mendieta: nothing of ours queued;
   the two single-hole continuations (14 windows each) are still NOT graded. NOT DONE: a second stage over a
   single hole (--stage_base with --merge_from is untested); the second stage's line search (4 losses per
   iteration).
86. (25 Dec, 19 UTC) The user: "Produce plots for the longest runs. Finish 5. Look whether to send more jobs from the
   other clusters to Clementina if we gain time", then "The fits don't look right" and "Are we continuing runs
   which started with only 4000 iterations or they start with the 16000?" (answer: everything in flight descends
   from the core-0.15 two-hole run, 16000 iterations from t = 0; the two Mendieta single holes of 4000-iteration
   parents are graded and CLOSED - their horizons end above M_ADM). README "The four longest runs plotted ...".
   (a) Plots `plots/2026-12-25/single_hole_long_runs.png` (new `tools/plot_ax_single_hole.py`),
   `loss_single_hole_long_runs.png`, `psi4_single_hole_long_runs.png`. Core-0.15 single hole at t = 11.75: horizon
   mass 1.01948 steady to 1e-05 while the template mass wanders 1.020 -> 0.972 (mu is not a mass); the horizon
   leaves roundness again after t = 9 (+3.3e-03, rising; a mode fit predicts a maximum near t = 12.8 and round near
   17.7 - weak, CHECK with the new windows); Hawking mass at r = 20 falls 1.0205 -> 1.0161 (the far zone is the
   weak part). (b) Psi_4: the first oscillation after the collision is about twice as fast as the l = 2
   quasinormal mode (extremum to next extremum 4.4 - 5.2 against 8.58 at r = 3, 5); the old fits (two numbers on
   1.5 of time) meant nothing; `plot_ax_psi4.py --qnm` now needs half a period after the extremum. OPEN: burst and
   near field, or a wave that is too fast? Decided by r = 8 - 20 to t = 20. (c) THE SECOND STAGE'S OPTIMISER WAS
   BROKEN: after the first step the rescaled identity gets an update with the unrescaled step length, the inverse
   Hessian starts about 1e13 too large and SSBroyden cannot shrink it (accepted steps 1e-06 - 1e-05, 4 losses per
   iteration). Fix: `sing_ax.py --qn_first_alpha` (Crunch option `first_alpha`, off by default so that first
   stages stay as they were): on Clementina half the iterations to a given loss and 0.19 against 0.26 s per
   iteration; whether the END value is lower is being measured (TRIES 122 against 119). Rejected:
   `--qn_scale_down` (flat loss on the cluster). Debug: `SING_AX_TIMING=1` prints the accepted steps,
   `SING_AX_LS_SCAN=1,2,10` the loss along those steps' directions; mini reproduction scratch `ck/real_stage.sh`.
   The Stationary project's second stages use the same optimiser and the same zero last layer: they may have the
   same fault (NOT checked; another session's project). (d) `--stage_base` with `--merge_from` works, also from a
   two-hole run that is itself a second stage. (e) ON CLEMENTINA NOW (watcher scratch `watch_cx_runs.sh`): row 119
   (two-hole second stage without the fix, jobs 1607582 + 1607583), row 122 (the same with the fix, 1607767), row
   120 (the single hole's first stage from t = 11.75 to 20, 0.16 s per iteration against the hub's 0.28, job
   1607738; the hub copy runs on as the fallback), row 121 (second stage over the single hole t = 4 to 11 with the
   fix, 1607766; probe 1607747 ends by itself). NEXT: compare rows 122 and 119 window by window and cancel the
   loser; when the two-hole second stage has window 15, start the single hole's second stage from it
   (`--merge_from` that run); `--eval_geom` of the staged runs (Hawking mass at r = 12 - 20, Psi_4) against the
   first stage; grade the single hole's new windows (roundness prediction, Psi_4 at r = 8).
87. (26 Dec, 02 UTC) The user's rules of 26 Dec (README "Rules of 26 Dec ..."; both in the session memory):
   (a) ALL RUNS WITH 4000 ITERATIONS PER WINDOW ARE VOID - never continue, plot or cite them (rows 104, 105 and
   their two-hole parents); `sing_ax.py --iters` has no default any more. (b) ITERATIONS PER WINDOW = about where
   the held loss reaches its plateau, measured per kind of run (width 60): two holes first stage 14000, single
   hole first stage 10000, second stage over two holes 6000, second stage over the single hole none by 16000.
   `--iters_change` lets a resume take another `--iters` (recorded in settings.json). (c) Answers that need no
   running come first in a reply. (d) The second stage is to follow the collaborators' recipe documents in `docs/`
   (private: their content does not go into this repository) - its factor on the loss and its number of points.
   STATE: Clementina jobs 1608047 (single hole first stage to t = 28 at 10000 iterations: one period of Psi_4;
   about 25 h from 26 Dec 00:47 UTC), 1608048 (two-hole second stage with `--qn_first_alpha`, from window 5 at
   6000 iterations), 1607766 (single-hole second stage, window 5, 16000). STOPPED: the two-hole second stage
   without the fix (row 119). The hub's single hole stopped at window 32 (the mini restarted about 25 Dec 22 UTC:
   scratch, watchers and the hub keepalive were lost; watcher recreated: scratch `watch_cx_runs.sh`); the hub is
   idle. FOUND: the horizon's roundness peaked at 3.72e-03 at t = 12.85 as the l = 2 mode fit predicted (next:
   round again near t = 17.8); Psi_4 at r = 3 is not yet a clean mode (zero at t = 13.38, 5.4 after its
   extremum; the mode 4.29); the second stage's gain falls from window to window (4.3 -> 1.4) because each
   first-stage network was trained on the uncorrected previous window - training the two stages window by
   window is the open design question. Stationary: message left, that session added the optimiser fix itself.
   NEXT: evaluate the single hole as windows arrive (roundness at 17.8, Psi_4 at r = 5, 8 against the mode);
   decide on the second stage's scaling after the probe (local change, not committed); two stages per window.
   ADDED 26 Dec 01:30 UTC: (i) probe 1608108 (TRIES row 123): the recipe's scaling of the second stage gives the
   same loss as ours at iteration 2000 (2.41e-09 against 2.35e-09) - the code for it (`sing_ax.py --stage_rule`,
   `--stall`, the early test and the gain printout) is LOCAL AND UNCOMMITTED in the mini's working tree and as the
   untracked `sing_ax_stage_rule_local.py` on Clementina: a push was held back because it would publish rules of
   the private recipe; the user decides. (ii) The two-hole second stage (row 122) is WORSE than the first stage in
   window 5: best held 1.80e-09 at 6000 iterations against 1.50e-09 (it started at 3.66e-09); it runs on to
   window 16 (about 7 h), reported as doubtful. (iii) The single hole's second stage, window 5: 6.51e-11.
88. (26 Dec, 03 UTC) The user: "build the two stages per window with a wider correction and push the recipe as code".
   DONE: `sing_ax.py --two_stage` (README "Two stages in every window ..."): per window the first network, then a
   wider correction on twice the points with the recipe's scaling, early test with restarts, gain printed; the next
   window starts from the corrected end. The recipe's METHOD may be in the code and in the description of our runs
   (the drafts' text and results stay out). Probes (row 124): the widest correction that fits a Clementina tile is
   6 x 80. RUNNING / QUEUED on Clementina: 1608241 (single hole t = 4 - 11, two stages, row 125), 1608242 (two holes
   t = 0 - 4.25, two stages, row 126), 1608047 (single hole first stage alone to t = 28 at 10000 iterations, row
   120), 1607766 (old second stage over the finished single hole, row 121: stop it when row 125's first windows
   are better). STOPPED: row 122 (1608048). Watcher: scratch `watch_cx_runs.sh` (ntfy every 4 windows).
   NEXT: (a) first windows of rows 125, 126: memory (a FAILED file = out of memory: go to `--stage_hidden 72`),
   s per iteration of the second stage, the gain per window, the plateau of the second stage (then
   `--iters_change --stage_iters N`); (b) when row 126 has window 15, the single hole from ITS corrected end
   (`--merge_from` it), two stages; (c) row 120 as windows arrive: roundness back to zero near t = 17.8, Psi_4 at
   r = 5, 8 against the mode; (d) `--stall` is implemented but not used in these runs (fixed caps): it stopped the
   old single-hole second stage too early (offline check), try it once row 125 shows the new stage's shape.
   ADDED 26 Dec 03:40 UTC: the single hole's two-stage run was restarted as `..._two_stage_w60_corr80_stall` (job
   1608255: first stage `--iters 16000 --stall`; the fixed cap of 10000 cut the hand-off window's first stage
   while it was still falling; 1608241 cancelled). The 6 x 80 correction runs at 0.33 s per iteration, peak 29.6 GB.

89. (26 Dec, 14 UTC) First windows of the two-stage runs and the single hole to t = 20.75 (README "First windows of
   the two-stage runs ...", TRIES rows 125 - 127). (a) Single hole, two stages per window (1608255): gains 2.4,
   4.4, 6.6, 5.0, 2.3 - no longer falling; end result 2 times below the first stage alone, level with the older
   second stage (row 121), 2.1 h per window (will need one resubmission: `--resume` is in the sbatch). (b) Two
   holes, two stages per window (1608242): gains 3.2, 2.1, 1.9, 1.8, 1.6, no better than the first stage alone from
   window 2: the correction does not pay; left running (the user asked for it). (c) Either second stage moves the
   horizon mass by < 3e-06 and r Psi_4 by < 1 %, seam jumps not smaller. (d) Row 120 to t = 20.75: the horizon's
   C_polar / C_equator - 1 oscillates UNDAMPED (+3.72e-03 at 12.83, zero at 16.7, -3.58e-03 at 20.5; period 15.2,
   the mode 17.15 with damping) - the "ringing" of item 87 is withdrawn, it is an error of the solution; horizon
   mass falls 1.4e-04 from t = 9, three quarters of it at window seams (growing from t = 12, not the cap). Psi_4
   outside: peak +0.027 at r = 3, 5, 8, 12, then a damped oscillation, half period 8.8 - 9.3 (mode 8.58), ratio
   0.28 - 0.36 (mode 0.47). New tool `tools/plot_ax_window_best.py`. OPEN (the user): do the second stages go on?
   NEXT: row 120 to t = 28 (about 13 h): horizon's next zero near t = 24.3 if undamped, Psi_4 at r = 5, 8 over a
   full period; find why the horizon's deformation does not decay and why the seams lose horizon mass from t = 12
   (candidates not tested: the trained template mass, which swings 1.027 -> 0.962 -> 1.023 over t = 8 to 20.75;
   the table change at t = 11; the outer sphere sending part of the pulse back).
   ADDED 26 Dec 15 UTC: the user: "yes, continue with one stage only". ALL second-stage runs stopped (1608242,
   1608255, 1607766; rows 126, 125, 121; checkpoints kept). Only the run to t = 28 (1608047, row 120) is running;
   the watcher follows it alone. In `--two_stage` the next window does start from the corrected end (checked in the
   code, README item 7). 2D plots of the run to t = 20.75 in `plots/2026-12-26/` (README item 8): the radiation
   leaves as one outgoing band; the Hamiltonian constraint does not grow; a stationary ring in it at r = 6 (the
   end of the template table's dense part times mu / 0.5? not confirmed); the horizon's undamped l = 2 oscillation
   is in the Kretschmann scalar on the horizon too (+-4 %).
   ADDED 26 Dec 15:40 UTC: three one-stage test runs for the horizon's undamped oscillation, t = 4 to 11, 16000
   iterations per window, 35500 points (README item 10, TRIES rows 128 - 130): 1608692 (template mass fixed),
   1608693 (core and hand-off sphere 0.7), 1608694 (width 80). About 20 h. TO DO when they pass t = 9 to 11:
   fetch, `geom_stage.sh` (scratch; for mu_fixed without `--tpl_mu` in its flags, for core07 RMIN=0.7 and merge_rs
   0.7, for width80 `--hidden 80`), compare C_polar / C_equator - 1 and the l = 2 part of the Kretschmann scalar
   on the horizon with row 120's; loss plots (`plot_1d_loss.py`, `plot_ax_window_best.py`). The watcher follows
   the four runs.
   ADDED 26 Dec 16:45 UTC: row 120 at window 73 (t = 22.25): roundness minimum -3.58e-03 at t = 20.5, turning back
   (README item 9, update). Test runs after 2 h: template mass fixed 0.155 s per iteration (windows 0, 1: 6.06e-09,
   1.21e-09), core 0.7 0.174 (1.56e-09, 6.04e-10), width 80 0.36 (3.38e-09; 97 min per window: 28 windows will
   not fit in 48 h, it resumes on resubmission). Baseline's windows 0, 1: 3.49e-09, 8.18e-10.
   ADDED 26 Dec 19:30 UTC: (1) the user's remark that the first stretch is far from linear: README item 9,
   CORRECTION (the "it grew" argument withdrawn; the case for a wrong horizon oscillation rests on the extrema at
   12.83 and 20.5). (2) The user saw "bounces" in the speciality maps: maps over the whole region
   (`--geom_map_r 20 --geom_map_h 0.125`), the ingoing Psi_0 on the equator (`ray_psi0`,
   `tools/plot_ax_inout.py`): README item 11 - ingoing part 1.5 % of the wave, no band on an ingoing ray; the
   rings are that small part amplified by Psi_4 / Psi_2^2. Row 120 at window 78 (t = 23.5): C_polar / C_equator
   - 1 = -1.6e-03 and rising. Scratch: `fetch_eval_wide.sh`, `eval_inout.sh`.
   ADDED 26 Dec 21 UTC: (1) diameters' quotients (README item 13): proper radial lengths and coordinate diameters
   fall like the damped mode (0.43, 0.40) where the circumference ratio does not (0.96); order 1 for the common
   horizon before t = 4. (2) `--hard_win` built and checked (README item 14; the user asked for a long run with hard
   initial data in every window, following the recipes): row 131, probe 1609042 in `testing`, then the full job in
   the same folder `axm_from_d16c015_P02_t4_core05_hard_windows` (28 windows to t = 11 with the t8 table; beyond,
   the t24 table and a larger --N_window: the chain's padding changes, one compilation). TO DO: grade it against
   row 120 window by window (held loss, `plot_ax_window_best.py`, `plot_1d_loss.py`), then horizon and Psi_4
   (`geom_stage.sh` needs `EXTRA=--hard_win`? no: a window's file carries the mark, the chain is read from the
   folder; give the run's --N_window). The switch at t = 4 is still the hand-off term: making it hard needs the
   two-hole state's model in the rows as well (not built). (3) Row 120 died of a segmentation fault of the backend
   at 19:44 UTC in window 79; resubmitted, job 1609041. Clementina's code: f028b69.
   Probe passed; full hard-window job 1609059 since 20:36 UTC (about 22 h). Watcher restarted with it (pid 20035).
90. (27 Dec, 08:30 UTC; the user: "How are we doing?") README item 15, TRIES rows 120, 128 - 132.
   (1) Row 120 FINISHED to t = 28 (04:28 UTC): horizon's C_polar / C_equator - 1 crosses zero at 24.98 and is at
   +1.78e-03 and flattening at t = 28 (next maximum about +1.85e-03 near 28.5, outside the data); horizon mass
   still falling, 2/3 of it at the seams; Psi_4's third extremum over the second 0.36 - 0.49 (the mode 0.47); outer
   region gains mass after t = 22. EXTENDED to t = 32: job 1609594 (`--iters 10000 --N_window 112 --tfinal 32.0`,
   t24 table; 16 windows at 28 min). TO DO when done: `geom_any.sh` (scratch) with
   TPL=reference_1d/sing_bl_m0.5_dense_r3_t24_dt006.npz, redraw `single_hole_to_t28.png`-type plots, the third
   extremum's value and time into README item 15 (a).
   (2) Row 131 (hard windows) at window 15 of 27; ends about 17:30 UTC. Graded on 14 windows: horizon and Psi_4 as
   the soft baseline, no seam jumps; held loss 2 to 6 times higher from t = 5.5; outer region worse (Hawking mass
   at r = 20, Hamiltonian residual, north / south); the trained template mass runs away (1.34 at t = 7.75). TO DO
   at t = 11: evaluate again, compare C_polar / C_equator - 1 at t = 9 to 11 with the baseline (zero at 9.01,
   +1.32e-03 at 10, +2.6e-03 at 11); then decide with the user whether to continue it past t = 12 (t24 table,
   `--N_window` larger: one compilation), where the soft run's seams start to cost horizon mass.
   (3) Row 132 NEW: hard windows with the template mass fixed, probe 1609593 in `testing` passed (0.16 s per
   iteration, 7.6e-05 at iteration 1000), full job 1609601 in the same folder since 08:42 UTC (about 21 h, ends
   about 06 UTC on 28 Dec); to be graded against row 128. Watcher restarted with it in its list. It separates the two candidate causes of row 131's
   worse outer region (the drifting template mass, or the frozen sum itself).
   (4) Rows 128 - 130 (soft test runs) at t = 10.25, 8.75, 7: none changes the horizon's curve so far; the trained
   template mass is not what makes the slow oscillation (row 128 = baseline to 1 % at t = 10.25). They end at
   t = 11: mass fixed about 10:30 UTC, core 0.7 about 15 UTC; width 80 needs a resubmission after its 48 h.
   Scratch: `geom_any.sh`, `eval_27a.sh`, `eval_27b.sh`, `cmp27.py`, `cmp27b.py`, `long27.py`, `hardtest3.sh`.
91. (27 Dec, 16:45 UTC; the user: "can you update?") README item 16, TRIES rows 120, 128 - 132.
   (1) Row 120 FINISHED to t = 32: the horizon's third extremum +1.828e-03 at t = 28.67 (0.51 of the one before in
   8.17; the mode 0.47 in 8.58): the second swing is damped as the mode, the first was not. Horizon mass still
   falls slowly, now hardly at the seams; outer region still gains mass. Psi_4: damping as the mode, half-period
   10 % long at r = 3, 5 and 10 % short at r = 12, 16. Nothing queued after it.
   (2) Rows 128 (template mass fixed) and 129 (core 0.7) FINISHED at t = 11: the baseline's horizon curve within
   1 %. Row 130 (width 80) at t = 8.5, same curve, not better; reaches t = 11 about 05 UTC on 28 Dec (inside its
   48 h); TO DO then: evaluate (`HID=80`), add its end values to README item 16 (b).
   (3) Row 131 (hard windows, mass trained) breaks down near t = 10.5 (held loss a hundred times the training
   loss, template mass 2.3); it ends at t = 11 about 18 UTC. NOT continued. TO DO: final evaluation at t = 11
   (`geom_any.sh axm_from_d16c015_P02_t4_core05_hard_windows 4 geom`), last numbers into README item 16 (c).
   (4) Row 132 (hard windows, mass fixed) at t = 7 of 11 (about 03 UTC on 28 Dec): the outer region is lost as in
   row 131, so the loss comes with the hard windows; cause seen: a one-signed Hamiltonian residual in r = 12 to 20
   growing with time, 3 to 4 times faster than in the soft runs (they have it too). TO DO at t = 11: evaluate
   (`TPLMU=none`), grade against row 128; ASK THE USER whether to continue it past t = 11 (the only open reason:
   whether the horizon mass stays constant without seams in t > 12; needs the t24 table from t = 11.9 on - one
   seam with a template jump - and a larger `--N_window`; continuing checked on the mini).
   (5) OPEN, not started: why the hard sum grows the outer residual faster; a test of a stronger outer weight on
   the constraint rows (`--con_q`) in a soft run; a hard switch at t = 4.
92. (27 Dec, 18:20 UTC; the user: losses plateauing? + "start a soft-80 with double the number of points, with the
   extra points uniformly distributed") README item 17, TRIES rows 133, 134.
   (1) `tools/plot_ax_window_curves.py` (loss inside each window): all windows near their plateau (a tenth lower in
   the last quarter), hard as soft - EXCEPT the first hard window, cut off while falling steeply, 5 to 9 times
   above the later plateau. Row 134 tests it (first hard window 48000 iterations; jobs 1610188 -> 1610189 chained
   afterok). TO DO: when window 1 ends (about 20:10 UTC) read its best held loss and where it flattens; grade the
   run against row 132 as its windows come (`TPLMU=none bash geom_any.sh ..._first48000 4 geom`).
   (2) Row 133: width 80 + `--n_uniform 35500` (new option, 71000 points per draw), jobs 1610210 -> 1610211
   (afterany). 2.3 h per window. The probe left three rows of window 0 in history.csv before the full job
   started window 0 again: check for doubled rows before plotting. TO DO: grade against row 130 as windows
   come (`HID=80 bash geom_any.sh ..._width80_uniform35500 4 geom`): outer Hawking mass and Hamiltonian first.
   (3) Watcher list extended with both runs.
93. (27 Dec, 19:30 UTC) README item 18. THE USER: row 133 (35500 extra points) is not what they meant - they meant
   twice the OPEN (uniform-in-volume) part, i.e. `--n_uniform 5000`, 40500 points per draw; and "Next time ask for
   clarifications instead of jumping to make runs" (memory `ask-before-ambiguous-runs`). ASKED, WAITING: (1) stop
   row 133 (jobs 1610210, 1610211) and start row 130 + `--n_uniform 5000`? (2) end the windows by a plateau rule
   (first windows especially)? Do not start or stop runs until answered. Row 131 FINISHED at t = 11 (17:52 UTC):
   final evaluation still to do. New tool `tools/plot_ax_held_vs_train.py`: the hard run's jumps are the held
   loss leaving a smooth training loss from t = 9 on, a narrow feature on the axis at r = 5.5 to 6.5; the soft
   runs have held-loss noise in windows 12, 19, 24, 27 (same held points in all runs), end-slice part, not
   located: TO DO the residual point by point at the held points of window 19.
94. (27 Dec, 20:00 UTC) README item 19. `tools/plot_ax_points.py` (the point distribution): coarsest cover at
   r = 6 to 12 and almost no points near the axis (cos theta uniform; 1.1 points per draw in the tube rho < 0.3 at
   5 < |z| < 7); points uniform in the volume go to the outer edge. ASKED, WAITING (start / stop nothing before):
   (1) which extra points: proposal 5000 uniform in r > 4 and in the angle (would be a new option), or the
   user's 5000 uniform in the volume (`--n_uniform 5000`), and whether row 133 (71000) is stopped;
   (2) the bound 3e-10 on a window's final held loss: rule = `--iters` as the least, on until the bound or a cap
   (which cap?); (3) whether the held set should also get more points / the same new distribution.
   Row 134's first hard window: 3.4e-10 at iteration 32000 (1.69e-09 at 16000).
95. (27 Dec, 21:00 UTC) README item 20. THE USER DECIDED: (A) both kinds of extra points (5000 uniform in the
   volume + 5000 uniform in r > 4 and in the angle: `--n_uniform 5000 --n_plane 5000`, new option `--n_plane`,
   mini-checked); (B) row 133 (71000 points) keeps running; (C) the first window 32000 iterations, every later
   window ends when its held loss reaches the first window's final one. `tools/plot_ax_energy.py`: horizon mass +
   radiated energy = M_ADM to 2e-05 (sphere r = 12); the far zone's Hawking mass is off by 4 to 9 times the
   radiated energy. NOT BUILT: the window rule (C). ASKED, WAITING before any run: the run to start (my proposal:
   hard windows, template mass fixed, width 60, the new points, held set of the training size and distribution,
   first hard window 32000, later windows end at its loss with a cap of 32000), and the same for a soft run -
   which window is the first there. Do not start runs before the answer.
96. (27 Dec, 22:30 UTC) README item 21. BUILT and mini-checked in `sing_ax.py`: `--stop_at_window K` /
   `--stop_held X` (the window rule: later windows end at the first check with the held loss at or below window
   K's final one, cap `--iters`), `--held_full` (held set = a training draw's size and distribution),
   `--th_uniform_frac f` (share of all points with theta uniform: more points near the axis at every radius;
   proposed, the user has not decided). Clementina's copy of the code is at d657fe4: `git pull` there before any
   of `--n_plane`, `--th_uniform_frac`, `--held_full`, `--stop_*`. The user's answers: held loss as the stopping
   measure with a held set of the training size; cap 32000; the template mass should NOT be fixed (asks whether
   we do it right - README 21 (e): trained it is undetermined and ran away in hard windows; wait for row 132 past
   t = 10). The worst windows of the chain are the two-hole stage and the switch (1e-09 to 4e-09). ASKED, WAITING
   before any run: (1) a full run from t = 0 with the rule and the new points, or only the single-hole stage;
   (2) `--th_uniform_frac 0.5` yes or no; (3) how the template mass is to be handled. Do not start runs before
   the answer.
97. (27 Dec, 20:40 UTC) README item 22. THE USER DECIDED: full run from t = 0; `--th_uniform_frac 0.5` yes; wait
   on the template mass; and the long soft run goes on past t = 32. STARTED on Clementina: (a) row 120 continued
   to t = 43 (job 1610248; the template table ends at template time 24 = t 43.8 for this run); when it ends:
   `--eval_geom` of the new windows, then `plot_ax_energy.py` (horizon mass + radiated energy against M_ADM at
   r = 12, 16, 20). (b) row 135, the two-hole stage of the full run with the new points and the rule (job
   1610253, then 1610254, 1610255 chained with afterany; first compile about 25 min; watch the first rows: speed,
   memory). STILL OPEN for the single-hole stage that follows it (not before t = 4.25 is reached, days): the
   template mass (fixed / trained / tied to the horizon; look at row 132 past t = 10 first) and hard or soft
   windows; its rule value is row 135's first-window loss (`--stop_held`).
98. (27 Dec, 20:50 UTC) README item 23. `plot_ax_energy.py --relative` (energies in units of the radiated energy
   6.65e-04 and as fractions of M_ADM): the balance with the horizon's largest mass closes to +2.4 % of the
   radiated energy at r = 12; the horizon-mass drift is 53 % of it; the far-zone Hawking mass is off by 4 to 9
   times it. Row 136 submitted: the full run from t = 0 with width 80 (job 1610263 + 2 chained), the twin of
   row 135. Watch both runs' first rows (compile about 25 min; speed, memory: width 80 took 29 GB with 35500
   points).
99. (27 Dec, 21:40 UTC) README item 24. Row 137 submitted: the run from t = 0 with 8 layers of width 60 (job
   1610279 + 2 chained), "just to try" (the user). Three twins from t = 0 now: 6 x 60 (row 135, 0.46 s per
   iteration, 21 GB), 6 x 80 (row 136, 0.71 s, 38.7 GB), 8 x 60 (row 137). To grade when their first windows
   end (window 0 = 32000 iterations: about 4 h, 6.3 h): best held of window 0 against each other and against
   the old points' 6.0e-10; always with the loss plot.
100. (28 Dec, 03:40 UTC) README item 25, TRIES row 138. Runs from t = 0, window 0: 6 x 60 2.82e-10 (done, window 1
   running under the rule), 8 x 60 2.1e-10 at 29500, 6 x 80 out of memory at 21000 (matrix reset) and restarted
   with `--tiles 2` (job 1610646 + 2 chained; check its first rows: speed, memory, same held loss 4.3e-10 at the
   resume). `tools/plot_ax_one_window.py`. Hard windows with the mass fixed: done to t = 11, no break (the
   trained mass was the cause), loss rising 1.9e-10 -> 1.3e-09; TO DO: its `--eval_geom` at t = 11 (Hawking
   mass outside, horizon) against the soft mass-fixed run. Long soft run at t = 36 of 43.
101. (28 Dec, 04:30 UTC) README item 25 (c, f). Hard windows with the mass fixed, evaluated to t = 11: horizon mass
   constant to 1e-06 and the shape as the soft run, but the Hawking mass outside falls steadily (r = 20: 1.0066
   at t = 11, soft 1.0162; M_ADM 1.0201) in every hard run. Width 80 from t = 0 resumed on two tiles (0.46 s
   per iteration, 29.4 GB). ASKED, WAITING (build and start nothing before): the mass rule - three short runs
   from the hard trained-mass run at t = 6 (grow-only / penalty towards the horizon mass / frozen), or another
   set; the user had said: mass from the horizon at each window's start, or only allow it to grow, short runs
   from an intermediate time where the problems show.
102. (28 Dec, 13:40 UTC) README item 26. Runs from t = 0: 6 x 60 hit the cap in window 1 (6.0e-10, target
   2.82e-10); 6 x 80 ended window 1 by the rule at 23000 (3.17e-10); 8 x 60 at 2.8e-10 in window 1. Chains now:
   6 x 60 job 1610253 then 1611094 - 1611096 (`--tiles 2`); 8 x 60 job 1610279 then 1611097 - 1611099
   (`--tiles 2`); 6 x 80 job 1610646 then 1610647, 1610648. Long soft run ends about 17:30 UTC: then
   `geom_any.sh` with TPL=..._t24_dt006 and `plot_ax_energy.py --relative`. Row 130 (width 80 single hole)
   finished: evaluate and grade against row 120 with the loss plot. STILL WAITING for the user's choice on the
   mass short runs (item 25 f).
103. (28 Dec, 14:00 UTC) README item 27. On Clementina two tiles + a matrix kept from a checkpoint = segmentation
   fault (2 of 2): start `--tiles 2` only at a window boundary. The two width-60 runs from t = 0 run on one tile
   again (jobs 1611123 = 6 x 60, 1611127 = 8 x 60) to the end of their window; held two-tile jobs 1611124
   (+1611125, 1611126) and 1611128 (+1611129, 1611130); the mini's watchers `switch_tiles.sh` do the switch
   (they die with a reboot of the mini: then cancel the one-tile job by hand just after a window file appears,
   set aside any ckpt.pkl of the new window, `scontrol release` the held job).
104. (28 Dec, 17:30 UTC) README item 28. ITEM 103's RULE WAS WRONG: the 8 x 60 run, switched to two tiles at a
   window boundary, also died with a segmentation fault (job 1611128) - width 60 with the cluster point counts
   cannot use two tiles at all (likely the 1250 rows per tile of the outer sphere; not tested), width 80 can.
   Chains now, ALL ONE TILE for width 60: 6 x 60 job 1611123 (window 3) then 1611246, 1611247; 8 x 60 job 1611248
   (window 2) then 1611249, 1611250; 6 x 80 two tiles 1610646 (window 2) then 1610647, 1610648. No watcher
   `switch_tiles.sh` is running any more. Long soft run done to t = 43 and evaluated: E_rad through r = 12 / 16 /
   20 = 1.10 / 1.08 / 1.00 (rising) of M_ADM - largest horizon mass; the horizon mass drifts by half of it, the
   outer Hawking mass by several times it. Row 134 finished (no gain). TO DO: evaluate and grade row 130 (width
   80 single hole) against row 120; row 133 as it advances; the runs from t = 0 window by window (add chained
   jobs when a chain runs short). STILL WAITING for the user's choice on the mass short runs (item 25 f).
105. (28 Dec, 17:45 UTC) README item 29: all geometric plots of the long soft run to t = 43 remade
   (`plots/2026-12-28/*_to_t43.png`; evaluation files `geom.npz`, `geom_whole.npz` in its eval_data folder).
   The horizon rings with the mode's period and nearly its decay over four half periods; growing with time:
   north / south asymmetry (2.5 % in proper length at t = 43), horizon-mass drift, outer Hawking mass, an
   ingoing signal of 2.3 % from the outer sphere. Plot tools wrap the run's name; labels without "=".
106. (28 Dec, 18:00 UTC) README item 30: `tools/plot_ax_roundness_qnm.py` - the horizon's roundness fitted with
   the l = 2 mode (long soft run, from t = 16: frequency within 2 % of the mode, decay 9 to 14 % slower, misfit
   2 to 4 % of the amplitude).
107. (28 Dec, 18:20 UTC) README item 31: the mode fits use the network's coordinate time against the mode's
   Killing-time frequency, no conversion; the gauge is stationary only to about 1 % after t = 20, and horizon
   and Psi_4 ring at different complex frequencies in the same t (0.376 - 0.081 i against 0.36 - 0.095 i). OPEN,
   offered to the user: a gauge-independent clock (horizon surface gravity; lapse on the Psi_4 spheres).
108. (29 Dec, 13:30 UTC) README item 32. THE MINI REBOOTED in the night of 28 to 29 Dec: the scratch folder was
   emptied and the watcher died. Helpers rebuilt in `~/.local/share/sbh_helpers/` (`cx.sh`, `geom_any.sh` with
   NOFETCH=1 for runs already fetched, `watch_cx_runs.sh` running again, log beside it). The 6 x 80 run from
   t = 0 had been killed for HOST memory (66.7 GB > 64 GB after 19 h, 28 Dec 22:31 UTC); resumed with
   `sbatch --mem=160G` (1611854, then 1611855, 1611856); queued continuations of the others raised to 120 GB.
   Host memory grows with the hours in every run (cause not found): look at `sstat -j JOB.batch
   --format=MaxRSS` when a job nears 48 h. Best held, windows 0 to 5: 6 x 60: 2.8e-10, 6.0e-10, 5.2e-10,
   5.3e-10, 1.08e-09, 1.5e-09 (training); 8 x 60: 2.05e-10, 2.64e-10, 2.31e-10, 2.73e-10; 6 x 80: 3.21e-10,
   3.17e-10, 3.27e-10, fourth in training. STILL WAITING for the user's choice on the mass short runs.
109. (29 Dec, 13:40 UTC) README item 33: the clocks. `sing_ax.py --eval_geom ... --clock_only` (15 s for the
   long run) writes the horizon generator's surface gravity and -g_tt and the area on the Psi_4 spheres;
   `tools/plot_ax_qnm_clock.py` turns them into d(Killing time)/dt and fits horizon roundness and r Psi_4 in
   that time. RESULT: behind the gauge wave that leaves the hole after the merger (t = 24 to 40) the Killing
   clocks agree with the coordinate time to 0.5 % (1.5 % over the fitted times), and the fitted M omega moves by
   0.5 % / 1 % at most: the horizon's slower decay (10 %) and the wave's faster decay and lower frequency
   (growing with the radius) are NOT a gauge effect. Before t = 20 the coordinate clock at the horizon runs 7 to
   20 % slow.
110. (29 Dec, 17:00 UTC) README item 34: runs from t = 0, windows 0 to 5: 6 x 60 2.8e-10, 6.0e-10, 5.2e-10,
   5.3e-10, 1.08e-09, 1.43e-09 = THE OLD BASELINE (row 112) from the second window on, to 5 %; 8 x 60 2.05e-10,
   2.64e-10, 2.31e-10, 2.73e-10, fifth window 7.1e-10 at 14250 (flattening: the window t = 1 to 1.25 is harder
   for every network, end-slice term); 6 x 80 3.2e-10, 3.2e-10, 3.3e-10, 3.4e-10 at 30000. Geometry of the
   finished windows agrees between all runs to 1e-05 (hole masses) and 1.5e-04 (proper distance). Helper
   `~/.local/share/sbh_helpers/geom_two.sh RUN` (env HID, LAYERS) evaluates a two-hole run from t = 0. TO DO: one
   more chained job for 8 x 60 (after 1611250).
111. (29 Dec, 17:10 UTC) README item 35, THE MASS: the soft run with the mass trained and the one with the mass
   fixed are the same solution in the same gauge (horizon mass to 1e-05, surface gravity, clocks, horizon
   radius to 1e-04 to 7e-04) although their template masses differ by up to 4 %: the template mass is a redundant
   parameter. Trained it lowers the soft loss 1.3 to 1.9 times but nothing holds it and its rate is handed from
   window to window: runaway in hard windows (2.6, breaks) and width 80 (1.33, 1.10 so far). Item 31's "the mass
   moves the gauge" was wrong. `tools/plot_ax_template_mass.py`. WAITING for the user: fixed mass for the
   single-hole stage, or trained without the handed-over rate and with a bound (short tests).
112. (29 Dec, 17:30 UTC) README item 36: `plot_ax_qnm_clock.py --waves` (all six spheres, fits from the trough
   after the main pulse, residual panels, one-sigma errors). Fixed mode: 3 to 6 % misfit, systematic; free fit
   4 to 9 % low in frequency, up to 25 % fast in decay, growing outward (r = 16, 20 too short). TRIAL: the
   fundamental + first overtone with fixed frequencies fits every sphere to 1 to 3 % even from the main pulse:
   the deviation is the overtone. To do if the user wants it: the two-mode fit in the tool, in Killing time,
   also for the horizon's roundness.
113. (29 Dec, 17:45 UTC) README item 37. DECIDED BY THE USER: the single-hole stage has the template mass FIXED at
   1.02 (no `--tpl_mu`). No mass short runs. The two-hole stage keeps its trained mass (not covered by the
   decision; it drifts 8 % down by t = 4 in the old baseline - a question for later); row 133 (trained) goes on.
114. (29 Dec, 17:50 UTC) The user: "continue them" - all runs go on as they are (row 133 with its trained mass; the
   two-hole runs from t = 0 with theirs). Added the missing chained job for 8 x 60: 1612276 after 1611250 (120 GB).
   Row 133: job 1610210 reaches its 48 h at about 18:00 UTC, 1610211 (120 GB) takes over; 19 windows done.
115. (29 Dec, 18:10 UTC) README item 38: `plot_ax_qnm_clock.py --two_modes` (fundamental + first overtone fixed,
   in Killing time; fundamental refitted beside the overtone with errors). HORIZON: two modes to 1.3 % from its
   first extremum, refitted fundamental = Schwarzschild's to 1 % / 3 %, overtone share decays as predicted - the
   slower decay of items 30 - 33 was the overtone. WAVE: the same at r = 3, 5 away from the main pulse (frequency
   to 2 %); r = 8, 12 stay 4 to 7 % low; from the main pulse two modes are not enough; r = 16, 20 too short.
116. (29 Dec, 18:40 UTC) README item 39: `--overtones 2`. With the second overtone the wave is fitted FROM THE MAIN
   PULSE to 0.3 - 0.4 % (r = 3, 5) and 0.4 - 1.0 % (r = 8 - 20) with all three frequencies fixed; refitted
   fundamental at r = 3, 5 = the mode (+0.2 +- 1.0 %, -1.1 +- 0.7 %); overtone / fundamental 2.1 - 2.4 and 1.5 - 2.3
   on every sphere at the pulse; the first overtone's share decays as predicted at r = 3. r = 8, 12: fundamental
   4 - 5 % low; r = 16, 20 not constrained. Horizon: third mode adds little.
117. (30 Dec, 14:00 UTC) README item 40. Runs from t = 0: 6 x 60 at window 9 (t = 2.5; common horizon found, same
   as the old baseline's), 8 x 60 and 6 x 80 in window 7 (t = 2); loss rises from t = 1 in all, larger networks
   1.4 - 1.5 times lower at t = 1.75. Chains: 6 x 60 on 1611246 (then 1611247); 8 x 60 on 1611248 until about
   17 UTC, then 1611249, 1611250, 1612276; 6 x 80 on 1611854 (160 GB), then 1611855, 1611856. Row 133 (single
   hole 6 x 80, 71000 points) FINISHED t = 11 and graded: outer mass deficit a third smaller, nothing else
   changes. REPORT UPDATED on the user's request: `docs/head_on_report_2026-12-30.pdf` (tex + figs beside it; the
   18 Dec report is kept) with the ring-down fits. The mini rebooted again in the night; watcher restarted
   (`~/.local/share/sbh_helpers/watch_cx_runs.sh`, appends to its log) - CHECK IT IS ALIVE at the start of a
   session. OPEN, the user's to decide when a two-hole run reaches t = 4: which run feeds the single-hole stage
   (mass fixed 1.02), soft windows, the stopping loss.
118. (1 Jan 2027, 15:00 UTC) README item 41. THE 8 LAYERS x 60 RUN FROM t = 0 IS FINISHED (17 windows, t = 4.25,
   job 1611249, 08:53 UTC): after the merger its windows come down to 3.5e-10 - 8.6e-10, 1.5 to 8 times below 6 x 60,
   6 x 80 and the old baseline; horizons equal to the old baseline's (common horizon 1.016782 at t = 4); its outer
   Hawking mass is 2e-04 lower than the others'; template mass 0.62 (others 0.46 - 0.47), horizons unaffected.
   6 x 60 in its sixteenth window on job 1611247 (the last of its chain: if it is still training at 48 h, on
   3 Jan 14 UTC, add a job); 6 x 80 in its fifteenth on 1611855, then 1611856. Evaluated data of all three in
   `eval_data/`, plots in `plots/2027-01-01/`. OPEN, ASKED TO THE USER, nothing submitted: the single-hole stage
   from the 8 x 60 run (`--merge_from` it, `--merge_window 15`, mass fixed 1.02): parent, network, points per
   draw, iteration cap, final time.
119. (1 Jan 2027, 15:25 UTC) README item 42. On the user's word two single-hole runs from the 8 x 60 two-hole run
   (window 15, t = 4) to t = 11, mass fixed 1.02, 35500 points per draw, 16000 iterations per window: 8 x 60
   (`axm_from_t0_layers8_P02_t4_core05_layers8_width60_mu_fixed`, job 1615444) and 6 x 60
   (`..._layers6_width60_mu_fixed`, job 1615445), both running on cn057, about a day. To grade when done: loss
   per window (with the loss plots) against `axm_from_d16c015_P02_t4_core05_mu_fixed` and each other, horizon
   mass and shape, Psi_4, outer Hawking mass; evaluation with `geom_any.sh` needs the new parent (the helper has
   the old baseline hard-wired in `--merge_from`: give the parent and `--layers 8` through a copy or a new env
   variable). Watcher pid 16050, follows the two.
120. (1 Jan 2027, 15:50 UTC) README item 43. The head-on report is ONE document, updated in place and renamed with
   the date of its state: `docs/head_on_report_2027-01-01.pdf` (source `docs/head_on_report_2027-01-01/`; the
   30 Dec name is gone). The user wants it updated, not reissued: next time edit this one and `git mv` it to the
   new date. Now holds the finished 8 x 60 two-hole run and the two single-hole runs started from it.

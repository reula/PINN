# Paper draft: sources, open items and conflicts

`paper.tex` (REVTeX 4.2, PRD), `refs.bib`, `figs/`. Build: `latexmk -pdf paper.tex`. For Overleaf,
upload `paper.tex`, `refs.bib` and `figs/`. For CQG, switch to the `iopart` class.

The draft follows the outline in `prompts.md`. Every number in it comes from the project notes;
nothing was recomputed for the paper.

## Where each section's numbers come from

| section | sources |
|---|---|
| II equations, gauge, BCs, COM flux | README.md 1-4, 8.4-8.8; COM_GAUGE.md 4b; PERTURBATION.md; stationary/losses.py, geometry.py, problem.py |
| III networks, loss, optimisers, specref | README.md 6.1, 8.6; REPORT_OPTIMISERS.md; DSGNAR.md 1-9; HUB.md (timings); stationary/specref.py |
| IV tests | README.md 8.1-8.12 (m2R3_symhybrid, m2R4_realrobin, weyl_prod, weyl_unequal, weyl_close4/35, weyl_rot45*) |
| V quadrupole | REPORT_PIN_COM.md; PERTURBATION.md; COM_GAUGE.md; DSGNAR.md rounds 3-27; MULTIPOLES_GH_THORNE.md |
| figures | figs/optimisers.png = plots/report_optimisers.png; figs/com_steps.png = plots/report_pin_com.png; figs/weyl_surface.png = runs/wr_prod_w2/plane/plane_surface.png (`python -m stationary.plane runs/wr_prod_w2 --no-title --n-rho 100 --n-z 151 --surface`; surfaces to rho = 30, replaced weyl_plane.png on 2026-11-10 at the author's request); figs/training_*.png, surface_L.png = Paper/fig_training.py |

## Open items (marked TODO in the text)

1. **Authors, affiliations, funding.**
2. **Citations to choose:**
   - earlier numerical work on the stationary exterior problem;
   - minimal-energy data sets;
   - higher-order Newtonian-limit expansions;
   - the Crunch implementation (Palma group: names, and how they want to be cited).
3. **References to verify.** Every `refs.bib` entry marked VERIFY was written from memory or from
   the project notes and must be checked:
   - Reula 1989;
   - Gürsel 1983;
   - FHP 1989;
   - Cederbaum–Sakovich;
   - Urbán–Stefanou–Pons (SSBroyden);
   - DSGNAR. Its authors and title are as given in DSGNAR.md (Webb, Jerad and Cartis, arXiv:2607.02194).
4. **COM attribution (done 2026-10-23).** The flux is Cederbaum's pseudo-Newtonian centre of mass
   (thesis arXiv:1201.5433, §4.3: 4πG m z^k = ∮(∂U/∂ν x^k − U ∂x^k/∂ν) dσ in γ-harmonic coordinates,
   by Green's formula; quasi-local; with an addition theorem; equal to the ADM/CMC centres; with a
   Newtonian limit). The paper cites the thesis and Cederbaum–Nerz 2015 (Ann. Henri Poincaré 16,
   1609). It also cites the earlier works they build on, taken from their bibliographies:
   - centre-of-mass definitions: Regge–Teitelboim, Beig–Ó Murchadha, Huisken–Yau, Metzger, Huang
     (2009, 2010), Corvino–Wu, Eichmair–Metzger, and the Corvino–Pollack review;
   - static asymptotics: Beig 1980, Beig–Simon 1980, Kennefick–Ó Murchadha 1995;
   - multipoles: Beig 2000.

   Entries still marked VERIFY: Huang's years (the two bibliographies disagree), the Corvino–Wu
   article number, and the Eichmair–Metzger volume.
5. **Multipole moments (done 2026-10-23).** Section V.D now has Geroch–Hansen moments extracted
   from the axis (stationary/gh_moments.py, scripts/gh_moments_runs.py, tests/test_gh_moments.py)
   and the tail-decay checks (scripts/tail_decay.py). See MULTIPOLES_GH_THORNE.md §6.2b. Still
   open: the window spread of M4 (7e-4) is the limiting error bar, and the FHPS route through U
   differs from the Ernst route by 1.7% in M2 for the quadrupolar solution (truncation of the ln
   series, as on exact Schwarzschild). The paper quotes the Ernst route.
6. **The 0.062 ratio.** It is measured (Table IV) but not derived. A short linearised calculation
   of the translation mode's effect on λ near the inner sphere would explain it.
7. **The weakly constrained mode of the 3-D ansatz** is not identified (end of V.E). An angular
   decomposition of network − reference would settle it.
8. **Figures.** All three carry internal titles and run names. Regenerate them for the paper, in
   journal style and without titles. In the optimisers figure, the third panel's "SSBroyden stalls"
   refers to the legacy line search; the caption says so.
9. **Rotated Weyl with the metric-only 3-D network.** The rotated Weyl runs used the first-order
   network. For consistency with the paper's recommendation, a run with `--arch hybrid` would be
   worth adding.
10. **Round 28** (merged-Crunch Wolfe on the rotated quadrupole) is still running and not in the draft.
11. **The hard-end numbers at S2 = -1/6 are the l <= 10 spectral reference's errors** (2026-12-11,
   second-stage section item 14e): the paper's "2.5e-10, 2.2e-7 and 1.9e-6 at -1/6" should read
   3.9e-8 in lambda and 7.8e-7 in h against the l <= 14 reference (and the mass agreement at -1/6
   re-read against it); the -1/4 and -0.30 distances (7.0e-6, and the next paragraph) are bounds
   set by the references, not network errors, until the l <= 20 reference at -1/4 is graded.

## Conflicts between sources, and the choice made

- **`weyl_prod` max |δh|.** report.txt gives 4.83e-7 and report_eval.json gives 6.70e-7. The paper
  uses 6.7e-7, from report_eval.json, as the README's ratio table does. Wall time: the README says
  7424 s, report.txt says 124.4 min. The paper quotes no wall time for it.
- **Rotated Weyl errors.** The paper uses the README table (report_eval.json). report.txt's
  "over the shell" lines differ: 5.6e-2, 2.3e-1 and 7.9e-4.
- **Closer Weyl shells, max |δh|.** The README gives 1.57e-5 and 7.72e-5; report_eval.json gives
  1.540e-5 and 7.295e-5. The paper rounds to the README's 1.6e-5 and 7.7e-5. Check which
  evaluation grid is meant.
- **4-d line element.** ROTATING_PLAN.md writes -λ² dt² + h. The code and README use
  g = -λ dt² + λ⁻¹ h, and the paper follows the code.
- **F₂ in exact.py.** The docstring disagrees with the code. The paper uses the code's (and the
  README's) F₂ = 2R₀ + ρ ln((ρ−R₀)/(ρ+R₀)).
- **Axisymmetric ansatz.** The model.py docstring omits the ½ on the c term. The paper uses the
  code's ½.
- **Parameter counts.** 2265 (Weyl runs, no decay feature) against 2285 (quadrupole runs, with
  decay feature). Both are stated.
- **Regression-fit file.** `runs/rot_ssbm3/fit_reference.json` on disk may still hold the 512-point
  smoke fit. The paper quotes the full fit from the job logs (rms δh 7.5e-6, PINN loss 3.4e-2).

## Add in Conclusions: 
Other boundary conditions, like Barnik's proposal would be investigated in the future. 

## Bib:

Quote other people working on the topic, check who quotes my 1988 paper. In particular Michel Andersson did also some work without citing my paper. There is in arxiv a recent paper on this, I am one of the authors which have citations on other papers, notably on the use of the SSBroyden crunch. 

## Are the Robin ladder and the averaged pins still needed? (2026-10-27)

All three were introduced while the inner boundary still imposed h_rA = 0 (removed in 0773b6a,
10-15), when no decaying solution existed: pin_lam_robin 09-29, pin_h_robin 09-30, and
outer_shell_fracs (the ladder) 10-14.  Their motivating symptoms fit that over-determination.
The ladder was added against a constant l = 2 metric part of ~6% in the bulk, the same
non-decaying l = 2 mode the spectral solver stalled on under h_rA = 0.  The metric pins were added
against h drifting to a multiple of the identity.  The P pin (10-17) and the centre-of-mass
condition (10-18) came after the fix.  The ablations at the end of Paper/hub_qp.sh (ab_noladder,
ab_nopins, ab_none: qp_com from scratch without the ladder, without the pins, without both) test
whether the method can drop them.


## The author's \claude{} notes of 2026-10-29, and what was done

- Weyl two-rod subsubsection: moved from II.C to the tests section (V.C, label sec:weylsol kept);
  its rotation paragraph merged into "A rotated Weyl configuration". II.C is now "The spherical
  solutions" (sec:spherical).
- "spectral solution" in II.D: now "a spectral approximation" with a forward reference; the
  spectral method is introduced in III ("Spectral approximations", eq:spectral: the basis of
  stationary/specref.py, Gauss-Newton on the loss's residual vector) with its two uses (grading;
  how small the loss can be: a floor reached by both methods is the problem's). The 1.8e-5 / 3e-9
  pair is the l <= 6, 24-mode approximation (VERIFICATION.md, PERTURBATION.md:287,304).
- lambda_0 "chosen so that lambda -> 1": replaced. lambda_0, S_1, S_2, r_in are free data; the
  symmetry is lambda -> k lambda (scaling, not adding a constant), fixed by lambda_infty = 1; for
  spherical data M = r_in (1 - lambda_0) / (2 sqrt(lambda_0)) (1/sqrt 3 for the quadrupole
  problem, checked).
- Parameter counts: explained in III from eq:mlp, (n_in+1) n_out per layer: axisym 3 in / 5 out
  -> 2285, 3-D 4 in (n, t; no decay feature in HybridNet) / 7 out -> 2347 (stationary/model.py).
- Loss: what a loss and a residual are, each term named, the bar defined.
- Spectral paragraph reworded; "l = 2 tail decays as rho^-3" now says it is the l = 2 part; the
  reference's specifics (L = 10, J = 36, 1008 unknowns, 2500 points, 37 min, DSGNAR.md:674-679)
  moved to IV.A, with its mass and the remark that the best networks now have a lower loss
  (1.3e-11 vs 2.8e-11), so the quoted errors compare two approximations of similar quality.
- Mass: M0 = 0.583847 vs R0 = 0.577350, back-reaction 6.5e-3 ~ S2^2 = 6.9e-3. Scaling with S2 NOT
  checked (would need a spectral solve at S2/2).
- Pipeline test: explained, with the closed-form Schwarzschild fields as the example.
- "standard shell" (Weyl): rho_in = 7.5 (3 x 2.5, the distance to the rods' ends), rho_out = 75;
  table caption "standard units" -> the units of masses 1 and 0.1. (HUB.md calls [3.5, 35] the
  standard shell of the rotated runs: a different usage, not in the paper.)
- Ablation subsection and tab:ablation removed; its numbers are two sentences in II.D. The table
  rows remain in VERIFICATION.md.
- Also edited in the author's new text: typos (choosen, Schwarszchild, Schwarszshild, ofcourse,
  firts), "the activation function is a tanh multilayer perceptron", "root seeking algorithms"
  (Adam and SSBroyden minimise), "asserts the stability of the approximation parameters"
  (-> overfitting check).

Conflict (resolved 2026-10-31): PERTURBATION.md item 4 said the mass is untouched by the
quadrupole; the moments give +1.1%, and the S2 scan (hub_mass.sh) confirms a 0.83 S2^2 shift.
PERTURBATION.md carries a dated correction; the paper has tab:mass.

## Working on paper.tex (2026-11-01)

- Editor: VS Code with the LaTeX Workshop extension (settings in the repository's .vscode/settings.json:
  latexmk on save, PDF in a tab, word wrap in .tex).  Cmd+Option+J: source -> PDF; Cmd+click in the PDF:
  PDF -> source.  Without VS Code: `latexmk -pdf -pvc paper.tex` in Paper/ and Skim.
- paper.tex has ONE SENTENCE PER LINE (Paper/sentence_per_line.py did it, whitespace only, and checks
  that every paragraph is identical after collapsing whitespace; run it after a large paste:
  `python Paper/sentence_per_line.py Paper/paper.tex`).  Equations, tables, figures and comments are
  left alone.  New text is written that way, so `git diff` shows which sentence changed.
- Small corrections: edit the text directly.  Notes for Claude: \claude{...} (magenta; \notesfalse
  hides them).  Before asking for work, commit your own edits (`git commit -am "my edits"`) or tell
  Claude, who commits them first so that the changes stay separate.
- What changed between two versions: `git diff <old> -- Paper/paper.tex`, or `latexdiff` (a coloured PDF
  with insertions and deletions) on `git show <old>:Stationary/Paper/paper.tex` against the current file.
- The latest PDF is committed (Paper/paper.pdf) and can be opened from GitHub.

## The author's \claude{} notes of 2026-11-01, and what was done

1. "This paragraph should go on the specific solution section" (the free constants lambda_0, S_1, S_2,
   r_in; the scaling lambda -> k lambda fixed by lambda_infty = 1; M from lambda_0 and r_in): moved to
   IV.A after the datum, with the numbers of the quadrupolar problem (M = R_0 = 1/sqrt 3).
2. "This part continues ok": removed (nothing to do).
3. "We don't apply to lambda but to P": II.D rewritten.  The exponents of the asymptotic expansion
   (dh ~ rho^-2, Gamma ~ rho^-3) are imposed on h and its connection; lambda's multipolar expansion
   (-2M/rho + 2M^2/rho^2 ...) violates lambda - 1 ~ rho^-1, so the scalar condition is on the
   Geroch-Hansen potential P (P_infty = 0, i.e. lambda_infty = 1); the Schwarzschild decay rates
   2.00 / 3.005 / 0.952 are now attributed to dh / Gamma / lambda - 1.
4. "I would take away all this" (the extra outer spheres and averaged conditions that were tried):
   the passage is removed.  Four references to it were simplified: IV.A (the parenthetical on the
   mass), V.B (the run that drifted to d_z = 7.6e-5 is now "the same run with extra conditions on the
   outer spheres"), V.D (width 20 plateau: the sentence on the 1.35e-6 run is gone; "points to the
   network and not to the formulation"), appendix.  The numbers stay in VERIFICATION.md.
5. "add a note about the bigger networks": III, width 40 depth 6: 5x41x40 = 8200 hidden parameters,
   4x40 + 8200 + 41x5 = 8565 (axisymmetric), 5x40 + 8200 + 41x7 = 8687 (general); both counts checked
   by building the networks.
6. "Perhaps we can rewrite the above sentence" (sampling): interior points have uniform directions and
   log-uniform radius, i.e. density ~ rho^-3, concentrated near the inner boundary.
7. "This sentence is not clear, neither the ones that follow" (spectral approximations): rewritten;
   the agreement of two unrelated methods is not an artifact of either; a stall of the spectral
   approximation points to the problem (as for h_rA prescribed on the inner sphere); the rotated
   approximation is the spectral reference for off-axis data.
8. "is the exact solution converted into a neural form...?" (pipeline test): NO.  No network is
   trained or fitted, the closed-form fields replace the network function in the same code, and
   automatic differentiation differentiates them directly; the loss measures the residuals of the
   equations, gauge and boundary conditions, not a difference from the exact solution.  The paragraph
   now says so.

Build note: VS Code's LaTeX Workshop rebuilds on file changes; a second build running at the same time
(mine, with latexmk -g or -C) corrupted paper.aux ("File ended while scanning use of \@writefile").
Use plain `latexmk -pdf paper.tex`, never -g/-C while the editor is open; to recover, run "LaTeX
Workshop: Clean up auxiliary files" and build again.

## The author's \claude{} notes of 2026-11-02, and what was done

1. "do we say what t is": IV.A/III spectral approximations: t = ln(rho/rho_in)/ln(rho_out/rho_in) in [0,1], as for the networks.
2. "This notes on commands are not needed in the paper": the command file name is gone from the caption of
   tab:firstorder (the appendix list keeps it).
3. "we can not compare with a first-order network ...": the 2048-point first-order run is no longer cited.
   The point-count evidence is now the metric-only 3-D network on the rotated quadrupole (DSGNAR.md rounds
   20-26, older boundary-condition formulation, width 20, SSBroyden): 16384 points: loss 1.3e-6, rms dh
   1.17e-3, dlam 1.7e-5; 65536: 2.6e-7, 7.2e-4, 1.4e-5; 131072: 1.16e-7, 9.9e-4, 1.0e-5; 262144: 1.18e-7,
   7.5e-4, 1.4e-5.  No rotated-Weyl run with more than 8192 points exists.
4. "Is that M=1 in Schwarzschild?": no, M_0 = R_0 = 1/sqrt 3 (M = 1 is the Schwarzschild TEST, R_0 = 1).
5. "The above paragraph is very complicated ... r_in = rho_in only if M = 0": the problem paragraph is
   rewritten in three sentences.  r_in = rho_in is possible because the harmonic gauge leaves the radial
   map rho -> rho + c_2 F_2(rho) free (c_1 = 1 for h -> delta, c_2 fixed by the inner datum:
   exact.reference_fields_asymptotic builds exactly that chart); in the canonical chart r_h = sqrt(rho^2 -
   R_0^2) < rho.  The paragraph says so and gives M_0 = r_in (1 - lambda_0)/(2 sqrt(lambda_0)) = 1/sqrt 3.
6. "We haven't said what M_0 is ... reserve M_0 for the inner mass": notation changed.  M_0 = R_0 is the mass
   of the spherical (Schwarzschild) reference (II.B, V.B, IV.A); the Geroch-Hansen monopole, the ADM mass of
   the solution, is M_ADM everywhere (extraction formulas, tables, text, fig:mass, fig:hawking, the figure
   scripts).  The mass-scan discussion (tab:mass, fig:mass, the hard-end paragraph) moved from IV.A to the
   multipole section, as a paragraph "The mass as a function of the datum".  M_infty was the alternative.
7. "Why two figures?": 4.2 and 4.7 are two doublings, -1/24 -> -1/12 and -1/12 -> -1/6, not two signs; the
   dependence on the sign is weak (shift 6.50e-3 at -1/12 against 5.57e-3 at +1/12).  Reworded.
8. Found while moving the text: the sentence "The best networks below reach a lower loss (1.3e-11) with
   2285 parameters ..." had been stranded after the Hawking figure by my earlier rewrite; it is back in the
   spectral-approximation paragraph of IV.A.  Bare "reference" in the multipole section and abstract
   became "spectral reference".

## Evidence review (2026-11-06): which claims need more runs

Paper read against VERIFICATION.md, the run configs on the hub and the code history.

### Runs needed

1. **The axisymmetric Weyl tests were trained under the old inner condition.** weyl_prod, weyl_unequal,
   weyl_close4 and weyl_close35 (2026-09-25..28) used `--inner-bc reference` before 0773b6a (2026-10-15).
   Until then that condition imposed the FULL h from the exact solution (`pack_sym(f.h - e.h)`), h_rr and
   h_rA included. The paper (IV.C) says that only lambda and the induced metric are imposed. So the
   Weyl figure, tab:weylclose, the Weyl moments and the comparison "3-D vs axisymmetric on the same shell"
   (IV.D; weyl_rot45_hyb is in the new formulation) come from an easier problem than the one stated.
   They also predate resampling and the fresh-sample check (4096 points, Armijo). Rerun all four in the
   current code (induced metric only, resample 500, fresh/train, moments). This is cheap: minutes per run.
2. **Off-axis, width or points?** qp_rot4 changed width 20 -> 40 AND points 16384 -> 32768 at the same
   time, but V.C credits the gain to the width alone ("points to the network"). Two runs separate the two
   effects: width 40 at 16384, and width 20 at 32768 (hub_qp4.sh settings otherwise). The same pair would
   replace the point-count paragraph of IV.D, which rests on older-formulation runs (DSGNAR rounds 20-26).
3. **The spectral reference's own error at -1/12.** The far-field lambda error (~7e-9) is about the size
   of the change seen when swapping references: ab_none_w2 is 9.1e-9 against the old reference and 7.1e-9
   against the final-formulation one. One reference with a larger basis (l <= 14, J = 48, as at -1/4) and a
   regrade of ab_none_w2 / fn_nocom_w2 against it would bound how much of tab:com is the reference.
   tab:com should also be graded against the final-formulation reference.
4. **Seeds for the central claim.** Each claim in V.B rests on one run per arm: the 3900x factor, "the loss
   does not see the difference", and "the size without the condition is not fixed". With 2 more seeds of
   ab_none and fn_nocom (about 25 min each), the claim becomes: with the condition the error is
   reproducible, without it d_z scatters. Optional: 2 seeds of fn_tan. The H^1 gain in axisymmetry is
   only 1.3-1.5x, which may be within seed scatter.

### Optional runs

5. **The hard end.** tab:mass picks the width-40 networks at -1/4 (fresh/train 11) and -0.30 (fresh/train
   170, M2 4% off) as "the best". Either retrain width 40 with more points and denser redraws (e.g.
   65536, every 250), or quote ms_s2_025_w5 (fresh 1.17) at -1/4 and drop or flag the -0.30 network row.
6. **Networks at -1/8 and +1/12**, so that the sign claim has networks as well as references (25 min each).

### Text only (no runs)

7. III "Every result is checked on five fresh samples ... within a few per cent": this is false for the
   hard-end width-40 runs (11, 170) and for rotated Weyl (1.18). Restrict it to the runs that pass, and
   give the ratio where they do not.
8. II.D says Robin conditions are imposed "on h and on its connection". The quadrupolar runs have
   robin_include_G = False, with orders h: 3, P: 3; the Weyl runs have include_G = True, order 2. Neither
   the order n nor this difference is stated.
9. IV.D "the 2048 of the axisymmetric tests": the Weyl runs used 4096, the quadrupole 16384.
10. II.D: "|a| ~ 0.04 ... 2.5e-6" comes from COM_GAUGE.md (old-formulation runs, a = -0.0445). Fine as
    an illustration; VERIFICATION.md does not list it yet.

### Outcome (2026-11-08): all runs done in the one recipe (VERIFICATION.md, "One recipe ... Results")

1. Weyl: redone in the recipe with only λ and the induced metric on the inner sphere; losses 6e-15 to
   7e-14 (axisymmetric), 1.3e-11 (rotated 45 deg); max dh 1.6e-7 to 4.7e-7 axisymmetric, 3.3e-6
   rotated -- 30 to 300 times below the numbers in the paper (close rods, rotation). The Weyl tables
   and text need the new numbers.
2. Off-axis, width against points: only both together help (rms dh 1.2e-3 -> 3.3e-4); either alone
   at most 1.6x. qp_rot4 reproduced in the recipe (rp_w40_n32768).
3. Spectral reference at -1/12: the l <= 14 one agrees with the final one to 1.7e-8 in h, ten times
   below the network errors; the regraded numbers change by < 20%.
4. Seeds: with COM, rms dh 0.9e-7 to 3.1e-7 over three seeds; without, 4e-4 to 2.5e-3 and a different
   axial translate per seed (d_z = 0, -6.6e-3, +1.7e-3). Supports the uniqueness claim directly.
5. Hard end: -0.25 at 65536 points no longer overfits (fresh/train 0.95, errors unchanged, M2 within
   2e-6); -0.30 still overfits (39) with M2 5% off: report it as the limit.

### Paper updated from these results (2026-11-08)

paper.tex: Robin order 3 on h and P, none on the connection (item 8); p = (4,3,4) and w = 100 also for
Weyl; fresh-sample sentence restricted (item 7); Armijo only in the Schwarzschild tests; Weyl section,
tab:weylclose (new max dlambda column), rotated Weyl and its comparison, the old point-count paragraph
removed (item 9; superseded by the width x points result in V.C); spectral reference described as the
final one (loss 1.6e-13, 6 min) with the l <= 14 check; tab:com graded against it, factors 5000 / 2800,
seeds paragraph; off-axis width x points; H^1 gain with seeds; Weyl moments; hard end at 65536 points and
the -0.30 row of tab:mass; appendix points to hub_recipe.sh. Figures regenerated: weyl_plane.png
(wr_prod_w2, no title: stationary.plane --no-title), com_steps.png (paper_metrics.json recomputed against
runs/ab_none_w2/specref_nonlinear_fine.npz), mass_s2.png (hs_* networks; the -1/4 reference moments
now from hs_025_n65k_w3/gh_moments_damp.json, since ms_s2_025_w2/gh_moments.json holds an old,
uncorrected reference with M0 = 0.537). Not changed: tab:moments (old reference; moments are geometric),
item 10, the author's \claude{} note on a bigger network for H^1 off-axis.

### One stage, plateau rules, never L-BFGS (2026-11-09)

The author, from the loss-vs-iteration plot of the off-axis chains (rp_w40_n16384, rp_w20_n32768,
rp_w40_n32768): Adam flattens within ~1500 steps and the last two SSBroyden stages hardly move.
Decision: one run per network, a plateau rule for both optimizers, points redrawn every 500 always.

Why the stages were wrong, not only wasteful.  Each stage was a separate process started from the
previous one's parameters (`--init-from`): (a) SSBroyden's inverse Hessian was rebuilt from a scaled
identity at every stage (the bump at each stage boundary); (b) the point draws are keyed by
`seed + 777 + steps + iterations in this run`, and with `--steps 0` every stage counted from 0, so
stages 2-4 REPLAYED stage 1's draws: "redraw every 500" never reached new points after stage 1.
The stages were an old workaround for per-block memory leaks (fixed since: merged Crunch, jitted
objective) and for intermediate grading; checkpoints are in-run now.

Calibration from the histories of 11 staged chains (ab_none, fn_nocom, sd1_ab_none, hs_025/030_n65k,
rp_w40_n16384, rp_w20_n32768, rp_w40_n32768, wr_prod, wr_close35, wr_rot45), training loss:
- SSBroyden: "best loss fell by less than 10% over the last 16 blocks (4000 iterations)" stops the
  3-D chains at 14000-23500 of 40000 within 1.1-1.2x of their final loss (rp_w40_n16384 1.7x) and
  hs_* within 1.0-1.05x; the axisymmetric two-stage chains stop early in stage 2 and miss a late
  drop of 3-5x that came after the stage-2 restart -- an artefact of the restart that a single run
  does not have.  The patience rule ("no 1% new best in P blocks") hardly ever fired (P >= 12).
- Adam: "best loss fell by less than 30% over the last 1000 steps" stops at 1400-4000 steps with the
  loss at ~2 (Weyl 0.05-0.09), where SSBroyden takes over anyway.
Implemented as `--plateau-window 16 --plateau-frac 0.1` (fixed-sample loss, once per block, best
field restored) and `--adam-plateau-window 5 --adam-plateau-frac 0.3` (log_every 200), caps Adam 5000
and SSBroyden 40000: `ONE` and `one` in hub_recipe.sh, used from phases I and J on.  Phases A-H (the
paper's numbers so far) are the old staged runs.

L-BFGS: never.  train.py used to fall back to optax.lbfgs when SSBroyden's dense H exceeded
--qn-max-H-gb; the first width-60 I/J runs did that silently and stalled at 2e-2 for 8 h.  It now
raises (commit 5cc4c27).  Width 60 at 65536 points on an A30 also needs XLA_PYTHON_CLIENT_ALLOCATOR=
platform and XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 (BFC fragmentation; peak 17.1 GiB).

Decision (author, 2026-11-09): phases A-H are NOT rerun in the single-run scheme.  The paper keeps
describing the staged training for them, and a note marks the runs trained in one stage with the
plateau rules (from phases I/J on) when their results go in.

### The off-axis error is an axial l = 1 gauge mode (2026-11-10)

Phase I (rp_w60_n65k_one: width 60, 65536 points, one run, loss 1.6e-11, fresh ratio 1.006) has
rms dh 6.7e-4 and dlambda 8.5e-6 against the rotated final spectral reference -- 2x WORSE than
rp_w40_n32768_w4 (loss 4.4e-9) and equal to rp_w40_n16384_w4 (1.4e-8).  The error falls like
rho^-3 with the same angular shape at every radius (Paper/aux/phaseI_loss_error.png).

`scripts/error_modes.py` (spherical-harmonic content of dh, dlambda in the datum's frame) shows it
is almost all h_r_theta, h_r_phi, and a fit of the AXIAL l = 1 HARMONIC GAUGE MODE
xi = c x x / rho^3 (Delta xi = 0, so the chart stays harmonic; in flat space
dh = -3 (n (c x n) + (c x n) n) / rho^3) with ONE constant c explains 96-99 % of |dh| on every
sphere rho = 1.2 ... 50: c = (1.21e-3, -0.17e-3, 1.92e-3) in the datum frame (z = datum axis).
Nothing sees it: on the inner sphere xi is a rigid rotation (an isometry of the round induced
metric; the inner data change only at second order, c x quadrupole, and not at all for c along the
datum axis); the Robin condition on h (base 2, order 3) annihilates rho^-2, -3, -4 exactly; and it
solves the linearized equations.  It is the rotational companion of the translation mode
(sec:gaugefreedom names only translations).  The axisymmetric networks cannot represent it (no
h_r_phi), which is why they reach 1e-7.  (NOT h_rr / h_rA "free on the inner sphere": those are
fixed by the gauge condition and giving them would leave no solution -- the author, paper.tex.)

`scripts/error_vs_loss.py` over the stages of rp_w40_n16384, rp_w40_n32768, rp_w20_n32768 and the
two saved points of phase I (Paper/aux/error_vs_loss.png, error_vs_loss.json): |c| is set in the
first SSBroyden stage (1e-3 to 2.5e-3, run-dependent) and frozen afterwards; the rms dh follows |c|,
not the loss.  With the mode removed, dh at rho = 1.5 is 1e-5 to 5e-5 and still about 5e-3 |c|,
i.e. the remainder (and the l=2, m=1 error in lambda) is the mode acting on the quadrupole at second
order.  Proposed: a condition J = rho^3 \oint n x (h n) dOmega = 0 on the COM spheres (the mode gives
J = -8 pi c; the true solution, reflection-symmetric about the datum axis, gives 0), and errors
reported with the mode removed.  Not implemented yet; literature to be checked before any claim.

### The rotation gauge condition (2026-11-10)

The author: the reflection symmetry that makes J = rho^3 oint n x (h n) vanish is a property of this
solution, not of generic data.  The generic condition is the Green-identity flux of the h-harmonic
coordinates, the companion of Cederbaum's centre of mass (which pairs x^i with U):
    r_k = (1/8 pi) oint sqrt(h) (x  x  h^-1 n)_k rho^2 dOmega        (losses.rot_flux)
Its divergence is eps_kim x^i d_l(sqrt h h^lm) + eps_kim sqrt h h^im = 0 in harmonic gauge, so it
is the same on every sphere for any data; 0 in flat space; J is its first-order term; the axial
l = 1 mode xi = c x x / rho^3 gives r = c.  For generic data r has some value r0 on every sphere,
and adding the mode with c = -r0 makes it 0: r = 0 is a gauge choice available for any data (as
d = 0), fixing the asymptotic rotations as d fixes the translations.
Checks: on phase I's network r = (2.2147e-3, -1.652e-4, 5.034e-4) on the spheres 1, 1.5, 3, 10,
30, 100 (equal to 4 digits) = R c of the fit by error_modes.py; on the rotated spectral reference
r < 2e-12.  Flags `--rot-pin RADII --w-rot W` (Config.rot_radii, w_rot = 100, same quadrature as
the centre of mass); grade_rotated.py now also prints and saves r.  Phase J resumes with it (author's
call, 2026-11-10).  Literature to check before any claim (asymptotic rotations of harmonic charts:
Beig-O Murchadha, Huang).
What the mode is (2026-11-10, agreed with the author): the inner data are met to 1e-14, so the mode
is xi = c x x / rho^3 - c x x, i.e. xi = 0 on the inner sphere and an asymptotic ROTATION -c x x at
infinity -- the rotational twin of the translation mode of sec:gaugefreedom.  The rigid part c x x
is a flat-space isometry and acts only on the perturbation (the l=2, m=1 error in lambda, ~ c x
quadrupole).  It exists for ANY data: the inner data are untouched (xi = 0 there) and every condition
at infinity is rotation invariant.  Evidence in hand: the datum is axisymmetric about (1,0,1)/sqrt2,
yet c has components perpendicular to that axis (1.2e-3, -0.17e-3) as large as the parallel one
(1.9e-3) -- the rotations that change the datum are as free as the one that does not.

### Green identities with the Weyl gauge source (2026-11-10, author's question)

With Gamma^i = S^i (the cylindrical source of the Weyl tests) the x^i are not h-harmonic and the
fluxes are not conserved.  Exactly, for any metric (d_l(sqrt h h^lm) = -sqrt h Gamma^m):
  F(rho2) - F(rho1) = -int eps x Gamma sqrt h,   D(rho2) - D(rho1) = int (x Delta_h U + U Gamma) sqrt h,
F = 8 pi r, D = 4 pi d.  The physical identities put S for Gamma and 0 for Delta_h U; the mismatch is
the integral of the gauge and lambda-equation residuals.  `scripts/green_identities.py` checks all of
it on wr_rot45_w4 (rotated unequal rods, 3-D network, no rotation condition; shells between the COM
spheres 1, 1.5, 3, 6, 10; Paper/aux/green_identities_wr_rot45_w4.json):
- the exact identities (with Gamma) hold to the quadrature: 1e-14 (5e-10 rot / 3e-8 COM on [1, 1.5],
  next to the rods, where 12 radial nodes are not enough);
- exact rotated Weyl solution: r = 1e-18 ... 4e-16 on every sphere, d conserved (8.3121124e-2) to
  1e-15 except the [1, 1.5] quadrature; the S volume terms are ~1e-14, i.e. zero: S is axisymmetric
  about the rods' axis, so x x S and U S integrate to zero there -- for these exact data the source
  does not spoil the conservation;
- network: d = exact to 2e-9; r = (0.4-1.1)e-6 on every sphere, changing between spheres by
  ~4e-7, and that change is accounted for, to the quadrature, by the volume integral of the
  gauge residual (Gamma - S) (rms 8.7e-7 in the report): |dF - vol(S)| = 0.8-9e-6 against a crude
  bound int |x| |Gamma - S| ~ 1e-3, i.e. the residual integrates mostly to zero.  So the identities
  hold to the order of the residuals.
- The rotation mode is present in the rotated Weyl network too, at |r| ~ 1e-6; it gives
  dh ~ 3|r|/rho^3 ~ 3e-6 at the inner sphere, the size of the max dh 3.3e-6 the paper quotes for this
  test: it may be most of the rotated-Weyl error as well (to check with error_modes.py).
error_modes.py --exact on wr_rot45_w4 (against the exact rotated Weyl solution): the rotation mode,
c = (2.3-5.3e-7, -0.8-1.3e-7, -8.5-9.0e-7) in the rods' frame (|c| ~ 9e-7, = r of green_identities),
explains 50-70 % of |dh| on rho = 1 ... 3 (unexplained fraction 0.31-0.53) and none of it further out
(rho >= 6, where the error is ~3e-8 and mixed l <= 2).  Phase M (wr_rot45_rot, Mendieta) tests the
condition there.

### Literature on the rotation freedom and its fixing (2026-11-10, web search; to be refined)

- The freedom itself is classical: asymptotically flat harmonic coordinates exist (O Murchadha 1986,
  Bartnik 1986) and are unique up to a rigid (Euclidean) motion at infinity -- Bartnik, "The mass of
  an asymptotically flat manifold", CPAM 39 (1986), Thm 3.1 (the decaying harmonic functions form an
  (n+1)-dimensional space).  Cederbaum-Metzger (arXiv:2604.07168, review) restate it: "harmonic
  coordinates are unique up to asymptotic rotations and translations".  Cite Bartnik for the six
  residual motions.
- Translations: fixed in the paper by Cederbaum's pseudo-Newtonian centre of mass (Cederbaum 2012).
- Rotations: no source found that FIXES them by a condition, and none with the antisymmetric
  Green flux of the coordinate functions, eps_kij oint x^i d_nu x^j dA_h.  Cederbaum-Metzger give no
  rule for the rotation; Cederbaum-Graf (arXiv:2307.12541) use Bartnik's coordinates but do not fix Q.
  The Regge-Teitelboim / Beig-O Murchadha angular momentum is a different object (a flux of the
  momentum pi against rotation fields); it vanishes for static (time-symmetric) data and does not
  fix a chart rotation.
- Wording for the paper: credit the freedom to Bartnik (and O Murchadha for existence); present the
  flux as the analogue, through Green's identity, of the centre-of-mass flux; "we are not aware of
  this condition in the literature" rather than a claim of novelty, and ask Cederbaum if possible.
- Plan (author, 2026-11-10): ask Cederbaum about the rotation condition once there is a first draft of the section.

### Results of J, M and the first half of L (2026-11-10)
Figures: `Paper/fig_training.py` -> `figs/training_loss.png` (loss vs iteration), `figs/training_error.png`
(rms error vs loss at the snapshots; cache `aux/training_errors.json`), `figs/surface_L.png` (L's lambda and
log10 R_ab R^ab of h on the plane y = 0, which contains the datum axis).  Off-axis errors are against the rotated
spectral reference specref_nonlinear_fine; Weyl errors against the exact solution.

| run | what | iterations | loss | rms dh | rms dlam | abs(c) |
|---|---|---|---|---|---|---|
| I  rp_w60_n65k_one | plain, one run | Adam 1600 + SSB 40000 | 1.6e-11 | 6.7e-4 | 8.5e-6 | 2.3e-3 |
| J  rp_w60_n65k_tan_one | H^1 inner data; rotation condition added at its resume (27000) | SSB stopped on plateau at 32250 | 7.9e-10 | 3.1e-6 | 3.2e-8 | 5e-9 |
| L  rp_w60_n65k_rot | I's network + rotation condition, snapshot 7000 (OOM on the hub there; resumed on Mendieta, job 1186619) | 7000 | 1.6e-11 | 2.6e-7 | 7.4e-9 | 6e-10 |
| wr_rot45_w4 | rotated Weyl, staged | - | 1.3e-11 | 5.3e-7 | 1.35e-8 | - |
| M  wr_rot45_rot | wr_rot45_w4 + rotation condition | SSB stopped on plateau at 5250 | 1.4e-11 | 2.0e-7 | 1.5e-8 | - |

1. The rotation condition alone (L) removes the mode in 2000-3000 iterations and gives 2600x in h and 1100x in
   lambda over I already at 7000 iterations, at the same loss as I.  It is 12x better than J in h: the H^1 term
   keeps J's loss at 8e-10 (its PDE residual terms are 25-70x larger than L's), so H^1 is not needed and costs accuracy.
2. In M the rms dh improves 2.6x (the mode was 50-70% of the inner error), max dh and dlambda do not change.
3. J's jump in the loss curve at 27000 is the rotation term switched on at its resume.

L finished (2026-11-11 01:40 UTC, Mendieta job 1186619, resumed from 7000): the plateau rule stopped SSBroyden at
11000, loss 1.62e-11 (fresh ratio 1.03), rms dh 2.59e-7, max 3.3e-6, rms dlam 7.6e-9, max 1.0e-7; by region
dh 5.4e-7 / 2.8e-8 / 2.6e-9 / 1.5e-9 and dlam 1.5e-8 / 2.4e-9 / 1.4e-9 / 1.0e-9 on 1-3 / 3-10 / 10-30 / 30-100;
|d| <= 1.4e-8.  The errors were already reached at 7000.  The general 3-D network is now as accurate as the
axisymmetric one on the axis-aligned problem (tab:com: 1.45e-7 in h, 7.1e-9 in lambda; three seeds 1.45-3.1e-7,
0.7-1.9e-8).  2.2 h on the A30 for the 11000 SSBroyden iterations.

### Notation in the paper (2026-11-11, author's request)
Translation mode amplitude a -> k_T, rotation mode amplitude c -> k_R (xi^i = eps_ijk k_R^j x^k (rho_in^3/rho^3 - 1));
centre-of-mass flux d = D/4pi -> F_T (= M k_T), rotation flux r -> F_R (= k_R for the mode).  The code and the
scripts keep d (com_flux) and r (rot_flux).  eq:rotflux is now written as the Green identity of a pair of
h-harmonic coordinate functions, F_R^k = (1/16pi) eps_kij oint (x^i d_nu x^j - x^j d_nu x^i) dA_h, the
antisymmetric twin of eq:comflux; eps_kij is the constant permutation symbol labelling the pair (ij), no metric;
sqrt h enters only through d_nu x^j dA_h = sqrt h h^jl n_l dA (flat normal and area), as losses.rot_flux evaluates it.
Mode convention (2026-11-11): chart change y = x + xi, translation xi -> k_T, rotation xi -> k_R x x at infinity;
then on a flat background F_T = M k_T and F_R = rho_in^3 k_R (paper App. app:modes, computed on the inner sphere
where xi = 0).  On the spherical solution of the quadrupole problem F_R = 0.79 k_R (decaying l=1 harmonic of
h = dr^2 + r(r-2M) dOmega^2 is 3 Q_1(rho/M)/M^2; alpha = 1/f(rho_in)).  The main text says only that the relations
are linear with geometry-dependent coefficients (author's choice).

### report.json adam_stopped_at after a resume (fixed 2026-11-11)
A resume inside the quasi-Newton phase skips the Adam loop, so train.py never learned where Adam had stopped and
report.json said cfg.steps (5000) for I and J, whose logs say "[adam 1600] plateaued (window)".  Training was not
affected (the SSBroyden counter and budget were right); only the reported number.  train.py now stores the stop
point in the QN checkpoint ("adam_stopped_at") and restores it on resume; tests/test_qn_phase.py
test_a_resume_in_the_qn_phase_keeps_where_adam_stopped (fails before the fix: 400 vs 40).  The two report.json
files were corrected by hand (field adam_stopped_at_note says so).

### Runs handed to D. Stauber for a comparison (2026-12-01)
Folder on serafin: `/home/dstauber/comparacion_PINN` (run directories without ckpt.pkl, plus README.txt):
ab_none_w2 with specref_nonlinear_fine/l14, sx_wolfe_o2noG, sx_real_o2noG, sw_metric_manuf, sw_metric_real,
wr_prod_w2, wr_unequal_w2, wr_close4_w2, wr_close35_w2, wr_rot45_w4, wr_rot45_rot, rp_w60_n65k_rot.
config.json does not record the code commit; reconstructed from the reflog of each tree (serafin/hub, Mendieta)
and the job start times (the hub_recipe log's HEAD agrees):

| run | commit | where |
|---|---|---|
| ab_none_adam/_w1/_w2 | 225c37b | hub, 2026-10-27 |
| specref_nonlinear_fine.npz | 7d99282 | hub, 2026-10-30 |
| specref_nonlinear_l14.npz, wr_prod/unequal/close4/close35 (all stages), wr_rot45_w4 | f96d6df | hub (hub_recipe) |
| sw_metric_manuf, sw_metric_real | f546a02 | hub (phase K) |
| sx_wolfe_o2noG, sx_real_o2noG | 04ea852 | Mendieta |
| rp_w60_n65k_one (I) | 77ebf0d | hub |
| rp_w60_n65k_rot (L) | 4988d4c to 7000 (hub), b612362 after (Mendieta) | |
| wr_rot45_rot (M) | 62f5fda | Mendieta |

Loading needs none of them: main at b4ca5db (2026-11-19) loads all twelve networks and both spectral references
and reproduces each report.json rms_dh to the printed digits (checked on the mini, 2026-12-01).
To do: have train.py write the commit into config.json/report.json.

### Kerr: centre of mass, mass flux and rotation flux (2026-12-02, author's question; scripts/kerr_fluxes.py)
Quotient formalism g = -V (dt + omega)^2 + h/V, E = V + i psi = 1 - 2M/(r - i a cos th) (Boyer-Lindquist r, th):
h = Q (dr^2/Delta + dth^2) + Delta sin^2 th dphi^2, Q = Delta - a^2 sin^2 th = Sigma V (> 0 only outside the
ergosphere: an inner sphere for a stationary run must be outside it).  With u = r - M, beta = sqrt(M^2 - a^2),
chi = (a / 2 beta) ln((u + beta)/(u - beta)) (chi' = -a/Delta), the h-harmonic asymptotically Cartesian
coordinates are z = u cos th and x + i y = w with
  w1 = (u - i a) sin th e^{i(phi + chi)}   (the usual harmonic coordinates of Kerr, twisted azimuth),
  w2 = (u + i a) sin th e^{i(phi - chi)},  w0 = (w1 + w2)/2 = (u cos chi + a sin chi) sin th e^{i phi}.
All checked with sympy (Laplacians 1e-16), as are the field equations Lap U = -|d psi|^2/(2 V^2),
Lap psi = 2 dV.dpsi/V, Lap V = (|dV|^2 - |dpsi|^2)/V.  On the surfaces r = const, M = 1, a = 0.6:
1. D = 0 (1e-16): z-component by the reflection th -> pi - th (U even, z odd), x,y by axisymmetry; the volume
   term int x^i |d psi|^2/(2V^2) sqrt h vanishes for the same reason.
2. The mass flux oint d_nu U dA_h / 4 pi is NOT conserved: 1.1411 (r = 2.5), 1.0509 (3), 1.0063 (5), 1.0006 (10);
   minus the volume term int_outside |d psi|^2/(2V^2) sqrt h / 4 pi it is 1.0000000000 at every r.  So for a
   chart displaced by k_T the bare D is k_T times the bare mass flux (14% off at r = 2.5) and the corrected flux
   D_inf = D(S) - int_outside x^i |d psi|^2/(2V^2) sqrt h is 4 pi M k_T exactly: the stationary generalisation works.
3. Rotation flux F_R^z = -a M^2/3 = -J M/3 for w1 (-0.2 at every r), +a M^2/3 for w2, 0 for w0.  The harmonic
   chart is not unique (rotation mode about the axis, present even with axisymmetry: it changes h_r phi); the
   condition F_R = 0 selects w0, whose azimuth is the Boyer-Lindquist phi.  A Kerr test with the rotation condition
   must take its exact data in the w0 chart (or impose F_R = -a M^2/3 with w1).
Added the same day: (a) the mass has an exact surface form, M = (1/8pi) oint (d_nu V/V + psi d_nu psi/V^2) dA_h
(conserved Ernst current; 1.0000000000 on all six Kerr surfaces), i.e. the volume term of the mass flux is
-(1/8pi) oint psi d_nu psi/V^2; no such surface form found for the centre of mass.  (b) The psi dipole
(1/8pi) oint (z d_nu psi - psi d_nu z) dA_h is not conserved and tends to J like 1/r (0.108 at r = 2.5,
0.584 at r = 100, J = 0.6).  (c) Co-rotating Killing vector d_t + Omega_H d_phi: timelike from the horizon to the
light cylinder (equator 1.8 < r < 4.86), so its quotient covers the ergosphere and overlaps the d_t quotient.
Short note with the formulae and the data: Paper/notes/kerr_fluxes.tex / .pdf.
Also in the note (2026-12-02, author's idea of locating the centre by minimising |J|): J -> J - k x P, and P = 0 in
the quotient by the stationary Killing vector, so J is origin independent (psi dipole shifts by N k, NUT charge
N = 0); what moves is the mass dipole (M k).  One order up it works: the current quadrupole shifts by STF(k x J),
norm^2 = |k|^2|J|^2/2 + (k.J)^2/6, unique minimum for J != 0 ("centre of spin"); not adopted.

### A conserved stationary centre of mass by a change of gauge (2026-12-03, author's question)
J2 = grad V/V + psi grad psi/V^2 = V^-2 grad F with F = (V^2 + psi^2 - 1)/2 (integrating factor V^2), and
J1 = V^-2 grad psi has the same factor: F and psi are both in the kernel of L f = div(V^-2 grad f), the Laplacian
of htilde = V^-4 h up to a factor (sympy on Kerr: L F, L psi ~ 1e-16, L U = 0.46).  With the coordinates in the
kernel too (gauge source Gamma^i = -2 h^ij d_j ln V, i.e. htilde-harmonic coordinates) Green's identity gives
exact surface fluxes with no volume term: mass (1/8pi) oint V^-2 d_nu F, centre of mass
(1/2) oint V^-2 (x^i d_nu F - F d_nu x^i) dA_h = 4 pi M x_c, angular momentum (1/8pi) oint V^-2 (x^i d_nu psi -
psi d_nu x^i), NUT, and the rotation flux with weight V^-2.  In the h-harmonic gauge no surface form exists: the
curl of any constant combination of the three currents is a multiple of grad V x grad psi.  Not done: Kerr's
htilde-harmonic coordinates, any run, literature.  In Paper/notes/kerr_fluxes (Sec. "another gauge").

### The stationary equations in a weighted gauge; Schwarzschild in it (2026-12-08; scripts/stationary_gauge_checks.py)
The integrating factor is not unique: J2 = a grad G for any G(F), a = V^-2/G'(F); gauge div(a grad x^i) = 0, i.e.
Gamma^i = h^ij d_j ln a.  The field equations for (h, V, psi) are unchanged (Ricci, V, psi); only the gauge residual
changes (and second derivatives of V, psi enter the reduced metric equation: triangular principal part).
1. a = V^-2, G = F = (|E|^2-1)/2: F and psi both in the kernel (centre of mass AND angular momentum conserved), but
   it is not the static paper's gauge: Schwarzschild has rho~ = r - 3M (origin at the photon sphere, covers r > 3M
   only), h = delta + (4M/rho~ + 3M^2/rho~^2)(delta - n n) (1/rho tail), V = (rho~+M)/(rho~+3M).  The paper's
   Schwarzschild test would have rho~_in = 0.24 M and the quadrupole problem's inner sphere (lambda0 = 1/3, r = 3 M0)
   is the origin of that chart.
2. a = |E|^2/V^2 = 1 + psi^2/V^2, G = ln|E|: reduces exactly to the harmonic gauge and G = U when psi = 0
   (Schwarzschild as in the paper, rho = r - M); gauge source O(J^2/rho^5); centre of mass conserved, angular
   momentum not.  THE ONE TO USE.
Checked with sympy in exact arithmetic: Kerr satisfies R_ab(h) = (dV dV + dpsi dpsi)/(2V^2); div(a grad G) = 0 for both
choices; div(V^-2 grad[(r-3M) cos th]) = 0 on Schwarzschild.  Correction to an earlier remark of mine: in the
quadrupole problem the chart is not rho = r - M (the c2 freedom), so its horizon is not at rho = 0.58.


## Kerr in the weighted gauge (choice 2), the Newtonian limit, Geroch–Hansen (2026-12-08)

Theory and exact-solution checks only; no network run. Written up in `Paper/notes/kerr_fluxes.tex` (subsection
"Kerr in choice 2", sections "The weak-field (Newtonian) limit" and "Relation to the Geroch–Hansen multipoles").

1. **Kerr in choice 2** (`scripts/kerr_gauge2.py`, needs sympy; `--a`, `--rin`). The weight a = 1 + psi^2/V^2 depends
   on r and theta, the operator does not separate, no closed form. x = x0 + xi, x0 the untwisted h-harmonic chart.
   a. Leading term far away: xi = -J^2 grad(sin^2 th / rho^2) (xi_z = 4 J^2 sin^2 cos / rho^3,
      xi_x = -2 J^2 sin cos(2 th) cos(phi) / rho^3). Against the exact operator its residual relative to the source is
      5.0e-2, 1.1e-2, 2.7e-3, 6.7e-4, 1.6e-4 at r = 10, 20, 40, 80, 160 (falls as r^-2).
   b. Numerical chart with xi = 0 on r = 2.5 (M = 1, a = 0.6), spectral least squares, relative residual 3e-8, change
      with resolution 4e-10: max|xi_z| = 6.1e-2 (r = 3), 4.3e-2 (4), 1.8e-2 (6), 5.7e-3 (10), 1.3e-3 (20), 1.9e-4 (50);
      max|xi_x| = 3.6e-2, 2.4e-2, 9.9e-3, 3.5e-3, 8.9e-4, 1.4e-4. Far field = homogeneous l = 1 part
      (-0.464 cos th / rho^2, -0.354 sin th / rho^2), which is the choice of chart (the inner pinning).
   c. A first version of the solve gave residuals 0.2 and 1: the source P x0 was evaluated as a difference of large
      terms at r up to 2.5e4. Fixed by evaluating only the (a - 1) part (the a = 1 part vanishes identically) and by
      weighting rows with r instead of r^3.
   d. Consequence: a Kerr test in choice 2 needs this computed chart for its exact data; the h-harmonic gauge has the
      closed form w0.
2. **Newtonian limit.** V = 1 + 2 Phi/c^2, psi = O(c^-3), h = delta + O(c^-4). The volume term and a - 1 are
   O(psi^2) = O(c^-6): for any stationary solution D -> 4 pi M x_cm and the gauges differ at relative order c^-4.
   Complex dipole of (E - 1)/2 = U + i psi/2: 4 pi (M x_cm + i J). Kerr: (E - 1)/2 = -M/(r - i a cos th)
   = -M/sqrt(x^2 + y^2 + (z - i a)^2) exactly (checked), the Appell potential (point mass at i a z^); M -> 0 at fixed a
   gives flat h in oblate spheroidal coordinates. Volume term to leading order 4 J^2/(3 rho^3): 6.6e-4, 2.0e-5, 4.9e-7
   at r = 10, 30, 100 against the measured 6e-4, 1.9e-5, 5e-7.
3. **Geroch–Hansen.** The recipe lives on the same h and is coordinate free, so the gauge does not change it; the
   stationary case only adds the second potential (phi_M = (|E|^2 - 1)/(4V), phi_J = psi/(2V), (Lap - 2R) phi = 0,
   R_ab = 2(dphi_M dphi_M + dphi_J dphi_J - dphi_K dphi_K): checked on Kerr in `scripts/stationary_gauge_checks.py`,
   section 4). D_inf = 0 is Geroch's center of mass (zero Hansen mass dipole); the rotation condition has no
   counterpart among the moments.

4. **The weighted gauge is a conformal rescaling** (user's remark, 2026-12-08). In 3D, Lap_{a^2 h} f =
   a^-3 div(a grad f): the weighted gauge is the harmonic gauge of hhat = a^2 h, G is hhat-harmonic and the conserved
   flux is the plain Green identity in hhat. Choice 2 is then the static structure verbatim (hhat = (|E|^2/V^2)^2 h,
   U -> ln|E| / 2). Decay: choice 2 changes h only at O(J^2/rho^4) (mass and dipole formulas as in the static case);
   choice 1 gives hhat a 1/rho tail (mass 4M). Geroch–Hansen is tied to h: from hhat use Omega/a; applied naively to
   hhat it fails in choice 1 and agrees only through the octupole in choice 2. Note subsection "The weighted gauge as
   a conformal rescaling".

5. **Decision (user, 2026-12-08): one weighted gauge only**, a = |E|^2/V^2 with G = ln|E| (the former "choice 2").
   The other factor (a = V^-2, G = (|E|^2 - 1)/2, the former "choice 1") is mentioned once in the note, in
   `sec:gauge`, and nowhere else; the earlier entries about it in this file are history. The note's section was
   rewritten around the kept gauge (flux with the factor 1/2, since G = 2U statically), the Schwarzschild comparison
   table was removed, and the multipole remark now says: with Omega/a the Geroch–Hansen moments are the same at every
   order; applied naively to a^2 h, the same at least through the octupole.

6. **Higher moments matter too** (user, 2026-12-08: the quadrupole field was studied and higher orders may be).
   Geroch–Hansen moments computed from h are the same at every order (h stays the unknown; the gauge only changes
   the chart). Read from the far field as the coefficient of the l-pole at rho^-(l+1): the weighted chart shifts a
   potential by xi . grad U = 2 M J^2 sin^2(th)/rho^5 (l = 0, 2 only) and by rho^-4 terms with l <= 2 from the
   homogeneous part, so the leading quadrupole and octupole coefficients are unchanged; not expanded further.
   Subleading terms of each l are chart dependent, so a fit at finite radius must separate the leading power.
   Expansion argument, not a computation.


## The stationary system in the PINN, and Kerr (2026-12-08)

The user's request: implement the stationary extension in the PINN infrastructure and try Kerr with the
axisymmetric network.  This is the quotient (Ernst) route, g = -V (dt + omega)^2 + h/V, not the
shift route of `ROTATING_PLAN.md`: the unknowns are h, V (= the code's lambda) and the twist potential
psi, and omega is never needed.

1. **Code.**
   a. `stationary/geometry.py`: `SFields(h, G, lam, psi)`; `residuals_at` dispatches on it to
      `_residuals_stationary`: ricci = R_ij - (dV dV + dpsi dpsi)/(2V^2), gauge, lam_eq =
      Delta_h V - (|dV|^2 - |dpsi|^2)/V, and a new group psi_eq = Delta_h psi - 2 dV.dpsi/V (scale
      exponent and weight default to lam_eq's).  Only the default forms (full Ricci, "lambda" form).
   b. `stationary/model.py`: `stationary=True` gives `AxisymHybridNet` a sixth output psi (odd under
      z -> -z with `--z-reflect`) and `HybridNet` an eighth.  The axisymmetric metric stays untwisted
      (no n x z terms), so its chart has zero rotation flux about the axis.
   c. `stationary/losses.py`: psi is Dirichlet inner data (inner_bc = reference only); outer Robin on
      psi with base 2, order as lambda's, so a rho^-1 (NUT) term is not in the kernel; the scalar Robin
      condition acts on Hansen's potential (1 - V^2 - psi^2)/(4V) (= P for psi = 0);
      `--gauge-source weighted` = Gamma^i = h^ij d_j ln(1 + psi^2/V^2) from the candidate's fields;
      the centre-of-mass flux uses U = ln(V)/2 in the harmonic gauge (the bare D of the note, whose
      volume term is O(J^2)) and G/2 = ln|E|/2 with the weight a in the weighted gauge (conserved).
   d. `stationary/kerr.py`: Kerr in the untwisted harmonic chart w0 (z = u cos th, x + iy = A(u)
      sin th e^{i phi}, A = u cos chi + a sin chi), chart point -> (u, theta) by Newton with an
      implicit-function JVP (derivatives to any order).  `--kerr --kerr-M --kerr-a` (chart units) set
      it as inner data, Robin source and reference, like `--weyl`; the inner sphere must lie outside
      the ergosphere (checked).
   e. `scripts/grade_kerr.py`: chart errors against w0 (harmonic gauge only) and chart-INDEPENDENT
      errors: the network's E gives Boyer-Lindquist r - i a cos th = 2M/(1 - E), and
      e_rr = (Q/Delta) |dr|^2_h - 1, e_cc = Q |d cos th|^2_h - sin^2 th, e_rc, e_pp =
      h(d_phi, d_phi)/(Delta sin^2 th) - 1 vanish for Kerr in any chart (checked: 1e-15 in w0 and in a
      radially bumped chart); plus the conserved surface mass on five spheres.
2. **Verified** (`tests/test_kerr.py`, 8 tests): Kerr (M = 0.5, a = 0.3) solves the stationary system
   in harmonic gauge to 1e-15 at four points; a = 0 is the paper's spherical solution to 1e-16; the
   Ernst potential; the ergosphere check; the network path and the loss (groups pde_psi_eq,
   inner_psi, outer_psi); psi odd with --z-reflect; the exact solution is a zero of every boundary
   term; centre-of-mass flux 0 for Kerr and M k for Kerr translated by k; the weighted gauge source on
   the harmonic chart is O(J^2/rho^5).  The rest of the suite passes except
   `test_laplace_robin.py::test_network_solve_with_an_order_ramp_matches_the_exact_solution`, which
   fails identically without these changes (its last stage ends at 3% of its start loss, the test
   asks for 1%), and `tests/test_pins.py` (1 failure, 6 errors: `Config` rejects the value pins together with the default `pin_h_robin = True`), also identical without these changes.
3. **Runs: recipe phase N** (`Paper/hub_recipe.sh`), M = 1, a = 0.6, inner sphere at rho = 2M (chart
   rho_in = 1, M = 0.5, a = 0.3; V >= 0.31 on it), recipe network (axisymmetric, width 20, 16384 +
   1024 + 1024 points) and the single-run scheme:
   a. `kerr_a06_one`: the Weyl recipe (exact Robin source, rho_out = 10), harmonic gauge.
   b. `kerr_a06_r100_one`: homogeneous Robin conditions (no source), rho_out = 100, harmonic gauge.
   c. `kerr_a06_wgt_one`: b in the weighted gauge; only the gauge differs.  Graded by grade_kerr.py.
   A SMOKE run of the phase passed (pipeline only).
4. **The Sobolev fit, the ceiling** (user, 2026-12-09: fit the exact solution with the network in a high
   enough Sobolev norm and check errors and losses, to compare with the runs).  `scripts/fit_kerr.py`
   takes a run's training flags and fits that network, with no PDE, to Kerr in the dimensionless H^k
   norm sum_m mean |rho^m D^m (F_net - F_Kerr)|^2, F = (h, V, psi), k = 2 by default (every term of
   the second-order equations; k = 3 would also cover the Robin conditions).  500 Adam steps (user),
   then SSBroyden/Wolfe in blocks of 500, the 16384 points redrawn each block, plateau stop on a fixed
   check sample.  Graded with grade_kerr.grade, plus the run's PINN loss on fresh samples.  Recipe
   phase O: fit_kerr_a06 (rho_out 10) and fit_kerr_a06_r100 (rho_out 100, which also serves the
   weighted run: the network and the shell are the same).
   A conditioning remark from the smoke fit: the chart-independent errors map the network's E to
   Boyer-Lindquist (r, cos th) through 2M/(1 - E), and far away 1 - E ~ 2M/r, so a field error dE
   becomes dr ~ r^2 dE / 2M and d(cos th) ~ r^2 dpsi / (2 M a): they amplify errors by ~ (r/M)^2 in
   the far field.  They are the measure to read near the hole; far out the chart errors (harmonic
   runs) and the mass are the cleaner ones.
5. **First result: `kerr_a06_one`** (harmonic gauge, exact Robin source, rho_out 10; Mendieta job
   1193945, commit d012e6a).  Adam 5000 (loss 2.6e-2), then SSBroyden/Wolfe to loss 3.3e-15 in 28564
   iterations (45 min on one A30), stopped by convergence.  scripts/grade_kerr.py (4096 points):
   a. chart errors: rms |dh| 3.5e-9 (max 2.5e-8), rms |dV| 1.6e-9, rms |dpsi| 1.2e-10, flat across the
      shell (dh 5.1e-9, 2.8e-9, 2.7e-9, 2.8e-9 in four log bins);
   b. chart-independent errors: e_rr 5.0e-8, e_cc 6.1e-8, e_rc 4.2e-8, e_pp 2.6e-8 rms, growing from
      1e-8 near the inner sphere to 5e-8 to 1.1e-7 at rho 6-10 (the far-field amplification above);
   c. surface mass M (1 + 3e-9) on all five spheres from rho = 1 to 10.
   e_pp was first defined relative (/ sin^2 theta); that read 6e-6 rms, max 4e-4, all of it on the axis.
   It is now absolute on the sin^2 scale like e_cc.
6. **The H^2 fits** (phase O, job 1193958, 500 Adam + SSBroyden/Wolfe, 16384 points per draw):
   a. `fit_kerr_a06` (rho_out 10, 751 s, 41 blocks): rms |dh| 5.2e-11 (max 3.4e-10), |dV| 3.3e-11,
      |dpsi| 6.1e-11, mass to 4e-10 -- 70x more accurate than kerr_a06_one.  But its PINN loss is
      7.4e-12 against the run's 3.3e-15:
      | term | run | fit |  ricci 1.1e-15 | 1.7e-15;  gauge 8.2e-16 | 8.3e-17;  lam_eq 8.1e-16 | 2.4e-14;
      psi_eq 4.4e-16 | 6.6e-14;  outer h/lam/psi 2-5e-19 | 7e-15/2e-14/4e-14 (weight 100: the fit's loss).
      The run's error sits in directions the loss hardly sees: a 2000x lower loss with a 70x larger
      error.  The fit's loss is the outer Robin terms, third radial derivatives, which H^2 does not
      control: the H^3 fit (job 1194003, runs/fit_kerr_a06_H3) separates "the optimiser found a
      different minimum" from "the objective cannot pin the error below ~1e-9".
   b. `fit_kerr_a06_r100` (rho_out 100): rms |dh| 8.0e-11, |dV| 5.6e-11, |dpsi| 6.7e-11, mass to
      1e-10 - 7e-9; PINN loss 3.4e-10, now from the rho^4-weighted far-field lam_eq (1.0e-10) and psi_eq
      (2.6e-10) terms.
   c. The chart-independent errors of the fits (e_cc, e_rc ~1e-7 at rho_out 10, ~5e-6 at 100) are
      LARGER than the run's although their fields are better: they carry derivatives of psi amplified
      by ~(r/M)^2.  Read them in the near bins (fit: 1.4-3.5e-9 at rho < 1.8).
7. **`kerr_a06_r100_one`** (harmonic, homogeneous Robin, rho_out 100; loss 2.1e-13 after 31750
   SSBroyden iterations, 47 min, plateau stop): rms |dh| 2.2e-8 (max 3.3e-7), |dV| 7.8e-10, |dpsi|
   4.3e-10; dh by bin 4.4e-8 (rho 1-3.2), 4.8e-9, 6.6e-10, 4.7e-10 (32-100); invariants 4e-8 - 1.7e-7
   rms; surface mass M(1 - 1.7e-8) at rho_in, within 1e-9 from rho = 10 out.  Against its H^2 fit:
   280x larger error, 1600x lower PINN loss.
8. **The H^3 fit** (`fit_kerr_a06_H3`, rho_out 10, job 1194003): rms |dh| 2.7e-10, |dV| 6.2e-11, |dpsi|
   1.3e-10, mass to 2e-9; PINN loss 1.0e-12 (H^2: 7.4e-12; the run: 3.3e-15), its outer terms still
   ~1e4x and its lam/psi equations ~10x the run's.  Conclusion: the PINN objective cannot pin the
   error below ~1e-9 here.  Its minimum is a different network, with smaller residuals than networks
   10-70x closer to Kerr; a loss of 1e-15 certifies an error of a few 1e-9.  Open: which directions
   the run's error lies in (mode decomposition against the gauge / near-kernel modes).
9. **`kerr_a06_wgt_one`** (as `kerr_a06_r100_one`, plus `--gauge-source weighted`; only the gauge
   differs).  Loss 1.5e-11 (fresh 1.6-2.1e-11) after 18750 SSBroyden iterations, 29 min, plateau
   stop; the harmonic run reached 2.1e-13.  The chart errors against w0 (rms |dh| 1e-2 near the hole,
   falling ~rho^-2.8 to 1e-6 at rho 30-100) measure the chart difference, not an error: this run is in
   the weighted chart, w0 is the harmonic one.  Chart-independent errors (rms, per bin rho 1-3.2 /
   3.2-10 / 10-32): e_rr 4.1e-7 / 6.4e-8 / 2.6e-8, e_cc 1.1e-6 / 8.4e-7 / 7.0e-7, e_rc 7.4e-7 / 5.0e-7 /
   4.0e-7, e_pp 2.3e-7 / 2.9e-7 / 5.0e-7; the harmonic run: e_rr 7.2e-8, e_cc 9.3e-8, e_rc 7.0e-8,
   e_pp 2.1e-8 in the inner bin.  Surface mass M(1 - 1.4e-7) at rho_in, M(1 + 1e-8) from rho = 3.2 out
   (harmonic: -1.7e-8, 1e-9).  So the weighted gauge is about 10x worse on every measure, with a 70x
   higher loss.  It plateaued earlier; whether a longer or retuned run closes the gap is not tested.
10. **The multipole structure of the error** (`scripts/kerr_error_multipoles.py`, 2026-12-09):
   Legendre coefficients c_l(rho) of the chart errors (dV, dpsi, dh_nn, dh_T; harmonic runs only)
   and of e_rr, e_cc, e_rc, e_pp on 25 chart spheres; then a least-squares fit of (dV, dpsi) on
   rho >= 3.16 to exact linearised modes of the stationary system: E -> (1+c)E (the Killing-vector
   normalisation), psi -> psi + b, d/dM and d/da of Kerr, a z shift, a NUT 1/rho in psi; and of dh to
   eps h_K + beta diag(1,1,-2) (h scaling, a symmetry; constant linear map of the chart, gauge).
   a. Two components everywhere.  Near the hole (rho < ~3) a broadband error, flat in l up to l = 6
      at least, both parities equally (the net has no reflection symmetry), no low-l ordering: the
      network's approximation error, no multipole character.  Further out, smooth low-l curves.
   b. `kerr_a06_one` (rho_out 10, exact Robin source): beyond rho 3.16 the modes explain 94% of the
      scalar error (rms 1.4-1.7e-9 -> 0.7-1.2e-10) and 80% of dh.  c = 3.1e-9 (V_inf = 1 + 3e-9),
      dM/M = 2.7e-9, da/a = -3.9e-9, b = 1.6e-10, NUT -2.7e-10, eps = 1.6e-9, beta = -6e-10; the
      combination nearly vanishes on rho_in (inner Dirichlet).  The surface-mass error +3.3e-9 =
      dM/M + eps/2.  So this run's error beyond the hole is almost entirely exact symmetry / family
      modes, which cost nothing in the equations and are held only by the outer Robin terms (order
      2, at rho_out = 10): the near-kernel directions asked for in item 8.
   c. `kerr_a06_r100_one` (rho_out 100): the same modes are 10x smaller (c = 1.8e-10, dM/M 2e-10),
      explain 80-90% of the scalar error on rho > 10 (1.2e-10 -> 1-3e-11), but the error is
      dominated by the broadband near-hole part (scalars 2.5e-9, dh 3.4e-8 on rho < 3.16), which no
      mode explains.  The near-hole dh is geometric, not gauge: e_* there are of the same size.
   d. The invariant errors rise toward rho_out in every run, all l: the (r/M)^2 conditioning of
      r, c = Re, -Im 2M/(1-E) / a, not an error growing outward.
   e. `kerr_a06_wgt_one`: only e_* (no chart): broadband as well, 10x the harmonic run's; the mode
      fit needs the weighted Kerr chart and was not done.

## Manko-Novikov as an exact test, and the 4-D geometry of the stationary runs (2026-12-09)

1. **Manko-Novikov** (`stationary/manko_novikov.py`): Kerr plus an extra mass quadrupole (the l = 2
   member), the rotating analogue of the Weyl distorted solutions.  Ernst potential
   E = e^{2 chi}(X - Y)/(X + Y) in prolate coordinates, chi = beta P2/R^3 (formulas from the
   literature, quoted from memory and therefore checked, not trusted).  In Weyl-Papapetrou form
   h = e^{2 gamma}(drho^2 + dz^2) + rho^2 dphi^2 -- the Weyl form -- so the Weyl chart and the
   cylindrical gauge source carry over unchanged; V = Re E, psi = Im E.  gamma by quadrature of
   Ernst's first-order equations along the RADIAL ray from infinity (a z = const path, as in
   weyl.k_of, lost 1e-2 next to the axis: its integrand has structure on the scale of rho_c).
2. **Checks** (`scripts/check_manko_novikov.py`, M 0.5, a 0.3, beta 1, shell 1-10): Ernst equation
   3e-14 relative; beta = 0 is Kerr to 1e-16; grad gamma against the first-order equations 1e-16,
   gamma = 0 on the axis; **the code's residual system on the exact fields (WP chart + cylindrical
   source) 5e-15** (harmonic gauge instead: 0.16, as it must); min V on rho_in 0.34 (outside the
   ergoregion); surface mass 0.5 to 12 digits on every sphere; axis moments M = 0.5, J = 0.15,
   M2 = -0.109 = Kerr's -0.045 plus exactly -beta k^3 = -0.064 (k = 0.4 the rod half-length).
   Not computed: the region where g_phiphi < 0 (CTCs) -- it lies near the horizon for MN.
3. **Training**: `--mn-beta B` (implies `--kerr`; --kerr-M, --kerr-a give the Kerr part; gauge
   defaults to cylindrical; gamma quadrature 64 nodes, `mn_n_quad`).  Local smoke (30 Adam steps)
   runs end to end.  Recipe phase Q (`mn_b1`, the kerr_a06 settings) -- not yet run.
4. **4-D geometry of a stationary solution** (`stationary/geometry_stationary.py`,
   `scripts/geometry_stationary_runs.py`): geometry_invariants builds only the static completion;
   the stationary one needs omega = W dphi in g = -V(dt + omega)^2 + h/V.  grad W is local,
   -(s/V^2) sqrt(det h) (k x h^-1 grad psi) with k = d_phi, s = -1 for this code's orientation; W
   itself is integrated along the meridian from the north axis (W = 0 there), so it never leaves
   the shell; W at the south axis is the NUT charge (a solution check on every sphere).  W has a
   custom JVP (value by quadrature, derivatives local).  The curvature uses the Levi-Civita TENSOR
   (sqrt(-g), raised pair) -- geometry_invariants contracts the bare symbol, valid only in an
   orthonormal frame.  Validated on exact Kerr: W to 1e-12, K and the Pontryagin density P against
   48 M^2 (r + i a cos)^-6 to 1e-10, |Ric^(4)| 1e-15, S = 1 to 1e-15, no NUT (`--check`, tests).
5. **The Kerr runs through it** (888-point log-radius half-plane; errors at the network's own BL
   point, so chart free; median / inner-quarter median):

   | | `kerr_a06_one` | `kerr_a06_r100_one` | `kerr_a06_wgt_one` |
   |---|---|---|---|
   | abs(K/K_Kerr - 1) | 6.3e-8 / 6.3e-8 | 4.4e-8 / 2.1e-7 | 1.2e-7 / 2.3e-6 |
   | abs(P - P_Kerr)/abs(K + iP) | 1.3e-8 / 3.6e-8 | 4.8e-9 / 8.1e-8 | 6.0e-8 / 9.9e-7 |
   | frame dragging W/sin^2 | 3.6e-8 / 9.3e-9 | 7.9e-8 / 6.2e-8 | 1.3e-6 / 7.0e-7 |
   | abs(Ric^(4))/sqrt K | 8.3e-9 / 5.5e-8 | 1.1e-8 / 2.1e-7 | 8.9e-8 / 2.1e-6 |
   | abs(S - 1) | 3e-15 / 1e-14 | 3e-15 / 9e-14 | 3e-14 / 9e-12 |
   | NUT W(r, pi) | ~1e-9 | ~1e-9 | ~2e-8 |

   a. The curvature errors agree with the invariant metric errors of grade_kerr (few 1e-8, the
      weighted run 10x worse near the hole), from an independent route (4-D curvature of the rebuilt
      metric vs Kerr at the network's BL point).
   b. abs(S - 1) is NOT an error measure here: S - 1 is second order in a perturbation of a type-D
      metric, so 1e-8 errors give 1e-15.  For Manko-Novikov (type I) it is O(0.1) near the hole.
   c. The W comparison is ill-conditioned next to the axis far out (sin^2 from the network's c,
      whose error is amplified ~(r/M)^2): its max (up to 5) sits there; medians are meaningful.
   d. Exact Manko-Novikov through the same tool (`--exact-mn`, `runs/_mn_exact`): abs(K/K_Kerr - 1)
      up to 0.7 near the hole, abs(S - 1) up to 0.24, abs(Ric^(4))/sqrt K 2e-15 median (rebuilt metric
      vacuum): the test differs from Kerr at O(1) near the hole.

## `kerr_a06_r100_src_one`: Kerr, rho_out 100 WITH the exact Robin source (2026-12-09, phase P, job 1194266)

1. `kerr_a06_r100_src_one`: only the source differs from `kerr_a06_r100_one`.  Loss 7.0e-13 (fresh
   7.4e-13) after 18500 SSBroyden iterations (28 min, plateau stop; the run without the source went on
   to 31750 and 2.1e-13).  rms |dh| 5.9e-8 (max 1.4e-6), |dV| 2.3e-9, |dpsi| 1.8e-9; dh by bin 1.2e-7
   (rho 1-3.2), 6.0e-9, 4.4e-10, 1.7e-10; invariants in the inner bin 1.9e-7 / 3.2e-7 / 2.1e-7 /
   5.7e-8; surface mass M(1 - 2.5e-8) at rho_in, M(1 - 5e-9) from rho = 10 out; curvature
   |K/K_Kerr - 1| median 2.8e-8 (inner quarter 5.0e-7), Ricci^(4)/sqrt K 2.3e-8, NUT ~5e-9.
2. So the exact source does not help at rho_out = 100: D is 2-3x WORSE than the homogeneous run, not
   better.  The 6x between `kerr_a06_one` (rho_out 10) and `kerr_a06_r100_one` is therefore the
   shell: the same 2306-parameter network resolving two decades instead of one, with the error
   concentrated near the hole.  The symmetry modes are small here (scale ~1e-12, dM/M -4e-9) and
   explain 57% of the scalar error beyond rho 3.16; the near-hole error is broadband.
3. Paper: row D of the Kerr table and the sentence after it.
4. Manko-Novikov probe (job 1194280, short): runs clean, loss falling as for Kerr, but ~0.6 s per Adam
   step (10x Kerr: the gamma quadrature in the exact boundary data, evaluated at every step).  Full
   run queued as job 1194291 (recipe_Q, multi, 36 h limit, started clean after the probe).

## How the runs stopped: `kerr_a06_one` ended on the absolute gradient test (2026-12-09)

1. The quasi-Newton phase has three stops: the plateau rule (best fixed-sample loss fell by less than
   10% over 16 blocks = 4000 iterations), the cap (40000), and the optimiser's own test
   `|grad|_2 <= qn_gtol` (`Config.qn_gtol = 1e-9`, `Jax/Crunch/Optimizers/minimize_backtracking.py`),
   which is ABSOLUTE.  The curvature guards are relative already (`scale_invariant=1` in the `[qn]`
   banner: `y.s <= 1e-14 |s||y|`), so the gradient test is the only absolute threshold left.
2. Tally of the `[qn] SSBroyden: ... stop=` lines of the Mendieta logs (`logs/slurm_recipe_*.out`):
   6 plateau, 4 cap (the old 10000-iteration stages), 1 converged.  The one is `kerr_a06_one` (Kerr a = 0.6 M, rho_out 10, exact Robin source, harmonic gauge):
   `status 0, converged=True, stop=converged` after 28564 iterations at loss 3.34e-15.  `kerr_a06_r100_one`, `kerr_a06_wgt_one`
   and `kerr_a06_r100_src_one`
   (losses 2e-13, 1.5e-11, 7e-13) stopped on the plateau rule.
3. `kerr_a06_one`'s fixed-sample history before the stop: 4.10e-15, 3.76e-15, 3.41e-15 (falling ~9% per block
   of 250), then 3.35e-15 flat for four blocks.  So the loss had flattened for 1000 iterations, which is
   not the 4000 the plateau rule asks for: the run may or may not have been cut short.
4. Test, recipe phase R (job 1194300): `kerr_a06_gtol0` = `kerr_a06` with `--qn-gtol 0`; only the
   gradient tolerance differs.  Graded by grade_kerr.py and kerr_error_multipoles.py like `kerr_a06_one`.
   Result: item 6.
5. **Decision (user, 2026-12-09): the gradient test is off in the recipe and by default.**
   `Config.qn_gtol = 0.0` (`stationary/problem.py`), and `--qn-gtol 0` is written out in the recipe's
   `ONE` and `SSB` settings (`Paper/hub_recipe.sh`).  Only the plateau rule and the iteration cap stop a
   quasi-Newton phase.  Runs made before this date had the test at 1e-9; of the logged ones only
   `kerr_a06_one` stopped on it, so the others are unaffected.  Tests test_qn_phase, test_qn_merged,
   test_qn_stall, test_pipeline pass (48).  The Manko-Novikov run was restarted in the new recipe
   (it was 25 minutes into its Adam phase).
6. **Result of phase R** (job 1194300, 68 min).  `kerr_a06_gtol0_one` stopped on the plateau rule after
   33750 SSBroyden iterations (best fixed-sample loss 3.20e-15 -> 2.90e-15 over the last 4000), loss
   2.82e-15, fresh/training 1.02.
   | | `kerr_a06_one` (gradient test 1e-9) | `kerr_a06_gtol0_one` (test off) |
   | Adam steps (plateau rule, 30% over 1000) | 5000 (never fired) | 1400 (fired) |
   | SSBroyden iterations, stop | 28564, gradient test | 33750, plateau rule |
   | loss | 3.34e-15 | 2.82e-15 |
   | rms dh / dV / dpsi (harmonic chart) | 3.5e-9 / 1.6e-9 / 1.2e-10 | 2.5e-9 / 7.4e-10 / 2.3e-10 |
   | invariants rms e_rr, e_cc, e_rc, e_pp | 5.0e-8, 6.1e-8, 4.1e-8, 2.6e-8 | 2.4e-8, 9.0e-8, 8.9e-8, 5.0e-8 |
   | surface mass / M - 1 (rho 1 ... 10) | 1.6e-9 ... 3.6e-9 | 8e-10 ... 1.7e-9 |
   | modes: scale, dM, da, z-shift, NUT, eps | 3.1e-9, 1.4e-9, -1.2e-9, -1.9e-10, -2.7e-10, 1.6e-9 | 1.2e-9, 3.9e-10, 2.9e-9, 5.9e-9, 5.7e-10, 3.5e-10 |
   | fraction of the error beyond rho 3.16 NOT in the modes (scalars / h) | 0.06 / 0.20 | 0.27 / 0.74 |
   a. **Not a clean one-flag comparison.**  The two runs were on different nodes (ivb13, ivb14) and
      are not bit-reproducible: their Adam losses differ by step 1000 (7.29e-1 against 7.09e-1), and
      the Adam plateau rule fired at 1400 in the new run and never in the old one (seed 1,
      `kerr_a06_s1`, fired at 4800).  So the Adam phase differs too.
   b. Reading: with the test off the run goes on to the plateau rule and ends 16% lower in loss.  The
      errors are at the same level, some lower (dh, dV, mass, e_rr), some higher (dpsi, e_cc, e_rc,
      e_pp): the gradient test did not cost accuracy that can be told apart from the difference
      between two training paths.  Keeping it off removes an arbitrary absolute threshold; that is
      the whole argument for it.
   c. **The symmetry-mode amplitudes are set by the path**: between these two runs of the same
      problem and seed they change size and sign (da -1.2e-9 -> +2.9e-9, z-shift -1.9e-10 -> 5.9e-9,
      scale 3.1e-9 -> 1.2e-9), all at the 1e-9 level.  `kerr_a06_s1` (phase T) adds a third sample.
   d. The Adam plateau rule is fragile (1400, 4800 or never on the same problem); the end result did
      not depend on it here.

## Residual-weighted resampling, the resampling interval, a second seed (2026-12-09, phases S and T)

1. **`--rar-frac f`** (`Config.rar_frac`, default 0 = off; `--rar-pool`, default 4).  At every redraw
   after the first, in both phases, a fraction `f` of the collocation points is not drawn from the base
   radial distribution but selected from a pool of `rar_pool` times as many base-distributed points,
   without replacement, with probability proportional to `d/<d> + 1`.  `d` is the point's own
   contribution to the interior loss at the current parameters (`losses.pde_point_density`: the sum
   over the equation groups of weight x mean over components of the rho-scaled residual squared, so
   its mean over a sample is the interior part of the loss), `<d>` its mean over the pool.  No
   importance weights.  The boundary samples, the plateau rule's fixed sample and the fresh-sample
   check are untouched (base distribution), so losses stay comparable between runs.
   `train.residual_weighted_batch`; the `[resample N]` line reports the number selected, their mean
   density over the pool's, and the median radius of the selected points against the pool's.
   `tests/test_rar.py` (4): off = `make_batch` bit for bit; mean(d) = interior loss to 1e-12; the
   selection keeps the count, the base part and the boundaries, stays in the shell, is without
   replacement and concentrates (constant density gives a factor of exactly 1); a zero or NaN density
   falls back to a uniform choice from the pool.
2. **The quasi-Newton phase draws once per block**, so `--resample-every 100` needs `--qn-block 100`
   (and `--plateau-window 40` to keep the plateau rule at 4000 iterations).
3. **Phase S**, on `kerr_a06_r100` (Kerr a = 0.6 M, rho_out 100, homogeneous Robin condition, harmonic
   gauge, CoM spheres 1, 1.5, 3, 10, 30, 100; width 20, 16384 points, log-uniform in rho, redrawn every
   500, blocks of 250; its error is broadband and sits at rho < 3):
   a. `kerr_a06_r100_rar_one`: `--rar-frac 0.5`;
   b. `kerr_a06_r100_rs100_one`: `--resample-every 100 --qn-block 100 --plateau-window 40`;
   c. `kerr_a06_r100_rar_rs100_one`: both.
   Question for b and c: is the shorter interval more efficient (fixed-sample loss against iterations,
   wall time of the `[qn]` line, errors of grade_kerr.py)?  Results: a in item 6; b, c pending.
4. **Phase T**: `kerr_a06_s1_one` = `kerr_a06` with `--seed 1`, against `kerr_a06_gtol0_one` (seed 0,
   same recipe).  Are the amplitudes of the symmetry modes of the error (kerr_error_multipoles.py:
   scale, shift, dM, da, NUT, scaling of h) set by the training path?  Result: item 5.
5. **Result of phase T: the seed changes the result by an order of magnitude in loss.**
   `kerr_a06_s1_one` (job 1194311): Adam 4800 (plateau rule), SSBroyden 15000, stopped by the plateau
   rule (best fixed-sample loss 4.12e-14 -> 3.82e-14 over the last 4000), loss 3.70e-14, fresh/training
   1.00.  Three runs of the same problem (Kerr a/M 0.6, rho_out 10, exact Robin source, harmonic gauge):
   | | `kerr_a06_one` (seed 0, gradient test) | `kerr_a06_gtol0_one` (seed 0) | `kerr_a06_s1_one` (seed 1) |
   | SSBroyden iterations | 28564 | 33750 | 15000 |
   | loss | 3.34e-15 | 2.82e-15 | 3.70e-14 |
   | rms dh / dV / dpsi | 3.5e-9 / 1.6e-9 / 1.2e-10 | 2.5e-9 / 7.4e-10 / 2.3e-10 | 1.34e-8 / 2.0e-9 / 1.25e-9 |
   | rms dh / sqrt(loss) | 0.061 | 0.047 | 0.070 |
   | surface mass / M - 1 | +1.6e-9 ... +3.6e-9 | +0.8e-9 ... +1.7e-9 | -2.8e-9 ... -4.9e-9 |
   | scale, shift, dM, da, z-shift, NUT | 3.1e-9, 1.6e-10, 1.4e-9, -1.2e-9, -1.9e-10, -2.7e-10 | 1.2e-9, -3.3e-10, 3.9e-10, 2.9e-9, 5.9e-9, 5.7e-10 | -4.0e-9, -2.2e-9, -2.5e-9, -6.9e-9, 1.8e-8, 3.8e-9 |
   a. Seed 1 stalls 13x higher in loss and 5x higher in the error of h; the error still follows
      0.05-0.07 sqrt(loss).
   b. **Consequence for every comparison made so far with one run per configuration**: a difference
      of less than about 5x in error, or 13x in loss, is inside the spread between seeds.  In
      particular "the exact outer source does not help at rho_out 100" (`kerr_a06_r100_src_one` 2-3x
      worse than `kerr_a06_r100_one`) is NOT established by those two runs; nor is any ordering
      below.  Comparisons need several seeds, or the best of a fixed list of seeds per configuration.
   c. The mode amplitudes differ in sign and size in all three runs (1e-10 to 2e-8): set by the path.
6. **Result of phase S, a: `kerr_a06_r100_rar_one`** (half of every redraw residual-selected, every
   500), against `kerr_a06_r100_one` (same, base draw only):
   | | `kerr_a06_r100_one` | `kerr_a06_r100_rar_one` |
   | Adam + SSBroyden iterations, QN wall time | 3800 + 31750, 2830 s | 4000 + 25750, 2347 s |
   | loss on base-distributed points | 2.1e-13 | 1.69e-13 (training sample: 2.14e-13; fresh/training 0.79) |
   | rms dh (max) / dV / dpsi | 2.2e-8 (3.3e-7) / 7.8e-10 / 4.3e-10 | 1.68e-8 (2.5e-7) / 6.4e-10 / 5.8e-10 |
   | rms dh by bin (1-3.2, 3.2-10, 10-32, 32-100) | 4.4e-8, 4.8e-9, 6.6e-10, 4.7e-10 | 3.3e-8, 4.0e-9, 4.1e-10, 1.8e-10 |
   | surface mass / M - 1 at rho_in | -1.7e-8 | -4.0e-9 |
   a. 20-25% lower loss and error in 19% fewer iterations: in the right direction and far inside the
      seed spread of item 5, so not a result yet.
   b. Why the effect is small: the selected points carry only 1.6-1.8x the pool's mean residual density
      and sit at a median rho of 7 against 10.  With the rho^4 weights the residual density is nearly
      flat over the shell; there is no localised feature for the selection to find.

## The difference between two runs as an error estimate (2026-12-09, `scripts/run_difference.py`)

1. Two networks trained on the same problem at N and 2N points (or widths w and 2w) differ by
   d = |u_N - u_2N|; |d - e_N| <= e_2N, so d estimates the coarser run's error without any reference,
   provided the finer run is clearly better and the two do not share an error.
   `scripts/run_difference.py <coarse> <fine>` measures d as the runs are graded (the 4096 points and
   norms of `specref.compare`) and sets it beside each run's `grade_rotated_final.json`.
2. Tested on the four off-axis quadrupole runs of phases B and G (S2 = -1/12, 3-D hybrid network, old
   `chain` scheme), whose errors against the spectral reference (`specref_nonlinear_fine`) are known.
   d / e_coarse over the shell, metric h / lambda:
   | coarse -> fine | rms d_h | e_h coarse | e_h fine | d_h/e_h | d_lam/e_lam |
   | `qp_rot3_w4` (w 20, 16384) -> `rp_w20_n32768_w4` (w 20, 32768) | 1.42e-3 | 1.19e-3 | 8.2e-4 | 1.19 | 1.39 |
   | `rp_w40_n16384_w4` (w 40, 16384) -> `qp_rot4_n32768_w4` (w 40, 32768) | 6.6e-4 | 7.2e-4 | 2.6e-4 | 0.91 | 1.06 |
   | `qp_rot3_w4` (w 20, 16384) -> `rp_w40_n16384_w4` (w 40, 16384) | 8.7e-4 | 1.19e-3 | 7.2e-4 | 0.73 | 1.41 |
   | `rp_w20_n32768_w4` (w 20, 32768) -> `qp_rot4_n32768_w4` (w 40, 32768) | 8.5e-4 | 8.2e-4 | 2.6e-4 | 1.05 | 0.94 |
   The same ratios hold region by region (rho 1-3, 3-10, 10-30: 0.72-1.19 for h, 0.93-1.42 for lambda;
   30-100: 0.86-1.37 and 1.01-1.98).
3. Reading: the difference reproduces the coarser run's error to within about 40% in every region, and
   to 5% where the finer run is three times better (the last row), as the triangle inequality says.
   Where the refinement gains little (first and third rows: e_fine/e_coarse 0.6-0.7, and lambda got
   WORSE) the estimate is off by 20-40% but still the right size.  It is an estimate from the network
   alone; it cannot see an error common to both runs.

## A second stage on `kerr_a06_r100_one` (2026-12-09, phases U, V, W, d)

1. **Why again.**  The October trial (`hub_stage.sh`: rotated Weyl, 3-D `StagedNet`, 8192 points,
   random last layer) overfitted, fresh/training loss 95 to 2e5 (README).  Three things differ now: the
   correction stage gets twice the first stage's points, the first stage had stalled on the plateau
   rule, and the correction starts exactly at the first stage (last layer zero).
2. **`model.StagedCorrection`** for the axisymmetric network, static or stationary:
   `h = h_0 + eps (h_c - delta)`, `V = V_0 exp(eps u_c)`, `psi = psi_0 + eps psi_c`, the correction a
   second AxisymHybridNet (so it has the first stage's axisymmetry, parities and features), built
   with `out_std = 0`, `raw_lam` (it hands over `u_c`; exp followed by log overflowed when the line
   search tried a large step) and `first_scale` (`--stage-first-scale`: first-layer weights times 3).
   `tests/test_staged_axisym.py` (4): starts bit-for-bit at the first stage; only the correction is
   trained and the loss has a gradient in it; a nonzero correction enters as the formula says; a staged
   run is rebuilt from its config, also with its base under `runs/_remote/`.
3. **The runs** (base `kerr_a06_r100_one`: Kerr a = 0.6 M, rho_out 100, homogeneous Robin, harmonic
   gauge, width 20, 16384 points; loss 2.1e-13, rms |dh| 2.2e-8, broadband error at rho < 3).  Both:
   eps 1e-8, correction width 40 depth 6 (8606 parameters, 0.55 GB inverse Hessian), first-layer
   scale 3, 32768 + 2048 + 2048 points, no Adam, SSBroyden/Wolfe up to 40000 with the plateau rule.
   a. `kerr_a06_r100_st2` (phase U): the recipe's sampling (log-uniform, redrawn every 500);
   b. `kerr_a06_r100_st2_rar` (phase V): `--rar-frac 0.5`, redrawn every 100 (blocks 100, window 40).
   c. `kerr_a06_r100_st2_rnd` (phase W, the control the user asked for): as a, with the correction's
      last layer random (`--stage-out-std 1e-2`, the October start) instead of zero.  The zero start is
      prescribed in the literature without a comparison; this measures it.
4. **Local check on the real first stage** (4096 points, 150 iterations, CPU): starts at 2.16e-13,
   the first stage's loss, and falls to 2.08e-13 with every update accepted.  The slow start is the
   zero last layer.  (The recipe's smoke mode stages on an UNTRAINED base, loss 55, where a correction
   of scale 1e-8 cannot move: it checks the pipeline only.)
   Probe on Mendieta (job 1194319, short, the full settings): 1.1 GiB of GPU memory, about 0.7 s
   per iteration, loss 2.16e-13 -> 1.74e-13 in the first 1000 iterations, every update accepted.
   Full runs: jobs 1194366 (U), 1194367 (V), started clean.
5. To read first when they finish: the fixed-sample loss after 2000 iterations against its start, the
   fresh/training ratio, then grade_kerr.py and the mode fit.  A second stage lowers the loss, so it
   should act on the broadband near-hole error and not on the symmetry-mode part.
6. **`kerr_a06_r100_st2` (job 1194366, old block rule): the second stage works.**
   Loss 2.16e-13 -> 5.8e-14 at 2000 iterations (0.27 of the start) -> 5.0e-16 at 5750; stopped by the
   plateau rule at 10000 (3220 s), best fixed-sample loss 5.3e-16, a factor 400 below the first
   stage.  Fresh/training 1.11 (five samples 4.6e-16 to 1.0e-15): no overfitting.
   | | `kerr_a06_r100_one` (first stage) | `kerr_a06_r100_st2` | factor |
   |---|---|---|---|
   | loss (fresh) | 2.24e-13 | 6.75e-16 | 330 |
   | rms dh (max) | 2.23e-8 (3.3e-7) | 4.35e-9 (1.7e-7) | 5.1 |
   | rms dV, dpsi | 7.8e-10, 4.3e-10 | 6.3e-11, 7.5e-11 | 12, 5.7 |
   | dh, rho 1-3.16 / 3.16-10 / 10-31.6 / 31.6-100 | 4.4e-8 / 4.8e-9 / 6.6e-10 / 4.7e-10 | 8.7e-9 / 1.2e-10 / 1.2e-11 / 1.1e-11 | 5 / 41 / 58 / 44 |
   | invariants e_rr, e_cc, e_rc, e_pp (rms) | 4.3e-8, 1.7e-7, 1.6e-7, 7.1e-8 | 3.8e-9, 4.9e-8, 4.1e-8, 4.7e-8 | 11, 3.4, 3.8, 1.5 |
   | surface mass / M - 1 at rho = 1, 3.16, 10, 31.6, 100 | -1.7e-8, -4.0e-9, +7.0e-10, +3.1e-10, -1.8e-10 | -2.9e-10, +2.4e-11, +4.7e-11, +3.7e-11, +3.5e-11 | 57, 170, 15, 8, 5 |
   The error fell by sqrt(330) = 18 or more outside rho = 3.16 and by 5 next to the hole, where what
   is left is still broadband (mode fit of dh leaves 0.98).  Mode fit of (dV, dpsi): mass +3.8e-11,
   spin +2.2e-10, z-shift -4.1e-10, NUT +2.7e-10, leaving 0.20 of the rms on rho >= 3.16: the
   symmetry-mode part fell too, by 10 to 40.
   **Where it stopped.**  The loss fell by 1.2 to 1.5 per block up to block 23 (5.03e-16).  Block 24, a
   redraw block, ended at 5.05e-16: the inverse Hessian was dropped (the section "The inverse Hessian
   was dropped at the redraws").  From block 25 on the line-search statistics change (unit steps
   accepted in 90 to 140 of 250 iterations, none before) and the loss stays at 5 to 6e-16 for the 4000
   iterations the plateau rule needs.  `kerr_a06_r100_st2_hfix` (phase d) repeats the run with
   `--qn-like-for-like`.
7. **`kerr_a06_r100_st2_rar`, first attempt** (job 1194367; kept as `runs/kerr_a06_r100_st2_rar_nan900`):
   training loss 3.6e-13 -> 3.3e-13 in 900 iterations (fresh 1.9e-13: the selected half carries 2.4x
   the pool's residual density), then a non-finite block at iteration 900, retried twice on the SAME
   sample and stopped as stalled.  Graded where it stood, it is the first stage (rms dh 2.2e-8).
   The cause of the non-finite value is not known; the retry now draws another sample and dumps the
   failing point.  Rerun: job 1194384, with `--qn-like-for-like`.
8. **`kerr_a06_r100_st2_rnd`** (random last layer, standard deviation 1e-2; job 1194370, old rule):
   starts at 1.19e-11, 50 times above the first stage, and is level with the zero start by
   iteration 1000 (1.6e-13, 4.1e-14, 7.1e-15, 7.3e-16 at 1000, 2000, 3000, 6000 against 1.7e-13,
   5.8e-14, 1.1e-14, 5.0e-16).  It too lost its inverse Hessian first at block 24 and stayed there;
   plateau stop at 10000 (3844 s), loss 7.8e-16 (best fixed-sample 6.9e-16), fresh/training 1.30.
   rms dh 5.6e-9 (max 2.0e-7), dV 5.5e-11, dpsi 1.05e-10; dh by region 1.1e-8 / 1.1e-10 / 5.7e-12 /
   3.6e-12; surface mass +7.0e-10 at rho = 1, +6 to 7e-11 outside; mode fit mass +5.1e-11, spin
   +6.6e-10, z-shift -3.1e-10, NUT +3.9e-10.
   **Zero or random start:** the same within what one run of each can show (loss 6.1e-16 against
   7.8e-16, rms dh 4.4e-9 against 5.6e-9, both ended by the same event at the same block).  The zero
   start has no measured advantage here; it costs nothing either.
9. **`kerr_a06_r100_st2_rar`, second attempt (job 1194384): Kerr to 2.5e-11.**  As item 3b
   (`--rar-frac 0.5`, redrawn every 100, blocks of 100) with `--qn-like-for-like`.  No non-finite
   block.  Plateau stop at 24900 iterations (8623 s); loss 2.2e-13 -> 1.6e-19, best fixed-sample
   1.1e-19; five fresh samples 1.1 to 1.7e-19, fresh/training 0.82: not overfitted.
   | | `kerr_a06_r100_one` (first stage) | `kerr_a06_r100_st2` | `kerr_a06_r100_st2_rar` | factor on the first stage |
   |---|---|---|---|---|
   | loss (fresh) | 2.24e-13 | 6.75e-16 | 1.29e-19 | 1.7e6 |
   | rms dh (max) | 2.23e-8 (3.3e-7) | 4.35e-9 (1.7e-7) | 2.49e-11 (6.1e-10) | 900 |
   | rms dV, dpsi | 7.8e-10, 4.3e-10 | 6.3e-11, 7.5e-11 | 3.5e-12, 3.9e-13 | 225, 1100 |
   | dh, rho 1-3.16 / 3.16-10 / 10-31.6 / 31.6-100 | 4.4e-8 / 4.8e-9 / 6.6e-10 / 4.7e-10 | 8.7e-9 / 1.2e-10 / 1.2e-11 / 1.1e-11 | 5.0e-11 / 1.1e-12 / 5.9e-13 / 6.1e-13 | 890 / 4500 / 1100 / 760 |
   | invariants e_rr, e_cc, e_rc, e_pp (rms) | 4.3e-8, 1.7e-7, 1.6e-7, 7.1e-8 | 3.8e-9, 4.9e-8, 4.1e-8, 4.7e-8 | 6.1e-10, 1.8e-8, 1.6e-8, 8.0e-9 | 71, 9, 10, 9 |
   | surface mass / M - 1 at rho = 1; outside | -1.7e-8; -4.0e-9 to +7e-10 | -2.9e-10; +2 to 5e-11 | -1.1e-13; -5.5 to -5.9e-12 | 1.6e5; ~100 |
   a. sqrt of the loss ratio is 1300 and the errors fell by 900 (dh) and 1100 (dpsi): error ~
      sqrt(loss) holds over six decades of loss.
   b. This time the near-hole region followed (5.0e-11, a factor 890), unlike `kerr_a06_r100_st2`
      (factor 5): the residual-selected half of the points sits at median rho 5.7 against 10.
   c. What is left in (dV, dpsi) outside rho = 3.16 is the symmetry modes (fit leaves 0.10):
      Ernst scale -4.6e-12 and mass -2.7e-12, i.e. a constant dV ~ 3 to 4e-12 at every radius.
   d. The chart-independent errors fell least (to 1e-10 inside rho = 10, but 3e-8 in rho > 31.6).
      Checked (`grade_kerr.py <run> --floor`, author's question): it is neither the grading nor a
      derivative.  (i) Exact Kerr through the grading gives 1e-15 to 1e-14 in every region, so the
      grading's own floor is seven decades lower (these four quantities use FIRST derivatives only,
      of the Boyer-Lindquist r and cos(theta) rebuilt from the Ernst potential).  (ii) Exact Kerr
      with V and psi shifted by CONSTANTS equal to the run's rms dV and dpsi of each region -- no
      derivative error at all -- gives, in rho > 31.6, e_rr 1.1e-9, e_cc 9.5e-9, e_rc 1.6e-8, e_pp
      9.4e-9 against the run's 1.15e-9, 3.6e-8, 3.1e-8, 1.6e-8 (and 3.3e-10, 5.6e-10, 5.9e-10,
      3.8e-10 against 3.6e-10, 1.6e-9, 1.1e-9, 6.2e-10 in 10 < rho < 31.6).  So the outer value is
      the field error divided by the size of the field: r and cos(theta) come from 1 - V ~ 2M/rho
      = 1e-2 and psi ~ 2 M a cos(theta)/rho^2 = 3e-5 at rho = 100, and 4e-12 in V, 5e-13 in psi are
      4e-10 and 2e-8 of those.  e_rr is explained entirely; the others within 2 to 4, the rest
      being the radial variation of dpsi.  The far-zone "invariant error" of every Kerr table is
      therefore a RELATIVE error of the twist potential, not a curvature error.
   e. From iteration ~20000 the loss stays at 1.6 to 2.1e-19 with 3 to 4 curvature pairs refused per
      block and no unit step: the stuck signature of the block-rule section, or the floor of double
      precision for this loss -- not distinguished.
   f. Three things differ from `kerr_a06_r100_st2` (block rule, residual selection, redraw interval);
      item 10 isolates the first.
10. **`kerr_a06_r100_st2_hfix` (job 1194531): the block rule alone, in the second stage.**
   `kerr_a06_r100_st2` with `--qn-like-for-like`, nothing else changed.
   | | `kerr_a06_r100_st2` (recipe's rule) | `kerr_a06_r100_st2_hfix` | `kerr_a06_r100_st2_rar` (+ residual selection, redrawn every 100) |
   |---|---|---|---|
   | stop | plateau, 10000 | plateau, 14250 (4759 s) | plateau, 24900 |
   | training loss | 6.1e-16 | 1.6e-17 | 1.6e-19 |
   | five fresh samples | 4.6e-16 to 1.0e-15 | 1.7e-17 to 2.7e-16 | 1.1 to 1.7e-19 |
   | fresh/training | 1.11 | 6.2 | 0.82 |
   | rms dh (max) | 4.35e-9 (1.7e-7) | 2.38e-10 (6.9e-9) | 2.49e-11 (6.1e-10) |
   | rms dV, dpsi | 6.3e-11, 7.5e-11 | 5.1e-12, 3.9e-12 | 3.5e-12, 3.9e-13 |
   | dh by region | 8.7e-9 / 1.2e-10 / 1.2e-11 / 1.1e-11 | 4.7e-10 / 1.3e-11 / 1.5e-12 / 1.6e-12 | 5.0e-11 / 1.1e-12 / 5.9e-13 / 6.1e-13 |
   | surface mass / M - 1 at rho = 1 | -2.9e-10 | +9.9e-11 | -1.1e-13 |
   a. The block rule alone: 18 times lower in dh, 12 to 19 in dV and dpsi.  In the second stage the
      restarts on sampling noise were what stopped `kerr_a06_r100_st2`.
   b. But at this level the recipe's sampling no longer represents the loss: after reaching 1.5e-17
      (block 41) a redraw gave 8.9e-16, sixty times more, on the same parameters, and two of the five
      fresh samples are 10 times the others.  The residual has become concentrated where 32768
      log-uniform points seldom fall.  The run recovered to 1.6e-17 in 14 blocks and was then
      stopped by the plateau rule (no new best fixed-sample loss within 16 blocks) while still
      falling by 15% per block: the excursion ended it, not a plateau.
   c. Residual selection with a redraw every 100 (`kerr_a06_r100_st2_rar`) has none of this (fresh
      samples within 50% of each other) and goes another factor 10 in dh, 100 in loss.
   d. dV is the same in the last two (5.1e-12, 3.5e-12) and constant in radius: the Ernst-scale and
      mass modes, -4.6e-12 in both fits -- a property of the first stage or of the data that the
      second stage does not move.

## The inverse Hessian was dropped at the redraws (2026-12-09; `scripts/count_h_resets.py`)

1. **The rule.**  `train.ssbroyden_phase` hands a block's inverse Hessian to the next block only if
   the block lowered the loss, and counts a block that did not as failed (three in a row: "stalled").
   "Lowered" was tested against the PREVIOUS block's final loss.  After a redraw of the sample that
   is a loss on other points, so once the descent per block is below the sample-to-sample scatter (a
   few per cent) the outcome is a coin: H is replaced by the identity and the curvature gathered so
   far is lost.  The intent was always to keep H across a redraw (the comment at the redraw says so).
2. **How often** (blocks whose final loss was not below the previous block's; with points redrawn
   every 500 and blocks of 250 only every second block has a redraw, so 25% is one redraw in two):
   | run | blocks | H dropped | first at iteration |
   |---|---|---|---|
   | `kerr_a06_one` | 115 | 10 (9%) | 10500 |
   | `kerr_a06_gtol0_one` | 135 | 10 (7%) | 10000 |
   | `kerr_a06_s1_one` (seed 1) | 60 | 4 (7%), all in the last quarter | 12000 |
   | `kerr_a06_wgt_one` | 75 | 6 (8%) | 9000 |
   | `kerr_a06_r100_one` | 128 | 17 (13%) | 8500 |
   | `kerr_a06_r100_src_one` | 74 | 6 (8%) | 7500 |
   | `kerr_a06_r100_rar_one` | 104 | 10 (10%) | 9500 |
   | `kerr_a06_r100_rs100_one` (blocks of 100, a redraw each) | 121 | 19 (16%), 16 of the last 30 | 7900 |
   The paper's quadrupole and Weyl runs (hub, `logs/hub_recipe.log`), per 10000-iteration stage:
   first stages 0 to 2 of 40; later stages `rp_w40_n16384_w3/w4` 10 of 40, `rp_w20_n32768_w3/w4`
   11 of 40, `wr_rot45_w2/w3/w4` 10 of 40, `sd*_w2` 5 to 8 of 40, `wr_close35_w2` 8 of 40,
   `hs_030_n65k_w3` 11 of 23: in the late stages about every second redraw.
3. **What it did for certain.**  `kerr_a06_r100_rs100_one` (redrawn every 100, phase S) was ended by
   the stall rule at 12100 iterations with loss 7.5e-12 (973 s; rms dh 2.4e-7), and
   `kerr_a06_r100_rar_rs100_one` at 11500 with 5.3e-12 (940 s; fresh 4.1e-12, rms dh 1.3e-7), against
   2.1e-13 and 2.2e-8 for `kerr_a06_r100_one`: three blocks in a row ended above their predecessors.
   Neither is a test of the shorter interval.
4. **`--qn-like-for-like`** (`Config.qn_like_for_like`, name suffix `hfix`): after a redraw or a
   reweight the block's starting loss is evaluated on the block's own sample and that is the reference
   of both rules.  For three hours of 2026-12-09 it was the default ("the corrected rule").
5. **It is not a correction: `kerr_a06_r100_hfix_one` ended 40 times HIGHER** (job 1194385; only the
   rule differs from `kerr_a06_r100_one`, and the two descents agree to 10% up to 7000 iterations):
   | | `kerr_a06_r100_one` (recipe's rule) | `kerr_a06_r100_hfix_one` |
   |---|---|---|
   | stop | plateau at 31750 (2830 s) | plateau at 11250 (1930 s) |
   | loss, fresh | 2.1e-13, 2.2e-13 | 8.6e-12, 8.7e-12 |
   | rms dh, dV, dpsi | 2.2e-8, 7.8e-10, 4.3e-10 | 2.7e-7, 4.2e-9, 5.0e-9 |
   What happened: from block 29 (five curvature pairs refused in it) the phase is STUCK -- every
   update accepted, no unit step accepted, the loss moving by 1e-5 of itself per block of 250
   (8.669616e-12 -> 8.669273e-12) -- and stays so for the 4000 iterations the plateau rule needs.
   `kerr_a06_r100_one` was stuck in exactly this way at blocks 33-34 (4.745987e-12 -> 4.745863e-12);
   block 34, on a new sample, ended above block 33, the recipe's rule replaced H by the identity, and
   from block 35 the descent resumed (unit steps in 80-100 of 250 iterations) down to 2.1e-13.
   So the restarts of the recipe's rule do two things: they discard a good H on sampling noise, and
   they release a stuck phase -- by the same accident.  The second matters more in the first stage.
   `mn_b1` and `mn_b1_r100` (run in that window) ended stuck too, from iterations 16250 and 17750.
6. **Where the noisy restart does hurt: the second stage.**  `kerr_a06_r100_st2` and `_st2_rnd`
   descended by 1.2-1.5 per block with no unit step accepted (so that statistic alone does not mean
   stuck), lost H at block 24 and went flat.  `kerr_a06_r100_st2_rar` rerun with `--qn-like-for-like`
   (job 1194384) passed 2.2e-16 at 9000 iterations, still falling.  (It also differs from them in its
   sampling; `kerr_a06_r100_st2_hfix`, phase d, is the clean comparison.)
7. **The recipe keeps its rule** (default again from commit of 2026-12-09 evening; `--qn-old-block-rule`
   says it explicitly).  What is being tested instead, `--qn-stuck-tol t` with `--qn-like-for-like`:
   a block that lowered its loss by less than the fraction t on its own sample is stuck, and the next
   one restarts from the identity (three in a row still end the phase).  That is the restart that
   helped, without the ones on noise.  `tests/test_qn_merged.py` covers the three rules.
8. **Also** (found on `kerr_a06_r100_st2_rar`, see the second-stage section): a block rejected as
   non-finite does not advance the iteration counter, so the next block got the same sample and
   failed the same way.  The retry now draws another sample, and the rejected block writes its
   starting point and sample to `<run>/nonfinite_block<NNNN>.npz` and says in the log whether the
   gradient there was finite (a bad point of the sample) or not (the line search left the region
   where the network is finite).
9. **Runs** (recipe phases a-e; the runs without the suffix are the controls):
   a. `kerr_a06_r100_hfix` (item 5); `kerr_a06_r100_hfix_rs100` = `kerr_a06_r100_rs100`, running;
   b, c. the residual-weighted and the two-seed reruns with `--qn-like-for-like`: cancelled after
      item 5 (not run);
   d. `kerr_a06_r100_st2_hfix` = `kerr_a06_r100_st2` with `--qn-like-for-like`;
   e. `kerr_a06_r100_hfix_stuck` = `kerr_a06_r100_hfix` with `--qn-stuck-tol 1e-3` (job 1194532):
      plateau stop at 38250 iterations (3741 s), loss 5.9e-14, fresh/training 1.03; rms dh 1.35e-8
      (max 5.1e-7), dV 6.1e-10, dpsi 2.7e-10; one non-finite block (153; the gradient at its start
      was finite: the line search had left the region where the network is finite), retried on
      another sample.  Against `kerr_a06_r100_one` (2.1e-13; 2.2e-8, 7.8e-10, 4.3e-10): 3.6 times
      lower in loss, 1.3 to 1.7 in error -- the right direction, inside the spread between seeds.
      Against `kerr_a06_r100_hfix` (8.6e-12; 2.7e-7): the restart of stuck blocks is what that run
      lacked.
   `kerr_a06_r100_hfix_rs100_one` (item a): stuck from iteration ~8400, plateau stop at 11700
   (1868 s), loss 4.8e-12, rms dh 1.5e-7, dV 4.6e-9, dpsi 5.9e-9: as `kerr_a06_r100_hfix`.
   **Standing of the three rules** (one run each unless said): first stage -- recipe's rule 2.1e-13,
   like-for-like 8.6e-12 (stuck), like-for-like with the stuck restart 5.9e-14; `mn_b1` -- recipe's
   rule 2.9e-12, like-for-like 8.2e-13; second stage -- recipe's rule 6.1e-16 (two runs, both flat
   after the first restart), like-for-like 1.6e-17.  The restart on noise costs most where the
   descent is slow and steady (second stage); never restarting costs most where the phase gets
   stuck (first stage).  Like-for-like with the stuck restart is the only variant not worse anywhere,
   and it has not been run in the second stage.
   Which rule each run had is in its `config.json` (`qn_like_for_like`, `qn_stuck_tol`; absent = the
   recipe's rule).  Run under `--qn-like-for-like` without the suffix in the name at first, renamed:
   `mn_b1_hfix_one`, `mn_b1_r100_hfix_one`, `mn_b1_r100_src_hfix_one`; and `kerr_a06_r100_st2_rar`
   (second attempt), which keeps its name.

**Executive report of this section, with the figure:** `Paper/notes/block_rule_report.md`
(`Paper/fig_block_rule.py`, data `Paper/aux/block_rule_runs.json`).

**Decision (author, 2026-12-09): the old rule is taken away and the restart rule put in its place.**

a. The same-sample comparison alone is vacuous: the line search only accepts decreases, so a block
   always ends below its own start and H is never reset (the author's remark).  What remains, and
   what the rule now is: H is always carried; the next block restarts from the identity when the
   block gained less than the fraction `qn_stuck_tol` (1e-3) on its own sample.
b. Code: `Config.qn_like_for_like = True`, `qn_stuck_tol = 1e-3` are the defaults;
   `--qn-stuck-tol 0` never restarts; `--qn-old-block-rule` is the rule of every run made up to
   this day.  The block line of the log ends with `[gain <fraction>, restart]`.
c. Recipe: the rule is written out in every call (`RULE`; `BLOCK_RULE=restart|keep|old`), so a run
   does not depend on the code's default.  The seed pairs of phases X, Y, Z keep the old rule
   (they are compared with seed 0).  The second stages of phases f-i keep "never restart" (how
   `kerr_a06_r100_st2_rar` was run) until phase m has shown the restart rule in a second stage.
d. In the log of `kerr_a06_r100_hfix_stuck_one` (restart rule) 8 of the 76 blocks on unchanged
   points gained less than 0.1%, so it restarted about as often as the old rule dropped H (17 of
   128 in `kerr_a06_r100_one`), but only where a block had achieved nothing.  In
   `kerr_a06_r100_st2_hfix` (second stage, never restart) no block on unchanged points gained less
   than 7%: the restart rule would not have triggered there.
e. Confirmation runs, submitted 2026-12-09: phase j (jobs 1194720, 1194721: `kerr_a06_r100` seeds
   1 and 2 under the three rules, `kerr_a06_r100_{old,restart,keep}_s<n>_one`), phase k (1194722:
   `mn_b1_restart`, `mn_b1_r100_restart`, `mn_b1_r100_src_restart`), phase m (1194723:
   `kerr_a06_r100_st2_rar_restart`).
   **Results (2026-12-10).**  Loss / rms dh / SSBroyden iterations:
   | `kerr_a06_r100` | old rule | never restart | restart rule |
   |---|---|---|---|
   | seed 0 | 2.1e-13 / 2.2e-8 / 31750 | 8.6e-12 / 2.7e-7 / 11250 | 5.9e-14 / 1.4e-8 / 38250 |
   | seed 1 | 8.5e-13 / 4.3e-8 / 21500 | 1.4e-12 / 4.9e-8 / 16750 | 6.9e-14 / 1.8e-8 / 39750 (cap) |
   | seed 2 | 4.9e-13 / 3.5e-8 / 26250 | 1.5e-13 / 1.5e-8 / 39000 (cap) | 1.6e-13 / 1.75e-8 / 39500 (cap) |
   | | old rule | never restart | restart rule |
   |---|---|---|---|
   | `mn_b1` (shell 1-10) | 2.9e-12 / 8.6e-8 | 8.2e-13 / 4.2e-8 | 2.1e-14 / 6.3e-9 / 39750 (cap) |
   | `mn_b1_r100` (shell 1-100, source-free) | 3.3e-11 / 2.6e-7 | 1.4e-11 / 1.7e-7 | 4.4e-12 / 7.6e-8 / 39000 (cap) |
   | Kerr second stage, residual-selected points | not run | 1.6e-19 / 2.5e-11 | 3.2e-19 (fresh 2.5e-19) / 2.8e-11 / 21300 |
   1. First training: the restart rule is the lowest in loss in seeds 0 and 1 and equal to "never
      restart" in seed 2; against the old rule 3.6, 12 and 3.2 times lower in loss and 1.6, 2.4, 2.0
      in dh, the same direction in all three seeds.  Spread over the three seeds: restart rule 2.6
      in loss and 1.3 in dh, old rule 4 and 2, never restart 57 and 18 (stuck in seed 0, partly in
      seed 1, not in seed 2).  Manko-Novikov shell 1-10: 140 times lower in loss and 14 in dh than
      the old rule (40 and 7 than never restart); shell 1-100: 7.5 and 3.4 (3.2 and 2.2).
   2. Cost: under the restart rule the first training does not stop by itself.  Four of the five
      runs ran into the cap of 40000 iterations and the fifth stopped at 38250; the old rule stopped
      at 21500 to 31750.  At the cap the loss was still falling by about 6% per 3000 iterations
      (seed 1: 7.4e-14 at 36750, 6.9e-14 at 39750).
   3. Second stage: the restart rule gives what "never restart" gave, within 2 in loss and 1.1 in
      dh; it triggered once in 213 blocks, and that restart did not move the flat end.  So the
      rule does no harm in a stage and the flat end near 2e-19 is not a stuck state that a restart
      releases.  (Other stages of 2026-12-10 went flat at 8e-21, 4e-20 and 1e-22 on other
      problems: the floor depends on the problem.)
   4. `mn_b1_r100_src_restart` ran out of the job's time during training (job 1194722, 3.5 h for
      three runs that each went to the cap); resumed from its checkpoint, job 1195418: loss
      2.8e-12, rms dh 8.4e-8 (old rule, `mn_b1_r100_src_one`: 2.5e-11 and 2.5e-7; source-free
      under the restart rule: 4.4e-12 and 7.6e-8).  The plain
      Kerr second stage under the restart rule, the missing cell of the report's table
      (`kerr_a06_r100_st2_restart`, added to phase m): job 1195419, ended at the cap (39750):
      loss 2.7e-20 (fresh 6.5e-20), rms dh 5.9e-12, dV 3.5e-12, dpsi 2.8e-13 (never restart
      1.6e-17 and 2.4e-10, old rule 6.1e-16 and 4.4e-9).  The 600 times are NOT the rule's: it
      restarted twice in 160 blocks (blocks 59 and 149; one block rejected for rising, 149), and
      up to 10000 iterations the two runs agree (2.4e-17 against 2.0e-17).  At block 42 the
      never-restart stage `kerr_a06_r100_st2_hfix` drew the sample that gave 60 times the loss
      (1.5e-17 -> 8.9e-16), needed 15 blocks to come back and was stopped by the plateau rule at
      14250; the new run met no such sample.  The report's table, its items and its PDF are
      updated (2026-12-11).
   5. **Correction to item 8 of the second-stage section and to the report's first version: the
      same-sample test is not vacuous.**  A block CAN end above its own starting loss on its own
      sample: the strong-Wolfe search, when it fails, can hand back a trial point with a higher
      loss.  Counted in the logs (`[gain -...`): 1 to 3 blocks in most long runs (gains -2.5e-4,
      -2.9, -30, -190 in the phase j, k runs; recovered within a block or two), and at the start
      of second stages much larger ones (item 10 of the second-stage section).  So "never
      restart" restarted in those blocks.  Since 2026-12-10 such a block is REJECTED, like a
      non-finite one: starting point kept, identity, another sample (`train.py`,
      `qn_reject_increase`, default on under the restart rule; `--no-qn-reject-increase`;
      `tests/test_qn_merged.py`).  The runs above were made before it.
f. The report for the colleagues: `Paper/notes/block_rule_report.md` and `.pdf` (LaTeX source
   `.tex`; figure `Paper/fig_block_rule.py`, page layout `aux/block_rule_page.pdf`).
g. The paper (Sec. on training) says "a dense inverse Hessian carried between blocks"; its runs
   were made under the old rule, which dropped it in about one block in ten.  To be worded when
   the runs are redone or the sentence is next touched.

## Manko-Novikov: gamma in closed form, the tilted solution, the runs at rho_out 100 (2026-12-09)

1. **Same Kerr part as the Kerr runs.**  `mn_b1` and every run below use M = 0.5, a = 0.3 (a/M = 0.6),
   the `KERR` settings of the recipe; `kerr_a06` names a/M.  beta = 1.
2. **gamma in closed form** (`MankoNovikov.gamma`; the radial quadrature is kept as `gamma_quad`):
   2 gamma = ln[A/((x^2 - y^2)(1 - alpha^2)^2)] + 3 beta^2 (P3^2 - P2^2)/R^6
   + 2 beta(-2 + sum_l (x - y + (-1)^(2-l)(x + y)) P_l/R^(l+1)), A = (x^2 - 1)(1 + ab)^2 - (1 - y^2)(b - a)^2.
   Quoted from memory of the literature and checked: it agrees with the quadrature to 3e-16 at
   (a/M, beta) = (0.6, 1), (0.6, 0), (0, 1), (0.6, -0.7) (tests/test_manko_novikov.py), its own
   derivatives satisfy Ernst's first-order equations to 5.9e-16, and check_manko_novikov.py passes
   with it (residual system <= 4.2e-15, surface mass 0.5 to 12 digits, axis moments J = 0.15 = M a,
   M2 = -0.109).  Why: the quadrature sat inside every derivative of the exact boundary data and
   `mn_b1` ran at about 2 s per step (1800 Adam steps in 65 min).  `mn_b1` restarted with it.
3. **The tilted solution** (`--rotate-deg`, the same field as `--weyl-rotate-deg`):
   `geometry.rotated_sfields` (h -> R h R^T, Gamma likewise, V and psi scalars, at R^T x) in
   `train.exact_asset` for --kerr and --mn-beta; the network becomes the 3-D `hybrid` one with the psi
   output; the cylindrical gauge source is rotated with the axis (`losses.gauge_source_of`, as for the
   tilted Weyl rods).  `tests/test_rotated_stationary.py` (5): tilted Kerr (harmonic gauge) and tilted
   Manko-Novikov (rotated cylindrical source) satisfy the residual system to 2e-11, and the UNROTATED
   cylindrical condition does not hold; both are zeros of the inner and outer boundary terms; the whole
   loss vanishes on the exact tilted fields (< 1e-18) and has a gradient on the network; psi is odd
   about the plane normal to the tilted axis; the centre-of-mass flux of the exact charts vanishes
   (the rotation flux too, 1e-16: both targets are zero).
4. **Which shell for the pair with / without the outer source.**  Residual of the SOURCE-FREE Robin
   condition on the exact solution (rms on rho_out; h / V / psi):
   | | rho_out 10 | rho_out 100 |
   | Kerr | 7.8e-8 / 3.2e-6 / 3.8e-6 | 6.1e-13 / 3.1e-11 / 4.6e-11 |
   | Manko-Novikov beta = 1 | 2.0e-8 / 1.3e-6 / 2.5e-6 | 1.6e-12 / 1.3e-11 / 2.9e-11 |
   At rho_out = 10 a source-free run would differ from the exact solution by the condition's defect,
   not by the solver's error; at 100 the defect is below anything the network reaches.  So the pair
   is made at rho_out 100.
5. **`scripts/grade_exact.py`**: errors against the run's own exact solution in its chart (shell and
   four bins in log rho), surface mass, centre-of-mass and rotation fluxes, and the defect of item 4.
   On `kerr_a06_gtol0_one` it reproduces grade_kerr.py's chart errors digit for digit.
6. **Runs** (recipe phases; all Manko-Novikov beta = 1, a/M = 0.6, rho_out 100, CoM spheres
   1, 1.5, 3, 10, 30, 100, cylindrical gauge source):
   a. X, aligned, axisymmetric network (width 20, 16384 points): `mn_b1_r100` (source-free),
      `mn_b1_r100_src` (exact source) -- the twins of `kerr_a06_r100` and `kerr_a06_r100_src`;
   b. Y, `mn_b1_rot45_r100`: tilted 45 deg, 3-D network (width 40, 32768 + 2048 + 2048 points),
      rotation condition on the same spheres, source-free;
   c. Z, `mn_b1_rot45_r100_src`: as b with the exact source.  Only the source differs.
   Results: pending.
7. **Probe of `mn_b1_rot45_r100`** (job 1194383, short partition, the full settings; 8728 parameters,
   0.57 GB inverse Hessian, 1.14 GiB of GPU memory, host memory flat after the first block):
   Adam 3800 steps at 0.1 s (stopped on its plateau rule), loss 8.2e7 -> 3.2; SSBroyden 0.5 s per
   iteration, 3.15 -> 1.21 -> 9.9e-2 in two blocks of 250, every update accepted.  The first loss
   is 1e6 times the aligned run's (78): the cylindrical gauge source is
   (h_rhorho - 1) h^{ij} d_j ln rho_n, singular on the tilted axis unless h_rhorho = 1 there, which
   the axisymmetric network has by construction and the 3-D one has to learn (the gauge group led
   the loss until Adam step 1400).  The rotated Weyl runs (`wr_rot45*`) had the same term.
   Full runs, started clean, the recipe's block rule: jobs 1194389 (Y), 1194390 (Z), 10 h.
8. **Aligned runs, graded** (`grade_exact.py`; `hfix` = run with `--qn-like-for-like`, see the section
   on the block rule; the pair at rho_out 100 under the recipe's rule is job 1194533):
   | run | rho_out, outer source | stop (iterations) | loss, fresh/training | rms dh (max) | rms dV | rms dpsi | surface mass / M - 1 |
   |---|---|---|---|---|---|---|---|
   | `mn_b1_one` | 10, exact | plateau, 18500 | 2.9e-12, 1.17 | 8.6e-8 (1.5e-6) | 1.5e-8 | 9.1e-9 | -1.9 to -2.4e-8 |
   | `mn_b1_hfix_one` | 10, exact | plateau, 19250 | 8.2e-13, 1.05 | 4.2e-8 (6.6e-7) | 2.1e-8 | 5.9e-9 | -2.8 to -3.4e-8 |
   | `mn_b1_r100_hfix_one` | 100, none | plateau, 21000 | 1.4e-11, 1.01 | 1.7e-7 (3.4e-6) | 1.0e-8 | 1.3e-8 | -9.8e-8 at rho = 1, +2 to 3e-8 outside |
   | `mn_b1_r100_src_hfix_one` | 100, exact | plateau, 20250 | 2.2e-11, 0.98 | 2.3e-7 (3.7e-6) | 1.2e-8 | 1.3e-8 | -2.3e-8 at rho = 1, +2 to 5e-8 outside |
   a. Manko-Novikov with beta = 1 is solved to rms dh 4 to 9e-8 at rho_out 10: 20 times the Kerr run
      on the same shell (`kerr_a06_gtol0_one`, 2.5e-9), at 1000 times its loss.  The error is next to
      the hole (dh 1.7e-7 in rho < 1.78, 1e-8 beyond 3.16).
   b. With or without the outer source at rho_out 100 (both `hfix`, both ended stuck): the same within
      what one run of each shows.  Centre-of-mass flux |d| <= 4.4e-9 (rho_out 10) and <= 1.2e-8 on
      every sphere, rotation flux <= 1e-12 (an axisymmetric network).
   c. The two block rules on `mn_b1`: 2.9e-12 against 8.2e-13 in loss, 8.6e-8 against 4.2e-8 in dh,
      in favour of `--qn-like-for-like` -- the opposite of `kerr_a06_r100`, and inside the spread
      between two seeds (13 in loss).
9. **The four runs at rho_out 100 under the recipe's rule: aligned and tilted, without and with the
   outer source** (jobs 1194533, 1194389, 1194390; all stopped by the plateau rule; fresh/training
   1.03 to 1.05):
   | run | network | outer source | iterations (s) | loss | rms dh (max) | rms dV | rms dpsi |
   |---|---|---|---|---|---|---|---|
   | `mn_b1_r100_one` | axisymmetric, width 20, 16384 | none | 16750 (1579) | 3.3e-11 | 2.6e-7 (5.9e-6) | 1.3e-8 | 9.5e-9 |
   | `mn_b1_r100_src_one` | same | exact | 17000 (1558) | 2.5e-11 | 2.5e-7 (4.9e-6) | 8.4e-9 | 8.5e-9 |
   | `mn_b1_rot45_r100_one` | 3-D, width 40, 32768, tilt 45 deg | none | 23250 (6288) | 3.1e-10 | 8.0e-7 (8.4e-6) | 5.7e-8 | 3.8e-8 |
   | `mn_b1_rot45_r100_src_one` | same | exact | 23000 (6375) | 2.6e-10 | 5.4e-7 (8.0e-6) | 3.3e-8 | 2.8e-8 |
   By region (rho 1-3.16 / 3.16-10 / 10-31.6 / 31.6-100):
   | run | dh | dV | dpsi | surface mass / M - 1 at rho = 1, 3.16, 10, 31.6, 100 |
   |---|---|---|---|---|
   | `mn_b1_r100_one` | 5.2e-7 / 4.3e-8 / 3.5e-9 / 7.5e-10 | 2.5e-8 / 7.8e-9 / 2.8e-9 / 6.4e-10 | 1.9e-8 / 2.6e-9 / 6.5e-10 / 2.1e-10 | -9.0e-8, +4.3e-8, +6.0e-8, +6.0e-8, +5.9e-8 |
   | `mn_b1_r100_src_one` | 5.0e-7 / 3.0e-8 / 2.6e-9 / 1.0e-9 | 1.7e-8 / 2.5e-9 / 4.2e-10 / 1.2e-10 | 1.7e-8 / 1.9e-9 / 2.9e-10 / 2.3e-10 | +1.4e-8, -2.7e-8, -1.2e-8, -8.1e-9, -8.8e-9 |
   | `mn_b1_rot45_r100_one` | 1.6e-6 / 1.2e-7 / 1.4e-8 / 2.9e-9 | 1.1e-7 / 1.6e-8 / 4.6e-9 / 3.1e-9 | 7.5e-8 / 6.7e-9 / 8.6e-10 / 3.9e-10 | +2.3e-8, -2.9e-8, -5.6e-8, -4.8e-8, -4.4e-8 |
   | `mn_b1_rot45_r100_src_one` | 1.1e-6 / 8.9e-8 / 1.2e-8 / 4.9e-9 | 6.6e-8 / 6.7e-9 / 7.8e-10 / 9.2e-10 | 5.5e-8 / 9.6e-9 / 2.0e-9 / 5.1e-10 | -8.1e-8, +2.7e-8, +4.3e-9, -2.8e-9, -4.4e-9 |
   a. **The full 3-D stationary system reproduces a known solution with no symmetry in the chart**:
      rms dh 5 to 8e-7, dV 3 to 6e-8, dpsi 3 to 4e-8, the error next to the hole (1 to 1.6e-6 in
      rho < 3.16, 3 to 5e-9 beyond 31.6).  Against the aligned twin on the axisymmetric network: 2 to
      3 times in dh, 4 in dV and dpsi, 10 in loss, at 4 times the wall time.
   b. **With or without the outer source**: in dh and in the loss the pairs are the same within what
      one run of each shows (1.05 and 1.5 in dh).  Where the source is seen, in both pairs: dV
      beyond rho = 10 (2.8e-9 / 6.4e-10 -> 4.2e-10 / 1.2e-10 aligned; 4.6e-9 / 3.1e-9 -> 7.8e-10 /
      9.2e-10 tilted) and the surface mass outside the hole (6e-8 -> 1e-8 aligned; 5e-8 -> 4e-9
      tilted): 4 to 10 times smaller with it.  That is the constant-dV (Ernst scale, mass) mode,
      which the interior equations do not hold and the outer condition does.  The `hfix` pair of
      item 8 does not show it (mass +3e-8 without, +5e-8 with), so one more seed is needed before it
      is a statement.
   c. Fluxes of the tilted runs: centre of mass <= 2.4e-8 (without) and 1.6e-8 (with) on every
      sphere; rotation flux <= 8.2e-7 and 2.6e-7 (largest on the sphere rho = 30), 1e-9 to 5e-8 on the
      others.  Aligned: centre of mass <= 2.1e-8, 1.1e-8; rotation <= 4e-12.
   d. The source-free outer condition is violated by the exact tilted solution at 1.2e-11 (h),
      1.3e-11 (V), 2.9e-11 (psi): below every error above, as intended (item 4).
10. **4-D curvature of the Manko-Novikov runs** (`scripts/geometry_stationary_runs.py <run>`, extended
   2026-12-09: the yardstick is the exact solution through the same pipeline at the same chart
   points, since there is no closed form as for Kerr; a tilted run is first turned back to the
   chart with the axis along z; 24 x 37 points of the half-plane; median over the shell / median over
   the quarter nearest the hole):
   | run | K_net/K - 1 | Pontryagin | S_net - S | Ric4/sqrt K |
   |---|---|---|---|---|
   | `mn_b1_one` | 1.8e-7 / 3.0e-6 | 7.4e-8 / 1.5e-6 | 4.1e-9 / 7.0e-7 | 1.2e-7 / 1.3e-6 |
   | `mn_b1_r100_one` | 1.8e-7 / 1.9e-6 | 8.3e-8 / 1.2e-6 | 2.5e-10 / 4.7e-7 | 1.2e-7 / 2.4e-6 |
   | `mn_b1_r100_src_one` | 1.0e-7 / 3.6e-6 | 5.5e-8 / 1.2e-6 | 2.7e-10 / 6.7e-7 | 8.1e-8 / 3.2e-6 |
   | `mn_b1_rot45_r100_one` | 3.7e-7 / 1.3e-5 | 1.8e-7 / 3.5e-6 | 1.0e-9 / 1.2e-6 | 6.4e-7 / 1.1e-5 |
   | `mn_b1_rot45_r100_src_one` | 3.6e-7 / 8.1e-6 | 1.2e-7 / 3.5e-6 | 7.5e-10 / 1.4e-6 | 5.0e-7 / 1.2e-5 |
   The exact solution's own |S - 1| reaches 0.24, so S is a test here (for Kerr it is not).  The
   frame-dragging ratio W_net/W - 1 has medians 1.5 to 5e-6 but is unusable as a maximum (W changes
   sign).  The surface mass this script prints for a TILTED run uses 4 azimuthal points and is wrong
   at the inner sphere (1.5e-6); `grade_exact.py`'s is the one to quote.  Figures:
   `runs/_remote/<run>/geometry_slice.png` (the two made before the labels were corrected still say
   "Kerr" for the exact yardstick).
11. **In the paper**: `sec:mn` (closed-form gamma, the run `mn_b1_one`, its curvature) and `sec:rotmn`
   (the rotated configuration, Table `tab:rotmn` with the four runs of item 9).
12. **The closed form of gamma, its source checked** (2026-12-09, arXiv:0708.0628v2): Gair, Li and
   Mandel, Phys. Rev. D 77, 024035 (2008), Eqs. (3c) (e^{2 gamma} = e^{2 gamma'} A/((x^2-1)(1-alpha^2)^2))
   and (3h) (gamma'), which they take from Manko and Novikov 1992 with a typo of its Eq. (14)
   corrected.  Same as item 2 here; the -2 enters ONCE (gamma' -> 0 at infinity needs it: the l = 0
   term of the sum tends to 2), which the quadrature check confirms to 3e-16.  The paper cites
   both.
13. **Other seeds** (author, 2026-12-09: "a couple of new seeds"): `SEED=<n> ... --run X|Y|Z` gives
   `mn_b1_r100_s<n>`, `mn_b1_r100_src_s<n>`, `mn_b1_rot45_r100_s<n>`, `mn_b1_rot45_r100_src_s<n>`.
   Seeds 1 and 2 of all four: jobs 1194687-92, the recipe's block rule.  Question: is the lower
   error of V and of the mass beyond rho = 10 with the outer source (item 9b) reproducible?
   Results so far (the rest pending; `recipe_X_s1` was lost to a node without a GPU and
   resubmitted, job 1194739):
   | run | iterations | loss | rms dh | rms dV | rms dpsi | mass, rho = 10, 32, 100 |
   |---|---|---|---|---|---|---|
   | `mn_b1_rot45_r100_s1_one` (tilted, source-free, seed 1) | 21250 | 2.7e-10 (fresh 1.00) | 4.2e-7 | 3.9e-8 | 3.6e-8 | 7.2e-8, 7.0e-8, 7.3e-8 |
   | `mn_b1_rot45_r100_src_s1_one` (tilted, exact source, seed 1) | 22750 | 1.9e-10 (fresh 1.03) | 4.3e-7 | 3.5e-8 | 2.7e-8 | -1.0e-7, -9.1e-8, -8.6e-8 |
   | `mn_b1_rot45_r100_one` (tilted, source-free, seed 0) | 23250 | 3.1e-10 | 8.0e-7 | 5.7e-8 | 3.8e-8 | -5.6e-8, -4.8e-8, -4.4e-8 |
   | `mn_b1_rot45_r100_src_one` (tilted, exact source, seed 0) | 23000 | 2.6e-10 | 5.4e-7 | 3.3e-8 | 2.8e-8 | +4.3e-9, -2.8e-9, -4.4e-9 |
   | `mn_b1_rot45_r100_s2_one` (tilted, source-free, seed 2) | 21750 | 6.3e-10 (fresh 1.05) | 8.1e-7 | 5.1e-8 | 5.3e-8 | +4.7e-8, +6.2e-8, +6.6e-8 |
   | `mn_b1_rot45_r100_src_s2_one` (tilted, exact source, seed 2) | 22000 | 6.2e-10 (fresh 1.00) | 8.3e-7 | 5.4e-8 | 6.2e-8 | +5.3e-8, +3.8e-8, +3.6e-8 |
   | `mn_b1_r100_s1_one` (aligned, source-free, seed 1) | 13250 | 1.8e-10 (fresh 0.99) | 7.6e-7 | 1.6e-8 | 3.6e-8 | +1.9e-8, +1.6e-8, +1.4e-8 |
   | `mn_b1_r100_src_s1_one` (aligned, exact source, seed 1) | 14000 | 2.6e-10 (fresh 1.01) | 4.0e-7 | 2.0e-8 | 3.9e-8 | +5.5e-8, +6.3e-8, +6.7e-8 |
   | `mn_b1_r100_s2_one` (aligned, source-free, seed 2) | 20500 | 1.15e-11 (fresh 0.94) | 1.2e-7 | 5.6e-9 | 7.8e-9 | -6.0e-9, -5.9e-9, -5.4e-9 |
   | `mn_b1_r100_src_s2_one` (aligned, exact source, seed 2) | 19500 | 9.7e-12 (fresh 1.17) | 9.6e-8 | 5.3e-9 | 7.6e-9 | -1.3e-9, -9.7e-9, -1.05e-8 |
   | `mn_b1_r100_one` (aligned, source-free, seed 0) | 16750 | 3.3e-11 | 2.6e-7 | 1.3e-8 | 9.5e-9 | +6.0e-8, +6.0e-8, +5.9e-8 |
   | `mn_b1_r100_src_one` (aligned, exact source, seed 0) | 17000 | 2.5e-11 | 2.5e-7 | 8.4e-9 | 8.5e-9 | -1.2e-8, -8.1e-9, -8.8e-9 |
   a. **Aligned pair, seed 2 (job 1194690): the advantage of the outer source is not reproduced.**
      dV by region (rho 1-3.16 / 3.16-10 / 10-31.6 / 31.6-100): 1.1e-8 / 1.4e-9 / 5.5e-10 / 3.6e-10
      without the source, 1.0e-8 / 2.2e-9 / 1.1e-9 / 6.8e-10 with it (seed 0: 2.5e-8 / 7.8e-9 /
      2.8e-9 / 6.4e-10 against 1.7e-8 / 2.5e-9 / 4.2e-10 / 1.2e-10).  The mass beyond rho = 10 is
      6e-9 without and 1e-8 with.  So with seed 2 the source-free run is the better one beyond
      rho = 10 by a factor 2, where with seed 0 the run with the source was better by 4 to 7: the
      difference of item 9b in the aligned pair is the spread between seeds, not the source.
   c. **Tilted pair, seed 1 (jobs 1194688, 1194689): not reproduced either.**  dV by region: 7.6e-8 /
      1.4e-8 / 2.8e-9 / 8.1e-10 without the source, 6.7e-8 / 1.7e-8 / 6.8e-9 / 3.5e-9 with it; mass
      beyond rho = 10: 7e-8 without, 9 to 10e-8 with.  The run with the source is the worse one in
      V beyond rho = 10 (2.5 and 4 times), where with seed 0 it was the better one (6 and 3 times),
      and its mass is no better (seed 0: 5e-8 -> 4e-9).  In dh, dpsi and the loss the two are
      equal within 1.5.  With a and this, item 9b is withdrawn: one run of each showed a
      difference that the next seed reverses.
   d. **All six pairs (2026-12-10).**  dV beyond rho = 10 (bins 10-31.6 / 31.6-100), without the
      source -> with it, and the mass beyond rho = 10:
      | pair | dV, source-free | dV, exact source | mass, source-free | mass, exact source |
      |---|---|---|---|---|
      | aligned, seed 0 | 2.8e-9 / 6.4e-10 | 4.2e-10 / 1.2e-10 | 6e-8 | 1e-8 |
      | aligned, seed 1 | 5.7e-10 / 3.3e-10 | 2.8e-9 / 4.8e-10 | 1.4 to 1.9e-8 | 5.5 to 6.7e-8 |
      | aligned, seed 2 | 5.5e-10 / 3.6e-10 | 1.1e-9 / 6.8e-10 | 6e-9 | 1e-8 |
      | tilted, seed 0 | 4.6e-9 / 3.1e-9 | 7.8e-10 / 9.2e-10 | 5e-8 | 4e-9 |
      | tilted, seed 1 | 2.8e-9 / 8.1e-10 | 6.8e-9 / 3.5e-9 | 7e-8 | 9 to 10e-8 |
      | tilted, seed 2 | 3.1e-9 / 9.4e-10 | 1.5e-9 / 1.1e-9 | 5 to 7e-8 | 4 to 5e-8 |
      The source is the better one in both pairs of seed 0, the worse one in three of the other
      four and equal in the last.  **No reproducible effect of the outer source at rho_out = 100**;
      the question of this item is answered.  The aligned run of seed 1 also shows the spread of
      the first training under the old rule: it stopped at 13250 iterations at 1.8e-10, 5 and 16
      times above seeds 0 and 2.
   b. Seed 2 against seed 0, same configuration: 2.6 to 2.9 times lower in loss, 2.2 to 2.6 in dh,
      with or without the source.  Inside the spread measured on Kerr (13 in loss, 5 in error).
14. **A second stage for the tilted runs** (author, 2026-12-09: "we need to make second stages to
   the rotated cases").  Until now the 3-D network had only the static `StagedNet` of the October
   trial (no psi).  `model.StagedCorrection` now takes a `HybridNet` correction when the run is 3-D
   and stationary (`train.make_model`; `HybridNet` got `first_scale` and `raw_lam`), so
   h = h_0 + eps (h_c - delta) with h_c - delta a full symmetric matrix, V = V_0 exp(eps u_c),
   psi = psi_0 + eps psi_c, last layer at zero.  `tests/test_staged_3d.py`: starts exactly at the
   first stage; the loss with the rotated gauge source, the centre-of-mass and the rotation
   conditions has a gradient in the correction; the correction is not of the axisymmetric form; a
   first stage of another family is refused.  Recipe phases f (`mn_b1_rot45_r100_st2` on
   `mn_b1_rot45_r100_one`) and g (`mn_b1_rot45_r100_src_st2` on `mn_b1_rot45_r100_src_one`), with
   the settings of `kerr_a06_r100_st2_rar` (no Adam, first-layer scale 3, twice the points:
   65536 + 4096 + 4096, residual-selected sampling redrawn every 100, the same-sample block rule
   written out as `--qn-like-for-like`) and eps = 3e-7 (the same fraction of the first stage's rms
   error of h as 1e-8 was for Kerr).  Correction width: 60 by default (19088 parameters, inverse
   Hessian 2.9 GB, `--qn-max-H-gb 4`); probes of 600 iterations at widths 60 and 40 on the short
   partition first (jobs 1194693, 1194694).  Results: item 11 of this section.
   No static paper run has a second stage: the only earlier one is October's trial on the rotated
   Weyl run (`hub_stage.sh`, `StagedNet`, 8192 points, random last layer), which overfitted.

15. **Manko-Novikov in the weighted gauge** (author, 2026-12-10: "a run with the new harmonic
   condition and the corresponding center of mass ... the same boundary data as MN but with the
   other gauge and then compare geometric quantities").  Recipe phase n:
   `mn_b1_r100_wgt[_s<n>]` = `mn_b1_r100` (source-free outer conditions, rho_out 100) with
   `--gauge-source weighted`, i.e. div(a grad x^i) = 0 with a = 1 + psi^2/V^2 (the harmonic gauge
   of a^2 h) and the conserved centre-of-mass flux of that gauge (`losses.com_flux`: ln|E|/2 with
   the weight a; target 0).  The inner data are unchanged: V, psi and the INDUCED metric of the
   Weyl-Papapetrou sphere rho = 1 (`losses.inner_bc_raw` never imposes h_rr or h_rA), so the
   solution is the same geometry in another chart.  Its partner is `mn_b1_r100_restart[_s<n>]`
   (cylindrical gauge, same seed, the recipe's block rule; seed 0 exists from phase k).  Seeds 0,
   1, 2: jobs 1195415, 1195416, 1195417.  The Kerr precedent, one run: `kerr_a06_wgt_one` was 10
   times worse than its harmonic twin on every chart-independent measure.
   a. **Chart-independent grading** (the exact solution is not known in the weighted chart).  V
      and psi are scalars of the 4-geometry, so the network's E = V + i psi names a physical
      point: the Weyl-Papapetrou point where exact Manko-Novikov has the same E
      (`MankoNovikov.match`: Newton in (rho^2, z), in which the map is regular on the axis; for
      Kerr the same thing is algebraic, r - i a cos(theta) = 2M/(1 - E)).
      `scripts/grade_exact.py` now prints, for every Manko-Novikov run, the errors of |dV|^2_h,
      |dpsi|^2_h, dV.dpsi (relative to the exact |dE|^2) and of h(d_phi, d_phi) (relative to
      rho^2) at that point -- with (V, psi, phi) as coordinates these are all the components of
      an axisymmetric h -- and the distance from the chart point to the matched point;
      `scripts/geometry_stationary_runs.py --match-ernst` (automatic for a run in another gauge)
      takes the exact 4-D curvature at the matched point (files `geometry_*_matched.*`).
      `tests/test_mn_invariant.py`: exact Manko-Novikov pulled back to a deformed axisymmetric
      chart has invariant errors below 2e-9 and the matched point is where the chart map sends
      it; a metric rescaled by 1 + 1e-6 shows with that size.
   b. The grading on a run in the exact chart, `mn_b1_r100_one` (old rule), where both gradings
      exist: invariants e_VV / e_pp / e_Vp / e_ff per region 1.1e-6 / 2.5e-7 / 3.7e-7 / 3.9e-7
      (rho 1-3.16), 1.3e-7 / 9.6e-9 / 3.8e-8 / 3.7e-7, 7.4e-8 / 6.3e-10 / 1.3e-8 / 9.0e-7, 1.6e-7 /
      3.0e-10 / 2.8e-8 / 4.3e-6 (rho 31.6-100), against chart errors of h of 5.2e-7, 4.3e-8,
      3.5e-9, 7.5e-10.  Next to the hole the two agree; far out the invariant errors are those of
      the matched point, whose angle is ill-conditioned where psi ~ rho^-2 is small (chart point
      to matched point 3e-6, 1e-5, 3e-5, 4e-3): the (r/M)^2 conditioning already seen for Kerr
      (item 10d of the Kerr section).  Curvature at the matched point against the same chart
      point: K median 2.3e-7 against 1.8e-7, inner quarter 2.1e-6 against 1.9e-6; 7 of 888 grid
      points next to the axis far out have no matched point and are left out.  So the comparison
      between the two gauges is to be read in rho < 10.
   c. **Results (2026-12-11), three seeds.**  Loss / iterations, then the chart-independent
      errors e_VV / e_pp / e_Vp / e_ff in rho 1-3.16, then the 4-D curvature error |K/K_exact - 1|
      at the matched point, inner quarter of the shell and median.
      | seed | gauge | loss | iterations | e_VV / e_pp / e_Vp / e_ff | K, inner quarter | K, median |
      |---|---|---|---|---|---|---|
      | 0 | weighted | 7.4e-12 | 39250 (cap) | 5.7e-7 / 1.5e-7 / 2.5e-7 / 1.4e-7 | 2.1e-6 | 1.8e-7 |
      | 0 | cylindrical | 4.4e-12 | 39000 | 1.8e-7 / 1.1e-7 / 1.7e-7 / 1.7e-7 | 1.1e-6 | 8.1e-8 |
      | 1 | weighted | 3.9e-11 | 29000 (plateau) | 9.3e-7 / 3.5e-7 / 5.5e-7 / 4.5e-7 | 2.2e-6 | 2.2e-7 |
      | 1 | cylindrical | 1.5e-12 | 39250 (cap) | 1.6e-7 / 4.0e-8 / 6.8e-8 / 5.4e-8 | 5.5e-7 | 2.9e-8 |
      | 2 | weighted | 2.0e-11 | 34250 (plateau) | 6.1e-7 / 2.2e-7 / 3.6e-7 / 2.6e-7 | 2.4e-6 | 2.6e-7 |
      | 2 | cylindrical | 1.7e-12 | 39250 (cap) | 3.3e-7 / 5.9e-8 / 9.7e-8 / 8.1e-8 | 5.5e-7 | 4.2e-8 |
      1. The weighted gauge is worse in all three seeds: 1.7, 26 and 12 times in loss; in the
         four invariants 0.8 to 3 times (seed 0), 6 to 9 (seed 1), 2 to 4 (seed 2); in the
         curvature next to the hole 1.9, 4.0, 4.4 times and in its median 2.2, 7.6, 6.2.  Surface
         mass beyond rho = 3: off by about 2e-8 against 5e-9.  Same direction as the one Kerr
         pair (10 times), of that size or smaller.
      2. The weighted chart is reproducible: the difference between the network's fields and the
         exact fields of the cylindrical chart at the same coordinates agrees to three digits
         between the seeds (rms dh 1.91e-2), and the chart point is 1.9e-2 from the matched point
         next to the hole.  So the three runs found the same chart; what differs between them is
         the error, not the gauge.
      3. Two things differ between the two columns: the weight a, and the source of the
         cylindrical gauge (the exact chart is Weyl's, which is not harmonic for h).  The run that
         separates them is the plain harmonic twin, `mn_b1_r100_harm[_s<n>]`
         (`--gauge-source none`, the ordinary centre-of-mass flux), added to phase n; seeds 0, 1,
         2: jobs 1196568, 1196569, 1196570.
         Seed 0, `mn_b1_r100_harm_one`: loss 2.9e-12 (plateau stop at 37250, fresh ratio 1.07);
         invariants in rho 1-3.16 2.8e-7 / 1.0e-7 / 1.2e-7 / 1.5e-7; K inner quarter 8.9e-7,
         median 5.7e-8; surface mass beyond rho = 3 off by 1.2e-8; chart point to matched point
         2.2e-2 next to the hole.  Against the same seed in the cylindrical gauge (4.4e-12; 1.8e-7
         / 1.1e-7 / 1.7e-7 / 1.7e-7; 1.1e-6, 8.1e-8; 5e-9) it is level: lower in loss and
         curvature, higher in e_VV and in the mass.  Against the weighted gauge (7.4e-12; 5.7e-7
         / 1.5e-7 / 2.5e-7 / 1.4e-7; 2.1e-6, 1.8e-7; 2e-8) it is lower in everything but e_ff.
         So in seed 0 it is the weight that costs, not the harmonic condition.
         **Seeds 1 and 2 (jobs 1196569, 1196570; 1.3 h each):**
         | seed | gauge | loss | iterations | e_VV / e_pp / e_Vp / e_ff, rho 1-3.16 | K, inner quarter | K, median | mass beyond rho 3 |
         |---|---|---|---|---|---|---|---|
         | 1 | harmonic | 6.7e-12 | 36750 (plateau) | 5.2e-7 / 2.2e-7 / 2.2e-7 / 2.8e-7 | 8.9e-7 | 8.3e-8 | 7e-9 |
         | 1 | cylindrical | 1.5e-12 | 39250 (cap) | 1.6e-7 / 4.0e-8 / 6.8e-8 / 5.4e-8 | 5.5e-7 | 2.9e-8 | 5e-9 |
         | 1 | weighted | 3.9e-11 | 29000 (plateau) | 9.3e-7 / 3.5e-7 / 5.5e-7 / 4.5e-7 | 2.2e-6 | 2.2e-7 | 2e-8 |
         | 2 | harmonic | 2.9e-12 | 38750 (plateau) | 2.8e-7 / 1.2e-7 / 1.6e-7 / 1.7e-7 | 1.0e-6 | 9.7e-8 | 9e-9 |
         | 2 | cylindrical | 1.7e-12 | 39250 (cap) | 3.3e-7 / 5.9e-8 / 9.7e-8 / 8.1e-8 | 5.5e-7 | 4.2e-8 | 5e-9 |
         | 2 | weighted | 2.0e-11 | 34250 (plateau) | 6.1e-7 / 2.2e-7 / 3.6e-7 / 2.6e-7 | 2.4e-6 | 2.6e-7 | 2e-8 |
         Fresh ratios 1.07, 1.11; four and one rejected blocks (non-finite, all recovered).
         Radius by radius (`compare_mn_gauges.py --labels "harmonic gauge" "cylindrical gauge"`,
         `plots/mn_gauges_harm_profiles.png` / `.json`), harmonic over cylindrical, geometric
         mean per band, seeds 0 / 1 / 2:
         | | rho 1-1.5 | rho 1.5-3.2 | rho 3.2-10 |
         |---|---|---|---|
         | e_VV | 1.3 / 1.7 / 0.9 | 0.7 / 1.3 / 0.9 | 1.5 / 2.0 / 1.0 |
         | e_pp | 0.8 / 5.0 / 1.8 | 1.7 / 3.6 / 1.4 | 1.2 / 3.3 / 1.1 |
         | e_Vp | 1.0 / 2.8 / 1.5 | 1.7 / 2.6 / 1.4 | 1.3 / 2.5 / 1.7 |
         | e_ff | 0.7 / 5.1 / 2.1 | 2.0 / 5.0 / 1.2 | 2.0 / 1.5 / 2.2 |
         | K | 1.0 / 2.5 / 1.3 | 0.6 / 1.7 / 2.1 | 0.9 / 2.2 / 1.8 |
         | surface mass | 0.2 / 11.6 / 3.1 | 1.1 / 2.3 / 2.7 | 1.8 / 0.5 / 2.0 |
         42 of the 54 ratios are above 1, 9 below, 3 at 1.0 (the weighted gauge: 52 above).
         Reading, three seeds: the harmonic gauge is level with the cylindrical one in seeds 0
         and 2 (within a factor 2 either way, both curves interleaved in the figure) and 1.3 to
         5 times worse in seed 1; the weighted gauge is 2 to 13 times worse than the
         cylindrical one in every seed.  So both things cost -- the harmonic condition a
         little (a factor 1 to 2, inside the seed spread), the weight a (the chart it picks)
         clearly more -- and the exact solution's own chart is the best of the three for this
         problem.  Loss and error agree: harmonic 2.9e-12, 6.7e-12, 2.9e-12 against
         cylindrical 4.4e-12, 1.5e-12, 1.7e-12 and weighted 7.4e-12, 3.9e-11, 2.0e-11.
      4. During these runs the rejections of the block rule acted a few times (blocks that came
         back non-finite or above their start); all recovered.
      5. **Radius by radius** (author, 2026-12-11: "put numbers or plots"):
         `scripts/compare_mn_gauges.py` (new) evaluates the four invariant errors (rms over 24
         directions), the curvature error (median) and the surface mass on 25 spheres, for the
         six runs; `plots/mn_gauges_profiles.png` and `.json`.  Weighted over cylindrical, the
         geometric mean of each profile over a band of chart radius, seeds 0 / 1 / 2:
         | | rho 1-1.5 | rho 1.5-3.2 | rho 3.2-10 |
         |---|---|---|---|
         | e_VV | 2.5 / 3.4 / 2.4 | 1.3 / 4.5 / 2.3 | 3.1 / 2.9 / 2.6 |
         | e_pp | 1.0 / 12.6 / 3.8 | 1.9 / 5.8 / 6.0 | 2.0 / 4.3 / 4.1 |
         | e_Vp | 1.2 / 8.4 / 3.5 | 1.7 / 3.9 / 4.8 | 1.7 / 3.6 / 4.6 |
         | e_ff | 0.7 / 8.3 / 3.6 | 1.7 / 8.4 / 2.9 | 1.1 / 3.5 / 4.5 |
         | K | 1.6 / 2.7 / 3.2 | 1.3 / 4.4 / 3.0 | 1.6 / 5.6 / 2.0 |
         | surface mass | 0.6 / 19.5 / 7.1 | 2.3 / 1.8 / 4.3 | 3.5 / 2.0 / 4.3 |
         52 of the 54 ratios are above 1 (the two below are seed 0 at the hole: e_ff and the
         mass).  Sizes in the cylindrical gauge, seed 0, the three bands: e_VV 4.2e-7, 8.4e-8,
         1.8e-8; K 6.0e-6, 4.3e-7, 9.0e-8; mass 3.7e-8, 5.7e-9, 5.5e-9.  Both gauges have their
         error at the hole and the same radial shape; the weighted gauge sits above by a factor
         that does not depend much on the radius.  Beyond rho = 10 the invariant errors are
         those of the matching (item b) and are shaded in the figure.
## A second stage on every paper run (2026-12-09, phases h, f, g)

Author, 2026-12-09: "all of them. We can start with those that use the axisymmetric code, for that
we know the parameters."  No paper run except `kerr_a06_r100_one` had a second stage.

1. **The settings** are those of `kerr_a06_r100_st2_rar` (the stage that took Kerr from 2.2e-8 to
   2.5e-11 in h): no Adam, correction with zero last layer and first-layer scale 3, width 40 at
   32768 + 2048 + 2048 points (twice the first stage's width 20 and 16384 points), residual-selected
   sampling (`--rar-frac 0.5`) redrawn every 100 iterations in blocks of 100, plateau window 40
   blocks, the same-sample block rule written out (`--qn-like-for-like`), cap 40000 iterations.
2. **The problem comes from the first stage's own `config.json`**: `train.py --config-from <run>`
   starts from that file and applies the flags given.  The first stages were made by five scripts
   over three months, so retyping their flags was the likeliest way to solve a slightly different
   problem.  Not inherited: the stage fields, `init_from` and `resume` (the runs made in stages
   carry `init_from = <previous stage>`; the first smoke run tried to load it).  Checks: the 20
   real first-stage configs come back unchanged; with the stage's flags on `kerr_a06_r100_one` the
   result is the config of `kerr_a06_r100_st2_rar` except `adam_plateau_window` (5 for 0, unused
   without Adam); `tests/test_staged_axisym.py` (also a static second stage, which had no test).
   Found on the way: `--pin-h-robin` and `--no-pin-h-robin` shared a destination whose default
   was True, so the field was set True on every call without the second flag; harmless for runs
   typed out, wrong for a copied config.  Default now None.
3. **eps = 0.022 sqrt(final loss of the first stage)**, to one digit.  Calibrated on the one stage
   that exists (1e-8 for `kerr_a06_r100_one`, loss 2.1e-13); in the eight runs with an exact
   solution in the same chart it is 0.3 to 0.5 of the rms error of h, so it needs no exact
   solution and can be used for the quadrupole data.
4. **Phase h, thirteen runs** (`ST2_BASE=<first stage> ... --run h`; `<name>_one` or `<name>_w2`
   gives `<name>_st2_rar`), one job each, submitted 2026-12-09 (jobs 1194697-1194709, multi, 6 h):

   | first stage | its loss | eps | graded by |
   |---|---|---|---|
   | `wr_prod_w2`, `wr_unequal_w2`, `wr_close4_w2`, `wr_close35_w2` (Weyl rods; copied from the hub) | 6.0e-15, 1.1e-14, 1.7e-14, 7.2e-14 | 2e-9, 2e-9, 3e-9, 6e-9 | the report (exact solution), `gh_moments_runs.py` |
   | `ms_s2h_w2`, `ab_none_w2`, `ms_s2d_w2` (quadrupole data, S2 = -1/24, -1/12, -1/6) | 3.2e-12, 1.3e-11, 2.5e-10 | 4e-8, 8e-8, 3e-7 | `grade_rotated.py` and moments against the spectral reference of each amplitude (`specref_nonlinear_fine.npz` in the first stage's directory) |
   | `kerr_a06_one`, `kerr_a06_r100_src_one`, `kerr_a06_wgt_one` | 3.3e-15, 7.0e-13, 1.5e-11 | 1e-9, 2e-8, 9e-8 | `grade_kerr.py`, `kerr_error_multipoles.py` |
   | `mn_b1_one`, `mn_b1_r100_one`, `mn_b1_r100_src_one` | 2.9e-12, 3.3e-11, 2.5e-11 | 4e-8, 1e-7, 1e-7 | `grade_exact.py` |

   What to expect to be limited: the quadrupole stages by the spectral reference (they are graded
   against it; its own accuracy is the question of phase C), and `kerr_a06_one`, already at
   3.3e-15, by double precision (`kerr_a06_r100_st2_rar` went flat at 1.6e-19).
5. **Not in this batch**: the hard end (`hs_025_n65k_w3`, `hs_030_n65k_w3`: width 40 at 65536
   points, so the same rule gives a stage of width 80 at 131072), and the 3-D runs: the tilted
   Manko-Novikov pair (phases f, g, item 14 of the Manko-Novikov section) and the static 3-D ones
   (rotated Weyl, off-axis quadrupole), for which `make_model` still builds the old `StagedNet`.
6. **The tilted probes** (600 iterations, short partition).  Width 60 at 65536 points (job
   1194693): out of device memory at the first residual-selected redraw -- the pool (131072
   points) was evaluated in one piece, twice the training batch.  `residual_weighted_batch` now
   evaluates it in pieces of n_coll points.  Before that the first step had already asked for
   17 GiB in one request, as phases I and J did at this width and point count (they needed the
   platform allocator).  Width 40 (job 1194694): fits one card (1.1 of 17.7 GiB between blocks),
   1.32 s per iteration (600 in 792 s), and its six blocks, each on a newly selected sample, are
   flat: 4.93, 4.86, 4.95, 4.91, 4.98, 4.96 e-10 (start 3.34e-10 on the base sampling).  The Kerr
   stage's first six were 3.64, 3.47, 3.52, 3.47, 3.38, 3.45 e-13, a fall of 5%, before it
   accelerated.  So: it runs and does not diverge; whether it descends is not shown yet.
7. **Two cards** (author, 2026-12-09: "we can submit to a couple of A30, the code already allows
   it").  `--shard-coll` splits the collocation points over the visible devices;
   `residual_weighted_batch` did not know of it: the pool is now evaluated in pieces of
   n_coll / devices points and the base draw is gathered before the selected points are joined
   (`tests/test_shard_coll.py`, two emulated devices: same selection as on one device, the batch
   comes back split, a phase with it runs).  With it:
   a. phases f, g at correction width 60, 65536 points split over two cards (the width-40 jobs
      1194710, 1194711 were cancelled while pending);
   b. phase i, the hard end: `hs_025_n65k_w3` and `hs_030_n65k_w3` (width 40 at 65536) get a stage
      of width 60 at 131072 + 8192 + 8192 points, split.  Twice the width (80) is not possible:
      33125 parameters are an inverse Hessian of 8.8 GB, and the points are not what limits it.
      eps by item 3's rule (3e-7 for -1/4).  Graded against `specref_nonlinear_damp` (-1/4) and
      `specref_nonlinear_big_l20` (-0.30).
   Probes of 300 iterations with `--gres=gpu:2` on the short partition (jobs 1194717, 1194718):
   both fit.  Tilted, width 60: 1342 s for 300 iterations (4.5 s each with the compilation; width
   40 on one card 1.3 s), blocks 4.92, 4.85, 4.94 e-10 -- the same flat start as at width 40;
   fresh loss 3.25e-10 against the first stage's 3.1e-10, errors unchanged (dh 7.99e-7).  Hard end
   -1/4, width 60 at 131072: 1130 s (3.8 s each), blocks 4.31, 3.75, 3.94 e-10, fresh loss
   2.08e-10 against the first stage's 2.18e-10.
   Full runs submitted 2026-12-09, two cards, 48 h, cap 30000 iterations: 1194740 (phase f),
   1194741 (g), 1194742 (i, -1/4), 1194743 (i, -0.30); and on one card the source-free tilted
   stage at width 40, `mn_b1_rot45_r100_st2_rar_w40` (1194744, 20 h), which costs a seventh of
   the width-60 run and says first whether a 3-D stage descends at all.
9. **A node without a GPU.**  `recipe_X_s1` (1194687, ivb10) ran 1.5 h on the CPU: `cuInit(0)
   failed: CUDA_ERROR_UNKNOWN`, and JAX falls back with a warning only.  Cancelled, its partial
   directory moved to `runs/_invalid/mn_b1_r100_s1_one_cpu_ivb10`, resubmitted (1194739); every
   pending job excludes ivb10; the recipe now stops a batch job when JAX sees no GPU.
10. **Results of phase h (2026-12-10).**  Loss of the first stage -> of the stage; the error is rms
   dh, against the exact solution in the same chart unless said otherwise.
   | stage | loss | iterations | error, first stage -> stage | remark |
   |---|---|---|---|---|
   | `kerr_a06_st2_rar` | 3.4e-15 -> 7.7e-21 | 19300 | 3.5e-9 -> 7.0e-12; dV 2.5e-12, dpsi 2.1e-12, mass 4e-12 | flat end |
   | `kerr_a06_r100_src_st2_rar` | 7.5e-13 -> 2.6e-19 | 23300 | 5.9e-8 -> 1.1e-11; dV 2.3e-9 -> 2.8e-13, mass 4e-13 | |
   | `kerr_a06_wgt_st2_rar` (weighted gauge) | 1.7e-11 -> 2.7e-15 | 18000 | no exact solution in this chart; chart-independent errors, rho 1-3.16: e_rr 4.1e-7 -> 9.1e-9, e_cc 1.1e-6 -> 1.9e-8, e_rc 7.4e-7 -> 1.26e-8, e_pp 2.3e-7 -> 2.7e-9; mass 1e-8 -> 2.5e-10 | |
   | `mn_b1_st2_rar` | 3.3e-12 -> 4.0e-20 | 39900 (cap) | 8.6e-8 -> 2.3e-11; dV 9.1e-12, dpsi 5.3e-13, mass 1.8e-11 | fresh loss 3.5 times the training loss |
   | `mn_b1_r100_src_st2_rar` | 2.5e-11 -> 5.4e-15 | 32000 | 2.5e-7 -> 4.3e-9; dV 7.5e-11, mass beyond rho = 10 below 2.3e-11 | fresh loss 11 times |
   | `mn_b1_r100_st2_rar` (source-free) | 3.4e-11 -> 4.2e-12 | 21400 | 2.6e-7 -> 1.6e-7 | no gain: see b |
   | `ms_s2h_st2_rar` (S2 = -1/24) | 3.1e-12 -> 5.0e-17 | 16500 | against the spectral reference: 1.0e-7 -> 3.1e-10 (dlambda 2.7e-9 -> 1.0e-10) | |
   | `ab_none_st2_rar` (S2 = -1/12) | 1.2e-11 -> 1.8e-16 | 24500 | against the spectral reference: 1.45e-7 -> 1.7e-8 (dlambda 7.1e-9 -> 1.9e-9) | see c |
   | `ms_s2d_st2_rar` (S2 = -1/6) | 2.5e-10 -> 1.1e-14 | 26300 | against the spectral reference: 1.86e-6 -> 1.63e-6 (dlambda 2.2e-7 -> 2.3e-7) | see c; fresh loss 16 times |
   | `wr_unequal_st2_rar` | 1.1e-14 -> 1.2e-23 | 40000 (cap) | against the exact solution: rms dh 1.2e-8 -> 7.3e-13, dlambda 3.9e-10 -> 9.5e-14 | resumed (job 1195420) to the cap of 40000: loss 1.2e-23, fresh loss 17 times that |
   | `wr_close4_st2_rar` | 1.7e-14 -> 6.9e-17 | 33400 (plateau) | against the exact solution: rms dh 7.6e-9 -> 3.3e-9, dlambda 4.4e-10 -> 2.4e-10 | first block ROSE to 2.0e-9; resumed with the rule it started with (`ST_OLD=1`), job 1196559; fresh samples 1.9e-16 to 1.5e-11, mean 4e4 times the training loss |
   | `wr_prod_st2_rar` | 5.6e-15 -> 9.1e3 | 200, stalled | failed | see a; redone, item 12 |
   | `wr_close35_st2_rar` | 8.0e-14 -> no step | 0, stalled | failed | see a; redone, item 12 |
   a. **The start of a stage can fail.**  With eps ~ 1e-9 the gradient with respect to the
      correction is tiny next to the loss (`wr_prod`: loss 9e-15, gradient norm 1.4e-15), so a
      step along it from the identity changes the loss by |g|^2 ~ 1e-30, below the rounding of
      the loss itself: the line search sees nothing, expands the step, and either leaves the
      region where the network is finite (`wr_close35`: three blocks in a row, no step taken) or
      hands back a point with a far higher loss, which the block kept (`wr_close4`: 2.5e4 times
      up in block 1, recovered; `kerr_a06`: 7e6 times up in one block, recovered; `wr_prod`: to
      9e3, never recovered).  The block that rises is now rejected (decision block of the
      block-rule section, item e.5), which stops the damage but does not make the first step
      visible.  The first step is now scaled: item 12.
   b. **A stage whose loss stops meaning anything**: `mn_b1_r100_st2_rar`.  Each block gains 70
      to 95% on its own sample (5.2e-11 after block 1, 3.0e-13 after block 100, 4.2e-12 after
      block 214) and the next sample puts it back: the fresh loss is 3.4 times the training loss
      with a spread of 15 between samples.  32768 points no longer represent the loss and the
      network fits each sample.  Why, and what is being tried: item 13.  Its twin with the exact outer source did descend (fresh loss
      still 11 times the training loss).
   c. **The quadrupole stages have probably reached the spectral reference.**  The distance to
      it falls 330 times at S2 = -1/24, 8 times at -1/12 and not at all at -1/6, while the loss
      falls 4 to 5 orders in all three; the distances left, 3e-10, 1.7e-8, 1.6e-6, grow by 55
      and 95 per doubling of the amplitude, as a truncation error of the reference's expansion
      would and as a network error has no reason to.  An inference: the check is the distance
      between the two networks (`scripts/run_difference.py`) or a finer spectral reference.
8. **The same-sample rule is the stuck rule with tolerance zero** (author's question, 2026-12-09):
   the line search accepts only steps that lower the loss, so a block ends below its own start
   whenever it accepted a step, and H is never reset.  All the stages of this section therefore
   run with "never restart"; nothing releases them if they get stuck.
11. **Results of the 3-D stages and of the hard end (2026-12-11; phases f, g, i).**  All ran into
   their iteration cap.
   | stage | first stage | loss | time | rms dh | dV, dpsi |
   |---|---|---|---|---|---|
   | `mn_b1_rot45_r100_st2_rar_w40` (tilted, source-free; width 40, 65536 points, one card) | `mn_b1_rot45_r100_one` | 3.3e-10 -> 2.1e-12 (40000) | 14.8 h | 8.0e-7 -> 6.9e-8 | 2.9e-9, 2.4e-9 |
   | `mn_b1_rot45_r100_st2_rar` (the same at width 60, two cards) | the same | 3.3e-10 -> 3.4e-13 (30000) | 21.5 h | 8.0e-7 -> 2.3e-8 | 9.0e-10, 8.1e-10 |
   | `mn_b1_rot45_r100_src_st2_rar` (tilted, exact source; width 60, two cards) | `mn_b1_rot45_r100_src_one` | 2.8e-10 -> 2.1e-13 (30000) | | 5.4e-7 -> 2.0e-8 | 8.3e-10, 6.3e-10 |
   | `hs_025_n65k_st2_rar` (S2 = -1/4; width 60, 131072 points, two cards) | `hs_025_n65k_w3` | 2.1e-10 -> 1.9e-13 (30000) | | against `specref_nonlinear_damp`: 3.3e-6 -> 3.25e-6 (dlambda 2.0e-7 -> 2.0e-7) | |
   | `hs_030_n65k_st2_rar` (S2 = -0.30) | `hs_030_n65k_w3` | 8.0e-9 -> 1.2e-10 (30000) | | against `specref_nonlinear_big_l20`: 1.6e-5 -> 1.6e-5 (dlambda 1.3e-5 -> 1.4e-5) | |
   a. A 3-D stage works: the error of h falls 12 times at width 40 and 35 times at width 60
      (27 with the exact source), the loss 160 and 1000 times; fresh loss 0.75 of the training
      loss at width 40.  Width 60 on two cards takes 2.6 s per iteration against 1.3 s at width
      40 on one, and gives 3 times less error at three quarters of the iterations.  Surface mass beyond
      rho = 3 right to about 1e-9 (width 40).
   b. At the hard end the loss falls 1000 times (-1/4; fresh loss 3.2 times the training loss)
      and 70 times (-0.30), and the rms distance to the spectral references does not move
      (after the stage it is flat in radius: -1/4, dh 2.1e-6 in the outer bins; -0.30, dlambda
      1.4e-5 in every bin).  With item 10c this makes five amplitudes in a row where the distance stops
      falling at a value that grows with the amplitude while the loss keeps falling by orders:
      3e-10, 1.7e-8, 1.6e-6, 3.3e-6, 1.6e-5 at S2 = -1/24, -1/12, -1/6, -1/4, -0.30.  The reading
      is the same and so is the check that is still owed (the distance between two networks,
      `scripts/run_difference.py`, or a finer spectral reference).  The first-stage numbers of the
      hard end are the paper's (its first-stage directories hold only `report.json`).
12. **The first step of a block that starts from the identity, scaled by the loss (2026-12-11;
   author: "Go ahead and try").**  `--qn-identity-scale loss` (`Config.qn_identity_scale`,
   default `one`): when the block's H is the identity, the optimizer is handed
   H0 = (f / |g|^2) I, f and g being the loss and its gradient at the block's start on the
   block's sample, and rescales it at its first update (`rescale_carried`).  The first trial
   step is then the one that would bring a linear model of the loss to zero, whatever the size
   of the gradient: with the plain identity the first step is -g, which at a stage's start
   changes the loss by |g|^2 ~ 1e-30 (item 10a).  The block's log line carries `[H0 = ... I]`.
   `tests/test_qn_merged.py`: the scale reaches the optimizer; the real optimizer descends from
   it.
   a. Local check, the start of the `wr_prod_w2` stage at 8192 points on the CPU: with the scale
      block 1 makes 100 updates and no skip, 8.7e-15 -> 7.86e-15 (H0 = 3.7e15 I), block 2
      6.57e-15; on the cluster the same start with the plain identity made no update in 99
      tries and the next block went to 9e3.
   b. Recipe: a second stage now runs with `ST_RULE` = the restart rule + `--qn-identity-scale
      loss`, i.e. the SAME block rule as the first training (author, 2026-12-11: "There is no
      reason to have different rules, it is the same algorithm"); item 8's "never restart" in
      the stages is thereby withdrawn.  `ST_OLD=1` gives a stage the settings it had before
      (never restart, plain identity) and is only for resuming a stage that started with them
      (`wr_close4_st2_rar`); `ST_TAG` names a variant.
   c. Runs: phase p redoes the two failed stages (`wr_prod_st2_rar`, `wr_close35_st2_rar`; their
      failed directories are on the cluster under
      `runs/_invalid/*_plain_identity_20261210`): probe of 300 iterations on the short
      partition 1196560, full runs 1196561, 1196562.  Phase q is the check that the scale does
      no harm in a first training: `kerr_a06_r100_restart_idl_one` against
      `kerr_a06_r100_hfix_stuck_one` (5.9e-14), job 1196563.  If it does none, the scale should
      be the default everywhere, for the same reason as b.  Results: pending.
      The probe (1196560, the full stage settings, 32768 points): blocks 8.30e-15, 6.92e-15,
      4.86e-15, 100 updates and no skip in each, fresh loss 0.67 of the training loss -- the
      start that failed with the plain identity now descends.
   d. **Phase q, the first training with the scale (job 1196563): no harm.**
      `kerr_a06_r100_restart_idl_one` against `kerr_a06_r100_hfix_stuck_one` (the same run with
      the plain identity): loss 3.75e-14 against 5.87e-14, fresh ratio 1.03, rms dh 6.9e-9
      against 1.35e-8, dV 7.2e-10 against 6.1e-10, dpsi 2.0e-10 against 2.7e-10; stopped at
      37750 against 38250.  Lower at every stage of the run (5000: 9.3e-11 against 1.6e-10;
      10000: 2.7e-12 against 3.7e-12; 20000: 1.7e-13 against 2.2e-13; 30000: 5.6e-14 against
      8.5e-14).  The factors, 1.6 in loss and 2 in dh, are inside the spread between seeds (2.6
      and 1.3 under this rule), so one run shows no harm and proves no gain.  Ten blocks started
      from the identity, with H0 from 1.6e-6 I (the first block after Adam) to 7.9e-3 I: in a
      first training the plain identity is a step 100 to 1e6 times too long, which the line
      search then has to cut.  Three blocks came back non-finite and were rejected (86, 130,
      142; the partner had one); each followed blocks with a carried H, not a scaled start.
      Done 2026-12-11, after the harmonic twins of phase n had started: the recipe's rule
      (`BLOCK_RULE=restart`, the default) is now the restart rule WITH the scale, in first
      trainings as in stages (author's "it is the same algorithm").  `RULE_RESTART` stays the
      rule without it; the phases that name it (e, j, k, m, q) and phase n keep the plain
      identity their runs were made with, and `BLOCK_RULE=restart_plain` gives it to any other
      phase, to reproduce a run of 2026-12-09 to 2026-12-11.
   e. **Phase p, `wr_close35_st2_rar` (job 1196562): starts now, and stops early.**  Loss 8.0e-14
      -> 3.1e-15, stopped by the plateau rule at 9200 iterations; against the exact solution
      rms dh 3.6e-8 -> 4.1e-9, dlambda 2.0e-9 -> 2.3e-10 (8.6 and 9 times).  From 4000
      iterations on each block gains 94 to 100% on its own sample and the loss between samples
      stays at 3e-15 to 6e-15; of five fresh samples four are at 1 to 5 times the training
      loss and one at 5.4e-12, 1800 times.  The same behaviour as the Manko-Novikov stage of
      item 13, in another problem with the cylindrical gauge source.
   f. **The Weyl stages and their fresh samples.**  All four Weyl tests use the cylindrical gauge
      source, and all their stages show the heavy tail on fresh samples, more the closer the
      inner sphere: `wr_unequal_st2_rar` mean fresh loss 17 times the training loss (error of h
      1.6e4 times lower), `wr_close35_st2_rar` 360 times (8.6 times lower), `wr_close4_st2_rar`
      4e4 times (2.3 times lower).  The stages in harmonic gauges: Kerr 2.4, quadrupole 0.7 to
      16.  One stage with the cylindrical source does not show it: the tilted 3-D
      Manko-Novikov stage at width 40, ratio 0.75, at a loss of 2e-12 -- a hundred to a million
      times above the losses of the stages listed here, where the tail may not yet show.
   g. **Phase p, `wr_prod_st2_rar` (job 1196561): the lowest loss of the project.**  The stage
      that failed with the plain identity (item 10a: no step in 99 tries, then 9e3) now goes
      from 5.6e-15 to **2.1e-21** (2.7e6 times), stopped by the plateau rule at 24400 iterations
      (4.6 h).  Five fresh samples 1.5e-21 to 9.9e-21, mean 2.27 times the training loss: of
      the four Weyl stages (f) this one, with the inner sphere farthest from the rod, shows
      the heavy tail least.  Against the exact solution rms dh 5.7e-9 -> **3.2e-12** (1800 times;
      max 1.6e-7 -> 9.7e-11), dlambda 2.4e-10 -> 6.8e-13 (360 times); residuals rms 3e-8 ->
      3e-11.  Geroch-Hansen M2 5.925927e-3 against the exact 5.925926e-3 (window spread
      2e-8), M1 2e-14, M3 3e-11.  One block rejected (209, ended above its start: 5.5e-21 ->
      1.0e-17) and recovered; no restart.  With `wr_unequal` (error 1.6e4 times lower) this is
      the second Weyl stage that goes orders below its first stage; the two close pairs gain
      2 to 9 times.
13. **Why `mn_b1_r100_st2_rar` does not descend: the cylindrical gauge source next to the axis
   (2026-12-11; author: "can we put some more points or distribute them better?").**
   a. `scripts/residual_where.py <run>` (new): the per-point interior loss on 131072 uniform
      points, how concentrated it is, where it sits, the ten largest points; `--exact` does the
      same for the exact solution (the rounding floor of the residuals).  On the stage: interior
      loss 1.97e-12; the largest 0.01% of the points carry 4.9% of it, 0.1% carry 17%, 1% carry
      36%, 10% carry 62%; half of it sits within |cos(angle from the axis)| > 0.8 and a third in
      rho 1-1.78 next to the axis.  Samples of the training size differ by only 1.1 on uniform
      points: the spread of 15 in item 10b is between RESIDUAL-SELECTED samples.
   b. `scripts/axis_residuals.py <run>` (new): the residuals on the way to the axis at fixed
      radius.  The gauge residual of the network grows like 1/sin(angle) at every radius (r = 30:
      5.4e-6, 5.4e-5, ..., 5.4e-2 at sin = 1e-2, 1e-3, ..., 1e-6) and the other residuals are
      flat.  The same in the first stages `mn_b1_r100_one` and `mn_b1_one`; flat (5e-7) in the
      harmonic-gauge run `kerr_a06_r100_one`.
   c. The cause is the gauge condition itself.  The cylindrical source is
      Gamma^i = (h_rhorho - 1) h^{ij} d_j ln rho_cyl (`weyl.gauge_source_from_metric`), regular
      only because the exact h_rhorho is 1 on the axis.  A network has h_rhorho - 1 = delta there,
      small but not zero, and the residual is delta / rho_cyl.  Its square integrated over
      directions diverges logarithmically: the loss of the continuum problem is infinite for
      every network that is not exact on the axis, a finite sample sees a heavy tail, and
      selecting points by their residual (`--rar-frac`) goes to exactly those points.  More points
      cannot cure that; each redraw then asks for a different delta.  It affects every run with
      the cylindrical gauge source (the Weyl tests and Manko-Novikov, first stages too -- they
      are less sensitive because uniform samples rarely come that close), not the quadrupole
      runs or Kerr, which are in harmonic gauges.
   d. Four variants of the stage, recipe phase r (`ST_PTS`), each differing in one thing from
      `mn_b1_r100_st2_rar_v2` (the stage as the recipe now makes it: item 12b), job 1196564:
      twice the points, `mn_b1_r100_st2_rar_n65k` (1196565); points kept away from the axis,
      `--axis-floor 0.01`, `mn_b1_r100_st2_rar_axf` (1196566) -- collocation points with
      sin(angle from the axis) below the floor are moved onto that cone (`Config.axis_floor`,
      `sample_shell`, follows a tilted axis; `tests/test_axis_floor.py`); uniform points
      without residual selection, `mn_b1_r100_st2_uni` (1196567).
      1. `mn_b1_r100_st2_uni` (uniform points, redrawn every 500, blocks of 250): stopped by
         the plateau rule at 7500 iterations, loss 8.9e-13 (first stage 3.4e-11), rms dh 2.6e-7
         -> 1.27e-7 (2.5e-7 in rho 1-3.16), dV 1.95e-9, dpsi 2.1e-9; invariants in rho 1-3.16
         2.2e-7 / 8.4e-8 / 1.3e-7 / 1.5e-7.  From block 18 on every block gains 99 to 100% on
         its own sample and the loss on the next sample is where it was: the heavy tail of
         item c on uniform samples.  No better than the residual-selected stage of item 10
         (1.6e-7): leaving out the residual selection does not cure it.
      3. `mn_b1_r100_st2_rar_axf` (axis floor 0.01; job 1196566): stopped by the plateau rule
         at 19300 iterations, loss 3.4e-11 -> 5.0e-14; fresh loss 7.2 times the training loss
         (three samples at 4e-14 to 5e-14, two at 6.0e-13 and 1.1e-12).  rms dh 2.6e-7 ->
         1.8e-8 (14 times; 3.6e-8 in rho 1-3.16, 6.5e-10, 2.5e-10, 2.4e-10 beyond), dV 1.6e-10,
         dpsi 2.6e-10; invariants in rho 1-3.16 3.8e-8 / 8.2e-9 / 1.5e-8 / 1.2e-8; surface mass
         right to 1e-9 at the hole and 4e-10 to 4e-12 beyond.  One restart, no rejected block.
         The first stage on this run that gains: the stage of item 10 ended at 1.6e-7.  Whether
         the floor or the new stage settings did it is decided by the unchanged variant, still
         running (7.0e-14 at 20500).
      4. `mn_b1_r100_st2_rar_n65k` (twice the points; job 1196565) FAILED at 12100 iterations,
         loss 5.8e-14, on the GPU's memory: block 122 came back non-finite and was rejected, and
         the evaluation of the next block's starting loss could not allocate 13.8 GiB on the
         24 GiB card ("RESOURCE_EXHAUSTED ... allocator GPU_0_bfc").  One evaluation of the
         loss and gradient at 65536 points takes that one piece, and after the rejected block
         the default allocator had no free piece of that size left.  Resumed from its
         checkpoint with the platform allocator, as phases f, g, i use
         (`XLA_PYTHON_CLIENT_ALLOCATOR=platform`, job 1196622).  Not fixed in the code: a run
         of this size on one card should be given the platform allocator from the start.
      2. `mn_b1_r100_st2_rar_v2` (the stage as the recipe now makes it, no floor; job
         1196564): stopped by the plateau rule at 20900 iterations (2.6 h), loss 3.4e-11 ->
         7.8e-14; five fresh samples 6.1e-14 to 1.3e-13, mean 0.98 of the training loss: no
         heavy tail (the floor variant had 7.2, the uniform one the 99%-per-block behaviour).
         rms dh 2.6e-7 -> 1.38e-8 (19 times; 2.7e-8 in rho 1-3.16, 4.1e-9, 2.5e-10, 7.9e-11
         beyond), dV 8.0e-10, dpsi 9.7e-10; invariants in rho 1-3.16 6.5e-8 / 1.9e-8 / 3.0e-8 /
         2.8e-8; surface mass right to 5e-9 at the hole and 1e-9 to 5e-9 beyond.  No restart,
         no rejected block.  **Verdict: level with the axis-floor variant** (1.8e-8 in h at
         5.0e-14; the floor is 5 times better in dV and dpsi and in rho 3-10, 3 times worse
         beyond rho 30, 2 times better in the invariants): what item 10b saw (3.0e-13 at best,
         then 4.2e-12) was the old stage settings -- plain identity, a block that rises kept --
         and not the axis.  The floor stays an option (`--axis-floor`) and is not part of the
         recipe.  Item c's analysis stands (the gauge residual ~ delta / rho_cyl at the axis);
         at these losses it does not show on 65536-point samples.
         Twice the points (`mn_b1_r100_st2_rar_n65k`, resumed as job 1196622): at 14500
         iterations 3.3e-14 to 4.9e-14 on its selected samples, still running (2026-12-11).  At 22100
         iterations (21:55 UTC): 1.0e-14, no rejected block since the resume.
         **Finished** (6.7 h): stopped by the plateau rule at 29200 iterations, loss 3.8e-14 (at
         the resume) -> 1.28e-14; five fresh samples 1.1e-14 to 7.6e-14, mean 2.4 times the
         training loss.  `grade_exact.json`: rms dh 6.2e-9 (1.2e-8 in rho 1-3.16, 2.1e-10,
         3.2e-11, 2.7e-11 beyond), dV 7.4e-11, dpsi 5.1e-11; invariants in rho 1-3.16 1.6e-8 /
         3.4e-9 / 6.0e-9 / 2.0e-9 (`_v2`: 6.5e-8 / 1.9e-8 / 3.0e-8 / 2.8e-8: 4 to 14 times); surface mass right to 6e-10 at the hole and 3e-11 to 5e-11
         beyond.  Against the 65536-point stage `_v2` (1.38e-8; 2.7e-8, 4.1e-9, 2.5e-10,
         7.9e-11; dV 8.0e-10, dpsi 9.7e-10): 2.2 times closer in h over the shell, 20 times in
         rho 3-10, 8 times in 10-30, 11 times in dV and 19 in dpsi; 42 times closer in h than
         the first stage (2.6e-7).  Twice the points did help this stage (the author's 91.2),
         at 3 times the time per iteration (1.4 s against 0.45 s); what is left sits next to
         the hole.
   e. A cure at the root, not made: in the ansatz
      h_ij = (1 + a) delta_ij + b n_i n_j + c (n_i z_j + z_i n_j) + d z_i z_j one has
      h_phiphi = (1 + a) rho_cyl^2 and h_rhorho - 1 = a + b sin^2(angle), while the chart of the
      cylindrical gauge is Weyl's, where h_phiphi = rho_cyl^2: a = 0 identically.  With a set
      to zero in the network the source is b rho_cyl^2 / r^2 times d ln rho_cyl, regular.  It needs
      a new first training (a stage cannot remove the a of its first stage) and applies to the
      aligned runs only.
14. **The spectral references are the less accurate side of the comparison at S2 = -1/12 and
   beyond (2026-12-11; author: "the spectral reference or something in between is not that
   accurate for the comparison").**  Confirmed, three ways.
   a. **A finer spectral reference at S2 = -1/12.**  `specref_nonlinear_l14` (l <= 14, 48
      radial, 1824 unknowns; made 2026-11-07, VERIFICATION.md item C) differs from the
      reference used for the gradings, `specref_nonlinear_fine` (l <= 10, 36 radial), by rms
      dh 1.71e-8, dlambda 1.92e-9; by region 3.51e-8, 2.74e-9, 2.56e-9, 2.60e-9.  The stage
      `ab_none_st2_rar` is at 1.73e-8, 1.89e-9 from the l <= 10 reference; by region 3.54e-8,
      2.77e-9, 2.58e-9, 2.62e-9: the same numbers to 1%, in every region.  Against the l <= 14
      reference the stage is at **rms dh 4.71e-10, dlambda 4.38e-11** (by region 9.7e-10,
      8.2e-11, 2.3e-11, 2.4e-11), the first stage `ab_none_w2` at 1.44e-7, 5.75e-9.  So the
      stage lowers the error of h 300 times at -1/12, as at -1/24 (330), and the 1.7e-8 of
      item 10 was the error of the l <= 10 reference.
   b. **The spectral reference through the network's own loss.**  `scripts/fresh_sample_loss.py
      <run> --ref <npz>` (new option) evaluates the run's loss function on the spectral field,
      on the run's fresh samples.  (The reference's own figure, `info.steps[-1].loss` of its
      json, is the same loss on the 2500 to 4000 points it was fitted on.)
      | S2 | spectral reference | its loss, own points | its loss, fresh samples | first stage, fresh | stage, fresh |
      |---|---|---|---|---|---|
      | -1/24 | `fine` (l <= 10, 36 radial) | 4.0e-17 | 4.6e-16 | 3.2e-12 (training) | 3.8e-17 |
      | -1/12 | `fine` | 1.6e-13 | 5.0e-13 | 1.2e-11 | 1.2e-16 |
      | -1/12 | `l14` (l <= 14, 48 radial) | 1.6e-18 | 2.1e-17 | | |
      | -1/24 | `l14` (l <= 14, 48 radial; item e) | 3.4e-23 | 9.9e-22 (8.0e-22 to 1.4e-21) | | 3.8e-17 |
      | -1/6 | `l14` (l <= 14, 48 radial; item e) | 2.3e-13 | 7.0e-12 (1.6e-12 to 1.2e-11) | | 1.9e-13 |
      | -1/6 | `fine` | 1.4e-9 | 6.9e-9 | 2.5e-10 (training) | 1.9e-13 |
      | -1/4 | `damp` (l <= 14, 48 radial) | 2.1e-9 | 2.9e-6 | 2.1e-10 | 6.0e-13 |
      | -0.30 | `big_l20` (l <= 20, 48 radial) | 5.3e-9 | 0.26 (three samples: 7.2e-4, 0.45, 0.32) | 1.7e-7 | 1.5e-10 |
      At -1/12 the l <= 10 reference satisfies the equations 4000 times worse than the stage,
      and the l <= 14 one 6 times better: the grading against l <= 14 is a grading of the
      network.  At -1/6 the reference is 27 times worse than the FIRST stage and 4e4 times
      worse than the stage; at -1/4, 1e4 and 5e6 times, and its loss on fresh points is 1400
      times its loss on its own 4000 points: there the least-squares solution fits its
      collocation points.  At -1/24 reference and stage are within a factor 12, the reference
      the worse one.  At -0.30 the l <= 20 reference, 5.3e-9 on its own 4000 points, has a
      loss of order 0.1 on samples of 65536 points, with a spread of 600 between three
      samples: a few points carry it.  Its fields are within 1.6e-5 of the network's, so this
      is not a wrong solution but one that oscillates between its collocation points at the
      scale of its highest modes, which two derivatives and the rho^4 weights magnify; as a
      solution of the equations it is not usable at that level, as a yardstick only to about
      the 1e-5 it shows.
   c. **Two networks against each other** (`scripts/run_difference.py <first stage> <stage>`).
      At -1/4 the first stage and its stage differ by rms dh 6.7e-7 over the shell and by
      7.2e-8, 5.3e-9, 2.1e-9 in rho 3-10, 10-30, 30-100, where BOTH are 2.1e-6 to 2.3e-6 from
      the spectral reference; in dlambda 2.4e-8 against 2.0e-7.  At -0.30: 4.5e-6 (3.8e-8 and
      3.2e-8 in the two outer regions, against 2.9e-6 and 3.8e-6), dlambda 5.6e-7 against
      1.3e-5.  At -1/6: 7.8e-7 against 1.86e-6 and 1.63e-6.  A stage is built on its first
      stage, so a mode the loss does not see would be common to both; with a and b that is not
      the reading needed here.
   d. **Consequences.**  (1) The distances quoted so far at S2 = -1/6, -1/4 and -0.30 (first
      stages and stages, in these notes and in the paper's hard-end paragraph: 1.9e-6, 3.3e-6,
      1.6e-5 in h; 2.2e-7, 2.0e-7, 1.3e-5 in lambda) are errors of the spectral references, i.e.
      upper bounds for the networks, not their errors.  (2) Item 10c's inference is confirmed
      at -1/12 and its "probably" can go; item 11b likewise.  (3) By the difference of the two
      networks (c), the first-stage errors are about 8e-7 (-1/6), 7e-7 (-1/4) and 4.5e-6
      (-0.30) in h, if the stages are much better, which their losses say and no reference yet
      shows.
   e. **Finer spectral references queued** (Mendieta, `mendieta_specref.sbatch`, the settings
      of the l <= 14 reference at -1/12: 4000 + 600 points, 14 Gauss-Newton steps): l <= 14, 48
      radial at -1/6 (`ms_s2d_w2`, tag `l14`, job 1196601) and at -1/24 (`ms_s2h_w2`, 1196602);
      l <= 20, 48 radial at -1/4 (`ms_s2_025_w2`, tag `big_l20`, 1196603).  Nothing queued at
      -0.30, where l <= 20 already stalls at 5e-9 on its own points.  The l <= 14 reference
      of -1/12 was copied from the hub's disk to the cluster.
      **Results (2026-12-11), l <= 14 at -1/24 and -1/6** (`specref_nonlinear_l14.npz` in
      `ms_s2h_w2`, `ms_s2d_w2`; 37 and 41 min on one A30; copied to the mini and graded there
      with `grade_rotated.py --tag l14` and `compare_refs.py --out fine_vs_l14`):
      | S2 | reference, its loss on its own points | l <= 10 minus l <= 14, dh / dlambda | first stage: to l <= 10 -> to l <= 14 | stage: to l <= 10 -> to l <= 14 |
      |---|---|---|---|---|
      | -1/24 | `l14` 3.4e-23 (`fine` 4.0e-17) | 2.90e-10 / 1.09e-10 | 1.0e-7, 2.7e-9 -> 1.04e-7, 2.64e-9 | 3.12e-10, 1.00e-10 -> **1.88e-10, 2.66e-11** |
      | -1/12 (item a) | `l14` 1.6e-18 (`fine` 1.6e-13) | 1.71e-8 / 1.92e-9 | 1.45e-7, 7.1e-9 -> 1.44e-7, 5.8e-9 | 1.73e-8, 1.89e-9 -> **4.71e-10, 4.38e-11** |
      | -1/6 | `l14` 2.3e-13 (`fine` 1.4e-9) | 1.63e-6 / 2.28e-7 | 1.9e-6, 2.2e-7 -> **7.77e-7, 3.87e-8** | 1.63e-6, 2.27e-7 -> **3.00e-8, 4.06e-9** |
      1. At both amplitudes the stage's distance to the l <= 10 reference equals, to three
         digits, the difference between the two references (1.629e-6 against 1.63e-6 at -1/6;
         3.12e-10 against 2.90e-10 at -1/24): those distances were the l <= 10 reference's
         truncation error, as item 10c inferred and item a found at -1/12.
      2. Against the l <= 14 reference the stage lowers the error of h 550 times at -1/24
         (dlambda 100 times), 300 at -1/12, 26 at -1/6 (dlambda 10 times).  By region at
         -1/24: dh 3.8e-10, 6.4e-11, 1.3e-11, 9.0e-12 (rho 1-3, 3-10, 10-30, 30-100); at -1/6:
         6.0e-8, 8.1e-9, 8.1e-9, 8.5e-9 -- flat beyond rho = 3 where the first stage is 7.3e-8,
         1.2e-8, 1.0e-8.  Through the stage's own loss on its fresh samples (item b, rows
         added) the l <= 14 reference at -1/6 is at 7.0e-12, 37 times the stage's fresh loss
         (its 2.3e-13 on its own points was 30 times better than on fresh samples): at -1/6
         the 3e-8 is still a bound set by the reference, not the network's error, and a
         reference with more modes is needed there.  At -1/24 the reference is at 9.9e-22
         against the stage's 3.8e-17, 4e4 times below it, and the 1.9e-10 is the network's.
      3. The first-stage error at -1/6 predicted from the difference of the two networks (d.3,
         "about 8e-7") is 7.8e-7 against the l <= 14 reference.
      4. **For the paper** (hard-end paragraph, "2.5e-10, 2.2e-7 and 1.9e-6 at -1/6"): the
         two distances are the l <= 10 reference's errors; the width-20 network is 3.9e-8 in
         lambda and 7.8e-7 in h from the l <= 14 reference, and its mass agreement should be
         re-read against that reference too.  Open item 11.
      6. **The two stages on one plot** (author: "put first and second stages on a unique
         plot"): `scripts/plot_stages_vs_specref.py --pair <first> <second> <label> ...` (new)
         draws the angular-rms error profiles saved by `stationary.specref` for both stages of
         each amplitude, lambda and h, the first stage dashed and the second solid, the size of
         the perturbation dotted: `plots/stages_vs_specref.png` (-1/24, -1/12, -1/6 against the
         l <= 14 references; the stages' profiles were made with `stationary.specref <stage>
         --nonlinear --tag l14 --reuse` after copying the first stage's `.npz` into the stage's
         directory).  At -1/24 and -1/12 the second stage lies two to three orders below the
         first at every radius; at -1/6 it flattens at 5e-9 in lambda and 8e-9 in h beyond
         rho = 3, the reference's floor (item 2), while the first stage is 10 to 100 times
         above it.  Author: "add the -1/4 stages to the combined plot": the width-60 pair
         `hs_025_n65k_w3` / `hs_025_n65k_st2_rar` against the l <= 20 reference (`big_l20`; a
         pair names its reference as "LABEL@TAG") is the fourth amplitude: both stages on the
         flat 2.3e-7 in h beyond rho = 3 and 5e-8 in lambda growing outward (item 8), apart
         only inside rho = 3.
      7. **Is the -1/6 reference the right one?** (author, on the plot of item 6: "the 1/6 is
         not behaving correctly").  It is the right problem (`runs/ms_s2d_w2/config.json`:
         S2 = -1/6, rho_out 100, the chart the stage is in; the stage carries `stage_base =
         runs/ms_s2d_w2`), with the settings of the l <= 14 references of -1/12 and -1/24
         (l = 0..14 even, 48 radial, 4000 + 600 points, Gauss-Newton), and the three were made
         by the same script.  It is not resolved enough: its Gauss-Newton stops where the
         linearised residual equals the actual one (|r0 + J dc| = |r(c)| = 4.8e-7 from step 6
         on, loss 2.3e-13; at -1/12 the same basis reaches 1.6e-18 and at -1/24 3.4e-23), i.e.
         the basis cannot represent the solution to better than that, and its far field is not
         a clean decaying tail: Robin(P) of its l = 0 part is -3.3e-8 and -3.1e-8 at rho = 50
         and 70 (at -1/12 and -1/24, -1.5e-9, -2.8e-10 and -1.4e-9, -2.3e-10: falling like
         rho^-4), and the l = 2 part changes sign there.  That is the flat 8e-9 in h beyond
         rho = 3 and the error in lambda that grows with the radius in item 6: features of the
         reference, which the second stage (fresh loss 1.9e-13 against the reference's 7.0e-12
         on the same points) does not have.  What would settle it: two finer references on
         `ms_s2d_w2`, one with more angular modes (l <= 20, 48 radial, tag `big_l20`, the
         -1/4 settings) and one with more radial modes (l <= 14, 64 radial, tag `l14_r64`),
         to see which truncation sets the floor; about an hour each on one A30.
         Author: "are you including in the loss for the reference the fixing for the center of
         mass and rotations? if so try a larger basis".  The reference's residual is
         `losses.residual_vector` with the run's own config, so the centre-of-mass and rotation
         rows ARE in it (`com`, `rot` rows, with the run's weights) -- but the basis is
         axisymmetric and reflection-even (l = 0, 2, 4, ...), which has no translation (l = 1)
         and no rotation mode, so both fluxes vanish identically for every member of the basis
         and those rows neither constrain nor limit the fit.  What limits it is the truncation.
         Queued (Mendieta, `mendieta_specref.sbatch` on `runs/ms_s2d_w2`, 2026-12-11 19:30
         UTC): l <= 20, 48 radial (tag `big_l20`, job 1196769); l <= 14, 64 radial (`l14_r64`,
         1196770); l <= 20, 64 radial with 6000 + 800 points (`l20_r64`, 1196771).
         THOSE THREE WERE WRONG: passed as `sbatch --export=ALL,SPECREF_ARGS="--ls 0,2,...",...`,
         and `--export` splits at the commas of the mode list, so the jobs ran with `--ls 0`, 32
         radial, no tag settings (l = (0,), 96 unknowns, 12 min each, |r| stuck at 0.76) and
         wrote `specref_nonlinear_{big_l20,l14_r64,l20_r64}.*` into `runs/ms_s2d_w2` (deleted
         2026-12-11 20:55 UTC; one resubmission, 1196801, had already found the json and
         skipped).  The same mistake at -1/4 (1196772, 1196773) was cancelled before it wrote.
         Resubmitted with the variables exported in the shell, as the earlier reference jobs
         were (`export SPECREF_ARGS=... SPECREF_TAG=...; sbatch -J ... mendieta_specref.sbatch
         <run>`): -1/6 `l14_r64` 1196802, `l20_r64` 1196803, `big_l20` 1196806; -1/4 `l14_r64`
         1196804, `l20_r64` 1196805.  A job's first `[specref] modes l = ...` line is the check.
         Results so far (2026-12-11 21:40 UTC):
         - `l14_r64` at -1/6 (1196802, 45 min, peak 5.6 GB): Gauss-Newton stalls at |r| = 6.2e-7
           (loss 3.9e-13) -- no better than 48 radial (4.8e-7) -- with cond(J) = 1.2e13 against
           1.5e11, i.e. above the truncation `--rcond 1e-13`, and the fit it leaves is 4.2e-5
           from the first stage in h (1.5e-6 in lambda) where the 48-radial one is 7.8e-7: the
           truncated directions are oscillations between the collocation points.  Not a
           yardstick.  So more radial modes at 4000 points lower nothing and spoil the
           conditioning; the floor of item 7 is not the radial truncation as such.
         - `l20_r64` at -1/6 (1196803): Newton 0 took 1290 s at 10.3 GB (cond 5.3e13), Newton 1
           failed to allocate 8 GiB on the card: FAILED.  Its twin at -1/4 (1196805) cancelled
           before it started.  A 64-radial basis would need `XLA_PYTHON_CLIENT_ALLOCATOR=platform`
           or fewer points, and a smaller `--rcond` or a better-conditioned radial basis, before
           it is worth running again.
         - `l14_r64` at -1/4 (1196804, 48 min): does not converge at all -- after 14 Gauss-Newton
           steps with the step cut to 1/8, |r| = 3.9e-2 (loss 1.5e-3), cond 6.5e12, 1.1e-2 from
           the network in h: the ill-conditioned 64-radial basis does not even find the solution
           at the hard end.  The 64-radial route is closed as it stands.
         - Pending: `big_l20` at -1/6 (1196806; the one with a precedent: at -1/4, l <= 20 lowered
           the reference's own loss 1700 times).
         State at 2026-12-11 21:55 UTC (read from the job logs, not yet graded against the
         stages):
         - -1/6 `l14_r64` (1196802, 45 min; first line: l = 0..14, 64 radial, 2432 unknowns,
           60418 rows): Gauss-Newton stalls at |r| = 6.23e-7, loss 3.9e-13 on its own points --
           no lower than with 48 radial (4.8e-7, 2.3e-13) -- with cond(J) 1.2e13, and the first
           stage `ms_s2d_w2` is at rms dh 4.2e-5, dlambda 1.5e-6 from it, against 7.8e-7 and
           3.9e-8 from the 48-radial reference.  More radial modes on the same 4000 + 600
           points made the reference WORSE between its points, not better: not usable as it
           is, and the radial truncation is not what sets the -1/6 floor.
         - -1/6 `l20_r64` (1196803): FAILED on the GPU's memory after its first step (3392
           unknowns, 89218 rows; that step took 1290 s; "RESOURCE_EXHAUSTED ... 7.97GiB",
           host memory 22 GB).  1196805 (-1/4, the same size) will meet the same limit.
         - -1/4 `l14_r64` (1196804): finished, not converged (the entry above: |r| 3.9e-2, loss
           1.5e-3 after 14 damped steps; first stage rms dh 1.1e-2, dlambda 4.8e-3 from it).
         - -1/6 `big_l20` (1196806): finished, converged; item 11.  -1/4 `l20_r64` (1196805): cancelled at the
           author's word (2026-12-11), since it is the size that ran out of memory at -1/6; the
           l <= 20, 48-radial reference at -1/4 is `big_l20` of item 8 (job 1196603), already made.
      9. **More collocation points for the reference?** (author, 2026-12-11: "would more
         collocation points help? is it feasible?").  The references are least-squares fits
         on 4000 interior + 600 boundary random points: at l <= 20, 48 radial that is 528
         (radial x angular) modes per field, 7.6 points per mode, and their loss on fresh
         points is far above their loss on their own points (item b: 30 times at -1/6 with
         l <= 14, 1400 times at -1/4 with l <= 14), which is what too few points look like.
         Feasible: the Jacobian is rows x unknowns doubles (60418 x 2544 = 1.2 GB now; host
         memory of the least-squares step about 16 times that, GPU peak 5 GB); twice the
         points is 2.5 GB, about 40 GB on the host of a 64 GB node and 10 GB on the card --
         the size of the l <= 20, 64-radial job that failed, which had the default allocator.
         Test queued: l <= 20, 48 radial with 8000 + 1200 points at -1/4, platform allocator,
         58 GB (`big_l20_n8k` on `ms_s2_025_w2`, job 1196865; variables exported in the shell).
         What it should show if points are the limit: a higher loss on its own points, a lower
         one on fresh points, and the flat 2.3e-7 beyond rho = 3 going down.
         Result (1196865, 91 min, ran without a memory failure: twice the points IS feasible on
         one A30 with the platform allocator; first line right: l = 0..20, 48 radial, 2544
         unknowns, 120818 rows; 1109 s for the first step, 62 s for each further one): **not
         converged in its 14 steps**, so no answer yet.  Steps 1 to 11 were damped (0.06 to
         0.5) and moved the loss only from 0.98 to 0.043; step 13, a full step, took it from
         2.8e-2 to 7.3e-6 (|r| 2.7e-3), where the iteration count ended.  As it stands it is
         3.8e-4 in h and 1.3e-5 in lambda from the first stage and useless as a yardstick.
         Resubmitted with the same points and 26 steps (tag `big_l20_n8k_it26`, job 1198183,
         2026-12-13); the first 14 steps repeat (same seed).
         **Result of the 26-step run (79 min): converged, and the answer is no -- twice the
         points do not help.**  Gauss-Newton stops moving at step 16: |r| = 3.9e-6, loss
         1.52e-11 on its own 8000 + 1200 points (4000 + 600 points: 1.09e-6, 1.19e-12), cond(J)
         2.9e11.  Far field no cleaner: Robin(P) of l = 0 flat at -1.4e-6 from rho = 20 to 70
         (4000 points: -3.5e-7), P2 slope -3.00 to -3.08, -3.5 at 100.  Graded on the mini
         (`grade_rotated.py --tag big_l20_n8k_it26`), with the 4000-point `big_l20` numbers of
         item 8 in brackets:
         | | dh | dlambda | dh by region | dlambda by region |
         |---|---|---|---|---|
         | first stage `hs_025_n65k_w3` | 8.74e-7 (7.24e-7) | 1.66e-7 (5.3e-8) | 1.47e-6, 5.65e-7, 5.67e-7, 6.02e-7 (1.44e-6, 2.31e-7, 2.28e-7, 2.35e-7) | 8.5e-8, 1.3e-7, 1.9e-7, 2.2e-7 (6.4e-8, 4.0e-8, 5.0e-8, 5.5e-8) |
         | second stage `hs_025_n65k_st2_rar` | 5.83e-7 (2.65e-7) | 1.60e-7 (4.2e-8) | 5.97e-7, 5.66e-7, 5.65e-7, 6.01e-7 (3.59e-7, 2.26e-7, 2.26e-7, 2.34e-7) | 4.9e-8, 1.3e-7, 1.9e-7, 2.2e-7 (2.5e-8, 3.7e-8, 4.7e-8, 5.2e-8) |
         (the width-20 network `ms_s2_025_w2`: 6.58e-6, 4.08e-7; unchanged, its own error.)  Of
         the three things points would have shown, one happened (a higher loss on its own
         points, 13 times) and the decisive one went the other way: the flat distance of both
         stages beyond rho = 3 went UP, from 2.3e-7 to 5.7e-7 in h and from 4e-8..5e-8 to
         1.3e-7..2.2e-7 in lambda, and the two stages still sit on it together to three digits.
         The floor moves when the reference's points change and the networks do not move
         relative to each other: it is the reference's, once more.  Reading (mine): this basis,
         l <= 20 with 48 radial modes, cannot hold the -1/4 solution to better than a few 1e-7;
         on 4000 points it fits its points more closely than it fits the solution, on 8000 it
         is forced nearer its true level (0.056 sqrt(1.5e-11) = 2.2e-7 by item 15's rule).  The
         reference's loss on fresh samples was not computed.  A better -1/4 reference needs
         a larger basis that converges (item 7: 64 radial modes do not, as built), not more
         points.
      10. **The two stages compared on geometric invariants** (author, 2026-12-11: "we also can
         compute the geometric invariants and compare them for the two stages").
         `scripts/compare_stage_invariants.py` (new): a static axisymmetric solution has two
         scalars that label its points, lambda and s = h(d_phi, d_phi) (the squared norm of the
         axial Killing vector in h, Weyl's rho^2); for a chart point of one solution the script
         finds the point of the other with the same (lambda, s) (Newton in (rho_cyl^2, z),
         started at the same chart point) and compares there |dlambda|^2_h, |d sqrt(s)|^2_h,
         dlambda . d sqrt(s) -- with (lambda, sqrt(s), phi) as coordinates, all of h^{-1} -- and
         the Kretschmann scalar of g = -lambda dt^2 + h / lambda, as relative differences; it
         also gives the distance between the two charts.  Three pairs per amplitude: first
         stage against second stage (no spectral reference in it), and each stage against the
         spectral reference (l <= 14 at -1/24, -1/12, -1/6; l <= 20 at -1/4, where the first stage has width 40 on 65536 points and the second width 60 on 131072).
         21 spheres x 12 directions, every point matched.  `plots/stage_invariants.png`,
         `.json`.  Relative difference of |dlambda|^2 and of K, rms per region:
         | S2 | region | first - second | first - spectral ref. | second - spectral ref. |
         |---|---|---|---|---|
         | -1/24 | rho 1-3 | 6.5e-7, 4.0e-6 | 6.5e-7, 4.0e-6 | 2.6e-9, 2.8e-8 |
         | | 3-10 | 4.0e-8, 1.0e-7 | 4.0e-8, 9.9e-8 | 3.3e-10, 8.3e-10 |
         | | 10-30 | 1.7e-8, 2.6e-8 | 1.7e-8, 2.5e-8 | 2.4e-10, 5.4e-10 |
         | | 30-100 | 8.2e-8, 6.9e-8 | 8.2e-8, 6.9e-8 | 8.6e-10, 6.4e-10 |
         | -1/12 | 1-3 | 1.7e-6, 8.3e-6 | 1.7e-6, 8.2e-6 | 6.7e-9, 7.7e-8 |
         | | 3-10 | 1.1e-7, 4.4e-7 | 1.1e-7, 4.4e-7 | 5.4e-10, 1.3e-9 |
         | | 10-30 | 1.2e-7, 2.2e-7 | 1.2e-7, 2.2e-7 | 8.1e-10, 1.4e-9 |
         | | 30-100 | 4.1e-7, 5.5e-7 | 4.1e-7, 5.4e-7 | 2.0e-9, 3.1e-9 |
         | -1/6 | 1-3 | 6.2e-6, 3.4e-5 | 5.6e-6, 3.0e-5 | 8.7e-7, 9.0e-6 |
         | | 3-10 | 2.6e-7, 8.6e-7 | 3.3e-7, 9.1e-7 | 9.2e-8, 1.3e-7 |
         | | 10-30 | 3.1e-7, 5.6e-7 | 6.0e-7, 9.9e-7 | 3.0e-7, 4.4e-7 |
         | | 30-100 | 5.8e-7, 9.0e-7 | 1.6e-6, 2.6e-6 | 1.0e-6, 1.7e-6 |
         | -1/4 | 1-3 | 4.0e-6, 1.7e-5 | 1.3e-5, 2.8e-5 | 1.1e-5, 3.2e-5 |
         | | 3-10 | 1.4e-7, 1.1e-6 | 9.3e-7, 1.7e-6 | 8.7e-7, 1.2e-6 |
         | | 10-30 | 2.0e-7, 2.7e-7 | 3.0e-6, 4.4e-6 | 2.8e-6, 4.2e-6 |
         | | 30-100 | 7.4e-7, 1.1e-6 | 1.7e-5, 1.6e-5 | 1.7e-5, 1.5e-5 |
         a. -1/24 and -1/12: the three agree.  "First against second" and "first against
            spectral reference" coincide to two digits at every radius (the two curves lie on
            each other in the figure), and the second stage is 50 to 250 times closer to the
            spectral reference than the first, in every invariant and every region.  The chart-dependent
            gradings said the same (550 and 300 times in h): nothing of it was a gauge effect.
         b. -1/6: the second stage is closer to the spectral reference than the first only
            inside rho ~ 20 (7 times in rho 1-3, 4 in 3-10); its distance to the reference grows
            like the radius, from 3e-8 at rho = 2 to 1.6e-6 at 100, and beyond rho ~ 20 the two
            networks agree with each other better than either agrees with the reference.
            (Superseded by the l <= 20 reference: item 14b.)
         c. -1/4: both stages are equally far from the l <= 20 reference everywhere beyond
            rho = 3 (the two curves coincide), on a distance that grows like rho^1.3 up to
            2e-5, while the two networks agree with each other 6 to 23 times better (1.4e-7 to
            7.4e-7 in |dlambda|^2).  That is the reference's far field, now seen without any
            chart: item 8's flat 2.3e-7 in h was the same thing.  A spike at rho = 2 in all
            three curves, the network pair included: the comparison itself is ill-conditioned
            there -- looked into in item 12: the two labels stop being coordinates.
         d. The distance between the charts of the two stages is 1e-7 to 1e-5 (first to
            second), growing outward: the first stage's error has a gauge part of that size.
         e. What the two-network curve is: an estimate of the FIRST stage's error if the
            second is much better, which a and the losses say; it is not an estimate of the
            second stage's error.  For that, at -1/6 and -1/4, a better reference is still
            needed (item 9's test), or a second stage from another seed.
      11. **l <= 20, 48 radial at -1/6 (`big_l20` on `ms_s2d_w2`, job 1196806, 89 min): it
         converges, and it resolves the second stage.**  Gauss-Newton reaches |r| = 2.4e-9,
         loss 5.8e-18 on its own points in 8 steps (l <= 14: 4.8e-7, 2.3e-13), cond(J) 6.9e11;
         far field clean (P2 slope -3.00 from rho = 20 on, Robin(P) of l = 0 at rho = 30, 50,
         70: -1.6e-8, 3.2e-9, 4.7e-9; at -1/4 the same basis leaves a flat -3.5e-7).  Graded on
         the mini (`grade_rotated.py --tag big_l20`), rms over the shell and by region (rho
         1-3, 3-10, 10-30, 30-100):
         | | dh | dlambda | dh by region | dlambda by region |
         |---|---|---|---|---|
         | first stage `ms_s2d_w2` | 7.75e-7 | 3.69e-8 | 1.60e-6, 7.3e-8, 8.8e-9, 6.0e-9 | 7.3e-8, 2.0e-8, 8.1e-9, 3.2e-9 |
         | second stage `ms_s2d_st2_rar` | 4.15e-9 | 5.87e-10 | 6.0e-9, 3.3e-9, 3.3e-9, 3.5e-9 | 4.9e-10, 3.3e-10, 6.3e-10, 7.8e-10 |
         The second stage is 187 times closer in h and 63 times in lambda (against l <= 14 it
         was 3.0e-8, 4.1e-9: 7 times closer than that reference could show), and the first
         stage's distance to this reference equals its distance to the second stage (item c:
         7.75e-7, 3.69e-8) to three digits.  The -1/6 error of the second stage is now a
         measurement at the 4e-9 level, no longer a bound set by the reference; whose the flat
         3.3e-9 in h beyond rho = 3 is (at -1/12 the stage is 4.7e-10 from its reference) is
         not decided.  This reference through the network's loss on fresh samples (item b's
         column; `fresh_sample_loss.py runs/ms_s2d_st2_rar --ref ...`, 2026-12-13): 1.2e-14,
         1.3e-13, 2.0e-13, 1.4e-13, 9.1e-15 (mean 9.8e-14, median 1.3e-13), against 5.8e-18 on
         its own points.  The second stage on the SAME five samples: 1.0e-14, 6.3e-14, 7.4e-13,
         1.1e-13, 7.6e-15 (median 6.3e-14).  Two things follow.  By the loss on new points the
         l <= 20 reference is no better than the second stage (with l <= 14 it was 7.0e-12, 100
         times worse than the stage: l <= 20 gained those two orders and no more), so the
         4.1e-9 between them is the distance between two approximations of equal standing, an
         estimate of the error of either and not a measurement of the stage's.  And the two
         follow each other sample by sample (both near 1e-14 on the first and last sample,
         both near 1e-13 on the other three): what sets the loss on those three samples is
         common to an l <= 20 spectral fit and a network, i.e. it is where the points fall and
         not which approximation is used.  Not looked into (item 13c: both are 100 or more
         times worse on the inner sphere than next to it, at this amplitude and at -1/4 only;
         points drawn very close to that sphere are the first suspect).
         The angular truncation was the -1/6 floor; the same step at -1/4 (item 8) did not
         clean that reference's far field.
      12. **The spike at rho = 2 at -1/4 in item 10** (author, 2026-12-11: "look at it").  It is
         the labels, not the solutions.  (lambda, s) label the points only where dlambda and
         ds are independent.  They are parallel on the equator (both even in z; no sample
         direction lies on it), and along one more curve, which leaves the equator where the
         level curve of lambda and the level curve of s have the same curvature there.
         Measured on the second stages (second derivatives at z = 0; dq/d(z^2) along each
         level curve, q = rho_cyl^2, a chart circle has -1): the level curves of s are nearly
         vertical everywhere (|dq/d(z^2)| < 0.14); those of lambda are near circles far out
         and, for strong inner data, bend the other way next to the sphere (+0.10 at rho = 1
         for -1/12, +2.7 for -1/6, +87 for -1/4).  The two curvatures cross at chart radius
         **1.54 at -1/6 and 2.05 at -1/4**; at -1/24 and -1/12 they do not cross in the shell
         (at -1/12 they come close at rho = 1: +0.10 against +0.13).  The sample sphere 1.995
         at -1/4 is 3% from the crossing: in the two directions next to the equator
         (cos = +-0.13) the Jacobian of (lambda, s) has condition number 1275 (43 and 79 on the
         neighbouring spheres), the matched point moves 2.5e-5 and 1.2e-5 instead of 1e-7 to
         1e-6, and the differences are -7.7e-6 in |dlambda|^2 and -4.1e-5 in K against 1e-7 to
         8e-7 and 1e-7 to 3e-6 in the other ten directions of that sphere.  Every point matches to
         1e-15: the match is right, its sensitivity is 1 / sine of the angle between the two
         gradients.  The curve continues inward off the equator (the determinant changes sign
         between cos = 0.38 and 0.61 on the sphere 1.585).
         `compare_stage_invariants.py` now computes that sine (in h, of the first solution of
         the pair), leaves out the points where it is below `--min-sin` (0.02) and counts them;
         `--min-sin 0` gives the old figure.
      13. **Distance of each solution to 4-D vacuum** (author, 2026-12-11: "compare the distance to
         4d vacuum").  No matching and no second solution in it: the 4-D Ricci tensor of
         g = -lambda dt^2 + h / lambda in the orthonormal frame of the static observers, its
         norm over sqrt|K|, rms over the 12 directions of each of the 21 spheres
         (`compare_stage_invariants.py`, `plots/stage_invariants_vacuum.png`; in the `.json`
         under `vacuum`).  The spherical (Schwarzschild) reference through the same evaluation
         gives 7e-16 at rho = 1 to 3e-14 at 100: everything below is 3 or more orders above
         roundoff.  Every curve jumps on the two boundary spheres, so they are listed apart;
         the regions are the interior spheres only (1.26 to 2.5, 3.2 to 10, 12.6 to 25, 32 to 79).
         | S2 | solution | sphere rho = 1 | 1-3 | 3-10 | 10-30 | 30-100 | sphere rho = 100 |
         |---|---|---|---|---|---|---|---|
         | -1/24 | first stage | 1.4e-5 | 1.4e-6 | 1.3e-7 | 3.0e-8 | 1.1e-8 | 1.2e-8 |
         | | second stage | 1.0e-7 | 4.6e-9 | 8.1e-10 | 1.9e-10 | 6.3e-11 | 9.6e-11 |
         | | spectral reference, l <= 14 | 8.7e-10 | 4.2e-12 | 1.0e-12 | 1.4e-13 | 3.9e-14 | 1.8e-11 |
         | -1/12 | first stage | 3.3e-5 | 2.8e-6 | 3.7e-7 | 6.3e-8 | 1.6e-8 | 2.5e-8 |
         | | second stage | 1.6e-7 | 8.9e-9 | 1.3e-9 | 3.0e-10 | 9.4e-11 | 1.3e-10 |
         | | spectral reference, l <= 14 | 2.7e-7 | 6.9e-10 | 2.1e-11 | 5.1e-12 | 2.0e-12 | 6.4e-10 |
         | -1/6 | first stage | 4.9e-5 | 7.9e-6 | 6.0e-7 | 1.4e-7 | 5.5e-8 | 1.3e-7 |
         | | second stage | 1.3e-5 | 5.3e-8 | 6.8e-9 | 1.6e-9 | 5.5e-10 | 8.2e-10 |
         | | spectral reference, l <= 20 | 2.8e-6 | 2.0e-9 | 9.4e-10 | 1.8e-10 | 2.7e-11 | 7.3e-8 |
         | -1/4 (first stage width 40, second width 60) | first stage | 5.2e-5 | 6.5e-6 | 9.4e-7 | 1.8e-7 | 4.1e-8 | 7.9e-8 |
         | | second stage | 1.5e-5 | 9.4e-8 | 1.8e-8 | 4.6e-9 | 1.2e-9 | 1.8e-9 |
         | | spectral reference, l <= 20 | 1.4e-3 | 7.1e-7 | 1.1e-7 | 1.2e-8 | 3.5e-9 | 1.8e-6 |
         a. Second stage against first, interior: 160 to 300 times closer to vacuum at -1/24 and
            -1/12, 90 to 150 times at -1/6, 35 to 70 times at -1/4.
         b. Spectral reference against second stage, interior: 800 to 1600 times closer at
            -1/24, 13 to 60 times at -1/12, 7 to 27 times at -1/6 (l <= 20; item 11 found the same:
            this reference resolves the stage).  **At -1/4 the order is reversed: the l <= 20
            reference is 3 to 8 times FARTHER from vacuum than the second stage at every
            interior radius** (and 9 to 15 times closer than the first stage), 1.4e-3 on the
            inner sphere and 1.8e-6 on the outer one.  This is the statement of items 8 and 10c
            (the floor at -1/4 is the reference's) made on each solution alone, with no
            comparison between solutions in it.
         c. The inner sphere: at -1/6 and -1/4 the second stage is at 1.3e-5 and 1.5e-5 there,
            only 3.9 and 3.5 times below the first stage and 140 and 130 times above its own
            value on the next sphere; at -1/24 and -1/12 it is 1.0e-7 and 1.6e-7 (130 and 210
            times below the first stage).  The equations are imposed at points drawn inside the shell; on
            the sphere itself, with strong inner data, the stage did not improve them.
            The spectral references jump on both boundary spheres at every amplitude.
         d. What it does not measure: it is local.  A solution of the vacuum equations with a
            wrong constant or wrong boundary data passes it (item 14).
      14. **Item 10 rerun** (2026-12-13; l <= 20 reference at -1/6, the points of item 12 left
         out: 2 at -1/12 on the sphere 1, 2 at -1/6 on 1.585, 4 at -1/4 on 1 and 1.995; every
         point matched).  `plots/stage_invariants.png` and `.json` are now this run; the table
         of item 10 is the run of 2026-12-11.
         a. The spike is gone: first against second stage at -1/4 on the sphere 1.995, |dlambda|^2
            2.5e-6 -> 4.1e-7 and chart distance 8.1e-6 -> 3.6e-7, in line with the neighbouring
            spheres (7.6e-7 and 4.9e-7; 6.6e-7 and 6.8e-7).  No other number of the -1/24, -1/12,
            -1/4 rows moved by more than the two left-out points.
         b. -1/6 against the l <= 20 reference, second stage, |dlambda|^2 and K by region: 2.5e-7,
            3.0e-7 (the sphere 1 alone: 5.6e-7; from 1.26 on 1.6e-8 and below) | 1.5e-8, 2.2e-8 |
            4.6e-8, 6.5e-8 | 3.0e-7, 2.5e-7 (against l <= 14: 8.7e-7, 9.0e-6 | 9.2e-8, 1.3e-7 |
            3.0e-7, 4.4e-7 | 1.0e-6, 1.7e-6).  Sphere by sphere it is 5 to 30 times closer than
            with l <= 14 and below "first against second" at every radius (160 times at rho = 2,
            14 at 10, 2 at 80).  "First against spectral reference" and "first against second"
            now agree to 7% out to rho = 10 and differ by up to 45% beyond (at 79).  Item 10b is superseded.
         c. What still grows like the radius (2.7e-9 at rho = 2, 2.4e-8 at 10, 6.0e-7 at 100 in
            |dlambda|^2; the same shape in every row of the figure): these are RELATIVE
            differences of a gradient that decays like 1/rho^2, taken at the point of equal
            lambda.  A difference dl of lambda that does not decay moves the matched point by
            dl / lambda' and changes |dlambda|^2 by about 2 dl rho / M: with the chart grading's
            dlambda of 3e-10 to 8e-10 (item 11, flat over the regions) and M = 0.6 that gives 1e-8 at
            rho = 10 and 2.6e-7 at 100, within a factor 2 of what is seen.  So the growth is consistent with a
            nearly constant difference of lambda of that size between the second stage and the
            reference, not with an error that grows; at -1/4 the same reading gives the 4e-8 to
            5e-8 of item 8.  Not checked directly (sign and angular shape of that difference),
            and whose it is the comparison cannot say; by item 13 both are at 1e-9 and below
            from vacuum there at -1/6, and at -1/4 the reference is the farther one.
      15. **l <= 20, 48 radial at -1/12 (`big_l20` on `ab_none_w2`, job 1198314, 58 min;
         author, 2026-12-13: "we should use l <= 20 for 1/12 case").**  Gauss-Newton to
         |r| = 2.0e-11, loss 4.2e-22 on its own points in 4 steps (l <= 14: 1.6e-18); far field
         clean (P2 slope -3.00 from rho = 20, Robin(P) of l = 0 falling from -1.7e-8 at 30 to
         -2.5e-10 at 70).  Graded on the mini (`grade_rotated.py --tag big_l20`; l <= 14 in
         brackets):
         | | dh | dlambda | dh by region | dlambda by region |
         |---|---|---|---|---|
         | first stage `ab_none_w2` | 1.444e-7 (1.444e-7) | 5.75e-9 (5.75e-9) | 2.97e-7, 3.3e-8, 2.2e-9, 8.0e-10 | 1.0e-8, 4.6e-9, 2.5e-9, 1.8e-9 |
         | second stage `ab_none_st2_rar` | 4.32e-10 (4.71e-10) | 4.26e-11 (4.38e-11) | 8.9e-10, 7.8e-11, 1.25e-11, 9.8e-12 (9.7e-10, 8.1e-11, 2.3e-11, 2.4e-11) | 7.6e-11, 4.0e-11, 1.4e-11, 5.1e-12 |
         The second stage moved by 8% in h over the shell and by a factor 2 beyond rho = 10:
         at this amplitude l <= 14 already resolved it inside rho = 10, and its outer two
         regions were the reference's.  Second stage against first: 334 times closer in h, 135
         in lambda.  Distance to vacuum of this reference (item 13's table; l <= 14 in
         brackets): sphere 1 2.0e-8 (2.7e-7) | 4.8e-11 (6.9e-10) | 1.1e-11 (2.1e-11) | 1.3e-12
         (5.1e-12) | 3.8e-13 (2.0e-12) | sphere 100 1.9e-10 (6.4e-10): 120 to 250 times closer
         than the second stage in the interior (l <= 14: 13 to 60), and no longer farther than
         it on the inner sphere.  Invariants, second stage against this reference, |dlambda|^2
         and K by region: 4.5e-9, 7.5e-8 | 4.3e-10, 1.2e-9 | 4.3e-10, 8.7e-10 | 1.2e-9, 9.6e-10
         (l <= 14: 4.9e-9, 7.7e-8 | 5.6e-10, 1.3e-9 | 8.1e-10, 1.4e-9 | 2.0e-9, 3.1e-9); sphere
         by sphere the second stage is 80 to 810 times closer to the reference than the first
         in every invariant (35 to 600 at -1/24), and "first against second" equals "first
         against spectral reference" to 1% at every sphere (2% at -1/24).
         `plots/stage_invariants.*`, `plots/stage_invariants_vacuum.png` and
         `plots/error_vs_sqrtloss.*` now use this reference at -1/12 (`--update --case
         "S2 = -1/12" ...`); item 15 below is unchanged by it (0.056, scatter 0.27).  This
         reference through the network's loss on the five fresh samples: 4.9e-19, 8.0e-19,
         7.5e-19, 2.2e-18, 3.2e-19 (median 7.5e-19, mean 9.0e-19; own points 4.2e-22), against
         1.1e-16 to 1.3e-16 for the second stage (median 1.2e-16) and 2.1e-17 for the l <= 14
         reference: 160 times below the stage, so here, unlike at -1/6 (item 11), the reference
         is the better approximation by the stage's own measure and 4.3e-10 measures the
         stage (`runs/ab_none_st2_rar/fresh_samples_ref_specref_nonlinear_big_l20.json`).
      16. **A better spectral reference at -1/4: an intermediate basis, and other samples**
         (author, 2026-12-14: "we could try something intermediate between the one that worked
         and the one it didn't or try another seed").  Where it stands: l <= 20 with 48 radial
         modes converges (item 8, loss 1.19e-12 on its points) but leaves both stages on a flat
         2.3e-7 in h beyond rho = 3; 64 radial modes did not converge in 14 steps (item 7,
         l <= 14: still descending with steps of 1/8 when the count ended, cond(J) 6e12) and
         with l <= 20 did not fit the card; twice the points moved the floor to 5.7e-7
         (item 9), which says the floor depends on the sample of points.
         `stationary/specref.py --seed N` (new) redraws the collocation points (default as
         before: the run's seed + 4242); Gauss-Newton still starts from the spherical
         (Schwarzschild) reference.  Four jobs on `runs/ms_s2_025_w2`, all with 4000 + 600
         points (Mendieta, 2026-12-14, variables exported in the shell):
         | tag | basis | what differs from `big_l20` / `l14_r64` | job |
         |---|---|---|---|
         | `l20_r56` | l <= 20, 56 radial (2968 unknowns) | the intermediate basis; platform allocator, 58 GB; 30 steps | 1198522 |
         | `big_l20_s1` | l <= 20, 48 radial | `--seed 1`; 30 steps | 1198519 |
         | `l14_r64_it40` | l <= 14, 64 radial | 40 steps instead of 14 (the first 14 repeat) | 1198520 |
         | `l14_r64_s1` | l <= 14, 64 radial | `--seed 1`, 40 steps | 1198521 |
         What each would show: `big_l20_s1` against `big_l20` is the reference's own spread
         between samples (if the flat 2.3e-7 is the sample, the two references differ by that
         much and the stages sit at another level); `l20_r56` says whether more radial modes
         lower the floor before the conditioning spoils the fit; the two 64-radial runs
         separate "too few steps" from "an unlucky sample".  Results below (the first lines of
         the four logs were right: seed 1 reported, 2968 unknowns at 56 radial).
         **The two references that exist, against each other** (`scripts/compare_specrefs.py`,
         new: distance between spectral references by region, no network involved):
         `big_l20` (4000 + 600 points) against `big_l20_n8k_it26` (8000 + 1200): rms dh 3.67e-7
         (max 2.9e-6), dlambda 1.20e-7; by region dh 4.2e-7, 3.4e-7, 3.4e-7, 3.7e-7, dlambda
         3.8e-8, 8.9e-8, 1.4e-7, 1.6e-7.  The same basis on two samples of points differs by
         3.4e-7 in h, flat beyond rho = 3 -- and that is exactly the difference of the two
         floors (the stages are 2.3e-7 from one and 5.7e-7 from the other: 5.7 - 2.3 = 3.4).
         Reading (not checked mode by mode): the flat part is one direction of the basis whose
         amplitude the fit does not fix and each sample sets differently; the flat Robin(P) of
         l = 0, -3.5e-7 and -1.4e-6, would be the same thing seen in the far field.  Measured:
         the floor is the reference's, with a spread of its own size between samples.
         **Results of the four jobs (2026-12-14):**
         - `l20_r56` (1198522, 89 min): converged at step 19, |r| = 7.17e-7, loss 5.14e-13 on
           its points (48 radial: 1.09e-6, 1.19e-12), cond(J) 7.8e12.  Far field WORSE:
           Robin(P) of l = 0 flat at +2.05e-6 to +2.28e-6 from rho = 20 to 70 (48 radial
           -3.5e-7, twice the points -1.4e-6), P2 slope -3.0 to rho = 50, -2.88 at 70, -2.33
           at 100.  Graded (`grade_rotated.py --tag l20_r56`): first stage `hs_025_n65k_w3`
           rms dh 1.85e-6, dlambda 2.60e-7 (dh by region 2.12e-6, 1.71e-6, 1.71e-6, 1.85e-6;
           dlambda 1.1e-7, 1.9e-7, 3.0e-7, 3.6e-7); second stage `hs_025_n65k_st2_rar` 1.72e-6,
           2.61e-7 (dh 1.61e-6, 1.71e-6, 1.71e-6, 1.85e-6; dlambda 9.5e-8, 1.9e-7, 3.0e-7,
           3.6e-7); width-20 `ms_s2_025_w2` 6.74e-6, 4.63e-7.  A lower loss on its own points
           and seven times farther from both stages than `big_l20`: not a better yardstick.
         - References against each other (`compare_specrefs.py`), dh by region:
           `big_l20` - `l20_r56` 1.76e-6, 1.93e-6, 1.93e-6, 2.08e-6 (dlambda 9.5e-8 to 4.1e-7);
           `big_l20_n8k_it26` - `l20_r56` 2.11e-6, 2.27e-6, 2.27e-6, 2.45e-6 (1.3e-7 to 5.8e-7).
           With the stages at 2.3e-7, 5.7e-7 and 1.71e-6 from the three (regions beyond
           rho = 3): 2.3 + 17.1 = 19.4 and 5.7 + 17.1 = 22.8 -- the three references and the
           stages are on one line, the stages between `l20_r56` on one side and the two
           48-radial ones on the other, in the order of the far-field Robin(P) of l = 0
           (+2.3e-6 | stages | -3.5e-7, -1.4e-6).  Interpolating between `big_l20` and
           `l20_r56`, zero distance to the stages falls at Robin(P) = -4e-8, i.e. at a clean
           far field (an interpolation between two references, not a measurement).
         - `l14_r64_it40` (1198520, 46 min): with 40 steps allowed the 64-radial basis DOES
           converge, at step 21 (three full steps after 18 damped ones): |r| 3.79e-5, loss
           1.43e-9, cond 1.2e13.  It is 7.0e-5 in h and 3.4e-6 in lambda from each l <= 20
           reference (flat over the shell), the width-20 network 7.0e-5 from it: not a
           yardstick, as at -1/6.
         - `l14_r64_s1` (1198521, 51 min): converged at step 18, |r| 5.9e-5, loss 3.46e-9, cond
           2.6e13, and the width-20 network is 9.9e-3 in h, 2.2e-3 in lambda from it: fitted on
           its points and wrong between them.  The 64-radial route stays closed.
         - `big_l20_s1` (1198519): NO ANSWER -- stopped after six steps at loss 0.685 with steps
           of 1/32 to 1/1024, by the solver's stall test (residual above 0.999 of the previous
           one), which took slow damped steps for convergence.  Fixed in `specref.py`: stop
           only when a FULL step no longer lowers the residual; and `--init <npz>` (new) starts
           Gauss-Newton from another reference's coefficients (same basis).  Tested on the
           mini on a small basis (l = 0, 2, 8 radial at -1/6: the warm start on `--seed 1`
           converges in two steps; a different basis is refused).  Requeued (cluster checkout
           at 6a6d22a): `big_l20_s1_init`, `big_l20_s2_init` (seeds 1 and 2, started from
           `big_l20`; jobs 1198570, 1198571) and `big_l20_s1_cold` (seed 1 from the spherical
           background with the new stop rule; 1198572).  Pending.
         **What the references disagree on, mode by mode**
         (`scripts/specref_difference_modes.py`, new -> `plots/specref_difference_modes.json`:
         l = 0 and l = 2 parts of h_rr, of the tangential half trace (tr h - h_rr)/2 and of
         lambda on 13 spheres, each solution minus `big_l20`).  Values at rho = 10 to 40, where
         every column is constant to a few %:
         | minus `big_l20` | h_rr l=0 | h_tan l=0 | h_rr l=2 | h_tan l=2 | lambda l=0 (rho = 10 -> 100) |
         |---|---|---|---|---|---|
         | `big_l20_n8k_it26` | -8.3e-8 | -8.3e-8 | -2.6e-7 | +1.2e-7 | +1.2e-7 -> +1.66e-7 |
         | `l20_r56` | +6.86e-7 | +6.86e-7 | +1.27e-6 | -6.1e-7 | -3.0e-7 -> -4.19e-7 |
         | first stage `hs_025_n65k_w3` | +8.8e-8 | +8.8e-8 | +1.47e-7 | -6.7e-8 | -4.6e-8 -> -5.6e-8 |
         | second stage `hs_025_n65k_st2_rar` | +8.7e-8 | +8.6e-8 | +1.42e-7 | -6.9e-8 | -4.3e-8 -> -5.2e-8 |
         In every row the two l = 0 parts are equal and the l = 2 parts are in the ratio -0.46
         to -0.48: that is a CONSTANT TENSOR added to h, M = diag(m_x, m_x, m_z) with
         m_z = (l=0) + (l=2 of h_rr), m_x = (l=0) - (l=2 of h_rr)/2:
         m_z = -3.4e-7, +1.96e-6, +2.35e-7, +2.29e-7 and m_x = +5e-8, +5e-8, +1.4e-8, +1.6e-8.
         So the solutions differ by a shift of h_zz alone, constant from rho = 5 to the outer
         sphere, and |m_z| IS the flat distance of the gradings (3.4e-7, 1.93e-6, 2.3e-7).  With
         it come a shift of lambda that tends to a constant (-0.2 to -0.5 of m_z) and, in the
         last decade of radius, a part of the l = 2 metric growing like rho^2 (`l20_r56`:
         h_rr l=2 from 1.27e-6 at rho = 10 to 2.37e-6 at 100; the stages minus `big_l20`
         1.4e-7 to 2.5e-7).  Inside rho = 3 the rows differ in shape (h_rr at the inner sphere
         is not data).  The two stages agree with each other in every column to 2e-9 beyond
         rho = 5.
         Reading: a constant delta h = m zz is what the linear map z -> (1 - m/2) z does to
         h = delta, and linear maps keep harmonic coordinates and the field equations, so the
         interior equations do not see this direction at first order: only the two boundaries
         fix it.  This is the direction the networks once drifted along ("a constant l = 2
         metric part in the bulk", "h drifting to a multiple of the identity": the section "Are
         the Robin ladder and the averaged pins still needed?").  In the spectral basis at -1/4
         it is fixed to no better than 1e-7 to 2e-6, differently for each basis and sample.
         How the order-3 Robin condition on h (which multiplies a constant by 24) lets it
         through at rho_out has not been looked at.
         Test queued: `big_l20` with the outer condition on four shells
         (`--outer-shell-fracs 1,0.9,0.8,0.7`, started from `big_l20`; tag `big_l20_ladder`,
         job 1198581) -- if the outer condition is what leaves m free, the stages should come
         closer than 2.3e-7 to this one.
      17. **Why the outer Robin condition does not fix the constant, and the cure** (author,
         2026-12-14: "look at 184 in mini and compute why the Robin conditions are not acting
         correctly").
         **The other samples first** (item 16's jobs, started from `big_l20`): `big_l20_s1_init`
         (1198570): one step, loss 2.23e-12, Robin(P) of l = 0 flat at -2.1e-6; `big_l20_s2_init`
         (1198571): loss 1.32e-12, Robin(P) -9.4e-6.  Both stages sit at 5.3e-7 (seed 1) and
         1.2e-6 (seed 2) in h beyond rho = 3 from them, against 2.3e-7 from `big_l20` (seed
         4242): the same basis, the same loss to a factor 2, and a floor that moves by 5 times
         with the sample.  `big_l20_s1_cold` (1198572, seed 1 from the spherical background,
         new stop rule): stuck at loss 0.685 after 7 steps, "no step length reduces the
         residual" -- from the spherical start that sample ends in a local minimum; the warm
         start is what makes other samples usable.
         **The computation** (`scripts/specref_robin_layer.py`, new; exact, from the Chebyshev
         coefficients, no sampling).  The outer condition on h is (L+2)(L+3)(L+4)(h - delta)
         = (L^3 + 9 L^2 + 26 L + 24)(h - delta) = 0 on rho_out, L = rho d_rho: it annihilates
         rho^-2, rho^-3, rho^-4 and multiplies a constant by 24.  In the spectral basis it acts
         on each radial function alone.  For the l = 0 function multiplying delta_ij in
         `big_l20`: the fit f = M + a rho^-2 + b rho^-3 + c rho^-4 on 20 <= rho <= 90 gives
         M = -8.64e-8, and the Robin expression is
         | rho | 20 | 50 | 90 | 98 | 99 | 99.5 | 99.9 | 100 |
         |---|---|---|---|---|---|---|---|---|
         | `big_l20` | -2.15e-6 | -2.07e-6 | -2.07e-6 | -2.04e-6 | -1.61e-6 | -1.04e-6 | -2.6e-7 | +4e-11 |
         | `big_l20_s2_init` | -9.19e-6 | -9.13e-6 | -9.23e-6 | -1.05e-5 | -8.8e-6 | -5.8e-6 | -1.5e-6 | +4e-11 |
         | `big_l20_ladder` | -8.0e-8 | -1.1e-9 | +7.7e-10 | -3.8e-8 | -9.1e-8 | -8.5e-8 | -2.7e-8 | +6e-11 |
         i.e. equal to 24 M at every radius from 20 to 98 and brought to zero only across the
         last Chebyshev cell (the outer 0.51 in rho for 48 modes, 0.37 for 56).  Term by term
         only L^3 f changes there: 9.03e-5 at rho_out where the smooth continuation (and the
         ladder reference) has 8.84e-5; 24 f, 26 L f and 9 L^2 f are the same to three digits.
         The third radial derivative of T_47 at the end point is 7.2e8 (5.9e7 after the factor
         of L^3), so a change of 3.5e-14 in the last coefficient cancels 24 M = 2.07e-6: the
         condition is met ON the sphere by a wiggle of the top modes that is invisible in f
         (f(100) is the same to three digits with and without it) and in the interior
         equations (of the 4000 collocation points 7 lie beyond rho = 99, 3 beyond 99.5, none
         beyond 99.9).  A third-order condition imposed at one radius constrains one
         combination of f and its first three derivatives at one point, and a spectral series
         can always pay it with the third.  So the condition does not act as a decay condition
         and M is left to whatever else weakly fixes it; the constant parts of the l = 0 delta
         function are -8.6e-8 (`big_l20`), -1.7e-7 (twice the points), -1.9e-7 (seed 1),
         -3.8e-7 (seed 2), +6.0e-7 (56 radial), and of the l = 2 n n function -2.3e-7, -6.9e-7,
         -5.8e-7, -1.4e-6, +2.0e-6 (together the shift of h_zz of item 16).  At the smaller
         amplitudes the same fit gives 1.0e-9 (-1/6) and -4e-12 (-1/12) for the l = 0 delta
         function.  (The l = 2 n n constants of the clean references, 1.4e-8 at -1/4, 1.0e-8
         at -1/6, 2.7e-9 at -1/12, scale with the datum: a limit of this four-term fit, not
         the mode.)
         **The cure: the condition on four shells** (`--outer-shell-fracs 1,0.9,0.8,0.7`, tag
         `big_l20_ladder`, job 1198581, started from `big_l20`, 92 min): one full step, loss
         1.20e-12 on its 73018 rows (one shell: 1.19e-12 on 60418) -- the constraint costs
         nothing -- cond(J) 1.4e11 (one shell 6.9e11).  Far field clean: Robin(P) of l = 0
         -2.4e-7, -3.5e-8, -2.7e-9, -3.0e-10 at rho = 20, 30, 50, 70 (one shell: flat -3.5e-7),
         P2 slope -3.00 from 30 to 100.  M of the l = 0 delta function: -2.7e-10.  A wiggle
         cannot meet the condition on four radii at once.  Graded (`grade_rotated.py --tag
         big_l20_ladder`), with the one-shell `big_l20` numbers in brackets:
         | | dh | dlambda | dh by region | dlambda by region |
         |---|---|---|---|---|
         | first stage `hs_025_n65k_w3` | 6.89e-7 (7.24e-7) | 3.27e-8 (5.3e-8) | 1.43e-6, 7.2e-8, 5.3e-9, 2.2e-9 (1.44e-6, 2.31e-7, 2.28e-7, 2.35e-7) | 6.5e-8, 1.65e-8, 8.2e-9, 5.2e-9 |
         | second stage `hs_025_n65k_st2_rar` | 1.46e-7 (2.65e-7) | 1.53e-8 (4.2e-8) | 3.03e-7, 4.6e-9, 2.8e-10, 2.8e-10 (3.59e-7, 2.26e-7, 2.26e-7, 2.34e-7) | 2.8e-8, 1.3e-8, 5.0e-9, 1.7e-9 |
         | width 20 `ms_s2_025_w2` | 6.56e-6 | 3.80e-7 | 1.35e-5, 1.03e-6, 1.0e-7, 6.0e-8 | 7.9e-7, 4.9e-8, 1.2e-8, 1.2e-8 |
         The flat floor is gone: beyond rho = 10 the second stage is 2.8e-10 from this reference
         (it was 2.3e-7), the first 5.3e-9 and 2.2e-9, and the reference now tells the stages
         apart at every radius (16, 19 and 8 times in the three outer regions, 4.7 times over
         the shell).  The networks never had the constant: the two stages agreed with each
         other to 2e-9 there (item 16), and that is now also their distance to the reference.
         What remains at -1/4 is the region next to the sphere, 3.0e-7 in h (max 6.7e-6), where
         the reference is farther from vacuum than the second stage (item 13): still a bound
         there.  `big_l20_ladder` against the one-shell references (`compare_specrefs.py`), dh
         beyond rho = 3: 2.3e-7 (`big_l20`), 5.3e-7 (seed 1), 1.2e-6 (seed 2), 1.71e-6 (56
         radial) -- the distances the stages had to each of them.
         **Without the charts, against the four-shell reference**
         (`compare_stage_invariants.py --case "S2 = -1/4" ... big_l20_ladder.npz --out
         plots/stage_invariants_ladder`; the paper's `plots/stage_invariants.*` not touched
         yet).  Second stage against reference, rms over rho 3 to 30: |dlambda|^2 1.23e-7,
         |d sqrt s|^2 1.36e-9, cross 8.5e-8, K 2.40e-7 (first against second: 1.72e-7, 3.67e-8,
         1.17e-7, 8.1e-7).  |d sqrt s|^2 now separates the stages at every radius (27 times
         over 3 to 30, falling to 1e-11 at rho = 100).  The three invariants that contain
         lambda do not: second stage against reference is FLAT from rho = 3 to 100, 1.3e-7 in
         |dlambda|^2 and 2.7e-7 in K, twice as much.  That is what a difference of mass does:
         at equal lambda the radius scales like M, so |dlambda|^2 changes by -2 dM/M and K by
         -4 dM/M -- a relative mass difference of 6.5e-8 between the second stage and the
         reference.  The chart grading says the same: dlambda falls like 1/rho (1.3e-8, 5.0e-9,
         1.7e-9 in the three outer regions), dM = dlambda rho / 2 about 3.6e-8 with M = 0.58,
         i.e. 6e-8.  So after the constant is removed the stage and the reference differ
         beyond rho = 3 by their mass alone, at 6e-8.  Which of the two is off is open: the
         mass is set next to the sphere, where the reference is 100 times farther from vacuum
         than the second stage on the sphere itself (6e-4 against 6.6e-6) and 7 times in rho 3
         to 10 (1.2e-7 against 1.8e-8; the four shells do not change the reference's distance
         to vacuum, as expected of a constant); the other-sample run (1198847) gives the
         reference's own spread in it.  `plots/stage_invariants_ladder.png`,
         `plots/stage_invariants_ladder_vacuum.png`.
         **Consequences.**  (1) The one-shell references at -1/6 and -1/12 carry the same mode
         at their level (the flat 3.3e-9 to 3.5e-9 of the second stage beyond rho = 3 at -1/6
         is the suspect): queued with four shells, started from their `big_l20`
         (`runs/ms_s2d_w2` job 1198845, `runs/ab_none_w2` job 1198846), and at -1/4 the
         four-shell reference on another sample (`big_l20_ladder_s1`, job 1198847) for its
         spread.  (2) The paper's -1/4 row and its "bound" wording, and the -1/6 caveat, are
         to be revised when those are in.  (3) The networks train with one shell (the recipe,
         `ab_none`) and do not show the mode at 2e-9: a network of width 20 to 60 does not make
         a layer 0.5 wide at rho = 100 -- observed, not proved.
      18. **Four shells at -1/6 and -1/12, and the four-shell reference's own spread at -1/4**
         (2026-12-15; jobs 1198845, 1198846, 1198847, each one step from its start, clean far
         field: Robin(P) of l = 0 1e-10 to 3e-10 at rho = 70, P2 slope -3.00 from 20 to 100).
         **-1/6 (`runs/ms_s2d_w2`, `big_l20_ladder`, loss 2.57e-17; one shell 5.82e-18).**
         The two references differ by a FLAT 3.3e-9 in h (by region 3.15e-9, 3.29e-9, 3.29e-9,
         3.47e-9; dlambda 1.7e-10 to 7.8e-10 growing outward) -- the floor the second stage
         had (item 11); constant part of the l = 0 delta function 1.0e-9 with one shell (Robin
         expression flat at 2.5e-8 from rho = 50 to 99), -4.3e-11 with four.  Graded against
         the four-shell reference, one shell in brackets:
         | | dh | dlambda | dh by region | dlambda by region |
         |---|---|---|---|---|
         | first stage `ms_s2d_w2` | 7.75e-7 (7.75e-7) | 3.70e-8 (3.69e-8) | 1.60e-6, 7.3e-8, 1.11e-8, 9.4e-9 (1.60e-6, 7.3e-8, 8.8e-9, 6.0e-9) | 7.3e-8, 2.1e-8, 8.7e-9, 4.0e-9 |
         | second stage `ms_s2d_st2_rar` | 2.57e-9 (4.15e-9) | 2.28e-10 (5.87e-10) | 5.3e-9, 3.5e-10, 5.4e-11, 4.4e-11 (6.0e-9, 3.3e-9, 3.3e-9, 3.5e-9) | 4.5e-10, 1.45e-10, 3.9e-11, 1.05e-11 (4.9e-10, 3.3e-10, 6.3e-10, 7.8e-10) |
         The second stage is 300 times closer than the first in h over the shell (was 190),
         160 in lambda (was 63), and 200 times beyond rho = 10 (was 2.7 and 1.7: the floor).
         **-1/12 (`runs/ab_none_w2`, `big_l20_ladder`, loss 3.73e-18; one shell 4.17e-22).**
         Four orders more loss -- the Robin condition is exact only at infinity, and on the
         shells at 70, 80, 90 its own truncation is paid -- but the reference moves by only
         1.2e-11 in h beyond rho = 3 (6.6e-11 next to the sphere), 6e-12 to 2e-11 in lambda;
         no constant in either (-4.5e-12, -4.0e-12).  Second stage `ab_none_st2_rar`: dh
         4.24e-10 (4.32e-10), by region 8.7e-10, 7.8e-11, 8.7e-12, 5.1e-12 (8.9e-10, 7.8e-11,
         1.25e-11, 9.8e-12); dlambda 3.89e-11 (4.26e-11), by region 7.2e-11, 2.9e-11, 6.6e-12,
         1.6e-11 (7.6e-11, 4.0e-11, 1.4e-11, 5.1e-12).  First stage unchanged (1.44e-7,
         5.76e-9).  At this amplitude the one-shell reference was already right; beyond
         rho = 10 the stage's 1e-11 is the distance between the two references, so those two
         entries are bounds.
         **-1/4 on another sample (`big_l20_ladder_s1`, seed 1, loss 2.25e-12).**  The two
         four-shell references against each other: dh by region 1.07e-6, 1.0e-8, 7.9e-10,
         1.5e-10 (max 1.7e-5), dlambda 1.25e-7, 4.1e-8, 1.5e-8, 5.3e-9 -- falling like 1/rho,
         i.e. the two samples differ in MASS, by dlambda rho/2 = 1.1e-7 to 1.3e-7, about 2e-7
         of M.  The second stage against the seed-1 one: dh 4.30e-7, by region 8.9e-7, 1.04e-8,
         9.3e-10, 1.8e-10; dlambda 7.8e-8, by region 1.5e-7, 5.4e-8, 2.0e-8, 7.0e-9.  So with
         the constant gone the reference agrees with itself to 1e-9 beyond rho = 10, but next
         to the sphere its two samples are 1.07e-6 apart, farther than the second stage is
         from either (3.0e-7, 8.9e-7), and their mass difference (2e-7) is three times the
         stage's distance in mass to the first of them (6.5e-8, item 17).  At -1/4 the second
         stage is therefore still not resolved: its distance to the reference is the
         reference's spread at every radius (1e-6, 1e-8, 1e-9, 2e-10 by region in h).  The
         first stage is resolved beyond rho = 3 (7.2e-8, 5.3e-9, 2.2e-9).
         What limits the reference now is its fit next to the sphere on 4000 points.  Queued
         (2026-12-15): four shells with 8000 interior points (boundary points unchanged), on
         two samples, started from `big_l20_ladder`: `big_l20_ladder_c8k` (job 1198905),
         `big_l20_ladder_c8k_s1` (1198906); platform allocator, 58 GB.  The earlier test of
         more points (item 9) was confounded by the constant.  On the mini: the four-shell
         references at -1/6 and -1/4 through the second stage's loss on fresh samples (the
         "equal standing" question of item 11).
         **The four-shell references through the second stage's loss on five fresh samples**
         (`fresh_sample_loss.py --ref`, mini, 2026-12-15):
         - -1/6: 4.2e-15, 1.35e-13, 2.10e-13, 1.22e-13, 1.2e-15 (median 1.2e-13; one shell
           1.2e-14, 1.3e-13, 2.0e-13, 1.4e-13, 9.1e-15; the second stage 1.0e-14, 6.3e-14,
           7.4e-13, 1.1e-13, 7.6e-15).  On the two samples where everything is low the
           four-shell reference is 2.4 and 6 times below the stage and 3 and 7 times below the
           one-shell one; on the other three all of them are at 1e-13.  The median says "no
           better than the stage" as before, but that level is set by those three samples and
           is common to a network and two spectral fits: something in the samples, not in the
           solutions (it is the points in the polar caps of the inner sphere: item 19).
         - -1/4: 4.9e-8, 3.0e-7, 2.4e-7, 2.4e-7, 1.4e-7 (median 2.4e-7) against 1.2e-12 on its
           own points, and against 2.1e-13 to 1.2e-12 for the second stage (median 4.3e-13).
           By the loss on new points the -1/4 reference is five to six orders WORSE than the
           second stage: its 4000 points do not hold the l <= 20 basis down at this amplitude.
           That is the spread next to the sphere seen above from the other side, and it is
           what the 8000-point runs test.
         Mendieta: every node of `multi` is draining for a reboot ("Reboot ASAP", set
         2026-12-15 17:26 local); 1198905 and 1198906 wait for it.
      19. **What carries the loss on fresh samples: a cap at each pole of the inner sphere, which
         the spectral reference's points do not sample** (mini, 2026-12-15; scratch scripts
         `fresh_parts.py`, `axis_probe.py`, no project files written).
         *By term and radius* (the three interior terms carry everything; the boundary terms
         are below 1e-17 times their weight 100).  -1/6, `ms_s2d_st2_rar`, 32768 points:
         - the bad sample (1): four-shell reference 1.35e-13, of which 1.33e-13 from five points,
           all among the 160 with rho < 1.02; the second stage 6.3e-14, of which 5.6e-14 from
           five points in the same bin.  The largest point is the same one for both: rho - 1 =
           4.9e-3, 1.57 degrees from the axis.
         - leaving out rho < 1.02 the two samples agree: reference 1.7e-15 (bad sample) and
           1.4e-15 (clean one), stage 7.5e-15 and 7.8e-15.  All the sample dependence of the
           loss is in the innermost 2%.
         - between rho = 1.1 and 30: reference 6.4e-17 on both samples, stage 3.7e-15 and
           4.3e-15, a factor 60 (8 in the residual).  Beyond rho = 30 they are level (5.1e-16,
           5.5e-16), and in rho > 90 the reference's lambda equation is ABOVE the stage's
           (1.7e-16 and 2.6e-16 from the bins 90-99 and 99-100, against 1.2e-17 and 3.4e-18): the
           reference has a residual layer at the outer sphere too (seen before as its vacuum
           distance rising in the last region, item 17).
         -1/4, `hs_025_n65k_st2_rar`, 131072 points, sample 0: the four-shell reference's 4.9e-8
         is 4.7e-8 from five points with rho < 1.02 on the axis; 1.7e-9 from 1.02 - 1.1, 3.5e-11
         from 1.1 - 1.5, 4.7e-13 from 1.5 - 90, 2.2e-12 from 90 - 100.  The second stage's whole
         loss on that sample is 2.1e-13: the reference's residual is above the stage's in every
         band.
         *The residual around the worst point* (rms per point over the components of each
         equation, on lines through it; it is the same at six azimuths to three digits and is
         finite on the axis itself, so it is a smooth feature and not rounding):
         - -1/6, spectral reference: 2.9e-5, 4.3e-5, 3.1e-5 (Ricci, gauge, lambda) at the point;
           flat for theta < 0.05, 1.8e-5 at theta = 0.1, 3e-6 at 0.2, 6e-7 at 0.4, 1e-8 at 0.8;
           largest ON the inner sphere (5.7e-5, 7.4e-5, 5.3e-5), halved at rho - 1 = 5e-3, 1e-6
           to 4e-6 at 0.02.  At theta = 0.4 it is 1.5e-6 on the sphere and 5e-9 from rho - 1 =
           0.05 on.
         - -1/6, second stage: 2.0e-5, 3.2e-5, 1.7e-5 at the point; flat for theta < 0.02, 4e-6
           at 0.1, 3e-7 at 0.4; on the axis the lambda equation is 2.3e-4 on the sphere and 2e-5
           at rho - 1 = 0.01, the Ricci part 2e-5 as far as 0.02 and below 1e-6 at 0.1.  The
           same place as the reference, and about the same size.
         - -1/4, spectral reference: 0.12, 0.14, 0.05 at the pole of the inner sphere (the
           perturbation itself is 0.08 there); 0.04 to 0.05 at rho - 1 = 0.01, 0.01 at 0.02,
           2e-3 at 0.05, 1e-5 at 0.3; flat for theta < 0.05, half at 0.1, 3e-4 at 0.2.  Away from
           the caps it is 1e-6 to 1e-5.
         - -1/4, second stage: 2.2e-3, 3.5e-3, 5e-4 at the pole of the sphere, 4e-4 at rho - 1 =
           2e-3, 6e-5 at 0.01, 1e-5 at 0.02; at theta = 0.4 it is 4e-6 on the sphere and below
           1e-6 beyond.  The stage has the same spike, 50 times lower and thinner in rho.
         *Why the reference is wrong there.*  The cap theta < 0.15, rho - 1 < 0.01 is one angular
         cell of l <= 20 (pi/20 = 0.157) by two radial cells of 48 Chebyshev modes (the first
         cell is 5.1e-3 in log rho).  Of 4000 points drawn log-uniformly in rho and uniformly in
         direction, 0.10 are expected in the two caps (0.19 of 8000): the least-squares fit has
         no interior row there, only the inner datum on the sphere itself, and it is free to
         leave its truncation error in them.  That is how a fit with loss 1.2e-12 on its own
         points has 2.4e-7 on new ones.  A stage sees the caps: 0.8 points per draw of 32768
         (3.2 of 131072), redrawn every 100 iterations with half the points chosen by residual.
         The steep rise with the amplitude (loss of the reference on fresh samples 7.5e-19,
         1.2e-13, 2.4e-7 at -1/12, -1/6, -1/4) is that of a truncation error.
         So the sample-to-sample spread of every "loss on fresh samples" in these notes counts
         the points that fall in the two caps; it is a statement about the caps, for the network
         and for the reference, and not about the rest of the shell.  Item 18's reading of the
         -1/6 numbers ("something in the samples") is this; its reading of -1/4 ("4000 points do
         not hold the basis down") is right only for the caps, and more random points do not
         help:
         *The 8000-point four-shell reference at -1/4* (`big_l20_ladder_c8k`, job 1198905, warm
         from `big_l20_ladder`, 98 min): the 4000-point solution has |r| = 8.2e-4 on the 8000
         points (loss 6.8e-7, the fresh-sample level); two steps bring it to 1.50e-11 on 125018
         rows (4000 points: 1.20e-12), cond 1.4e11.  It differs from the 4000-point one by dh
         2.8e-7, 7.1e-9, 6.5e-10, 2.6e-10 and dlambda 6.6e-8, 2.7e-8, 1.0e-8, 3.6e-9 by region,
         and from the other 4000-point sample (`big_l20_ladder_s1`) by 9.6e-7, 4.8e-9, 3.2e-10,
         1.8e-10 and 6.8e-8, 1.4e-8, 4.9e-9, 1.7e-9.  Second stage `hs_025_n65k_st2_rar` against
         it: dh 1.69e-7, dlambda 4.92e-8; by region 3.5e-7, 7.7e-9, 7.7e-10, 2.1e-10 and 9.1e-8,
         4.1e-8, 1.5e-8, 5.3e-9.  First stage `hs_025_n65k_w3`: 6.79e-7, 6.49e-8; 1.40e-6,
         7.3e-8, 5.1e-9, 2.1e-9 and 1.25e-7, 4.4e-8, 1.9e-8, 8.7e-9.  Doubling the points moved
         the reference as much as redrawing them did, and the second stage is as far from each
         of the three as they are from each other (the lambda differences all fall like 1/rho,
         mass differences of about 1e-7 of M): still not resolved.  The second sample at 8000
         points (1198906) is running.
         *The test: collocation on the grid of the basis.*  `stationary.specref --grid NSxNMU`
         (new, `grid_points`) replaces the random interior points by the tensor grid of NS
         Chebyshev-Gauss nodes in s (log rho) and NMU Gauss-Legendre nodes in mu, each at a
         random azimuth.  96x42 = 4032 points (twice the modes each way) has its first radial
         nodes at rho - 1 = 3.1e-4, 2.8e-3, 7.7e-3 and its last polar nodes at 3.2, 7.4, 11.7
         degrees: 12 nodes in the two caps instead of 0.1.  Boundary points, basis, four shells
         unchanged.  Queued warm from the four-shell references, tag `big_l20_ladder_grid`:
         1199042 (-1/6, `runs/ms_s2d_w2`), 1199043 (-1/4, `runs/ms_s2_025_w2`).  Expected: the
         loss on its own points rises to the true truncation level of l <= 20 with 48 radial
         modes; if at -1/4 that level is not below the second stage's, the basis needs more l,
         not more points.
      20. **Collocation on the grid: the -1/6 reference is confirmed, the -1/4 one is limited by
         l <= 20** (jobs 1198906, 1199042, 1199043, 2026-12-16; graded on the mini).
         *-1/6* (`runs/ms_s2d_w2`, tag `big_l20_ladder_grid`, 96x42 nodes, warm from the
         four-shell reference): the old solution has |r| = 3.1e-6 on the grid (loss 9.9e-12); one
         step gives loss 7.18e-16 on 73434 rows (random points: 2.57e-17), cond 1.27e11.  The cap
         is gone: at the old worst point the residual is 7e-8, 1.3e-7, 1.7e-7 (Ricci, gauge,
         lambda; was 2.9e-5, 4.3e-5, 3.1e-5), at the pole of the sphere 6e-8, 1.8e-7, 1.5e-7 (was
         5.9e-5, 7.7e-5, 5.4e-5); it is now level at about 1e-7 all round the sphere (theta =
         0.4: 3e-8, 1.1e-7, 1.0e-7) and 2e-9 to 6e-8 from rho - 1 = 0.3 on.  The reference moved
         by dh 1.59e-9, 7.8e-11, 6.5e-12, 7.1e-12 and dlambda 1.8e-10, 2.4e-11, 5.5e-12, 4.4e-12
         by region (max 1.3e-8 in h).  Gradings against it: second stage `ms_s2d_st2_rar` dh
         2.75e-9 (max 8.0e-8), dlambda 2.57e-10; by region 5.68e-9, 3.52e-10, 5.19e-11, 4.15e-11
         and 5.16e-10, 1.21e-10, 3.39e-11, 6.92e-12.  First stage `ms_s2d_w2`: 7.75e-7, 3.70e-8;
         1.60e-6, 7.32e-8, 1.11e-8, 9.36e-9 and 7.29e-8, 2.07e-8, 8.72e-9, 3.96e-9.  Ratio first
         to second stage 280 in h, 144 in lambda (four shells on random points: 300, 160).  The
         cap defect was worth 1.6e-9 in rho < 3 and under 1e-10 beyond, 3.6 to 8 times less than
         the second stage's distance in each region: the -1/6 grades stand, and this is the
         reference to quote.  Its loss on the five fresh samples of the second stage
         (`fresh_sample_loss.py --ref`, `runs/ms_s2d_st2_rar/fresh_samples_ref_specref_nonlinear_big_l20_ladder_grid.json`):
         1.48e-16, 1.45e-16, 1.51e-16, 1.43e-16, 1.44e-16.  The same on every sample (random
         points: 4.2e-15, 1.35e-13, 2.10e-13, 1.22e-13, 1.2e-15), and 68, 430, 4900, 770 and 53
         times below the stage (1.0e-14, 6.3e-14, 7.4e-13, 1.1e-13, 7.6e-15).  The caveat of
         item 15, that at -1/6 the reference stood no better than the stage, is gone: the
         distances measure the stage.
         *-1/4* (`runs/ms_s2_025_w2`, same tag and grid): the old solution has |r| = 4.8e-3 on
         the grid (loss 2.3e-5); two steps give 2.07e-10 on 73434 rows (random points: 1.20e-12),
         cond 1.31e11.  The cap is gone here too (pole of the sphere 1.5e-5, 1.2e-4, 2.6e-5; was
         0.12, 0.14, 0.05), but the residual is now 1e-5 to 1e-4 everywhere near the sphere
         (equator at rho - 1 = 9e-3: 1.4e-5, 4.6e-5, 1.5e-5, five times what the random-point
         fit had there) and 1e-6 to 2e-6 at rho = 2.  The second stage has 2e-7 to 9e-7 outside
         its own spike.  The reference moved by dh 2.35e-6, 8.5e-8, 8.4e-9, 1.0e-9 (max 4.1e-5)
         and dlambda 9.7e-7, 4.7e-7, 1.8e-7, 6.2e-8, falling like 1/rho: a change of mass about
         ten times the spread of the random-point references.  Gradings against it: second
         stage `hs_025_n65k_st2_rar` dh 1.19e-6, dlambda 5.48e-7 (by region 2.46e-6, 8.5e-8,
         8.5e-9, 9.1e-10 and 9.95e-7, 4.84e-7, 1.83e-7, 6.3e-8); first stage `hs_025_n65k_w3`
         1.37e-6, 5.59e-7 (2.83e-6, 1.23e-7, 8.1e-9, 1.8e-9 and 1.02e-6, 4.87e-7, 1.86e-7,
         6.7e-8).  Both stages and the four random-point four-shell references sit within
         about 1e-7 of each other and 1e-6 from this one.  Reading: with the caps enforced,
         l <= 20 cannot hold the -1/4 solution to better than 1e-5 in the residual, 30 to 100
         times above the second stage, and the fit pays with the mass; the random-point fits
         were closer to the stages because their truncation error sat in the unsampled caps.
         At -1/4 the l <= 20 basis is the limit, not the points.
         *The second 8000-point sample at -1/4* (`big_l20_ladder_c8k_s1`, 1198906): loss
         4.33e-12 on 125018 rows.  It differs from the first 8000-point one by dh 3.2e-7,
         1.1e-8, 1.1e-9, 2.1e-10 and dlambda 1.1e-7, 6.1e-8, 2.3e-8, 8.0e-9 (two 4000-point
         samples: 1.07e-6, 1.0e-8, 7.9e-10, 1.5e-10 and 1.25e-7, 4.1e-8, 1.5e-8, 5.3e-9): the
         spread next to the sphere fell three times, the mass spread did not fall.  The second
         stage is at dh 9.5e-8, dlambda 1.8e-8 from it (1.97e-7, 5.8e-9, 4.7e-10, 2.4e-10 and
         3.0e-8, 2.0e-8, 7.6e-9, 2.6e-9), inside the spread: not resolved, as with every
         random-point reference.
         *Next: more l on the grid at -1/4.*  `--init` now accepts a reference in a smaller
         basis (fewer l or fewer radial modes; the new modes start at zero, so the start is the
         same function: checked on a small case, the larger basis starts at the converged
         residual of the smaller).  Queued warm from the l <= 20 grid reference, four shells,
         48 radial: 1199102 `l26_ladder_grid` (l <= 26, 96x54 nodes, 3264 unknowns) and 1199103
         `l32_ladder_grid` (l <= 32, 96x66 nodes, 3984 unknowns), both `--mem=58G` with the
         platform allocator.  The two losses on the grid against 2.07e-10 give the rate of
         convergence in l, and the l <= 32 one is the candidate yardstick.
      21. **The -1/6 case of the paper moved to the grid reference** (2026-12-16).
         `compare_stage_invariants.py --update --case "S2 = -1/6" ... big_l20_ladder_grid`
         (`plots/stage_invariants*`, copied to `Paper/figs`): first against second stage and
         first against the reference now coincide at every radius (0.6% in |dlambda|^2, 1.3% in
         K on the interior spheres; 3.4% in |dlambda|^2 on a boundary sphere), as at -1/24 and
         -1/12, and the second stage is 25 to 2900 times closer to the reference than the first
         over all spheres and invariants (rms over rho 3 - 30: |dlambda|^2 9.2e-10, |d sqrt s|^2
         1.7e-10, cross 7.2e-10, K 8.1e-9; first stage 2.9e-7, 2.8e-8, 1.8e-7, 7.3e-7).  Its
         differences are level at 1e-9 out to rho = 30 and rise to 1e-8 at the outer sphere; the
         growth like rho seen with the one-shell reference (2.7e-9 to 6e-7) was that reference's
         constant.  Distance to 4-D vacuum of the grid reference by region 3.0e-8, 1.1e-9,
         3.3e-10, 9.6e-11: 4 to 16 times below the second stage between the boundary spheres
         (35 at rho = 1.26), where the random-point reference was 10 to 40 times below it in the
         bulk and 2.8e-6 on the inner sphere (grid: 6.6e-8).  So in the bulk the reference is
         five times, not an order, closer to vacuum than the stage.
         `plot_error_vs_sqrtloss.py`: the -1/6 runs graded with `big_l20_ladder_grid`; the law is
         dh = 0.0552 sqrt(loss), scatter 0.28 decades (was 0.056, 0.27), dlambda 0.00303, 0.50.
         Paper (`paper.tex`, second-stage subsection): the two defects of the reference and
         their cures (four shells, grid) in five sentences; -1/6 row of the table (second stage
         2.6e-10, 2.7e-9; 5.7e-9, 3.5e-10, 5.2e-11, 4.2e-11; first stage's outer two regions
         1.1e-8, 9.4e-9); ratios 280 and 144; the "equal standing" caveat replaced by the
         reference's loss on fresh samples (1.4e-16 to 1.5e-16, 50 to 5000 times below the
         stage) and by where the stage's sample-to-sample spread comes from; chart-free
         paragraph (three amplitudes coincide to 3%; level to rho = 30, then rising); vacuum
         (factor five at -1/6); 0.055 sqrt L; reproducibility line.  The -1/4 row and its
         "upper bound" wording are unchanged and wait for the l <= 26, 32 references.
      22. **More l on the grid at -1/4: the references converge onto the second stage**
         (jobs 1199102, 1199103, 2026-12-16; four shells, 48 radial, warm from the l <= 20 grid
         reference embedded; graded on the mini).
         | reference (grid) | unknowns, nodes | loss on its grid | second stage `hs_025_n65k_st2_rar`: dh, dlambda | dh by region | dlambda by region |
         |---|---|---|---|---|---|
         | l <= 20 `big_l20_ladder_grid` | 2544, 96x42 | 2.07e-10 | 1.19e-6, 5.48e-7 | 2.46e-6, 8.5e-8, 8.5e-9, 9.1e-10 | 9.95e-7, 4.84e-7, 1.83e-7, 6.3e-8 |
         | l <= 26 `l26_ladder_grid` | 3264, 96x54 | 2.07e-12 | 7.40e-8, 3.66e-8 | 1.53e-7, 5.8e-9, 5.4e-10, 1.2e-10 | 6.7e-8, 3.1e-8, 1.2e-8, 4.1e-9 |
         | l <= 32 `l32_ladder_grid` | 3984, 96x66 | 1.39e-12 | 1.25e-8, 5.79e-9 | 2.56e-8, 2.9e-9, 2.9e-10, 1.4e-10 | 1.11e-8, 4.0e-9, 1.5e-9, 5.6e-10 |
         (cond 1.3e11, 2.6e11, 4.5e11; 2.6 h and 3.9 h on one A30, of which 47 and 80 min the
         first step with its compilation.)  First stage `hs_025_n65k_w3` against l <= 32: dh
         6.71e-7, dlambda 2.78e-8; by region 1.39e-6, 7.2e-8, 5.3e-9, 2.2e-9 and 5.7e-8, 7.8e-9,
         4.9e-9, 4.0e-9: the second stage is 54 times closer in h and 4.8 in lambda.  The old
         figure (2.7e-7 in h against the one-shell l <= 20 reference, called a bound) was the
         reference's error, 20 times the stage's distance now.
         The references themselves: l <= 32 minus l <= 26 is dh 6.56e-8 (1.36e-7, 4.8e-9,
         4.8e-10, 5.5e-11), dlambda 3.11e-8 (5.7e-8, 2.7e-8, 1.0e-8, 3.5e-9), again a mass
         difference; l <= 26 minus l <= 20 (grid) 1.13e-6, 5.12e-7.  So each enlargement moves
         the reference by 5 to 15 times the distance at which the second stage then sits from
         the larger one: the sequence l <= 20, 26, 32 approaches the stage (1.19e-6, 7.4e-8,
         1.25e-8 in h), and the stage is not yet resolved by it.  The loss on new samples
         predicts 0.055 sqrt(4.3e-13) = 3.6e-8 in h for the stage, three times the distance to
         l <= 32.
         What limits the reference now.  From l <= 26 to 32 the loss on the grid fell only 1.5
         times after falling 100 times from 20 to 26.  The residual of both along the axis is
         the same function of rho to within 30%: Ricci part 2e-6 to 6.5e-6 from rho - 1 = 5e-3
         to 0.3 and 2e-6 at rho = 2, oscillating; off the axis (theta = 0.4) it fell from 2e-6
         to 4e-7 with the six more l.  A residual on the axis that does not depend on l points
         at the 48 radial modes.  (The second stage has 7e-7 there.)  Outer condition of
         l <= 32: constants of the l = 0 parts -2.2e-10 and 8.9e-10, Robin expression below
         1e-8 at rho = 50, 90, 100.
         The l <= 20 grid reference through the stage's loss on five fresh samples: 1.84e-10,
         1.60e-10, 2.02e-10, 1.41e-10, 1.96e-10, its loss on the grid, as expected.
         Queued (2026-12-16), both four shells, `--mem=58G`, platform allocator: 1199354
         `l26_r64_ladder_grid` (l <= 26, 64 radial, 128x54 nodes, 4352 unknowns, warm from
         l <= 26: does the axis residual fall, and how far does the solution move), 1199355
         `l38_ladder_grid` (l <= 38, 48 radial, 96x78 nodes, 4704 unknowns, warm from l <= 32:
         does it move by less than 1.25e-8).  Running on the mini: the chart-free comparison of
         the -1/4 case against l <= 32 (`plots/stage_invariants_l32`) and the loss of that
         reference on fresh samples.
      23. **-1/4: radial modes do not move the reference, l does; the l <= 32 reference is
         farther from vacuum than the second stage beyond rho = 3** (2026-12-16/17).
         *64 radial modes* (`l26_r64_ladder_grid`, job 1199354, l <= 26, 128x54 nodes, 4352
         unknowns, warm from l <= 26 with 48; 2.6 h): loss on its grid 7.07e-13 (48 radial:
         2.07e-12), cond 1.6e12.  It differs from the 48-radial one by dh 4.04e-9 (7.8e-9,
         2.8e-9, 2.5e-10, 1.1e-10 by region) and dlambda 6.0e-11 (1.1e-10, 3.9e-11, 2.6e-11,
         3.1e-11); l <= 32 differs from either by 6.6e-8 and 3.1e-8.  The second stage is at
         7.38e-8, 3.66e-8 from it, as from l <= 26 with 48 (7.40e-8, 3.66e-8).  The Ricci
         residual on the axis fell from 2e-6 .. 6.5e-6 to 7e-7 .. 1.2e-6 near the sphere and
         from 2e-6 to 1e-8 at rho = 2 (item 22's reading: it was radial); the gauge and lambda
         parts next to the sphere (6e-6 .. 9e-6, 3e-6) are those of l <= 26.  So the radial
         truncation is worth 3e-9 in h beyond rho = 3 and nothing in the mass; the angular one
         is what moves the mass.
         *Chart-free comparison against l <= 32* (`plots/stage_invariants_l32*`): second stage
         against the reference, rms over rho 3 - 30: |dlambda|^2 3.8e-8, |d sqrt s|^2 7.2e-10,
         cross 2.6e-8, K 7.9e-8 (against the one-shell l <= 20 reference of the paper: 1.4e-6
         rising to 3e-5); first against second stage 1.7e-7, 3.7e-8, 1.2e-7, 8.1e-7; first
         against the reference 2.0e-7, 3.7e-8, 1.3e-7, 8.2e-7.  Distance to 4-D vacuum by
         region: reference 3.4e-7, 9.7e-8, 3.0e-8, 8.9e-9; second stage 6.6e-6, 1.8e-8, 4.6e-9,
         1.35e-9.  Beyond rho = 3 the l <= 32, 48-radial reference is 5 to 7 times FARTHER from
         vacuum than the second stage (the axis residual above), and 20 times closer inside
         rho = 3.  At -1/4 this reference is not the better solution in the far field, and
         beyond rho = 3 the stage's distance to it in h (2.9e-9, 2.9e-10, 1.4e-10) is what 16
         more radial modes change (2.8e-9, 2.5e-10, 1.1e-10).
         The loss of the l <= 32 reference on the stage's fresh samples could not be evaluated
         on the mini (131072 points with 3984 unknowns: killed for memory).
         Running: 1199355 (l <= 38, 48 radial; three hours in, still in its first step).
         Queued: 1199365 `l32_r64_ladder_grid` (l <= 32, 64 radial, 128x66 nodes, 5312
         unknowns, warm from l <= 32; 10 h limit; the largest solve so far, it may not fit the
         A30).  On the mini: the chart-free comparison against `l26_r64_ladder_grid`, for its
         distance to vacuum.
      24. **The two largest -1/4 solves failed for memory; the solver made leaner** (2026-12-17).
         - 1199355 (l <= 38, 48 radial, 4704 unknowns): killed by the host after 5 h 21 min,
           still in its first step, at 63.7 GB of resident memory on a 64 GB node.  The l <= 32
           solve had finished with 63.0 GB, the l <= 26 one with 64 radial modes with 48.3 GB.
         - 1199365 (l <= 32, 64 radial, 5312 unknowns): the GPU refused one allocation of
           17.6 GiB while building the Jacobian (24 GB A30).
         - `l26_r64_ladder_grid` in the chart-free comparison (`plots/stage_invariants_l26_r64*`,
           not committed): its distance to 4-D vacuum is 5.5e-7, 4.7e-10, 1.1e-10, 3.8e-11 by
           region, 38 to 41 times below the second stage beyond rho = 3 (l <= 32 with 48
           radial: 5 to 7 times ABOVE it).  The far field wants the 64 radial modes, the mass
           wants l: the reference to make is l >= 32 with 64.
         Causes and changes (`stationary/specref.py`):
         - `legendre_with_derivs` built every P_l by its own recurrence and differentiated it
           twice, so the traced program had sum(l) recurrence steps (272 for l <= 32), each
           carried through the Christoffel symbols, the Ricci tensor and the Jacobian; the
           time of the first step had grown like sum(l) (30, 47, 80 min for l <= 20, 26, 32,
           the same 47 min with 64 radial modes).  `legendre_table` gives all P_l, P_l', P_l''
           from one recurrence (P_k' = P_{k-2}' + (2k-1) P_{k-1}, the same for P''): L steps.
           Checked on `l32_ladder_grid` at 404 points, the poles included: h, Gamma, lambda
           and the three residuals agree with the old evaluation to 1e-16 .. 4e-15.  On the
           mini, l <= 20 with 12 radial modes on 300 points: first step 152 s with the new
           table, 350 s with the old one; the whole run (one step, then the final loss, the
           mode table and the files, each compiled anew) 327 s against 4566 s; host memory
           9.65 GB against 10.86 GB.
         - `--jvp-block N` (default 32, as before): the tangents pushed through the residual at
           once; the refused allocation is the working memory of one block.
         - the Jacobian is transposed on the host, so the device holds one copy.
         Resubmitted, grid, four shells, warm from `l32_ladder_grid`, `--mem=60G`, 10 h:
         1199398 `l32_r64_ladder_grid` (128x66 nodes, block 8), 1199399 `l38_ladder_grid`
         (48 radial, 96x78, block 16), 1199400 `l38_r64_ladder_grid` (6272 unknowns, 128x78,
         block 8).
      25. **-1/4 resolved: the l <= 38, 64-radial reference; the second stage is at 1.04e-8 in
         h and 3.4e-9 in lambda** (2026-12-17).
         The three solves of item 24 ran with the leaner solver (grid, four shells, warm from
         `l32_ladder_grid`, each converged in two Gauss-Newton steps):

         | tag (job) | basis, nodes, unknowns | first step, whole job, host memory | loss on grid | cond |
         |---|---|---|---|---|
         | `l32_r64_ladder_grid` (1199398) | l <= 32, 64 radial, 128x66, 5312 | 25 min, 54 min, 26 GB | 2.90e-15 | 2.8e12 |
         | `l38_ladder_grid` (1199399) | l <= 38, 48 radial, 96x78, 4704 | 27 min, 55 min, 25 GB | 1.40e-12 | 7.4e11 |
         | `l38_r64_ladder_grid` (1199400) | l <= 38, 64 radial, 128x78, 6272 | 30 min, 63 min, 31 GB | 1.54e-16 | 4.6e12 |

         (old code: l <= 32 with 48 radial took 80 min for its first step and 63.0 GB; l <= 38
         with 48 was killed at 63.7 GB.)  With 48 radial modes the loss stays at 1.4e-12 from
         l <= 32 to 38: that is the radial floor; with 64 it falls 19 times from l <= 32 to 38.
         *Convergence of the reference.*  In l, at 64 radial: 26 -> 32 moves it by dh 6.56e-8,
         dlambda 3.11e-8; 32 -> 38 by dh 4.99e-9 (1.03e-8, 3.8e-10, 3.9e-11, 4.4e-12 by
         region), dlambda 2.52e-9 (4.6e-9, 2.2e-9, 8.2e-10, 2.9e-10): 13 and 12 times less per
         six l (the same numbers at 48 radial).  At that rate what is left beyond l <= 38 is
         about 4e-10 in h and 2e-10 in lambda (an extrapolation from two steps).  In the radial
         modes, 48 -> 64 moves it by dh 4.06e-9 (7.9e-9, 2.8e-9, 2.5e-10, 1.1e-10), dlambda
         6e-11, the same at l <= 26, 32 and 38, while the residual falls 100 times.
         *Gradings (`grade_rotated_<tag>.json`):*

         | spectral reference | second stage `hs_025_n65k_st2_rar` dh, dlambda | dh by region | dlambda by region |
         |---|---|---|---|
         | l <= 32, 64 radial | 1.18e-8, 5.78e-9 | 2.43e-8, 1.16e-9, 1.13e-10, 1.01e-10 | 1.11e-8, 3.98e-9, 1.51e-9, 5.35e-10 |
         | l <= 38, 48 radial | 1.12e-8, 3.44e-9 | 2.29e-8, 2.95e-9, 2.89e-10, 1.38e-10 | 6.82e-9, 1.83e-9, 7.11e-10, 2.76e-10 |
         | l <= 38, 64 radial | 1.04e-8, 3.43e-9 | 2.16e-8, 9.91e-10, 1.15e-10, 1.03e-10 | 6.80e-9, 1.80e-9, 6.85e-10, 2.50e-10 |

         First stage `hs_025_n65k_w3` against l <= 38, 64 radial: dh 6.71e-7 (1.39e-6, 7.21e-8,
         5.31e-9, 2.14e-9), dlambda 2.63e-8 (5.39e-8, 5.96e-9, 4.03e-9, 3.73e-9).  The second
         stage is 65 times closer in h and 7.7 times in lambda.  Its distance in h has stopped
         falling with l (1.19e-6, 7.4e-8, 1.25e-8, 1.12e-8 at l <= 20, 26, 32, 38 with 48
         radial) and is 25 times what is left of the reference's truncation; in lambda it is
         15 times that, and it still has the 1/rho profile of a mass difference (the stage's
         mass, then: the reference's own move 32 -> 38 was along the same profile, 2.5e-9, and
         took the distance from 5.8e-9 to 3.4e-9).  Residual of the l <= 38, 64-radial
         reference at the pole of the inner sphere: Ricci 1e-8, gauge 2e-8, lambda 4e-8 (l <= 32
         with 64: 5e-8, 5e-7, 2e-7), the same as on the rest of the sphere.
         *Chart-free comparison against l <= 38, 64 radial* (`plots/stage_invariants_l38_r64*`;
         against l <= 32, 64 radial in `plots/stage_invariants_l32_r64*`), rms over rho 3 - 30:
         second stage against the reference |dlambda|^2 1.67e-8, |d sqrt s|^2 6.2e-10, cross
         1.18e-8, K 3.3e-8 (l <= 32/64: 3.7e-8, 7.1e-10, 2.6e-8, 7.1e-8); first against second
         stage 1.72e-7, 3.67e-8, 1.17e-7, 8.13e-7; first against the reference 1.84e-7, 3.66e-8,
         1.24e-7, 8.27e-7.  The second stage is 10, 60, 10 and 24 times closer to the reference
         than the first, and the two differences of the first stage agree to 7%, 0.3%, 6%, 2%.
         Distance to 4-D vacuum by region: reference 3.2e-9, 4.9e-10, 1.2e-10, 3.8e-11
         (l <= 32/64: 3.9e-8, 4.9e-10, 1.2e-10, 3.8e-11); second stage 6.6e-6, 1.8e-8, 4.6e-9,
         1.35e-9; first stage 2.4e-5, 9.4e-7, 1.8e-7, 5.0e-8.  The reference is 2000 times
         closer to vacuum than the second stage inside rho = 3 and 35 to 38 times beyond: at
         -1/4 too it is now the better solution everywhere, and the reversal of item 23 was the
         48 radial modes.
         *Error law* (`plot_error_vs_sqrtloss.py`, -1/4 runs graded with `l38_r64_ladder_grid`
         and counted as resolved): dh = 0.0534 sqrt(loss) over 42 runs, scatter 0.28 decades
         (was 0.0552 over 40); dlambda 0.00304, 0.49.  The -1/4 second stage is at 0.016
         sqrt(loss), 3.3 times below the law (which predicted 3.5e-8); the first stage at 0.047.
         *Far field of the difference.*  From rho = 6 to 60 the relative difference between the
         second stage and the reference is level: 1.7e-8 .. 1.9e-8 in |dlambda|^2 and 2.9e-8 ..
         4.1e-8 in K (`plots/stage_invariants.json`).  At points of equal lambda these go like
         M^-2 and M^-4, so it is a relative mass difference of 9e-9 (dM = 6e-9), and 2 dM / rho
         is the measured dlambda by region to 10 - 20%.
         *Paper and figures* (`paper.tex`, second-stage subsection): the paragraph "The largest
         amplitude" rewritten (it said the order was reversed and the distances upper bounds):
         the sequence in L at J = 48, the radial floor, the grading against L = 38, J = 64, the
         extrapolated truncation, the chart-free ratios (3 to 115), vacuum (reference 27 to 360
         times closer than the second stage), the mass difference.  Table row -1/4: first
         2.6e-8, 6.7e-7; 1.4e-6, 7.2e-8, 5.3e-9, 2.1e-9; second 3.4e-9, 1.0e-8; 2.2e-8,
         9.9e-10, 1.2e-10, 1.0e-10; caption without "upper bounds".  Error law 0.053 sqrt(L),
         42 runs; the -1/4 second stage: law 3.5e-8, measured 1.0e-8.  `plots/stage_invariants.*`
         (case -1/4 with `--update`), `plots/error_vs_sqrtloss*` and the three `Paper/figs`
         copies redone; the l <= 20 one-shell versions are in git history (f19f5d5).
         *Loss of the reference on the stage's fresh samples* (`fresh_sample_loss.py --ref`, on
         the mini: 5 min and 10 GB with the shared recurrence, where the l <= 32 evaluation
         had been killed): 4.5e-17, 4.1e-17, 5.1e-17, 3.6e-17, 5.3e-17; the second stage on the
         same samples 2.1e-13, 9.9e-13, 1.2e-12, 2.3e-13, 4.3e-13: 4700 to 24000 times above.
         (The l <= 20 grid reference had 1.4e-10 .. 2.0e-10 there.)  One sentence in the paper.
      8. **l <= 20 at -1/4 (job 1196603, 66 min)**: Gauss-Newton stalls at |r| = 1.09e-6, loss
         1.19e-12 on its own points (`damp`, l <= 14: 2.1e-9); the first stage
         `ms_s2_025_w2` is at rms dh 6.56e-6, dlambda 3.82e-7 from it (7.0e-6, 3.9e-7 from
         `damp`: hardly moved).  Its far field is no cleaner than at -1/6: Robin(P) of l = 0 is
         -3.5e-7, -3.2e-7, -3.2e-7 at rho = 30, 50, 70 (flat, not falling), the P2 slope -3.10 at
         rho = 100.  More angular modes did not cure the far field, which points at the RADIAL
         truncation (48 Chebyshev modes of log rho) as the floor at the hard end; the `l14_r64`
         run of item 7 is the test.
         Graded on the mini (`grade_rotated.py --tag big_l20`): the width-40 first stage
         `hs_025_n65k_w3` is at rms dh 7.24e-7, dlambda 5.30e-8 from it (3.31e-6, 1.97e-7 from
         `damp`); by region dh 1.44e-6, 2.31e-7, 2.28e-7, 2.35e-7 and dlambda 6.4e-8, 4.0e-8,
         5.0e-8, 5.5e-8.  The second stage `hs_025_n65k_st2_rar`: 2.65e-7, 4.19e-8; by region
         dh 3.59e-7, 2.26e-7, 2.26e-7, 2.34e-7, dlambda 2.5e-8, 3.7e-8, 4.7e-8, 5.2e-8.  Both
         stages sit on the same flat floor beyond rho = 3 (2.3e-7 in h, 4e-8 to 5e-8 in lambda,
         growing outward), where the two networks differ from each other by only 7.2e-8,
         5.3e-9, 2.1e-9 (item c): that floor is the reference's.  Only next to the sphere does
         the reference resolve the stages apart (1.44e-6 -> 3.59e-7, 4 times).  The paper's
         7.0e-6 and 3.9e-7 at -1/4 are therefore bounds too; against this reference the
         width-20 network is at 6.6e-6, 3.8e-7 (unchanged, its own error dominates there).
         Author: "do the same for 1/4".  Queued on `runs/ms_s2_025_w2` (2026-12-11 19:40 UTC):
         l <= 14, 64 radial (`l14_r64`) and l <= 20, 64 radial with 6000 + 800 points
         (`l20_r64`); `big_l20` (48 radial) is the one above.  Jobs 1196772, 1196773 carried the
         `--export` mistake of item 7 and were cancelled; the real ones are 1196804, 1196805.
      5. l <= 20 at -1/4 (`ms_s2_025_w2`, tag `big_l20`, job 1196603): Newton 10 at 1.19e-12
         on its own points (`damp`, l <= 14: 2.1e-9), still running (2026-12-11).
15. **L2 error against sqrt(loss), every first and second stage with a yardstick (2026-12-13;
   author: "plots error(L2) vs sqrt(loss)").**  `scripts/plot_error_vs_sqrtloss.py` (new) ->
   `plots/error_vs_sqrtloss.png`, `.json`.  One point per run: x = sqrt(loss), y = rms error over
   the shell, in h and in lambda (V for the stationary runs).  The runs: every second stage with a
   `report.json` (found by `stage_base` in its `config.json`) and its first stage, 44 in all; left
   out are probes, `*_nan900` and the weighted-gauge Kerr pair (its rms_dh is a chart difference).
   Read from `runs/_cluster/<run>/{report,config,fresh_samples}.json`, copied from Mendieta in one
   tar (`runs/_cluster` is ignored by git; the table itself is `plots/error_vs_sqrtloss.json`).
   a. The yardstick: the exact solution for the Weyl two-rod, Kerr and Manko-Novikov runs (rms_dh,
      rms_dlam of `report.json`); for the quadrupolar data the spectral reference
      (`grade_rotated_<tag>.json`: l <= 14 at -1/24, l <= 20 at -1/12 and -1/6), and at -1/4 and -0.30,
      where the reference does not resolve the networks (item 14), the points are upper bounds,
      drawn open and left out of the numbers below.
   b. Which loss: the median of the loss on five fresh samples (`fresh_samples.json`), the training
      loss where there is no such file (three Weyl first stages).  The training loss of a second
      stage can sit far below its loss on new points (`wr_close4_st2_rar`: 6.9e-17 against a median
      of 3.7e-15), and the mean of five fresh samples is set by one sample with a few large
      residuals (the same run: 3.0e-12).  Scatter of log10(dh / sqrt(loss)) over the 40 resolved
      runs: 0.27 with the median, 0.24 with the training loss (largest ratio 0.40, that run), 0.42
      with the mean.
   c. **Result: rms dh = 0.056 sqrt(loss) (geometric mean), scatter 0.27 decades (a factor 1.9),
      over sqrt(loss) from 1e-11 to 2e-5, i.e. 12 decades of loss, across four problems, static and
      stationary, first and second stages, exact and spectral yardsticks.**  Range of the ratio
      0.017 to 0.21 but for one run, `mn_b1_r100_st2_uni` (0.005: uniform points, fresh median
      4.3e-10 against a training loss of 8.9e-13, the heavy tail of item 13d.1).  The second stages
      lie on the line of the first stages: a stage lowers error and sqrt(loss) together.
   d. lambda (V): 0.0031 sqrt(loss), scatter 0.50 decades, range 1e-4 to 0.037 -- the same slope,
      18 times lower and twice as scattered; the loss is dominated by h.
   e. The upper bounds.  The two FIRST stages at -1/4 and -0.30 lie on the line (0.051 and 0.040):
      their distance to the l <= 20 references is what the line predicts for their error.  The two
      SECOND stages lie above it: 0.41 sqrt(loss) at -1/4 and 1.4 at -0.30, where the resolved runs
      are at 0.02 to 0.2.  If the line holds there, the error of those second stages in h is
      3.7e-8 at -1/4 and 6.7e-7 at -0.30, 7 and 24 times below their distance to the spectral
      reference: one more sign that this distance is the reference's.
16. **Into the paper (2026-12-13; author: "when finished we can add it to the paper", "small
   captions with the plots error(L2) vs sqrt(loss)").**  `paper.tex`: a paragraph "A second stage"
   in Sec. III (the ansatz h = h_0 + eps (h_c - delta), lambda = lambda_0 lambda_c^eps, eps =
   0.022 sqrt(L_0), the settings); a subsection "A second stage" in the quadrupole section
   (Table `tab:stages`: loss on fresh samples and distance to the spectral reference of both
   stages at -1/24, -1/12, -1/6, -1/4; paragraphs "Without the charts" (item 14e.10, 12, 14),
   "Distance to vacuum" (14e.13), "The largest amplitude" (the distances at -1/4 are bounds),
   "Error and loss" (item 15)); figures `figs/stage_invariants.png`, `figs/stage_vacuum.png`
   (copies of `plots/stage_invariants.png`, `plots/stage_invariants_vacuum.png`) and
   `figs/error_vs_sqrtloss.png` (copy of `plots/error_vs_sqrtloss_column.png`, the one-column
   layout); an item in the reproduction appendix; `refs.bib`: `WangLai2024` (multi-stage
   networks; marked VERIFY).  To make room for the word, the paper's SSBroyden "stages" of 10000
   iterations are now "passes" (18 places, a commit of its own: revert that commit to undo it).
   Built with latexmk into a scratch directory (no undefined reference; the 7 overfull boxes
   are in the older tables); `Paper/paper.pdf` was not touched.
   Update, same day: the -1/12 row of the table, the text and the three figures use the l <= 20
   reference (item 14e.15); a sentence says that at -1/6 the reference's loss on fresh samples
   is no lower than the second stage's, so that distance estimates the error of either (item
   14e.11).
17. **The first quasi-Newton update after the identity is rescaled (2026-12-25; found in SBH's
   second stage, checked here at the SBH session's request).**  In
   `Crunch/Optimizers/minimize_backtracking.py` the first pair rescales the matrix (identity ->
   c I, c = y.s / y.y, option `initial_scale`; carried H -> c H, c = y.s / y.H.y, option
   `rescale_carried`), but the SSBroyden update that follows was given the step length alpha of
   the matrix BEFORE the rescaling.  It reads s.B.s = -alpha s.g, which for the rescaled matrix
   holds with alpha / c, so b = s.B.s / y.s came out c times too large and the self-scaling
   (tau = min(1, y.s / s.B.s), which only enlarges H) multiplied H by about c once more.  For
   c ~ 1 nothing happens; in a second stage the parameters act through eps and c ~ 1 / eps^2.
   - *Two copies.*  The file exists twice, identical: `<repo>/Jax/Crunch` (the one a checkout
     imports: the log's "from .../PINN/Jax") and `Stationary/Jax/Crunch` (the hub, which
     carries only `Stationary/`).  Both got the same change.
   - *The change.*  Option `first_alpha` (default off = the historical behaviour; the same lines
     as SBH's commit c0a564a): the first update gets alpha / c.  `train.py --qn-first-alpha`
     (`cfg.qn_first_alpha`).  New per-call statistics `first_scale` (c), `alpha_first`,
     `alpha_med`, `alpha_min`; the `[qn] block` line now ends with `[step <median> min
     <smallest> ev <loss and gradient calls> scale <c, when not 1>]`.
   - *On a quadratic* (40 unknowns, condition 1e3, parameters acting through eps; 40 iterations
     from I with `initial_scale`, Wolfe; `tests/test_qn_merged.py`, two new tests): with the
     option the run is the same at every eps (c = 31, 3.1e5, 3.1e11 for eps = 1e-2, 1e-4,
     1e-7): median accepted step 1, 23 - 26 first trials accepted, 2e-7 .. 4e-7 above the
     minimum, 83 - 87 evaluations.  Without it: median step 7e-2, 3e-6, 1e-18; one first trial
     accepted; 124, 171, 352 evaluations; 2e-12 above the minimum at eps = 1e-2 (there the
     over-scaled H happened to do better than the right one), 1e-2 at 1e-4, and the run leaves
     the minimum altogether at 1e-7.
   - *On the -1/12 second stage* (`ab_none_st2_rar`'s settings exactly: plain identity,
     never restart, width 40, 32768 + 2048 + 2048 points per draw, redraw every 100 with
     `--rar-frac 0.5`; first 300 iterations on the mini; runs `ab_none_st2_rar_fa_off_probe`,
     `ab_none_st2_rar_fa_on_probe`, only the flag differs).  Without the option the probe
     reproduces the paper run's first block (loss 2.0029e-11 after 100 iterations; the cluster
     run 2.0035e-11), and the factor is c = 4.6e4: the fault IS in the paper's second stages.
     Its mark in block 1: median accepted step 0.24, smallest 3.9e-10, 10 first trials of 100
     accepted (SBH's faulty runs: every step 1e-6 .. 1e-5, 0 or 1 of 250).  Loss after 100,
     200, 300 iterations: 2.0029e-11, 1.9855e-11, 1.9679e-11 without, 2.0096e-11, 1.9917e-11,
     1.9797e-11 with the option (1873 s and 1989 s).  So over the first 300 iterations the
     option gains nothing here (0.6% higher, within what a different path gives).  The block
     lines of the probes (step statistics with the option) were in a scratch directory that
     was cleared before they were copied; the losses above are from the runs' `history.json`.
   - *Not measured*: the whole run (24500 iterations in the paper run; the first blocks gain 1%
     each in both variants and the descent starts later), and the recipe's present start
     (`--qn-identity-scale loss`, where the factor is y.s / y.H.y of the first pair).
   - *Decision*: the option stays off; no paper run changes.  A full-length -1/12 second stage
     with the option (the only difference) against `ab_none_st2_rar` would settle whether it
     gains later in the run.
   - *The whole run (2026-12-29, job 1202387, `ab_none_st2_rar_first_alpha`; the paper run's
     command with `--qn-first-alpha`, and `--no-qn-reject-increase` because that rule entered
     the code after the paper run; 32768 + 2048 + 2048 points per draw).*  Figure
     `plots/first_alpha_full_run.png` (`scripts/plot_loss_compare.py`, new: loss against
     iteration of several runs, their ratio, and the fresh-sample medians).
     | state | loss on the block's sample | loss on 5 fresh samples, median (range) | rms dh | rms dlambda |
     |---|---|---|---|---|
     | paper run, iteration 21000 | 3.64e-17 | 3.5e-17 (2.7e-17 .. 3.1e-16) | 1.72e-10 | 6.0e-12 |
     | with the option, iteration 21000 | 3.39e-17 | 3.2e-17 (2.4e-17 .. 3.3e-17) | 1.57e-10 | 5.4e-12 |
     | paper run, end (24500) | 1.76e-16 | 1.21e-16 (1.12e-16 .. 1.33e-16) | 4.32e-10 | 4.26e-11 |
     | with the option, end (24800) | 1.10e-16 | 8.4e-17 (7.7e-17 .. 8.7e-17) | 2.73e-10 | 3.26e-11 |

     Distances to the spectral reference `specref_nonlinear_big_l20` (l <= 20, the one the
     paper grades -1/12 against).  The ratio of the two losses (with / without) at equal
     iteration: 0.99 .. 1.02 up to iteration 1000, median 0.89 (0.81 .. 1.02) from 1100 to
     5000, 0.90 (0.79 .. 1.10) to 10000, 1.08 (0.91 .. 1.21) to 21000.  Block 1 with the
     option: 40 first trials of 100 accepted, median step 0.44, smallest 1.9e-2, 253
     evaluations (without: 10 first trials, smallest step 3.9e-10); from block 3 on the two
     runs accept about the same number of first trials.  6151 s against 6259 s.
     **Reading: the option costs nothing and gains nothing at -1/12**: the two runs are the
     same curve within 20% for 21000 iterations and the same solution within 10%.  The fault
     is repaired here by the run itself within the first two blocks.  At -1/24
     (`ms_s2h_st2_rar`) its mark lasts longer, blocks 1 to 9 without one first trial accepted
     and 0.6 to 5% gained per block, about 1000 iterations of 16500; not measured there with
     the option.  The option stays off.  What the comparison did show is item 18.
18. **A plateau stop returned the last state, not the best one (found 2026-12-29 from the two
   curves of item 17; in the code since 2026-10-02).**
   - *What the curves show.*  Both -1/12 runs reach their lowest loss near iteration 21000 and
     then rise for 3500 iterations until the plateau rule stops them.  In the paper run
     block 210 skips one update and from block 211 to the end no block accepts a single first
     trial; with the option (whose block line prints the steps) block 214 accepts a step of
     5.1e-16 and from block 215 on the median accepted step is 1e-15 .. 3e-14 and a block costs
     2300 .. 2700 evaluations instead of 220: the inverse Hessian is about 1e15 too large, and
     with "never restart" and a self-scaling that only enlarges it stays so.  Each block still
     gains 3 to 70% on its own sample, but the loss on fresh samples rises 2.6 to 3.5 times
     and the distance to the spectral reference 1.7 to 2.5 times in h and 6 to 7 times in
     lambda (table of item 17): those steps fit the block's sample.  Which update enlarges
     the matrix is not identified (a pair at rounding level is the candidate: the step of
     5.1e-16).  The option of item 17 does not prevent it.
   - *The same at -1/24* (`ms_s2h_st2_rar`, job 1194702, same points per draw): lowest loss
     1.83e-17 at block 126, no first trial accepted from block 127 on, end at 16500 with
     5.03e-17.  The state saved at iteration 12000 against the end, graded against
     `specref_nonlinear_l14`: dh 1.15e-10 against 1.88e-10, dlambda 4.8e-12 against 2.66e-11;
     fresh-sample loss 2.1e-17 (1.9e-17 .. 3.8e-16) against 3.8e-17 (3.7e-17 .. 3.9e-17).
     Not at -1/6 (2 blocks of 263 without a first trial; lowest loss 6 blocks before the end)
     and not at -1/4 (none; it ends at the iteration cap, at its lowest loss).
   - *Why the bad state was kept.*  The window rule (best held loss of the last 40 blocks
     against the best before them) needs 40 blocks to notice, by construction, and the run is
     then meant to go back: the log of every one of these runs ends with "restored the best
     field seen (fixed-sample loss 2.72e-17); the last block's was 1.76e-16".  It did not.
     Commit be0a904 (2026-10-02, "restore the best field only on a plateau stop") replaced
     `if best_x is not None: x = best_x` by the new condition and lost the assignment; since
     then the line is printed and the last state returned.  The cluster's logs hold it 76
     times.  Where a run merely stops improving the two states are the same to a few per cent;
     where the last block is far above the best held loss they are not (the two are different
     samples, the last block's with `--rar-frac` reads about 1.5 times higher, so only large
     ratios mean something):
     | run | best held loss | last block | ratio |
     |---|---|---|---|
     | `mn_b1_r100_st2_rar` (the stage of item 7b, already discarded) | 2.1e-15 | 4.2e-12 | 2000 |
     | `mn_b1_r100_st2_rar_v2` | 7.5e-15 | 7.8e-14 | 10 |
     | `ab_none_st2_rar` (S2 = -1/12, paper table) | 2.7e-17 | 1.8e-16 | 6.5 |
     | `wr_close4_st2_rar` | 1.8e-17 | 6.9e-17 | 3.9 |
     | `ms_s2h_st2_rar` (S2 = -1/24, paper table) | 1.5e-17 | 5.0e-17 | 3.3 |
     | `kerr_a06_wgt_st2_rar` | 1.3e-15 | 2.7e-15 | 2.1 |
     | `mn_b1_r100_src_st2_rar` | 3.0e-15 | 5.4e-15 | 1.8 |
     | `kerr_a06_r100_st2_rar` | 1.9e-13 | 3.3e-13 | 1.7 |
     | `ms_s2d_st2_rar` (S2 = -1/6, paper table) | 7.1e-15 | 1.1e-14 | 1.6 |
     All of these are second stages, 32768 + 2048 + 2048 points per draw except where the name
     says otherwise.  Of the first trainings only the hard-amplitude ones of October stand
     out: `ms_s2_030_b40_w1`, `_w2`, `_w3` (4.9, 2.5, 2.7), `ms_s2_030_w3` (2.7) and
     `ms_s2_025_w3` (1.5); no first stage of the paper table does.
   - *The repair.*  `x = best_x` is back in `ssbroyden_phase`; `tests/test_qn_stall.py::
     test_a_plateau_stop_returns_the_best_field_and_not_the_last` fails without it (a real
     first block, then blocks that walk away with a falling reported loss) and passes with
     it; the 45 quasi-Newton tests pass.
   - *What it means for the paper.*  The second-stage rows at -1/24 and -1/12 of the table
     are the degraded end states: 1.9e-10 / 2.7e-11 and 4.3e-10 / 4.3e-11 in h / lambda, where
     the states the recipe meant to keep are near 1.2e-10 / 5e-12 and 1.7e-10 / 6e-12 (the
     states saved last before the break, at 12000 and 21000; the best states themselves
     were not saved).  By the error law the spectral references' own errors at their
     fresh-sample losses (1e-21 and 9e-19) are far below these at -1/24 and about 5e-11 / 3e-12
     at -1/12, so the lambda distance at -1/12 is then within a factor 2 of what its reference
     resolves.  Nothing in the paper is changed yet: the rows need the runs redone with the
     repaired code (the same commands; 84 and 105 minutes on one A30), which is the author's
     decision.

19. **Why the inverse Hessian breaks at the end of a second stage, and a guard (2026-12-30;
   the open point of item 18).**
   - *The gradient has three good digits there.*  At the state of `ab_none_st2_rar_first_alpha`
     saved at iteration 21000 (loss 3.2e-17 on a fresh sample, gradient norm 2.5e-9), moving
     every parameter by a random 1e-16 of itself, one unit of rounding, changes the loss by
     7e-8 of itself and the gradient by 1.7e-3 of its norm; by 1e-14: 2e-7 and 2.2e-3; by
     1e-12: 1.9e-5 and 0.62, a real change.  So the gradient is known to 2e-3 of its norm and
     no better.  (A reading, not measured term by term: the residual of the second stage,
     6e-9, is the difference of terms of order one, so it carries a rounding of 1e-7 of
     itself; the gradient is a sum of residual times derivative whose terms cancel at a
     minimum while their rounding does not.)  Along -g the loss still follows its linear
     prediction: 0.94 and 0.71 of it for predicted decreases of 1e-6 and 1e-4 of the loss.
   - *What that does to the quasi-Newton step* (reproduced on a quadratic: 60 unknowns,
     condition 1e6, a noise of 1e-9 added to the gradient and redrawn whenever a bit of x
     changes, blocks of 100 iterations that carry H and move the minimum by 1e-7).  The
     direction p = -H g amplifies the noise of g along the soft directions, and a line search
     along it finds nothing: it backs off to a step of 1e-13 .. 1e-18.  There x does not move
     within rounding, so (i) "f_new <= f + 1e-4 alpha g.p" holds because alpha g.p is below
     the rounding of f, (ii) "|g_new.p| <= 0.9 |g.p|" holds because g_new is another draw of
     the noise, and the search reports success.  The pair has |y| = the noise (1.1e-8 in the
     toy, five such pairs in one block, at steps 3.7e-13, 2.5e-5, 1.2e-13, 1.4e-18, 5.3e-17)
     and the update takes it: the norm of H goes from 2.7 to 1.8e12 in that block and to
     2e14 in the next.  From then on no first trial is accepted, the steps are 1e-15 .. 1e-18,
     and the loss rises (in the toy without bound; with 20 unknowns and condition 1e4 the same
     happens in block 4).  The same marks as in the two -1/12 runs and the -1/24 run: one
     tiny step, then `first 0`, steps of 1e-15, ten times the evaluations.
   - *The guard* (Crunch option `noise_guard`, both copies; `train.py --qn-noise-guard`,
     `cfg.qn_noise_guard`; default off).  At the start of each call the optimiser evaluates the
     loss and the gradient once more at x (1 +- 4 units of rounding) and takes the differences
     as the rounding of the loss, eps_f, and of the gradient, eps_g (one evaluation in about
     250).  Then (a) a returned point without sufficient decrease, or one whose decrease is
     within 2 eps_f and whose |y| < 10 eps_g, is a failed search: no step, no update, the call
     returns (`stats['ls_failed']`); (b) a step that lowers the loss but has |y| < 10 eps_g is
     taken and its update skipped.  In the trainer a call that returns this
     way is status 3: the block is over, the next one runs on a new sample
     ("[resample retry n] ... after the rounding-limited block") with the same H, which the
     failed pair never touched; three such blocks in a row without any gain are a stall, the
     phase stops and the best state is restored (item 18).  The block line gains
     `[noise <pairs kept out> eps_g/|g| <the gradient's rounding over its norm>, search ended in
     rounding]`.  A new option
     `trace` (a list) receives one record per iteration (step, |s|, |y|, cosine, b, updated).
   - *On the toy*: without the guard H reaches 7e15 and the loss overflows; with it, over 40
     blocks, the norm of H stays below 22, every block returns to the floor (1e-18) and ends
     after 30 to 90 iterations on a search with nothing left to resolve.
   - *A first version was wrong and the short probe caught it* (job 1202780): it also asked
     every pair for the curvature condition y.s >= (1 - c2) alpha |g.p| of a successful Wolfe
     search.  At the start of a second stage every step ends at alphamax with the slope still
     negative and misses it, and that pair is the one that tells H it is 4.6e4 times too small:
     no update in 300 iterations, H = I, 1102 evaluations per block, loss 2.0247e-11,
     2.0205e-11, 2.0206e-11.  The condition is gone; the noise alone decides.
   - *Tests* (`tests/test_qn_merged.py`, three new, one of them at two values of eps; 49 quasi-Newton tests pass): the toy with
     and without the guard; the guard changes nothing (bit for bit, one more evaluation) on a
     clean quadratic; in the trainer a rounding-limited block hands on its H, the next block
     runs on another sample, and three without gain stop the phase.
   - *On the -1/12 second stage, first 300 iterations* (job 1202785, short partition, the paper
     run's command plus the option; 32768 + 2048 + 2048 points per draw): loss 2.003472e-11,
     1.984543e-11, 1.968858e-11 after blocks 1, 2, 3 (paper run: 2.0035e-11 and 1.967042e-11
     after blocks 1 and 3), no pair kept out, first-pair factor 4.6e4, 116 s.  Far from the
     rounding the guard is not felt.
   - *Not yet shown*: the end of the stage.  Full run queued, job 1202787,
     `ab_none_st2_rar_guard`; and the two runs of item 18 with only the restoration repaired,
     jobs 1202776 (`ab_none_st2_rar_best`) and 1202777 (`ms_s2h_st2_rar_best`).

20. **The three runs of item 19 (finished 2026-12-31; jobs 1202776, 1202777, 1202787).**  All at
    32768 + 2048 + 2048 points per draw, the paper runs' commands, commit c1ed5dc; logs copied
    next to each run's files; graded on the mini with `runs/post_best_guard.sh`.
   - *The stop now returns the best state.*  Closing lines: -1/12 without the guard "restored
     the best field seen (fixed-sample loss 2.174220e-17); the last block's was 3.517812e-17";
     -1/12 with the guard 1.544531e-17 against 1.200557e-16; -1/24 2.259475e-18 against
     9.622934e-18.

     | state (32768 + 2048 + 2048 points per draw) | iterations | held loss of the returned state | loss on 5 fresh samples, median (range) | rms dh | rms dlambda |
     |---|---|---|---|---|---|
     | -1/12 paper run `ab_none_st2_rar` (last state) | 24500 | 1.76e-16 | 1.21e-16 (1.12e-16 - 1.33e-16) | 4.32e-10 | 4.26e-11 |
     | -1/12 `ab_none_st2_rar_best` (best state) | 25700 | 2.17e-17 | 4.1e-17 (2.0e-17 - 4.8e-16) | 1.65e-10 | 5.84e-12 |
     | -1/12 `ab_none_st2_rar_guard` (best state, noise guard) | 25241 | 1.54e-17 | 2.8e-17 (1.4e-17 - 8.6e-16) | 1.46e-10 | 4.59e-12 |
     | -1/24 paper run `ms_s2h_st2_rar` (last state) | 16500 | 5.03e-17 | 3.8e-17 (3.7e-17 - 3.9e-17) | 1.88e-10 | 2.66e-11 |
     | -1/24 `ms_s2h_st2_rar_best` (best state) | 21200 | 2.26e-18 | 2.8e-18 (2.2e-18 - 6.0e-18) | 3.31e-11 | 1.04e-12 |

     Errors against `runs/ab_none_w2/specref_nonlinear_big_l20.npz` (-1/12) and
     `runs/ms_s2h_w2/specref_nonlinear_l14.npz` (-1/24), whose own losses on the stage's fresh
     samples are 3e-19 to 2e-18 and 1e-21.  Plots: `plots/second_stage_m12_best_guard.png`,
     `plots/second_stage_m24_best.png` (`scripts/plot_loss_compare.py`).
   - *A rerun does not retrace the paper run.*  Block 1 agrees (2.0035e-11 at -1/12), block 3
     differs in the third digit (1.968858e-11 against 1.967042e-11), and from there the paths
     separate: the loss against iteration stays within 20% of the paper run's until a run
     breaks.  The two -1/12 reruns, same commit on two nodes, agree in every printed digit up to
     block 220, where the guard first acts.  What changed the third digit between the paper
     run's commit and c1ed5dc was not looked for.
   - *Where a run breaks is chance, and the loss was still falling each time.*  The paper runs
     broke at block 211 (-1/12, block loss 3.0e-17) and 127 (-1/24, 1.8e-17); the reruns at
     block 221 (-1/12, 2.5e-17) and 173 (-1/24, 2.8e-18).  The -1/24 rerun passed the paper
     run's breaking point at the same loss (2.15e-17 at block 126), kept halving about every
     1000 iterations for 4600 more, and its best state is 5.7 times closer to the spectral
     reference in h and 26 times in lambda than the paper row.  So the 2e-17 to 3e-17 where
     three runs broke is not a floor of the second stage: it is where the first poisoned pair
     happened to fall.  Item 19's reading "if the guarded run stops there, the rounding is the
     floor" is withdrawn.
   - *Without the guard, -1/12*: `first 0` and median steps 1e-15 from block 221 to 230 (2350
     to 2600 evaluations per block), block 231 non-finite (`nonfinite_block0231.npz`), which
     resets H to the identity; the run then works again (first 14 to 73 of 100, steps 0.4 to 1)
     from 7.9e-17 down to 3.3e-17 in 2700 iterations and ends on the window rule without
     reaching its best again.
   - *The guard stops one break and misses the next.*  Block 221, the one that breaks the run
     without it: the search ends in rounding after 13 iterations (status 3, eps_g/|g| 1.4e-4,
     no pair kept out), the next block runs on a new sample with H kept, and blocks 222 to 230
     are healthy (first 41 to 54 of 100) down to 1.70e-17 at block 227, the lowest block loss
     of the three -1/12 runs.  Block 231: `upd 77 skip 0`, `noise 0`, smallest step 2.6e-16,
     search ended in rounding; from block 232 `first 0`, median steps 1e-15 to 4e-15, and the
     loss climbs from 1.9e-17 to 1.2e-16 over 38 blocks, 32 of them ending in rounding after 20
     to 98 iterations.  So a pair with a step of 2.6e-16 and sufficient decrease went into H
     because its |y| was above ten times the eps_g measured at the block's start (3.9e-4 |g|).
     One pair was kept out in the whole run (block 244).
   - *Why it missed: the measured eps_g is too small and too variable.*  Along the guarded run
     eps_g/|g| at the start of a block has median 4e-11 in blocks 1 to 20, 3e-8 in 61 to 100,
     1e-5 in 141 to 180, 1e-4 in 221 to 269: it grows as the gradient falls, as it must.  But
     within the last fifty blocks it ranges from 1.6e-6 to 5.3e-3, and the probe on the mini
     (item 19) gave 1.7e-3 to 2.2e-3 at the same place.  One perturbation of x, taken once per
     block, measures the rounding within three orders of magnitude only; with the factor 10 the
     test then passes pairs that are noise.
   - *The stall rule does not see this state*: a block that ends in rounding still gains 13 to
     80% on its own residual-selected sample, so it does not count as failed without gain; the
     guarded run ended on the window rule like the others.
   - *Next version of the guard, not written*: (a) measure eps_g from several perturbations and
     keep the largest, and measure it again at the point of any step below about 1e-8; (b) keep
     out of H every pair whose step is below the resolution of x (alpha |p| of the order of
     1e-12 |x| or less), whatever its |y|: such a step cannot carry a gradient difference
     above the rounding; (c) after two blocks in a row ending in rounding without a new best
     held loss, restore the best state and H = I instead of going on.
   - *For the paper*: both reruns with the recipe unchanged give rows better than the ones in
     the table (1.65e-10 / 5.8e-12 for 4.3e-10 / 4.3e-11 at -1/12, 3.3e-11 / 1.0e-12 for
     1.9e-10 / 2.7e-11 at -1/24).  The table and the sentences quoting it: item 21.

21. **The paper moved to the two reruns; the rounding of the gradient measured against the size of
    the step; second version of the guard (2027-01-01).**
   - *Paper* (author: "yes to both, update the paper and write the next guard").  The second
     stages at -1/24 and -1/12 are now `ms_s2h_st2_rar_best` and `ab_none_st2_rar_best` (item 20;
     32768 + 2048 + 2048 points per draw).  Changed in `paper.tex`: the two rows of the stage
     table (loss 2.8e-18 and 4.1e-17; lambda 1.0e-12 and 5.8e-12; h 3.3e-11 and 1.7e-10; h by
     region 6.8e-11, 7.6e-12, 1.1e-12, 1.1e-12 and 3.4e-10, 2.2e-11, 1.4e-11, 1.5e-11); second
     stage closer than the first 3100, 870 times in h and 2500, 990 times in lambda (were 550,
     330 and 100, 135); loss falling 6.1 and 5.5 orders; 1.5 to 1.7 hours; at -1/12 2.2e-10 from
     the l <= 14 reference and 1.7e-10 from l <= 20 (`grade_rotated_l14`, `_big_l20`; 1.7e-8 from
     l <= 10 as before); the reference's loss on the stage's fresh samples 55 times below the
     stage's at -1/12 and 3000 times at -1/24; one new sentence saying which state is the second
     stage (lowest loss on the fixed sample at -1/24 and -1/12, the last state at -1/6).
   - *Chart-free comparison and distance to vacuum redone for the two cases*
     (`compare_stage_invariants.py --update`, `plots/stage_invariants*`, copied to `Paper/figs`):
     first against second stage and first against the reference coincide to 2.0% (-1/24, K on a
     boundary sphere; 0.3% inside) and 0.6% (-1/12); the second stage is 330 to 5600 and 100 to
     13000 times closer to the reference than the first over all spheres and invariants (were
     32 to 600 and 78 to 810); its relative difference in |dlambda|^2 now falls 15 to 20 times
     from rho = 1.26 to 25 and rises 14 and 58 times from rho = 31.6 to 100 (were 8 and 6).
     Distance to vacuum, rms over the interior spheres of rho 1-3 and 30-100: 9.2e-10 and 1.5e-11
     (-1/24), 2.9e-9 and 3.1e-11 (-1/12), 510 to 1540 times below the first stage (were 155 to
     311); the spectral references are 210 to 390 and 43 to 86 times closer still (were 780 to
     1620 and 116 to 244).  On the inner sphere itself: 8.4e-8 at -1/24 (was 1.0e-7) and 5.4e-7
     at -1/12 (was 1.6e-7: worse than the paper run's last state there, 61 times below the first
     stage).
   - *Error law* (`plot_error_vs_sqrtloss.py`, its table now points at the two reruns; 42 runs):
     error of h / sqrt(loss) geometric mean 0.0523, scatter 0.29 decades (were 0.0534, 0.28); of
     lambda 0.0028, scatter 0.51; the two reruns sit at 0.020 and 0.026, the -1/4 second stage by
     the law 3.4e-8.
   - *Not redone*: the -1/6 second stage (`ms_s2d_st2_rar`, last state, 1.6 times its best held
     loss) and the second stages on the exact solutions, which also hold their last state (item
     18).
   - *The rounding of the gradient depends on the size of the step*
     (`scripts/gradient_noise.py`, new; on the mini, state of `ab_none_st2_rar_guard`, two fresh
     samples; `plots/gradient_noise_ab_none_st2_rar_guard.txt`).  g at x + d and x - d, split into
     the odd part (the response, H d) and the even part (what is left: rounding), over |g|:

     | step, relative to the norm of x | even part, every parameter by the relative amount | even part, random direction | even part, steepest descent | odd part, random direction |
     |---|---|---|---|---|
     | 1e-16 | 2.4e-5, 2.8e-5 | 6.6e-6, 7.6e-6 | 4.8e-3, 2.9e-3 | 1.4e-5 |
     | 1e-15 | 4.3e-6, 5.0e-6 | 3.9e-4, 4.5e-4 | 6.5e-3, 2.6e-4 | 6.9e-4 |
     | 1e-14 | 1.1e-3, 1.2e-3 | 1.0e-2, 1.2e-2 | 7.9e-4, 1.7e-3 | 5.4e-3 |
     | 1e-13 | 1.8e-3, 2.1e-3 | 9.5e-4, 1.1e-3 | 2.4e-3, 2.8e-3 | 8.1e-2 |
     | 1e-12 | 4.8e-3, 5.5e-3 | 1.0e-3, 1.2e-3 | 1.9e-4, 3.4e-3 | 0.80 |
     | 1e-11 | 2.1e-3, 2.4e-3 | 5.9e-3, 6.8e-3 | 3.5e-3, 5.5e-3 | 8.0 |

     (two samples each).  The rounding of the gradient is 1e-3 to 1e-2 of its norm for any step
     of 1e-14 |x| or more; a change of every parameter by a few units of rounding re-rounds only
     part of the computation and shows 4e-6 to 4e-4.  The first guard measured with 4 ulp: ten to
     a hundred times too little, which is how a rounding pair passed |y| >= 10 eps_g (item 20)
     and why its eps_g varied over three orders between blocks.  The d.H'.d part of the even
     term appears at 1e-8 for a random direction and at 1e-10 along the gradient.  The Hessian is
     stiff: along the gradient a step of 1e-16 |x| already changes g by 5% (curvature 2e3), along
     a random direction a step of 1e-12 |x| by 80% (curvature 4); the inverse Hessian the stage
     starts with is 4.6e4.  The loss itself is good to 2e-7 (its even part at 1e-14).
   - *Second version of the guard* (same option, `--qn-noise-guard`; Crunch options
     `noise_delta` 1e-12, `noise_probes` 2, both copies): eps_g is the largest of the 4-ulp
     measure and of |(g(x+d) + g(x-d))/2 - g(x)| over two fixed random directions with
     |d| = 1e-12 |x|: the even part, free of H d.  Five loss+gradients per block instead of one
     (2% of a block).  The rule on the pairs is unchanged (|y| < 10 eps_g: no update; no
     sufficient decrease, or a decrease within 2 eps_f with such a pair: the search failed).  The
     block line prints both measures, `eps_g/|g| <full> (4 ulp <first version's>)`.  New test
     `test_the_noise_guard_measures_the_rounding_that_four_ulp_do_not_show` (noise on a lattice
     of 1e-12: 4 ulp see nothing, the new measure gives the full noise; 50 quasi-Newton tests
     pass).  Not in this version: restoring the best state with H = I after blocks that end in
     rounding (the unguarded rerun shows what a reset costs: 2700 iterations without reaching
     its best again).
   - *On the -1/12 second stage, first 300 iterations* (job 1203797, short partition; 32768 +
     2048 + 2048 points per draw): loss 2.003472e-11, 1.984543e-11, 1.968858e-11 after blocks 1,
     2, 3, the same digits as the first guard's probe and as the reruns of item 20; no pair kept
     out; eps_g/|g| 4.9e-11, 3.7e-8, 2.6e-7 where 4 ulp give 3.3e-15, 4.7e-13, 4.5e-13; 307, 275,
     274 evaluations per block (were 303, 271, 270); 126 s.
   - *Full run queued*: job 1203798, `ab_none_st2_rar_guard2`, the paper run's command plus the
     option.  To read in it: the count of pairs kept out per block towards the end (with the
     full rounding at 1e-3 to 1e-2 |g| the rule keeps out every pair with |y| below 1e-2 to
     1e-1 of the gradient at the block's start), whether a block still breaks (`first 0`, steps
     of 1e-15), and the best held loss against 2.17e-17 (no guard) and 1.54e-17 (first guard).

## Harmonic vector fields and their symmetrized derivative (2026-12-29, author's question; `scripts/check_vector_harmonics.py`)

Flat background, Cartesian components.  Each component is a scalar harmonic function, so
V_i = S_{iL} x^L or S_{iL} x^L / r^(2l+1) with S symmetric trace-free in L = j_1..j_l only:
3(2l+1) solutions per l.  S = A_{iL} + eps_{im(j_1} B_{j_2..j_l)m} + [delta_{i(j_1} C_{j_2..j_l)} -
traces], with A, B, C STF of ranks l+1, l, l-1.  With psi_n the solid harmonic of an STF tensor of
rank n, chi_n = psi_n / r^(2n+1), and d_(i V_j) = (d_i V_j + d_j V_i)/2:

| family | V | d_(i V_j) | trace | goes like |
|---|---|---|---|---|
| growing A | grad psi_{l+1} | d_i d_j psi_{l+1} | 0 | r^(l-1) |
| growing B | x × grad psi_l | x_a eps_{ab(i} d_{j)} d_b psi_l | 0 | r^(l-1) |
| growing C | x psi_{l-1} - r^2 grad psi_{l-1}/(2l-1) | delta_ij psi + (2l-3)/(2l-1) x_(i d_j) psi - r^2 d_i d_j psi/(2l-1) | l(2l+1)/(2l-1) psi_{l-1} | r^(l-1) |
| decaying C (l >= 1) | grad chi_{l-1} | d_i d_j chi_{l-1} | 0 | r^-(l+2) |
| decaying B (l >= 1) | x × grad chi_l | x_a eps_{ab(i} d_{j)} d_b chi_l | 0 | r^-(l+2) |
| decaying A | A_{iL} x^L / r^(2l+1) = (2l+3)/(l+1) [x chi_{l+1} + r^2 grad chi_{l+1}/(2l+3)] | l A_{ijL-1} x^{L-1}/r^(2l+1) - (2l+1) x_(i A_{j)L} x^L / r^(2l+3) | -(2l+1) A_{iL} x^i x^L / r^(2l+3) | r^-(l+2) |

1. Zero (Killing): the constants (l = 0, three translations) and growing B at l = 1 (three
   rotations).
2. The identity: growing C at l = 1, V = C x, d_(i V_j) = C delta_ij exactly (the dilation).
3. A constant that is not the identity: growing A at l = 1, V_i = 2 A_ij x^j, d_(i V_j) = 2 A_ij
   (a constant shear, five parameters).  Items 1 - 3 at l = 1 are the nine V_i = M_ij x^j.
4. Growing: every growing family with l >= 2, like r^(l-1).
5. Decaying: every decaying family, like r^-(l+2); the slowest is V = A / r (l = 0),
   d_(i V_j) = -x_(i A_j) / r^3.
6. Vanishing on the inner sphere: V_i = S_{iL} x^L (1 - (rho_in / r)^(2l+1)) for any S, since the
   growing and the decaying solution of the same S have the same Cartesian tensor.  Their
   asymptotic behaviour is that of the growing member: translations (l = 0; d_(i V_j) =
   rho_in x_(i A_j)/r^3), and at l = 1 rotations (d_(i V_j) = O(r^-3), no longer zero), the
   dilation (-> C delta_ij) and the shears (-> a constant).
Checked for l = 1..4 with random tensors by automatic differentiation (fields of size up to
4e2): Laplacian 2e-13 or below, closed forms to 6e-14, traces and powers of r as in the table.

Written up as a separate note, `Paper/notes/vector_harmonics.tex` and `.pdf` (2027-01-01, author's
request): this section with the derivations, the decomposition of S and the two tables.

**The tangential part of the radial derivative on a sphere** (2026-12-29, author's question).
Q_jl = P [x^i d_i d_(j V_l)] P on r = a, P the projector tangent to the sphere.  P is constant
along a ray and each family is homogeneous, so Q = (l - 1) P dV P for a growing family and
-(l + 2) P dV P for a decaying one.  With Y the harmonic of order j, Z_ab = D_<a D_b> Y and
X_ab = eps_{c(a} D_b) D^c Y on the unit sphere (eps_ab = n^c eps_cab; the sign of X fixed and
the whole table checked to 7e-16 by the third part of the script, 2027-01-01), P d_(i V_j) P is

| family (harmonic order j) | P d_(i V_j) P |
|---|---|
| growing A, grad psi_j | r^(j-2) [Z - j(j-1)/2 Y gamma] |
| decaying A, grad psi_j / (j r^(2j-1)) | r^-(j+1) [Z - j(j-1)/2 Y gamma] / j |
| growing C, x psi_j - r^2 grad psi_j/(2j+1) | -r^j [Z - (j+1)(j+2)/2 Y gamma] / (2j+1) |
| decaying C, grad chi_j | r^-(j+3) [Z - (j+1)(j+2)/2 Y gamma] |
| growing B, x × grad psi_j | r^(j-1) X |
| decaying B, x × grad chi_j | r^-(j+2) X |

1. Single families with Q = 0: the constants, every linear field M x (d V is constant), b / r and
   (x × b) / r^3 (their d_(i V_j) has a factor x in every term).
2. Fields that vanish on the sphere, S_{iL} x^L (1 - (a/r)^(2l+1)): P dV P = 0 there for all of
   them, and Q = (2l + 1) P dV_growing P.  Q = 0 only for b (1 - a/r) and (x × b)(1 - a^3/r^3):
   the three translations and three rotations.  The dilation gives Q = 3 C gamma, the shears and
   every l >= 2 a non-zero Q (the two tensor structures of the table are independent for j >= 2,
   and parts of different l with the same j cannot cancel).
3. All harmonic vectors outside the sphere with Q = 0: for each harmonic of order j >= 2 three
   combinations, grad psi_j [1 + (j-2)/(j+1) (a/r)^(2j-1)],
   x psi_j - r^2 grad psi_j/(2j+1) - j a^(2j+3)/((2j+1)(j+3)) grad chi_j and
   (x × grad psi_j)[1 + (j-1)/(j+2) (a/r)^(2j+1)]; for j = 1 five (b, b/r, x × b, (x × b)/r^3 and
   the second combination); for j = 0 the dilation.
Checked on six points of the sphere r = 1.7 for j = 1..4 (second part of the script): the listed
ones vanish to 1e-13, the others are of order one.

**The six fields that vanish on a sphere: induced metric and its normal derivatives (2027-01-01,
author's question; fourth part of the script; Sec. 5 of `Paper/notes/vector_harmonics`).**
1. Flat background.  V = b (1 - a/r) has d_(i V_j) = a x_(i b_j)/r^3 and V = (x × b)(1 - a^3/r^3)
   has d_(i V_j) = 3 a^3 x_(i (x × b)_j)/r^5: every term has a factor x, so P dV P = 0 on every
   sphere r = const, not only on r = a.  The induced metric of the sphere and all its normal
   derivatives are unchanged to first order.  What changes: the n n part, a (b.n)/r^2 (translations
   only), and the mixed part, a (P b)/(2 r^2) and 3 a^3 (n × b)/(2 r^3).
2. Numbers (six points of r = 1.7, and r = 1.3 a, 2 a, 5 a): |V| on the sphere <= 4e-16;
   |P dV P| <= 4e-16 on all four spheres; (r d_r)^k of it on r = a <= 2e-15, 1e-14, 6e-14 for
   k = 1, 2, 3; |dV| not projected 0.5 to 2.  Contrast: the dilation and a shear that vanish on the
   sphere give r d_r of 4 and 15.
3. Why these six: a field zero on the sphere is (r - a) W + ..., so the induced metric is unchanged
   for all of them and its first normal derivative when the tangential part of d_(i W_j) vanishes,
   W = d_r V on the sphere; W = b/a and 3 (x × b)/a are Killing fields.
4. Finite map x -> x + V: the translations move each sphere rigidly, exact at every r (5e-16); for
   the rotations P (J^T J - 1) P = (1 - a^3/r^3)^2 P (b^2 delta - b b) P, zero on r = a with its
   first normal derivative (3e-15), not the second (12 at |b| about 0.3).
5. The second fundamental form of r = a is unchanged by any map that leaves the sphere pointwise
   in place (2e-15 for translation, rotation, dilation and a shear): the radial derivative of the
   induced metric of the coordinate spheres is the stronger statement, and it fails for the
   dilation and the shears.  (A first contrast case with the shear at amplitude 0.1 gave
   |K - P/a| = 1.7 = |2P/a|: that map folds at the sphere, det J < 0; amplitude 0.02 is used.)
6. Schwarzschild in harmonic coordinates, h = n n + (1 - M^2/rho^2) P.  The fields that keep the
   chart harmonic and vanish on rho = a: b f(rho), f = 1 - ln[(rho-M)/(rho+M)]/ln[(a-M)/(a+M)], and
   (x × b) F(rho)/rho, F = rho - a Q_1(rho/M)/Q_1(a/M).  Rotations: tangential part of the Lie
   derivative of h zero at every rho (3e-15).  Translations: P Lie P = 2 f (b.n) M^2/rho^3 P
   (closed form holds to 3e-16): zero on the sphere, normal derivative 2 f'(a) (b.n) M^2/a^3 P,
   1.3 for M = 1, a = 1.7.  So on the curved background the induced metric of the inner sphere is
   unchanged by all six (the paper's statement), its coordinate normal derivative by the rotations
   only.  Linear statement about the Schwarzschild background; not looked at on a computed solution.
7. Paper, Sec. "Rotations": the change of h under the rotation field lacked the factor
   rho_in^3 (equal to 1 in the quadrupole runs); added.

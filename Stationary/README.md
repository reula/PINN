# Stationary Einstein system on a spherical shell — JAX PINN

Solve, in the region between two concentric spheres, the stationary system

    Ricci(h)_ab = (1/(2 lambda^2)) grad_a lambda grad_b lambda            (R)
    h^{ab} grad_a grad_b lambda = (1/lambda) h^{ab} grad_a lambda grad_b lambda   (L)

together with the harmonic (de Donder) gauge condition

    Gamma^a_{bc} h^{bc} = 0                                              (G)

as a first-order system in the variables `(h, Gamma, lambda)`.

## 1. Structure of the system (what to keep in mind)

* With `phi = log lambda`, (L) is exactly `Delta_h phi = 0` and (R) becomes
  `R_ab = (1/2) phi_a phi_b`.  The divergence of (R) reproduces (L) — the second
  equation *is* the Bianchi identity of the first, so the pair is consistent
  rather than overdetermined.
* 4D reading: static Einstein + massless scalar field,
  `g = -dt^2 + h`, `phi = log lambda` (normalisation `8 pi G = 1/2`).
* First-order counting: metric compatibility (18) + Ricci (6) = 24 equations for
  the 24 unknowns `(h, Gamma)`, which carry **exactly a 3-parameter gauge
  degeneracy**; the gauge condition (G) removes it.
* (G) is *chart dependent*: it says the coordinates you use are harmonic.  For any
  metric that is spherically symmetric **in polar coordinates** one has
  `Gamma^theta = -cos(theta)/(h_theta_theta sin(theta)) != 0`, so the polar chart
  can never satisfy (G) (flat space is harmonic in Cartesian, not in polar,
  coordinates).  All computation is therefore done in the harmonic
  "Cartesian-like" chart `x^i = rho n^i`, and (G) is imposed there
  (equivalently `Delta_h x^i = 0`, see `geometry.laplacian`).

## 2. Exact solution (validation asset)

In the harmonic chart the general spherically symmetric solution is the
two-parameter family

    h_ij   = (1 - R0^2/rho^2) delta_ij + (R0^2/rho^2) n_i n_j
    lambda = k (rho - R0)/(rho + R0)                      (R0 >= 0, k != 0)

i.e. `h = d rho^2 + (rho^2 - R0^2) dOmega^2`.  `R0 = 0` is flat space with
constant `lambda`; `lambda -> 1/lambda` is another symmetry.  The **areal**
(geometric) radius of a coordinate sphere is `sqrt(rho^2 - R0^2)`, so the sphere
carrying the round metric of radius 2 sits at `rho_in = sqrt(4 + R0^2)`, and
`lambda = lambda_0` there requires `k = lambda_0 (rho_in + R0)/(rho_in - R0)`.

**Which areal radius that is depends on the 4-d reading, and the difference matters** (§11).
`sqrt(rho^2 - R0^2)` is the areal radius of the *spatial* metric `h`, i.e. in the scalar
reading `g = -dt^2 + h`. In the vacuum reading `g = -lambda dt^2 + lambda^-1 h` — the one in
which this family is a black hole — the areal radius is `rho + R0` and the mass is `M = R0`,
so `lambda = 1 - 2M/r_a` exactly. The spherical asset is therefore *Schwarzschild in
harmonic (de Donder) coordinates*, and every closed form in §11 is textbook.

The harmonic gauge leaves the residual freedom of harmonic diffeomorphisms; for
symmetric data the harmonic radial coordinate is any
`F(rho) = c1 rho + c2 [2 R0 + rho log((rho-R0)/(rho+R0))]`
(both members solve `(f^2 F')' = 2F`, `f^2 = rho^2 - R0^2`).  This is why the
geometric sphere of areal radius 2 may be placed at *any* chosen coordinate
radius while keeping the gauge harmonic — see `exact.exact_fields_in_harmonic_chart`
and `tests/test_pipeline.py::test_harmonic_chart_freedom`.

## 3. Layout

    stationary/geometry.py     Christoffel, Ricci and the four residual groups
    stationary/exact.py        exact solution family, chart freedom, boundary data
    stationary/model.py        MLP: (x,y,z) -> h_ij(6), Gamma^i_jk(18), lambda(1)
    stationary/problem.py      Config, domain sampling
    stationary/losses.py       PDE residuals + inner/outer boundary conditions
    stationary/train.py        Adam -> SSBroyden driver (never L-BFGS: no fallback), checkpoints, reports
    stationary/evaluate.py     diagnostics and figures for a checkpoint
    stationary/profile.py      lambda (and other fields) as a function of rho
    stationary/report.py       one-screen text report of a run (paste-able)
    stationary/compare.py      side-by-side table of several runs (the analysis step)
    stationary/invariants.py   chart-independent content (r_a, lambda, Ricci scalar)
    stationary/geometry_invariants.py  curvature, Petrov type, tidal field, Hawking mass (§11)
    stationary/geometry_figures.py  the (rho, z) geometry slice and the Hawking profile (§11.5)
    stationary/multipoles.py   spherical-harmonic decomposition and figures
    stationary/diagnostics.py  residual/error/boundary-geometry reports
    postprocess.sh             figures + lambda_vs_rho.png + report.txt of a run
    run_hub.sh                 detached run on a JupyterHub (see HUB.md)
    run_ladder.sh              the control ladder: order 1/2/4, x64, capacity, dipole
    tests/test_pipeline.py     end-to-end tests (see below)
    tests/test_geometry_invariants.py  the geometry layer, against closed forms (§11)
    verify_exact_solution.py   standalone regression test of the exact solution

## 4. Index conventions (regression tested — do not change casually)

`jax.jacfwd` puts the **input axis LAST**:

    J  = jacfwd(h)(x)          J[i,j,a]    = d_a h_ij
    JG = jacfwd(G)(x)          JG[i,j,k,a] = d_a G[i,j,k]
    G[i,j,k] = Gamma^i_{jk}    symmetric in (j,k)

Residual groups (all residual machinery is shared by the network and by the
tests through a single `fields(x) -> (h, Gamma, lambda)` callable):

    compat[a,b,c] = d_a h_bc - G^d_{ab} h_dc - G^d_{ac} h_bd          (18)
    ricci[i,j]    = R_ij(G) - (1/(2 lam^2)) d_i lam d_j lam           (6)
    gauge[i]      = G^i_{jk} h^{jk}                                   (3)
    lam_eq        = h^{ij}(d_i d_j lam - G^k_{ij} d_k lam)
                    - (1/lam) h^{ij} d_i lam d_j lam                  (1)

Each group is multiplied by `rho^p` with `p = 1, 2, 1, 2`: `compat` and `gauge` carry one
derivative and have dimension 1/length, `ricci` and `lam_eq` carry two and have 1/length^2.
With `scale_ref = None` -- the default, and what every run under `runs/` uses -- the length is
the LOCAL `rho`, so each group is measured relative to the size of its own terms; a fixed
`--scale-ref` measures them all in units of that one length instead.

**The metric-only ("hybrid") architectures carry three of these four, not four.**  There
`Gamma` is the Christoffel symbol of `h`, computed from the same `h` that enters the residual,
so `compat` holds identically and is a constraint on nothing -- it sits at the round-off floor
(3.5e-36 in the production runs).  `losses.equation_keys(model)` is the single place that
decides, keyed off the model's `derives_gamma`, and the loss, the reweighting and the per-step
log all read it from there.  The *first-order* architectures (`sym`, `mlp`) output `Gamma`
independently and keep compatibility as their strongest equation -- §8.6 is the measurement of
what it costs them.  `pde_compat` is still computed and still reported for every model, in
`report.json` and in `history.json`: for a hybrid run it is the structural check that `Gamma`
really is `h`'s Christoffel symbol, and it is the first number that would move if that
derivation broke.

That is not the same as the decay of the *unscaled* residuals, which for the exact solution
goes as `compat, gauge, lam_eq ~ rho^-3` and `ricci ~ rho^-4`.  An exponent set of `3, 4, 3, 3`
would make the far field O(1) rather than dimensionless, and nothing here does that (only an
explicit `--scale-exps 3,4,3,3` would); this paragraph claimed `p = 3, 4, 3, 3` until now,
which contradicted §8.9 and the code.

## 5. Boundary conditions

Inner sphere (`rho = rho_in`), as specified by the user:

* `lambda = lambda_0` (plus the optional `S1`, `S2` angular terms).  **`lambda_0` is
  derived so that the solution is the one with `lambda -> 1` at infinity**:
  `lambda_0 = k (rho_g - R0)/(rho_g + R0)` with `rho_g = sqrt(inner_radius^2 + R0^2)` and
  `k = 1`, i.e. `1/phi^2 = 0.381966` for `R0 = 1` with the areal-radius-2 sphere and `1/3`
  for the M2 control geometry (`R0 = 1/sqrt3`, areal radius 1).  `lambda -> c lambda` is an
  exact symmetry of the system (`Ricci` is unchanged and so is `(1/2lambda^2) dlambda
  dlambda`), so `k` is a free normalisation; **every run uses `k = 1`**.  An explicit
  `--lam0` still selects another branch, and the run then prints the `k` it implies.
* the induced metric is the round metric of **areal radius `inner_radius`** (default 2, the
  radius in the problem statement), implemented as `P h P = (inner_radius^2/rho^2) P` with
  `P = I - n n` -- the tangential block, **and nothing else**.  Neither `h_rr` nor the mixed
  components `h_rA` are boundary data.  Until 2026-10-15 the condition read
  `h - h_rr n n - (inner_radius^2/rho^2)(I - n n) = 0`, whose mixed part also forced `h_rA = 0`:
  harmless for the spherical solution (`h_rA` vanishes by symmetry) but one condition too many
  for every `l >= 1` mode (by counting the decaying constants of the l = 2 sector in harmonic
  gauge), so a quadrupole datum had no decaying solution -- under that condition the spectral
  reference (`stationary/specref.py`) stalled at a residual floor and kept a non-decaying `l = 2`
  metric part, the "forbidden mode" of PERTURBATION.md.  The hard version (`--hard-inner-bc`) blended
  the whole tensor and imposed `h_rr = 1` too; it now projects the same way.

No condition is imposed on `h_rr`: that round-metric condition already fixes the scaling
freedom `h -> s^2 h`, and pinning `h_rr` as well over-determines the radial gauge — the
exact solution does not satisfy it once the inner sphere is placed anywhere other than the
canonical chart.  (`Config.inner_h_rr` exists for special cases; no documented command uses
it.)

`--inner-tangential` (2026-10-28) imposes the inner condition in H^1 instead of L^2: it adds
`rho (I - n n) grad` of the lambda residual and of the induced-metric residual
`P h P - c P` at the inner points (`losses._tangential_gradient`; loss keys `inner_lam_dtan`,
`inner_h_tan_dtan`), with the inner group's weight (override per term with `--eq-weights
inner_lam_dtan=..,inner_h_tan_dtan=..`).  Restricted to the sphere `P h P` is the field `h_AB`
alone, so the derivative term sees only lambda and `h_AB`: `h_rr` and `h_rA` stay free
(`tests/test_inner_tangential.py` adds an arbitrary `a n n + n w + w n` to `h` and checks that
nothing changes).  The exact solutions still have zero loss with it.  First runs:
`Paper/hub_qp5.sh` (`fn_tan_*` axisymmetric, `rot_tan_*` off-axis width 40), against
`ab_none_w2` and `qp_rot4_n32768_w4`.

**Second stage for the axisymmetric network (2026-12-09).**  With `--arch axisym_hybrid` (static or
stationary) `--stage-base` builds `model.StagedCorrection`: `h = h_0 + eps (h_c - delta)`,
`lambda = lambda_0 exp(eps u_c)`, `psi = psi_0 + eps psi_c`, the correction being a second
AxisymHybridNet (this run's `--width/--depth`) with its last layer at zero, so the stage starts exactly
at the first stage; `--stage-first-scale 3` multiplies its first-layer weights.  A staged run finds its
base under `runs/_remote/` too.  `tests/test_staged_axisym.py`; first runs: `Paper/hub_recipe.sh`
phases U and V, on `kerr_a06_r100_one` (Paper/NOTES.md, "A second stage on kerr_a06_r100_one").
`--config-from <run>` (2026-12-09) starts from that run's `config.json` and applies the flags given,
so a second stage solves its first stage's problem without retyping it (`init_from`, `resume` and
the stage fields are not inherited; needs `--outdir`).  Recipe phase h runs the second stage of
every axisymmetric paper run that way (`ST2_BASE=<first stage>`; Paper/NOTES.md, "A second stage on
every paper run").
The **3-D stationary network** (`--arch hybrid --kerr`, the tilted Manko-Novikov runs) has the same
second stage since 2026-12-09: the correction is a second `HybridNet` (`first_scale`, `raw_lam`), so
`h_c - delta` is a full symmetric matrix; `tests/test_staged_3d.py`; recipe phases f and g
(`PROBE=<n>` runs the first n iterations into `<tag>_w<width>_probe`).  The static 3-D network still
gets the older `StagedNet` below.

`--rar-frac f` (2026-12-09) is **residual-weighted resampling**: at every redraw after the first a
fraction `f` of the collocation points is selected from a pool of `--rar-pool` (4) times as many
base-distributed points, without replacement, with probability proportional to `d/<d> + 1`, `d` being
the point's contribution to the interior loss (`losses.pde_point_density`) and `<d>` its mean over the
pool; no importance weights.  Off by default; the plateau rule's fixed sample and the fresh-sample
check stay on the base distribution.  The quasi-Newton phase draws once per block, so a resampling
interval shorter than `--qn-block` needs the block lowered too.  `tests/test_rar.py`; first runs in
`Paper/hub_recipe.sh` phase S (Paper/NOTES.md, "Residual-weighted resampling").

**The rule between quasi-Newton blocks** (2026-12-09).  The inverse Hessian is carried from block to
block, and the next block restarts from the identity only when the block lowered its loss -- from its
own start to its own end, on its own sample -- by less than the fraction `--qn-stuck-tol` (default
1e-3: the **restart rule**; 0 never restarts).  Three such blocks in a row end the phase.  Each
block's log line ends with `[gain ..., restart]`.  Every run made up to 2026-12-09 used the rule this
replaces, now `--qn-old-block-rule`: the block's final loss against the PREVIOUS block's, which after
a redraw is a loss on other points, so sampling noise discarded H in 7-28% of the blocks
(`scripts/count_h_resets.py <logs>`) -- which ended the descent of a second stage (18x in error)
and, by accident, released first stages that were stuck (never restarting ended 40x higher in
loss).  The report: `Paper/notes/block_rule_report.md` / `.pdf`; record: Paper/NOTES.md, "The inverse
Hessian was dropped at the redraws".  `Paper/hub_recipe.sh` writes the rule out in every call
(`BLOCK_RULE=restart|restart_plain|keep|old`; since 2026-12-11 `restart` includes `--qn-identity-scale loss`, below).  A block that comes back non-finite is rejected, retried
on another sample, and its starting point and sample are written to `<run>/nonfinite_block<N>.npz`.
Since 2026-12-10 a block that ends ABOVE its own starting loss on its own sample (a failed line
search can hand back a worse point: a few blocks in most long runs, and the start of second stages)
is rejected the same way; `--no-qn-reject-increase` keeps it.
`--qn-identity-scale loss` (2026-12-11; default `one`) hands a block that starts from the identity
H0 = (f/|g|^2) I instead of I, f and g being the loss and its gradient at the block's start: the
first trial step is then of the size that would bring a linear model of the loss to zero.  Needed at
the start of a second stage, where |g|^2 ~ 1e-30 is below the rounding of the loss and a step -g
is invisible to the line search.  Since 2026-12-11 the recipe uses it in every run, first
trainings and stages alike, with the same restart rule (Paper/NOTES.md, second-stage section,
item 12).
`--qn-first-alpha` (2026-12-25; default off) gives the first SSBroyden update after the identity
(or a carried H) is rescaled the step length in units of the rescaled matrix; without it the
self-scaling multiplies H once more by the rescaling factor c (4.6e4 at the start of the -1/12
second stage).  Found in SBH's second stage, where it cost half the iterations.  Here the first
300 iterations of the -1/12 second stage are the same with and without it, so it is off and no
run changes (second-stage section, item 17).  The `[qn] block` line now ends with
`[step <median accepted step> min <smallest> ev <evaluations> scale <c>]`: steps far below 1 in
every block mean an over-scaled H.  The optimiser exists twice, `<repo>/Jax/Crunch` (imported by a
checkout) and `Stationary/Jax/Crunch` (the hub): change both.
Over the whole -1/12 second stage (job 1202387, `plots/first_alpha_full_run.png`, made by
`scripts/plot_loss_compare.py runs/<a>="legend" runs/<b>="legend" --out <png>`: loss against
iteration of several runs, their ratio, fresh-sample medians) the option changes nothing: the same
curve within 20% and the same solution within 10%.  It stays off.

**A plateau stop returns the best state on the held sample** (repaired 2026-12-29).  From
2026-10-02 the phase printed "restored the best field seen" and returned its LAST state (the
assignment was lost in be0a904).  The second stages at S2 = -1/24 and -1/12 ran 39 and 35 blocks
past their best with an inverse Hessian about 1e15 too large (no first trial accepted, steps of
1e-15), and their end states are 1.6 to 2.5 times farther from the spectral reference in h and 6
to 7 times in lambda than the states saved before the break.  Runs made before the repair that
stopped on a plateau hold their last state; a log line "restored ... the last block's was" with a
last block several times the best held loss marks the ones that matter (Paper/NOTES.md,
second-stage section, item 18).  In a `[qn] block` line, `first 0` with `step` near 1e-15 is the
mark of the break.

`--qn-noise-guard` (2026-12-30; default off) is the guard against that break.  Its cause: at the
end of a second stage the gradient has three good digits, a line search backs off to a step of
1e-15 that passes both Wolfe tests by rounding, and its pair (y = rounding of the gradient)
multiplies the inverse Hessian by 1e12 to 1e15.  With the option each block measures the rounding
of the loss and of the gradient once; a pair whose gradient difference is within 10 times that
rounding does not update H, and a search with nothing left to resolve ends the block (next block:
new sample, same H; three such blocks without gain stop the phase, which returns its best state).
The block line then ends with `[noise <pairs kept out> eps_g/|g| <rounding of the gradient over
its norm>]`.  Reproduced and tested on a noisy quadratic (`tests/test_qn_merged.py`); on the real
stage the first 300 iterations are unchanged (Paper/NOTES.md, second-stage section, item 19).
The Crunch option is `noise_guard`; `trace` (a list) collects one record per iteration.

The full runs (2026-12-31; Paper/NOTES.md, second-stage section, item 20; 32768 + 2048 + 2048
points per draw).  With the stop returning the best state and nothing else changed, the -1/12
second stage (`ab_none_st2_rar_best`) is 1.65e-10 in h and 5.8e-12 in lambda from the spectral
reference (the paper run, which returned its last state: 4.3e-10 and 4.3e-11), and the -1/24 one
(`ms_s2h_st2_rar_best`) 3.3e-11 and 1.0e-12 (1.9e-10 and 2.7e-11).  A rerun does not retrace the
paper run (third digit of the loss at block 3), and where a run breaks is chance: the -1/24 rerun
broke 4600 iterations later than the paper run, at a loss 6.5 times lower.  With the guard
(`ab_none_st2_rar_guard`) the -1/12 stage passes the break of the unguarded rerun at block 221 and
reaches 1.46e-10 and 4.6e-12, then breaks at block 231 on a pair with a step of 2.6e-16 that the
guard let through: the rounding of the gradient, measured once per block from one perturbation,
ranges over three orders of magnitude between blocks.  The guard as it is postpones the break and
does not prevent it; it stays off.  Plots: `plots/second_stage_m12_best_guard.png`,
`plots/second_stage_m24_best.png`.

The paper's second stages at -1/24 and -1/12 are these two reruns since 2027-01-01 (table, text,
`Paper/figs/stage_invariants.png`, `stage_vacuum.png`, `error_vs_sqrtloss.png`; Paper/NOTES.md,
second-stage section, item 21).

`scripts/gradient_noise.py <run> [--params ...] [--seed ...]` measures the rounding of the gradient
against the size of the step: g at x + d and x - d, the odd part being the response and the even
part the rounding.  At the end of the -1/12 second stage the rounding is 1e-3 to 1e-2 of the
gradient for any step of 1e-14 |x| or more, while a change of 4 ulp shows only 4e-6 to 4e-4 of it:
the first guard measured with 4 ulp and let rounding pairs through.  Since 2027-01-01
`--qn-noise-guard` takes for eps_g the even part over two random steps of 1e-12 |x| (Crunch options
`noise_delta`, `noise_probes`; five loss+gradients per block instead of one) and prints
`eps_g/|g| <that> (4 ulp <the first measure>)`.

`--axis-floor s` (2026-12-11; default 0) moves every collocation point whose angle from the
symmetry axis has sin < s onto that cone (the axis follows `--weyl-rotate-deg`).  For runs with the
cylindrical gauge source, whose residual grows like 1/rho_cyl next to the axis for any network that
is not exact there: `scripts/axis_residuals.py <run>` prints the residuals on the way to the axis,
`scripts/residual_where.py <run> [--exact]` where the interior loss of a run sits (how concentrated,
by radius and angle, the largest points; `--exact`: the rounding floor of the exact solution).
Paper/NOTES.md, second-stage section, item 13.

`scripts/compare_mn_gauges.py --pair <run in gauge 1> <run in gauge 2> ...` (2026-12-11) compares
Manko-Novikov runs made in two gauges radius by radius, on chart-independent quantities taken at the
exact solution's point with the network's Ernst potential (the four invariant errors of
`grade_exact.py`, the 4-D curvature, the surface mass): `plots/mn_gauges_profiles.png`.

`scripts/plot_stages_vs_specref.py --pair <first stage> <second stage> <label> ...` (2026-12-11)
puts the first and second stage of each amplitude on one plot, their error against the spectral
reference radius by radius (from the profiles `stationary.specref` saves; `--reuse` makes them for a
stage): `plots/stages_vs_specref.png`.

`scripts/plot_error_vs_sqrtloss.py` (2026-12-13) plots the L2 error of every first and second
stage that has a yardstick (exact solution, or a spectral reference that resolves it) against the
square root of its loss on fresh samples (`plots/error_vs_sqrtloss.png`, table in the `.json`):
rms dh = 0.053 sqrt(loss) within a factor 2 over 12 decades of loss, 42 runs (Paper/NOTES.md,
second-stage section, items 15 and 14e.25; 0.056 before the -1/6 and -1/4 references were redone).  It reads `report.json`, `config.json`, `fresh_samples.json` of the runs under
`--roots` (default `runs/_cluster runs/_remote runs`).

`scripts/compare_specrefs.py runs/<run> A.npz B.npz ...` (2026-12-14) gives the distance between
spectral references of the same problem, pair by pair, over the shell and by radial region (no
network is evaluated; `<run>` only gives the problem).  Two references that differ in their sample
of collocation points (`stationary.specref --seed N`, new the same day; default unchanged) measure
the spread of the reference itself: at S2 = -1/4 the 4000-point and 8000-point l <= 20 references
are 3.4e-7 apart in h beyond rho = 3 (Paper/NOTES.md, second-stage section, item 14e.16).

`scripts/specref_difference_modes.py` (2026-12-14) prints what the S2 = -1/4 spectral references
and the two stages disagree on: the l = 0 and l = 2 parts of h_rr, of the tangential half trace and
of lambda, sphere by sphere, each minus the `big_l20` reference (`plots/specref_difference_modes.json`).
They differ by a constant shift of h_zz beyond rho = 5 (item 14e.16).  `stationary.specref --init
<npz>` (same day) starts Gauss-Newton from another reference's coefficients.  Since 2026-12-16 that
reference may be in a smaller basis (fewer l or radial modes), which is how a larger basis is started.

`stationary.specref --grid NSxNMU` (2026-12-15) puts the interior collocation points on the grid
of the basis (Chebyshev-Gauss nodes in log rho times Gauss-Legendre nodes in mu, e.g. `96x42` for
48 radial modes and l <= 20) instead of `--n-coll` random points.  Reason (NOTES 14e.19): random
points leave the caps at the poles of the inner sphere (theta < 0.15, within 1% of it) empty, and
there the fitted reference has a residual 1e3 (at -1/6) to 1e5 (at -1/4) times the rest, which is
all of its loss on a fresh sample.  Result (14e.20): at -1/6 the grid removes the caps and the
reference moves by 1.6e-9 at most (tag `big_l20_ladder_grid`, the one to quote); at -1/4 it shows
that l <= 20 is too small a basis (loss 2.1e-10 on the grid); with l <= 32 (`l32_ladder_grid`,
loss 1.4e-12) the second stage is at 1.25e-8 in h from the reference (14e.22).
The -1/4 reference to quote is `l38_r64_ladder_grid` (l <= 38, 64 radial modes, 6272 unknowns,
`--grid 128x78 --jvp-block 8 --init` from `l32_ladder_grid`; loss 1.5e-16, one hour on one A30):
the reference moves by 5.0e-9 in h from l <= 32 to 38 (6.6e-8 from 26 to 32) and the second stage
`hs_025_n65k_st2_rar` is at 1.04e-8 in h and 3.4e-9 in lambda from it, 65 and 8 times closer than
the first stage (14e.25).
For a large basis lower `--jvp-block` (default 32; 8 for 5000 unknowns on a 24 GB card): it sets the
device memory of the Jacobian.  Since 2026-12-17 the Legendre functions come from one shared
recurrence, which removed most of the compilation time and host memory of large l (14e.24).

`scripts/specref_robin_layer.py runs/<run> A.npz ...` (2026-12-14) evaluates the outer Robin
condition on h of a spectral reference term by term and radius by radius, exactly from its
Chebyshev coefficients, and fits the constant part of each radial function.  It shows the one-shell
references meeting the third-order condition on rho_out with a wiggle of the top modes while a
constant stays in h (item 14e.17).  **Spectral references should be made with the outer condition
on four shells** (`stationary.specref --outer-shell-fracs 1,0.9,0.8,0.7`, tag `big_l20_ladder`):
same loss, clean far field, and at S2 = -1/4 the second stage is 2.8e-10 from it beyond rho = 10
instead of 2.3e-7.

`scripts/compare_stage_invariants.py --case <label> <first stage> <second stage> <specref .npz> ...`
(2026-12-11) compares two solutions of a static axisymmetric problem without their charts: at the
point of equal lambda and equal norm of the axial Killing vector it takes the relative differences
of |dlambda|^2, |d sqrt(s)|^2, their product and the Kretschmann scalar, for first against second
stage and for each against the spectral reference (`plots/stage_invariants.png`; Paper/NOTES.md,
second-stage section, item 14e.10).  Points where the two labels are not coordinates (the sine of
the angle between dlambda and ds below `--min-sin`, default 0.02) are left out and counted (item
14e.12).  It also writes `plots/stage_invariants_vacuum.png`: the distance of each solution to 4-D
vacuum, |R4_ab| / sqrt|K| in the static orthonormal frame, with the spherical (Schwarzschild)
reference as the roundoff floor of the evaluation (item 14e.13).  `--update` recomputes only the cases given.

`scripts/fresh_sample_loss.py <run> --ref <specref .npz>` (2026-12-11) puts a spectral reference
through the run's own loss on the run's fresh samples: where its loss is above the network's, a
distance between the two is the spectral reference's error, not the network's (found at S2 = -1/12
with the l <= 10 reference, and at -1/6, -1/4; Paper/NOTES.md, second-stage section, item 14).

`scripts/grade_exact.py <run>` grades a `--kerr` or `--mn-beta` run, aligned or tilted
(`--rotate-deg`), against its exact solution in the same chart (by region, surface mass,
centre-of-mass and rotation fluxes); `scripts/geometry_stationary_runs.py <run>` does the 4-D
curvature of a Manko-Novikov run against the exact solution through the same pipeline (a tilted run
is turned back first). For Manko-Novikov runs `grade_exact.py` also prints chart-independent errors (the
metric's invariants at the point where the exact solution has the network's Ernst potential,
`MankoNovikov.match`), and `geometry_stationary_runs.py --match-ernst` takes the exact curvature
at that point: the gradings to use for a run in another gauge than the exact solution's chart
(`--gauge-source weighted`, recipe phase n), where pointwise differences measure the chart.

`--stage-base <run> [--stage-eps 1e-4]` (2026-10-29) trains a **second-stage network**
(`model.StagedNet`): the run's solution is frozen and a correction is trained on the same loss,
`h = h_0 + eps sym3(y[:6])`, `lambda = lambda_0 exp(eps y[6])`, with `y` a metric-only network on
`(n, t)` (`--width/--depth/--fourier` are the correction's).  `eps` is about the first stage's
error, so `y` is O(1) (multi-stage networks, Wang and Lai 2024).  Give the base run's problem
flags; the base is reloaded from its directory whenever the staged run is loaded
(`train.make_model`).  Only the correction's parameters are trained and saved.
`tests/test_staged.py`: eps = 0 reproduces the base (fields and Christoffel symbols), the loss has
a gradient in the correction, a staged run rebuilds from its config.  First test:
`Paper/hub_stage.sh`, on the rotated Weyl test `weyl_rot45_hyb`: corrections of width 20 (with
and without Fourier features in t) and 40, against the base continued for the same budget and
against one width-40 network from scratch (is a second network better than a bigger first one?).
**Result (2026-10-30): the staged networks overfit.**  Training losses 2.8e-9 (st_a), 1.5e-10 (st_b),
1.2e-11 (st_c) against 5.1e-9 for the base, but on five fresh samples (`scripts/fresh_sample_loss.py`)
6.3e-4, 1.5e-8 and 5.2e-9: fresh/training 2e5, 95 and 436, against 1.2 for the base and the
continued base (st_ctl, 4.1e-9) and 1.6 for one width-40 network (st_w40, 2.2e-9).  All resampled
every 500 iterations.  The report's residuals (its own evaluation points) are no lower than the
base's (Ricci rms 3.1e-3 st_c vs 3.5e-3).  The errors against the exact solution did fall (st_c max
|dh| 5.8e-5, |dlam| 3.0e-6 vs 1.6e-4, 1.7e-5), but with the equations no better satisfied off the
sample this is not a solved problem.  Likely mechanism: a correction of scale eps cancels the
residual at the points with small-amplitude, short-wavelength wiggles, whose second derivatives
are large; 8192 points in 3-D do not constrain that.


`inner_radius` defaults to **2**, which is the problem statement and is what
`rho_in_of_R0(R0) = sqrt(4+R0^2)` places at `rho_in` in the canonical harmonic chart: the
exact solution has `h_tan = 1 - R0^2/rho_in^2 = 4/(4+R0^2)` there, i.e. `0.8` for
`R0 = 1`, *not* flat.  It must not default to `rho_in` (it did for a while, commit
`67a802a`): that asks for `h_tan = 1`, which contradicts the Dirichlet/Robin-source data
taken from the same exact solution, so no metric can satisfy both boundary conditions and
the run converges to a compromise ~25% off near the inner sphere.  `train.build` now
checks this before starting and prints the offending term and the fix; `report.py` prints
a `reference vs the imposed inner data` line, and `tests/test_pipeline.py` pins the
default.  If you want a scaled solution (as the M2 runs do, at `rho_in = 1`), say so with
`--inner-radius`.

Outer sphere (`rho = rho_out`), two modes:

* `dirichlet_exact` — `h` and `lambda` from the exact solution (milestone 1:
  a manufactured-solution test with a known answer)
* `robin` — `n^i d_i field = -(field - field_inf)/rho_out` on `h` (with
  `field_inf = delta_ij`), on `Gamma` (`field_inf = 0`) and on `lambda`
  (`field_inf = lambda_inf`, optionally a learnable scalar)

`--lam-inf` (the value the Robin condition drives `lambda` to) must equal the `k` implied by
the inner data; with the derived `lambda_0` that is `k = 1` automatically.  `train.build`
warns when they disagree.  That inconsistency is what parked `n2_dipole`: `lambda_0 = 1/3`
with `R0 = 1` on the areal-radius-1 sphere gives `k = 1.943`, while its Robin condition drove
`lambda` to 1.

Normalisation of the runs already in `runs/`, for reading old figures: `m2R2_asym1`,
`m2R3_symhybrid` and `m2R4_realrobin` are on the `k = 1` branch; `m1_sym`, `m1_3d` and
`m2R1_trivial` used `lambda_0 = 1` (`k = phi^2 = 2.618`) and `n2_dipole` `k = 1.943`.  The
metric results are unaffected either way — the symmetry rescales `lambda` only — but `lambda`
values in those reports must be divided by their `k` before comparing with a `k = 1` run.

## 6. Usage

    .venv/bin/python -m pytest tests/ -q                       # test suite
    .venv/bin/python verify_exact_solution.py                  # standalone check
    .venv/bin/python -m stationary.train --steps 20000 --lbfgs-steps 2000 \
        --outdir runs/m1
    .venv/bin/python -m stationary.evaluate runs/m1            # diagnostics + figures
    .venv/bin/python -m stationary.profile  runs/m1            # lambda vs rho (+ table)
    .venv/bin/python -m stationary.report   runs/m1            # text report
    ./postprocess.sh runs/m1                                   # all three of the above
    .venv/bin/python -m stationary.compare runs/m1 runs/m2     # side-by-side table
    .venv/bin/python -m stationary.invariants --outdir runs/m1 # chart-independent content

`postprocess.sh` writes every figure plus `report.txt` into the run directory; it is what
`run_hub.sh` runs automatically when a training process ends (see `HUB.md` §4), so a
finished — or crashed — run is complete without any further command. It caps the CPU
threads (`POST_THREADS`, default 4 — XLA otherwise takes every core of the node, which is
slower for graphs this small) and caches XLA compilations in `.jaxcache`, which is the
difference between ~1 min and ~30 s (or ~10 s for `--only report`).

Useful flags: `--R0`, `--lam0`, `--rho-out`, `--n-coll`, `--width`, `--depth`,
`--outer-bc {dirichlet_exact,robin}`, `--pde-ramp-steps`, `--w-inner`,
`--w-outer`, `--init-from <params.pkl>` (continue a run), `--seed`.

### 6.1 Recommended workflow (2026-10-18)

What the Stationary experiments of 2026-10 converged on (REPORT_PIN_COM.md, REPORT_OPTIMISERS.md):

**Superseded for the paper (2026-11-06): the ONE recipe is in `Paper/hub_recipe.sh`** (header and NUM/AX/TD/QP
arrays): induced metric + lambda on the inner sphere, order-3 Robin on h and P at rho_out only, no pins, no
ladder, centre of mass on six spheres (target = the exact solution's flux for exact data,
`losses.com_target`), rho^4 weights in a rho_in = 1 chart, Adam 5000 + SSBroyden-Wolfe stages of 10000,
redraws every 500.  It reproduces `ab_none` field for field.  The list below is the history.


1. **The objective** -- the problem recipe (`recipe_pq16k.sh`: `S_RECIPE`) plus `S_BEST`:
   `--scale-exps 3,4,3,4` (residuals weighted by rho^4: determines the far field),
   `--pin-lam-potential` (the outer averaged pin on P, which the exact solution satisfies; the lambda
   form costs 4.3e-7 on it), `--com-pin 1,1.5,3,10,30,100` (the centre-of-mass gauge: fixes the
   residual harmonic gauge mode the boundary data leave free; it is the condition that took the error
   down 4-5 orders).  Use the SAME objective from the first step on: SSBroyden cannot start when the
   objective changes under it.
2. **Adam warm-up**, 5000 steps, plateau stop off.
3. **DSGNAR with restart cycles**: `--qn-method dsgnar --dsgnar-paper --dsgnar-reweight 0
   --dsgnar-sketch 2000 --dsgnar-stage2-ratio 0.075 --dsgnar-cycles 5 --dsgnar-cycle-steps 60` -- each
   cycle a fresh sample and a fresh trust region.  The sketch should be ~0.9 of the parameter count.
4. **SSBroyden to polish** (never L-BFGS; `--lbfgs-steps` is only the old name of the SSBroyden budget, and
   the run stops with an error rather than fall back, HUB.md 6b): `--qn-method ssbroyden --qn-linesearch wolfe --lbfgs-steps 10000
   --resample-every 500 --plateau-patience 8 --qn-reuse-objective` (`--qn-reuse-objective`: without it
   the host memory grows ~3.4 GB per block, REPORT_OPTIMISERS.md).  **Caveat (2026-10-19):** from the
   COM-gauge DSGNAR result the Wolfe line search failed on every block (`wf_ssb`, also `m9_ssbw_com`);
   Armijo failed there too, with and without resampling (round 13, DSGNAR.md): from a DSGNAR result
   at ~1e-4 SSBroyden took no first step, while from one at 1.2e-10 it polished to 3.75e-11
   (`m8_ssb_com`).  **Cause found (later that day): the old Crunch's line search.**  With the merged
   Crunch of 2026-10-17, now the default (`--qn-crunch merged`, REPORT_OPTIMISERS.md), SSBroyden moves
   from the same start with either line search, and `--qn-reuse-objective` is no longer needed.
5. **Check the result is sample-stable**: `scripts/fresh_sample_loss.py runs/<run>` -- the loss on 5
   fresh samples against the training loss (a ratio ~1 is stable), and the centre-of-mass flux.
6. **Grade** against a nonlinear spectral reference when one exists (`stationary.specref`,
   `stationary.specref_summary`; for the report numbers `scripts/report_metrics.py`).

On Mendieta, steps 2-5 are `mendieta_submit.sh`'s round 10 (`wf_adam` -> `wf_dsg` -> `wf_ssb` ->
`mendieta_check.sbatch`), chained by dependencies.

## 7. Tests

`tests/test_pipeline.py` contains the end-to-end acceptance tests.  The crucial
one is `test_loss_is_zero_on_exact_solution`: the exact solution is packed exactly
as the network packs its outputs and fed through the *same* loss function, and the
total loss (all four residual groups + both boundary conditions) must come out at
machine zero.  This validates the whole pipeline independently of whether the
optimiser can converge.  Others check the index conventions against known
curvatures (flat space in polar coordinates, round `S^3`), the equivalence
`Gamma^i = -Delta_h x^i` by two independent routes, and the residual gauge freedom
of the harmonic chart.

### 7.1 Production check: the Weyl two-black-hole solution

`python -m verify_weyl` is the *production* counterpart of the pytest suite: instead of
checking the code against itself it checks it against a genuinely different exact solution —
the symmetric two-rod Weyl (Israel–Khan) family, i.e. **two black holes on the axis, held
apart by the conical strut between them**.  It needs only jax (no Crunch, no GPU, no
training) and about 10 s, it is run by `run_hub.sh --check`, and it exits non-zero if any
check fails.  Sixteen checks, all passing:

* the Weyl fields satisfy this code's two geometric equations in the Weyl chart — `ricci`
  and `lam_eq` residuals at ~1e-17 — while compatibility is exact by construction, since
  `Gamma` is built from `h`;
* that chart is **not** harmonic: `Gamma^i_{jk} h^{jk}` is 3.9e-03 at `rho = 7.5`, which is
  the chart and not the physics.  The inhomogeneous source
  `Gamma^i = (h_rhorho − 1) h^{ij} d_j ln rho` drives it to machine zero, so the Weyl
  solution solves the **full** system — PDE, scalar equation and gauge — with no coordinate
  transformation.  That closed form needs only the metric at the point, so it can be imposed
  on a candidate solution, which is what a production gauge condition has to be;
* the closed form agrees with the independent autodiff connection to 2e-17;
* the decay exponents are exactly the ones the Robin conditions assume: `h − I ~ rho^-2`,
  `lam − 1 ~ rho^-1`, `Gamma ~ rho^-3` (so `robin_exps` needs no retuning for this solution);
* the strut is present: `k`, which sets the cone angle `2 pi e^-k` on the axis, is −0.588
  across the gap and 0 outside the rods;
* **the two holes may have different masses**, and then exactly two things change.  A rod of
  length `2m` *is* a black hole of mass `m`, so `--half-length-b` sets the lower hole's mass
  and the fields acquire a dipole (the coordinate origin is no longer the centre of mass)
  while the equations do not change at all.  Both consequences are checked rather than
  assumed: `lam` must be invariant under `z -> -z` when the masses are equal (to 1e-14) and
  must *not* be when they differ (2.7e-02 for 1 and 0.1), and the tail `rho (lam − 1) -> -2M`
  must carry the total ADM mass — `-2.1997579916` against an expected `-2.2` for masses 1 and
  0.1, and off by 2e-04 for the symmetric pair.

The mapping is `h = e^{2k}(drho^2 + dz^2) + rho^2 dphi^2`, `lam = e^{2U}`; the derivation of
that and of the gauge source is in `stationary/weyl.py`.  All parameters
(`--half-length`, `--half-length-b`, `--half-gap`, `--n-quad`, `--rho-in`, `--rho-out`,
`--n-points`) are on the command line; `Rods.pair(m_above, m_below, half_gap)` builds the
two-rod family (unequal masses included, `symmetric` being the equal-mass case) and
`Rods(spans)` accepts an arbitrary set of rods for later configurations.  `run_hub.sh --check`
runs this script twice, once for the equal pair and once for masses 1 and 0.1.
Note the inner sphere must clear `rho = axis_extent` (2.5 for the default), and the strut's
`k` near the axis is the least-converged number here, since the quadrature is tuned for the
region outside the holes.

The same script closes the loop with the trainer.  It builds a candidate whose forward pass
*is* the Weyl solution and feeds it to `total_loss` — the exact function `train.py` minimises —
with the inner data and the Robin source taken from the reference and the gauge source built
from the candidate's own metric.  The total loss comes out at **1.3e-28**: the loss has a
genuine zero at a two-black-hole configuration, so a run that converges is solving the system
this script verifies and not a spherical stand-in.  The check has teeth: the same loss with the
harmonic condition (`gauge_source = "none"`) does **not** vanish, because the Weyl chart is not
harmonic.

### 7.2 Production run: training on the Weyl configuration

    python -m stationary.train --weyl --outdir runs/weyl

`--weyl` sets up the manufactured Weyl problem end to end, and every piece of it is an
ordinary production code path rather than a special case:

* `inner_bc = "reference"` takes the inner data — all six components of `h` and `lambda` —
  from the exact reference instead of from the round sphere plus the polynomial `lambda`.
  That is what this configuration needs: at `rho_in` the two black holes make the induced
  metric non-spherical, and `lambda` there is not
  `lam0 + S1 z/rho + S2 (z^2 - (x^2+y^2)/2)/rho^2`.  `inner_bc = "spherical"` stays the
  default and is unchanged;
* `gauge_source = "cylindrical"` imposes `Gamma^i = (h_rhorho - 1) h^{ij} d_j ln rho`, the
  inhomogeneous de Donder condition that a chart adapted to an axisymmetric solution
  satisfies.  The source is built from the **candidate's** own metric (derivatives of its
  `h`), so it presupposes nothing about the solution: the network is still the only thing
  that knows where the black holes are;
* `outer_bc = "robin"` with `robin_source` and `lam_inf = 1` (the Weyl asymptotic value),
  and `robin_exps` unchanged, since §7.1 measures exactly `h ~ rho^-2`, `lambda ~ rho^-1`,
  `Gamma ~ rho^-3` for this family;
* the reference enters the loss *only* as boundary data and as the Robin source; elsewhere it
  is a comparison asset, exactly as in the manufactured scalar-field runs;
* `--weyl-half-length-b` gives the lower hole a different mass (masses 1 and 0.1, say).
  Nothing else has to change: `robin_exps` still holds because the leading exponents are set
  by the total mass, and the manufactured source absorbs the dipole that unequal masses
  introduce.  The inner sphere then has to clear the *larger* rod;
* `rho_in` must clear the rods, which reach `rho = half_gap + 2*half_length`, so `--weyl`
  defaults to `rho_in = 3 * axis_extent` (7.5 for the default rods) and
  `rho_out = 10 * rho_in`.  `--weyl-half-length`, `--weyl-half-gap` and `--weyl-n-quad`
  parameterise the configuration, and `--rho-in`/`--rho-out` override the shell;
* the run **must** be in float64 (`JAX_ENABLE_X64=1`), and `--weyl` enforces that with an
  explicit error.  The reason is specific: `k` comes from a quadrature over `s = 1/rho'`
  whose extreme node sits at `rho' ~ 1e7`, where the integrand's second derivative is
  ~1e-33 against intermediates ~1e-21.  In float32 that is below the seven digits
  available, `U_rho^2 - U_z^2` loses its sign, and the **second** derivative of `h` comes
  out NaN — which surfaces only as a NaN outer Robin term, far from its cause.

A run that converges here has solved the Einstein-scalar system on a shell whose inner data is
the field of two black holes — the first configuration in this project with no symmetry.

## 8. Results

### 8.1 Exact solution and pipeline validation

* `verify_exact_solution.py`: all four residual groups vanish to machine precision
  ($10^{-16}$ or better) for $h=d\rho^2+(\rho^2-R_0^2)d\Omega^2$,
  $\lambda=k(\rho-R_0)/(\rho+R_0)$; the Ricci routine reproduces $R_{ij}=(2/a^2)h_{ij}$
  on the round $S^3$; $\Gamma^i$ agrees with $-\Delta_h x^i$ by two independent routes.
* `tests/test_pipeline.py` (16 tests): the *whole* loss — four residual groups plus
  both boundary conditions — evaluates to machine zero when fed the exact solution,
  for both the independent-$\Gamma$ and the hybrid (metric-only) formulations.

### 8.2 Milestone 1 (manufactured solution: BC data from the exact solution)

Configuration: $R_0=1$, inner sphere at $\rho_{\rm in}=\sqrt5$ (the areal-radius-2
sphere), outer at $\rho=20$, Dirichlet data from the exact solution at both spheres.
The runs below were made with $\lambda_0=1$, i.e. on the
$k=(\sqrt5+1)/(\sqrt5-1)=\varphi^2$ normalisation; runs made now derive
$\lambda_0=1/\varphi^2=0.381966$ for the same geometry so that $\lambda\to1$.  Since
$\lambda\to c\lambda$ is an exact symmetry, the metric results ($\max|\Delta h|$ and
friends) are the same in both normalisations, and only the quoted $\lambda$ values
differ by the factor $\varphi^2$.

What was learned about the optimisation (all runs in `runs/`):

1. **Initialisation matters.** With a standard random final layer the initial loss is
   $\sim10^9$ (the metric is far from positive definite); a small final-layer init
   (start near flat space) fixes it.
2. **The boundary conditions must be won first.** The loss has a strong degenerate
   direction: $h=\delta$, $\Gamma=0$ with any *slowly varying* $\lambda$ has almost
   zero residual. With BC weights of order 1 the optimiser satisfies the BCs only at
   the two spheres and leaves a 30 % error in $\lambda$ in between. A BC-first ramp of
   the PDE weights (`--pde-ramp-steps`) plus large BC weights fixes this: the boundary
   data then hold to $10^{-10}$ and the areal radius of the inner sphere comes out as
   $4.0002\pm2\times10^{-15}$ (i.e. exactly 2), $\lambda_{\rm inner}=1.000000$.
3. **Residual scaling.** Multiplying each group by $\rho^p$ makes the far field
   dominate the loss by up to $10^8$; a fixed reference length, or the local
   $\rho^{1},\rho^{2}$ scaling now used by default, is far better conditioned.
4. **Remaining gap.** After 4000 steps (curriculum, BC weights 100, uniform radial
   sampling) the interior residuals are $\sim10^{-3}$ rms while the pointwise error is
   $\sim10^{-2}$: the error is concentrated in the *middle* of the shell
   ($h_{rr}$ bulges by $\sim3.7\,\%$ near $\rho\simeq3$–$5$, while both boundaries are
   matched to $10^{-5}$). This is the signature of weakly constrained long-wavelength
   modes — in particular the residual harmonic-diffeomorphism freedom of the harmonic
   gauge ($\delta h\sim\partial\xi$ but $\delta\Gamma\sim\partial^2\xi$) — and of the
   representation ceiling of the network (a *supervised* fit of the exact solution
   reaches only $\max|\Delta h|\simeq5\times10^{-3}$ for the symmetric net and
   $\simeq3\times10^{-2}$ for the 3-D net, so the PINN cannot beat those).

Longer runs with gradient-norm adaptive reweighting are in progress; see
`runs/m1_sym/report.json` and `runs/m1_3d/report.json`.

Final Milestone-1 numbers (20000 Adam + 1500 L-BFGS, symmetric net):

| quantity | symmetric net | 3-D net (96x5, 15000 steps) |
|---|---|---|
| inner BC residuals | $10^{-13}$ | $10^{-9}$ |
| areal radius of inner sphere | $4.000000\pm10^{-6}$ | $4.0051$ |
| $\max|\Delta h|$ / rms | $6.5\times10^{-3}$ / $1.8\times10^{-3}$ | $3.0\times10^{-2}$ / $8.5\times10^{-3}$ |
| $\max|\Delta\lambda|$ | $1.7\times10^{-3}$ | $1.7\times10^{-2}$ |
| residual rms (Ricci / compat) | $2\times10^{-4}$ / $7.5\times10^{-4}$ | $3\times10^{-4}$ / $8\times10^{-3}$ |

The 3-D net is $\sim5\times$ less accurate, matching its measured supervised
representation ceiling ($3\times10^{-2}$ vs $5\times10^{-3}$), i.e. the limit is the
network, not the physics.

### 8.3 Milestone 2 (Robin outer boundary) — three structural findings

Setting up the shell $2\le\rho\le20$ with your inner data ($\lambda=\lambda_0$, induced
metric round of areal radius 2) and the Robin outer condition
$n^i\partial_i\,\text{field}=-p\,(\text{field}-\text{field}_\infty)/\rho$ produced three
results that change the specification:

1. **The asymptotic value of $\lambda$ must be frozen.** With $\lambda_\infty$
   optimisable (or equal to $\lambda_0$), $h=\delta$, $\lambda=\text{const}$,
   $\lambda_\infty=\lambda$ satisfies *every* condition — the trivial branch. A probe
   run converged exactly there ($\lambda_\infty\to1.057$, residuals at the network
   floor). Freezing $\lambda_\infty\ne\lambda_0$ removes it. Use
   `--lam-inf 2.618033988749895` (the value the exact solution implies for
   $R_0=1,\lambda_0=1$).

2. **The decay exponent is not the same for every field.** Measured on the exact
   solution at $\rho=20$: $h-\delta$ decays as $\rho^{-2}$, $\Gamma$ as $\rho^{-3}$,
   $\lambda-\lambda_\infty$ as $\rho^{-1}$ (the ratio
   $|n^i\partial_i f|\,/\,(|f-f_\infty|/\rho)$ is $2.01$, $3.03$, $0.955$). A single
   exponent $p=1$ imposes the wrong asymptotics on $h$ and $\Gamma$ and creates a
   boundary layer at $\rho_{\rm out}$; `robin_exps = {h: 2, G: 3, lam: 1}` is the
   consistent choice (configurable via `--robin-exps`). The equations *force* these
   rates: $R_{ab}\sim\partial^2\delta h$ must match $(1/2\lambda^2)\lambda_a\lambda_b
   \sim\rho^{-4}$, so $\delta h\sim\rho^{-2}$ and $\Gamma\sim\rho^{-3}$.

3. **$h_{rr}=1$ on the inner sphere is an extra condition** (added by me, not in your
   specification) and it over-determines the symmetric sector: the harmonic chart has
   only two free parameters $F=c_1\rho+c_2F_2$, and "areal radius 2 at $\rho=2$" plus
   "$h_{rr}=1$ at $\rho=2$" fix both, leaving the asymptotic metric at $1.165\,\delta$
   instead of $\delta$.  It was a mistake and it is **gone**: no run constrains $h_{rr}$
   any more (the (default of `inner_h_rr` is now `None`, i.e. free), which makes the exact
   solution satisfy **your entire BC set** ($\lambda=\lambda_0$ and round inner metric at
   $\rho=2$, plus all three Robin conditions at $\rho=20$) to $10^{-10}$ or better ---
   which turns Milestone 2 into a validation problem with a known answer.  The old
   `--no-inner-h-rr` flag is no longer needed anywhere.

Reference chart (inner areal radius 2 at $\rho=2$, $h\to\delta$): $c_1=1$,
$c_2=1.552622$, $k=2.618034$; then $h_{rr}(\rho=2)=0.6487$ comes out of the solution
rather than being imposed. `stationary/invariants.py` checks a numerical solution
against the family using only geometric scalars ($r_a$, $\lambda$, Ricci scalar), which
is the right comparison because harmonic charts are not unique.

First Milestone-2 runs (symmetric net, 12000 Adam + 500 L-BFGS, $\lambda_\infty$ frozen
at 2.618034):

| | M2a (with $h_{rr}=1$) | M2b (spec-faithful, no $h_{rr}$) |
|---|---|---|
| final loss | $2.5\times10^{-4}$ | $3.5\times10^{-5}$ |
| residual rms Ricci / compat / gauge / $\lambda$ | 2.9e-4 / 1.1e-3 / 1.5e-4 / 4.4e-4 | 2.0e-4 / 1.1e-3 / 7.2e-4 / 1.7e-4 |
| areal radius of inner sphere | 3.999992 | 3.9999998 |
| $\lambda_{\rm inner}$ | 0.999998 | 0.999998 |
| Robin residuals at $\rho=20$ ($h$ / $\lambda$) | 7.9e-4 / 4.2e-6 | 1.6e-4 / 2.3e-6 |
| $\lambda(\rho=20)$ | 2.3859 | 2.3913 |

M2b is the better-posed variant (its exact reference satisfies every BC to $10^{-10}$),
and indeed it reaches a 7x smaller loss. Neither run has yet converged to its reference
solution: the metric still differs by $\sim10\%$ (max $|\Delta h|\simeq0.09$–0.12) while
the residuals sit at $10^{-4}$ — the same weakly-constrained long-wavelength behaviour
seen in Milestone 1, which needs longer training and/or an explicit treatment.




### 8.4 Where the remaining error actually comes from

Measured by *supervised* fitting of the exact solution (no PDE involved), i.e. the
representation ceiling of each ansatz:

| ansatz | max dh | max dlambda/lambda | notes |
|---|---|---|---|
| symmetric 64x3, 4000 steps | 4.8e-3 | 1.9e-3 | |
| symmetric 96x4 fourier 20, 8000 + 1500 L-BFGS | 2.1e-3 | 1.3e-3 | error concentrated in the innermost bin |
| 3-D 128x5 fourier 16, 12000 + 1200 L-BFGS | 3.0e-2 | 1.1e-2 | |
| symmetric + feature rho_in/rho | 6.0e-4 | 5.1e-4 | error no longer concentrated at rho_in |

Conclusions:

* The **3-D network, not the physics, is the accuracy limit**: its ceiling (3e-2) is
  essentially the error it achieves on Milestone 1 (3.0e-2).
* The symmetric net has a ceiling of ~1e-3 but the PINN delivers 6.5e-3 - a factor ~5
  gap produced by the optimiser (weakly constrained long-wavelength modes), not by
  capacity.
* Adding the physical decay variable rho_in/rho to the network features improves the
  ceiling by 1.6x and removes the inner-boundary concentration of the error (an artifact
  of building the feature map on log rho, which puts a domain edge exactly at rho_in).
  This is the cheapest available accuracy win and is not yet wired into model.py.

### 8.5 Robin boundary data, asymptotic lambda = 1, and a manufactured source

Following the requested setup (lambda -> 1 at long distances, larger outer radius, and
a Robin *source* so that the known solution satisfies the boundary condition exactly):

* `--lam-inf 1.0` freezes the Robin target at 1 (frozen is essential, see 8.3).
* `--rho-out 100` with `--radial log`: at rho=100 the metric deviation is ~1e-4 and
  lambda is within 2 % of its asymptotic value.
* `--robin-source`: the source is the Robin residual OF the reference solution,
  s_f = n^i d_i f_ref + p (f_ref - f_inf)/rho, so the reference satisfies the
  inhomogeneous condition identically. Verified: the Robin residuals of the reference
  are exactly 0.00e+00 for h, Gamma and lambda (1.7e-10 / 3.7e-13 / 5.2e-8 without it).
  `tests/test_pipeline.py::test_sym_hybrid_manufactured_robin_is_exact` locks this in.

**lambda_0 = 1 together with lambda -> 1 makes the problem trivial.** u = ln lambda
satisfies Delta_h u = 0, so with u = 0 on both boundaries the maximum principle gives
u == 0, hence lambda == 1, R_ab = 0 and (in 3D) a flat metric. A run with those data
(`runs/m2R1_trivial`) confirms it: loss 4.4e-8, max|h-delta| = 3.1e-3 (network floor),
max|lambda-1| = 1.2e-5. Nontrivial content therefore needs lambda_0 != 1; the value
consistent with lambda -> 1 is the exact-family one, lambda_0 = (sqrt5-1)/(sqrt5+1)
= 0.381966 at the areal-radius-2 sphere (equivalently k = 1).

**Diagnostic that settles "wrong" vs "not converged".** Evaluate the loss at the
reference itself (an `ExactModel`-style module returning the reference fields) and
compare with the loss at the trained state. For `runs/m2R2_asym1` (independent-Gamma
ansatz, 20000 Adam + 2000 L-BFGS, rho_out = 100):

    reference solution : loss = 5.0e-30      <- the global minimum
    trained PINN       : loss = 1.2e-5       (pde_compat = 1.1e-5 dominates)
    difference         : max|dh| = 0.33, but lambda and the areal radius agree to 1e-3

The disagreement is confined to h_rr, i.e. the radial (gauge) component, and the
dominant residual is compatibility: the independent-Gamma ansatz is spending its
accuracy on tying Gamma to d h. That motivates `arch="sym_hybrid"`: the network outputs
only (alpha, beta, u) and Gamma is the Christoffel symbol of h, so compatibility holds
identically (`pde_compat ~ 1e-18`), there are three fewer outputs, and the group is dropped
from the loss altogether (`losses.equation_keys`; §4).

### 8.6 The independent-Gamma ansatz was the bottleneck (main numerical result)

Running the *same* Milestone-2 problem (manufactured Robin source, lambda -> 1,
rho_out = 100, 20000 Adam + 2000 L-BFGS) with the two spherically symmetric ansaetze
differs by three orders of magnitude. Evaluated against the exact reference:

| | `arch="sym"` (network outputs h, Gamma, lambda) | `arch="sym_hybrid"` (outputs alpha, beta, u; Gamma = Christoffel(h)) |
|---|---|---|
| `pde_compat` residual (rms) | 9.3e-4 (dominant term in the loss) | 1.7e-9 (round-off level only) |
| final loss | 1.2e-5 | 5.8e-8 |
| `max|dh|` / rms | 3.3e-1 / 9.2e-2 | 5.3e-5 / 2.3e-5 |
| `max|dGamma|` | 1.7e-1 | 2.3e-4 |
| `max|dlambda|` | 1.3e-2 | 2.9e-5 |
| chart-independent `max|dlambda(r_a)|` | 3.4e-3 | 2.2e-5 |
| inner boundary | areal radius^2 = 4.0000, lambda = 0.38197 | areal radius^2 = 4.0000, lambda = 0.38197 |

Milestone 2 is therefore validated: with the manufactured Robin source, lambda -> 1,
rho_out = 100 and lambda_0 = 0.381966 on the areal-radius-2 sphere, the PINN reproduces
the known exact solution to max|dh| = 5.3e-5 and max|dlambda| = 2.9e-5, with all four
residual groups at 1e-5 or below and both boundary conditions satisfied exactly
(`runs/m2R3_symhybrid/report.json`).

Diagnosis and cure: the independent-connection formulation spends its accuracy budget
tying Gamma to d h (compatibility), and the residual there has a nearly flat
long-wavelength direction, so the solution can slide along a coordinate (gauge) mode
without paying much loss. In the R2 run above, lambda as a function of the areal radius
(a chart-independent invariant) already matched the reference to 3.4e-3 while h_rr was
off by 33 %: the solution was the same geometry written in a different harmonic chart,
with both satisfying the boundary conditions. Deriving Gamma from h removes that entire
degenerate direction: compatibility holds exactly, the compat residual and three of the
six scalar outputs disappear, and the PINN then reproduces the known solution to ~1e-4.

The first-order (h, Gamma, lambda) formulation the project asked for remains available
as `arch="sym"` / `arch="mlp"` (`stationary/model.py`), with the hybrid as
`arch="sym_hybrid"` / `arch="hybrid"`.

**Use the metric-only networks (2026-10-19).**  `hybrid` (3-D), `axisym_hybrid` and `sym_hybrid`
are the ones to train; the first-order `mlp` / `sym` are kept only to reproduce older runs.  On the
rotated quadrupole the 3-D hybrid reached 1.6e-6 with errors 600x (lambda) / 10x (h) below the
perturbation, the 3-D mlp stalled at 2.8e-3 with errors the size of the perturbation (DSGNAR.md
rounds 16-20).  A first-order network is tied to its own metric only by the compat equation, so
**training one with `eq_weights["compat"] == 0` is refused** (`train.check_formulation`, called by
`build`; tests/test_formulation_guard.py): the shared recipes set compat=0, correct for the
metric-only networks, and `rot_mlp_ssb` trained that way reached loss 2.6e-4 with the compat
residual at 3.2e3 and an h error of 9.4.  Any first-order run prints a warning.  `--weyl` with a
rotation now picks `hybrid`, not `mlp` (untested on the Weyl rods so far; `weyl_rot45*` used mlp).

### 8.7 Milestone 2 solved with the real (non-manufactured) Robin data

`runs/m2R4_realrobin`: `arch="sym_hybrid"`, lambda_0 = 0.381966 on the areal-radius-2
sphere, Robin data with lambda_inf = 1 at rho_out = 100 (no manufactured source), 20000
Adam + 2000 L-BFGS, 7435 s.

Residuals (rms / max): compat 1.6e-9 / 3.0e-8 (round-off, Gamma is derived),
Ricci 4.4e-6 / 9.5e-5, gauge 1.8e-5 / 3.6e-4, lambda-equation 4.5e-5 / 4.6e-4;
boundary conditions: inner 1.4e-14 (lambda) and 1.3e-17 (round metric), outer Robin
1.8e-14 / 1.9e-14 / 4.9e-17 for h / Gamma / lambda.

Boundary values: inner sphere at rho=2 has areal radius 2.00000001, lambda =
0.38196613, h_theta_theta = 1.00000001 and h_rr = 0.648602 (not imposed; the exact
family predicts 0.64868). Outer sphere at rho=100 has areal radius 99.99540,
lambda = 0.98039070 (2 % short of the asymptote, as expected at this radius) and
h_rr = 1.000011.

Chart-independent content - lambda against the areal radius r_a:

| r_a | 2.00000 | 2.94894 | 5.94549 | 9.96043 | 19.97778 | 39.98839 | 99.99540 |
|---|---|---|---|---|---|---|---|
| lambda | 0.38196613 | 0.51387406 | 0.71556635 | 0.81849706 | 0.90494838 | 0.95140748 | 0.98039070 |
| R (Ricci) | 1.258e-1 | 2.644e-2 | 1.598e-3 | 2.061e-4 | 1.226e-5 | 5.8e-7 | ~noise |

Fitting the exact-family relation lambda = k (sqrt(r_a^2+R0^2)-R0)/(sqrt(r_a^2+R0^2)+R0)
gives R0 = 0.999491 and k = 1.000022 with a relative deviation of only 4.8e-4: the
numerical solution IS the exact family member with R0 = 1, lambda_infinity = 1. The
Ricci scalar matches 2 R0^2/r_a^4 at r_a = 2 (0.1258 vs 0.125) but is noise-dominated
further out, so lambda(r_a) is the usable invariant. Against the exact reference:
max|dh| = 8.5e-5, max|dGamma| = 1.9e-4, max|dlambda| = 1.9e-4.

### 8.8 Robin order: the weight, not the order, was the problem (measured)

The order-`n` Robin condition annihilates the first `n` decay powers, which lets higher
multipoles through.  Three runs identical except for the order (20000 Adam + 3000 L-BFGS,
`rho_out = 100`, `R0 = 1/sqrt3`, areal radius 1, `lambda -> 1`, `w_outer = 100`,
`runs/control_ord*`) looked at first like "order 1 wins by two orders of magnitude":

| run | order | precision | `lambda(100)` | error | outer BC rms (`h`, `lambda`) | `lam_eq` rms |
|---|---|---|---|---|---|---|
| `control_ord1b` | 1 | float32 | 0.9882606 | **3.0e-04** | 5.0e-05, 4.5e-05 | 6.4e-07 |
| `control_ord2` | 2 | float32 | 0.8263355 | 1.6e-01 | 1.5e-04, 1.8e-04 | 2.9e-05 |
| `control_ord4_x64` | 4 | float64 | 0.9303993 | 5.9e-02 | 3.5e-04, 7.7e-04 | 5.1e-06 |

That reading was wrong, and the order-2 loss trajectory shows why: its loss at the end is
`7.05e-04` of which `6.84e-04` is the `lam_eq` group, while every boundary term is at
`1e-08`-`1e-09`.  It did not fail on the boundary condition — it stopped solving the
equation, because the *stiff* outer term dominated the globally clipped gradient.  The
`order-n` Robin residual at initialisation is `(gain)^n` larger (`8.8e-04` for `n = 1`,
`2.1e-01` for `n = 2`), so the same `w_outer = 100` is a different weight at every order.

A fixed-budget sweep (6000 Adam + 500 L-BFGS, `n_coll = 512`, same seed) with the weight
matched:

| run | `w_outer` | final loss | `lam_eq` rms | `ricci` rms |
|---|---|---|---|---|
| order 1 | 100 | 3.43e-04 | 1.79e-02 | 4.25e-03 |
| order 2 | 100 | 1.17e-03 | 3.05e-02 | 5.62e-03 |
| order 2 | **10** | **2.29e-04** | **1.20e-02** | **2.33e-03** |
| order 2 | 1 | 4.50e-04 | 7.76e-03 | 7.89e-04 |

With a lower weight the order-2 run's *PDE* residuals improve 2.5x (`lam_eq` 3.05e-02 ->
1.20e-02) and its loss improves 5x -- but part of the loss improvement is just the outer
term being counted less, so the weight-independent numbers are the ones to trust.  The same
sweep at order 4 (x64, 3000 steps, `n_coll = 256`, `runs` reproduced locally) shows that
the weight is a **trade-off, not a bug with a correct setting**:

| `w_outer` | `lam_eq` rms | `ricci` rms | outer `lambda` rms | `lambda(100)` |
|---|---|---|---|---|
| 100 | 2.83e-05 | 2.30e-06 | 6.2e-02 | 0.661 |
| 10 | 1.76e-05 | 2.48e-06 | 1.2e-01 | 0.620 |
| 1 | 1.82e-05 | 1.77e-06 | 9.9e-02 | 0.586 |
| 0.1 | 1.49e-05 | 1.46e-06 | 2.2e-01 | 0.490 |

The equation gets better and the boundary condition and the far field get worse, all
monotonically: at 3000 steps nothing satisfies both.  (These are 1/7-budget probes, so the
absolute numbers are far from the ladder runs; only the trends are meaningful.)  The
apples-to-apples verdict comes from `runs/control_ord2_w10`, which is the order-2 run at the
*full* budget of `control_ord2` with `--w-outer 10` -- and the metric that decides it is the
**outer BC residual**, not the loss, because a smaller weight shrinks the loss by itself.

There is no simple scaling law for that weight — the initial outer residual is
`8.8e-04` (order 1), `2.1e-01` (order 2) and `4.4e+03` (order 4, from
`runs/control_ord4_x64`, where it is 99.99% of the loss at step 1), a factor `5e6` across
three orders — while the best weight at order 2 is `10`, not the `0.4` that matching the
initial magnitudes would suggest.  So **measure it**: a three-point sweep
(`--w-outer 100, 10, 1`) at 3000-6000 steps costs a few minutes and settles it.  The
diagnostic that tells you the weight is too large is in `report.txt`: the PDE residuals
stall while every boundary term sits at `1e-08`-`1e-09`.

Consequences:

* **Order 1 is still what the dipole runs use for now**, and not because higher order is
  worse: the dipole's `l = 1` tail at `rho = 100` is `~S1 (rho_in/rho_out)^2 = 1e-05`, so
  the order-1 condition biases it by about `1e-05`, thirty times below the accuracy the
  control reaches (`3e-04`).
* **Higher order will matter below `~1e-04`**: the exact solution does not satisfy the
  order-1 condition exactly, its residual being `6.6e-05` in `lambda` at `rho = 100` (and
  `7.4e-07` at order 2, `8.3e-10` at order 4).  So once capacity pushes the solution error
  below that, the order-1 condition becomes the limiting factor and the higher-order route
  -- with a matched weight, in x64 -- is the way to go.
* Round-off is a real but later constraint: order 4 is floored at `1.2e-05` in float32
  (versus `8.3e-10` in float64), which is why the float32 order-4 attempt parked at
  `lambda(100) = 0.406` while the x64 one reached `0.930`.  See HUB.md section 6.

### 8.9 The Weyl two-black-hole configuration (first run with no symmetry at all)

The manufactured problem of §7.1/§7.2, run for real: the inner data is the two-black-hole
field on a sphere that clears the rods, the gauge condition is the inhomogeneous cylindrical
one, and the outer condition is the order-2 Robin with its manufactured source.  The run is
`runs/weyl_prod`.

**Configuration.**  `axisym_hybrid 20 x 6`, fourier 0 (2265 parameters — five functions of
`(rho, mu)` rather than twenty-five of three); `rho` in [7.5, 75], shell ratio 10, with the
rods (half-length 1, half-gap 0.5) and therefore both horizons *inside* the inner sphere;
`n_coll = 4096`, `n_bnd = 256`; `w_inner = w_outer = 10`; `scale_exps` as elsewhere (which,
as measured below, makes the loss dimensionless and chart-independent); float64 — and it has
to be, for the reason in §7.2.

A third quasi-Newton phase is available: `--qn-method dsgnar`, the doubly-sketched
Gauss–Newton method of arXiv:2607.02194 (Webb–Jerad–Cartis), which minimises the *same* objective
in residual-vector form (`losses.residual_vector`) and sees curvature through a sketched Jacobian
and one SVD.  It is documented separately, with its cost model, its workspace knobs and what it
cannot fix: **`DSGNAR.md`**; launch it with `run_dsgnar.sh`.

`jaxopt`'s `Broyden` was tried for the same slot and **dropped** (Oct 2026).  It is a square ROOT
finder -- an overdetermined residual system is refused outright -- so as a minimiser it can only
run on the stationarity condition `F(theta) = grad L(theta)`, and there it is fragile and slow:
at 149 parameters and 256 collocation points, `gamma = 1` (the default) drove the loss 4.65 -> 462
while reducing `||grad||`, `gamma = 1e3` gave NaN in one iteration, and `gamma = 1e-3` descended to
0.46, all at roughly 5 s per iteration against SSBroyden's 0.2 s at fifteen times the parameters.
The package stays installed in this checkout's venv (`jaxopt 0.8.5`, no import of it anywhere, not
in `requirements.txt`); remove it with `./.venv/bin/pip uninstall jaxopt` if a clean environment is
wanted.

**Optimiser: SSBroyden from the random init, with no Adam phase at all** (`--steps 0`, blocks
of 100, `initial_scale` engaged on the first block).  The loss went 1.746e+00 → 2.059e-13 in
3000 iterations (2 h 4 min), monotonically, and was still improving by ~1.4x per block when
the iteration cap stopped it (status 1: never a stalled line search).  Selected blocks:

| iteration | 100 | 500 | 1000 | 2000 | 3000 |
|---|---|---|---|---|---|
| loss | 9.01e-05 | 4.15e-08 | 5.26e-10 | 4.66e-12 | 2.06e-13 |

Final groups: `compat` 3.7e-36 (structural — Γ is derived from `h`), `ricci` 7.6e-14,
`gauge` 5.3e-14, `lam_eq` 4.3e-14, `inner` 2.8e-16, `outer_h` 5.2e-16, `outer_lam` 2.2e-16.
So a cold-started quasi-Newton phase, given the `initial_scale` it was designed with, needs no
Adam warm-up — the warm-up was only fixing the large gradient it created itself.

**Accuracy against the exact Weyl solution.**

| where | `max abs(dh)` | `max abs(dGamma)` | `max abs(dlambda)` |
|---|---|---|---|
| over the shell, 4096 sampled interior points | 4.83e-07 | 8.58e-07 | 8.60e-08 |
| inner sphere `rho_in` (2048 points) | 8.00e-07 | — | — |
| outer sphere `rho_out` (2048 points) | 3.47e-07 | — | 9.63e-08 |

How these are measured, because the first row is easy to misread: it is a **volume max, not a
boundary value**.  The points come from `sample_shell`, i.e. log-uniform in `rho` across
[7.5, 75] with uniform directions, and the max is taken pointwise and then over the sample —
4096 points, fixed seed, none of them on either sphere.  It is a *sampled* max, not a
certified bound: the separate 2048-point inner-sphere probe is the worst number in the table
(8.0e-07), which is what a denser sample near the inner sphere does.  The error is not
concentrated anywhere in particular: 4.3e-07 for `rho <= 1.2 rho_in`, 4.8e-07 in the middle,
3.5e-07 beyond `3 rho_in`; `max abs(dlambda)` = 8.6e-08 is attained at `rho = 71.6`.

**The gauge condition is satisfied, and that needs saying explicitly.**  The diagnostics
report the residual of the condition the run *imposed* — the inhomogeneous cylindrical source
— not `Gamma = 0`.  Measured independently at 512 shell points: imposed condition max 3.34e-07
(rms 2.29e-08), `ricci` max 6.24e-08, `lam_eq` max 2.66e-08, and `lambda` averaged 0.819392
against the reference's 0.819392 — six decimals.  The same probe on the exact solution with
its own source gives 1.3e-15, so 3.3e-07 is the network's error and not a floor of the check.
For scale: the *harmonic* residual of this solution is 8.6e-03 at `rho_in`, a property of the
chart and precisely why the source is imposed at all; it is kept in `report.json` as
`res_gauge_harmonic_*`.

**The radial structure is the right one.**  The outer multipole diagnostic fits `l = 0`:
power −0.926 (expected −1), `l = 1`: −2.05 (−2), `l = 2`: −2.85 (−3), with `l = 3` down in the
1e-9 roundoff floor — exactly the Weyl asymptotics the Robin conditions assume in §7.1.

**Diagnostics that deliberately do not apply here**, so that a reader of the figures is not
misled: no areal radius is imposed (the inner data is the reference's own, and the measured
areal radius there is 7.4115, r^2 = 54.93, against the round-sphere 2 that a spherical-data run
would impose); the family read-off of `R0` and `k` in the chart-independent section assumes
spherical symmetry and reports 1.99/0.9997 against the data's 1/1 — indicative only; and the
inner-sphere figure plots `|lambda_net - lambda_ref| <= 1.1e-07`, not the distance to the
round-sphere polynomial, which would be 0.21 of genuine Weyl-vs-round difference wearing the
network's name.

**Does the chart matter?**  Measured, because it was worth knowing before spending the compute:
the manufactured loss on a covariantly perturbed Weyl candidate is 1.720418e-02 in
[7.5, 75], [0.1, 1] and [0.01, 0.1] alike — equal to every printed digit and in every group.
`scale_exps` makes each residual dimensionless (`compat`, `gauge` ×rho; `ricci`, `lam_eq`
×rho²), the features are `t = log(rho/rho_in)/log(ratio)` and `mu = n_z`, `decay_feature` is
`rho_in/rho`, and `theta = rho d_rho` is scale-invariant, so at a fixed shell RATIO the chart
cancels out of the whole problem.  A [0.01, 1] recipe therefore does not change the
*conditioning*; what it changes is the ratio (100 instead of 10), i.e. how far outside the
source the outer sphere sits.

**Ratio 10 against ratio 100.**  `runs/weyl_rescaled` is the same configuration with the rods
scaled by 1/750, so that `rho_in = 3*axis_extent = 0.01` and `rho_out = 1` — the shell
convention the other runs in this project use.  Both are 3000 cold-start SSBroyden iterations
of the same 2265-parameter ansatz:

| | ratio 10, `[7.5, 75]` | ratio 100, `[0.01, 1]` |
|---|---|---|
| final loss (wall time) | 2.06e-13 (7424 s) | 2.75e-13 (7822 s) |
| `lambda` mean over the shell | 0.5867266 | 0.5867271 |
| areal / coordinate radius at `rho_in` | 7.4115 / 7.5 | 0.00988 / 0.01 |
| `max abs(dh)` over the shell | 6.70e-07 | 1.17e-06 |
| `max abs(dlambda)` | 9.04e-08 | 1.57e-07 |
| inner sphere, `max abs(lambda_net - lambda_ref)` | 1.12e-07 | 3.14e-08 |
| `l = 0` decay fit (expected −1) | −0.926 | −0.998 |

They agree where they must: `lambda` averaged over the shell comes out 0.5867266 against
0.5867271, and the inner sphere's areal radius is 0.988 of its coordinate radius in both —
the same geometry, exactly as the chart-invariance above requires.  What the wider shell buys
is the far field: the `l = 0` decay exponent is −0.998 instead of −0.926, and the inner-sphere
`lambda` error is three times smaller.  What it costs is a somewhat larger shell-wide max,
because the same network budget now has to cover two decades of radius instead of one.  One
number in the diagnostics is **not** comparable between the two columns: `max abs(dGamma)` is
5.1e-04 at ratio 100 against 6.5e-07 at ratio 10, since Gamma has dimension 1/length and the
chart rescales lengths by 75.

**Files.**  `runs/weyl_prod/`: `report.txt`, `report.json`, `report_eval.json`,
`diagnostics.png`, `lambda_inner.png`, `lambda_vs_rho.png`, `P_multipoles_outer.png`,
`P_multipole_decay.png`, and `vtk/solution.vtk`.

The VTK file is written by

    python -m stationary.vtk --outdir runs/weyl_prod --physical-inner 7.5

and it is the file the error is read from: 81 426 points, 81 920 cells, 17.3 MB, ten point
fields led by **`lambda_err` = lambda_net − lambda_exact**, which over the grid has max
`1.14e-07` and rms `1.53e-08`.  Then come `h_err`, `lambda_exact`, `lambda`,
`lambda_minus_1`, `r_areal`, `ricci_scalar`, `ricci_sq`, `res_ricci`, `res_lam_eq`.
`--physical-inner 7.5` keeps the file in **Weyl units** (scale factor 1), so the rods sit on
the axis at `|z|` in [0.5, 2.5], exactly as the analytic solution has them.

The mesh (`--grid spherical`, the default) is conforming: nodes sit on radial levels
`rho_in * (rho_out/rho_in)^(i/n_rho)` — geometric, so both spheres are hit exactly and the
cells grow by a constant factor outwards — times uniform angles `theta` and periodic `phi`.
Every cell is inside the shell by construction, so there is nothing to blank out, and the
inner sphere is resolved the same amount in **every** direction.  The graded Cartesian box
(`--grid cartesian`, the older default) could not do that: grading each half axis clusters
points near `+-rho_in` on the three *axes* only, leaving the rest of the inner sphere
comparatively bare, where the field varies fastest; and roughly half its cells had to be
discarded because their centres fell outside the shell.  The two polar rings are written as
wedges (VTK 13) rather than hexahedra with two coincident nodes, so no cell is degenerate.

Every field in it is finite, and getting there fixed two real defects in the reference rather
than papering over them.  On the axis both exact expressions were 0/0: the `k` quadrature
divides by `rho_cyl`, and the Cartesian `h` formula `(A x^2 + y^2)/rho_cyl^2` was falling back
to zero, when its limit is `A` — the angular part collapses, `d(rho)^2 + rho^2 d(phi)^2 =
dx^2 + dy^2`, so `h = A * delta` there, and `k = 0` beyond the outermost rod ends makes it
exactly `delta`.  Both now return the limit.  Note that nothing else in the pipeline ever
looks at the axis — training samples `rho >= rho_in`, the Robin conditions sit at `rho_out` —
so an O(1) error there was invisible until a field-by-field export of `h(computed) −
h(exact)` was asked for.  Off the axis every value is unchanged, so no trained number in this
document moves.

The failure mode this exposed is worth recording, because it is silent: **one non-finite
number in a legacy ASCII VTK file stops VisIt from reading every variable that follows it**,
so a ten-field file comes back as a two-field one.  `stationary.vtk` now refuses to write such
a value (it substitutes 0 and reports it) — a guard, not a blanking mechanism.  Current
ranges in `runs/weyl_prod/vtk/solution.vtk`: `lambda_err` in [−1.14e-07, +4.52e-08] (max
1.14e-07, rms 1.53e-08) and `h_err` in [7.2e-09, 8.6e-07].

**The same thing in two dimensions, which is all it needs.**  These configurations are
axisymmetric — the rods sit on the z axis and nothing depends on `phi` — so the half-plane
`(rho_cyl, z)` contains the entire solution, and a colour map of it shows everything the 3-D
file does with the holes and the spheres drawn where they are:

    python -m stationary.plane --outdir runs/weyl_prod --n-rho 200 --n-z 400

writes `plane/plane.png` — four panels: `lambda`, `lambda_err`, `log|h_err|`, and `log R_ab
R^ab` of the **exact** solution — with the rods as black segments on the axis and the two
spheres dashed, plus `plane/plane.json` with the numbers.  The nodes form a shell-conforming
`(r, theta)` grid — geometric in `r`, so both spheres are hit exactly and the cells grow
outwards, every node inside the shell — which is drawn in the `(rho_cyl, z)` half-plane.

Two things worth knowing:

* `--physical-inner` draws the axes in whatever units you name (the same flag and meaning as
  `stationary.vtk`), which is how a run trained in a scaled chart is presented in the standard
  sizes: the runs of §8.9-8.10 train with `rho_out = 1` for the activation range and are drawn
  with `--physical-inner 7.5`, a factor of 750 apart for the rescaled one.  `lambda`,
  `lambda_err` and `h_err` are invariant under that rescaling, so only the axes, the rods and
  the spheres move — the curvature, which has dimension 1/length^4, is converted to match;
* the exact solution's Cartesian components are not smooth *on* the axis — the chart formula
  `(A x^2 + y^2)/rho_cyl^2` is 0/0 there and its second derivatives are numerically meaningless
  within ~1e-3 of it — so `weyl.h_cart` and `weyl.k_of` now treat anything within 1e-12 of the
  rod scale as being on the axis and return the exact limit.  This is invisible to training
  (`rho >= rho_in`) but it is what keeps a curvature map smooth all the way in: before the
  tolerance, the south pole of the grid arrives with `rho_cyl = sin(pi) r = 1.2e-18` instead of
  0 and produced 1e41 where the answer is 1.138e-05.  It refuses to run on a 3-D architecture unless `--force`
is given, since the half-plane would then be a slice rather than the solution, and
`postprocess.sh` runs it as a fifth step, so every axisymmetric run produces it
automatically.  The curvature panel is the one that answers "is this shell a strong-field
test at all?": at `rho_in = 7.5` the exact `R_ab R^ab` peaks at 1.9e-06 against ~0.19 at the
horizon of a mass-1 hole, i.e. 1e-05 of it — which is why the curvature near the inner
boundary looks featureless, and why the runs now in flight move the shell in.

### 8.10 Two black holes of unequal mass (1 and 0.1)

`runs/weyl_unequal` is §8.9's production recipe with the lower hole's rod shortened to a tenth
(`--weyl-half-length-b 0.1`).  Since a rod of length `2m` *is* a black hole of mass `m`, that is
the mass ratio 1 : 0.1, and nothing else about the setup changes: same equations, same
inhomogeneous gauge source, same Robin exponents, same shell — `--weyl` still derives
`rho_in = 7.5`, because the *larger* rod sets the axis extent.  The only new ingredient is
geometric: with unequal masses the coordinate origin is no longer the centre of mass, so the
fields acquire a dipole.

It converged rather better than either symmetric run:

| | 1 : 1 (`weyl_prod`) | 1 : 0.1 (`weyl_unequal`) |
|---|---|---|
| final loss (wall time) | 2.06e-13 (7424 s) | **2.37e-14** (7859 s) |
| `max abs(dh)` over the shell | 6.70e-07 | 3.41e-07 |
| `max abs(dlambda)` | 9.04e-08 | 5.24e-08 |
| imposed gauge residual (max) | 9.5e-06 | 3.08e-07 |
| inner sphere, `max abs(lambda_net − lambda_ref)` | 1.12e-07 | 5.15e-08 |

**The multipole content, which is the point of the exercise.**  Coefficients `a_l0` of `lambda`
on the same sphere `rho = 75`, exact against trained, for both configurations:

| `l` | exact 1 : 1 | trained 1 : 1 | exact 1 : 0.1 | trained 1 : 0.1 |
|---|---|---|---|---|
| 0 | 3.36079916e+00 | 3.36079916e+00 | 3.44243419e+00 | 3.44243418e+00 |
| 1 | 5.55e-17 | −2.26e-12 | −1.017590e-03 | −1.017625e-03 |
| 2 | −3.681397e-05 | −3.692091e-05 | −1.898468e-05 | −1.894362e-05 |
| 3 | 0 (exactly) | −4.09e-08 | −3.941552e-07 | −3.988529e-07 |

Three things to read off it:

* **the mass ratio is visible in the odd multipoles and nowhere else.**  The symmetric pair has
  `l = 1` at 5.6e-17 against a monopole of 3.36, and `l = 3` at exactly zero; the unequal pair
  has `l = 1 = −1.0176e-03` and `l = 3 = −3.94e-07`.  The even multipoles are comparable in
  both (the equal pair's quadrupole is in fact twice as large, its masses sitting further out);
* **each trained run reproduces its own exact solution multipole by multipole**: `l = 0` to
  7.3e-10 and 3.0e-09, the dipole to 3.5e-05, the quadrupole to ~2e-03, and `l = 3` to 1.2e-02 —
  that last one being a coefficient of 4e-07, close to the floor of what 2265 parameters reach;
* **the fitted decay powers are the right ones**: `−0.959, −1.916, −2.895, −3.875` for
  `l = 0,1,2,3`, against the expected `−1,−2,−3,−4` that the total mass sets, versus
  `−0.926, −2.05, −2.846` and noise for the symmetric run — whose `l = 3` is identically zero
  and therefore has no power law to fit at all.

The dipole is also the centre of mass: `D = sum m_i z_i = 1.44` exactly (rod centres at +1.5
and −0.6, masses 1 and 0.1), so `D/M = 1.30909` is where the centre of mass sits relative to
the mid-gap origin.  Extracted at `rho_out` it comes out **1.398367 exact against 1.398415
trained** — 3e-05 relative — the difference from 1.44 being the `O(1/rho)` truncation that
`verify_weyl` removes by extracting at `rho = 1e4` instead, where it gets `D = +1.4397` and
`M = 1.099879` against `1.44` and `1.1` (§7.1).

**Files.**  Same set as §8.9, in `runs/weyl_unequal/`, including `vtk/solution.vtk` with
`lambda_err` first — the error field for a configuration whose λ really does have a dipole —
and `plane/plane.png`, the `(rho_cyl, z)` half-plane, where the dipole is visible as the two
halves differing: `lambda` on the inner sphere is 0.7521097 at `z = +3` against 0.7757249 at
`z = -3`, so the side of the *small* hole is the brighter one (verified on the exact
solution; the trained one differs from it by 5.6e-08, so the same reading holds).

### 8.11 Stronger curvature: moving the inner sphere in (4 and 3.5)

The shells of §8.9–8.10 sit 5.0 from the nearest horizon -- two axis extents -- and are
therefore a *weak-field* test: the exact `R_ab R^ab` at `rho_in = 7.5` peaks at 3.3e-06,
against ~0.19 at the horizon of a mass-1 hole, i.e. 1.7e-05 of it.  That is why the curvature
looks featureless near the inner boundary in the maps, and it is worth fixing, because a
solver that is only ever exercised where the field is nearly flat is not being tested.
`verify_weyl` already passes at `rho_in = 4` and 3.5 (17/17 each, including the `n_quad`
convergence at the sphere and the manufactured loss on the exact solution, 2.2e-29 at
`rho_in = 4`), so the reference is exact there; the open question was the network.

Both runs are the §8.10 configuration (masses 1 and 0.1) and the same recipe -- cold-start
SSBroyden, 3000 iterations, 4096 + 256 points, shell ratio 10 -- trained in a chart scaled so
that `rho_out = 1` (rods at 1/40 and 1/35 of standard size).  That scaling is for the
activation range, and §8.9 measures it to be exactly neutral for the loss at a fixed ratio;
the numbers below are converted back to the **standard sizes**, i.e. rods of half-length 1 and
0.1 and the shells named in the first column.

| shell (standard) | distance to the horizon | `R_ab R^ab` at `rho_in` | `max abs(dh)` | `lambda_err` rms | final loss |
|---|---|---|---|---|---|
| `[7.5, 75]` (§8.10) | 5.0 | 3.28e-06 | 3.48e-07 | 8.29e-09 | 2.37e-14 |
| `[4, 40]` | 1.5 | 5.80e-03 (1800×) | 1.57e-05 (45×) | 4.33e-08 (5×) | 7.13e-13 (30×) |
| `[3.5, 35]` | 1.0 | 5.29e-02 (16000×) | 7.72e-05 (220×) | 4.08e-07 (49×) | 3.06e-12 (129×) |

In words: bringing the inner sphere from 5.0 to 1.0 horizon distances intensifies the
curvature by four orders of magnitude and costs a factor ~200 in the metric error, 3.5e-07 to
7.7e-05.  The solution stays usable throughout -- `lambda` to 4e-07 rms, the *imposed* gauge
condition to 1.3e-05 once Gamma is converted from chart to standard units -- and the losses are
1e-13 and 3e-12, so the optimiser is not what limits this: what grows is the network's
difficulty in resolving a field that varies on the horizon scale.  Both runs stop at the
iteration cap with status 1 and were still improving.

The charts are `[0.1, 1]` with the rods at 1/40 and 1/35 of standard size, so the maps were
drawn with `--physical-inner 4` and `--physical-inner 3.5` respectively.  That flag is what
puts a scaled run's figure into the standard sizes, and it is worth passing explicitly: the
run's own `vtk_physical_inner` defaults to 1, which would draw the axes in a chart where the
inner sphere sits at 1 rather than where the holes actually are.

**Files.**  `runs/weyl_close4/` and `runs/weyl_close35/`, each with the §8.9 set (figures,
`report.txt`, `report.json`) and `plane/plane.png`, all in standard units.

### 8.12 A rotated configuration: the 3-D solver, and a gauge that must rotate with it

The task: take the closest shell of §8.11, rotate it 45° in the z-x plane (about +y), induce
the rotated metric and `lambda` on the inner sphere, solve with the 3-D solver, and compare
with the exact rotated solution.  `runs/weyl_rot45`.

**Rotating the geometry is free; rotating the gauge is not.**  The equations are generally
covariant, so `h -> R h R^T`, `Gamma^i_{jk} -> R^i_a R^j_b R^k_c Gamma^a_{bc}` and `lambda`
unchanged, all evaluated at `R^T x`, is exactly the same solution, and it solves the same
system.  The gauge condition is a statement about a *chart*, so the cylindrical condition
`Gamma^i = (h_rhorho - 1) h^{ij} d_j ln rho` has to be rotated with the rods, to the source
about `n = R z`.  `gauge_source_from_metric(h, axis)` now takes that axis; the generalization
is one line, because only the direction perpendicular to the axis appears — `d(rho_n)^2 +
rho_n^2 d(phi_n)^2` is the flat metric of whichever perpendicular plane it is.

Checked on the exact rotated solution *before any training*, at 45° and shell `[4, 40]`:
`compat` 1.9e-16, `ricci` 1.6e-15, `lam_eq` 7.1e-17 (the rotated fields solve the system); the
**harmonic** residual is 3.0e-02, so the rotated chart is nowhere near harmonic, as expected;
and with the **rotated** cylindrical source the gauge residual is 3.4e-16.  Independently, the
rotated source equals `R·(unrotated source at R^T x)` to 5.8e-17.

**The run.**  Same configuration and recipe as §8.11's closest shell (masses 1 and 0.1,
standard shell `[3.5, 35]`, ratio 10, trained in the chart scaled to `rho_out = 1` with the
rods at 1/35), 45° rotated, 2048 + 256 points, cold-start SSBroyden, checkpoints every 250.
The one forced change is the ansatz: a rotated two-rod configuration has no symmetry left, so
the axisymmetric one cannot represent it and `--weyl` picks the general 3-D `mlp` (2725
parameters, 25 output fields) without being asked.

| | rotated, 3-D (`weyl_rot45`) | unrotated, axisymmetric (`weyl_close35`) |
|---|---|---|
| iterations | 1500 | 3000 |
| final loss (wall time) | 1.75e-04 (58 min) | 3.06e-12 (2 h 4 min) |
| `rms abs(dh)` | 3.63e-03 | — |
| `max abs(dh)` | 7.12e-02 | 7.72e-05 |
| `rms abs(dlambda)` | 2.32e-04 | — |
| `max abs(dlambda)` | 5.19e-03 | 1.76e-06 |

So the 3-D solver does solve the rotated, fully non-symmetric, manufactured problem — with the
rotated gauge condition imposed on the candidate's own metric — but at this budget it lands
two to four orders of magnitude coarser than the axisymmetric run at the same shell.  That is
not a defect of the formulation: it is the cost of the general ansatz, twenty-five fields of
three variables instead of five functions of two.

**A longer run makes it worse, and that is the interesting part.**  Warm-starting from that
solution and running to 8000 iterations (`runs/weyl_rot45_long`, 5 h 10 min) drives the loss
down another factor of 13, to 2.28e-05 -- and every physical error goes *up*:

| | 1500 iterations | 8000 iterations | axisymmetric (`weyl_close35`) |
|---|---|---|---|
| final loss | 1.75e-04 | **2.28e-05** | 3.06e-12 |
| `rms abs(dh)` | 3.63e-03 | 8.26e-03 | — |
| `max abs(dh)` | 7.12e-02 | **3.57e-01** | 7.72e-05 |
| `rms abs(dlambda)` | 2.32e-04 | 4.31e-03 | — |
| `max abs(dlambda)` | 5.19e-03 | 6.44e-02 | 1.76e-06 |
| `max abs(res_ricci)` / `max abs(res_lam_eq)` | 15.6 / 46.9 | **242 / 3375** | — |

The loss is a **mean square** over 2048 points, so it barely notices a spike: the optimiser is
free to buy a smaller average by concentrating the residual on a few points, and the residual
maxima say exactly that — `lam_eq` reaching 3375 while its mean keeps falling.  Two
consequences worth carrying forward.  First, for the rotated 3-D problem the budget was never
the limit: the loss was decelerating towards a floor (~1.02x per block at the end, against the
1.2x I extrapolated from the first 400 iterations, so the extrapolation was wrong), and more
iterations of the same mean-square objective make the solution *worse* in the max norm, not
better.  Second, the fix is not more iterations but a loss that sees the spikes — more
collocation points, so that the mean samples them, or a pointwise weighting of the residual.
That is the natural next experiment here, and it is a statement about the objective rather
than about the rotated configuration, which the exact solution satisfies to 1e-15 either way.

**It was the objective.**  The same run on the hub's GPU, collocation set quadrupled to 8192
and a 20000-iteration cap, stopped on the plateau rule at 12165 iterations (141 min, loss
6.93e-08) -- and this time the errors came down with the loss:

| | 1500 it, 2048 pts | 8000 it, 2048 pts | 12165 it, **8192 pts** (hub) | axisymmetric |
|---|---|---|---|---|
| final loss | 1.75e-04 | 2.28e-05 | 6.93e-08 | 3.06e-12 |
| `max abs(dh)` | 7.12e-02 | 3.57e-01 | **1.13e-03** | 7.72e-05 |
| `rms abs(dh)` | 3.63e-03 | 8.26e-03 | 7.60e-05 | — |
| `max abs(dlambda)` | 5.19e-03 | 6.44e-02 | **1.04e-04** | 1.76e-06 |
| `rms abs(dlambda)` | 2.32e-04 | 4.31e-03 | 3.77e-05 | — |

Four times the collocation points turned a run that was getting worse with every iteration into
one within a factor ~15 of the axisymmetric solve at the same shell -- 1.13e-03 against
7.72e-05, where before it was a factor 4600 out.  The loss fell 2530x while `max abs(dh)` fell
63x: not one-to-one, since the loss is a mean square of rho-scaled residuals and this is a max
of field differences, but unambiguous in direction, and the plateau stop says the objective now
bottoms out instead of buying a smaller average with a worse solution.  `max abs(dGamma)`
remains the worst quantity (7.2e-02 in chart units, 2.1e-03 in the standard sizes), which is
what one expects of the derivative field.

Two lessons to keep: a mean-square loss needs enough points that the mean actually samples the
spikes, and a plateau in the loss is not evidence of convergence until the errors are checked
against it.  Nothing about the rotated configuration changed -- its exact solution still
satisfies the system to 1e-15 with the rotated gauge source, and `runs/weyl_rot45_hub` is now
the reference rotated 3-D solve.

**These runs are complete as they stand, and this is the point to be clear about.**  The outer
boundary is *not* asking the network to decay.  With `robin_source` on -- which `--weyl` sets,
and which every run of §8.9-8.12 therefore has -- the condition is

    Robin(field_net) = Robin(field_exact)      for h, Gamma and lambda,

the exact operator evaluated on the exact solution, with the same `robin_exps` and the same
order.  So the boundary data are exact at whatever radius the shell ends, the loss has a genuine
zero at the exact solution, and nothing further needs adding to the formulation: not a larger
region, not an asymptotic tail, not the source "put on" the condition.  Each run's own report
shows it working -- `outer_h` and `outer_lam` at the 1e-11 level, and `lambda(rho_out)` matching
the exact value to five decimals even though that sphere sits where `lambda - 1 = -6.3e-02`
rather than in the tail.  The two experiments HUB.md section 15 describes are about the *other*
case, where the boundary values are not known from an exact solution, and are not prerequisites
for anything here.  The inner data, the Robin source and the gauge source are all
exact here (they come from the rotated reference), so what is being measured is purely the
network's ability to represent a genuinely three-dimensional field.

**Files.**  `runs/weyl_rot45/`: figures and `report.txt` as usual, `vtk/solution.vtk` on the
shell-conforming grid in standard units (`--physical-inner 3.5`), and `plane/plane.png` from
`--force` — the half-plane is a *slice* of this solution and not the whole of it, which is the
one thing the rotated case changes about how these runs are best looked at.

## 9. Running on a JupyterHub / GPU machine

The hub workflow has its own document: **`HUB.md`** (setup, `run_hub.sh`,
checkpointing/resume, monitoring, gotchas). `run_hub.sh` is the single entry point
there -- use it rather than launching `python -m stationary.train` by hand, because it
detaches the job (`setsid`+`nohup`), keeps outputs on `$HOME`, checkpoints every 500
steps and writes a `resume.sh`. A run started from a notebook cell or a plain terminal
dies with the server; `./run_hub.sh ...` does not.

Two things about *this* project that matter on the hub:

* **Training is float32.** `stationary/train.py` does not enable x64, so every number
  under `runs/` was produced in float32 and the smallest residual it can represent is
  ~1e-7 rms. Setting `JAX_ENABLE_X64=1` changes the optimisation trajectory and makes
  the existing results irreproducible (and costs ~2x throughput on GPU); `run_hub.sh`
  warns about it. The verification suite (`tests/`, `verify_exact_solution.py`) and the
  post-processing modules (`evaluate.py`, `invariants.py`, `multipoles.py`) *do* enable
  x64 -- that is deliberate: train in float32, verify and analyse in float64.
* **Boundary-condition and residual numbers quoted in this README are mean squares**,
  as they come out of the loss. Divide by the number of components and take a square
  root for the rms: a mean square of 1e-14 is an rms of 1e-7, i.e. the float32 floor,
  *not* a statement that the boundary data are satisfied to 1e-14.

The two production runs of this project (the spherical validation control and the
S1 = 0.1 dipole) are written out with their full flag lists in `HUB.md` §7.

### 9.1 CPU timings on the local Macs (`bench_machine.sh`, 2026-11-08)

`bash bench_machine.sh` (from `Stationary/`) runs the recipe's axisymmetric quadrupole
(ab_none: width 20, depth 6, 16384 + 1024 + 1024 points redrawn every 500, float64, seed 0)
for Adam 1000 and then SSBroyden/strong Wolfe 1000, on the CPU, compiling from an empty
JAX cache; `SMOKE=1` checks the flags in about a minute. Nothing else heavy was running.

| machine | chip (P+E cores) | Adam 1000 | SSBroyden 1000 | total |
|---|---|---|---|---|
| Mac mini | Apple M6 (2P+4E) | 292 s | 411 s | 703 s (11.7 min) |
| MacBook Air | Apple M2 (4P+4E) | 774 s | 1132 s | 1906 s (31.8 min) |

The mini is 2.7 times faster in both stages. The final losses differ (Adam 24.0 vs 20.3,
SSBroyden 6.0e-4 vs 4.7e-4) although the smoke runs agree to all digits: over 1000 steps the
trajectories diverge from round-off. Both machines run jax 0.11.1, so the cause is the
hardware: XLA compiles for the host CPU (the M6 has instructions the M2 lacks) and splits the
reductions by core count, which changes the order of floating-point sums. The iteration counts are the same, so the
times compare the same work up to the line-search evaluations in the SSBroyden stage.

## 10. Invalidated results (removed)

Two completed runs, `n1_control` and `n3_order4`, were **void and have been deleted** from
`runs/`. They were produced with the gradient-norm reweighting applied to *all* loss
groups, including the boundary terms. Since that rule sets `w ~ 1/||d term/d theta||`, the
**most violated constraint receives the smallest weight**: in that control run the outer
Robin weight decayed 17.7 -> 12.5 -> 8.84 -> 6.25 over the last rewrites while the inner
weight grew 81 -> 229. The only term enforcing `lambda -> 1` was therefore silenced,
`lambda` stayed at its inner value 1/3 all the way out (mean lambda at rho = 100: 0.3365
instead of the required 0.9885) and the solution drifted onto the trivial branch
(lambda ~ const, nearly flat metric, max|dh| = 0.42).

The reweighting now touches the interior equation groups only -- three for the metric-only
schemes, four for the first-order ones (`losses.equation_keys`) -- and the boundary weights
stay at `w_inner`/`w_outer`. Verified on a 400-step control run: the outer Robin mean square
falls 1.56e+03 -> 4.57e-02 -> 2.36e-04 while its weight is held at 100, and the 23 tests pass.

Runs affected: anything started before this fix **with `--reweight-every > 0`**.
`m1_sym`, `m1_3d`, `m2R3_symhybrid` and `m2R4_realrobin` used the same old rule, but there
the BC-first ramp satisfied the boundary data *before* the first rewrite, so their BC
weights grew rather than decayed and their results stand. Everything else that was
exploratory (scaler sweeps, schedule comparisons, regression probes, smoke tests) has also
been deleted; `runs/` now holds only the seven runs the documentation refers to.

### 10.1 Status of the dipole run

`runs/n2_dipole` (S1 = 0.1, independent-Gamma ansatz, order-2 Robin) is kept because the
chart-independent analysis in §8.6 uses it, but it is **not converged**: the interior
residuals sit at ~1e-2 and lambda reaches only 0.66 at rho = 100 instead of ~1. It has to
be re-run with the corrected reweighting (and, for the quadrupole, with `--robin-orders
h=4,lam=4`), which is what the hub runs in `HUB.md` §7 are for. Its residual diagnostics
are quoted in §8.6 and its timing in `HUB.md` §6; its figures should not be read as
physics.

## 11. Gauge-invariant geometry (`stationary.geometry_invariants`)

The harmonic gauge leaves the freedom of harmonic diffeomorphisms, so the *components* of `h`
and `lambda` are not comparable between two runs (this is why `invariants.py` reads `r_a`,
`lambda` and `R` instead, §8.6).  `geometry_invariants.py` extends that idea to the whole
curvature: given any `(h, lambda)` — a trained network or an exact asset — it returns the
scalars, the algebraic type and the global charges.  It is **additive**: nothing in training
imports it.

### 11.1 Two completions of the same `(h, lambda)`, and which one is the black hole

The residual system reads, in 4-d, as static Einstein + a massless scalar field (§1):
`g = -dt^2 + h`, `phi = log lambda`.  But the *same* pair also determines a static **vacuum**
space-time,

    g = -lambda dt^2 + lambda^-1 h ,

which is what the Weyl family is (`lambda = e^{2U}`, so this is `-e^{2U}dt^2 + e^{-2U}h`).  The
module parametrises both as `g = -lambda^a dt^2 + lambda^-a h` and takes
`reading="vacuum"` (a = 1, the default) or `reading="scalar"` (a = 0).  **Both are exact
solutions of their own equations whenever `(h, lambda)` solves the residual system**, so both
are legitimate; they are different space-times built from the same data.

What the vacuum reading says about the two assets (asserted in
`tests/test_geometry_invariants.py`, not assumed):

| | spherical asset `exact.exact_fields(R0, k)` | Weyl two-rod asset |
|---|---|---|
| space-time | **Schwarzschild, mass `M = R0`**, harmonic (de Donder) coordinates | **Israel-Khan vacuum**, total mass 1.1 |
| areal radius | `r_a = rho + R0` (**not** `sqrt(rho^2-R0^2)`, which is the scalar reading) | `r_a = rho/sqrt(lambda)` |
| lapse | `lambda = 1 - 2M/r_a` exactly | `lambda -> 1 - 2.2/rho` |
| Kretschmann | `48 M^2/r_a^6` to 1e-16 | — |
| tidal eigenvalues `E` | `(-2, 1, 1) M/r_a^3` | — |
| `|psi_2|` | `M/r_a^3` | — |
| speciality index | `S = 1` (type **D**) | `S != 1` (type **I**) |
| Hawking mass | `= M` | `-> 1.1` |

The `sqrt(rho^2 - R0^2)` of §2 is therefore the areal radius of the *spatial* metric `h`
(scalar reading) while the physical black-hole areal radius is `rho + R0`.  Both statements
are in the code and both are right; mixing them up is the trap this section exists to close.

Because both assets are static, the **Pontryagin density** `C_abcd *C^abcd` and the magnetic
part `H_ab` of the Weyl tensor vanish identically.  Those two are the gauge-invariant
certificate of staticity, and they are also the regression baseline for the rotating
extension: a non-zero value there will be a genuine frame-dragging signal, not a bug.

In the scalar reading the same solution satisfies `R_ij = (1/2) phi_i phi_j`, so the spatial
Ricci tensor is **rank one** with eigenvalue `R`.  Hence

    rank1_defect  =  R_ij R^ij - R^2          (zero exactly on a solution)
    K3            =  R_abcd R^abcd = 4 R_ij R^ij - R^2 = 3 R^2   (the 3-d identity)

`rank1_defect` is the sharpest single-number test of the residual system that post-processing
can make, and it needs **no reference solution** — which is what makes it useful for the
hub runs.

### 11.2 What is computed

| group | quantities |
|---|---|
| curvature | `R`, `R_ab R^ab`, `R_abcd R^abcd`, `C_abcd C^abcd`, `C_abcd *C^abcd` |
| algebra | electric/magnetic parts of the Weyl tensor for the static observer, their eigenvalues (the tidal field), `psi_0..psi_4`, `I`, `J`, `S = 27 J^2/I^3`, coarse Petrov type |
| slice | `R_ij`, its eigenvalues, `R_ij R^ij`, `rank1_defect`, `K3`, the Cotton norm (0 for a conformally flat slice, and the spherical slice is) |
| global | area and areal radius of a coordinate sphere, its mean curvature, and the Hawking mass `m_H = sqrt(A/16 pi) [1 - (1/16 pi) oint k^2 dA]` (0 in flat space, `M` for Schwarzschild, `-> 1.1` for Israel-Khan); `hawking_profile` gives the whole profile `m_H(r)` and `hawking_mass_field` puts it on a grid.  `m_lapse = r_a (1 - lambda)/2` is the same mass read off the lapse instead of the slice's mean curvature.  The mu integral is Gauss-Legendre: exact to round-off at 6 x 4 nodes (the midpoint rule was 0.2% high at 10 x 6, bigger than the errors being measured) |

### 11.3 Using it

    from stationary import exact, geometry_invariants as gi
    f = exact.exact_fields(1.0, 1.0)                     # M = 1 harmonic Schwarzschild
    h, lam = (lambda x: f(x).h), (lambda x: f(x).lam)
    gi.curvature_at(h, lam, jnp.array([1.5, 0.0, 0.0]), "vacuum")["K"]     # 0.196608
    gi.sphere_geometry(h, lam, 3.0, "vacuum")["hawking_mass"]             # 1.0
    gi.hawking_profile(h, lam, [2.0, 5.0, 20.0], "vacuum")["m_h"]         # 1.0, 1.0, 1.0

For a trained run, pass the network's fields the same way (`train.make_model` /
`model.point_fields`, as `evaluate.py` does).  `geometry_report(h, lam, reference, rho_lo,
rho_hi)` reduces all of it to robust numbers over a Fibonacci set of directions and radii
(medians and maxima, with the points where the chart is unusable dropped), and
`format_geometry(out)` renders them.  **`stationary.report` already prints that block**, so
it is in every `report.txt` that `postprocess.sh` writes at the end of a run:

    GEOMETRY (gauge-invariant scalars, README section 11)
        reading vacuum: 24 of 24 sample points off the axis
        vacuum defect |R_ab|/sqrt|K|  median 9.386e-04   max 1.095e-03      (0 for exact vacuum)
        rank-one defect / R^2       median 6.954e-02                  (0 for a solution)
        eigenvalue defect / |R|     median 3.805e-02                  (0 same; needs lambda too)
        Pontryagin |C.C~| max       3.416e-16                        (0: static)
        speciality |S-1| median     5.096e-07   type D at 100% of the points
        Kretschmann vs reference    median 3.968e-04   max 2.360e-03   (gauge invariant error)
             rho    m_Hawking    r_areal    M_lapse     m_H(ref)   r_a(ref)
          0.5500  3.15223e-02    0.58208    0.03145  3.15095e-02    0.58206
          0.9550  3.14919e-02    0.98683    0.03146  3.14710e-02    0.98679
        inner sphere at rho = 0.1: r_areal = 0.09825 scalar reading, 0.13556 vacuum reading

(that is `runs/weyl_rot45_hub`; the last line exists because the CONFIG block's
`inner_radius` is the *scalar* reading's sphere, a different number from the vacuum reading's
at the same `rho`).  The two defect lines are the residual system's own identities and need
**no reference solution**, which is what makes them usable on the hub; the Kretschmann line is
the only gauge-invariant error in the report.  The discrimination is real: the same block on
the barely-trained `runs/_smoke` gives 5.5 and 0.45 for the two defects and 9.2e-02 for the
Kretschmann error, against 7.0e-02 / 3.8e-02 / 4.0e-04 above.

The block is kept deliberately coarse (24 points, a 10 x 6 sphere quadrature, the reference
compared every third point and built with `n_quad=64` instead of the run's 400) so that it adds
about a minute to a report: `h_cart` carries its quadrature *inside* the metric, so a
twice-differentiated reference evaluation costs `n_quad` times a cheap one, and the first
version of this block took four minutes on its own.  For precise numbers call
`geometry_report` directly with the run's own reference and a finer grid.


### 11.4 What the production geometry is

For the quadrupole production runs (`R0 = 1/(100 sqrt3) = 5.7735e-03`, `rho_in = 0.01`) the
vacuum reading gives `M = R0 = 5.7735e-03`, a horizon at `r_a = 2M = 0.011547`, and an inner
sphere at `r_a = rho_in + R0 = 0.015773`.  **The inner boundary of every production run sits at
1.37 horizon radii**: these are near-horizon solves, not far-field ones, which is worth
remembering when reading their residuals and when choosing a Robin order.

Applied to the completed rotated run `runs/weyl_rot45_hub` (HUB.md section 12), at three
points of its chart: the trained metric is Ricci-flat in the vacuum reading to
`|R_ab| ~ 1e-3 .. 1e-4` where `K ~ 5 .. 17` (i.e. ~1e-4 relative), its Pontryagin density is
`~1e-18` -- the staticity certificate holds numerically, not just formally -- its Kretschmann
scalar agrees with the exact rotated Weyl solution to `1e-3 .. 2e-4` relative, and its Hawking
mass profile agrees with the exact one to `~1e-6` (3.157146e-02 against 3.157578e-02 at
rho = 0.3, 3.149276e-02 against 3.146875e-02 at rho = 1.0).  Note that the rods of that run sit
at 1/35 of their standard size, so its chart is in the weak field: the speciality index there
is 1 to five decimals, and the type-I content appears only closer to the sources (S = 0.69 at
(0.5, 0, 0) on the standard-size pair).

### 11.5 In the VTK export, and what the axis does

`stationary.vtk` now writes the geometry next to `lambda` and `lambda_err`:
`kretschmann`, `weyl_c2`, `pontryagin`, `ricci_abs`, `speciality_dev` and `petrov_D`, so a 3-D
picture in VisIt can be coloured by any of them (`--no-invariants` skips the extra
second-derivative pass, `--lambda-only` the residuals too).  One field is worth reading first:
`ricci_abs` is zero for an exact vacuum solution, so it is the map of where the run is still
wrong, and `petrov_D` outlines the region that is Schwarzschild-like in the algebraic sense.

**The symmetry axis is the one place these maps cannot be trusted, and that is a property of
the solutions, not of the diagnostic.**  The Cartesian components of an axisymmetric metric are
not smooth across the axis (their second derivatives carry `1/rho_cyl^2`), so a network, which
*is* a smooth function of `(x,y,z)`, can only reproduce the solution there by developing steep
behaviour -- measured on `runs/weyl_rot45_hub`: `K = 3.7e+04` at `rho_axis = 0.05` but
`2.9e+08` exactly on the axis, against a true value that is finite and smooth.  The export
therefore evaluates nodes within `1e-2 rho_in` of the run's axis at that distance instead (the
limit from the side, error `O((rho_min/scale)^2)`), and prints both the max `|K|` and the
off-axis max so the two are never confused.  A cylindrical-chart evaluator exists
(`geometry_invariants.curvature_at_axisym`) and is exact off the axis, but for a network it is
*worse* near it -- it puts the `1/rho^2` machinery on top of fields that are already smooth --
so it is kept for chart-native metrics, not used here.

**The Hawking mass is a check that uses no curvature at all.**  `hawking_mass` is now a field
in the VTK export too (the profile interpolated onto the nodes, 12 sphere integrals), and the
report prints it as a profile with the mass the configuration *must* have beside it:

    Hawking mass profile  (m_H flat at the total mass = the source is inside; ...
         rho    m_Hawking    r_areal    M_lapse       m_H(ref)
      0.5500  3.14329e-02    0.58205    0.03145
      0.7750  3.14401e-02    0.80689    0.03145
      0.9550  3.14476e-02    0.98681    0.03146    3.14269e-02
    expected mass 0.03142857 (sum of the rod masses): m_H +0.061%, m_lapse +0.095%   exact solution 0.03142693 (-0.005%)

so the run's mass is right to 6e-4 while its Kretschmann is 4e-4 off -- two independent
errors -- and the exact solution sits at -0.005%, which is the strut/interaction energy of
Israel-Khan (it holds its holes apart with a conical strut) and the truncation of the box.

**The figures are one command:**

    python -m stationary.geometry_figures --outdir runs/<name>

writes `geometry_slice.png` (six panels: `K_net`, `K_exact`, the gauge-invariant error
`|K_net/K_exact - 1|`, the vacuum defect, the speciality, the Pontryagin density, with the two
horizon rods marked and their exact `A = 16 pi m^2` and `kappa = 1/(4m)` in the title) and
`hawking_profile.png` (`m_H` of the network and of the exact solution against the sum of the rod
masses, `m_lapse`, and the relative deviations).

Three things about how the slice is computed, all of them borrowed from `plane.py` -- which had
already solved the same problem for its own panels:

  * the grid is the **shell-conforming polar** one (`half_plane`): geometric radial levels so
    both spheres are hit exactly and the inner sphere -- where the field varies fastest -- is
    resolved, uniform theta, every node inside the shell, nothing to mask.  A uniform rectangle
    in `(rho_cyl, z)` puts almost all its nodes in the far field and leaves the inner sphere a
    handful of cells;
  * **both panels are chart fields about the run's own axis**, contracted in an **orthonormal
    frame**.  The exact solution's chart metric is written analytically
    (`h = diag(e^{2k}, rho^2, e^{2k})`, `lambda = e^{2U}`), and the network's goes through the
    same change of coordinates, azimuth included (`cylindrical_metric`).  This is the device
    `weyl.curvature_invariant` uses for the exact `R_ab R^ab`, applied to the whole curvature:
    in the chart the components are smooth where the Cartesian ones have direction-dependent
    second derivatives, and in an orthonormal frame a four-index contraction does not have to
    cancel `1/rho^4` factors.  The two frames are the same scalars -- verified to 1e-8 where
    both are usable and to 12 digits on a Cartesian metric -- so `frame="orthonormal"` changes
    nothing analytically and everything numerically;
  * `rho` is **floored at `0.1 rho_in`**, moving along the same sphere.  Below about `1e-3` of
    the rod scale the chart's Christoffel symbols lose precision to their own `1/rho^2` -- a
    loss that happens *before* any frame change can help, so no frame fixes it -- and the floored
    column is the limit from there (good to ~1%).  No node is ever evaluated exactly on the axis.

Still to do in the geometry layer: Geroch-Hansen multipoles (the rod is a
degenerate surface in these coordinates, so it needs its own treatment), Geroch-Hansen
multipoles, geodesic observables (ISCO, photon ring, epicyclic frequencies), a `geometry.json`
next to the run and the half-plane curvature panel of `plane.py`.  `ROTATING_PLAN.md` §P2
tracks this.

## Radial-derivative terms

`--pde-radial` adds the radial derivative of each equation group's residual to the
loss, with the group's own weight.  Implemented and off by default; the design, the
cost and how to judge it are in [RADIAL_DERIVATIVES.md](RADIAL_DERIVATIVES.md).

"""Axisymmetric twin of sing_1d.py: one puncture on the z axis, the network a function of (t, rho, z). (2026-12-10)

Why: the step from the radial problem towards a head-on collision. A head-on collision of non-spinning holes is
axisymmetric and has no twist, so its 22 CCZ4 fields are 16 functions of (t, rho, z). This script trains those 16
functions for ONE hole, where the answer is known (the radial solution, reference_1d/), with the ansatz, the loss, the
point distribution and the optimiser of the 1D base run. It is the check of the machinery before two holes.

What is the same as sing_1d.py (its base flags are accepted unchanged):
  the template B of the single hole (the table of the 1D solution, blended to flat space by W(r)), the exact core
  r < r_in where the network is switched off (rho(r) = 0), chi and alpha multiplicative, the hard initial condition,
  Theta = 0 and Ghat = Gamma~(gt) (--zero_z), the 3D residual of the baseline (EEccz4_BH_puncture.py's
  _ccz4_residual_one) by autodiff, the per-point weights (--res_rin, --con_r0), the windows, the SSBroyden/Wolfe
  optimiser with --keep_H / --keep_best / --chunks, the radial distribution of the points, the two settings.

What is new:
  1. The network is N(t, r, z) -> 16, r = |x - c| the distance to the puncture c = (0, 0, z_c). (r, z) are smooth
     axisymmetric functions away from the puncture and rho^2 = r^2 - (z - z_c)^2, so every smooth axisymmetric
     function is a smooth function of them; no condition has to be imposed on the axis. With the z weights at zero
     the network is the 1D one.
  2. The 16 functions, with n = (x - c)/r and zh the unit vector along z:
        gt = a delta + b nn + e1 (n zh + zh n) + f1 zh zh,   At = c delta + d nn + e2 (n zh + zh n) + f2 zh zh,
        Ghat = g n + h1 zh,   beta = B n + h2 zh,   chi, Khat, Theta, alpha.
     The first ten are the radial functions of sing_1d.py; the six extra ones (e1, f1, e2, f2, h1, h2) vanish for a
     spherical solution. {delta, nn, n zh + zh n, zh zh} spans the twist-free axisymmetric symmetric tensors away
     from the puncture, and the network acts only outside the core. Composition: u = lift(B + rho N[:10] + h) +
     rho N[10:] (the six extra terms), times (t - t0)/(t1 - t0) in window 0.
  3. --zero_z: Ghat^i = -(1/sqrt g) d_j(sqrt g gt^ij) by autodiff of the 3D metric (the 1D code uses the radial formula).
  4. Points: r from the same clouds as sing_1d.py (radii()), cos(theta) uniform in (-1, 1), at (t, r sin, 0, z_c + r cos):
     the half-plane y = 0, x >= 0 with the 3D measure. The same point counts as the 1D run of the same settings.
  5. The outer condition (Sommerfeld at |x| = R) and the hand-off between windows act on the 22 Cartesian fields
     (the 1D code: on the 10 radial functions), so these two terms are normalised differently from the 1D ones.
  6. Report at the end of every window: the ten radial functions read off along five rays (theta = 0, 45, 90, 135,
     180 degrees) against the 1D reference, the Misner-Sharp mass along each ray, and the non-spherical parts.

Controls and checks:
  --spherical      the 1D ansatz on the half-plane points (no z input, no extra functions): separates the effect of the
                   angular points from the effect of the extra freedom.
  --theta_fixed D  all points at one polar angle (90: the points of sing_1d.py, same keys; the Einstein, gauge and
                   end terms before training then equal sing_1d.py's).
  --self_check     no training: axisymmetry of the residual under a rotation about z, sphericity of the --spherical
                   ansatz, regularity on the axis, the initial condition.
  --z_c            the puncture off the origin (the outer sphere stays centred at the origin).

Two holes (--d SEP, 2026-12-11): two punctures of the table's mass at rest at z = +SEP/2 and z = -SEP/2.
  Initial data: Brill-Lindquist, psi = 1 + sum m/(2 r_i), alpha = 1/psi (exact, by the hard initial condition).
  Template: the two single-hole templates superposed (bg22): additive fields summed, psi = chi^(-1/4) and 1/alpha
  summed. It is NOT a solution for t > 0: next to hole 1 the other hole adds the nearly uniform m/(2 SEP) to psi,
  which rescales hole 1 (its mass, its coordinates and its gauge) at that order; the network has to correct it.
  Network: N(t, r_1, r_2, z) -> 16; tensors in {delta, n1n1, n2n2, zh zh}, vectors in {n1, n2} (fields_raw2).
  rho = rho(r_1) rho(r_2): the network is off inside both cores; --open_core lets it act down to the core edges.
  Points: every second point belongs to the second hole (same clouds about each; the totals are the settings').
  Per-point weights: r = the distance to the nearest puncture.
  Report: the ten functions about each hole along the rays minus the 1D reference of ONE hole (a difference from
  an isolated hole, not an error), and grid_wNNN.npz: fields, loss summand, residual rows and the division-free
  constraints on |z| < 8, rho < 8 at the middle and the end of the window (tools/plot_ax_two.py).

    JAX_ENABLE_X64=1 ../Stationary/.venv/bin/python sing_ax.py --out runs/ax_test --settings mini --N_window 1 \
        --tfinal 0.25 --hard_ic --zero_z --w_constraint 0 --res_rin 0.1 --keep_best --r_c 1 --w_power 2 --hidden 60 \
        --con_r0 1 --con_q 2 --template_file reference_1d/sing_bl_m0.5_dense_r3_t8.npz --r_in 0.225 --r_in_shift \
        --inner_hw 0.15 --keep_H
"""
import argparse
import csv
import os
import json
import pickle
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, HERE)
from load_defs import load
import sing_template as stpl
import adm_constraints as admc

REF = os.path.join(HERE, "reference_1d")
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--template_file", default=None)
ap.add_argument("--tpl_tdeg", type=int, default=3, help="as sing_1d.py: 3 = cubic spline in t; 5 = Lagrange of degree 5")
ap.add_argument("--r_c", type=float, default=0.2)
ap.add_argument("--w_power", type=float, default=4.0, help="W = exp(-(r/r_c)^w_power)")
ap.add_argument("--rho_power", type=float, default=2.0)
ap.add_argument("--x_scale", type=float, default=24.0, help="the network sees r / x_scale and z / x_scale")
ap.add_argument("--hard_ic", action="store_true", help="required (the base ansatz)")
ap.add_argument("--hidden", type=int, default=40)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--tfinal", type=float, default=0.5)
ap.add_argument("--N_window", type=int, default=2)
ap.add_argument("--settings", choices=["auto", "mini", "cluster"], default="auto",
                help="the point counts of sing_1d.py's two settings (mini 2000/250/400, cluster 20000/5000/8000)")
ap.add_argument("--n_int", type=int, default=None)
ap.add_argument("--n_end", type=int, default=None)
ap.add_argument("--n_ic", type=int, default=None)
ap.add_argument("--n_held", type=int, default=2000)
ap.add_argument("--n_uniform", type=int, default=0,
                help="this many MORE interior points per training draw, uniform in the volume of the ball r < R (and "
                     "in the window's time), on top of --n_int's clouds: more points far out (2026-12-27; the held "
                     "points keep the clouds' distribution, so held losses compare with runs without it)")
ap.add_argument("--n_plane", type=int, default=0,
                help="this many MORE interior points per training draw, uniform in r between --plane_r0 and R and "
                     "uniform in the ANGLE theta (and in the window's time): the axis is covered as the equator, and "
                     "the points do not pile up at the outer sphere (2026-12-27; cos(theta) uniform puts about one "
                     "point per draw near the axis at r = 6). The held points are not changed")
ap.add_argument("--plane_r0", type=float, default=4.0)
ap.add_argument("--th_uniform_frac", type=float, default=0.0,
                help="this share of the points of every cloud, of the open part, of --n_uniform, of the end and "
                     "hand-off slices and of the outer sphere is drawn with the angle theta uniform in (0, pi) "
                     "instead of cos(theta) uniform: with cos(theta) uniform the points per unit of area of the "
                     "meridian plane go as sin(theta) and the axis is hardly sampled at any radius (27 Dec 2026: "
                     "points within 10 degrees of the axis / within 10 degrees of the equator 0.09; 0.44 with 0.5). "
                     "The held points are drawn the same way. 0: the points of the runs before it, bit for bit")
ap.add_argument("--held_full", action="store_true",
                help="the held set of a window has the size and the distribution of a training draw (--n_int, "
                     "--n_end, --n_ic, with --n_uniform and --n_plane), not --n_held interior points: a held loss as "
                     "reliable as the training loss, for --stop_at_window / --stop_held. Drawn once per window with "
                     "its own key and never trained on, as before")
ap.add_argument("--stop_at_window", type=int, default=None,
                help="the window rule of 27 Dec 2026: window K (and those before it) trains its --iters iterations; "
                     "every later window ends at the first check (every --n_change) where its held loss is at or "
                     "below the held loss window K ended with (with --keep_best its lowest), or at --iters. A run "
                     "is as accurate as its worst window: below the first window's loss nothing is gained. The "
                     "value is read from history.csv, so a --resume keeps it")
ap.add_argument("--stop_held", type=float, default=None,
                help="as --stop_at_window with the value given: every window ends at the first check with the held "
                     "loss at or below it, or at --iters (for a run that continues another, --merge_from: the "
                     "parent's first-window loss)")
ap.add_argument("--inner_frac", type=float, default=0.125)
ap.add_argument("--inner_sigma", type=float, default=0.05)
ap.add_argument("--inner_hw", type=float, default=0.0, help="inner cloud: half-Gaussian of this width from the core edge")
ap.add_argument("--core_frac", type=float, default=0.375)
ap.add_argument("--core_sigma", type=float, default=0.5)
ap.add_argument("--focus_frac", type=float, default=0.25)
ap.add_argument("--focus_sigma", type=float, default=2.0)
ap.add_argument("--r_in", type=float, default=0.0, help="exact core: the network is off inside this distance to the puncture")
ap.add_argument("--r_in_shift", action="store_true", help="rho = sh^p/(sh^p + r_c^p), sh = max(r - r_in, 0)")
ap.add_argument("--r_min", type=float, default=0.0, help="no points inside (default: --r_in)")
ap.add_argument("--chunks", type=int, default=None, help="default: mini 1, cluster 4")
ap.add_argument("--tiles", type=int, default=1,
                help="2026-12-23: the loss and its gradient on this many GPU devices at once (the tiles of an Intel Max "
                     "card: a Clementina job with one card sees two), 1 / K of every point set on each, one Python "
                     "thread per device, the results averaged; the optimiser and its inverse Hessian stay on the first "
                     "device. Needs --chunks 1 and point counts divisible by K. On the Intel plugin every point set of "
                     "a device must keep a row count it has matrix-product kernels for: the cluster counts 20000 / "
                     "5000 / 8000 / 2500 work, 1250 rows do not - so two tiles go with twice the points (a second "
                     "stage). Not a setting: the same run may continue on any number of devices")
ap.add_argument("--iters", type=int, default=None,
                help="iterations per window. No default: a new run must give it, an existing one (a --resume, an "
                     "evaluation) takes its own from settings.json when the flag is absent (it was 4000 until 26 Dec 2026, a value for quick checks that "
                     "slipped into runs: every run with 4000 iterations per window is void). Set it at about where the "
                     "held loss reaches its plateau for this kind of run, measured on an earlier history (width 60, "
                     "cluster settings: two holes, first stage 14000; single hole, first stage 10000; second stage "
                     "over two holes 6000; second stage over the single hole: no plateau by 16000)")
ap.add_argument("--iters_change", action="store_true",
                help="at a --resume: accept an --iters other than the run's (the cap at the plateau was measured "
                     "after the run started). The windows already trained keep theirs; settings.json records in "
                     "iters_history the first window of each value. A checkpoint inside a window that was written "
                     "under the old value is not used: that window starts again. Without this flag a change of "
                     "--iters is refused like any other change of settings")
ap.add_argument("--n_change", type=int, default=250)
ap.add_argument("--keep_best", action="store_true")
ap.add_argument("--ew_algebra", action="store_true",
                help="the small tensor algebra of the residual without library calls (the same numbers to rounding; "
                     "not a setting): every jnp.einsum as an elementwise product and a sum instead of matrix "
                     "products, jnp.linalg.inv / det of matrices up to 4 x 4 by cofactors instead of an LU "
                     "factorisation. For the Intel oneAPI backend of Clementina (its oneDNN lacks kernels for some "
                     "float64 products of the gradient; the LU's gradient sorts and solves one matrix at a time "
                     "there); use with --chunks 1")
ap.add_argument("--ckpt_every", type=int, default=0,
                help="save the state of the window in training every this many iterations (a multiple of --n_change; 0 = "
                     "never): parameters, random key, the best held point of --keep_best and the inverse Hessian of "
                     "--keep_H, in --out/ckpt.pkl and ckpt_H_<it>.npy. --resume continues the window from there (the same "
                     "points and matrix as the uninterrupted run) and removes from history.csv the rows of the lost part. "
                     "Not a setting: it may be given or changed at any resume. Why (2026-12-22): the hub stops its server "
                     "every 12 h and a window of 16000 iterations takes 2.8 h; one was lost 2.7 h in")
ap.add_argument("--keep_H", action="store_true", help="carry the inverse Hessian across the redraws of a window")
ap.add_argument("--zero_z", action="store_true", help="Theta = 0 and Ghat = Gamma~(gt)")
ap.add_argument("--w_constraint", type=float, default=10.0, help="only 0 is implemented (with --zero_z the term is 0)")
ap.add_argument("--res_r0", type=float, default=0.0)
ap.add_argument("--res_q", type=float, default=2.0)
ap.add_argument("--res_rin", type=float, default=0.0)
ap.add_argument("--con_r0", type=float, default=0.0)
ap.add_argument("--con_q", type=float, default=2.0)
ap.add_argument("--w_gauge", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--z_c", type=float, default=0.0, help="the puncture sits at (0, 0, z_c)")
ap.add_argument("--d", type=float, default=0.0,
                help="two holes of the table's mass at rest at z = +d/2 and z = -d/2 (Brill-Lindquist data); 0: one hole")
ap.add_argument("--id_file", default=None, metavar="PKL",
                help="two holes with momenta: the initial data of bbh_id.py (Bowen-York, conformal factor solved); sets "
                     "--d and the masses from the file. Without it --d gives Brill-Lindquist data (at rest)")
ap.add_argument("--open_core", action="store_true",
                help="rho = r^p/(r^p + r_c^p) of the distance itself: the network acts down to the core edge (no points "
                     "inside r_min as before). Default: rho = 0 inside r_in (the exact core of the 1D base)")
ap.add_argument("--move", action="store_true",
                help="two holes: the centres move, c_1,2(t) = (0, 0, +-z_c(t)), z_c = d/2 - s(t), s a cubic in every "
                     "window with two trained coefficients (value and velocity continuous across the windows). The "
                     "templates, the network's distances, the initial-data offset, the points and the cores follow "
                     "the centres, and the shift gets -dc_i/dt near hole i (the puncture then moves with -beta)")
ap.add_argument("--tpl_mu", action="store_true",
                help="with --move: the mass of the two templates is trained too (sing_1d.py's --tpl_mu, one mu(t) for both "
                     "holes): per window mu = mu0 + mud0 (t - t0) + mu_scale (q1 x^2 + q2 x^3), x = (t - t0)/(t1 - t0), q1, q2 "
                     "trained, mu0 and mud0 the previous window's end value and rate (window 0: --mu_init, 0). The template "
                     "is the table scaled to the mass mu: T(tau, r m0/mu), tau' = m0/mu, times m0/mu on c, d, Khat, Theta, "
                     "g; W's core radius is r_in mu/m0. The points still start at r_min")
ap.add_argument("--mu_init", type=float, default=0.0, help="mu(0); 0 = the table's mass")
ap.add_argument("--mu_scale", type=float, default=0.01)
ap.add_argument("--stop_sep", type=float, default=0.0,
                help="--move: stop the run (file STOPPED in --out; later calls with --resume do nothing) once the coordinate "
                     "distance between the punctures at the end of a window is below this: near the collision the "
                     "two-hole ansatz ends and a single hole takes over")
ap.add_argument("--stage_base", default=None, metavar="RUN_DIR",
                help="second stage (2026-12-23; multi-stage networks, Wang and Lai 2024, as in Stationary's --stage-base): "
                     "the finished run RUN_DIR of this script is the first stage. In every window its network, trajectory "
                     "and template mass are frozen and a correction network N2 (this run's --hidden / --layers, last layer "
                     "zero, first-layer weights times --stage_first_scale) is trained on the same loss and points: "
                     "N = N1 + eps N2 inside the same ansatz. Give the first stage's problem flags; the windows are its "
                     "windows. The hand-off target of a window is the corrected previous window; with --keep_best the "
                     "start (the first stage alone) competes")
ap.add_argument("--stage_eps", type=float, default=0.0,
                help="--stage_base: the size eps of the correction; 0 = the square root of the first stage's held loss in "
                     "the window (its rms residual), so that N2 is of order one")
ap.add_argument("--stage_rule", choices=("recipe", "rms"), default=None,
                help="--stage_base: how the second stage is scaled. recipe (the default of a new run; the user, 26 Dec "
                     "2026: the collaborators' recipe is to be followed): eps = T sqrt(L0), with T the window's length "
                     "(the equations are of first order in time) and L0 the held loss of the first stage in the window, "
                     "and the loss the optimiser sees is DIVIDED BY L0, so that the correction, the loss, its gradient "
                     "and its Hessian are all of order one at the start (history.csv and the log keep the unscaled "
                     "loss). rms (every second stage before 26 Dec 2026; a run without the key in settings.json "
                     "continues with it): eps = sqrt(L0), the loss unscaled - its gradient is then of the order of L0 "
                     "(1e-9), the first step from the identity stops at the line search's cap and the optimiser's "
                     "rescaling fault follows (--qn_first_alpha)")
ap.add_argument("--hard_win", action="store_true",
                help="--merge_from, one hole: HARD initial data in every window after the run's first one (2026-12-26). "
                     "The network functions of window k are Phi_k(x) + (t - t_k) / (t_k+1 - t_k) rho N_k(t, x), with "
                     "Phi_k(x) = sum over the windows before of rho N_j(t_j+1, x): the frozen end values of the earlier "
                     "networks, so u_k(t_k) = u_k-1(t_k) exactly and the hand-off term of the loss is gone. Phi_k and its "
                     "first and second derivatives are computed once per draw at the draw's points and carried in the "
                     "point's row (a quadratic model about the point: exact for everything the equations use), so an "
                     "iteration costs what it did. The run's first window (the switch from two holes) is a window with "
                     "the hand-off term: copy window_000.pkl of such a run into --out and give --resume.")
ap.add_argument("--two_stage", action="store_true",
                help="TWO STAGES IN EVERY WINDOW (the recipe's order; the user, 26 Dec 2026): the first network is "
                     "trained as always (--iters, --stall, the run's points), then it is frozen with its trajectory "
                     "and template mass and a correction N2 is trained in the same window: N = N1 + eps N2, N2 of "
                     "--stage_layers x --stage_hidden (wider than N1), last layer zero, first-layer weights times "
                     "--stage_first_scale, on --stage_points times the points, for --stage_iters iterations, scaled "
                     "by --stage_rule. The next window starts from the CORRECTED end of this one, and its first "
                     "network is trained on that (a second stage over a finished run, --stage_base, gives every "
                     "first-stage network initial data it was not trained on: its gain fell from 4.3 to below 1 in "
                     "six windows). Early test: if after 2000 iterations the held loss is not below 0.8 of its "
                     "start, the correction starts again from another initialisation (--stage_tries in all; the "
                     "last one runs to its end). With --keep_best the first stage alone competes. --tiles is used "
                     "by the second stage only, and the optimiser's first_alpha is on in it (the first stage keeps "
                     "the run's flags). history.csv: the second stage's rows go on from the first's "
                     "iterations, column `stage`; stage1_wNNN.pkl keeps every window's first stage")
ap.add_argument("--stage_hidden", type=int, default=0, help="--two_stage: width of N2; 0 = 1.5 times --hidden")
ap.add_argument("--stage_layers", type=int, default=0, help="--two_stage: hidden layers of N2; 0 = --layers")
ap.add_argument("--stage_iters", type=int, default=0, help="--two_stage: iterations of the second stage per window (the cap with --stall)")
ap.add_argument("--stage_points", type=float, default=2.0, help="--two_stage: the second stage's points per draw over the first's (the recipe: twice)")
ap.add_argument("--stage_early", type=float, nargs=2, default=(2000, 0.8), metavar=("IT", "RATIO"),
                help="the early test of a second stage: after IT iterations the held loss must be below RATIO times "
                     "its value at the start (the recipe: 2000, 0.8)")
ap.add_argument("--stage_tries", type=int, default=5, help="--two_stage: initialisations tried when the early test fails")
ap.add_argument("--stage_stall", action="store_true",
                help="--two_stage: the stall rule of --stall for the SECOND stage (--stall alone is then for the "
                     "first; --stage_iters is the cap)")
ap.add_argument("--stall", action="store_true",
                help="a window ends when its training loss has stalled: train(n) >= 0.9 train(n - 2000) at two "
                     "consecutive checks 1000 iterations apart (the training loss at the end of a draw's segment; no "
                     "restart of the inverse Hessian in between); --iters is then the cap. The recipe's stall rule; "
                     "the user, 26 Dec 2026: the iterations end at about where the plateau appears")
ap.add_argument("--stage_first_scale", type=float, default=3.0,
                help="--stage_base: factor on the first-layer weights of N2 (the first stage's error varies faster than its solution)")
ap.add_argument("--qn_first_alpha", action="store_true",
                help="quasi-Newton: the first update of every window is given the step in units of the matrix it has just "
                     "rescaled (Crunch option first_alpha). Without it a second stage starts with an inverse Hessian "
                     "about 1e13 times too large and never recovers (README, 25 Dec 2026)")
ap.add_argument("--qn_scale_down", type=float, default=0.0, metavar="B",
                help="quasi-Newton: when the accepted step makes b = s.B.s / y.s (about the step's length against the "
                     "proposed one) smaller than B, the inverse Hessian is multiplied by b before its update "
                     "(Crunch option scale_down_below). 0 = off. For second stages: without it their accepted steps are "
                     "1e-6 - 1e-5 in every iteration (README, 25 Dec 2026)")
ap.add_argument("--merge_from", default=None, metavar="RUN_DIR",
                help="the single hole after the collision: ONE hole at the origin that continues the two-hole run RUN_DIR "
                     "from the end of its window --merge_window. u = B_mu(tau, r) + rho N + h: the table scaled to the mass "
                     "mu (--mu_init, required; with --tpl_mu trained as in the two-hole run), its own time tau starting at "
                     "--merge_tau, N(t, r, z) as for one hole, h the far tail of a Brill-Lindquist hole of mass --mu_init. "
                     "The first window's hand-off target is the two-hole run's state, imposed only at |x| >= --merge_rs: "
                     "inside (within the common horizon) the fields are left free. The windows divide [t of the "
                     "hand-off, --tfinal] in --N_window parts")
ap.add_argument("--merge_window", type=int, default=-1, help="--merge_from: the two-hole window to continue (default: its last)")
ap.add_argument("--merge_rs", type=float, default=0.0,
                help="--merge_from: no hand-off point of the first window inside this radius (choose it inside the common horizon)")
ap.add_argument("--merge_tau", type=float, default=None,
                help="--merge_from: the template's own time at the hand-off (default: the two-hole run's template time there)")
ap.add_argument("--fit_tpl", choices=("none", "slice", "window"), default="none",
                help="--merge_from: before the first window, choose the template's mass mu0 and own time tau0 (and with "
                     "'window' its rate d mu/dt) by least squares on the jump between the fresh single hole (network 0) "
                     "and the two-hole state outside --fit_rs: 'slice' on the hand-off slice only, 'window' on the whole "
                     "last window of the two-hole run (t from its start to the hand-off). Replaces --mu_init / "
                     "--merge_tau as the template's start (the static tail h keeps --mu_init)")
ap.add_argument("--fit_rs", type=float, default=0.0,
                help="--fit_tpl: no fit point inside this radius (default --merge_rs); choose it outside the common horizon")
ap.add_argument("--fit_n", type=int, default=4000, help="--fit_tpl: points of the fit")
ap.add_argument("--fit_only", action="store_true", help="--fit_tpl: print the fit and the jump before / after, then stop")
ap.add_argument("--spherical", action="store_true", help="control: the 1D ansatz (no z input, no extra functions)")
ap.add_argument("--theta_fixed", type=float, default=None, help="check: all points at this polar angle (degrees)")
ap.add_argument("--eval_geom", default=None, metavar="OUT.npz",
                help="no training: geometric diagnostics of the finished windows of --out (window_*.pkl): the apparent "
                     "horizon of each hole (area, irreducible mass, circumferences), the Hawking mass on coordinate "
                     "spheres about each puncture and about the origin, the proper distance between the horizons")
ap.add_argument("--geom_nt", type=int, default=6, help="--eval_geom: times per window, both ends included")
ap.add_argument("--psi4_r", default="3,5,8,12,16,20",
                help="--eval_geom: radii (about the origin) of the spheres on which Psi_4 and its modes are extracted")
ap.add_argument("--psi4_only", action="store_true", help="--eval_geom: Psi_4 alone (no horizons, maps or axis data)")
ap.add_argument("--clock_only", action="store_true",
                help="--eval_geom: the horizons and the two clocks alone (hor_kappa, hor_vn, hor_gtt, hor_w, sph_gtt, "
                     "sph_area: see hor_clock, sph_clock), at the same times as a full evaluation; minutes instead of "
                     "hours. tools/plot_ax_qnm_clock.py reads it beside the full file")
ap.add_argument("--ray_z", type=float, default=8.0, help="--eval_geom: rays at every time: the axis |z| <= ray_z ...")
ap.add_argument("--ray_r", type=float, default=20.0, help="--eval_geom: ... and the equator rho <= ray_r (Kretschmann, "
                "speciality index, Hamiltonian constraint on both, Psi_4 on the equator; z-t / rho-t diagrams)")
ap.add_argument("--geom_map_r", type=float, default=8.0,
                help="--eval_geom: the 2D maps (Kretschmann, speciality index, E.B, Hamiltonian) cover |z| <= this and "
                     "rho <= this (default 8, the grid of the loss maps); the outer sphere's radius shows the whole "
                     "integration region. Points outside the outer sphere are NaN.")
ap.add_argument("--geom_map_h", type=float, default=0.1, help="--eval_geom: cell size of the 2D maps")
ap.add_argument("--geom_axis_z", type=float, default=3.0,
                help="--eval_geom: the loss summand and the constraints chi H, |chi M| are also stored on the z axis, "
                     "|z| <= this (601 points), at every time: axis_z, axis_q, axis_chiH, axis_chiM; the same with the "
                     "network switched off (the templates alone, trained centres and mass): axis_q0, axis_chiH0, "
                     "axis_chiM0; and alpha, chi, Khat, beta^z with and without the network: axis_fields, axis_fields0 "
                     "(tools/plot_ax_zt.py)")
ap.add_argument("--geom_nl", type=int, default=10, help="--eval_geom: Legendre coefficients of the horizon r = h(cos theta)")
ap.add_argument("--self_check", action="store_true", help="no training: symmetry and regularity checks of the ansatz")
argv = sys.argv[1:]
rest = argv[argv.index("--") + 1:] if "--" in argv else []
a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
if a.iters is None:
    try:
        a.iters = int(json.load(open(os.path.join(a.out, "settings.json")))["iters"])
    except (OSError, KeyError, ValueError):
        raise SystemExit("--iters is needed for a new run: about where the held loss of this kind of run reaches its "
                         "plateau (see --help); there is no default")
if a.two_stage:
    if a.stage_base:
        raise SystemExit("--two_stage trains both stages itself: no --stage_base")
    if a.stage_iters <= 0:
        raise SystemExit("--two_stage: give --stage_iters (the second stage's iterations per window)")
    a.stage_hidden = a.stage_hidden or int(round(1.5 * a.hidden))
    a.stage_layers = a.stage_layers or a.layers
    a.stage_rule = a.stage_rule or "recipe"
if a.stage_base and a.stage_rule is None:                  # a run started before the rule existed continues with its own
    try:
        a.stage_rule = json.load(open(os.path.join(a.out, "settings.json"))).get("stage_rule", "rms")
    except OSError:
        a.stage_rule = "recipe"
os.makedirs(a.out, exist_ok=True)
if a.id_file:
    a.d = float(pickle.load(open(a.id_file, "rb"))["d"])
SETTINGS = {"mini": dict(n_int=2000, n_end=250, n_ic=400), "cluster": dict(n_int=20000, n_end=5000, n_ic=8000)}
if a.settings == "auto":
    a.settings = "cluster" if shutil.which("nvidia-smi") else "mini"
if a.stage_base:                                           # the user, 2026-12-24: "Second stages must be at least with
    # 1.5 number of points" (the correction overfits a draw of the first stage's size: README, 24 Dec 2026). The end
    # slice gets 1.6 so that the outer sphere (half of it) stays divisible by 4 chunks.
    SETTINGS = {s_: dict(n_int=int(1.5 * v_["n_int"]), n_end=int(1.6 * v_["n_end"]), n_ic=int(1.5 * v_["n_ic"]))
                for s_, v_ in SETTINGS.items()}
    few = [f"--{k_} {getattr(a, k_)} < {v_}" for k_, v_ in SETTINGS[a.settings].items()
           if getattr(a, k_) is not None and getattr(a, k_) < v_]
    if few:
        raise SystemExit("--stage_base: a second stage needs at least 1.5 times the first stage's points per draw ("
                         + ", ".join(few) + ")")
NONSTD = [f"{k_}={getattr(a, k_)}" for k_, v_ in SETTINGS[a.settings].items() if getattr(a, k_) not in (None, v_)]
for k_, v_ in SETTINGS[a.settings].items():
    if getattr(a, k_) is None:
        setattr(a, k_, v_)
if not a.hard_ic:
    raise SystemExit("sing_ax.py implements the base ansatz only: --hard_ic is required")
if a.w_constraint != 0:
    raise SystemExit("sing_ax.py: only --w_constraint 0")
if a.r_in > 0 and not a.r_in_shift:
    raise SystemExit("sing_ax.py: --r_in needs --r_in_shift (the base)")
if a.r_in > 0 and a.r_min <= 0:
    a.r_min = a.r_in
if a.d > 0 and (a.z_c != 0 or a.spherical or a.theta_fixed is not None):
    raise SystemExit("--d (two holes): not with --z_c, --spherical, --theta_fixed")
if a.move and not (a.d > 0 and a.open_core):
    raise SystemExit("--move: two holes (--d or --id_file) with --open_core")
MERGE = a.merge_from is not None
if a.tpl_mu and not (a.move or MERGE):
    raise SystemExit("--tpl_mu: with --move or --merge_from")
if MERGE and (a.d > 0 or a.z_c != 0 or a.spherical or not a.open_core or a.r_in > 0 or a.mu_init <= 0 or a.merge_rs <= 0):
    raise SystemExit("--merge_from: one hole at the origin with --open_core (no --d, --id_file, --z_c, --spherical, --r_in), "
                     "and --mu_init, --merge_rs given")
if a.inner_hw > 0 and a.r_min <= 0:
    raise SystemExit("--inner_hw needs --r_min (or --r_in)")
if a.ckpt_every < 0 or a.ckpt_every % a.n_change:
    raise SystemExit(f"--ckpt_every {a.ckpt_every}: a multiple of --n_change ({a.n_change}), or 0")
tfile = a.template_file or os.path.join(REF, "sing_bl_m0.5_dense.npz")
R_TPL = 3.0 * a.r_c
if MERGE:                                                  # the table is read at r m0/mu: its radius in the table's units
    import numpy as _np0
    R_TPL = 3.0 * a.r_c * float(_np0.load(tfile)["mass"]) / a.mu_init
tab = stpl.load_table(tfile, "bl", R_TPL, t_degree=a.tpl_tdeg)
MASS = tab["mass"]
ns = load(["--n_stars", "1", "--BL_masses", repr(MASS), "--BL_momenta", "0", "--BL_momenta_y", "0",
           "--chi_bg_mode", "physical", "--bh_center_mode", "fixed"] + rest, outdir=tempfile.mkdtemp(prefix="singax_"))
jax, jnp, np = ns["jax"], ns["jnp"], ns["np"]
ON_GPU = jax.devices()[0].platform == "gpu"


def ew_einsum(subscripts, *operands, **kw):
    """--ew_algebra: jnp.einsum("...->...") as one broadcast product and one sum. XLA turns every two-operand einsum
    into a matrix product, which on GPUs goes to the BLAS library; this form stays inside the compiled kernels."""
    if "->" not in subscripts or "." in subscripts or kw:
        return _EINSUM(subscripts, *operands, **kw)
    ins, out = subscripts.replace(" ", "").split("->")
    ins, ops = ins.split(","), [jnp.asarray(x) for x in operands]
    for n, sub in enumerate(ins):                          # a repeated index inside one operand: its diagonal
        while len(set(sub)) < len(sub):
            c = next(ch for ch in sub if sub.count(ch) > 1)
            i = sub.index(c)
            j = sub.index(c, i + 1)
            ops[n] = jnp.diagonal(ops[n], axis1=i, axis2=j)             # the diagonal becomes the last axis
            sub = sub[:i] + sub[i + 1:j] + sub[j + 1:] + c
        ins[n] = sub
    order = out + "".join(sorted(set("".join(ins)) - set(out)))
    prod = None
    for sub, x in zip(ins, ops):
        x = jnp.transpose(x, sorted(range(len(sub)), key=lambda q: order.index(sub[q])))
        shape, it = [], iter(x.shape)
        for c in order:
            shape.append(next(it) if c in sub else 1)
        x = x.reshape(shape)
        prod = x if prod is None else prod * x
    return jnp.sum(prod, axis=tuple(range(len(out), len(order)))) if len(order) > len(out) else prod


def _minor(A, i, j):
    rows = jnp.concatenate([A[..., :i, :], A[..., i + 1:, :]], axis=-2)
    return jnp.concatenate([rows[..., :j], rows[..., j + 1:]], axis=-1)


def ew_det(A):
    """--ew_algebra: the determinant of (..., n, n), n <= 4, by cofactors along the first row."""
    A = jnp.asarray(A)
    n = A.shape[-1]
    if A.ndim < 2 or A.shape[-2] != n or n > 4:
        return _DET(A)
    if n == 1:
        return A[..., 0, 0]
    if n == 2:
        return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    return sum((-1.0) ** j * A[..., 0, j] * ew_det(_minor(A, 0, j)) for j in range(n))


def ew_inv(A):
    """--ew_algebra: the inverse of (..., n, n), n <= 4: the transposed cofactors over the determinant."""
    A = jnp.asarray(A)
    n = A.shape[-1]
    if A.ndim < 2 or A.shape[-2] != n or n > 4:
        return _INV(A)
    if n == 1:
        return 1.0 / A
    cof = [[(-1.0) ** (i + j) * ew_det(_minor(A, i, j)) for j in range(n)] for i in range(n)]
    det = sum(A[..., 0, j] * cof[0][j] for j in range(n))
    adj = jnp.stack([jnp.stack([cof[j][i] for j in range(n)], axis=-1) for i in range(n)], axis=-2)
    return adj / det[..., None, None]


if a.ew_algebra:                                           # jax.numpy itself: the residual's source and the helpers use it
    _EINSUM, jnp.einsum = jnp.einsum, ew_einsum
    _DET, jnp.linalg.det = jnp.linalg.det, ew_det
    _INV, jnp.linalg.inv = jnp.linalg.inv, ew_inv
if a.chunks is None:
    a.chunks = 4 if a.settings == "cluster" else 1


class _OptsOnce(dict):
    """As sing_1d.py: 'initial_H' is handed to the optimiser once, so the starting matrix is freed at its first update."""
    def get(self, k, d=None):
        return self.pop(k, d) if k == "initial_H" else super().get(k, d)


def qn_segment(mb, fl, fvg, w, opts, box):
    """One quasi-Newton segment on one draw of points (sing_1d.py's qn_segment): box holds the inverse Hessian to
    start from (None: the scaled identity); with --keep_H the final matrix waits there, in host memory."""
    o = _OptsOnce(opts)
    if box[0] is not None:
        o["initial_H"], box[0] = jnp.asarray(box[0]), None
    res = mb.minimize(fl, fvg, w, o)
    assert "initial_H" not in o, "the optimiser did not take the carried inverse Hessian"
    st = dict(getattr(res, "stats", None) or {})
    x = res.x
    if a.keep_H:
        Hn = np.array(res.hess_inv)
        del res
        Hn += Hn.T
        Hn *= 0.5
        if np.isfinite(np.trace(Hn)) and bool(jnp.all(jnp.isfinite(x))):
            box[0] = Hn
        else:
            st["n_reset"] = st.get("n_reset", 0) + 1
    if not bool(jnp.all(jnp.isfinite(x))):                # the segment ended in NaN: its start is kept, the matrix
        box[0] = None                                     # rebuilt. 2026-12-17: a first window with 64000 iterations
        st["n_nan"] = 1                                   # went to NaN at iteration 27000 (held 7.3e-10) and stayed
        x = w                                             # there for 6000 iterations, 5 times slower, until cancelled
        print("  WARNING: the quasi-Newton segment ended in non-finite parameters; its starting point is kept and "
              "the inverse Hessian rebuilt", flush=True)
    return x, st


GT, AT, CHI, TH, GH, AL = ns["GT_SLICE"], ns["AT_SLICE"], ns["CHI_IDX"], ns["THETA_IDX"], ns["GHAT_SLICE"], ns["ALPHA_IDX"]
BETA = ns["BETA_SLICE"]
DD = np.asarray(ns["_DD_OUTPUT_IDXS"])
assert not set(DD.tolist()) & set(range(22)[GH]), "second derivatives of Ghat are not expected"
R = float(ns["R_domain"])
FLAT = ns["_FLAT_CCZ4_VEC"]
pack, unpack = ns["pack_sym3"], ns["unpack_sym3"]
radial = stpl.make_radial(jnp, jax, tab)
FLAT_RAD = jnp.asarray(stpl.FLAT)
I_CHI, I_AL = stpl.I_CHI, stpl.I_ALPHA
LOG_EPS = 1e-10
NF = 16                                                    # the 10 radial functions, then e1, f1, e2, f2, h1, h2
FIELDS = tuple(stpl.FIELDS)
EXTRA = ("e1", "f1", "e2", "f2", "h1", "h2")
CEN = jnp.array([0.0, 0.0, a.z_c])
NH = 2 if a.d > 0 else 1                                   # number of holes
CENS = jnp.array([[0.0, 0.0, 0.5 * a.d], [0.0, 0.0, -0.5 * a.d]]) if NH == 2 else CEN[None]
NIN = 2 + NH                                               # network inputs: t, the distance to each puncture, z
IDD = None
if a.id_file:
    import bbh_id
    IDD = bbh_id.load(jnp, a.id_file)
    assert not IDD["single"] and abs(float(IDD["masses"][0]) - MASS) < 1e-12 and abs(float(IDD["masses"][1]) - MASS) < 1e-12, \
        "--id_file: two punctures of the template table's mass are expected"
    assert np.allclose(np.asarray(IDD["cens"]), np.asarray(CENS)), "--id_file: the punctures are not at z = +-d/2"
ZH = jnp.array([0.0, 0.0, 1.0])
REF_D = np.load(os.path.join(REF, "ref_single_m0.5_dr0.005_t20.npz"))
REF_R, REF_T, REF_U = REF_D["r"], REF_D["t"], REF_D["U"]              # U (n_t, 10, n_r)


def load_run(run_dir, window=-1):
    """Another run of this script as a second copy of the ansatz: (namespace, parameters, window tuple) of its window
    `window` (default the last). The source is executed again up to the training section with the flags stored in that
    window's file, so u_point of the namespace is that run's solution, whatever its ansatz (two holes, --move, ...)."""
    files = sorted(f for f in os.listdir(run_dir) if f.startswith("window_") and f.endswith(".pkl"))
    if not files:
        raise SystemExit(f"{run_dir}: no window_*.pkl")
    S = pickle.load(open(os.path.join(run_dir, files[window] if window < 0 else f"window_{window:03d}.pkl"), "rb"))
    cfg, av = S["config"], [__file__]
    skip = {"help", "out", "resume", "eval_geom", "self_check", "merge_from", "merge_window", "merge_rs", "merge_tau",
            "fit_tpl", "fit_rs", "fit_n", "fit_only", "ckpt_every", "ew_algebra", "stage_base", "tiles",
            "two_stage", "stage_hidden", "stage_layers", "stage_iters", "stage_points", "stage_early", "stage_tries",
            "stage_rule", "stall", "stage_stall", "iters_change", "stop_at_window", "stop_held", "held_full"}             # how it was trained is not its ansatz (a correction is in its file)
    for act in ap._actions:
        if act.dest in skip or cfg.get(act.dest) is None:
            continue
        if isinstance(act, argparse._StoreTrueAction):
            av += [act.option_strings[0]] * bool(cfg[act.dest])
        elif isinstance(cfg[act.dest], (list, tuple)):
            av += [act.option_strings[0]] + [str(v_) for v_ in cfg[act.dest]]
        else:
            av += [act.option_strings[0], str(cfg[act.dest])]
    src = open(__file__).read()
    src, old = src[:src.index("# ---- " + "training")], sys.argv
    sys.argv = av + ["--out", tempfile.mkdtemp(prefix="singax_other_")]
    g = {"__file__": __file__, "__name__": "sing_ax_other"}
    try:
        exec(compile(src, __file__, "exec"), g)
    finally:
        sys.argv = old
    return g, jax.tree_util.tree_map(jnp.asarray, S["params"]), tuple(jnp.asarray(v) for v in S["win"])


OTH = None
if MERGE:
    print(f"--merge_from {a.merge_from}: loading that run's ansatz", flush=True)
    OTH = load_run(a.merge_from, a.merge_window)
    T0M = float(OTH[2][1])                                 # the time of the hand-off
    TAU0M = a.merge_tau if a.merge_tau is not None else (
        float(OTH[0]["mu_of"](OTH[1], OTH[2], OTH[2][1])[1]) if OTH[0]["a"].tpl_mu else T0M)
    print(f"--merge_from: hand-off at t = {T0M:g}, template time there {TAU0M:g}, template mass {a.mu_init:g}", flush=True)


def _pos(v):
    return 0.5 * (v + jnp.sqrt(v * v + 4.0 * LOG_EPS ** 2))


def _pw(x, p):
    """x^p for x >= 0 with derivatives of every order finite at x = 0: an integer power when p is one (x ** 2.0 has
    the third derivative 0 * x^-1 = NaN at 0, which the gradient of a second-derivative residual reaches; with
    --tpl_mu points do sit at max(r - r_in mu/m0, 0) = 0 once mu > m0)."""
    if float(p).is_integer():
        return x ** int(p)
    return jnp.where(x > 0, jnp.where(x > 0, x, 1.0) ** p, 0.0)


# ---- --move: the centres of the two holes as functions of t ----------------------------------------------
_DBG = {"rigid": False}                                    # --self_check only: both centres translate together


def traj(P, win, t):
    """--move: (z_c, dz_c/dt) of the upper puncture at t (scalar or array). In the window win = (t0, t1, s0, v0):
    z_c = d/2 - s,  s = s0 + v0 tau + A tau^2 + B tau^3,  tau = t - t0,  (A, B) = P["traj"] trained; s0, v0 are the
    previous window's s and ds/dt at its end (0, 0 in window 0: the punctures start at rest, beta(0) = 0)."""
    tau = t - win[0]
    A, B = P["traj"][0], P["traj"][1]
    return 0.5 * a.d - (win[2] + win[3] * tau + A * tau ** 2 + B * tau ** 3), -(win[3] + 2.0 * A * tau + 3.0 * B * tau ** 2)


def cens_of(P, win, t):
    """((2, 3) centres, (2,) their z velocities) at time t; without --move the fixed CENS and None."""
    if not a.move:
        return CENS, None
    zc, vz = traj(P, win, t)
    lo, vlo = (zc - a.d, vz) if _DBG["rigid"] else (-zc, -vz)
    return jnp.zeros((2, 3)).at[0, 2].set(zc).at[1, 2].set(lo), jnp.stack([vz, vlo])


# the 10 radial functions under a change of the mass, m0 -> lam m0: f(t, r) = S f0(t / lam, r / lam), S = 1 / lam on the
# functions with dimension 1 / length (c, d of At, Khat, Theta, g of Ghat), 1 on the others (self check 8)
MU_INV = jnp.zeros(10).at[jnp.array([2, 3, 5, 6, 7])].set(1.0)
MU_INIT = a.mu_init if a.mu_init > 0 else MASS


def mu_of(P, win, t):
    """--tpl_mu: (mu, tau) at t in the window win = (t0, t1, [s0, v0,] mu0, mud0, tau0): the templates' mass and their
    own time, tau' = m0 / mu by the trapezoid rule from the window's start (sing_1d.py's mu_of)."""
    t0, t1, mu0, mud0, tau0 = win[0], win[1], win[-3], win[-2], win[-1]
    x = (t - t0) / (t1 - t0)
    q = P["mu"] if "mu" in P else jnp.zeros(2)             # --merge_from without --tpl_mu: the mass stays mu0
    mu = mu0 + mud0 * (t - t0) + a.mu_scale * (q[0] * x ** 2 + q[1] * x ** 3)
    return mu, tau0 + MASS * (t - t0) * 2.0 / (mu0 + mu)


def cens_np(P, win, t):
    """The centres at time t as a numpy array (reports, masks)."""
    return np.asarray(cens_of(P, win, jnp.asarray(float(t)))[0])


# ---- ansatz ----------------------------------------------------------------------------------------
# SING_AX_DENSE=sum: the dense layers as a product and a sum (no matrix-product kernel). Measured on Clementina
# (24 Dec 2026): three times slower per point than the matrix product, so it is not the default with --tiles either
DENSE_SUM = os.environ.get("SING_AX_DENSE") == "sum"


def _dense(h, kernel):
    """h (n_in,) times kernel (n_in, n_out)."""
    return jnp.sum(h[:, None] * kernel, axis=0) if DENSE_SUM else h @ kernel


def mlp_value(net, t, r, z, ws, we):
    """r: the distance to the puncture, or the (2,) distances to the two punctures (--d)."""
    mp = net["params"]["MLP"]
    h = jnp.concatenate([jnp.stack([2.0 * (t - ws) / (we - ws) - 1.0]), jnp.atleast_1d(r) / a.x_scale,
                         jnp.stack([(0.0 if a.spherical else 1.0) * z / a.x_scale])])
    for i in range(len(mp) - 1):
        h = jnp.tanh(_dense(h, mp[f"Dense_{i}"]["kernel"]) + mp[f"Dense_{i}"]["bias"])
    L = mp[f"Dense_{len(mp) - 1}"]
    return _dense(h, L["kernel"]) + L["bias"]


def net_N(P, t, r, z, ws, we):
    """The network functions at a point: N1, or with a second stage (--stage_base) N1 + eps N2."""
    N = mlp_value(P["net"], t, r, z, ws, we)
    if "net2" in P:
        N = N + P["eps"] * mlp_value(P["net2"], t, r, z, ws, we)
    return N


def init_net(key, hidden=None, layers=None):
    sizes = [NIN] + [hidden or a.hidden] * (layers or a.layers) + [NF]
    mlp = {}
    for i in range(len(sizes) - 1):
        key, k = jax.random.split(key)
        kern = jax.nn.initializers.glorot_normal()(k, (sizes[i], sizes[i + 1]), jnp.float64)
        mlp[f"Dense_{i}"] = {"kernel": jnp.zeros_like(kern) if i == len(sizes) - 2 else kern,
                             "bias": jnp.zeros((sizes[i + 1],), jnp.float64)}
    return {"params": {"MLP": mlp}}


def P_init(key):
    """The trained parameters: the network, and with --move the two coefficients of the trajectory."""
    P = {"net": init_net(key)}
    if a.move:
        P["traj"] = jnp.zeros(2)
    if a.tpl_mu:
        P["mu"] = jnp.zeros(2)
    return P


def win_first(t1):
    """Window 0: (t0, t1), with --move also (s0, v0) = (0, 0), with --tpl_mu also (mu0, mud0, tau0) = (mu_init, 0, 0)."""
    w = (jnp.asarray(0.0), jnp.asarray(float(t1)))
    if a.move:
        w = w + (jnp.asarray(0.0), jnp.asarray(0.0))
    if a.tpl_mu:
        w = w + (jnp.asarray(MU_INIT), jnp.asarray(0.0), jnp.asarray(0.0))
    return w


def U0_rad(r):
    psi = 1.0 + MASS / (2.0 * r)
    return FLAT_RAD.at[I_CHI].set(psi ** -4).at[I_AL].set(1.0 / psi)


def bg_rad(t, r):
    """Template part B (10,) and rho at distance r to the puncture (sing_1d.py's bg_rad, base variant)."""
    T = radial(t, jnp.minimum(r, R_TPL))
    w = jnp.exp(-(jnp.maximum(r - a.r_in, 0.0) / a.r_c) ** a.w_power)
    B = FLAT_RAD + w * (T - FLAT_RAD)
    B = B.at[I_CHI].set(jnp.exp(w * jnp.log(_pos(T[I_CHI])))).at[I_AL].set(jnp.exp(w * jnp.log(_pos(T[I_AL]))))
    return B, rho_of(r)


def bg_rad_m(tau, r, lam):
    """--merge_from: the template part (10,) of the single hole, the table scaled to the mass lam m0 (bg22's rule)."""
    T = radial(tau, jnp.minimum(r / lam, R_TPL)) * (1.0 + MU_INV * (1.0 / lam - 1.0))
    w = jnp.exp(-_pw(r / a.r_c, a.w_power))
    B = FLAT_RAD + w * (T - FLAT_RAD)
    return B.at[I_CHI].set(jnp.exp(w * jnp.log(_pos(T[I_CHI])))).at[I_AL].set(jnp.exp(w * jnp.log(_pos(T[I_AL]))))


def hard_h_m(r):
    """--merge_from: the static tail, a Brill-Lindquist hole of mass --mu_init minus its template at tau = 0 (as
    hard_h for the table's mass): chi and alpha as logarithms, the other entries 0."""
    psi = 1.0 + a.mu_init / (2.0 * r)
    B0 = bg_rad_m(0.0, r, a.mu_init / MASS)
    return jnp.zeros(10).at[I_CHI].set(-4.0 * jnp.log(psi) - jnp.log(B0[I_CHI])).at[I_AL].set(-jnp.log(psi) - jnp.log(B0[I_AL]))


def rho_of(r):
    """The network's weight at distance r to a puncture: 0 inside the exact core; --open_core: of r itself."""
    sh = r if a.open_core else jnp.maximum(r - a.r_in, 0.0)
    return sh ** a.rho_power / (sh ** a.rho_power + a.r_c ** a.rho_power)


def hard_h(r):
    U0, B0 = U0_rad(r), bg_rad(0.0, r)[0]
    h = U0 - B0
    return h.at[I_CHI].set(jnp.log(_pos(U0[I_CHI])) - jnp.log(B0[I_CHI])).at[I_AL].set(jnp.log(_pos(U0[I_AL])) - jnp.log(B0[I_AL]))


def bg22(t, X, cens=None, vz=None, mu=None):
    """Two holes: the superposed single-hole templates as 22 fields at X. Additive fields: flat + the sum over the
    holes of W_i (lifted template_i - flat). chi and alpha: psi = 1 + sum (psi_i - 1) with psi_i = chi_i^(-1/4), and
    1/alpha = 1 + sum (1/alpha_i - 1), chi_i = T_chi^W_i, alpha_i = T_alpha^W_i as for one hole. At t = 0 and W = 1
    this is the Brill-Lindquist data (psi = 1 + sum m/(2 r_i), alpha = 1/psi); at t > 0 it is not a solution.
    cens: the centres (default the fixed CENS). vz (--move): the z velocities of the centres; the shift gets
    -vz_i om_i zh, om_i = W_i (1 - W_j) / (1 - W(|c_1 - c_2|)) (1 at c_i, 0 at c_j). A field that is static about a
    centre moving with velocity v solves the 3+1 equations with the shift beta - v (a time-dependent translation of
    the coordinates), so each hole's template stays a solution of the Einstein rows where om_i = 1.
    mu (--tpl_mu): the table scaled to the mass mu, t then being the template's own time tau."""
    cens = CENS if cens is None else cens
    add, psi, ial = FLAT, 1.0, 1.0
    ws = []
    lam = 1.0 if mu is None else mu / MASS
    for c in cens:
        xi = X - c
        r = jnp.sqrt(jnp.sum(xi ** 2))
        T = radial(t, jnp.minimum(r / lam, R_TPL)) * (1.0 + MU_INV * (1.0 / lam - 1.0))
        w = jnp.exp(-_pw(jnp.maximum(r - a.r_in * lam, 0.0) / a.r_c, a.w_power))
        ws.append(w)
        add = add + stpl.lift(jnp, pack, w * (T - FLAT_RAD), xi)          # lift is linear; chi, alpha set below
        psi = psi + jnp.exp(-0.25 * w * jnp.log(_pos(T[I_CHI]))) - 1.0
        ial = ial + jnp.exp(-w * jnp.log(_pos(T[I_AL]))) - 1.0
    if vz is not None:
        if _DBG["rigid"]:
            om = jnp.array([1.0, 0.0])                     # one common velocity, everywhere
        else:
            sep = jnp.sqrt(jnp.sum((cens[0] - cens[1]) ** 2))
            w12 = jnp.exp(-_pw(jnp.maximum(sep - a.r_in, 0.0) / a.r_c, a.w_power))
            om = jnp.stack([ws[0] * (1.0 - ws[1]), ws[1] * (1.0 - ws[0])]) / jnp.maximum(1.0 - w12, 1e-3)
        add = add.at[BETA].add(-jnp.sum(vz * om) * ZH)
    return add.at[CHI].set(psi ** -4).at[AL].set(1.0 / ial)


def fields_raw2(P, win, q):
    """Two holes (--d): the 22 fields at q = (t, x, y, z). u = bg22(t) + rho N + [U0 - bg22(0)], chi and alpha
    multiplicative, rho = rho(r_1) rho(r_2). --move: the centres c_i(t) of cens_of everywhere (the templates, r_i,
    n_i, and the offset U0 - bg22(0), which is then the initial data's form about the moved centres minus the
    template's: exact at t = 0, comoving later). The 16 functions of N(t, r_1, r_2, z), with n_i = (x - c_i)/r_i:
        gt: N0 delta + N1 n1n1 + N10 n2n2 + N11 zh zh,   At: N2 delta + N3 n1n1 + N12 n2n2 + N13 zh zh,
        chi N4, Khat N5, Theta N6, alpha N8,   Ghat: N7 n1 + N14 n2,   beta: N9 n1 + N15 n2.
    {delta, n1n1, n2n2, zh zh} spans the twist-free axisymmetric symmetric tensors and {n1, n2} the vectors,
    away from the punctures (z_1 != z_2); near hole i they contain the spherical pair delta, n_i n_i of one hole."""
    t0, t1 = win[0], win[1]
    t, X = q[0], q[1:4]
    cens, vz = cens_of(P, win, t)
    xi = X[None] - cens
    r = jnp.sqrt(jnp.sum(xi ** 2, axis=1))
    n = xi / r[:, None]
    U0 = U0_point(q, cens)
    if a.tpl_mu:
        mu, tau = mu_of(P, win, t)
        B, B0 = bg22(tau, X, cens, vz, mu), bg22(0.0, X, cens, None, MU_INIT)
    else:
        B, B0 = bg22(t, X, cens, vz), bg22(0.0, X, cens)
    N = net_N(P, t, r, q[3], t0, t1) * jnp.where(t0 == 0.0, (t - t0) / (t1 - t0), 1.0)
    phi = rho_of(r[0]) * rho_of(r[1]) * N
    I3, n1, n2, zz = jnp.eye(3), jnp.outer(n[0], n[0]), jnp.outer(n[1], n[1]), jnp.outer(ZH, ZH)
    dev = jnp.concatenate([pack((phi[0] * I3 + phi[1] * n1 + phi[10] * n2 + phi[11] * zz)[None])[0],
                           pack((phi[2] * I3 + phi[3] * n1 + phi[12] * n2 + phi[13] * zz)[None])[0],
                           jnp.stack([0.0, phi[5], phi[6]]), phi[7] * n[0] + phi[14] * n[1], jnp.zeros(1),
                           phi[9] * n[0] + phi[15] * n[1]])
    U = B + dev + (U0 - B0)
    mul = lambda i, j: B[i] * jnp.exp(phi[j] + jnp.log(_pos(U0[i])) - jnp.log(B0[i]))
    return U.at[CHI].set(mul(CHI, I_CHI)).at[AL].set(mul(AL, I_AL))


# ---- --hard_win: the frozen end values of the earlier windows' networks ---------------------------------
ACC_COLS = 3 + NF + 3 * NF + 9 * NF                        # a training point's row: (t, x, y, z) + x0, Phi, d Phi, dd Phi


def acc_direct(A, X):
    """Phi(X) = rho(r) sum_j m_j N_j(t_j+1, r, z): A = {"nets": the networks stacked (K, ...), "t": (K, 2) their
    windows, "m": (K,) 1 for a window, 0 for padding}."""
    r = jnp.sqrt(jnp.sum((X - CEN) ** 2))
    one = lambda net, tw, m: m * mlp_value(net, tw[1], r, X[2], tw[0], tw[1])
    return rho_of(r) * jnp.sum(jax.vmap(one)(A["nets"], A["t"], A["m"]), axis=0)


def acc_model(q):
    """Phi at q[1:4] from the row's quadratic model about x0 = q[4:7]: value, gradient and Hessian are the exact
    ones there, and the equations use no higher derivative of the network functions."""
    dX = q[1:4] - q[4:7]
    v, G, H = q[7:7 + NF], q[7 + NF:7 + 4 * NF].reshape(NF, 3), q[7 + 4 * NF:].reshape(NF, 3, 3)
    return v + jnp.einsum("ij,j->i", G, dX) + 0.5 * jnp.einsum("ijk,j,k->i", H, dX, dX)


def _acc_rows(A, Q):
    def one(q):
        f = lambda X: acc_direct(A, X)
        return jnp.concatenate([q, q[1:4], f(q[1:4]), jax.jacfwd(f)(q[1:4]).ravel(), jax.jacfwd(jax.jacfwd(f))(q[1:4]).ravel()])
    return jax.vmap(one)(Q)


acc_rows = jax.jit(_acc_rows)                             # (n, 4) points -> (n, 4 + ACC_COLS) rows
ACC_NOW = None                                            # the chain of the window in training (set by the window loop)


def acc_pack(chain):
    """[(net, t0, t1), ...] -> the stacked chain, padded with zeros to --N_window entries: one shape for the whole run,
    so nothing is compiled again when the chain grows (a compilation takes 20 minutes on Clementina)."""
    K = max(a.N_window, len(chain))
    z = jax.tree_util.tree_map(jnp.zeros_like, chain[0][0])
    nets = [c[0] for c in chain] + [z] * (K - len(chain))
    return {"nets": jax.tree_util.tree_map(lambda *x: jnp.stack(x), *nets),
            "t": jnp.asarray([[c[1], c[2]] for c in chain] + [[0.0, 1.0]] * (K - len(chain))),
            "m": jnp.asarray([1.0] * len(chain) + [0.0] * (K - len(chain)))}


def acc_chain(run_dir, upto):
    """The chain [(net, t0, t1)] of the windows 0 .. upto - 1 of run_dir (their files, without second stages)."""
    out = []
    for j in range(upto):
        S = pickle.load(open(os.path.join(run_dir, f"window_{j:03d}.pkl"), "rb"))
        if "net2" in S["params"]:
            raise SystemExit(f"--hard_win: window {j} of {run_dir} has a second stage")
        out.append((jax.tree_util.tree_map(jnp.asarray, S["params"]["net"]), float(S["win"][0]), float(S["win"][1])))
    return out


def acc_attach(run_dir, S):
    """The parameters of a window's file, with the chain of the windows before it when it is a --hard_win window."""
    P = jax.tree_util.tree_map(jnp.asarray, S["params"])
    return dict(P, acc=acc_pack(acc_chain(run_dir, S["window"]))) if S.get("hard_win") else P


def fields_raw(P, win, q):
    """The 22 Cartesian fields at q = (t, x, y, z), all 16 functions from the network (Theta, Ghat included)."""
    if NH == 2:
        return fields_raw2(P, win, q)
    t0, t1 = win[0], win[1]
    t, xi = q[0], q[1:4] - CEN
    r = jnp.sqrt(jnp.sum(xi ** 2))
    if MERGE:
        mu, tau = mu_of(P, win, t)
        B, rho, h = bg_rad_m(tau, r, mu / MASS), rho_of(r), hard_h_m(r)
    else:
        (B, rho), h = bg_rad(t, r), hard_h(r)
    if q.shape[0] > 4 or "acc" in P:                       # --hard_win: the earlier windows' end values + s(t) rho N
        acc = acc_model(q) if q.shape[0] > 4 else acc_direct(P["acc"], q[1:4])
        phi = acc + (t - t0) / (t1 - t0) * rho * net_N(P, t, r, q[3], t0, t1)
    else:
        N = net_N(P, t, r, q[3], t0, t1) * jnp.where(t0 == 0.0, (t - t0) / (t1 - t0), 1.0)
        phi = rho * N
    f = B + phi[:10]
    f = f.at[I_CHI].set(B[I_CHI] * jnp.exp(phi[I_CHI])).at[I_AL].set(B[I_AL] * jnp.exp(phi[I_AL]))
    f = (f + h).at[I_CHI].set(f[I_CHI] * jnp.exp(h[I_CHI])).at[I_AL].set(f[I_AL] * jnp.exp(h[I_AL]))
    U = stpl.lift(jnp, pack, f, xi)
    if a.spherical:
        return U
    n = xi / r
    nz, zz, e = jnp.outer(n, ZH) + jnp.outer(ZH, n), jnp.outer(ZH, ZH), phi[10:]
    return U + jnp.concatenate([pack((e[0] * nz + e[1] * zz)[None])[0], pack((e[2] * nz + e[3] * zz)[None])[0],
                                jnp.zeros(3), e[4] * ZH, jnp.zeros(1), e[5] * ZH])


def _qx(q, X):
    """The row q with its position replaced by X (q[4:], when there, is the row's model of --hard_win)."""
    return jnp.concatenate([q[:1], X]) if q.shape[0] == 4 else jnp.concatenate([q[:1], X, q[4:]])


def _et(q):
    """The unit tangent along t of a row."""
    return E_T if q.shape[0] == 4 else jnp.asarray(np.eye(q.shape[0])[0])


def gamma_hat(P, win, q):
    """Gamma~^i = -(1/sqrt g) d_j(sqrt g gt^ij) of the conformal metric at q, by autodiff in x."""
    def dens(X):
        g = unpack(fields_raw(P, win, _qx(q, X))[GT][None])[0]
        s = jnp.sqrt(jnp.abs(jnp.linalg.det(g)))
        return s * jnp.linalg.inv(g), s
    J, s = jax.jacfwd(dens, has_aux=True)(q[1:4])          # J[i, j, k] = d_k (sqrt g gt^ij)
    return -jnp.einsum("ijj->i", J) / s


def u_point(P, win, q):
    """The 22 Cartesian fields of u at q = (t, x, y, z); with --zero_z, Theta = 0 and Ghat = Gamma~(gt)."""
    U = fields_raw(P, win, q)
    if a.zero_z:
        U = U.at[TH].set(0.0).at[GH].set(gamma_hat(P, win, q))
    return U


E_T = jnp.array([1.0, 0.0, 0.0, 0.0])


def stacks(P, win, Q):
    """(val (n,22), d_t, d_xyz (n,22,3), d_xyz d_xyz of the DD fields (n,11,3,3)) at Q (n,4) by autodiff. The DD
    fields (none of them Theta or Ghat) are differentiated twice from fields_raw, without the nested Gamma~."""
    def one(q):
        f = lambda qq: u_point(P, win, qq)
        v, vt = jax.jvp(f, (q,), (_et(q),))
        g = lambda X: f(_qx(q, X))
        graw = lambda X: fields_raw(P, win, _qx(q, X))[DD]
        return v, vt, jax.jacfwd(g)(q[1:4]), jax.jacfwd(jax.jacfwd(graw))(q[1:4])
    return jax.vmap(one)(Q)


def residual(D):
    return jax.vmap(ns["_ccz4_residual_one"])(*D)


def r_punc(P, win, Q):
    """Distance to the (nearest) puncture: the r of the per-point weights (--move: at the point's time; the weights
    are not differentiated with respect to the trajectory)."""
    if a.move:
        zc = jax.lax.stop_gradient(traj(P, win, Q[:, 0])[0])
        r2 = Q[:, 1] ** 2 + Q[:, 2] ** 2
        return jnp.sqrt(jnp.minimum(r2 + (Q[:, 3] - zc) ** 2, r2 + (Q[:, 3] + zc) ** 2))
    return jnp.min(jnp.sqrt(jnp.sum((Q[:, None, 1:4] - CENS[None]) ** 2, axis=2)), axis=1)


def outer_boost(r, r0, q):
    return 1.0 + (r / r0) ** q if r0 > 0 else jnp.ones_like(r)


def res_weight(r):
    w = outer_boost(r, a.res_r0, a.res_q)
    if a.res_rin > 0:
        w = w * r ** 2 / (a.res_rin ** 2 + r ** 2)
    return w


def ein_gauge_points(res, r):
    """Per-point summand of einstein + gauge."""
    wr = res_weight(r)[:, None]
    e2 = wr * res[:, :18] ** 2
    if a.con_r0 > 0:
        e2 = e2.at[:, 14:18].multiply(outer_boost(r, a.con_r0, a.con_q)[:, None])
    return ns["lam_einstein"] * jnp.mean(e2, axis=1) + ns["lam_gauge"] * a.w_gauge * jnp.mean(wr * res[:, 18:22] ** 2, axis=1)


def ein_gauge(res, r):
    wr = res_weight(r)[:, None]
    e2 = wr * res[:, :18] ** 2
    if a.con_r0 > 0:                                  # rows 14 (Theta), 15-17 (Ghat^i) of the 18 Einstein rows
        e2 = e2.at[:, 14:18].multiply(outer_boost(r, a.con_r0, a.con_q)[:, None])
    return ns["lam_einstein"] * jnp.mean(e2), ns["lam_gauge"] * a.w_gauge * jnp.mean(wr * res[:, 18:22] ** 2)


def sommerfeld(P, win, q):
    """d_t u + c d_r u + c (u - flat)/R of the 22 fields at a point q of the outer sphere |x| = R."""
    f = lambda qq: u_point(P, win, qq)
    v, vt = jax.jvp(f, (q,), (_et(q),))
    vr = jax.jvp(f, (q,), (jnp.concatenate([jnp.zeros(1), q[1:4] / R] + ([jnp.zeros(q.shape[0] - 4)] if q.shape[0] > 4 else [])),))[1]
    return vt + ns["c"] * vr + ns["c"] * (v - FLAT) / R


def parts(P, win, batch):
    Qi, Qe, Qb, Qc, Uic = batch
    e_i, g_i = ein_gauge(residual(stacks(P, win, Qi)), r_punc(P, win, Qi))
    e_e, g_e = ein_gauge(residual(stacks(P, win, Qe)), r_punc(P, win, Qe))
    som = jax.vmap(lambda q: sommerfeld(P, win, q))(Qb)
    if Qi.shape[-1] > 4:                                   # --hard_win: u(t0) is the previous window's end exactly
        ic = jnp.zeros(())
    else:
        ic = ns["lamg0"] * jnp.mean((jax.vmap(lambda q: u_point(P, win, q))(Qc) - Uic) ** 2)
    return dict(einstein=e_i, gauge=g_i, end=ns["lam_tapa"] * (e_e + g_e), bc=ns["lam_bc"] * jnp.mean(som ** 2), ic=ic)


def total(p):
    return sum(p.values())


# ---- points: sing_1d.py's radii around the puncture, cos(theta) uniform --------------------------------
def radii(key, n):
    sizes = [2 * int(f * n / 2) for f in (a.inner_frac, a.core_frac, a.focus_frac)]
    keys = jax.random.split(key, 5)
    rs = [s * jnp.linalg.norm(jax.random.normal(k, (m, 3)), axis=1)
          for k, m, s in zip(keys[:3], sizes, (a.inner_sigma, a.core_sigma, a.focus_sigma))]
    if a.inner_hw > 0:
        rs[0] = a.r_min + a.inner_hw * jnp.abs(jax.random.normal(keys[0], (sizes[0],)))
    rs.append(R * jax.random.uniform(keys[3], (n - sum(sizes),)) ** (1 / 3))
    r = jnp.minimum(jnp.concatenate(rs), R)
    if a.r_min > 0:
        kr = jax.random.fold_in(keys[4], 2)
        r = jnp.where(r < a.r_min, a.r_min * (R / a.r_min) ** jax.random.uniform(kr, r.shape), r)
    return r


MU_FIXED = None if a.theta_fixed is None else float(np.round(np.cos(np.deg2rad(a.theta_fixed)), 15))


def th_share(key, mu):
    """--th_uniform_frac: that share of the points gets theta uniform in (0, pi) (keys of their own: with 0 the
    points are those without the flag)."""
    if a.th_uniform_frac <= 0 or MU_FIXED is not None:
        return mu
    k1, k2 = jax.random.split(jax.random.fold_in(key, 79))
    return jnp.where(jax.random.uniform(k1, mu.shape) < a.th_uniform_frac,
                     jnp.cos(jnp.pi * jax.random.uniform(k2, mu.shape)), mu)


def place(key, t, r, zh=None, th_uniform=False):
    """Points (t, x, 0, z) at distance r from the puncture, cos(theta) uniform; pulled back onto |x| <= R (--z_c).
    zh: the height of the upper puncture at each point's time (two holes; default d/2).
    th_uniform (--n_plane): theta uniform in (0, pi) instead."""
    if th_uniform:
        mu = jnp.cos(jnp.pi * jax.random.uniform(key, r.shape))
    else:
        mu = jax.random.uniform(key, r.shape, minval=-1.0, maxval=1.0) if MU_FIXED is None else jnp.full(r.shape, MU_FIXED)
        mu = th_share(key, mu)
    if NH == 2:                                           # --d: every second point belongs to the second hole,
        zh = jnp.full(r.shape, 0.5 * a.d) if zh is None else zh
        zc = jnp.where(jnp.arange(r.shape[0]) % 2 == 0, zh, -zh)                    # so each cloud is split evenly
    else:
        zc = a.z_c
    X = jnp.stack([r * jnp.sqrt(1.0 - mu ** 2), jnp.zeros_like(r), zc + r * mu], axis=1)
    if a.z_c != 0.0 or NH == 2:
        X = X * jnp.minimum(1.0, R / jnp.linalg.norm(X, axis=1))[:, None]
    if NH == 2 and a.r_min > 0:                           # a point inside the other hole's core: out to its edge
        for sg in (1.0, -1.0):
            c = jnp.stack([jnp.zeros_like(zh), jnp.zeros_like(zh), sg * zh], axis=1)
            xi = X - c
            rc = jnp.linalg.norm(xi, axis=1)
            X = jnp.where((rc < a.r_min)[:, None], c + xi * (a.r_min / jnp.maximum(rc, 1e-12))[:, None], X)
    return jnp.concatenate([t[:, None], X], axis=1)


def draw(key, win, n_int, n_end, n_ic, Uic_fn, P=None, rs_ic=0.0, n_uni=0, n_pl=0):
    """(interior, end slice, outer sphere, hand-off slice, hand-off target). The keys of t and r are sing_1d.py's.
    --move: the clouds are placed about the centres of the current trajectory (P) at each point's time.
    rs_ic: the hand-off radii are moved out by rs_ic - r_min (none inside rs_ic).
    n_uni (--n_uniform): this many more interior points, uniform in the volume between r_min and R and in the
    window's time, appended to the interior ones (keys of their own: the other points are those without it)."""
    t0, t1 = float(win[0]), float(win[1])
    k = jax.random.split(key, 6)
    ka = jax.random.split(k[5], 4)
    ri, re = radii(k[1], n_int), radii(k[2], n_end)
    zh = (lambda t: traj(P, win, t)[0]) if a.move else (lambda t: None)
    ti = t0 + (t1 - t0) * jax.random.uniform(k[0], ri.shape)
    Qi = place(ka[0], ti, ri, zh(ti))
    if n_uni > 0:
        ku = jax.random.split(jax.random.fold_in(key, 77), 3)
        ru = (a.r_min ** 3 + (R ** 3 - a.r_min ** 3) * jax.random.uniform(ku[0], (n_uni,))) ** (1 / 3)
        tu = t0 + (t1 - t0) * jax.random.uniform(ku[1], (n_uni,))
        Qi = jnp.concatenate([Qi, place(ku[2], tu, ru, zh(tu))])
    if n_pl > 0:                                           # --n_plane: uniform in r and in theta
        kp = jax.random.split(jax.random.fold_in(key, 78), 3)
        rp = a.plane_r0 + (R - a.plane_r0) * jax.random.uniform(kp[0], (n_pl,))
        tp = t0 + (t1 - t0) * jax.random.uniform(kp[1], (n_pl,))
        Qi = jnp.concatenate([Qi, place(kp[2], tp, rp, zh(tp), th_uniform=True)])
    Qe = place(ka[1], jnp.full(re.shape, t1), re, zh(jnp.full(re.shape, t1)))
    tb = t0 + (t1 - t0) * jax.random.uniform(k[3], (max(n_end // 2, 8),))
    mub = jax.random.uniform(ka[2], tb.shape, minval=-1.0, maxval=1.0) if MU_FIXED is None else jnp.full(tb.shape, MU_FIXED)
    mub = th_share(ka[2], mub)
    Qb = jnp.stack([tb, R * jnp.sqrt(1.0 - mub ** 2), jnp.zeros_like(tb), R * mub], axis=1)
    ric = radii(k[4], n_ic)
    if rs_ic > 0:                                          # --merge_from, first window: the clouds start at rs_ic
        ric = jnp.minimum(rs_ic + ric - a.r_min, R)
    Qc = place(ka[3], jnp.full(ric.shape, t0), ric, zh(jnp.full(ric.shape, t0)))
    if ACC_NOW is not None:                                # --hard_win: the rows carry the chain's model; no hand-off term
        return (acc_rows(ACC_NOW, Qi), acc_rows(ACC_NOW, Qe), acc_rows(ACC_NOW, Qb), Qc, jnp.zeros((Qc.shape[0], 22)))
    return (Qi, Qe, Qb, Qc, Uic_fn(Qc))


def U0_point(q, cens=None):
    """The initial data at q: one Brill-Lindquist puncture, or two (--d): gt = delta, chi = psi^-4, alpha = 1/psi.
    cens: the same functions about other centres (--move; the data themselves are cens = CENS)."""
    cens = CENS if cens is None else cens
    if IDD is not None:                                    # two punctures with momenta (bbh_id.py)
        return bbh_id.fields(jnp, pack, FLAT, (GT, AT, CHI, AL), dict(IDD, cens=cens), q[1:4])
    if NH == 2:
        psi = 1.0 + jnp.sum(MASS / (2.0 * jnp.sqrt(jnp.sum((q[None, 1:4] - cens) ** 2, axis=1))))
        return FLAT.at[CHI].set(psi ** -4).at[AL].set(1.0 / psi)
    xi = q[1:4] - CEN
    return stpl.lift(jnp, pack, U0_rad(jnp.sqrt(jnp.sum(xi ** 2))), xi)


# ---- report: the radial functions along rays against the 1D reference, the mass, the non-spherical parts ----
REP_R = np.geomspace(0.03, 20.0, 240)
REP_TH = np.array([0.0, 45.0, 90.0, 135.0, 180.0])
REP_N = np.stack([np.sin(np.deg2rad(REP_TH)), np.zeros(5), np.round(np.cos(np.deg2rad(REP_TH)), 15)], axis=1)
REP_N[[0, 4], 0] = 0.0                                    # exactly on the axis


def read_off(U, n):
    """22 fields at a point in the direction n from the puncture -> (the 10 radial functions, 4 non-spherical parts:
    |gt - a delta - b nn|, |At - c delta - d nn| (Frobenius), |Ghat - g n|, |beta - B n|)."""
    out, non = [], []
    for sl in (GT, AT):
        S = unpack(U[sl][None])[0]
        nSn = n @ S @ n
        p = 0.5 * (jnp.trace(S) - nSn)
        out += [p, nSn - p]
        non.append(jnp.sqrt(jnp.sum((S - p * jnp.eye(3) - (nSn - p) * jnp.outer(n, n)) ** 2)))
    g, B = n @ U[GH], n @ U[BETA]
    non += [jnp.sqrt(jnp.sum((U[GH] - g * n) ** 2)), jnp.sqrt(jnp.sum((U[BETA] - B * n) ** 2))]
    return jnp.stack(out + [U[CHI], U[ns["KHAT_IDX"]], U[TH], g, U[AL], B]), jnp.stack(non)


def ray_fn(P, win, t, r, n, c=CEN):
    return read_off(u_point(P, win, jnp.concatenate([jnp.stack([t]), c + r * n])), n)


def mass_ray(P, win, t, r, n, c=CEN):
    """Misner-Sharp m/M - 1 by the spherical formula (sing_1d.py's mass_rad) from the functions read off along a ray."""
    f = ray_fn(P, win, t, r, n, c)[0]
    areal = lambda rr: rr * jnp.sqrt(ray_fn(P, win, t, rr, n, c)[0][0] / ray_fn(P, win, t, rr, n, c)[0][4])
    Rar, dR = jax.jvp(areal, (r,), (1.0,))
    g_rr = (f[0] + f[1]) / f[4]
    K = f[5] + 2.0 * f[6]
    ratio = (f[2] + f[0] * K / 3.0) / f[0]
    return 0.5 * Rar * (1.0 - dR ** 2 / g_rr + Rar ** 2 * ratio ** 2) / MASS - 1.0


def report(P, win, t):
    """(err (5, n_r, 10) against the 1D reference, non-spherical parts (5, n_r, 4), m/M - 1 (5, n_r)) on the rays."""
    j = int(np.argmin(np.abs(REF_T - t)))
    assert abs(REF_T[j] - t) < 1e-6, f"no 1D reference snapshot at t = {t}"
    tt, rr = jnp.asarray(float(t)), jnp.asarray(REP_R)
    f, non = jax.vmap(lambda n: jax.vmap(lambda r: ray_fn(P, win, tt, r, n))(rr))(jnp.asarray(REP_N))
    m = jax.vmap(lambda n: jax.vmap(lambda r: mass_ray(P, win, tt, r, n))(rr))(jnp.asarray(REP_N))
    ref = np.stack([np.interp(REP_R, REF_R, REF_U[j, i]) for i in range(10)], axis=1)
    return np.asarray(f) - ref[None], np.asarray(non), np.asarray(m)


# ---- report with two holes: each hole's neighbourhood against an isolated hole, and a map on the (rho, z) plane ----
G_H, G_NZ, G_NR = 0.1, 160, 80                            # cell-centred grid: z in (-8, 8), rho in (0, 8)
G_Z, G_RHO = -0.5 * G_NZ * G_H + G_H * (np.arange(G_NZ) + 0.5), G_H * (np.arange(G_NR) + 0.5)


def _grid_block(P, win, Q):
    D = stacks(P, win, Q)
    res = residual(D)
    cH, cM = admc.conformal_constraints_from_derivs(ns, *D)
    return D[0], ein_gauge_points(res, r_punc(P, win, Q)), res, cH, cM


grid_jit = jax.jit(lambda P, win, Qb: jax.lax.map(lambda Q: _grid_block(P, win, Q), Qb))


def grid_map(P, win, t):
    """On the grid at time t: the 22 fields, the loss summand q, the 22 residual rows, chi H and chi M (division-free
    constraints). Cells inside a core (no network, no points there) are NaN."""
    zz, rr = np.meshgrid(G_Z, G_RHO, indexing="ij")
    Q = np.stack([np.full(zz.size, float(t)), rr.ravel(), np.zeros(zz.size), zz.ravel()], axis=1)
    out = grid_jit(P, win, jnp.asarray(Q.reshape(16, -1, 4)))
    inside = (np.sqrt(((Q[:, None, 1:4] - cens_np(P, win, t)[None]) ** 2).sum(axis=2)).min(axis=1) < a.r_min).reshape(G_NZ, G_NR)
    names = ("val", "q", "res", "chiH", "chiM")
    G = {}
    for nm, x in zip(names, out):
        x = np.array(x).reshape((G_NZ, G_NR) + x.shape[2:])
        x[inside] = np.nan
        G[nm] = x
    return G


def report2(P, win, t):
    """Two holes. (dif (2, 5, n_r, 10): the ten functions read off around each hole along the five rays minus the 1D
    reference of ONE hole - the difference from an isolated hole, not an error; non (2, 5, n_r, 4): the parts that
    are not spherical about that hole). NaN inside the other hole's core."""
    j = int(np.argmin(np.abs(REF_T - t)))
    assert abs(REF_T[j] - t) < 1e-6, f"no 1D reference snapshot at t = {t}"
    tt, rr = jnp.asarray(float(t)), jnp.asarray(REP_R)
    ref = np.stack([np.interp(REP_R, REF_R, REF_U[j, i]) for i in range(10)], axis=1)
    dif, non = [], []
    cn = cens_np(P, win, t)
    for h in range(2):
        c, co = cn[h], cn[1 - h]
        f, nn_ = jax.vmap(lambda n: jax.vmap(lambda r: ray_fn(P, win, tt, r, n, jnp.asarray(c)))(rr))(jnp.asarray(REP_N))
        X = c[None, None] + REP_R[None, :, None] * REP_N[:, None, :]
        bad = np.sqrt(((X - co) ** 2).sum(axis=2)) < a.r_min
        f, nn_ = np.array(f) - ref[None], np.array(nn_)
        f[bad], nn_[bad] = np.nan, np.nan
        dif.append(f)
        non.append(nn_)
    return np.array(dif), np.array(non)


# ---- --self_check ------------------------------------------------------------------------------------
def invariants(res):
    """(n, 22) rows -> (n, 8) rotation invariants: |gt rows|, |At rows| (Frobenius), chi, Khat, Theta, |Ghat|, alpha, |beta|."""
    fro = lambda v: jnp.sqrt(jnp.sum(unpack(v) ** 2, axis=(1, 2)))
    nrm = lambda v: jnp.sqrt(jnp.sum(v ** 2, axis=1))
    return jnp.stack([fro(res[:, 0:6]), fro(res[:, 6:12]), res[:, 12], res[:, 13], res[:, 14], nrm(res[:, 15:18]),
                      res[:, 18], nrm(res[:, 19:22])], axis=1)


if a.self_check and MERGE:
    Go, Po, wo = OTH
    t1 = T0M + (a.tfinal - T0M) / a.N_window
    win = (jnp.asarray(T0M), jnp.asarray(t1), jnp.asarray(MU_INIT), jnp.asarray(0.0), jnp.asarray(TAU0M))
    P0 = P_init(jax.random.PRNGKey(3))                             # the fresh ansatz: the network's last layer is 0
    net = init_net(jax.random.PRNGKey(3))
    net["params"]["MLP"][f"Dense_{a.layers}"]["kernel"] = 0.1 * jax.random.normal(jax.random.PRNGKey(4), (a.hidden, NF), jnp.float64)
    P = dict(P0, net=net, **({"mu": jnp.array([6.0, -3.0])} if a.tpl_mu else {}))
    tm = T0M + 0.68 * (t1 - T0M)
    rs = np.array([0.26, 0.4, 0.9, 2.5, 7.0, 15.0]) * MU_INIT / MASS
    ths = np.deg2rad([0.0, 20.0, 65.0, 90.0, 140.0, 180.0])
    rr, tt = (v.ravel() for v in np.meshgrid(rs, ths, indexing="ij"))
    sin = np.where(np.isin(tt, [0.0, np.pi]), 0.0, np.sin(tt))
    pts = lambda phi: jnp.asarray(np.stack([np.full_like(rr, tm), rr * sin * np.cos(phi), rr * sin * np.sin(phi), rr * np.cos(tt)], axis=1))
    res_j = jax.jit(lambda P, Q: residual(stacks(P, win, Q)))
    r0, r1 = res_j(P, pts(0.0)), res_j(P, pts(0.9))
    assert bool(jnp.all(jnp.isfinite(r0))), "residual not finite (axis points included)"
    i0, i1 = invariants(r0), invariants(r1)
    print(f"self check of the single hole after {a.merge_from} at t = {tm:g}, {rr.size} points, a random network: largest "
          f"residual row {float(jnp.max(jnp.abs(r0))):.2e}; 1. axisymmetry (the invariants of the residual after a rotation "
          f"by 0.9 rad), max difference {float(jnp.max(jnp.abs(i0 - i1))):.1e}")
    assert float(jnp.max(jnp.abs(i0 - i1))) < 1e-9 * (1.0 + float(jnp.max(jnp.abs(i0))))
    rt = np.array([0.05, 0.1, 0.2, 0.4]) * MU_INIT / MASS           # 2. the template alone near the puncture
    Qt = jnp.asarray(np.stack([np.full(4, tm), rt * np.sin(1.1), np.zeros(4), rt * np.cos(1.1)], axis=1))
    rz = res_j(P0, Qt)
    print("  2. the template alone (network 0) at r = " + ", ".join(f"{v:g}" for v in rt) + ": largest residual row "
          + ", ".join(f"{float(v):.1e}" for v in jnp.max(jnp.abs(rz), axis=1))
          + f" (W = {', '.join(f'{np.exp(-(v / a.r_c) ** a.w_power):.4f}' for v in rt)}: a solution where W = 1)")
    Uic_fn = jax.jit(jax.vmap(lambda q: Go["u_point"](Po, wo, q.at[0].set(wo[1]))))
    b = draw(jax.random.PRNGKey(5), win, 64, 16, 400, Uic_fn, P0, a.merge_rs)      # 3. the hand-off
    Qc, Uic = b[3], b[4]
    rc = np.linalg.norm(np.asarray(Qc[:, 1:4]), axis=1)
    assert bool(jnp.all(jnp.isfinite(Uic))) and rc.min() >= a.merge_rs - 1e-12 and np.allclose(np.asarray(Qc[:, 0]), T0M)
    dU = np.asarray(jax.jit(jax.vmap(lambda q: u_point(P0, win, q)))(Qc) - Uic)
    grp = (("gt", GT), ("At", AT), ("chi", slice(CHI, CHI + 1)), ("Khat", slice(ns["KHAT_IDX"], ns["KHAT_IDX"] + 1)),
           ("Ghat", GH), ("alpha", slice(AL, AL + 1)), ("beta", BETA))
    print(f"  3. hand-off: {rc.size} points at |x| = {rc.min():.3f} .. {rc.max():.2f} (none inside {a.merge_rs:g}), the "
          "two-hole state finite; the fresh ansatz minus it, rms: " + ", ".join(
              f"{nm} {np.sqrt((dU[:, sl] ** 2).mean()):.2e}" for nm, sl in grp)
          + "; at |x| > 10: " + ", ".join(f"{nm} {np.sqrt((dU[rc > 10][:, sl] ** 2).mean()):.2e}" for nm, sl in grp))
    w, unr = ns["flatten_util"].ravel_pytree(P)                     # 4. the gradient of the loss
    v, g = jax.value_and_grad(lambda ww: total(parts(unr(ww), win, b)))(w)
    gp = unr(g)
    print(f"  4. loss {float(v):.3e}, its gradient: {int(jnp.sum(~jnp.isfinite(g)))} non-finite entries of {g.size}"
          + (f"; d/d(q1, q2) of the mass = {float(gp['mu'][0]):+.2e}, {float(gp['mu'][1]):+.2e}" if a.tpl_mu else ""))
    assert bool(jnp.isfinite(v)) and bool(jnp.all(jnp.isfinite(g)))
    print("self check passed")
    sys.exit(0)


MUD0M = 0.0                                                # --merge_from: d mu/dt of the template at the hand-off
if MERGE and a.fit_tpl != "none" and os.path.exists(os.path.join(a.out, "settings.json")) and any(
        f.startswith("window_") and f.endswith(".pkl") for f in os.listdir(a.out)):   # resumed: the fit made at its start
    _o = json.load(open(os.path.join(a.out, "settings.json")))
    MU_INIT, MUD0M, TAU0M = float(_o["mu_init"]), float(_o.get("mud_init", 0.0)), float(_o["merge_tau"])
    print(f"--fit_tpl: resumed with the fitted template start mu0 {MU_INIT:.5f}, d mu/dt {MUD0M:+.5f}, tau0 {TAU0M:.5f}", flush=True)
if MERGE and a.fit_tpl != "none" and not (os.path.isdir(a.out) and any(       # not once the run has a window
        f.startswith("window_") and f.endswith(".pkl") for f in os.listdir(a.out))):
    Go, Po, wo = OTH
    FIT_RS = a.fit_rs if a.fit_rs > 0 else a.merge_rs
    t1f = T0M + (a.tfinal - T0M) / a.N_window
    P0f = P_init(jax.random.PRNGKey(3))                    # network 0: the template and the tail alone
    bf = draw(jax.random.PRNGKey(11), (jnp.asarray(T0M), jnp.asarray(t1f), jnp.asarray(MU_INIT), jnp.asarray(0.0),
                                       jnp.asarray(TAU0M)), 8, 8, a.fit_n, lambda Q: Q, P0f, FIT_RS)
    Qf = bf[3]
    if a.fit_tpl == "window":                              # times all over the two-hole run's last window
        tf = wo[0] + (wo[1] - wo[0]) * jax.random.uniform(jax.random.PRNGKey(12), (Qf.shape[0],), jnp.float64)
        Qf = Qf.at[:, 0].set(tf)
    Uf = jax.jit(jax.vmap(lambda q: Go["u_point"](Po, wo, q)))(Qf)
    rf = np.linalg.norm(np.asarray(Qf[:, 1:4]), axis=1)

    def _model(pp):
        win = (jnp.asarray(T0M), jnp.asarray(t1f), pp[0], pp[1], pp[2])
        return jax.vmap(lambda q: u_point(P0f, win, q))(Qf)

    res_f = jax.jit(lambda pp: ((_model(pp) - Uf) / np.sqrt(Qf.shape[0])).ravel())
    cost = lambda pp: float(jnp.sum(res_f(pp) ** 2))
    p_old = jnp.array([MU_INIT, 0.0, TAU0M])
    grid = [(m, tt) for m in np.linspace(0.8, 1.3, 11) * a.mu_init for tt in np.linspace(0.5, 1.5, 21) * TAU0M]
    cg = [cost(jnp.array([m, 0.0, tt])) for m, tt in grid]
    pp = jnp.array([grid[int(np.argmin(cg))][0], 0.0, grid[int(np.argmin(cg))][1]])
    free = np.array([1.0, 1.0 if a.fit_tpl == "window" else 0.0, 1.0])
    jac_f = jax.jit(jax.jacfwd(res_f))
    lam, c = 1e-3, cost(pp)
    for it in range(60):                                   # Levenberg-Marquardt on 2 or 3 parameters
        rr, J = res_f(pp), jac_f(pp) * free
        A, g = J.T @ J, J.T @ rr
        A = A + jnp.diag(jnp.where(free > 0, 0.0, 1.0))
        step = -jnp.linalg.solve(A + lam * jnp.diag(jnp.diag(A)), g)
        cn = cost(pp + step)
        if cn < c:
            pp, lam, dc, c = pp + step, lam / 3.0, c - cn, cn
            if dc < 1e-12 * c:
                break
        else:
            lam *= 4.0
    grp = (("gt", GT), ("At", AT), ("chi", slice(CHI, CHI + 1)), ("Khat", slice(ns["KHAT_IDX"], ns["KHAT_IDX"] + 1)),
           ("Ghat", GH), ("alpha", slice(AL, AL + 1)), ("beta", BETA))

    def _jump(p_):
        d = np.asarray(_model(p_) - Uf)
        return ", ".join(f"{nm} {np.sqrt((d[:, sl_] ** 2).mean()):.2e}" for nm, sl_ in grp)

    print(f"--fit_tpl {a.fit_tpl}: {Qf.shape[0]} points at |x| = {rf.min():.3f} .. {rf.max():.2f}"
          + (f", t = {float(wo[0]):g} .. {float(wo[1]):g}" if a.fit_tpl == "window" else f", t = {T0M:g}"), flush=True)
    print(f"  before: mu0 {MU_INIT:.5f}, tau0 {TAU0M:.5f}: cost {cost(p_old):.3e}; rms jump {_jump(p_old)}", flush=True)
    print(f"  grid best: mu0 {grid[int(np.argmin(cg))][0]:.4f}, tau0 {grid[int(np.argmin(cg))][1]:.4f}: cost {min(cg):.3e}", flush=True)
    print(f"  after ({it + 1} LM steps): mu0 {float(pp[0]):.5f}, d mu/dt {float(pp[1]):+.5f}, tau0 {float(pp[2]):.5f}: "
          f"cost {c:.3e}; rms jump {_jump(pp)}", flush=True)
    for lo, hi in ((FIT_RS, 2.0), (2.0, 5.0), (5.0, R + 1.0)):
        m_ = (rf >= lo) & (rf < hi)
        if m_.sum() > 10:
            d0, d1 = np.asarray(_model(p_old) - Uf)[m_], np.asarray(_model(pp) - Uf)[m_]
            print(f"  |x| in [{lo:g}, {min(hi, R):g}) ({m_.sum()} points), rms jump before / after: " + ", ".join(
                f"{nm} {np.sqrt((d0[:, sl_] ** 2).mean()):.1e} / {np.sqrt((d1[:, sl_] ** 2).mean()):.1e}" for nm, sl_ in grp), flush=True)
    MU_INIT, MUD0M, TAU0M = float(pp[0]), float(pp[1]), float(pp[2])
    if a.fit_only:
        sys.exit(0)


if a.self_check:
    win = win_first(a.tfinal / a.N_window)
    TRJ = {"traj": jnp.array([0.4, -0.5])} if a.move else {}      # --move: a (large) test trajectory
    if a.tpl_mu:
        TRJ["mu"] = jnp.array([6.0, -3.0])                         # mu changes by 0.03 over the window
    net = init_net(jax.random.PRNGKey(3))
    last = f"Dense_{a.layers}"
    net["params"]["MLP"][last]["kernel"] = 0.1 * jax.random.normal(jax.random.PRNGKey(4), (a.hidden, NF), jnp.float64)
    P = dict({"net": net}, **TRJ)
    tm = 0.68 * float(win[1])
    rs = np.array([0.26, 0.4, 0.9, 2.5, 7.0, 15.0])
    ths = np.deg2rad([0.0, 20.0, 65.0, 90.0, 140.0, 180.0])
    rr, tt = np.meshgrid(rs, ths, indexing="ij")
    rr, tt = rr.ravel(), tt.ravel()
    sin = np.where(np.isin(tt, [0.0, np.pi]), 0.0, np.sin(tt))

    def pts(phi):
        return jnp.asarray(np.stack([np.full_like(rr, tm), rr * sin * np.cos(phi), rr * sin * np.sin(phi),
                                     a.z_c + rr * np.cos(tt)], axis=1))
    res_j = jax.jit(lambda P, Q: residual(stacks(P, win, Q)))
    rel = lambda x, y: float(jnp.max(jnp.abs(x - y) / (jnp.abs(y) + 1e-3 * jnp.max(jnp.abs(y), axis=0, keepdims=True) + 1e-300)))
    r0 = res_j(P, pts(0.0))
    print(f"self check at t = {tm:g}, {rr.size} points (r = {rs.tolist()}, theta = 0 .. 180), a random network"
          + (" (--spherical)" if a.spherical else "") + f"; largest residual row {float(jnp.max(jnp.abs(r0))):.2e}")
    assert bool(jnp.all(jnp.isfinite(r0))), "residual not finite (axis points included)"
    for phi in (0.9, 2.3):
        print(f"  1. axisymmetry: rotation by {phi} rad about z, largest relative change of the 8 invariants of the residual "
              f"{rel(invariants(res_j(P, pts(phi))), invariants(r0)):.1e}")
    if a.spherical:
        I0 = np.asarray(invariants(r0)).reshape(len(rs), len(ths), 8)
        print(f"  2. sphericity (--spherical): largest relative spread of the invariants over theta "
              f"{float(np.max(np.abs(I0 - I0[:, 3:4]) / (np.abs(I0[:, 3:4]) + 1e-3 * np.abs(I0).max(axis=(0, 1))))):.1e}")
    comp = [(i, j) for i, j in ns["CCZ4_METRIC3_COMPONENTS"]]          # packed order of a symmetric tensor
    par = [(-1) ** ((i == 0) + (j == 0)) for i, j in comp]              # parity in x of the component, y = 0
    sym_y = [(i == 1) != (j == 1) for i, j in comp]                    # components with one index y: zero at y = 0
    even = np.array([p_ > 0 and not y_ for p_, y_ in zip(par, sym_y)] * 2 + [True] * 3 + [False, False, True, True, False, False, True])
    odd = np.array([p_ < 0 and not y_ for p_, y_ in zip(par, sym_y)] * 2 + [False] * 3 + [True, False, False, False, True, False, False])
    zero = ~(even | odd)
    for th in (0.0, np.pi):
        rax = np.array([0.3, 1.0, 5.0])
        q0 = np.stack([np.full(3, tm), np.zeros(3), np.zeros(3), a.z_c + rax * np.cos(th)], axis=1)
        ra = np.asarray(res_j(P, jnp.asarray(q0)))
        line = []
        for eps in (1e-1, 1e-2, 1e-3):
            q = q0.copy()
            q[:, 1] = eps
            d = np.abs(np.asarray(res_j(P, jnp.asarray(q))) - ra)
            line.append(f"rho {eps:g}: even rows {d[:, even].max():.1e}, odd rows {d[:, odd].max():.1e}")
        print(f"  3. axis, theta = {np.rad2deg(th):g}: max |residual(rho) - residual(0)|, " + "; ".join(line)
              + f"  (even rows fall as rho^2, odd rows as rho); rows that vanish at y = 0: {np.abs(ra[:, zero]).max():.1e}; "
              f"odd rows on the axis: {np.abs(ra[:, odd]).max():.1e}")
    q = pts(0.0).at[:, 0].set(0.0)
    d0 = jax.vmap(lambda qq: u_point(P, win, qq) - U0_point(qq))(q)
    print(f"  4. initial condition: max |u(0) - U0| over the 22 fields {float(jnp.max(jnp.abs(d0))):.1e}")
    if NH == 2:
        Pz = dict({"net": init_net(jax.random.PRNGKey(3))}, **TRJ)   # last layer zero: the superposed templates alone
        qa = pts(0.0)
        qb = qa.at[:, 3].multiply(-1.0)
        Ia, Ib = invariants(res_j(Pz, qa)), invariants(res_j(Pz, qb))
        print(f"  5. two holes, network off: reflection z -> -z, largest relative change of the invariants {rel(Ib, Ia):.1e}; "
              f"largest residual row of the superposed templates at t = {tm:g}: {float(jnp.max(jnp.abs(res_j(Pz, qa)))):.2e}")
        qn = np.asarray(qa).copy()
        qn[:, 0] = 0.0
        H0 = np.asarray(admc.conformal_constraints_from_derivs(ns, *stacks(Pz, win, jnp.asarray(qn)))[0])
        print(f"  6. two holes: chi H of the initial data (Brill-Lindquist: 0), max {np.abs(H0).max():.1e}")
    if a.move and IDD is None:
        # 7. A time-dependent translation of the coordinates, x -> x + c(t), maps a solution to a solution with the
        # shift beta - dc/dt. So with BOTH centres translated together and the shift term everywhere (om = 1), the
        # residual of rows 0 - 18 must equal the residual of the fixed centres, and the shift rows change by
        # -d2c/dt2 - eta dc/dt along z (the Gamma driver is not covariant). Network off; the trajectory passes
        # through the fixed positions at the time of the check. (Not with --id_file: the mirror average of the
        # solved u is about the origin.)
        Ps = dict(P_init(jax.random.PRNGKey(3)), **({"mu": TRJ["mu"]} if a.tpl_mu else {}))
        r_fix = np.asarray(res_j(Ps, pts(0.0)))
        Aq, Bq, v0 = 0.4, -0.5, 0.3
        _DBG["rigid"] = True
        wr = (win[0], win[1], jnp.asarray(-(v0 * tm + Aq * tm ** 2 + Bq * tm ** 3)), jnp.asarray(v0)) + tuple(win[4:])
        Pr = dict(Ps, traj=jnp.array([Aq, Bq]))
        r_mov = np.asarray(jax.jit(lambda P, Q: residual(stacks(P, wr, Q)))(Pr, pts(0.0)))
        _DBG["rigid"] = False
        vc, ac = -(v0 + 2 * Aq * tm + 3 * Bq * tm ** 2), -(2 * Aq + 6 * Bq * tm)
        exp_z = -ac - float(ns["eta_shift"]) * vc
        dd = np.abs(r_mov - r_fix)
        print(f"  7. --move, both centres translated together with velocity {vc:+.3f} and acceleration {ac:+.3f} (network off): "
              f"max |residual - residual of the fixed centres|, rows 0 - 18: {dd[:, :19].max():.1e}, shift rows x, y: "
              f"{dd[:, 19:21].max():.1e}; shift row z: change {np.min(r_mov[:, 21] - r_fix[:, 21]):+.6f} .. "
              f"{np.max(r_mov[:, 21] - r_fix[:, 21]):+.6f}, expected -d2c/dt2 - eta dc/dt = {exp_z:+.6f}")
    if a.move:
        # 9. The gradient of the loss with respect to all parameters is finite, also with the template mass above
        # the table's (points inside the scaled core radius) and a trajectory under way.
        P9 = dict(P, **({"mu": jnp.array([60.0, 0.0])} if a.tpl_mu else {}))
        b9 = draw(jax.random.PRNGKey(5), win, 96, 32, 32, jax.vmap(U0_point), P9)
        w9, unr9 = ns["flatten_util"].ravel_pytree(P9)
        v9, g9 = jax.value_and_grad(lambda ww: total(parts(unr9(ww), win, b9)))(w9)
        gp = unr9(g9)
        rin9 = a.r_in * float(mu_of(P9, win, win[1])[0]) / MASS if a.tpl_mu else a.r_in
        print(f"  9. gradient of the loss on a small draw (random network, trajectory under way"
              + (f", template mass up to {float(mu_of(P9, win, win[1])[0]):.3f}: scaled core radius {rin9:.3f}, "
                 f"{int(jnp.sum(r_punc(P9, win, b9[0]) < rin9))} of {b9[0].shape[0]} interior points inside it" if a.tpl_mu else "")
              + f"): loss {float(v9):.3e}, non-finite gradient entries {int(jnp.sum(~jnp.isfinite(g9)))} of {g9.size}; "
              f"d loss / d (A, B) = {np.asarray(gp['traj'])}" + (f", d loss / d (q1, q2) = {np.asarray(gp['mu'])}" if a.tpl_mu else ""))
    # 8. The scaling of the table with the mass: the table alone (one hole, no blending) at mass lam m0, evaluated at
    # (lam t, lam x), must have the residual of the table at (t, x) up to powers of lam: the table's own accuracy.
    # Not the shift rows: the damping eta beta of the Gamma driver has a length (eta = 0.1), so they keep a
    # residual eta beta (1 - 1/lam).
    def tab_res(lam, inv, Q):
        def f(q):
            r = jnp.sqrt(jnp.sum(q[1:4] ** 2))
            return stpl.lift(jnp, pack, radial(q[0] / lam, r / lam) * (1.0 + inv * (1.0 / lam - 1.0)), q[1:4])

        def one(q):
            v, vt = jax.jvp(f, (q,), (E_T,))
            g = lambda X: f(jnp.concatenate([q[:1], X]))
            return v, vt, jax.jacfwd(g)(q[1:]), jax.jacfwd(jax.jacfwd(lambda X: g(X)[DD]))(q[1:])
        rr_ = np.abs(np.asarray(residual(jax.vmap(one)(Q))))
        return f"{rr_[:, :19].max():.1e} (shift rows {rr_[:, 19:].max():.1e})"
    r8, th8 = np.meshgrid([0.3, 0.6, 1.2, 2.2], np.deg2rad([20.0, 65.0, 140.0]), indexing="ij")
    Q8 = np.stack([np.full(r8.size, 0.5), r8.ravel() * np.sin(th8.ravel()), 0 * r8.ravel(), r8.ravel() * np.cos(th8.ravel())], axis=1)
    lam8 = 1.3
    only_k = jnp.zeros(10).at[jnp.array([5, 6, 7])].set(1.0)
    print(f"  8. mass scaling of the table (one hole, the table alone, t = 0.5, r = 0.3 .. 2.2): largest residual of rows 0 - 18 at mass "
          f"m0 {tab_res(1.0, MU_INV, jnp.asarray(Q8))}; at mass {lam8} m0 and (lam t, lam x), 1/lam on c, d, Khat, Theta, g: "
          f"{tab_res(lam8, MU_INV, jnp.asarray(lam8 * Q8))}; with 1/lam on Khat, Theta, g only: "
          f"{tab_res(lam8, only_k, jnp.asarray(lam8 * Q8))}")
    sys.exit(0)


# ---- --eval_geom: horizons and quasi-local masses ---------------------------------------------------------
def phys(P, win, t, X):
    """Physical 3-metric gamma_ij = gt_ij / chi and K_ij = (At_ij + gt_ij K / 3) / chi at (t, X), K = Khat + 2 Theta."""
    U = fields_raw(P, win, jnp.concatenate([jnp.stack([t]), X]))
    gt, At = unpack(U[GT][None])[0], unpack(U[AT][None])[0]
    K = U[ns["KHAT_IDX"]] + (0.0 if a.zero_z else 2.0 * U[TH])
    return gt / U[CHI], (At + gt * K / 3.0) / U[CHI]


def leg(mu, coef):
    """sum_l coef_l P_l(mu) by the recurrence."""
    p0, p1, out = 1.0, mu, coef[0] + coef[1] * mu
    for l in range(2, coef.shape[0]):
        p0, p1 = p1, ((2 * l - 1) * mu * p1 - (l - 1) * p0) / l
        out = out + coef[l] * p1
    return out


def expansion(P, win, t, c, coef, X):
    """At the point X of the surface r = h(cos theta) about c (h = leg(., coef)): (H, Pk), H = D_i s^i the mean
    curvature in the slice (s the unit normal towards larger r), Pk = K - K_ij s^i s^j. The expansion of the outgoing
    null normal is H - Pk, of the ingoing one -H - Pk."""
    def F(Y):
        xi = Y - c
        r = jnp.sqrt(jnp.sum(xi ** 2))
        return r - leg(xi[2] / r, coef)

    def dens(Y):                                           # sqrt(gamma) s^i
        g, _ = phys(P, win, t, Y)
        up = jnp.linalg.solve(g, jax.grad(F)(Y))
        return jnp.sqrt(jnp.linalg.det(g)) * up / jnp.sqrt(jax.grad(F)(Y) @ up)
    g, Kij = phys(P, win, t, X)
    sg = jnp.sqrt(jnp.linalg.det(g))
    s_up = dens(X) / sg
    return jnp.trace(jax.jacfwd(dens)(X)) / sg, jnp.trace(jnp.linalg.solve(g, Kij)) - s_up @ Kij @ s_up


_EPS3 = np.zeros((3, 3, 3))
for _i, _j, _k, _s in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)):
    _EPS3[_i, _j, _k] = _s


def curvature(P, win, t, X, want_eb=False):
    """4D curvature invariants at (t, X) from the slice's gamma_ij and K_ij (vacuum). With the electric and magnetic
    parts of the Weyl tensor with respect to the slice's normal,
        E_ij = R_ij + K K_ij - K_ik K^k_j,   B_ij = eps_i^kl D_k K_lj   (symmetric trace-free parts taken),
    and Q = E + i B:  I = Q^i_j Q^j_i / 2,  J = -Q^i_j Q^j_k Q^k_i / 6. Returns
        the Kretschmann scalar R_abcd R^abcd = 8 (E_ij E^ij - B_ij B^ij) = 16 Re I   (48 M^2 / R^6 for Schwarzschild),
        |27 J^2 / I^3 - 1|, the speciality index minus 1 (0 where the Weyl tensor is of type D, as for one hole),
        E_ij B^ij = Im I (the second quadratic invariant; 0 for a twist-free axisymmetric spacetime),
        the trace of E (the Hamiltonian constraint R + K^2 - K_ij K^ij, removed from E)."""
    gam = lambda Y: phys(P, win, t, Y)[0]
    kij = lambda Y: phys(P, win, t, Y)[1]

    def chris(Y):                                          # Gamma^k_ij
        dg = jax.jacfwd(gam)(Y)                            # dg[i, j, k] = d_k gamma_ij
        low = 0.5 * (jnp.transpose(dg, (0, 2, 1)) + dg - jnp.transpose(dg, (2, 0, 1)))      # Gamma_l ij as [l, i, j]
        return jnp.einsum("kl,lij->kij", jnp.linalg.inv(gam(Y)), low)
    G, dG = chris(X), jax.jacfwd(chris)(X)                 # dG[k, i, j, l] = d_l Gamma^k_ij
    ric = (jnp.einsum("kijk->ij", dG) - jnp.einsum("kikj->ij", dG) + jnp.einsum("kkl,lij->ij", G, G)
           - jnp.einsum("kjl,lik->ij", G, G))
    g, K, dK = gam(X), kij(X), jax.jacfwd(kij)(X)          # dK[l, j, k] = d_k K_lj
    gi = jnp.linalg.inv(g)
    DK = jnp.transpose(dK, (2, 0, 1)) - jnp.einsum("mkl,mj->klj", G, K) - jnp.einsum("mkj,lm->klj", G, K)   # D_k K_lj
    E = ric + jnp.trace(gi @ K) * K - K @ gi @ K
    E = 0.5 * (E + E.T)
    ham = jnp.trace(gi @ E)
    Bm = jnp.einsum("ikl,klj->ij", jnp.sqrt(jnp.linalg.det(g)) * jnp.einsum("imn,km,ln->ikl", jnp.asarray(_EPS3), gi, gi), DK)
    Bm = 0.5 * (Bm + Bm.T)
    if want_eb:                                            # the trace-free E_ij, B_ij (lower indices) and gamma_ij
        return g, E - g * ham / 3.0, Bm - g * jnp.trace(gi @ Bm) / 3.0
    Q = gi @ (E - g * ham / 3.0) + 1j * (gi @ (Bm - g * jnp.trace(gi @ Bm) / 3.0))
    I, J = 0.5 * jnp.trace(Q @ Q), -jnp.trace(Q @ Q @ Q) / 6.0
    return 16.0 * jnp.real(I), jnp.abs(27.0 * J ** 2 / I ** 3 - 1.0), jnp.imag(I), ham


def psi4(P, win, t, X, ingoing=False):
    """Psi_4 = (E_ij - i B_ij) mbar^i mbar^j at X = (r sin th, 0, r cos th), in the tetrad made orthonormal with the
    slice's metric from the coordinate directions r, theta, phi (Gram-Schmidt in that order): mbar = (e_th - i e_ph)/sqrt 2.
    Far from the source, Psi_4 = d^2/dt^2 (h_+ - i h_x) / 2 with this sign convention (axisymmetric head-on: real,
    h_x = 0; Im Psi_4 is a check). ingoing: Psi_0 = (E_ij - i B_ij) m^i m^j of the same tetrad instead - the INGOING
    radiation (for a purely outgoing wave it falls like 1/r^5; a reflection at the outer sphere shows in it)."""
    g, E, B = curvature(P, win, t, X, want_eb=True)
    r = jnp.sqrt(jnp.sum(X ** 2))
    ct, st = X[2] / r, X[0] / r
    ip = lambda u, v: u @ g @ v
    er = X / r
    er = er / jnp.sqrt(ip(er, er))
    vt = jnp.stack([ct, 0.0, -st])
    et = vt - ip(vt, er) * er
    et = et / jnp.sqrt(ip(et, et))
    vp = jnp.array([0.0, 1.0, 0.0])
    ep = vp - ip(vp, er) * er - ip(vp, et) * et
    ep = ep / jnp.sqrt(ip(ep, ep))
    mb = (et - 1j * ep) / jnp.sqrt(2.0)
    if ingoing:
        mb = jnp.conj(mb)
    return mb @ (E - 1j * B) @ mb


def surf_point(c, coef, th):
    return c + leg(jnp.cos(th), coef) * jnp.stack([jnp.sin(th), 0.0, jnp.cos(th)])


if a.eval_geom:
    NL, NQ = a.geom_nl, 64
    MU_C = jnp.asarray(np.polynomial.legendre.leggauss(NL)[0])            # collocation nodes of the horizon equation
    xq, wq = np.polynomial.legendre.leggauss(NQ)
    TH_Q, W_Q = jnp.asarray(0.5 * np.pi * (xq + 1.0)), jnp.asarray(0.5 * np.pi * wq)     # quadrature in theta on (0, pi)
    TH_E = jnp.asarray(np.linspace(0.25 * np.pi, 0.75 * np.pi, 201))

    def colloc(P, win, t, c, coef):
        def one(mu):
            H, Pk = expansion(P, win, t, c, coef, surf_point(c, coef, jnp.arccos(mu)))
            return H - Pk
        return jax.vmap(one)(MU_C)
    newton_jit = jax.jit(lambda P, win, t, c, coef: (colloc(P, win, t, c, coef),
                                                     jax.jacfwd(lambda cf: colloc(P, win, t, c, cf))(coef)))

    def surface(P, win, t, c, coef):
        """(area, Hawking mass, polar circumference, largest circumference about the axis, rms of the outgoing
        expansion) of the surface r = h(cos theta) about c. Hawking mass = sqrt(A/16 pi) (1 - (1/16 pi) int (H^2 -
        Pk^2) dA): the irreducible mass on an apparent horizon, the Misner-Sharp mass on a sphere of symmetry."""
        def one(th):
            X, Xt = jax.jvp(lambda q: surf_point(c, coef, q), (th,), (1.0,))
            g, _ = phys(P, win, t, X)
            H, Pk = expansion(P, win, t, c, coef, X)
            return jnp.sqrt(Xt @ g @ Xt), jnp.sqrt(g[1, 1]) * (X[0] - c[0]), H, Pk
        st, sp, H, Pk = jax.vmap(one)(TH_Q)
        A = 2.0 * jnp.pi * jnp.sum(W_Q * st * sp)
        I = 2.0 * jnp.pi * jnp.sum(W_Q * (H ** 2 - Pk ** 2) * st * sp)

        def circ(th):                                      # proper length of the circle about the axis at theta
            X = surf_point(c, coef, th)
            return 2.0 * jnp.pi * jnp.sqrt(phys(P, win, t, X)[0][1, 1]) * (X[0] - c[0])
        ce = jax.vmap(circ)(TH_E)                          # its maximum: the grid's, refined by a parabola
        i = jnp.clip(jnp.argmax(ce), 1, TH_E.shape[0] - 2)
        y0, y1, y2 = ce[i - 1], ce[i], ce[i + 1]
        cmax = y1 - 0.125 * (y2 - y0) ** 2 / jnp.minimum(y2 - 2.0 * y1 + y0, -1e-300)
        return (A, jnp.sqrt(A / (16.0 * jnp.pi)) * (1.0 - I / (16.0 * jnp.pi)), 2.0 * jnp.sum(W_Q * st),
                cmax, jnp.sqrt(2.0 * jnp.pi * jnp.sum(W_Q * (H - Pk) ** 2 * st * sp) / A))
    surface_jit = jax.jit(surface)
    curv_jit = jax.jit(lambda P, win, t, Xb: jax.lax.map(lambda Xs: jax.vmap(lambda X: curvature(P, win, t, X))(Xs), Xb))
    hor_curv_jit = jax.jit(lambda P, win, t, c, coef: jax.vmap(lambda th: curvature(P, win, t, surf_point(c, coef, th))[0])(TH_Q))
    PSI_R = np.array([float(v) for v in a.psi4_r.split(",")])
    PSI_MU, PSI_W = np.polynomial.legendre.leggauss(32)           # cos(theta) nodes and weights on the spheres
    _sh = {2: 1.0 - PSI_MU ** 2, 3: (1.0 - PSI_MU ** 2) * PSI_MU, 4: (1.0 - PSI_MU ** 2) * (7.0 * PSI_MU ** 2 - 1.0)}
    PSI_Y = np.stack([_sh[l] / np.sqrt(2.0 * np.pi * np.sum(PSI_W * _sh[l] ** 2)) for l in (2, 3, 4)])   # -2Y_l0, unit norm
    _st = np.sqrt(1.0 - PSI_MU ** 2)
    PSI_X = jnp.asarray(np.concatenate([np.stack([r * _st, 0.0 * _st, r * PSI_MU], axis=1) for r in PSI_R]))
    psi4_jit = jax.jit(lambda P, win, t: jax.lax.map(lambda X: psi4(P, win, t, X), PSI_X))
    RAY_Z = np.linspace(-a.ray_z, a.ray_z, 161)
    RAY_R = np.linspace(0.05, a.ray_r, 200)
    RAY_XA = jnp.asarray(np.stack([0.0 * RAY_Z, 0.0 * RAY_Z, RAY_Z], axis=1))          # the axis
    RAY_XE = jnp.asarray(np.stack([RAY_R, 0.0 * RAY_R, 0.0 * RAY_R], axis=1))          # the equator z = 0
    ray_curv_jit = jax.jit(lambda P, win, t, X: jax.lax.map(
        lambda x: (lambda c: jnp.stack([c[0], c[1], c[3]]))(curvature(P, win, t, x)), X))
    ray_psi4_jit = jax.jit(lambda P, win, t: jax.lax.map(lambda x: psi4(P, win, t, x), RAY_XE))
    ray_psi0_jit = jax.jit(lambda P, win, t: jax.lax.map(lambda x: psi4(P, win, t, x, ingoing=True), RAY_XE))

    def psi4_modes(P, win, t):
        """Psi_4 on the spheres (nr, 32) and its modes (nr, 3) = 2 pi int Psi_4 -2Y_l0 d cos(theta), l = 2, 3, 4."""
        v = np.asarray(psi4_jit(P, win, t)).reshape(PSI_R.size, PSI_MU.size)
        return v, 2.0 * np.pi * np.einsum("rk,k,lk->rl", v, PSI_W, PSI_Y)


    # ---- the two clocks (2026-12-29, the user: "Different gauges use different times") ----------------------
    # A mode's frequency is defined in the Killing time of the final hole; the network's coordinate time t is that
    # time only if its gauge is stationary with d/dt the Killing vector of unit norm far away. Two measures of
    # d(Killing time)/dt that do not assume it:
    def hor_clock(P, win, t, c, coef):
        """On the surface r = h(cos theta) about c, at the quadrature angles TH_Q: (kappa, vn, -g_tt, w).
        l = d/dt + V^i d/dx^i, V = alpha s - beta, is the outgoing null normal alpha (n + s) of the surface (s its unit
        normal in the slice), the one with l^t = 1: its parameter is t. kappa is its non-affinity,
            l^a nabla_a l^b = kappa l^b,   kappa = l(ln alpha) + s^i d_i alpha - alpha K_ij s^i s^j
        (K_ij = -nabla_i n_j). On a Killing horizon the generator d/dv of Killing time v (unit norm far away) has
        kappa = 1 / (4 M); with l = f d/dv, kappa = f / (4 M) + d ln f / dt, so f = dv/dt follows from kappa
        (proper time does not exist on the horizon: it is null). vn = alpha - beta^i s_i: the proper speed, per unit
        t, at which l crosses the coordinate surface r = h (zero where the horizon is at rest in the coordinates and
        null); -g_tt = alpha^2 - beta_i beta^i (zero where d/dt is null); w: the area element (weights W_Q included)."""
        def lap(tt, Y):
            return fields_raw(P, win, jnp.concatenate([jnp.stack([tt]), Y]))[AL]

        def one(th):
            X, Xt = jax.jvp(lambda q: surf_point(c, coef, q), (th,), (1.0,))

            def F(Y):
                xi = Y - c
                r = jnp.sqrt(jnp.sum(xi ** 2))
                return r - leg(xi[2] / r, coef)
            g, Kij = phys(P, win, t, X)
            dF = jax.grad(F)(X)
            up = jnp.linalg.solve(g, dF)
            s = up / jnp.sqrt(dF @ up)
            U = fields_raw(P, win, jnp.concatenate([jnp.stack([t]), X]))
            al, be = U[AL], U[BETA]
            dal, dtal = jax.grad(lap, argnums=1)(t, X), jax.grad(lap, argnums=0)(t, X)
            V = al * s - be
            kap = (dtal + V @ dal) / al + s @ dal - al * (s @ Kij @ s)
            return kap, al - be @ g @ s, al ** 2 - be @ g @ be, jnp.sqrt(Xt @ g @ Xt) * jnp.sqrt(g[1, 1]) * (X[0] - c[0])
        kap, vn, gtt, w = jax.vmap(one)(TH_Q)
        return kap, vn, gtt, 2.0 * jnp.pi * W_Q * w
    hor_clock_jit = jax.jit(hor_clock)

    def sph_clock(P, win, t):
        """-g_tt = alpha^2 - beta_i beta^i at the nodes of the Psi_4 spheres (nr, 32): the square of the proper time
        per unit t of the observer at rest in the coordinates. In Schwarzschild, for an observer at areal radius
        R(t): -g_tt = F (dT/dt)^2 - (dR/dt)^2 / F, F = 1 - 2 M / R, T the Killing time; with the spheres' areas
        (sph_area) this gives dT/dt and the retarded time u = T - r_*(R)."""
        def one(X):
            U = fields_raw(P, win, jnp.concatenate([jnp.stack([t]), X]))
            return U[AL] ** 2 - U[BETA] @ phys(P, win, t, X)[0] @ U[BETA]
        return jax.lax.map(one, PSI_X).reshape(PSI_R.size, PSI_MU.size)
    sph_clock_jit = jax.jit(sph_clock)
    sph_area_jit = jax.jit(lambda P, win, t: jax.vmap(
        lambda r: surface(P, win, t, jnp.zeros(3), jnp.zeros(NL).at[0].set(r))[0])(jnp.asarray(PSI_R)))

    # the maps' grid (cell-centred): sing_ax.py's grid by default, wider and/or coarser with --geom_map_r / --geom_map_h
    M_NR = 4 * int(round(a.geom_map_r / a.geom_map_h / 4.0))   # a multiple of 4: the points divide into 16 chunks
    M_NZ = 2 * M_NR
    M_Z, M_RHO = a.geom_map_h * (np.arange(M_NZ) + 0.5 - 0.5 * M_NZ), a.geom_map_h * (np.arange(M_NR) + 0.5)

    def curv_map(P, win, t):
        """(Kretschmann, speciality index - 1, E.B, Hamiltonian) on the maps' grid; NaN inside the cores and outside
        the outer sphere."""
        zz, rr = np.meshgrid(M_Z, M_RHO, indexing="ij")
        X = np.stack([rr.ravel(), np.zeros(zz.size), zz.ravel()], axis=1)
        o = [np.array(v).reshape(M_NZ, M_NR) for v in curv_jit(P, win, t, jnp.asarray(X.reshape(16, -1, 3)))]
        inside = (np.sqrt(((X[:, None] - cens_np(P, win, t)[None]) ** 2).sum(axis=2)).min(axis=1) < a.r_min).reshape(M_NZ, M_NR)
        inside |= (np.sqrt((X ** 2).sum(axis=1)) > R).reshape(M_NZ, M_NR)      # outside the outer sphere: no solution
        for v in o:
            v[inside] = np.nan
        return o
    spheres_jit = jax.jit(lambda P, win, t, c, rs: jax.vmap(
        lambda r: surface(P, win, t, c, jnp.zeros(NL).at[0].set(r))[1])(rs))
    mean_exp_jit = jax.jit(lambda P, win, t, c, rs: jax.vmap(
        lambda r: jnp.mean(colloc(P, win, t, c, jnp.zeros(NL).at[0].set(r))))(rs))
    zq = jnp.asarray(xq)

    def axis_dist(P, win, t, za, zb):
        """Proper length of the axis segment z in (za, zb)."""
        zz = 0.5 * (za + zb) + 0.5 * (zb - za) * zq
        gzz = jax.vmap(lambda z: phys(P, win, t, jnp.stack([0.0, 0.0, z]))[0][2, 2])(zz)
        return 0.5 * (zb - za) * jnp.sum(jnp.asarray(wq) * jnp.sqrt(gzz))
    dist_jit = jax.jit(axis_dist)

    def radial_dist(P, win, t, c, coef):
        """Proper lengths of the three coordinate rays from the core's sphere r = r_min about c to the horizon
        r = h(cos theta): theta = 0 (north pole), pi / 2 (equator), pi (south pole). The puncture is at infinite
        proper distance, so a diameter through the centre does not exist; these 'radii' start at a COORDINATE
        sphere and depend on the coordinates (2026-12-26, the user: the diameters' quotient at proper distances)."""
        def one(mu):
            n = jnp.stack([jnp.sqrt(1.0 - mu ** 2), 0.0, mu])
            rr = 0.5 * (a.r_min + leg(mu, coef)) + 0.5 * (leg(mu, coef) - a.r_min) * zq
            f = jax.vmap(lambda r: jnp.sqrt(n @ phys(P, win, t, c + r * n)[0] @ n))(rr)
            return 0.5 * (leg(mu, coef) - a.r_min) * jnp.sum(jnp.asarray(wq) * f)
        return jnp.stack([one(1.0), one(0.0), one(-1.0)])
    radial_jit = jax.jit(radial_dist)

    def find_horizon(P, win, t, c, coef, r_lo=None, r_hi=1.2, outermost=False):
        """Newton on the Legendre coefficients; coef None: start from the sphere where the mean outgoing expansion
        changes sign, searched outward from r_lo (default r_min) to r_hi. Returns (coef, max |expansion| at the
        nodes) or (None, nan). A surface is accepted only if its radius stays in (0, r_hi] at every angle: the
        expansion also tends to zero at infinity, and on 16 Dec the continuation of a common horizon "converged"
        there (M_irr -1.3e7, 5.8e6) for seven times in a row. outermost (the single hole after the collision): of
        several sign changes take the last, the apparent horizon; on 17 Dec the first one was an inner surface at
        r = 0.32 with M_irr 0.91, inside the two-hole run's common horizon (0.67 - 0.96, M_irr 1.006)."""
        mu_n = np.linspace(-1.0, 1.0, 201)
        inside = lambda cf: (np.all(np.isfinite(np.asarray(cf))) and
                             0.0 < np.min(np.polynomial.legendre.legval(mu_n, np.asarray(cf))) and
                             np.max(np.polynomial.legendre.legval(mu_n, np.asarray(cf))) <= r_hi)
        if coef is None:
            rs = np.linspace(max(a.r_min, 0.05) if r_lo is None else r_lo, r_hi, 60)
            m = np.asarray(mean_exp_jit(P, win, t, c, jnp.asarray(rs)))
            i = np.where((m[:-1] < 0) & (m[1:] >= 0))[0]
            if len(i) == 0:
                return None, np.nan
            cross = rs[i] - m[i] * (rs[i + 1] - rs[i]) / (m[i + 1] - m[i])
            if len(i) > 1:
                print(f"    horizon search at t = {float(t):g}: the mean expansion turns positive at r = "
                      + ", ".join(f"{v:.4f}" for v in cross) + (": the OUTERMOST taken" if outermost else ": the first taken"))
            r0 = cross[-1] if outermost else cross[0]
            coef = jnp.zeros(NL).at[0].set(r0)
        for _ in range(30):
            Rv, J = newton_jit(P, win, t, c, coef)
            if not bool(jnp.all(jnp.isfinite(Rv))):
                return None, np.nan
            if float(jnp.max(jnp.abs(Rv))) < 1e-11:
                break
            coef = coef - jnp.linalg.solve(J, Rv)
            if not inside(coef):                              # left the search region: no surface
                return None, np.nan
        if not float(jnp.max(jnp.abs(Rv))) < 1e-8:            # not converged: no surface
            return None, np.nan
        return coef, float(jnp.max(jnp.abs(Rv)))

    R_HOLE = np.array([0.3, 0.4, 0.5, 0.7, 1.0, 1.3]) if NH == 2 else np.array([0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0])
    R_ORIG = np.array([3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0])
    files = sorted(f for f in os.listdir(a.out) if f.startswith("window_") and f.endswith(".pkl"))
    if not files:                                         # no trained window: the initial data alone (u(0) = U0 exactly)
        print("no window_*.pkl in --out: diagnostics of the initial data, t = 0 only")
        files = [None]
    out = {k_: [] for k_ in ("t", "window", "coef", "newton", "area", "m_irr", "c_polar", "c_equator", "rms_exp",
                             "hawk_hole", "hawk_origin", "dist", "kret_hor", "prop_rad", "common_m_irr", "common_coef",
                             "common_c_polar", "common_c_equator",
                             "map_t", "map_kret", "map_spec", "map_eb", "map_ham", "kret_hole", "area_hole",
                             "centres_t", "map_centres", "axis_q", "axis_chiH", "axis_chiM", "axis_q0",
                             "axis_chiH0", "axis_chiM0", "axis_fields", "axis_fields0", "psi4", "psi4_modes",
                             "ray_axis", "ray_eq", "ray_psi4", "ray_psi0",
                             "hor_kappa", "hor_vn", "hor_gtt", "hor_w", "sph_gtt", "sph_area")}
    AX_F = np.array([AL, CHI, ns["KHAT_IDX"], BETA.start + 2])    # the fields kept on the axis: alpha, chi, Khat, beta^z
    AX_Z = np.linspace(-a.geom_axis_z, a.geom_axis_z, 601)   # the z axis (rho = 0): constraints at every time (z-t maps)
    last = [None] * NH
    last_c = None                                         # the common horizon (two holes), about the origin
    print(f"geometric diagnostics of {a.out}: {len(files)} window(s), {a.geom_nt} times each, horizon with {NL} Legendre "
          f"coefficients; masses in units of the table's mass m = {MASS:g}" + (f"; two holes, d = {a.d:g}" if NH == 2 else ""))
    for f in files:
        if f is None:
            S = {"params": P_init(jax.random.PRNGKey(0)), "win": win_first(a.tfinal / a.N_window), "window": 0}
        else:
            S = pickle.load(open(os.path.join(a.out, f), "rb"))
        Pk, wk = (jax.tree_util.tree_map(jnp.asarray, S["params"]) if f is None else acc_attach(a.out, S)), tuple(jnp.asarray(v) for v in S["win"])
        for t in (np.zeros(1) if f is None else np.linspace(float(wk[0]), float(wk[1]), a.geom_nt)):
            tt = jnp.asarray(float(t))
            out["sph_gtt"].append(np.asarray(sph_clock_jit(Pk, wk, tt)))
            out["sph_area"].append(np.asarray(sph_area_jit(Pk, wk, tt)))
            if a.clock_only:                                  # the horizons and the clocks alone
                cn = cens_np(Pk, wk, t) if NH == 2 else np.asarray(CENS)
                row = {k_: [] for k_ in ("coef", "newton", "area", "m_irr", "c_polar", "c_equator", "rms_exp",
                                         "hor_kappa", "hor_vn", "hor_gtt", "hor_w")}
                for h in range(NH):
                    ch = jnp.asarray(cn[h])
                    rh = 1.2 * (MU_INIT / MASS if MERGE else 1.0)
                    coef, nres = find_horizon(Pk, wk, tt, ch, last[h], r_hi=rh, outermost=MERGE)
                    if coef is None and last[h] is not None:
                        coef, nres = find_horizon(Pk, wk, tt, ch, None, r_hi=rh, outermost=MERGE)
                    last[h] = coef
                    vals = ([np.full(NL, np.nan), np.nan] + [np.nan] * 5 if coef is None else
                            [np.asarray(coef), nres] + [float(v) for v in surface_jit(Pk, wk, tt, ch, coef)])
                    for k_, v in zip(("coef", "newton", "area", "m_irr", "c_polar", "c_equator", "rms_exp"), vals):
                        row[k_].append(v)
                    hc = [np.full(NQ, np.nan)] * 4 if coef is None else [np.asarray(v) for v in hor_clock_jit(Pk, wk, tt, ch, coef)]
                    for k_, v in zip(("hor_kappa", "hor_vn", "hor_gtt", "hor_w"), hc):
                        row[k_].append(v)
                out["t"].append(t)
                out["window"].append(S["window"])
                for k_, v in row.items():
                    out[k_].append(np.array(v))
                kq = [np.sum(row["hor_kappa"][h] * row["hor_w"][h]) / np.sum(row["hor_w"][h]) for h in range(NH)]
                print(f"  window {S['window']} t = {t:6.3f}: " + "; ".join(
                    f"hole {h + 1}: M_irr {row['m_irr'][h]:.7f}, 4 M_irr kappa {4 * row['m_irr'][h] * kq[h]:.5f}, mean "
                    f"alpha - beta.s {np.sum(row['hor_vn'][h] * row['hor_w'][h]) / np.sum(row['hor_w'][h]):+.2e}"
                    for h in range(NH)) + "; sqrt(-g_tt) on the spheres: " + ", ".join(
                        f"{r:g}: {np.sqrt(np.sum(PSI_W * out['sph_gtt'][-1][j]) / 2):.5f}" for j, r in enumerate(PSI_R)), flush=True)
                continue
            pv, pm = psi4_modes(Pk, wk, tt)
            out["psi4"].append(pv)
            out["psi4_modes"].append(pm)
            out["ray_axis"].append(np.asarray(ray_curv_jit(Pk, wk, tt, RAY_XA)))     # (161, 3): Kretschmann, |S - 1|, H
            out["ray_eq"].append(np.asarray(ray_curv_jit(Pk, wk, tt, RAY_XE)))       # (200, 3)
            out["ray_psi4"].append(np.asarray(ray_psi4_jit(Pk, wk, tt)))             # (200,) complex
            out["ray_psi0"].append(np.asarray(ray_psi0_jit(Pk, wk, tt)))             # (200,) complex: the ingoing part
            if a.psi4_only:
                out["t"].append(t)
                out["window"].append(S["window"])
                print(f"  window {S['window']} t = {t:6.3f}: r Psi_4 (l = 2) at r = " + ", ".join(
                    f"{r:g}: {r * pm[j, 0].real:+.3e}{r * pm[j, 0].imag:+.1e}i" for j, r in enumerate(PSI_R)), flush=True)
                continue
            row = {k_: [] for k_ in ("coef", "newton", "area", "m_irr", "c_polar", "c_equator", "rms_exp", "hawk_hole",
                                     "kret_hor", "kret_hole", "area_hole", "prop_rad",
                                     "hor_kappa", "hor_vn", "hor_gtt", "hor_w")}
            cn = cens_np(Pk, wk, t) if NH == 2 else np.asarray(CENS)      # the centres at this time (--move)
            zc = float(cn[0][2])
            for h in range(NH):
                ch = jnp.asarray(cn[h])
                rh = 1.2 * (MU_INIT / MASS if MERGE else 1.0)             # the search for a first guess ends here
                coef, nres = find_horizon(Pk, wk, tt, ch, last[h], r_hi=rh, outermost=MERGE)
                if coef is None and last[h] is not None:                  # the continuation failed: search again
                    coef, nres = find_horizon(Pk, wk, tt, ch, None, r_hi=rh, outermost=MERGE)
                last[h] = coef
                if coef is None:
                    vals = [np.full(NL, np.nan), np.nan] + [np.nan] * 5
                else:
                    vals = [np.asarray(coef), nres] + [float(v) for v in surface_jit(Pk, wk, tt, ch, coef)]
                for k_, v in zip(("coef", "newton", "area", "m_irr", "c_polar", "c_equator", "rms_exp"), vals):
                    row[k_].append(v)
                row["hawk_hole"].append(np.asarray(spheres_jit(Pk, wk, tt, ch, jnp.asarray(R_HOLE))))
                hc = [np.full(NQ, np.nan)] * 4 if coef is None else [np.asarray(v) for v in hor_clock_jit(Pk, wk, tt, ch, coef)]
                for k_, v in zip(("hor_kappa", "hor_vn", "hor_gtt", "hor_w"), hc):
                    row[k_].append(v)
                row["kret_hor"].append(np.full(NQ, np.nan) if coef is None else np.asarray(hor_curv_jit(Pk, wk, tt, ch, coef)))
                row["prop_rad"].append(np.full(3, np.nan) if coef is None else np.asarray(radial_jit(Pk, wk, tt, ch, coef)))
                Xe = cn[h][None] + R_HOLE[:, None] * np.array([1.0, 0.0, 0.0])[None]    # equator of each sphere
                row["kret_hole"].append(np.asarray(curv_jit(Pk, wk, tt, jnp.asarray(Xe[None]))[0])[0])
                row["area_hole"].append(np.array([float(surface_jit(Pk, wk, tt, ch, jnp.zeros(NL).at[0].set(r))[0])
                                                  for r in R_HOLE]))
            out["t"].append(t)
            out["centres_t"].append(cn)
            Qa = np.stack([np.full(AX_Z.size, float(t)), np.zeros(AX_Z.size), np.zeros(AX_Z.size), AX_Z], axis=1)
            va, qa, _, cHa, cMa = grid_jit(Pk, wk, jnp.asarray(Qa[None]))
            P0 = {k_: v_ for k_, v_ in Pk.items() if k_ not in ("net2", "eps")}     # (and no second-stage correction)
            P0 = dict(P0, net=jax.tree_util.tree_map(jnp.zeros_like, Pk["net"]))    # network off: the template(s)
            v0, q0, _, cH0, cM0 = grid_jit(P0, wk, jnp.asarray(Qa[None]))          # alone, trained centres and mass
            in_core = np.abs(AX_Z[:, None] - np.asarray(cn)[None, :, 2]).min(axis=1) < a.r_min
            for k_, v in (("axis_q", qa), ("axis_chiH", cHa), ("axis_chiM", jnp.sqrt(jnp.sum(cMa ** 2, axis=-1))),
                          ("axis_q0", q0), ("axis_chiH0", cH0), ("axis_chiM0", jnp.sqrt(jnp.sum(cM0 ** 2, axis=-1))),
                          ("axis_fields", va[..., AX_F]), ("axis_fields0", v0[..., AX_F])):
                v = np.array(v)[0]
                v[in_core] = np.nan                                      # no network and no points inside a core
                out[k_].append(v)
            out["window"].append(S["window"])
            for k_, v in row.items():
                out[k_].append(np.array(v))
            if NH == 2:
                out["hawk_origin"].append(np.asarray(spheres_jit(Pk, wk, tt, jnp.zeros(3), jnp.asarray(R_ORIG))))
                c0, c1 = row["coef"]
                ok = np.all(np.isfinite(c0)) and np.all(np.isfinite(c1))
                out["dist"].append(float(dist_jit(Pk, wk, tt, cn[1][2] + np.sum(c1), zc - np.sum(c0 * (-1.0) ** np.arange(NL))))
                                   if ok else np.nan)
                # the apparent horizon is the OUTERMOST surface: the one continued from the time before and a new
                # search from the spheres are both tried, the larger kept (17 Dec: a continued surface cannot see
                # one that appears farther out later)
                cc = None if last_c is None else find_horizon(Pk, wk, tt, jnp.zeros(3), last_c, r_hi=6.0)[0]
                cf, _ = find_horizon(Pk, wk, tt, jnp.zeros(3), None, r_lo=zc + a.r_min + 0.05, r_hi=6.0, outermost=True)
                if cf is not None and (cc is None or float(cf[0]) > float(cc[0]) + 1e-6):
                    if cc is not None:
                        print(f"    t = {float(t):g}: a common surface farther out (mean radius {float(cf[0]):.4f}) than the "
                              f"continued one ({float(cc[0]):.4f}): taken", flush=True)
                    cc = cf
                last_c = cc
                out["common_coef"].append(np.full(NL, np.nan) if cc is None else np.asarray(cc))
                sc = [np.nan] * 5 if cc is None else [float(v) for v in surface_jit(Pk, wk, tt, jnp.zeros(3), cc)]
                out["common_m_irr"].append(sc[1])
                out["common_c_polar"].append(sc[2])           # the common horizon's proper circumferences (26 Dec)
                out["common_c_equator"].append(sc[3])
            if t == float(wk[1]) or (S["window"] == 0 and t == float(wk[0])):      # maps: t = 0 and every window's end
                kr, sp, eb, hm = curv_map(Pk, wk, tt)
                for k_, v in (("map_t", t), ("map_kret", kr), ("map_spec", sp), ("map_eb", eb), ("map_ham", hm),
                              ("map_centres", cn)):
                    out[k_].append(v)
            print(f"  window {S['window']} t = {t:6.3f}: " + "; ".join(
                f"hole {h + 1}: M_irr {row['m_irr'][h]:.7f}, mean radius {row['coef'][h][0]:.4f} (min "
                f"{np.min(np.polynomial.legendre.legval(np.linspace(-1, 1, 201), row['coef'][h])):.4f}), C_polar/C_equator "
                f"{row['c_polar'][h] / row['c_equator'][h]:.6f}, Newton {row['newton'][h]:.0e}" for h in range(NH))
                  + (f"; punctures at z = +-{zc:.5f}" if a.move else "")
                  + (f"; Hawking mass about the origin at R = {R_ORIG[-2]:g}: {out['hawk_origin'][-1][-2]:.6f}; proper distance "
                     f"between the horizons {out['dist'][-1]:.5f}; common horizon: "
                     + ("none" if np.isnan(out["common_m_irr"][-1]) else f"M_irr {out['common_m_irr'][-1]:.6f}")
                     + "; Kretschmann on the horizons x (4/3) M_irr^4, min .. max: " + ", ".join(
                         f"{np.nanmin(row['kret_hor'][h]) * 4 / 3 * row['m_irr'][h] ** 4:.5f} .. "
                         f"{np.nanmax(row['kret_hor'][h]) * 4 / 3 * row['m_irr'][h] ** 4:.5f}" for h in range(NH)) if NH == 2 else
                     f"; Hawking mass at r = 5 / 12 / 20: {row['hawk_hole'][0][5]:.6f} / {row['hawk_hole'][0][7]:.6f} / "
                     f"{row['hawk_hole'][0][9]:.6f}; Kretschmann on the horizon x (4/3) M_irr^4, min .. max: "
                     f"{np.nanmin(row['kret_hor'][0]) * 4 / 3 * row['m_irr'][0] ** 4:.5f} .. "
                     f"{np.nanmax(row['kret_hor'][0]) * 4 / 3 * row['m_irr'][0] ** 4:.5f}" if MERGE else
                     f"; Hawking mass at r = 1 / 5: {row['hawk_hole'][0][2]:.7f} / {row['hawk_hole'][0][5]:.7f}; Kretschmann x "
                     f"R_areal^6 / (48 m^2) - 1 at r = 0.5 / 1 / 5: " + " / ".join(
                         f"{row['kret_hole'][0][j] * (row['area_hole'][0][j] / (4 * np.pi)) ** 3 / (48 * MASS ** 2) - 1:+.1e}"
                         for j in (1, 2, 5)) + f"; on the horizon x (4/3) m^4 - 1: {np.nanmax(np.abs(row['kret_hor'][0] * 4 / 3 * MASS ** 4 - 1)):.1e}"),
                  flush=True)
    np.savez(a.eval_geom, r_hole=R_HOLE, r_origin=R_ORIG, mass=MASS, d=a.d, r_min=a.r_min, centres=np.asarray(CENS),
             axis_z=AX_Z, r_c=a.r_c, axis_field_names=np.array(["alpha", "chi", "Khat", "beta^z"]),
             theta_q=np.asarray(TH_Q), z=M_Z, rho=M_RHO, R_domain=R,
             psi4_r=PSI_R, psi4_mu=PSI_MU, psi4_l=np.array([2, 3, 4]),
             ray_z=RAY_Z, ray_r=RAY_R, ray_names=np.array(['kretschmann', 'speciality-1', 'hamiltonian']),
             **{k_: np.array(v) for k_, v in out.items() if len(v)})
    print("wrote", a.eval_geom)
    sys.exit(0)


# ---- checkpoint inside a window (--ckpt_every) ----------------------------------------------------------
CKPT = os.path.join(a.out, "ckpt.pkl")


def ckpt_clear(keep=None):
    """Removes the checkpoint files of --out (all but the matrix file `keep`), and half-written ones."""
    for f in os.listdir(a.out):
        if (f.startswith("ckpt_H_") and f != keep) or f.endswith(".ckpt_tmp") or (f == "ckpt.pkl" and keep is None):
            try:
                os.remove(os.path.join(a.out, f))
            except OSError:
                pass


def ckpt_save(k, it, w, key, kb_h, kb_w, kb_it, H, seconds, held, ph=0, att=0, iters=None):
    """The state after `it` iterations of window k. The matrix goes first, to its own file named by `it`; ckpt.pkl,
    which names it, is put in place last and in one step (os.replace), so a kill at any moment leaves either the
    previous checkpoint or this one, never a mixture."""
    t_s = time.time()
    hname = None
    if H is not None:
        hname = f"ckpt_H_{it}.npy"
        tmp = os.path.join(a.out, hname + ".ckpt_tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, H)
        os.replace(tmp, os.path.join(a.out, hname))
    c = dict(window=k, it=it, w=np.asarray(w), key=np.asarray(key), kb_h=float(kb_h), kb_it=int(kb_it),
             kb_w=None if kb_w is None else np.asarray(kb_w), H=hname, seconds=float(seconds), held=float(held),
             iters=iters or a.iters, n_change=a.n_change, n_par=int(np.asarray(w).size), phase=ph, attempt=att)
    tmp = CKPT + ".ckpt_tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(c, fh)
    os.replace(tmp, CKPT)
    ckpt_clear(keep=hname or "")
    print(f"  checkpoint at it {it} ({time.time() - t_s:.1f} s)", flush=True)


def ckpt_peek():
    """The checkpoint's entries without its matrix, or None."""
    try:
        return pickle.load(open(CKPT, "rb"))
    except Exception:
        return None


def ckpt_load(k, n_par, ph=0, iters=None):
    """The checkpoint of window k if --out holds one that fits this run (window, --iters, --n_change, number of
    parameters, its matrix file present); otherwise None, and the window starts again."""
    if not os.path.exists(CKPT):
        return None
    try:
        c = pickle.load(open(CKPT, "rb"))
    except Exception as e:                                 # a damaged file: the window starts again
        print(f"  checkpoint not readable ({type(e).__name__}); the window starts again", flush=True)
        return None
    iters = iters or a.iters
    if (c.get("window"), c.get("iters"), c.get("n_change"), c.get("n_par"), c.get("phase", 0)) != (k, iters, a.n_change, n_par, ph) \
            or not 0 < c["it"] < iters:
        print(f"  checkpoint of window {c.get('window')} at it {c.get('it')} does not fit window {k} of this run; the "
              "window starts again", flush=True)
        return None
    if c["H"] is not None:
        hf = os.path.join(a.out, c["H"])
        if not os.path.exists(hf):
            print(f"  checkpoint at it {c['it']}: its matrix file {c['H']} is missing; the window starts again", flush=True)
            return None
        c["H"] = np.load(hf)
    return c


def hist_cut(hist, k, it):
    """At a resume: history.csv keeps the rows of the windows before k and those of window k up to iteration `it`
    (the checkpoint; 0 without one). The rows of the part that was lost and is trained again would otherwise be
    there twice (seen on 22 Dec in the hub run)."""
    if not os.path.exists(hist):
        return
    rows = list(csv.reader(open(hist)))
    keep = [rows[0]] + [r for r in rows[1:] if int(r[0]) < k or (int(r[0]) == k and int(r[1]) <= it)]
    if len(keep) < len(rows):
        tmp = hist + ".ckpt_tmp"
        with open(tmp, "w", newline="") as fh:
            csv.writer(fh).writerows(keep)
        os.replace(tmp, hist)
        print(f"  history.csv: {len(rows) - len(keep)} row(s) of the lost part of window {k} removed", flush=True)


# ---- training ----------------------------------------------------------------------------------------
edges = np.linspace(T0M if MERGE else 0.0, a.tfinal, a.N_window + 1)
if MERGE and not a.tfinal > T0M:
    raise SystemExit(f"--merge_from: --tfinal {a.tfinal:g} is not after the hand-off, t = {T0M:g}")
mb = ns["_minimize_mod"]
opts = {"maxiter": a.n_change, "gtol": 0.0, "update_method": "ssbroyden2", "initial_scale": True,
        "line_search": "wolfe", "c2": 0.9, "scale_invariant": True, "max_iter": 100, "alphamin": 1e-15}
if a.qn_scale_down > 0:
    opts["scale_down_below"] = a.qn_scale_down
if a.qn_first_alpha:
    opts["first_alpha"] = True
key = jax.random.PRNGKey(a.seed)
P = P_init(jax.random.PRNGKey(a.seed + 1))
prev, k0 = None, 0
HARD_PREV = False
REP = os.path.join(a.out, "report.npz")
rep = {"t": [], "dif_rays": [], "nonsph": []} if NH == 2 else {"t": [], "err_rays": [], "nonsph": [], "mass_rays": []}
if MERGE:
    rep = {"t": []}
if a.resume:
    done = sorted(f for f in os.listdir(a.out) if f.startswith("window_") and f.endswith(".pkl"))
    if done:
        S = pickle.load(open(os.path.join(a.out, done[-1]), "rb"))
        P = acc_attach(a.out, S)                          # --hard_win: with the chain of the windows before it
        prev, k0, key = (P, tuple(jnp.asarray(v) for v in S["win"])), S["window"] + 1, jnp.asarray(S["key"])
        HARD_PREV = bool(S.get("hard_win"))
        z = np.load(REP)
        rep = {k: list(z[k]) for k in rep}
        print(f"resumed after window {S['window']}")
if a.settings == "mini" and ON_GPU:
    raise SystemExit("--settings mini on a GPU machine: use --settings cluster")
if a.settings == "cluster" and not ON_GPU:
    print("WARNING: --settings cluster without a GPU", flush=True)
SET = dict(code="sing_ax", settings=a.settings, n_int=a.n_int, n_end=a.n_end, n_ic=a.n_ic, n_held=a.n_held, iters=a.iters,
           n_change=a.n_change, nonstandard=NONSTD, keep_H=a.keep_H, z_c=a.z_c, spherical=a.spherical,
           theta_fixed=a.theta_fixed, tpl_tdeg=a.tpl_tdeg)
if NH == 2 or a.open_core:                                 # only when set, so runs made before the flags still resume
    SET.update(d=a.d, open_core=a.open_core)
if a.n_uniform:
    SET.update(n_uniform=a.n_uniform)
if a.n_plane:
    SET.update(n_plane=a.n_plane, plane_r0=a.plane_r0)
if a.th_uniform_frac:
    SET.update(th_uniform_frac=a.th_uniform_frac)
if a.held_full:
    SET.update(held_full=True)
if a.stop_at_window is not None or a.stop_held is not None:
    if a.stop_at_window is not None and a.stop_held is not None:
        raise SystemExit("--stop_at_window and --stop_held: one of the two")
    if a.two_stage or a.stage_base is not None:
        raise SystemExit("--stop_at_window / --stop_held: for one-stage runs")
    SET.update(stop_at_window=a.stop_at_window, stop_held=a.stop_held)
if a.move:
    SET.update(move=True)
if a.tpl_mu:
    SET.update(tpl_mu=True, mu_init=MU_INIT, mu_scale=a.mu_scale)
if a.hard_win:
    if not MERGE or NH != 1 or a.two_stage or a.stage_base is not None:
        raise SystemExit("--hard_win: for a single hole after --merge_from, one stage")
    if prev is None:
        raise SystemExit("--hard_win: the run's first window is one with the hand-off term: copy window_000.pkl (and "
                         "report.npz) of such a run into --out and give --resume")
    SET.update(hard_win=True)
if MERGE:
    SET.update(merge_from=os.path.basename(os.path.normpath(a.merge_from)), merge_t0=T0M, merge_rs=a.merge_rs,
               merge_tau=TAU0M, mu_init=MU_INIT, mud_init=MUD0M, fit_tpl=a.fit_tpl, fit_rs=a.fit_rs, open_core=True, r_c=a.r_c, r_min=a.r_min)
STOP_F = os.path.join(a.out, "STOPPED")
if a.resume and os.path.exists(STOP_F):
    print("nothing to do: " + open(STOP_F).read().strip())
    sys.exit(0)
if prev is not None and a.move and a.stop_sep > 0 and 2.0 * float(traj(prev[0], prev[1], prev[1][1])[0]) < a.stop_sep:
    msg = (f"stopped after window {k0 - 1}, t = {float(prev[1][1]):g}: the punctures are "
           f"{2.0 * float(traj(prev[0], prev[1], prev[1][1])[0]):.4f} apart (--stop_sep {a.stop_sep:g}); the two-hole ansatz "
           "ends here")                                     # a window saved before its report failed
    open(STOP_F, "w").write(msg + "\n")
    print(msg)
    sys.exit(0)
if a.id_file:
    SET.update(id_file=os.path.basename(a.id_file), P=float(IDD["P"]))
if a.stage_base:
    SET.update(stage_base=os.path.basename(os.path.normpath(a.stage_base)), stage_eps=a.stage_eps,
               stage_first_scale=a.stage_first_scale, stage_net=f"{a.layers}x{a.hidden}", stage_rule=a.stage_rule)
if a.two_stage:
    SET.update(two_stage=True, stage_net=f"{a.stage_layers}x{a.stage_hidden}", stage_iters=a.stage_iters,
               stage_points=a.stage_points, stage_rule=a.stage_rule, stage_first_scale=a.stage_first_scale,
               stage_eps=a.stage_eps, stage_tries=a.stage_tries, stage_early=list(a.stage_early))
if a.stall:
    SET.update(stall=True)
if a.stage_stall:
    SET.update(stage_stall=True)
print(f"settings: {a.settings}" + (f" NON-STANDARD ({', '.join(NONSTD)})" if NONSTD else "")
      + f" | points per draw: interior {a.n_int}" + (f" + {a.n_uniform} uniform in the volume" if a.n_uniform else "")
      + (f" + {a.n_plane} uniform in r > {a.plane_r0:g} and in the angle" if a.n_plane else "")
      + f", end slice {a.n_end}, hand-off slice {a.n_ic}, outer sphere "
        f"{max(a.n_end // 2, 8)}"
      + (f" | {a.th_uniform_frac:g} of the points with the angle uniform" if a.th_uniform_frac else "")
      + (" | held: the size of a training draw" if a.held_full else f" | held {a.n_held}")
      + f" | {a.iters} iterations per window, new draw every {a.n_change}"
      + (f", windows after window {a.stop_at_window} end at its held loss" if a.stop_at_window is not None else "")
      + (f", every window ends at held loss {a.stop_held:.3e}" if a.stop_held is not None else "") + " | "
        f"{a.chunks} chunk(s) per batch | "
        + (f"two holes of mass {MASS:g} at z = +-{0.5 * a.d:g}" if NH == 2 else
           f"one hole at the origin continuing {os.path.basename(os.path.normpath(a.merge_from))} from t = {T0M:g} "
           f"(hand-off at |x| >= {a.merge_rs:g}; template mass {MU_INIT:g}"
           f"{', trained' if a.tpl_mu else ''}, template time {TAU0M:g} there)" if MERGE else f"puncture at z = {a.z_c:g}")
        + (f", momenta {float(IDD['P']):g} towards each other ({os.path.basename(a.id_file)})" if a.id_file else "")
        + (" | --open_core" if a.open_core else "") + (" | --move (trained trajectory of the centres)" if a.move else "")
        + (f" | --tpl_mu (trained template mass, mu(0) = {MU_INIT:g})" if a.tpl_mu and not MERGE else "")
        + (" | --spherical" if a.spherical else "")
        + (f" | --two_stage: in every window a correction {a.stage_layers} x {a.stage_hidden} on {a.stage_points:g} times "
           f"the points, {a.stage_iters} iterations, scaling {a.stage_rule}" if a.two_stage else "")
        + (" | --stall" if a.stall else "")
      + (f" | all points at theta = {a.theta_fixed:g}" if a.theta_fixed is not None else ""), flush=True)
SET_F = os.path.join(a.out, "settings.json")
if os.path.exists(SET_F):
    old = json.load(open(SET_F))
    NEW_DEF = {"mud_init": 0.0, "fit_tpl": "none", "fit_rs": 0.0, "stage_rule": "rms"}        # keys added later: absent = their default
    hist = old.get("iters_history")
    if a.iters_change and old.get("iters") != a.iters:
        hist = (hist or [[0, old.get("iters")]]) + [[k0, a.iters]]
        old = dict(old, iters=a.iters)
        print(f"--iters_change: {a.iters} iterations per window from window {k0} on (iters_history {hist})", flush=True)
    if a.iters_change and a.two_stage and old.get("stage_iters") != a.stage_iters:     # the second stage's cap as well
        h2 = (old.get("stage_iters_history") or [[0, old.get("stage_iters")]]) + [[k0, a.stage_iters]]
        old = dict(old, stage_iters=a.stage_iters, stage_iters_history=h2)
        print(f"--iters_change: {a.stage_iters} iterations per second stage from window {k0} on ({h2})", flush=True)
    if old.get("stage_iters_history"):
        SET["stage_iters_history"] = old["stage_iters_history"]
    if hist:
        SET["iters_history"] = old["iters_history"] = hist
    diff = [f"{k_}: {old.get(k_)} -> {v_}" for k_, v_ in SET.items()
            if old.get(k_) != v_ and not (k_ not in old and k_ in NEW_DEF and v_ == NEW_DEF[k_])]
    if diff:
        raise SystemExit(f"{SET_F}: this run was started with other settings ({'; '.join(diff)}); settings are not mixed "
                         "inside a run")
json.dump(SET, open(SET_F, "w"), indent=1)


def chunked(batch):
    """--chunks K: every per-point array (n, ...) of a training batch -> (K, n / K, ...)."""
    if a.chunks <= 1:
        return batch
    out = []
    for x in batch:
        x = jnp.asarray(x)
        if x.shape[0] % a.chunks:
            raise SystemExit(f"--chunks {a.chunks}: a batch array of {x.shape[0]} points is not divisible by it")
        out.append(x.reshape((a.chunks, -1) + x.shape[1:]))
    return tuple(out)


STAGE = a.stage_base is not None
_join = lambda w, fz, unr: dict(fz, **unr(w))             # noqa: E731  the parameters; fz: the frozen part ({} without --stage_base)
if a.chunks > 1:                                           # mean over equal chunks = the mean over all the points
    def _vg_chunks(w, fz, unr, win, batch):
        v, g = jax.lax.map(lambda b: jax.value_and_grad(lambda ww: total(parts(_join(ww, fz, unr), win, b)))(w), batch)
        return jnp.mean(v), jnp.mean(g, axis=0)
    loss_fn = jax.jit(lambda w, fz, unr, win, batch: jnp.mean(jax.lax.map(
        lambda b: total(parts(_join(w, fz, unr), win, b)), batch)), static_argnums=2)
    vg_fn = jax.jit(_vg_chunks, static_argnums=2)
else:
    loss_fn = jax.jit(lambda w, fz, unr, win, batch: total(parts(_join(w, fz, unr), win, batch)), static_argnums=2)
    vg_fn = jax.jit(jax.value_and_grad(lambda w, fz, unr, win, batch: total(parts(_join(w, fz, unr), win, batch))),
                    static_argnums=2)
TILES = None
if a.tiles > 1:                                            # the loss and its gradient on several devices at once
    from concurrent.futures import ThreadPoolExecutor
    if a.chunks > 1:
        raise SystemExit("--tiles: use --chunks 1")
    TILES = jax.devices()[:a.tiles]
    if os.environ.get("SING_AX_FAKE_TILES"):               # test of the mechanics on one device
        TILES = (jax.devices() * a.tiles)[:a.tiles]
    if len(TILES) < a.tiles:
        raise SystemExit(f"--tiles {a.tiles}: JAX sees {len(jax.devices())} device(s)")
    _POOL, _WARM = ThreadPoolExecutor(a.tiles), set()
    _loss1, _vg1 = loss_fn, vg_fn

    def spread(tree):
        """A copy of the tree on every device."""
        return [jax.device_put(tree, d) for d in TILES]

    def tiled(batch):
        """Every per-point array (n, ...) of a batch: rows i, i + K, ... on device i."""
        for x in batch:
            if x.shape[0] % a.tiles:
                raise SystemExit(f"--tiles {a.tiles}: a batch array of {x.shape[0]} points is not divisible by it")
        return [tuple(jax.device_put(jnp.asarray(x)[i::a.tiles], d) for x in batch) for i, d in enumerate(TILES)]

    def _on_tiles(name, one):
        if name not in _WARM:                              # the first call (the compilation) one device after another
            _WARM.add(name)
            return [one(i) for i in range(a.tiles)]
        return list(_POOL.map(one, range(a.tiles)))

    def loss_fn(w, fz, unr, win, batch):                   # fz, win, batch: one per device (spread, tiled)
        out = _on_tiles("loss", lambda i: float(_loss1(jax.device_put(w, TILES[i]), fz[i], unr, win[i], batch[i])))
        return jnp.asarray(np.mean(out))

    def vg_fn(w, fz, unr, win, batch):
        def one(i):
            v, g = _vg1(jax.device_put(w, TILES[i]), fz[i], unr, win[i], batch[i])
            return float(v), np.asarray(g)
        out = _on_tiles("vg", one)
        return jnp.asarray(np.mean([o[0] for o in out])), jnp.asarray(np.mean([o[1] for o in out], axis=0))
    print(f"--tiles {a.tiles}: {TILES}", flush=True)
parts_jit = jax.jit(parts)
HELD_K = a.chunks if a.chunks > 1 else max(a.tiles, 1)     # --held_full: the held loss in the pieces the training uses
if a.held_full and HELD_K > 1:
    _parts_one = parts_jit
    _parts_k = jax.jit(lambda P, win, b: {n: jnp.mean(v) for n, v in jax.lax.map(lambda bb: parts(P, win, bb), b).items()})

    def parts_jit(P, win, held):                           # held: (HELD_K, n / HELD_K, ...) from held_draw
        return _parts_k(P, win, held) if held[0].ndim == 3 else _parts_one(P, win, held)


def held_draw(kh, win, Uic_fn, P, rs_ic):
    """The held points of a window: --n_held interior ones (an eighth of it on the end slice, a quarter on the
    hand-off slice), or with --held_full a draw of the training's size and distribution."""
    if not a.held_full:
        return draw(kh, win, a.n_held, a.n_held // 8, a.n_held // 4, Uic_fn, P, rs_ic)
    held = draw(kh, win, a.n_int, a.n_end, a.n_ic, Uic_fn, P, rs_ic, n_uni=a.n_uniform, n_pl=a.n_plane)
    if HELD_K > 1:
        for x in held:
            if x.shape[0] % HELD_K:
                raise SystemExit(f"--held_full: a held array of {x.shape[0]} points is not divisible by {HELD_K}")
        held = tuple(jnp.asarray(x).reshape((HELD_K, -1) + x.shape[1:]) for x in held)
    return held


def stop_target(k):
    """--stop_at_window K / --stop_held: the held loss at which window k ends before its --iters, or None."""
    if a.stop_held is not None:
        return a.stop_held
    if a.stop_at_window is None or k <= a.stop_at_window:
        return None
    hf = os.path.join(a.out, "history.csv")
    h = [float(r_["held"]) for r_ in csv.DictReader(open(hf)) if int(r_["window"]) == a.stop_at_window] if os.path.exists(hf) else []
    h = [x for x in h if np.isfinite(x)]
    if not h:
        raise SystemExit(f"--stop_at_window {a.stop_at_window}: history.csv has no rows of that window")
    return min(h) if a.keep_best else h[-1]
N2PTS = tuple(int(round(a.stage_points * n_)) for n_ in (a.n_int, a.n_end, a.n_ic))    # --two_stage: the second stage's points
report_jit = report
hist = os.path.join(a.out, "history.csv")
PART_NAMES = ("einstein", "gauge", "end", "bc", "ic")
for k in range(k0, a.N_window):
    t0, t1 = float(edges[k]), float(edges[k + 1])
    win = (jnp.asarray(t0), jnp.asarray(t1))
    rs_ic = 0.0
    if prev is None and MERGE:                            # the hand-off from the two-hole run, outside merge_rs only
        Go, Po, wo = OTH
        Uic_fn = jax.jit(jax.vmap(lambda q: Go["u_point"](Po, wo, q.at[0].set(wo[1]))))
        win, rs_ic = win + (jnp.asarray(MU_INIT), jnp.asarray(MUD0M), jnp.asarray(TAU0M)), a.merge_rs
    elif prev is None:
        Uic_fn = jax.jit(jax.vmap(U0_point))
        if a.move:
            win = win_first(t1)
    else:
        Pp, wp = prev
        Uic_fn = jax.jit(jax.vmap(lambda q, Pp=Pp, wp=wp: u_point(Pp, wp, q.at[0].set(wp[1]))))
        if a.move:                                        # the trajectory goes on from the previous window's end:
            zp, vp = traj(Pp, wp, wp[1])                  # value and velocity fixed, its acceleration as the start
            Ap, Bp = Pp["traj"]
            win = win + (0.5 * a.d - zp, -vp)
            P = dict(P, traj=jnp.stack([Ap + 3.0 * Bp * (wp[1] - wp[0]), 0.0 * Bp]))
        if a.tpl_mu or MERGE:                             # mu, d mu/dt and tau go on from the previous window's end
            (m_e, tau_e), (md_e, _) = jax.jvp(lambda tt: mu_of(Pp, wp, tt), (wp[1],), (jnp.ones(()),))
            win = win + (m_e, md_e, tau_e)
            if a.tpl_mu:
                P = dict(P, mu=jnp.zeros(2))
    PH, off, skip1 = ((1, 2) if a.two_stage else (0,)), 0, False
    if a.two_stage:                                       # the first stage starts from the previous window's first network
        P = {k_: v_ for k_, v_ in P.items() if k_ not in ("net2", "eps")}
        S1F = os.path.join(a.out, f"stage1_w{k:03d}.pkl")
        if a.resume and os.path.exists(S1F):              # this window's first stage was finished before the stop
            S1 = pickle.load(open(S1F, "rb"))
            P1, key_ph, off, skip1 = jax.tree_util.tree_map(jnp.asarray, S1["params"]), jnp.asarray(S1["key"]), int(S1["it_end"]), True
            print(f"  window {k}: its first stage is there ({off} iterations, held {S1['held']:.3e}); the second stage "
                  "goes on", flush=True)
    for ph in PH:                                         # 0: the run's only stage; 1, 2: the two stages of --two_stage
        if ph == 1 and skip1:
            continue
        st2 = STAGE or ph == 2
        n_pts = N2PTS if ph == 2 else (a.n_int, a.n_end, a.n_ic)
        iters_ph = a.stage_iters if ph == 2 else a.iters
        use_tiles = TILES is not None and (ph == 2 or not a.two_stage)
        lf, vf = (loss_fn, vg_fn) if (use_tiles or TILES is None) else (_loss1, _vg1)
        att = 0
        if ph == 2 and a.resume:                          # a stop inside a later attempt of the second stage
            c0 = ckpt_peek()
            if c0 is not None and c0.get("window") == k and c0.get("phase") == 2:
                att = int(c0.get("attempt", 0))
        while True:                                       # the attempts of a second stage (early test); one pass otherwise
            FZ, restart = {}, False
            if a.hard_win:                                # the chain of the windows before this one, frozen
                ACC_NOW = acc_pack(acc_chain(a.out, k))
                FZ = {"acc": ACC_NOW}
                P = {k_: v_ for k_, v_ in P.items() if k_ != "acc"}
                if not HARD_PREV:                         # the first hard window: the previous network is the whole
                    key, kn = jax.random.split(key)       # deviation, not an increment - start from N = 0
                    P = dict(P, net=init_net(kn))
                    print(f"window {k}: the first window with hard initial data (the network starts from zero)", flush=True)
                HARD_PREV = True
            if ph == 2:                                   # the correction of this window's first stage (P1, frozen)
                key = jax.random.fold_in(key_ph, att)     # every attempt's draws from the key at the stage's start:
                FZ = dict(P1, eps=jnp.asarray(1.0))       # a resume inside an attempt meets the same held points
                key, kn = jax.random.split(key)
                N2 = init_net(kn, a.stage_hidden, a.stage_layers)
                N2["params"]["MLP"]["Dense_0"]["kernel"] = a.stage_first_scale * N2["params"]["MLP"]["Dense_0"]["kernel"]
                P = {"net2": N2}
            if STAGE:                                             # second stage: the first stage's window k, frozen, + N2
                f1 = os.path.join(a.stage_base, f"window_{k:03d}.pkl")
                if not os.path.exists(f1):
                    raise SystemExit(f"--stage_base: the first stage has no window {k} ({f1})")
                S1 = pickle.load(open(f1, "rb"))
                if "net2" in S1["params"]:
                    raise SystemExit(f"--stage_base: {a.stage_base} is itself a second stage")
                win1 = tuple(jnp.asarray(v) for v in S1["win"])
                if len(win1) != len(win) or abs(float(win1[0]) - t0) > 1e-9 or abs(float(win1[1]) - t1) > 1e-9:
                    raise SystemExit(f"--stage_base: window {k} of the first stage is t in [{float(win1[0]):g}, {float(win1[1]):g}] "
                                     f"with {len(win1)} entries, this run's is [{t0:g}, {t1:g}] with {len(win)}: give the first "
                                     "stage's flags (--tfinal, --N_window, --move, --tpl_mu, ...)")
                win = win1                                        # its trajectory and template mass, from its own window starts
                FZ = dict(jax.tree_util.tree_map(jnp.asarray, S1["params"]), eps=jnp.asarray(1.0))
                key, kn = jax.random.split(key)
                N2 = init_net(kn)                                 # fresh in every window; last layer zero: u = the first stage
                N2["params"]["MLP"]["Dense_0"]["kernel"] = a.stage_first_scale * N2["params"]["MLP"]["Dense_0"]["kernel"]
                P = {"net2": N2}
            w, unr = ns["flatten_util"].ravel_pytree(P)
            Pof = lambda v, FZ=FZ, unr=unr: dict(FZ, **unr(v))    # noqa: E731  all the parameters from the trained vector
            P = Pof(w)
            key, kh = jax.random.split(key)
            held = held_draw(kh, win, Uic_fn, P, rs_ic)
            tgt = stop_target(k)
            if tgt is not None:
                print(f"window {k}: ends at the first check with the held loss at or below {tgt:.6e}"
                      + (f" (window {a.stop_at_window}'s)" if a.stop_held is None else " (--stop_held)")
                      + f", or at {iters_ph} iterations", flush=True)
            hp = {n: float(v) for n, v in parts_jit(Pof(w), win, held).items()}
            LS, L0h = 1.0, sum(hp.values())                       # the factor on the loss the optimiser sees; the held loss at the start
            if st2:
                FZ["eps"] = jnp.asarray(a.stage_eps if a.stage_eps > 0 else
                                        float(np.sqrt(L0h)) * ((t1 - t0) if a.stage_rule == "recipe" else 1.0))
                if a.stage_rule == "recipe":
                    LS = 1.0 / L0h
                P = Pof(w)
                print(f"window {k}: second stage over "
                      + (os.path.basename(os.path.normpath(a.stage_base)) if STAGE else
                         f"this window's first stage (attempt {att + 1} of {a.stage_tries})")
                      + f" ({ns['flatten_util'].ravel_pytree(FZ['net'])[0].size} frozen network parameters); correction "
                      f"{a.stage_layers if ph == 2 else a.layers} x {a.stage_hidden if ph == 2 else a.hidden}, first-layer weights x {a.stage_first_scale:g}, eps = {float(FZ['eps']):.3e}"
                      + ("" if a.stage_eps > 0 else " (the window's length times the square root of the held loss)"
                         if a.stage_rule == "recipe" else " (the square root of the held loss)")
                      + (f"; the optimiser's loss is this run's loss / {L0h:.3e}" if LS != 1.0 else ""), flush=True)
            print(f"window {k}{', first stage' if ph == 1 else ', second stage' if ph == 2 else ''}: t in [{t0:g}, {t1:g}], {w.size} parameters; held before training {sum(hp.values()):.6e} ("
                  + " ".join(f"{n} {hp[n]:.6e}" for n in PART_NAMES) + ")", flush=True)
            if (NH == 2 or MERGE) and ph != 1:                    # the maps' and rays' executables are compiled and loaded NOW:
                grid_map(P, win, t1)                              # after the training the GPU has no room left to load them
                if NH == 2:                                       # (2026-12-14: CUDA out of memory in grid_map after window 4,
                    report2(P, win, t1)                           # eleven jobs lost their trained window)
            FZa, wina = (spread(FZ), spread(win)) if use_tiles else (FZ, win)
            t_start, it = time.time(), 0
            kb_h, kb_w, kb_it = np.inf, None, 0                           # --keep_best: lowest held loss so far
            if st2 and a.keep_best:                                     # the first stage alone (N2 = 0) competes
                kb_h, kb_w = sum(hp.values()), w
            Hq = [None]                                                   # --keep_H: the inverse Hessian, rebuilt in every window
            if a.resume:                                                  # --ckpt_every: go on inside the window
                c = ckpt_load(k, w.size, ph, iters_ph)
                if c is not None:
                    w, key, it = jnp.asarray(c["w"]), jnp.asarray(c["key"]), int(c["it"])
                    kb_h, kb_it = float(c["kb_h"]), int(c["kb_it"])
                    kb_w = None if c["kb_w"] is None else jnp.asarray(c["kb_w"])
                    Hq[0] = c["H"]
                    t_start = time.time() - float(c["seconds"])
                    print(f"  resumed inside window {k} from the checkpoint at it {it} (held then {c['held']:.3e}; best held "
                          f"{kb_h:.3e} at it {kb_it}; inverse Hessian {'kept' if Hq[0] is not None else 'rebuilt'})", flush=True)
                hist_cut(hist, k, off + it)
            TR = {}                                               # iteration -> (training loss, restarts of the matrix), for --stall
            if it > 0 and os.path.exists(hist):
                for r_ in csv.DictReader(open(hist)):
                    if int(r_["window"]) == k and off < int(r_["iteration"]) <= off + it:
                        TR[int(r_["iteration"]) - off] = (float(r_["train"]), int(float(r_.get("qn_reset") or 0)))
            while it < iters_ph:
                key, kd = jax.random.split(key)
                batch = draw(kd, win, *n_pts, Uic_fn, Pof(w), rs_ic, n_uni=a.n_uniform, n_pl=a.n_plane)
                batch = tiled(batch) if use_tiles else chunked(batch)
                if os.environ.get("SING_AX_DUMP_HLO"):             # debug: the program of the loss gradient, then stop
                    open(os.environ["SING_AX_DUMP_HLO"], "w").write(vg_fn.lower(w, FZ, unr, win, batch).as_text())
                    raise SystemExit("wrote " + os.environ["SING_AX_DUMP_HLO"])
                fl, fvg = (lambda v: lf(v, FZa, unr, wina, batch)), (lambda v: vf(v, FZa, unr, wina, batch))
                if LS != 1.0:                                      # --stage_rule recipe: the loss in units of its value at the start
                    fl = (lambda v, f=fl: LS * f(v))
                    fvg = (lambda v, f=fvg: tuple(LS * x for x in f(v)))
                TM = None
                if os.environ.get("SING_AX_TIMING"):               # debug: where a segment's time goes (calls, seconds)
                    TM = {"loss": [0, 0.0], "vg": [0, 0.0], "t0": time.time()}

                    def _timed(f, nm):
                        def g(v):
                            t_ = time.time()
                            out = jax.block_until_ready(f(v))
                            TM[nm][0] += 1
                            TM[nm][1] += time.time() - t_
                            return out
                        return g
                    fl, fvg = _timed(fl, "loss"), _timed(fvg, "vg")
                    if not hasattr(mb, "_sw_plain"):               # the accepted steps of the line search, per segment
                        mb._sw_plain, mb._sw_alphas = mb._strong_wolfe, []

                        def _sw(*aa, **kk):
                            r_ = mb._sw_plain(*aa, **kk)
                            mb._sw_alphas.append(float(r_[0]))
                            mb._sw_n = getattr(mb, "_sw_n", 0) + 1
                            if str(mb._sw_n) in os.environ.get("SING_AX_LS_SCAN", "").split(","):   # debug: the loss along
                                fv_, x_, f_, g_, p_ = aa[0], aa[2], float(aa[3]), aa[4], aa[5]      # this step's direction
                                d0_ = float(jnp.dot(g_, p_))
                                print(f"  line scan at step {mb._sw_n}: loss {f_:.6e}, slope {d0_:.3e}, |g| "
                                      f"{float(jnp.linalg.norm(g_)):.3e}, |p| {float(jnp.linalg.norm(p_)):.3e}, accepted "
                                      f"{float(r_[0]):.2e}; alpha: (loss - loss0) / loss0, the same by the slope alone", flush=True)
                                for a_ in 10.0 ** np.arange(-10.0, 0.6, 0.5):
                                    print(f"    {a_:.1e}: {(float(fv_(x_ + a_ * p_)) - f_) / f_:+.3e}  {a_ * d0_ / f_:+.3e}", flush=True)
                            return r_
                        mb._strong_wolfe = _sw
                    del mb._sw_alphas[:]
                w, qst = qn_segment(mb, fl, fvg, w, dict(opts, first_alpha=True) if ph == 2 else opts, Hq)   # the correction starts from zero: its first update needs the step in the rescaled units
                if TM:
                    print(f"  timing: segment {time.time() - TM['t0']:.1f} s; value-and-gradient {TM['vg'][0]} calls "
                          f"{TM['vg'][1]:.1f} s; loss {TM['loss'][0]} calls {TM['loss'][1]:.1f} s", flush=True)
                    al = np.sort(np.asarray(mb._sw_alphas))
                    if al.size:
                        print(f"  line search: {al.size} steps, accepted step 1 or longer in {int((al >= 1).sum())}; quantiles "
                              f"10 / 50 / 90 %: {al[int(0.1 * al.size)]:.2e} / {al[al.size // 2]:.2e} / "
                              f"{al[int(0.9 * al.size)]:.2e}; smallest {al[0]:.2e}", flush=True)
                it += a.n_change
                hp = {n: float(v) for n, v in parts_jit(Pof(w), win, held).items()}
                row = dict(window=k, iteration=off + it, seconds=round(time.time() - t_start, 1),
                           train=float(lf(w, FZa, unr, wina, batch)), held=sum(hp.values()), **{f"held_{n}": hp[n] for n in PART_NAMES})
                if a.keep_H:
                    row.update(qn_update=qst.get("n_update", -1), qn_skip=qst.get("n_skip", -1), qn_reset=qst.get("n_reset", -1))
                if a.two_stage:
                    row["stage"] = ph
                if a.keep_best and np.isfinite(row["held"]) and row["held"] < kb_h:
                    kb_h, kb_w, kb_it = row["held"], w, it
                new = not os.path.exists(hist)
                with open(hist, "a", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
                st = jax.devices()[0].memory_stats()                     # None on the CPU
                print(f"  it {it:6d} {row['seconds']:7.0f} s  train {row['train']:.3e}  held {row['held']:.3e} ("
                      + " ".join(f"{n} {hp[n]:.1e}" for n in PART_NAMES) + ")"
                      + f"  qn {qst.get('n_update', '?')}/{qst.get('n_skip', '?')}/{qst.get('n_reset', '?')}"
                      + (f"/{qst.get('n_down', '?')} scaled down" if a.qn_scale_down > 0 else "")
                      + (f"  z_c(t1) {float(traj(Pof(w), win, win[1])[0]):.6f}" if a.move else "")
                      + (f"  mu(t1) {float(mu_of(Pof(w), win, win[1])[0]):.6f}" if a.tpl_mu else "")
                      + (f"  peak mem {st['peak_bytes_in_use'] / 1e9:.2f} GB" if st and "peak_bytes_in_use" in st else ""),
                      flush=True)
                if st2 and it == int(a.stage_early[0]):            # the recipe's early test of a new stage
                    print(f"  early test: held at {it} / held at the start = {row['held'] / L0h:.2f} "
                          + (f"(below {a.stage_early[1]:g}: passes)" if row["held"] < a.stage_early[1] * L0h else
                             f"(NOT below {a.stage_early[1]:g}: by the recipe this stage is started again from another "
                             "initialisation)"), flush=True)
                    if ph == 2 and not row["held"] < a.stage_early[1] * L0h and att + 1 < a.stage_tries:
                        restart = True
                        break
                TR[it] = (row["train"], qst.get("n_reset", 0))
                if (a.stage_stall if ph == 2 else a.stall) and it % 1000 == 0 and it >= 3000:
                    ok = lambda n: (all(m in TR for m in range(n - 2000, n + 1, a.n_change))
                                    and TR[n][0] >= 0.9 * TR[n - 2000][0]
                                    and not any(TR[m][1] for m in range(n - 2000 + a.n_change, n + 1, a.n_change)))  # noqa: E731
                    if ok(it) and ok(it - 1000):
                        print(f"  stalled at it {it}: train {TR[it][0]:.3e} against {TR[it - 2000][0]:.3e} at it {it - 2000}, "
                              f"{TR[it - 1000][0]:.3e} against {TR[it - 3000][0]:.3e} at it {it - 3000} (--stall); the window "
                              "ends here", flush=True)
                        break
                if tgt is not None and row["held"] <= tgt:
                    print(f"  held {row['held']:.3e} at it {it}: at or below {tgt:.3e}; the window ends here", flush=True)
                    break
                if a.ckpt_every > 0 and it % a.ckpt_every == 0 and it < iters_ph:
                    ckpt_save(k, it, w, key, kb_h, kb_w, kb_it, Hq[0], row["seconds"], row["held"], ph, att, iters_ph)
            Hq[0] = None
            if restart:                                   # the early test failed: another initialisation
                att += 1
                hist_cut(hist, k, off)
                ckpt_clear()
                print(f"  second stage of window {k}: attempt {att} given up after {it} iterations; attempt {att + 1} "
                      f"of {a.stage_tries} starts", flush=True)
                continue
            if a.keep_best and kb_w is not None:
                print(f"  keep best: held {kb_h:.3e} at it {kb_it} (last it {it}: {row['held']:.3e})", flush=True)
                w = kb_w
            if st2:                                               # the recipe's gain criterion: a factor 2 in error = 4 in loss
                g_ = L0h / (kb_h if a.keep_best and kb_w is not None else row["held"])
                print(f"  gain of the stage in window {k}: held at the start / held at the end = {g_:.2f} "
                      + ("(4 or more: the stage is kept)" if g_ >= 4 else
                         "(below 4: by the recipe's gain criterion this stage is not worth keeping)"), flush=True)
            break
        if ph == 1:                                       # the first stage of this window is done: kept, then frozen
            P1, key_ph, off = Pof(w), key, it
            tmp = S1F + ".ckpt_tmp"
            with open(tmp, "wb") as fh:
                pickle.dump({"params": jax.tree_util.tree_map(np.asarray, P1), "win": [np.asarray(v) for v in win],
                             "window": k, "key": np.asarray(key), "it_end": it,
                             "held": float(kb_h if a.keep_best and kb_w is not None else row["held"])}, fh)
            os.replace(tmp, S1F)
            ckpt_clear()
            print(f"  first stage of window {k} done after {it} iterations (held "
                  f"{kb_h if a.keep_best and kb_w is not None else row['held']:.3e}); the second stage starts", flush=True)
    P = Pof(w)
    S = {"params": jax.tree_util.tree_map(np.asarray, {k_: v_ for k_, v_ in P.items() if k_ != "acc"}),
         "win": [np.asarray(v) for v in win], "window": k, "key": np.asarray(key), "config": vars(a)}
    if a.hard_win:                                        # the chain is not stored: it is the files before this one
        S["hard_win"] = True
    pickle.dump(S, open(os.path.join(a.out, f"window_{k:03d}.pkl"), "wb"))      # first: a failing report loses nothing
    ckpt_clear()
    if MERGE:
        rep["t"].append(t1)
        np.savez(REP, t=np.array(rep["t"]), config=np.array(str(vars(a))))
        Gm, Ge = grid_map(P, win, 0.5 * (t0 + t1)), grid_map(P, win, t1)
        cn = np.asarray(CENS)
        np.savez(os.path.join(a.out, f"grid_w{k:03d}.npz"), z=G_Z, rho=G_RHO, t=np.array([0.5 * (t0 + t1), t1]),
                 centres=cn, centres_t=np.stack([cn, cn]), r_min=a.r_min, **{nm: np.stack([Gm[nm], Ge[nm]]) for nm in Gm})
        (m_e, tau_e), (md_e, _) = jax.jvp(lambda tt: mu_of(P, win, tt), (win[1],), (jnp.ones(()),))
        TRJ_F = os.path.join(a.out, "trajectory.csv")
        new = not os.path.exists(TRJ_F)
        with open(TRJ_F, "a") as ft:
            if new:
                ft.write("window,t,z_c,dz_c_dt,mu,dmu_dt,tau\n")
            ft.write(f"{k},{t1},0.0,0.0,{float(m_e)},{float(md_e)},{float(tau_e)}\n")
        V = Ge["val"]
        asym = lambda i: np.nanmax(np.abs(V[:, :, i] - V[::-1, :, i]))
        print(f"  t = {t1:g}: template mass mu = {float(m_e):.6f}, d mu/dt = {float(md_e):+.3e}, template time tau = "
              f"{float(tau_e):.5f}; reflection z -> -z on the grid (|z| < 8, rho < 8), max |f(z) - f(-z)|: alpha "
              f"{asym(AL):.2e}, chi {asym(CHI):.2e}, Khat {asym(ns['KHAT_IDX']):.2e}; constraints on the grid, rms: chi H "
              f"{np.sqrt(np.nanmean(Ge['chiH'] ** 2)):.2e}, chi M {np.sqrt(np.nanmean(Ge['chiM'] ** 2)):.2e}; loss summand on "
              f"the grid, mean {np.nanmean(Ge['q']):.2e}, max {np.nanmax(Ge['q']):.2e}", flush=True)
        if abs(MU_INIT - MASS) < 1e-12 and np.min(np.abs(REF_T - t1)) < 1e-6:     # a check run from ONE hole of the table's mass
            err = report(P, win, t1)[0]
            out_r = REP_R >= 0.3
            print(f"  t = {t1:g}: rms vs the 1D reference over r >= 0.3 and the 5 rays: " + ", ".join(
                f"{nm} {np.sqrt((err[:, out_r, j] ** 2).mean()):.2e}" for nm, j in (("alpha", 8), ("chi", 4), ("Khat", 5), ("B", 9))),
                  flush=True)
        prev = (P, win)
        continue
    if NH == 2:
        if a.move:
            zm, vm = traj(P, win, win[1])
            line = (f"  t = {t1:g}: punctures at z = +-{float(zm):.6f}, velocity of the upper one {float(vm):+.6f}; trained "
                    f"coefficients A, B = {float(P['traj'][0]):+.5e}, {float(P['traj'][1]):+.5e}")
            m_e, md_e, tau_e = MASS, 0.0, t1
            if a.tpl_mu:
                (m_e, tau_e), (md_e, _) = jax.jvp(lambda tt: mu_of(P, win, tt), (win[1],), (jnp.ones(()),))
                line += (f"; template mass mu = {float(m_e):.6f}, d mu/dt = {float(md_e):+.3e}, template time tau = "
                         f"{float(tau_e):.5f}")
            print(line, flush=True)
            TRJ_F = os.path.join(a.out, "trajectory.csv")
            new = not os.path.exists(TRJ_F)
            with open(TRJ_F, "a") as ft:
                if new:
                    ft.write("window,t,z_c,dz_c_dt,mu,dmu_dt,tau\n")
                ft.write(f"{k},{t1},{float(zm)},{float(vm)},{float(m_e)},{float(md_e)},{float(tau_e)}\n")
        dif, non = report2(P, win, t1)
        rep["t"].append(t1)
        rep["dif_rays"].append(dif)
        rep["nonsph"].append(non)
        np.savez(REP, r=REP_R, theta=REP_TH, fields=np.array(FIELDS), nonsph_names=np.array(["gt", "At", "Ghat", "beta"]),
                 t=np.array(rep["t"]), dif_rays=np.array(rep["dif_rays"]), nonsph=np.array(rep["nonsph"]),
                 centres=cens_np(P, win, t1), config=np.array(str(vars(a))))
        Gm, Ge = grid_map(P, win, 0.5 * (t0 + t1)), grid_map(P, win, t1)
        np.savez(os.path.join(a.out, f"grid_w{k:03d}.npz"), z=G_Z, rho=G_RHO, t=np.array([0.5 * (t0 + t1), t1]),
                 centres=cens_np(P, win, t1), centres_t=np.stack([cens_np(P, win, 0.5 * (t0 + t1)), cens_np(P, win, t1)]),
                 r_min=a.r_min, **{nm: np.stack([Gm[nm], Ge[nm]]) for nm in Gm})
        V = Ge["val"]
        asym = lambda i: np.nanmax(np.abs(V[:, :, i] - V[::-1, :, i]))
        near = (REP_R >= a.r_min) & (REP_R < 1.0)
        print(f"  t = {t1:g}: reflection z -> -z on the grid (|z| < 8, rho < 8), max |f(z) - f(-z)|: alpha "
              f"{asym(AL):.2e}, chi {asym(CHI):.2e}, Khat {asym(ns['KHAT_IDX']):.2e}; constraints on the grid, rms: chi H "
              f"{np.sqrt(np.nanmean(Ge['chiH'] ** 2)):.2e}, chi M {np.sqrt(np.nanmean(Ge['chiM'] ** 2)):.2e}; loss summand on "
              f"the grid, mean {np.nanmean(Ge['q']):.2e}, max {np.nanmax(Ge['q']):.2e}; difference from an isolated hole in "
              f"r < 1 about each hole (rms over the rays): alpha {np.sqrt(np.nanmean(dif[:, :, near, 8] ** 2)):.2e}, chi "
              f"{np.sqrt(np.nanmean(dif[:, :, near, 4] ** 2)):.2e}, Khat {np.sqrt(np.nanmean(dif[:, :, near, 5] ** 2)):.2e}",
              flush=True)
        prev = (P, win)
        if a.move and a.stop_sep > 0 and 2.0 * float(traj(P, win, win[1])[0]) < a.stop_sep:
            msg = (f"stopped after window {k}, t = {t1:g}: the punctures are {2.0 * float(traj(P, win, win[1])[0]):.4f} apart "
                   f"(--stop_sep {a.stop_sep:g}); the two-hole ansatz ends here")
            open(STOP_F, "w").write(msg + "\n")
            print(msg, flush=True)
            break
        continue
    err, non, m = report(P, win, t1)
    rep["t"].append(t1)
    rep["err_rays"].append(err)
    rep["nonsph"].append(non)
    rep["mass_rays"].append(m)
    E = np.array(rep["err_rays"])                                 # (n_t, 5, n_r, 10)
    np.savez(REP, r=REP_R, theta=REP_TH, fields=np.array(FIELDS), nonsph_names=np.array(["gt", "At", "Ghat", "beta"]),
             t=np.array(rep["t"]), err_rays=E, nonsph=np.array(rep["nonsph"]), mass_rays=np.array(rep["mass_rays"]),
             err=np.sqrt((E ** 2).mean(axis=1)), mass=np.sqrt((np.array(rep["mass_rays"]) ** 2).mean(axis=1)),
             config=np.array(str(vars(a))))                       # err, mass: rms over the rays (sing_1d.py's keys)
    out_r = REP_R >= max(a.r_in, 0.2)
    rms = lambda x: np.sqrt((x ** 2).mean())
    print(f"  t = {t1:g}: rms vs the 1D reference over r >= {max(a.r_in, 0.2):g} and the 5 rays: alpha "
          f"{rms(err[:, out_r, 8]):.2e}, chi {rms(err[:, out_r, 4]):.2e}, Khat {rms(err[:, out_r, 5]):.2e}, B "
          f"{rms(err[:, out_r, 9]):.2e}; spread over the rays (max - min): alpha {np.ptp(err[:, out_r, 8], axis=0).max():.2e}, "
          f"Khat {np.ptp(err[:, out_r, 5], axis=0).max():.2e}; non-spherical parts, max: gt {non[:, out_r, 0].max():.2e}, "
          f"At {non[:, out_r, 1].max():.2e}, Ghat {non[:, out_r, 2].max():.2e}, beta {non[:, out_r, 3].max():.2e}; "
          f"m/M - 1 at r = 1 on the rays: " + " ".join(f"{np.interp(1.0, REP_R, mm):+.1e}" for mm in m), flush=True)
    prev = (P, win)
print("done:", a.out)

"""Problem configuration and sampling for the shell  rho_in <= |x| <= rho_out."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from .exact import lambda0_from_k
from .exact import rho_in as rho_in_of_R0


@dataclass
class Config:
    # ---------------------------------------------------------------- physics
    R0: float = 1.0                 # exact-solution parameter used for milestone 1
    rho_out: float = 20.0
    # Constant part of lambda on the inner sphere.  None (the default) DERIVES it so that
    # the solution is the one with lambda -> 1 at infinity:
    #     lambda_0 = k (rho_g - R0)/(rho_g + R0),  rho_g = sqrt(inner_radius^2 + R0^2),  k = 1.
    # lambda -> c lambda is an exact symmetry of the system, so k is a free normalisation
    # and every run uses k = 1 (see exact.lambda0_from_k).  Pass --lam0 to sit on another
    # branch; the banner and the report then print the k it implies.
    lam0: float | None = None
    # True while lambda_0 is derived rather than given: it is recomputed by every
    # __post_init__ call, which is what makes the CLI's build-then-override pattern
    # (Config() first, --R0/--inner-radius after) come out right.  The CLI clears it when
    # --lam0 is passed.  Stored configs from before this field existed default to False,
    # so their recorded lambda_0 keeps its meaning.
    lam0_auto: bool = False
    inner_radius: float | None = None   # areal radius required on the inner sphere
                                        # None -> 2, the radius in the problem statement
    lam_bc_S1: float = 0.0          # dipole amplitude    S1 * z / rho_in
    lam_bc_S2: float = 0.0          # quadrupole amplitude S2 * (z^2-(x^2+y^2)/2)/rho_in^2
    # The axis of the S1/S2 data (a vector, normalised on use); None = z.  An off-axis datum is the
    # same problem rotated, so its solution is the rotated axisymmetric one -- which is what lets a
    # 3-D network be graded against the axisymmetric spectral reference (scripts/grade_rotated.py).
    lam_bc_axis: tuple | None = None
    # h_rr on the inner sphere is deliberately NOT constrained by default: the metric on
    # the inner sphere (round, areal radius inner_radius) already fixes the scaling
    # freedom h -> s^2 h, and pinning h_rr as well over-determines the radial gauge --
    # the exact solution does not satisfy it once the inner sphere is placed anywhere
    # other than the canonical chart.  `--inner-h-rr V` still sets it if you want it.
    # Inner boundary data.  "spherical" is the physical problem statement (round sphere of
    # radius inner_radius plus the prescribed polynomial lambda); "reference" takes the data
    # from the exact reference instead, for a manufactured check of a solution whose inner
    # data is not that polynomial -- the Weyl two-black-hole configuration, for instance.
    inner_bc: str = "spherical"      # "spherical" | "reference"
    # Gauge.  "none" is the harmonic (de Donder) condition Gamma^i_{jk} h^{jk} = 0.
    # "cylindrical" imposes the inhomogeneous source
    #     Gamma^i = (h_rhorho - 1) h^{ij} d_j ln rho ,
    # which is what a chart adapted to an axisymmetric solution satisfies (stationary/
    # weyl.py derives it and verify_weyl.py checks it).  The source is built from the
    # CANDIDATE's own metric, so it needs no knowledge of the solution.
    gauge_source: str = "none"       # "none" | "cylindrical"
    # The Weyl two-black-hole reference (symmetric Israel-Khan): two rods on the axis, each
    # of mass weyl_half_length, separated by a gap 2*weyl_half_gap.  rho_in must clear
    # weyl_half_gap + 2*weyl_half_length.
    weyl: bool = False
    weyl_half_length: float = 1.0        # mass of the upper hole (rod length / 2)
    weyl_half_length_b: float | None = None   # the lower hole; None -> equal masses
    weyl_half_gap: float = 0.5
    weyl_n_quad: int = 400
    # Rotate the whole configuration by this angle in the z-x plane (about +y).  The metric
    # and lambda are induced on the inner sphere from the ROTATED exact solution, so the run
    # is a manufactured one like the others, but the solution now has no symmetry at all --
    # the axisymmetric ansatz cannot represent it and the 3-D one must -- and the cylindrical
    # gauge condition rotates with the rods, since it is a statement about the chart and not
    # about the geometry (see stationary.weyl.gauge_source_from_metric).
    weyl_rotate_deg: float = 0.0
    # The STATIONARY system with Kerr as the exact solution (stationary/kerr.py): the network gets
    # the twist potential psi as one more output, the equations are those of g = -V(dt+omega)^2
    # + h/V, and the inner data, the Robin source and the reference come from Kerr in the
    # untwisted harmonic chart.  kerr_M, kerr_a in CHART units (M_phys/rho_phys with the chart's
    # rho_in = 1); the inner sphere must lie outside the ergosphere.  gauge_source "weighted" is
    # the gauge div(a grad x^i) = 0, a = 1 + psi^2/V^2 (Paper/notes/kerr_fluxes.tex).
    kerr: bool = False
    kerr_M: float = 0.5
    kerr_a: float = 0.3
    # Manko-Novikov instead of Kerr (stationary/manko_novikov.py): Kerr (kerr_M, kerr_a) plus the
    # extra quadrupole parameter beta, in the Weyl-Papapetrou chart with the cylindrical gauge
    # source.  None = Kerr.  Set by --mn-beta, which implies --kerr.
    mn_beta: float | None = None
    mn_n_quad: int = 64
    inner_h_rr: float | None = None
    rho_in: float | None = None     # None -> sqrt(4 + R0^2): the areal-radius-2 sphere

    # ------------------------------------------------------- outer boundary
    outer_bc: str = "dirichlet_exact"   # "dirichlet_exact" (milestone 1) | "robin"
    ref_solution: bool = False          # build the exact reference for diagnostics only
    robin_source: bool = False           # inhomogeneous Robin source (manufactured test)
    ref_asymptotic: float | None = None  # if set, reference has lambda -> this value
    lam_inf: float | None = None        # asymptotic lambda; None -> learnable (robin)
    lam_inf_init: float = 1.0           # initial value when lam_inf is learnable
    # decay exponents of the Robin condition  n^i d_i f = -p (f - f_inf)/rho.
    # The system forces h ~ 1/rho^2, Gamma ~ 1/rho^3, lambda ~ 1/rho (measured for
    # the exact solution), so a single exponent p = 1 for every field would impose
    # the wrong asymptotics and create a boundary layer at rho_out.
    robin_exps: dict = field(default_factory=lambda: dict(h=2.0, G=3.0, lam=1.0))
    # Higher-multipole Robin: instead of forcing each field onto its single leading
    # decay power, annihilate the first `robin_order` powers with the Euler operators
    #     prod_{i=0}^{n-1} (rho d_rho + (base+i)) (field - field_inf) = 0 .
    # These operators commute and annihilate exactly rho^-(base+i), so n=1 reproduces
    # the first-order condition above, n=2 allows the next multipole through, etc.
    # Example (lambda, base 1, n=2):  rho^2 lam'' + 4 rho lam' + 2 (lam-1) = 0.
    robin_order: int = 2
    robin_orders: dict | None = None     # per-field override, e.g. dict(h=4, G=1, lam=4)
    robin_include_G: bool = True         # impose the Robin condition on Gamma too.
                                         # In the metric-only (hybrid) schemes Gamma is
                                         # derived from h, so its condition is redundant
                                         # and is what forces fifth derivatives of h.

    # ---------------------------------------------------------------- model
    arch: str = "sym"               # "sym" (spherically symmetric ansatz) | "3d"
    # The Laplacian recipe's network (Laplace_Robin.md section 7.2): 20 wide, 6 deep, and no
    # Fourier features in t.  Small on purpose -- the quasi-Newton phase carries a DENSE
    # inverse Hessian, n_params^2, which is 0.04 GB here and 1.57 GB at the old 64x4 net --
    # and that file measures Fourier features as not worth the extra stiffness the
    # higher-order Robin condition then sees.  Use --width/--depth/--fourier to override.
    width: int = 20
    depth: int = 6
    fourier: int = 0
    decay_feature: bool = False      # add rho_in/rho to the network features
    z_reflect: bool = False          # axisym_hybrid: z -> -z symmetry by construction (S1 = 0 data)
    ricci_form: str = "full"         # "full" | "harmonic" (DeTurck reduction; geometry._RICCI_FORM)

    # ------------------------------------------------------------- sampling
    n_coll: int = 4096
    n_bnd: int = 256
    # Points on the OUTER sphere specifically; None means `n_bnd`.  Its own knob because the
    # outer sphere carries the Robin conditions, the averaged pins and (with --pin-far) the
    # value pins, while the inner sphere carries only the imposed data -- so the two do not
    # want the same resolution, and doubling both in order to double one spends boundary
    # points on the cheaper of the two.
    n_bnd_outer: int | None = None
    resample_every: int = 500
    # Residual-weighted resampling (--rar-frac, 2026-12-09; 0 = off, the recipe).  At every redraw
    # AFTER the first, this fraction of the collocation points is not drawn from the base (radial)
    # distribution but selected from a pool of `rar_pool` times as many base-distributed points,
    # without replacement, with probability proportional to d/<d> + 1, where d is the point's own
    # contribution to the interior loss (losses.pde_point_density) at the current parameters and
    # <d> its mean over the pool.  No importance weights: the training loss then emphasises where the
    # residual is large on purpose.  The plateau rule's fixed sample and the fresh-sample check stay
    # on the base distribution, so those numbers remain comparable between runs.
    # The rule between quasi-Newton blocks (train.ssbroyden_phase).  The inverse Hessian H is
    # carried from block to block; the next block restarts from the identity when this one lowered
    # its loss -- from its own start to its own end, on its own sample -- by less than the fraction
    # qn_stuck_tol (the RESTART rule, the recipe since 2026-12-09; 0 = never restart, since the
    # line search only accepts decreases).  qn_like_for_like = False is the rule of every run made
    # before that day (--qn-old-block-rule): the block's final loss against the PREVIOUS block's,
    # which after a redraw was measured on other points, so H was dropped on sampling noise
    # (Paper/notes/block_rule_report.md).
    qn_like_for_like: bool = True
    qn_stuck_tol: float = 1e-3
    # A block that ends ABOVE its own starting loss on its own sample (the strong-Wolfe search can
    # hand back a worse trial point when it fails) is rejected like a non-finite one: starting
    # point kept, identity, another sample.  2026-12-10; --no-qn-reject-increase restores the
    # earlier behaviour (the block was kept and the next one restarted from the identity).
    qn_reject_increase: bool = True
    # A block that starts from the identity: "one" = H = I (first trial step -g), "loss" =
    # H = (f/|g|^2) I (first trial step predicted to lower the loss by the loss itself; scale
    # free).  "loss" is needed in a second stage, where |g|^2 is below the rounding of the loss
    # (train.ssbroyden_phase); 2026-12-11.
    qn_identity_scale: str = "one"
    rar_frac: float = 0.0
    rar_pool: int = 4
    radial: str = "log"              # "uniform" | "log" | "volume" | "hybrid"
    # "hybrid" draws `radial_log_frac` of the points log-uniformly in rho and the rest
    # uniformly in volume (see sample_shell).  The two extremes are not usable on their own for
    # a shell ratio of 100: log keeps the near field and thins the far field, volume is equally
    # dense per unit volume but puts 0.19 of 27768 points inside rho = 2 (measured on the
    # pq_c100_vacC_volpts run, whose inner boundary layer was therefore unresolved).
    radial_log_frac: float = 0.5
    # No collocation point closer to the symmetry axis than sin(polar angle) = axis_floor (points
    # drawn inside that cone are moved onto it).  For the CYLINDRICAL gauge: its source is
    # (h_rhorho - 1) grad ln(rho_cyl), bounded only if h_rhorho = 1 on the axis, which a network
    # satisfies up to its error delta -- so the gauge residual is delta/rho_cyl, its square is not
    # integrable over directions (log divergence), and a sample's loss has no finite variance: a
    # few points next to the axis carry it (scripts/residual_where.py; mn_b1_r100_st2_rar,
    # 2026-12-11).  With the floor the integrand is bounded and the cone left out has a fraction
    # floor^2/2 of the solid angle.  0 = off.
    axis_floor: float = 0.0

    # --------------------------------------------------- weights / scaling
    ricci_lam_source: float = 1.0     # THE correct source: Ricci_ab = d_a lam d_b lam / 2 lam^2.
                                      # 0 -> solve Ricci = 0, dropping lambda's back-reaction,
                                      # for which h = I3 is an exact solution (a spectator
                                      # metric); --ricci-lam-source 0 is the explicit opt-out
    # Which form of the lambda equation is imposed (see geometry.set_lam_eq_form):
    #   "lambda"  Delta_h lam - (1/lam) |d lam|^2_h = 0
    #   "log"     the same equation for phi = log lam, Delta_h phi = 0
    # Identical solution sets -- Delta_h phi = (1/lam)[Delta_h lam - (1/lam)|d lam|^2_h] --
    # but not identical losses: the "lambda" residual is homogeneous of degree one in lam, so
    # driving lam to zero makes it vanish (measured on runs/pq_c100_vac6_fixref: lambda
    # collapsed 0.25 -> 1e-7 within rho = 1.8 and the loss still read 2.8e-13), while the
    # "log" form divides by lam and therefore charges for exactly that collapse.
    lam_eq_form: str = "lambda"       # "lambda" | "log"
    # Relative residuals: divide each group's residual by the sum of the absolute values of the
    # terms it is made of (`geometry.set_relative_terms`).  The result is dimensionless and in
    # [-1, 1], so no rho^d weight is applied in this mode and a residual that is small only
    # because its terms are small (the lambda equation is homogeneous in lambda) is charged at
    # its true relative size instead of vanishing.  Alternative to lam_eq_form="log"; asking for
    # both is rejected, because Delta_h(log lam) is a single term.
    relative_terms: bool = False
    eq_weights: dict = field(default_factory=lambda: dict(
        compat=1.0, ricci=1.0, gauge=1.0, lam_eq=1.0))
    scale_exps: dict = field(default_factory=lambda: dict(
        compat=1.0, ricci=2.0, gauge=1.0, lam_eq=2.0))
    # These exponents are not free weights: sqrt(compat) and Gamma h have dimension
    # 1/length, Ricci and box(lambda) have 1/length^2, so multiplying by rho or rho^2
    # (with scale_ref = None, i.e. the LOCAL rho) makes every residual dimensionless.
    # The consequence is worth knowing before choosing a chart: together with the
    # rho_in- and log-normalised network features and the scale-invariant Euler operator
    # rho d_rho, it makes the WHOLE loss invariant under scaling the shell and whatever
    # lives in it -- measured, not just argued: the manufactured Weyl loss on a covariantly
    # perturbed Weyl candidate is 1.720418e-02 in [7.5, 75], [0.1, 1] and [0.01, 0.1]
    # alike, equal to every printed digit and in every group.  So at a fixed shell RATIO
    # the chart is a no-op here; what a [0.01, 1] recipe really changes is the ratio
    # (100 instead of 10), i.e. how far outside the source the outer sphere sits.
    scale_ref: float | None = None   # None -> use local rho; else a fixed length
    # A far-field weight ON TOP of the dimensionless exponents: the LOSS weight of an interior
    # point is 1 + (rho/rho_c)^q, i.e. each residual is multiplied by sqrt(1 + (rho/rho_c)^q).
    # Inside rho_c the equations keep their dimensionless weight; outside the weight grows like
    # rho^q.  Raising the exponents instead (--scale-exps 3,4,3,4, "rho^4") weights the loss by
    # rho^4 from rho_in on, so with rho_in = 1 the far rows outweigh the inner ones by 1e8 and
    # the inner field gets 2-5x worse (DSGNAR.md 9.2, round 3).  None = off.  (rho_c, q).
    far_weight: tuple | None = None
    w_inner: float = 100.0     # the boundary weights of the working family
    # (was 10; 100 is what the correct-source predecessor runs used, and the NEW defaults below
    # -- pin_h_robin, ricci_lam_source = 1 -- are the settings a run should not have to remember)
    w_outer: float = 100.0

    # ------------------------------------------------ asymptotic-value pins at rho_out
    # A Robin condition is a DIFFERENTIAL combination, and its kernel contains the leading
    # decaying modes of the exact solution (lambda: rho^-1, rho^-2, rho^-3 with base 1;
    # h: rho^-2, rho^-3, rho^-4 with base 2).  It therefore says nothing about the AMPLITUDE
    # of those modes, and that amplitude is the branch.  Measured on the production geometry:
    # the order-3 lambda combination at rho_out is a cancellation of terms of order 0.1
    # (rho^3 lam''' = +6.77e-02, 9rho^2 lam'' = -2.04e-01, 18rho lam' = +2.05e-01,
    # 6(lam-1) = -6.89e-02) that leaves 1.3e-08 -- so a wrong level is paid for out of the
    # derivatives -- and the exact h deviation from delta IS the rho^-2 kernel mode, so the
    # h condition is satisfied identically (residual 3e-31) whatever that amplitude is.
    # The three quadrupole runs that lost the branch all did so with a lambda outer Robin
    # residual (rms, at rho_out) at or below 2.6e-04, against a level error of 0.68 to 0.96:
    #   production_quad          lambda(rho_out) = 0.0238 (target 0.98852)  rms 2.6e-04
    #   production_quad_half     lambda(rho_out) = 0.0467                  rms 4.6e-06
    #   production_quad_quarter  lambda ~ 0.31 flat (lambda = const)       rms 7.2e-06
    # These pins impose VALUES instead, which cannot be traded against derivatives:
    #   pin_lam    -- the spherical MEAN of lambda at rho_out (the monopole that carries the
    #                 branch); its l >= 1 content stays free for the Robin conditions, which
    #                 is what a later Robin-only relaxation phase needs to fix the multipoles.
    #   pin_h_tan  -- the tangential metric at rho_out, angle by angle (equivalently the areal
    #                 radius there); separates the radial gauge component.
    #   pin_h_rr   -- h_rr at rho_out (its own flag: the inner data deliberately leaves h_rr
    #                 free, and this is the radial gauge component).
    # The pin values are the exact reference's own values at rho_out, so nothing is
    # hard-coded; for the quadrupole problem the true solution differs from them by
    # ~S2 (rho_in/rho_out)^3 = 8e-08, i.e. 800x below the order-1 Robin floor (6.6e-05).
    # Both pins act on the same object, the spherical mean minus the asymptotic value, and
    # they are the first two members of the SAME operator family --robin-orders uses:
    #     order 0:  <lam> - lam_inf = 0                      (the value; prod over no factors)
    #     order 1:  rho d_rho <lam> + (<lam> - lam_inf) = 0   (the first-order combination)
    # Order 0 is what `pin_lam` does and needs the reference's own value at rho_out.  Order 1
    # is `pin_lam_robin` and needs NO reference, only lam_inf, which is what makes it the one
    # pin available to a run whose inner data are angular (S1/S2): for those the spherical
    # reference is not a solution at all, so order 0 would be pinning a departure.  The
    # general order-n combination is `robin_operator(lam, x, base=1, order=n, inf_val=lam_inf)`
    # averaged, so extending this to order 2 or 3 is one parameter if it is ever wanted.
    # Neither is a substitute for the POINTWISE Robin condition at the configured order: the
    # mean fixes the monopole, the pointwise condition is what constrains the local, angular
    # content, and a run needs both.
    pin_lam: bool = False
    # order 1, and it constrains the SHAPE of the monopole rather than its size: `rho d_rho +
    # 1` annihilates rho^-1 exactly, so it is blind to the monopole amplitude a in
    # lam = 1 + a/rho -- which is deliberate.  The amplitude is not known a priori for a run
    # with angular inner data (that is what Robin conditions are for); it is fixed by the
    # inner data and the interior, while this pin fixes the rho^-2 and rho^-3 terms and
    # rejects the constant branch outright (measured: the exact solution gives 1.7e-11, the
    # lambda ~ 0.31 branch 4.8e-01).  Its floor on the exact solution is the order-1 residual
    # -2 R0^2 / rho_out^2 (4.2e-06 at ratio 400), i.e. negligible at the solution and 10
    # orders decisive away from it.
    pin_lam_robin: bool = False
    # ... and the same pin on the Geroch-Hansen potential P = (1 - lam^2)/(4 lam) instead of lam:
    # <(rho d_rho + 1)(P - P_inf)> = 0.  The lam version is NOT satisfied by the exact solution:
    # lam = 1 - 2M/rho + 2M^2/rho^2 - ..., and rho d_rho + 1 leaves the 2M^2/rho^2 term, so at
    # rho_out = 100 the exact spherical solution violates it by 6.6e-5 and pays w_pin x that^2
    # = 4.3e-7 -- the whole loss of every rho^4-weighted run and of the nonlinear reference
    # (98% of it, measured; DSGNAR.md 9.2).  P's monopole is M/rho + M^3/(3 rho^3), with no
    # rho^-2 term, so on P the floor is 1.5e-11.  Off by default so older runs reproduce.
    pin_lam_potential: bool = False
    pin_h_tan: bool = False
    pin_h_rr: bool = False
    # The AVERAGED Robin condition for the metric -- the same construction as pin_lam_robin,
    # applied to the two objects the value pins above act on:
    #     <h_rr>:  rho d_rho <h_rr> + 3 (<h_rr> - 1) = 0
    #     <g2>:    rho d_rho <g2>   + 2 (<g2>   - 1) = 0       g2 = (tr h - h_rr)/2
    # The bases are not chosen, they are measured: the exact solution's <h_rr> - 1 decays as
    # rho^-3.000 and its <g2> - 1 as rho^-1.998, so `rho d_rho + b` annihilates each for
    # b = 3 and b = 2 respectively -- NOT the base 2 the POINTWISE h condition uses, which is
    # why this cannot reuse that exponent.  Measured residuals on the exact solution at
    # rho_out = 4: h_rr 5.5e-14 (machine zero -- the deviation is purely rho^-3, with none of
    # the admixture that leaves the lambda pin a 4.2e-06 floor), g2 5.4e-09.
    #
    # What it holds, and it is exactly what the value pins held, but with no reference: a
    # wrong level c at rho_out moves the pin by b*c, so a 1% error is 3e-02 (h_rr) or 2e-02
    # (g2), eleven orders above the floor.  <h_rr> is the CHART scale -- the harmonic
    # diffeomorphism freedom makes h_rr = 1/F'^2 a constant, and a constant is rejected by 3x
    # itself -- and <g2> is the size of the outer sphere.  This is the reference-free
    # replacement for pin_h_rr and pin_h_tan.
    #
    # Its blind spot is the lambda pin's: `rho d_rho + 3` annihilates a rho^-3 deviation of ANY
    # amplitude, so it fixes the SHAPE and the level, not the size of the deviation.  And it is
    # the averaged value only -- the pointwise order-3 condition above is untouched and is what
    # constrains the angular content.
    pin_h_robin: bool = True    # ON by default: without it the metric's overall
                                # amplitude is a near-flat direction and h drifts to a
                                # constant multiple of I3 (measured: h_rr -> 0.56 and
                                # 0.85 at rho = 99).  --no-pin-h-robin opts out
    # The decay powers the two averaged metric conditions use, as `{"h_rr": b, "g2": b}`.
    # None means the measured defaults (3, 2).  THEY ARE A PARAMETER BECAUSE THEY ARE AN
    # ASSUMPTION: those two numbers were measured on the SPHERICALLY SYMMETRIC reference, and
    # `h_rr - 1 ~ rho^-3` comes from its chart freedom (the c2 term of F = c1 rho + c2 F2),
    # which says nothing about a solution whose inner data are angular.  The multipole
    # expansion of THIS problem need not match the spherical one -- taking the angular average
    # is precisely what avoids assuming that -- so the powers have to be settable, and any run
    # that relies on them is relying on a measurement, not on a derivation.
    h_robin_bases: dict | None = None

    # Appends `res(jit=<compiled executables> maps=</proc/self/maps lines>)` to each per-block
    # line, so a run that dies of a host allocation failure says whether it was COMPILING
    # itself to death.  A JIT cache that grows block after block means something in the phase
    # retraces, and every trace leaks LLVM section memory that is never returned: two runs of
    # this problem died at exactly block 23, at 2300 iterations, after 1.5 h, with
    # "LLVM ERROR: Unable to allocate section memory!" -- identical failure points across
    # different code and different thread counts, which is accumulation, not contention.
    log_resources: bool = False
    w_pin: float = 100.0        # weight of the pin group, independent of w_outer
    # Centre-of-mass gauge condition, usable on ANY sphere (COM_GAUGE.md 4b): the dipole flux
    #     d^i(rho) = (1/4 pi) oint ( x^i dU/dn - U dx^i/dn ) dA_h,   U = ln(lambda)/2,
    # is the same on every sphere for a solution in harmonic gauge (Green's identity: U and x^i are
    # h-harmonic) and equals M a for a mass M displaced by a.  d = 0 puts the asymptotic origin at
    # the centre of mass -- a gauge choice available for any data, involving l = 1 only.  The
    # networks otherwise drift to a residual harmonic gauge mode with d ~ -0.025 (a ~ -0.04).
    # None = off; else the chart radii of the spheres it is imposed on.  Fixed quadrature (Gauss-
    # Legendre x uniform phi), not random points: the integrand's zero-mean parts (U n_z) would
    # make a Monte Carlo estimate as noisy as the signal.
    com_radii: tuple | None = None
    w_com: float = 100.0
    # ROTATION gauge condition (2026-11-10, Paper/NOTES.md "The off-axis error"): the centre of mass
    # fixes the three asymptotic translations; the three rotations are left, as the axial l = 1
    # harmonic mode xi = c x x / rho^3 (a rigid rotation of the inner sphere, invisible to the inner
    # data at first order, to the Robin condition on h and to lambda).  Its conserved flux:
    #     r_k(rho) = (1/8 pi) oint sqrt(h) (x  x  h^-1 n)_k rho^2 dOmega
    # (Green's identity for the h-harmonic coordinates x^i, x^j: the antisymmetric part of
    # oint x^i dx^j/dn dA_h; its divergence is eps_kim x^i d_l(sqrt h h^lm) = 0 in harmonic gauge),
    # 0 in flat space, and r = c for the mode.  r = 0 is a gauge choice available for any data.
    # None = off; else the chart radii of the spheres.  Same quadrature as the centre of mass.
    rot_radii: tuple | None = None
    w_rot: float = 100.0

    # ------------------------------------- radial derivative of the lambda equation
    # The lambda-equation is second order, so the loss is blind to lambda''', and lambda'''
    # at rho_out is where the order-3 Robin condition lets a wrong far-field level hide (its
    # kernel is rho^-1, rho^-2, rho^-3, so its residual is a cancellation of terms of order
    # 0.1 leaving 1.3e-08 -- measured on runs/production_quad_quarter: outer Robin 7e-06 with
    # lambda(rho_out) = 0.31 against 0.9885193).  Weighting d(rho)/d rho of that residual,
    # scaled by rho^3 to stay dimensionless (lam_eq is 1/length^2, its radial derivative
    # 1/length^3, and scale_exps['lam_eq'] = 2), makes the loss see exactly that content.
    # 0 (the default) turns the term off entirely: nothing is even differentiated.
    w_lam_eq_radial: float = 0.0
    # --pde-radial: add the RADIAL DERIVATIVE of every equation group's residual at the
    # collocation points, carrying the group's OWN weight (one extra rho for dimensions;
    # no compat).  Off by default.  See RADIAL_DERIVATIVES.md.
    pde_radial: bool = False
    # --inner-tangential: add rho (I - n n) grad of every inner residual at the inner boundary
    # points (losses.inner_bc_raw, keys "<field>_dtan"), so the inner condition is an H^1 norm of
    # the data mismatch on the sphere instead of an L^2 one.  Same weight as the inner group.
    inner_tangential: bool = False
    # --stage-base <run>: train a second-stage network (model.StagedCorrection for the axisymmetric
    # network and the 3-D stationary one, model.StagedNet for the static 3-D one), a correction of scale
    # stage_eps on top of that run's frozen solution, with the same loss.  width/depth/fourier are
    # the correction's.  The base is reloaded from its run directory whenever this run is loaded.
    stage_base: str | None = None
    stage_eps: float = 1e-4
    # second stage (model.StagedCorrection): the correction's first-layer weights x this
    stage_first_scale: float = 1.0
    # ... and the standard deviation of its last layer at the start: 0 (default) starts the stage
    # exactly at the first stage; 1e-2 is the random start of the October trial (StagedNet), kept as
    # a control (--stage-out-std)
    stage_out_std: float = 0.0

    pde_ramp_steps: int = 0     # ramp the PDE weights in over this many steps (0 = off)
    # Period in OPTIMISER ITERATIONS, counted on one counter that Adam and the
    # quasi-Newton phase both advance, so `--steps 0 --reweight-every 1500` reweights every
    # 1500 quasi-Newton iterations.  It used to be an Adam-step period, which meant a run
    # that skipped or shortened Adam never reweighted at all
    # (runs/production_quad_quarter_pin_r400 asked for 1500, ran 8000 quasi-Newton
    # iterations, and logged no [reweight] line).
    reweight_every: int = 0     # gradient-norm adaptive reweighting period, OFF by default:
                                # the rule's output changed after the runs it was tuned on
                                # (it now sets lam_eq = 0.707 where pq_u100_s2_12 got 4, a
                                # 5.7x different objective, and the new runs stall at 2e-02)
                                # so it must be opted into: --reweight-every 500
    reweight_max_ratio_inv: float = 0.5   # per-update cap: weights move by at most 2x
    # Cumulative band: over a whole run a PDE weight may not move further than this
    # factor from its configured value.  Without it the rule w ~ 1/||grad term|| drifts:
    # in runs/control_ord1 the `compat` weight (identically satisfied in the metric-only
    # schemes, residual ~1e-21) grew 64x while `lam_eq` -- the group with the largest
    # residual -- was driven down 2.1x, i.e. the most violated equation ended up with the
    # least relative weight.  Groups whose gradient is below noise (`reweight_floor`
    # relative to the largest) are excluded from the target and left alone entirely.
    reweight_band: float = 4.0
    reweight_floor: float = 1e-6

    # ---------------------------------------------------------- optimisation
    steps: int = 20000
    lr: float = 1e-3
    lbfgs_steps: int = 300
    # Quasi-Newton phase.  "ssbroyden" runs Crunch's self-scaling Broyden (the JAX fork
    # tracked here as Jax/Crunch, also looked for inside Stationary/ and above the repo --
    # see train._crunch_candidates -- imported lazily and falling back to optax.lbfgs when
    # none of them is present); "lbfgs" forces the optax path.  SSBroyden carries a
    # *dense* inverse-Hessian estimate, n_params^2: the production network (13 828
    # parameters) needs 1.53 GB in float64 and 0.76 GB in float32, which qn_max_H_gb caps.
    qn_method: str = "ssbroyden"    # "ssbroyden" | "lbfgs" | "dsgnar"
    qn_max_H_gb: float = 2.0        # refuse the dense SSBroyden estimate above this
    # --------------------------------------------------------------- DSGNAR
    # The Gauss-Newton phase (stationary/dsgnar.py, vendored from Evolution_try).  It minimises
    # the SAME objective as the other phases, in the residual-vector form
    # (losses.residual_vector), and each iteration costs `dsgnar_sketch` batched
    # Jacobian-vector products plus one SVD of that size, so the sketch is the cost knob.
    # `dsgnar_sketch = 0` means round(n_params/3), which is the reference implementation's
    # default and is too large here (13 828 parameters would need 4609 tangents ~ 15 GB of
    # tangent batch); 128-512 is the range that fits a GPU for this problem.
    dsgnar_steps: int = 200
    # Restart cycles: run DSGNAR `dsgnar_cycles` times, each from the previous cycle's parameters
    # on a FRESH collocation sample with a fresh trust region (radius and lambda reset), for at
    # most `dsgnar_cycle_steps` iterations (None = dsgnar_steps).  Every DSGNAR arm so far ended
    # by the radius collapsing on one sample; a new sample and a new start is the cheap way out.
    dsgnar_cycles: int = 1
    dsgnar_cycle_steps: int | None = None
    dsgnar_sketch: int = 0
    dsgnar_stage1_ratio: float = 0.15   # target decrease ratio while lambda is being driven down
    dsgnar_stage2_ratio: float = 0.5    # ... and after it has bottomed out
    dsgnar_delta0: float = 1.0          # initial trust-region radius
    dsgnar_delta_min: float = 1.0e-14   # stop below this radius
    dsgnar_omega: float = 1.0e-8        # regularisation floor
    # Tangents pushed through in blocks of this size instead of all s at once.  0 = all at
    # once (the reference implementation, and a 4.78 GiB allocation at s = 128 on this
    # problem: measured OOM).  The peak memory is set by this, not by the sketch size.
    dsgnar_chunk: int = 0
    # Rows per block in the CountSketch, which builds an `rows x s x K` workspace: the
    # second allocation the GPU refused (8.87 GiB at rows ~ 4e5, s = 128).  0 = all rows at
    # once.  4096 keeps the workspace at a few MB per block and changes no number.
    dsgnar_row_chunk: int = 4096
    # Fraction and count for the safeguarded step length: the lifted step `Omega S p` is
    # scanned at 1, bt, bt^2, ... and the first length that lowers the loss is taken.  The
    # trust region lives in the sketch space, so its radius does not fix the length that
    # reaches the parameters -- and on this problem that mismatch is what stalled every run
    # (first step rejected with rho ~ -1, then ~28 geometric rejections to delta_min).
    dsgnar_backtrack: float = 0.5
    dsgnar_backtrack_steps: int = 4     # 1, 1/2, 1/4, 1/8, 1/16
    # Calibrate the sketched model's predicted decrease by the median measured/predicted
    # ratio over the 25 probes, which already evaluate the true loss.  The sketch is
    # measured 12x over-optimistic on this problem (n=2285, s=128), and that alone made
    # every ratio ~0.02 against a 0.15 target, so the radius walked to delta_min.
    dsgnar_calibrate: bool = True
    # CountSketch hashes: the row sketch's variance falls like 1/K, and the sketch's
    # estimate of the model decrease is measured NOISE-limited here (the prediction stays at
    # ~1.6e-02 across s = 64..512 while the true model varies 4x).  The reference uses 4.
    dsgnar_hashes: int = 4
    # An ACCEPTED step never shrinks the trust region (only a rejected one does): the
    # model's ratio is not trustworthy enough to justify shrinking after a success, and with
    # the safeguarded length a too-large radius is safe.  Measured: without this the radius
    # walked to delta_min at iteration 76 of a run that had accepted 72 of them.
    dsgnar_grow_on_accept: bool = True
    # Floor for the trust region, as a fraction of the radius that last produced an accepted
    # step (0 disables).  Rejections are the only remaining shrink source, and 32 of them at
    # WINDOW_SCALE = 3 walk 1.5 to 1e-14: both finished runs stopped early that way (r10 at
    # 266 of 600 iterations, c100 at 508 of 2000) with the line search still able to descend.
    dsgnar_radius_floor: float = 1.0e-3   # of the HIGH-WATER MARK of the radius, not of the
                                          # last accepted one (that decays with it)
    # What the paper (Webb, Jerad & Cartis, arXiv:2607.02194) does and the phase above did not
    # (DSGNAR.md section 9).  All off by default; `--dsgnar-paper` turns the paper's set on.
    dsgnar_reweight_alpha: float = 0.0      # UpdateWeights exponent per condition (paper: 0.05)
    dsgnar_fixed_sketch: bool = False       # one sketch for the whole phase (paper 3.2.2)
    dsgnar_reject_overshoot: bool = False   # reject rho > target + 0.1, expand the radius (3.4)
    dsgnar_line_scan: bool = True           # the 1, 1/2, ... scan; the paper has none
    # Impose the inner boundary data by construction rather than by a penalty: the fields
    # are blended with the datum (taken at the same direction) with weight 1 - rho_in/rho,
    # so they ARE the datum on the inner sphere.  The residual maps show the soft inner BC
    # competing with the PDE loss in a thin ring at r = rho_in, which is where the raw
    # lambda-equation residual is concentrated in both finished runs.
    hard_inner_bc: bool = False
    # Multipoles the OUTER condition is not allowed to act on (--drop-robin-l 1 drops the
    # dipole).  A diagnostic: it leaves that sector free so one can see what the interior
    # pushes into it, and it is how a run separates the Robin window's action on a given
    # multipole from the multipole's own content.
    # The outer Robin condition on a GEOMETRIC LADDER of spheres inside rho_out: the condition
    # is homogeneous and the exact solution satisfies it at every radius, so this is not an
    # approximation -- but at a single radius it is gameable (a thin layer at rho_out satisfied
    # it while the bulk carried a constant l = 2 metric part of ~6%).  1 = the old behaviour.
    outer_shells: int = 1
    # Or an EXPLICIT list of fractions of rho_out, e.g. (1.0, 0.9, 0.8, 0.7): the layer that
    # satisfied the condition sat between rho = 99 and 100, so shells that close in are what
    # bite.  1.0 is the outer sphere itself and is skipped.
    outer_shell_fracs: tuple = ()
    # The scalar outer condition acts on the Geroch-Hansen potential P = (1-lam^2)/(4 lam)
    # and drops the dipolar power from its kernel (--robin-lam-lambda / --keep-lam-dipole opt
    # out).  In lambda the l = 0 rho^-2 term is 2M^2, so dropping that power there would
    # forbid a physical term; in P the rho^-2 power is the dipole alone.
    robin_lam_potential: bool = True
    robin_lam_drop_dipole: bool = True
    outer_shell_ratio: float = 2.0     # radii rho_out / ratio, / ratio^2, ...
    drop_robin_ls: tuple = ()
    # The same for the INNER datum (--drop-inner-l 1): the inner data on these runs carry no
    # dipole, so requiring the field's l = 1 part to match them is itself a dipole condition.
    # Dropping both makes the dipole a completely free mode, which is the point of the test.
    drop_inner_ls: tuple = ()
    # `ckpt_every` also drives an in-phase DSGNAR checkpoint (params_dsgnar.pkl): the phase
    # has no iteration-level checkpointing of its own, and a competitive run is hours long.
    # "Run until the loss plateaus": the quasi-Newton phase is done in blocks of
    # `qn_block` iterations (the inverse Hessian is carried across them), and the run stops
    # when `patience` consecutive blocks improve the loss by less than `plateau_tol`
    # relative -- or when the gradient norm falls below `qn_gtol`, or at the `lbfgs_steps`
    # cap, whichever comes first.  The Adam phase stops on the same rule (checked every
    # `log_every` steps).  `plateau_min_iters` keeps it from stopping in the first blocks,
    # where the loss is still falling fast.
    # VTK export for VisIt (stationary/vtk.py, run by postprocess.sh when this is true):
    # a graded Cartesian grid of the shell, in the PHYSICAL coordinates, one file per run.
    make_vtk: bool = False
    vtk_n_half: int = 20           # points per half axis (geometric -> clusters at rho_in)
    vtk_physical_inner: float = 1.0  # the inner radius in the coordinates to write out
    qn_block: int = 250
    # 0 = the optimiser's gradient test is OFF (default since 2026-12-09).  The test is ABSOLUTE,
    # |grad|_2 <= qn_gtol, and at 1e-9 it ended kerr_a06_one at loss 3.3e-15 before the plateau rule
    # could judge it (Paper/NOTES.md, "How the runs stopped").  The plateau rule and the cap decide.
    qn_gtol: float = 0.0
    # SSBroyden's line search: "armijo" -- Crunch's backtracking (bfgs_backtracking.py: sufficient
    # decrease only, alpha <= 1, no curvature condition, so y.s > 0 is not guaranteed and the
    # inverse-Hessian update can lose positive definiteness) -- or "wolfe": Crunch's bfgs.py, JAX's
    # strong-Wolfe zoom (c2 = 0.9, with two fallback tries), which guarantees y.s > 0 and can
    # lengthen a step.  The default stays "armijo" so that older runs reproduce.
    qn_linesearch: str = "armijo"
    # Hand Crunch the SAME objective object block after block (until the sample or the weights
    # change), calling its minimize_bfgs directly.  Crunch jits its line search with the objective as
    # a STATIC argument, and `minimize` wraps it in a fresh lambda on every call: every block then
    # recompiled the line search (~37 s per block measured on a tiny CPU run) and the old executables
    # stayed in JAX's cache -- the host memory that grew per block until the node killed the job
    # (60 GB).  Numerically identical; off by default until measured on the GPU.
    qn_reuse_objective: bool = False
    # WHICH Crunch (2026-10-19).  "merged": the collaborators' merged minimize_backtracking.py of
    # 2026-10-17 (the one SBH uses), installed in every Jax/Crunch copy: Python-loop BFGS around two
    # jitted functions of (flat, batch, weights) -- nothing recompiles per block or per resample --
    # with Armijo (up to qn_ls_max halvings, alphamin 1e-15) or strong Wolfe, and the options below.
    # "legacy": the old lax.while_loop Crunch (bfgs.py / bfgs_backtracking.py, now reached through
    # minimize_backtracking_legacy.py), bitwise the runs before this date.
    qn_crunch: str = "merged"
    # merged only: relative curvature guards y.s <= 1e-14 |s||y| and the update on the rescaled pair
    # (the authors' recommendation; off freezes the Hessian updates once the loss is ~1e-12)
    qn_scale_invariant: bool = True
    # merged only: rescale a carried (non-identity) H by y.s / y.H.y at a block's first pair
    qn_rescale_carried: bool = False
    # merged only: the first update after H is rescaled (identity -> c I, carried -> c H) gets the
    # step in units of the rescaled matrix (Crunch option first_alpha; NOTES, second-stage section)
    qn_first_alpha: bool = False
    # A pair within the rounding of the loss and of the gradient never reaches the inverse Hessian,
    # and a line search that ends on one ends the block (Paper/NOTES.md, second-stage section,
    # item 19).  Off = the historical behaviour.
    qn_noise_guard: bool = False
    # merged only: line-search trials per iteration (Armijo halvings or Wolfe evaluations; SBH 100)
    qn_ls_max: int = 100
    # Spread the interior collocation points over every visible device (2026-10-21): make_batch puts
    # batch["coll"] on a 1-D mesh of all devices, split along the point axis, and jit splits the
    # loss sum accordingly; parameters and the inverse Hessian stay replicated.  For a point count
    # that does not fit one GPU (262144 on a 24 GB A30): `--gres=gpu:2` and --shard-coll.
    shard_coll: bool = False
    # (n_mu, n_phi) of the centre-of-mass quadrature; None = losses.com_quadrature's choice
    # (24 x 8 for axisymmetric networks, 48 x 32 for 3-D ones)
    com_quad: tuple | None = None
    plateau_tol: float = 1e-4
    plateau_patience: int = 3
    plateau_min_iters: int = 100   # negative DISABLES the plateau stop (train.py);
                                    # a value above the cap runs to it instead
    # WINDOW plateau rules (2026-11-09), independent of plateau_min_iters / patience above:
    # stop when the BEST loss so far fell by less than the fraction over the last `window` checks.
    # Quasi-Newton: the fixed-sample loss, checked once per block (qn_block iterations); the best
    # field is restored, as on the patience rule.  Adam: the training loss, checked every log_every
    # steps.  0 = off.  Calibrated on the staged recipe runs (Paper/NOTES.md, "One stage").
    plateau_window: int = 0
    plateau_frac: float = 0.1
    adam_plateau_window: int = 0
    adam_plateau_frac: float = 0.3
    # Keep the parameters every N iterations as params_it<NNNNNN>.pkl (0 = off), so that the error
    # against a reference can be followed along a run (scripts/error_vs_loss.py).  2026-11-10.
    snapshot_every: int = 0
    log_every: int = 200
    seed: int = 0
    outdir: str = "runs/m1"
    init_from: str | None = None
    ckpt_every: int = 0             # write a resumable checkpoint every N Adam steps (0 = off)
    resume: str | None = None       # checkpoint path, or "auto" for <outdir>/ckpt.pkl
    make_figures: bool = True       # lambda at the inner sphere + outer multipoles

    def __post_init__(self):
        if self.weyl and self.weyl_rotate_deg and self.arch in ("sym", "sym_hybrid",
                                                                 "axisym_hybrid"):
            # a rotated configuration has no axis of symmetry left: the general 3-D METRIC-ONLY
            # network (the first-order mlp is inferior and needs the compat term; train.check_formulation)
            self.arch = "hybrid"
        if self.kerr and self.arch not in ("axisym_hybrid", "hybrid"):
            # the stationary output (psi) exists in the two metric-only networks only
            self.arch = "axisym_hybrid"
        if self.weyl and self.arch in ("sym", "sym_hybrid"):
            # Not a preference: these ansaetze have no angular freedom, so the loss has no
            # zero at a two-black-hole field.  Use the axisymmetric ansatz (valid, since
            # the rods are on the axis) or the general 3-D one.
            self.arch = "axisym_hybrid"
        if self.weyl and not jax.config.jax_enable_x64:
            # The Weyl reference needs the dynamic range of float64: its k comes from a
            # quadrature over s = 1/rho' whose extreme node sits at rho' ~ 1e7, where the
            # integrand's second derivative is ~1e-33 against intermediates ~1e-21.  In
            # float32 that is below the ~7 digits available, U_rho^2 - U_z^2 loses its
            # sign, and the SECOND derivative of h comes out NaN -- which would show up
            # only as a NaN outer Robin term, far from the cause.  Fail here instead.
            raise ValueError(
                "cfg.weyl needs float64 (the Weyl k quadrature is not representable in "
                "float32): run with JAX_ENABLE_X64=1 or jax.config.update("
                "'jax_enable_x64', True) before importing jax.numpy.")
        if self.rho_in is None:
            self.rho_in = rho_in_of_R0(self.R0)
        self.rho_in = float(self.rho_in)
        if self.inner_radius is None:
            # The inner sphere is the round sphere of AREAL RADIUS 2 -- the problem
            # statement -- and `rho_in_of_R0(R0) = sqrt(4+R0^2)` is by construction the
            # coordinate radius at which the canonical-chart solution has areal radius 2.
            #
            # It must NOT default to rho_in: the coordinate sphere |x| = rho_in has
            # tangential metric (rho_in/rho_in)^2 = 1, i.e. flat, while the exact solution
            # has h_tan = 1 - R0^2/rho_in^2 = 4/(4+R0^2) there (0.8 for R0 = 1). Asking for
            # the former makes the inner data contradict the exact solution used for
            # `dirichlet_exact` (and for the Robin source), so no metric can satisfy both:
            # the run then converges to a hybrid that is 25% off near the inner sphere.
            # This default was rho_in between commits 67a802a and this one; the runs made
            # before it (m1_sym, m1_3d) used the areal radius 2.
            self.inner_radius = 2.0
        if self.lam0 is None or self.lam0_auto:
            # Every run sits on the branch with lambda -> 1 (k = 1): the asymptotic value
            # is a free normalisation (lambda -> c lambda is an exact symmetry) and 1 is
            # the physically interesting one.  With R0 = 1 and areal radius 2 this gives
            # lambda_0 = 1/phi^2 = 0.381966; with the M2 control geometry (R0 = 1/sqrt3,
            # areal radius 1) it gives 1/3.  An explicit --lam0 clears lam0_auto and wins.
            self.lam0 = lambda0_from_k(self.R0, 1.0, self.inner_radius)
            self.lam0_auto = True
        if self.pin_lam and self.pin_lam_robin:
            # First, because it is a contradiction between two flags and independent of
            # whether a reference exists: reporting "no reference" for it would send the
            # reader off to add --ref-solution for a pin they should not have asked for.
            raise ValueError(
                "--pin-lam pins the MEAN VALUE of lambda and --pin-lam-robin pins the order-1 "
                "ROBIN COMBINATION of the mean; both act on the same monopole, so ask for one "
                "of them.")
        if self.pin_h_robin and (self.pin_h_tan or self.pin_h_rr):
            # Same reason: the value pins and the averaged Robin conditions act on the same two
            # quantities (h_rr and the tangential part), one against the reference and one
            # against lam_inf alone.  Asking for both would weight the same constraint twice.
            raise ValueError(
                "--pin-h-tan / --pin-h-rr pin the metric at rho_out to the reference's VALUES, "
                "and --pin-h-robin pins the same two quantities through their AVERAGED Robin "
                "combinations; ask for one of them.")
        if self.pin_lam or self.pin_h_tan or self.pin_h_rr:
            # The pins are differences from the exact reference at rho_out, so that object
            # has to exist.  Fail here rather than inside the jitted loss: a missing
            # reference there surfaces as a TypeError from `None(x)` in the middle of a
            # traceback that names neither the flag nor the reason.
            # pin_lam_robin is NOT in this list on purpose: it is the mean of the order-1
            # Robin combination, which needs lam_inf and nothing else, so it is the one pin a
            # run with no exact solution can use.
            has_ref = (self.weyl or self.ref_solution or self.robin_source
                       or self.outer_bc == "dirichlet_exact")
            if not has_ref:
                which = ", ".join(n for n, on in (("pin_lam", self.pin_lam),
                                                  ("pin_h_tan", self.pin_h_tan),
                                                  ("pin_h_rr", self.pin_h_rr)) if on)
                raise ValueError(
                    f"{which} compare the candidate against the exact reference at "
                    f"rho_out, and this run builds no reference.  Add --ref-solution "
                    f"(with --ref-asymptotic k), or drop the pin flags.  For the lambda "
                    f"monopole there is --pin-lam-robin, which pins the order-1 Robin "
                    f"combination of the mean and needs no reference.")


def reference_is_departure_only(cfg) -> bool:
    """True when the exact reference cannot be a solution of THIS run's problem.

    The reference is spherically symmetric, so it cannot carry angular inner data (S1, S2).
    For those runs it is not an exact solution to compare against: it violates the imposed
    inner data by construction, and every difference from it is DEPARTURE -- how far the
    solution has moved from the spherical one, which is the point of the angular data -- not
    error.  Nothing in the numbers distinguishes the two, so the plots must not present them
    as errors (`evaluate`, `profile`) or as an error row (`report`).

    `inner_bc = "reference"` is the exception and the reason this is a function rather than a
    flag test: there the inner data ARE the reference's own, as in the Weyl runs, so the
    comparison is exactly the error.
    """
    if getattr(cfg, "inner_bc", "spherical") == "reference":
        return False
    return bool(getattr(cfg, "lam_bc_S1", 0.0) or getattr(cfg, "lam_bc_S2", 0.0))


def physical_factor(cfg, override=None):
    """Chart units per physical unit: rho_phys = factor * rho_chart.

    The problem is scale invariant at a fixed shell ratio, so a run may be done in any chart;
    `cfg.vtk_physical_inner` records the inner radius in the units the OUTPUT is drawn in
    (`--vtk-physical-inner`, default 1.0 = the COMMANDS.md convention).  Everything that
    converts a chart number to a physical one goes through here, so the figures, the tables and
    the VTK cannot disagree about which chart they are in.  pq_c200_vac has rho_in = 0.005 and
    vtk_physical_inner = 1.0, so its plots belong in rho in [1, 200], a factor of 200.
    """
    r_in = float(cfg.vtk_physical_inner if override is None else override)
    return r_in / float(cfg.rho_in)


def lam_inner_bc(x, cfg):
    """lambda prescribed on the inner sphere:

        lambda = lam0 + S1 z/rho_in + S2 (z^2 - (x^2+y^2)/2)/rho_in^2

    written in the harmonic coordinates (x, y, z); on |x| = rho_in it reduces to
    lam0 + S1 n_z + S2 (3 n_z^2 - 1)/2.
    """
    axis = getattr(cfg, "lam_bc_axis", None)
    if axis is None:
        z = x[..., 2]
    else:
        e = jnp.asarray(axis, dtype=x.dtype)
        z = x @ (e / jnp.linalg.norm(e))            # the coordinate along the data axis
    r2 = jnp.sum(x * x, axis=-1)
    return (cfg.lam0 + cfg.lam_bc_S1 * z / cfg.rho_in
            + cfg.lam_bc_S2 * (z * z - 0.5 * (r2 - z * z)) / cfg.rho_in**2)


def sphere_directions(key, n: int) -> jnp.ndarray:
    """Uniform directions on S^2."""
    u = jax.random.normal(key, (n, 3))
    return u / jnp.linalg.norm(u, axis=-1, keepdims=True)


def _rho_log(key, n: int, cfg: Config):
    """Log-uniform rho: the same number of points per decade, density ~ rho^-3 per volume."""
    return jnp.exp(jax.random.uniform(key, (n,), minval=math.log(cfg.rho_in),
                                      maxval=math.log(cfg.rho_out)))


def _rho_volume(key, n: int, cfg: Config):
    """rho^3 uniform: the same number of points per unit VOLUME, count per sphere ~ rho^2."""
    lo = float(cfg.rho_in) ** 3
    hi = float(cfg.rho_out) ** 3
    return (lo + (hi - lo) * jax.random.uniform(key, (n,))) ** (1.0 / 3.0)


def _rho_uniform(key, n: int, cfg: Config):
    """Uniform in rho: density ~ rho^-2 per volume, count per sphere ~ rho^2."""
    return jax.random.uniform(key, (n,), minval=cfg.rho_in, maxval=cfg.rho_out)


def sample_shell(key, n: int, cfg: Config) -> jnp.ndarray:
    """Collocation points in the shell (uniform in rho, in log rho, in volume, or a mixture).

    `radial="volume"` draws rho^3 uniformly on [rho_in^3, rho_out^3], so the expected number of
    points per sphere grows like rho^2: the points are equally dense per unit VOLUME and the far
    field is sampled as well as the near field.  With `radial="log"` (the default) the count per
    decade is constant, so the density per unit volume falls like rho^-3, and with
    `radial="uniform"` it falls like rho^-2.  The choice matters when the residuals are weighted
    by rho^d: the loss estimates the integral of (weight x residual)^2 against the sampling
    density, so a weight that grows with rho together with a density that thins with rho gives a
    few far points a very large say (and a high-variance loss).

    `radial="hybrid"` is the middle ground, and it is the one the two extremes cannot provide:
    `radial_log_frac` of the points are drawn log-uniformly (so the near field and the inner
    boundary layer keep their resolution) and the rest uniformly in volume (so the far field is
    represented per unit volume).  For a shell ratio of 100 and 27768 points, pure volume puts
    0.19 points inside rho = 2, while log puts 4179; at frac = 0.5 the hybrid puts ~2090 there
    and still has ~20800 points outside rho = 10 (pure log: 13884, pure volume: 27740).
    """
    k1, k2 = jax.random.split(key)
    if cfg.radial == "hybrid":
        frac = float(getattr(cfg, "radial_log_frac", 0.5))
        frac = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
        n_log = int(round(n * frac))
        if n_log <= 0:
            rho = _rho_volume(k1, n, cfg)
        elif n_log >= n:
            rho = _rho_log(k1, n, cfg)
        else:
            k1a, k1b, k1s = jax.random.split(k1, 3)
            rho = jnp.concatenate([_rho_log(k1a, n_log, cfg),
                                   _rho_volume(k1b, n - n_log, cfg)])
            rho = rho[jax.random.permutation(k1s, n)]
    elif cfg.radial == "log":
        rho = _rho_log(k1, n, cfg)
    elif cfg.radial == "volume":
        rho = _rho_volume(k1, n, cfg)
    else:
        rho = _rho_uniform(k1, n, cfg)
    dirs = sphere_directions(k2, n)
    floor = float(getattr(cfg, "axis_floor", 0.0) or 0.0)
    if floor > 0.0:
        # No collocation point closer to the symmetry axis than sin(angle) = floor: a point inside
        # that cone is moved onto it, along its own azimuth (see Config.axis_floor).
        t = jnp.deg2rad(float(getattr(cfg, "weyl_rotate_deg", 0.0) or 0.0))
        ax = jnp.array([jnp.sin(t), 0.0, jnp.cos(t)])
        c = dirs @ ax
        perp = dirs - c[:, None] * ax
        sn = jnp.linalg.norm(perp, axis=1)
        moved = (floor * perp / jnp.maximum(sn, 1e-300)[:, None]
                 + jnp.where(c >= 0, 1.0, -1.0)[:, None] * jnp.sqrt(1.0 - floor ** 2) * ax)
        dirs = jnp.where((sn < floor)[:, None], moved, dirs)
    return rho[:, None] * dirs


def sample_sphere(key, n: int, radius: float) -> jnp.ndarray:
    return radius * sphere_directions(key, n)

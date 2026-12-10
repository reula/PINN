"""Chart-independent grading of Manko-Novikov (scripts/grade_exact.py: grade by equal Ernst potential).

The exact solution pulled back to another axisymmetric chart must have zero invariant errors, the
matched point must be the point the chart map sends it to, and a known change of the metric must
show with its size.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from scripts.grade_exact import grade_invariant, mn_invariant_errors
from stationary.geometry import SFields, christoffel
from stationary.manko_novikov import MankoNovikov
from stationary.problem import Config

jax.config.update("jax_enable_x64", True)

MN = MankoNovikov(0.5, 0.3, 1.0)


def _phi(xp):
    """Another axisymmetric chart: Weyl-Papapetrou point of the chart point xp (not near identity)."""
    s, z = xp[0] ** 2 + xp[1] ** 2, xp[2]
    r2 = s + z * z
    a = 0.03 * jnp.exp(-r2 / 9.0) * (1 + 0.3 * z)
    b = 0.02 * z * jnp.exp(-r2 / 16.0) + 0.01 * s / (1 + r2)
    return jnp.array([xp[0] * (1 + a), xp[1] * (1 + a), z + b])


def _pulled_back(scale_h=1.0):
    def h(y):
        J = jax.jacfwd(_phi)(y)
        return scale_h * J.T @ MN.h(_phi(y)) @ J

    def fields(xp):
        V, psi = MN.V_psi(_phi(xp))
        return SFields(h(xp), christoffel(h, xp), V, psi)
    return fields


PTS = jnp.array([[1.2, 0.3, 0.4], [0.02, 0.01, 1.5], [2.5, -1.0, -0.01], [3.0, 4.0, -6.0],
                 [0.5, 0.2, -2.0], [20.0, 5.0, 30.0]])


def test_exact_solution_in_another_chart_has_no_invariant_error():
    pf = _pulled_back()
    for x in PTS:
        e, disp, res = mn_invariant_errors(pf, MN, x)
        assert float(res) < 1e-13
        assert float(jnp.max(jnp.abs(e))) < 2e-9, (x, e)
        y = _phi(x)
        true = float(jnp.sqrt((jnp.hypot(y[0], y[1]) - jnp.hypot(x[0], x[1])) ** 2 + (y[2] - x[2]) ** 2))
        assert abs(float(disp) - true) < 1e-9 * max(1.0, true / 1e-3), (x, disp, true)


def test_a_rescaled_metric_shows_with_its_size():
    eps = 1e-6
    pf = _pulled_back(1.0 + eps)
    x = PTS[0]
    e, _, _ = mn_invariant_errors(pf, MN, x)
    y = _phi(x)
    ex = MN.invariants2(y[0] ** 2 + y[1] ** 2, y[2])
    sc = ex[0] + ex[1]
    want = jnp.array([-eps * ex[0] / sc, -eps * ex[1] / sc, -eps * ex[2] / sc, eps * ex[3] / (x @ x)])
    np.testing.assert_allclose(np.asarray(e), np.asarray(want), rtol=1e-4, atol=1e-11)


def test_the_shell_grade_of_the_exact_solution_in_another_chart_is_at_round_off():
    cfg = dataclasses.replace(Config(), rho_in=1.0, rho_out=30.0, kerr=True, kerr_M=0.5, kerr_a=0.3,
                              mn_beta=1.0)
    g = grade_invariant(_pulled_back(), cfg, n=256, nbins=3, mn=MN)
    assert g["unmatched"] == 0
    assert max(g["rms"]) < 1e-9, g["rms"]
    assert g["bins"][0]["displacement_rms"] > 1e-3        # the charts do differ

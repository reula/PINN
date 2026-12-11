"""--axis-floor: no collocation point inside the cone sin(angle from the axis) < floor."""
import dataclasses

import jax
import numpy as np

from stationary.problem import Config, sample_shell


def _s(x, deg=0.0):
    t = np.deg2rad(deg)
    ax = np.array([np.sin(t), 0.0, np.cos(t)])
    c = x @ ax
    return np.linalg.norm(x - c[:, None] * ax, axis=1) / np.linalg.norm(x, axis=1)


def test_points_inside_the_cone_are_moved_onto_it_and_the_rest_untouched():
    cfg = dataclasses.replace(Config(), rho_in=1.0, rho_out=100.0)
    key = jax.random.PRNGKey(3)
    x0 = np.asarray(sample_shell(key, 20000, cfg))
    x1 = np.asarray(sample_shell(key, 20000, dataclasses.replace(cfg, axis_floor=0.05)))
    inside = _s(x0) < 0.05
    assert 5 < inside.sum() < 100                       # 0.05^2/2 of 20000 = 25 expected
    assert np.allclose(x1[~inside], x0[~inside])
    assert np.allclose(_s(x1)[inside], 0.05)
    assert np.allclose(np.linalg.norm(x1, axis=1), np.linalg.norm(x0, axis=1))
    assert np.all(np.sign(x1[inside, 2]) == np.sign(x0[inside, 2]))


def test_the_cone_follows_a_tilted_axis():
    cfg = dataclasses.replace(Config(), rho_in=1.0, rho_out=10.0, weyl_rotate_deg=45.0, axis_floor=0.1)
    x = np.asarray(sample_shell(jax.random.PRNGKey(4), 20000, cfg))
    assert _s(x, 45.0).min() > 0.1 - 1e-12
    assert _s(x, 0.0).min() < 0.1

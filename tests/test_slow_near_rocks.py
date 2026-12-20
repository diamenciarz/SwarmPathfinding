"""Ships slow down near rocks (SimConfig.tight_speed), so rollout avoidance
can thread tight gaps instead of stalling."""

import numpy as np

from swarmpathfinding.sim.avoid import Rocks, slow_near_rocks


def _rocks():
    sq = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    return Rocks([sq], np.zeros((1, 2)), np.array([[1.0, 1.0]]), np.array([2**0.5]))


def test_far_from_rocks_keeps_full_speed_and_close_slows_to_the_floor():
    rocks = _rocks()
    pos = np.array([[10.0, 1.0], [2.36, 1.0], [3.1, 1.0]])  # far; touching (grown by 0.35); 0.75 clear
    pref = np.array([[6.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    out = slow_near_rocks(pos, pref, np.ones(3, bool), rocks, 0.35, 1.0, 1.5)
    assert np.allclose(out[0], (6.0, 0.0))
    assert np.hypot(*out[1]) < 1.05
    assert 3.0 < np.hypot(*out[2]) < 4.0  # half way: 1 + 5 * 0.5
    assert out[2][0] == 0.0  # direction kept


def test_slow_wishes_and_parked_ships_are_left_alone():
    rocks = _rocks()
    pos = np.array([[2.4, 1.0], [2.4, 1.0]])
    pref = np.array([[0.5, 0.0], [6.0, 0.0]])
    out = slow_near_rocks(pos, pref, np.array([True, False]), rocks, 0.35, 1.0, 1.5)
    assert np.array_equal(out, pref)

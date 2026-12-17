"""Unit tests for pipeline/pitch_control.py (standard library only).

python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from pitch_control import PARAMS, arrival_times, control, turn_share  # noqa: E402


def player(x, y, vx=0.0, vy=0.0, face=np.nan):
    return dict(pos=np.array([[x, y]], float), vel=np.array([[vx, vy]], float), face=np.array([face], float))


class TurnShare(unittest.TestCase):
    def test_ends_and_middle(self):
        self.assertAlmostEqual(turn_share(0.0), 0.0)
        self.assertAlmostEqual(turn_share(90.0), 0.5)
        self.assertAlmostEqual(turn_share(180.0), 1.0)


class ArrivalTimes(unittest.TestCase):
    def test_standing_player_matches_formula(self):
        p = player(0, 0)
        t = arrival_times(np.array([[10.0, 0.0]]), p["pos"], p["vel"], p["face"])
        self.assertAlmostEqual(t[0, 0], PARAMS["t_r"] + 10.0 / PARAMS["v_max"])

    def test_penalty_ahead_vs_behind(self):
        p = player(0, 0, face=0.0)  # chest points along +x
        xy = np.array([[5.0, 0.0], [-5.0, 0.0]])
        t = arrival_times(xy, p["pos"], p["vel"], p["face"], beta=0.1)
        self.assertAlmostEqual(t[0, 0], PARAMS["t_r"] + 1.0)           # straight ahead: no delay
        self.assertAlmostEqual(t[1, 0] - t[0, 0], 0.1)                  # straight behind: full penalty

    def test_no_pose_means_no_penalty(self):
        p = player(0, 0)
        xy = np.array([[-5.0, 3.0]])
        a = arrival_times(xy, p["pos"], p["vel"], p["face"], beta=0.3)
        b = arrival_times(xy, p["pos"], p["vel"], p["face"], beta=0.0)
        self.assertTrue(np.allclose(a, b))


class Control(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[0.0, 0.0], [-8.0, 0.0], [8.0, 0.0]])

    def test_symmetric_setup_is_even(self):
        c = control(self.xy[:1], (0, 0), player(-5, 0), player(5, 0))
        self.assertAlmostEqual(c[0], 0.5, places=3)

    def test_nearer_team_controls(self):
        c = control(self.xy, (0, 0), player(-5, 0), player(5, 0))
        self.assertGreater(c[1], 0.5)
        self.assertLess(c[2], 0.5)
        self.assertTrue(((c >= 0) & (c <= 1)).all())

    def test_beta_zero_is_the_standard_model(self):
        att, dfn = player(-5, 1, 2, 0, face=30.0), player(4, -1, -1, 1, face=200.0)
        noface = player(-5, 1, 2, 0), player(4, -1, -1, 1)
        self.assertTrue(np.allclose(control(self.xy, (0, 0), att, dfn, 0.0), control(self.xy, (0, 0), *noface)))

    def test_turned_defender_loses_ground_behind_him(self):
        att = player(-6, 0)
        ahead = control(np.array([[0.0, 0.0]]), (0, 0), att, player(6, 0, face=180.0), beta=0.2)  # faces the spot
        away = control(np.array([[0.0, 0.0]]), (0, 0), att, player(6, 0, face=0.0), beta=0.2)     # back to it
        self.assertGreater(away[0], ahead[0])


if __name__ == "__main__":
    unittest.main()

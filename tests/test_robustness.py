"""Unit tests for the robustness checks in corners/10_robustness.py and the thresholds in 01_corners.py.

python -m unittest discover tests
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "corners" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("corners01", "01_corners.py")
R = _load("corners10", "10_robustness.py")
BALL = np.array([0.0, 10.0])


class Thresholds(unittest.TestCase):
    def test_wider_cone_turns_ball_watching_into_both(self):
        man = np.array([[3.0, -0.5]])               # about 99.5 deg from a chest facing the ball
        self.assertEqual(C.label(np.zeros(2), 90.0, BALL, man, view=90)[0], "ball")
        self.assertEqual(C.label(np.zeros(2), 90.0, BALL, man, view=110)[0], "both")

    def test_radius_decides_free(self):
        man = np.array([[0.0, -5.0]])
        self.assertEqual(C.label(np.zeros(2), 90.0, BALL, man, radius=4)[0], "free")
        self.assertEqual(C.label(np.zeros(2), 90.0, BALL, man, radius=6)[0], "ball")

    def test_margin_and_window(self):
        # defender stands 5 m from goal; his man starts 6 m out and runs in at 0.1 m a frame (goal-side after 16)
        t = np.arange(60)
        A = dict(players=[1, 2], x=np.c_[np.full(60, 45.0), 44.0 + 0.1 * t], y=np.zeros((60, 2)))
        o = C.outcome(A, 0, 1, 2, 50.0, margin=0.5, window=25)
        self.assertAlmostEqual(o["lead0"], -1.0)
        self.assertTrue(o["man_goal_side"])
        self.assertFalse(C.outcome(A, 0, 1, 2, 50.0, margin=0.5, window=10)["man_goal_side"])
        self.assertFalse(C.outcome(A, 0, 1, 2, 50.0, margin=2.0, window=25)["man_goal_side"])


class Stats(unittest.TestCase):
    def test_equal_weights_give_the_plain_gap(self):
        y, g = np.array([1, 0, 1, 0, 0.0]), np.array([1, 1, 0, 0, 0], bool)
        self.assertAlmostEqual(R.weighted_gap(y, g, np.ones((1, 5)))[0], 0.5 - 1 / 3)

    def test_corner_weights_shared_within_a_corner(self):
        W = R.corner_weights(["a", "a", "b", "c"], np.random.default_rng(0), n=50)
        self.assertEqual(W.shape, (50, 4))
        self.assertTrue((W[:, 0] == W[:, 1]).all())
        self.assertTrue((W[:, [0, 2, 3]].sum(1) == 3).all())

    def test_ols_recovers_coefficients(self):
        rng = np.random.default_rng(1)
        X = np.c_[np.ones(200), rng.normal(size=(200, 2))]
        y = X @ np.array([0.2, 0.5, -0.3])
        np.testing.assert_allclose(R.ols(X, y), [0.2, 0.5, -0.3], atol=1e-9)
        np.testing.assert_allclose(R.ols(X, y, np.ones((2, 200)))[1], [0.2, 0.5, -0.3], atol=1e-9)

    def test_shuffle_p(self):
        rng = np.random.default_rng(2)
        cid = np.repeat(np.arange(10), 4)
        g = np.tile([True, True, False, False], 10)
        self.assertLess(R.shuffle_p(g.astype(float), g, cid, rng, n=500), 0.01)
        self.assertGreater(R.shuffle_p(np.zeros(40), g, cid, rng, n=200), 0.9)


if __name__ == "__main__":
    unittest.main()

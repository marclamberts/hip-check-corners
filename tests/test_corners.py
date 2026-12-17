"""Unit tests for the corner labels in corners/01_corners.py (standard library only).

python -m unittest discover tests
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
spec = importlib.util.spec_from_file_location("corners", ROOT / "corners" / "01_corners.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

BALL = np.array([0.0, 10.0])          # ball straight "up" from a defender at the origin


def lab(face, man):
    return C.label(np.zeros(2), face, BALL, np.array([man], float))[0]


class Labels(unittest.TestCase):
    def test_sees_both(self):
        self.assertEqual(lab(90.0, [3.0, 3.0]), "both")

    def test_ball_watching(self):
        self.assertEqual(lab(90.0, [0.0, -3.0]), "ball")

    def test_man_watching(self):
        self.assertEqual(lab(-90.0, [0.0, -3.0]), "man")

    def test_neither(self):
        self.assertEqual(lab(-90.0, [0.0, 3.0]), "neither")

    def test_no_attacker_close(self):
        self.assertEqual(lab(90.0, [0.0, -8.0]), "free")

    def test_nearest_attacker_is_his_man(self):
        r = C.label(np.zeros(2), 90.0, BALL, np.array([[0.0, -2.0], [0.0, 4.0]]))
        self.assertEqual((r[0], r[4]), ("ball", 0))

    def test_ninety_degree_edge_counts_as_in_view(self):
        self.assertEqual(lab(0.0, [3.0, 0.0]), "both")


if __name__ == "__main__":
    unittest.main()

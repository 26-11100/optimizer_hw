"""Run from the repository root with python -m unittest discover -s tests."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "sec"))
from benchmark_coverage import BOXES, N, RARE, generate
from coverage_solver import solve
from sweep_difficulty import solve_lambda


class CoverageTests(unittest.TestCase):
    def test_analytic_binding_floor(self):
        # p2 >= .2 and .5*p1 + p2 = .3. At the optimum p2 = .2.
        sol = solve([0, .5, 1], [[0], [0], [1]], .3, .6)
        np.testing.assert_allclose(sol.p, [.6, .2, .2], atol=1e-9)
        self.assertGreater(sol.mu[0], 0)

    def test_inactive_floor_reproduces_original(self):
        d = np.linspace(.01, .99, 50)
        masks = (d > .8)[:, None]
        sol = solve(d, masks, .65)
        self.assertAlmostEqual(sol.lam, solve_lambda(d, .65), places=7)
        self.assertEqual(sol.mu[0], 0)

    def test_overlap_kkt(self):
        d = np.array([0, .1, .2, .7, .8, .9])
        m = np.array([[0, 0], [0, 0], [0, 0], [1, 0], [0, 1], [1, 1]])
        s = solve(d, m, .23, .5)
        slack = s.p @ m - .5 * m.mean(axis=0)
        self.assertTrue((slack >= -1e-9).all() and (s.mu > 0).all())
        np.testing.assert_allclose(slack * s.mu, 0, atol=1e-9)
        self.assertAlmostEqual(s.p @ d, .23, places=8)
        self.assertAlmostEqual(s.p.sum(), 1)
        self.assertLess(np.ptp(np.log(s.p) - s.lam*d - m@s.mu), 1e-8)

    def test_invalid_or_unattainable(self):
        with self.assertRaises(ValueError):
            solve([0, 1], [[0], [0]], .4)
        with self.assertRaises(ValueError):
            solve([0, 1], [[0], [1]], 1)
        with self.assertRaises((ArithmeticError, ValueError)):
            solve([0, 1], [[0], [1]], .1, .5)

    def test_paired_samples(self):
        M, cases = generate(0)
        M2, cases2 = generate(0)
        np.testing.assert_array_equal(M, M2)
        self.assertEqual(M.shape, (N, 14))
        self.assertEqual(M.sum(), BOXES)
        self.assertTrue((M.sum(axis=0) > 0).all())
        rare = M[:, RARE].sum(axis=1)
        for name, d in cases.items():
            np.testing.assert_array_equal(d, cases2[name])
            np.testing.assert_array_equal(np.sort(d), np.sort(cases["random"]))
            if name in ("hard", "easy"):
                top = np.argsort(-d)[:N // 10]
                self.assertEqual(rare[top].sum(), rare.sum() if name == "hard" else 0)


if __name__ == "__main__":
    unittest.main()

"""Run with python -m unittest discover -s tests -v."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "sec"))
import classic_solver as classic
import classic_reference as coverage
from compare_classic import HAND, inputs, metrics


class TestClassic(unittest.TestCase):
    def check_hand(self, i, expected):
        case = HAND[i]
        d = np.array(case["d"])
        masks = (np.arange(len(d)) == case["rare"])[:, None]
        for method, key, values in zip([classic, coverage], ["classic", "coverage"], expected):
            sol = method.solve(d, masks, case["target"], rho=0.5)
            self.assertIsInstance(sol, classic.Solution)
            np.testing.assert_allclose(sol.p, case[key], rtol=0, atol=1e-9)
            m = metrics(d, masks, case["target"], sol.p)
            np.testing.assert_allclose([m["mean_d"], m["min_rel"], m["ess_frac"]*len(d)],
                                       values, atol=1e-8, rtol=0)

    def test_rare_hard(self):
        self.check_hand(0, [[.10, 0., 2], [.10, .5, 2]])

    def test_rare_easy(self):
        self.check_hand(1, [[.20, 1., 4], [.26, .5, 3.2]])

    def test_order_ties_and_mask_independence(self):
        d = [.2, .1, .2, .8]
        s = classic.solve(d, [[0], [1], [0], [0]], .16, 1.)
        other = classic.solve(d, [[1], [0], [1], [0]], .16, 0.)
        np.testing.assert_allclose(s.p, [1/3, 1/3, 1/3, 0])
        np.testing.assert_array_equal(s.p, other.p)
        mid = classic.solve([0, .4, .8], [[1], [0], [0]], .10)
        np.testing.assert_array_equal(mid.p, [1., 0., 0.])

    def test_rounds(self):
        d = np.arange(10)[::-1]
        masks = np.ones((10, 1))
        sizes = [np.count_nonzero(classic.at_round(d, masks, i, 5).p) for i in range(1, 6)]
        self.assertEqual(sizes, [6, 7, 8, 9, 10])
        self.assertEqual(np.count_nonzero(classic.at_round(d, masks, 1, 1).p), 6)

    def test_paired_inputs(self):
        counts, cases = inputs(0)
        self.assertEqual(counts.shape, (19552, 14))
        self.assertEqual(counts.sum(), 317906)
        self.assertEqual(set(cases), {"random", "correlated", "hard", "easy"})
        for d in cases.values():
            np.testing.assert_array_equal(np.sort(d), np.sort(cases["random"]))
        second, replay = inputs(0)
        np.testing.assert_array_equal(second, counts)
        for key in cases:
            np.testing.assert_array_equal(replay[key], cases[key])

    def test_reference_with_overlapping_classes(self):
        d = np.array([0., .1, .2, .7, .8, .9])
        masks = np.array([[0, 0], [0, 0], [0, 0], [1, 0], [0, 1], [1, 1]])
        sol = coverage.solve(d, masks, .23)
        slack = sol.p @ masks - .5 * masks.mean(axis=0)
        self.assertTrue((slack >= -1e-9).all() and (sol.mu >= 0).all())
        np.testing.assert_allclose(slack * sol.mu, 0, atol=1e-9)
        self.assertAlmostEqual(sol.p @ d, .23, places=8)
        self.assertAlmostEqual(sol.p.sum(), 1.)
        self.assertLess(np.ptp(np.log(sol.p) - sol.lam * d - masks @ sol.mu), 1e-8)

    def test_input_checks(self):
        for masks, target, rho in [([[0], [0]], .5, .5), ([[1]], .5, .5),
                                   ([[0], [1]], 0, .5), ([[0], [1]], .5, 1.1)]:
            with self.assertRaises(ValueError):
                classic.solve([0, 1], masks, target, rho)

    def test_brute_force(self):
        rng = np.random.default_rng(17)
        d = rng.integers(0, 12, size=80) / 12
        m = rng.random((80, 2)) < .3
        previous = set()
        for target in np.linspace(.01, .9, 51):
            p = classic.solve(d, m, target).p
            best = min(abs(d[d <= v].mean() - target) for v in np.unique(d))
            self.assertAlmostEqual(abs(p @ d - target), best)
            current = set(np.flatnonzero(p))
            self.assertTrue(previous <= current)
            previous = current


if __name__ == "__main__":
    unittest.main()

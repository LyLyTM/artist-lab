import itertools
import unittest
from fractions import Fraction as F

from artist.core import (blur, blur_two, flow_census, histogram_preimages,
                         occupancy, prior_cost, prior_threshold, prior_two,
                         quantize, recover_two, recovery_report, total_cost)

CANON = [0, 3, 6, 9, 12, 15]  # s=2, v=3 > s, T=6, E=2, W=17


class TestModel(unittest.TestCase):
    def test_occupancy_and_blur(self):
        self.assertEqual(occupancy(1, 2, 5),
                         (F(0), F(1), F(1), F(0), F(0)))
        self.assertEqual(occupancy(None, 2, 3), (F(0), F(0), F(0)))
        obs = blur([0, 3], 2, 5, 2)
        self.assertEqual(obs[0], (F(1, 2), F(1, 2), F(0), F(1, 2), F(1, 2)))

    def test_truth_priors_canonical(self):
        self.assertEqual(prior_cost(CANON, 2, "tv"), F(15))
        self.assertEqual(prior_cost(CANON, 2, "curv"), F(0))   # blind: v >= s
        self.assertEqual(prior_cost(CANON, 2, "accel"), F(0))

    def test_curvature_seen_only_when_steps_below_size(self):
        # steps 1,3 with s=4: both < 4, second diff 2 is seen
        self.assertEqual(prior_cost([0, 1, 4], 4, "curv"), F(2))
        # steps 1,4 with s=4: second step not < s, blind
        self.assertEqual(prior_cost([0, 1, 5], 4, "curv"), F(0))
        self.assertEqual(prior_cost([0, 1, 5], 4, "accel"), F(3))


class TestRecovery(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        truth, s, w, e, lam = [0, 2, 4, 6], 2, 9, 2, F(1, 3)
        obs = [list(f) for f in blur(truth, s, w, e)]
        obs[0][0] += F(1, 7)  # noisy observation
        obs = tuple(tuple(f) for f in obs)
        positions = list(range(w - s + 1)) + [None]
        for kind in ("tv", "curv", "accel"):
            costs = {t: total_cost(t, obs, s, w, e, kind, lam)
                     for t in itertools.product(positions, repeat=4)}
            best = min(costs.values())
            r = recovery_report(truth, s, w, e, kind, lam, obs=obs)
            self.assertEqual(r["cost"], best)
            self.assertEqual(r["n_optima"],
                             sum(1 for v in costs.values() if v == best))

    def test_tv_vanishes_at_large_lambda(self):
        r = recovery_report(CANON, 2, 17, 2, "tv", F(1))
        self.assertEqual(r["n_optima"], 1)
        self.assertEqual(r["optima"][0], (None,) * 6)
        self.assertFalse(r["truth_is_optimal"])

    def test_tv_recovers_at_small_lambda(self):
        r = recovery_report(CANON, 2, 17, 2, "tv", F(1, 4))
        self.assertTrue(r["unique_truth"])

    def test_curvature_eight_optima_pair_swaps(self):
        for lam in (F(1, 10), F(1), F(10)):
            r = recovery_report(CANON, 2, 17, 2, "curv", lam)
            self.assertEqual(r["n_optima"], 8)  # 2^3 within-window swaps
            self.assertTrue(r["truth_is_optimal"])
            self.assertEqual(r["err_max"], F(3))

    def test_accel_unique_for_all_lambda(self):
        for lam in (F(1, 100), F(1, 2), F(100)):
            r = recovery_report(CANON, 2, 17, 2, "accel", lam)
            self.assertTrue(r["unique_truth"])

    def test_curvature_threshold_is_3v_below_s(self):
        # s=4, v=1: 3v=3 < 4, pair swap (step 3v) is seen -> unique
        r = recovery_report([0, 1, 2, 3, 4, 5], 4, 9, 2, "curv", F(1, 2))
        self.assertTrue(r["unique_truth"])
        # s=3, v=1: 3v = s, partially blind -> 2 optima
        r = recovery_report([0, 1, 2, 3, 4, 5], 3, 8, 2, "curv", F(1, 2))
        self.assertEqual(r["n_optima"], 2)
        # s=2, v=1: 3v > s, fully blind swaps -> 8 optima
        r = recovery_report([0, 1, 2, 3, 4, 5], 2, 7, 2, "curv", F(1, 2))
        self.assertEqual(r["n_optima"], 8)

    def test_exposure_factorial_optima_curvature(self):
        truth = [2 * t for t in range(6)]
        r = recovery_report(truth, 2, 12, 3, "curv", F(1, 2))
        self.assertEqual(r["n_optima"], 36)  # (3!)^2 within-window perms
        r = recovery_report(truth, 2, 12, 3, "accel", F(1, 2))
        self.assertTrue(r["unique_truth"])
        r = recovery_report(truth, 2, 12, 3, "tv", F(1, 2))
        self.assertFalse(r["truth_is_optimal"])  # vanishes

    def test_accelerating_truth_straightened(self):
        truth = [0, 1, 3, 6, 10, 15]
        r = recovery_report(truth, 2, 17, 2, "accel", F(1, 2))
        self.assertTrue(r["unique_truth"])
        r = recovery_report(truth, 2, 17, 2, "accel", F(2))
        self.assertEqual(r["optima"][0], (0, 2, 4, 6, 8, 10))
        self.assertEqual(r["err_min"], F(3, 2))

    def test_noise_robustness_accel(self):
        base = blur(CANON, 2, 17, 2)
        obs = [list(f) for f in base]
        obs[1][6] -= F(2)
        obs[1][8] += F(2)
        obs = tuple(tuple(f) for f in obs)
        r = recovery_report(CANON, 2, 17, 2, "accel", F(1, 2), obs=obs)
        self.assertTrue(r["unique_truth"])
        r = recovery_report(CANON, 2, 17, 2, "curv", F(1, 2), obs=obs)
        self.assertGreater(r["err_min"], F(0))  # truth no longer optimal


class TestThresholds(unittest.TestCase):
    def test_tv_threshold_below_vanish_bound(self):
        # partial-vanish competitor beats full vanish for s=2, v=3
        self.assertEqual(prior_threshold(CANON, 2, 17, 2, "tv"), F(4, 11))
        self.assertLess(F(4, 11), F(3 * 2, 5 * 3))
        # stay-then-jump competitor for s=2, v=1
        self.assertEqual(
            prior_threshold([0, 1, 2, 3, 4, 5], 2, 7, 2, "tv"), F(1))

    def test_zero_prior_truth_never_loses(self):
        self.assertIsNone(prior_threshold(CANON, 2, 17, 2, "curv"))
        self.assertIsNone(prior_threshold(CANON, 2, 17, 2, "accel"))

    def test_accel_bias_threshold(self):
        self.assertEqual(
            prior_threshold([0, 1, 3, 6, 10, 15], 2, 17, 2, "accel"), F(1))


class TestTwoObjects(unittest.TestCase):
    def setUp(self):
        self.a, self.b = [0, 2, 4, 6], [6, 4, 2, 0]
        self.ba, self.bb = [0, 2, 2, 0], [6, 4, 4, 6]
        self.obs = blur_two(self.a, self.b, 2, 8, 2)

    def test_crossing_bouncing_same_observation(self):
        self.assertEqual(blur_two(self.ba, self.bb, 2, 8, 2), self.obs)

    def test_prior_orderings(self):
        self.assertLess(prior_two(self.ba, self.bb, 2, "tv"),
                        prior_two(self.a, self.b, 2, "tv"))     # TV: bounce
        self.assertEqual(prior_two(self.a, self.b, 2, "curv"),
                         prior_two(self.ba, self.bb, 2, "curv"))  # blind
        self.assertLess(prior_two(self.a, self.b, 2, "accel"),
                        prior_two(self.ba, self.bb, 2, "accel"))  # accel: cross

    def test_recovery_counts(self):
        r = recover_two(self.obs, 2, 8, 2, "accel", F(1, 2), 4,
                        truth=(self.a, self.b))
        self.assertEqual(r["n_optima"], 2)  # label swap only
        r = recover_two(self.obs, 2, 8, 2, "curv", F(1, 2), 4)
        self.assertEqual(r["n_optima"], 576)
        r = recover_two(self.obs, 2, 8, 2, "tv", F(1, 2), 4,
                        truth=(self.a, self.b))
        self.assertEqual(r["n_optima"], 8)
        self.assertEqual(r["err_min"], F(2))


class TestAliasingAndFlow(unittest.TestCase):
    def test_histogram_preimages(self):
        self.assertEqual(histogram_preimages((1, 1, 1, 1)), 24)
        self.assertEqual(histogram_preimages((2, 2, 0, 0)), 6)
        self.assertEqual(histogram_preimages((4, 0, 0, 0)), 1)

    def test_aliasing_recovery(self):
        truth = [0, 1, 2, 3]
        r = recovery_report(truth, 1, 4, 4, "curv", F(1, 2))
        self.assertEqual(r["n_optima"], 24)
        r = recovery_report(truth, 1, 4, 4, "accel", F(1, 2))
        self.assertEqual(r["n_optima"], 2)  # forward / reverse AP
        r = recovery_report(truth, 1, 4, 4, "tv", F(1, 2))
        self.assertEqual(r["optima"][0], (None,) * 4)

    def test_flow_census(self):
        fc = flow_census()
        self.assertEqual(fc["n"], 153)
        self.assertEqual(fc["inconsistent"], 32)
        self.assertEqual(fc["mse_forward_only"], F(13, 102))
        self.assertEqual(fc["mse_coupled"], F(23, 306))
        self.assertLess(fc["mse_coupled"], fc["mse_forward_only"])

    def test_quantize(self):
        self.assertEqual(quantize(F(1, 2)), 1)
        self.assertEqual(quantize(F(-1, 2)), -1)
        self.assertEqual(quantize(F(7, 4)), 2)


if __name__ == "__main__":
    unittest.main()

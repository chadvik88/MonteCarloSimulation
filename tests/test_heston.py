import unittest

import numpy as np

from heston_mc import price_european_call, simulate_heston_paths


PARAMS = dict(S0=100, v0=0.04, r=0.03, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, T=0.5, steps=4, n_paths=16, seed=2)


class HestonTests(unittest.TestCase):
    def test_qe_paths_are_finite_and_variance_stays_non_negative(self):
        stock, variance = simulate_heston_paths(**PARAMS, method="QE")
        self.assertEqual(stock.shape, (16, 5))
        self.assertTrue(np.isfinite(stock).all())
        self.assertTrue(np.isfinite(variance).all())
        self.assertTrue((variance >= 0).all())

    def test_full_exact_is_the_euler_alias(self):
        euler_stock, _ = simulate_heston_paths(**PARAMS, method="euler")
        alias_stock, _ = simulate_heston_paths(**PARAMS, method="full_exact")
        np.testing.assert_allclose(euler_stock, alias_stock)

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            simulate_heston_paths(**PARAMS, method="exact")

    def test_higher_strike_is_a_cheaper_call(self):
        low, _ = price_european_call(K=80, steps=16, n_paths=2500, seed=3)
        high, stderr = price_european_call(K=140, steps=16, n_paths=2500, seed=3)
        self.assertGreater(low, high)
        self.assertGreater(stderr, 0.0)
        self.assertGreater(low, 0.0)


if __name__ == "__main__":
    unittest.main()

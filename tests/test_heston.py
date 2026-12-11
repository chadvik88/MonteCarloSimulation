import unittest

import numpy as np

from heston_mc import simulate_heston_paths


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


if __name__ == "__main__":
    unittest.main()

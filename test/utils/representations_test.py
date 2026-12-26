"""Tests of the encodings of the grid"""

import unittest
import numpy as np

from utils.representations import (
    build_representation, from_log2, from_one_hot, to_log2, to_one_hot
)

class Test2048Encoding(unittest.TestCase):
    """Group of tests sharing the same setup"""

    def setUp(self):
        """Set up what the tests share"""
        self.test_grid = np.array([[0, 2, 4, 8],
             [16, 32, 64, 128],
             [256, 512, 1024, 2048],
             [0, 0, 2, 4]])  # Shape: [4, 4]
        self.n_channels = int(np.log2(self.test_grid.max())) + 2

    def test_to_one_hot_shape(self):
        one_hot_encoded = to_one_hot(self.test_grid, self.n_channels)
        expected_shape = (self.n_channels, 4, 4)
        self.assertEqual(one_hot_encoded.shape, expected_shape)

    def test_from_one_hot(self):
        one_hot_encoded = to_one_hot(self.test_grid, self.n_channels)
        decoded_grid = from_one_hot(one_hot_encoded)
        np.testing.assert_array_equal(decoded_grid, self.test_grid)

    def test_log2_round_trip(self):
        encoded = to_log2(self.test_grid, self.n_channels)
        self.assertEqual(encoded.max(), 11 / (self.n_channels - 1))
        np.testing.assert_allclose(from_log2(encoded, self.n_channels), self.test_grid, rtol=1e-4)

    def test_build_representation(self):
        n = self.n_channels
        for kind, expected in (
            ("raw", self.test_grid[np.newaxis]),
            ("log2", to_log2(self.test_grid, n)[np.newaxis]),
            ("one_hot", to_one_hot(self.test_grid, n)),
        ):
            np.testing.assert_array_equal(build_representation(kind, n)(self.test_grid), expected)
        with self.assertRaises(ValueError):
            build_representation("unknown", n)

if __name__ == "__main__":
    unittest.main()

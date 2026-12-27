"""Local OpenMP primitives used to average distributed charge orbits."""
import unittest

import numpy as np

from _naolab_grid import GridGroups


class GridGroupsTest(unittest.TestCase):
    def test_average_and_partial_sums(self):
        rng = np.random.default_rng(5)
        # Unequal orbit sizes, including fixed points, above the threading threshold.
        labels = rng.permutation(np.repeat(np.arange(5000), 1+np.arange(5000)%8))
        values = rng.standard_normal(2*len(labels))[::2]
        counts = np.bincount(labels)
        sums = np.bincount(labels, weights=values)
        expected = (sums/counts)[labels]
        for workers in (1, 4):
            groups = GridGroups(labels, workers)
            np.testing.assert_allclose(groups.sum(values), sums)
            np.testing.assert_allclose(groups.expand(sums/counts), expected)
            np.testing.assert_allclose(groups.average(values), expected)

    def test_check_lengths_and_dense_numbering(self):
        for labels in ([], [0, -1], [0, 2], [0, 2, 2], [[0, 0]]):
            with self.assertRaises(ValueError):
                GridGroups(np.array(labels, dtype=np.int64), 1)
        with self.assertRaises(ValueError):
            GridGroups(np.array([0]), 0)
        groups = GridGroups(np.array([0, 0]), 1)
        with self.assertRaises(ValueError):
            groups.sum(np.ones(1))
        with self.assertRaises(ValueError):
            groups.average(np.ones((1, 2)))
        with self.assertRaises(ValueError):
            groups.expand(np.ones(2))

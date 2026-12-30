import unittest
import numpy as np
import torch
from benchmark import split, score, nearest, evaluate


class BenchmarkTests(unittest.TestCase):
    def test_disjoint_and_repeatable(self):
        fit, calibration = split(list(range(209)))
        self.assertEqual(len(fit), 169)
        self.assertEqual(len(calibration), 40)
        self.assertFalse(set(fit) & set(calibration))
        self.assertEqual(split(list(range(209))), (fit, calibration))

    def test_distances_across_chunks(self):
        normal = torch.eye(2)
        query = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
        for chunk in (1, 2, 1024):
            torch.testing.assert_close(nearest(query, normal, chunk), torch.tensor([0., 0., 1.]))

    def test_largest_one_percent(self):
        maps = np.arange(400).reshape(2, 10, 20)
        np.testing.assert_allclose(score(maps), [198.5, 398.5])

    def test_strict_cutoff_and_pixel_alignment(self):
        maps = np.array([[[0., .2]], [[0., .8]]])
        result = evaluate(np.array([False, True]), maps > .5, maps, .2)
        self.assertEqual((result['detected'], result['false_alarms']), (1, 0))
        self.assertEqual((result['auroc'], result['pixel_ap']), (1., 1.))

    def test_short_training_set(self):
        with self.assertRaises(ValueError):
            split([1, 2, 3])

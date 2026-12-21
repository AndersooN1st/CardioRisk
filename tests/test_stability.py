"""Compare aggregate diagnostics with literal paired exclusions."""

import unittest

import numpy as np
from sklearn.metrics import log_loss

from src.stability import paired_loss_influence


class PairedLossInfluence(unittest.TestCase):
    def test_omitting_each_event_keeps_all_negatives(self):
        y = np.array([0, 1, 0, 0, 1])
        p = {"base": np.full(5, 0.4), "extra": np.array([0.4, 0.2, 0.4, 0.4, 0.7])}
        result = paired_loss_influence(y, p, "base", "extra")

        def delta(mask):
            return log_loss(y[mask], p["extra"][mask]) - log_loss(
                y[mask], p["base"][mask]
            )

        omitted = [delta(np.arange(len(y)) != i) for i in np.flatnonzero(y)]
        self.assertAlmostEqual(result["delta"], delta(slice(None)))
        self.assertAlmostEqual(result["min_delta"], min(omitted))
        self.assertAlmostEqual(result["max_delta"], max(omitted))
        self.assertEqual((result["events"], result["improved"]), (2, 1))

    def test_equal_probabilities_are_not_an_improvement(self):
        result = paired_loss_influence([0, 1], {"p": [0, 1]}, "p", "p")
        self.assertEqual(result["improved"], 0)
        self.assertEqual(result["min_delta"], 0)

    def test_invalid_inputs(self):
        for y, p in (([0, 0], [0, 1]), ([0, 1], [1]), ([1, 0], [np.nan, 0])):
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                paired_loss_influence(y, {"p": p}, "p", "p")

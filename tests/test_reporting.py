"""Regression checks for uncertainty on a holdout with repeat sessions."""

import unittest

import numpy as np

from benchmark.reporting import participant_intervals


class ParticipantBootstrapTest(unittest.TestCase):
    def test_repeat_sessions_are_sampled_together(self):
        rows = [
            {"session_id": "OAS1_0001_MR1", "label": 0, "prediction": 0},
            {"session_id": "OAS1_0002_MR1", "label": 0, "prediction": 0},
            {"session_id": "OAS1_0003_MR1", "label": 1, "prediction": 0},
            {"session_id": "OAS1_0003_MR2", "label": 1, "prediction": 0},
            {"session_id": "OAS1_0004_MR1", "label": 1, "prediction": 1},
        ]
        intervals = participant_intervals(rows)
        # Sampling the missed positive participant twice contributes four false negatives.
        np.testing.assert_allclose(intervals["macro_f1"], (0.25, 1.0))
        np.testing.assert_allclose(intervals["balanced_accuracy"], (0.5, 1.0))
        reordered = participant_intervals(list(reversed(rows)))
        for metric, bounds in intervals.items():
            np.testing.assert_array_equal(reordered[metric], bounds)

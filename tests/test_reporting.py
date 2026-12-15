"""Regression checks for uncertainty on a holdout with repeat sessions."""

import unittest

import numpy as np

from benchmark.reporting import age_matched_sessions, participant_intervals, participant_scores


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

    def test_auc_gives_half_credit_for_ties_in_every_bootstrap_draw(self):
        rows = [
            {"session_id": f"OAS1_{i:04d}_MR1", "label": i % 2, "prediction": 0, "score": 0.4}
            for i in range(6)
        ]
        np.testing.assert_array_equal(participant_scores(rows, draws=10)["roc_auc"], np.full(10, 0.5))

    def test_age_matching_maximizes_pairs_with_one_session_per_participant(self):
        expected = [
            ("OAS1_0001_MR1", 0), ("OAS1_0001_MR2", 0), ("OAS1_0002_MR1", 0),
            ("OAS1_0003_MR1", 1), ("OAS1_0004_MR1", 1), ("OAS1_0005_MR1", 1),
        ]
        ages = dict(zip((session for session, _ in expected), (70, 90, 66, 69, 73, 90)))
        pairs = age_matched_sessions(expected, ages)
        self.assertEqual(pairs, [("OAS1_0001_MR1", "OAS1_0004_MR1", 3), ("OAS1_0002_MR1", "OAS1_0003_MR1", 3)])

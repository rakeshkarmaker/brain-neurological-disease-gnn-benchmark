"""Regression checks for the matched OASIS-1 ablation components."""

import unittest

import torch

from benchmark.ablation import hemisphere_loss
from benchmark.imaging import aal_hemispheres
from benchmark.models import TopologicalEdgeReweighting


class AblationTest(unittest.TestCase):
    def test_region_ids_are_mapped_in_graph_order(self):
        sides = aal_hemispheres([5022, 9000, 5021], ["5021", "5022", "9000"], ["ROI_L", "ROI_R", "Vermis"])
        self.assertEqual(sides, [1, -1, 0])

    def test_term_starts_as_identity_and_preserves_reverse_edge_symmetry(self):
        term = TopologicalEdgeReweighting(in_channels=1)
        x = torch.tensor([[0.1], [0.6]])
        edges = torch.tensor([[0, 1], [1, 0]])
        weights = torch.tensor([0.8, 0.8])
        torch.testing.assert_close(term(x, edges, weights), weights)
        with torch.no_grad():
            term.scorer[-1].bias.fill_(0.4)
        learned = term(x, edges, weights)
        self.assertGreater(learned[0].item(), weights[0].item())
        torch.testing.assert_close(learned[0], learned[1])

    def test_hacl_uses_labels_and_keeps_batch_graphs_separate(self):
        # Both pairs are identical within their graph. Only the positive case is penalized.
        embeddings = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        batch = torch.tensor([0, 0, 1, 1])
        sides = torch.tensor([0, 1, 0, 1])
        labels = torch.tensor([0, 1])
        torch.testing.assert_close(hemisphere_loss(embeddings, batch, sides, labels), torch.tensor(0.5))
        embeddings[3] = torch.tensor([1., 0.])
        torch.testing.assert_close(hemisphere_loss(embeddings, batch, sides, labels), torch.tensor(0.))

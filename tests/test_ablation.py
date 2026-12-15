"""Regression checks for the matched OASIS-1 ablation components."""

import unittest

import torch
from torch_geometric.data import Batch, Data

from benchmark.ablation import hemisphere_loss
from benchmark.imaging import aal_hemispheres, aal_homologous_pairs
from benchmark.models import BrainGCN, TopologicalEdgeReweighting


class AblationTest(unittest.TestCase):
    def test_region_ids_are_mapped_in_graph_order(self):
        sides = aal_hemispheres([5022, 9000, 5021], ["5021", "5022", "9000"], ["ROI_L", "ROI_R", "Vermis"])
        self.assertEqual(sides, [1, -1, 0])
        pairs = aal_homologous_pairs(
            [5022, 9000, 5021, 9001], ["5021", "5022", "9000", "9001"],
            ["ROI_L", "ROI_R", "Vermis", "Unpaired_L"],
        )
        self.assertEqual(pairs, [0, -1, 0, -1])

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
        pairs = torch.zeros(4, dtype=torch.long)
        labels = torch.tensor([0, 1])
        torch.testing.assert_close(hemisphere_loss(embeddings, batch, sides, pairs, labels), torch.tensor(0.5))
        embeddings[3] = torch.tensor([1., 0.])
        torch.testing.assert_close(hemisphere_loss(embeddings, batch, sides, pairs, labels), torch.tensor(0.))
        embeddings[3].zero_()
        self.assertGreater(hemisphere_loss(embeddings, batch, sides, pairs, labels).item(), 0.5)

    def test_hacl_pairs_by_atlas_identity_instead_of_node_order(self):
        embeddings = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [1., 0.]], requires_grad=True)
        loss = hemisphere_loss(
            embeddings, torch.zeros(4, dtype=torch.long), torch.tensor([0, 0, 1, 1]),
            torch.tensor([0, 1, 1, 0]), torch.tensor([0]),
        )
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(embeddings.grad.isfinite().all())

    def test_gcn_controls_match_at_initialization_and_keep_the_rng_stream(self):
        batch = Batch.from_data_list([Data(
            x=torch.tensor([[0.2], [0.5]]), edge_index=torch.tensor([[0, 1], [1, 0]]),
            edge_attr=torch.tensor([[0.8], [0.8]]),
        )])
        torch.manual_seed(42)
        reference = BrainGCN()(batch)
        next_draws = torch.rand(4)
        for mode in ("term", "uniform"):
            torch.manual_seed(42)
            torch.testing.assert_close(BrainGCN(edge_mode=mode)(batch), reference)
            torch.testing.assert_close(torch.rand(4), next_draws, rtol=0, atol=0)

        self_only = BrainGCN(edge_mode="self_only").eval()
        original = self_only(batch)
        batch.edge_attr.mul_(10)
        torch.testing.assert_close(self_only(batch), original)

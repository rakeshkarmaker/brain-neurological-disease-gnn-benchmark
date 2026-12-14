"""Regression checks for incomplete scans and stale comparison results."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
from torch_geometric.data import Data

from benchmark import evaluation
from benchmark.imaging import uncovered_regions
from benchmark.reporting import compare_models


class AtlasCoverageTest(unittest.TestCase):
    def test_field_of_view_miss_is_detected_without_inspecting_image_values(self):
        atlas_affine = np.eye(4)
        coordinates = np.array([[2, 3, 3], [13, 3, 3]])
        labels = np.array([1, 2])
        # A valid zero-valued voxel is still inside the scan's field of view.
        data = np.zeros((16, 16, 16), dtype=np.float32)
        full = nib.Nifti1Image(data, atlas_affine)
        shifted_affine = atlas_affine.copy()
        shifted_affine[0, 3] = 8
        partial = nib.Nifti1Image(data, shifted_affine)
        self.assertEqual(uncovered_regions(full, atlas_affine, coordinates, labels), [])
        self.assertEqual(uncovered_regions(partial, atlas_affine, coordinates, labels), [1])


class BenchmarkFingerprintTest(unittest.TestCase):
    def test_changed_graphs_and_metadata_have_separate_results(self):
        graphs = [
            Data(
                x=torch.ones((2, 1)), edge_index=torch.tensor([[0, 1], [1, 0]]),
                edge_attr=torch.ones((2, 1)), y=torch.tensor([i % 2]), subject_id=f"OAS1_{i:04d}_MR1",
            )
            for i in range(60)
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "metadata.csv"
            metadata.write_text("ID,Age\nOAS1_0000_MR1,75\n", encoding="utf-8")
            with patch.object(evaluation, "RESULTS_DIR", root), patch.object(evaluation, "CLINICAL_PATH", metadata):
                (_, _, test), original = evaluation.benchmark_partitions(graphs)
                sessions = [graph.subject_id for graph in test]
                labels = [graph.y.item() for graph in test]
                evaluation.record_metrics("example", original, sessions, labels, labels, labels)
                _, reordered = evaluation.benchmark_partitions(list(reversed(graphs)))
                self.assertEqual(original, reordered)

                graphs[0].x.mul_(2)
                _, revised_graphs = evaluation.benchmark_partitions(graphs)
                self.assertNotEqual(original, revised_graphs)
                self.assertFalse((revised_graphs / "example.json").exists())

                metadata.write_text("ID,Age\nOAS1_0000_MR1,76\n", encoding="utf-8")
                _, revised_metadata = evaluation.benchmark_partitions(graphs)
                self.assertNotEqual(revised_graphs, revised_metadata)
                (revised_metadata / "example.json").write_bytes((original / "example.json").read_bytes())
                with self.assertRaisesRegex(ValueError, "different benchmark run"):
                    compare_models(revised_metadata)

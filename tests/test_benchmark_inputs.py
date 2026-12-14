"""Regression checks for incomplete scans and stale comparison results."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
from torch_geometric.data import Data

from benchmark import evaluation, runs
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
    def test_run_rejects_changed_inputs_and_reports_from_other_runs(self):
        graphs = [
            Data(
                x=torch.ones((2, 1)), edge_index=torch.tensor([[0, 1], [1, 0]]),
                edge_attr=torch.ones((2, 1)), y=torch.tensor([i % 2]), subject_id=f"OAS1_{i:04d}_MR1",
            )
            for i in range(60)
        ]
        with TemporaryDirectory() as directory:
            with patch.object(runs, "RUNS_DIR", directory):
                original = runs.start_run()
                revised = runs.start_run()
                for run in (original, revised):
                    run.clinical_path.write_text("ID,Age\nOAS1_0000_MR1,75\n", encoding="utf-8")
                _, _, test = evaluation.benchmark_partitions(graphs, original)
                sessions = [graph.subject_id for graph in test]
                labels = [graph.y.item() for graph in test]
                evaluation.record_metrics("example", original, sessions, labels, labels, labels)
                evaluation.benchmark_partitions(list(reversed(graphs)), original)

                graphs[0].x.mul_(2)
                with self.assertRaisesRegex(ValueError, "Benchmark inputs changed"):
                    evaluation.benchmark_partitions(graphs, original)
                evaluation.benchmark_partitions(graphs, revised)
                self.assertFalse((revised.reports / "example.json").exists())

                revised.clinical_path.write_text("ID,Age\nOAS1_0000_MR1,76\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Benchmark inputs changed"):
                    evaluation.benchmark_partitions(graphs, revised)
                (revised.reports / "example.json").write_bytes((original.reports / "example.json").read_bytes())
                with self.assertRaisesRegex(ValueError, "different benchmark run"):
                    compare_models(revised)

    def test_completed_run_is_read_only_and_next_run_increments(self):
        with TemporaryDirectory() as directory, patch.object(runs, "RUNS_DIR", directory):
            first = runs.start_run()
            (first.figures / "sample.png").write_bytes(b"first run")
            runs.write_json(first.directory / "completed.json", {"completed_at": "test"})
            with patch.dict("os.environ", {"OASIS_RUN_ID": first.directory.name}):
                self.assertEqual(runs.select_run(writable=False), first)
                with self.assertRaisesRegex(RuntimeError, "is complete"):
                    runs.select_run()
            with patch.dict("os.environ", {"OASIS_RUN_ID": ""}):
                second = runs.start_run()
                self.assertRegex(second.directory.name, r"^0002_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
                self.assertEqual(runs.select_run(), second)
            self.assertEqual((first.figures / "sample.png").read_bytes(), b"first run")
            self.assertFalse((second.figures / "sample.png").exists())

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from s2jepa_eval.checkpoints import resolve_checkpoint_bundle
from s2jepa_eval.metrics import code_metrics
from s2jepa_eval.protocol import stratified_validation_split


class CheckpointResolutionTest(unittest.TestCase):
    def test_highest_epoch_checkpoint_is_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "args.json").write_text(json.dumps({"method": "ar_jepa"}))
            (root / "s2-jepa-ep=9.ckpt").touch()
            (root / "s2-jepa-ep=100.ckpt").touch()

            bundle = resolve_checkpoint_bundle(root)

            self.assertEqual(bundle.checkpoint.name, "s2-jepa-ep=100.ckpt")
            self.assertEqual(bundle.config.name, "args.json")

    def test_explicit_checkpoint_uses_nearest_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            nested = root / "checkpoints"
            nested.mkdir()
            checkpoint = nested / "model.ckpt"
            checkpoint.touch()
            (root / "args.json").write_text("{}")

            bundle = resolve_checkpoint_bundle(checkpoint)

            self.assertEqual(bundle.checkpoint, checkpoint.resolve())
            self.assertEqual(bundle.config, (root / "args.json").resolve())

    def test_missing_checkpoint_has_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "No checkpoint"):
                resolve_checkpoint_bundle(pathlib.Path(directory))


class ProtocolTest(unittest.TestCase):
    def test_validation_split_is_stratified_and_deterministic(self):
        labels = np.repeat(np.arange(3), [10, 20, 30])

        train_a, val_a = stratified_validation_split(labels, fraction=0.1, seed=0)
        train_b, val_b = stratified_validation_split(labels, fraction=0.1, seed=0)

        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(val_a, val_b)
        self.assertEqual([(labels[val_a] == c).sum() for c in range(3)], [1, 2, 3])
        self.assertFalse(set(train_a).intersection(val_a))


class CodeMetricsTest(unittest.TestCase):
    def test_reports_exact_zero_sparsity_and_unused_coordinates(self):
        codes = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.8, 0.0, 0.0],
                [1.1, 0.0, 0.0, 0.0],
                [0.0, 1.2, 0.0, 0.0],
                [1.2, 0.0, 0.0, 0.0],
                [0.0, 1.1, 0.0, 0.0],
                [1.3, 0.0, 0.0, 0.0],
                [0.0, 1.3, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        labels = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])

        result = code_metrics(codes, labels, num_classes=2, purity_ks=(1, 2))

        self.assertEqual(result["dimension"], 4)
        self.assertEqual(result["unused_coordinates"], 2)
        self.assertAlmostEqual(result["sparsity_percent"], 75.0)
        self.assertEqual(result["retrieval"]["gallery_size"], 9)
        self.assertEqual(result["retrieval"]["query_size"], 1)


class EvaluationCliTest(unittest.TestCase):
    def test_help_does_not_import_training_dependencies(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, str(root / "evaluate.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--checkpoint", result.stdout)
        self.assertIn("--train-path", result.stdout)
        self.assertIn("--val-path", result.stdout)

    def test_transfer_help_lists_the_paper_datasets(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, str(root / "evaluate_transfer.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--data-root", result.stdout)
        self.assertIn("flowers102", result.stdout)


if __name__ == "__main__":
    unittest.main()

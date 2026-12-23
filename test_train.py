"""Regression tests for training and the data consumed by the browser."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

import train


class PatternTests(unittest.TestCase):
    def test_line_orientation_and_diagonal_endpoints(self):
        images, labels = train.dataset(240, 1).tensors
        self.assertEqual(labels.bincount().tolist(), [80, 80, 80])
        signal = images[:, 0] > 0.5
        vertical = signal[labels == 0].sum(dim=1)
        horizontal = signal[labels == 1].sum(dim=2)
        for lengths in (vertical, horizontal):
            self.assertTrue(torch.all((lengths == 18).sum(dim=1) == 3))
        diagonal = signal[labels == 2, 4:20]
        self.assertTrue(torch.all(diagonal.sum(dim=2) == 3))
        first_column = diagonal.int().argmax(dim=2)
        self.assertTrue(torch.all(first_column.diff(dim=1) == 1))

    def test_first_convolution_and_pooling_shapes(self):
        images, _ = train.dataset(4, 2).tensors
        model = train.PatternCNN()
        self.assertEqual(model.features[0](images).shape, (4, 6, 24, 24))
        self.assertEqual(model.features(images).shape, (4, 16, 4, 4))
        self.assertEqual(model(images).shape, (4, 3))

    def test_input_range_and_seed(self):
        images, _ = train.dataset(6, 1).tensors
        self.assertTrue(torch.all((images >= 0) & (images <= 1)))
        torch.testing.assert_close(images, train.dataset(6, 1).tensors[0])
        self.assertFalse(torch.equal(images, train.dataset(6, 2).tensors[0]))

    def check_report(self, report):
        self.assertTrue(0 <= report["accuracy"] <= 1)
        self.assertTrue(report["loss"])
        self.assertTrue(
            all(math.isfinite(loss) and loss >= 0 for loss in report["loss"])
        )
        self.assertTrue(report["examples"])
        for example in report["examples"]:
            self.assertEqual(torch.tensor(example["image"]).shape, (24, 24))
            feature = torch.tensor(example["feature"])
            self.assertEqual(feature.shape, (24, 24))
            self.assertTrue(torch.all(torch.isfinite(feature) & (feature >= 0)))
            probabilities = torch.tensor(example["probabilities"])
            self.assertEqual(probabilities.shape, (3,))
            self.assertTrue(torch.all(probabilities >= 0))
            torch.testing.assert_close(
                probabilities.sum(-1), torch.ones_like(probabilities[..., 0])
            )
            self.assertEqual(probabilities.argmax(-1).tolist(), example["prediction"])

    def test_demo_data_is_consistent(self):
        path = Path(__file__).with_name("results.json")
        self.check_report(json.loads(path.read_text(encoding="utf-8")))

    def test_train_and_export_to_custom_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            train.main(["--epochs", "2", "--output", str(path)])
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(report["loss"]), 2)
        self.assertLess(report["loss"][-1], report["loss"][0])
        self.check_report(report)

    def test_invalid_epoch_count_preserves_prior_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            path.write_text("{}", encoding="utf-8")
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                train.main(["--epochs", "0", "--output", str(path)])
            self.assertEqual(path.read_text(encoding="utf-8"), "{}")


if __name__ == "__main__":
    unittest.main()

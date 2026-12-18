"""CPU checks for the optional experiment_config.save_all_checkpoints flag.

Run from the repository root:
    python -m unittest baselines/fo_proto_tclrsgmaml/tests/test_save_all_checkpoints.py -v
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import model as baseline


class Tiny(nn.Module):
    in_features = 4

    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.model = nn.ModuleDict({"out": nn.Identity()})

    def forward_weights(self, x, weights, embedding=False):
        features = F.linear(x, weights[0], weights[1]).tanh()
        return features if embedding else F.linear(features, weights[-2], weights[-1])


class SaveAllCheckpointsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.x = torch.randn(6, 3)
        self.y = torch.tensor([0, 1, 0, 1, 0, 1])
        self.support = (self.x, self.y, self.y, 2, 3)

    def train(self, save_all):
        config = copy.deepcopy(baseline.read_config())
        config["experiment_config"] = dict(train_iterations=6, validation_tasks=1, validate_every=2)
        if save_all is not None:
            config["experiment_config"]["save_all_checkpoints"] = save_all
        task = SimpleNamespace(num_ways=2, support_set=(self.x, self.y, self.y),
                               query_set=(self.x + .2, self.y, self.y))
        generator = lambda count: iter([task] * count)
        torch.manual_seed(0)
        with patch.object(baseline, "ResNet", Tiny), \
                patch.object(baseline, "read_config", return_value=config), \
                patch.object(torch.cuda, "is_available", return_value=False):
            meta = baseline.MyMetaLearner(2, 2, SimpleNamespace(log=lambda *a, **kw: None))
            return meta.meta_fit(generator, generator)

    def test_default_writes_only_max_va(self):
        for flag in (None, False):
            with self.subTest(save_all_checkpoints=flag):
                learner = self.train(flag)
                self.assertEqual(learner.step_states, {})
                with tempfile.TemporaryDirectory() as directory:
                    learner.save(directory)
                    self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["max-va.pth"])

    def test_flag_does_not_change_training_or_max_va(self):
        off, on = self.train(False), self.train(True)
        self.assertEqual(off.best_score, on.best_score)
        for part in ("encoder", "lrsg"):
            for key, value in off.state[part].items():
                torch.testing.assert_close(value, on.state[part][key], rtol=0, atol=0)

    def test_step_checkpoints_load_and_match(self):
        learner = self.train(True)
        self.assertEqual(sorted(learner.step_states), [2, 4, 6])
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(baseline, "ResNet", Tiny), \
                patch.object(torch.cuda, "is_available", return_value=False):
            learner.save(directory)
            root = Path(directory) / "checkpoints"
            index = json.loads((root / "index.json").read_text(encoding="utf-8"))
            self.assertEqual([row["step"] for row in index], [2, 4, 6])
            self.assertEqual(sum(row["selected_as_max_va"] for row in index), 1)
            best = next(row for row in index if row["selected_as_max_va"])
            self.assertEqual(best["validation_accuracy"], learner.best_score)
            # First step with the highest accuracy, as strict-improvement selection picks.
            top = max(row["validation_accuracy"] for row in index)
            self.assertEqual(best["step"], min(r["step"] for r in index if r["validation_accuracy"] == top))

            max_va = baseline.MyLearner()
            max_va.load(directory)
            for row in index:
                path = root / row["path"]
                self.assertTrue(path.is_file())
                data = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(data["step"], row["step"])
                self.assertEqual(data["best_validation_accuracy"], row["validation_accuracy"])
                restored = baseline.MyLearner()
                restored.load(path)
                expected = learner.step_states[row["step"]]["state"]
                for key, value in expected["encoder"].items():
                    torch.testing.assert_close(value, restored.learner.state_dict()[key].cpu(), rtol=0, atol=0)
                if row["selected_as_max_va"]:
                    torch.testing.assert_close(
                        torch.tensor(max_va.fit(self.support).predict(self.x)),
                        torch.tensor(restored.fit(self.support).predict(self.x)), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

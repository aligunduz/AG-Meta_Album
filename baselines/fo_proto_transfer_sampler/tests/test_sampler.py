"""Checks for the practice schedule, the random arm and the shipped config.

Run from the repository root:
    python -m unittest baselines.fo_proto_transfer_sampler.tests.test_sampler -v
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import domain_folds
import sampler


class ScheduleTests(unittest.TestCase):

    def setUp(self):
        self.domains = domain_folds.fold_domains(3)["train"]

    def test_each_cycle_uses_every_domain_once(self):
        schedule = sampler.PracticeSchedule(self.domains, 1000, 98)
        targets = [schedule.domain_at(r * 1000) for r in range(30)]
        for cycle in range(5):
            block = targets[cycle * 6:(cycle + 1) * 6]
            self.assertEqual(sorted(block), sorted(self.domains))

    def test_rounds_follow_the_interval(self):
        schedule = sampler.PracticeSchedule(self.domains, 1000, 98)
        self.assertEqual(schedule.domain_at(0), schedule.domain_at(999))
        self.assertEqual(schedule.round_at(999), 0)
        self.assertEqual(schedule.round_at(1000), 1)

    def test_schedule_is_deterministic(self):
        first = sampler.PracticeSchedule(self.domains, 1000, 98)
        second = sampler.PracticeSchedule(self.domains, 1000, 98)
        self.assertEqual([first.domain_at(r * 1000) for r in range(12)],
                         [second.domain_at(r * 1000) for r in range(12)])


class RandomArmTests(unittest.TestCase):

    def test_random_weights_are_one(self):
        arm = sampler.make_sampler("random", ["TEX"], {})
        self.assertEqual(arm.weight("TEX", 0), 1.0)

    def test_unimplemented_sampler_is_rejected(self):
        with self.assertRaises(ValueError):
            sampler.make_sampler("transfer", ["TEX"], {})

    def test_record_totals(self):
        record = sampler.SamplerRecord("random", 1000)
        record.add_used(0, "ocr", "TEX", 1.0)
        record.add_used(0, "ocr", "TEX", 1.0)
        record.add_set_aside(0, "ocr", "MD_6")
        summary = record.as_dict()
        self.assertEqual(summary["training_episodes"], 2)
        self.assertEqual(summary["set_aside_episodes"], 1)
        self.assertEqual(summary["weight_sum"]["TEX"], 2.0)
        self.assertEqual(summary["rounds"][0]["practice_domain"], "ocr")


class ConfigTests(unittest.TestCase):

    def test_shipped_config(self):
        config = json.loads((ROOT / "config.json").read_text())
        self.assertEqual(config["method"], "fo-proto-transfer-sampler")
        self.assertIn(config["fold"], domain_folds.FOLDS)
        self.assertIn(config["sampler"], sampler.SAMPLERS_READY)
        self.assertIsNone(config["validation_datasets"])
        maml = json.loads((ROOT.parent / "fo_proto_maml" / "config.json").read_text())
        self.assertEqual(config["method_config"], maml["method_config"])
        self.assertEqual(config["experiment_config"], maml["experiment_config"])
        self.assertEqual(config["train_config"], maml["train_config"])
        self.assertEqual(config["valid_config"], maml["valid_config"])


if __name__ == "__main__":
    unittest.main()

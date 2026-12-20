"""Numerical and submission API checks. Run from the repository root."""
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from cdmetadl.ingestion.data_generator import CompetitionDataLoader
from cdmetadl.ingestion.image_dataset import ImageDataset

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "fo_proto_maml"


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Mirror ingestion's submission path, without importing another baseline's model.
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    import helpers_fo_proto_la_pid as helpers
    from la_pid import EpisodeHistory, GainGenerator
    baseline = load_source("pid_submission", ROOT / "model.py")
    reference = load_source("reference_fo_proto", REFERENCE / "helpers_fo_proto_maml.py")


class Tiny(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.model = nn.ModuleDict({"out": nn.Identity()})

    def forward_weights(self, x, weights, embedding=False):
        z = F.linear(x, *weights[:2]).tanh()
        return z if embedding else F.linear(z, *weights[-2:])


class IndexedDataset(ImageDataset):
    """Unique examples for checking actual CompetitionDataLoader permutations."""
    def __init__(self):
        self.name = "indices"
        self.min_examples_per_class = 45
        self.idx_per_label = np.arange(8 * 45).reshape(8, 45)

    def __getitem__(self, index):
        return torch.tensor(index), torch.tensor(index // 45)


class PIDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = Tiny().double()
        self.weights = list(self.model.parameters())
        self.config = baseline.read_config()
        self.method = self.config["method_config"]
        self.x = torch.randn(6, 3, dtype=torch.double)
        self.y = torch.tensor([1, 0, 1, 1, 0, 1])

    def make(self, **options):
        return GainGenerator(self.model, self.method["inner_steps"], self.method["encoder_lr"],
                             dict(self.config["la_pid"], **options))

    def adapt(self, pid):
        return helpers.adapt(self.model, self.weights, self.x, self.y, self.method, 2, pid)

    def test_literal_equation_5_explicit_sums(self):
        for alpha in (0.0, 0.67, self.config["la_pid"]["alpha"], 1.0):
            history = EpisodeHistory(alpha)
            past = []
            for t in range(5):
                grads = [torch.randn_like(w) for w in self.weights]
                gains = torch.randn(3, len(grads), dtype=torch.double)
                increments = history.increments(grads, gains)
                for j, g in enumerate(grads):
                    p, i, d = gains[:, j]
                    expected = -p * g
                    for m in range(t):
                        expected -= i * alpha**(t - m) * past[m][j]
                        expected -= d * (alpha**(t - m) - alpha**(t - m - 1)) * (g - past[t-1][j])
                    torch.testing.assert_close(increments[j], expected, atol=1e-12, rtol=1e-12)
                past.append(grads)

    def test_bounded_relative_matches_initial_absolute_and_scales_gradients(self):
        pid = self.make()
        absolute = self.make(gain_mode="absolute")
        self.assertEqual(pid.mode, "bounded_relative")
        self.assertEqual(pid.count(), absolute.count())
        for a, b in zip(self.adapt(pid), self.adapt(absolute), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        grads = [torch.randn_like(w) for w in self.weights]
        ratios = pid(self.weights, grads) / pid.base_gains
        torch.testing.assert_close(ratios, torch.ones_like(ratios))
        # A unit bias perturbation has equal initial *relative* sensitivity in P, I and D.
        slope, = torch.autograd.grad(ratios.sum(), pid.mlp[-1].bias)
        torch.testing.assert_close(slope, torch.full_like(slope, pid.span))
        with torch.no_grad():
            for module in (absolute, pid):
                module.mlp[-1].bias.copy_(slope.new_tensor([-1000., 1000.]).repeat(3))
        extreme = pid(self.weights, grads)
        self.assertTrue((extreme > 0).all())
        expected = extreme.new_tensor([1 - pid.span, 1 + pid.span])
        torch.testing.assert_close(extreme / pid.base_gains, expected.expand_as(extreme))
        torch.testing.assert_close(absolute(self.weights, grads),
                                   extreme.new_tensor([-1000., 1000.]).expand_as(extreme))

    def test_config_and_zero_gain_ablation(self):
        for options in (dict(gain_mode="bad"), dict(relative_span=0), dict(relative_span=1),
                        dict(relative_span=float("nan")), dict(initial_gains=[.01, -.01, 1])):
            with self.assertRaises(ValueError):
                self.make(**options)
        pid = self.make(initial_gains=[.01, 0, 0], relative_span=.25)
        with torch.no_grad():
            pid.mlp[-1].bias.fill_(10)
        gains = pid(self.weights, self.weights)
        self.assertTrue((gains[0] <= .0125).all())
        self.assertEqual(gains[1:].count_nonzero().item(), 0)

    def test_relative_d_moves_with_repeated_query_updates(self):
        pid = self.make()
        params = self.weights + list(pid.parameters())
        optimizer = torch.optim.Adam(params, lr=self.method["outer_lr"])
        movement = torch.zeros(3, dtype=self.x.dtype)
        for _ in range(6):
            optimizer.zero_grad(set_to_none=True)
            loss = helpers.query_loss(self.model, self.adapt(pid), self.x + .2, self.y)[1]
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                gains = pid(self.weights, [torch.zeros_like(w) for w in self.weights])
                deviation = (gains / pid.base_gains - 1).abs().amax(1)
                self.assertTrue(torch.isfinite(deviation).all())
                self.assertTrue((deviation <= pid.span + 1e-12).all())
                movement = torch.maximum(movement, deviation)
        self.assertTrue((movement > 1e-6).all(), movement)

    def test_logged_component_norms_match_actual_terms(self):
        history = EpisodeHistory(0.5)
        gains = torch.tensor([[2.], [3.], [4.]])
        records = []
        history.increments([torch.tensor([3., 4.])], gains, records)
        update, = history.increments([torch.tensor([0., 4.])], gains, records)
        torch.testing.assert_close(records[0][1][:, 0],
                                   torch.tensor([2., 3., 4., 5., 10., 10., 0., 0.]))
        # P=(0,-8), I=(-4.5,-6), D=(-6,0)
        torch.testing.assert_close(update, torch.tensor([-10.5, -14.]))
        torch.testing.assert_close(records[1][1][:, 0],
                                   torch.tensor([2., 3., 4., 4., 17.5, 8., 7.5, 6.]))

    def test_equation_9_and_generator_inputs(self):
        pid = self.make(gain_mode="absolute")
        grads = [torch.randn_like(w) for w in self.weights]
        rate = self.method["encoder_lr"]
        expected = [rate, rate, rate/4 + (1 + 16*math.pi**2/9)/rate + 0.5]
        gains = pid(self.weights, grads)
        torch.testing.assert_close(gains, gains.new_tensor(expected)[:, None].expand_as(gains))
        # Route a single gradient mean to one output to verify tensor and feature order.
        with torch.no_grad():
            pid.mlp[0].weight.zero_()
            pid.mlp[0].bias.fill_(1)
            pid.mlp[0].weight[0, 4] = 1
            pid.mlp[-1].weight[1, 0] = 1
        first = pid(self.weights, [torch.zeros_like(w) for w in self.weights])
        second = pid(self.weights, [torch.ones_like(w) for w in self.weights])
        diff = torch.zeros_like(first)
        diff[0, 1] = 1
        torch.testing.assert_close(second - first, diff)
        features = torch.stack([w.mean() for w in self.weights]
                               + [w.var(unbiased=False) for w in self.weights]
                               + [g.mean() for g in grads])
        with patch.object(pid.mlp, "forward", wraps=pid.mlp.forward) as call:
            pid(self.weights, grads)
        torch.testing.assert_close(call.call_args.args[0], features)

    def test_proportional_only_matches_fo_proto_maml_including_outer_gradients(self):
        self.method["grad_clip"] = 0.01  # exercise clipping on the tiny input
        pid = self.make(initial_gains=[self.method["encoder_lr"], 0, 0])
        expected = reference.adapt(self.model, self.weights, self.x, self.y, self.method, 2)
        actual = self.adapt(pid)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)
        query = self.x + 0.2
        ref_loss = reference.query_loss(self.model, expected, query, self.y)[1]
        loss = helpers.query_loss(self.model, actual, query, self.y)[1]
        for a, b in zip(torch.autograd.grad(loss, self.weights),
                        torch.autograd.grad(ref_loss, self.weights), strict=True):
            torch.testing.assert_close(a, b)

    def test_support_detached_and_all_gain_groups_receive_query_gradients(self):
        pid = self.make()
        observed = []

        def check_inputs(module, args, result):
            weights, gradients = args
            self.assertTrue(all(w.requires_grad for w in weights))
            self.assertFalse(any(g.requires_grad or g.grad_fn is not None for g in gradients))
            self.assertTrue(result.requires_grad)
            observed.append(result)

        pid.register_forward_hook(check_inputs)
        with patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as grad:
            fast = self.adapt(pid)
        self.assertEqual(len(observed), self.method["inner_steps"])
        self.assertTrue(all(call.kwargs["create_graph"] is False for call in grad.call_args_list))
        loss = helpers.query_loss(self.model, fast, self.x + .2, self.y)[1]
        loss.backward()
        for p in [*self.weights, *pid.parameters()]:
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        for group in pid.mlp[-1].bias.grad.chunk(3):
            self.assertGreater(group.norm().item(), 0)
        self.assertGreater(pid.mlp[-1].weight.grad.norm().item(), 0)

    def test_variable_way_shot_and_fresh_history_in_eval(self):
        pid = self.make()
        with torch.no_grad():
            pid.mlp[-1].weight.normal_(0, 0.0001)
        before = self.adapt(pid)
        with torch.no_grad():
            for ways, shots in [(2, 1), (7, 5), (20, 20)]:
                x = torch.randn(ways * shots, 3, dtype=torch.double)
                labels = torch.arange(ways).repeat(shots)
                fast = helpers.adapt(self.model, self.weights, x, labels, self.method, ways, pid)
                logits, _ = helpers.query_loss(self.model, fast, x, labels)
                self.assertEqual(logits.shape, (len(x), ways))
            after = self.adapt(pid)
        for a, b in zip(before, after, strict=True):
            torch.testing.assert_close(a, b)
        self.assertTrue(all(p.grad is None for p in pid.parameters()))

    def test_rng_and_real_sampler_across_data_seeds(self):
        original = json.loads((REFERENCE / "config.json").read_text())
        for seed in (93, 97, 101):
            for key in ("train_config", "valid_config"):
                old = CompetitionDataLoader([IndexedDataset()], original[key], seed)
                new = CompetitionDataLoader([IndexedDataset()], self.config[key], seed)
                expected = list(old.generator(3))
                cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
                state, np_state = random.getstate(), np.random.get_state()
                self.make()
                self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
                for a, b in zip(cuda, torch.cuda.get_rng_state_all(), strict=True):
                    self.assertTrue(torch.equal(a, b))
                self.assertEqual(state, random.getstate())
                np.testing.assert_equal(np_state, np.random.get_state())
                for a, b in zip(expected, new.generator(3), strict=True):
                    for left, right in zip(a.support_set + a.query_set,
                                           b.support_set + b.query_set, strict=True):
                        self.assertTrue(torch.equal(left, right))

    def test_protocol_real_encoder_layout_and_parameter_count(self):
        old = json.loads((REFERENCE / "config.json").read_text())
        old["method"] = "fo-proto-la-pid"
        old["method_config"]["la_pid"] = True
        old["la_pid"] = self.config["la_pid"]
        self.assertEqual(self.config, old)
        for name in ("network.py", "api.py", "weight_names.py", "test.py"):
            self.assertEqual((ROOT / name).read_bytes(), (REFERENCE / name).read_bytes())
        encoder = baseline.make_encoder(dict(num_classes=5, dev=torch.device("cpu"),
                                             num_blocks=18, pretrained=False))
        pid = baseline.make_pid(encoder, self.config)
        self.assertEqual(pid.names, [n for n, _ in encoder.named_parameters()])
        self.assertEqual(sum(len(s) == 4 for s in pid.shapes), 20)
        self.assertEqual(sum(len(s) == 1 for s in pid.shapes), 40)
        self.assertEqual(pid.count(), 65160)

    def test_nonfinite_support_and_gains_fail(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            pid = self.make()
            with torch.no_grad():
                pid.mlp[-1].bias[0] = bad
            with self.assertRaises(FloatingPointError):
                self.adapt(pid)
            with patch.object(torch.autograd, "grad",
                              return_value=[torch.full_like(w, bad) for w in self.weights]):
                with self.assertRaisesRegex(FloatingPointError, "support"):
                    self.adapt(self.make())

    def test_recover_best_after_nonfinite_training_task(self):
        self.config["experiment_config"] = dict(train_iterations=3, validation_tasks=1,
                                                validate_every=2)
        x = self.x.float()
        task = SimpleNamespace(num_ways=2, support_set=(x, self.y, self.y),
                               query_set=(x + .2, self.y, self.y))
        bad = SimpleNamespace(num_ways=2, support_set=(x * float("nan"), self.y, self.y),
                              query_set=task.query_set)
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(baseline, "ResNet", Tiny),
              patch.object(baseline, "read_config", return_value=self.config)):
            logger = SimpleNamespace(log=Mock(), logs_dir=Path(folder) / "logs")
            meta = baseline.MyMetaLearner(2, 2, logger)
            path = Path(folder) / "model/max-va.pth"

            def tasks(count):
                yield task
                yield task
                self.assertTrue(path.is_file())  # before meta_fit returns or learner.save
                yield bad

            with self.assertRaisesRegex(FloatingPointError, "support"):
                meta.meta_fit(tasks, lambda count: iter([task]))
            restored = baseline.MyLearner()
            restored.load(path)
            self.assertEqual(restored.best_score, meta.best_score)
            self.assertEqual(restored.pid.mode, "bounded_relative")
            for module, section in ((restored.learner, "encoder"), (restored.pid, "la_pid")):
                for key, value in module.state_dict().items():
                    torch.testing.assert_close(value.cpu(), meta.best_state[section][key])
            probs = restored.fit((*task.support_set, 2, 3)).predict(x)
            self.assertTrue(np.isfinite(probs).all())

    def test_failed_atomic_replace_preserves_previous_checkpoint_and_rng(self):
        state = baseline.snapshot(self.model, self.make())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = dict(num_classes=2)
            cpu, python_state = torch.get_rng_state(), random.getstate()
            baseline.save_best(folder, args, state, self.config, .6)
            self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
            self.assertEqual(python_state, random.getstate())
            checkpoint = folder / "max-va.pth"
            previous = checkpoint.read_bytes()
            with patch.object(baseline.os, "replace", side_effect=OSError("failed replacement")):
                with self.assertRaisesRegex(OSError, "failed replacement"):
                    baseline.save_best(folder, args, state, self.config, .7)
            self.assertEqual(checkpoint.read_bytes(), previous)
            self.assertEqual(list(folder.iterdir()), [checkpoint])
            baseline.save_best(folder, args, state, self.config, .7)
            self.assertEqual(torch.load(checkpoint, weights_only=True)["best_validation_accuracy"], .7)

    def test_legacy_checkpoint_keeps_absolute_outputs_after_resave(self):
        model = Tiny()
        self.config["la_pid"]["gain_mode"] = "absolute"
        pid = baseline.make_pid(model, self.config)
        with torch.no_grad():
            pid.mlp[-1].bias[0] = -.025
        state = baseline.snapshot(model, pid)
        for key in ("gain_mode", "relative_span", "initial_gains"):
            del state["layout"][key]
        for key in ("gain_mode", "relative_span", "train_log_every"):
            del self.config["la_pid"][key]
        with tempfile.TemporaryDirectory() as tmp, patch.object(baseline, "ResNet", Tiny):
            path = Path(tmp) / "max-va.pth"
            torch.save(dict(format_version=1, method="fo-proto-la-pid", model_args={},
                            best_validation_accuracy=.5, state=state, config=self.config), path)
            for version in (1, 2):
                self.assertEqual(torch.load(path, weights_only=True)["format_version"], version)
                restored = baseline.MyLearner()
                restored.load(path)
                self.assertEqual(restored.pid.mode, "absolute")
                weights = list(restored.learner.parameters())
                self.assertAlmostEqual(restored.pid(weights, weights)[0, 0].item(), -.025)
                restored.save(tmp)

    def test_outer_step_best_checkpoint_logging_and_predictions(self):
        self.config["experiment_config"] = dict(train_iterations=2, validation_tasks=1,
                                                validate_every=2)
        x = self.x.float()
        task = SimpleNamespace(num_ways=2, support_set=(x, self.y, self.y),
                               query_set=(x + .2, self.y, self.y))

        def generator(count):
            return iter([task] * count)

        wandb = SimpleNamespace(run=object(), log=Mock())
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(baseline, "ResNet", Tiny),
              patch.object(baseline, "read_config", return_value=self.config)):
            logger = SimpleNamespace(log=Mock(), logs_dir=folder)
            meta = baseline.MyMetaLearner(2, 2, logger)
            initial = baseline.snapshot(meta.meta_learner, meta.pid)
            with patch.dict(sys.modules, wandb=wandb):
                learner = meta.meta_fit(generator, generator)
            self.assertEqual(wandb.log.call_count, 2)
            train = json.loads((Path(folder) / "la_pid_train_metrics.jsonl").read_text())
            self.assertEqual(train["la_pid_train/kd_mean_abs_relative_change"], 0)
            record = json.loads((Path(folder) / "la_pid_metrics.jsonl").read_text())
            self.assertEqual(record["la_pid/kp_negative_fraction"], 0)
            self.assertEqual(record["la_pid/ki_negative_fraction"], 0)
            self.assertGreater(record["la_pid/kd_mean_abs_relative_change"], 0)
            self.assertIn("la_pid/kd_near_limit_fraction", record)
            for term in ("p", "i", "d"):
                self.assertGreater(record[f"la_pid/{term}_l2_mean"], 0)
            self.assertEqual(set(record["per_tensor"]), set(meta.pid.names))
            self.assertGreater(record["la_pid/gradient_l2_mean"], 0)
            self.assertGreater(record["la_pid/update_l2_mean"], 0)
            for section in ("encoder", "la_pid"):
                self.assertTrue(any(not torch.equal(value, meta.best_state[section][key])
                                    for key, value in initial[section].items()))
            # A subsequent tie or lower score must leave both saved modules untouched.
            best = meta.best_state
            meta.best_score = 1.0
            with torch.no_grad():
                meta.pid.mlp[-1].bias[0].add_(0.002)
                meta.weights[0].add_(0.01)
            with patch.object(baseline, "save_best") as publish:
                meta.meta_valid(generator)
            publish.assert_not_called()
            self.assertIs(meta.best_state, best)
            self.assertFalse(torch.equal(best["encoder"]["encoder.weight"],
                                         meta.weights[0].detach().cpu()))
            self.assertFalse(torch.equal(best["la_pid"]["mlp.2.bias"],
                                         meta.pid.mlp[-1].bias.detach().cpu()))
            support = (*task.support_set, 2, 3)
            expected = learner.fit(support).predict(x + .2)
            learner.save(folder)
            for location in (Path(folder), Path(folder) / "max-va.pth"):
                restored = baseline.MyLearner()
                restored.load(location)
                self.assertEqual(restored.config, self.config)
                self.assertEqual(restored.best_score, learner.best_score)
                self.assertTrue(all(not p.requires_grad for p in restored.pid.parameters()))
                for module, section in ((restored.learner, "encoder"), (restored.pid, "la_pid")):
                    for key, value in module.state_dict().items():
                        torch.testing.assert_close(value.cpu(), best[section][key], rtol=0, atol=0)
                actual = restored.fit(support).predict(x + .2)
                np.testing.assert_allclose(actual, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

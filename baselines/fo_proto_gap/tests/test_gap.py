"""Numerical and submission API checks for FO-Proto-MAML + GAP. Run from the repository root.

    python -m unittest discover -s baselines/fo_proto_gap/tests -v
"""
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
    import helpers_fo_proto_gap as helpers
    import gap as gap_module
    from gap import GAPPreconditioner, sp, sp_inverse, unfold, fold
    baseline = load_source("gap_submission", ROOT / "model.py")
    reference = load_source("reference_fo_proto", REFERENCE / "helpers_fo_proto_maml.py")


class Tiny(nn.Module):
    """Encoder with one 4x3 matrix (taller than wide, so it is transposed) and a bias."""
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


def explicit_gap(g, diagonal):
    """Literal Eq. (8) on a 2-D or 4-D tensor via mode-1 unfolding."""
    matrix = g.reshape(g.shape[0], -1)
    transposed = matrix.shape[0] > matrix.shape[1]
    if transposed:
        matrix = matrix.T
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    tilde = u @ torch.diag(diagonal) @ torch.diag(s) @ vh
    return (tilde.T if transposed else tilde).reshape(g.shape)


class GAPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = Tiny().double()
        self.weights = list(self.model.parameters())
        self.config = baseline.read_config()
        self.method = self.config["method_config"]
        self.x = torch.randn(6, 3, dtype=torch.double)
        self.y = torch.tensor([1, 0, 1, 1, 0, 1])

    def make(self, **options):
        return GAPPreconditioner(self.model, self.method["inner_steps"],
                                 self.method["encoder_lr"], dict(self.config["gap"], **options))

    def adapt(self, gap):
        return helpers.adapt(self.model, self.weights, self.x, self.y, self.method, 2, gap)

    def randomize(self, gap, std=0.5):
        with torch.no_grad():
            for m in gap.m:
                m.add_(torch.randn_like(m) * std)

    def test_positive_map_and_inverse(self):
        x = torch.linspace(-30, 30, 101, dtype=torch.double)
        torch.testing.assert_close(sp(x), 0.5 * torch.log1p(torch.exp(2 * x)))
        self.assertTrue((sp(x) > 0).all())
        for y in (1e-3, 0.5, 1.0, 3.0):
            self.assertAlmostEqual(sp(torch.tensor(sp_inverse(y), dtype=torch.double)).item(), y,
                                   places=12)
        self.assertAlmostEqual(sp_inverse(1.0), 0.5 * math.log(math.e**2 - 1), places=14)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sp_inverse(bad)

    def test_unfolding_orientation_matches_paper(self):
        cases = {(64, 3, 7, 7): (64, 147, False), (128, 64, 1, 1): (64, 128, True),
                 (512, 256, 3, 3): (512, 2304, False), (4, 3): (3, 4, True)}
        for shape, (rows, cols, transposed) in cases.items():
            g = torch.randn(shape)
            matrix, flag = unfold(g)
            self.assertEqual((matrix.shape[0], matrix.shape[1], flag), (rows, cols, transposed))
            self.assertLessEqual(matrix.shape[0], matrix.shape[1])
            self.assertTrue(torch.equal(fold(matrix, flag, g.shape), g))
            self.assertEqual(gap_module.diagonal_size(list(shape)), rows)

    def test_exact_gap_equals_literal_equation_8_both_decompositions(self):
        for decomposition in ("svd", "gram_eigh"):
            gap = self.make(decomposition=decomposition)
            self.randomize(gap)
            grads = [torch.randn_like(w) for w in self.weights]
            out = gap.precondition(grads)
            (index,) = gap.targets
            torch.testing.assert_close(out[index], explicit_gap(grads[index], gap.diagonals()[0]))
            # One-dimensional tensors are untouched (plain SGD direction).
            self.assertIs(out[1], grads[1])
        # Also on a realistic wide convolution kernel.
        conv = nn.Conv2d(8, 16, 3, bias=False).double()
        for decomposition in ("svd", "gram_eigh"):
            gap = GAPPreconditioner(conv, 5, 0.01, dict(self.config["gap"],
                                                         decomposition=decomposition))
            self.randomize(gap)
            g = torch.randn_like(conv.weight)
            torch.testing.assert_close(gap.precondition([g])[0],
                                       explicit_gap(g, gap.diagonals()[0]))

    def test_approximate_gap_is_left_diagonal_scaling(self):
        conv = nn.Conv2d(8, 16, 3, bias=False).double()
        gap = GAPPreconditioner(conv, 5, 0.01, dict(self.config["gap"], variant="approximate"))
        self.randomize(gap)
        g = torch.randn_like(conv.weight)
        expected = (gap.diagonals()[0][:, None] * g.reshape(16, -1)).reshape(g.shape)
        torch.testing.assert_close(gap.precondition([g])[0], expected)

    def test_preconditioner_is_positive_definite_descent(self):
        conv = nn.Conv2d(8, 16, 3, bias=False).double()
        gap = GAPPreconditioner(conv, 5, 0.01, self.config["gap"])
        self.randomize(gap, std=3.0)
        for _ in range(10):
            g = torch.randn_like(conv.weight)
            direction = gap.precondition([g])[0]
            self.assertGreater((g * direction).sum().item(), 0)

    def test_identity_initialisation_matches_fo_proto_maml_including_outer_gradients(self):
        for decomposition in ("svd", "gram_eigh"):
            for clip in (10, 0.01):  # 0.01 exercises clipping on the tiny input
                self.method["grad_clip"] = clip
                gap = self.make(decomposition=decomposition)
                torch.testing.assert_close(gap.diagonals()[0],
                                           torch.ones_like(gap.diagonals()[0]))
                expected = reference.adapt(self.model, self.weights, self.x, self.y,
                                           self.method, 2)
                actual = self.adapt(gap)
                for a, b in zip(actual, expected, strict=True):
                    torch.testing.assert_close(a, b)
                query = self.x + 0.2
                ref_loss = reference.query_loss(self.model, expected, query, self.y)[1]
                loss = helpers.query_loss(self.model, actual, query, self.y)[1]
                for a, b in zip(torch.autograd.grad(loss, self.weights, retain_graph=True),
                                torch.autograd.grad(ref_loss, self.weights), strict=True):
                    torch.testing.assert_close(a, b)

    def test_first_order_and_preconditioner_receives_query_gradient(self):
        for variant in ("exact", "approximate"):
            gap = self.make(variant=variant)
            for p in self.weights:
                p.grad = None
            with patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as grad:
                fast = self.adapt(gap)
            self.assertTrue(all(c.kwargs["create_graph"] is False for c in grad.call_args_list))
            loss = helpers.query_loss(self.model, fast, self.x + .2, self.y)[1]
            loss.backward()
            for p in [*self.weights, *gap.parameters()]:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(gap.m[0].grad.norm().item(), 0)

    def test_meta_gradient_of_m_matches_finite_difference(self):
        # With one inner step, U, Sigma, V come from the step-0 gradient, which does
        # not depend on m, so the first-order meta-gradient of m is the exact
        # derivative of the query loss and can be checked by central differences.
        self.method["inner_steps"] = 1
        gap = GAPPreconditioner(self.model, 1, self.method["encoder_lr"], self.config["gap"])
        self.randomize(gap, std=0.2)
        query = self.x + 0.2

        def loss_value():
            fast = self.adapt(gap)
            return helpers.query_loss(self.model, fast, query, self.y)[1]

        analytic = torch.autograd.grad(loss_value(), gap.m[0])[0]
        eps = 1e-6
        numeric = torch.zeros_like(analytic)
        with torch.no_grad():
            for k in range(numeric.numel()):
                gap.m[0][k] += eps
                plus = loss_value().item()
                gap.m[0][k] -= 2 * eps
                minus = loss_value().item()
                gap.m[0][k] += eps
                numeric[k] = (plus - minus) / (2 * eps)
        self.assertGreater(analytic.norm().item(), 0)
        torch.testing.assert_close(analytic, numeric, atol=1e-7, rtol=1e-4)

    def test_variable_way_shot_and_no_state_in_eval(self):
        gap = self.make()
        self.randomize(gap, std=0.1)
        before = self.adapt(gap)
        with torch.no_grad():
            for ways, shots in [(2, 1), (4, 5), (20, 20)]:
                x = torch.randn(ways * shots, 3, dtype=torch.double)
                labels = torch.arange(ways).repeat(shots)
                fast = helpers.adapt(self.model, self.weights, x, labels, self.method, ways, gap)
                logits, _ = helpers.query_loss(self.model, fast, x, labels)
                self.assertEqual(logits.shape, (len(x), ways))
            after = self.adapt(gap)
        for a, b in zip(before, after, strict=True):
            torch.testing.assert_close(a, b)
        self.assertTrue(all(p.grad is None for p in gap.parameters()))

    def test_rng_untouched_and_real_sampler_across_data_seeds(self):
        original = json.loads((REFERENCE / "config.json").read_text())
        for seed in (93, 97, 101):
            for key in ("train_config", "valid_config"):
                old = CompetitionDataLoader([IndexedDataset()], original[key], seed)
                new = CompetitionDataLoader([IndexedDataset()], self.config[key], seed)
                expected = list(old.generator(3))
                cpu = torch.get_rng_state()
                cuda = torch.cuda.get_rng_state_all()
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
        old["method"] = "fo-proto-gap"
        old["method_config"]["gap"] = True
        old["gap"] = self.config["gap"]
        self.assertEqual(self.config, old)
        for name in ("network.py", "api.py", "weight_names.py", "test.py"):
            self.assertEqual((ROOT / name).read_bytes(), (REFERENCE / name).read_bytes())
        encoder = baseline.make_encoder(dict(num_classes=5, dev=torch.device("cpu"),
                                             num_blocks=18, pretrained=False))
        gap = baseline.make_gap(encoder, self.config)
        self.assertEqual(gap.names, [n for n, _ in encoder.named_parameters()])
        self.assertEqual(len(gap.targets), 20)
        self.assertTrue(all(len(gap.shapes[i]) == 4 for i in gap.targets))
        self.assertEqual(sum(len(s) == 1 for s in gap.shapes), 40)
        self.assertEqual(gap.count(), 4352)

    def test_nonfinite_support_fails(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with patch.object(torch.autograd, "grad",
                              return_value=[torch.full_like(w, bad) for w in self.weights]):
                with self.assertRaisesRegex(FloatingPointError, "support"):
                    self.adapt(self.make())
            gap = self.make()
            with torch.no_grad():
                gap.m[0][0] = bad
            with self.assertRaisesRegex(FloatingPointError, "raw GAP parameters"):
                self.adapt(gap)
        # A finite but very negative m makes Sp(m) underflow to exactly zero.
        gap = GAPPreconditioner(self.model.float(), self.method["inner_steps"],
                                self.method["encoder_lr"], self.config["gap"])
        with torch.no_grad():
            gap.m[0][0] = -1e4
        with self.assertRaisesRegex(FloatingPointError, "underflowed"):
            gap.precondition([torch.randn_like(w) for w in self.model.parameters()])
        self.model.double()

    def test_gram_eigh_pairs_m_with_descending_singular_values(self):
        # Distinct diagonal entries expose any ordering mismatch with the SVD.
        conv = nn.Conv2d(8, 16, 3, bias=False).double()
        config = dict(self.config["gap"])
        exact = GAPPreconditioner(conv, 5, 0.01, dict(config, decomposition="svd"))
        eigh = GAPPreconditioner(conv, 5, 0.01, dict(config, decomposition="gram_eigh"))
        with torch.no_grad():
            exact.m[0].copy_(torch.linspace(-2, 2, exact.m[0].numel(), dtype=torch.double))
            eigh.m[0].copy_(exact.m[0])
        g = torch.randn_like(conv.weight)
        torch.testing.assert_close(eigh.precondition([g])[0], exact.precondition([g])[0])

    def _meta(self, folder, config=None):
        logger = SimpleNamespace(log=Mock(), logs_dir=folder)
        with (patch.object(baseline, "ResNet", Tiny),
              patch.object(baseline, "read_config", return_value=config or self.config)):
            return baseline.MyMetaLearner(2, 2, logger)

    def _task(self):
        x = self.x.float()
        return x, SimpleNamespace(num_ways=2, support_set=(x, self.y, self.y),
                                  query_set=(x + .2, self.y, self.y))

    def test_outer_step_best_checkpoint_on_disk_logging_and_predictions(self):
        self.config["experiment_config"] = dict(train_iterations=2, validation_tasks=1,
                                                validate_every=2)
        x, task = self._task()

        def generator(count):
            return iter([task] * count)

        wandb = SimpleNamespace(run=object(), log=Mock())
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(baseline, "ResNet", Tiny):
            meta = self._meta(folder)
            self.assertEqual(meta.optimizer.param_groups[1]["lr"],
                             self.config["gap"]["preconditioner_lr"])
            initial = baseline.snapshot(meta.meta_learner, meta.gap)
            with patch.dict(sys.modules, wandb=wandb):
                learner = meta.meta_fit(generator, generator)
            # One sampled training log (task 1) and one validation log.
            self.assertEqual(wandb.log.call_count, 2)
            record = json.loads((Path(folder) / "gap_metrics.jsonl").read_text())
            self.assertEqual(set(record["per_tensor"]), {meta.gap.names[i] for i in meta.gap.targets})
            self.assertGreater(record["gap/gradient_l2_mean"], 0)
            self.assertGreater(record["gap/cosine_min"], 0)
            # The checkpoint is on disk as soon as validation improves.
            self.assertTrue((Path(folder) / "model" / "max-va.pth").is_file())
            for section in ("encoder", "gap"):
                self.assertTrue(any(not torch.equal(value, meta.best_state[section][key])
                                    for key, value in initial[section].items()))
            best = meta.best_state
            meta.best_score = 1.0
            with torch.no_grad():
                meta.gap.m[0].add_(0.002)
            meta.meta_valid(generator)
            self.assertIs(meta.best_state, best)
            support = (*task.support_set, 2, 3)
            expected = learner.fit(support).predict(x + .2)
            learner.save(folder)
            for location in (Path(folder), Path(folder) / "max-va.pth"):
                restored = baseline.MyLearner()
                restored.load(location)
                self.assertEqual(restored.config, self.config)
                self.assertEqual(restored.best_score, learner.best_score)
                self.assertTrue(all(not p.requires_grad for p in restored.gap.parameters()))
                for module, section in ((restored.learner, "encoder"), (restored.gap, "gap")):
                    for key, value in module.state_dict().items():
                        torch.testing.assert_close(value.cpu(), best[section][key], rtol=0, atol=0)
                actual = restored.fit(support).predict(x + .2)
                np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_nonfinite_after_validation_returns_best_and_records_event(self):
        self.config["experiment_config"] = dict(train_iterations=6, validation_tasks=1,
                                                validate_every=2)
        x, task = self._task()
        bad = SimpleNamespace(num_ways=2, support_set=(torch.full_like(x, float("nan")),
                                                       self.y, self.y),
                              query_set=task.query_set)

        def train(count):
            return iter([task, task, bad, task, task, task])

        def valid(count):
            return iter([task] * count)

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(baseline, "ResNet", Tiny):
            meta = self._meta(folder)
            with self.assertWarns(RuntimeWarning):
                learner = meta.meta_fit(train, valid)
            self.assertEqual(meta.aborted["iteration"], 3)
            self.assertIs(learner.state, meta.best_state)
            event = json.loads((Path(folder) / "gap_events.jsonl").read_text())
            self.assertEqual(event["gap/nonfinite_abort_iteration"], 3)
            # Without a validated checkpoint, or with on_nonfinite=raise, it raises.
            for config_change in ({"on_nonfinite": "raise"}, None):
                config = json.loads(json.dumps(self.config))
                if config_change:
                    config["gap"].update(config_change)
                    trainer = train
                else:
                    trainer = lambda count: iter([bad])
                meta = self._meta(folder, config)
                with self.assertRaises(FloatingPointError):
                    meta.meta_fit(trainer, valid)


if __name__ == "__main__":
    unittest.main()

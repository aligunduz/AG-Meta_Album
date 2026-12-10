"""Prepared verification suite; run explicitly with unittest discovery."""
import importlib.util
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
import helpers_fo_proto_alfa as helpers
from alfa import AlfaHyperparameters

# Avoid sharing the generic `model` module with other baseline test suites.
spec = importlib.util.spec_from_file_location("alfa_submission", ROOT / "model.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
spec = importlib.util.spec_from_file_location(
    "reference_fo_proto_helpers", ROOT.parent / "fo_proto_maml/helpers_fo_proto_maml.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class Tiny(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.model = nn.ModuleDict({"out": nn.Linear(4, 5)})

    def forward_weights(self, x, weights, embedding=False):
        z = F.linear(x, weights[0], weights[1]).tanh()
        return z if embedding else F.linear(z, weights[-2], weights[-1])


class AlfaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = Tiny().double()
        self.model.model["out"] = nn.Identity()
        self.weights = list(self.model.parameters())
        config = baseline.read_config()
        self.cfg, self.alfa_cfg = config["method_config"], config["alfa"]
        self.x = torch.randn(6, 3, dtype=torch.double)
        self.y = torch.tensor([1, 0, 1, 1, 0, 1])

    def make(self, steps=None, **overrides):
        return AlfaHyperparameters(self.model, steps or self.cfg["inner_steps"],
                                   self.cfg["encoder_lr"], dict(self.alfa_cfg, **overrides))

    def test_base_init_without_decay_matches_fo_proto_maml(self):
        for steps in (1, 5):
            alfa = self.make(steps, init_weight_decay=0.0)
            cfg = dict(self.cfg, inner_steps=steps)
            expected = reference.adapt(self.model, self.weights, self.x, self.y, cfg, 2)
            actual = helpers.adapt(self.model, self.weights, self.x, self.y, cfg, 2, alfa)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b)
            query = self.x + .2
            expected_loss = reference.query_loss(self.model, expected, query, self.y)[1]
            actual_loss = helpers.query_loss(self.model, actual, query, self.y)[1]
            for a, b in zip(torch.autograd.grad(actual_loss, self.weights),
                            torch.autograd.grad(expected_loss, self.weights)):
                torch.testing.assert_close(a, b)

    def test_one_step_matches_official_update_form(self):
        alfa = self.make(1, generator_init="default")
        with torch.no_grad():
            alfa.alpha0.uniform_(.005, .02)
            alfa.beta0.uniform_(0., .01)
        cfg = dict(self.cfg, inner_steps=1)
        z = self.model.forward_weights(self.x, self.weights, True)
        initial = [w.clone() for w in self.weights] + list(helpers.prototype_head(z, self.y))
        grads = torch.autograd.grad(F.cross_entropy(self.model.forward_weights(self.x, initial), self.y),
                                    initial, retain_graph=True)
        clipped = [g.detach().clamp(-cfg["grad_clip"], cfg["grad_clip"]) for g in grads]
        count = len(self.weights)
        tau = torch.stack([w.mean() for w in initial[:count]] + [g.mean() for g in clipped[:count]])
        generated = alfa.generator(tau)
        a, b = generated[:count] * alfa.alpha0[0], generated[count:] * alfa.beta0[0]
        fast = helpers.adapt(self.model, self.weights, self.x, self.y, cfg, 2, alfa)
        for k in range(count):
            torch.testing.assert_close(fast[k], (1 - b[k]) * initial[k] - a[k] * clipped[k])
        for f, w, g in zip(fast[count:], initial[count:], clipped[count:], strict=True):
            torch.testing.assert_close(f, w - cfg["classifier_lr"] * g)

    def test_first_order_support_gradients_and_meta_gradients(self):
        alfa = self.make(generator_init="default")
        original_grad = torch.autograd.grad
        seen = []
        def observe(*args, **kwargs):
            result = original_grad(*args, **kwargs)
            self.assertFalse(kwargs["create_graph"])
            seen.append(result)
            return result
        with patch.object(torch.autograd, "grad", side_effect=observe):
            fast = helpers.adapt(self.model, self.weights, self.x, self.y, self.cfg, 2, alfa)
        self.assertEqual(len(seen), self.cfg["inner_steps"])
        loss = helpers.query_loss(self.model, fast, self.x + .2, self.y)[1]
        meta = list(alfa.parameters())
        gradients = original_grad(loss, meta + self.weights, retain_graph=True)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        # Hidden ReLU units may be inactive, so only the always-reached
        # multipliers and output bias must receive a nonzero meta-gradient.
        for p in (alfa.alpha0, alfa.beta0, alfa.generator[-1].bias):
            self.assertGreater(original_grad(loss, p, retain_graph=True)[0].norm(), 0)

    def test_generator_depth_parameter_count_and_validation(self):
        count, steps = len(self.weights), self.cfg["inner_steps"]
        dim = 2 * count
        for layers in (2, 3):
            alfa = self.make(generator_layers=layers)
            linears = [m for m in alfa.generator if isinstance(m, nn.Linear)]
            self.assertEqual(len(linears), layers)
            self.assertTrue(all(tuple(m.weight.shape) == (dim, dim) for m in linears))
            self.assertIsInstance(alfa.generator[-1], nn.Linear)
            self.assertEqual(alfa.count(), layers * (dim * dim + dim) + 2 * steps * count)
        for bad in (dict(generator_layers=0), dict(generator_init="zeros"),
                    dict(init_weight_decay=-1.)):
            with self.assertRaises(ValueError):
                self.make(**bad)

    def test_construction_preserves_global_rng_and_is_deterministic(self):
        state = torch.get_rng_state().clone()
        first, second = self.make(generator_init="default"), self.make(generator_init="default")
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        base = self.make()
        torch.testing.assert_close(base.generator[-1].weight, torch.zeros_like(base.generator[-1].weight))
        torch.testing.assert_close(base.generator[-1].bias, torch.ones_like(base.generator[-1].bias))
        torch.testing.assert_close(base.beta0, torch.full_like(
            base.beta0, self.alfa_cfg["init_weight_decay"] * self.cfg["encoder_lr"]))

    def test_variable_way_and_no_episode_state_leakage(self):
        alfa = self.make(generator_init="default")
        before = baseline.snapshot(self.model, alfa)
        first = helpers.adapt(self.model, self.weights, self.x, self.y, self.cfg, 2, alfa)
        for ways in (2, 7, 20):
            x = torch.randn(ways * 2, 3, dtype=torch.double)
            y = torch.arange(ways).repeat(2)
            with torch.no_grad():
                fast = helpers.adapt(self.model, self.weights, x, y, self.cfg, ways, alfa)
                out, _ = helpers.query_loss(self.model, fast, x, y)
            self.assertEqual(out.shape, (ways * 2, ways))
        again = helpers.adapt(self.model, self.weights, self.x, self.y, self.cfg, 2, alfa)
        for a, b in zip(first, again, strict=True):
            torch.testing.assert_close(a, b)
        after = baseline.snapshot(self.model, alfa)
        for section in ("encoder", "alfa"):
            for key in before[section]:
                torch.testing.assert_close(before[section][key], after[section][key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in alfa.parameters()))

    def test_protocol_and_copied_backbone(self):
        old = json.loads((ROOT.parent / "fo_proto_maml/config.json").read_text())
        new = baseline.read_config()
        old["method"] = new["method"]
        old["alfa"] = new["alfa"]
        old["method_config"]["alfa"] = True
        self.assertEqual(new, old)
        for name in ("network.py", "api.py", "weight_names.py"):
            self.assertEqual((ROOT / name).read_bytes(), (ROOT.parent / "fo_proto_maml" / name).read_bytes())

    def test_outer_update_and_checkpoint_roundtrip(self):
        cfg = baseline.read_config()
        cfg["experiment_config"] = dict(train_iterations=2, validation_tasks=1, validate_every=2)
        x = self.x.float()
        task = SimpleNamespace(num_ways=2, support_set=(x, self.y, self.y),
                               query_set=(x + .2, self.y, self.y))
        generator = lambda count: iter([task] * count)
        with patch.object(baseline, "ResNet", Tiny), patch.object(baseline, "read_config", return_value=cfg):
            meta = baseline.MyMetaLearner(2, 2, SimpleNamespace(log=lambda *a, **kw: None))
            initial = [p.detach().clone() for p in meta.alfa.parameters()]
            learner = meta.meta_fit(generator, generator)
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, meta.alfa.parameters())))
            self.assertEqual({id(p) for group in meta.optimizer.param_groups for p in group["params"]},
                             {id(p) for p in meta.meta_parameters})
            self.assertTrue(all(not p.requires_grad for p in learner.alfa.parameters()))
            support = (x, self.y, self.y, 2, 3)
            expected = learner.fit(support).predict(x)
            with tempfile.TemporaryDirectory() as directory:
                learner.save(directory)
                restored = baseline.MyLearner()
                restored.load(directory)
                torch.testing.assert_close(torch.tensor(expected),
                                           torch.tensor(restored.fit(support).predict(x)))
                payload = torch.load(Path(directory) / "max-va.pth", weights_only=True)
                self.assertEqual(payload["method"], "fo-proto-alfa")
                self.assertEqual(payload["config"], cfg)
                self.assertEqual(payload["state"]["layout"], meta.alfa.layout())

    def test_real_encoder_layout_count_and_query_gradients(self):
        model = baseline.make_encoder(dict(num_classes=2, dev=torch.device("cpu"),
                                          num_blocks=18, pretrained=False))
        alfa = baseline.make_alfa(model, baseline.read_config())
        self.assertEqual(len(alfa.names), 60)  # 20 conv + 40 BN affine tensors
        self.assertEqual(alfa.count(), 3 * (120 * 120 + 120) + 2 * 5 * 60)  # 44,160
        x, y = torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 0, 1])
        fast = helpers.adapt(model, list(model.parameters()), x, y, self.cfg, 2, alfa)
        helpers.query_loss(model, fast, x + .1, y)[1].backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in list(model.parameters()) + list(alfa.parameters())))


if __name__ == "__main__":
    unittest.main()

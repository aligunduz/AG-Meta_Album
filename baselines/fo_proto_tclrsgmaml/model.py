"""Independent FO-Proto-TCLRSGMAML submission using the repository FOMAML protocol."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from api import MetaLearner, Learner, Predictor
from network import ResNet
from helpers_fo_proto_tclrsgmaml import adapt, adaptation_gamma, query_loss
from task_transport import TaskConditionedTransport
from metrics import log_metrics

SEED = 98
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)


def read_config():
    return gamma_defaults(json.loads(Path(__file__).with_name("config.json").read_text()))


def gamma_defaults(config):
    """Upgrade config only; keep checkpoint tensors and transport architecture intact."""
    config = copy.deepcopy(config)
    config["method_config"].setdefault("train_gamma", 1.0)
    config["method_config"].setdefault("eval_gamma", 2.0)
    return config


def validate_config(config):
    method = config["method_config"]
    adaptation_gamma(method, "train")
    adaptation_gamma(method, "validation")
    if config["method"] != "fo-proto-tclrsgmaml" or method["first_order"] is not True:
        raise ValueError("This baseline requires fo-proto-tclrsgmaml and first_order=true")
    for key in ("reset_classifier",):
        if method[key] is not False:
            raise ValueError(f"FO-Proto-TCLRSGMAML requires {key}=false")
    for key in ("gradient_transport", "low_rank_transport"):
        if method[key] is not config["lrsg"]["enabled"]:
            raise ValueError(f"{key} must match lrsg.enabled")
    if method["task_conditioned_gate"] is not config["task_conditioning"]["enabled"]:
        raise ValueError("task_conditioned_gate must match task_conditioning.enabled")
    if config["test_checkpoint"] != "max-va.pth":
        raise ValueError("Test must use max-va.pth")


def snapshot(encoder, transport):
    def cpu_state(module):
        return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    return dict(encoder=cpu_state(encoder), lrsg=cpu_state(transport),
                architecture=transport.architecture())


def make_encoder(args):
    model = ResNet(**args).to(args["dev"])
    # The inherited functional forward accepts a task-local W,b. No permanent
    # classifier is registered, optimized, or saved by this baseline.
    model.model["out"] = nn.Identity()
    return model


class MyMetaLearner(MetaLearner):
    def __init__(self, train_classes, total_classes, logger):
        super().__init__(train_classes, total_classes, logger)
        self.config = read_config()
        validate_config(self.config)
        self.params = self.config["method_config"]
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_args = dict(num_classes=train_classes or 1, dev=self.dev,
                               num_blocks=18, pretrained=False)
        self.meta_learner = make_encoder(self.model_args)
        self.weights = list(self.meta_learner.parameters())
        self.transport = TaskConditionedTransport(self.meta_learner, self.config)
        self.meta_parameters = self.weights + list(self.transport.parameters())
        self.logger = logger
        self.optimizer = torch.optim.Adam(self.meta_parameters, lr=self.params["outer_lr"])
        self.best_score = -float("inf")
        self.best_state = None
        # Optional, off by default: keep a snapshot at every validation step.
        # Snapshots consume no RNG, so training is identical with or without it.
        self.save_all_checkpoints = bool(
            self.config["experiment_config"].get("save_all_checkpoints", False))
        self.step_states = {}

    def meta_fit(self, meta_train_generator, meta_valid_generator):
        exp = self.config["experiment_config"]
        buffer = [torch.zeros_like(w) for w in self.meta_parameters]
        for i, task in enumerate(meta_train_generator(exp["train_iterations"])):
            self.meta_learner.train()
            self.transport.train()
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast = adapt(self.meta_learner, self.weights, support.to(self.dev),
                         labels.to(self.dev), self.params, task.num_ways, self.transport,
                         phase="train")
            out, loss = query_loss(self.meta_learner, fast, query.to(self.dev),
                                   targets.to(self.dev))
            loss.backward()
            # Preserve FOMAML's per-task clipping and SUM over the meta-batch.
            for j, w in enumerate(self.meta_parameters):
                grad = w.grad
                if grad is None:
                    raise RuntimeError("Outer parameter disconnected from query loss")
                if self.params["grad_clip"] is not None:
                    grad = grad.clamp(-self.params["grad_clip"], self.params["grad_clip"])
                buffer[j].add_(grad)
            self.optimizer.zero_grad(set_to_none=True)
            if (i + 1) % self.params["meta_batch_size"] == 0:
                for w, grad in zip(self.meta_parameters, buffer):
                    w.grad = grad
                self.optimizer.step()
                buffer = [torch.zeros_like(w) for w in self.meta_parameters]
                self.optimizer.zero_grad(set_to_none=True)
            self.log(task, out.detach().cpu().numpy(), loss.item())
            if (i + 1) % exp["validate_every"] == 0:
                log_metrics(self.logger, self.transport, i + 1)
                self.meta_valid(meta_valid_generator, step=i + 1)
        if self.transport._count:
            log_metrics(self.logger, self.transport, exp["train_iterations"])
        # Never silently label an unvalidated last snapshot as best-validation.
        if self.best_state is None:
            self.meta_valid(meta_valid_generator)
        return MyLearner(self.model_args, self.best_state, self.config, self.best_score,
                         step_states=self.step_states)

    @torch.no_grad()
    def meta_valid(self, generator, step=None):
        self.meta_learner.eval()
        self.transport.eval()
        correct = total = 0
        for task in generator(self.config["experiment_config"]["validation_tasks"]):
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast = adapt(self.meta_learner, self.weights, support.to(self.dev),
                         labels.to(self.dev), self.params, task.num_ways, self.transport,
                         phase="validation")
            out, _ = query_loss(self.meta_learner, fast, query.to(self.dev),
                                targets.to(self.dev))
            correct += (out.argmax(1).cpu() == targets.cpu()).sum().item()
            total += targets.numel()
            self.log(task, out.cpu().numpy(), meta_train=False)
        if not total:
            raise ValueError("Best-checkpoint selection requires validation episodes")
        score = correct / total
        state = None
        if score > self.best_score:
            self.best_score = score
            state = self.best_state = snapshot(self.meta_learner, self.transport)
        if self.save_all_checkpoints and step is not None:
            if state is None:
                state = snapshot(self.meta_learner, self.transport)
            self.step_states[step] = dict(state=state, validation_accuracy=score)


class MyLearner(Learner):
    def __init__(self, model_args=None, state=None, config=None, best_score=None,
                 step_states=None):
        super().__init__()
        self.model_args, self.state = model_args, state
        self.config, self.best_score = config, best_score
        # {step: {"state": snapshot, "validation_accuracy": float}}; empty unless
        # experiment_config.save_all_checkpoints is true during meta-training.
        self.step_states = dict(step_states or {})
        if state is not None:
            self._initialize()

    def _initialize(self):
        self.config = gamma_defaults(self.config)
        validate_config(self.config)
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_args = dict(self.model_args, dev=self.dev)
        self.learner = make_encoder(self.model_args)
        self.learner.load_state_dict(self.state["encoder"])
        self.transport = TaskConditionedTransport(self.learner, self.config)
        if self.transport.architecture() != self.state["architecture"]:
            raise ValueError("Checkpoint TCLRSG architecture mismatch")
        self.transport.load_state_dict(self.state["lrsg"], strict=True)
        self.transport.eval()
        self.learner.eval()

    def fit(self, support_set):
        support, labels, _, ways, _ = support_set
        fast = adapt(self.learner, list(self.learner.parameters()),
                     support.to(self.dev), labels.to(self.dev),
                     self.config["method_config"], ways, self.transport, phase="test")
        return MyPredictor(self.learner, fast, self.dev)

    def save(self, path_to_save):
        path = Path(path_to_save)
        if not path.is_dir():
            raise ValueError("Checkpoint directory must exist")
        torch.save(dict(format_version=1, method="fo-proto-tclrsgmaml",
                        config=self.config, model_args=dict(self.model_args, dev="cpu"),
                        state=self.state, best_validation_accuracy=self.best_score),
                   path / "max-va.pth")
        if self.step_states:
            self._save_step_checkpoints(path / "checkpoints")

    def _save_step_checkpoints(self, root):
        """Write checkpoints/step_XXXXX/max-va.pth, one per validation step.

        Each file has the same format as max-va.pth, so load() and the
        evaluation scripts read it unchanged. Its best_validation_accuracy
        field holds that step's own validation accuracy.
        """
        index = []
        best_step = max(self.step_states,
                        key=lambda s: (self.step_states[s]["validation_accuracy"], -s))
        for step in sorted(self.step_states):
            entry = self.step_states[step]
            folder = root / f"step_{step:05d}"
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(dict(format_version=1, method="fo-proto-tclrsgmaml",
                            config=self.config, model_args=dict(self.model_args, dev="cpu"),
                            state=entry["state"],
                            best_validation_accuracy=entry["validation_accuracy"],
                            step=step),
                       folder / "max-va.pth")
            index.append(dict(step=step, validation_accuracy=entry["validation_accuracy"],
                              selected_as_max_va=step == best_step,
                              path=f"step_{step:05d}/max-va.pth"))
        (root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    def load(self, path_to_load, *, eval_gamma=None):
        path = Path(path_to_load)
        checkpoint = path / "max-va.pth" if path.is_dir() else path
        if checkpoint.name != "max-va.pth":
            raise ValueError("Expected best-validation checkpoint max-va.pth")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["method"] != "fo-proto-tclrsgmaml" or data["format_version"] != 1:
            raise ValueError("Unsupported FO-Proto-TCLRSGMAML checkpoint")
        self.model_args, self.state = data["model_args"], data["state"]
        self.config = gamma_defaults(data["config"])
        # Evaluation policy belongs to this run, not the checkpoint's training
        # config. Only evaluation gamma overrides saved adaptation settings.
        self.config["method_config"]["eval_gamma"] = (
            read_config()["method_config"].get("eval_gamma", 2.0)
            if eval_gamma is None else eval_gamma)
        self.best_score = data["best_validation_accuracy"]
        self._initialize()


class MyPredictor(Predictor):
    def __init__(self, model, weights, dev):
        super().__init__()
        self.model, self.weights, self.dev = model, weights, dev

    @torch.no_grad()
    def predict(self, query_set):
        return self.model.forward_weights(query_set.to(self.dev), self.weights).softmax(1).cpu().numpy()

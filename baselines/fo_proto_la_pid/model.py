"""Independent FO-Proto-MAML + encoder-only LA-PID submission using the repository FOMAML protocol."""
import json
import os
import random
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from api import MetaLearner, Learner, Predictor
from network import ResNet
from helpers_fo_proto_la_pid import adapt, query_loss, require_finite
from la_pid import GainGenerator
from la_pid_metrics import log_metrics

SEED = 98
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)


def read_config():
    return json.loads(Path(__file__).with_name("config.json").read_text())


def validate_config(config):
    method = config["method_config"]
    if config["method"] != "fo-proto-la-pid" or method["first_order"] is not True:
        raise ValueError("This baseline requires fo-proto-la-pid and first_order=true")
    if method["la_pid"] is not True:
        raise ValueError("LA-PID encoder updates must be enabled")
    for key in ("gradient_transport", "task_conditioned_gate", "low_rank_transport",
                "reset_classifier"):
        if method[key] is not False:
            raise ValueError(f"FO-Proto-MAML + LA-PID requires {key}=false")
    if config["test_checkpoint"] != "max-va.pth":
        raise ValueError("Test must use max-va.pth")


def make_encoder(args):
    model = ResNet(**args).to(args["dev"])
    # The inherited functional forward accepts a task-local W,b. No permanent
    # classifier is registered, optimized, or saved by this baseline.
    model.model["out"] = nn.Identity()
    return model


def make_pid(encoder, config):
    method = config["method_config"]
    return GainGenerator(encoder, method["inner_steps"], method["encoder_lr"],
                         config["la_pid"])


def snapshot(encoder, pid):
    def cpu_state(module):
        return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    return dict(encoder=cpu_state(encoder), la_pid=cpu_state(pid), layout=pid.layout())


def checkpoint_directory(logger):
    """Resolve the runner's model folder without modifying shared ingestion."""
    if getattr(logger, "model_dir", None) is not None:
        return Path(logger.model_dir)
    if getattr(logger, "logs_dir", None) is not None:
        logs = Path(logger.logs_dir)
        # The native runner creates sibling logs/ and model/ directories.
        return (logs.parent if logs.name == "logs" else logs) / "model"
    warnings.warn("Logger has no output path. Validation snapshots are in memory only.",
                  RuntimeWarning, stacklevel=2)
    return None


def save_best(directory, model_args, state, config, score):
    """Publish a complete evaluation checkpoint without rebuilding or reseeding a model."""
    payload = dict(format_version=2, method="fo-proto-la-pid", config=config,
                   model_args=dict(model_args, dev="cpu"), state=state,
                   best_validation_accuracy=score)
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the temporary file on the destination filesystem. Close it before
    # replacing the previous checkpoint so the same code works on Windows.
    temporary = tempfile.NamedTemporaryFile(dir=directory, prefix=".max-va-",
                                            suffix=".tmp", delete=False)
    try:
        with temporary as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary.name, directory / "max-va.pth")
    finally:
        Path(temporary.name).unlink(missing_ok=True)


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
        self.pid = make_pid(self.meta_learner, self.config)
        self.meta_parameters = self.weights + list(self.pid.parameters())
        print(f"LA-PID additional trainable parameters: {self.pid.count():,}")
        self.logger = logger
        self.checkpoint_dir = checkpoint_directory(logger)
        self.train_log_every = self.config["la_pid"].get("train_log_every", 0)
        if type(self.train_log_every) is not int or self.train_log_every < 0:
            raise ValueError("train_log_every must be a nonnegative integer")
        self.optimizer = torch.optim.Adam(self.meta_parameters, lr=self.params["outer_lr"])
        self.best_score = -float("inf")
        self.best_state = None

    def meta_fit(self, meta_train_generator, meta_valid_generator):
        exp = self.config["experiment_config"]
        buffer = [torch.zeros_like(w) for w in self.meta_parameters]
        for i, task in enumerate(meta_train_generator(exp["train_iterations"])):
            self.meta_learner.train()
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            sample = self.train_log_every and (i == 0 or (i + 1) % self.train_log_every == 0)
            train_records = [] if sample else None
            fast = adapt(self.meta_learner, self.weights, support.to(self.dev),
                         labels.to(self.dev), self.params, task.num_ways, self.pid,
                         record=train_records)
            out, loss = query_loss(self.meta_learner, fast, query.to(self.dev),
                                   targets.to(self.dev))
            loss.backward()
            require_finite("outer gradients",
                           [p.grad for p in self.meta_parameters if p.grad is not None])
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
                require_finite("outer parameters", self.meta_parameters)
                buffer = [torch.zeros_like(w) for w in self.meta_parameters]
                self.optimizer.zero_grad(set_to_none=True)
            if train_records is not None:
                log_metrics(self.logger, i + 1, train_records, self.pid, training=True)
            self.log(task, out.detach().cpu().numpy(), loss.item())
            if (i + 1) % exp["validate_every"] == 0:
                records = self.meta_valid(meta_valid_generator)
                log_metrics(self.logger, i + 1, records, self.pid)
        # Never silently label an unvalidated last snapshot as best-validation.
        if self.best_state is None:
            records = self.meta_valid(meta_valid_generator)
            log_metrics(self.logger, exp["train_iterations"], records, self.pid)
        return MyLearner(self.model_args, self.best_state, self.config, self.best_score)

    @torch.no_grad()
    def meta_valid(self, generator):
        self.meta_learner.eval()
        correct = total = 0
        records = []
        for task in generator(self.config["experiment_config"]["validation_tasks"]):
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast = adapt(self.meta_learner, self.weights, support.to(self.dev),
                         labels.to(self.dev), self.params, task.num_ways, self.pid,
                         record=records)
            out, _ = query_loss(self.meta_learner, fast, query.to(self.dev),
                                targets.to(self.dev))
            correct += (out.argmax(1).cpu() == targets.cpu()).sum().item()
            total += targets.numel()
            self.log(task, out.cpu().numpy(), meta_train=False)
        if not total:
            raise ValueError("Best-checkpoint selection requires validation episodes")
        score = correct / total
        if score > self.best_score:
            state = snapshot(self.meta_learner, self.pid)
            if self.checkpoint_dir is not None:
                save_best(self.checkpoint_dir, self.model_args, state, self.config, score)
            self.best_state = state
            self.best_score = score
        return records


class MyLearner(Learner):
    def __init__(self, model_args=None, state=None, config=None, best_score=None):
        super().__init__()
        self.model_args, self.state = model_args, state
        self.config, self.best_score = config, best_score
        if state is not None:
            self._initialize()

    def _initialize(self, *, legacy=False):
        validate_config(self.config)
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_args = dict(self.model_args, dev=self.dev)
        self.learner = make_encoder(self.model_args)
        self.learner.load_state_dict(self.state["encoder"])
        self.pid = make_pid(self.learner, self.config)
        layout = self.pid.layout()
        if legacy:
            # v1 stored the raw linear outputs and had no gain-mode metadata.
            for field in ("gain_mode", "relative_span", "initial_gains"):
                self.state["layout"].setdefault(field, layout[field])
        if layout != self.state["layout"]:
            raise ValueError("Checkpoint encoder/LA-PID layout mismatch")
        self.pid.load_state_dict(self.state["la_pid"], strict=True)
        require_finite("loaded parameters", [*self.learner.parameters(), *self.pid.parameters()])
        self.pid.requires_grad_(False)
        self.pid.eval()
        self.learner.eval()

    @torch.no_grad()
    def fit(self, support_set):
        support, labels, _, ways, _ = support_set
        fast = adapt(self.learner, list(self.learner.parameters()),
                     support.to(self.dev), labels.to(self.dev),
                     self.config["method_config"], ways, self.pid)
        return MyPredictor(self.learner, fast, self.dev)

    def save(self, path_to_save):
        path = Path(path_to_save)
        if not path.is_dir():
            raise ValueError("Checkpoint directory must exist")
        save_best(path, self.model_args, self.state, self.config, self.best_score)

    def load(self, path_to_load):
        path = Path(path_to_load)
        checkpoint = path / "max-va.pth" if path.is_dir() else path
        if checkpoint.name != "max-va.pth":
            raise ValueError("Expected best-validation checkpoint max-va.pth")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["method"] != "fo-proto-la-pid" or data["format_version"] not in (1, 2):
            raise ValueError("Unsupported FO-Proto-MAML + LA-PID checkpoint")
        self.model_args, self.state = data["model_args"], data["state"]
        self.config = data["config"]
        self.best_score = data["best_validation_accuracy"]
        legacy = data["format_version"] == 1
        if legacy:
            self.config["la_pid"]["gain_mode"] = "absolute"
        self._initialize(legacy=legacy)


class MyPredictor(Predictor):
    def __init__(self, model, weights, dev):
        super().__init__()
        self.model, self.weights, self.dev = model, weights, dev

    @torch.no_grad()
    def predict(self, query_set):
        logits = self.model.forward_weights(query_set.to(self.dev), self.weights)
        require_finite("test logits", [logits])
        return logits.softmax(1).cpu().numpy()

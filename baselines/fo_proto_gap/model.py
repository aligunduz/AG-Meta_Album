"""Independent FO-Proto-MAML + GAP (Kang et al., CVPR 2023) submission.

Uses the repository FOMAML protocol unchanged: ResNet-18, model seed 98,
first-order Proto-MAML head, clipping at 10, Adam, summed meta-batches of
two, best-validation checkpoint max-va.pth.
"""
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
from helpers_fo_proto_gap import adapt, query_loss, require_finite
from gap import GAPPreconditioner
from gap_metrics import log_metrics, log_event

SEED = 98
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

METHOD = "fo-proto-gap"
FORMAT_VERSION = 1


def read_config():
    return json.loads(Path(__file__).with_name("config.json").read_text())


def validate_config(config):
    method = config["method_config"]
    if config["method"] != METHOD or method["first_order"] is not True:
        raise ValueError("This baseline requires fo-proto-gap and first_order=true")
    if method["gap"] is not True:
        raise ValueError("GAP encoder updates must be enabled")
    for key in ("gradient_transport", "task_conditioned_gate", "low_rank_transport",
                "reset_classifier"):
        if method[key] is not False:
            raise ValueError(f"FO-Proto-MAML + GAP requires {key}=false")
    if config["test_checkpoint"] != "max-va.pth":
        raise ValueError("Test must use max-va.pth")
    if config["gap"]["on_nonfinite"] not in ("return_best", "raise"):
        raise ValueError("gap.on_nonfinite must be 'return_best' or 'raise'")


def make_encoder(args):
    model = ResNet(**args).to(args["dev"])
    # The inherited functional forward accepts a task-local W,b. No permanent
    # classifier is registered, optimized, or saved by this baseline.
    model.model["out"] = nn.Identity()
    return model


def make_gap(encoder, config):
    method = config["method_config"]
    return GAPPreconditioner(encoder, method["inner_steps"], method["encoder_lr"], config["gap"])


def snapshot(encoder, gap):
    def cpu_state(module):
        return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    return dict(encoder=cpu_state(encoder), gap=cpu_state(gap), layout=gap.layout())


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
    """Atomically publish a complete evaluation checkpoint."""
    payload = dict(format_version=FORMAT_VERSION, method=METHOD, config=config,
                   model_args=dict(model_args, dev="cpu"), state=state,
                   best_validation_accuracy=score)
    directory.mkdir(parents=True, exist_ok=True)
    # Same filesystem as the target; closed before replace so it works on Windows.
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
        self.gap = make_gap(self.meta_learner, self.config)
        self.gap_parameters = list(self.gap.parameters())
        self.meta_parameters = self.weights + self.gap_parameters
        print(f"GAP additional trainable parameters: {self.gap.count():,}")
        self.logger = logger
        self.checkpoint_dir = checkpoint_directory(logger)
        self.train_log_every = self.config["gap"].get("train_log_every", 0)
        if type(self.train_log_every) is not int or self.train_log_every < 0:
            raise ValueError("train_log_every must be a nonnegative integer")
        # Paper Eqs. (10)-(11): separate outer rates beta_1 (theta) and beta_2 (M).
        self.optimizer = torch.optim.Adam([
            dict(params=self.weights, lr=self.params["outer_lr"]),
            dict(params=self.gap_parameters, lr=self.config["gap"]["preconditioner_lr"]),
        ])
        self.best_score = -float("inf")
        self.best_state = None
        self.aborted = None

    def _abort(self, iteration, error):
        """Stop on a nonfinite value, keeping the best checkpoint already on disk."""
        if self.config["gap"]["on_nonfinite"] == "raise" or self.best_state is None:
            raise error
        self.aborted = dict(event="nonfinite_abort", iteration=iteration, error=str(error),
                            best_validation_accuracy=self.best_score)
        warnings.warn(f"GAP training stopped at task {iteration}: {error}. "
                      "Testing the best-validation checkpoint.", RuntimeWarning, stacklevel=2)
        log_event(self.logger, {"gap/nonfinite_abort_iteration": iteration,
                                "gap/abort_best_validation_accuracy": self.best_score,
                                "gap/abort_error": str(error)})

    def meta_fit(self, meta_train_generator, meta_valid_generator):
        exp = self.config["experiment_config"]
        buffer = [torch.zeros_like(w) for w in self.meta_parameters]
        i = -1
        try:
            for i, task in enumerate(meta_train_generator(exp["train_iterations"])):
                self.meta_learner.train()
                support, labels, _ = task.support_set
                query, targets, _ = task.query_set
                sample = self.train_log_every and (i == 0 or (i + 1) % self.train_log_every == 0)
                train_records = [] if sample else None
                fast = adapt(self.meta_learner, self.weights, support.to(self.dev),
                             labels.to(self.dev), self.params, task.num_ways, self.gap,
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
                    log_metrics(self.logger, i + 1, train_records, self.gap, training=True)
                self.log(task, out.detach().cpu().numpy(), loss.item())
                if (i + 1) % exp["validate_every"] == 0:
                    records = self.meta_valid(meta_valid_generator)
                    log_metrics(self.logger, i + 1, records, self.gap)
        except FloatingPointError as error:
            self._abort(i + 1, error)
            return MyLearner(self.model_args, self.best_state, self.config, self.best_score)
        # Never silently label an unvalidated last snapshot as best-validation.
        if self.best_state is None:
            records = self.meta_valid(meta_valid_generator)
            log_metrics(self.logger, exp["train_iterations"], records, self.gap)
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
                         labels.to(self.dev), self.params, task.num_ways, self.gap,
                         record=records)
            out, _ = query_loss(self.meta_learner, fast, query.to(self.dev),
                                targets.to(self.dev))
            correct += (out.argmax(1).cpu() == targets.cpu()).sum().item()
            total += targets.numel()
            self.log(task, out.cpu().numpy(), meta_train=False)
        if not total:
            raise ValueError("Best-checkpoint selection requires validation episodes")
        score = correct / total
        # Strict improvement keeps the earliest tie, as in FO-Proto-MAML.
        if score > self.best_score:
            state = snapshot(self.meta_learner, self.gap)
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

    def _initialize(self):
        validate_config(self.config)
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_args = dict(self.model_args, dev=self.dev)
        self.learner = make_encoder(self.model_args)
        self.learner.load_state_dict(self.state["encoder"])
        self.gap = make_gap(self.learner, self.config)
        if self.gap.layout() != self.state["layout"]:
            raise ValueError("Checkpoint encoder/GAP layout mismatch")
        self.gap.load_state_dict(self.state["gap"], strict=True)
        require_finite("loaded parameters", [*self.learner.parameters(), *self.gap.parameters()])
        self.gap.requires_grad_(False)
        self.learner.eval()

    @torch.no_grad()
    def fit(self, support_set):
        support, labels, _, ways, _ = support_set
        fast = adapt(self.learner, list(self.learner.parameters()),
                     support.to(self.dev), labels.to(self.dev),
                     self.config["method_config"], ways, self.gap)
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
        if data["method"] != METHOD or data["format_version"] != FORMAT_VERSION:
            raise ValueError("Unsupported FO-Proto-MAML + GAP checkpoint")
        self.model_args, self.state = data["model_args"], data["state"]
        self.config = data["config"]
        self.best_score = data["best_validation_accuracy"]
        self._initialize()


class MyPredictor(Predictor):
    def __init__(self, model, weights, dev):
        super().__init__()
        self.model, self.weights, self.dev = model, weights, dev

    @torch.no_grad()
    def predict(self, query_set):
        logits = self.model.forward_weights(query_set.to(self.dev), self.weights)
        require_finite("test logits", [logits])
        return logits.softmax(1).cpu().numpy()

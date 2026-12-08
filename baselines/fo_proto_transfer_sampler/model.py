"""FO-Proto-MAML with a practice-target episode sampler (transfer-sampler pilot).

Same network, functional Proto-MAML adaptation, hyperparameters, validation
rule and test-time adaptation as baselines/fo_proto_maml. Two changes, both in
meta_fit:

1. The fold's six training domains take turns as the practice target
   (sampler.PracticeSchedule). While a domain is the target, its episodes are
   set aside and do not enter the outer loss.
2. Each training episode's clipped per-task gradient is multiplied by its
   dataset weight before the meta-batch sum. With sampler "random" every
   weight is 1, so the update is FO-Proto-MAML's.

train_iterations counts training episodes (episodes in the outer loss), as in
FO-Proto-MAML; meta-batching and validate_every count the same episodes.
Set-aside episodes are drawn from the same generator on top of the budget.
config "fold" must equal FOLD in the notebook's DATA cell; a training or
validation episode from a dataset outside that fold stops the run.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from api import MetaLearner, Learner, Predictor
from network import ResNet
from helpers_fo_proto_maml import adapt, query_loss
from domain_folds import FOLDS, dataset_to_domain, fold_domains, fold_split
from sampler import (SAMPLERS_READY, PracticeSchedule, SamplerRecord,
                     make_sampler)

METHOD = "fo-proto-transfer-sampler"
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
    if config["method"] != METHOD or method["first_order"] is not True:
        raise ValueError(f"This baseline requires {METHOD} and first_order=true")
    for key in ("gradient_transport", "task_conditioned_gate", "low_rank_transport",
                "reset_classifier"):
        if method[key] is not False:
            raise ValueError(f"FO-Proto-MAML requires {key}=false")
    if config["test_checkpoint"] != "max-va.pth":
        raise ValueError("Test must use max-va.pth")
    if config.get("fold") not in FOLDS:
        raise ValueError("config 'fold' must be 1-5 and equal FOLD in the DATA cell")
    if config.get("sampler") not in SAMPLERS_READY:
        raise ValueError(f"config 'sampler' must be one of {SAMPLERS_READY}")
    sampler_config = config["sampler_config"]
    for key in ("practice_interval", "max_draw_factor"):
        value = sampler_config[key]
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"sampler_config.{key} must be a positive integer")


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
        self.optimizer = torch.optim.Adam(self.weights, lr=self.params["outer_lr"])
        self.best_score = -float("inf")
        self.best_state = None

        fold = self.config["fold"]
        split = fold_split(fold)
        self.train_datasets = set(split["meta-train"])
        self.valid_datasets = set(split["meta-validation"])
        self.domain_of = dataset_to_domain()
        sampler_config = self.config["sampler_config"]
        self.schedule = PracticeSchedule(fold_domains(fold)["train"],
                                         sampler_config["practice_interval"],
                                         sampler_config["schedule_seed"])
        self.sampler = make_sampler(self.config["sampler"], self.train_datasets,
                                    sampler_config)
        self.record = SamplerRecord(self.config["sampler"],
                                    sampler_config["practice_interval"])

    def _check_dataset(self, name, allowed, role):
        if name not in allowed:
            raise ValueError(
                f"{role} episode from {name}, which is not a {role} dataset of "
                f"fold {self.config['fold']}: set config 'fold' to the DATA "
                "cell's FOLD")

    def meta_fit(self, meta_train_generator, meta_valid_generator):
        exp = self.config["experiment_config"]
        budget = exp["train_iterations"]
        max_draws = budget * self.config["sampler_config"]["max_draw_factor"]
        buffer = [torch.zeros_like(w) for w in self.weights]
        trained = 0
        current_round = None
        for task in meta_train_generator(max_draws):
            self._check_dataset(task.dataset, self.train_datasets, "meta-train")
            round_index = self.schedule.round_at(trained)
            practice = self.schedule.domain_at(trained)
            if round_index != current_round:
                current_round = round_index
                print(f"[sampler] round {round_index}: practice target = "
                      f"{practice}", flush=True)
            if self.domain_of[task.dataset] == practice:
                self.record.add_set_aside(round_index, practice, task.dataset)
                self.sampler.observe_practice(task)
                continue

            weight = self.sampler.weight(task.dataset, trained)
            self.meta_learner.train()
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast = adapt(self.meta_learner, self.weights, support.to(self.dev),
                         labels.to(self.dev), self.params, task.num_ways)
            out, loss = query_loss(self.meta_learner, fast, query.to(self.dev),
                                   targets.to(self.dev))
            loss.backward()
            # FOMAML's per-task clipping, then the episode weight, then a SUM
            # over the meta-batch. Weight 1 reproduces FO-Proto-MAML exactly.
            for j, w in enumerate(self.weights):
                grad = w.grad
                if self.params["grad_clip"] is not None:
                    grad = grad.clamp(-self.params["grad_clip"], self.params["grad_clip"])
                buffer[j].add_(grad, alpha=weight)
            self.optimizer.zero_grad(set_to_none=True)
            trained += 1
            self.record.add_used(round_index, practice, task.dataset, weight)
            if trained % self.params["meta_batch_size"] == 0:
                for w, grad in zip(self.weights, buffer):
                    w.grad = grad
                self.optimizer.step()
                buffer = [torch.zeros_like(w) for w in self.weights]
                self.optimizer.zero_grad(set_to_none=True)
            self.log(task, out.detach().cpu().numpy(), loss.item())
            if trained % exp["validate_every"] == 0:
                self.meta_valid(meta_valid_generator)
            if trained == budget:
                break
        if trained < budget:
            raise RuntimeError(
                f"Training stream ended after {trained} of {budget} training "
                "episodes; raise sampler_config.max_draw_factor")
        # Never silently label an unvalidated last snapshot as best-validation.
        if self.best_state is None:
            self.meta_valid(meta_valid_generator)
        return MyLearner(self.model_args, self.best_state, self.config,
                         self.best_score, self.record.as_dict())

    @torch.no_grad()
    def meta_valid(self, generator):
        self.meta_learner.eval()
        correct = total = 0
        for task in generator(self.config["experiment_config"]["validation_tasks"]):
            self._check_dataset(task.dataset, self.valid_datasets, "meta-validation")
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast = adapt(self.meta_learner, self.weights, support.to(self.dev),
                         labels.to(self.dev), self.params, task.num_ways)
            out, _ = query_loss(self.meta_learner, fast, query.to(self.dev),
                                targets.to(self.dev))
            correct += (out.argmax(1).cpu() == targets.cpu()).sum().item()
            total += targets.numel()
            self.log(task, out.cpu().numpy(), meta_train=False)
        if not total:
            raise ValueError("Best-checkpoint selection requires validation episodes")
        score = correct / total
        if score > self.best_score:
            self.best_score = score
            self.best_state = {k: v.detach().cpu().clone()
                               for k, v in self.meta_learner.state_dict().items()}


class MyLearner(Learner):
    def __init__(self, model_args=None, state=None, config=None, best_score=None,
                 sampler_record=None):
        super().__init__()
        self.model_args, self.state = model_args, state
        self.config, self.best_score = config, best_score
        self.sampler_record = sampler_record
        if state is not None:
            self._initialize()

    def _initialize(self):
        validate_config(self.config)
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_args = dict(self.model_args, dev=self.dev)
        self.learner = make_encoder(self.model_args)
        self.learner.load_state_dict(self.state)
        self.learner.eval()

    def fit(self, support_set):
        support, labels, _, ways, _ = support_set
        fast = adapt(self.learner, list(self.learner.parameters()),
                     support.to(self.dev), labels.to(self.dev),
                     self.config["method_config"], ways)
        return MyPredictor(self.learner, fast, self.dev)

    def save(self, path_to_save):
        path = Path(path_to_save)
        if not path.is_dir():
            raise ValueError("Checkpoint directory must exist")
        torch.save(dict(format_version=1, method=METHOD,
                        config=self.config, model_args=dict(self.model_args, dev="cpu"),
                        state=self.state, best_validation_accuracy=self.best_score),
                   path / "max-va.pth")
        if self.sampler_record is not None:
            (path / "sampler_log.json").write_text(
                json.dumps(self.sampler_record, indent=2))

    def load(self, path_to_load):
        path = Path(path_to_load)
        checkpoint = path / "max-va.pth" if path.is_dir() else path
        if checkpoint.name != "max-va.pth":
            raise ValueError("Expected best-validation checkpoint max-va.pth")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["method"] != METHOD or data["format_version"] != 1:
            raise ValueError(f"Unsupported checkpoint: expected {METHOD}")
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
        return self.model.forward_weights(query_set.to(self.dev), self.weights).softmax(1).cpu().numpy()

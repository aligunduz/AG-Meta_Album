"""FO-Proto-TCLRSGMAML with a learned familiarity rule for gamma.

Ordinary tasks train the encoder, U, V, the gates and GateNet exactly as in
fo_proto_tclrsgmaml. Practice pairs train only the three numbers of the gamma rule.
The same rule is used in training, validation and test.
"""
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from api import MetaLearner, Learner, Predictor
from familiarity import Familiarity
from helpers_familiarity import adapt, query_loss
from metrics import log_metrics
from network import ResNet
from practice import GROUPS, datasets_of, practice_streams
from task_transport import TaskConditionedTransport

METHOD = "fo-proto-tclrsgmaml-familiarity"
REPORT_EVERY = 1000  # ordinary tasks between two gamma reports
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
    method, rule = config["method_config"], config["familiarity"]
    if config["method"] != METHOD or method["first_order"] is not True:
        raise ValueError(f"This baseline requires {METHOD} and first_order=true")
    if method["reset_classifier"] is not False:
        raise ValueError("FO-Proto-TCLRSGMAML requires reset_classifier=false")
    for key in ("gradient_transport", "low_rank_transport"):
        if method[key] is not True or config["lrsg"]["enabled"] is not True:
            raise ValueError(f"The gamma rule scales the low-rank correction; {key} must be on")
    if method["task_conditioned_gate"] is not config["task_conditioning"]["enabled"]:
        raise ValueError("task_conditioned_gate must match task_conditioning.enabled")
    if config["test_checkpoint"] != "max-va.pth":
        raise ValueError("Test must use max-va.pth")
    if "train_gamma" in method or "eval_gamma" in method:
        raise ValueError("gamma comes from the familiarity rule; remove train_gamma/eval_gamma")
    if type(rule["practice_every"]) is not int or rule["practice_every"] < 1:
        raise ValueError("familiarity.practice_every must be a positive integer")
    if type(rule["practice_start"]) is not int or rule["practice_start"] < 1:
        raise ValueError("familiarity.practice_start must be a positive integer")


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def snapshot(encoder, transport, familiarity):
    return dict(encoder=cpu_state(encoder), lrsg=cpu_state(transport),
                familiarity=cpu_state(familiarity), architecture=transport.architecture(),
                training_datasets=list(familiarity.names))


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
        self.rule_params = self.config["familiarity"]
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
        self.history = []

    # ---- ordinary tasks: everything except w ----

    def meta_fit(self, meta_train_generator, meta_valid_generator):
        train_sets = datasets_of(meta_train_generator)
        valid_sets = datasets_of(meta_valid_generator)
        self.familiarity = Familiarity([d.name for d in train_sets],
                                       self.meta_learner.in_features,
                                       self.rule_params).to(self.dev)
        self.rule_optimizer = torch.optim.Adam(self.familiarity.parameters(),
                                               lr=self.rule_params["practice_lr"])
        self.practice = practice_streams(train_sets, valid_sets)
        self.reset_report()
        print(f"Gamma rule: {len(train_sets)} training datasets; practice on new tasks from "
              f"{[d.name for d in valid_sets]}, one pair per {self.rule_params['practice_every']} "
              f"tasks from task {self.rule_params['practice_start']}", flush=True)

        exp = self.config["experiment_config"]
        buffer = [torch.zeros_like(w) for w in self.meta_parameters]
        for i, task in enumerate(meta_train_generator(exp["train_iterations"])):
            self.meta_learner.train()
            self.transport.train()
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast, info = adapt(self.meta_learner, self.weights, support.to(self.dev),
                               labels.to(self.dev), self.params, task.num_ways,
                               self.transport, self.familiarity)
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
            self.familiarity.observe(task.dataset, info["embedding"], info["support_loss"],
                                     info["gamma"])
            self.report["training"].append(info["gamma"].item())
            if (i + 1 >= self.rule_params["practice_start"]
                    and (i + 1) % self.rule_params["practice_every"] == 0):
                self.practice_step()
            self.log(task, out.detach().cpu().numpy(), loss.item())
            if (i + 1) % REPORT_EVERY == 0:
                self.report_gamma(i + 1)
            if (i + 1) % exp["validate_every"] == 0:
                log_metrics(self.logger, self.transport, i + 1)
                self.meta_valid(meta_valid_generator)
        if self.transport._count:
            log_metrics(self.logger, self.transport, exp["train_iterations"])
        # Never silently label an unvalidated last snapshot as best-validation.
        if self.best_state is None:
            self.meta_valid(meta_valid_generator)
        return MyLearner(self.model_args, self.best_state, self.config, self.best_score,
                         self.history)

    # ---- practice pairs: only w ----

    def practice_step(self):
        """One familiar and one new task. Loss / log(ways), so 2-way and 20-way tasks
        count alike. The gradient reaches w only; nothing else is updated."""
        self.transport.eval()  # keep practice tasks out of the transport statistics
        parameters = list(self.familiarity.parameters())
        total = [torch.zeros_like(p) for p in parameters]
        for group in GROUPS:
            task = next(self.practice[group])
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast, info = adapt(self.meta_learner, self.weights, support.to(self.dev),
                               labels.to(self.dev), self.params, task.num_ways,
                               self.transport, self.familiarity, learn_gamma=True)
            _, loss = query_loss(self.meta_learner, fast, query.to(self.dev),
                                 targets.to(self.dev))
            grads = torch.autograd.grad(loss / math.log(task.num_ways), parameters)
            norm = torch.sqrt(sum(g.square().sum() for g in grads))
            self.report[group].append(info["gamma"].item())
            if not torch.isfinite(norm):
                self.report["skipped"] += 1
                continue
            scale = min(1.0, self.rule_params["practice_grad_clip"] / max(norm.item(), 1e-12))
            for t, g in zip(total, grads):
                t.add_(g, alpha=scale)
        for parameter, grad in zip(parameters, total):
            parameter.grad = grad
        self.rule_optimizer.step()
        self.rule_optimizer.zero_grad(set_to_none=True)
        self.transport.train()

    def reset_report(self):
        self.report = dict(training=[], familiar=[], new=[], skipped=0)

    def report_gamma(self, iteration):
        record = dict(iteration=iteration, **self.familiarity.rule())
        for group in ("training",) + GROUPS:
            values = self.report[group]
            record[f"gamma_{group}"] = float(np.median(values)) if values else None
        record["practice_skipped"] = self.report["skipped"]
        familiar, new = record["gamma_familiar"], record["gamma_new"]
        record["new_over_familiar"] = new / familiar if new and familiar else None
        self.history.append(record)
        show = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"[gamma rule] task {iteration}: median gamma on training tasks "
              f"{show(record['gamma_training'])}, practice familiar "
              f"{show(record['gamma_familiar'])}, practice new {show(record['gamma_new'])}; "
              f"NEW / FAMILIAR = {show(record['new_over_familiar'])}; "
              f"w = ({record['w_distance']:+.2f}, {record['w_cosine_distance']:+.2f}, "
              f"{record['w_support_loss']:+.2f})", flush=True)
        if getattr(self.logger, "logs_dir", None) is not None:
            with (Path(self.logger.logs_dir) / "gamma_rule.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        self.reset_report()

    @torch.no_grad()
    def meta_valid(self, generator):
        self.meta_learner.eval()
        self.transport.eval()
        correct = total = 0
        for task in generator(self.config["experiment_config"]["validation_tasks"]):
            support, labels, _ = task.support_set
            query, targets, _ = task.query_set
            fast, _ = adapt(self.meta_learner, self.weights, support.to(self.dev),
                            labels.to(self.dev), self.params, task.num_ways,
                            self.transport, self.familiarity)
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
            self.best_state = snapshot(self.meta_learner, self.transport, self.familiarity)


class MyLearner(Learner):
    def __init__(self, model_args=None, state=None, config=None, best_score=None, history=None):
        super().__init__()
        self.model_args, self.state = model_args, state
        self.config, self.best_score = config, best_score
        self.history = list(history or [])
        self.fixed_gamma = None  # None = the learned rule
        if state is not None:
            self._initialize()

    def _initialize(self):
        self.config = copy.deepcopy(self.config)
        validate_config(self.config)
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_args = dict(self.model_args, dev=self.dev)
        self.learner = make_encoder(self.model_args)
        self.learner.load_state_dict(self.state["encoder"])
        self.transport = TaskConditionedTransport(self.learner, self.config)
        if self.transport.architecture() != self.state["architecture"]:
            raise ValueError("Checkpoint TCLRSG architecture mismatch")
        self.transport.load_state_dict(self.state["lrsg"], strict=True)
        self.familiarity = Familiarity(self.state["training_datasets"], self.learner.in_features,
                                       self.config["familiarity"]).to(self.dev)
        self.familiarity.load_state_dict(self.state["familiarity"], strict=True)
        for module in (self.learner, self.transport, self.familiarity):
            module.eval()

    def fit(self, support_set):
        support, labels, _, ways, _ = support_set
        fast, self.last_info = adapt(
            self.learner, list(self.learner.parameters()), support.to(self.dev),
            labels.to(self.dev), self.config["method_config"], ways, self.transport,
            self.familiarity, fixed_gamma=self.fixed_gamma)
        return MyPredictor(self.learner, fast, self.dev)

    def save(self, path_to_save):
        path = Path(path_to_save)
        if not path.is_dir():
            raise ValueError("Checkpoint directory must exist")
        torch.save(dict(format_version=1, method=METHOD, config=self.config,
                        model_args=dict(self.model_args, dev="cpu"), state=self.state,
                        best_validation_accuracy=self.best_score, gamma_history=self.history),
                   path / "max-va.pth")

    def load(self, path_to_load, *, fixed_gamma=None):
        path = Path(path_to_load)
        checkpoint = path / "max-va.pth" if path.is_dir() else path
        if checkpoint.name != "max-va.pth":
            raise ValueError("Expected best-validation checkpoint max-va.pth")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["method"] != METHOD or data["format_version"] != 1:
            raise ValueError(f"Unsupported checkpoint; expected {METHOD}")
        self.model_args, self.state = data["model_args"], data["state"]
        self.config, self.best_score = data["config"], data["best_validation_accuracy"]
        self.history, self.fixed_gamma = data["gamma_history"], fixed_gamma
        self._initialize()


class MyPredictor(Predictor):
    def __init__(self, model, weights, dev):
        super().__init__()
        self.model, self.weights, self.dev = model, weights, dev

    @torch.no_grad()
    def predict(self, query_set):
        return self.model.forward_weights(query_set.to(self.dev), self.weights).softmax(1).cpu().numpy()

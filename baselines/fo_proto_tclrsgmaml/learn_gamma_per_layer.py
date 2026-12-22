#!/usr/bin/env python3
r"""Learn one gamma per convolution layer from datasets that never trained U and V.

    G~_l = [ sigmoid(a_l) I + (1 + kappa_l) U_l diag(1 + delta) V_l^T ] G_l
    gamma_l = 1 + kappa_l

The LR-only-TC checkpoint is frozen: the encoder, U, V, the scalar gates and
GateNet never change. Only the gammas are learned, by gradient descent on the
query loss of any-way any-shot tasks from the meta-validation datasets, which did
not train U and V. Meta-test datasets are never loaded.

Put this file beside eval_beta_sweep.py in baselines/fo_proto_tclrsgmaml and run
from the AG-Meta_Album repository root:

    python baselines/fo_proto_tclrsgmaml/learn_gamma_per_layer.py \
        --checkpoint /path/to/seed93/model/max-va.pth \
        --run_metadata /path/to/seed93/run_metadata.json \
        --input_data_dir /content/meta_album_final --seed 93 \
        --reference_csv /path/to/gamma_familiarity_any_seed93.csv \
        --out_csv /content/gamma_per_layer_seed93.csv

Two versions are learned on the same tasks:

    shared   one gamma for all layers             gamma_l = exp(s)
    layer    one gamma per convolution layer      gamma_l = exp(s + u_l)

Both start at gamma = 1. For each validation dataset they are learned on the OTHER
validation datasets and evaluated on the one left out, so 20 numbers that only fit
the learning datasets cannot look good here. The result used is the average of
log(gamma) over the second half of the steps; there is no early stopping.

Rule, fixed before the run: "layer" passes if it beats the fixed gamma of 2.5 on
the left-out datasets and the 95% interval of the difference is above zero. The
fixed 2.5 was itself chosen on these datasets, which slightly favors 2.5.

Final gammas learned on all validation datasets are saved too ("all"). They are
also evaluated on tasks of the TRAINING datasets, to see what is lost there if the
same gammas are used for every dataset, with no familiar/new switch.

Outputs (new files): a per-task CSV and <out_csv stem>.summary.json. The learned
gammas are written to <out_csv stem>.gammas.json before the evaluation starts.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_beta_sweep import (MyLearner, scorer_accuracy,  # noqa: E402
                             validate_checkpoint_config)
from eval_beta_validation import (check_recreated_split, check_run_config,  # noqa: E402
                                  read_run_metadata, sha256_file)
from eval_inner_steps import observational_diagnostics  # noqa: E402
from helpers_fo_proto_tclrsgmaml import adapt, query_loss  # noqa: E402
from cdmetadl.helpers.general_helpers import prepare_datasets_information  # noqa: E402
from cdmetadl.ingestion.image_dataset import create_datasets  # noqa: E402
from cdmetadl.ingestion.data_generator import CompetitionDataLoader  # noqa: E402
import torch  # noqa: E402

ANY_SHAPE = dict(N=None, min_N=2, max_N=20, k=None, min_k=1, max_k=20,
                 query_images_per_class=20)
FIXED = 2.5               # the gamma used at test so far
KINDS = ("shared", "layer")
ALL = "all"               # the version learned on every validation dataset
LR_SHARED, LR_LAYER = 0.05, 0.02  # Adam step sizes for s and u, in log(gamma)
SWITCH_MARGIN = 0.5       # points; largest loss on familiar datasets called small
N_BOOT = 4000


# ---- per-layer gamma inside the unchanged update ----

def layer_names(transport):
    """Convolution layers that have a low-rank correction, in encoder order."""
    return [row["name"] for row in transport.rank_layout]


@contextmanager
def layer_gammas(transport, gammas):
    """Multiply the whole low-rank correction of layer l by gammas[l].

    Scalar gates and the classifier are untouched, exactly as in the gamma grid.
    adapt() itself is unchanged; it must run with eval_gamma = 1."""
    names = layer_names(transport)
    if len(gammas) != len(names):
        raise ValueError(f"Expected {len(names)} gammas, got {len(gammas)}")
    position = {name: i for i, name in enumerate(names)}
    original = transport.transport_gradient

    def scaled(name, grad, conditioning=None, *, gamma=1.0):
        factor = gamma * gammas[position[name]] if name in position else gamma
        return original(name, grad, conditioning, gamma=factor)

    transport.transport_gradient = scaled
    try:
        yield
    finally:
        del transport.transport_gradient


def adapt_task(learner, task, gammas):
    support, labels, _ = task.support_set
    with layer_gammas(learner.transport, gammas):
        return adapt(learner.learner, list(learner.learner.parameters()),
                     support.to(learner.dev), labels.to(learner.dev),
                     learner.config["method_config"], task.num_ways,
                     learner.transport, phase="test")


@torch.no_grad()
def task_accuracy(learner, task, gammas):
    fast = adapt_task(learner, task, gammas)
    query, targets, _ = task.query_set
    logits = learner.learner.forward_weights(query.to(learner.dev), fast)
    return scorer_accuracy(logits.softmax(1).cpu().numpy(), targets.numpy())


# ---- learning ----

class LearnedGamma:
    """gamma_l = exp(s + u_l). The shared version keeps u = 0."""

    def __init__(self, kind, layers, dev, steps):
        self.shared = torch.zeros((), device=dev, requires_grad=True)
        self.offsets = torch.zeros(layers, device=dev, requires_grad=(kind == "layer"))
        self.parameters = [self.shared] + ([self.offsets] if kind == "layer" else [])
        groups = [dict(params=[self.shared], lr=LR_SHARED)]
        if kind == "layer":
            groups.append(dict(params=[self.offsets], lr=LR_LAYER))
        self.optimizer = torch.optim.Adam(groups)
        self.average_from = steps // 2
        self.step_count, self.tasks = 0, 0
        self.total = torch.zeros(layers, device=dev, dtype=torch.float64)
        self.grads = [torch.zeros_like(p) for p in self.parameters]

    def gammas(self):
        return (self.shared + self.offsets).exp()

    def add_task(self, learner, task):
        """Gradient of this task's query loss, divided by log(ways).

        Dividing makes a 2-way and a 20-way task count alike."""
        fast = adapt_task(learner, task, self.gammas())
        query, targets, _ = task.query_set
        _, loss = query_loss(learner.learner, fast, query.to(learner.dev),
                             targets.to(learner.dev))
        loss = loss / math.log(task.num_ways)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite query loss on a {task.dataset} task")
        for total, grad in zip(self.grads, torch.autograd.grad(loss, self.parameters)):
            total += grad
        self.tasks += 1

    def step(self):
        for parameter, grad in zip(self.parameters, self.grads):
            parameter.grad = grad / self.tasks
        self.optimizer.step()
        self.grads = [torch.zeros_like(p) for p in self.parameters]
        self.tasks = 0
        self.step_count += 1
        if self.step_count > self.average_from:
            self.total += (self.shared + self.offsets).detach().double()

    def result(self):
        mean = self.total / (self.step_count - self.average_from)
        return mean.exp().float()


def learn(learner, datasets, seed, tasks_per_dataset, tasks_per_step, started):
    """Learn every (left-out dataset, kind) pair on one common stream of tasks."""
    names = [dataset.name for dataset in datasets]
    layers = len(layer_names(learner.transport))
    steps = tasks_per_dataset // tasks_per_step
    learned = {(left_out, kind): LearnedGamma(kind, layers, learner.dev, steps)
               for left_out in names + [ALL] for kind in KINDS}
    streams = [CompetitionDataLoader([dataset], ANY_SHAPE, seed + i, test_generator=True)
               .generator(steps * tasks_per_step) for i, dataset in enumerate(datasets)]
    for step in range(1, steps + 1):
        for stream in streams:
            for _ in range(tasks_per_step):
                task = next(stream)
                for (left_out, _), gamma in learned.items():
                    if left_out != task.dataset:
                        gamma.add_task(learner, task)
        for gamma in learned.values():
            gamma.step()
        if step % 10 == 0 or step == steps:
            shared = learned[ALL, "shared"].gammas()[0].item()
            layer = learned[ALL, "layer"].gammas().detach().cpu().numpy()
            print(f"step {step}/{steps}: shared gamma {shared:.2f}; per layer "
                  f"min {layer.min():.2f}, median {np.median(layer):.2f}, max {layer.max():.2f}; "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
    return {key: gamma.result() for key, gamma in learned.items()}


# ---- evaluation ----

def evaluate(learner, datasets, seed, count, versions, writer, handle, rows, group, started):
    """One row per task; `versions(dataset)` gives {column: [gamma vectors]}.

    A column with several vectors holds their mean accuracy."""
    loader = CompetitionDataLoader(datasets, ANY_SHAPE, seed, test_generator=True)
    expected = len(datasets) * count
    for done, task in enumerate(loader.generator(count), 1):
        row = dict(group=group, task_id=len(rows) + 1, dataset=task.dataset,
                   num_ways=task.num_ways, num_shots=task.num_shots)
        for column, vectors in versions(task.dataset).items():
            row[column] = float(np.mean([task_accuracy(learner, task, v) for v in vectors]))
        writer.writerow(row)
        rows.append(row)
        if done % 50 == 0 or done == expected:
            handle.flush()
            print(f"{group}: {done}/{expected} tasks ({task.dataset}); "
                  f"{time.perf_counter() - started:.0f}s", flush=True)


def difference(rows, first, second, rng):
    """accuracy(first) - accuracy(second) in points, with a 95% bootstrap interval.

    Tasks are resampled within each dataset, so dataset weights stay fixed."""
    boot, total = np.zeros(N_BOOT), 0.0
    for dataset in sorted({row["dataset"] for row in rows}):
        values = np.array([100 * (row[first] - row[second])
                           for row in rows if row["dataset"] == dataset])
        draws = rng.integers(0, len(values), size=(N_BOOT, len(values)))
        boot += values[draws].sum(axis=1) / len(rows)
        total += values.sum() / len(rows)
    low, high = np.quantile(boot, [0.025, 0.975])
    return [float(total), float(low), float(high)]


def show(value):
    return f"{value[0]:+.2f} [{value[1]:+.2f}, {value[2]:+.2f}]"


def mean_accuracy(rows, column):
    return 100 * float(np.mean([row[column] for row in rows]))


def check_reference(path, rows):
    """Compare gamma 1 and 2.5 with the CSV of eval_gamma_familiarity.py --shape any."""
    with open(path, newline="", encoding="utf-8") as handle:
        reference = [row for row in csv.DictReader(handle) if row["group"] == "val"]
    shape = lambda row: (row["dataset"], int(row["num_ways"]), int(row["num_shots"]))
    if [shape(row) for row in reference] != [shape(row) for row in rows]:
        return "not comparable: other tasks (use the same --val_tasks as in that run)"
    gaps = [mean_accuracy(rows, ours) - 100 * float(np.mean([float(r[theirs]) for r in reference]))
            for ours, theirs in (("acc_1", "acc_gamma_1"), ("acc_2p5", "acc_gamma_2.5"))]
    return (f"same tasks; mean accuracy differs by {gaps[0]:+.3f} (gamma 1) and "
            f"{gaps[1]:+.3f} (gamma 2.5) points")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_metadata", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, required=True, help="Training data/split seed")
    parser.add_argument("--reference_csv", help="CSV of eval_gamma_familiarity.py --shape any")
    parser.add_argument("--learn_tasks", type=int, default=300,
                        help="Learning tasks per validation dataset")
    parser.add_argument("--tasks_per_step", type=int, default=2,
                        help="Tasks per dataset in one update of the gammas")
    parser.add_argument("--val_tasks", type=int, default=300,
                        help="Evaluation tasks per validation dataset")
    parser.add_argument("--train_tasks", type=int, default=25,
                        help="Evaluation tasks per training dataset")
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args(argv)

    try:
        metadata = read_run_metadata(args.run_metadata, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.reference_csv and not Path(args.reference_csv).is_file():
        parser.error(f"--reference_csv not found: {args.reference_csv}")
    if min(args.tasks_per_step, args.val_tasks, args.train_tasks) < 1:
        parser.error("Task counts must be positive")
    if args.learn_tasks < 2 * args.tasks_per_step:
        parser.error("--learn_tasks must allow at least two steps")
    output = Path(args.out_csv)
    if output.suffix.lower() != ".csv":
        parser.error("--out_csv must have a .csv extension")
    partial = output.with_suffix(".partial.csv")
    summary_path = output.with_suffix(".summary.json")
    gammas_path = output.with_suffix(".gammas.json")
    if any(path.exists() for path in (output, summary_path, gammas_path)):
        parser.error("CSV, gammas and summary must be new files")
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    learner = MyLearner()
    learner.load(args.checkpoint, eval_gamma=1.0)  # gamma comes only from layer_gammas()
    validate_checkpoint_config(learner.config)
    check_run_config(learner.config, metadata["baseline_config"])
    infos = prepare_datasets_information(args.input_data_dir,
                                         learner.config["validation_datasets"], args.seed, False)
    check_recreated_split(infos, metadata)
    train_sets = create_datasets(infos[0], args.image_size)
    val_sets = create_datasets(infos[1], args.image_size)  # infos[2] (meta-test) is never loaded
    val_names = [dataset.name for dataset in val_sets]
    if len(val_names) < 2:
        raise ValueError("Leaving one dataset out needs at least two validation datasets")
    layers = layer_names(learner.transport)
    print(f"Seed {args.seed}: gammas for {len(layers)} layers; validation datasets {val_names}; "
          f"{len(train_sets)} training datasets", flush=True)

    # Fresh episode seeds. Evaluation repeats the tasks of eval_gamma_familiarity.py --shape any.
    with observational_diagnostics(learner):  # fails if any frozen weight changes
        learned = learn(learner, val_sets, args.seed + 50000, args.learn_tasks,
                        args.tasks_per_step, started)
    saved = {f"{kind}:{left_out}": learned[left_out, kind].cpu().tolist()
             for left_out, kind in learned}
    gammas_path.write_text(json.dumps(dict(
        note="gamma per layer; the name after ':' is the dataset left out of learning, "
             "'all' = learned on every validation dataset",
        layers=layers, gammas=saved), indent=2), encoding="utf-8")

    constant = lambda value: torch.full((len(layers),), value, device=learner.dev)
    one, fixed = constant(1.0), constant(FIXED)

    def val_versions(dataset):
        seen = [name for name in val_names if name != dataset]
        columns = {"acc_1": [one], "acc_2p5": [fixed]}
        for kind in KINDS:
            columns[f"acc_{kind}_left_out"] = [learned[dataset, kind]]
            # Learned WITH this dataset, on other tasks of it: shows the overfitting.
            columns[f"acc_{kind}_seen"] = [learned[name, kind] for name in seen]
        return columns

    def train_versions(_):
        return {"acc_1": [one], "acc_2p5": [fixed],
                "acc_shared_all": [learned[ALL, "shared"]], "acc_layer_all": [learned[ALL, "layer"]]}

    fields = ["group", "task_id", "dataset", "num_ways", "num_shots", "acc_1", "acc_2p5",
              "acc_shared_left_out", "acc_layer_left_out", "acc_shared_seen", "acc_layer_seen",
              "acc_shared_all", "acc_layer_all"]
    rows = []
    # Rows go to <name>.partial.csv first, so an interrupted run keeps what it finished.
    with open(partial, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        with observational_diagnostics(learner):
            evaluate(learner, val_sets, args.seed + 40000, args.val_tasks, val_versions,
                     writer, handle, rows, "val", started)
            evaluate(learner, train_sets, args.seed + 60000, args.train_tasks, train_versions,
                     writer, handle, rows, "train", started)
    os.replace(partial, output)

    # ---- summary ----
    rng = np.random.default_rng(20261222)
    new = [row for row in rows if row["group"] == "val"]
    familiar = [row for row in rows if row["group"] == "train"]
    summary = {}

    print("\n1) Learned gammas (columns: dataset left out of learning)")
    print("layer".ljust(26) + "".join(name.rjust(12) for name in val_names + [ALL]))
    for i, name in enumerate(["shared"] + layers):
        values = [learned[left_out, "shared"][0] if i == 0 else learned[left_out, "layer"][i - 1]
                  for left_out in val_names + [ALL]]
        print(name.ljust(26) + "".join(f"{value.item():.2f}".rjust(12) for value in values))

    print("\n2) Accuracy (%) on the dataset left out of learning")
    columns = ("acc_1", "acc_2p5", "acc_shared_left_out", "acc_layer_left_out")
    print("dataset".ljust(12) + "gamma 1".rjust(10) + "fixed 2.5".rjust(11)
          + "shared".rjust(10) + "per layer".rjust(11))
    accuracy = {}
    for name in val_names + ["MEAN"]:
        part = new if name == "MEAN" else [row for row in new if row["dataset"] == name]
        accuracy[name] = {column: mean_accuracy(part, column) for column in columns}
        print(name.ljust(12) + "".join(f"{accuracy[name][column]:.2f}".rjust(width)
                                       for column, width in zip(columns, (10, 11, 10, 11))))
    summary["accuracy_left_out_percent"] = accuracy

    print("\n3) Differences in points [95% interval over tasks]")
    comparisons = (("per layer minus fixed 2.5, left out", "acc_layer_left_out", "acc_2p5"),
                   ("per layer minus shared, left out", "acc_layer_left_out", "acc_shared_left_out"),
                   ("shared minus fixed 2.5, left out", "acc_shared_left_out", "acc_2p5"),
                   ("per layer minus fixed 2.5, seen", "acc_layer_seen", "acc_2p5"))
    differences = {label: difference(new, a, b, rng) for label, a, b in comparisons}
    for label, value in differences.items():
        print(f"{label:>38}: {show(value)}")

    print("\n4) Training datasets with the same gammas everywhere (no familiar/new switch)")
    for label, column in (("fixed 2.5", "acc_2p5"), ("shared", "acc_shared_all"),
                          ("per layer", "acc_layer_all")):
        value = difference(familiar, column, "acc_1", rng)
        differences[f"{label} minus gamma 1, training datasets"] = value
        by_dataset = {name: difference([r for r in familiar if r["dataset"] == name],
                                       column, "acc_1", rng)[0]
                      for name in sorted({row["dataset"] for row in familiar})}
        worst = sorted(by_dataset, key=by_dataset.get)[:3]
        print(f"{label:>38}: {show(value)}; worst: "
              + ", ".join(f"{name} {by_dataset[name]:+.1f}" for name in worst))
    summary["differences_points"] = differences

    main_result = differences["per layer minus fixed 2.5, left out"]
    if main_result[1] > 0:
        verdict = "PASS: one gamma per layer beats the fixed 2.5 on datasets left out of learning."
    elif main_result[0] > 0:
        verdict = ("NOT CLEAR: one gamma per layer is ahead of the fixed 2.5 on average, but the "
                   "interval includes zero.")
    else:
        verdict = "FAIL: one gamma per layer does not beat the fixed 2.5. Keep a single gamma."
    lines = [verdict]
    seen_gain = differences["per layer minus fixed 2.5, seen"][0]
    lines.append(f"Overfitting: per layer gains {seen_gain:+.2f} on datasets it learned from and "
                 f"{main_result[0]:+.2f} on the one left out.")
    loss = differences["per layer minus gamma 1, training datasets"]
    lines.append("Switch: " + ("the same per-layer gammas cost little on the training datasets, so "
                               "no familiar/new switch is needed."
                               if loss[1] > -SWITCH_MARGIN else
                               "using the same per-layer gammas everywhere lowers accuracy on the "
                               f"training datasets ({loss[0]:+.2f}). This does not affect new datasets."))
    reference = check_reference(args.reference_csv, new) if args.reference_csv else "not given"
    lines.append(f"Reference CSV: {reference}")
    lines.append("One checkpoint only. The intervals cover task sampling, not training variability.")
    print("\nREADING")
    for line in lines:
        print(" -", line)

    checkpoint = Path(args.checkpoint)
    checkpoint = checkpoint / "max-va.pth" if checkpoint.is_dir() else checkpoint
    summary.update(created_at_utc=datetime.now(timezone.utc).isoformat(), split_seed=args.seed,
                   arguments=vars(args), checkpoint_sha256=sha256_file(checkpoint),
                   lr_shared=LR_SHARED, lr_layer=LR_LAYER, layers=layers, gammas=saved,
                   validation_datasets=val_names, reading=lines,
                   elapsed_seconds=time.perf_counter() - started)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {output}, {gammas_path.name} and {summary_path.name}; "
          f"{summary['elapsed_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()

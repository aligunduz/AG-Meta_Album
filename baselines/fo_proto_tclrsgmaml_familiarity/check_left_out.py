#!/usr/bin/env python3
r"""Does the learned gamma rule work on a dataset it never practiced on?

The checkpoint is frozen. For each validation dataset, w and b are relearned from zero
on practice tasks of the training datasets and the OTHER validation datasets, and
then tested on the one left out. Meta-test datasets are never loaded. Run from the
AG-Meta_Album repository root:

    python baselines/fo_proto_tclrsgmaml_familiarity/check_left_out.py \
        --checkpoint /path/to/model/max-va.pth \
        --input_data_dir /content/meta_album_final --seed 93 \
        --out_csv /content/familiarity_check_seed93.csv

Two constants are the references. U and V were trained with the gamma that the rule
gave to ordinary training tasks (g0, about 1). So

    base   gamma = g0          corresponds to gamma = 1 in fo_proto_tclrsgmaml
    fixed  gamma = 2.5 * g0    corresponds to the fixed 2.5

Rule for the result, fixed before the run: PASS if the left-out rule beats base with
the 95% interval above zero and keeps at least 60% of the gain of fixed.

Outputs (new files): a per-task CSV and <out_csv stem>.summary.json.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from cdmetadl.helpers.general_helpers import prepare_datasets_information  # noqa: E402
from cdmetadl.ingestion.data_generator import CompetitionDataLoader  # noqa: E402
from cdmetadl.ingestion.image_dataset import create_datasets  # noqa: E402
from familiarity import Familiarity, SIGNALS  # noqa: E402
from helpers_familiarity import adapt, query_loss  # noqa: E402
from model import MyLearner  # noqa: E402
from practice import ANY_SHAPE  # noqa: E402

FIXED = 2.5
MIN_SHARE = 0.6
N_BOOT = 4000


def run(learner, task, rule, **options):
    support, labels, _ = task.support_set
    return adapt(learner.learner, list(learner.learner.parameters()), support.to(learner.dev),
                 labels.to(learner.dev), learner.config["method_config"], task.num_ways,
                 learner.transport, rule, **options)


def new_rule(learner):
    """Same centers and typical values as the checkpoint, but w = 0 and b = 0."""
    rule = Familiarity(learner.familiarity.names, learner.learner.in_features,
                       learner.config["familiarity"]).to(learner.dev)
    rule.load_state_dict(learner.familiarity.state_dict())
    with torch.no_grad():
        rule.weight.zero_()
        rule.bias.zero_()
    return rule


def relearn(learner, train_sets, val_sets, seed, steps, started):
    params = learner.config["familiarity"]
    rules = {d.name: new_rule(learner) for d in val_sets}
    optimizers = {name: torch.optim.Adam(rule.parameters(), lr=params["practice_lr"])
                  for name, rule in rules.items()}
    new = [CompetitionDataLoader([d], ANY_SHAPE, seed + 50000 + i).generator(steps)
           for i, d in enumerate(val_sets)]
    familiar = CompetitionDataLoader(train_sets, ANY_SHAPE, seed + 60000).generator(10 ** 9)
    for step in range(1, steps + 1):
        # Every rule sees as many familiar as new tasks.
        tasks = [next(stream) for stream in new] + [next(familiar) for _ in val_sets[1:]]
        totals = {name: [torch.zeros_like(p) for p in rule.parameters()]
                  for name, rule in rules.items()}
        for task in tasks:
            query, targets, _ = task.query_set
            for name, rule in rules.items():
                if name == task.dataset:
                    continue
                fast, _ = run(learner, task, rule, learn_gamma=True)
                _, loss = query_loss(learner.learner, fast, query.to(learner.dev),
                                     targets.to(learner.dev))
                grads = torch.autograd.grad(loss / math.log(task.num_ways),
                                            list(rule.parameters()))
                norm = torch.sqrt(sum(g.square().sum() for g in grads))
                if not torch.isfinite(norm):
                    continue
                scale = min(1.0, params["practice_grad_clip"] / max(norm.item(), 1e-12))
                for total, grad in zip(totals[name], grads):
                    total.add_(grad, alpha=scale)
        for name, rule in rules.items():
            for parameter, grad in zip(rule.parameters(), totals[name]):
                parameter.grad = grad / (2 * len(val_sets[1:]))
            optimizers[name].step()
        if step % 25 == 0 or step == steps:
            print(f"relearning {step}/{steps}: " + "; ".join(
                f"without {name} w = ({', '.join(f'{v:+.2f}' for v in rule.weight.tolist())}), "
                f"b = {rule.bias.item():+.2f}" for name, rule in rules.items())
                + f"; {time.perf_counter() - started:.0f}s", flush=True)
    return rules


@torch.no_grad()
def score(learner, task, rule, **options):
    fast, info = run(learner, task, rule, **options)
    query, targets, _ = task.query_set
    logits = learner.learner.forward_weights(query.to(learner.dev), fast)
    # Same six decimals as the scorer.
    probabilities = np.round(logits.softmax(1).double().cpu().numpy(), 6)
    return float((probabilities.argmax(1) == targets.numpy()).mean()), info["gamma"].item()


def evaluate(learner, datasets, seed, count, rules, g0, group, writer, handle, rows, started):
    loader = CompetitionDataLoader(datasets, ANY_SHAPE, seed, test_generator=True)
    expected = count * len(datasets)
    for done, task in enumerate(loader.generator(count), 1):
        row = dict(group=group, dataset=task.dataset, num_ways=task.num_ways,
                   num_shots=task.num_shots)
        row["acc_base"], _ = score(learner, task, learner.familiarity, fixed_gamma=g0)
        row["acc_fixed"], _ = score(learner, task, learner.familiarity, fixed_gamma=FIXED * g0)
        row["acc_model"], row["gamma_model"] = score(learner, task, learner.familiarity)
        if group == "new":
            row["acc_left_out"], row["gamma_left_out"] = score(learner, task, rules[task.dataset])
        writer.writerow(row)
        rows.append(row)
        if done % 50 == 0 or done == expected:
            handle.flush()
            print(f"{group}: {done}/{expected} tasks ({task.dataset}); "
                  f"{time.perf_counter() - started:.0f}s", flush=True)


def difference(rows, first, second, rng):
    """first - second in points with a 95% interval; tasks resampled within each dataset."""
    boot, total = np.zeros(N_BOOT), 0.0
    for name in sorted({row["dataset"] for row in rows}):
        values = np.array([100 * (r[first] - r[second]) for r in rows if r["dataset"] == name])
        draws = rng.integers(0, len(values), size=(N_BOOT, len(values)))
        boot += values[draws].sum(axis=1) / len(rows)
        total += values.sum() / len(rows)
    low, high = np.quantile(boot, [0.025, 0.975])
    return [float(total), float(low), float(high)]


def verdict(rule, fixed):
    if fixed[0] <= 0 or fixed[1] <= 0:
        return None, ("UNUSABLE: on this checkpoint the larger fixed gamma has no reliable gain, "
                      "so there is nothing to keep 60% of.")
    share = rule[0] / fixed[0]
    if rule[1] > 0 and share >= MIN_SHARE:
        return share, (f"PASS: on datasets it never practiced on, the rule keeps {share:.0%} of "
                       "the gain of the fixed gamma.")
    return share, (f"FAIL: the rule keeps {share:.0%} of the gain of the fixed gamma"
                   + ("." if rule[1] > 0 else ", and its gain is not reliably above zero."))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, required=True, help="Training data/split seed")
    parser.add_argument("--steps", type=int, default=300, help="Updates of w and b")
    parser.add_argument("--val_tasks", type=int, default=300, help="Per validation dataset")
    parser.add_argument("--train_tasks", type=int, default=25, help="Per training dataset")
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args(argv)
    if min(args.steps, args.val_tasks, args.train_tasks) < 1:
        parser.error("Counts must be positive")
    output = Path(args.out_csv)
    if output.suffix.lower() != ".csv":
        parser.error("--out_csv must have a .csv extension")
    partial, summary_path = output.with_suffix(".partial.csv"), output.with_suffix(".summary.json")
    if output.exists() or summary_path.exists():
        parser.error("CSV and summary must be new files")
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    learner = MyLearner()
    learner.load(args.checkpoint)
    infos = prepare_datasets_information(args.input_data_dir,
                                         learner.config["validation_datasets"], args.seed, False)
    if set(infos[0]) != set(learner.familiarity.names):
        raise ValueError("The training datasets differ from the checkpoint's; check --seed")
    train_sets = create_datasets(infos[0], args.image_size)
    val_sets = create_datasets(infos[1], args.image_size)  # infos[2] (meta-test) is never loaded
    if len(val_sets) < 2:
        raise ValueError("Leaving one dataset out needs at least two validation datasets")
    g0 = learner.familiarity.train_gamma.item()
    saved_rule = learner.familiarity.rule()
    print(f"Seed {args.seed}: new datasets {[d.name for d in val_sets]}; "
          f"g0 = {g0:.2f}; rule in the model {saved_rule}", flush=True)

    rules = relearn(learner, train_sets, val_sets, args.seed, args.steps, started)
    fields = ["group", "dataset", "num_ways", "num_shots", "acc_base", "acc_fixed", "acc_model",
              "acc_left_out", "gamma_model", "gamma_left_out"]
    rows = []
    with open(partial, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group, datasets, seed, count in (
                ("new", val_sets, args.seed + 40000, args.val_tasks),
                ("familiar", train_sets, args.seed + 65000, args.train_tasks)):
            evaluate(learner, datasets, seed, count, rules, g0, group, writer, handle, rows,
                     started)
    os.replace(partial, output)

    rng = np.random.default_rng(20261222)
    new = [r for r in rows if r["group"] == "new"]
    familiar = [r for r in rows if r["group"] == "familiar"]
    mean = lambda part, column: 100 * float(np.mean([r[column] for r in part]))
    show = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    names = [d.name for d in val_sets]

    print(f"\n1) New datasets: accuracy (%) with the rule learned WITHOUT that dataset")
    print("dataset".ljust(12) + f"base {g0:.2f}".rjust(11) + f"fixed {FIXED * g0:.2f}".rjust(12)
          + "rule".rjust(8) + "median gamma".rjust(14))
    table = {}
    for name in names + ["MEAN"]:
        part = new if name == "MEAN" else [r for r in new if r["dataset"] == name]
        table[name] = dict({c: mean(part, f"acc_{c}") for c in ("base", "fixed", "left_out")},
                           median_gamma=float(np.median([r["gamma_left_out"] for r in part])))
        print(name.ljust(12) + f"{table[name]['base']:.2f}".rjust(11)
              + f"{table[name]['fixed']:.2f}".rjust(12) + f"{table[name]['left_out']:.2f}".rjust(8)
              + f"{table[name]['median_gamma']:.2f}".rjust(14))

    gains = {"rule minus base, new": difference(new, "acc_left_out", "acc_base", rng),
             "fixed minus base, new": difference(new, "acc_fixed", "acc_base", rng),
             "rule minus fixed, new": difference(new, "acc_left_out", "acc_fixed", rng),
             "rule minus base, training datasets": difference(familiar, "acc_model", "acc_base", rng),
             "fixed minus base, training datasets": difference(familiar, "acc_fixed", "acc_base", rng)}
    print("\n2) Differences in points [95% interval over tasks]")
    for label, value in gains.items():
        print(f"{label:>38}: {show(value)}")
    gamma = {"new, rule without that dataset": [r["gamma_left_out"] for r in new],
             "new, rule in the model": [r["gamma_model"] for r in new],
             "training datasets, rule in the model": [r["gamma_model"] for r in familiar]}
    print("\n3) Gamma given by the rule: median [10%, 90%] of the tasks")
    for label, values in gamma.items():
        low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
        print(f"{label:>38}: {middle:.2f} [{low:.2f}, {high:.2f}]")

    share, line = verdict(gains["rule minus base, new"], gains["fixed minus base, new"])
    print("\nREADING\n - " + line)
    print(" - One checkpoint only. The intervals cover task sampling, not training variability.")
    summary = dict(arguments=vars(args), g0=g0, rule_in_model=saved_rule, signals=SIGNALS,
                   relearned_rules={name: rule.rule() for name, rule in rules.items()},
                   accuracy_new_percent=table, differences_points=gains, share_of_fixed_gain=share,
                   median_gamma={k: float(np.median(v)) for k, v in gamma.items()}, reading=line,
                   gamma_history=learner.history, elapsed_seconds=time.perf_counter() - started)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {output} and {summary_path.name}; {summary['elapsed_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()

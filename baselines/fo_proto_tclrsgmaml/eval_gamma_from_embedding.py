#!/usr/bin/env python3
r"""Solve gamma = x . e + b from datasets, not from the training gradient.

e is the mean support embedding of a task (the input of the GateNet). The targets
are 1 for tasks of the training datasets and 2.5 for tasks of the validation
datasets, and x and b come from one weighted ridge regression in closed form. The
checkpoint stays frozen, there is no training, and no meta-test dataset is loaded.

It reuses the per-task CSV of
    eval_gamma_familiarity.py --shape any
which already holds the accuracy of every task at every gamma. The same tasks are
generated again only to read their embeddings, and each one is checked against its
CSV row. The embeddings are saved, so a second call needs no GPU.

    python baselines/fo_proto_tclrsgmaml/eval_gamma_from_embedding.py \
        --checkpoint /path/to/seed93/model/max-va.pth \
        --run_metadata /path/to/seed93/run_metadata.json \
        --input_data_dir /content/meta_album_final --seed 93 \
        --task_csv /path/to/gamma_familiarity_any_seed93.csv \
        --out_dir /content/gamma_from_embedding

Two results are printed for every dataset:

    fitted     gamma when the dataset was used to find x
    held out   gamma when x was found WITHOUT this dataset

The held-out value is the one that matters, because a test dataset is never used to
find x. Accuracy at a predicted gamma is interpolated between the gammas of the CSV.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TARGETS = {"train": 1.0, "val": 2.5}
MIDDLE = 1.75               # halfway between the two targets
RIDGE = 1.0                 # main setting, fixed before seeing any result
OTHER_RIDGES = (0.01, 0.1, 10.0)  # printed only to show whether the setting matters


def read_tasks(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"group", "dataset", "support_loss"} <= set(rows[0]):
        raise ValueError(f"{path} is not a CSV of eval_gamma_familiarity.py")
    prefix = "acc_gamma_"
    gammas = sorted(float(name[len(prefix):]) for name in rows[0] if name.startswith(prefix))
    accuracy = 100 * np.array([[float(row[f"{prefix}{g:g}"]) for g in gammas] for row in rows])
    return rows, np.array(gammas), accuracy


def tasks_per_dataset(rows, group):
    counts = {}
    for row in rows:
        if row["group"] == group:
            counts[row["dataset"]] = counts.get(row["dataset"], 0) + 1
    if len(set(counts.values())) != 1:
        raise ValueError(f"Unequal task counts in group {group}: {counts}")
    return next(iter(counts.values()))


def compute_embeddings(args, rows):
    """Generate the CSV's tasks again and return one mean support embedding per row."""
    from eval_gamma_familiarity import (ANY_SHAPE, CompetitionDataLoader, MyLearner,
                                        check_recreated_split, check_run_config, create_datasets,
                                        prepare_datasets_information, read_run_metadata,
                                        support_signals, validate_checkpoint_config)
    metadata = read_run_metadata(args.run_metadata, args.seed)
    learner = MyLearner()
    learner.load(args.checkpoint)
    validate_checkpoint_config(learner.config)
    check_run_config(learner.config, metadata["baseline_config"])
    infos = prepare_datasets_information(args.input_data_dir,
                                         learner.config["validation_datasets"], args.seed, False)
    check_recreated_split(infos, metadata)
    # The same datasets, order, shape and episode seeds as eval_gamma_familiarity --shape any.
    plan = (("train", create_datasets(infos[0], args.image_size), args.seed + 30000),
            ("val", create_datasets(infos[1], args.image_size), args.seed + 40000))
    started, embeddings = time.perf_counter(), []
    for group, datasets, episode_seed in plan:
        loader = CompetitionDataLoader(datasets, ANY_SHAPE, episode_seed, test_generator=True)
        for task in loader.generator(tasks_per_dataset(rows, group)):
            if len(embeddings) >= len(rows):
                raise ValueError("More tasks were generated than the CSV has")
            row = rows[len(embeddings)]
            embedding, loss = support_signals(learner, task, ANY_SHAPE["max_k"])
            same = ((row["group"], row["dataset"], int(row["num_ways"]), int(row["num_shots"]))
                    == (group, task.dataset, int(task.num_ways), int(task.num_shots)))
            if not same or abs(loss - float(row["support_loss"])) > 0.01:
                raise ValueError(f"Task {len(embeddings) + 1} differs from its CSV row: use the CSV "
                                 "of --shape any for this seed and checkpoint")
            embeddings.append(embedding)
            if len(embeddings) % 200 == 0:
                print(f"{len(embeddings)}/{len(rows)} embeddings ({group}, {task.dataset}); "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
    if len(embeddings) != len(rows):
        raise ValueError(f"Expected {len(rows)} tasks, got {len(embeddings)}")
    return np.stack(embeddings)


def task_weights(groups, datasets):
    """Both groups weigh the same, and so does every dataset within a group."""
    weights = np.zeros(len(groups))
    present = np.unique(groups)
    for group in present:
        names = np.unique(datasets[groups == group])
        for name in names:
            mask = datasets == name
            weights[mask] = 1.0 / (len(present) * len(names) * mask.sum())
    return weights


def solve(embeddings, targets, weights, ridge, low, high):
    """Closed-form x and b. Returns the function e -> gamma, kept inside [low, high]."""
    mean = weights @ embeddings
    scale = np.sqrt(weights @ (embeddings - mean) ** 2)
    # Nearly constant features must not explode on a dataset that was held out.
    scale = np.maximum(scale, 0.05 * np.median(scale) + 1e-12)
    inputs = (embeddings - mean) / scale
    offset = weights @ targets
    gram = inputs.T @ (inputs * weights[:, None]) + ridge * np.eye(inputs.shape[1])
    x = np.linalg.solve(gram, inputs.T @ (weights * (targets - offset)))
    return lambda new: np.clip((new - mean) / scale @ x + offset, low, high)


def predict_all(embeddings, groups, datasets, targets, ridge, low, high):
    """Gamma of every task, fitted on all datasets and with its own dataset held out."""
    fitted = solve(embeddings, targets, task_weights(groups, datasets), ridge, low, high)(embeddings)
    held_out = np.zeros(len(targets))
    for name in np.unique(datasets):
        out = datasets == name
        keep = ~out
        rule = solve(embeddings[keep], targets[keep],
                     task_weights(groups[keep], datasets[keep]), ridge, low, high)
        held_out[out] = rule(embeddings[out])
    return fitted, held_out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_metadata", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--task_csv", required=True, help="CSV of eval_gamma_familiarity.py --shape any")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args(argv)

    rows, gammas, accuracy = read_tasks(args.task_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    embedding_file = out_dir / f"embeddings_any_seed{args.seed}.npy"
    if embedding_file.is_file():
        embeddings = np.load(embedding_file)
        print("Loaded saved embeddings:", embedding_file)
    else:
        embeddings = compute_embeddings(args, rows)
        np.save(embedding_file, embeddings)
        print("Saved embeddings:", embedding_file)
    if len(embeddings) != len(rows):
        raise ValueError("The saved embeddings do not belong to this CSV")

    groups = np.array([row["group"] for row in rows])
    datasets = np.array([row["dataset"] for row in rows])
    targets = np.array([TARGETS[group] for group in groups])
    low, high = gammas[0], gammas[-1]
    at_gamma = {g: accuracy[:, i] for i, g in enumerate(gammas)}

    def accuracy_at(predicted):
        return np.array([np.interp(g, gammas, line) for g, line in zip(predicted, accuracy)])

    fitted, held_out = predict_all(embeddings, groups, datasets, targets, RIDGE, low, high)
    accuracy_fitted, accuracy_held_out = accuracy_at(fitted), accuracy_at(held_out)

    print(f"\n1) Mean gamma per dataset (targets: training 1, new 2.5; ridge {RIDGE:g})")
    print("dataset".ljust(12) + "group".ljust(8) + "target".rjust(7) + "fitted".rjust(8)
          + "held out".rjust(10) + "  right side of 1.75")
    per_dataset = {}
    for group in ("train", "val"):
        for name in np.unique(datasets[groups == group]):
            mask = datasets == name
            right = held_out[mask] >= MIDDLE if group == "val" else held_out[mask] < MIDDLE
            entry = dict(group=group, target=TARGETS[group], fitted=float(fitted[mask].mean()),
                         held_out=float(held_out[mask].mean()),
                         right_side_percent=float(100 * right.mean()))
            per_dataset[str(name)] = entry
            print(str(name).ljust(12) + group.ljust(8) + f"{entry['target']:g}".rjust(7)
                  + f"{entry['fitted']:.2f}".rjust(8) + f"{entry['held_out']:.2f}".rjust(10)
                  + f"{entry['right_side_percent']:.0f}%".rjust(10))

    print("\n2) Accuracy (%), tasks weighted equally")
    print("group".ljust(8) + "gamma 1".rjust(10) + "gamma 2.5".rjust(11)
          + "x fitted".rjust(10) + "x held out".rjust(12))
    accuracy_summary = {}
    for group in ("train", "val"):
        mask = groups == group
        values = [float(values[mask].mean()) for values in
                  (at_gamma[1.0], at_gamma[2.5], accuracy_fitted, accuracy_held_out)]
        accuracy_summary[group] = dict(zip(("gamma_1", "gamma_2p5", "fitted", "held_out"), values))
        print(group.ljust(8) + f"{values[0]:.2f}".rjust(10) + f"{values[1]:.2f}".rjust(11)
              + f"{values[2]:.2f}".rjust(10) + f"{values[3]:.2f}".rjust(12))

    def group_means(predicted):
        """Average over datasets, so every dataset counts once."""
        return {group: float(np.mean([predicted[datasets == name].mean()
                                      for name in np.unique(datasets[groups == group])]))
                for group in ("train", "val")}

    print("\n3) Does the ridge setting matter? Mean gamma over datasets")
    print("ridge".ljust(8) + "train fitted".rjust(13) + "val fitted".rjust(12)
          + "train held out".rjust(16) + "val held out".rjust(14))
    ridges = {}
    for ridge in sorted((RIDGE,) + OTHER_RIDGES):
        a, b = ((fitted, held_out) if ridge == RIDGE else
                predict_all(embeddings, groups, datasets, targets, ridge, low, high))
        a, b = group_means(a), group_means(b)
        ridges[f"{ridge:g}"] = dict(fitted=a, held_out=b)
        print(f"{ridge:g}".ljust(8) + f"{a['train']:.2f}".rjust(13) + f"{a['val']:.2f}".rjust(12)
              + f"{b['train']:.2f}".rjust(16) + f"{b['val']:.2f}".rjust(14))

    # The rule was fixed before seeing any result.
    new_ok = all(entry["held_out"] >= MIDDLE for entry in per_dataset.values()
                 if entry["group"] == "val")
    familiar_ok = ridges[f"{RIDGE:g}"]["held_out"]["train"] < MIDDLE
    works = new_ok and familiar_ok
    print("\nREADING")
    if works:
        print(" - WORKS: x gives a larger gamma to every new dataset it has never seen, and keeps")
        print("   training datasets near 1 on average. Next: the meta-test datasets.")
    else:
        print(" - DOES NOT GENERALIZE: x reaches the targets only for datasets used to find it.")
        print(f"   New datasets all >= {MIDDLE}: {new_ok}. Training average < {MIDDLE}: {familiar_ok}.")
    print(" - One checkpoint and three new datasets only.")

    summary = dict(seed=args.seed, targets=TARGETS, ridge=RIDGE, per_dataset=per_dataset,
                   accuracy_percent=accuracy_summary, ridge_check=ridges, works=bool(works))
    summary_file = out_dir / f"gamma_from_embedding_seed{args.seed}.summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    task_file = out_dir / f"gamma_from_embedding_seed{args.seed}.csv"
    with open(task_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task_id", "group", "dataset", "num_ways", "num_shots", "gamma_fitted",
                         "gamma_held_out", "acc_fitted", "acc_held_out", "acc_gamma_1", "acc_gamma_2.5"])
        for i, row in enumerate(rows):
            writer.writerow([row["task_id"], row["group"], row["dataset"], row["num_ways"],
                             row["num_shots"], fitted[i], held_out[i], accuracy_fitted[i],
                             accuracy_held_out[i], at_gamma[1.0][i], at_gamma[2.5][i]])
    print(f"\nWrote {summary_file} and {task_file}")


if __name__ == "__main__":
    main()

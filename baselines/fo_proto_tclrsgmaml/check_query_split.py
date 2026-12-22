#!/usr/bin/env python3
r"""Is there a real per-task difference between two gamma versions, or only luck?

"Pick the better version for every task" always looks like a gain when the winner
is chosen on the same query images it is scored on. Here the 20 query images of
every class are split into halves A and B. The version is chosen on A and scored
on B, so luck on A does not count:

    real gain = accuracy_B(version chosen on A) - accuracy_B(gamma = 2.5)

This is averaged over many random splits and over both directions. Ties on A keep
gamma = 2.5.

Half of the query images choose less reliably than a perfect method would, so the
real gain can be too low. The script therefore also estimates the ceiling: the gain
of a method that knows the true difference d of every task. The variance of d is
the variance of the measured differences minus the part explained by the limited
number of query images, and d is treated as normally distributed.

Rule, fixed before the run, for "2.5 or per layer":

    ROOM      real gain of at least 0.1 points, and its 95% interval above zero
    NO ROOM   the whole 95% interval of the real gain is below 0.1 points
    UNCLEAR   anything else

No training and no meta-test data. The tasks are the validation tasks of
learn_gamma_per_layer.py, whose gammas are reused; each dataset uses the gammas
learned without it. Put this file beside learn_gamma_per_layer.py and run from the
AG-Meta_Album repository root:

    python baselines/fo_proto_tclrsgmaml/check_query_split.py \
        --checkpoint /path/to/seed93/model/max-va.pth \
        --run_metadata /path/to/seed93/run_metadata.json \
        --input_data_dir /content/meta_album_final --seed 93 \
        --gammas_json /path/to/gamma_per_layer_seed93.gammas.json \
        --reference_csv /path/to/gamma_per_layer_seed93.csv \
        --out_csv /content/query_split_seed93.csv

Outputs (new files): a per-task CSV, <stem>.summary.json, and <stem>.npz with the
correct/wrong result of every query image, so later questions need no new run.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from learn_gamma_per_layer import (ANY_SHAPE, CompetitionDataLoader, MyLearner,  # noqa: E402
                                   adapt_task, check_recreated_split, check_run_config,
                                   create_datasets, layer_names, observational_diagnostics,
                                   prepare_datasets_information, read_run_metadata,
                                   sha256_file, validate_checkpoint_config)
import torch  # noqa: E402

FIXED = "2.5"  # always the first candidate, so ties keep it
CONSTANTS = {"1": 1.0, "2.5": 2.5, "3": 3.0, "4": 4.0}
VERSIONS = tuple(CONSTANTS) + ("layer",)
MAIN = "2.5 or per layer"
COMPARISONS = {MAIN: ("2.5", "layer"),
               "2.5 or 3 (almost equal)": ("2.5", "3"),
               "2.5 or 1": ("2.5", "1"),
               "2.5 or 4": ("2.5", "4"),
               "any of the five": ("2.5", "1", "3", "4", "layer")}
QUERY = ANY_SHAPE["query_images_per_class"]
MIN_GAIN = 0.1  # points
N_SPLITS = 200
N_BOOT = 4000


# ---- statistics (numpy only) ----

def split_gain(correct, rng):
    """Mean gain in points of choosing on one half and scoring on the other.

    correct: (versions, classes, QUERY) array of 0/1; version 0 is gamma = 2.5."""
    classes, images = correct.shape[1:]
    ranks = rng.random((N_SPLITS, classes, images)).argsort(axis=-1)
    in_a = ranks < images // 2
    hits_a = np.einsum("vci,sci->vs", correct, in_a.astype(float))
    hits_b = correct.sum(axis=(1, 2))[:, None] - hits_a
    splits = np.arange(N_SPLITS)
    gains = [score[choose.argmax(axis=0), splits] - score[0]
             for choose, score in ((hits_a, hits_b), (hits_b, hits_a))]
    return 100 * float(np.mean(gains)) / (classes * (images // 2))


def difference_moments(correct):
    """Measured difference (version 1 minus version 0) in points, and an unbiased
    estimate of the squared TRUE difference: its square minus the sampling variance."""
    values = 100 * (correct[1] - correct[0])
    classes, images = values.shape
    mean = values.mean()
    noise = values.var(axis=1, ddof=1).sum() / (images * classes ** 2)
    return float(mean), float(mean ** 2 - noise)


def ceiling(mean, second_moment):
    """E[max(0, d)] for a normal d with this mean and second moment."""
    sd = np.sqrt(np.maximum(second_moment - mean ** 2, 0.0))
    z = mean / np.maximum(sd, 1e-9)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    pdf = np.exp(-0.5 * np.minimum(np.abs(z), 38) ** 2) / math.sqrt(2 * math.pi)
    return np.where(sd > 1e-9, mean * cdf + sd * pdf, np.maximum(mean, 0.0))


def bootstrap_means(values, datasets, rng):
    """Mean of each column of `values`, and N_BOOT resampled means (within datasets)."""
    values = np.asarray(values, dtype=float).reshape(len(datasets), -1)
    boot = np.zeros((N_BOOT, values.shape[1]))
    for name in np.unique(datasets):
        part = values[datasets == name]
        for i in range(N_BOOT):
            boot[i] += part[rng.integers(0, len(part), len(part))].sum(axis=0) / len(values)
    return values.mean(axis=0), boot


def interval(estimate, boot):
    low, high = np.quantile(boot, [0.025, 0.975])
    return [float(estimate), float(low), float(high)]


def analyse(results, datasets, rng):
    """results: list of (versions, classes, QUERY) arrays in the order of VERSIONS."""
    output = {}
    for label, names in COMPARISONS.items():
        index = [VERSIONS.index(name) for name in names]
        parts = [result[index].astype(float) for result in results]
        means = np.array([100 * part.mean(axis=(1, 2)) for part in parts])
        after = means.max(axis=1) - means[:, 0]
        real = np.array([split_gain(part, rng) for part in parts])
        estimate, boot = bootstrap_means(np.column_stack([after, real]), datasets, rng)
        entry = dict(chosen_after_the_fact=float(estimate[0]),
                     real_gain=interval(estimate[1], boot[:, 1]))
        if len(names) == 2:
            moments = np.array([difference_moments(part) for part in parts])
            estimate, boot = bootstrap_means(moments, datasets, rng)
            entry["ceiling"] = interval(ceiling(*estimate), ceiling(boot[:, 0], boot[:, 1]))
            entry["sd_measured"] = float(moments[:, 0].std())
            entry["sd_true"] = float(math.sqrt(max(estimate[1] - estimate[0] ** 2, 0.0)))
        output[label] = entry
    return output


def verdict(entry):
    gain, top = entry["real_gain"], entry["ceiling"]
    if gain[0] >= MIN_GAIN and gain[1] > 0:
        return ("ROOM: the better version can partly be predicted per task. A task embedding "
                "such as Task2Vec is worth trying.")
    if gain[2] < MIN_GAIN:
        return (f"NO ROOM: even with the labels of half the query images, choosing per task gains "
                f"less than {MIN_GAIN:g} points. A support-only embedding knows less than that; "
                "keep the fixed 2.5.")
    return (f"UNCLEAR: the real gain could be on either side of {MIN_GAIN:g} points (estimated "
            f"ceiling {top[0]:.2f}).")


# ---- evaluation ----

@torch.no_grad()
def query_results(learner, task, gammas):
    """1 for every correctly classified query image, as (classes, QUERY)."""
    fast = adapt_task(learner, task, gammas)
    query, targets, _ = task.query_set
    logits = learner.learner.forward_weights(query.to(learner.dev), fast)
    # Same six decimals as the scorer, so accuracies match the earlier CSVs.
    probabilities = np.round(logits.softmax(1).double().cpu().numpy(), 6)
    targets = targets.numpy()
    order = np.argsort(targets, kind="stable")
    if not np.array_equal(targets[order], np.repeat(np.arange(task.num_ways), QUERY)):
        raise ValueError(f"Expected {QUERY} query images per class")
    return (probabilities.argmax(1) == targets)[order].reshape(task.num_ways, QUERY)


def read_gammas(path, layers, val_names):
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    if saved["layers"] != layers:
        raise ValueError("--gammas_json was made for other layers")
    missing = [name for name in val_names if f"layer:{name}" not in saved["gammas"]]
    if missing:
        raise ValueError(f"--gammas_json has no gammas learned without {missing}")
    return {name: saved["gammas"][f"layer:{name}"] for name in val_names}


def check_reference(path, rows):
    with open(path, newline="", encoding="utf-8") as handle:
        reference = [row for row in csv.DictReader(handle) if row["group"] == "val"]
    shape = lambda row: (row["dataset"], int(row["num_ways"]), int(row["num_shots"]))
    if [shape(row) for row in reference] != [shape(row) for row in rows]:
        return "not comparable: other tasks"
    gaps = [100 * float(np.mean([r[ours] - float(q[theirs]) for r, q in zip(rows, reference)]))
            for ours, theirs in (("acc_2.5", "acc_2p5"), ("acc_layer", "acc_layer_left_out"))]
    return (f"same tasks; mean accuracy differs by {gaps[0]:+.3f} (2.5) and "
            f"{gaps[1]:+.3f} (per layer) points")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_metadata", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--gammas_json", required=True)
    parser.add_argument("--reference_csv", help="CSV of learn_gamma_per_layer.py")
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, required=True, help="Training data/split seed")
    parser.add_argument("--val_tasks", type=int, default=300, help="Tasks per validation dataset")
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args(argv)

    try:
        metadata = read_run_metadata(args.run_metadata, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for path in filter(None, (args.gammas_json, args.reference_csv)):
        if not Path(path).is_file():
            parser.error(f"File not found: {path}")
    if args.val_tasks < 2:
        parser.error("--val_tasks must be at least 2")
    output = Path(args.out_csv)
    if output.suffix.lower() != ".csv":
        parser.error("--out_csv must have a .csv extension")
    images_path, summary_path = output.with_suffix(".npz"), output.with_suffix(".summary.json")
    if any(path.exists() for path in (output, images_path, summary_path)):
        parser.error("CSV, npz and summary must be new files")
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    learner = MyLearner()
    learner.load(args.checkpoint, eval_gamma=1.0)  # gamma comes only from adapt_task()
    validate_checkpoint_config(learner.config)
    check_run_config(learner.config, metadata["baseline_config"])
    infos = prepare_datasets_information(args.input_data_dir,
                                         learner.config["validation_datasets"], args.seed, False)
    check_recreated_split(infos, metadata)
    val_sets = create_datasets(infos[1], args.image_size)  # training and test sets are not loaded
    val_names = [dataset.name for dataset in val_sets]
    layers = layer_names(learner.transport)
    learned = {name: torch.tensor(values, dtype=torch.float32, device=learner.dev)
               for name, values in read_gammas(args.gammas_json, layers, val_names).items()}
    constants = {name: torch.full((len(layers),), value, device=learner.dev)
                 for name, value in CONSTANTS.items()}
    expected = len(val_sets) * args.val_tasks
    print(f"Seed {args.seed}: {expected} tasks from {val_names}; versions {VERSIONS}", flush=True)

    rows, results = [], []
    loader = CompetitionDataLoader(val_sets, ANY_SHAPE, args.seed + 40000, test_generator=True)
    with observational_diagnostics(learner):
        for task in loader.generator(args.val_tasks):
            vectors = dict(constants, layer=learned[task.dataset])
            result = np.stack([query_results(learner, task, vectors[name]) for name in VERSIONS])
            results.append(result)
            rows.append(dict(task_id=len(rows) + 1, dataset=task.dataset, num_ways=task.num_ways,
                             num_shots=task.num_shots,
                             **{f"acc_{name}": float(result[i].mean())
                                for i, name in enumerate(VERSIONS)}))
            if len(rows) % 50 == 0 or len(rows) == expected:
                print(f"{len(rows)}/{expected} tasks ({task.dataset}); "
                      f"{time.perf_counter() - started:.0f}s", flush=True)

    # Save the measurements before the statistics, so nothing has to be run twice.
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(images_path, versions=np.array(VERSIONS),
                        dataset=np.array([row["dataset"] for row in rows]),
                        num_ways=np.array([row["num_ways"] for row in rows]),
                        num_shots=np.array([row["num_shots"] for row in rows]),
                        # (versions, images): tasks one after another, classes in order
                        correct=np.concatenate([r.reshape(len(VERSIONS), -1) for r in results],
                                               axis=1))

    datasets = np.array([row["dataset"] for row in rows])
    analysis = analyse(results, datasets, np.random.default_rng(20261222))
    show = lambda value: f"{value[0]:+.2f} [{value[1]:+.2f}, {value[2]:+.2f}]"

    print("\n1) Mean accuracy (%)")
    accuracy = {name: 100 * float(np.mean([row[f"acc_{name}"] for row in rows]))
                for name in VERSIONS}
    print("   " + ", ".join(f"{name}: {value:.2f}" for name, value in accuracy.items()))

    print("\n2) Gain over the fixed 2.5 in points [95% interval over tasks]")
    print("choice per task".ljust(26) + "after the fact".rjust(15)
          + "real gain (A -> B)".rjust(24) + "ceiling".rjust(24))
    for label, entry in analysis.items():
        print(label.ljust(26) + f"{entry['chosen_after_the_fact']:+.2f}".rjust(15)
              + show(entry["real_gain"]).rjust(24)
              + (show(entry["ceiling"]) if "ceiling" in entry else "-").rjust(24))

    main_entry = analysis[MAIN]
    lines = [verdict(main_entry),
             f"Per-task difference, per layer minus 2.5: SD {main_entry['sd_measured']:.2f} points "
             f"measured, {main_entry['sd_true']:.2f} after removing query-sampling noise."]
    others = [label for label, entry in analysis.items()
              if label != MAIN and entry["real_gain"][0] >= MIN_GAIN and entry["real_gain"][1] > 0]
    lines.append("Other choices with a real gain of at least "
                 f"{MIN_GAIN:g} points: " + (", ".join(others) if others else "none"))
    lines.append("Reference CSV: " + (check_reference(args.reference_csv, rows)
                                      if args.reference_csv else "not given"))
    lines.append("One checkpoint only. The intervals cover task sampling, not training variability.")
    print("\nREADING")
    for line in lines:
        print(" -", line)

    checkpoint = Path(args.checkpoint)
    checkpoint = checkpoint / "max-va.pth" if checkpoint.is_dir() else checkpoint
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), split_seed=args.seed,
                   arguments=vars(args), checkpoint_sha256=sha256_file(checkpoint),
                   gammas_sha256=sha256_file(args.gammas_json), validation_datasets=val_names,
                   accuracy_percent=accuracy, gains_points=analysis, n_splits=N_SPLITS,
                   reading=lines, elapsed_seconds=time.perf_counter() - started)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {output}, {images_path.name} and {summary_path.name}; "
          f"{summary['elapsed_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()

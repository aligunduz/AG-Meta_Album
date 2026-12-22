#!/usr/bin/env python3
r"""Does gamma > 1 help only on NEW datasets, or on the training datasets too?

One frozen LR-only-TC checkpoint, no training, no meta-test data. Put this file
beside eval_beta_sweep.py in baselines/fo_proto_tclrsgmaml and run from the
AG-Meta_Album repository root:

    python baselines/fo_proto_tclrsgmaml/eval_gamma_familiarity.py \
        --checkpoint /path/to/seed93/model/max-va.pth \
        --run_metadata /path/to/seed93/run_metadata.json \
        --input_data_dir /content/meta_album_final --seed 93 \
        --out_csv /content/gamma_familiarity_seed93.csv

Task shapes are read from the checkpoint's own config, so they are exactly the
ones of the training run:

    train   training datasets,        train_config (5-way 10-shot)
    val     meta-validation datasets, valid_config (5-way 5-shot)

With --shape any, both groups instead use the any-way any-shot shape of the gamma
grid (2-20 ways, 1-20 shots). The shape must be the same in both groups: otherwise
a difference could come from the shape and not from the datasets being new.
Meta-test datasets are never loaded, whatever the shape.

For every task, three possible "is this new?" signals use the support set only:

    distance         Euclidean distance from the mean support embedding to the
                     nearest training-dataset center; y = max(0, distance - r)
    cosine_distance  the same with cosine distance
    support_loss     support loss before adaptation, divided by log(ways)

By default training tasks have 10 shots and validation tasks 5, and a mean of fewer
images is noisier. The signals then use the same number of images per class in both
groups (the smaller of the two shots); adaptation still uses the full support set.
With --shape any, both groups follow the same shot distribution, so the signals use
the full support set.

The centers and r come from separate reference tasks of the training datasets:
a center is the mean of the task embeddings of one dataset, and r is the median
distance of a reference task to the center of its own dataset (left out of that
center). Adaptation uses eval_beta_sweep.evaluate_task unchanged, so gamma scales
only the low-rank correction and every gamma restarts from the checkpoint.

Outputs (new files): a per-task CSV and <out_csv stem>.summary.json.
"""
import argparse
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

from eval_beta_sweep import (MyLearner, evaluate_task, gamma_field,  # noqa: E402
                             parse_gammas, validate_checkpoint_config)
from eval_beta_validation import (check_recreated_split, check_run_config,  # noqa: E402
                                  read_run_metadata, sha256_file)
from helpers_fo_proto_tclrsgmaml import prototype_head  # noqa: E402
from cdmetadl.helpers.general_helpers import prepare_datasets_information  # noqa: E402
from cdmetadl.ingestion.image_dataset import create_datasets  # noqa: E402
from cdmetadl.ingestion.data_generator import CompetitionDataLoader  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ANY_SHAPE = dict(N=None, min_N=2, max_N=20, k=None, min_k=1, max_k=20,
                 query_images_per_class=20)
DEFAULT_GAMMAS = "0.5,1,1.5,2,2.5,3,4"
GROUPS = ("train", "val")
SIGNALS = ("distance", "cosine_distance", "support_loss")
LOW, HIGH = 1.0, 2.5  # the training gamma and the gamma used at test
N_BOOT = 4000


@torch.no_grad()
def support_signals(learner, task, shots):
    """Mean support embedding and normalized support loss of the prototype start,
    from the first `shots` support images of each class (the support is shuffled)."""
    images, labels, _ = task.support_set
    keep = torch.cat([(labels == c).nonzero().flatten()[:shots] for c in range(task.num_ways)])
    images, labels = images[keep].to(learner.dev), labels[keep].to(learner.dev)
    encoder = learner.learner
    features = encoder.forward_weights(images, list(encoder.parameters()), embedding=True)
    weight, bias = prototype_head(features, labels, task.num_ways)
    loss = F.cross_entropy(F.linear(features, weight, bias), labels).item()
    return features.mean(0).double().cpu().numpy(), loss / math.log(task.num_ways)


def cosine_distances(centers, embedding):
    norms = np.linalg.norm(centers, axis=1) * np.linalg.norm(embedding)
    return 1.0 - centers @ embedding / np.maximum(norms, 1e-12)


def build_centers(learner, datasets, shape, seed, tasks_per_dataset, shots):
    """One center per training dataset, and the typical own-center distance r."""
    embeddings = {}
    # Only the support set is needed, so load as few query images as possible.
    loader = CompetitionDataLoader(datasets, dict(shape, query_images_per_class=1), seed,
                                   test_generator=True)
    for task in loader.generator(tasks_per_dataset):
        embedding, _ = support_signals(learner, task, shots)
        embeddings.setdefault(task.dataset, []).append(embedding)
    names = list(embeddings)
    centers, own_distances = [], []
    for name in names:
        values = np.stack(embeddings[name])
        centers.append(values.mean(0))
        left_out = (values.sum(0) - values) / (len(values) - 1)
        own_distances.extend(np.linalg.norm(values - left_out, axis=1))
    return names, np.stack(centers), float(np.median(own_distances))


def curve(rows, gammas):
    """Mean accuracy (%) per gamma and the best gamma (the smallest one on ties)."""
    means = [100 * float(np.mean([row[gamma_field(g)] for row in rows])) for g in gammas]
    return means, gammas[int(np.argmax(means))]


def paired_gain(rows, rng):
    """accuracy(gamma=2.5) - accuracy(gamma=1) in points, with a 95% bootstrap CI.

    Tasks are resampled within each dataset, so dataset weights stay fixed."""
    by_dataset = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(
            100 * (row[gamma_field(HIGH)] - row[gamma_field(LOW)]))
    boot = np.zeros(N_BOOT)
    for values in by_dataset.values():
        values = np.asarray(values)
        draws = rng.integers(0, len(values), size=(N_BOOT, len(values)))
        boot += values[draws].sum(axis=1) / len(rows)
    mean = float(np.mean(np.concatenate([np.asarray(v) for v in by_dataset.values()])))
    low, high = np.quantile(boot, [0.025, 0.975])
    return mean, float(low), float(high)


def shape_label(shape):
    if shape["N"] is None:
        return (f"{shape['min_N']}-{shape['max_N']} ways, "
                f"{shape['min_k']}-{shape['max_k']} shots")
    return f"{shape['N']}-way {shape['k']}-shot"


def reading(best, auc, any_shape):
    """Plain-language reading. The cut-offs were fixed before seeing any result."""
    if any_shape and best["train"] > 1.5:
        lines = ["TASK SHAPE: with any-way any-shot tasks the training datasets prefer a larger "
                 "gamma too, so the shape explains at least part of the effect."]
    elif any_shape and best["val"] <= 1.5:
        lines = ["UNEXPECTED: new datasets do not prefer a larger gamma here, unlike in the gamma "
                 "grid. Check the run before using it."]
    elif best["train"] > 1.5:
        lines = ["UNDERTRAINED TRANSFORM: training tasks themselves prefer a larger gamma, so "
                 "novelty is not needed to explain it."]
    elif best["val"] > 1.5:
        lines = ["NOVELTY: familiar datasets prefer gamma near 1, new ones prefer a larger gamma."]
    else:
        lines = ["TASK SHAPE: gamma near 1 is best on new datasets too, as long as the tasks are "
                 "5-way 5-shot. The 2.5 found on any-way any-shot validation tasks then comes from "
                 "the varying ways and shots, not from new datasets."]
    good = [name for name in SIGNALS if auc[name] >= 0.9]
    lines.append("Signals that separate new from familiar tasks (AUC >= 0.90): "
                 + (", ".join(good) if good else "none"))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_metadata", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, required=True, help="Training data/split seed")
    parser.add_argument("--shape", choices=("protocol", "any"), default="protocol",
                        help="protocol: 5-way 10-shot train, 5-way 5-shot val; "
                             "any: any-way any-shot for both")
    parser.add_argument("--gammas", default=DEFAULT_GAMMAS, help="Must contain 1 and 2.5")
    parser.add_argument("--train_tasks", type=int, default=100, help="Tasks per training dataset")
    parser.add_argument("--val_tasks", type=int, default=600, help="Tasks per validation dataset")
    parser.add_argument("--reference_tasks", type=int, default=30,
                        help="Tasks per training dataset used only for the centers and r")
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args(argv)

    try:
        gammas = parse_gammas(args.gammas)
        metadata = read_run_metadata(args.run_metadata, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if HIGH not in gammas:
        parser.error("--gammas must contain 2.5")
    if min(args.train_tasks, args.val_tasks) < 1 or args.reference_tasks < 2:
        parser.error("Task counts must be positive, and --reference_tasks at least 2")
    output = Path(args.out_csv)
    if output.suffix.lower() != ".csv":
        parser.error("--out_csv must have a .csv extension")
    partial = output.with_suffix(".partial.csv")
    summary_path = output.with_suffix(".summary.json")
    if output.exists() or summary_path.exists():
        parser.error("CSV and companion summary must be new files")
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    learner = MyLearner()
    learner.load(args.checkpoint)
    validate_checkpoint_config(learner.config)
    check_run_config(learner.config, metadata["baseline_config"])
    saved_beta = learner.transport.beta
    any_shape = args.shape == "any"
    if any_shape:
        train_shape = val_shape = ANY_SHAPE
        signal_shots = ANY_SHAPE["max_k"]  # i.e. the full support set
    else:
        train_shape, val_shape = learner.config["train_config"], learner.config["valid_config"]
        if (train_shape["N"], train_shape["k"], val_shape["N"], val_shape["k"]) != (5, 10, 5, 5):
            raise ValueError("Expected 5-way 10-shot training and 5-way 5-shot validation, got "
                             f"{train_shape} and {val_shape}")
        signal_shots = min(train_shape["k"], val_shape["k"])

    infos = prepare_datasets_information(args.input_data_dir,
                                         learner.config["validation_datasets"], args.seed, False)
    check_recreated_split(infos, metadata)
    train_sets = create_datasets(infos[0], args.image_size)
    val_sets = create_datasets(infos[1], args.image_size)  # infos[2] (meta-test) is never loaded
    print(f"Seed {args.seed}: {len(train_sets)} training datasets, {shape_label(train_shape)}; "
          f"validation {list(infos[1])}, {shape_label(val_shape)}; "
          f"gammas {[f'{g:g}' for g in gammas]}", flush=True)

    print("Computing the training-dataset centers...", flush=True)
    names, centers, radius = build_centers(learner, train_sets, train_shape, args.seed + 20000,
                                           args.reference_tasks, signal_shots)
    print(f"{len(names)} centers; typical own-center distance r = {radius:.4f}; "
          f"{time.perf_counter() - started:.0f}s", flush=True)

    # Fresh episode seeds: neither the training nor the checkpoint-selection tasks.
    plan = (("train", train_sets, train_shape, args.seed + 30000, args.train_tasks),
            ("val", val_sets, val_shape, args.seed + 40000, args.val_tasks))
    expected = sum(len(datasets) * count for _, datasets, _, _, count in plan)
    fields = (["group", "task_id", "dataset", "num_ways", "num_shots", "nearest_center",
               "distance", "y", "cosine_distance", "support_loss", "acc_steps0"]
              + [gamma_field(g) for g in gammas])
    rows = []
    # Rows go to <name>.partial.csv first, so an interrupted run keeps what it finished.
    with open(partial, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group, datasets, shape, episode_seed, count in plan:
            loader = CompetitionDataLoader(datasets, shape, episode_seed, test_generator=True)
            for task in loader.generator(count):
                embedding, support_loss = support_signals(learner, task, signal_shots)
                distances = np.linalg.norm(centers - embedding, axis=1)
                nearest = int(distances.argmin())
                row = evaluate_task(learner, task, len(rows) + 1, gammas)
                row.update(group=group, nearest_center=names[nearest],
                           distance=float(distances[nearest]),
                           y=max(0.0, float(distances[nearest]) - radius),
                           cosine_distance=float(cosine_distances(centers, embedding).min()),
                           support_loss=support_loss)
                writer.writerow(row)
                rows.append(row)
                if len(rows) % 100 == 0:
                    handle.flush()
                    print(f"{len(rows)}/{expected} tasks ({group}, {task.dataset}); "
                          f"{time.perf_counter() - started:.0f}s", flush=True)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} tasks, got {len(rows)}")
    if learner.transport.beta != saved_beta:
        raise RuntimeError("lrsg.beta was not restored")
    os.replace(partial, output)

    # ---- summary ----
    rng = np.random.default_rng(20261222)
    selected = {group: [row for row in rows if row["group"] == group] for group in GROUPS}
    best, summary = {}, {}
    print("\n1) Accuracy (%) per gamma")
    print("group".ljust(8) + "n".rjust(6) + "".join(f"{g:g}".rjust(8) for g in gammas)
          + "   best   2.5 minus 1 [95% CI]")
    for group in GROUPS:
        means, best[group] = curve(selected[group], gammas)
        gain = paired_gain(selected[group], rng)
        summary[group] = dict(n=len(selected[group]), best_gamma=best[group], gain_2p5_minus_1=gain,
                              accuracy_percent={f"{g:g}": m for g, m in zip(gammas, means)})
        print(group.ljust(8) + f"{len(selected[group])}".rjust(6)
              + "".join(f"{m:.2f}".rjust(8) for m in means) + f"{best[group]:g}".rjust(7)
              + f"   {gain[0]:+.2f} [{gain[1]:+.2f}, {gain[2]:+.2f}]")

    print("\n2) Can a signal tell new (val) from familiar (train)? AUC 0.5 = no, 1.0 = perfectly")
    familiar, new = selected["train"], selected["val"]
    is_new = [0] * len(familiar) + [1] * len(new)
    auc = {}
    for signal in SIGNALS:
        auc[signal] = float(roc_auc_score(is_new, [row[signal] for row in familiar + new]))
        print(f"{signal:>16}: AUC {auc[signal]:.3f}; median familiar "
              f"{np.median([row[signal] for row in familiar]):.4f}, "
              f"new {np.median([row[signal] for row in new]):.4f}")

    print("\n3) Ruler or switch? Among new tasks, does a larger signal mean a larger gain from gamma 2.5?")
    gains = [100 * (row[gamma_field(HIGH)] - row[gamma_field(LOW)]) for row in new]
    ruler = {}
    for signal in SIGNALS:
        rho = float(spearmanr([row[signal] for row in new], gains)[0])
        ruler[signal] = rho if math.isfinite(rho) else None
        print(f"{signal:>16}: Spearman {rho:+.3f}   (near 0 = switch, clearly positive = ruler)")

    print("\n4) Per dataset (familiar first, then new)")
    print("dataset".ljust(12) + "group".ljust(8) + "n".rjust(5) + "median y".rjust(11)
          + "loss".rjust(8) + "best".rjust(6) + "2.5-1".rjust(8))
    per_dataset = {}
    for group in GROUPS:
        for dataset in sorted({row["dataset"] for row in selected[group]}):
            part = [row for row in selected[group] if row["dataset"] == dataset]
            _, best_here = curve(part, gammas)
            gain = float(np.mean([100 * (row[gamma_field(HIGH)] - row[gamma_field(LOW)])
                                  for row in part]))
            entry = dict(group=group, n=len(part), best_gamma=best_here, gain_2p5_minus_1=gain,
                         median_y=float(np.median([row["y"] for row in part])),
                         median_support_loss=float(np.median([row["support_loss"] for row in part])))
            per_dataset[dataset] = entry
            print(dataset.ljust(12) + group.ljust(8) + f"{len(part)}".rjust(5)
                  + f"{entry['median_y']:.3f}".rjust(11)
                  + f"{entry['median_support_loss']:.3f}".rjust(8)
                  + f"{best_here:g}".rjust(6) + f"{gain:+.2f}".rjust(8))

    lines = reading(best, auc, any_shape)
    print("\nREADING")
    for line in lines:
        print(" -", line)
    print(" - One checkpoint only. The CIs cover task sampling, not training variability.")

    checkpoint = Path(args.checkpoint)
    checkpoint = checkpoint / "max-va.pth" if checkpoint.is_dir() else checkpoint
    info = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), split_seed=args.seed,
                gammas=list(gammas), arguments=vars(args), checkpoint_sha256=sha256_file(checkpoint),
                train_shape=train_shape, val_shape=val_shape, signal_shots=signal_shots,
                training_datasets=names, validation_datasets=list(infos[1]), radius=radius,
                groups=summary, auc_new_vs_familiar=auc, spearman_signal_vs_gain_on_new=ruler,
                per_dataset=per_dataset, reading=lines,
                elapsed_seconds=time.perf_counter() - started)
    summary_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {output} and {summary_path}; {info['elapsed_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()

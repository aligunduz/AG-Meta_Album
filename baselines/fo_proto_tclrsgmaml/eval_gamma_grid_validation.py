#!/usr/bin/env python3
r"""Validation-only gamma grid for one frozen LR-only-TC checkpoint (one data seed).

Put this file beside eval_beta_sweep.py in baselines/fo_proto_tclrsgmaml.
It generalizes eval_beta_validation.py (which compares gamma 1 and 2 only) to a
grid, and reuses its checks and eval_beta_sweep.evaluate_task unchanged.
Run from the AG-Meta_Album repository root, one seed per call:

    python baselines/fo_proto_tclrsgmaml/eval_gamma_grid_validation.py \
        --checkpoint /path/to/seed93/model/max-va.pth \
        --run_metadata /path/to/seed93/run_metadata.json \
        --input_data_dir /content/meta_album_final --seed 93 \
        --gammas 0,0.5,1,1.5,2,2.5,3,3.5,4 --tasks_per_dataset 600 \
        --out_csv /content/gamma_grid_validation_seed93.csv

Only the run's meta-VALIDATION domains are built (split seed = the training
run's data seed); no meta-test dataset is loaded and no meta-test task is
generated. Episodes use the final test shape (2-20 ways, 1-20 shots, 20 query
images/class, image size 128) with episode seed = data seed + 10000, the same
"variable" protocol as eval_beta_validation.py and
eval_checkpoints_validation.py. Every gamma adapts the same task tensors and
restarts from the loaded checkpoint; only transport.beta is scaled
(eval_beta_sweep.scaled_low_rank), so the checkpoint is never modified.

Outputs (new files only): the per-task CSV (acc_steps0 and one acc_gamma_<g>
column per gamma, fractions) and <out_csv stem>.summary.json with means in
percent (raw and normalized accuracy) overall, per domain and per shot bin,
the per-seed argmax, and hashes of the checkpoint and source files.
--run_metadata is optional: without it the split is still recreated from the
seed, but the domain-overlap and config checks are skipped (a warning says so).
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import platform
import sys
import time

EPISODES = dict(N=None, min_N=2, max_N=20, k=None, min_k=1, max_k=20,
                query_images_per_class=20)
DEFAULT_GAMMAS = "0,0.5,1,1.5,2,2.5,3,3.5,4"
ID_FIELDS = ("task_id", "dataset", "num_ways", "num_shots")
SHOT_BINS = (("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20))


def normalized_accuracy(acc, ways):
    """Chance-corrected accuracy, as in the paper's NAcc: (acc - 1/N) / (1 - 1/N)."""
    chance = 1.0 / ways
    return (acc - chance) / (1.0 - chance)


def summarize(rows, columns, gammas, gamma_field):
    import numpy as np
    groups = {"ALL": rows}
    for domain in sorted({r["dataset"] for r in rows}):
        groups[f"domain:{domain}"] = [r for r in rows if r["dataset"] == domain]
    for label, low, high in SHOT_BINS:
        groups[f"shot:{label}"] = [r for r in rows if low <= r["num_shots"] <= high]
    result = {}
    for name, selected in groups.items():
        if not selected:
            continue
        entry = {"n": len(selected)}
        for column in columns:
            entry[f"{column}_percent"] = float(100 * np.mean([r[column] for r in selected]))
            entry[f"n{column}_percent"] = float(100 * np.mean(
                [normalized_accuracy(r[column], r["num_ways"]) for r in selected]))
        result[name] = entry
    means = [result["ALL"][f"{gamma_field(g)}_percent"] for g in gammas]
    best = int(np.argmax(means))  # first index on ties, i.e. the smallest gamma
    result["ALL"]["argmax_gamma"] = gammas[best]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_metadata", help="Training run's run_metadata.json (recommended)")
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, required=True, help="Training data/split seed")
    parser.add_argument("--episode_seed", type=int, help="Defaults to seed + 10000")
    parser.add_argument("--tasks_per_dataset", type=int, default=600)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--gammas", default=DEFAULT_GAMMAS,
                        help="Comma-separated multipliers of the saved lrsg.beta; must contain 1")
    args = parser.parse_args(argv)
    episode_seed = args.seed + 10000 if args.episode_seed is None else args.episode_seed
    if not (0 <= args.seed < 2**32 and 0 <= episode_seed < 2**32):
        parser.error("Seeds must be uint32")
    if episode_seed == args.seed or args.tasks_per_dataset < 1 or args.image_size < 1:
        parser.error("Use an episode_seed different from seed, and positive sizes")
    output = Path(args.out_csv)
    summary_path = output.with_suffix(".summary.json")
    if output.suffix.lower() != ".csv":
        parser.error("--out_csv must have a .csv extension")
    if output.exists() or summary_path.exists():
        parser.error("CSV and companion summary must be new files")

    baseline_dir = Path(__file__).resolve().parent
    if not (baseline_dir / "eval_beta_sweep.py").is_file():
        parser.error("Put this file in baselines/fo_proto_tclrsgmaml beside eval_beta_sweep.py")
    sys.path.insert(0, str(baseline_dir.parents[1]))
    sys.path.insert(0, str(baseline_dir))
    from eval_beta_sweep import (MyLearner, evaluate_task, gamma_field, new_output_csv,
                                 parse_gammas, validate_checkpoint_config)
    from eval_beta_validation import (check_recreated_split, check_run_config,
                                      read_run_metadata, sha256_file)
    from cdmetadl.helpers.general_helpers import prepare_datasets_information
    from cdmetadl.ingestion.image_dataset import create_datasets
    from cdmetadl.ingestion.data_generator import CompetitionDataLoader
    import numpy as np
    import torch

    try:
        gammas = parse_gammas(args.gammas)
    except ValueError as exc:
        parser.error(str(exc))
    metadata = None
    if args.run_metadata:
        try:
            metadata = read_run_metadata(args.run_metadata, args.seed)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        print("WARNING: no --run_metadata; split overlap and config checks skipped.", flush=True)

    started = time.perf_counter()
    learner = MyLearner()
    learner.load(args.checkpoint)
    validate_checkpoint_config(learner.config)
    if metadata is not None:
        check_run_config(learner.config, metadata["baseline_config"])
    saved_beta = learner.transport.beta
    infos = prepare_datasets_information(args.input_data_dir,
                                         learner.config["validation_datasets"], args.seed, False)
    if metadata is not None:
        check_recreated_split(infos, metadata)
    validation_domains = list(infos[1])
    test_domains = set(infos[2])
    if set(validation_domains) & test_domains:
        raise ValueError("Validation and test domains overlap")
    datasets = create_datasets(infos[1], args.image_size)  # ONLY meta-validation domains
    expected = len(datasets) * args.tasks_per_dataset
    if not expected:
        raise ValueError("No meta-validation datasets")
    loader = CompetitionDataLoader(datasets, EPISODES, episode_seed, test_generator=True)
    columns = ("acc_steps0",) + tuple(gamma_field(g) for g in gammas)
    fields = ID_FIELDS + columns
    print(f"Seed {args.seed}: saved beta={saved_beta:g}; validation domains {validation_domains}; "
          f"{expected} tasks; episode_seed={episode_seed}; gammas={[f'{g:g}' for g in gammas]}",
          flush=True)

    source_paths = [baseline_dir / name for name in (
        "eval_gamma_grid_validation.py", "eval_beta_validation.py", "eval_beta_sweep.py",
        "eval_inner_steps.py", "model.py", "helpers_fo_proto_tclrsgmaml.py",
        "low_rank_transport.py", "task_transport.py", "network.py")]
    checkpoint_file = (Path(args.checkpoint) / "max-va.pth"
                       if Path(args.checkpoint).is_dir() else Path(args.checkpoint))
    info = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                split="meta-validation", split_seed=args.seed, episode_seed=episode_seed,
                tasks_per_dataset=args.tasks_per_dataset, episode_config=EPISODES,
                image_size=args.image_size, gammas=list(gammas),
                validation_domains=validation_domains,
                checkpoint_path=str(checkpoint_file.resolve()),
                checkpoint_sha256=sha256_file(checkpoint_file),
                run_metadata_path=str(Path(args.run_metadata).resolve()) if args.run_metadata else None,
                saved_beta=saved_beta, checkpoint_config=learner.config,
                source_sha256={str(p): sha256_file(p) for p in source_paths if p.is_file()},
                runtime=dict(python=platform.python_version(), pytorch=torch.__version__,
                             cuda=torch.version.cuda, numpy=np.__version__,
                             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with new_output_csv(output) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for task_id, task in enumerate(loader.generator(args.tasks_per_dataset), 1):
            row = evaluate_task(learner, task, task_id, gammas)
            writer.writerow(row)
            rows.append(row)
            if task_id % 100 == 0:
                handle.flush()
                print(f"{task_id}/{expected} tasks; {time.perf_counter() - started:.0f}s", flush=True)
        counts = Counter(r["dataset"] for r in rows)
        if len(rows) != expected or counts != Counter({d: args.tasks_per_dataset for d in validation_domains}):
            raise ValueError("Validation task count/domain mismatch")
        if learner.transport.beta != saved_beta:
            raise RuntimeError("lrsg.beta was not restored")
        info.update(summary=summarize(rows, columns, gammas, gamma_field),
                    elapsed_seconds=time.perf_counter() - started,
                    evidence_scope="Validation tuning for one checkpoint; pick one gamma from the "
                                   "mean over all three data seeds, then test only that gamma")
        with new_output_csv(summary_path) as summary_handle:
            json.dump(info, summary_handle, ensure_ascii=False, indent=2, allow_nan=False)

    total = info["summary"]["ALL"]
    print("\nValidation accuracy (%), tasks weighted equally:")
    for column in columns:
        print(f"  {column.replace('acc_', ''):>12}: {total[f'{column}_percent']:.3f}   "
              f"NAcc {total[f'n{column}_percent']:.3f}")
    print(f"Argmax for this seed: gamma={total['argmax_gamma']:g}")
    print(f"Wrote {output} and {summary_path}")


if __name__ == "__main__":
    main()

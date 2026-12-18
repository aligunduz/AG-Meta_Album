#!/usr/bin/env python3
r"""Validation-only diagnostic of the step checkpoints of one LR-only-TC run.

Needs a run trained with ``experiment_config.save_all_checkpoints = true``:
``<run_dir>/model/checkpoints/index.json`` with ``step_XXXXX/max-va.pth`` files,
and ``<run_dir>/run_metadata.json``. Run from the repository root, one run
(= one data seed) per call:

    python baselines/fo_proto_tclrsgmaml/eval_checkpoints_validation.py \
        --run_dir /content/drive/MyDrive/.../outputs/fo_proto_tclrsgmaml_allckpt_final_data_seed_93 \
        --input_data_dir /content/meta_album_final \
        --out_dir /content/drive/MyDrive/.../outputs/checkpoint_validation

Only the run's own meta-VALIDATION domains are used (split seed = the run's
data seed); no meta-test task is generated. Two episode protocols:

* ``fixed``: the training-time validation tasks themselves. The checkpoint's
  ``valid_config`` (5-way 5-shot, 20 queries/class), episode seed = data seed,
  the mixed-domain generator that ingestion uses, ``validation_tasks`` (300)
  tasks. Its gamma=1 accuracy should reproduce ``index.json`` (parity check).
* ``variable``: the final test episode shape (2-20 ways, 1-20 shots,
  20 queries/class), episode seed = data seed + 10000, ``tasks_per_dataset``
  per domain (default 600, i.e. 1,800). The first ``subset_per_dataset``
  (default 100) tasks of every domain form a fixed 300-task subset
  (``in_subset`` column; summary view ``variable_subset``).

Every task is generated ONCE and evaluated by every checkpoint with three
settings on the same tensors, each restarting from that checkpoint's weights:

* ``steps0``: prototype start of the checkpoint encoder (no adaptation),
* ``gamma0``: five inner steps, learned scalar gates, low-rank correction off,
* ``gamma1``: five inner steps, the trained update (saved beta x 1).

Outputs, new files only, in ``out_dir``:

* ``<run>__ckpt_validation_tasks.csv``: one row per (protocol, task, step),
  raw and normalized accuracy for the three settings,
* ``<run>__ckpt_validation_summary.csv``: means in percent, tasks weighted
  equally, by view (fixed / variable / variable_subset), group (ALL and shot
  bins), step and setting,
* ``<run>__ckpt_validation.json``: settings, hashes, parity and the step each
  view would select (highest gamma1 mean accuracy, earliest step on ties).
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

BASELINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASELINE_DIR.parents[1]))
sys.path.insert(0, str(BASELINE_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_beta_sweep import MyLearner, evaluate_task, new_output_csv  # noqa: E402
from eval_inner_steps import validate_checkpoint_config  # noqa: E402
from eval_beta_validation import (check_recreated_split, check_run_config,  # noqa: E402
                                  read_run_metadata, sha256_file)
from cdmetadl.helpers.general_helpers import prepare_datasets_information  # noqa: E402
from cdmetadl.ingestion.image_dataset import create_datasets  # noqa: E402
from cdmetadl.ingestion.data_generator import CompetitionDataLoader  # noqa: E402

VARIABLE_EPISODES = dict(N=None, min_N=2, max_N=20, k=None, min_k=1, max_k=20,
                         query_images_per_class=20)
GAMMAS = (0.0, 1.0)
SETTINGS = (("steps0", "acc_steps0"), ("gamma0", "acc_gamma_0"), ("gamma1", "acc_gamma_1"))
SHOT_BINS = (("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20))
TASK_FIELDS = (("protocol", "step", "task_id", "dataset", "num_ways", "num_shots",
                "in_subset", "fingerprint")
               + tuple(f"acc_{name}" for name, _ in SETTINGS)
               + tuple(f"nacc_{name}" for name, _ in SETTINGS))
SUMMARY_FIELDS = ("view", "group", "step", "setting", "n", "acc_percent", "nacc_percent")
PARITY_WARN_PP = 0.2


def shot_bin(shots):
    for label, low, high in SHOT_BINS:
        if low <= shots <= high:
            return label
    raise ValueError(f"num_shots={shots} outside 1..20")


def normalized(accuracy, ways):
    chance = 1.0 / ways
    return (accuracy - chance) / (1.0 - chance)


def fingerprint(task):
    """Cheap identity of a task, for comparing episodes across script runs."""
    support_x, support_y, _ = task.support_set
    query_x, query_y, _ = task.query_set
    digest = hashlib.sha256()
    digest.update(np.asarray(task.original_class_idx, dtype=np.int64).tobytes())
    for labels in (support_y, query_y):
        digest.update(labels.detach().cpu().numpy().astype(np.int64).tobytes())
    for images in (support_x, query_x):
        x = images.detach().double()
        digest.update(np.array([x.sum().item(), x.square().sum().item()]).tobytes())
    return digest.hexdigest()[:16]


def on_device(task, device):
    """Move tensors once; every checkpoint and setting then reads the same copy."""
    support_x, support_y, _ = task.support_set
    query_x, query_y, _ = task.query_set
    return SimpleNamespace(
        support_set=(support_x.to(device), support_y.to(device), None),
        query_set=(query_x.to(device), query_y.to(device), None),
        num_ways=task.num_ways, num_shots=task.num_shots, dataset=task.dataset)


def load_checkpoints(checkpoint_dir, metadata, wanted_steps):
    index = json.loads((checkpoint_dir / "index.json").read_text(encoding="utf-8"))
    entries = sorted(index, key=lambda row: row["step"])
    if wanted_steps:
        missing = set(wanted_steps) - {row["step"] for row in entries}
        if missing:
            raise ValueError(f"Steps not in index.json: {sorted(missing)}")
        entries = [row for row in entries if row["step"] in wanted_steps]
    learners = []
    for row in entries:
        path = checkpoint_dir / row["path"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("step") != row["step"]:
            raise ValueError(f"{path}: saved step {saved.get('step')} != index step {row['step']}")
        learner = MyLearner()
        learner.load(path)
        validate_checkpoint_config(learner.config)
        check_run_config(learner.config, metadata["baseline_config"])
        learners.append(learner)
        print(f"Loaded step {row['step']:>6}: training validation accuracy "
              f"{100 * row['validation_accuracy']:.2f}%"
              f"{' (max-va)' if row['selected_as_max_va'] else ''}", flush=True)
    configs = {json.dumps(learner.config, sort_keys=True) for learner in learners}
    if len(configs) != 1:
        raise ValueError("Checkpoints of one run must share one config")
    return entries, learners


def run_protocol(protocol, tasks, expected, entries, learners, writer, sums,
                 subset_per_dataset=None, started=None):
    per_domain = Counter()
    fingerprints = []
    count = 0
    for count, raw_task in enumerate(tasks, 1):
        per_domain[raw_task.dataset] += 1
        in_subset = (subset_per_dataset is not None
                     and per_domain[raw_task.dataset] <= subset_per_dataset)
        print_id = fingerprint(raw_task)
        fingerprints.append(print_id)
        task = on_device(raw_task, learners[0].dev)
        views = [protocol] + (["variable_subset"] if in_subset else [])
        groups = ("ALL", f"shot:{shot_bin(task.num_shots)}")
        for entry, learner in zip(entries, learners):
            result = evaluate_task(learner, task, count, GAMMAS)
            row = dict(protocol=protocol, step=entry["step"], task_id=count,
                       dataset=task.dataset, num_ways=task.num_ways,
                       num_shots=task.num_shots, in_subset=int(in_subset),
                       fingerprint=print_id)
            for name, column in SETTINGS:
                row[f"acc_{name}"] = result[column]
                row[f"nacc_{name}"] = normalized(result[column], task.num_ways)
            writer.writerow(row)
            for view in views:
                for group in groups:
                    for name, _ in SETTINGS:
                        cell = sums[(view, group, entry["step"], name)]
                        cell["n"] += 1
                        cell["acc"] += row[f"acc_{name}"]
                        cell["nacc"] += row[f"nacc_{name}"]
        if count % 100 == 0:
            elapsed = time.perf_counter() - started
            print(f"[{protocol}] {count}/{expected} tasks ({task.dataset}); "
                  f"{elapsed / 60:.1f} min elapsed", flush=True)
    if count != expected:
        raise ValueError(f"{protocol}: expected {expected} tasks, generated {count}")
    return per_domain, fingerprints


def mean(sums, view, group, step, setting, key="acc"):
    cell = sums.get((view, group, step, setting))
    return None if not cell or not cell["n"] else 100 * cell[key] / cell["n"]


def select_step(sums, view, group, steps):
    scored = [(mean(sums, view, group, step, "gamma1"), step) for step in steps]
    scored = [(value, step) for value, step in scored if value is not None]
    if not scored:
        return None
    best = max(value for value, _ in scored)
    return min(step for value, step in scored if value == best)


def print_tables(sums, steps, views):
    for view in views:
        print(f"\n{view}: mean accuracy % (normalized in brackets), tasks weighted equally")
        print("step".rjust(7) + "".join(name.rjust(18) for name, _ in SETTINGS)
              + "gamma1-gamma0".rjust(15))
        for step in steps:
            values = [mean(sums, view, "ALL", step, name) for name, _ in SETTINGS]
            if values[0] is None:
                continue
            norms = [mean(sums, view, "ALL", step, name, "nacc") for name, _ in SETTINGS]
            print(f"{step:>7}" + "".join(f"{v:9.2f} ({n:5.2f})" for v, n in zip(values, norms))
                  + f"{values[2] - values[1]:+15.2f}")
    for view in ("variable", "variable_subset"):
        if view not in views:
            continue
        print(f"\n{view}: gamma1 accuracy % by shot bin")
        print("step".rjust(7) + "".join(label.rjust(9) for label, _, _ in SHOT_BINS))
        for step in steps:
            cells = [mean(sums, view, f"shot:{label}", step, "gamma1") for label, _, _ in SHOT_BINS]
            print(f"{step:>7}" + "".join("        -" if c is None else f"{c:9.2f}" for c in cells))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="Run folder with run_metadata.json and model/checkpoints")
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--tasks_per_dataset", type=int, default=600, help="Variable protocol, per domain")
    parser.add_argument("--subset_per_dataset", type=int, default=100, help="Fixed subset of the variable tasks, per domain")
    parser.add_argument("--fixed_tasks", type=int, help="Defaults to the run's validation_tasks (300)")
    parser.add_argument("--episode_seed", type=int, help="Variable protocol; defaults to data seed + 10000")
    parser.add_argument("--steps", help="Comma-separated subset of checkpoint steps (default: all)")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--skip_fixed", action="store_true")
    parser.add_argument("--skip_variable", action="store_true")
    args = parser.parse_args(argv)
    if args.skip_fixed and args.skip_variable:
        parser.error("Nothing to evaluate")
    if args.tasks_per_dataset < 1 or not 0 <= args.subset_per_dataset <= args.tasks_per_dataset:
        parser.error("Need tasks_per_dataset >= 1 and 0 <= subset_per_dataset <= tasks_per_dataset")

    run_dir = Path(args.run_dir)
    metadata = read_run_metadata(run_dir / "run_metadata.json",
                                 json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))["data_seed"])
    seed = metadata["data_seed"]
    episode_seed = seed + 10000 if args.episode_seed is None else args.episode_seed
    if episode_seed == seed:
        parser.error("The variable protocol needs an episode seed different from the data seed")
    run_name = metadata.get("run_name", run_dir.name)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_csv = out_dir / f"{run_name}__ckpt_validation_tasks.csv"
    summary_csv = out_dir / f"{run_name}__ckpt_validation_summary.csv"
    info_json = out_dir / f"{run_name}__ckpt_validation.json"
    for path in (tasks_csv, summary_csv, info_json):
        if path.exists():
            parser.error(f"{path} exists; outputs must be new files")
    wanted = tuple(int(s) for s in args.steps.split(",")) if args.steps else ()

    started = time.perf_counter()
    checkpoint_dir = run_dir / "model" / "checkpoints"
    entries, learners = load_checkpoints(checkpoint_dir, metadata, wanted)
    steps = [entry["step"] for entry in entries]
    config = learners[0].config
    infos = prepare_datasets_information(args.input_data_dir, config["validation_datasets"], seed, False)
    check_recreated_split(infos, metadata)
    datasets = create_datasets(infos[1], args.image_size)  # meta-validation domains only
    domains = list(infos[1])
    fixed_tasks = config["experiment_config"]["validation_tasks"] if args.fixed_tasks is None else args.fixed_tasks
    print(f"\nRun {run_name}: data seed {seed}; validation domains {domains}; steps {steps}", flush=True)

    sums = defaultdict(lambda: defaultdict(float))
    info = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), run_name=run_name,
                data_seed=seed, validation_domains=domains, steps=steps, settings=[n for n, _ in SETTINGS],
                image_size=args.image_size,
                checkpoints={str(e["step"]): dict(path=str((checkpoint_dir / e["path"]).resolve()),
                                                  sha256=sha256_file(checkpoint_dir / e["path"]),
                                                  training_validation_accuracy=e["validation_accuracy"],
                                                  selected_as_max_va=e["selected_as_max_va"])
                             for e in entries})
    views = []
    with new_output_csv(tasks_csv) as handle:
        writer = csv.DictWriter(handle, fieldnames=TASK_FIELDS)
        writer.writeheader()
        if not args.skip_fixed:
            loader = CompetitionDataLoader(datasets, config["valid_config"], seed)
            per_domain, prints = run_protocol("fixed", loader.generator(fixed_tasks), fixed_tasks,
                                              entries, learners, writer, sums, started=started)
            views.append("fixed")
            parity = {}
            if fixed_tasks == config["experiment_config"]["validation_tasks"]:
                for entry in entries:
                    ours = mean(sums, "fixed", "ALL", entry["step"], "gamma1")
                    logged = 100 * entry["validation_accuracy"]
                    parity[str(entry["step"])] = dict(eval_percent=ours, training_log_percent=logged,
                                                      diff_pp=ours - logged)
                worst = max(abs(p["diff_pp"]) for p in parity.values())
                status = "OK" if worst <= PARITY_WARN_PP else "CHECK"
                print(f"\nFixed-protocol parity with index.json: max |diff| = {worst:.3f} pp [{status}]", flush=True)
            info["fixed"] = dict(episodes=config["valid_config"], episode_seed=seed, tasks=fixed_tasks,
                                 generator="mixed-domain (ingestion validation)",
                                 tasks_per_domain=dict(per_domain), parity_with_training_log=parity,
                                 fingerprints_sha256=hashlib.sha256("".join(prints).encode()).hexdigest())
        if not args.skip_variable:
            expected = len(datasets) * args.tasks_per_dataset
            loader = CompetitionDataLoader(datasets, VARIABLE_EPISODES, episode_seed, test_generator=True)
            per_domain, prints = run_protocol("variable", loader.generator(args.tasks_per_dataset), expected,
                                              entries, learners, writer, sums,
                                              subset_per_dataset=args.subset_per_dataset, started=started)
            if per_domain != Counter({d: args.tasks_per_dataset for d in domains}):
                raise ValueError(f"Variable protocol domain counts {dict(per_domain)}")
            views += ["variable"] + (["variable_subset"] if args.subset_per_dataset else [])
            info["variable"] = dict(episodes=VARIABLE_EPISODES, episode_seed=episode_seed,
                                    tasks_per_dataset=args.tasks_per_dataset,
                                    subset_per_dataset=args.subset_per_dataset,
                                    generator="balanced per domain (test_generator=True)",
                                    fingerprints_sha256=hashlib.sha256("".join(prints).encode()).hexdigest())
        for learner, entry in zip(learners, entries):
            if learner.transport.beta != config["lrsg"]["beta"]:
                raise RuntimeError(f"step {entry['step']}: beta was not restored")

        groups = ["ALL"] + [f"shot:{label}" for label, _, _ in SHOT_BINS]
        with new_output_csv(summary_csv) as summary_handle:
            summary = csv.DictWriter(summary_handle, fieldnames=SUMMARY_FIELDS)
            summary.writeheader()
            for view in views:
                for group in groups:
                    for step in steps:
                        for name, _ in SETTINGS:
                            cell = sums.get((view, group, step, name))
                            if cell and cell["n"]:
                                summary.writerow(dict(view=view, group=group, step=step, setting=name,
                                                      n=int(cell["n"]),
                                                      acc_percent=100 * cell["acc"] / cell["n"],
                                                      nacc_percent=100 * cell["nacc"] / cell["n"]))
            info["selected_step_gamma1"] = {
                view: {group: select_step(sums, view, group, steps) for group in groups
                       if select_step(sums, view, group, steps) is not None}
                for view in views}
            info["max_va_step"] = next(e["step"] for e in entries if e["selected_as_max_va"]) \
                if any(e["selected_as_max_va"] for e in entries) else None
            sources = [BASELINE_DIR / name for name in (
                "eval_checkpoints_validation.py", "eval_beta_sweep.py", "eval_beta_validation.py",
                "eval_inner_steps.py", "model.py", "helpers_fo_proto_tclrsgmaml.py",
                "task_transport.py", "low_rank_transport.py", "network.py")]
            from cdmetadl.ingestion import data_generator, image_dataset
            sources += [Path(data_generator.__file__), Path(image_dataset.__file__)]
            info.update(source_sha256={str(p): sha256_file(p) for p in sources},
                        runtime=dict(python=platform.python_version(), pytorch=torch.__version__,
                                     cuda=torch.version.cuda, numpy=np.__version__,
                                     gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                        elapsed_minutes=(time.perf_counter() - started) / 60,
                        scope="Validation domains only; selection rules are compared, no test task was used")
            with new_output_csv(info_json) as info_handle:
                json.dump(info, info_handle, indent=2, allow_nan=False)

    print_tables(sums, steps, views)
    print("\nStep with the highest gamma1 mean accuracy (earliest on ties):")
    for view, by_group in info["selected_step_gamma1"].items():
        print(f"  {view:16s} " + ", ".join(f"{g}: {s}" for g, s in by_group.items()))
    print(f"  max-va (training rule): {info['max_va_step']}")
    print(f"\nWrote {tasks_csv.name}, {summary_csv.name}, {info_json.name} to {out_dir} "
          f"in {info['elapsed_minutes']:.1f} min")


if __name__ == "__main__":
    main()

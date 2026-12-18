#!/usr/bin/env python3
r"""Encoder / transform swap on the validation domains of one LR-only-TC run.

Keeps ONE encoder (default: the run's max-va step) and pairs it with the whole
learned gradient transform (scalar gate logits, U, V and GateNet) of every
saved step checkpoint. Needs a run trained with
``experiment_config.save_all_checkpoints = true``. Run from the repository
root, one run (= one data seed) per call:

    python baselines/fo_proto_tclrsgmaml/eval_component_swap.py \
        --run_dir <outputs>/fo_proto_tclrsgmaml_allckpt_final_data_seed_93 \
        --input_data_dir /content/meta_album_final \
        --out_dir <outputs>/component_swap \
        --reference_tasks_csv <outputs>/checkpoint_validation/<run>__ckpt_validation_tasks.csv

Episodes are those of ``eval_checkpoints_validation.py``: ``fixed`` (the 300
training-time validation tasks, 5-way 5-shot) and ``variable`` (2-20 ways,
1-20 shots, 600 tasks per validation domain, episode seed = data seed + 10000;
the first 100 per domain form a 300-task subset). With
``--reference_tasks_csv`` the encoder's own transform must reproduce that
script's no-adaptation, gamma0 and gamma1 accuracies task by task.

Per task, on identical tensors, every evaluation restarts from the encoder:

* ``steps0``: no adaptation (does not depend on the transform),
* ``gamma0``: five inner steps with the transform's scalar gates, correction off,
* ``gamma<g>`` for each ``--gammas`` value (default 0.5, 1, 2), including the
  encoder's own transform, so every swap competes with a scaled original,
* ``matched``: gamma set per task so that the transform's FIRST-STEP
  correction norm equals that of the encoder's own transform (gamma=1) on the
  same task; this compares directions at equal starting magnitude.

First-step diagnostics per (task, transform), from the prototype start of the
encoder after gradient clipping, as in ``eval_inner_steps.py``: clipped encoder
gradient norm, correction norm (gamma=1) and their ratio.

A run that produces non-finite predictions is scored as the official
pipeline would score it (serialized, argmax) and listed in ``diverged``.

Outputs, new files only: ``<run>__swap_enc<step>_tasks.csv`` (one row per
task, protocol and transform), ``<run>__swap_enc<step>_summary.csv`` (means
in percent by view, shot bin, transform and setting) and a JSON with settings,
hashes, parity and selections. Validation domains only; no test task is used.
"""
import argparse
from collections import Counter, defaultdict
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

BASELINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASELINE_DIR.parents[1]))
sys.path.insert(0, str(BASELINE_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from eval_beta_sweep import MyLearner, new_output_csv, scaled_low_rank, scorer_accuracy  # noqa: E402
from eval_inner_steps import observational_diagnostics, validate_checkpoint_config  # noqa: E402
from eval_beta_validation import (check_recreated_split, check_run_config,  # noqa: E402
                                  read_run_metadata, sha256_file)
from eval_checkpoints_validation import (SHOT_BINS, VARIABLE_EPISODES, fingerprint,  # noqa: E402
                                         normalized, on_device, shot_bin)
from helpers_fo_proto_tclrsgmaml import prototype_head  # noqa: E402
from task_transport import TaskConditionedTransport  # noqa: E402
from cdmetadl.helpers.general_helpers import prepare_datasets_information  # noqa: E402
from cdmetadl.ingestion.image_dataset import create_datasets  # noqa: E402
from cdmetadl.ingestion.data_generator import CompetitionDataLoader  # noqa: E402

PARITY_ATOL = 1e-12
MIN_CORRECTION_NORM = 1e-12


def gamma_name(gamma):
    return f"gamma{gamma:g}"


def parse_gammas(text):
    gammas = tuple(float(item) for item in text.split(","))
    if not gammas or any(not math.isfinite(g) or g <= 0 for g in gammas):
        raise ValueError("--gammas must be positive and finite (gamma0 is always evaluated)")
    if len({gamma_name(g) for g in gammas}) != len(gammas):
        raise ValueError("--gammas must be unique")
    if 1.0 not in gammas:
        raise ValueError("--gammas must contain 1")
    return gammas


def load_transform(base, path, metadata):
    """The whole transport state of another step, on the base encoder."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["method"] != "fo-proto-tclrsgmaml" or saved["format_version"] != 1:
        raise ValueError(f"{path}: unsupported checkpoint")
    check_run_config(saved["config"], metadata["baseline_config"])
    transport = TaskConditionedTransport(base.learner, base.config)
    if transport.architecture() != saved["state"]["architecture"]:
        raise ValueError(f"{path}: transport architecture differs from the encoder's")
    transport.load_state_dict(saved["state"]["lrsg"], strict=True)
    transport.eval()
    shell = copy.copy(base)
    shell.config = copy.deepcopy(base.config)
    shell.transport = transport
    return shell


def accuracy(learner, task, gamma, inner_steps=None):
    """One adaptation from the encoder weights; returns (accuracy, finite)."""
    support_x, support_y, _ = task.support_set
    query_x, query_y, _ = task.query_set
    original = learner.config["method_config"]
    config = dict(original, eval_gamma=1.0)  # gamma is applied once, through beta
    if inner_steps is not None:
        config["inner_steps"] = inner_steps
    with observational_diagnostics(learner):
        try:
            learner.config["method_config"] = config
            with scaled_low_rank(learner.transport, gamma):
                probabilities = learner.fit((support_x, support_y, None, task.num_ways,
                                             task.num_shots)).predict(query_x)
        finally:
            learner.config["method_config"] = original
    finite = bool(np.isfinite(probabilities).all())
    return scorer_accuracy(probabilities, query_y.cpu().numpy()), finite


@torch.no_grad()
def first_step_norms(base, shells, task):
    """Clipped encoder gradient at the prototype start and each correction norm."""
    model = base.learner
    support_x, support_y, _ = task.support_set
    weights = [w.detach().clone() for w in model.parameters()]
    features = model.forward_weights(support_x, weights, embedding=True)
    head = list(prototype_head(features, support_y, task.num_ways))
    embedding = features.mean(dim=0)
    with torch.enable_grad():
        body = [w.requires_grad_() for w in weights]
        loss = F.cross_entropy(model.forward_weights(support_x, body + head), support_y)
        grads = torch.autograd.grad(loss, body)
    clip = base.config["method_config"]["grad_clip"]
    grads = [g if clip is None else g.clamp(-clip, clip) for g in grads]
    grad_norm = torch.sqrt(sum(g.double().square().sum() for g in grads)).item()
    norms = []
    for shell in shells:
        transport = shell.transport
        conditioning = transport.condition(embedding)
        squared = torch.zeros((), dtype=torch.float64, device=grads[0].device)
        for name, grad in zip(transport.names, grads, strict=True):
            key = transport.indices[name]
            if key not in transport.u:
                continue
            projected = transport.v[key].T @ grad.reshape(grad.shape[0], -1)
            if conditioning is not None and key in conditioning[1]:
                projected = (1 + conditioning[1][key]).unsqueeze(1) * projected
            squared += (transport.beta * (transport.u[key] @ projected)).double().square().sum()
        norms.append(squared.sqrt().item())
    return grad_norm, norms


def evaluate(protocol, tasks, expected, base, encoder_step, shells, steps, gammas,
             writer, sums, fields, reference, parity, subset_per_dataset=None, started=None):
    own = steps.index(encoder_step)
    per_domain = Counter()
    prints = []
    count = 0
    for count, raw_task in enumerate(tasks, 1):
        per_domain[raw_task.dataset] += 1
        in_subset = subset_per_dataset is not None and per_domain[raw_task.dataset] <= subset_per_dataset
        print_id = fingerprint(raw_task)
        prints.append(print_id)
        task = on_device(raw_task, base.dev)
        acc0, finite0 = accuracy(base, task, 1.0, inner_steps=0)
        grad_norm, norms = first_step_norms(base, shells, task)
        own_norm = norms[own]
        views = [protocol] + (["variable_subset"] if in_subset else [])
        groups = ("ALL", f"shot:{shot_bin(task.num_shots)}")
        for step, shell, norm in zip(steps, shells, norms):
            row = dict(protocol=protocol, task_id=count, dataset=task.dataset,
                       num_ways=task.num_ways, num_shots=task.num_shots, in_subset=int(in_subset),
                       fingerprint=print_id, encoder_step=encoder_step, transform_step=step,
                       grad_norm=grad_norm, correction_norm=norm,
                       ratio=norm / (grad_norm + 1e-12))
            results = {"steps0": (acc0, finite0), "gamma0": accuracy(shell, task, 0.0)}
            for gamma in gammas:
                results[gamma_name(gamma)] = accuracy(shell, task, gamma)
            if step == encoder_step:
                row["gamma_matched"] = 1.0
                results["matched"] = results["gamma1"]
            elif norm > MIN_CORRECTION_NORM and own_norm > MIN_CORRECTION_NORM:
                row["gamma_matched"] = own_norm / norm
                results["matched"] = accuracy(shell, task, row["gamma_matched"])
            else:
                row["gamma_matched"] = float("nan")
            for setting, (value, _) in results.items():
                row[f"acc_{setting}"] = value
                row[f"nacc_{setting}"] = normalized(value, task.num_ways)
            row["diverged"] = ";".join(s for s, (_, ok) in results.items() if not ok)
            writer.writerow({key: row.get(key, "") for key in fields})
            for view in views:
                for group in groups:
                    for setting, (value, _) in results.items():
                        cell = sums[(view, group, step, setting)]
                        cell["n"] += 1
                        cell["acc"] += value
                        cell["nacc"] += row[f"nacc_{setting}"]
                    sums[(view, group, step, "_ratio")].setdefault("values", []).append(row["ratio"])
            if reference is not None and step == encoder_step:
                expected_row = reference.get((protocol, count))
                if expected_row is None or expected_row["fingerprint"] != print_id:
                    parity["missing_or_other_task"] += 1
                else:
                    for ours, theirs in (("steps0", "acc_steps0"), ("gamma0", "acc_gamma0"),
                                         ("gamma1", "acc_gamma1")):
                        parity["checked"] += 1
                        if abs(results[ours][0] - float(expected_row[theirs])) > PARITY_ATOL:
                            parity["mismatch"] += 1
        if count % 100 == 0:
            print(f"[{protocol}] {count}/{expected} tasks ({task.dataset}); "
                  f"{(time.perf_counter() - started) / 60:.1f} min elapsed", flush=True)
    if count != expected:
        raise ValueError(f"{protocol}: expected {expected} tasks, generated {count}")
    return per_domain, prints


def mean(sums, view, group, step, setting, key="acc"):
    cell = sums.get((view, group, step, setting))
    return None if not cell or not cell.get("n") else 100 * cell[key] / cell["n"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--encoder_step", type=int, help="Default: the run's max-va step")
    parser.add_argument("--transform_steps", help="Comma-separated; default: all saved steps")
    parser.add_argument("--gammas", default="0.5,1,2")
    parser.add_argument("--reference_tasks_csv", help="eval_checkpoints_validation.py per-task CSV of this run")
    parser.add_argument("--tasks_per_dataset", type=int, default=600)
    parser.add_argument("--subset_per_dataset", type=int, default=100)
    parser.add_argument("--fixed_tasks", type=int)
    parser.add_argument("--episode_seed", type=int)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--skip_fixed", action="store_true")
    parser.add_argument("--skip_variable", action="store_true")
    args = parser.parse_args(argv)
    gammas = parse_gammas(args.gammas)
    if args.skip_fixed and args.skip_variable:
        parser.error("Nothing to evaluate")

    run_dir = Path(args.run_dir)
    raw = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    metadata = read_run_metadata(run_dir / "run_metadata.json", raw["data_seed"])
    seed = metadata["data_seed"]
    episode_seed = seed + 10000 if args.episode_seed is None else args.episode_seed
    run_name = metadata.get("run_name", run_dir.name)
    checkpoint_dir = run_dir / "model" / "checkpoints"
    index = sorted(json.loads((checkpoint_dir / "index.json").read_text(encoding="utf-8")),
                   key=lambda row: row["step"])
    by_step = {row["step"]: row for row in index}
    max_va = next((row["step"] for row in index if row["selected_as_max_va"]), None)
    encoder_step = args.encoder_step or max_va
    steps = ([int(s) for s in args.transform_steps.split(",")] if args.transform_steps
             else [row["step"] for row in index])
    if encoder_step not in by_step or any(s not in by_step for s in steps):
        parser.error(f"Unknown step; saved steps are {sorted(by_step)}")
    if encoder_step not in steps:
        steps = sorted(steps + [encoder_step])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{run_name}__swap_enc{encoder_step}"
    tasks_csv, summary_csv, info_json = (out_dir / f"{stem}_tasks.csv", out_dir / f"{stem}_summary.csv",
                                         out_dir / f"{stem}.json")
    for path in (tasks_csv, summary_csv, info_json):
        if path.exists():
            parser.error(f"{path} exists; outputs must be new files")

    started = time.perf_counter()
    base = MyLearner()
    base.load(checkpoint_dir / by_step[encoder_step]["path"])
    validate_checkpoint_config(base.config)
    check_run_config(base.config, metadata["baseline_config"])
    shells = [load_transform(base, checkpoint_dir / by_step[s]["path"], metadata) for s in steps]
    print(f"Run {run_name}: encoder step {encoder_step} (max-va {max_va}); transforms {steps}; "
          f"gammas {[f'{g:g}' for g in gammas]}", flush=True)

    reference = None
    if args.reference_tasks_csv:
        with open(args.reference_tasks_csv, newline="", encoding="utf-8") as handle:
            reference = {(row["protocol"], int(row["task_id"])): row for row in csv.DictReader(handle)
                         if int(row["step"]) == encoder_step}
        if not reference:
            parser.error(f"No rows for step {encoder_step} in the reference CSV")
    parity = Counter()

    config = base.config
    infos = prepare_datasets_information(args.input_data_dir, config["validation_datasets"], seed, False)
    check_recreated_split(infos, metadata)
    datasets = create_datasets(infos[1], args.image_size)
    domains = list(infos[1])
    fixed_tasks = config["experiment_config"]["validation_tasks"] if args.fixed_tasks is None else args.fixed_tasks

    settings = ["steps0", "gamma0"] + [gamma_name(g) for g in gammas] + ["matched"]
    fields = (["protocol", "task_id", "dataset", "num_ways", "num_shots", "in_subset", "fingerprint",
               "encoder_step", "transform_step", "grad_norm", "correction_norm", "ratio", "gamma_matched"]
              + [f"acc_{s}" for s in settings] + [f"nacc_{s}" for s in settings] + ["diverged"])
    sums = defaultdict(lambda: defaultdict(float))
    info = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), run_name=run_name, data_seed=seed,
                encoder_step=encoder_step, max_va_step=max_va, transform_steps=steps, gammas=list(gammas),
                settings=settings, validation_domains=domains, image_size=args.image_size,
                checkpoints={str(s): dict(path=str((checkpoint_dir / by_step[s]["path"]).resolve()),
                                          sha256=sha256_file(checkpoint_dir / by_step[s]["path"]))
                             for s in steps})
    views = []
    with new_output_csv(tasks_csv) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        if not args.skip_fixed:
            loader = CompetitionDataLoader(datasets, config["valid_config"], seed)
            per_domain, prints = evaluate("fixed", loader.generator(fixed_tasks), fixed_tasks, base,
                                          encoder_step, shells, steps, gammas, writer, sums, fields,
                                          reference, parity, started=started)
            views.append("fixed")
            info["fixed"] = dict(episodes=config["valid_config"], episode_seed=seed, tasks=fixed_tasks,
                                 tasks_per_domain=dict(per_domain),
                                 fingerprints_sha256=hashlib.sha256("".join(prints).encode()).hexdigest())
        if not args.skip_variable:
            expected = len(datasets) * args.tasks_per_dataset
            loader = CompetitionDataLoader(datasets, VARIABLE_EPISODES, episode_seed, test_generator=True)
            per_domain, prints = evaluate("variable", loader.generator(args.tasks_per_dataset), expected,
                                          base, encoder_step, shells, steps, gammas, writer, sums, fields,
                                          reference, parity, subset_per_dataset=args.subset_per_dataset,
                                          started=started)
            if per_domain != Counter({d: args.tasks_per_dataset for d in domains}):
                raise ValueError(f"Variable protocol domain counts {dict(per_domain)}")
            views += ["variable"] + (["variable_subset"] if args.subset_per_dataset else [])
            info["variable"] = dict(episodes=VARIABLE_EPISODES, episode_seed=episode_seed,
                                    tasks_per_dataset=args.tasks_per_dataset,
                                    subset_per_dataset=args.subset_per_dataset,
                                    fingerprints_sha256=hashlib.sha256("".join(prints).encode()).hexdigest())
        for shell in shells:
            if shell.transport.beta != config["lrsg"]["beta"]:
                raise RuntimeError("beta was not restored")

        groups = ["ALL"] + [f"shot:{label}" for label, _, _ in SHOT_BINS]
        with new_output_csv(summary_csv) as summary_handle:
            summary = csv.DictWriter(summary_handle, fieldnames=(
                "view", "group", "transform_step", "setting", "n", "acc_percent", "nacc_percent",
                "median_ratio"))
            summary.writeheader()
            for view in views:
                for group in groups:
                    for step in steps:
                        ratios = sums.get((view, group, step, "_ratio"), {}).get("values", [])
                        for setting in settings:
                            cell = sums.get((view, group, step, setting))
                            if cell and cell["n"]:
                                summary.writerow(dict(view=view, group=group, transform_step=step,
                                                      setting=setting, n=int(cell["n"]),
                                                      acc_percent=100 * cell["acc"] / cell["n"],
                                                      nacc_percent=100 * cell["nacc"] / cell["n"],
                                                      median_ratio=float(np.median(ratios)) if ratios else ""))
            selections = {}
            for view in views:
                own_best = max((mean(sums, view, "ALL", encoder_step, gamma_name(g)), gamma_name(g))
                               for g in gammas)
                rows = {}
                for step in steps:
                    best = max((mean(sums, view, "ALL", step, gamma_name(g)), gamma_name(g)) for g in gammas)
                    rows[str(step)] = dict(best_setting=best[1], best_percent=best[0],
                                           minus_best_scaled_original_pp=best[0] - own_best[0],
                                           matched_percent=mean(sums, view, "ALL", step, "matched"))
                selections[view] = dict(best_scaled_original=dict(setting=own_best[1], percent=own_best[0]),
                                        transforms=rows)
            info["selections"] = selections
            if reference is not None:
                info["parity_with_reference"] = dict(parity)
            sources = [BASELINE_DIR / name for name in (
                "eval_component_swap.py", "eval_checkpoints_validation.py", "eval_beta_sweep.py",
                "eval_beta_validation.py", "eval_inner_steps.py", "model.py",
                "helpers_fo_proto_tclrsgmaml.py", "task_transport.py", "low_rank_transport.py", "network.py")]
            from cdmetadl.ingestion import data_generator, image_dataset
            sources += [Path(data_generator.__file__), Path(image_dataset.__file__)]
            info.update(source_sha256={str(p): sha256_file(p) for p in sources},
                        runtime=dict(python=platform.python_version(), pytorch=torch.__version__,
                                     cuda=torch.version.cuda, numpy=np.__version__,
                                     gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                        elapsed_minutes=(time.perf_counter() - started) / 60,
                        scope="Validation domains only; encoder fixed, transforms swapped")
            with new_output_csv(info_json) as info_handle:
                json.dump(info, info_handle, indent=2, allow_nan=False, default=lambda x: None)

    for view in views:
        print(f"\n{view}: accuracy %, encoder step {encoder_step}; tasks weighted equally")
        print("transform".rjust(10) + "".join(s.rjust(10) for s in settings[1:]) + "median ratio".rjust(14))
        for step in steps:
            values = [mean(sums, view, "ALL", step, s) for s in settings[1:]]
            ratios = sums.get((view, "ALL", step, "_ratio"), {}).get("values", [])
            mark = " (own)" if step == encoder_step else ""
            print(f"{step:>10}" + "".join("         -" if v is None else f"{v:10.2f}" for v in values)
                  + f"{np.median(ratios):14.1f}{mark}")
        print(f"  no adaptation: {mean(sums, view, 'ALL', encoder_step, 'steps0'):.2f}")
        best = selections[view]["best_scaled_original"]
        print(f"  best scaled original: {best['setting']} {best['percent']:.2f}; per transform, best gamma minus it: "
              + ", ".join(f"{s}: {r['best_setting']} {r['minus_best_scaled_original_pp']:+.2f}"
                          for s, r in selections[view]["transforms"].items()))
    if reference is not None:
        status = "OK" if parity["mismatch"] == 0 and parity["missing_or_other_task"] == 0 else "CHECK"
        print(f"\nParity with {Path(args.reference_tasks_csv).name}: {parity['checked']} values, "
              f"{parity['mismatch']} mismatches, {parity['missing_or_other_task']} missing/other tasks [{status}]")
    print(f"\nWrote {tasks_csv.name}, {summary_csv.name}, {info_json.name} in "
          f"{info['elapsed_minutes']:.1f} min")


if __name__ == "__main__":
    main()

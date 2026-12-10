"""Summaries of the generated ALFA hyperparameters at every validation.

Written like the Layer-LR baseline: one JSON line per validation in
<logs_dir>/alfa_metrics.jsonl (with every per-tensor multiplier), the summary
on stdout, and the summary to W&B when a run is already active.
"""
import json
import sys
from pathlib import Path

import torch


def summarize(records, base, inner_steps):
    """records: (step, alpha, beta) per validation task and inner step."""
    steps = torch.tensor([s for s, _, _ in records])
    multiplier = torch.stack([a for _, a, _ in records]).double() / base
    decay = torch.stack([b for _, _, b in records]).double()
    per_tensor = multiplier.mean(0)
    values = {"alfa/lr_multiplier_median": per_tensor.quantile(.5).item(),
              "alfa/lr_multiplier_min": per_tensor.min().item(),
              "alfa/lr_multiplier_max": per_tensor.max().item(),
              "alfa/lr_multiplier_negative_fraction": (multiplier < 0).double().mean().item(),
              "alfa/weight_decay_mean": decay.mean().item(),
              "alfa/weight_decay_abs_max": decay.abs().max().item()}
    for s in range(inner_steps):
        rows = multiplier[steps == s]
        if len(rows):
            values[f"alfa/lr_multiplier_median_step_{s + 1}"] = rows.mean(0).quantile(.5).item()
    return values, per_tensor


def log_metrics(logger, iteration, records, alfa):
    if not records:
        return
    values, per_tensor = summarize(records, alfa.base, alfa.inner_steps)
    record = dict(iteration=iteration, **values)
    if getattr(logger, "logs_dir", None) is not None:
        directory = Path(logger.logs_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "alfa_metrics.jsonl").open("a", encoding="utf-8") as handle:
            scales = dict(zip(alfa.names, per_tensor.tolist(), strict=True))
            handle.write(json.dumps(dict(record, lr_multipliers=scales)) + "\n")
    print(json.dumps(record))
    # Reuse an active W&B run only; never initialize one here.
    wandb = sys.modules.get("wandb")
    if wandb is not None and getattr(wandb, "run", None) is not None:
        wandb.log(record)

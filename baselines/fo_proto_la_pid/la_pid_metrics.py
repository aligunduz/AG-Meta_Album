"""Sampled training and validation summaries for local logs and active W&B runs."""
import json
import sys
from pathlib import Path

import torch


FIELDS = ("kp", "ki", "kd", "gradient_l2", "update_l2", "p_l2", "i_l2", "d_l2")


def log_metrics(logger, iteration, records, pid, *, training=False):
    namespace = "la_pid_train" if training else "la_pid"
    # Each observation has one row per field and one column per encoder tensor.
    steps = torch.tensor([step for step, _ in records])
    data = torch.stack([values for _, values in records]).double()
    if not torch.isfinite(data).all():
        raise FloatingPointError("NaN or Inf in LA-PID statistics")
    summary = {"iteration": iteration, f"{namespace}/additional_parameters": pid.count()}
    for index, (field, values) in enumerate(zip(FIELDS, data.unbind(1), strict=True)):
        prefix = f"{namespace}/{field}"
        if index < 3:
            base = pid.base_gains[index, 0].item()
            summary[f"{prefix}_negative_fraction"] = (values < 0).double().mean().item()
            if base != 0:
                deviation = (values / base - 1).abs()
                summary[f"{prefix}_mean_abs_relative_change"] = deviation.mean().item()
                summary[f"{prefix}_max_abs_relative_change"] = deviation.max().item()
                if pid.span is not None:
                    near_limit = deviation >= 0.99 * pid.span
                    summary[f"{prefix}_near_limit_fraction"] = near_limit.double().mean().item()
        summary[f"{prefix}_mean"] = values.mean().item()
        summary[f"{prefix}_min"] = values.min().item()
        summary[f"{prefix}_max"] = values.max().item()
        for step in range(pid.inner_steps):
            summary[f"{prefix}_step_{step + 1}"] = values[steps == step].mean().item()

    if getattr(logger, "logs_dir", None) is not None:
        directory = Path(logger.logs_dir)
        directory.mkdir(parents=True, exist_ok=True)
        per_tensor = {
            name: dict(zip(FIELDS, row, strict=True))
            for name, row in zip(pid.names, data.mean(0).T.tolist(), strict=True)
        }
        with (directory / f"{namespace}_metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(summary, per_tensor=per_tensor), allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False))
    wandb = sys.modules.get("wandb")
    if wandb is not None and getattr(wandb, "run", None) is not None:
        wandb.log(summary)

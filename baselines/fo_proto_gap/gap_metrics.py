"""Sampled training and validation summaries for local logs and active W&B runs."""
import json
import sys
from pathlib import Path

import torch


FIELDS = ("gradient_l2", "direction_l2", "cosine")


def diagonal_summary(gap, namespace):
    summary = {}
    with torch.no_grad():
        diagonals = [d.detach().double().cpu() for d in gap.diagonals()]
    flat = torch.cat(diagonals)
    summary[f"{namespace}/m_mean"] = flat.mean().item()
    summary[f"{namespace}/m_min"] = flat.min().item()
    summary[f"{namespace}/m_max"] = flat.max().item()
    summary[f"{namespace}/m_std"] = flat.std(unbiased=False).item()
    per_tensor = {
        gap.names[index]: dict(mean=d.mean().item(), min=d.min().item(), max=d.max().item())
        for index, d in zip(gap.targets, diagonals, strict=True)
    }
    return summary, per_tensor


def emit(logger, summary, filename, extra=None):
    if getattr(logger, "logs_dir", None) is not None:
        directory = Path(logger.logs_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / filename).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(summary, **(extra or {})), allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False))
    wandb = sys.modules.get("wandb")
    if wandb is not None and getattr(wandb, "run", None) is not None:
        wandb.log(summary)


def log_metrics(logger, iteration, records, gap, *, training=False):
    """records: (inner step, tensor[num_targets, 3]) from GAPPreconditioner.precondition."""
    namespace = "gap_train" if training else "gap"
    summary = {"iteration": iteration, f"{namespace}/additional_parameters": gap.count()}
    diag, per_tensor_m = diagonal_summary(gap, namespace)
    summary.update(diag)
    per_tensor = {}
    if records:
        steps = torch.tensor([step for step, _ in records])
        data = torch.stack([values for _, values in records]).double()
        if not torch.isfinite(data).all():
            raise FloatingPointError("NaN or Inf in GAP statistics")
        for field, values in zip(FIELDS, data.unbind(2), strict=True):
            prefix = f"{namespace}/{field}"
            summary[f"{prefix}_mean"] = values.mean().item()
            summary[f"{prefix}_min"] = values.min().item()
            summary[f"{prefix}_max"] = values.max().item()
            for step in range(gap.inner_steps):
                selected = values[steps == step]
                if selected.numel():
                    summary[f"{prefix}_step_{step + 1}"] = selected.mean().item()
        ratio = data[..., 1] / data[..., 0].clamp_min(1e-30)
        summary[f"{namespace}/norm_ratio_mean"] = ratio.mean().item()
        means = data.mean(0)
        per_tensor = {gap.names[index]: dict(zip(FIELDS, row, strict=True))
                      for index, row in zip(gap.targets, means.tolist(), strict=True)}
    for name, values in per_tensor_m.items():
        per_tensor.setdefault(name, {}).update({f"m_{k}": v for k, v in values.items()})
    emit(logger, summary, f"{namespace}_metrics.jsonl", dict(per_tensor=per_tensor))


def log_event(logger, event):
    """Record an aborted run (e.g. NaN) so it is never silently hidden."""
    emit(logger, event, "gap_events.jsonl")

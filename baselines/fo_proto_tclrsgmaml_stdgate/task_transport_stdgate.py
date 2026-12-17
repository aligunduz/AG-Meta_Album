"""Shared LRSG bases with support-conditioned rank residuals; standardized GateNet input.

Same as fo_proto_tclrsgmaml with ONE change: GateNet sees the task embedding
standardized per dimension with running statistics of the training tasks,

    z_std = clamp((z - mean) / sqrt(var + floor^2), -clamp, clamp)

The statistics are updated on training tasks only (exponential average, a
cumulative average for the first 1/momentum tasks) and are frozen in
validation and test. They are buffers, so they are saved with the checkpoint.
"""
import math

import torch

from gate_net import GateNet
from low_rank_transport import LowRankTransport


class TaskConditionedTransport(LowRankTransport):
    def __init__(self, encoder, config):
        super().__init__(encoder, config["lrsg"])
        cfg = config["task_conditioning"]
        self.conditioning_enabled = cfg["enabled"]
        if type(self.conditioning_enabled) is not bool:
            raise ValueError("task_conditioning.enabled must be boolean")
        if self.conditioning_enabled and not self.enabled:
            raise ValueError("Task conditioning requires lrsg.enabled")
        self.scalar_scale = float(cfg["scalar_delta_scale"])
        self.low_rank_scale = float(cfg["low_rank_delta_scale"])
        if not all(math.isfinite(s) for s in (self.scalar_scale, self.low_rank_scale)):
            raise ValueError("Task residual scales must be finite")
        if type(cfg["hidden_size"]) is not int or cfg["hidden_size"] < 1:
            raise ValueError("hidden_size must be a positive integer")
        # Absolute output slices, in encoder registration order; never sort
        # numeric ParameterDict keys lexicographically.
        self.rank_layout = []
        offset = len(self.names)
        for name in self.names:
            key = self.indices[name]
            if key in self.u:
                rank = self.u[key].shape[1]
                self.rank_layout.append(dict(name=name, key=key, rank=rank,
                                             start=offset, stop=offset + rank))
                offset += rank
        self.output_size = offset
        self.std_momentum = float(cfg["standardize_momentum"])
        self.std_clamp = float(cfg["standardize_clamp"])
        self.std_floor = float(cfg["standardize_floor"])
        if not (0 < self.std_momentum <= 1 and self.std_clamp > 0 and self.std_floor > 0):
            raise ValueError("standardize_momentum in (0, 1], clamp and floor positive")
        like = next(encoder.parameters())
        self.register_buffer("embedding_mean", like.new_zeros(encoder.in_features))
        self.register_buffer("embedding_var", like.new_zeros(encoder.in_features))
        self.register_buffer("embedding_count", like.new_zeros((), dtype=torch.long))
        self.gate_net = None
        if self.conditioning_enabled:
            # Same GateNet construction and RNG isolation as FO-Proto-TCSGMAML.
            with torch.random.fork_rng(devices=[]):
                self.gate_net = GateNet(encoder.in_features, cfg["hidden_size"],
                                        offset, cfg["input_norm"]).to(next(encoder.parameters()))

    def architecture(self):
        return dict(**super().architecture(),
                    task_conditioning=dict(enabled=self.conditioning_enabled,
                        gate_net=None if self.gate_net is None else self.gate_net.config(),
                        scalar_delta_scale=self.scalar_scale,
                        low_rank_delta_scale=self.low_rank_scale,
                        scalar_names=list(self.names), rank_layout=self.rank_layout,
                        output_size=self.output_size,
                        standardize=dict(momentum=self.std_momentum, clamp=self.std_clamp,
                                         floor=self.std_floor)))

    def condition(self, task_embedding):
        if self.gate_net is None:
            return None
        residuals = self.gate_net(self.standardize(task_embedding.detach()))
        delta_a = residuals[:len(self.names)] * self.scalar_scale
        delta_c = {row["key"]: residuals[row["start"]:row["stop"]] * self.low_rank_scale
                   for row in self.rank_layout}
        if self.training:
            self._record_conditioning(delta_a, residuals[len(self.names):] * self.low_rank_scale)
        # Ephemeral tensors returned to adapt; no task graph is kept on module.
        return delta_a, delta_c

    @torch.no_grad()
    def update_statistics(self, z):
        """Training tasks only. Cumulative average first, then exponential."""
        alpha = max(self.std_momentum, 1.0 / (self.embedding_count.item() + 1))
        delta = z - self.embedding_mean
        self.embedding_mean.add_(alpha * delta)
        self.embedding_var.mul_(1 - alpha).add_((1 - alpha) * alpha * delta.square())
        self.embedding_count.add_(1)

    def standardize(self, z):
        if self.training:
            self.update_statistics(z)
        elif self.embedding_count.item() == 0:
            raise RuntimeError("GateNet input statistics were never updated")
        scaled = (z - self.embedding_mean) / (self.embedding_var + self.std_floor ** 2).sqrt()
        clamped = scaled.clamp(-self.std_clamp, self.std_clamp)
        if self.training:
            with torch.no_grad():
                self._std_sums = self._std_sums + torch.stack((
                    scaled.abs().mean(), scaled.abs().max(),
                    (scaled.abs() > self.std_clamp).double().mean().to(scaled)))
                self._std_tasks += 1
        return clamped

    def reset_metrics(self):
        super().reset_metrics()
        self._tc_sums = {}
        self._tc_counts = {}
        self._task_sum = {}
        self._task_square_sum = {}
        self._task_count = 0
        self._gate_stats = None
        self._std_sums = 0
        self._std_tasks = 0

    @torch.no_grad()
    def _record_conditioning(self, delta_a, delta_c):
        self._task_count += 1
        for name, values in (("scalar_delta", delta_a), ("low_rank_delta", delta_c)):
            if not values.numel():
                continue
            values = values.detach().double()
            moments = torch.stack((values.sum(), values.square().sum(), values.abs().sum()))
            self._tc_sums[name] = self._tc_sums.get(name, 0) + moments
            self._tc_counts[name] = self._tc_counts.get(name, 0) + values.numel()
            # Per-coordinate task variance avoids confusing differences across
            # layers/ranks with actual changes from one episode to another.
            self._task_sum[name] = self._task_sum.get(name, 0) + values
            self._task_square_sum[name] = self._task_square_sum.get(name, 0) + values.square()
        gates = (torch.stack(list(self.logits.values())) + delta_a).sigmoid()
        current = torch.stack((gates.sum(), gates.min(), gates.max(), gates.new_tensor(gates.numel())))
        if self._gate_stats is None:
            self._gate_stats = current
        else:
            self._gate_stats[0] += current[0]
            self._gate_stats[1] = torch.minimum(self._gate_stats[1], current[1])
            self._gate_stats[2] = torch.maximum(self._gate_stats[2], current[2])
            self._gate_stats[3] += current[3]

    @torch.no_grad()
    def metrics(self):
        values = super().metrics()
        if self._gate_stats is not None:
            total, minimum, maximum, count = self._gate_stats.tolist()
            values.update({"lrsg/scalar_gate_mean": total / count,
                           "lrsg/scalar_gate_min": minimum, "lrsg/scalar_gate_max": maximum})
        for name in ("scalar_delta", "low_rank_delta"):
            mean = std = absolute = task_std = 0.0
            if name in self._tc_sums:
                mean, second, absolute = (self._tc_sums[name] / self._tc_counts[name]).tolist()
                std = math.sqrt(max(0.0, second - mean * mean))
                variance = (self._task_square_sum[name] / self._task_count
                            - (self._task_sum[name] / self._task_count).square())
                task_std = variance.clamp_min(0).sqrt().mean().item()
            values.update({f"tc/{name}_mean": mean, f"tc/{name}_std": std,
                           f"tc/{name}_abs_mean": absolute,
                           f"tc/{name}_task_std_mean": task_std})
        if self._std_tasks:
            mean_abs, max_abs, clamped = (self._std_sums / self._std_tasks).tolist()
            values.update({"tc/std_input_abs_mean": mean_abs, "tc/std_input_abs_max": max_abs,
                           "tc/std_input_clamped_share": clamped})
        values["tc/low_rank_coeff_mean"] = 1 + values["tc/low_rank_delta_mean"]
        values["tc/low_rank_coeff_std"] = values["tc/low_rank_delta_std"]
        return values

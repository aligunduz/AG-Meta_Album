"""Task-conditioned learned inner step size per encoder parameter tensor.

    z_tau           = mean support feature of the initial encoder (detached)
    delta_tau       = GateNet(z_tau), reshaped to (rows, N)
    lambda[s, j]    = exp(log_scale[s, j] + delta_tau[s, j])
    theta_next[j]   = theta[j] - encoder_lr * lambda[s, j] * g[j]

N is the number of encoder tensors (60 for ResNet18). rows is inner_steps when
inner_lr.per_step=true (one multiplier per inner step), otherwise 1 (shared by
all inner steps). log_scale and the GateNet output layer start at zero, so the
first adaptation is exactly FO-Proto-MAML. There is no upper or lower bound,
no low-rank term and no change of gradient direction.
"""
import torch
from torch import nn

from gate_net import GateNet


class TaskConditionedInnerLR(nn.Module):
    def __init__(self, encoder, config, encoder_lr, inner_steps):
        super().__init__()
        lr_cfg, tc_cfg = config["inner_lr"], config["task_conditioning"]
        self.per_step = lr_cfg["per_step"]
        if type(self.per_step) is not bool:
            raise ValueError("inner_lr.per_step must be boolean")
        if type(inner_steps) is not int or inner_steps < 1:
            raise ValueError("Learned inner step sizes require inner_steps >= 1")
        if type(encoder_lr) not in (int, float) or not 0 < encoder_lr < float("inf"):
            raise ValueError("encoder_lr must be a positive finite number")
        if tc_cfg["enabled"] is not True:
            raise ValueError("task_conditioning.enabled must be true for this baseline")
        if type(tc_cfg["hidden_size"]) is not int or tc_cfg["hidden_size"] < 1:
            raise ValueError("task_conditioning.hidden_size must be a positive integer")
        parameters = list(encoder.named_parameters())
        if not parameters or any(name.startswith("model.out.") for name, _ in parameters):
            raise ValueError("Pass an encoder with its registered classifier removed")
        self.names = [name for name, _ in parameters]
        self.shapes = [list(p.shape) for _, p in parameters]
        self.inner_steps = inner_steps
        self.base = float(encoder_lr)
        self.rows = inner_steps if self.per_step else 1
        reference = parameters[0][1]
        # Zeros: no RNG consumed, base multiplier exactly 1.
        self.log_scale = nn.Parameter(reference.new_zeros((self.rows, len(self.names))))
        # Same GateNet construction and RNG isolation as FO-Proto-TCLRSGMAML
        # (Linear-ReLU-Linear, zero output layer, hidden init inside fork_rng).
        with torch.random.fork_rng(devices=[]):
            self.gate_net = GateNet(encoder.in_features, tc_cfg["hidden_size"],
                                    self.rows * len(self.names),
                                    tc_cfg["input_norm"]).to(reference)
        self.reset_metrics()

    def condition(self, task_embedding):
        """Step sizes for one episode, shape (inner_steps, N).

        The graph to log_scale and GateNet is kept so the query loss trains
        them; the task embedding itself is detached (no path into the encoder).
        """
        delta = self.gate_net(task_embedding.detach()).reshape(self.rows, len(self.names))
        log_rates = self.log_scale + delta
        if self.training:
            self._record(log_rates)
        return (self.base * log_rates.exp()).expand(self.inner_steps, -1)

    def layout(self):
        """Checkpoint manifest: ordered encoder tensors and the parametrization."""
        return dict(names=self.names, shapes=self.shapes, inner_steps=self.inner_steps,
                    per_step=self.per_step, base_lr=self.base,
                    gate_net=self.gate_net.config(),
                    parametrization="base_lr * exp(log_scale + GateNet(z))")

    def validate_encoder(self, encoder, inner_steps):
        if (self.names != [name for name, _ in encoder.named_parameters()]
                or self.shapes != [list(p.shape) for p in encoder.parameters()]
                or self.inner_steps != inner_steps):
            raise ValueError("Inner step size encoder ordering/shape/step mismatch")

    # ------------------------------------------------------------------ logging
    def reset_metrics(self):
        self._count = 0
        self._log_sum = None
        self._log_square_sum = None
        self._log_min = None
        self._log_max = None

    @torch.no_grad()
    def _record(self, log_rates):
        """Accumulate per-coordinate log multipliers over training episodes (no sync)."""
        values = log_rates.detach().double()
        self._count += 1
        if self._log_sum is None:
            self._log_sum = values.clone()
            self._log_square_sum = values.square()
            self._log_min = values.min()
            self._log_max = values.max()
        else:
            self._log_sum += values
            self._log_square_sum += values.square()
            self._log_min = torch.minimum(self._log_min, values.min())
            self._log_max = torch.maximum(self._log_max, values.max())

    @torch.no_grad()
    def metrics(self):
        """Base multipliers exp(log_scale) and task multipliers over the interval.

        Geometric means are unweighted by tensor size. task_log_scale_std_mean
        is each coordinate's std of log multipliers across training episodes,
        averaged over coordinates (task variation plus outer-update drift).
        """
        base = self.log_scale.detach().double()
        # Convolution/linear weights have ndim >= 2; normalization affine vectors ndim 1.
        matrix = torch.tensor([len(shape) >= 2 for shape in self.shapes], device=base.device)
        values = {"inner_lr/base_scale_min": base.min().exp().item(),
                  "inner_lr/base_scale_geomean": base.mean().exp().item(),
                  "inner_lr/base_scale_max": base.max().exp().item()}
        if self._count:
            mean = self._log_sum / self._count
            std = (self._log_square_sum / self._count - mean.square()).clamp_min(0).sqrt()
            values.update({"inner_lr/task_scale_min": self._log_min.exp().item(),
                           "inner_lr/task_scale_geomean": mean.mean().exp().item(),
                           "inner_lr/task_scale_max": self._log_max.exp().item(),
                           "inner_lr/task_log_scale_std_mean": std.mean().item(),
                           "inner_lr/episodes": self._count})
            for label, mask in (("weight", matrix), ("vector", ~matrix)):
                if bool(mask.any()):
                    values[f"inner_lr/task_scale_geomean_{label}"] = (
                        mean[:, mask].mean().exp().item())
            if self.per_step:
                values.update({f"inner_lr/task_scale_geomean_step_{i + 1}": row.mean().exp().item()
                               for i, row in enumerate(mean)})
        return values

    @torch.no_grad()
    def scales(self):
        """Per-tensor multipliers {name: {base: [...], task_geomean: [...]}}, one value per row."""
        base = self.log_scale.detach().double().exp().T.cpu().tolist()
        if self._count:
            task = (self._log_sum / self._count).exp().T.cpu().tolist()
        else:
            task = [None] * len(self.names)
        return {name: dict(base=b, task_geomean=t)
                for name, b, t in zip(self.names, base, task, strict=True)}

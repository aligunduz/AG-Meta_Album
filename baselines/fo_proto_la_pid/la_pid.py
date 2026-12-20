"""Layer-adaptive gains and the literal ICML 2024 Eq. (5) from Yu et al."""
import math

import torch
from torch import nn


def initial_gains(rate, setting):
    if setting == "equation_9":
        return rate, rate, rate / 4 + (1 + 16 * math.pi**2 / 9) / rate + 0.5
    if (not isinstance(setting, list) or len(setting) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in setting)):
        raise ValueError("initial_gains must be 'equation_9' or three finite gains [P, I, D]")
    return tuple(setting)


class GainGenerator(nn.Module):
    """Shared Eq. (6) MLP with absolute or bounded relative gain outputs."""

    def __init__(self, encoder, inner_steps, encoder_lr, config):
        super().__init__()
        params = list(encoder.named_parameters())
        if not params or any(name.startswith("model.out.") for name, _ in params):
            raise ValueError("Expected an encoder without a registered classifier")
        if type(inner_steps) is not int or inner_steps < 1:
            raise ValueError("inner_steps must be a positive integer")
        if not 0 < encoder_lr < math.inf:
            raise ValueError("Expected a finite, positive encoder_lr")
        self.names = [n for n, _ in params]
        self.shapes = [list(p.shape) for _, p in params]
        self.inner_steps = inner_steps
        self.rate = encoder_lr
        self.alpha = config["alpha"]
        if type(self.alpha) not in (int, float) or not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        width = config["hidden_size"]
        if type(width) is not int or width < 1:
            raise ValueError("hidden_size must be a positive integer")
        gains = initial_gains(encoder_lr, config["initial_gains"])
        self.mode = config["gain_mode"]
        if self.mode not in ("absolute", "bounded_relative"):
            raise ValueError("gain_mode must be 'absolute' or 'bounded_relative'")
        self.span = None
        if self.mode == "bounded_relative":
            self.span = config["relative_span"]
            if type(self.span) not in (int, float) or not 0 < self.span < 1:
                raise ValueError("relative_span must be strictly between 0 and 1")
            if any(value < 0 for value in gains):
                raise ValueError("Relative gains require nonnegative initial values")
        size = 3 * len(params)
        sample = params[0][1]
        # Fixed scales come from the checkpoint config, never the optimizer.
        base = torch.tensor(gains, device="cpu", dtype=sample.dtype).reshape(3, 1)
        if not torch.isfinite(base).all():
            raise ValueError("Initial gains must be finite in the encoder dtype")
        if self.span is not None:
            span = base.new_tensor(self.span)
            if not 0 < span < 1:
                raise ValueError("relative_span rounds to an endpoint in the encoder dtype")
            low, high = base * (1 - span), base * (1 + span)
            if not torch.isfinite(high).all() or ((base > 0) & (low <= 0)).any():
                raise ValueError("Relative gain limits exceed the encoder dtype range")
        self.register_buffer("base_gains", base, persistent=False)
        # Seed only the forked CPU generator. torch.manual_seed also reseeds CUDA.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config["generator_seed"])
            self.mlp = nn.Sequential(
                nn.Linear(size, width, device="cpu", dtype=sample.dtype),
                nn.ReLU(),
                nn.Linear(width, size, device="cpu", dtype=sample.dtype),
            )
        with torch.no_grad():
            output = self.mlp[-1]
            output.weight.zero_()
            if self.mode == "absolute":
                output.bias.view(3, -1).copy_(self.base_gains.expand(3, len(params)))
            else:
                output.bias.zero_()  # Each relative multiplier starts at one.
        self.to(sample.device)

    def forward(self, weights, grads):
        if len(weights) != len(self.names) or len(grads) != len(self.names):
            raise ValueError("Expected one weight and gradient per encoder tensor")
        # Population variance. Preserve weight dependence but stop gradient dependence.
        stats = [torch.var_mean(w, unbiased=False) for w in weights]
        variances, means = zip(*stats)
        gradient_means = [g.detach().mean() for g in grads]
        features = torch.stack([*means, *variances, *gradient_means])
        raw = self.mlp(features).view(3, -1)
        if self.mode == "absolute":
            return raw
        # tanh would silently map infinities to valid endpoints.
        if not torch.isfinite(raw.detach()).all():
            raise FloatingPointError("NaN or Inf in LA-PID generator output")
        return self.base_gains * (1 + self.span * raw.tanh())

    def validate_encoder(self, encoder, method):
        if (self.names != [n for n, _ in encoder.named_parameters()]
                or self.shapes != [list(p.shape) for p in encoder.parameters()]
                or self.inner_steps != method["inner_steps"] or self.rate != method["encoder_lr"]):
            raise ValueError("LA-PID encoder layout or adaptation settings changed")

    def layout(self):
        return dict(names=self.names, shapes=self.shapes, inner_steps=self.inner_steps,
                    encoder_lr=self.rate, alpha=self.alpha, hidden_size=self.mlp[0].out_features,
                    gain_mode=self.mode, relative_span=self.span,
                    initial_gains=self.base_gains.flatten().tolist(),
                    rule="yu2024_eq5_literal", features="mean,population_variance,mean_gradient")

    def count(self):
        return sum(p.numel() for p in self.parameters())


class EpisodeHistory:
    """Sufficient statistics of the clipped gradients, owned by a single adapt call."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.step = 0
        self.previous = None
        self.integral = None

    def increments(self, grads, gains, record=None):
        """Return signed increments to ADD to the encoder, without any extra LR."""
        grads = [g.detach() for g in grads]
        if gains.shape != (3, len(grads)):
            raise ValueError("Expected three gains for each encoder tensor")
        # Eq. (5) uses the current difference for every m, so the signed
        # coefficient after the leading minus sign is 1 - alpha**t.
        factor = 1 - self.alpha ** self.step
        delta, next_integral, norms = [], [], []
        for j, (g, (kp, ki, kd)) in enumerate(zip(grads, gains.T, strict=True)):
            p = -kp * g
            if self.step == 0:
                # Both history sums are empty.
                update = p
                accumulated = g
            else:
                i = -ki * self.integral[j]
                d = kd * factor * (g - self.previous[j])
                update = p + i + d
                accumulated = self.integral[j] + g
            delta.append(update)
            next_integral.append(self.alpha * accumulated)
            if record is not None:
                with torch.no_grad():
                    zero = g.new_zeros(())
                    norms.append(torch.stack([g.norm(), update.norm(), p.norm(),
                                              i.norm() if self.step else zero,
                                              d.norm() if self.step else zero]))
        if record is not None:
            # Each column contains gains followed by gradient, update and P/I/D norms.
            record.append((self.step, torch.vstack([gains.detach(), torch.stack(norms, 1)]).cpu()))
        self.integral = next_integral
        self.previous = grads
        self.step += 1
        return delta

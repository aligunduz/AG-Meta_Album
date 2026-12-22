"""gamma as a learned function of how unfamiliar a task looks.

    x         = w . z
    gamma     = exp(L * tanh(x / L)),   L = log(max_gamma)

This is exp(x) near x = 0, kept between 1/max_gamma and max_gamma, so that one very
unusual test task cannot produce an extreme step. The signals use the support set only:

    s1  log of the distance to the nearest training-dataset center
    s2  the same with cosine distance
    s3  support loss before adaptation / log(ways)

z is s in units of ordinary training tasks: minus their running mean, divided by their
running standard deviation. A usual training task has z = 0 and therefore gamma = 1.

There is no constant term on purpose. gamma and U enter the update only as a product, so
a constant lets gamma grow on every task while U shrinks to compensate, and nothing is
learned about familiarity. Without it, only the DIFFERENCE between tasks can move gamma.

Centers, means and deviations are running averages, not learned by gradient; they are
saved with the model and fixed at validation and test.
"""
import math

import torch
from torch import nn

SIGNALS = ("distance", "cosine_distance", "support_loss")
MIN_COUNT = 100  # ordinary tasks seen before the signals are used


class Familiarity(nn.Module):
    def __init__(self, names, in_features, config):
        super().__init__()
        if not names or len(names) != len(set(names)):
            raise ValueError("Familiarity needs distinct training-dataset names")
        self.names = list(names)
        self.max_log = math.log(config["max_gamma"])
        self.center_momentum = float(config["center_momentum"])
        self.scale_momentum = float(config["scale_momentum"])
        if not self.max_log > 0:
            raise ValueError("familiarity.max_gamma must be larger than 1")
        if not all(0 < m <= 1 for m in (self.center_momentum, self.scale_momentum)):
            raise ValueError("familiarity momenta must be in (0, 1]")
        self.weight = nn.Parameter(torch.zeros(len(SIGNALS)))
        self.register_buffer("centers", torch.zeros(len(names), in_features))
        self.register_buffer("center_counts", torch.zeros(len(names), dtype=torch.long))
        self.register_buffer("signal_mean", torch.zeros(len(SIGNALS)))
        self.register_buffer("signal_var", torch.zeros(len(SIGNALS)))
        self.register_buffer("signal_count", torch.zeros((), dtype=torch.long))
        # Running average of gamma on ordinary training tasks: the strength U and V
        # were trained with. It is the counterpart of gamma = 1 in fo_proto_tclrsgmaml.
        self.register_buffer("train_gamma", torch.ones(()))

    @torch.no_grad()
    def raw_signals(self, embedding, support_loss):
        ready = self.center_counts > 0
        centers = self.centers[ready]
        euclidean = (centers - embedding).norm(dim=1).min()
        norms = centers.norm(dim=1) * embedding.norm()
        cosine = (1 - (centers @ embedding) / norms.clamp_min(1e-12)).min()
        return torch.stack((euclidean.clamp_min(1e-6).log(), cosine.clamp_min(1e-6).log(),
                            support_loss.to(euclidean)))

    @torch.no_grad()
    def signals(self, embedding, support_loss):
        if self.signal_count < MIN_COUNT:
            return torch.zeros_like(self.weight)
        deviation = self.signal_var.sqrt().clamp_min(1e-3)
        return (self.raw_signals(embedding, support_loss) - self.signal_mean) / deviation

    def forward(self, embedding, support_loss):
        x = self.weight @ self.signals(embedding.detach(), support_loss.detach())
        return (self.max_log * torch.tanh(x / self.max_log)).exp()

    @torch.no_grad()
    def observe(self, name, embedding, support_loss, gamma):
        """Update the running averages with one ordinary training task.

        Call it after gamma was computed, so a task never sees itself in a center."""
        index = self.names.index(name)
        embedding, support_loss = embedding.detach(), support_loss.detach()
        count = int(self.center_counts[index])
        if count > 0:
            step = max(1 / (int(self.signal_count) + 1), self.scale_momentum)
            change = self.raw_signals(embedding, support_loss) - self.signal_mean
            self.signal_mean += step * change
            self.signal_var.copy_((1 - step) * (self.signal_var + step * change.square()))
            self.train_gamma += step * (gamma.detach() - self.train_gamma)
            self.signal_count += 1
        step = max(1 / (count + 1), self.center_momentum)
        self.centers[index] += step * (embedding - self.centers[index])
        self.center_counts[index] += 1

    def rule(self):
        return dict({f"w_{name}": v for name, v in zip(SIGNALS, self.weight.tolist())},
                    train_gamma=self.train_gamma.item())

"""gamma as a learned function of how unfamiliar a task looks.

    x         = w . s + b
    gamma     = exp(L * tanh(x / L)),   L = log(max_gamma)

This is exp(x) near x = 0, kept between 1/max_gamma and max_gamma, so that one very
unusual test task cannot produce an extreme step. w = 0 and b = 0 at the start, so
gamma = 1. The three signals s use the support set only:

    s1  log of the distance to the nearest training-dataset center / typical distance
    s2  the same with cosine distance
    s3  support loss before adaptation / log(ways), minus its typical value

"Typical" is the running average over the ordinary training tasks, measured to the
task's own dataset center. A usual training task therefore has s close to 0.
Centers and typical values are running averages, not learned by gradient; they are
saved with the model and fixed at validation and test.
"""
import math

import torch
from torch import nn

SIGNALS = ("distance", "cosine_distance", "support_loss")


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
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("centers", torch.zeros(len(names), in_features))
        self.register_buffer("center_counts", torch.zeros(len(names), dtype=torch.long))
        self.register_buffer("typical_distances", torch.ones(2))
        self.register_buffer("typical_loss", torch.zeros(()))
        self.register_buffer("typical_count", torch.zeros((), dtype=torch.long))
        # Running average of gamma on ordinary training tasks: the strength U and V
        # were trained with. It is the counterpart of gamma = 1 in fo_proto_tclrsgmaml.
        self.register_buffer("train_gamma", torch.ones(()))

    def _distances(self, embedding):
        """(2, datasets): Euclidean and cosine distance to every center."""
        euclidean = (self.centers - embedding).norm(dim=1)
        norms = self.centers.norm(dim=1) * embedding.norm()
        cosine = 1 - (self.centers @ embedding) / norms.clamp_min(1e-12)
        return torch.stack((euclidean, cosine))

    @torch.no_grad()
    def signals(self, embedding, support_loss):
        ready = self.center_counts > 0
        if not ready.any() or self.typical_count == 0:
            return torch.zeros_like(self.weight)
        nearest = self._distances(embedding)[:, ready].min(dim=1).values
        ratios = nearest / self.typical_distances.clamp_min(1e-12)
        return torch.cat((ratios.clamp_min(1e-3).log(),
                          (support_loss - self.typical_loss).reshape(1)))

    def forward(self, embedding, support_loss):
        x = self.weight @ self.signals(embedding.detach(), support_loss.detach()) + self.bias
        return (self.max_log * torch.tanh(x / self.max_log)).exp()

    @torch.no_grad()
    def observe(self, name, embedding, support_loss, gamma):
        """Update the running averages with one ordinary training task.

        Call it after gamma was computed, so a task never sees itself in a center."""
        index = self.names.index(name)
        embedding, support_loss = embedding.detach(), support_loss.detach()
        count = int(self.center_counts[index])
        if count > 0:
            own = self._distances(embedding)[:, index]
            seen = int(self.typical_count)
            step = max(1 / (seen + 1), self.scale_momentum)
            self.typical_distances += step * (own - self.typical_distances)
            self.typical_loss += step * (support_loss - self.typical_loss)
            self.train_gamma += step * (gamma.detach() - self.train_gamma)
            self.typical_count += 1
        step = max(1 / (count + 1), self.center_momentum)
        self.centers[index] += step * (embedding - self.centers[index])
        self.center_counts[index] += 1

    def rule(self):
        return dict({f"w_{name}": v for name, v in zip(SIGNALS, self.weight.tolist())},
                    b=self.bias.item(), train_gamma=self.train_gamma.item())

"""ALFA (Baik et al., NeurIPS 2020) hyperparameters for the FO-Proto-MAML encoder.

For inner step s and encoder tensor l (L tensors in total):

    tau_s      = [mean(theta_1), ..., mean(theta_L), mean(g_1), ..., mean(g_L)]   (2L,)
    (a_s, b_s) = split(g_phi(tau_s))                                              (L,), (L,)
    theta_l   <- (1 - b_s[l] * beta0[s, l]) * theta_l - a_s[l] * alpha0[s, l] * g_l

g_phi is an MLP of 2L -> 2L linear layers with ReLU between them and no final
activation. alpha0 and beta0 are per-step, per-tensor meta-learned multipliers.
This follows the official code (github.com/baiksung/ALFA:
LSLRGradientDescentLearningRule.update_params and the `regularizer` network in
few_shot_learning_system.py). The README lists where this version differs.
"""
import math

import torch
from torch import nn

GENERATOR_SEED = 98
INITIALIZATIONS = ("base", "default")


class AlfaHyperparameters(nn.Module):
    def __init__(self, encoder, inner_steps, encoder_lr, config):
        super().__init__()
        parameters = list(encoder.named_parameters())
        if not parameters or any(name.startswith("model.out.") for name, _ in parameters):
            raise ValueError("Pass an encoder with its registered classifier removed")
        if type(inner_steps) is not int or inner_steps < 1:
            raise ValueError("ALFA requires inner_steps >= 1")
        if type(encoder_lr) not in (int, float) or not 0 < encoder_lr < math.inf:
            raise ValueError("encoder_lr must be a positive finite number")
        layers, init = config["generator_layers"], config["generator_init"]
        decay = config["init_weight_decay"]
        if type(layers) is not int or layers < 1:
            raise ValueError("generator_layers must be a positive integer")
        if init not in INITIALIZATIONS:
            raise ValueError(f"generator_init must be one of {INITIALIZATIONS}")
        if type(decay) not in (int, float) or not 0 <= decay < math.inf:
            raise ValueError("init_weight_decay must be a nonnegative finite number")

        self.names = [name for name, _ in parameters]
        self.shapes = [list(p.shape) for _, p in parameters]
        self.inner_steps = inner_steps
        self.base = float(encoder_lr)
        self.layers, self.init, self.decay = layers, init, float(decay)
        device, dtype = parameters[0][1].device, parameters[0][1].dtype
        count, dim = len(self.names), 2 * len(self.names)

        # Build on the CPU with a private seed: the global CPU/CUDA random
        # states, and hence the task stream of the other baselines, stay unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(GENERATOR_SEED)
            modules = []
            for k in range(layers):
                modules.append(nn.Linear(dim, dim, dtype=dtype))
                if k < layers - 1:
                    modules.append(nn.ReLU())
            self.generator = nn.Sequential(*modules)
        if init == "base":
            # Generated factors start at exactly one, so the first adaptation is
            # FO-Proto-MAML with weight decay init_weight_decay * encoder_lr.
            with torch.no_grad():
                self.generator[-1].weight.zero_()
                self.generator[-1].bias.fill_(1.0)
        self.alpha0 = nn.Parameter(torch.full((inner_steps, count), self.base, dtype=dtype))
        self.beta0 = nn.Parameter(torch.full((inner_steps, count), self.decay * self.base,
                                             dtype=dtype))
        self.to(device)

    def forward(self, step, weights, grads):
        """Per-tensor learning rates and weight decays for one inner step."""
        if len(weights) != len(self.names) or len(grads) != len(self.names):
            raise ValueError("ALFA expects exactly the encoder weights and gradients")
        # Weight means stay differentiable; gradient means are constants (first order).
        tau = torch.stack([w.mean() for w in weights] + [g.mean() for g in grads])
        generated = self.generator(tau)
        count = len(self.names)
        return generated[:count] * self.alpha0[step], generated[count:] * self.beta0[step]

    def validate_encoder(self, encoder, inner_steps):
        if (self.names != [name for name, _ in encoder.named_parameters()]
                or self.shapes != [list(p.shape) for p in encoder.parameters()]
                or self.inner_steps != inner_steps):
            raise ValueError("ALFA encoder ordering/shape/step mismatch")

    def layout(self):
        """Checkpoint manifest: ordered encoder tensors and the update rule."""
        return dict(names=list(self.names), shapes=self.shapes, inner_steps=self.inner_steps,
                    base_lr=self.base, generator_layers=self.layers,
                    generator_init=self.init, init_weight_decay=self.decay,
                    update="(1 - b * beta0[s]) * theta - a * alpha0[s] * g")

    def count(self):
        """Added meta-parameters (generator weights and biases, alpha0, beta0)."""
        return sum(p.numel() for p in self.parameters())

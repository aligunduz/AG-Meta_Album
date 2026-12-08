"""Practice-target schedule, episode weights and the sampler record.

PracticeSchedule decides which training domain is the practice target. Its
episodes are set aside (later: used as probes) and do not enter the outer
loss. Round r covers training episodes [r * interval, (r + 1) * interval).
Each cycle of len(domains) rounds uses every training domain once, in an order
drawn from a private RandomState(seed). The schedule depends only on the fold
and the seed, so every sampler mode gets the same schedule.

The weight of an episode multiplies its clipped per-task gradient before the
meta-batch sum. "random" gives every episode weight 1 (plain FO-Proto-MAML
on the remaining domains). "transfer", "mix" and "sched" come in steps 3-4.
"""
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence

import numpy as np

SAMPLERS_READY = ("random",)


class PracticeSchedule:

    def __init__(self, domains: Sequence[str], interval: int, seed: int):
        if not domains:
            raise ValueError("PracticeSchedule needs at least one domain")
        if int(interval) < 1:
            raise ValueError("practice_interval must be a positive integer")
        self.domains = tuple(domains)
        self.interval = int(interval)
        self._rng = np.random.RandomState(seed)
        self._order: List[str] = []

    def round_at(self, trained: int) -> int:
        """Round index for the training episode with this index."""
        return trained // self.interval

    def domain_at(self, trained: int) -> str:
        """Practice-target domain for the training episode with this index."""
        index = self.round_at(trained)
        while len(self._order) <= index:
            permutation = self._rng.permutation(len(self.domains))
            self._order.extend(self.domains[i] for i in permutation)
        return self._order[index]

    def order(self) -> List[str]:
        """Practice targets of the rounds generated so far."""
        return list(self._order)


class UniformWeights:
    """Random arm: every training episode has weight 1."""

    name = "random"

    def weight(self, dataset: str, trained: int) -> float:
        return 1.0

    def observe_practice(self, task) -> None:
        """Set-aside practice episodes are not used by the random arm."""
        return None


def make_sampler(name: str, train_datasets: Iterable[str],
                 sampler_config: dict):
    if name == "random":
        return UniformWeights()
    raise ValueError(f"sampler '{name}' is not implemented yet; "
                     f"available: {SAMPLERS_READY}")


class SamplerRecord:
    """Per-round counts and weights; saved as sampler_log.json next to
    max-va.pth. The Mix and Sched controls (step 4) are built from it."""

    def __init__(self, sampler_name: str, interval: int):
        self.sampler_name = sampler_name
        self.interval = interval
        self.rounds: Dict[int, dict] = {}

    def _round(self, index: int, practice: str) -> dict:
        if index not in self.rounds:
            self.rounds[index] = {"practice_domain": practice,
                                  "used": Counter(),
                                  "set_aside": Counter(),
                                  "weight_sum": defaultdict(float)}
        return self.rounds[index]

    def add_used(self, index: int, practice: str, dataset: str,
                 weight: float) -> None:
        entry = self._round(index, practice)
        entry["used"][dataset] += 1
        entry["weight_sum"][dataset] += float(weight)

    def add_set_aside(self, index: int, practice: str, dataset: str) -> None:
        self._round(index, practice)["set_aside"][dataset] += 1

    def as_dict(self) -> dict:
        used, set_aside, weight_sum = Counter(), Counter(), defaultdict(float)
        rounds = []
        for index in sorted(self.rounds):
            entry = self.rounds[index]
            used.update(entry["used"])
            set_aside.update(entry["set_aside"])
            for name, value in entry["weight_sum"].items():
                weight_sum[name] += value
            rounds.append({"round": index,
                           "first_training_episode": index * self.interval,
                           "practice_domain": entry["practice_domain"],
                           "used": dict(sorted(entry["used"].items())),
                           "set_aside": dict(sorted(entry["set_aside"].items())),
                           "weight_sum": dict(sorted(entry["weight_sum"].items()))})
        return {"sampler": self.sampler_name,
                "practice_interval": self.interval,
                "training_episodes": sum(used.values()),
                "set_aside_episodes": sum(set_aside.values()),
                "used": dict(sorted(used.items())),
                "set_aside": dict(sorted(set_aside.items())),
                "weight_sum": dict(sorted(weight_sum.items())),
                "rounds": rounds}

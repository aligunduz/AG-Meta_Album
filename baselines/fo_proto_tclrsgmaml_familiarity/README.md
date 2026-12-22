# LR-only TC with a familiarity rule for gamma

`fo_proto_tclrsgmaml` with one change: gamma is no longer a constant.

```text
G~    = sigmoid(a) G + gamma U diag(1 + delta) V^T G
x     = w . z
gamma = exp(L tanh(x / L)),  L = log(max_gamma)
```

`z` has three support-only signals: log distance to the nearest training-dataset center,
log cosine distance to it, and the support loss before adaptation divided by log(ways).
Each is standardized with the running mean and deviation of the ordinary training tasks,
so a usual training task has z = 0 and gamma = 1. `w = 0` at the start. There is no
constant term: gamma and U enter only as a product, so a constant would let gamma grow on
every task while U shrinks (seen in the first run, stopped at task 9,000). The same rule is used in training, validation and test.

| | Ordinary tasks | Practice pairs |
|---|---|---|
| Tasks | 20,000, 5-way 10-shot, training datasets | one familiar (training dataset) + one new (validation dataset), any-way any-shot |
| When | always | one pair after every 20 ordinary tasks, from task 2,000 |
| Trains | encoder, U, V, gates, GateNet | only `w` |

To report with any result of this method: the validation datasets also train `w`,
and the method sees 1,802 practice tasks on top of the 20,000 ordinary ones.

- `familiarity.py`: the rule and its running averages. `practice.py`: the practice pairs.
  `helpers_familiarity.py`, `model.py`: inner loop and training.
- `check_left_out.py`: after training, relearns `w` without one validation dataset
  and tests on that dataset, for all of them.
- `api.py`, `network.py`, `weight_names.py`, `metadata`, `gate_net.py`,
  `low_rank_transport.py`, `task_transport.py`, `metrics.py` are unchanged copies from
  `fo_proto_tclrsgmaml`.

During training, `[gamma rule]` lines show the median gamma every 1,000 tasks. They are
also saved in `logs/gamma_rule.jsonl` and inside `max-va.pth` (`gamma_history`).

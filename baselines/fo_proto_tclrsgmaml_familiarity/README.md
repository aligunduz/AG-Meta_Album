# LR-only TC with a familiarity rule for gamma

`fo_proto_tclrsgmaml` with one change: gamma is no longer a constant.

```text
G~    = sigmoid(a) G + gamma U diag(1 + delta) V^T G
x     = w . s + b
gamma = exp(L tanh(x / L)),  L = log(max_gamma)
```

`s` has three support-only signals: distance to the nearest training-dataset center,
cosine distance to it (both divided by the usual own-center distance, in log), and the
support loss before adaptation divided by log(ways), minus its usual value. `w = 0` and
`b = 0` at the start, so gamma = 1. The same rule is used in training, validation and test.

| | Ordinary tasks | Practice pairs |
|---|---|---|
| Tasks | 20,000, 5-way 10-shot, training datasets | one familiar (training dataset) + one new (validation dataset), any-way any-shot |
| When | always | one pair after every 20 ordinary tasks, from task 2,000 |
| Trains | encoder, U, V, gates, GateNet | only `w` and `b` |

To report with any result of this method: the validation datasets also train `w` and `b`,
and the method sees 1,802 practice tasks on top of the 20,000 ordinary ones.

- `familiarity.py`: the rule and its running averages. `practice.py`: the practice pairs.
  `helpers_familiarity.py`, `model.py`: inner loop and training.
- `check_left_out.py`: after training, relearns `w` and `b` without one validation dataset
  and tests on that dataset, for all of them.
- `api.py`, `network.py`, `weight_names.py`, `metadata`, `gate_net.py`,
  `low_rank_transport.py`, `task_transport.py`, `metrics.py` are unchanged copies from
  `fo_proto_tclrsgmaml`.

During training, `[gamma rule]` lines show the median gamma every 1,000 tasks. They are
also saved in `logs/gamma_rule.jsonl` and inside `max-va.pth` (`gamma_history`).

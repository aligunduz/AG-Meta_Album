# FO-Proto-MAML + encoder-only ALFA

**FO-Proto-MAML with ALFA's task-adaptive learning rate and weight decay per encoder
tensor and inner step; first-order, prototype-initialized classifier, unchanged
classifier updates.**

Submission key: `fo_proto_alfa`; checkpoint method: `fo-proto-alfa`.
This is a controlled comparison with this repository's FO-Proto-MAML, Layer-LR,
Meta-Curvature and LR-only TC baselines. It is not a reproduction of the original
ALFA experiments.

## Sources

- [ALFA paper](https://arxiv.org/abs/2011.00209) (Baik et al., NeurIPS 2020), Eqs. 4–7.
- [Official code](https://github.com/baiksung/ALFA): `inner_loop_optimizers.py`
  (`LSLRGradientDescentLearningRule`, `update_params`) and `few_shot_learning_system.py`
  (the `regularizer` network and the per-step task embedding).

## Update rule

For inner step `s` and encoder tensor `l` (L = 60 tensors in ResNet-18):

```text
tau_s      = [mean(theta_1..L), mean(g_1..L)]            # 2L values, current fast weights
(a_s, b_s) = split(g_phi(tau_s))                          # L + L values
theta_l   <- (1 - b_s[l] * beta0[s,l]) * theta_l - a_s[l] * alpha0[s,l] * g_l
```

- `g` is the clipped, detached support gradient (unchanged FO-Proto-MAML); ALFA sees
  and scales the clipped gradient.
- `g_phi`: `generator_layers` linear layers of size 2L -> 2L, ReLU between them,
  no final activation.
- `alpha0`, `beta0`: one row per inner step, one value per encoder tensor.
- Weight means in `tau` stay differentiable, gradient means are constants, as in the
  official code. Nothing generated is detached: the query loss trains `g_phi`,
  `alpha0` and `beta0` together with the encoder initialization.
- The two task-local classifier tensors keep the fixed step 0.01.
- Test-time adaptation runs the same generator with frozen meta-parameters.

## Differences from the official code

| Point | Official ALFA | This baseline |
| --- | --- | --- |
| Tensors with ALFA updates | Network weights, classifier included; BN excluded by default | All 60 encoder tensors (20 conv, 40 BN affine), as in Layer-LR and Meta-Curvature; classifier uses the plain step |
| Meta-gradient | First or second order | First order, as in every baseline here |
| Generator depth | 2 linear layers (code); the paper says a 3-layer MLP | `generator_layers: 3`, matching the paper and the 2TL + 12L² count in our Table 1; set 2 for the code's version |
| Generator init | PyTorch default | `generator_init: "base"`: last layer weight 0, bias 1, so the first adaptation is FO-Proto-MAML with weight decay 5e-6, as the other baselines start from their base learner; `"default"` gives the official init |
| `alpha0` init | `init_learning_rate` | `encoder_lr` (0.01) |
| `beta0` init | `init_weight_decay * init_learning_rate` (default 5e-4) | `init_weight_decay * encoder_lr` = 5e-4 × 0.01 |
| Per-step rows | T + 1 (last unused) | T |

The generator is built on the CPU under `torch.random.fork_rng` with seed 98, so the
global random state, and the task stream, match the other baselines.

## Added parameters

With L = 60 and T = 5: generator 3 × (120 × 120 + 120) = 43,560, plus `alpha0` and
`beta0` 2 × 5 × 60 = 600, so **44,160** (about 0.044M). With `generator_layers: 2`:
29,640. `AlfaHyperparameters.count()` returns the number.

## Logging

At every validation, `alfa_metrics.jsonl` in the runner's logs directory gets one line
with the median, min and max per-tensor learning-rate multiplier `alpha / encoder_lr`
(averaged over validation tasks and steps), the median per step, the fraction of
negative generated rates, the mean and largest weight decay, and every per-tensor
multiplier. The summary is also printed and sent to an already active W&B run.

## Preserved settings

`config.json` is `fo_proto_maml/config.json` plus the method identifier,
`method_config.alfa = true` and the `alfa` section. `api.py`, `network.py`,
`weight_names.py` and `test.py` are byte-identical copies from `fo_proto_maml`.

## Tests

`python -m unittest discover -s baselines/fo_proto_alfa/tests` (prepared, not run).

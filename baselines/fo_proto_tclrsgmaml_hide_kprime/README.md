# fo_proto_tclrsgmaml_hide_kprime

LR-only TC (`fo_proto_tclrsgmaml`) with **one** change: in the inner loop the
encoder learns from the hide-one loss. The classifier is trained exactly as in
the original. The folder is self-contained and imports no other baseline.

## One inner step

```text
Encoder:     L_hide = CE( -|f_i - c|^2 over classes, y_i )
             own class uses c_minus_i = (n * c - f_i) / (n - 1)
             G      = clip( dL_hide / d encoder )
             theta  = theta - 0.01 * [ sigmoid(a) * G + U diag(1 + delta_c) V^T G ]

Classifier:  L      = CE( W f_i + b, y_i )               all images, as before
             (W, b) = (W, b) - 0.01 * clip( dL / d(W, b) )
```

`W, b` start as the class averages of the first features, and the trained `W, b`
classify the query images. The averages `c` in `L_hide` use the current features.

## Training setting: `hide_train`

Set in `config.json` under `method_config`. Validation and test always use `one`.

- `"one"` (default): every support image takes its turn, as above.
- `"normal_random"`: one number h per training task, the same for every class,
  from 1 to shots - 1. P(h) is proportional to
  `exp(-(h - hide_mean)^2 / (2 * hide_std^2))`. With 10 shots, mean 5 and std 2:

| h | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| % of tasks | 2.8 | 6.6 | 12.4 | 18.0 | 20.4 | 18.0 | 12.4 | 6.6 | 2.8 |

  The averages use the visible images, and the encoder's loss uses only the
  hidden ones. The classifier still learns from all support images.
  The hidden images are drawn again at each of the 5 steps. h = 1 runs the same
  loss as `"one"`. The draws use their own generator (seed 98), so the training
  tasks stay the same in both settings.

## Comparison

| | fo_proto_tclrsgmaml | fo_proto_tclrsgmaml_hide1 | this baseline |
|---|---|---|---|
| Encoder loss | normal | hide-one | hide-one |
| Classifier | trained in the 5 steps | rebuilt after the 5 steps | trained in the 5 steps |
| 1-shot tasks | 5 normal steps | no steps | 5 normal steps |

- This baseline against `fo_proto_tclrsgmaml`: effect of hiding.
- This baseline against `fo_proto_tclrsgmaml_hide1`: effect of the classifier
  (at 2 shots and more).

In the original one loss drives the encoder and the classifier. Here they follow
two losses, because the hide-one loss does not use `W, b`.

Everything else is unchanged: transform, GateNet, `scalar_delta_scale` 0, gamma
always 1, initialization, model seed 98, learning rates, clipping and protocol.

## Files

- New: `helpers_hide_kprime.py` (loss and inner loop), `model.py`,
  `config.json`, `test.py`, `quick_check.py`.
- Copied from `fo_proto_tclrsgmaml` without changes: `api.py`, `network.py`,
  `weight_names.py`, `gate_net.py`, `low_rank_transport.py`, `task_transport.py`,
  `metrics.py`, `metadata`.

## Run

```bash
python baselines/fo_proto_tclrsgmaml_hide_kprime/quick_check.py \
  --input_data_dir /content/meta_album_final
```

Then use the notebook's training cell with
`BASELINE = "fo_proto_tclrsgmaml_hide_kprime"`. Both `hide_train` settings
share this folder, so add the setting to `RUN_NAME` when it is not `"one"`.

## Variable-subset hide one (this folder only, `hide_train = "kprime"`)

A separate baseline; `fo_proto_tclrsgmaml_hide1_trained_clf` is unchanged.
For every training task (5-way 10-shot) draw k' once, from its own random
generator, and keep it for all five inner steps:

    with probability kprime_full_share: k' = 10
    otherwise:                          k' ~ Uniform{kprime_min .. kprime_max}   (2..10)

Pick k' random support images per class. The encoder's hide-one loss uses only
these images (each against the average of the other k' - 1 of its class). The
classifier start (prototypes), the classifier loss and GateNet's input use the
full support set; features are computed once on the full set and then selected.
k' = 10 is plain hide one. Validation and test are unchanged: hide one on the
full support set. 20,000 training tasks.

# fo_proto_tclrsgmaml_hide1_trained_clf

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

- New: `helpers_hide1_trained_clf.py` (loss and inner loop), `model.py`,
  `config.json`, `test.py`, `quick_check.py`.
- Copied from `fo_proto_tclrsgmaml` without changes: `api.py`, `network.py`,
  `weight_names.py`, `gate_net.py`, `low_rank_transport.py`, `task_transport.py`,
  `metrics.py`, `metadata`.

## Run

```bash
python baselines/fo_proto_tclrsgmaml_hide1_trained_clf/quick_check.py \
  --input_data_dir /content/meta_album_final
```

Then use the notebook's training cell with
`BASELINE = "fo_proto_tclrsgmaml_hide1_trained_clf"`.

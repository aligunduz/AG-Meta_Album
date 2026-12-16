# fo_proto_tclrsgmaml_hide1

LR-only TC (`fo_proto_tclrsgmaml`) with one addition: the **hide-one** inner
loss. The folder is self-contained; the original baseline is not imported or
changed.

## Inner loop

For each of the 5 steps, every support image is classified with prototypes that
do not contain it:

```text
c_minus_i = (n * c - f_i) / (n - 1)          own class of image i only
L         = CE( -|f_i - c|^2 over classes, y_i ),  own class uses c_minus_i
G         = clip( dL / d encoder )           first order
G_new     = sigmoid(a) * G + U diag(1 + delta_c) V^T G
theta     = theta - 0.01 * G_new
```

After the last step the prototypes are rebuilt from **all** support images with
the adapted encoder, and they classify the query images. The outer loss reaches
the encoder, a, U, V and GateNet through these prototypes and the query features.

## Training setting: `hide_train`

Set in `config.json` under `method_config`. Validation and test always use `one`.

- `"one"` (default): every support image takes its turn, as above.
- `"normal_random"`: one number h per training task, the same for every class,
  from 1 to shots - 1. P(h) is proportional to
  `exp(-(h - hide_mean)^2 / (2 * hide_std^2))`. With 10 shots, mean 5 and std 2:

| h | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| % of tasks | 2.8 | 6.6 | 12.4 | 18.0 | 20.4 | 18.0 | 12.4 | 6.6 | 2.8 |

  The prototypes use the visible images, and the loss uses only the hidden ones.
  The hidden images are drawn again at each of the 5 steps. h = 1 runs the same
  loss as `"one"`. The draws use their own generator (seed 98), so the training
  tasks stay the same in both settings.

## Differences from `fo_proto_tclrsgmaml`

| | fo_proto_tclrsgmaml | this baseline |
|---|---|---|
| Inner loss | all support images, seen by their prototypes | hide-one |
| Classifier | W, b updated in the 5 steps (lr 0.01) | rebuilt after the 5 steps |
| 1-shot tasks | 5 steps | no steps: nothing can be hidden |
| gamma | `train_gamma`, `eval_gamma` (both 1 in config) | none, always 1 |

Unchanged: backbone, transform, GateNet, initialization, model seed 98, encoder
learning rate 0.01, Adam 0.001, clipping 10, meta-batch 2, 30,000 training tasks
(5-way 10-shot), 300 validation tasks (5-way 5-shot) every 5,000.

The inner loss and the rebuilt classifier change together, because the hide-one
loss uses prototypes and has no W, b to update. A comparison with
`fo_proto_tclrsgmaml` therefore measures both changes at once.

## Files

- New: `helpers_hide1.py` (loss and inner loop), `model.py`, `config.json`,
  `test.py`, `quick_check.py`.
- Copied without changes: `api.py`, `network.py`, `weight_names.py`,
  `gate_net.py`, `low_rank_transport.py`, `task_transport.py`, `metrics.py`,
  `metadata`.

Checkpoints use the method name `fo-proto-tclrsgmaml-hide1`, so neither baseline
can load the other's `max-va.pth`. Training logs go to `lrsg_metrics.jsonl`, as
in the original.

## Run

```bash
# Short check first: train 4 tasks, validate, save, load, 1/2/20-shot test
python baselines/fo_proto_tclrsgmaml_hide1/quick_check.py \
  --input_data_dir /content/meta_album_final
```

Then use the notebook's training cell with
`BASELINE = "fo_proto_tclrsgmaml_hide1"`. Both `hide_train` settings share this
folder, so add the setting to `RUN_NAME` when it is not `"one"`.

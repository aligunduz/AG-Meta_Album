# FO-Proto-TCLRSGMAML

Independent submission extending the current FO-Proto-LRSGMAML with support-only
task conditioning. All code is local to this directory; existing FO-Proto-MAML,
FO-Proto-TCSGMAML and FO-Proto-LRSGMAML files are unchanged.

## Algorithm

```text
G_matrix = stop_gradient(clipped_support_gradient).reshape(C_out, -1)
G_tilde_tau = sigmoid(a + delta_a_tau) * G
              + reshape((beta * gamma) * U @ diag(1 + delta_c_tau) @ V.T @ G_matrix)
theta_fast = theta_fast - inner_lr * G_tilde_tau
```

The implementation scales rows of `V.T @ G_matrix` instead of materializing
the diagonal. `a, U, V` are global/shared outer parameters. Only `delta_a_tau`
and `delta_c_tau` depend on the support set. Encoder Conv/Linear weights get
both terms; encoder bias/BN/1D parameters get the scalar term only. Prototype
classifier W and b receive ordinary clipped FO-Proto-MAML gradient updates,
without any transport. Strict zip checks prevent accidental head truncation.

Task embedding is `support_features.mean(dim=0).detach()`, from the exact same
initial encoder forward that initializes the prototypes. GateNet follows
FO-Proto-TCSGMAML: Linear → ReLU → Linear, with an optional input normalization
and default `none`. Its final weight and bias are zero. Hidden initialization
uses the same RNG-isolated construction as TCSG. The network runs once per
episode; residuals are reused across all inner steps and never stored as
persistent task state. Query features/labels are not conditioning inputs.

## Output layout and initialization

Let N be the number of encoder parameter tensors. Outputs `[0:N]` give one
scalar residual per tensor in `encoder.named_parameters()` registration order,
scaled by `scalar_delta_scale`. Remaining outputs give consecutive rank
residual vectors in that same order for eligible weights only, scaled by
`low_rank_delta_scale`. Each rank is `min(config_rank, C_out)`. The explicit
`rank_layout` records name, parameter key, rank and absolute start/stop offsets.
The network output size is `N + sum(layer_ranks)`.

U/V initialization is copied exactly from current LRSG: U=0 and
V ~ N(0, 1/C_out), where 1/C_out is the variance. A private CPU generator seeded
98 creates V, preserving the surrounding RNG state. Global gate logits start
at 4 (sigmoid ≈ .982014), rank defaults to 4 and beta is fixed at 1. No L2,
column, spectral normalization, orthogonalization or unit-norm constraint is
applied to either U or V.

The coefficient is **1 + delta_c**, not delta_c. At gamma=1, zero residuals give
the original LRSG operator even with learned, nonzero U/V. CPU float64 tests
confirm bitwise-identical fast weights, query logits and encoder outer
gradients against the current LRSG helper, both at initialization and with
nonzero U. Backbone, rank,
U/V initialization, optimizer, learning rates, clipping, seeds, data and
episode protocols are retained. Validation/test now scale the correction with
gamma=2 by default, including validation used for best-checkpoint selection.

Support autograd uses `create_graph=False, retain_graph=True`; transport
explicitly detaches G. Thus support Hessians are absent while query loss
trains the encoder, global logits, U, V and GateNet through the fast updates.
Prototype initialization remains connected to the encoder. LRSG and GateNet
parameters never enter fast weights and only the outer Adam updates them.
At U=0 the initial V/rank-residual gradients are connected but zero. Likewise,
the zero final GateNet layer initially gives zero hidden-layer gradients.
U and scalar outputs learn first; subsequent steps activate the other paths.

## Configuration and checkpoint

`config.json` copies LRSG's complete feedback config. The method name,
task-conditioned flag, train/eval gamma controls and this section differ:

```json
"task_conditioning": {
  "enabled": true,
  "hidden_size": 128,
  "input_norm": "none",
  "scalar_delta_scale": 1.0,
  "low_rank_delta_scale": 1.0
}
```

To disable conditioning, set both `task_conditioning.enabled` and
`method_config.task_conditioned_gate` false. This removes GateNet parameters
and recovers global LRSG. To disable all transport additionally set
`lrsg.enabled`, `method_config.gradient_transport` and
`method_config.low_rank_transport` false.

The runner retains model seed 98, data seed 93, ResNet18, five inner steps,
encoder/classifier LR .01, Adam LR .001, clip 10, summed meta-batches of two,
30,000 training episodes and 300 validation episodes every 5,000 iterations.

`max-va.pth` uses method `fo-proto-tclrsgmaml`, format_version 1, full config,
model arguments and best validation score. `state.encoder` stores the encoder;
`state.lrsg` stores global logits/U/V plus `gate_net.*`; `state.architecture`
stores encoder names/shapes, rank, beta, enable flags, scales, GateNet structure
and the exact scalar/rank output mapping. Loading rejects architecture
mismatches and loads all state strictly. Validation/test use the learned
GateNet to compute fresh coefficients from each episode's support set.
As in LRSG, checkpoints do not implement optimizer-state training resumption.

### Optional: save every validation checkpoint

`experiment_config.save_all_checkpoints` (default `false`; absent from
`config.json`) keeps a snapshot at every validation step (every
`validate_every` tasks). With it set to `true`, saving writes, beside the
unchanged `max-va.pth`:

```text
model/checkpoints/index.json              # step, validation accuracy, which one is max-va
model/checkpoints/step_05000/max-va.pth
model/checkpoints/step_10000/max-va.pth
...
```

Each file has the `max-va.pth` format (plus a `step` field;
`best_validation_accuracy` holds that step's own validation accuracy), so
`MyLearner.load` and the evaluation scripts read it unchanged, e.g.
`--checkpoint .../model/checkpoints/step_15000/max-va.pth`. Snapshots use no
RNG: training, checkpoint selection, `max-va.pth` and the test are identical
with the flag on or off. Snapshots are kept on the CPU until the end of
training (about 45 MB each for ResNet18). Set the flag in the cloned
`config.json` before a run, for example:

```python
cfg_path = REPO_DIR / "baselines/fo_proto_tclrsgmaml/config.json"
cfg = json.loads(cfg_path.read_text())
cfg["experiment_config"]["save_all_checkpoints"] = True
cfg_path.write_text(json.dumps(cfg, indent=2))
```

Check: `python -m unittest baselines/fo_proto_tclrsgmaml/tests/test_save_all_checkpoints.py -v`.

### Validating every saved checkpoint

`eval_checkpoints_validation.py` evaluates all step checkpoints of one run on
that run's meta-validation domains only (no test task is generated):

- `fixed`: the training-time validation tasks themselves (5-way 5-shot,
  300 tasks, episode seed = data seed). Its gamma=1 accuracy is checked
  against `index.json`.
- `variable`: 2-20 ways, 1-20 shots, 600 tasks per domain (episode seed =
  data seed + 10000); the first 100 per domain also form a 300-task subset.

Each task is generated once and evaluated by every checkpoint with `steps0`
(no adaptation), `gamma0` (correction off, scalar gates kept) and `gamma1`
(trained update). Outputs: a per-task CSV, a summary CSV (raw and normalized
accuracy, overall and by shot bin) and a JSON with the step each view selects.

```bash
python baselines/fo_proto_tclrsgmaml/eval_checkpoints_validation.py \
    --run_dir <outputs>/fo_proto_tclrsgmaml_allckpt_final_data_seed_93 \
    --input_data_dir /content/meta_album_final --out_dir <outputs>/checkpoint_validation
```

### Encoder / transform swap

`eval_component_swap.py` keeps one encoder (default: max-va) and pairs it
with the whole transform (scalar gates, U, V, GateNet) of every saved step,
on the same validation episodes as `eval_checkpoints_validation.py`. Settings:
no adaptation, gamma0, each `--gammas` value (default 0.5, 1, 2; the encoder's
own transform included, so every swap competes with a scaled original) and
`matched` (per-task gamma giving the same first-step correction norm as the
own transform). It also logs the first-step correction-to-gradient ratio.
With `--reference_tasks_csv` the own transform must reproduce the earlier
per-task results exactly.

```bash
python baselines/fo_proto_tclrsgmaml/eval_component_swap.py \
    --run_dir <outputs>/fo_proto_tclrsgmaml_allckpt_final_data_seed_93 \
    --input_data_dir /content/meta_album_final --out_dir <outputs>/component_swap \
    --reference_tasks_csv <outputs>/checkpoint_validation/fo_proto_tclrsgmaml_allckpt_final_data_seed_93__ckpt_validation_tasks.csv
```

## Aggregate logging

The original episode logger is unchanged. Every validation interval, plus the
final partial interval, `metrics.py` logs to stdout and
`<logger.logs_dir>/lrsg_metrics.jsonl`, and to W&B if a run is already active.
It does not create a W&B run or introduce a W&B dependency.

The eight `lrsg/` metrics are retained: `scalar_gate_mean/min/max`,
`low_rank_correction_norm`, `original_gradient_norm`,
`correction_to_gradient_ratio`, `u_norm`, `v_norm`. Gate statistics now describe
actual conditioned gates across training episodes. Gradient diagnostics use
the actual clipped gradients and conditioned correction, averaged over
eligible tensors and training inner steps; the ratio includes beta.
U/V norms remain means over layers at the current outer snapshot.

New `tc/` diagnostics include `scalar_delta_mean/std/abs_mean`,
`low_rank_delta_mean/std/abs_mean`, and `low_rank_coeff_mean/std`. These moments
aggregate residual components across training episodes, once per episode.
`scalar_delta_task_std_mean` and `low_rank_delta_task_std_mean` additionally
compute each coordinate's population std across episodes and average those
stds, separating task variation from differences between layers/ranks.
Validation/test do not pollute training aggregates; logs reset the accumulators.

Because U/V are not normalized, delta_c/c should primarily be interpreted
through variation across tasks, not as an absolute directional magnitude
independent of U and V. Inspect mean, std and task-to-task variation alongside
`lrsg/correction_to_gradient_ratio`. Variation over a training interval can
also reflect outer parameter updates, not only differences between tasks.

## Run and verify

`method_config.train_gamma` defaults to **1**, and `method_config.eval_gamma`
defaults to **2** for both validation and test, with one value across all
shot/way conditions. After support-gradient clipping, the encoder gradient is
`sigmoid(a + delta_a) * G + (beta * gamma) * U diag(1 + delta_c) V^T G`.
Only the whole low-rank correction is scaled, exactly as in `eval_beta_sweep.py`;
encoder/classifier learning rates, scalar gates and head updates stay unchanged.
The sweep temporarily uses `eval_gamma=1` while scaling beta, avoiding double scaling.

Existing `max-va.pth` checkpoints need no retraining or tensor conversion. Missing
gamma fields in old configs default to train=1/eval=2. On checkpoint loading,
evaluation uses this baseline's current `config.json` `method_config.eval_gamma`
(or 2 if missing), overriding any saved evaluation gamma; other saved adaptation
settings remain authoritative. Set that field to **1** to restore legacy evaluation,
or use `MyLearner.load(path, eval_gamma=1)` / `test.py --eval_gamma=1`.
Future best-checkpoint selection uses validation with eval gamma (2 by default).
The existing Colab `run_baseline_experiment(...)` / `cdmetadl.run` call needs no
new arguments. Gamma-sweep reference CSVs still refer to legacy gamma=1 results.

Quick synthetic CPU checks (no dataset training or W&B run):
`python -B -m unittest discover -s baselines/fo_proto_tclrsgmaml/tests -p test_gamma_policy.py -v`.

```bash
python -u -m cdmetadl.run \
  --seed=93 \
  --input_data_dir=/content/meta_album_feedback \
  --submission_dir=/content/AG-Meta_Album/baselines/fo_proto_tclrsgmaml \
  --output_dir_ingestion=/content/ag_meta_outputs/fo_proto_tclrsgmaml/ingestion \
  --output_dir_scoring=/content/ag_meta_outputs/fo_proto_tclrsgmaml/scoring \
  --test_tasks_per_dataset=100 \
  --overwrite_previous_results=False \
  --save_train_raw_outputs=False

python baselines/fo_proto_tclrsgmaml/test.py \
  --checkpoint=/content/ag_meta_outputs/fo_proto_tclrsgmaml/ingestion/model/max-va.pth \
  --input_data_dir=/content/meta_album_feedback --seed=93 --test_tasks_per_dataset=100

python -m unittest discover -s baselines/fo_proto_tclrsgmaml/tests -v
```

Tests cover zero-residual equivalence, nonzero scalar/rank formulas, capped
rank layout, Conv reshape, ungated head updates, support-only detached
conditioning, episode isolation, FO and outer gradients, optimizer membership,
2/7/20-way evaluation, strict checkpoint round-trip/mismatch rejection, metrics,
config parity and real ResNet CPU backward after five inner steps.

Files: `model.py` (training/checkpoint), `helpers_fo_proto_tclrsgmaml.py`
(adaptation), `low_rank_transport.py` (LRSG formula), `task_transport.py`
(conditioning/mapping/metrics), `gate_net.py` (TCSG GateNet), `config.json`,
`metrics.py`, `test.py`, tests and this README. `api.py`, `network.py`,
`weight_names.py`, `metadata`, `test.py` and `metrics.py` are unchanged local
copies from LRSG for self-contained submission loading.

No full dataset training or GPU experiment was run. Existing FO-Proto-MAML
10/10 and FO-Proto-TCSGMAML 12/12 tests pass. The untouched LRSG suite passes
16/17; its metrics test fails on a 5.96e-8 float32 matrix-association rounding
difference at a seven-decimal assertion. Existing baseline files are unchanged.

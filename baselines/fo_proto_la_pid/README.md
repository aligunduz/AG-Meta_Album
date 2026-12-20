# FO-Proto-MAML with encoder-only LA-PID

Use `baselines/fo_proto_la_pid` as the submission directory. This controlled
variant changes the encoder update in this repository's FO-Proto-MAML. It keeps
the classifier and Meta-Album protocol fixed. The default uses **bounded
relative gains**. Set `la_pid.gain_mode` to `"absolute"` in `config.json`
to reproduce the original local equation-based gain parameterization.

## Method and sources

The update, generator inputs and initialization draw on Algorithm 1 and Eqs. (5), (6) and (9) of
[Yu et al., ICML 2024](https://proceedings.mlr.press/v235/yu24h.html)
([full paper, including appendices](https://openreview.net/pdf?id=LabSWooau0)).
The [authors' GitHub listing](https://github.com/yuguopin/LA-PID) was visible
in a cached page. Requests for the optimizer and training source files returned
404. Only the [IEEE abstract for Zhang et al., TPAMI 2026](https://ieeexplore.ieee.org/abstract/document/11391555)
was accessible. The bounds and relative parameterization are local design
choices. Report the gain mode and its settings when citing this experiment as
an equation-based adaptation of the ICML method. Exact author-code parity
and agreement with the journal extension remain unverified.

### Update at inner step t

For each encoder parameter tensor separately, let g_t be the support
cross-entropy gradient, detached and clipped elementwise to [-10, 10].
Compute all gains from the current fast weights and g_t before updating any
tensor. The following operations apply independently to each tensor.

```text
I_0       = 0
I_t       = sum_{m=0}^{t-1} alpha^(t-m) g_m
D_0       = 0
D_t       = (1 - alpha^t) (g_t - g_{t-1})                    for t >= 1
delta_t   = -K_P,t g_t - K_I,t I_t + K_D,t D_t
theta_t+1 = theta_t + delta_t
I_t+1     = alpha (I_t + g_t)
```

Both history sums are empty at step zero. Only the previous gradient and
the weighted sum need storage. History belongs to a single call to `adapt`
and never enters a checkpoint. The current gains act on gradient history,
so earlier gains are not folded into the sum.

**Derivative ambiguity.** Eq. (4) recursively smooths successive gradient
differences. In the printed Eq. (5), the gradient difference uses the same
index t for every m. Its coefficient sum is
`sum_{m=0}^{t-1} (alpha^(t-m) - alpha^(t-m-1)) = alpha^t - 1`.
The preceding minus sign gives the positive D term above. With a zero
initial difference the two forms generally diverge at t = 2. Algorithm 1
explicitly selects Eq. (5), so the code uses that form. The numerical test
expands both sums in Eq. (5) independently.

For class k, c_k is the mean embedding of its support examples. The initial
head has rows `W_k = 2 c_k` and biases `b_k = -||c_k||²`. Both tensors use
`h_next = h - 0.01 * clip(stop_gradient(dL_support/dh), -10, 10)`.
The head and cloned encoder weights are separate inner coordinates. During
training the query loss differentiates through prototype initialization,
weight statistics and generated gains. Support gradients have no higher-order
graph. Validation and testing run the same updates with gradients enabled
only to obtain support derivatives. No learned classifier is stored.

### Selecting the gain parameterization

Both modes use the same MLP, the same initial P, I and D gains, and the
update above. Let z be one raw MLP output and K0 its configured initial
gain. The learning rate enters through K0 exactly once.

| `la_pid.gain_mode` | Gain | Final bias at initialization |
| --- | --- | --- |
| `"bounded_relative"` (default) | `K = K0 * (1 + s * tanh(z))` | 0 |
| `"absolute"` (original local variant) | `K = z` | K0 |

The default `la_pid.relative_span` is **0.9**. For positive initial gains
this bounds each output between 0.1 and 1.9 times K0. With the default
initialization the P and I ranges are [0.001, 0.019] and the D range is
approximately [185.51, 3524.69]. This is a symmetric experimental choice
around the original initialization. It allows substantial movement while
keeping all three active gains positive. It has not been tuned or validated.
Use a span strictly between 0 and 1. Absolute mode ignores the span and
allows negative or arbitrarily large outputs.

At z = 0 the derivative of K/K0 with respect to z is s for all three active
gains. This keeps the much larger initial D scale from requiring a large
change in its raw output to achieve a modest relative change. The actual
coefficient on the gradient difference remains `K_D * (1 - alpha^t)`.
The bound does not guarantee stable optimization, positive alignment with
the support gradient, or a useful learned D term. Large raw outputs can
saturate tanh. Check the diagnostics below before interpreting results.

Use separate output directories for the two modes, with the same seeds
and episode protocol. Describe the bounded variant explicitly in reports
because it changes the gain generator's output function.

### Generator and choices left open by the paper

* One layer means one encoder parameter tensor in the repository's functional
  order. All 20 convolution kernels and 40 BN affine tensors participate.
  BN running buffers and the two task-local classifier tensors are excluded.
* Eq. (6) names weight means, variances and gradients without specifying the
  gradient reduction or variance convention. Use one signed mean of the
  clipped gradient per tensor, following the local ALFA convention. Use
  population variance over all entries of each weight tensor.
* Concatenate all 60 means, all 60 variances, then all 60 gradient means.
  A single two-linear-layer MLP with ReLU between layers is shared across
  tasks and steps. Its linear output has three contiguous blocks in P, I, D
  order. The hidden width is unspecified. The default uses the input width
  of 180. Only bounded relative mode maps the linear outputs through tanh.
  Neither mode adds a per-step gain table, weight decay or gradient normalization.
* `la_pid.initial_gains = "equation_9"` uses Section 3.2 with
  `r = method_config.encoder_lr = 0.01`. Set
  `K_P = K_I = r` and `K_D = r/4 + (1 + 16*pi²/9)/r + 1/2 ≈ 1855.09884`.
  A three-number array can override the initialization for ablations.
  With `[0.01, 0, 0]` the initial updates equal FO-Proto-MAML. In bounded
  relative mode, a zero initial gain permanently disables its term and
  negative initial gains are rejected. In absolute mode all outputs can
  move away from zero after an outer update. P remains learnable in both.
* Algorithm 1 gives random generator initialization, while Remark 3.3 calls
  for prescribed initial gains. Use PyTorch's random first linear layer,
  a zero final weight matrix and mode-specific final biases as above. The
  first meta-batch starts with constant gains. Only the output layer can
  receive nonzero gradients until its weights move. The generator then
  learns task dependence. The extra initialization uses a forked CPU
  generator seeded with `la_pid.generator_seed = 98` and leaves CUDA,
  Python and NumPy RNGs untouched.
* **Report alpha with any result.** Appendix A gives the range [0, 1].
  Section 3.2 uses 1 in the initialization derivation, which would disable
  D entirely in Eq. (5). I chose `la_pid.alpha = 0.999995` as a fixed,
  untested experimental setting. At the requested r, this makes the first
  nonzero difference coefficient `K_D (1 - alpha) ≈ 0.00928`, near the
  base step scale. It reaches about 0.0371 at t = 4 before learning.
  This is a design assumption, with no empirical stability or optimality
  claim. Changing alpha can change the update scale substantially.
* The query loss updates both the persistent encoder initialization and
  generator via Adam. This follows the repository's first-order outer
  optimization and interprets Eq. (7) as differentiation with respect to
  generator parameters through the adapted weights.

### Additional parameters

With L encoder tensors and hidden width H, the MLP adds
`(3L + 1)H + (H + 1)3L` trainable parameters. For L = 60 and H = 180 this
gives **65,160** including both biases. Gradient history adds no parameters.
The code reports the actual module count at construction and validation.

## Experimental controls

The paper's original backbones, episode budgets, optimization schedule and
head adaptation are replaced by the existing Meta-Album comparison protocol.
The encoder is a shared, trainable ResNet-18 initialized once from scratch.
The model seed is 98. Run separate experiments for data seeds 93, 97 and 101.

| Setting | Value |
| --- | --- |
| Image size | 128 × 128 |
| Meta-training | 30,000 tasks, 5-way 10-shot |
| Validation | 300 tasks, 5-way 5-shot every 5,000 tasks, 3 datasets |
| Query | 20 images per class |
| Inner loop | 5 steps, base and head rates 0.01 |
| Outer loop | Adam at 0.001, sum of two per-task clipped gradients |
| Clipping | Elementwise [-10, 10] before PID and before outer accumulation |
| Selection | Highest pooled validation accuracy, earliest tie |
| Default test | 100 tasks per dataset, 2–20 ways, 1–20 shots subject to available data |

Functional BN still uses batch statistics separately for support and query,
including at evaluation. The runner controls sampling, splits and transforms.
Use the same data root for every baseline. Check for `info/episodes.json`,
which can override the runner's episode counts per class and ways/shots.
The standalone script assumes standard Meta-Album settings without overrides.

## Checkpoints and failures

After each completed validation with strictly higher pooled accuracy,
the baseline immediately saves the selected encoder, generator, layout,
method, configuration and validation score to `ingestion/model/max-va.pth`.
It writes and flushes a temporary file in the same directory, closes it and
publishes it with `os.replace`. If writing or replacing fails, the error
propagates and the previous checkpoint remains in place. The final runner
save uses the same code. No extra model is constructed during validation
saves, preserving the random stream.

Nonfinite values still stop the experiment. After a failure, use the
evaluation-only command below to evaluate the last saved best checkpoint.
Before the first completed validation (normally task 5,000) there is no
validated snapshot to recover. A partial run must be reported as incomplete.
Checkpoints omit Adam, episode sampler and gradient history state. They
support evaluation only. Use persistent storage if the Colab runtime itself
might be lost. Files under `/content` disappear when the runtime is deleted.

The native logger supplies `ingestion/logs`, so the checkpoint lives in its
sibling `model` directory. A custom logger can supply `model_dir` explicitly.
For other log directory names the fallback is `<logs_dir>/model`. A logger
without either path triggers a warning and retains in-memory selection only.
Format v2 records the gain mode and scales. Loading v1 selects the legacy
absolute mapping even when the current submission uses bounded gains.

## Diagnostics

Validation summaries go to `ingestion/logs/la_pid_metrics.jsonl`. Training
summaries go to `ingestion/logs/la_pid_train_metrics.jsonl` for task 1 and
every `la_pid.train_log_every` tasks (default 100, set 0 to disable).
Training records describe that task's adaptation before any Adam step
using its query loss. Neither logging path samples extra tasks. Summaries
also go to stdout and any active W&B run in the training process.

* Inspect `kd_mean_abs_relative_change` and `kd_max_abs_relative_change`
  for movement from initialization. Relative changes use `abs(K/K0 - 1)`
  and are omitted for a zero reference. All three gains have negative
  fractions. Bounded gains with positive references also have a fraction
  within the outermost 1% of the allowed deviation from K0.
* Compare `p_l2`, `i_l2` and `d_l2` with `update_l2` and `gradient_l2`.
  These are per-tensor norms of the actual weighted terms, combined update
  and clipped gradient. The signed terms can cancel. I and D are zero on
  the first step. Norms and gains have per-step means, overall extrema and
  means, plus per-tensor means in the JSON files.

## Colab with data seed 93

Use a GPU runtime with the same dependencies as the comparison runs.
Place this local checkout including the new directory at
`/content/AG-Meta_Album` and the prepared datasets with
`info/meta_splits.txt` at `/content/meta_album_feedback`.
Use the following cells from the repository root.

```python
%cd /content/AG-Meta_Album
```

Train, validate, reload the best checkpoint for testing and score.

```bash
%%bash
python -u -m cdmetadl.run \
  --seed=93 --image_size=128 \
  --input_data_dir=/content/meta_album_feedback \
  --submission_dir=/content/AG-Meta_Album/baselines/fo_proto_la_pid \
  --output_dir_ingestion=/content/ag_meta_outputs/fo_proto_la_pid/93/ingestion \
  --output_dir_scoring=/content/ag_meta_outputs/fo_proto_la_pid/93/scoring \
  --test_tasks_per_dataset=100 \
  --overwrite_previous_results=False --save_train_raw_outputs=False
```

For evaluation only, use the saved checkpoint. This reports pooled query
accuracy. The combined runner above produces the full scoring report.

```bash
%%bash
python -u baselines/fo_proto_la_pid/test.py \
  --checkpoint=/content/ag_meta_outputs/fo_proto_la_pid/93/ingestion/model/max-va.pth \
  --input_data_dir=/content/meta_album_feedback \
  --seed=93 --image_size=128 --test_tasks_per_dataset=100
```

For the other data seeds change both the seed flag and the output/checkpoint
directory component. Keep the generator and model seeds fixed.

## Verification

Tests were written and left unexecuted at the user's request. No training,
evaluation, pass rate or measured stability is reported.

```bash
python -m unittest discover -s baselines/fo_proto_la_pid/tests -v
```

`tests/test_la_pid.py` covers the explicit sums, gain initialization and
inputs, proportional-only reference equivalence, first-order gradients,
query gradients, variable episodes, RNG and sampler parity on indexed data,
parameter count, nonfinite values, logging and checkpoint restoration.
It also checks gain bounds at extreme inputs, relative sensitivity, D
movement over repeated tiny-model Adam updates, component norms, a NaN
after validation, failed file replacement and old checkpoint migration.
`tests/test_pipeline.py` uses a temporary submission copy and synthetic RGB
images to exercise two training tasks, validation, real ResNet-18 checkpoint
reload, prediction, scoring and standalone evaluation. Neither test changes
the production configuration. Real Meta-Album performance remains unmeasured.

# FO-Proto-MAML with a Geometry-Adaptive Preconditioner (GAP)

Use `baselines/fo_proto_gap` as the submission directory; checkpoint method
`fo-proto-gap`. This controlled variant changes only the encoder's inner-loop
update in this repository's FO-Proto-MAML. Backbone, data, seeds, episode
sampling, classifier head, clipping, outer optimiser, meta-batch, validation
schedule and best-validation selection are identical to `fo_proto_maml`.

## Source

Kang, Hwang, Eo, Kim and Rhee, *Meta-Learning with a Geometry-Adaptive
Preconditioner*, CVPR 2023, pp. 16080-16090
([CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Kang_Meta-Learning_With_a_Geometry-Adaptive_Preconditioner_CVPR_2023_paper.html),
[arXiv 2304.01552](https://arxiv.org/abs/2304.01552)). The implementation
follows Section 3.1.1, Eqs. (6)-(8), (10)-(12) and Algorithm 1.

The GAP + Proto-MAML experiment with a ResNet-18 under Meta-Dataset's
variable-way, variable-shot episodes is Section 5.1.5 / Table 4 of the same
arXiv/CVPR paper. I did not find a separate journal extension of GAP; if you
have one in mind, check whether it changes anything below. TSP (2024) reports
GAP+Proto-MAML and Approximate GAP+Proto-MAML as baselines and notes GAP's
SVD cost (about 14 s per task in its setting). The authors' code was not
checked (no access from this session), so this is an equation-based
reimplementation.

## Maths

For each preconditioned encoder tensor l with clipped, detached support
gradient G (shape C_out x C_in x k x k for a convolution):

```text
mode-1 unfold:  G -> C_out x (C_in k^2)            if C_out <= C_in k^2
                G -> (C_in k^2) x C_out            otherwise (transpose)
                so the matrix is d x n with d <= n
thin SVD:       G = U Sigma V^T                     U: d x d, Sigma: d, V: n x d
meta-parameter: M^l = diag(Sp(m_1), ..., Sp(m_d)),  Sp(x) = 0.5 log(1 + exp(2x)) > 0
Eq. (8):        G~ = U (M^l Sigma) V^T  (= U M^l U^T G)
fold back to the tensor shape, then
                W <- W - encoder_lr * G~            (Algorithm 1, sequential steps)
```

`P = blkdiag(U M U^T)` is symmetric positive definite (all Sp(m) > 0), so G~
is always a descent direction (`<G, G~> > 0`), the property behind the paper's
Riemannian-metric theorem.

**Approximate GAP** (Eq. 12, optional `gap.variant = "approximate"`):
`G~ = M^l G` on the unfolded matrix, i.e. a fixed per-row (per-output-channel
when C_out <= C_in k^2) positive scaling with no SVD.

**Initialisation.** `M^l = I` (paper), i.e. `m = 0.5 log(e^2 - 1) ≈ 0.4338`.
At initialisation the inner loop therefore equals FO-Proto-MAML up to SVD
round-off; a test checks this including the outer gradients.

**Outer loop.** Eqs. (10)-(11) meta-learn theta (encoder initialisation) and
phi = {m^l}. Both use Adam on the summed, per-task-clipped query gradients of
a meta-batch of two, exactly as FO-Proto-MAML. theta uses `outer_lr = 0.001`;
m uses its own parameter group, `gap.preconditioner_lr = 0.001`.

**First order.** Support gradients are computed with `create_graph=False`
and detached, so U, Sigma, V are constants. The query loss still reaches every
m^l through the fast weights `W - lr * U diag(Sp(m)) Sigma V^T`, so the
preconditioner is learned. No gradient flows through the SVD itself, which
also avoids the unstable SVD backward for near-equal singular values.

### Additional parameters

One scalar per row of each unfolded convolution kernel, `d = min(C_out, C_in k^2)`:

| Convolutions | d each | total |
| --- | --- | --- |
| stem 64x3x7x7 | 64 | 64 |
| 4 x 64x64x3x3 | 64 | 256 |
| 128 stage: 3x3 (x4), 1x1 skip | 128 / 64 | 576 |
| 256 stage: 3x3 (x4), 1x1 skip | 256 / 128 | 1,152 |
| 512 stage: 3x3 (x4), 1x1 skip | 512 / 256 | 2,304 |
| **20 convolutions** | | **4,352** |

## Assumptions and differences from the paper

Report these with any GAP number.

1. **Backbone, data and schedule are this repository's, not the paper's.**
   ResNet-18 trained from scratch at 128 px (the paper initialises its
   Meta-Dataset ResNet-18 from an ImageNet-pretrained k-NN baseline), 30k
   tasks of 5-way 10-shot training, 5 inner steps (paper: 10 train, 40 test),
   inner rate 0.01 (paper: 0.1), meta-batch 2 (paper: 16), no LR decay
   (paper: x0.8 every 10k). Chosen for a fair comparison with every other
   baseline here, not to reproduce Table 4.
2. **First-order.** The paper does not say whether its Proto-MAML
   experiments are first-order; Eq. (10) suggests second order. This baseline
   is first-order like FO-Proto-MAML and the main method.
3. **Which tensors.** The paper preconditions "only convolutional layers".
   Here every encoder tensor with ndim >= 2 is preconditioned, which in this
   ResNet-18 is exactly the 20 conv kernels (including the three 1x1 skip
   convs). The 40 BN affine tensors use plain SGD at `encoder_lr`.
4. **Head.** The Proto-MAML head (W = 2c, b = -||c||^2) is adapted with plain
   SGD at `classifier_lr`, as in FO-Proto-MAML. The paper does not
   precondition the classifier either.
5. **Clipping order.** FO-Proto-MAML clips each support gradient elementwise
   to [-10, 10]. GAP is applied to the clipped gradient. G~ itself is not
   clipped again.
6. **Outer rate for M.** The paper tunes beta_2 per setting (1e-5 to 3e-3).
   No tuning was done here: `preconditioner_lr = outer_lr = 0.001`. This is
   the main untuned knob; consider reporting it or running one alternative
   (e.g. 1e-4) on one seed.
7. **Decomposition (default `"gram_eigh"`).** The default gets U from
   `eigh(G G^T)` (a d x d problem, d <= 512) and applies `U M U^T G`. Because
   `G G^T = U Sigma^2 U^T` and `U^T G = Sigma V^T`, this is the same operator
   as Eq. (8), and a test checks it against the literal SVD form. It is used
   because the literal SVD made training 4-5x slower on Colab (L4). Its cost
   is that the Gram matrix squares the condition number, so directions with
   very small singular values are less accurate; those carry almost no
   gradient. Eigenvectors are flipped to descending order so that `m_i` pairs
   with the i-th largest singular direction, as in the SVD. Set
   `"decomposition": "svd"` for the literal `torch.linalg.svd(full_matrices=False)`.
   Either runs in the training dtype (float32 on GPU); a failed GPU
   factorisation is retried once on the CPU in float64. State in the paper
   that GAP's U was computed by an eigendecomposition of G G^T.
8. **Equation (9) vs Algorithm 1.** Eq. (9) writes the K-step update as one
   sum; Algorithm 1 applies it step by step with a fresh SVD at each step.
   The code follows Algorithm 1.
9. **NaN handling** (`gap.on_nonfinite`). Raw `m` must be finite and
   `Sp(m)` strictly positive (Sp(-inf) = 0 would make the preconditioner only
   semi-definite); both are checked before every preconditioning. Non-finite support losses,
   gradients, GAP directions, fast weights, query outputs, outer gradients or
   parameters raise `FloatingPointError`. The best checkpoint is written to
   `ingestion/model/max-va.pth` (atomic replace) every time validation
   improves, so it is never only in memory. With the default `"return_best"`
   training stops at the bad task, the event goes to
   `ingestion/logs/gap_events.jsonl`, stdout and W&B
   (`gap/nonfinite_abort_iteration`), and testing proceeds on the best
   checkpoint. If no validation has happened yet, or with `"raise"`, the
   error is re-raised. **Report any seed that aborted.** FO-Proto-MAML has no
   such check (it only clamps).

## Logging

Every validation (and every `gap.train_log_every = 100` training tasks,
plus the first) logs to `ingestion/logs/gap_metrics.jsonl` /
`gap_train_metrics.jsonl`, stdout, and the active W&B run if one exists:
mean/min/max/std of `Sp(m)`, per-step and overall `||G||`, `||G~||`,
`cos(G, G~)`, the norm ratio, and per-tensor values. The per-task loss and
accuracy logging is the runner's, unchanged.

## Runtime

Exact GAP needs U for 20 kernels at each of the 5 inner steps, for every
training, validation and test task. The literal SVD (largest 512 x 4608)
was 4-5x slower than FO-Proto-MAML on a Colab L4, so the default is
`"gram_eigh"` (same operator, 512 x 512 eigendecomposition at most). If it
is still too slow, `"variant": "approximate"` is the paper's own cheaper
variant (Eq. 12, no decomposition); report it as Approximate GAP.

## Colab with data seed 93

Same runtime and dependencies as the other comparison runs. Put the checkout
including this folder at `/content/AG-Meta_Album` and the data, with
`info/meta_splits.txt`, at `/content/meta_album_feedback`.

```python
%cd /content/AG-Meta_Album
```

Run the tests first (CPU is fine, the pipeline test builds a tiny synthetic
dataset):

```bash
%%bash
python -m unittest discover -s baselines/fo_proto_gap/tests -v
```

Train, validate, reload the best checkpoint, test and score:

```bash
%%bash
python -u -m cdmetadl.run \
  --seed=93 --image_size=128 \
  --input_data_dir=/content/meta_album_feedback \
  --submission_dir=/content/AG-Meta_Album/baselines/fo_proto_gap \
  --output_dir_ingestion=/content/ag_meta_outputs/fo_proto_gap/93/ingestion \
  --output_dir_scoring=/content/ag_meta_outputs/fo_proto_gap/93/scoring \
  --test_tasks_per_dataset=100 \
  --overwrite_previous_results=False --save_train_raw_outputs=False
```

Evaluation only, from the saved checkpoint (pooled query accuracy):

```bash
%%bash
python -u baselines/fo_proto_gap/test.py \
  --checkpoint=/content/ag_meta_outputs/fo_proto_gap/93/ingestion/model/max-va.pth \
  --input_data_dir=/content/meta_album_feedback \
  --seed=93 --image_size=128 --test_tasks_per_dataset=100
```

For data seeds 97 and 101, change `--seed` and the `93` in the output and
checkpoint paths. The model seed (98) stays fixed.

## Files

| File | Role |
| --- | --- |
| `gap.py` | Sp map, unfolding, `GAPPreconditioner` (exact and approximate) |
| `helpers_fo_proto_gap.py` | Proto head, inner loop, query loss, finiteness checks |
| `gap_metrics.py` | JSONL/stdout/W&B summaries and abort events |
| `model.py` | MetaLearner/Learner/Predictor, Adam groups, on-disk best checkpoint |
| `config.json` | FO-Proto-MAML config plus `method_config.gap` and the `gap` block |
| `network.py`, `api.py`, `weight_names.py`, `test.py` | Byte-identical copies from `fo_proto_maml` |
| `tests/test_gap.py` | Eq. (8) vs literal SVD, unfolding, Sp, approximate variant, positive definiteness, identity = FO-Proto-MAML, first-order meta-gradient vs finite differences, variable ways/shots, RNG and sampler parity, layout and 4,352 count, NaN abort, checkpoint round trip, W&B |
| `tests/test_pipeline.py` | Real ResNet-18 through ingestion, scoring and `test.py` on synthetic images |

## Verification status

The tests were written but not run, at the user's request. No training,
timing, accuracy or stability result is reported.

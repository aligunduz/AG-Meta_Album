# FO-Proto-MAML + task-conditioned learned per-tensor inner step size

**FO-Proto-MAML whose inner step size per encoder tensor is predicted from the
support set by a GateNet; no gradient transform, no change of direction.**

Submission key: `fo_proto_tc_layerlr_maml`; checkpoint method: `fo-proto-tc-layerlr-maml`.

## Why this baseline exists

Reviewer point 4.2: the magnitude-only test variant of LR-only TC (`mag_layer`,
41.59%) beats the full transformation (41.14%), but it borrows the task- and
step-specific norms of the trained low-rank transform and an encoder trained
with it. `fo_proto_layerlr_maml` (one fixed step size per tensor, 39.36%) does
not depend on the task. This baseline is the missing control: step sizes that
depend on the task and the inner step, trained from scratch, with the raw
gradient direction and no low-rank path.

## Update rule

For task `tau`, inner step `s` and encoder tensor `j`:

```text
z_tau          = mean(support features), detached     (same embedding as LR-only TC)
delta_tau      = GateNet(z_tau), reshaped to (5, 60)
lambda[s, j]   = exp(log_scale[s, j] + delta_tau[s, j])
theta_next[j]  = theta[j] - 0.01 * lambda[s, j] * g[j]
```

- `g` is the clipped, detached support gradient (unchanged FO-Proto-MAML).
- `log_scale` (5 x 60) and the GateNet output layer start at zero, so the first
  adaptation is exactly FO-Proto-MAML. No upper or lower bound.
- GateNet is the LR-only TC network (Linear 128, ReLU, Linear; zero output
  layer; hidden init inside `fork_rng`, so the encoder RNG stream is unchanged).
  Only its output size differs: 5 x 60 = 300.
- `inner_lr.per_step=true` (default): one multiplier per inner step. Set it to
  `false` for one multiplier per tensor shared by the five steps (GateNet output 60).
- The two task-local prototype classifier tensors keep the fixed step 0.01.
- No low-rank residual, scalar gate, U/V, EMA or curvature.

The query loss trains `log_scale` and GateNet through
`theta_K[j] = theta_0[j] - sum_s alpha[s, j](z) * g_s[j]`.

## Preserved settings

`config.json` is `fo_proto_layerlr_maml/config.json` with the method name,
`task_conditioned_gate=true`, `inner_lr.per_step=true` and the
`task_conditioning` section. `api.py`, `network.py`, `weight_names.py` and
`test.py` are byte-identical copies from `fo_proto_layerlr_maml`; `gate_net.py`
is a byte-identical copy from `fo_proto_tclrsgmaml`. No existing baseline or
ingestion/scoring code is modified.

| Setting | Value |
| --- | --- |
| Encoder | ResNet18, pretrained=False; model seed 98 |
| Inner steps; base encoder / classifier step | 5; 0.01 / 0.01 |
| Outer optimizer / LR | Adam / 0.001 for encoder, `log_scale` and GateNet together |
| Meta-batch | 2 tasks, sum gradients, no averaging |
| Clipping | elementwise +-10 on support gradients; per-task outer gradients before the sum |
| Training budget | 30,000 tasks; validation on 300 tasks every 5,000 |
| Train / validation episodes | 5-way 10-shot / 5-way 5-shot, 20 queries per class |
| Test episodes | unchanged runner: 2-20 ways, 1-20 shots, 20 queries per class |
| Checkpoint selection | strict improvement of pooled validation accuracy, `max-va.pth` |

## Logs

At every validation interval `inner_lr_metrics.jsonl` (runner logs directory),
stdout and an already-active W&B run receive:

- `inner_lr/base_scale_min|geomean|max`: `exp(log_scale)`.
- `inner_lr/task_scale_min|geomean|max`, `task_scale_geomean_weight|vector`,
  `task_scale_geomean_step_1..5`: the actual multipliers `lambda` over the
  interval's training episodes.
- `inner_lr/task_log_scale_std_mean`: std of `log lambda` across episodes per
  coordinate, averaged (task variation plus outer-update drift).

The JSONL file also stores every per-tensor multiplier under `scales`. For
comparison, LR-only TC's first-step norm ratio was 55-250x and Layer-LR's
multipliers stayed at 1-2x.

## Run

Same data directory, test-task count and data seeds as the final runs:

```python
run_baseline_experiment("fo_proto_tc_layerlr_maml", input_data_dir="/content/meta_album_final",
                        output_dir="<output>/fo_proto_tc_layerlr_maml_final_data_seed_93",
                        data_seed=93, test_tasks_per_dataset=600,
                        overwrite_previous_results=False, save_train_raw_outputs=False)
```

Repeat for data seeds 97 and 101. No test, training or GPU run was made while
preparing this baseline.

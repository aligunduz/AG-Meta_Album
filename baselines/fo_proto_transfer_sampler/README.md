# FO-Proto-MAML with a transfer-based episode sampler (pilot)

Question: with the same meta-training budget, does choosing which source
episodes FO-Proto-MAML trains on, by their measured transfer value to a held-out
training domain, improve five-step accuracy on genuinely unseen domains?

The random arm and the transfer arm are two modes of this one baseline
(`sampler` in `config.json`), so they share the folds, practice-target schedule,
candidate pool and everything else. Runs go through the standard
`cdmetadl.run` and the AG_Meta_Album Colab notebook.

## Plan

1. Fixed domain-level folds. **(done: `domain_folds.py`)**
2. Shared training loop: FO-Proto-MAML with the rotating practice-target
   schedule and candidate pool; `sampler: "random"`. **(done: `model.py`,
   `sampler.py`, `config.json`)**
3. Transfer scoring on 5-way 1-shot probes after five inner steps (per-tensor
   normalized alignment), dataset weights applied to the clipped per-task
   gradient; `sampler: "transfer"`.
4. Analysis controls from the transfer run's weight log: `sampler: "mix"` and
   `sampler: "sched"` (Sched only if transfer beats Mix).
5. Paired evaluation on identical 5-way 1-shot test episodes: Δ5 primary,
   Δ0 and Δ1 − Δ0 descriptive, per domain; any-way any-shot secondary.

## Folds (fixed before the pilot)

| Fold | Test | Validation |
|---|---|---|
| 1 | Large Animals, Small Animals | Plants, Plant Diseases |
| 2 | Plants, Plant Diseases | Large Animals, Small Animals |
| 3 | Manufacturing, Remote Sensing | OCR, Vehicles |
| 4 | OCR, Vehicles | Microscopy, Human Actions |
| 5 | Microscopy, Human Actions | Manufacturing, Remote Sensing |

The remaining six domains (18 datasets) are the training domains. All three
datasets of a domain follow its assignment. Folds 1 and 2 share the same six
training domains, so they are not independent training sets; report Folds 1–2
and 3–5 separately before averaging. Domain → datasets (Set-0, Set-1, Set-2)
are in `domain_folds.DOMAINS`.

`build_fold_dir` writes `/content/meta_album_fold<k>/` with one symlink per
dataset, `info/meta_splits.txt` (`meta-train`, `meta-validation`, `meta-test`)
and `info/fold.json`. The repository's `prepare_datasets_information` reads the
fixed `meta-validation` list (as for miniImageNet), so no ingestion change is
needed.

## What the baseline does (step 2)

Everything is FO-Proto-MAML (`baselines/fo_proto_maml`): ResNet-18, functional
Proto-MAML head, 5 inner steps, inner LR 0.01/0.01, Adam 0.001, per-task
elementwise clipping at 10, summed meta-batches of 2, 30,000 training episodes,
300 validation episodes every 5,000, strict-improvement `max-va.pth`, and the
same five-step test-time `fit`. The differences are in `meta_fit`:

- **Practice target.** The fold's six training domains take turns, one per
  round of `practice_interval` = 1,000 training episodes. Each cycle of six
  rounds uses every domain once, in an order fixed by `schedule_seed` (same
  schedule for every sampler mode). Episodes from the practice domain are set
  aside and do not enter the outer loss.
- **Weights.** Each training episode's clipped gradient is multiplied by its
  dataset weight before the meta-batch sum. `random`: weight 1 for every
  episode, i.e. FO-Proto-MAML on the remaining five domains of each round.
- **Budget.** 30,000 counts training episodes only; set-aside episodes are drawn
  on top (about 1 in 6). `max_draw_factor` caps the draws.
- **Fold check.** `fold` in `config.json` must equal `FOLD` in the DATA cell; an
  episode from a dataset outside that fold stops the run.
- **Log.** `sampler_log.json` is saved next to `max-va.pth` (per round: practice
  domain, episodes used and set aside per dataset, weight sums). It is copied to
  Drive and W&B with the model folder.

The checkpoint method is `fo-proto-transfer-sampler`.

## Colab notebook (AG_Meta_Album)

**DATA cell.** Run this instead of the `DATA` cell (after the cell that
extracts set0/set1/set2 into `/content/meta_album_datasets`):

```python
# @title DATA (domain folds) - run this INSTEAD of the DATA cell
import sys
from pathlib import Path

sys.path.insert(0, "/content/AG-Meta_Album")
from baselines.fo_proto_transfer_sampler.domain_folds import (
    build_fold_dir, fold_domains, fold_split)

# Only change this:
FOLD = 1  # 1-5

LOCAL_DATASETS = Path("/content/meta_album_datasets")
EXPERIMENT_MODE = f"fold{FOLD}"
INPUT_DATA_DIR = build_fold_dir(
    FOLD,
    [LOCAL_DATASETS / s for s in ("set0", "set1", "set2")],
    f"/content/meta_album_{EXPERIMENT_MODE}",
    overwrite=True,
)
TEST_DATASET_NAMES = fold_split(FOLD)["meta-test"]
TEST_TASKS_PER_DATASET = 600

domains = fold_domains(FOLD)
print(f"Mod                  : {EXPERIMENT_MODE}")
print(f"input_data_dir       : {INPUT_DATA_DIR}")
print(f"Train domains        : {', '.join(domains['train'])}")
print(f"Validation domains   : {', '.join(domains['valid'])}")
print(f"Test domains         : {', '.join(domains['test'])}")
print(f"Toplam test görevi   : {len(TEST_DATASET_NAMES) * TEST_TASKS_PER_DATASET}")
```

**PARAMETRELER cell.** Replace its first lines (up to `RUN_NAME`) with:

```python
from pathlib import Path

BASELINE = "fo_proto_transfer_sampler"
SAMPLER = "random"  # step 3 adds "transfer"
DATA_SEED = 93

# Sadece kayıt amaçlıdır; baseline içindeki sabit model seed değiştirilmez.
MODEL_SEED = 98

CONFIG_FILE = f"/content/AG-Meta_Album/baselines/{BASELINE}/config.json"
!sed -i 's/"fold": [0-9]*/"fold": {FOLD}/' {CONFIG_FILE}
!sed -i 's/"sampler": "[a-z]*"/"sampler": "{SAMPLER}"/' {CONFIG_FILE}
!grep -E '"(fold|sampler)":' {CONFIG_FILE}

RUN_NAME = f"{BASELINE}_{SAMPLER}_{EXPERIMENT_MODE}_data_seed_{DATA_SEED}"
```

The rest of the cell, and the `WANDB` and `TRAIN` cells, stay as they are.

The `sed` lines edit `config.json` in the Colab checkout. Before a later
`git pull` in the same runtime, undo them:
`!git -C /content/AG-Meta_Album checkout -- baselines/fo_proto_transfer_sampler/config.json`

Fold 1 is the implementation check: read training and validation logs only, and
do not open its test numbers until the sampler settings are frozen for all
five folds.

## Files

- `model.py`: `MyMetaLearner`, `MyLearner`, `MyPredictor` (FO-Proto-MAML plus
  the two changes above).
- `sampler.py`: `PracticeSchedule`, the episode weights, `SamplerRecord`.
- `domain_folds.py`: fixed folds and the fold-directory builder.
- `config.json`: FO-Proto-MAML's config plus `fold`, `sampler`,
  `sampler_config`; `validation_datasets` is `null` (the fold fixes validation).
- `test.py`: standalone test of `max-va.pth` (same as FO-Proto-MAML's).
- `api.py`, `network.py`, `weight_names.py`, `metadata`,
  `helpers_fo_proto_maml.py`: unmodified copies from `fo_proto_maml`.
- `tests/`: fold and schedule checks, no image data needed:
  `python -m unittest baselines.fo_proto_transfer_sampler.tests.test_domain_folds baselines.fo_proto_transfer_sampler.tests.test_sampler -v`

Symlinks need Linux/macOS (Colab is fine); on Windows they need developer mode.

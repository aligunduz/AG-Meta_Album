# FO-Proto-MAML with a transfer-based episode sampler (pilot)

Question: with the same meta-training budget, does choosing which source
episodes FO-Proto-MAML trains on, by their measured transfer value to a held-out
training domain, improve five-step accuracy on genuinely unseen domains?

The random arm and the transfer arm will be two modes of this one baseline
(`sampler` in `config.json`), so they share the folds, practice-target schedule,
candidate pool and everything else. Runs go through the standard
`cdmetadl.run` and the AG_Meta_Album_V2 Colab notebook.

## Plan

1. Fixed domain-level folds. **(done: `domain_folds.py`)**
2. Shared training loop: FO-Proto-MAML with the rotating practice-target
   schedule and candidate pool; `sampler: "random"`.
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
fixed `meta-validation` list (as for miniImageNet), so `validation_datasets` in
a submission's config is ignored and no ingestion change is needed.

## Colab notebook (AG_Meta_Album_V2)

Add this cell and run it **instead of** the `DATA` cell (after the cell that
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

The `WANDB` and `TRAIN` cells stay as they are. After step 2, the `PARAMETRELER`
cell sets `BASELINE = "fo_proto_transfer_sampler"`, puts the sampler mode in
`RUN_NAME`, and writes `fold` and `sampler` into this folder's `config.json`.

Fold 1 is the implementation check: read training and validation logs only, and
do not open its test numbers until the sampler settings are frozen for all
five folds.

## Tests

```bash
python -m unittest baselines.fo_proto_transfer_sampler.tests.test_domain_folds -v
```

Symlinks need Linux/macOS (Colab is fine); on Windows they need developer mode.

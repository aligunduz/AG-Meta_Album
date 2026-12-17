r"""Test a trained hide checkpoint again, with the NORMAL inner loss at test time.

Training is unchanged (the checkpoint is only read). At test time the encoder
normally learns from the hide-one loss; here every test task instead runs the
original LR-only TC inner loop: cross-entropy of all support images, for both
the encoder and the classifier, through the same transform. This answers:
does the gain come from training with hiding, or from hide-one at test?

The tasks are the official test tasks of the run (same data, seed, image size
and order as ingestion). For the first ``--parity_tasks`` tasks the hide-one
accuracy is computed as well and compared with the run's own
``scoring/task_results.csv``; this shows that the tasks and the model match.

Run from the repository root::

    python baselines/fo_proto_tclrsgmaml_hide1_trained_clf/eval_test_loss.py \
        --checkpoint /path/to/run/model/max-va.pth \
        --reference_task_results /path/to/run/scoring/task_results.csv \
        --input_data_dir /content/meta_album_final --seed 93 \
        --out_csv /path/to/normal_loss_seed93.csv

The CSV has one row per test task with ``accuracy_normal_loss`` (and, for the
parity tasks, ``accuracy_hide_one``). Accuracies are fractions.
"""
import argparse
from contextlib import contextmanager
import csv
import io
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import helpers_hide1_trained_clf as helpers  # noqa: E402
from model import MyLearner  # noqa: E402
from cdmetadl.helpers.general_helpers import prepare_datasets_information  # noqa: E402
from cdmetadl.ingestion.image_dataset import create_datasets  # noqa: E402
from cdmetadl.ingestion.data_generator import CompetitionDataLoader  # noqa: E402

TEST_EPISODES = dict(N=None, min_N=2, max_N=20, k=None, min_k=1, max_k=20,
                     query_images_per_class=20)
ID_FIELDS = ("task_id", "dataset", "num_ways", "num_shots")


@contextmanager
def normal_loss():
    """Make adapt() use the normal loss for every task (as it already does at 1 shot)."""
    original = helpers.support_gradients

    def without_hiding(model, fast, support, labels, onehot, hide, hidden=None):
        return original(model, fast, support, labels, onehot, False, None)

    helpers.support_gradients = without_hiding
    try:
        yield
    finally:
        helpers.support_gradients = original


def scorer_accuracy(probabilities, truth):
    """Same rounding as ingestion (np.savetxt '%f') and the scorer (np.loadtxt)."""
    with io.StringIO() as stream:
        np.savetxt(stream, probabilities, fmt="%f")
        stream.seek(0)
        serialized = np.loadtxt(stream, ndmin=2)
    return float((serialized.argmax(1) == truth).mean())


def task_accuracy(learner, task):
    support_x, support_y, _ = task.support_set
    query_x, query_y, _ = task.query_set
    predictor = learner.fit((support_x, support_y, None, task.num_ways, task.num_shots))
    probabilities = predictor.predict(query_x)
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite predictions")
    return scorer_accuracy(probabilities, query_y.cpu().numpy())


def read_reference(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference_task_results", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--test_tasks_per_dataset", type=int, default=600)
    parser.add_argument("--parity_tasks", type=int, default=200)
    args = parser.parse_args(argv)
    if Path(args.out_csv).exists():
        parser.error("--out_csv already exists; choose a new file")

    learner = MyLearner()
    learner.load(args.checkpoint)
    print(f"Loaded {args.checkpoint} (hide_train = "
          f"{learner.config['method_config'].get('hide_train', 'one')})", flush=True)

    _, _, test_info = prepare_datasets_information(
        args.input_data_dir, learner.config["validation_datasets"], args.seed, False)
    datasets = create_datasets(test_info, args.image_size)
    loader = CompetitionDataLoader(datasets, TEST_EPISODES, args.seed, test_generator=True)
    reference = read_reference(args.reference_task_results)
    expected = len(datasets) * args.test_tasks_per_dataset
    if len(reference) != expected:
        raise ValueError(f"Reference has {len(reference)} tasks, expected {expected}")

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    fields = ID_FIELDS + ("accuracy_reference", "accuracy_hide_one", "accuracy_normal_loss")
    parity_diffs, sums = [], {"reference": 0.0, "normal": 0.0}
    count = 0
    with open(args.out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for count, task in enumerate(loader.generator(args.test_tasks_per_dataset), 1):
            ref = reference[count - 1]
            same = (ref["dataset"] == str(task.dataset) and int(ref["num_ways"]) == task.num_ways
                    and int(ref["num_shots"]) == task.num_shots)
            if not same:
                raise ValueError(f"Task {count} differs from the reference: {ref} vs "
                                 f"{task.dataset} {task.num_ways}-way {task.num_shots}-shot")
            row = dict(task_id=count, dataset=task.dataset, num_ways=task.num_ways,
                       num_shots=task.num_shots, accuracy_reference=float(ref["accuracy"]))
            if count <= args.parity_tasks:
                row["accuracy_hide_one"] = task_accuracy(learner, task)
                parity_diffs.append(abs(row["accuracy_hide_one"] - row["accuracy_reference"]))
                if count == args.parity_tasks:
                    print(f"Parity on {count} tasks: max |hide-one - reference| = "
                          f"{max(parity_diffs):.2e}, tasks that differ: "
                          f"{sum(d > 1e-9 for d in parity_diffs)}", flush=True)
            with normal_loss():
                row["accuracy_normal_loss"] = task_accuracy(learner, task)
            writer.writerow(row)
            sums["reference"] += row["accuracy_reference"]
            sums["normal"] += row["accuracy_normal_loss"]
            if count % 500 == 0:
                print(f"{count}/{expected}: hide-one {100 * sums['reference'] / count:.2f} | "
                      f"normal loss {100 * sums['normal'] / count:.2f}", flush=True)
    if count != expected:
        raise ValueError(f"Generated {count} tasks, expected {expected}")
    print(f"DONE {count} tasks: hide-one (official) {100 * sums['reference'] / count:.2f} | "
          f"normal loss at test {100 * sums['normal'] / count:.2f}", flush=True)


if __name__ == "__main__":
    main()

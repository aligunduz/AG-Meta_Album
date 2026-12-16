"""Short end-to-end check before the long run: train, validate, save, load, test.

Uses 4 training tasks and only the training and validation datasets. The
accuracies mean nothing; the point is that every stage runs, 1-shot included.

    python baselines/fo_proto_tclrsgmaml_hide1_trained_clf/quick_check.py \
        --input_data_dir /content/meta_album_final
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from model import MyLearner, MyMetaLearner
from cdmetadl.helpers.general_helpers import prepare_datasets_information
from cdmetadl.ingestion.image_dataset import create_datasets
from cdmetadl.ingestion.data_generator import CompetitionDataLoader


class SilentLogger:
    logs_dir = None

    def log(self, *args, **kwargs):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--seed", type=int, default=93)
    args = parser.parse_args()

    meta = MyMetaLearner(5, None, SilentLogger())
    config = meta.config
    config["experiment_config"].update(train_iterations=4, validate_every=2,
                                       validation_tasks=2)
    train_info, valid_info, _ = prepare_datasets_information(
        args.input_data_dir, config["validation_datasets"], args.seed, False)
    valid_sets = create_datasets(valid_info, 128)
    train = CompetitionDataLoader(create_datasets(train_info, 128),
                                  config["train_config"], args.seed)
    valid = CompetitionDataLoader(valid_sets, config["valid_config"], args.seed)

    before = [w.detach().clone() for w in meta.weights]
    learner = meta.meta_fit(train.generator, valid.generator)
    moved = sum(not torch.equal(a, b) for a, b in zip(before, meta.weights))
    opened = sum(bool(u.abs().sum() > 0) for u in meta.transport.u.values())
    print(f"1/3 training   OK: {moved}/{len(before)} encoder tensors updated, "
          f"low-rank part active in {opened}/{len(meta.transport.u)} layers")
    if moved == 0 or opened == 0:
        raise RuntimeError("Training did not update the encoder or the transform")

    with tempfile.TemporaryDirectory() as folder:
        learner.save(folder)
        loaded = MyLearner()
        loaded.load(folder)
    print("2/3 save, load OK")

    for shots in (1, 2, 20):
        episodes = dict(N=None, min_N=2, max_N=20, k=shots, min_k=None, max_k=None,
                        query_images_per_class=20)
        task = next(CompetitionDataLoader(valid_sets, episodes, args.seed).generator(1))
        predictor = loaded.fit((*task.support_set, task.num_ways, task.num_shots))
        probabilities = predictor.predict(task.query_set[0])
        if probabilities.shape != (20 * task.num_ways, task.num_ways):
            raise RuntimeError(f"Unexpected prediction shape {probabilities.shape}")
        if not (probabilities >= 0).all():
            raise RuntimeError(f"Invalid predictions at {shots} shots")
        print(f"3/3 test       OK: {task.num_ways}-way {task.num_shots}-shot")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

"""Checks for the fixed domain-level folds (no image data needed).

Run from the repository root:
    python -m unittest baselines.fo_proto_transfer_sampler.tests.test_domain_folds -v
"""
import tempfile
import unittest
from pathlib import Path

from baselines.fo_proto_transfer_sampler import domain_folds as F


def _fake_sources(root: Path) -> None:
    for name in F.dataset_to_domain():
        folder = root / name
        (folder / "images").mkdir(parents=True)
        (folder / "info.json").write_text("{}")
        (folder / "labels.csv").write_text("FILE_NAME,CATEGORY\n")


class DomainFoldTests(unittest.TestCase):

    def test_fixed_assignment_is_valid(self):
        F.validate_folds()

    def test_each_fold_is_18_6_6_and_disjoint(self):
        for fold in F.FOLDS:
            split = F.fold_split(fold)
            sizes = [len(split[key]) for key in F.SPLIT_KEYS]
            self.assertEqual(sizes, [18, 6, 6])
            names = [n for key in F.SPLIT_KEYS for n in split[key]]
            self.assertEqual(len(set(names)), 30)

    def test_manufacturing_is_held_out_as_a_whole(self):
        textures = {"TEX", "TEX_DTD", "TEX_ALOT"}
        split = F.fold_split(3)
        self.assertTrue(textures <= set(split["meta-test"]))
        self.assertFalse(textures & set(split["meta-train"]))

    def test_folds_1_and_2_share_training_domains(self):
        self.assertEqual(F.fold_domains(1)["train"],
                         F.fold_domains(2)["train"])

    def test_build_reuse_and_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            _fake_sources(source)
            out = F.build_fold_dir(3, [str(source)], str(Path(tmp) / "f3"))
            fold, split = F.read_fold_splits(str(out))
            self.assertEqual(fold, 3)
            self.assertEqual(split, F.fold_split(3))
            self.assertTrue((out / "TEX").is_symlink())
            self.assertEqual(F.build_fold_dir(3, [str(source)], str(out)),
                             out)
            with self.assertRaises(FileExistsError):
                F.build_fold_dir(4, [str(source)], str(out))

    def test_missing_dataset_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            _fake_sources(source)
            (source / "MD_6" / "labels.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                F.build_fold_dir(1, [str(source)], str(Path(tmp) / "f1"))


if __name__ == "__main__":
    unittest.main()

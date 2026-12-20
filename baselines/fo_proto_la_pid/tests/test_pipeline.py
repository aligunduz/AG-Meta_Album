"""Real ResNet and MetaDL entry points, using only a temporary synthetic dataset."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


def make_data(data):
    (data / "info").mkdir(parents=True)
    splits = {"meta-train": ["train"], "meta-validation": ["valid"], "meta-test": ["test"]}
    (data / "info/meta_splits.txt").write_text(json.dumps(splits))
    rng = np.random.default_rng(93)
    for name in ("train", "valid", "test"):
        folder = data / name
        (folder / "images").mkdir(parents=True)
        (folder / "info.json").write_text(json.dumps(
            dict(image_column_name="file", category_column_name="label")))
        with (folder / "labels.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "label"])
            for label in range(2):
                # The default variable-way/shot test sampler needs 20 queries.
                for i in range(21):
                    filename = f"{label}_{i}.png"
                    pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(folder / "images" / filename)
                    writer.writerow([filename, label])


class PipelineSmokeTest(unittest.TestCase):
    def test_train_validate_load_predict_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            data, output, scores = work / "data", work / "ingestion", work / "scoring"
            make_data(data)
            submission = work / ROOT.name
            shutil.copytree(ROOT, submission, ignore=shutil.ignore_patterns("tests", "__pycache__"))
            path = submission / "config.json"
            config = json.loads(path.read_text())
            config["experiment_config"] = dict(train_iterations=2, validate_every=2,
                                                validation_tasks=1)
            for key in ("train_config", "valid_config"):
                config[key].update(N=2, k=1, query_images_per_class=2)
            path.write_text(json.dumps(config))
            # Call both modules directly to surface child failures and support spaces in paths.
            common = [f"--input_data_dir={data}", "--seed=93", "--test_tasks_per_dataset=2"]
            env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="2")
            subprocess.run([sys.executable, "-m", "cdmetadl.ingestion.ingestion", *common,
                            f"--submission_dir={submission}", f"--output_dir_ingestion={output}",
                            "--image_size=128", "--save_train_raw_outputs=False"],
                           cwd=REPO, env=env, check=True)
            checkpoint = output / "model/max-va.pth"
            self.assertTrue(checkpoint.is_file())
            metrics = json.loads((output / "logs/la_pid_metrics.jsonl").read_text())
            self.assertEqual(metrics["la_pid/additional_parameters"], 65160)
            self.assertEqual(len(metrics["per_tensor"]), 60)
            self.assertEqual(metrics["la_pid/kp_negative_fraction"], 0)
            self.assertEqual(metrics["la_pid/ki_negative_fraction"], 0)
            self.assertIn("la_pid/kd_mean_abs_relative_change", metrics)
            self.assertGreater(metrics["la_pid/d_l2_mean"], 0)
            self.assertTrue((output / "logs/la_pid_train_metrics.jsonl").is_file())
            for i in (1, 2):
                probs = np.loadtxt(output / f"task_{i}.predict")
                self.assertEqual(probs.shape, (40, 2))
                np.testing.assert_allclose(probs.sum(1), 1, atol=2e-6)
            subprocess.run([sys.executable, "-m", "cdmetadl.scoring.scoring", *common,
                            f"--results_dir={output}", f"--output_dir_scoring={scores}"],
                           cwd=REPO, env=env, check=True)
            self.assertIn("overall_score:", (scores / "scores.txt").read_text())
            with (scores / "task_results.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)
            standalone = subprocess.run(
                [sys.executable, str(ROOT / "test.py"), *common, f"--checkpoint={checkpoint}"],
                cwd=REPO, env=env, check=True, capture_output=True, text=True)
            self.assertIn("(80 images)", standalone.stdout)


if __name__ == "__main__":
    unittest.main()

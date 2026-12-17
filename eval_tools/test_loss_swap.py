r"""Test a trained checkpoint with a chosen inner loss at test time (no training).

Works for the LR-only TC family: any baseline whose MyLearner has ``learner``
(the encoder), ``transport`` (the low-rank transform) and ``config``, e.g.
``fo_proto_tclrsgmaml`` and ``fo_proto_tclrsgmaml_hide1_trained_clf``.

``--test_loss``:
  normal    encoder and classifier learn from cross-entropy of all support images
            (the original method's inner loop)
  hide_one  encoder learns from the hide-one loss (each image against class averages
            without itself), classifier from the normal loss (the hide baselines'
            inner loop). 1-shot tasks always use the normal loss.

``--native_loss`` is the loss the checkpoint's own baseline uses at test. For the
first ``--parity_tasks`` tasks the script also runs that loss and compares it with
the run's own ``scoring/task_results.csv``: this checks both the tasks and this
script's inner loop against the official run.

Run from the repository root, e.g. our original model tested with hide-one::

    python eval_tools/test_loss_swap.py \
        --baseline_dir baselines/fo_proto_tclrsgmaml \
        --checkpoint /path/to/run/model/max-va.pth \
        --reference_task_results /path/to/run/scoring/task_results.csv \
        --input_data_dir /content/meta_album_final --seed 93 \
        --native_loss normal --test_loss hide_one --out_csv /path/to/out.csv
"""
import argparse
import csv
import io
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

TEST_EPISODES = dict(N=None, min_N=2, max_N=20, k=None, min_k=1, max_k=20,
                     query_images_per_class=20)
ID_FIELDS = ("task_id", "dataset", "num_ways", "num_shots")
LOSSES = ("normal", "hide_one")


def hide_one_logits(features, onehot):
    """Same as helpers_hide1_trained_clf.hide_one_logits."""
    weights = onehot.to(features.dtype)
    sums, counts = weights.T @ features, weights.sum(0)
    distances = (features[:, None] - (sums / counts[:, None])[None]).square().sum(-1)
    without_me = (weights @ sums - features) / (weights @ counts - 1)[:, None]
    own = (features - without_me).square().sum(-1, keepdim=True)
    return -torch.where(onehot.bool(), own, distances)


def support_gradients(model, fast, support, labels, onehot, hide):
    """Gradients for [encoder tensors..., W, b], as in the two baselines."""
    if not hide:
        loss = F.cross_entropy(model.forward_weights(support, fast), labels)
        return torch.autograd.grad(loss, fast, create_graph=False, retain_graph=True)
    encoder, (W, b) = fast[:-2], fast[-2:]
    features = model.forward_weights(support, fast, embedding=True)
    hide_loss = F.cross_entropy(hide_one_logits(features, onehot), labels)
    normal = F.cross_entropy(F.linear(features.detach(), W, b), labels)
    return (torch.autograd.grad(hide_loss, encoder)
            + torch.autograd.grad(normal, (W, b), retain_graph=True))


@torch.enable_grad()
def adapt(learner, support, labels, ways, loss_name):
    """The shared inner loop of both baselines, with the chosen support loss."""
    model, transport = learner.learner, learner.transport
    config = learner.config["method_config"]
    gamma = float(config.get("eval_gamma", 1.0))
    weights = list(model.parameters())
    if transport.names != [name for name, _ in model.named_parameters()]:
        raise ValueError("Transform parameter names must match the encoder ordering")
    onehot = F.one_hot(labels, ways)
    hide = loss_name == "hide_one" and onehot.sum(0).min().item() > 1
    features = model.forward_weights(support, weights, embedding=True)
    prototypes = torch.stack([features[labels == k].mean(0) for k in range(ways)])
    head = (2 * prototypes, -prototypes.square().sum(-1))
    conditioning = transport.condition(features.mean(dim=0).detach())
    fast = [w.clone() for w in weights] + list(head)
    for _ in range(config["inner_steps"]):
        grads = support_gradients(model, fast, support, labels, onehot, hide)
        clip = config["grad_clip"]
        if clip is not None:
            grads = [g.clamp(-clip, clip) for g in grads]
        rates = [config["encoder_lr"]] * len(weights) + [config["classifier_lr"]] * 2
        grads = [transport.transport_gradient(name, g, conditioning, gamma=gamma)
                 for name, g in zip(transport.names, grads[:-2], strict=True)] + list(grads[-2:])
        fast = [w - lr * g for w, lr, g in zip(fast, rates, grads, strict=True)]
    return fast


def scorer_accuracy(probabilities, truth):
    """Same rounding as ingestion (np.savetxt '%f') and the scorer (np.loadtxt)."""
    with io.StringIO() as stream:
        np.savetxt(stream, probabilities, fmt="%f")
        stream.seek(0)
        serialized = np.loadtxt(stream, ndmin=2)
    return float((serialized.argmax(1) == truth).mean())


def task_accuracy(learner, task, loss_name):
    support_x, support_y, _ = task.support_set
    query_x, query_y, _ = task.query_set
    dev = learner.dev
    fast = adapt(learner, support_x.to(dev), support_y.to(dev), task.num_ways, loss_name)
    with torch.no_grad():
        probabilities = learner.learner.forward_weights(query_x.to(dev), fast).softmax(1).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite predictions")
    return scorer_accuracy(probabilities, query_y.cpu().numpy())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference_task_results", required=True)
    parser.add_argument("--input_data_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--native_loss", choices=LOSSES, required=True)
    parser.add_argument("--test_loss", choices=LOSSES, required=True)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--test_tasks_per_dataset", type=int, default=600)
    parser.add_argument("--parity_tasks", type=int, default=200)
    args = parser.parse_args(argv)
    if Path(args.out_csv).exists():
        parser.error("--out_csv already exists; choose a new file")

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str((root / args.baseline_dir).resolve()))
    from model import MyLearner
    from cdmetadl.helpers.general_helpers import prepare_datasets_information
    from cdmetadl.ingestion.image_dataset import create_datasets
    from cdmetadl.ingestion.data_generator import CompetitionDataLoader

    learner = MyLearner()
    learner.load(args.checkpoint)
    print(f"Loaded {args.checkpoint}\n  native loss: {args.native_loss} | test loss now: "
          f"{args.test_loss}", flush=True)

    _, _, test_info = prepare_datasets_information(
        args.input_data_dir, learner.config["validation_datasets"], args.seed, False)
    datasets = create_datasets(test_info, args.image_size)
    loader = CompetitionDataLoader(datasets, TEST_EPISODES, args.seed, test_generator=True)
    with open(args.reference_task_results, newline="") as handle:
        reference = list(csv.DictReader(handle))
    expected = len(datasets) * args.test_tasks_per_dataset
    if len(reference) != expected:
        raise ValueError(f"Reference has {len(reference)} tasks, expected {expected}")

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    fields = ID_FIELDS + ("accuracy_reference", "accuracy_native", f"accuracy_{args.test_loss}")
    parity, sums, count = [], {"reference": 0.0, "test": 0.0}, 0
    with open(args.out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for count, task in enumerate(loader.generator(args.test_tasks_per_dataset), 1):
            ref = reference[count - 1]
            if not (ref["dataset"] == str(task.dataset) and int(ref["num_ways"]) == task.num_ways
                    and int(ref["num_shots"]) == task.num_shots):
                raise ValueError(f"Task {count} differs from the reference: {ref} vs "
                                 f"{task.dataset} {task.num_ways}-way {task.num_shots}-shot")
            row = dict(task_id=count, dataset=task.dataset, num_ways=task.num_ways,
                       num_shots=task.num_shots, accuracy_reference=float(ref["accuracy"]))
            if count <= args.parity_tasks:
                row["accuracy_native"] = task_accuracy(learner, task, args.native_loss)
                parity.append((row["accuracy_native"], row["accuracy_reference"]))
                if count == args.parity_tasks:
                    diffs = [abs(a - b) for a, b in parity]
                    print(f"Parity on {count} tasks ({args.native_loss} vs official): mean "
                          f"{100 * np.mean([a for a, _ in parity]):.2f} vs "
                          f"{100 * np.mean([b for _, b in parity]):.2f} | max |diff| "
                          f"{max(diffs):.2e} | tasks that differ: {sum(d > 1e-9 for d in diffs)}",
                          flush=True)
            row[f"accuracy_{args.test_loss}"] = task_accuracy(learner, task, args.test_loss)
            writer.writerow(row)
            sums["reference"] += row["accuracy_reference"]
            sums["test"] += row[f"accuracy_{args.test_loss}"]
            if count % 500 == 0:
                print(f"{count}/{expected}: official {100 * sums['reference'] / count:.2f} | "
                      f"{args.test_loss} {100 * sums['test'] / count:.2f}", flush=True)
    if count != expected:
        raise ValueError(f"Generated {count} tasks, expected {expected}")
    print(f"DONE {count} tasks: official {100 * sums['reference'] / count:.2f} | "
          f"{args.test_loss} at test {100 * sums['test'] / count:.2f}", flush=True)


if __name__ == "__main__":
    main()

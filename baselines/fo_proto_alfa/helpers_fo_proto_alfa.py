"""Functional FO-Proto-MAML with ALFA encoder updates (Baik et al., NeurIPS 2020).

Only support gradients are stopped (first order). The generated learning rates
and weight decays are NOT detached: the query loss trains the generator, alpha0
and beta0. The support-derived head stays connected to the original encoder
throughout adaptation and the outer backward pass, and the two task-local
classifier tensors keep the plain FO-Proto-MAML step.
"""
import torch
import torch.nn.functional as F


def prototype_head(features, labels, num_classes=None):
    classes = torch.unique(labels, sorted=True)
    ways = classes.numel()
    if (labels.dtype != torch.long or labels.ndim != 1 or ways == 0
            or features.shape[0] != labels.numel()
            or not torch.equal(classes, torch.arange(ways, device=labels.device))
            or (num_classes is not None and num_classes != ways)):
        raise ValueError("Support labels must cover contiguous indices 0..way-1")
    prototypes = torch.stack([features[labels == k].mean(0) for k in range(ways)])
    return 2 * prototypes, -prototypes.square().sum(-1)


@torch.enable_grad()
def adapt(model, weights, support, labels, config, num_classes=None, alfa=None, record=None):
    if alfa is None:
        raise ValueError("The ALFA hyperparameter generator is required")
    alfa.validate_encoder(model, config["inner_steps"])
    features = model.forward_weights(support, weights, embedding=True)
    head = prototype_head(features, labels, num_classes)
    # Sibling clones make encoder/head independent inner-loop coordinates.
    # Otherwise autograd would also differentiate W0(theta) in the first
    # support update. Both branches still reach theta in the OUTER backward.
    fast = [w.clone() for w in weights] + list(head)
    count = len(weights)
    for step in range(config["inner_steps"]):
        loss = F.cross_entropy(model.forward_weights(support, fast), labels)
        grads = torch.autograd.grad(loss, fast, create_graph=False,
                                    retain_graph=True)
        grads = [g.detach() for g in grads]
        clip = config["grad_clip"]
        if clip is not None:
            grads = [g.clamp(-clip, clip) for g in grads]
        # Baseline clipping comes first; ALFA sees and scales the clipped gradients.
        alpha, beta = alfa(step, fast[:count], grads[:count])
        if record is not None:
            record.append((step, alpha.detach().cpu(), beta.detach().cpu()))
        encoder = [(1 - b) * w - a * g for w, a, b, g
                   in zip(fast[:count], alpha.unbind(), beta.unbind(), grads[:count], strict=True)]
        classifier = [w - config["classifier_lr"] * g
                      for w, g in zip(fast[count:], grads[count:], strict=True)]
        fast = encoder + classifier
    return fast


def query_loss(model, fast, query, labels):
    logits = model.forward_weights(query, fast)
    if labels.dtype != torch.long or labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("Query labels must be a nonempty vector of class indices")
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("Query labels must use the support class indices")
    return logits, F.cross_entropy(logits, labels)

"""Functional FO-Proto-MAML; see Meta-Dataset section 3 and MAMLLearner.

Only update gradients are stopped. The support-derived head stays connected
to the original encoder throughout adaptation and the outer backward pass.

Same as fo_proto_tclrsgmaml, except that gamma comes from the Familiarity rule.
"""
import math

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
def adapt(model, weights, support, labels, config, num_classes, transport, familiarity,
          *, learn_gamma=False, fixed_gamma=None):
    """Return the adapted weights and what gamma was computed from.

    learn_gamma keeps the graph from gamma to w and b (practice tasks only).
    fixed_gamma replaces the rule by a constant (diagnostics only)."""
    if transport.names != [name for name, _ in model.named_parameters()]:
        raise ValueError("LRSG parameter names must match the encoder ordering")
    features = model.forward_weights(support, weights, embedding=True)
    head = prototype_head(features, labels, num_classes)
    # Reuse the prototype support forward; no conditioning path into encoder.
    embedding = features.mean(dim=0).detach()
    conditioning = transport.condition(embedding)
    with torch.no_grad():  # support loss of the prototype start, 1 = random guessing
        support_loss = F.cross_entropy(F.linear(features, *head), labels) / math.log(len(head[1]))
    if fixed_gamma is None:
        gamma = familiarity(embedding, support_loss)
        if not learn_gamma:
            gamma = gamma.detach()
    else:
        gamma = embedding.new_tensor(float(fixed_gamma))
    # Sibling clones make encoder/head independent inner-loop coordinates.
    # Otherwise autograd would also differentiate W0(theta) in the first
    # support update. Both branches still reach theta in the OUTER backward.
    fast = [w.clone() for w in weights] + list(head)
    for _ in range(config["inner_steps"]):
        loss = F.cross_entropy(model.forward_weights(support, fast), labels)
        grads = torch.autograd.grad(loss, fast, create_graph=False,
                                    retain_graph=True)
        clip = config["grad_clip"]
        if clip is not None:
            grads = [g.clamp(-clip, clip) for g in grads]
        rates = ([config["encoder_lr"]] * len(weights)
                 + [config["classifier_lr"]] * 2)
        # Transport owns only encoder parameters. Preserve both task-local
        # classifier gradients and their ordinary FO-Proto-MAML updates.
        encoder_grads = [transport.transport_gradient(name, g, conditioning, gamma=gamma)
                         for name, g in zip(transport.names, grads[:len(weights)], strict=True)]
        grads = encoder_grads + list(grads[len(weights):])
        fast = [w - lr * g for w, lr, g in zip(fast, rates, grads, strict=True)]
    return fast, dict(gamma=gamma, embedding=embedding, support_loss=support_loss)


def query_loss(model, fast, query, labels):
    logits = model.forward_weights(query, fast)
    if labels.dtype != torch.long or labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("Query labels must be a nonempty vector of class indices")
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("Query labels must use the support class indices")
    return logits, F.cross_entropy(logits, labels)

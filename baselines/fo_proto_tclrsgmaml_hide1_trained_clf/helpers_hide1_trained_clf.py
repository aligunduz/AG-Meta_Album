"""The original LR-only TC inner loop with ONE change: the encoder's loss.

Per inner step:
  encoder    <- gradient of the hide-one loss, then the unchanged transform
  classifier <- gradient of the normal loss, as in fo_proto_tclrsgmaml

Hide-one loss: every support image is compared with the class averages of the
current features, where its own class average does not contain it::

    c_minus_i = (n * c - f_i) / (n - 1)

If a class has a single image nothing can be hidden, and the original inner
loop runs unchanged (1-shot tasks).
"""
import torch
import torch.nn.functional as F


def class_matrix(labels, ways):
    """One-hot support labels [images, ways]; labels must cover 0..ways-1."""
    if labels.dtype != torch.long or labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("Support labels must be a nonempty vector of class indices")
    if labels.min() < 0 or labels.max() >= ways:
        raise ValueError("Support labels must lie in 0..ways-1")
    onehot = F.one_hot(labels, ways)
    if onehot.sum(0).min() < 1:
        raise ValueError("Every class needs at least one support image")
    return onehot


def prototype_head(features, labels, ways):
    """Same computation as the original: W = 2c, b = -|c|^2."""
    prototypes = torch.stack([features[labels == k].mean(0) for k in range(ways)])
    return 2 * prototypes, -prototypes.square().sum(-1)


def hide_one_logits(features, onehot):
    """Negative squared distances; the own-class prototype excludes the image."""
    weights = onehot.to(features.dtype)
    sums, counts = weights.T @ features, weights.sum(0)
    distances = (features[:, None] - (sums / counts[:, None])[None]).square().sum(-1)
    without_me = (weights @ sums - features) / (weights @ counts - 1)[:, None]
    own = (features - without_me).square().sum(-1, keepdim=True)
    return -torch.where(onehot.bool(), own, distances)


def support_gradients(model, fast, support, labels, onehot, hide):
    """Gradients for [encoder tensors..., W, b] at the current fast weights."""
    if not hide:
        loss = F.cross_entropy(model.forward_weights(support, fast), labels)
        return torch.autograd.grad(loss, fast, retain_graph=True)
    encoder, (W, b) = fast[:-2], fast[-2:]
    features = model.forward_weights(support, fast, embedding=True)
    hidden = F.cross_entropy(hide_one_logits(features, onehot), labels)
    # Detached features: the normal loss reaches W and b only. Their gradient
    # is the one the original baseline computes at the same fast weights.
    normal = F.cross_entropy(F.linear(features.detach(), W, b), labels)
    return (torch.autograd.grad(hidden, encoder)
            + torch.autograd.grad(normal, (W, b), retain_graph=True))


@torch.enable_grad()
def adapt(model, weights, support, labels, config, ways, transport):
    """Return the adapted encoder weights followed by the trained W and b."""
    if transport.names != [name for name, _ in model.named_parameters()]:
        raise ValueError("Transform parameter names must match the encoder ordering")
    onehot = class_matrix(labels, ways)
    hide = bool(onehot.sum(0).min() > 1)
    features = model.forward_weights(support, weights, embedding=True)
    head = prototype_head(features, labels, ways)
    conditioning = transport.condition(features.mean(dim=0).detach())
    # Clones separate the encoder and classifier coordinates in the inner loop;
    # both branches still reach the meta-parameters in the outer backward pass.
    fast = [w.clone() for w in weights] + list(head)
    for _ in range(config["inner_steps"]):
        grads = support_gradients(model, fast, support, labels, onehot, hide)
        clip = config["grad_clip"]
        if clip is not None:
            grads = [g.clamp(-clip, clip) for g in grads]
        rates = [config["encoder_lr"]] * len(weights) + [config["classifier_lr"]] * 2
        # The transform owns only the encoder; W and b get ordinary updates.
        grads = [transport.transport_gradient(name, g, conditioning)
                 for name, g in zip(transport.names, grads[:-2], strict=True)] + list(grads[-2:])
        fast = [w - lr * g for w, lr, g in zip(fast, rates, grads, strict=True)]
    return fast


def query_loss(model, fast, query, labels):
    logits = model.forward_weights(query, fast)
    if labels.dtype != torch.long or labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("Query labels must be a nonempty vector of class indices")
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("Query labels must use the support class indices")
    return logits, F.cross_entropy(logits, labels)

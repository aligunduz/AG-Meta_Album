"""Inner loop with the hide-one loss and the unchanged low-rank transform.

Every support image is classified with prototypes that do not contain it::

    c_minus_i = (n * c - f_i) / (n - 1)      (own class of image i only)

The other classes keep their normal prototypes. Only the support gradient
changes: it still passes through the same transform with the same step size.
After the last step the classifier is rebuilt from ALL support images.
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


def class_sums(features, onehot):
    """Per-class feature sums and image counts."""
    onehot = onehot.to(features.dtype)
    return onehot.T @ features, onehot.sum(0)


def prototype_head(features, onehot):
    """Nearest-prototype classifier as linear weights: W = 2c, b = -|c|^2."""
    sums, counts = class_sums(features, onehot)
    prototypes = sums / counts[:, None]
    return 2 * prototypes, -prototypes.square().sum(-1)


def hide_one_logits(features, onehot):
    """Negative squared distances; the own-class prototype excludes the image."""
    sums, counts = class_sums(features, onehot)
    weights = onehot.to(features.dtype)
    distances = (features[:, None] - (sums / counts[:, None])[None]).square().sum(-1)
    without_me = (weights @ sums - features) / (weights @ counts - 1)[:, None]
    own = (features - without_me).square().sum(-1, keepdim=True)
    return -torch.where(onehot.bool(), own, distances)


@torch.enable_grad()
def adapt(model, weights, support, labels, config, ways, transport):
    """Return the adapted encoder weights followed by the rebuilt classifier."""
    if transport.names != [name for name, _ in model.named_parameters()]:
        raise ValueError("Transform parameter names must match the encoder ordering")
    onehot = class_matrix(labels, ways)
    fast = [w.clone() for w in weights]
    # With one image in a class nothing can be hidden: keep the first guess.
    steps = config["inner_steps"] if onehot.sum(0).min() > 1 else 0
    conditioning = None
    for step in range(steps):
        features = model.forward_weights(support, fast, embedding=True)
        if step == 0:
            # Same GateNet input as the original baseline: the mean support
            # feature before adaptation, computed once and detached.
            conditioning = transport.condition(features.mean(dim=0).detach())
        loss = F.cross_entropy(hide_one_logits(features, onehot), labels)
        # First order: the support graph is not needed after this call.
        grads = torch.autograd.grad(loss, fast)
        clip = config["grad_clip"]
        if clip is not None:
            grads = [g.clamp(-clip, clip) for g in grads]
        grads = [transport.transport_gradient(name, g, conditioning)
                 for name, g in zip(transport.names, grads, strict=True)]
        fast = [w - config["encoder_lr"] * g for w, g in zip(fast, grads, strict=True)]
    # Stays connected to the adapted encoder for the outer backward pass.
    features = model.forward_weights(support, fast, embedding=True)
    return fast + list(prototype_head(features, onehot))


def query_loss(model, fast, query, labels):
    logits = model.forward_weights(query, fast)
    if labels.dtype != torch.long or labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("Query labels must be a nonempty vector of class indices")
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("Query labels must use the support class indices")
    return logits, F.cross_entropy(logits, labels)

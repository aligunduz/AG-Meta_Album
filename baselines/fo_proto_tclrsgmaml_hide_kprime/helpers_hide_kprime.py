"""The original LR-only TC inner loop with ONE change: the encoder's loss.

Per inner step:
  encoder    <- gradient of the hide-one loss, then the unchanged transform
  classifier <- gradient of the normal loss, as in fo_proto_tclrsgmaml

Hide-one loss: every support image is compared with the class averages of the
current features, where its own class average does not contain it::

    c_minus_i = (n * c - f_i) / (n - 1)

If a class has a single image nothing can be hidden, and the original inner
loop runs unchanged (1-shot tasks).

Training can instead hide a random number h of images from EVERY class
(config ``hide_train = "normal_random"``): the averages use the visible images
and the encoder's loss uses only the hidden ones. h is drawn once per task, the
hidden images are drawn again at every step, and h = 1 runs the loss above. The
classifier still learns from all support images.

``hide_train = "kprime"`` keeps the hide-one loss but runs it on a random SUBSET
of k' images per class (k' drawn once per training task, fixed for all inner
steps; k' = shots means the full support set, i.e. plain hide one). The
classifier, its prototype start and GateNet still use the full support set.
Validation and test are unchanged (hide one on the full support set).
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


class NormalRandomHide:
    """Number of hidden images per class from a normal shape over 1..shots-1.

    Own CPU generator: drawing never changes the tasks or other random states.
    """
    def __init__(self, mean, std, seed):
        if not std > 0:
            raise ValueError("hide_std must be positive")
        self.mean, self.std = float(mean), float(std)
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def probabilities(self, shots):
        hidden = torch.arange(1, shots, dtype=torch.float64)
        weights = (-0.5 * ((hidden - self.mean) / self.std) ** 2).exp()
        return weights / weights.sum()

    def count(self, shots):
        return 1 + torch.multinomial(self.probabilities(shots), 1,
                                     generator=self.generator).item()

    def mask(self, labels, hidden):
        """Boolean mask with `hidden` random images of every class."""
        order = torch.randperm(labels.numel(), generator=self.generator)
        shuffled = F.one_hot(labels.cpu()[order])
        rank = (shuffled.cumsum(0) * shuffled).sum(1)  # 1, 2, ... inside a class
        chosen = torch.zeros(labels.numel(), dtype=torch.bool)
        chosen[order] = rank <= hidden
        return chosen.to(labels.device)


class KPrimeSubset:
    """k' images per class for the encoder's hide-one loss (training only).

    With probability ``full_share`` k' = shots; otherwise k' is uniform over
    kmin..min(kmax, shots). Own CPU generator, so drawing never changes the
    task sampling or any other random state.
    """
    def __init__(self, kmin, kmax, full_share, seed):
        kmin, kmax, full_share = int(kmin), int(kmax), float(full_share)
        if kmin < 2 or kmax < kmin or not 0 <= full_share <= 1:
            raise ValueError("need 2 <= kprime_min <= kprime_max and 0 <= kprime_full_share <= 1")
        self.kmin, self.kmax, self.full_share = kmin, kmax, full_share
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def count(self, shots):
        if shots < self.kmin:
            return shots
        if torch.rand((), generator=self.generator).item() < self.full_share:
            return shots
        top = min(self.kmax, shots)
        return self.kmin + torch.randint(top - self.kmin + 1, (),
                                         generator=self.generator).item()

    def mask(self, labels, keep):
        """Boolean mask with `keep` random images of every class."""
        order = torch.randperm(labels.numel(), generator=self.generator)
        shuffled = F.one_hot(labels.cpu()[order])
        rank = (shuffled.cumsum(0) * shuffled).sum(1)
        chosen = torch.zeros(labels.numel(), dtype=torch.bool)
        chosen[order] = rank <= keep
        return chosen.to(labels.device)


def hide_many_loss(features, labels, onehot, hidden):
    """Classify the hidden images with the averages of the visible images."""
    weights = onehot[~hidden].to(features.dtype)
    averages = (weights.T @ features[~hidden]) / weights.sum(0)[:, None]
    distances = (features[hidden][:, None] - averages[None]).square().sum(-1)
    return F.cross_entropy(-distances, labels[hidden])


def support_gradients(model, fast, support, labels, onehot, hide, hidden=None, subset=None):
    """Gradients for [encoder tensors..., W, b] at the current fast weights.

    hidden: mask of the hidden images, or None when each image takes its turn.
    subset: mask of the images the hide-one loss uses (kprime), or None for all.
    """
    if not hide:
        loss = F.cross_entropy(model.forward_weights(support, fast), labels)
        return torch.autograd.grad(loss, fast, retain_graph=True)
    encoder, (W, b) = fast[:-2], fast[-2:]
    features = model.forward_weights(support, fast, embedding=True)
    if subset is not None:
        hide_loss = F.cross_entropy(hide_one_logits(features[subset], onehot[subset]),
                                    labels[subset])
    elif hidden is None:
        hide_loss = F.cross_entropy(hide_one_logits(features, onehot), labels)
    else:
        hide_loss = hide_many_loss(features, labels, onehot, hidden)
    # Detached features: the normal loss reaches W and b only. Their gradient
    # is the one the original baseline computes at the same fast weights.
    normal = F.cross_entropy(F.linear(features.detach(), W, b), labels)
    return (torch.autograd.grad(hide_loss, encoder)
            + torch.autograd.grad(normal, (W, b), retain_graph=True))


@torch.enable_grad()
def adapt(model, weights, support, labels, config, ways, transport, random_hide=None,
          kprime=None):
    """Return the adapted encoder weights followed by the trained W and b.

    random_hide: a NormalRandomHide in training, None in validation and test.
    kprime: a KPrimeSubset in training, None in validation and test.
    """
    if transport.names != [name for name, _ in model.named_parameters()]:
        raise ValueError("Transform parameter names must match the encoder ordering")
    onehot = class_matrix(labels, ways)
    shots = onehot.sum(0).min().item()
    hide = shots > 1
    hidden_count = random_hide.count(shots) if random_hide is not None and hide else 1
    subset = None
    if kprime is not None and hide:
        keep = kprime.count(shots)
        if keep < shots:
            subset = kprime.mask(labels, keep)  # once per task, all inner steps
    features = model.forward_weights(support, weights, embedding=True)
    head = prototype_head(features, labels, ways)
    conditioning = transport.condition(features.mean(dim=0).detach())
    # Clones separate the encoder and classifier coordinates in the inner loop;
    # both branches still reach the meta-parameters in the outer backward pass.
    fast = [w.clone() for w in weights] + list(head)
    for _ in range(config["inner_steps"]):
        hidden = random_hide.mask(labels, hidden_count) if hidden_count > 1 else None
        grads = support_gradients(model, fast, support, labels, onehot, hide, hidden, subset)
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

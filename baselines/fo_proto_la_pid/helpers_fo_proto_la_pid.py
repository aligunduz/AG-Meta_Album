"""First-order Proto-MAML with encoder-only LA-PID and ordinary head descent."""
import torch
import torch.nn.functional as F

from la_pid import EpisodeHistory


@torch.no_grad()
def require_finite(context, tensors):
    # Reduce on device before synchronizing, including BEFORE gradient clipping.
    valid = torch.stack([torch.isfinite(x).all() for x in tensors])
    if not valid.all():
        bad = (~valid).nonzero().flatten().tolist()
        raise FloatingPointError(f"NaN or Inf in {context}, tensor indices {bad}")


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


def adapt(model, weights, support, labels, config, num_classes, pid, record=None):
    pid.validate_encoder(model, config)
    history = EpisodeHistory(pid.alpha)
    count = len(weights)
    clip = config["grad_clip"]
    features = model.forward_weights(support, weights, embedding=True)
    head = prototype_head(features, labels, num_classes)
    # Sibling coordinates hold the head fixed for inner encoder derivatives.
    # The outer loss retains both paths back to the original encoder.
    fast = [w.clone() for w in weights] + list(head)
    training_graph = torch.is_grad_enabled()
    for step in range(config["inner_steps"]):
        # At validation/test only this support computation needs a graph.
        with torch.enable_grad():
            if not training_graph:
                fast = [w.detach().requires_grad_() for w in fast]
            loss = F.cross_entropy(model.forward_weights(support, fast), labels)
            grads = torch.autograd.grad(loss, fast, create_graph=False,
                                        retain_graph=training_graph)
        require_finite(f"support loss/gradients at step {step}", [loss, *grads])
        grads = [g.detach() for g in grads]
        if clip is not None:
            grads = [g.clamp(-clip, clip) for g in grads]
        encoder_grads = grads[:count]
        gains = pid(fast[:count], encoder_grads)
        delta = history.increments(encoder_grads, gains, record=record)
        encoder = [w + update for w, update in zip(fast[:count], delta, strict=True)]
        classifier = [w - config["classifier_lr"] * g
                      for w, g in zip(fast[count:], grads[count:], strict=True)]
        fast = encoder + classifier
        require_finite(f"gains/fast weights at step {step}", [gains, *fast])
    return fast


def query_loss(model, fast, query, labels):
    logits = model.forward_weights(query, fast)
    if labels.dtype != torch.long or labels.ndim != 1 or labels.numel() == 0:
        raise ValueError("Query labels must be a nonempty vector of class indices")
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("Query labels must use the support class indices")
    loss = F.cross_entropy(logits, labels)
    require_finite("query logits/loss", [logits, loss])
    return logits, loss

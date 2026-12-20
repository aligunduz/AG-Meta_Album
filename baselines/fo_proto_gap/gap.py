"""Geometry-Adaptive Preconditioner (GAP) of Kang et al., CVPR 2023.

Implements Eqs. (6)-(8) (exact GAP) and Eq. (12) (Approximate GAP) for the
encoder's weight matrices and convolution kernels. Everything else in the
inner loop is ordinary first-order Proto-MAML.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


VARIANTS = ("exact", "approximate")
DECOMPOSITIONS = ("svd", "gram_eigh")


def sp(x):
    """Sp(x) = 0.5 * log(1 + exp(2x)), the paper's positive map."""
    return F.softplus(x, beta=2.0)


def sp_inverse(y):
    """The raw meta-parameter value m with Sp(m) = y, for y > 0."""
    if not (isinstance(y, (int, float)) and math.isfinite(y) and y > 0):
        raise ValueError("initial_scale must be a finite positive number")
    return 0.5 * math.log(math.expm1(2.0 * y))


def unfold(gradient):
    """Mode-1 unfolding, transposed when needed so that rows <= columns.

    A kernel of shape (C_out, C_in, k, k) becomes C_out x C_in*k*k when
    C_out <= C_in*k*k, and C_in*k*k x C_out otherwise (paper, Sec. 3.1.1).
    """
    matrix = gradient.reshape(gradient.shape[0], -1)
    transposed = matrix.shape[0] > matrix.shape[1]
    return (matrix.T if transposed else matrix), transposed


def fold(matrix, transposed, shape):
    return (matrix.T if transposed else matrix).reshape(shape)


def diagonal_size(shape):
    rows = shape[0]
    cols = math.prod(shape[1:])
    return min(rows, cols)


@torch.no_grad()
def left_singular_basis(matrix, decomposition):
    """Return (U, S, Vh) of a detached, wide (rows <= cols) matrix.

    'svd' is the literal thin SVD. 'gram_eigh' obtains U from the eigenvectors
    of G G^T and returns Vh=None; the caller then uses U^T G = S Vh.
    A failed GPU factorisation is retried once on the CPU in float64.
    """
    def factor(m):
        if decomposition == "svd":
            return torch.linalg.svd(m, full_matrices=False)
        # eigh sorts eigenvalues ascending; SVD sorts singular values
        # descending. Flip so that m_i pairs with the i-th LARGEST singular
        # direction in both modes and checkpoints mean the same thing.
        _, vectors = torch.linalg.eigh(m @ m.T)
        return vectors.flip(1), None, None

    try:
        return factor(matrix)
    except RuntimeError:  # torch.linalg.LinAlgError subclasses RuntimeError
        result = factor(matrix.detach().to("cpu", torch.float64))
        return tuple(None if t is None else t.to(matrix.device, matrix.dtype) for t in result)


class GAPPreconditioner(nn.Module):
    """One positive diagonal M^l per preconditioned encoder tensor.

    Tensors with two or more dimensions (all 20 ResNet-18 convolution kernels)
    are preconditioned. One-dimensional tensors (BN affine) keep plain SGD.
    """

    def __init__(self, encoder, inner_steps, encoder_lr, config):
        super().__init__()
        params = list(encoder.named_parameters())
        if not params or any(name.startswith("model.out.") for name, _ in params):
            raise ValueError("Expected an encoder without a registered classifier")
        if type(inner_steps) is not int or inner_steps < 1:
            raise ValueError("inner_steps must be a positive integer")
        if not 0 < encoder_lr < math.inf:
            raise ValueError("Expected a finite, positive encoder_lr")
        self.variant = config["variant"]
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.decomposition = config["decomposition"]
        if self.decomposition not in DECOMPOSITIONS:
            raise ValueError(f"decomposition must be one of {DECOMPOSITIONS}")
        if config["layers"] != "matrices":
            raise ValueError("layers must be 'matrices' (every tensor with ndim >= 2)")
        self.initial_scale = config["initial_scale"]
        raw = sp_inverse(self.initial_scale)
        self.names = [n for n, _ in params]
        self.shapes = [list(p.shape) for _, p in params]
        self.inner_steps = inner_steps
        self.rate = encoder_lr
        self.targets = [i for i, (_, p) in enumerate(params) if p.ndim >= 2]
        if not self.targets:
            raise ValueError("The encoder has no matrix or convolution parameters")
        sample = params[0][1]
        # Deterministic constant initialisation: no RNG is touched.
        self.m = nn.ParameterList([
            nn.Parameter(torch.full((diagonal_size(self.shapes[i]),), raw,
                                    dtype=sample.dtype, device=sample.device))
            for i in self.targets
        ])
        self.slot = {index: k for k, index in enumerate(self.targets)}

    def check_parameters(self):
        """Raw m must be finite and Sp(m) strictly positive.

        Sp(-inf) = 0 and Sp of a very negative m underflows to 0, which would
        make U M U^T only positive SEMI-definite and silently drop directions.
        """
        with torch.no_grad():
            raw_ok = torch.stack([torch.isfinite(m).all() for m in self.m]).all()
            if not raw_ok:
                raise FloatingPointError("NaN or Inf in raw GAP parameters m")
            positive = torch.stack([(sp(m) > 0).all() for m in self.m]).all()
            if not positive:
                raise FloatingPointError("GAP diagonal Sp(m) underflowed to zero")

    def diagonals(self):
        return [sp(m) for m in self.m]

    def precondition(self, grads, record=None, step=0):
        """Map detached encoder gradients to GAP directions G~ (no learning rate)."""
        if len(grads) != len(self.names):
            raise ValueError("Expected one gradient per encoder tensor")
        self.check_parameters()
        out = list(grads)
        stats = []
        for index in self.targets:
            g = grads[index].detach()
            scale = sp(self.m[self.slot[index]])
            matrix, transposed = unfold(g)
            if self.variant == "approximate":
                # Eq. (12): G~ ~= M G, with no decomposition.
                tilde = scale[:, None] * matrix
            else:
                u, s, vh = left_singular_basis(matrix, self.decomposition)
                if vh is not None:
                    # Eq. (8): G~ = U (M Sigma) V^T.
                    tilde = (u * (scale * s)) @ vh
                else:
                    # Same operator: U M U^T G, with U from eig(G G^T).
                    tilde = u @ (scale[:, None] * (u.T @ matrix))
            direction = fold(tilde, transposed, g.shape)
            out[index] = direction
            if record is not None:
                with torch.no_grad():
                    gn, dn = g.norm(), direction.norm()
                    cosine = (g * direction).sum() / (gn * dn).clamp_min(1e-30)
                    stats.append(torch.stack([gn, dn, cosine]))
        if record is not None:
            record.append((step, torch.stack(stats).cpu()))
        return out

    def validate_encoder(self, encoder, method):
        if (self.names != [n for n, _ in encoder.named_parameters()]
                or self.shapes != [list(p.shape) for p in encoder.parameters()]
                or self.inner_steps != method["inner_steps"] or self.rate != method["encoder_lr"]):
            raise ValueError("GAP encoder layout or adaptation settings changed")

    def layout(self):
        return dict(names=self.names, shapes=self.shapes, targets=self.targets,
                    inner_steps=self.inner_steps, encoder_lr=self.rate,
                    variant=self.variant, decomposition=self.decomposition,
                    initial_scale=self.initial_scale,
                    rule="kang2023_eq8_mode1_unfolding", positive_map="0.5*log(1+exp(2x))")

    def count(self):
        return sum(p.numel() for p in self.parameters())

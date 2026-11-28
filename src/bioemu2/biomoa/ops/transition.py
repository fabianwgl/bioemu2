"""SwiGLU MLP with optional LayerNorm and row chunking."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Hidden activations per row chunk, for each unit of ``chunk_size``. With the low-memory
# ``chunk_size`` of 128 a chunk holds 2**24 activations (64 MiB in float32). On MPS that was
# the fastest size measured; for the MSA transition, chunks twice as large ran about 1.6
# times slower.
HIDDEN_ACTIVATIONS_PER_CHUNK_UNIT = 2**17


class SwiGLU(nn.Module):
    """Activation gate: splits the last dimension in half and applies SiLU gating."""

    def forward(self, x: Tensor) -> Tensor:
        x, gates = x.chunk(2, dim=-1)
        return F.silu(gates) * x


class Transition(nn.Module):
    """SwiGLU-style two-layer MLP.

    The pre-LayerNorm is optional: pass ``use_norm=False`` when the surrounding
    block already normalises the input (e.g. the dual-stream diffusion stack).
    When disabled, no ``self.norm`` submodule is created so the ``state_dict``
    has no ``norm.*`` keys.

    Args:
        dim: Input (and default output) dimension.
        hidden: Hidden dimension of the gated MLP.
        out_dim: Output dimension; defaults to *dim*.
        use_norm: If True, prepend a LayerNorm.
        chunk_size: If set, run the MLP on chunks of rows during inference to
            reduce peak memory. A chunk holds about
            ``chunk_size * HIDDEN_ACTIVATIONS_PER_CHUNK_UNIT`` hidden activations.
    """

    def __init__(
        self,
        dim: int,
        hidden: int,
        out_dim: int | None = None,
        use_norm: bool = True,
        chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        out_dim = out_dim or dim
        self.use_norm = use_norm
        self.chunk_size = chunk_size
        if use_norm:
            self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, out_dim, bias=False)
        self.hidden = hidden

    def forward(self, x: Tensor) -> Tensor:
        """SwiGLU forward: ``fc3(silu(fc1(norm(x))) * fc2(norm(x)))``.

        When ``use_norm=False`` the pre-LayerNorm step is skipped and the
        forward becomes ``fc3(silu(fc1(x)) * fc2(x))``.

        ``self.chunk_size`` (set in ``__init__``) splits the rows of ``x`` into
        chunks to reduce peak memory at inference time. Always bypassed during
        training to preserve the un-chunked baseline.

        Args:
            x: Input tensor ``[*, dim]`` (typically ``[B, N, N, dim]``).

        Returns:
            Output tensor with the same shape as *x*.
        """
        if self.chunk_size is None or self.training:
            if self.use_norm:
                x = self.norm(x)
            a = self.fc1(x)
            a = F.silu(a)
            b = self.fc2(x)
            b *= a
            b = self.fc3(b)
            return b
        # Chunked: every row goes through the MLP on its own, so iterate over blocks of rows.
        # Each block is normalized, expanded to the hidden width and projected back before
        # the next one starts, and the full-size tensors are only read and written once.
        # (Chunking the hidden dimension instead re-reads x and accumulates into the output
        # once per chunk; on MPS that was 2.1 to 2.3 times slower and needed larger buffers.)
        out_dim = self.fc3.weight.shape[0]
        rows = x.reshape(-1, x.shape[-1])
        out = x.new_empty(rows.shape[0], out_dim)
        step = max(1, self.chunk_size * HIDDEN_ACTIVATIONS_PER_CHUNK_UNIT // self.hidden)
        for start in range(0, rows.shape[0], step):
            chunk = rows[start : start + step]
            if self.use_norm:
                chunk = self.norm(chunk)
            b = self.fc2(chunk)
            b *= F.silu(self.fc1(chunk))
            out[start : start + step] = self.fc3(b)
        return out.view(*x.shape[:-1], out_dim)

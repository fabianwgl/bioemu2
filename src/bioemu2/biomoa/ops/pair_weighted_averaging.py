# Portions adapted from Boltz. See NOTICES.md and licenses/LICENSE.BOLTZ-MIT.

import torch

# Projected activations (rows x tokens x heads x c_h) per MSA row chunk in low-memory mode:
# 32 MiB in float32. Measured on MPS, larger chunks were not faster.
ROW_CHUNK_ACTIVATIONS = 2**23


class PairWeightedAveraging(torch.nn.Module):
    """Pair-weighted averaging layer for updating MSA representations from pair features."""

    def __init__(
        self,
        c_m: int,
        c_z: int,
        c_h: int,
        num_heads: int,
        inf: float = 1e6,
        use_bias_in_layer_norm: bool = True,
    ) -> None:
        """Initialize the pair weighted averaging layer.

        Parameters
        ----------
        c_m: int
            The dimension of the input sequence.
        c_z: int
            The dimension of the input pairwise tensor.
        c_h: int
            The dimension of the hidden.
        num_heads: int
            The number of heads.
        inf: float
            The value to use for masking, default 1e6.
        use_bias_in_layer_norm: bool
            Whether to use bias in the pair LayerNorm. When False, the LN gamma
            can be fused into a conv2d weight for efficiency.

        """
        super().__init__()
        self.c_m = c_m
        self.c_z = c_z
        self.c_h = c_h
        self.num_heads = num_heads
        self.inf = inf
        self.use_bias_in_layer_norm = use_bias_in_layer_norm

        self.norm_m = torch.nn.LayerNorm(c_m)
        self.norm_z = torch.nn.LayerNorm(c_z, bias=use_bias_in_layer_norm)

        self.proj_m = torch.nn.Linear(c_m, c_h * num_heads, bias=False)
        self.proj_g = torch.nn.Linear(c_m, c_h * num_heads, bias=False)
        # Pair bias projection: separate LN + Linear so we can fuse them via
        # F.conv2d in the non-chunked path, while still
        # accessing the linear weight per-head in the chunked path.
        self.proj_z = torch.nn.Linear(c_z, num_heads, bias=False)
        self.proj_o = torch.nn.Linear(c_h * num_heads, c_m, bias=False)

    def forward(
        self,
        m: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        chunk_heads: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        m : torch.torch.Tensor
            The input sequence tensor (B, S, N, D)
        z : torch.torch.Tensor
            The input pairwise tensor (B, N, N, D)
        mask : torch.torch.Tensor
            The pairwise mask tensor (B, N, N)
        chunk_heads : bool
            Low-memory inference mode: compute the result for a few MSA rows at a time
            (see ``_forward_row_chunks``). The name is kept from the earlier
            implementation, which chunked over heads. Ignored during training.

        Returns
        -------
        torch.torch.Tensor
            The output sequence tensor (B, S, N, D)

        """
        if chunk_heads and not self.training:
            return self._forward_row_chunks(m, z, mask)
        else:
            # Compute layer norms
            m = self.norm_m(m)

            # Project input tensors
            v = self.proj_m(m)
            v = v.reshape(*v.shape[:3], self.num_heads, self.c_h)
            v = v.permute(0, 3, 1, 2, 4)

            if self.use_bias_in_layer_norm:
                z = self.norm_z(z)  # [B, N, N, c_z]
                b = self.proj_z(z)  # [B, N, N, H]
                b = b.permute(0, 3, 1, 2).float()  # [B, H, N, N]
            else:
                # Fused LN + Linear + permute via 1×1 conv2d.
                # Only safe when LN has no bias — gamma is folded into the conv weight.
                z_normed = torch.nn.functional.layer_norm(z, (self.c_z,))
                z_cf = z_normed.permute(0, 3, 1, 2)  # [B, c_z, N, N]
                weight = (self.proj_z.weight * self.norm_z.weight[None, :])[:, :, None, None]
                b = torch.nn.functional.conv2d(z_cf, weight).float()  # [B, H, N, N]
            b.masked_fill_(~mask[:, None].bool(), -self.inf)
            w = torch.softmax(b, dim=-1)

            # Compute gating
            g = self.proj_g(m)
            g = g.sigmoid()

            # Compute output
            o = torch.einsum("bhij,bhsjd->bhsid", w, v)
            o = o.permute(0, 2, 3, 1, 4)
            o = o.reshape(*o.shape[:3], self.num_heads * self.c_h)
            o = self.proj_o(g * o)
            return o

    def _forward_row_chunks(
        self, m: torch.Tensor, z: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Low-memory forward: the same result, computed for a few MSA rows at a time.

        The attention weights depend only on ``z`` and are shared by all rows, and every MSA
        row is averaged on its own. So the rows go through in blocks: each block is
        normalized, projected to all heads, averaged and projected back before the next one
        starts, and the full MSA tensor is read and written once. (Chunking over heads
        instead re-reads the full MSA tensor and accumulates into the output once per head;
        on MPS that was 2.2 to 2.5 times slower.)
        """
        b = self.proj_z(self.norm_z(z)).permute(0, 3, 1, 2).float()  # [B, H, N, N]
        b.masked_fill_(~mask[:, None].bool(), -self.inf)
        w = torch.softmax(b, dim=-1)

        hidden = self.c_h * self.num_heads
        step = max(1, ROW_CHUNK_ACTIVATIONS // (m.shape[2] * hidden))
        out: torch.Tensor | None = None
        for start in range(0, m.shape[1], step):
            m_chunk = self.norm_m(m[:, start : start + step])  # [B, s, N, c_m]
            v = self.proj_m(m_chunk)
            v = v.reshape(*v.shape[:3], self.num_heads, self.c_h).permute(0, 3, 1, 2, 4)
            o = torch.einsum("bhij,bhsjd->bhsid", w, v)
            o = o.permute(0, 2, 3, 1, 4).reshape(*m_chunk.shape[:3], hidden)
            o = self.proj_o(self.proj_g(m_chunk).sigmoid() * o)
            if out is None:
                out = o.new_empty(m.shape[0], m.shape[1], *o.shape[2:])
            out[:, start : start + step] = o
        assert out is not None, "The MSA has no rows."
        return out

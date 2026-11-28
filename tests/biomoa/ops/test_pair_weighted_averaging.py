"""Tests for ``PairWeightedAveraging``."""

import pytest
import torch

from bioemu2.biomoa.ops import pair_weighted_averaging
from bioemu2.biomoa.ops.pair_weighted_averaging import PairWeightedAveraging

C_M, C_Z, C_H, NUM_HEADS = 16, 8, 4, 2
NUM_ROWS, NUM_TOKENS = 7, 5


def _make_module(use_bias_in_layer_norm: bool, device: str) -> PairWeightedAveraging:
    torch.manual_seed(0)
    module = PairWeightedAveraging(
        c_m=C_M,
        c_z=C_Z,
        c_h=C_H,
        num_heads=NUM_HEADS,
        use_bias_in_layer_norm=use_bias_in_layer_norm,
    )
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0, 0.5)
    return module.to(device).eval()


@pytest.mark.parametrize("use_bias_in_layer_norm", [True, False], ids=["ln_bias", "no_ln_bias"])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("mps", marks=pytest.mark.mps)], ids=["cpu", "mps"]
)
def test_row_chunks_match_unchunked(
    use_bias_in_layer_norm: bool, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Low-memory mode averages the MSA rows in several chunks, with a ragged last one."""
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Requires the MPS backend (Apple Silicon)")
    rows_per_chunk = 3
    monkeypatch.setattr(
        pair_weighted_averaging,
        "ROW_CHUNK_ACTIVATIONS",
        rows_per_chunk * NUM_TOKENS * C_H * NUM_HEADS,
    )
    assert NUM_ROWS > 2 * rows_per_chunk and NUM_ROWS % rows_per_chunk != 0
    module = _make_module(use_bias_in_layer_norm, device)
    m = torch.randn(2, NUM_ROWS, NUM_TOKENS, C_M, device=device)
    z = torch.randn(2, NUM_TOKENS, NUM_TOKENS, C_Z, device=device)
    mask = torch.ones(2, NUM_TOKENS, NUM_TOKENS, device=device)
    mask[1, :, -1] = 0  # one padded token in the second structure

    with torch.no_grad():
        expected = module(m, z, mask, chunk_heads=False)
        actual = module(m, z, mask, chunk_heads=True)

    assert actual.shape == expected.shape == m.shape
    assert expected.abs().max().item() > 0
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_training_ignores_chunking() -> None:
    module = _make_module(use_bias_in_layer_norm=True, device="cpu").train()
    m = torch.randn(1, NUM_ROWS, NUM_TOKENS, C_M)
    z = torch.randn(1, NUM_TOKENS, NUM_TOKENS, C_Z)
    mask = torch.ones(1, NUM_TOKENS, NUM_TOKENS)
    torch.testing.assert_close(
        module(m, z, mask, chunk_heads=True), module(m, z, mask, chunk_heads=False)
    )

# Run on macOS (Apple Silicon)

<!-- BEGIN GENERATED TOC -->
## Contents

- [Install](#install)
- [Run](#run)
- [What differs from Linux with an NVIDIA GPU](#what-differs-from-linux-with-an-nvidia-gpu)
- [Low-memory mode](#low-memory-mode)
- [Measured speed and capacity](#measured-speed-and-capacity)
- [Run the tests](#run-the-tests)
<!-- END GENERATED TOC -->

BioEmu2 is developed and supported for Linux with an NVIDIA GPU. This fork also
runs on macOS, on the CPU or on the Apple Silicon GPU through PyTorch's MPS
backend. It is a community port: it has been tested on one machine (Apple M4,
16 GB, macOS 27, PyTorch 2.13) and its benchmark metrics have not been evaluated.

## Install

Install without the `cuda` extras. Triton and cuEquivariance exist only for
Linux and are left out automatically. The tested route is a development
checkout with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --extra dev
uv run bioemu2 --help
```

## Run

Pass `--device mps` to use the Apple Silicon GPU:

```bash
uv run bioemu2 sample-equilibrium \
    --system src/bioemu2/assets/examples/systems/ake.yaml \
    --out ake --num-samples 2 --device mps
```

`--device auto` (the default) picks CUDA when available and otherwise the CPU,
as upstream does, so MPS is always an explicit choice. From Python, use
`load_model(device="mps")`.

## What differs from Linux with an NVIDIA GPU

- **Triangle multiplication.** The release checkpoint config asks for the
  cuEquivariance kernel (`trimul_variant: cueq`). Without cuEquivariance, BioEmu2
  uses the `full` PyTorch variant and logs one warning. All variants share the
  same weights.
- **Precision.** `--precision bf16-mixed` only takes effect on CUDA. On the CPU
  and on MPS the trunk runs in float32, which needs about twice the memory. In a
  micro-benchmark bfloat16 was about twice as slow as float32 on MPS, so it is
  not enabled there.
- **CUDA-only options.** `--compile-denoiser` raises an error, and
  `--matmul-precision` is ignored.
- **Context-parallel sampling** needs Triton and several CUDA GPUs, so it is not
  available.
- **Random numbers.** A seed reproduces samples on the same device. The CPU, MPS,
  and CUDA generators differ, so the same seed gives different samples on each.
- **Rigid alignment.** MPS has no SVD kernel, so the 3×3 SVD of each denoising
  step runs on the CPU.

## Low-memory mode

On a Mac the model, the activations, and everything else on the machine share
one pool of memory. Low-memory mode is therefore on by default for `--device mps`
and for the CPU on macOS, and off elsewhere. Control it with `--low-memory` or
`--no-low-memory`, or `load_model(low_memory=...)`.

It does two things:

- It chunks the transition layers and the pair-weighted averaging. This matches
  the default path up to floating-point reordering.
- It caps the MSA depth for larger systems so that rows × tokens stays at or
  below 750,000, with at least 512 rows. For example, 214 tokens keep 3504 rows
  and 370 tokens keep 2027. This changes results for deep alignments. Set the
  depth yourself with `--max-msa-rows N` or `load_model(max_msa_rows=N)`, which
  overrides the cap in either direction.

Trunk memory in float32 on MPS, measured at 370 tokens, was about 2.7 GiB for the
model, about 27 KB per token pair, and about 1.9 KB per MSA row and token
(0.34 GiB per 512 rows).

To make an oversized job fail instead of pushing the machine into swap, limit
what MPS may allocate. Both variables are needed, and the low ratio must not
exceed the high one:

```bash
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
```

On a 16 GB machine this allows about 8.3 GiB.

## Measured speed and capacity

Apple M4 (4 performance and 6 efficiency cores), 16 GB, `edm` sampler with 200
steps, float32, low-memory mode, MPS limited to 8.3 GiB as above.

| System | Tokens | Device | Time per sample | Whole run |
| --- | --- | --- | --- | --- |
| Chignolin | 10 | CPU | 11 s | 30 s for 2 samples |
| Chignolin | 10 | MPS | 8 s | 26 s for 2 samples |
| Adenylate kinase | 214 | CPU | 206 s | 566 s for 2 samples |
| Adenylate kinase | 214 | MPS | 73 s | 212 s for 2 samples |
| Maltose-binding protein (1OMP) | 370 | MPS | 139 s | 275 s for 1 sample |

The whole run includes loading the checkpoint, fetching the MSA, and the trunk
embedding, which took about 2 minutes at 370 tokens.

- At 214 tokens, a batch of 2 on MPS was no faster per sample than a batch of 1
  (79 s against 73 s), so large batches do not help at this size.
- Maltose-binding protein with its full 4770-row MSA ran out of memory at the
  8.3 GiB limit. With the low-memory cap of 2027 rows it ran.
- All samples above passed the protein physicality checks. The MPS samples were
  2.0 and 2.8 Å Cα RMSD from open adenylate kinase (4AKE) and 1.2 Å from open
  maltose-binding protein (1OMP).

## Run the tests

```bash
uv run pytest tests -m "not gpu and not requires_4gpu and not slow"
```

Tests marked `mps` compare the MPS path with the CPU and are skipped when MPS is
unavailable. Context-parallel tests that need Triton are skipped on macOS.

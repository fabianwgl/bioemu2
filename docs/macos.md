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

```bash
uv run bioemu2 sample-equilibrium \
    --system src/bioemu2/assets/examples/systems/ake.yaml \
    --out ake --num-samples 2
```

`--device auto` (the default) picks CUDA when available, then the Apple Silicon
GPU (MPS), and otherwise the CPU. So on a Mac with Apple Silicon the GPU is used
by default. Pass `--device cpu` or `--device mps` to choose explicitly. From
Python, `load_model()` follows the same order and takes `device="cpu"` or
`device="mps"`.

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
- **Steering potentials.** The built-in potentials are evaluated on the CPU when
  the model is on MPS, and the energies and gradients are moved back. On MPS
  their pair search (`torch.isin`) needs several GiB for about 1000 atoms.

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
| Adenylate kinase | 214 | CPU | 102 s | 287 s for 2 samples |
| Adenylate kinase | 214 | MPS | 72 s | 203 s for 2 samples |
| Maltose-binding protein (1OMP) | 370 | MPS | 139 s | 275 s for 1 sample |

Each run was measured with nothing else using the CPU. The whole run also
includes loading the checkpoint and computing the trunk embedding, which took
about 2 minutes at 370 tokens. The MSA was already cached or took a few seconds
to fetch.

- Larger batches help small systems and matter little for larger ones. Per
  sample and denoising step on MPS, chignolin took 0.09 s at batch 1 and 0.02 s
  at batch 8; adenylate kinase took 0.41 s at batch 1 and 0.33 s at batch 8.
- Denoising needs little memory next to the trunk: at 214 tokens a batch of 8
  added about 1 GiB.
- At 214 tokens the CPU run peaked at 6.9 GB of resident memory.
- Maltose-binding protein with its full 4770-row MSA ran out of memory at the
  8.3 GiB limit. With the low-memory cap of 2027 rows it ran.
- All samples above passed the protein physicality checks. Adenylate kinase
  samples came out near both known states: as close as 1.8 Å Cα RMSD to the open
  crystal structure (4AKE) and 3.0 Å to the closed one (1AKE). The
  maltose-binding protein sample was 1.2 Å from the open structure (1OMP).
- The steered samplers (`edm_gd`, `edm_fk`, `edm_fkc`) ran on MPS for chignolin
  and for the two-chain SHP2 example with contacts (129 tokens), and `edm_gd` for
  adenylate kinase (97 s per sample against 72 s unsteered). The myoglobin
  example with three ligands (208 tokens) ran with `edm`. All frames passed the
  physicality checks.

## Run the tests

```bash
uv run pytest tests -m "not gpu and not requires_4gpu and not slow"
```

Tests marked `mps` compare the MPS path with the CPU and are skipped when MPS is
unavailable. Context-parallel tests that need Triton are skipped on macOS.

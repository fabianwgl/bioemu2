# Run on macOS (Apple Silicon)

<!-- BEGIN GENERATED TOC -->
## Contents

- [Install](#install)
- [Run](#run)
- [What differs from Linux with an NVIDIA GPU](#what-differs-from-linux-with-an-nvidia-gpu)
- [Low-memory mode](#low-memory-mode)
- [Work that is not repeated](#work-that-is-not-repeated)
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

- It runs the transition layers and the pair-weighted averaging on chunks of
  rows (token pairs or MSA rows), so their large intermediate tensors exist for
  one chunk at a time. This matches the default path up to floating-point
  rounding.
- It caps the MSA depth for larger systems so that rows × tokens stays at or
  below 750,000, with at least 512 rows. For example, 214 tokens keep 3504 rows
  and 370 tokens keep 2027. This changes results for deep alignments. Set the
  depth yourself with `--max-msa-rows N` or `load_model(max_msa_rows=N)`, which
  overrides the cap in either direction.

The model takes about 2.7 GiB in float32 on MPS. The cap was set when the trunk
still chunked over the hidden dimension and needed, at 370 tokens, about 27 KB
per token pair and about 1.9 KB per MSA row and token (0.34 GiB per 512 rows) on
top. Chunking over rows needs less: maltose-binding protein now also runs with
its full MSA (see below). The memory per pair and per MSA row has not been
measured again, so the cap is unchanged and is now conservative.

To make an oversized job fail instead of pushing the machine into swap, limit
what MPS may allocate. Both variables are needed, and the low ratio must not
exceed the high one:

```bash
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
```

On a 16 GB machine this allows about 8.3 GiB.

## Work that is not repeated

Profiling on the Apple GPU showed that the matrix products already run at about
3 TFLOPS in float32 (the CPU reaches about 2), so the remaining cost was in work
that the code repeated. This fork removes it, and the changes apply on every
device. The results are the same up to floating-point rounding: with the same
seed, the final coordinates were identical for adenylate kinase, myoglobin with
its ligands, and two-chain SHP2, and differed by less than 0.001 Å for
chignolin (0.01 Å with `edm_gd` and `edm_fk`, where the guidance steps amplify
rounding differences).

- **Pair attention bias.** Each of the 16 denoiser layers projects the pair
  tensors to an attention bias. The pair tensors do not change during sampling,
  so the bias is now computed once per sampling run and not in every step.
- **Conditioning per token.** The conditioning networks got the same input for
  every atom of a token. They now run once per token, about 8 times fewer rows
  for a protein.
- **Conditioning per batch.** All samples of a batch are denoised at the same
  noise level, so they share the conditioning. It is computed once per batch.
  Gradients with respect to per-sample noise levels (`edm_fkc`) keep the
  per-sample path.
- **Token and atom lookups.** These use `index_select` and not `gather`, which
  was 15 to 30 times slower on MPS for these shapes.
- **Row chunks in low-memory mode.** Chunking over rows reads and writes each
  large tensor once. The earlier chunking over the hidden dimension and over
  heads was 2.1 to 2.5 times slower and needed larger buffers.

The first three are the denoiser's inference fast path. To compare against the
plain path, turn it off before sampling:

```python
model.score_model.structure_module.fast_inference = False
```

The trunk embedding still takes most of a short run. To skip it when you sample
the same system again, set `BIOEMU2_EMBEDS_CACHE`, see
[Reuse embeddings](reuse-embeddings.md#cache-embeddings-to-disk-automatically).

## Measured speed and capacity

Apple M4 (4 performance and 6 efficiency cores), 16 GB, `edm` sampler with 200
steps, float32, low-memory mode, MPS limited to 8.3 GiB as above.

| System | Tokens | Device | Time per sample | Whole run |
| --- | --- | --- | --- | --- |
| Chignolin | 10 | CPU | 10 s | 25 s for 2 samples |
| Chignolin | 10 | MPS | 6 s | 19 s for 2 samples |
| Adenylate kinase | 214 | CPU | 63 s | 204 s for 2 samples |
| Adenylate kinase | 214 | MPS | 44 s | 129 s for 2 samples |
| Maltose-binding protein (1OMP) | 370 | MPS | 80 s | 180 s for 1 sample |

Each run was measured with nothing else using the CPU. The whole run also
includes loading the checkpoint and computing the trunk embedding, which took
about 37 seconds at 214 tokens and about 1.5 minutes at 370 tokens on MPS. The
MSA was already cached.

Before the changes in [Work that is not repeated](#work-that-is-not-repeated),
the same runs took 72 s per sample and 203 s in total for adenylate kinase on
MPS (102 s and 287 s on the CPU), and 139 s per sample and 275 s in total for
maltose-binding protein.

- Larger batches help small systems and matter little for larger ones. Per
  sample and denoising step on MPS, chignolin took 0.05 s at batch 1 and 0.014 s
  at batch 8; adenylate kinase took 0.21 s at batch 1 and 0.18 s at batch 8.
- Denoising needs little memory next to the trunk: at 214 tokens a batch of 8
  added about 1 GiB.
- At 214 tokens the CPU run peaked at 5.9 GB of resident memory.
- Maltose-binding protein with its full 4770-row MSA (`--max-msa-rows 4770`)
  fits in the 8.3 GiB limit: its trunk took 105 s, against 91 s with the
  low-memory cap of 2027 rows. Before the trunk chunked over rows, the full MSA
  ran out of memory.
- All samples above passed the protein physicality checks. Adenylate kinase
  samples came out near both known states: as close as 1.8 Å Cα RMSD to the open
  crystal structure (4AKE) and 3.0 Å to the closed one (1AKE). The
  maltose-binding protein sample was 1.2 Å from the open structure (1OMP).
- The steered samplers (`edm_gd`, `edm_fk`, `edm_fkc`) ran on MPS for chignolin
  and for the two-chain SHP2 example with contacts (129 tokens), and `edm_gd` for
  adenylate kinase (71 s per sample against 44 s unsteered). The myoglobin
  example with three ligands (208 tokens) ran with `edm`. All frames passed the
  physicality checks.

## Run the tests

```bash
uv run pytest tests -m "not gpu and not requires_4gpu and not slow"
```

Tests marked `mps` compare the MPS path with the CPU and are skipped when MPS is
unavailable. Context-parallel tests that need Triton are skipped on macOS.

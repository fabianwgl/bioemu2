"""Device selection, low-memory settings, and the Apple Silicon (MPS) code path."""

from pathlib import Path

import mdtraj
import numpy as np
import pytest
import torch
from click.testing import CliRunner
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.optim.swa_utils import AveragedModel

import bioemu2.model as model_api
import bioemu2.propagation as propagation_api
import bioemu2.sampling as sampling_api
from bioemu2 import cli, load_model, predict_structure, propagate, sample_equilibrium
from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.data_interface import Ligand, Protein, System
from bioemu2.denoising.rigid_align import weighted_rigid_align
from bioemu2.denoising.steering.potentials import (
    IntraChainVDWOverlapPotential,
    PolymerLocalClashPotential,
    _steric_overlap_penalty,
)
from bioemu2.model import (
    LOW_MEMORY_CONFIG_OVERRIDES,
    InferenceModel,
    _approx_num_tokens,
    default_low_memory,
    low_memory_msa_rows,
    resolve_device,
)
from bioemu2.msa.alignment import MSA
from bioemu2.paths import EXAMPLES_DIR
from bioemu2.sampling import SamplerPreset, rng_seed

SEQUENCE = "ACDEFGHIK"
SYSTEM = System(entities=[Protein(sequence=SEQUENCE, asym_ids=["A"])])
DEEP_MSA = MSA({"A": f">query\n{SEQUENCE}\n>hit1\nACDEYGHIK\n>hit2\nAC-EFGHLK\n"})


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    config_path = tmp_path / "config.yaml"
    checkpoint_path = tmp_path / "model.ckpt"
    score_model_config = OmegaConf.load(Path(__file__).parent / "assets" / "tiny_config.yaml")
    OmegaConf.save({"score_model": score_model_config}, config_path)
    torch.save(
        {"model_ema": AveragedModel(instantiate(score_model_config)).state_dict()}, checkpoint_path
    )
    return checkpoint_path


def _embedding_tensors(embeddings: object) -> dict[str, torch.Tensor]:
    names = ("s_inputs", "single", "pair", "relative_position_encoding", "distogram")
    return {name: getattr(embeddings, name).float().cpu() for name in names}


def _sample(
    model: InferenceModel[TrunkEmbeddings], *, batch_size: int, num_steps: int, seed: int
) -> mdtraj.Trajectory:
    return sample_equilibrium(
        SYSTEM,
        model=model,
        num_samples=2,
        batch_size=batch_size,
        num_steps=num_steps,
        seed=seed,
        progress=False,
    )


# --- device resolution ---------------------------------------------------------


@pytest.mark.parametrize("request_", [None, "auto"])
@pytest.mark.parametrize(
    ("has_cuda", "has_mps", "expected"),
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_resolve_device_auto_prefers_cuda_then_mps_then_cpu(
    monkeypatch: pytest.MonkeyPatch,
    request_: str | None,
    has_cuda: bool,
    has_mps: bool,
    expected: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: has_mps)
    assert resolve_device(request_).type == expected


def test_resolve_device_accepts_strings_and_devices() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")


def test_resolve_device_rejects_unavailable_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="mps"):
        resolve_device("mps")
    # CUDA requests pass through unchanged; later checks report an unusable GPU.
    assert resolve_device("cuda").type == "cuda"


@pytest.mark.parametrize(
    ("device", "platform", "expected"),
    [
        ("mps", "darwin", True),
        ("cpu", "darwin", True),
        ("cpu", "linux", False),
        ("cuda", "linux", False),
    ],
)
def test_default_low_memory(
    monkeypatch: pytest.MonkeyPatch, device: str, platform: str, expected: bool
) -> None:
    monkeypatch.setattr(model_api.sys, "platform", platform)
    assert default_low_memory(torch.device(device)) is expected


@pytest.mark.parametrize(
    ("low_memory", "message"),
    [(False, "Using device cpu."), (True, "Using device cpu in low-memory mode.")],
)
def test_load_model_logs_device(
    tiny_checkpoint: Path, caplog: pytest.LogCaptureFixture, low_memory: bool, message: str
) -> None:
    with caplog.at_level("INFO", logger=model_api.__name__):
        load_model(checkpoint_path=tiny_checkpoint, device="cpu", low_memory=low_memory)
    assert message in caplog.text


# --- CLI -------------------------------------------------------------------------


class _StopBeforeLoading(Exception):
    pass


@pytest.mark.parametrize("command", ["sample-equilibrium", "predict-structure"])
@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        ([], {"device": "auto", "low_memory": None, "max_msa_rows": None}),
        (
            ["--device", "mps", "--no-low-memory", "--max-msa-rows", "64"],
            {"device": "mps", "low_memory": False, "max_msa_rows": 64},
        ),
        (["--device", "cpu", "--low-memory"], {"device": "cpu", "low_memory": True}),
    ],
)
def test_cli_passes_device_options_to_load_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command: str,
    extra_args: list[str],
    expected: dict[str, object],
) -> None:
    captured: dict[str, object] = {}

    def fake_load_model(**kwargs: object) -> None:
        captured.update(kwargs)
        raise _StopBeforeLoading

    monkeypatch.setattr(cli, "load_model", fake_load_model)
    system_path = EXAMPLES_DIR / "systems" / "chignolin.yaml"
    args = [command, "--system", str(system_path), "--out", str(tmp_path / "out"), *extra_args]
    result = CliRunner().invoke(cli.main, args)
    assert isinstance(result.exception, _StopBeforeLoading), result.output
    for key, value in expected.items():
        assert captured[key] == value


def test_cli_rejects_unknown_device(tmp_path: Path) -> None:
    system_path = EXAMPLES_DIR / "systems" / "chignolin.yaml"
    args = ["sample-equilibrium", "--system", str(system_path), "--out", str(tmp_path / "o")]
    result = CliRunner().invoke(cli.main, [*args, "--device", "tpu"])
    assert result.exit_code == 2


def test_context_parallel_commands_have_no_single_device_options() -> None:
    for command in cli.context_parallel_commands.commands.values():
        names = {param.name for param in command.params}
        assert not names & {"device", "low_memory", "max_msa_rows", "compile_denoiser"}


# --- low-memory settings and MSA cap ---------------------------------------------


def test_low_memory_overrides_apply_and_keep_results(
    tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sampling_api, "get_msa", lambda system: DEEP_MSA)
    default = load_model(checkpoint_path=tiny_checkpoint, device="cpu", low_memory=False)
    low_memory = load_model(checkpoint_path=tiny_checkpoint, device="cpu", low_memory=True)

    chunk = LOW_MEMORY_CONFIG_OVERRIDES[
        "score_model.sequence_embedder.tiling_cfg.transition_chunk_size"
    ]
    chunk_sizes = lambda model: {  # noqa: E731
        module.chunk_size
        for module in model.score_model.modules()
        if type(module).__name__ == "Transition"
    }
    assert chunk_sizes(default) == {None}
    assert chunk in chunk_sizes(low_memory)

    reference = _sample(default, batch_size=1, num_steps=2, seed=7)
    chunked = _sample(low_memory, batch_size=1, num_steps=2, seed=7)
    np.testing.assert_allclose(chunked.xyz, reference.xyz, rtol=0, atol=1e-5)


def test_max_msa_rows_matches_manual_subsampling(tiny_checkpoint: Path) -> None:
    full = load_model(checkpoint_path=tiny_checkpoint, device="cpu")
    capped = load_model(checkpoint_path=tiny_checkpoint, device="cpu", max_msa_rows=2)

    expected = _embedding_tensors(full.embed(SYSTEM, msa=DEEP_MSA[:2], mode="equilibrium"))
    actual = _embedding_tensors(capped.embed(SYSTEM, msa=DEEP_MSA, mode="equilibrium"))
    uncapped = _embedding_tensors(full.embed(SYSTEM, msa=DEEP_MSA, mode="equilibrium"))
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, rtol=0, atol=0)
    assert not torch.equal(uncapped["pair"], expected["pair"])


@pytest.mark.parametrize(
    ("num_tokens", "rows"),
    [(10, 75_000), (214, 3504), (370, 2027), (1465, 512), (5000, 512), (0, 750_000)],
)
def test_low_memory_msa_rows_budget(num_tokens: int, rows: int) -> None:
    assert low_memory_msa_rows(num_tokens) == rows


def test_approx_num_tokens_counts_residues_and_ligand_atoms() -> None:
    assert _approx_num_tokens(SYSTEM) == len(SEQUENCE)
    with_ligand = System(
        entities=[
            Protein(sequence=SEQUENCE, asym_ids=["A"]),
            Ligand(smiles="CCO", asym_ids=["L"]),
        ]
    )
    assert _approx_num_tokens(with_ligand) == len(SEQUENCE) + 3


def test_low_memory_caps_msa_rows_unless_overridden(
    tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Shrink the budget so the 3-row test alignment is cut to 2 rows for 9 tokens.
    monkeypatch.setattr(model_api, "LOW_MEMORY_MSA_ROW_TOKEN_BUDGET", 2 * len(SEQUENCE))
    monkeypatch.setattr(model_api, "LOW_MEMORY_MIN_MSA_ROWS", 1)
    plain = load_model(checkpoint_path=tiny_checkpoint, device="cpu", low_memory=False)
    auto = load_model(checkpoint_path=tiny_checkpoint, device="cpu", low_memory=True)
    explicit = load_model(
        checkpoint_path=tiny_checkpoint, device="cpu", low_memory=True, max_msa_rows=3
    )

    def embed(model: InferenceModel[TrunkEmbeddings], msa: MSA) -> dict[str, torch.Tensor]:
        return _embedding_tensors(model.embed(SYSTEM, msa=msa, mode="equilibrium"))

    two_rows = embed(plain, DEEP_MSA[:2])
    three_rows = embed(plain, DEEP_MSA)
    with caplog.at_level("INFO", logger=model_api.__name__):
        capped = embed(auto, DEEP_MSA)
    assert "at most 2 MSA rows" in caplog.text
    overridden = embed(explicit, DEEP_MSA)
    for name in two_rows:
        torch.testing.assert_close(capped[name], two_rows[name], rtol=0, atol=1e-5, msg=name)
        torch.testing.assert_close(overridden[name], three_rows[name], rtol=0, atol=1e-5, msg=name)
    assert not torch.allclose(two_rows["pair"], three_rows["pair"], atol=1e-5)


# --- MPS (Apple Silicon GPU) -----------------------------------------------------


@pytest.mark.mps
def test_mps_trunk_embeddings_match_cpu(tiny_checkpoint: Path, mps_device: torch.device) -> None:
    cpu_model = load_model(checkpoint_path=tiny_checkpoint, device="cpu")
    mps_model = load_model(checkpoint_path=tiny_checkpoint, device=mps_device)
    assert mps_model.device.type == "mps"

    expected = _embedding_tensors(cpu_model.embed(SYSTEM, msa=DEEP_MSA, mode="equilibrium"))
    actual = _embedding_tensors(mps_model.embed(SYSTEM, msa=DEEP_MSA, mode="equilibrium"))
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, rtol=1e-4, atol=1e-4, msg=name)


@pytest.mark.mps
def test_mps_sampling_end_to_end(
    tiny_checkpoint: Path, mps_device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sampling_api, "get_msa", lambda system: DEEP_MSA)
    model = load_model(checkpoint_path=tiny_checkpoint, device=mps_device)
    first = _sample(model, batch_size=2, num_steps=3, seed=11)
    second = _sample(model, batch_size=2, num_steps=3, seed=11)
    assert first.n_frames == 2
    assert np.isfinite(first.xyz).all()
    # Same seed on the same device gives the same samples.
    np.testing.assert_allclose(second.xyz, first.xyz, rtol=0, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.mps)])
@pytest.mark.parametrize("sampler", ["edm", "edm_fkc"])
def test_fast_inference_matches_plain_path(
    tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, device: str, sampler: SamplerPreset
) -> None:
    # The denoiser's inference fast path only skips repeated work. edm_fkc also takes
    # gradients through the denoiser with respect to the coordinates and the noise level.
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Requires the MPS backend (Apple Silicon)")
    monkeypatch.setattr(sampling_api, "get_msa", lambda system: DEEP_MSA)
    model = load_model(checkpoint_path=tiny_checkpoint, device=device)
    structure_module = model.score_model.structure_module  # type: ignore[attr-defined]
    assert structure_module.fast_inference

    def sample() -> np.ndarray:
        return sample_equilibrium(
            SYSTEM,
            model=model,
            num_samples=2,
            batch_size=2,
            num_steps=4,
            sampler=sampler,
            seed=11,
            progress=False,
        ).xyz

    fast = sample()
    structure_module.fast_inference = False
    plain = sample()
    assert np.isfinite(fast).all()
    np.testing.assert_allclose(fast, plain, rtol=0, atol=1e-4)  # nanometers


@pytest.mark.mps
@pytest.mark.parametrize("sampler", ["edm", "edm_gd", "edm_fk", "edm_fkc"])
def test_mps_sampler_presets(
    tiny_checkpoint: Path,
    mps_device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
    sampler: SamplerPreset,
) -> None:
    # The steered presets differentiate through the potentials and the denoiser.
    monkeypatch.setattr(sampling_api, "get_msa", lambda system: DEEP_MSA)
    model = load_model(checkpoint_path=tiny_checkpoint, device=mps_device)
    samples = sample_equilibrium(
        SYSTEM,
        model=model,
        num_samples=2,
        batch_size=2,
        num_steps=3,
        sampler=sampler,
        seed=3,
        progress=False,
    )
    assert samples.n_frames == 2
    assert np.isfinite(samples.xyz).all()


@pytest.mark.mps
def test_mps_predict_structure_and_propagate(
    tiny_checkpoint: Path, mps_device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sampling_api, "get_msa", lambda system: DEEP_MSA)
    monkeypatch.setattr(propagation_api, "get_msa", lambda system: DEEP_MSA)
    model = load_model(checkpoint_path=tiny_checkpoint, device=mps_device)
    start = predict_structure(
        SYSTEM, model=model, num_samples=2, num_steps=3, seed=1, progress=False
    )
    assert start.n_frames == 2
    assert np.isfinite(start.xyz).all()
    endpoints = propagate(SYSTEM, model=model, x0=start, lag_time_ns=1.0, seed=1, progress=False)
    assert endpoints.n_frames == 2
    assert np.isfinite(endpoints.xyz).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def test_steric_penalty_without_pairs_is_zero_and_differentiable(device: str) -> None:
    # MPS cannot differentiate relu on an empty tensor, so no pairs must short-circuit.
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Requires the MPS backend (Apple Silicon)")
    coords = torch.randn(2, 5, 3, device=device, requires_grad=True)
    no_pairs = torch.zeros(2, 0, dtype=torch.long, device=device)
    energy = _steric_overlap_penalty(coords, no_pairs, 1.0)
    assert energy.shape == (2,)
    assert torch.count_nonzero(energy) == 0
    (gradient,) = torch.autograd.grad(energy.sum(), coords)
    assert torch.count_nonzero(gradient) == 0

    pairs = torch.tensor([[0, 1], [2, 3]], device=device)
    expected = torch.relu(1.0 - (coords[:, [0, 1]] - coords[:, [2, 3]]).norm(dim=-1)).sum(-1)
    torch.testing.assert_close(
        _steric_overlap_penalty(coords, pairs, 1.0), expected, rtol=1e-5, atol=1e-5
    )


@pytest.mark.mps
@pytest.mark.parametrize(
    ("cls", "parameters"),
    [
        (IntraChainVDWOverlapPotential, {"buffer": 0.225}),
        (PolymerLocalClashPotential, {"minimum_distance": 2.0}),
    ],
)
def test_mps_feats_potential_is_evaluated_on_cpu(
    mps_device: torch.device, cls: type, parameters: dict[str, float]
) -> None:
    # On MPS the pair search (torch.isin) allocates a values-by-keys comparison, so
    # built-in potentials hop to the CPU and return energies on the caller's device.
    potential = cls(parameters=parameters)
    potential.prepare(SYSTEM)
    torch.manual_seed(5)
    num_atoms = potential.feats["atom_pad_mask"].shape[1]
    coords = torch.randn(2, num_atoms, 3)  # crowded on purpose: nonzero clash energy

    cpu_coords = coords.clone().requires_grad_()
    expected = potential(cpu_coords, t=0.5)
    (expected_gradient,) = torch.autograd.grad(expected.sum(), cpu_coords)
    assert torch.count_nonzero(expected) > 0

    mps_coords = coords.to(mps_device).requires_grad_()
    energy = potential(mps_coords, t=0.5)
    (gradient,) = torch.autograd.grad(energy.sum(), mps_coords)
    assert energy.device.type == "mps"
    assert gradient.device.type == "mps"
    assert all(value.device.type == "cpu" for value in potential.feats.values())
    torch.testing.assert_close(energy.cpu(), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gradient.cpu(), expected_gradient, rtol=1e-5, atol=1e-5)


@pytest.mark.mps
def test_mps_rigid_align_matches_cpu(mps_device: torch.device) -> None:
    torch.manual_seed(3)
    source = torch.randn(4, 20, 3)
    dest = torch.randn(4, 20, 3)
    weights = torch.rand(4, 20) + 0.1
    mask = torch.ones(4, 20)
    mask[:, -3:] = 0

    expected = weighted_rigid_align(source, dest, weights, mask)
    actual = weighted_rigid_align(*(t.to(mps_device) for t in (source, dest, weights, mask)))
    for name, got, want in zip(("aligned", "rotation", "translation"), actual, expected):
        assert got.device.type == "mps"
        torch.testing.assert_close(got.cpu(), want, rtol=1e-4, atol=1e-4, msg=name)
    rotation = actual[1].cpu()
    torch.testing.assert_close(torch.det(rotation), torch.ones(4), rtol=0, atol=1e-4)


@pytest.mark.mps
def test_rng_seed_restores_mps_generator_state(mps_device: torch.device) -> None:
    before = torch.mps.get_rng_state()
    with rng_seed(5):
        first = torch.randn(4, device=mps_device).cpu()
    with rng_seed(5):
        second = torch.randn(4, device=mps_device).cpu()
    assert torch.equal(first, second)
    assert torch.equal(before, torch.mps.get_rng_state())

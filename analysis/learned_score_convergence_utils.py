"""Numerical helpers for the train-to-convergence learned-score study."""

from __future__ import annotations

import math
import platform
import random
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.polynomial.legendre import leggauss
from scipy.stats import norm, t
from torch import nn

if __package__:
    from .finite_query_recovery import (
        MAX_RAYS,
        canonical_measure,
        eigengap_rank,
        match_recovery,
        recovery_from_moments,
        toeplitz_moment_matrix,
    )
    from .shell_hessian_feasibility import RayMeasure
    from .single_scale_joint_recovery import conic_score
else:
    from finite_query_recovery import (
        MAX_RAYS,
        canonical_measure,
        eigengap_rank,
        match_recovery,
        recovery_from_moments,
        toeplitz_moment_matrix,
    )
    from shell_hessian_feasibility import RayMeasure
    from single_scale_joint_recovery import conic_score

DATASET_SIZE = 8_192
RADIAL_LENGTH = 4.0
NOISE_SCALES = (0.1, 0.2, 0.4)
EVALUATION_SIGMA = 0.1
RADIUS = 3.0
QUERY_COUNT = 32
BATCH_SIZE = 512
LEARNING_RATE = 2.0e-3
WEIGHT_DECAY = 1.0e-6
FULL_SEEDS = tuple(range(10))
PILOT_SEEDS = (0, 1)
MAX_UPDATES = 50_000
EVALUATION_INTERVAL = 500
REQUIRED_CHECKPOINTS = (1_000, 5_000, 10_000, 20_000, 50_000)
MINIMUM_SELECTION_UPDATES = 20_000
PLATEAU_WINDOW = 10
PLATEAU_RELATIVE_IMPROVEMENT = 0.01
ANGLE_TOLERANCE_DEGREES = 5.0
WEIGHT_TOLERANCE = 0.05
MAIN_ARCHITECTURES = ("plain", "residual")
LARGE_ARCHITECTURE = "large_residual"
CAPACITY_CONTROL_GEOMETRIES = (
    "regular_y",
    "weak_y",
    "balanced_clustered_four",
)


@dataclass(frozen=True)
class GeometryCase:
    name: str
    measure: RayMeasure
    purpose: str


def geometry_cases() -> tuple[GeometryCase, ...]:
    regular_y_angles = 0.20 + 2.0 * math.pi * np.arange(3) / 3.0
    return (
        GeometryCase(
            "regular_y",
            RayMeasure(regular_y_angles, np.full(3, 1.0 / 3.0)),
            "well-conditioned positive control",
        ),
        GeometryCase(
            "weak_y",
            RayMeasure(
                np.array([0.25, 2.15, 4.55]),
                np.array([0.05, 0.40, 0.55]),
            ),
            "isolated weak-branch stress",
        ),
        GeometryCase(
            "balanced_clustered_four",
            RayMeasure(
                np.array([0.10, 0.75, 1.40, 4.20]),
                np.full(4, 0.25),
            ),
            "angular-conditioning stress without weight imbalance",
        ),
        GeometryCase(
            "weak_four",
            RayMeasure(
                np.array([0.05, 1.18, 3.02, 5.10]),
                np.array([0.05, 0.25, 0.30, 0.40]),
            ),
            "weak-branch and weight-imbalance stress",
        ),
    )


class ScoreMLP(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )

    def forward(
        self,
        normalized_x: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        log_scale = torch.log2(sigma / 0.2)
        return self.network(torch.cat((normalized_x, log_scale), dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.activation = nn.SiLU()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = self.second(self.activation(self.first(hidden)))
        return (hidden + residual) / math.sqrt(2.0)


class ResidualScoreMLP(nn.Module):
    def __init__(self, width: int = 64, blocks: int = 4) -> None:
        super().__init__()
        self.input = nn.Linear(3, width)
        self.blocks = nn.ModuleList(ResidualBlock(width) for _ in range(blocks))
        self.output = nn.Linear(width, 2)
        self.activation = nn.SiLU()

    def forward(
        self,
        normalized_x: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        log_scale = torch.log2(sigma / 0.2)
        hidden = self.activation(self.input(torch.cat((normalized_x, log_scale), dim=1)))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.activation(hidden))


class LargeResidualScoreMLP(ResidualScoreMLP):
    """Pre-declared approximately 4x residual-capacity control."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        width = 128
        self.input = nn.Linear(3, width)
        self.blocks = nn.ModuleList(ResidualBlock(width) for _ in range(4))
        self.output = nn.Linear(width, 2)
        self.activation = nn.SiLU()


def make_model(architecture: str) -> nn.Module:
    if architecture == "plain":
        return ScoreMLP(128)
    if architecture == "residual":
        return ResidualScoreMLP(width=64, blocks=4)
    if architecture == LARGE_ARCHITECTURE:
        return LargeResidualScoreMLP()
    raise ValueError(f"unknown architecture: {architecture}")


def parameter_count(architecture: str) -> int:
    return int(sum(parameter.numel() for parameter in make_model(architecture).parameters()))


def architectures_for_geometry(name: str, include_capacity: bool = True) -> tuple[str, ...]:
    if include_capacity and name in CAPACITY_CONTROL_GEOMETRIES:
        return MAIN_ARCHITECTURES + (LARGE_ARCHITECTURE,)
    return MAIN_ARCHITECTURES


def geometry_by_name(name: str) -> GeometryCase:
    matches = [case for case in geometry_cases() if case.name == name]
    if len(matches) != 1:
        raise KeyError(name)
    return matches[0]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def data_seed(case_index: int, seed: int, translated: bool = False) -> int:
    return (2_100_000 if translated else 1_100_000) + 10_000 * case_index + seed


def model_seed(case_index: int, seed: int, architecture: str, translated: bool = False) -> int:
    architecture_index = ("plain", "residual", LARGE_ARCHITECTURE).index(architecture)
    return (
        (4_100_000 if translated else 3_100_000)
        + 100_000 * architecture_index
        + 10_000 * case_index
        + seed
    )


def sample_dataset(
    measure: RayMeasure,
    size: int,
    seed: int,
    center: np.ndarray | None = None,
) -> np.ndarray:
    measure = canonical_measure(measure)
    rng = np.random.default_rng(seed)
    branches = rng.choice(measure.angles.size, size=size, p=measure.weights)
    radii = rng.uniform(0.0, RADIAL_LENGTH, size=size)
    angles = measure.angles[branches]
    points = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    if center is not None:
        points = points + np.asarray(center, dtype=float)[None, :]
    return points


def directions_and_weights(measure: RayMeasure) -> tuple[np.ndarray, np.ndarray]:
    measure = canonical_measure(measure)
    directions = np.column_stack((np.cos(measure.angles), np.sin(measure.angles)))
    return directions, measure.weights


def shell_grid(split: str, count: int = QUERY_COUNT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if split == "test":
        offset = 0.0
    elif split == "validation":
        offset = 0.5
    else:
        raise ValueError("split must be validation or test")
    phi = 2.0 * math.pi * (np.arange(count, dtype=float) + offset) / count
    omega = np.column_stack((np.cos(phi), np.sin(phi)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi)))
    return phi, omega, tangent


def population_normalized_score(
    measure: RayMeasure,
    normalized_points: np.ndarray,
    normalized_center: np.ndarray | None = None,
) -> np.ndarray:
    directions, weights = directions_and_weights(measure)
    center = np.zeros(2) if normalized_center is None else np.asarray(normalized_center)
    return conic_score(normalized_points, center, directions, weights)


def empirical_normalized_score(
    data: np.ndarray,
    normalized_points: np.ndarray,
    sigma: float,
    query_chunk: int = 64,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for start in range(0, len(normalized_points), query_chunk):
        chunk = normalized_points[start : start + query_chunk]
        physical_queries = sigma * chunk
        difference = data[None, :, :] - physical_queries[:, None, :]
        normalized_difference = difference / sigma
        log_weight = -0.5 * np.sum(normalized_difference**2, axis=2)
        log_weight -= np.max(log_weight, axis=1, keepdims=True)
        weight = np.exp(log_weight)
        outputs.append(
            np.sum(normalized_difference * weight[:, :, None], axis=1)
            / np.sum(weight, axis=1)[:, None]
        )
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def predict_normalized_score(
    model: nn.Module,
    normalized_points: np.ndarray,
    sigma: float,
    batch_size: int = 4_096,
) -> np.ndarray:
    device = next(model.parameters()).device
    outputs: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(normalized_points), batch_size):
        points = torch.as_tensor(
            normalized_points[start : start + batch_size],
            dtype=torch.float32,
            device=device,
        )
        scales = torch.full((len(points), 1), sigma, dtype=torch.float32, device=device)
        outputs.append(model(points, scales).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def tangential_log_gradient(normalized_score: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    return RADIUS * np.sum(np.asarray(normalized_score) * tangent, axis=1)


@lru_cache(maxsize=512)
def generalized_kernel_multipliers(
    dimension: float,
    radius: float = RADIUS,
    max_mode: int = MAX_RAYS,
    angular_count: int = 4_096,
    radial_order: int = 256,
    radial_cap: float = 14.0,
) -> tuple[complex, ...]:
    """Fourier multipliers for a planar d-homogeneous ray kernel."""

    if dimension <= 0.0:
        raise ValueError("homogeneity dimension must be positive")
    nodes, weights = leggauss(radial_order)
    radial = 0.5 * radial_cap * (nodes + 1.0)
    radial_weights = 0.5 * radial_cap * weights
    phi = 2.0 * math.pi * np.arange(angular_count, dtype=float) / angular_count
    argument = radius * np.cos(phi)
    exponent = -0.5 * radial[:, None] ** 2 + radial[:, None] * argument[None, :]
    kernel = np.sum(
        radial_weights[:, None] * radial[:, None] ** (dimension - 1.0) * np.exp(exponent),
        axis=0,
    )
    shell_kernel = math.exp(-0.5 * radius * radius) * kernel
    coefficients = np.fft.fft(shell_kernel) / angular_count
    return tuple(complex(coefficients[mode]) for mode in range(max_mode + 1))


def reconstruct_density_from_log_gradient(log_gradient: np.ndarray) -> np.ndarray:
    values = np.asarray(log_gradient, dtype=float)
    count = values.size
    gradient_hat = np.fft.fft(values) / count
    frequencies = np.fft.fftfreq(count, d=1.0 / count)
    log_density_hat = np.zeros(count, dtype=complex)
    nonzero = frequencies != 0.0
    log_density_hat[nonzero] = gradient_hat[nonzero] / (1j * frequencies[nonzero])
    log_density = (np.fft.ifft(log_density_hat) * count).real
    density = np.exp(log_density - np.max(log_density))
    return density / density.mean()


def estimate_moments_general(
    log_gradient: np.ndarray,
    dimension: float,
    radius: float = RADIUS,
    max_rays: int = MAX_RAYS,
) -> np.ndarray:
    density = reconstruct_density_from_log_gradient(log_gradient)
    density_hat = np.fft.fft(density) / density.size
    multipliers = generalized_kernel_multipliers(round(float(dimension), 10), radius, max_rays)
    moments = np.ones(max_rays + 1, dtype=complex)
    for mode in range(1, max_rays + 1):
        if abs(multipliers[mode]) < 1e-14:
            raise np.linalg.LinAlgError("harmonic multiplier is numerically singular")
        moments[mode] = density_hat[mode] * multipliers[0] / multipliers[mode]
    return moments


def truth_moments(measure: RayMeasure, max_rays: int = MAX_RAYS) -> np.ndarray:
    measure = canonical_measure(measure)
    return np.array(
        [
            np.sum(measure.weights * np.exp(-1j * mode * measure.angles))
            for mode in range(max_rays + 1)
        ],
        dtype=complex,
    )


def recovery_metrics_from_moments(
    measure: RayMeasure,
    moments: np.ndarray,
    known_count: int | None = None,
) -> dict[str, object]:
    measure = canonical_measure(measure)
    true_count = int(measure.angles.size)
    matrix = toeplitz_moment_matrix(moments, MAX_RAYS)
    eigenvalues = np.linalg.eigvalsh(matrix)
    estimated_count = (
        known_count if known_count is not None else eigengap_rank(eigenvalues, MAX_RAYS)
    )
    try:
        recovery = recovery_from_moments(moments, int(estimated_count), MAX_RAYS)
        angle_error, weight_error = match_recovery(measure, recovery)
        numerical_failure = False
    except (ValueError, np.linalg.LinAlgError):
        angle_error = math.inf
        weight_error = math.inf
        numerical_failure = True
    count_success = int(estimated_count) == true_count
    direction_success = count_success and angle_error <= math.radians(ANGLE_TOLERANCE_DEGREES)
    weight_success = count_success and weight_error <= WEIGHT_TOLERANCE
    return {
        "estimated_count": int(estimated_count),
        "count_success": bool(count_success),
        "direction_success": bool(direction_success),
        "weight_success": bool(weight_success),
        "full_geometry_success": bool(direction_success and weight_success),
        "angle_error_degrees": math.degrees(angle_error) if math.isfinite(angle_error) else np.nan,
        "weight_error_max": weight_error if math.isfinite(weight_error) else np.nan,
        "numerical_failure": bool(numerical_failure),
        "toeplitz_signal_gap_estimated": float(eigenvalues[-true_count]),
    }


def true_toeplitz_signal_gap(measure: RayMeasure) -> float:
    measure = canonical_measure(measure)
    eigenvalues = np.linalg.eigvalsh(toeplitz_moment_matrix(truth_moments(measure), MAX_RAYS))
    return float(eigenvalues[-measure.angles.size])


def training_batch_loss(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    clean: torch.Tensor,
    scales: torch.Tensor,
    generator: torch.Generator,
) -> float:
    device = clean.device
    indices = torch.randint(0, clean.shape[0], (BATCH_SIZE,), generator=generator, device=device)
    scale_indices = torch.randint(
        0, len(NOISE_SCALES), (BATCH_SIZE,), generator=generator, device=device
    )
    sigma = scales[scale_indices, None]
    noise = torch.randn((BATCH_SIZE, 2), generator=generator, device=device)
    normalized_noisy = clean[indices] / sigma + noise
    prediction = model(normalized_noisy, sigma)
    loss = torch.mean((prediction + noise) ** 2)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def plateau_step(validation_trace: pd.DataFrame) -> int | None:
    """Return the pre-declared first plateau step for one model."""

    grouped = (
        validation_trace.groupby("updates", as_index=False)["score_rms_to_population"]
        .mean()
        .sort_values("updates")
        .reset_index(drop=True)
    )
    values = grouped["score_rms_to_population"].to_numpy(float)
    steps = grouped["updates"].to_numpy(int)
    for index in range(PLATEAU_WINDOW, len(grouped)):
        if steps[index] < MINIMUM_SELECTION_UPDATES:
            continue
        reference = float(np.min(values[: index - PLATEAU_WINDOW + 1]))
        recent = float(np.min(values[index - PLATEAU_WINDOW + 1 : index + 1]))
        improvement = (reference - recent) / max(reference, np.finfo(float).tiny)
        if improvement < PLATEAU_RELATIVE_IMPROVEMENT:
            return int(steps[index])
    return None


def mean_confidence_interval(
    values: Iterable[float], confidence: float = 0.95
) -> tuple[float, float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return math.nan, math.nan, math.nan
    mean = float(np.mean(array))
    if array.size == 1:
        return mean, mean, mean
    half = float(
        t.ppf(0.5 + confidence / 2.0, array.size - 1)
        * np.std(array, ddof=1)
        / math.sqrt(array.size)
    )
    return mean, mean - half, mean + half


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    if trials <= 0:
        return math.nan, math.nan
    z = float(norm.ppf(0.5 + confidence / 2.0))
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return center - half, center + half


def csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(csv_text(frame), encoding="utf-8", newline="")


def frame_equal_file(frame: pd.DataFrame, path: Path) -> None:
    pd.testing.assert_frame_equal(
        pd.read_csv(path),
        frame,
        check_dtype=False,
        check_exact=False,
        rtol=1e-11,
        atol=1e-12,
    )


def environment_record(device: torch.device) -> dict[str, object]:
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else ""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
        "gpu_name": gpu_name,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

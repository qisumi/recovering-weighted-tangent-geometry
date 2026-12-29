"""Weak calibration and spherical harmonic inversion for finite ray cones."""

from __future__ import annotations

import argparse
import itertools
import math
import random
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss, legval
from scipy.linalg import qr
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr, pbdv, sph_harm
from torch import nn

if TYPE_CHECKING:
    import pandas as pd

if __package__:
    from .paths import RUNS
else:
    from paths import RUNS


ROWS_PATH = RUNS / "single_scale_joint_recovery.csv"
PILOT_PATH = RUNS / "single_scale_joint_recovery_pilot.csv"

AMBIENT_DIMENSIONS = (2, 3, 5)
CALIBRATION_TRIALS = 20
CALIBRATION_NOISE_LEVELS = (0.0, 0.003, 0.01, 0.03)
CALIBRATION_BANDWIDTH = 0.75
CALIBRATION_TEST_MULTIPLIER = 3

SHELL_RADIUS = 2.0
SHELL_TRIALS = 20
SHELL_MAX_RAYS = 3
SHELL_POLAR_ORDER = 24
SHELL_AZIMUTH_COUNT = 56
SHELL_PATH_ORDER = 24
SHELL_MULTIPLIER_ORDER = 96

NOISE_SCALES = (0.12, 0.18, 0.25)
EVALUATION_SIGMA = 0.18
RADIAL_LENGTH = 4.0
DATASET_SIZE = 50_000
TRAINING_STEPS = 8_000
TRAINING_SEEDS = 5
BATCH_SIZE = 1_024
LEARNING_RATE = 1.0e-3
NETWORK_WIDTH = 192
RESIDUAL_BLOCKS = 4


ArrayScore = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class RayCone:
    center: np.ndarray
    directions: np.ndarray
    weights: np.ndarray


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def ray_kernel(argument: np.ndarray) -> np.ndarray:
    """Return K_{1,1}(a)=integral_0^inf exp(-r^2/2+ar) dr."""

    argument = np.asarray(argument, dtype=float)
    return math.sqrt(2.0 * math.pi) * np.exp(0.5 * argument**2) * ndtr(argument)


def ray_kernel_prime(argument: np.ndarray) -> np.ndarray:
    argument = np.asarray(argument, dtype=float)
    return argument * ray_kernel(argument) + 1.0


def conic_score(
    points: np.ndarray,
    center: np.ndarray,
    directions: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Dimensionless score of an infinite unit-density positive ray cone."""

    points = np.asarray(points, dtype=float)
    centered = points - np.asarray(center, dtype=float)
    directions = normalize_rows(directions)
    weights = np.asarray(weights, dtype=float)
    arguments = centered @ directions.T
    kernel_values = ray_kernel(arguments)
    denominator = kernel_values @ weights
    numerator = (ray_kernel_prime(arguments) * weights) @ directions
    return -centered + numerator / denominator[:, None]


def random_ray_cone(dimension: int, ray_count: int, seed: int) -> RayCone:
    rng = np.random.default_rng(seed)
    for _ in range(10_000):
        directions = normalize_rows(rng.normal(size=(ray_count, dimension)))
        gram = np.clip(directions @ directions.T, -1.0, 1.0)
        angles = np.arccos(gram[np.triu_indices(ray_count, 1)])
        if angles.size == 0 or float(np.min(angles)) > 0.70:
            break
    else:
        raise RuntimeError("failed to draw a separated ray configuration")
    raw_weights = rng.uniform(0.4, 1.0, size=ray_count)
    weights = raw_weights / raw_weights.sum()
    center = rng.normal(scale=0.35, size=dimension)
    return RayCone(center=center, directions=directions, weights=weights)


def gauss_hermite_rule(
    dimension: int,
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for expectation under a standard normal law."""

    nodes_1d, weights_1d = hermgauss(order)
    node_mesh = np.meshgrid(*([nodes_1d] * dimension), indexing="ij")
    nodes = math.sqrt(2.0) * np.stack([entry.ravel() for entry in node_mesh], axis=1)
    weight_mesh = np.meshgrid(*([weights_1d] * dimension), indexing="ij")
    weights = np.prod(np.stack(weight_mesh, axis=-1), axis=-1).ravel()
    weights /= math.pi ** (dimension / 2.0)
    return nodes, weights


def calibration_test_centers(dimension: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = CALIBRATION_TEST_MULTIPLIER * (dimension + 1)
    centers = rng.normal(size=(count, dimension))
    radii = rng.uniform(0.45, 1.65, size=count)
    return normalize_rows(centers) * radii[:, None]


def calibration_quadrature_order(dimension: int) -> int:
    """Use enough tensor-product nodes to make weak-form bias negligible."""

    return {2: 15, 3: 13, 5: 8}.get(dimension, 8)


def smooth_score_perturbation(
    points: np.ndarray,
    dimension: int,
    amplitude: float,
    seed: int,
) -> np.ndarray:
    """A deterministic smooth perturbation with declared RMS amplitude."""

    if amplitude == 0.0:
        return np.zeros_like(points)
    rng = np.random.default_rng(seed)
    feature_count = 12
    frequencies = rng.normal(scale=0.8, size=(feature_count, dimension))
    phases = rng.uniform(0.0, 2.0 * math.pi, size=feature_count)
    coefficients = rng.normal(size=(feature_count, dimension))
    values = np.sin(points @ frequencies.T + phases) @ coefficients
    rms = float(np.sqrt(np.mean(values**2)))
    return amplitude * values / rms


def weak_calibration(
    score_function: ArrayScore,
    dimension: int,
    test_centers: np.ndarray,
    bandwidth: float = CALIBRATION_BANDWIDTH,
    quadrature_order: int | None = None,
) -> tuple[np.ndarray, float]:
    """Recover [center, d] from weak Gaussian tests of the score identity."""

    order = (
        calibration_quadrature_order(dimension) if quadrature_order is None else quadrature_order
    )
    standard_nodes, quadrature_weights = gauss_hermite_rule(dimension, order)
    rows: list[np.ndarray] = []
    responses: list[float] = []
    for test_center in np.asarray(test_centers, dtype=float):
        points = test_center + bandwidth * standard_nodes
        score = np.asarray(score_function(points), dtype=float)
        if score.shape != points.shape:
            raise ValueError("score function returned an invalid shape")
        mean_score = quadrature_weights @ score
        response_values = (
            np.sum((points - test_center) * score, axis=1) / bandwidth**2
            + np.sum(score**2, axis=1)
            + np.sum(points * score, axis=1)
            + dimension
        )
        rows.append(np.concatenate((mean_score, np.ones(1))))
        responses.append(float(quadrature_weights @ response_values))
    design = np.stack(rows)
    response = np.asarray(responses)
    singular_values = np.linalg.svd(design, compute_uv=False)
    estimate = np.linalg.lstsq(design, response, rcond=None)[0]
    return estimate, float(singular_values[-1])


def calibration_rows(pilot: bool) -> list[dict[str, object]]:
    trials = 2 if pilot else CALIBRATION_TRIALS
    rows: list[dict[str, object]] = []
    for dimension in AMBIENT_DIMENSIONS:
        ray_count = min(dimension + 2, 6)
        for trial in range(trials):
            seed = 10_000 * dimension + trial
            cone = random_ray_cone(dimension, ray_count, seed)
            tests = calibration_test_centers(dimension, seed + 1_003)
            for amplitude in CALIBRATION_NOISE_LEVELS:

                def queried_score(
                    points: np.ndarray,
                    cone: RayCone = cone,
                    amplitude: float = amplitude,
                    seed: int = seed,
                    dimension: int = dimension,
                ) -> np.ndarray:
                    return conic_score(
                        points,
                        cone.center,
                        cone.directions,
                        cone.weights,
                    ) + smooth_score_perturbation(
                        points,
                        dimension,
                        amplitude,
                        seed + 7_919,
                    )

                estimate, smallest_singular = weak_calibration(queried_score, dimension, tests)
                rows.append(
                    {
                        "experiment": "weak_calibration",
                        "source": "exact_cone" if amplitude == 0.0 else "perturbed_cone",
                        "dimension": dimension,
                        "seed": seed,
                        "score_noise_rms": amplitude,
                        "center_error_normalized": float(
                            np.linalg.norm(estimate[:-1] - cone.center)
                        ),
                        "dimension_error": float(abs(estimate[-1] - 1.0)),
                        "estimated_dimension": float(estimate[-1]),
                        "design_smallest_singular": smallest_singular,
                        "ray_count_true": ray_count,
                        "ray_count_estimated": np.nan,
                        "direction_error_degrees": np.nan,
                        "weight_error_max": np.nan,
                        "geometry_success": np.nan,
                        "training_steps": 0,
                        "training_loss": np.nan,
                    }
                )
    return rows


def spherical_harmonic(
    degree: int,
    order: int,
    polar: np.ndarray,
    azimuth: np.ndarray,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        return sph_harm(order, degree, azimuth, polar)


def shell_tangential_score(
    score_function: ArrayScore,
    center: np.ndarray,
    radius: float,
    omega: np.ndarray,
) -> np.ndarray:
    score = score_function(center[None, :] + radius * omega)
    radial = np.sum(score * omega, axis=1, keepdims=True)
    return radius * (score - radial * omega)


def spherical_kernel(arguments: np.ndarray, homogeneity: float) -> np.ndarray:
    """Radial integral up to a common factor, which cancels in multiplier ratios."""
    if not np.isfinite(homogeneity) or homogeneity <= 0:
        raise ValueError("homogeneity must be finite and positive")
    if homogeneity == 1.0:
        return ray_kernel(arguments)
    if homogeneity < 20:
        return np.exp(arguments**2 / 4) * pbdv(-homogeneity, -arguments)[0]

    # Center the log integrand at the zero-tilt mode to avoid large gamma factors.
    from scipy.integrate import quad_vec

    mode = math.sqrt(homogeneity - 1)
    tilt = float(np.max(arguments))

    def integrand(t):
        if t <= -mode:
            return np.zeros_like(arguments)
        log_weight = (homogeneity - 1) * math.log1p(t / mode) - mode * t - t * t / 2
        return np.exp(log_weight + (arguments - tilt) * mode + arguments * t)

    left = quad_vec(integrand, -mode, 0, points=[-min(mode, 12 + abs(tilt))])[0]
    return left + quad_vec(integrand, 0, np.inf)[0]


def reconstruct_spherical_moments(
    score_function: ArrayScore,
    center: np.ndarray,
    radius: float,
    maximum_degree: int,
    homogeneity: float = 1.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[tuple[int, int], complex],
]:
    """Integrate a three-dimensional shell score and deconvolve harmonics."""

    if not np.isfinite(homogeneity) or homogeneity <= 0:
        raise ValueError("homogeneity must be finite and positive")
    cosine_nodes, polar_weights = leggauss(SHELL_POLAR_ORDER)
    polar_nodes = np.arccos(cosine_nodes)
    azimuth_nodes = 2.0 * math.pi * np.arange(SHELL_AZIMUTH_COUNT)
    azimuth_nodes /= SHELL_AZIMUTH_COUNT
    polar_grid, azimuth_grid = np.meshgrid(polar_nodes, azimuth_nodes, indexing="ij")
    polar = polar_grid.ravel()
    azimuth = azimuth_grid.ravel()
    quadrature_weights = np.repeat(polar_weights, SHELL_AZIMUTH_COUNT) * (
        2.0 * math.pi / SHELL_AZIMUTH_COUNT
    )

    path_nodes, path_weights = leggauss(SHELL_PATH_ORDER)
    log_density = np.empty_like(polar)
    chunk_size = 256
    for start in range(0, polar.size, chunk_size):
        stop = min(start + chunk_size, polar.size)
        target = polar[start:stop, None]
        phi = azimuth[start:stop, None]
        path_polar = 0.5 * target * (path_nodes[None, :] + 1.0)
        scaled_weights = 0.5 * target * path_weights[None, :]
        omega = np.stack(
            (
                np.sin(path_polar) * np.cos(phi),
                np.sin(path_polar) * np.sin(phi),
                np.cos(path_polar) * np.ones_like(phi),
            ),
            axis=-1,
        )
        polar_tangent = np.stack(
            (
                np.cos(path_polar) * np.cos(phi),
                np.cos(path_polar) * np.sin(phi),
                -np.sin(path_polar) * np.ones_like(phi),
            ),
            axis=-1,
        )
        flat_omega = omega.reshape(-1, 3)
        tangential = shell_tangential_score(score_function, center, radius, flat_omega).reshape(
            omega.shape
        )
        integrand = np.sum(tangential * polar_tangent, axis=-1)
        log_density[start:stop] = np.sum(scaled_weights * integrand, axis=1)

    density = np.exp(log_density - np.max(log_density))
    density *= 4.0 * math.pi / float(quadrature_weights @ density)

    multiplier_nodes, multiplier_weights = leggauss(SHELL_MULTIPLIER_ORDER)
    arguments = radius * multiplier_nodes
    kernel_values = spherical_kernel(arguments, homogeneity)
    multiplier_zero = 2.0 * math.pi * float(multiplier_weights @ kernel_values)
    moments: dict[tuple[int, int], complex] = {}
    for degree in range(maximum_degree + 1):
        legendre_values = legval(multiplier_nodes, [0.0] * degree + [1.0])
        multiplier = 2.0 * math.pi * float(multiplier_weights @ (kernel_values * legendre_values))
        for order in range(-degree, degree + 1):
            harmonic = spherical_harmonic(degree, order, polar, azimuth)
            shell_coefficient = np.sum(quadrature_weights * density * np.conjugate(harmonic))
            moments[(degree, order)] = (
                multiplier_zero * shell_coefficient / (4.0 * math.pi * multiplier)
            )
    return polar, azimuth, quadrature_weights, moments


def multiindices(dimension: int, maximum_degree: int) -> list[tuple[int, ...]]:
    indices: list[tuple[int, ...]] = []
    for degree in range(maximum_degree + 1):
        indices.extend(
            index
            for index in itertools.product(range(degree + 1), repeat=dimension)
            if sum(index) == degree
        )
    return indices


def polynomial_moment_from_harmonics(
    multiindex: tuple[int, ...],
    polar: np.ndarray,
    azimuth: np.ndarray,
    quadrature_weights: np.ndarray,
    harmonic_moments: dict[tuple[int, int], complex],
) -> float:
    maximum_degree = sum(multiindex)
    omega = np.column_stack(
        (
            np.sin(polar) * np.cos(azimuth),
            np.sin(polar) * np.sin(azimuth),
            np.cos(polar),
        )
    )
    polynomial_values = np.prod(omega ** np.asarray(multiindex), axis=1)
    value = 0.0j
    for degree in range(maximum_degree + 1):
        for order in range(-degree, degree + 1):
            harmonic = spherical_harmonic(degree, order, polar, azimuth)
            coefficient = np.sum(quadrature_weights * polynomial_values * np.conjugate(harmonic))
            value += coefficient * np.conjugate(harmonic_moments[(degree, order)])
    return float(value.real)


def joint_eigenvectors(matrices: list[np.ndarray]) -> np.ndarray:
    """Resolve coincident projections using the three coordinate operators."""
    candidates = (
        np.array([0.314159, -0.271828, 0.577216]),
        *np.eye(3),
        np.array([1, 1, 1]),
        np.array([1, 1, -1]),
        np.array([1, -1, 1]),
        np.array([-1, 1, 1]),
    )
    pairs = np.triu_indices(len(matrices[0]), k=1)
    best = None
    best_key = None
    for index, vector in enumerate(candidates):
        combined = sum(a * matrix for a, matrix in zip(vector, matrices))
        try:
            values, vectors = np.linalg.eig(combined)
        except np.linalg.LinAlgError:
            continue
        # Compare gaps per unit projection length without rescaling the pencil.
        gaps = np.abs(values[pairs[0]] - values[pairs[1]])
        gap = gaps.min(initial=np.inf) / np.linalg.norm(vector)
        residual = 0.0
        for matrix in matrices:
            image = matrix @ vectors
            # eig returns unit columns. Each coordinate eigenvalue must be real.
            coordinates = np.sum(vectors.conj() * image, axis=0).real
            errors = np.linalg.norm(image - vectors * coordinates, axis=0)
            residual = max(residual, errors.max())
        consistent = residual <= 1e-8
        if index == 0 and gap > 1e-6 and consistent:
            return vectors
        key = (1, gap, -residual) if consistent else (0, -residual, gap)
        if best_key is None or key > best_key:
            best_key, best = key, vectors
    if best is None:
        raise np.linalg.LinAlgError("no converged projection of the moment pencil")
    return best


def recover_three_dimensional_rays(
    score_function: ArrayScore,
    center: np.ndarray,
    maximum_rays: int,
    homogeneity: float = 1.0,
    rank_diagnostics: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover a finite S^2 measure by a multivariate moment pencil."""

    maximum_degree = 2 * maximum_rays - 1
    polar, azimuth, quadrature_weights, harmonic_moments = reconstruct_spherical_moments(
        score_function,
        np.asarray(center, dtype=float),
        SHELL_RADIUS,
        maximum_degree,
        homogeneity,
    )
    cache: dict[tuple[int, ...], float] = {}

    def moment(index: tuple[int, ...]) -> float:
        if index not in cache:
            cache[index] = polynomial_moment_from_harmonics(
                index,
                polar,
                azimuth,
                quadrature_weights,
                harmonic_moments,
            )
        return cache[index]

    basis = multiindices(3, maximum_rays - 1)
    size = len(basis)
    matrix = np.empty((size, size), dtype=float)
    for row, first in enumerate(basis):
        for column, second in enumerate(basis):
            matrix[row, column] = moment(tuple(a + b for a, b in zip(first, second)))
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    numerical_floor = max(1.0e-8, 1.0e-7 * float(eigenvalues[-1]))
    ray_count = int(np.sum(eigenvalues > numerical_floor))
    if rank_diagnostics is not None:
        rank_diagnostics.update(rank=ray_count, threshold=numerical_floor, eigenvalues=eigenvalues)
    if ray_count < 1 or ray_count > maximum_rays:
        raise np.linalg.LinAlgError("moment matrix has an invalid rank")

    _, _, pivots = qr(matrix, pivoting=True, mode="economic")
    selected_indices = pivots[:ray_count]
    selected_basis = [basis[index] for index in selected_indices]
    core = matrix[np.ix_(selected_indices, selected_indices)]
    multiplication_matrices: list[np.ndarray] = []
    for coordinate in range(3):
        shifted = np.empty((ray_count, ray_count), dtype=float)
        for row, first in enumerate(selected_basis):
            for column, second in enumerate(selected_basis):
                index = [a + b for a, b in zip(first, second)]
                index[coordinate] += 1
                shifted[row, column] = moment(tuple(index))
        multiplication_matrices.append(np.linalg.solve(core, shifted))

    eigenvectors = joint_eigenvectors(multiplication_matrices)
    directions = np.empty((ray_count, 3), dtype=float)
    for ray in range(ray_count):
        eigenvector = eigenvectors[:, ray]
        denominator = np.vdot(eigenvector, eigenvector)
        for coordinate, multiplication in enumerate(multiplication_matrices):
            directions[ray, coordinate] = float(
                np.real(np.vdot(eigenvector, multiplication @ eigenvector) / denominator)
            )
    directions = normalize_rows(directions)

    evaluation = np.stack(
        [np.prod(directions ** np.asarray(index), axis=1) for index in selected_basis]
    )
    target = np.asarray([moment(index) for index in selected_basis])
    weights = np.linalg.solve(evaluation, target)
    weights = np.maximum(weights, 0.0)
    weights /= weights.sum()
    return directions, weights, eigenvalues


def match_spherical_recovery(
    true_directions: np.ndarray,
    true_weights: np.ndarray,
    estimated_directions: np.ndarray,
    estimated_weights: np.ndarray,
) -> tuple[float, float]:
    cosine = np.clip(true_directions @ estimated_directions.T, -1.0, 1.0)
    angular_cost = np.arccos(cosine)
    rows, columns = linear_sum_assignment(angular_cost)
    angle_error = float(np.max(angular_cost[rows, columns]))
    weight_error = float(np.max(np.abs(true_weights[rows] - estimated_weights[columns])))
    return angle_error, weight_error


def shell_recovery_rows(pilot: bool) -> list[dict[str, object]]:
    trials = 2 if pilot else SHELL_TRIALS
    rows: list[dict[str, object]] = []
    for trial in range(trials):
        ray_count = 2 + trial % 2
        seed = 70_000 + trial
        cone = random_ray_cone(3, ray_count, seed)

        def score_function(points: np.ndarray, cone: RayCone = cone) -> np.ndarray:
            return conic_score(points, cone.center, cone.directions, cone.weights)

        directions, weights, _ = recover_three_dimensional_rays(
            score_function, cone.center, SHELL_MAX_RAYS
        )
        angle_error, weight_error = match_spherical_recovery(
            cone.directions, cone.weights, directions, weights
        )
        rows.append(
            {
                "experiment": "spherical_recovery",
                "source": "exact_cone",
                "dimension": 3,
                "seed": seed,
                "score_noise_rms": 0.0,
                "center_error_normalized": 0.0,
                "dimension_error": 0.0,
                "estimated_dimension": 1.0,
                "design_smallest_singular": np.nan,
                "ray_count_true": ray_count,
                "ray_count_estimated": directions.shape[0],
                "direction_error_degrees": math.degrees(angle_error),
                "weight_error_max": weight_error,
                "geometry_success": bool(
                    directions.shape[0] == ray_count
                    and angle_error <= math.radians(0.1)
                    and weight_error <= 1.0e-3
                ),
                "training_steps": 0,
                "training_loss": np.nan,
            }
        )
    return rows


class ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.activation = nn.SiLU()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        residual = self.second(self.activation(self.first(hidden)))
        return (hidden + residual) / math.sqrt(2.0)


class ScoreMLP(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.input = nn.Linear(dimension + 1, NETWORK_WIDTH)
        self.blocks = nn.ModuleList(ResidualBlock(NETWORK_WIDTH) for _ in range(RESIDUAL_BLOCKS))
        self.output = nn.Linear(NETWORK_WIDTH, dimension)
        self.activation = nn.SiLU()

    def forward(
        self,
        normalized_noisy: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        log_scale = torch.log2(sigma / EVALUATION_SIGMA)
        hidden = self.activation(self.input(torch.cat((normalized_noisy, log_scale), dim=1)))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.activation(hidden))


def learned_cone() -> RayCone:
    directions = normalize_rows(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [-0.35, 0.90, 0.25],
                [-0.42, -0.36, 0.83],
            ]
        )
    )
    return RayCone(
        center=np.array([0.18, -0.12, 0.10]),
        directions=directions,
        weights=np.array([0.25, 0.35, 0.40]),
    )


def sample_finite_rays(cone: RayCone, size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    branches = rng.choice(cone.directions.shape[0], size=size, p=cone.weights)
    radii = rng.uniform(0.0, RADIAL_LENGTH, size=size)
    return cone.center + radii[:, None] * cone.directions[branches]


def train_score_model(
    seed: int,
    steps: int,
    device: torch.device,
) -> tuple[ScoreMLP, float]:
    seed_everything(seed)
    cone = learned_cone()
    data = sample_finite_rays(cone, DATASET_SIZE, seed + 101)
    clean = torch.as_tensor(data, dtype=torch.float32, device=device)
    model = ScoreMLP(3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1.0e-6)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 7_919)
    scales = torch.tensor(NOISE_SCALES, dtype=torch.float32, device=device)
    smoothed_loss = math.nan
    model.train()
    for step in range(steps):
        indices = torch.randint(
            0,
            clean.shape[0],
            (BATCH_SIZE,),
            generator=generator,
            device=device,
        )
        scale_indices = torch.randint(
            0,
            len(NOISE_SCALES),
            (BATCH_SIZE,),
            generator=generator,
            device=device,
        )
        sigma = scales[scale_indices, None]
        noise = torch.randn((BATCH_SIZE, 3), generator=generator, device=device)
        normalized_noisy = clean[indices] / sigma + noise
        prediction = model(normalized_noisy, sigma)
        loss = torch.mean((prediction + noise) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step >= steps - min(100, steps):
            value = float(loss.detach().cpu())
            smoothed_loss = (
                value if not math.isfinite(smoothed_loss) else 0.95 * smoothed_loss + 0.05 * value
            )
    model.eval()
    return model, smoothed_loss


def learned_score_function(
    model: ScoreMLP,
    sigma: float,
) -> ArrayScore:
    device = next(model.parameters()).device

    def evaluate(points: np.ndarray) -> np.ndarray:
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, points.shape[0], 4_096):
                batch = torch.as_tensor(
                    points[start : start + 4_096],
                    dtype=torch.float32,
                    device=device,
                )
                scale = torch.full(
                    (batch.shape[0], 1),
                    sigma,
                    dtype=torch.float32,
                    device=device,
                )
                outputs.append(model(batch, scale).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    return evaluate


def learned_calibration_rows(
    pilot: bool,
    requested_device: str,
    requested_steps: int | None,
    requested_seeds: int | None,
) -> list[dict[str, object]]:
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    steps = requested_steps or (400 if pilot else TRAINING_STEPS)
    seed_count = requested_seeds or (1 if pilot else TRAINING_SEEDS)
    cone = learned_cone()
    tests = calibration_test_centers(3, 91_003)
    true_center = cone.center / EVALUATION_SIGMA
    rows: list[dict[str, object]] = []
    for seed_index in range(seed_count):
        seed = 900_000 + seed_index
        model, final_loss = train_score_model(seed, steps, device)
        score_function = learned_score_function(model, EVALUATION_SIGMA)
        estimate, smallest_singular = weak_calibration(score_function, 3, tests)
        rows.append(
            {
                "experiment": "weak_calibration",
                "source": "learned_score",
                "dimension": 3,
                "seed": seed,
                "score_noise_rms": np.nan,
                "center_error_normalized": float(np.linalg.norm(estimate[:-1] - true_center)),
                "dimension_error": float(abs(estimate[-1] - 1.0)),
                "estimated_dimension": float(estimate[-1]),
                "design_smallest_singular": smallest_singular,
                "ray_count_true": cone.directions.shape[0],
                "ray_count_estimated": np.nan,
                "direction_error_degrees": np.nan,
                "weight_error_max": np.nan,
                "geometry_success": np.nan,
                "training_steps": steps,
                "training_loss": final_loss,
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def build_rows(
    pilot: bool,
    requested_device: str,
    requested_steps: int | None,
    requested_seeds: int | None,
) -> pd.DataFrame:
    import pandas as pd

    rows = calibration_rows(pilot)
    rows.extend(shell_recovery_rows(pilot))
    rows.extend(learned_calibration_rows(pilot, requested_device, requested_steps, requested_seeds))
    return pd.DataFrame(rows)


def write_outputs(frame: pd.DataFrame, path: Path) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, help="Training steps per model")
    parser.add_argument("--seeds", type=int, help="Number of training seeds")
    parser.add_argument("--pilot", action="store_true", help="Run a smaller calibration experiment")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.seeds is not None and args.seeds < 1:
        parser.error("--seeds must be positive")
    frame = build_rows(args.pilot, args.device, args.steps, args.seeds)
    target = PILOT_PATH if args.pilot else ROWS_PATH
    write_outputs(frame, target)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()

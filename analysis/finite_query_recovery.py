"""Finite-query recovery of planar branching geometry from one score shell."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, nnls

if __package__:
    from .paths import RUNS, compare_csv
else:
    from paths import RUNS, compare_csv


if __package__:
    from .shell_hessian_feasibility import (
        RayMeasure,
        fourier_coefficients,
        kernel_multiplier,
        reconstruct_density_from_log_gradient,
        regular_rays,
        shell_density_and_log_gradient,
    )
else:
    from shell_hessian_feasibility import (
        RayMeasure,
        fourier_coefficients,
        kernel_multiplier,
        reconstruct_density_from_log_gradient,
        regular_rays,
        shell_density_and_log_gradient,
    )


SWEEP_PATH = RUNS / "finite_query_sweep.csv"
CERTIFICATE_SWEEP_PATH = RUNS / "certificate_execution_sweep.csv"

MAX_RAYS = 4
RADII = (2.0, 3.0, 4.0)
QUERY_COUNTS = (12, 16, 24, 32, 48, 64)
NOISE_STDS = (0.0, 1e-3, 1e-2, 5e-2)
SEEDS = tuple(range(12))
MULTIPLIER_GRID_SIZE = 16_384
SEPARATIONS_DEGREES = (10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0)
MINIMUM_WEIGHTS = (0.02, 0.05, 0.10, 0.25)
CENTER_OFFSET_NORMS = (0.0, 0.025, 0.05, 0.10, 0.20, 0.40, 0.80)
CENTER_OFFSET_ANGLES = tuple(2.0 * math.pi * np.arange(8) / 8.0)
CERTIFICATE_ERROR_BOUNDS = (1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 1e-3, 1e-2)
CERTIFICATE_SEEDS = tuple(range(12))


@dataclass(frozen=True)
class RecoveryResult:
    ray_count: int
    angles: np.ndarray
    weights: np.ndarray
    eigenvalues: np.ndarray
    moments: np.ndarray


@dataclass(frozen=True)
class JunctionCase:
    name: str
    measure: RayMeasure
    family: str = "baseline"
    pattern: str = "baseline"


@dataclass(frozen=True)
class DeclaredGeometryClass:
    """Geometry information fixed before a field is inspected."""

    minimum_branch_weight: float
    minimum_angle_separation: float
    maximum_angle_error: float
    maximum_weight_error: float


@dataclass(frozen=True)
class GeometryCertificate:
    """Stagewise certificate; a false field never becomes a positive report."""

    recovery: RecoveryResult | None
    count_certified: bool
    direction_certified: bool
    weight_certified: bool
    angle_error_bound: float | None
    weight_error_bound: float | None
    abstained_at: str | None
    effective_moment_error: float
    minimum_signal_gap: float | None


def junction_cases() -> tuple[JunctionCase, ...]:
    return (
        JunctionCase("regular_3", regular_rays(3, rotation=0.17)),
        JunctionCase("regular_4", regular_rays(4, rotation=0.11)),
        JunctionCase(
            "unequal_3",
            RayMeasure(
                angles=np.array([0.13, 1.28, 3.91]),
                weights=np.array([0.20, 0.30, 0.50]),
            ),
        ),
        JunctionCase(
            "unequal_4",
            RayMeasure(
                angles=np.array([0.08, 0.88, 2.93, 5.12]),
                weights=np.array([0.10, 0.20, 0.30, 0.40]),
            ),
        ),
    )


def certificate_cases() -> tuple[JunctionCase, ...]:
    """Cases inside the declared 80-degree, 0.1-minimum-weight class."""

    return (
        JunctionCase("certificate_regular_3", regular_rays(3, rotation=0.17)),
        JunctionCase("certificate_regular_4", regular_rays(4, rotation=0.11)),
        JunctionCase(
            "certificate_unequal_3",
            RayMeasure(
                angles=np.array([0.20, 2.00, 4.20]),
                weights=np.array([0.10, 0.35, 0.55]),
            ),
        ),
        JunctionCase(
            "certificate_unequal_4",
            RayMeasure(
                angles=np.array([0.05, 1.50, 3.00, 4.65]),
                weights=np.array([0.10, 0.20, 0.30, 0.40]),
            ),
        ),
    )


def conditioning_cases() -> tuple[JunctionCase, ...]:
    """Hard four-ray cases jointly varying separation and minimum weight."""

    cases = list(junction_cases())
    for separation_degrees in SEPARATIONS_DEGREES:
        separation = math.radians(separation_degrees)
        for minimum_weight in MINIMUM_WEIGHTS:
            other_weight = (1.0 - minimum_weight) / 3.0
            cases.extend(
                (
                    JunctionCase(
                        name=(
                            f"isolated_pair_sep_{separation_degrees:g}_weight_{minimum_weight:g}"
                        ),
                        measure=RayMeasure(
                            angles=np.array([0.0, separation, math.pi, 1.5 * math.pi]),
                            weights=np.array(
                                [
                                    minimum_weight,
                                    other_weight,
                                    other_weight,
                                    other_weight,
                                ]
                            ),
                        ),
                        family="joint_conditioning",
                        pattern="isolated_pair",
                    ),
                    JunctionCase(
                        name=(f"clustered_sep_{separation_degrees:g}_weight_{minimum_weight:g}"),
                        measure=RayMeasure(
                            angles=separation * np.arange(4, dtype=float),
                            weights=np.array(
                                [
                                    other_weight,
                                    minimum_weight,
                                    other_weight,
                                    other_weight,
                                ]
                            ),
                        ),
                        family="joint_conditioning",
                        pattern="clustered",
                    ),
                )
            )
    return tuple(cases)


def canonical_measure(measure: RayMeasure) -> RayMeasure:
    angles = np.mod(np.asarray(measure.angles, dtype=float), 2.0 * math.pi)
    weights = np.asarray(measure.weights, dtype=float)
    if angles.ndim != 1 or weights.ndim != 1 or angles.size != weights.size:
        raise ValueError("angles and weights must be one-dimensional and aligned")
    if angles.size < 1 or np.any(weights <= 0.0):
        raise ValueError("ray measures require positive weights")
    order = np.argsort(angles)
    return RayMeasure(
        angles=angles[order],
        weights=weights[order] / weights.sum(),
    )


def circular_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    difference = np.abs(first - second)
    return np.minimum(difference, 2.0 * math.pi - difference)


def minimum_separation(angles: np.ndarray) -> float:
    ordered = np.sort(np.mod(angles, 2.0 * math.pi))
    gaps = np.diff(np.r_[ordered, ordered[0] + 2.0 * math.pi])
    return float(np.min(gaps))


@cache
def exact_multiplier(radius: float, mode: int) -> complex:
    phi = 2.0 * math.pi * np.arange(MULTIPLIER_GRID_SIZE, dtype=float) / MULTIPLIER_GRID_SIZE
    return kernel_multiplier(radius, mode, phi)


def estimate_angular_moments(
    tangential_log_gradient: np.ndarray,
    radius: float,
    max_rays: int,
) -> np.ndarray:
    """Estimate moments m_k, k=0,...,max_rays, from uniform score queries."""

    density = reconstruct_density_from_log_gradient(tangential_log_gradient)
    density_hat = fourier_coefficients(density)
    moments = np.ones(max_rays + 1, dtype=complex)
    multiplier_zero = exact_multiplier(radius, 0)
    for mode in range(1, max_rays + 1):
        moments[mode] = density_hat[mode] * multiplier_zero / exact_multiplier(radius, mode)
    return moments


def toeplitz_moment_matrix(moments: np.ndarray, order: int) -> np.ndarray:
    matrix = np.empty((order + 1, order + 1), dtype=complex)
    for row in range(order + 1):
        for column in range(order + 1):
            difference = row - column
            matrix[row, column] = (
                moments[difference] if difference >= 0 else np.conjugate(moments[-difference])
            )
    return 0.5 * (matrix + matrix.conjugate().T)


def eigengap_rank(eigenvalues: np.ndarray, max_rays: int) -> int:
    """Estimate positive Toeplitz rank from the dominant relative eigengap."""

    descending = np.asarray(eigenvalues, dtype=float)[::-1]
    scale = max(float(descending[0]), 1e-12)
    floor = max(
        scale * np.finfo(float).eps * 10.0 * (max_rays + 1),
        1e-15,
    )
    ratios = np.empty(max_rays, dtype=float)
    for index in range(max_rays):
        numerator = max(descending[index], floor)
        denominator = max(abs(descending[index + 1]), floor)
        ratios[index] = numerator / denominator
    return int(np.argmax(ratios) + 1)


def certified_rank(
    eigenvalues: np.ndarray,
    max_rays: int,
    moment_error_bound: float,
    minimum_signal_gap: float,
) -> int | None:
    """Return a perturbation-certified rank, or abstain with ``None``."""

    if moment_error_bound < 0.0:
        raise ValueError("moment_error_bound must be nonnegative")
    if minimum_signal_gap <= 0.0:
        raise ValueError("minimum_signal_gap must be positive")
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    numerical_floor = 20.0 * np.finfo(float).eps * scale * eigenvalues.size
    perturbation = (max_rays + 1) * max(moment_error_bound, numerical_floor)
    if minimum_signal_gap <= 2.0 * perturbation:
        return None
    signal_mask = eigenvalues > perturbation
    ray_count = int(np.sum(signal_mask))
    if ray_count < 1 or ray_count > max_rays:
        return None
    split = eigenvalues.size - ray_count
    if split > 0 and np.max(np.abs(eigenvalues[:split])) > perturbation:
        return None
    return ray_count


def vandermonde_squared_lower_bound(
    max_mode: int,
    ray_count: int,
    minimum_angle_separation: float,
) -> float:
    """Gershgorin lower bound for a unit-circle Vandermonde matrix."""

    if max_mode < 0 or ray_count < 1:
        raise ValueError("max_mode and ray_count must be nonnegative/positive")
    if not 0.0 < minimum_angle_separation <= math.pi:
        raise ValueError("minimum_angle_separation must lie in (0, pi]")
    off_diagonal_bound = 1.0 / math.sin(minimum_angle_separation / 2.0)
    return (max_mode + 1.0) - (ray_count - 1.0) * off_diagonal_bound


def normalized_leading_coefficient_lower_bound(ray_count: int) -> float:
    """Uniform bound for a unit-norm polynomial with unit-circle roots."""

    if ray_count < 1:
        raise ValueError("ray_count must be positive")
    return 1.0 / math.sqrt(math.comb(2 * ray_count, ray_count))


def _smallest_certified_root_radius(
    ray_count: int,
    moment_error_bound: float,
    minimum_rank_order_signal_gap: float,
    minimum_chordal_separation: float,
    maximum_angle_error: float,
) -> float | None:
    """Find the smallest radius satisfying the uniform Rouche inequality."""

    matrix_error = (ray_count + 1.0) * moment_error_bound
    if minimum_rank_order_signal_gap <= matrix_error:
        return None
    coefficient_error = (
        math.sqrt(2.0) * matrix_error / (minimum_rank_order_signal_gap - matrix_error)
    )
    leading_coefficient = normalized_leading_coefficient_lower_bound(ray_count)
    target = math.sqrt(ray_count + 1.0) * coefficient_error / leading_coefficient

    structural_cap = math.nextafter(min(1.0, minimum_chordal_separation / 2.0), 0.0)
    angle_cap = math.sin(maximum_angle_error / 2.0)
    peak = minimum_chordal_separation / (ray_count + (ray_count - 1.0) * minimum_chordal_separation)
    upper = min(structural_cap, angle_cap, peak)
    if upper <= 0.0:
        return None

    def normalized_margin(radius: float) -> float:
        return (
            radius
            * (minimum_chordal_separation - radius) ** (ray_count - 1)
            / (1.0 + radius) ** ray_count
            - target
        )

    if normalized_margin(upper) <= 0.0:
        return None
    lower = 0.0
    for _ in range(96):
        midpoint = 0.5 * (lower + upper)
        if normalized_margin(midpoint) > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    return upper


def recovery_from_moments(
    moments: np.ndarray,
    ray_count: int,
    max_rays: int = MAX_RAYS,
) -> RecoveryResult:
    """Run the numerical root and weight reconstruction for a supplied rank."""

    moments = np.asarray(moments, dtype=complex)
    if moments.ndim != 1 or moments.size < max_rays + 1:
        raise ValueError("moments must contain modes zero through max_rays")
    if not 1 <= ray_count <= max_rays:
        raise ValueError("ray_count must lie between one and max_rays")
    full_matrix = toeplitz_moment_matrix(moments, max_rays)
    eigenvalues = np.linalg.eigvalsh(full_matrix)
    angles = roots_from_moments(moments, ray_count)
    weights = weights_from_moments(moments, angles, max_rays)
    order = np.argsort(angles)
    return RecoveryResult(
        ray_count=ray_count,
        angles=angles[order],
        weights=weights[order],
        eigenvalues=eigenvalues,
        moments=moments,
    )


def certify_moment_recovery(
    moments: np.ndarray,
    moment_error_bound: float,
    declared_class: DeclaredGeometryClass,
    max_rays: int = MAX_RAYS,
) -> GeometryCertificate:
    """Execute count, direction, and weight tests using only declared bounds."""

    if moment_error_bound < 0.0:
        raise ValueError("moment_error_bound must be nonnegative")
    if not 0.0 < declared_class.minimum_branch_weight <= 1.0:
        raise ValueError("minimum_branch_weight must lie in (0, 1]")
    if max_rays * declared_class.minimum_branch_weight > 1.0 + 1e-12:
        raise ValueError("the declared weight floor is infeasible")
    if not 0.0 < declared_class.maximum_angle_error < math.pi:
        raise ValueError("maximum_angle_error must lie in (0, pi)")
    if declared_class.maximum_weight_error <= 0.0:
        raise ValueError("maximum_weight_error must be positive")

    moments = np.asarray(moments, dtype=complex)
    if moments.ndim != 1 or moments.size < max_rays + 1:
        raise ValueError("moments must contain modes zero through max_rays")
    matrix = toeplitz_moment_matrix(moments, max_rays)
    eigenvalues = np.linalg.eigvalsh(matrix)
    numerical_floor = (
        20.0 * np.finfo(float).eps * max(float(np.max(np.abs(eigenvalues))), 1.0) * eigenvalues.size
    )
    effective_error = max(moment_error_bound, numerical_floor)

    uniform_vandermonde_squared = vandermonde_squared_lower_bound(
        max_rays,
        max_rays,
        declared_class.minimum_angle_separation,
    )
    if uniform_vandermonde_squared <= 0.0:
        return GeometryCertificate(
            recovery=None,
            count_certified=False,
            direction_certified=False,
            weight_certified=False,
            angle_error_bound=None,
            weight_error_bound=None,
            abstained_at="class_conditioning",
            effective_moment_error=effective_error,
            minimum_signal_gap=None,
        )
    minimum_signal_gap = declared_class.minimum_branch_weight * uniform_vandermonde_squared
    ray_count = certified_rank(
        eigenvalues,
        max_rays,
        effective_error,
        minimum_signal_gap,
    )
    if ray_count is None:
        return GeometryCertificate(
            recovery=None,
            count_certified=False,
            direction_certified=False,
            weight_certified=False,
            angle_error_bound=None,
            weight_error_bound=None,
            abstained_at="count",
            effective_moment_error=effective_error,
            minimum_signal_gap=minimum_signal_gap,
        )

    try:
        recovery = recovery_from_moments(moments, ray_count, max_rays)
    except (ValueError, np.linalg.LinAlgError):
        return GeometryCertificate(
            recovery=None,
            count_certified=True,
            direction_certified=False,
            weight_certified=False,
            angle_error_bound=None,
            weight_error_bound=None,
            abstained_at="numerical_reconstruction",
            effective_moment_error=effective_error,
            minimum_signal_gap=minimum_signal_gap,
        )

    rank_order_vandermonde_squared = vandermonde_squared_lower_bound(
        ray_count,
        ray_count,
        declared_class.minimum_angle_separation,
    )
    minimum_rank_order_signal_gap = (
        declared_class.minimum_branch_weight * rank_order_vandermonde_squared
    )
    minimum_chordal_separation = 2.0 * math.sin(declared_class.minimum_angle_separation / 2.0)
    root_radius = _smallest_certified_root_radius(
        ray_count,
        effective_error,
        minimum_rank_order_signal_gap,
        minimum_chordal_separation,
        declared_class.maximum_angle_error,
    )
    if root_radius is None:
        return GeometryCertificate(
            recovery=recovery,
            count_certified=True,
            direction_certified=False,
            weight_certified=False,
            angle_error_bound=None,
            weight_error_bound=None,
            abstained_at="direction",
            effective_moment_error=effective_error,
            minimum_signal_gap=minimum_signal_gap,
        )

    angle_error_bound = 2.0 * math.asin(root_radius)
    weight_vandermonde_squared = vandermonde_squared_lower_bound(
        max_rays,
        ray_count,
        declared_class.minimum_angle_separation,
    )
    if weight_vandermonde_squared <= 0.0:
        weight_error_bound = math.inf
    else:
        lipschitz = math.sqrt(ray_count * sum(mode * mode for mode in range(max_rays + 1)))
        denominator = math.sqrt(weight_vandermonde_squared) - lipschitz * angle_error_bound
        if denominator <= 0.0:
            weight_error_bound = math.inf
        else:
            unnormalized_bound = (
                2.0
                * (math.sqrt(max_rays + 1.0) * effective_error + lipschitz * angle_error_bound)
                / denominator
            )
            if unnormalized_bound >= 1.0 / math.sqrt(ray_count):
                weight_error_bound = math.inf
            else:
                weight_error_bound = (
                    (1.0 + math.sqrt(ray_count))
                    * unnormalized_bound
                    / (1.0 - math.sqrt(ray_count) * unnormalized_bound)
                )
    if weight_error_bound > declared_class.maximum_weight_error:
        return GeometryCertificate(
            recovery=recovery,
            count_certified=True,
            direction_certified=True,
            weight_certified=False,
            angle_error_bound=angle_error_bound,
            weight_error_bound=(weight_error_bound if math.isfinite(weight_error_bound) else None),
            abstained_at="weight",
            effective_moment_error=effective_error,
            minimum_signal_gap=minimum_signal_gap,
        )
    return GeometryCertificate(
        recovery=recovery,
        count_certified=True,
        direction_certified=True,
        weight_certified=True,
        angle_error_bound=angle_error_bound,
        weight_error_bound=weight_error_bound,
        abstained_at=None,
        effective_moment_error=effective_error,
        minimum_signal_gap=minimum_signal_gap,
    )


def roots_from_moments(moments: np.ndarray, ray_count: int) -> np.ndarray:
    matrix = toeplitz_moment_matrix(moments, ray_count)
    _, eigenvectors = np.linalg.eigh(matrix)
    coefficients = eigenvectors[:, 0]
    if abs(coefficients[-1]) < 1e-12:
        raise np.linalg.LinAlgError("annihilating polynomial lost leading degree")
    roots = np.roots(coefficients[::-1])
    if roots.size != ray_count or np.any(np.abs(roots) < 1e-12):
        raise np.linalg.LinAlgError("invalid annihilating roots")
    return np.mod(np.angle(roots / np.abs(roots)), 2.0 * math.pi)


def weights_from_moments(
    moments: np.ndarray,
    angles: np.ndarray,
    max_mode: int,
) -> np.ndarray:
    modes = np.arange(max_mode + 1, dtype=float)
    design = np.exp(-1j * modes[:, None] * angles[None, :])
    target = moments[: max_mode + 1]
    real_design = np.vstack((design.real, design.imag))
    real_target = np.concatenate((target.real, target.imag))
    weights, _ = nnls(real_design, real_target)
    if weights.sum() <= 0.0:
        raise np.linalg.LinAlgError("nonnegative weight fit is empty")
    return weights / weights.sum()


def recover_rays(
    tangential_log_gradient: np.ndarray,
    radius: float,
    max_rays: int = MAX_RAYS,
    known_ray_count: int | None = None,
    moment_error_bound: float | None = None,
    minimum_signal_gap: float | None = None,
) -> RecoveryResult:
    moments = estimate_angular_moments(tangential_log_gradient, radius, max_rays)
    full_matrix = toeplitz_moment_matrix(moments, max_rays)
    eigenvalues = np.linalg.eigvalsh(full_matrix)
    if known_ray_count is not None:
        ray_count = known_ray_count
    elif moment_error_bound is not None:
        if minimum_signal_gap is None:
            raise ValueError("certified rank needs a class-level minimum_signal_gap")
        certified = certified_rank(
            eigenvalues,
            max_rays,
            moment_error_bound,
            minimum_signal_gap,
        )
        if certified is None:
            raise np.linalg.LinAlgError("Toeplitz spectrum is not separated from the error budget")
        ray_count = certified
    else:
        ray_count = eigengap_rank(eigenvalues, max_rays)
    angles = roots_from_moments(moments, ray_count)
    weights = weights_from_moments(moments, angles, max_rays)
    order = np.argsort(angles)
    return RecoveryResult(
        ray_count=ray_count,
        angles=angles[order],
        weights=weights[order],
        eigenvalues=eigenvalues,
        moments=moments,
    )


def match_recovery(
    truth: RayMeasure,
    recovery: RecoveryResult,
) -> tuple[float, float]:
    truth = canonical_measure(truth)
    if truth.angles.size != recovery.ray_count:
        return math.inf, math.inf
    cost = circular_distance(truth.angles[:, None], recovery.angles[None, :])
    rows, columns = linear_sum_assignment(cost)
    angle_error = float(np.max(cost[rows, columns]))
    weight_error = float(np.max(np.abs(truth.weights[rows] - recovery.weights[columns])))
    return angle_error, weight_error


def one_trial(
    case: JunctionCase,
    radius: float,
    query_count: int,
    noise_std: float,
    seed: int,
    oracle_count: bool,
    center_offset: np.ndarray | None = None,
    experiment: str = "conditioning",
) -> dict[str, object]:
    measure = canonical_measure(case.measure)
    phi = 2.0 * math.pi * np.arange(query_count, dtype=float) / query_count
    offset = (
        np.zeros(2, dtype=float)
        if center_offset is None
        else np.asarray(center_offset, dtype=float)
    )
    _, gradient = shell_density_and_log_gradient(measure, radius, phi, center_offset=offset)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, size=query_count)
    observed = gradient + noise
    true_moments = np.array(
        [
            np.sum(measure.weights * np.exp(-1j * mode * measure.angles))
            for mode in range(MAX_RAYS + 1)
        ]
    )
    true_matrix = toeplitz_moment_matrix(true_moments, MAX_RAYS)
    true_eigenvalues = np.linalg.eigvalsh(true_matrix)
    true_signal_gap = float(true_eigenvalues[-measure.angles.size])
    modes = np.arange(MAX_RAYS + 1, dtype=float)
    true_vandermonde = np.exp(-1j * modes[:, None] * measure.angles[None, :])
    true_vandermonde_sigma_min_squared = float(
        np.linalg.svd(true_vandermonde, compute_uv=False)[-1] ** 2
    )
    try:
        recovery = recover_rays(
            observed,
            radius,
            known_ray_count=measure.angles.size if oracle_count else None,
        )
        angle_error, weight_error = match_recovery(measure, recovery)
        estimated_count = recovery.ray_count
        moment_error = float(np.max(np.abs(recovery.moments - true_moments)))
        fitted_moments = np.array(
            [
                np.sum(recovery.weights * np.exp(-1j * mode * recovery.angles))
                for mode in range(MAX_RAYS + 1)
            ]
        )
        fitted_moment_residual = float(np.max(np.abs(recovery.moments - fitted_moments)))
        candidate_minimum_separation = minimum_separation(recovery.angles)
        candidate_minimum_weight = float(np.min(recovery.weights))
        signal_index = recovery.eigenvalues.size - recovery.ray_count
        estimated_signal_eigenvalue = float(recovery.eigenvalues[signal_index])
        estimated_null_eigenvalue_abs = (
            float(np.max(np.abs(recovery.eigenvalues[:signal_index]))) if signal_index > 0 else 0.0
        )
        numerical_failure = False
    except (ValueError, np.linalg.LinAlgError):
        angle_error = math.inf
        weight_error = math.inf
        moment_error = math.inf
        fitted_moment_residual = math.inf
        candidate_minimum_separation = math.nan
        candidate_minimum_weight = math.nan
        estimated_signal_eigenvalue = math.nan
        estimated_null_eigenvalue_abs = math.nan
        estimated_count = 0
        numerical_failure = True
    success = (
        estimated_count == measure.angles.size
        and angle_error <= math.radians(5.0)
        and weight_error <= 0.05
    )
    offset_norm = round(float(np.linalg.norm(offset)), 12)
    offset_angle = (
        float(np.mod(math.atan2(offset[1], offset[0]), 2.0 * math.pi)) if offset_norm > 0.0 else 0.0
    )
    return {
        "experiment": experiment,
        "family": case.family,
        "pattern": case.pattern,
        "case": case.name,
        "true_count": int(measure.angles.size),
        "minimum_separation": minimum_separation(measure.angles),
        "minimum_weight": float(np.min(measure.weights)),
        "radius": radius,
        "query_count": query_count,
        "noise_std": noise_std,
        "score_noise_max": float(np.max(np.abs(noise))),
        "seed": seed,
        "oracle_count": oracle_count,
        "center_offset_norm": offset_norm,
        "center_offset_angle": offset_angle,
        "estimated_count": estimated_count,
        "angle_error_radians": angle_error if math.isfinite(angle_error) else None,
        "weight_error_max": weight_error if math.isfinite(weight_error) else None,
        "moment_error_max": moment_error if math.isfinite(moment_error) else None,
        "fitted_moment_residual": (
            fitted_moment_residual if math.isfinite(fitted_moment_residual) else None
        ),
        "candidate_minimum_separation": (
            candidate_minimum_separation if math.isfinite(candidate_minimum_separation) else None
        ),
        "candidate_minimum_weight": (
            candidate_minimum_weight if math.isfinite(candidate_minimum_weight) else None
        ),
        "estimated_signal_eigenvalue": (
            estimated_signal_eigenvalue if math.isfinite(estimated_signal_eigenvalue) else None
        ),
        "estimated_null_eigenvalue_abs": (
            estimated_null_eigenvalue_abs if math.isfinite(estimated_null_eigenvalue_abs) else None
        ),
        "true_vandermonde_sigma_min_squared": (true_vandermonde_sigma_min_squared),
        "true_toeplitz_signal_gap": true_signal_gap,
        "rank_sufficient_ratio": (
            2.0 * (MAX_RAYS + 1) * moment_error / true_signal_gap
            if math.isfinite(moment_error)
            else None
        ),
        "rank_sufficient_condition": (
            2.0 * (MAX_RAYS + 1) * moment_error < true_signal_gap
            if math.isfinite(moment_error)
            else False
        ),
        "success": success,
        "numerical_failure": numerical_failure,
    }


def build_sweep() -> pd.DataFrame:
    rows = []
    for case in conditioning_cases():
        for radius in RADII:
            for query_count in QUERY_COUNTS:
                for noise_std in NOISE_STDS:
                    for seed in SEEDS:
                        for oracle_count in (False, True):
                            rows.append(
                                one_trial(
                                    case,
                                    radius,
                                    query_count,
                                    noise_std,
                                    seed,
                                    oracle_count,
                                )
                            )
    for case in junction_cases():
        for radius in RADII:
            for offset_norm in CENTER_OFFSET_NORMS:
                for offset_angle in CENTER_OFFSET_ANGLES:
                    offset = offset_norm * np.array(
                        [math.cos(offset_angle), math.sin(offset_angle)]
                    )
                    rows.append(
                        one_trial(
                            case=case,
                            radius=radius,
                            query_count=32,
                            noise_std=0.0,
                            seed=0,
                            oracle_count=False,
                            center_offset=offset,
                            experiment="localization",
                        )
                    )
    return pd.DataFrame(rows)


def declared_certificate_class() -> DeclaredGeometryClass:
    return DeclaredGeometryClass(
        minimum_branch_weight=0.10,
        minimum_angle_separation=math.radians(80.0),
        maximum_angle_error=math.radians(5.0),
        maximum_weight_error=0.05,
    )


def build_certificate_sweep() -> pd.DataFrame:
    """Exercise the complete certificate under known bounded moment errors."""

    declared_class = declared_certificate_class()
    rows: list[dict[str, object]] = []
    for case_index, case in enumerate(certificate_cases()):
        measure = canonical_measure(case.measure)
        if minimum_separation(measure.angles) + 1e-12 < (declared_class.minimum_angle_separation):
            raise AssertionError(f"{case.name} violates the declared separation")
        if float(np.min(measure.weights)) + 1e-12 < (declared_class.minimum_branch_weight):
            raise AssertionError(f"{case.name} violates the declared weight floor")
        true_moments = np.array(
            [
                np.sum(measure.weights * np.exp(-1j * mode * measure.angles))
                for mode in range(MAX_RAYS + 1)
            ]
        )
        for error_bound in CERTIFICATE_ERROR_BOUNDS:
            for seed in CERTIFICATE_SEEDS:
                rng = np.random.default_rng(10_000 * case_index + seed)
                phases = rng.uniform(0.0, 2.0 * math.pi, size=MAX_RAYS)
                magnitudes = error_bound * rng.uniform(0.25, 1.0, size=MAX_RAYS)
                estimated_moments = true_moments.copy()
                estimated_moments[1:] += magnitudes * np.exp(1j * phases)
                actual_moment_error = float(np.max(np.abs(estimated_moments - true_moments)))
                if actual_moment_error > error_bound * (1.0 + 1e-12):
                    raise AssertionError("constructed perturbation exceeds its bound")
                certificate = certify_moment_recovery(
                    estimated_moments,
                    error_bound,
                    declared_class,
                )
                if certificate.recovery is None:
                    angle_error = math.inf
                    weight_error = math.inf
                    count_correct = False
                else:
                    angle_error, weight_error = match_recovery(measure, certificate.recovery)
                    count_correct = certificate.recovery.ray_count == measure.angles.size
                direction_report_valid = not certificate.direction_certified or (
                    count_correct
                    and certificate.angle_error_bound is not None
                    and angle_error <= certificate.angle_error_bound + 2e-10
                )
                weight_report_valid = not certificate.weight_certified or (
                    direction_report_valid
                    and certificate.weight_error_bound is not None
                    and weight_error <= certificate.weight_error_bound + 2e-10
                )
                if certificate.count_certified and not count_correct:
                    raise AssertionError("certificate reported an incorrect count")
                if not direction_report_valid:
                    raise AssertionError("direction error exceeded its certificate")
                if not weight_report_valid:
                    raise AssertionError("weight error exceeded its certificate")
                rows.append(
                    {
                        "case": case.name,
                        "true_count": int(measure.angles.size),
                        "seed": seed,
                        "moment_error_bound": error_bound,
                        "actual_moment_error": actual_moment_error,
                        "count_certified": certificate.count_certified,
                        "direction_certified": certificate.direction_certified,
                        "weight_certified": certificate.weight_certified,
                        "abstained_at": certificate.abstained_at or "none",
                        "count_correct": count_correct,
                        "angle_error_degrees": (
                            math.degrees(angle_error) if math.isfinite(angle_error) else None
                        ),
                        "angle_error_bound_degrees": (
                            math.degrees(certificate.angle_error_bound)
                            if certificate.angle_error_bound is not None
                            else None
                        ),
                        "weight_error_max": (weight_error if math.isfinite(weight_error) else None),
                        "weight_error_bound": certificate.weight_error_bound,
                        "direction_report_valid": direction_report_valid,
                        "weight_report_valid": weight_report_valid,
                    }
                )
    return pd.DataFrame(rows)


def aggregate_sweep(frame: pd.DataFrame) -> pd.DataFrame:
    compact = frame.copy()
    compact["count_correct"] = compact["estimated_count"] == compact["true_count"]
    compact["angle_error_degrees"] = np.degrees(compact["angle_error_radians"])
    group_columns = [
        "experiment",
        "family",
        "pattern",
        "case",
        "true_count",
        "minimum_separation",
        "minimum_weight",
        "radius",
        "query_count",
        "noise_std",
        "oracle_count",
        "center_offset_norm",
    ]
    return (
        compact.groupby(group_columns, as_index=False, dropna=False)
        .agg(
            trials=("success", "size"),
            success_rate=("success", "mean"),
            correct_count_rate=("count_correct", "mean"),
            numerical_failure_rate=("numerical_failure", "mean"),
            score_noise_max_p95=("score_noise_max", lambda x: x.quantile(0.95)),
            moment_error_median=("moment_error_max", "median"),
            moment_error_p95=("moment_error_max", lambda x: x.quantile(0.95)),
            fitted_moment_residual_p95=(
                "fitted_moment_residual",
                lambda x: x.quantile(0.95),
            ),
            rank_sufficient_rate=("rank_sufficient_condition", "mean"),
            rank_sufficient_ratio_p95=(
                "rank_sufficient_ratio",
                lambda x: x.quantile(0.95),
            ),
            true_vandermonde_sigma_min_squared=(
                "true_vandermonde_sigma_min_squared",
                "first",
            ),
            true_toeplitz_signal_gap=("true_toeplitz_signal_gap", "first"),
            angle_error_median_degrees=("angle_error_degrees", "median"),
            angle_error_p95_degrees=(
                "angle_error_degrees",
                lambda x: x.quantile(0.95),
            ),
            weight_error_median=("weight_error_max", "median"),
            weight_error_p95=("weight_error_max", lambda x: x.quantile(0.95)),
        )
        .sort_values(group_columns)
        .reset_index(drop=True)
    )


def csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")


def build_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = build_sweep()
    certificate_frame = build_certificate_sweep()
    return aggregate_sweep(frame), certificate_frame


def write_outputs(
    aggregate: pd.DataFrame,
    certificate_frame: pd.DataFrame,
) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    SWEEP_PATH.write_text(csv_text(aggregate), encoding="utf-8", newline="")
    CERTIFICATE_SWEEP_PATH.write_text(csv_text(certificate_frame), encoding="utf-8", newline="")


def check_outputs(
    aggregate: pd.DataFrame,
    certificate_frame: pd.DataFrame,
) -> None:
    compare_csv(SWEEP_PATH, aggregate)
    compare_csv(CERTIFICATE_SWEEP_PATH, certificate_frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = build_outputs()
    if args.check:
        check_outputs(*outputs)
        print("Finite-query CSV files match deterministic regeneration.")
    else:
        write_outputs(*outputs)
        print(f"Wrote {SWEEP_PATH} and {CERTIFICATE_SWEEP_PATH}")


if __name__ == "__main__":
    main()

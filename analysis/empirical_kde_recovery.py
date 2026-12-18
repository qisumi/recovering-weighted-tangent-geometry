"""Population-versus-empirical KDE recovery on planar ray junctions."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np
import pandas as pd

if __package__:
    from .paths import RUNS, compare_csv
else:
    from paths import RUNS, compare_csv


if __package__:
    from .finite_query_recovery import (
        MAX_RAYS,
        RecoveryResult,
        canonical_measure,
        certified_rank,
        estimate_angular_moments,
        match_recovery,
        recover_rays,
        toeplitz_moment_matrix,
    )
    from .shell_hessian_feasibility import (
        RayMeasure,
        regular_rays,
        shell_density_and_log_gradient,
        vertex_hessian,
    )
else:
    from finite_query_recovery import (
        MAX_RAYS,
        RecoveryResult,
        canonical_measure,
        certified_rank,
        estimate_angular_moments,
        match_recovery,
        recover_rays,
        toeplitz_moment_matrix,
    )
    from shell_hessian_feasibility import (
        RayMeasure,
        regular_rays,
        shell_density_and_log_gradient,
        vertex_hessian,
    )


RAW_PATH = RUNS / "empirical_kde_rows.csv"
AGGREGATE_PATH = RUNS / "empirical_kde_aggregate.csv"

RADIUS = 3.0
QUERY_COUNT = 32
RADIAL_CUTOFF = 9.0
COVERAGES = (16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
SEEDS = tuple(range(32))
DECLARED_SIGNAL_GAP_FRACTION = 0.5
SPLIT_BUDGET_MULTIPLIER = 2.0


@dataclass(frozen=True)
class GeometryCase:
    name: str
    measure: RayMeasure
    group: str


@dataclass(frozen=True)
class Perturbation:
    name: str
    center_offset: tuple[float, float] = (0.0, 0.0)
    curvature: float = 0.0
    ambient_noise_std: float = 0.0


def geometry_cases() -> tuple[GeometryCase, ...]:
    return (
        GeometryCase("endpoint", RayMeasure(np.array([0.17]), np.array([1.0])), "basic"),
        GeometryCase("line", regular_rays(2, rotation=0.17), "basic"),
        GeometryCase(
            "corner_90",
            RayMeasure(np.array([0.17, 0.17 + math.pi / 2.0]), np.array([0.5, 0.5])),
            "basic",
        ),
        GeometryCase(
            "corner_30",
            RayMeasure(np.array([0.17, 0.17 + math.pi / 6.0]), np.array([0.5, 0.5])),
            "near_resolution",
        ),
        GeometryCase("y_junction", regular_rays(3, rotation=0.17), "basic"),
        GeometryCase("crossing", regular_rays(4, rotation=0.11), "basic"),
        GeometryCase(
            "unequal_four",
            RayMeasure(
                np.array([0.08, 0.88, 2.93, 5.12]),
                np.array([0.10, 0.20, 0.30, 0.40]),
            ),
            "imbalanced",
        ),
        GeometryCase(
            "clustered_four",
            RayMeasure(
                math.radians(45.0) * np.arange(4, dtype=float),
                np.array([0.95 / 3.0, 0.05, 0.95 / 3.0, 0.95 / 3.0]),
            ),
            "near_resolution",
        ),
    )


@lru_cache(maxsize=1)
def heldout_geometry_cases() -> tuple[GeometryCase, ...]:
    rng = np.random.default_rng(20260822)
    cases: list[GeometryCase] = []
    for index in range(12):
        ray_count = 2 + index % 3
        while True:
            angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, ray_count))
            gaps = np.diff(np.r_[angles, angles[0] + 2.0 * math.pi])
            if np.min(gaps) >= math.radians(30.0):
                break
        floor = 0.08
        weights = floor + (1.0 - floor * ray_count) * rng.dirichlet(np.ones(ray_count))
        cases.append(
            GeometryCase(
                f"heldout_{index:02d}_s{ray_count}",
                RayMeasure(angles, weights),
                "heldout",
            )
        )
    return tuple(cases)


def experiment_cases() -> tuple[GeometryCase, ...]:
    return geometry_cases() + heldout_geometry_cases()


def perturbations() -> tuple[Perturbation, ...]:
    return (
        Perturbation("straight"),
        Perturbation("center_0.1", center_offset=(0.1, 0.0)),
        Perturbation("curvature_0.02", curvature=0.02),
        Perturbation("ambient_0.1", ambient_noise_std=0.1),
        Perturbation(
            "combined",
            center_offset=(0.1, 0.0),
            curvature=0.02,
            ambient_noise_std=0.1,
        ),
    )


def case_by_name(name: str) -> GeometryCase:
    return next(case for case in experiment_cases() if case.name == name)


def perturbation_by_name(name: str) -> Perturbation:
    return next(item for item in perturbations() if item.name == name)


def angular_moments(measure: RayMeasure) -> np.ndarray:
    measure = canonical_measure(measure)
    return np.array(
        [np.sum(measure.weights * np.exp(-1j * k * measure.angles)) for k in range(MAX_RAYS + 1)]
    )


def signal_gap(measure: RayMeasure) -> float:
    measure = canonical_measure(measure)
    eigenvalues = np.linalg.eigvalsh(toeplitz_moment_matrix(angular_moments(measure), MAX_RAYS))
    return float(eigenvalues[-measure.angles.size])


def sample_poisson_rays(
    measure: RayMeasure,
    coverage: float,
    rng: np.random.Generator,
    perturbation: Perturbation | None = None,
) -> np.ndarray:
    """Sample a truncated Poisson process with total radial intensity coverage."""

    measure = canonical_measure(measure)
    perturbation = perturbation or Perturbation("straight")
    pieces: list[np.ndarray] = []
    for angle, weight in zip(measure.angles, measure.weights):
        count = rng.poisson(coverage * weight * RADIAL_CUTOFF)
        radii = rng.uniform(0.0, RADIAL_CUTOFF, size=count)
        direction = np.array([math.cos(angle), math.sin(angle)])
        normal = np.array([-math.sin(angle), math.cos(angle)])
        points = (
            radii[:, None] * direction[None, :]
            + 0.5 * perturbation.curvature * radii[:, None] ** 2 * normal[None, :]
        )
        if perturbation.ambient_noise_std > 0.0:
            points = points + rng.normal(
                0.0,
                perturbation.ambient_noise_std,
                size=points.shape,
            )
        pieces.append(points)
    if not pieces or sum(piece.shape[0] for piece in pieces) == 0:
        return np.empty((0, 2), dtype=float)
    return np.vstack(pieces)


def tangential_score_from_points(
    points: np.ndarray,
    center_offset: tuple[float, float] | np.ndarray = (0.0, 0.0),
) -> np.ndarray:
    if points.shape[0] == 0:
        raise ValueError("empirical score needs at least one point")
    phi = 2.0 * math.pi * np.arange(QUERY_COUNT) / QUERY_COUNT
    omega = np.column_stack((np.cos(phi), np.sin(phi)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi)))
    queries = np.asarray(center_offset, dtype=float)[None, :] + RADIUS * omega
    difference = points[None, :, :] - queries[:, None, :]
    log_weight = -0.5 * np.sum(difference * difference, axis=2)
    log_weight -= np.max(log_weight, axis=1, keepdims=True)
    weight = np.exp(log_weight)
    normalized_score = (
        np.sum(difference * weight[:, :, None], axis=1) / np.sum(weight, axis=1)[:, None]
    )
    return RADIUS * np.sum(tangent * normalized_score, axis=1)


@cache
def population_tangential_score(
    case_name: str,
    perturbation_name: str,
) -> np.ndarray:
    """Numerically integrate the perturbed population score on the shell."""

    case = case_by_name(case_name)
    perturbation = perturbation_by_name(perturbation_name)
    measure = canonical_measure(case.measure)
    nodes, quadrature_weights = np.polynomial.legendre.leggauss(512)
    radii = 0.5 * RADIAL_CUTOFF * (nodes + 1.0)
    quadrature_weights = 0.5 * RADIAL_CUTOFF * quadrature_weights
    points = []
    weights = []
    for angle, branch_weight in zip(measure.angles, measure.weights):
        direction = np.array([math.cos(angle), math.sin(angle)])
        normal = np.array([-math.sin(angle), math.cos(angle)])
        curve = (
            radii[:, None] * direction[None, :]
            + 0.5 * perturbation.curvature * radii[:, None] ** 2 * normal[None, :]
        )
        points.append(curve)
        weights.append(branch_weight * quadrature_weights)
    support = np.vstack(points)
    integration_weight = np.concatenate(weights)

    phi = 2.0 * math.pi * np.arange(QUERY_COUNT) / QUERY_COUNT
    omega = np.column_stack((np.cos(phi), np.sin(phi)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi)))
    queries = np.asarray(perturbation.center_offset)[None, :] + RADIUS * omega
    variance = 1.0 + perturbation.ambient_noise_std**2
    difference = support[None, :, :] - queries[:, None, :]
    kernel_weight = (
        np.exp(-0.5 * np.sum(difference * difference, axis=2) / variance)
        * integration_weight[None, :]
    )
    normalized_score = np.sum(difference * kernel_weight[:, :, None], axis=1) / (
        variance * np.sum(kernel_weight, axis=1)[:, None]
    )
    return RADIUS * np.sum(tangent * normalized_score, axis=1)


def template_match(gradient: np.ndarray) -> GeometryCase:
    cases = geometry_cases()
    distances = [
        float(
            np.sqrt(np.mean((gradient - population_tangential_score(case.name, "straight")) ** 2))
        )
        for case in cases
    ]
    return cases[int(np.argmin(distances))]


def score_hessian_from_points(
    points: np.ndarray,
    center_offset: tuple[float, float] | np.ndarray = (0.0, 0.0),
) -> np.ndarray:
    query = np.asarray(center_offset, dtype=float)
    difference = points - query[None, :]
    log_weight = -0.5 * np.sum(difference * difference, axis=1)
    log_weight -= np.max(log_weight)
    weight = np.exp(log_weight)
    weight /= np.sum(weight)
    mean = weight @ points
    centered = points - mean[None, :]
    covariance = np.einsum("n,ni,nj->ij", weight, centered, centered)
    return covariance - np.eye(2)


def hessian_template_match(hessian: np.ndarray) -> GeometryCase:
    cases = geometry_cases()
    distances = [
        float(np.linalg.norm(hessian - vertex_hessian(case.measure), ord="fro")) for case in cases
    ]
    return cases[int(np.argmin(distances))]


def geometry_error(
    truth: RayMeasure,
    prediction: RayMeasure,
) -> tuple[float, float, bool]:
    prediction = canonical_measure(prediction)
    moments = angular_moments(prediction)
    recovery = RecoveryResult(
        ray_count=prediction.angles.size,
        angles=prediction.angles,
        weights=prediction.weights,
        eigenvalues=np.linalg.eigvalsh(toeplitz_moment_matrix(moments, MAX_RAYS)),
        moments=moments,
    )
    angle_error, weight_error = match_recovery(truth, recovery)
    success = bool(
        recovery.ray_count == canonical_measure(truth).angles.size
        and angle_error <= math.radians(5.0)
        and weight_error <= 0.05
    )
    return angle_error, weight_error, success


def split_moment_discrepancy(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    first_moments = estimate_angular_moments(first, RADIUS, MAX_RAYS)
    second_moments = estimate_angular_moments(second, RADIUS, MAX_RAYS)
    return SPLIT_BUDGET_MULTIPLIER * float(np.max(np.abs(first_moments - second_moments)))


def recover_with_count(
    moments: np.ndarray,
    ray_count: int,
) -> RecoveryResult:
    """Use the standard root/weight code after an external count decision."""

    if __package__:
        from .finite_query_recovery import roots_from_moments, weights_from_moments
    else:
        from finite_query_recovery import roots_from_moments, weights_from_moments

    matrix = toeplitz_moment_matrix(moments, MAX_RAYS)
    eigenvalues = np.linalg.eigvalsh(matrix)
    angles = roots_from_moments(moments, ray_count)
    weights = weights_from_moments(moments, angles, MAX_RAYS)
    order = np.argsort(angles)
    return RecoveryResult(
        ray_count=ray_count,
        angles=angles[order],
        weights=weights[order],
        eigenvalues=eigenvalues,
        moments=moments,
    )


def one_trial(
    case: GeometryCase,
    coverage: float,
    seed: int,
    perturbation: Perturbation | None = None,
    experiment: str = "coverage",
) -> dict[str, object]:
    measure = canonical_measure(case.measure)
    perturbation = perturbation or Perturbation("straight")
    rng = np.random.default_rng(seed)
    points = sample_poisson_rays(measure, coverage, rng, perturbation)
    assignment = rng.integers(0, 2, size=points.shape[0])
    first_points = points[assignment == 0]
    second_points = points[assignment == 1]
    if first_points.shape[0] == 0 or second_points.shape[0] == 0:
        return {
            "experiment": experiment,
            "perturbation": perturbation.name,
            "case": case.name,
            "group": case.group,
            "coverage": coverage,
            "seed": seed,
            "sample_count": int(points.shape[0]),
            "true_count": int(measure.angles.size),
            "true_signal_gap": signal_gap(measure),
            "success": False,
            "rank_gate_abstained": True,
            "full_success_if_rank_reported": None,
            "numerical_failure": True,
        }

    phi = 2.0 * math.pi * np.arange(QUERY_COUNT) / QUERY_COUNT
    _, tangent_gradient = shell_density_and_log_gradient(measure, RADIUS, phi)
    population_gradient = population_tangential_score(case.name, perturbation.name)
    full_gradient = tangential_score_from_points(points, perturbation.center_offset)
    first_gradient = tangential_score_from_points(first_points, perturbation.center_offset)
    second_gradient = tangential_score_from_points(second_points, perturbation.center_offset)
    template_prediction = template_match(full_gradient)
    hessian_prediction = hessian_template_match(
        score_hessian_from_points(points, perturbation.center_offset)
    )
    (
        template_angle_error,
        template_weight_error,
        template_geometry_success,
    ) = geometry_error(measure, template_prediction.measure)
    (
        hessian_angle_error,
        hessian_weight_error,
        hessian_geometry_success,
    ) = geometry_error(measure, hessian_prediction.measure)
    moments = estimate_angular_moments(full_gradient, RADIUS, MAX_RAYS)
    truth = angular_moments(measure)
    moment_error = float(np.max(np.abs(moments - truth)))
    sampling_score_error_rms = float(np.sqrt(np.mean((full_gradient - population_gradient) ** 2)))
    total_score_error_rms = float(np.sqrt(np.mean((full_gradient - tangent_gradient) ** 2)))
    population_bias_rms = float(np.sqrt(np.mean((population_gradient - tangent_gradient) ** 2)))
    score_error_max = float(np.max(np.abs(full_gradient - tangent_gradient)))
    population_moments = estimate_angular_moments(population_gradient, RADIUS, MAX_RAYS)
    population_moment_bias = float(np.max(np.abs(population_moments - truth)))
    split_discrepancy = split_moment_discrepancy(first_gradient, second_gradient)
    rank_gate_proxy = split_discrepancy + population_moment_bias
    try:
        blind_recovery = recover_rays(full_gradient, RADIUS)
        blind_angle_error, blind_weight_error = match_recovery(measure, blind_recovery)
        blind_estimated_count = blind_recovery.ray_count
        blind_success = bool(
            blind_estimated_count == measure.angles.size
            and blind_angle_error <= math.radians(5.0)
            and blind_weight_error <= 0.05
        )
    except (ValueError, np.linalg.LinAlgError):
        blind_angle_error = math.inf
        blind_weight_error = math.inf
        blind_estimated_count = 0
        blind_success = False
    matrix = toeplitz_moment_matrix(moments, MAX_RAYS)
    eigenvalues = np.linalg.eigvalsh(matrix)
    rank_gate_count = certified_rank(
        eigenvalues,
        MAX_RAYS,
        moment_error_bound=rank_gate_proxy,
        minimum_signal_gap=(DECLARED_SIGNAL_GAP_FRACTION * signal_gap(measure)),
    )
    rank_gate_abstained = rank_gate_count is None
    numerical_failure = False
    angle_error = math.inf
    weight_error = math.inf
    estimated_count = 0
    if not rank_gate_abstained:
        try:
            recovery = recover_with_count(moments, rank_gate_count)
            angle_error, weight_error = match_recovery(measure, recovery)
            estimated_count = recovery.ray_count
        except (ValueError, np.linalg.LinAlgError):
            numerical_failure = True
            rank_gate_abstained = True
    success = (
        not rank_gate_abstained
        and estimated_count == measure.angles.size
        and angle_error <= math.radians(5.0)
        and weight_error <= 0.05
    )
    return {
        "experiment": experiment,
        "perturbation": perturbation.name,
        "case": case.name,
        "group": case.group,
        "coverage": coverage,
        "seed": seed,
        "sample_count": int(points.shape[0]),
        "true_count": int(measure.angles.size),
        "true_signal_gap": signal_gap(measure),
        "estimated_count": estimated_count,
        "blind_estimated_count": blind_estimated_count,
        "score_error_rms": total_score_error_rms,
        "sampling_score_error_rms": sampling_score_error_rms,
        "population_bias_rms": population_bias_rms,
        "score_error_max": score_error_max,
        "moment_error_max": moment_error,
        "rank_gate_proxy_error": rank_gate_proxy,
        "split_moment_discrepancy": split_discrepancy,
        "population_moment_bias": population_moment_bias,
        "proxy_covers_observed_error": rank_gate_proxy >= moment_error,
        "angle_error_degrees": (math.degrees(angle_error) if math.isfinite(angle_error) else None),
        "weight_error_max": weight_error if math.isfinite(weight_error) else None,
        "blind_angle_error_degrees": (
            math.degrees(blind_angle_error) if math.isfinite(blind_angle_error) else None
        ),
        "blind_weight_error_max": (
            blind_weight_error if math.isfinite(blind_weight_error) else None
        ),
        "blind_success": blind_success,
        "template_predicted_case": template_prediction.name,
        "template_case_success": template_prediction.name == case.name,
        "template_geometry_success": template_geometry_success,
        "template_angle_error_degrees": (
            math.degrees(template_angle_error) if math.isfinite(template_angle_error) else None
        ),
        "template_weight_error_max": (
            template_weight_error if math.isfinite(template_weight_error) else None
        ),
        "template_count_success": (template_prediction.measure.angles.size == measure.angles.size),
        "hessian_predicted_case": hessian_prediction.name,
        "hessian_case_success": hessian_prediction.name == case.name,
        "hessian_geometry_success": hessian_geometry_success,
        "hessian_angle_error_degrees": (
            math.degrees(hessian_angle_error) if math.isfinite(hessian_angle_error) else None
        ),
        "hessian_weight_error_max": (
            hessian_weight_error if math.isfinite(hessian_weight_error) else None
        ),
        "hessian_count_success": (hessian_prediction.measure.angles.size == measure.angles.size),
        "success": success,
        "rank_gate_abstained": rank_gate_abstained,
        "full_success_if_rank_reported": (success if not rank_gate_abstained else None),
        "numerical_failure": numerical_failure,
    }


def population_rows() -> list[dict[str, object]]:
    phi = 2.0 * math.pi * np.arange(QUERY_COUNT) / QUERY_COUNT
    rows = []
    for case in experiment_cases():
        measure = canonical_measure(case.measure)
        _, gradient = shell_density_and_log_gradient(measure, RADIUS, phi)
        recovery = recover_rays(gradient, RADIUS)
        angle_error, weight_error = match_recovery(measure, recovery)
        rows.append(
            {
                "case": case.name,
                "true_count": int(measure.angles.size),
                "estimated_count": recovery.ray_count,
                "true_signal_gap": signal_gap(measure),
                "angle_error_degrees": math.degrees(angle_error),
                "weight_error_max": weight_error,
                "success": bool(
                    recovery.ray_count == measure.angles.size
                    and angle_error <= math.radians(5.0)
                    and weight_error <= 0.05
                ),
            }
        )
    return rows


def build_frame() -> pd.DataFrame:
    rows = [
        one_trial(case, coverage, seed)
        for case in experiment_cases()
        for coverage in COVERAGES
        for seed in SEEDS
    ]
    rows.extend(
        one_trial(
            case,
            coverage,
            seed,
            perturbation=perturbation,
            experiment="perturbation",
        )
        for case in geometry_cases()
        for coverage in (256.0, 1024.0)
        for perturbation in perturbations()
        if perturbation.name != "straight"
        for seed in SEEDS
    )
    return pd.DataFrame(rows)


def aggregate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(
            [
                "experiment",
                "perturbation",
                "case",
                "group",
                "coverage",
                "true_count",
                "true_signal_gap",
            ],
            as_index=False,
        )
        .agg(
            trials=("success", "size"),
            sample_count_mean=("sample_count", "mean"),
            success_rate=("success", "mean"),
            blind_success_rate=("blind_success", "mean"),
            template_success_rate=("template_geometry_success", "mean"),
            hessian_success_rate=("hessian_geometry_success", "mean"),
            template_case_success_rate=("template_case_success", "mean"),
            template_geometry_success_rate=(
                "template_geometry_success",
                "mean",
            ),
            template_count_success_rate=("template_count_success", "mean"),
            hessian_case_success_rate=("hessian_case_success", "mean"),
            hessian_geometry_success_rate=(
                "hessian_geometry_success",
                "mean",
            ),
            hessian_count_success_rate=("hessian_count_success", "mean"),
            rank_gate_abstention_rate=("rank_gate_abstained", "mean"),
            full_success_given_rank_report=(
                "full_success_if_rank_reported",
                "mean",
            ),
            proxy_coverage_rate=("proxy_covers_observed_error", "mean"),
            score_error_rms_median=("score_error_rms", "median"),
            score_error_rms_p95=("score_error_rms", lambda x: x.quantile(0.95)),
            sampling_score_error_rms_median=(
                "sampling_score_error_rms",
                "median",
            ),
            population_bias_rms=("population_bias_rms", "first"),
            population_moment_bias=("population_moment_bias", "first"),
            moment_error_median=("moment_error_max", "median"),
            moment_error_p95=("moment_error_max", lambda x: x.quantile(0.95)),
            rank_gate_proxy_median=("rank_gate_proxy_error", "median"),
            angle_error_p95_degrees=(
                "angle_error_degrees",
                lambda x: x.quantile(0.95),
            ),
            weight_error_p95=("weight_error_max", lambda x: x.quantile(0.95)),
            blind_angle_error_p95_degrees=(
                "blind_angle_error_degrees",
                lambda x: x.quantile(0.95),
            ),
            blind_weight_error_p95=(
                "blind_weight_error_max",
                lambda x: x.quantile(0.95),
            ),
        )
        .sort_values(["experiment", "perturbation", "case", "coverage"])
        .reset_index(drop=True)
    )


def csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")


def build_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = build_frame()
    return frame, aggregate_frame(frame)


def write_outputs(
    frame: pd.DataFrame,
    aggregate: pd.DataFrame,
) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(csv_text(frame), encoding="utf-8", newline="")
    AGGREGATE_PATH.write_text(csv_text(aggregate), encoding="utf-8", newline="")


def check_outputs(
    frame: pd.DataFrame,
    aggregate: pd.DataFrame,
) -> None:
    compare_csv(RAW_PATH, frame)
    compare_csv(AGGREGATE_PATH, aggregate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = build_outputs()
    if args.check:
        check_outputs(*outputs)
        print("Empirical-KDE CSV files match deterministic regeneration.")
    else:
        write_outputs(*outputs)
        print(f"Wrote {RAW_PATH} and {AGGREGATE_PATH}")


if __name__ == "__main__":
    main()

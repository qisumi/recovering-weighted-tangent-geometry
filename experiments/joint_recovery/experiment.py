"""Paired recovery with known or estimated center and homogeneity."""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, pbdv

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis import finite_query_recovery as finite
from analysis import learned_score_convergence_utils as planar
from analysis import single_scale_joint_recovery as cone
from analysis.paths import OUTPUTS
from analysis.shell_hessian_feasibility import RayMeasure

ROOT_SEED = 664209
PLANAR_TRIALS = 32
FOLD_SIZES = (1152, 9216)
CAP = 9.0
PERTURBATION_RMS = 0.01
ARMS = ((False, False), (True, False), (False, True), (True, True))


@dataclass(frozen=True)
class Case:
    name: str
    angles: tuple[float, ...]
    weights: tuple[float, ...]
    degree: float


CASES = (
    Case("asymmetric_y", (0.25, 2.15, 4.55), (0.20, 0.35, 0.45), 1.0),
    Case("weak_four", (0.05, 1.18, 3.02, 5.10), (0.05, 0.25, 0.30, 0.40), 1.0),
    Case("asymmetric_y_d1.5", (0.25, 2.15, 4.55), (0.20, 0.35, 0.45), 1.5),
)


def packed(values):
    return json.dumps(np.asarray(values).tolist(), separators=(",", ":"), allow_nan=False)


def radial_kernel(degree, arguments):
    """Integral of r^(d-1) exp(-r^2/2 + a*r), for d>0."""
    return gamma(degree) * np.exp(arguments**2 / 4) * pbdv(-degree, -arguments)[0]


def population_field(center, directions, weights, degree):
    if degree == 1.0:
        return lambda queries: cone.conic_score(queries, center, directions, weights)

    def score(queries):
        relative = queries - center
        arguments = relative @ directions.T
        masses = radial_kernel(degree, arguments) @ weights
        first = (radial_kernel(degree + 1, arguments) * weights) @ directions
        return first / masses[:, None] - relative

    return score


def perturbation_field(rng):
    frequencies = rng.normal(0, 0.8, size=(12, 2))
    phases = rng.uniform(0, 2 * np.pi, size=12)
    coefficients = rng.normal(size=12)

    def field(queries):
        return (np.cos(queries @ frequencies.T + phases) * coefficients) @ frequencies

    axis = np.linspace(-3, 3, 25)
    reference = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    scale = PERTURBATION_RMS / np.sqrt(np.mean(field(reference) ** 2))
    return lambda queries: scale * field(queries)


def sample_cloud(rng, center, directions, weights, degree, size):
    indices = rng.choice(len(weights), p=weights, size=size)
    radial = CAP * rng.random(size) ** (1.0 / degree)
    return center + radial[:, None] * directions[indices]


def kde_field(samples):
    """Exact unit-bandwidth KDE score, computed in query batches."""
    log_factor = -0.5 * np.sum(samples**2, axis=1)

    def score(queries):
        result = np.empty_like(queries)
        for start in range(0, len(queries), 64):
            batch = queries[start : start + 64]
            # The common factor exp(-||query||^2/2) cancels in the ratio.
            log_weight = batch @ samples.T + log_factor
            weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
            mean = (weight @ samples) / weight.sum(axis=1, keepdims=True)
            result[start : start + len(batch)] = mean - batch
        return result

    return score


def metadata(case_name, seed, center, degree, estimate, smallest, angles_or_dirs, weights):
    return {
        "geometry": case_name,
        "seed": seed,
        "ambient_dim": len(center),
        "center_true": packed(center),
        "center_estimate": packed(estimate[:-1]),
        "d_true": degree,
        "d_estimate": estimate[-1],
        "center_error": np.linalg.norm(center - estimate[:-1]),
        "d_error": abs(degree - estimate[-1]),
        "design_smin": smallest,
        "count_true": len(weights),
        "truth_directions": packed(angles_or_dirs),
        "truth_weights": packed(weights),
    }


def arm_inputs(center, degree, estimate, use_center, use_degree):
    query_center = estimate[:-1] if use_center else center
    kernel_degree = estimate[-1] if use_degree else degree
    label = ("estimated" if use_center else "true") + "/" + ("estimated" if use_degree else "true")
    return (
        query_center,
        kernel_degree,
        {"arm": label, "center_used": packed(query_center), "d_used": float(kernel_degree)},
    )


def shell_observations(score, query_center):
    phi = 2 * np.pi * np.arange(planar.QUERY_COUNT) / planar.QUERY_COUNT
    normal = np.column_stack([np.cos(phi), np.sin(phi)])
    tangent = np.column_stack([-np.sin(phi), np.cos(phi)])
    queried = score(query_center + planar.RADIUS * normal)
    return planar.tangential_log_gradient(queried, tangent)


def planar_reconstruction(moments):
    eigenvalues = np.linalg.eigvalsh(finite.toeplitz_moment_matrix(moments, finite.MAX_RAYS))
    estimated_count = finite.eigengap_rank(eigenvalues, finite.MAX_RAYS)
    return finite.recovery_from_moments(moments, estimated_count, finite.MAX_RAYS)


def measure_trial(
    source, fold_size, calibration_score, shell_score, truth, center, degree, tests, name, seed
):
    estimate, smallest = cone.weak_calibration(calibration_score, 2, tests)
    base = metadata(name, seed, center, degree, estimate, smallest, truth.angles, truth.weights)
    truth_moments = planar.truth_moments(truth)
    observations = {}
    rows = []
    for use_center, use_degree in ARMS:
        point, inverse_degree, arm = arm_inputs(center, degree, estimate, use_center, use_degree)
        row = dict(
            **base,
            **arm,
            source=source,
            n_a=fold_size,
            n_b=fold_size,
            count_correct=False,
            full_success=False,
            failure="",
        )
        try:
            if use_center not in observations:
                observations[use_center] = shell_observations(shell_score, point)
            moments = planar.estimate_moments_general(observations[use_center], inverse_degree)
            row["moment_max_error"] = np.max(np.abs(moments[1:] - truth_moments[1:]))
            recovery = planar_reconstruction(moments)
            angle_error, weight_error = finite.match_recovery(truth, recovery)
            correct = recovery.ray_count == truth.angles.size
            row.update(
                count_estimate=recovery.ray_count,
                directions_estimate=packed(recovery.angles),
                weights_estimate=packed(recovery.weights),
                count_correct=correct,
            )
            if correct:
                row.update(
                    angle_max_degrees=math.degrees(angle_error),
                    weight_max_error=weight_error,
                    full_success=(
                        angle_error <= math.radians(planar.ANGLE_TOLERANCE_DEGREES)
                        and weight_error <= planar.WEIGHT_TOLERANCE
                    ),
                )
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as exc:
            row["failure"] = str(exc)
        rows.append(row)
    return rows


def planar_trial(job):
    case_index, seed = job
    case = CASES[case_index]
    streams = np.random.SeedSequence([ROOT_SEED, case_index, seed]).spawn(5)
    geometry_rng, test_rng, noise_rng, sample_a, sample_b = map(np.random.default_rng, streams)
    phase, rotation = geometry_rng.uniform(0, 2 * np.pi, size=2)
    center = geometry_rng.uniform(0.2, 0.6) * np.array([np.cos(phase), np.sin(phase)])
    truth = finite.canonical_measure(
        RayMeasure(np.array(case.angles) + rotation, np.array(case.weights))
    )
    directions = np.column_stack([np.cos(truth.angles), np.sin(truth.angles)])
    tests = cone.calibration_test_centers(2, int(test_rng.integers(2**31)))
    exact = population_field(center, directions, truth.weights, case.degree)
    noise = perturbation_field(noise_rng)

    def perturbed(points):
        return exact(points) + noise(points)

    rows = []
    for source, field in [("exact", exact), ("smooth", perturbed)]:
        rows.extend(
            measure_trial(
                source, 0, field, field, truth, center, case.degree, tests, case.name, seed
            )
        )
    clouds = [
        sample_cloud(rng, center, directions, truth.weights, case.degree, max(FOLD_SIZES))
        for rng in (sample_a, sample_b)
    ]
    for n in FOLD_SIZES:
        rows.extend(
            measure_trial(
                "split_kde",
                n,
                kde_field(clouds[0][:n]),
                kde_field(clouds[1][:n]),
                truth,
                center,
                case.degree,
                tests,
                case.name,
                seed,
            )
        )
    return rows


def spherical_trial(trial):
    seed = 70_000 + trial
    count = 2 + trial % 2
    model = cone.random_ray_cone(3, count, seed)
    tests = cone.calibration_test_centers(3, seed + 1_003)
    score = population_field(model.center, model.directions, model.weights, 1.0)
    rows = []
    for order in (13, 25, 49):
        estimate, smallest = cone.weak_calibration(score, 3, tests, quadrature_order=order)
        base = metadata(
            "table1", seed, model.center, 1.0, estimate, smallest, model.directions, model.weights
        )
        for use_center, use_degree in ARMS if order == 13 else [(True, True)]:
            point, inverse_degree, arm = arm_inputs(
                model.center, 1.0, estimate, use_center, use_degree
            )
            row = dict(
                **base,
                **arm,
                source="exact",
                quadrature_order=order,
                n_a=0,
                n_b=0,
                count_correct=False,
                full_success=False,
                failure="",
            )
            rank_diagnostics = {}
            try:
                directions, weights, _ = cone.recover_three_dimensional_rays(
                    score,
                    point,
                    cone.SHELL_MAX_RAYS,
                    homogeneity=inverse_degree,
                    rank_diagnostics=rank_diagnostics,
                )
                correct = len(weights) == count
                row.update(
                    count_estimate=len(weights),
                    count_correct=correct,
                    directions_estimate=packed(directions),
                    weights_estimate=packed(weights),
                )
                if correct:
                    angle, weight_error = cone.match_spherical_recovery(
                        model.directions, model.weights, directions, weights
                    )
                    row.update(
                        angle_max_degrees=math.degrees(angle),
                        weight_max_error=weight_error,
                        full_success=(angle <= math.radians(0.1) and weight_error <= 1e-3),
                    )
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as exc:
                row["failure"] = str(exc)
            if rank_diagnostics:
                row.update(
                    raw_matrix_rank=rank_diagnostics["rank"],
                    rank_threshold=rank_diagnostics["threshold"],
                    moment_matrix_eigenvalues=packed(rank_diagnostics["eigenvalues"]),
                )
            rows.append(row)
    return rows


def self_check():
    # The general-d forward model is checked independently of its planar inversion.
    for degree in (0.8, 1.0, 1.5, 2.5):
        for a in (-4.0, -0.4, 0.0, 1.25, 4.0):
            value = quad(
                lambda r, degree=degree, a=a: r ** (degree - 1) * math.exp(-r * r / 2 + a * r),
                0,
                np.inf,
            )[0]
            np.testing.assert_allclose(radial_kernel(degree, np.asarray(a)), value, rtol=2e-9)
    rng = np.random.default_rng(384)
    data, queries = rng.normal(size=(512, 2)), rng.normal(size=(75, 2))
    np.testing.assert_allclose(
        kde_field(data)(queries),
        planar.empirical_normalized_score(data, queries, 1.0),
        rtol=1e-11,
        atol=1e-12,
    )
    gradient = rng.normal(size=planar.QUERY_COUNT)
    np.testing.assert_allclose(
        planar.estimate_moments_general(gradient, 1.0),
        finite.estimate_angular_moments(gradient, planar.RADIUS, finite.MAX_RAYS),
        rtol=5e-12,
        atol=1e-12,
    )
    model = cone.random_ray_cone(3, 3, 70001)
    degree = 1.5
    score = population_field(model.center, model.directions, model.weights, degree)
    _, _, _, harmonics = cone.reconstruct_spherical_moments(
        score, model.center, cone.SHELL_RADIUS, 3, degree
    )
    polar = np.arccos(model.directions[:, 2])
    azimuth = np.arctan2(model.directions[:, 1], model.directions[:, 0])
    for (ell, m), actual in harmonics.items():
        expected = model.weights @ np.conjugate(cone.spherical_harmonic(ell, m, polar, azimuth))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-8)
    print(
        "Verified general-d kernel, original unit-d inverse, direct KDE, nonunit-d spherical harmonics.",
        flush=True,
    )


def run_group(trials, function, jobs, out):
    import pandas as pd

    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(function, trials))
    table = pd.DataFrame(row for trial in results for row in trial)
    temp = out.with_suffix(".tmp")
    table.to_csv(temp, index=False, lineterminator="\n")
    temp.replace(out)
    print(f"{out.name}: {len(trials)} trials, {len(table)} arm records.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["planar", "sphere", "check", "all"], default="all")
    parser.add_argument("--jobs", type=int, default=4)
    out = OUTPUTS / "joint_recovery"
    args = parser.parse_args()
    if args.stage in ("all", "check"):
        self_check()
    if args.stage != "check":
        out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "planar"):
        run_group(
            [(i, seed) for i in range(len(CASES)) for seed in range(PLANAR_TRIALS)],
            planar_trial,
            args.jobs,
            out / "planar-trials.csv",
        )
    if args.stage in ("all", "sphere"):
        run_group(
            list(range(cone.SHELL_TRIALS)), spherical_trial, args.jobs, out / "sphere-trials.csv"
        )

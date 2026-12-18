"""Evaluate branching geometry recovered from learned score fields."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from .paths import ORIGINAL, RUNS
else:
    from paths import ORIGINAL, RUNS


if __package__:
    from .finite_query_recovery import (
        MAX_RAYS,
        canonical_measure,
        certified_rank,
        estimate_angular_moments,
        match_recovery,
        recover_rays,
        toeplitz_moment_matrix,
    )
    from .learned_score_sensitivity import (
        BATCH_SIZE,
        LEARNING_RATE,
        NOISE_SCALES,
        QUERY_COUNT,
        RADIAL_LENGTH,
        RADIUS,
        ScoreMLP,
        empirical_gradient,
        execution_device,
        learned_gradient,
        seed_everything,
        set_execution_device,
    )
    from .shell_hessian_feasibility import (
        RayMeasure,
        shell_density_and_log_gradient,
    )
else:
    from finite_query_recovery import (
        MAX_RAYS,
        canonical_measure,
        certified_rank,
        estimate_angular_moments,
        match_recovery,
        recover_rays,
        toeplitz_moment_matrix,
    )
    from learned_score_sensitivity import (
        BATCH_SIZE,
        LEARNING_RATE,
        NOISE_SCALES,
        QUERY_COUNT,
        RADIAL_LENGTH,
        RADIUS,
        ScoreMLP,
        empirical_gradient,
        execution_device,
        learned_gradient,
        seed_everything,
        set_execution_device,
    )
    from shell_hessian_feasibility import (
        RayMeasure,
        shell_density_and_log_gradient,
    )


RAW_PATH = RUNS / "learned_score_evaluation_rows.csv"
AGGREGATE_PATH = RUNS / "learned_score_evaluation_aggregate.csv"
LONG_PATH = RUNS / "learned_score_evaluation_long.csv"
THRESHOLD_PATH = RUNS / "learned_score_threshold_sensitivity.csv"
PILOT_PATH = RUNS / "learned_score_evaluation_pilot.csv"
RUNS_PATH = RUNS / "learned_score_evaluation_runs.csv"

STANDARD_DATASET_SIZES = (512, 8192)
LONG_DATASET_SIZE = 8192
LONG_EVALUATION_SIGMA = 0.1
FULL_SEEDS = tuple(range(5))
STANDARD_STEPS = 1_000
LONG_STEPS = 5_000
PILOT_SEEDS = (0, 1)
PILOT_DATASET_SIZES = (512,)
PILOT_STEPS = 200
PLAIN_WIDTH = 128
RESIDUAL_WIDTH = 64
RESIDUAL_BLOCKS = 4
DECLARED_SIGNAL_GAP_FRACTION = 0.5
ANGLE_TOLERANCES_DEGREES = (2.0, 5.0, 10.0)
WEIGHT_TOLERANCES = (0.02, 0.05, 0.10)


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
            RayMeasure(
                angles=regular_y_angles,
                weights=np.full(3, 1.0 / 3.0),
            ),
            "well-conditioned positive control",
        ),
        GeometryCase(
            "weak_y",
            RayMeasure(
                angles=np.array([0.25, 2.15, 4.55]),
                weights=np.array([0.05, 0.40, 0.55]),
            ),
            "isolated weak-branch stress",
        ),
        GeometryCase(
            "balanced_clustered_four",
            RayMeasure(
                angles=np.array([0.10, 0.75, 1.40, 4.20]),
                weights=np.full(4, 0.25),
            ),
            "angular-conditioning stress without weight imbalance",
        ),
        GeometryCase(
            "weak_four",
            RayMeasure(
                angles=np.array([0.05, 1.18, 3.02, 5.10]),
                weights=np.array([0.05, 0.25, 0.30, 0.40]),
            ),
            "weak-branch and weight-imbalance stress",
        ),
    )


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
    def __init__(
        self,
        width: int = RESIDUAL_WIDTH,
        blocks: int = RESIDUAL_BLOCKS,
    ) -> None:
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


def architecture_names() -> tuple[str, ...]:
    return ("plain", "residual")


def make_model(architecture: str) -> nn.Module:
    if architecture == "plain":
        return ScoreMLP(PLAIN_WIDTH)
    if architecture == "residual":
        return ResidualScoreMLP()
    raise ValueError(f"unknown architecture: {architecture}")


def parameter_count(architecture: str) -> int:
    return int(sum(parameter.numel() for parameter in make_model(architecture).parameters()))


def data_seed(case_index: int, seed: int) -> int:
    return 100_000 + 10_000 * case_index + seed


def model_seed(case_index: int, seed: int) -> int:
    return 500_000 + 10_000 * case_index + seed


def sample_dataset(
    measure: RayMeasure,
    size: int,
    seed: int,
) -> np.ndarray:
    measure = canonical_measure(measure)
    rng = np.random.default_rng(seed)
    branches = rng.choice(measure.angles.size, size=size, p=measure.weights)
    radii = rng.uniform(0.0, RADIAL_LENGTH, size=size)
    angles = measure.angles[branches]
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))


def train_score_model(
    data: np.ndarray,
    architecture: str,
    seed: int,
    steps: int,
) -> tuple[nn.Module, float, float]:
    seed_everything(seed)
    device = execution_device()
    clean = torch.as_tensor(data, dtype=torch.float32, device=device)
    model = make_model(architecture).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-6,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 7919)
    scales = torch.tensor(NOISE_SCALES, dtype=torch.float32, device=device)
    first_loss = math.nan
    final_loss = math.nan
    model.train()
    for step in range(steps):
        indices = torch.randint(
            0,
            clean.shape[0],
            (BATCH_SIZE,),
            generator=generator,
            device=device,
        )
        batch = clean[indices]
        scale_indices = torch.randint(
            0,
            len(NOISE_SCALES),
            (BATCH_SIZE,),
            generator=generator,
            device=device,
        )
        sigma = scales[scale_indices, None]
        noise = torch.randn(
            (BATCH_SIZE, 2),
            generator=generator,
            device=device,
        )
        normalized_noisy = batch / sigma + noise
        prediction = model(normalized_noisy, sigma)
        loss = torch.mean((prediction + noise) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0:
            first_loss = float(loss.detach().cpu())
        if step >= steps - 50:
            value = float(loss.detach().cpu())
            final_loss = value if not math.isfinite(final_loss) else 0.9 * final_loss + 0.1 * value
    model.eval()
    return model, first_loss, final_loss


def population_gradient(case: GeometryCase) -> np.ndarray:
    phi = 2.0 * math.pi * np.arange(QUERY_COUNT) / QUERY_COUNT
    _, gradient = shell_density_and_log_gradient(case.measure, RADIUS, phi)
    return gradient


def angular_moments(measure: RayMeasure) -> np.ndarray:
    measure = canonical_measure(measure)
    return np.array(
        [
            np.sum(measure.weights * np.exp(-1j * mode * measure.angles))
            for mode in range(MAX_RAYS + 1)
        ]
    )


def true_signal_gap(measure: RayMeasure) -> float:
    measure = canonical_measure(measure)
    eigenvalues = np.linalg.eigvalsh(toeplitz_moment_matrix(angular_moments(measure), MAX_RAYS))
    return float(eigenvalues[-measure.angles.size])


def recovery_metrics(
    measure: RayMeasure,
    gradient: np.ndarray,
) -> dict[str, object]:
    measure = canonical_measure(measure)
    try:
        recovery = recover_rays(gradient, RADIUS)
        angle_error, weight_error = match_recovery(measure, recovery)
        estimated_count = recovery.ray_count
        numerical_failure = False
    except (ValueError, np.linalg.LinAlgError):
        estimated_count = 0
        angle_error = math.inf
        weight_error = math.inf
        numerical_failure = True
    count_success = estimated_count == measure.angles.size
    return {
        "estimated_count": estimated_count,
        "count_success": bool(count_success),
        "undercount": bool(estimated_count < measure.angles.size),
        "overcount": bool(estimated_count > measure.angles.size),
        "angle_error_degrees": (math.degrees(angle_error) if math.isfinite(angle_error) else None),
        "weight_error_max": (weight_error if math.isfinite(weight_error) else None),
        "success": bool(
            count_success and angle_error <= math.radians(5.0) and weight_error <= 0.05
        ),
        "numerical_failure": numerical_failure,
    }


def evaluate_field(
    case: GeometryCase,
    source: str,
    architecture: str,
    gradient: np.ndarray,
    empirical: np.ndarray,
    population: np.ndarray,
    dataset_size: int,
    seed: int,
    dataset_seed_value: int,
    model_seed_value: int | None,
    steps: int,
    sigma: float,
    first_loss: float | None = None,
    final_loss: float | None = None,
) -> dict[str, object]:
    measure = canonical_measure(case.measure)
    metrics = recovery_metrics(measure, gradient)
    moments = estimate_angular_moments(gradient, RADIUS, MAX_RAYS)
    empirical_moments = estimate_angular_moments(
        empirical,
        RADIUS,
        MAX_RAYS,
    )
    population_moments = estimate_angular_moments(
        population,
        RADIUS,
        MAX_RAYS,
    )
    truth_moments = angular_moments(measure)
    moment_error_to_empirical = float(np.max(np.abs(moments - empirical_moments)))
    empirical_moment_error_to_population = float(
        np.max(np.abs(empirical_moments - population_moments))
    )
    population_moment_alias = float(np.max(np.abs(population_moments - truth_moments)))
    if source == "population":
        rank_moment_error_budget = population_moment_alias
    elif source == "empirical_kde":
        rank_moment_error_budget = empirical_moment_error_to_population + population_moment_alias
    else:
        rank_moment_error_budget = (
            moment_error_to_empirical
            + empirical_moment_error_to_population
            + population_moment_alias
        )
    eigenvalues = np.linalg.eigvalsh(toeplitz_moment_matrix(moments, MAX_RAYS))
    rank_gate_count = certified_rank(
        eigenvalues,
        MAX_RAYS,
        moment_error_bound=rank_moment_error_budget,
        minimum_signal_gap=(DECLARED_SIGNAL_GAP_FRACTION * true_signal_gap(measure)),
    )
    oracle_rank_gate_abstained = rank_gate_count is None
    return {
        "geometry": case.name,
        "purpose": case.purpose,
        "source": source,
        "architecture": architecture,
        "parameter_count": (
            parameter_count(architecture) if architecture in architecture_names() else 0
        ),
        "dataset_size": dataset_size,
        "seed": seed,
        "dataset_seed": dataset_seed_value,
        "model_seed": model_seed_value,
        "steps": steps,
        "sigma": sigma,
        "local_coverage": dataset_size * sigma / RADIAL_LENGTH,
        "true_count": int(measure.angles.size),
        "minimum_weight": float(measure.weights.min()),
        "weak_branch_sample_expectation": float(dataset_size * measure.weights.min()),
        "true_signal_gap": true_signal_gap(measure),
        "score_rms_to_empirical": float(np.sqrt(np.mean((gradient - empirical) ** 2))),
        "score_rms_to_population": float(np.sqrt(np.mean((gradient - population) ** 2))),
        "moment_max_error_to_empirical": moment_error_to_empirical,
        "moment_max_error_to_population": float(np.max(np.abs(moments - population_moments))),
        "moment_max_error_to_truth": float(np.max(np.abs(moments - truth_moments))),
        "empirical_moment_error_to_population": (empirical_moment_error_to_population),
        "population_moment_alias": population_moment_alias,
        "rank_moment_error_budget": rank_moment_error_budget,
        "mode_at_true_count_magnitude": float(abs(moments[measure.angles.size])),
        "weakest_true_rank_eigenvalue": float(eigenvalues[-measure.angles.size]),
        "oracle_rank_gate_abstained": oracle_rank_gate_abstained,
        "rank_gate_count": rank_gate_count,
        "rank_gate_count_correct": (
            None if oracle_rank_gate_abstained else bool(rank_gate_count == measure.angles.size)
        ),
        "first_training_loss": first_loss,
        "final_training_loss": final_loss,
        **metrics,
    }


def baseline_rows(
    case: GeometryCase,
    case_index: int,
    dataset_size: int,
    seed: int,
) -> tuple[list[dict[str, object]], np.ndarray, dict[float, np.ndarray], int]:
    dataset_seed_value = data_seed(case_index, seed)
    data = sample_dataset(case.measure, dataset_size, dataset_seed_value)
    population = population_gradient(case)
    empirical_by_scale = {sigma: empirical_gradient(data, sigma) for sigma in NOISE_SCALES}
    rows: list[dict[str, object]] = []
    for sigma in NOISE_SCALES:
        empirical = empirical_by_scale[sigma]
        rows.append(
            evaluate_field(
                case,
                "population",
                "reference",
                population,
                empirical,
                population,
                dataset_size,
                seed,
                dataset_seed_value,
                None,
                0,
                sigma,
            )
        )
        rows.append(
            evaluate_field(
                case,
                "empirical_kde",
                "reference",
                empirical,
                empirical,
                population,
                dataset_size,
                seed,
                dataset_seed_value,
                None,
                0,
                sigma,
            )
        )
    return rows, data, empirical_by_scale, dataset_seed_value


def standard_rows(
    case: GeometryCase,
    case_index: int,
    architecture: str,
    dataset_size: int,
    seed: int,
    data: np.ndarray,
    empirical_by_scale: dict[float, np.ndarray],
    dataset_seed_value: int,
    steps: int,
) -> list[dict[str, object]]:
    population = population_gradient(case)
    model_seed_value = model_seed(case_index, seed)
    model, first_loss, final_loss = train_score_model(
        data,
        architecture,
        model_seed_value,
        steps,
    )
    rows = [
        evaluate_field(
            case,
            "learned_standard",
            architecture,
            learned_gradient(model, sigma),
            empirical_by_scale[sigma],
            population,
            dataset_size,
            seed,
            dataset_seed_value,
            model_seed_value,
            steps,
            sigma,
            first_loss,
            final_loss,
        )
        for sigma in NOISE_SCALES
    ]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def long_rows(
    case: GeometryCase,
    case_index: int,
    architecture: str,
    seed: int,
) -> list[dict[str, object]]:
    dataset_seed_value = data_seed(case_index, seed)
    data = sample_dataset(
        case.measure,
        LONG_DATASET_SIZE,
        dataset_seed_value,
    )
    population = population_gradient(case)
    empirical = empirical_gradient(data, LONG_EVALUATION_SIGMA)
    model_seed_value = model_seed(case_index, seed)
    model, first_loss, final_loss = train_score_model(
        data,
        architecture,
        model_seed_value,
        LONG_STEPS,
    )
    row = evaluate_field(
        case,
        "learned_long",
        architecture,
        learned_gradient(model, LONG_EVALUATION_SIGMA),
        empirical,
        population,
        LONG_DATASET_SIZE,
        seed,
        dataset_seed_value,
        model_seed_value,
        LONG_STEPS,
        LONG_EVALUATION_SIGMA,
        first_loss,
        final_loss,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [row]


def build_frame(pilot: bool) -> pd.DataFrame:
    seeds = PILOT_SEEDS if pilot else FULL_SEEDS
    dataset_sizes = PILOT_DATASET_SIZES if pilot else STANDARD_DATASET_SIZES
    steps = PILOT_STEPS if pilot else STANDARD_STEPS
    rows: list[dict[str, object]] = []
    for case_index, case in enumerate(geometry_cases()):
        for dataset_size in dataset_sizes:
            for seed in seeds:
                (
                    references,
                    data,
                    empirical_by_scale,
                    dataset_seed_value,
                ) = baseline_rows(case, case_index, dataset_size, seed)
                rows.extend(references)
                for architecture in architecture_names():
                    rows.extend(
                        standard_rows(
                            case,
                            case_index,
                            architecture,
                            dataset_size,
                            seed,
                            data,
                            empirical_by_scale,
                            dataset_seed_value,
                            steps,
                        )
                    )
    if not pilot:
        for case_index, case in enumerate(geometry_cases()):
            for architecture in architecture_names():
                for seed in FULL_SEEDS:
                    rows.extend(
                        long_rows(
                            case,
                            case_index,
                            architecture,
                            seed,
                        )
                    )
    return pd.DataFrame(rows)


def aggregate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(
            [
                "geometry",
                "purpose",
                "source",
                "architecture",
                "dataset_size",
                "steps",
                "sigma",
                "local_coverage",
                "true_count",
                "minimum_weight",
                "true_signal_gap",
                "parameter_count",
            ],
            as_index=False,
        )
        .agg(
            seeds=("seed", "nunique"),
            full_geometry_success_rate=("success", "mean"),
            count_success_rate=("count_success", "mean"),
            mean_estimated_count=("estimated_count", "mean"),
            undercount_rate=("undercount", "mean"),
            overcount_rate=("overcount", "mean"),
            oracle_rank_gate_abstention_rate=(
                "oracle_rank_gate_abstained",
                "mean",
            ),
            rank_gate_count_accuracy=(
                "rank_gate_count_correct",
                "mean",
            ),
            angle_error_median_degrees=("angle_error_degrees", "median"),
            weight_error_median=("weight_error_max", "median"),
            score_rms_to_empirical_mean=("score_rms_to_empirical", "mean"),
            moment_error_to_empirical_mean=(
                "moment_max_error_to_empirical",
                "mean",
            ),
            moment_error_to_truth_mean=(
                "moment_max_error_to_truth",
                "mean",
            ),
            rank_moment_error_budget_mean=(
                "rank_moment_error_budget",
                "mean",
            ),
            weakest_true_rank_eigenvalue_mean=(
                "weakest_true_rank_eigenvalue",
                "mean",
            ),
            final_training_loss_mean=("final_training_loss", "mean"),
        )
        .sort_values(
            [
                "source",
                "geometry",
                "architecture",
                "dataset_size",
                "sigma",
            ]
        )
        .reset_index(drop=True)
    )


def long_comparison_frame(aggregate: pd.DataFrame) -> pd.DataFrame:
    standard = aggregate[
        (aggregate["source"] == "learned_standard")
        & (aggregate["dataset_size"] == LONG_DATASET_SIZE)
        & (aggregate["sigma"] == LONG_EVALUATION_SIGMA)
    ][
        [
            "geometry",
            "architecture",
            "count_success_rate",
            "full_geometry_success_rate",
            "undercount_rate",
            "oracle_rank_gate_abstention_rate",
        ]
    ].rename(
        columns={
            "count_success_rate": "standard_count_success_rate",
            "full_geometry_success_rate": "standard_full_success_rate",
            "undercount_rate": "standard_undercount_rate",
            "oracle_rank_gate_abstention_rate": ("standard_oracle_rank_gate_abstention_rate"),
        }
    )
    long = aggregate[aggregate["source"] == "learned_long"][
        [
            "geometry",
            "purpose",
            "architecture",
            "true_count",
            "true_signal_gap",
            "parameter_count",
            "count_success_rate",
            "full_geometry_success_rate",
            "mean_estimated_count",
            "undercount_rate",
            "oracle_rank_gate_abstention_rate",
            "rank_gate_count_accuracy",
            "angle_error_median_degrees",
            "weight_error_median",
            "score_rms_to_empirical_mean",
            "moment_error_to_empirical_mean",
            "moment_error_to_truth_mean",
            "rank_moment_error_budget_mean",
            "weakest_true_rank_eigenvalue_mean",
            "final_training_loss_mean",
        ]
    ].rename(
        columns={
            "count_success_rate": "long_count_success_rate",
            "full_geometry_success_rate": "long_full_success_rate",
            "mean_estimated_count": "long_mean_estimated_count",
            "undercount_rate": "long_undercount_rate",
            "oracle_rank_gate_abstention_rate": ("long_oracle_rank_gate_abstention_rate"),
            "rank_gate_count_accuracy": "long_rank_gate_count_accuracy",
            "angle_error_median_degrees": "long_angle_error_median_degrees",
            "weight_error_median": "long_weight_error_median",
            "score_rms_to_empirical_mean": "long_score_rms_to_empirical_mean",
            "moment_error_to_empirical_mean": "long_moment_error_to_empirical_mean",
            "moment_error_to_truth_mean": "long_moment_error_to_truth_mean",
            "rank_moment_error_budget_mean": "long_rank_moment_error_budget_mean",
            "weakest_true_rank_eigenvalue_mean": ("long_weakest_true_rank_eigenvalue_mean"),
            "final_training_loss_mean": "long_final_training_loss_mean",
        }
    )
    empirical = aggregate[
        (aggregate["source"] == "empirical_kde")
        & (aggregate["dataset_size"] == LONG_DATASET_SIZE)
        & (aggregate["sigma"] == LONG_EVALUATION_SIGMA)
    ][
        [
            "geometry",
            "full_geometry_success_rate",
            "count_success_rate",
        ]
    ].rename(
        columns={
            "full_geometry_success_rate": "empirical_full_success_rate",
            "count_success_rate": "empirical_count_success_rate",
        }
    )
    comparison = long.merge(
        standard,
        on=["geometry", "architecture"],
        validate="one_to_one",
    ).merge(empirical, on="geometry", validate="many_to_one")
    return comparison.sort_values(["geometry", "architecture"]).reset_index(drop=True)


def threshold_sensitivity_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate long-run full-geometry success over declared tolerances."""
    long = frame[
        (frame["source"] == "learned_long")
        & (frame["dataset_size"] == LONG_DATASET_SIZE)
        & np.isclose(frame["sigma"], LONG_EVALUATION_SIGMA)
        & (frame["steps"] == LONG_STEPS)
    ]
    rows: list[dict[str, object]] = []
    for angle_tolerance in ANGLE_TOLERANCES_DEGREES:
        for weight_tolerance in WEIGHT_TOLERANCES:
            successes = (
                long["count_success"].astype(bool)
                & (long["angle_error_degrees"] <= angle_tolerance)
                & (long["weight_error_max"] <= weight_tolerance)
            )
            rows.append(
                {
                    "angle_tolerance_degrees": angle_tolerance,
                    "weight_tolerance": weight_tolerance,
                    "successes": int(successes.sum()),
                    "trials": len(long),
                    "success_rate": (float(successes.mean()) if len(long) else float("nan")),
                }
            )
    return pd.DataFrame(rows)


def csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")


def run_record(
    mode: str,
    device: torch.device,
    trained_model_count: int,
    optimizer_updates: int,
    wall_clock_seconds: float,
) -> pd.DataFrame:
    peak_reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else np.nan
    return pd.DataFrame(
        [
            {
                "mode": mode,
                "generation_device": device.type,
                "trained_model_count": trained_model_count,
                "optimizer_updates": optimizer_updates,
                "wall_clock_seconds": wall_clock_seconds,
                "peak_cuda_reserved_bytes": peak_reserved,
            }
        ]
    )


def write_run_record(record: pd.DataFrame) -> None:
    if RUNS_PATH.exists():
        existing = pd.read_csv(RUNS_PATH)
        existing = existing[existing["mode"] != record.iloc[0]["mode"]]
        record = pd.concat([existing, record], ignore_index=True)
    RUNS_PATH.write_text(
        csv_text(record.sort_values("mode").reset_index(drop=True)),
        encoding="utf-8",
        newline="",
    )


def write_outputs(
    frame: pd.DataFrame,
    pilot: bool,
    record: pd.DataFrame,
) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    if pilot:
        PILOT_PATH.write_text(csv_text(frame), encoding="utf-8", newline="")
    else:
        aggregate = aggregate_frame(frame)
        RAW_PATH.write_text(csv_text(frame), encoding="utf-8", newline="")
        AGGREGATE_PATH.write_text(csv_text(aggregate), encoding="utf-8", newline="")
        LONG_PATH.write_text(
            csv_text(long_comparison_frame(aggregate)), encoding="utf-8", newline=""
        )
        THRESHOLD_PATH.write_text(
            csv_text(threshold_sensitivity_frame(frame)), encoding="utf-8", newline=""
        )
    write_run_record(record)


def check_saved_outputs() -> None:
    required = (
        ORIGINAL / RAW_PATH.name,
        ORIGINAL / AGGREGATE_PATH.name,
        ORIGINAL / LONG_PATH.name,
        ORIGINAL / THRESHOLD_PATH.name,
        ORIGINAL / RUNS_PATH.name,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing CSV files: " + ", ".join(missing))
    frame = pd.read_csv(ORIGINAL / RAW_PATH.name)
    purposes = {case.name: case.purpose for case in geometry_cases()}
    if not frame["purpose"].equals(frame["geometry"].map(purposes)):
        raise AssertionError("saved rows contain stale geometry descriptions")
    aggregate = aggregate_frame(frame)
    expected = {
        ORIGINAL / AGGREGATE_PATH.name: aggregate,
        ORIGINAL / LONG_PATH.name: long_comparison_frame(aggregate),
        ORIGINAL / THRESHOLD_PATH.name: threshold_sensitivity_frame(frame),
    }
    for path, expected_frame in expected.items():
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            expected_frame,
            check_dtype=False,
            check_exact=False,
            rtol=1e-11,
            atol=1e-12,
        )
    full_run = pd.read_csv(ORIGINAL / RUNS_PATH.name).query("mode == 'full'")
    if len(full_run) != 1:
        raise AssertionError("run CSV must contain one full-run row")
    standard_models = (
        len(geometry_cases())
        * len(STANDARD_DATASET_SIZES)
        * len(FULL_SEEDS)
        * len(architecture_names())
    )
    long_models = len(geometry_cases()) * len(architecture_names()) * len(FULL_SEEDS)
    row = full_run.iloc[0]
    if int(row["trained_model_count"]) != standard_models + long_models:
        raise AssertionError("full-run model count is inconsistent")
    expected_updates = standard_models * STANDARD_STEPS + long_models * LONG_STEPS
    if int(row["optimizer_updates"]) != expected_updates:
        raise AssertionError("full-run update count is inconsistent")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.pilot and args.check:
        parser.error("--pilot and --check are mutually exclusive")
    if args.check:
        check_saved_outputs()
        print("Learned-score evaluation CSV files are internally consistent.")
        return
    set_execution_device(args.device)
    device = execution_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    frame = build_frame(pilot=args.pilot)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if args.pilot:
        model_count = (
            len(geometry_cases())
            * len(PILOT_DATASET_SIZES)
            * len(PILOT_SEEDS)
            * len(architecture_names())
        )
        updates = model_count * PILOT_STEPS
        mode = "pilot"
    else:
        standard_models = (
            len(geometry_cases())
            * len(STANDARD_DATASET_SIZES)
            * len(FULL_SEEDS)
            * len(architecture_names())
        )
        long_models = len(geometry_cases()) * len(architecture_names()) * len(FULL_SEEDS)
        model_count = standard_models + long_models
        updates = standard_models * STANDARD_STEPS + long_models * LONG_STEPS
        mode = "full"
    write_outputs(
        frame,
        args.pilot,
        run_record(mode, device, model_count, updates, elapsed),
    )
    target = PILOT_PATH if args.pilot else RAW_PATH
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()

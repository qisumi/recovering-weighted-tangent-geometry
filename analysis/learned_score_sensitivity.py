"""Measure training-budget sensitivity of recovered branching geometry."""

from __future__ import annotations

import argparse
import math
import random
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
        estimate_angular_moments,
        match_recovery,
        recover_rays,
        toeplitz_moment_matrix,
    )
    from .shell_hessian_feasibility import (
        RayMeasure,
        shell_density_and_log_gradient,
    )
else:
    from finite_query_recovery import (
        MAX_RAYS,
        estimate_angular_moments,
        match_recovery,
        recover_rays,
        toeplitz_moment_matrix,
    )
    from shell_hessian_feasibility import (
        RayMeasure,
        shell_density_and_log_gradient,
    )


ROWS_PATH = RUNS / "learned_score_sensitivity_rows.csv"
AGGREGATE_PATH = RUNS / "learned_score_sensitivity_aggregate.csv"
PILOT_PATH = RUNS / "learned_score_sensitivity_pilot.csv"
RUNS_PATH = RUNS / "learned_score_sensitivity_runs.csv"

RADIUS = 3.0
QUERY_COUNT = 32
RADIAL_LENGTH = 4.0
NOISE_SCALES = (0.1, 0.2, 0.4)
DATASET_SIZES = (512, 2048, 8192)
FULL_WIDTHS = (32, 128)
FULL_SEEDS = tuple(range(5))
FULL_STEPS = 1_000
LONG_CONTROL_STEPS = 5_000
PILOT_WIDTHS = (32,)
PILOT_SEEDS = (0, 1)
PILOT_STEPS = 500
BATCH_SIZE = 512
LEARNING_RATE = 2e-3
_DEVICE_OVERRIDE = "auto"


def set_execution_device(requested: str) -> None:
    global _DEVICE_OVERRIDE
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    _DEVICE_OVERRIDE = requested


def execution_device() -> torch.device:
    if _DEVICE_OVERRIDE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(_DEVICE_OVERRIDE)


@dataclass(frozen=True)
class TrainingConfig:
    dataset_size: int
    width: int
    seed: int
    steps: int


def weak_four_measure() -> RayMeasure:
    return RayMeasure(
        angles=np.array([0.05, 1.18, 3.02, 5.10]),
        weights=np.array([0.05, 0.25, 0.30, 0.40]),
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sample_dataset(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    measure = weak_four_measure()
    branches = rng.choice(measure.angles.size, size=size, p=measure.weights)
    radii = rng.uniform(0.0, RADIAL_LENGTH, size=size)
    angles = measure.angles[branches]
    return np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))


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

    def forward(self, normalized_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        log_scale = torch.log2(sigma / 0.2)
        return self.network(torch.cat((normalized_x, log_scale), dim=1))


def train_model(
    data: np.ndarray,
    width: int,
    seed: int,
    steps: int,
    fixed_sigma: float | None,
) -> tuple[ScoreMLP, float, float]:
    seed_everything(seed)
    device = execution_device()
    clean = torch.as_tensor(data, dtype=torch.float32, device=device)
    model = ScoreMLP(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-6)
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
        if fixed_sigma is None:
            scale_indices = torch.randint(
                0,
                len(NOISE_SCALES),
                (BATCH_SIZE,),
                generator=generator,
                device=device,
            )
            sigma = scales[scale_indices, None]
        else:
            sigma = torch.full(
                (BATCH_SIZE, 1),
                fixed_sigma,
                dtype=torch.float32,
                device=device,
            )
        noise = torch.randn((BATCH_SIZE, 2), generator=generator, device=device)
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


def shell_geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phi = 2.0 * math.pi * np.arange(QUERY_COUNT) / QUERY_COUNT
    omega = np.column_stack((np.cos(phi), np.sin(phi)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi)))
    return phi, omega, tangent


def population_gradient() -> np.ndarray:
    phi, _, _ = shell_geometry()
    _, gradient = shell_density_and_log_gradient(weak_four_measure(), RADIUS, phi)
    return gradient


def empirical_gradient(data: np.ndarray, sigma: float) -> np.ndarray:
    _, omega, tangent = shell_geometry()
    queries = sigma * RADIUS * omega
    difference = data[None, :, :] - queries[:, None, :]
    normalized_difference = difference / sigma
    log_weight = -0.5 * np.sum(normalized_difference**2, axis=2)
    log_weight -= np.max(log_weight, axis=1, keepdims=True)
    weight = np.exp(log_weight)
    normalized_score = (
        np.sum(normalized_difference * weight[:, :, None], axis=1) / np.sum(weight, axis=1)[:, None]
    )
    return RADIUS * np.sum(tangent * normalized_score, axis=1)


@torch.no_grad()
def learned_gradient(model: ScoreMLP, sigma: float) -> np.ndarray:
    _, omega, tangent = shell_geometry()
    device = next(model.parameters()).device
    normalized_queries = torch.as_tensor(RADIUS * omega, dtype=torch.float32, device=device)
    sigma_tensor = torch.full((QUERY_COUNT, 1), sigma, dtype=torch.float32, device=device)
    normalized_score = model(normalized_queries, sigma_tensor).cpu().numpy()
    return RADIUS * np.sum(tangent * normalized_score, axis=1)


def recovery_metrics(gradient: np.ndarray) -> dict[str, object]:
    try:
        recovery = recover_rays(gradient, RADIUS)
        angle_error, weight_error = match_recovery(weak_four_measure(), recovery)
        return {
            "estimated_count": recovery.ray_count,
            "angle_error_degrees": (
                math.degrees(angle_error) if math.isfinite(angle_error) else None
            ),
            "weight_error_max": (weight_error if math.isfinite(weight_error) else None),
            "success": bool(
                recovery.ray_count == 4
                and angle_error <= math.radians(5.0)
                and weight_error <= 0.05
            ),
            "numerical_failure": False,
        }
    except (ValueError, np.linalg.LinAlgError):
        return {
            "estimated_count": 0,
            "angle_error_degrees": None,
            "weight_error_max": None,
            "success": False,
            "numerical_failure": True,
        }


def evaluate_field(
    source: str,
    gradient: np.ndarray,
    empirical: np.ndarray,
    population: np.ndarray,
    config: TrainingConfig,
    sigma: float,
    first_loss: float | None = None,
    final_loss: float | None = None,
) -> dict[str, object]:
    metrics = recovery_metrics(gradient)
    moments = estimate_angular_moments(gradient, RADIUS, MAX_RAYS)
    empirical_moments = estimate_angular_moments(empirical, RADIUS, MAX_RAYS)
    population_moments = estimate_angular_moments(population, RADIUS, MAX_RAYS)
    eigenvalues = np.linalg.eigvalsh(toeplitz_moment_matrix(moments, MAX_RAYS))
    return {
        "source": source,
        "dataset_size": config.dataset_size,
        "width": config.width,
        "seed": config.seed,
        "steps": config.steps,
        "sigma": sigma,
        "local_coverage": config.dataset_size * sigma / RADIAL_LENGTH,
        "weak_branch_sample_expectation": (config.dataset_size * weak_four_measure().weights.min()),
        "score_rms_to_empirical": float(np.sqrt(np.mean((gradient - empirical) ** 2))),
        "score_rms_to_population": float(np.sqrt(np.mean((gradient - population) ** 2))),
        "moment_max_error_to_empirical": float(np.max(np.abs(moments - empirical_moments))),
        "moment_max_error_to_population": float(np.max(np.abs(moments - population_moments))),
        "mode_4_magnitude": float(abs(moments[4])),
        "fourth_toeplitz_eigenvalue": float(eigenvalues[-4]),
        "first_training_loss": first_loss,
        "final_training_loss": final_loss,
        **metrics,
    }


def run_config(config: TrainingConfig) -> list[dict[str, object]]:
    data = sample_dataset(config.dataset_size, config.seed)
    population = population_gradient()
    empirical_by_scale = {sigma: empirical_gradient(data, sigma) for sigma in NOISE_SCALES}
    rows: list[dict[str, object]] = []
    for sigma in NOISE_SCALES:
        empirical = empirical_by_scale[sigma]
        rows.append(
            evaluate_field(
                "population",
                population,
                empirical,
                population,
                config,
                sigma,
            )
        )
        rows.append(
            evaluate_field(
                "empirical_kde",
                empirical,
                empirical,
                population,
                config,
                sigma,
            )
        )

    time_model, first_loss, final_loss = train_model(
        data,
        config.width,
        config.seed + 10_000,
        config.steps,
        fixed_sigma=None,
    )
    for sigma in NOISE_SCALES:
        rows.append(
            evaluate_field(
                "time_conditioned",
                learned_gradient(time_model, sigma),
                empirical_by_scale[sigma],
                population,
                config,
                sigma,
                first_loss,
                final_loss,
            )
        )
    del time_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for scale_index, sigma in enumerate(NOISE_SCALES):
        specialist, first_loss, final_loss = train_model(
            data,
            config.width,
            config.seed + 20_000 + scale_index,
            config.steps,
            fixed_sigma=sigma,
        )
        rows.append(
            evaluate_field(
                "specialist",
                learned_gradient(specialist, sigma),
                empirical_by_scale[sigma],
                population,
                config,
                sigma,
                first_loss,
                final_loss,
            )
        )
        del specialist
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def run_long_control(
    dataset_size: int,
    width: int,
    seed: int,
    sigma: float,
) -> list[dict[str, object]]:
    config = TrainingConfig(dataset_size, width, seed, LONG_CONTROL_STEPS)
    data = sample_dataset(dataset_size, seed)
    population = population_gradient()
    empirical = empirical_gradient(data, sigma)
    rows = []
    time_model, first_loss, final_loss = train_model(
        data,
        width,
        seed + 10_000,
        LONG_CONTROL_STEPS,
        fixed_sigma=None,
    )
    rows.append(
        evaluate_field(
            "time_conditioned_long",
            learned_gradient(time_model, sigma),
            empirical,
            population,
            config,
            sigma,
            first_loss,
            final_loss,
        )
    )
    del time_model
    scale_index = NOISE_SCALES.index(sigma)
    specialist, first_loss, final_loss = train_model(
        data,
        width,
        seed + 20_000 + scale_index,
        LONG_CONTROL_STEPS,
        fixed_sigma=sigma,
    )
    rows.append(
        evaluate_field(
            "specialist_long",
            learned_gradient(specialist, sigma),
            empirical,
            population,
            config,
            sigma,
            first_loss,
            final_loss,
        )
    )
    del specialist
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def build_frame(pilot: bool) -> pd.DataFrame:
    widths = PILOT_WIDTHS if pilot else FULL_WIDTHS
    seeds = PILOT_SEEDS if pilot else FULL_SEEDS
    steps = PILOT_STEPS if pilot else FULL_STEPS
    rows = []
    for dataset_size in DATASET_SIZES:
        for width in widths:
            for seed in seeds:
                rows.extend(run_config(TrainingConfig(dataset_size, width, seed, steps)))
    if not pilot:
        for dataset_size, sigma in ((512, 0.4), (8192, 0.1)):
            for seed in FULL_SEEDS:
                rows.extend(
                    run_long_control(
                        dataset_size=dataset_size,
                        width=128,
                        seed=seed,
                        sigma=sigma,
                    )
                )
    return pd.DataFrame(rows)


def aggregate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["undercount"] = frame["estimated_count"] < 4
    frame["overcount"] = frame["estimated_count"] > 4
    return (
        frame.groupby(
            ["source", "dataset_size", "width", "steps", "sigma", "local_coverage"],
            as_index=False,
        )
        .agg(
            seeds=("seed", "nunique"),
            success_rate=("success", "mean"),
            mean_estimated_count=("estimated_count", "mean"),
            undercount_rate=("undercount", "mean"),
            overcount_rate=("overcount", "mean"),
            score_rms_to_empirical_mean=("score_rms_to_empirical", "mean"),
            score_rms_to_population_mean=("score_rms_to_population", "mean"),
            moment_error_to_empirical_mean=(
                "moment_max_error_to_empirical",
                "mean",
            ),
            mode_4_magnitude_mean=("mode_4_magnitude", "mean"),
            fourth_toeplitz_eigenvalue_mean=(
                "fourth_toeplitz_eigenvalue",
                "mean",
            ),
            angle_error_median_degrees=("angle_error_degrees", "median"),
            weight_error_median=("weight_error_max", "median"),
            final_training_loss_mean=("final_training_loss", "mean"),
        )
        .sort_values(["source", "width", "dataset_size", "sigma"])
        .reset_index(drop=True)
    )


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
        ROWS_PATH.write_text(csv_text(frame), encoding="utf-8", newline="")
        AGGREGATE_PATH.write_text(csv_text(aggregate_frame(frame)), encoding="utf-8", newline="")
    write_run_record(record)


def check_saved_outputs() -> None:
    required = (
        ORIGINAL / ROWS_PATH.name,
        ORIGINAL / AGGREGATE_PATH.name,
        ORIGINAL / RUNS_PATH.name,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing CSV files: " + ", ".join(missing))
    frame = pd.read_csv(ORIGINAL / ROWS_PATH.name)
    saved_aggregate = pd.read_csv(ORIGINAL / AGGREGATE_PATH.name)
    pd.testing.assert_frame_equal(
        saved_aggregate,
        aggregate_frame(frame),
        check_dtype=False,
        check_exact=False,
        rtol=1e-11,
        atol=1e-12,
    )
    full_run = pd.read_csv(ORIGINAL / RUNS_PATH.name).query("mode == 'full'")
    if len(full_run) != 1:
        raise AssertionError("run CSV must contain one full-run row")
    expected_standard_models = (
        len(DATASET_SIZES) * len(FULL_WIDTHS) * len(FULL_SEEDS) * (1 + len(NOISE_SCALES))
    )
    expected_long_models = 2 * len(FULL_SEEDS) * 2
    row = full_run.iloc[0]
    if int(row["trained_model_count"]) != expected_standard_models + expected_long_models:
        raise AssertionError("full-run model count is inconsistent")
    expected_updates = (
        expected_standard_models * FULL_STEPS + expected_long_models * LONG_CONTROL_STEPS
    )
    if int(row["optimizer_updates"]) != expected_updates:
        raise AssertionError("full-run update count is inconsistent")
    required_sources = {
        "population",
        "empirical_kde",
        "time_conditioned",
        "specialist",
        "time_conditioned_long",
        "specialist_long",
    }
    missing_sources = required_sources.difference(set(frame["source"]))
    if missing_sources:
        raise AssertionError(
            "saved sensitivity rows are missing sources: " + ", ".join(sorted(missing_sources))
        )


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
        print("Learned-score sensitivity CSV files are internally consistent.")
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
            len(DATASET_SIZES) * len(PILOT_WIDTHS) * len(PILOT_SEEDS) * (1 + len(NOISE_SCALES))
        )
        updates = model_count * PILOT_STEPS
        mode = "pilot"
    else:
        standard_models = (
            len(DATASET_SIZES) * len(FULL_WIDTHS) * len(FULL_SEEDS) * (1 + len(NOISE_SCALES))
        )
        long_models = 2 * len(FULL_SEEDS) * 2
        model_count = standard_models + long_models
        updates = standard_models * FULL_STEPS + long_models * LONG_CONTROL_STEPS
        mode = "full"
    write_outputs(
        frame,
        args.pilot,
        run_record(mode, device, model_count, updates, elapsed),
    )
    target = PILOT_PATH if args.pilot else ROWS_PATH
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()

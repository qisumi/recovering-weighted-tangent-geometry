"""Train learned score fields to 50k updates and record the full error chain."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

if __package__:
    from .paths import ORIGINAL, RUNS
else:
    from paths import ORIGINAL, RUNS


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    }
)

CATEGORICAL = ("#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83")

if __package__:
    from .learned_score_convergence_utils import (
        CAPACITY_CONTROL_GEOMETRIES,
        DATASET_SIZE,
        EVALUATION_INTERVAL,
        FULL_SEEDS,
        LARGE_ARCHITECTURE,
        LEARNING_RATE,
        MAIN_ARCHITECTURES,
        MAX_UPDATES,
        MINIMUM_SELECTION_UPDATES,
        NOISE_SCALES,
        PILOT_SEEDS,
        QUERY_COUNT,
        RADIUS,
        REQUIRED_CHECKPOINTS,
        WEIGHT_DECAY,
        architectures_for_geometry,
        data_seed,
        empirical_normalized_score,
        environment_record,
        estimate_moments_general,
        frame_equal_file,
        geometry_cases,
        make_model,
        mean_confidence_interval,
        model_seed,
        parameter_count,
        plateau_step,
        population_normalized_score,
        predict_normalized_score,
        recovery_metrics_from_moments,
        resolve_device,
        sample_dataset,
        seed_everything,
        shell_grid,
        tangential_log_gradient,
        training_batch_loss,
        true_toeplitz_signal_gap,
        truth_moments,
        wilson_interval,
        write_csv,
    )
else:
    from learned_score_convergence_utils import (
        CAPACITY_CONTROL_GEOMETRIES,
        DATASET_SIZE,
        EVALUATION_INTERVAL,
        FULL_SEEDS,
        LARGE_ARCHITECTURE,
        LEARNING_RATE,
        MAIN_ARCHITECTURES,
        MAX_UPDATES,
        MINIMUM_SELECTION_UPDATES,
        NOISE_SCALES,
        PILOT_SEEDS,
        QUERY_COUNT,
        RADIUS,
        REQUIRED_CHECKPOINTS,
        WEIGHT_DECAY,
        architectures_for_geometry,
        data_seed,
        empirical_normalized_score,
        environment_record,
        estimate_moments_general,
        frame_equal_file,
        geometry_cases,
        make_model,
        mean_confidence_interval,
        model_seed,
        parameter_count,
        plateau_step,
        population_normalized_score,
        predict_normalized_score,
        recovery_metrics_from_moments,
        resolve_device,
        sample_dataset,
        seed_everything,
        shell_grid,
        tangential_log_gradient,
        training_batch_loss,
        true_toeplitz_signal_gap,
        truth_moments,
        wilson_interval,
        write_csv,
    )

ROWS_PATH = RUNS / "learned_score_convergence_rows.csv"
MONITOR_PATH = RUNS / "learned_score_convergence_monitor.csv"
AGGREGATE_PATH = RUNS / "learned_score_convergence_aggregate.csv"
SELECTION_PATH = RUNS / "learned_score_convergence_selection.csv"
RUNS_PATH = RUNS / "learned_score_convergence_runs.csv"
FIGURE_DATA_PATH = RUNS / "learned_score_convergence_figure_data.csv"
FIGURE_PATH = RUNS / "learned_score_convergence.pdf"
TABLE_PATH = RUNS / "learned_score_convergence_table.tex"
CONSTANTS_PATH = RUNS / "learned_score_convergence_constants.tex"
PILOT_ROWS_PATH = RUNS / "learned_score_convergence_pilot_rows.csv"
PILOT_MONITOR_PATH = RUNS / "learned_score_convergence_pilot_monitor.csv"
PARTIAL_DIR = RUNS / "learned_score_convergence_partial"


def partial_paths(geometry: str, architecture: str, seed: int) -> tuple[Path, Path, Path]:
    stem = f"{geometry}__{architecture}__seed_{seed}"
    return (
        PARTIAL_DIR / f"{stem}__rows.csv",
        PARTIAL_DIR / f"{stem}__monitor.csv",
        PARTIAL_DIR / f"{stem}__run.csv",
    )


def validate_completed_model(
    frame: pd.DataFrame,
    monitor: pd.DataFrame,
    run: pd.DataFrame,
) -> None:
    if len(frame) != len(REQUIRED_CHECKPOINTS) * len(NOISE_SCALES):
        raise AssertionError("partial checkpoint row count is inconsistent")
    if len(monitor) != (MAX_UPDATES // EVALUATION_INTERVAL) * len(NOISE_SCALES):
        raise AssertionError("partial monitor row count is inconsistent")
    if len(run) != 1 or int(run.iloc[0]["updates"]) != MAX_UPDATES:
        raise AssertionError("partial run record is inconsistent")
    if set(frame["updates"].astype(int)) != set(REQUIRED_CHECKPOINTS):
        raise AssertionError("partial checkpoint set is inconsistent")


def load_partial_model(
    geometry: str,
    architecture: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    paths = partial_paths(geometry, architecture, seed)
    if not all(path.exists() for path in paths):
        return None
    frame, monitor, run = (pd.read_csv(path) for path in paths)
    validate_completed_model(frame, monitor, run)
    return frame, monitor, run


def write_partial_model(
    frame: pd.DataFrame,
    monitor: pd.DataFrame,
    run: pd.DataFrame,
) -> None:
    geometry = str(run.iloc[0]["geometry"])
    architecture = str(run.iloc[0]["architecture"])
    seed = int(run.iloc[0]["seed"])
    paths = partial_paths(geometry, architecture, seed)
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(frame, paths[0])
    write_csv(monitor, paths[1])
    write_csv(run, paths[2])


def load_matching_pilot_model(
    geometry: str,
    architecture: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    if not all(path.exists() for path in (PILOT_ROWS_PATH, PILOT_MONITOR_PATH, RUNS_PATH)):
        return None
    frame = pd.read_csv(PILOT_ROWS_PATH).query(
        "geometry == @geometry and architecture == @architecture and seed == @seed"
    )
    monitor = pd.read_csv(PILOT_MONITOR_PATH).query(
        "geometry == @geometry and architecture == @architecture and seed == @seed"
    )
    run = (
        pd.read_csv(RUNS_PATH)
        .query(
            "mode == 'pilot' and geometry == @geometry and architecture == @architecture and seed == @seed"
        )
        .drop(columns="mode")
    )
    if frame.empty or monitor.empty or run.empty:
        return None
    validate_completed_model(frame, monitor, run)
    return frame, monitor, run


def validation_references(case, data: np.ndarray) -> dict[float, dict[str, np.ndarray]]:
    _, omega, _ = shell_grid("validation")
    points = RADIUS * omega
    population = population_normalized_score(case.measure, points)
    return {
        sigma: {
            "points": points,
            "population": population,
            "empirical": empirical_normalized_score(data, points, sigma),
        }
        for sigma in NOISE_SCALES
    }


def test_references(case, data: np.ndarray) -> dict[float, dict[str, np.ndarray]]:
    _, omega, tangent = shell_grid("test")
    points = RADIUS * omega
    population = population_normalized_score(case.measure, points)
    return {
        sigma: {
            "points": points,
            "tangent": tangent,
            "population": population,
            "empirical": empirical_normalized_score(data, points, sigma),
        }
        for sigma in NOISE_SCALES
    }


def monitor_model(
    model: torch.nn.Module,
    references: dict[float, dict[str, np.ndarray]],
    geometry: str,
    architecture: str,
    seed: int,
    updates: int,
    training_loss_ema: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sigma, reference in references.items():
        prediction = predict_normalized_score(model, reference["points"], sigma)
        rows.append(
            {
                "geometry": geometry,
                "architecture": architecture,
                "parameter_count": parameter_count(architecture),
                "seed": seed,
                "updates": updates,
                "sigma": sigma,
                "training_loss_ema": training_loss_ema,
                "score_rms_to_population": float(
                    np.sqrt(np.mean((prediction - reference["population"]) ** 2))
                ),
                "score_rms_to_empirical": float(
                    np.sqrt(np.mean((prediction - reference["empirical"]) ** 2))
                ),
            }
        )
    return rows


def checkpoint_rows(
    model: torch.nn.Module,
    case,
    references: dict[float, dict[str, np.ndarray]],
    validation_rows: list[dict[str, object]],
    architecture: str,
    seed: int,
    dataset_seed_value: int,
    model_seed_value: int,
    updates: int,
    first_training_loss: float,
    training_loss_ema: float,
) -> list[dict[str, object]]:
    validation_at_step = {
        float(row["sigma"]): row for row in validation_rows if int(row["updates"]) == updates
    }
    truth = truth_moments(case.measure)
    truth_gap = true_toeplitz_signal_gap(case.measure)
    rows: list[dict[str, object]] = []
    for sigma, reference in references.items():
        prediction = predict_normalized_score(model, reference["points"], sigma)
        predicted_gradient = tangential_log_gradient(prediction, reference["tangent"])
        empirical_gradient = tangential_log_gradient(reference["empirical"], reference["tangent"])
        population_gradient = tangential_log_gradient(reference["population"], reference["tangent"])
        moments = estimate_moments_general(predicted_gradient, 1.0)
        empirical_moments = estimate_moments_general(empirical_gradient, 1.0)
        population_moments = estimate_moments_general(population_gradient, 1.0)
        recovery = recovery_metrics_from_moments(case.measure, moments)
        validation = validation_at_step[float(sigma)]
        rows.append(
            {
                "geometry": case.name,
                "purpose": case.purpose,
                "architecture": architecture,
                "parameter_count": parameter_count(architecture),
                "dataset_size": DATASET_SIZE,
                "seed": seed,
                "dataset_seed": dataset_seed_value,
                "model_seed": model_seed_value,
                "updates": updates,
                "sigma": sigma,
                "radius": RADIUS,
                "query_count": QUERY_COUNT,
                "true_count": len(case.measure.angles),
                "minimum_weight": float(np.min(case.measure.weights)),
                "true_toeplitz_signal_gap": truth_gap,
                "first_training_loss": first_training_loss,
                "training_loss_ema": training_loss_ema,
                "validation_score_rms_to_population": validation["score_rms_to_population"],
                "validation_score_rms_to_empirical": validation["score_rms_to_empirical"],
                "test_score_rms_to_population": float(
                    np.sqrt(np.mean((prediction - reference["population"]) ** 2))
                ),
                "test_score_rms_to_empirical": float(
                    np.sqrt(np.mean((prediction - reference["empirical"]) ** 2))
                ),
                "moment_max_error_to_population": float(
                    np.max(np.abs(moments - population_moments))
                ),
                "moment_max_error_to_empirical": float(np.max(np.abs(moments - empirical_moments))),
                "moment_max_error_to_truth": float(np.max(np.abs(moments - truth))),
                "empirical_moment_error_to_population": float(
                    np.max(np.abs(empirical_moments - population_moments))
                ),
                "population_moment_alias": float(np.max(np.abs(population_moments - truth))),
                **recovery,
            }
        )
    return rows


def run_one_model(
    case,
    case_index: int,
    architecture: str,
    seed: int,
    device: torch.device,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    dataset_seed_value = data_seed(case_index, seed)
    model_seed_value = model_seed(case_index, seed, architecture)
    data = sample_dataset(case.measure, DATASET_SIZE, dataset_seed_value)
    validation = validation_references(case, data)
    test = test_references(case, data)
    seed_everything(model_seed_value)
    model = make_model(architecture).to(device)
    clean = torch.as_tensor(data, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator(device=device)
    generator.manual_seed(model_seed_value + 7_919)
    scales = torch.tensor(NOISE_SCALES, dtype=torch.float32, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    monitor_rows: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    first_loss = math.nan
    loss_ema = math.nan
    model.train()
    for updates in range(1, MAX_UPDATES + 1):
        loss = training_batch_loss(model, optimizer, clean, scales, generator)
        if updates == 1:
            first_loss = loss
        loss_ema = loss if not math.isfinite(loss_ema) else 0.98 * loss_ema + 0.02 * loss
        if updates % EVALUATION_INTERVAL != 0:
            continue
        model.eval()
        current_monitor = monitor_model(
            model,
            validation,
            case.name,
            architecture,
            seed,
            updates,
            loss_ema,
        )
        monitor_rows.extend(current_monitor)
        if updates in REQUIRED_CHECKPOINTS:
            rows.extend(
                checkpoint_rows(
                    model,
                    case,
                    test,
                    monitor_rows,
                    architecture,
                    seed,
                    dataset_seed_value,
                    model_seed_value,
                    updates,
                    first_loss,
                    loss_ema,
                )
            )
        model.train()
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    model_monitor = pd.DataFrame(monitor_rows)
    detected_plateau = plateau_step(model_monitor)
    for row in rows:
        row["plateau_step"] = detected_plateau
        row["plateau_detected"] = detected_plateau is not None
    for row in monitor_rows:
        row["plateau_step"] = detected_plateau
        row["plateau_detected"] = detected_plateau is not None
    peak_allocated = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    peak_reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    environment = environment_record(device)
    run = {
        "geometry": case.name,
        "architecture": architecture,
        "parameter_count": parameter_count(architecture),
        "seed": seed,
        "updates": MAX_UPDATES,
        "plateau_step": detected_plateau,
        "wall_clock_seconds": elapsed,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        **environment,
    }
    del model, clean, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows, monitor_rows, run


def build_frames(
    pilot: bool,
    device: torch.device,
    shard_index: int = 0,
    shard_count: int = 1,
    cache_only: bool = False,
    reverse_tasks: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard_index must lie in [0, shard_count)")
    seeds = PILOT_SEEDS if pilot else FULL_SEEDS
    cases = geometry_cases()[:1] if pilot else geometry_cases()
    raw_rows: list[dict[str, object]] = []
    monitor_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    tasks = []
    for case_index, case in enumerate(cases):
        architectures = MAIN_ARCHITECTURES if pilot else architectures_for_geometry(case.name)
        for architecture in architectures:
            for seed in seeds:
                tasks.append((case_index, case, architecture, seed))
    if reverse_tasks:
        tasks.reverse()
    tasks = [task for index, task in enumerate(tasks) if index % shard_count == shard_index]
    total = len(tasks)
    completed = 0
    for case_index, case, architecture, seed in tasks:
        cached = None
        if not pilot:
            cached = load_partial_model(case.name, architecture, seed)
            if cached is None:
                cached = load_matching_pilot_model(case.name, architecture, seed)
                if cached is not None:
                    write_partial_model(*cached)
        if cached is not None:
            cached_frame, cached_monitor, cached_run = cached
            raw_rows.extend(cached_frame.to_dict("records"))
            monitor_rows.extend(cached_monitor.to_dict("records"))
            run_rows.extend(cached_run.to_dict("records"))
            completed += 1
            print(
                f"resumed {completed}/{total}: {case.name} {architecture} seed={seed}",
                flush=True,
            )
            continue
        if cache_only:
            raise FileNotFoundError(
                f"missing completed partial model: {case.name} {architecture} seed={seed}"
            )
        rows, monitor, run = run_one_model(case, case_index, architecture, seed, device)
        raw_rows.extend(rows)
        monitor_rows.extend(monitor)
        run_rows.append(run)
        if not pilot:
            write_partial_model(
                pd.DataFrame(rows),
                pd.DataFrame(monitor),
                pd.DataFrame([run]),
            )
        completed += 1
        print(
            f"completed {completed}/{total}: {case.name} {architecture} "
            f"seed={seed} time={run['wall_clock_seconds']:.1f}s",
            flush=True,
        )
    return pd.DataFrame(raw_rows), pd.DataFrame(monitor_rows), pd.DataFrame(run_rows)


def aggregate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "geometry",
        "purpose",
        "architecture",
        "parameter_count",
        "dataset_size",
        "updates",
        "sigma",
        "radius",
        "query_count",
        "true_count",
        "minimum_weight",
        "true_toeplitz_signal_gap",
    ]
    rows: list[dict[str, object]] = []
    continuous = (
        "validation_score_rms_to_population",
        "test_score_rms_to_population",
        "test_score_rms_to_empirical",
        "moment_max_error_to_population",
        "moment_max_error_to_truth",
        "angle_error_degrees",
        "weight_error_max",
        "toeplitz_signal_gap_estimated",
    )
    binary = (
        "count_success",
        "direction_success",
        "weight_success",
        "full_geometry_success",
    )
    for keys, group in frame.groupby(group_columns, sort=True, dropna=False):
        row = dict(zip(group_columns, keys))
        row["seeds"] = int(group["seed"].nunique())
        for column in continuous:
            finite = group[column].replace([np.inf, -np.inf], np.nan).dropna()
            mean, low, high = mean_confidence_interval(finite)
            row[f"{column}_mean"] = mean
            row[f"{column}_ci95_low"] = low
            row[f"{column}_ci95_high"] = high
            row[f"{column}_median"] = float(finite.median()) if len(finite) else np.nan
        for column in binary:
            successes = int(group[column].astype(bool).sum())
            trials = len(group)
            low, high = wilson_interval(successes, trials)
            row[f"{column}_successes"] = successes
            row[f"{column}_trials"] = trials
            row[f"{column}_rate"] = successes / trials
            row[f"{column}_wilson95_low"] = low
            row[f"{column}_wilson95_high"] = high
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values(["geometry", "architecture", "updates", "sigma"])
        .reset_index(drop=True)
    )


def selection_frame(frame: pd.DataFrame) -> pd.DataFrame:
    candidates = (
        frame[frame["updates"] >= MINIMUM_SELECTION_UPDATES]
        .groupby(["geometry", "architecture", "updates"], as_index=False)
        .agg(
            validation_score_rms_mean=("validation_score_rms_to_population", "mean"),
            seeds=("seed", "nunique"),
        )
        .sort_values(["geometry", "architecture", "validation_score_rms_mean", "updates"])
    )
    best_by_arch = candidates.groupby(["geometry", "architecture"], as_index=False).first()
    rows: list[dict[str, object]] = []
    for geometry, group in best_by_arch.groupby("geometry", sort=True):
        main = group[group["architecture"].isin(MAIN_ARCHITECTURES)].sort_values(
            ["validation_score_rms_mean", "architecture"]
        )
        selected_architecture = str(main.iloc[0]["architecture"])
        for _, candidate in group.sort_values("architecture").iterrows():
            rows.append(
                {
                    "geometry": geometry,
                    "architecture": candidate["architecture"],
                    "selected_updates": int(candidate["updates"]),
                    "validation_score_rms_mean": float(candidate["validation_score_rms_mean"]),
                    "seeds": int(candidate["seeds"]),
                    "main_selected": bool(candidate["architecture"] == selected_architecture),
                }
            )
    return pd.DataFrame(rows).sort_values(["geometry", "architecture"]).reset_index(drop=True)


def figure_data_frame(frame: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    main = frame[frame["architecture"].isin(MAIN_ARCHITECTURES)]
    model_level = main.groupby(
        ["geometry", "architecture", "updates", "seed"],
        as_index=False,
    )["validation_score_rms_to_population"].mean()
    for (architecture, updates), group in model_level.groupby(["architecture", "updates"]):
        mean, low, high = mean_confidence_interval(group["validation_score_rms_to_population"])
        rows.append(
            {
                "panel": "updates_to_validation_score",
                "geometry": "all_main_geometries",
                "architecture": architecture,
                "updates": updates,
                "seed": -1,
                "x": updates,
                "y": mean,
                "y_low": low,
                "y_high": high,
                "metric": "validation_score_rms_to_population",
            }
        )
    selected_keys = selection[selection["main_selected"]][
        ["geometry", "architecture", "selected_updates"]
    ]
    selected = frame.merge(
        selected_keys,
        left_on=["geometry", "architecture", "updates"],
        right_on=["geometry", "architecture", "selected_updates"],
        how="inner",
    )
    selected = selected[np.isclose(selected["sigma"], 0.1)]
    for _, row in selected.iterrows():
        rows.extend(
            [
                {
                    "panel": "score_to_moment",
                    "geometry": row["geometry"],
                    "architecture": row["architecture"],
                    "updates": row["updates"],
                    "seed": row["seed"],
                    "x": row["test_score_rms_to_population"],
                    "y": row["moment_max_error_to_truth"],
                    "y_low": np.nan,
                    "y_high": np.nan,
                    "metric": "moment_max_error_to_truth",
                },
                {
                    "panel": "moment_to_count",
                    "geometry": row["geometry"],
                    "architecture": row["architecture"],
                    "updates": row["updates"],
                    "seed": row["seed"],
                    "x": row["moment_max_error_to_truth"],
                    "y": float(bool(row["count_success"])),
                    "y_low": np.nan,
                    "y_high": np.nan,
                    "metric": "count_success",
                },
                {
                    "panel": "moment_to_full",
                    "geometry": row["geometry"],
                    "architecture": row["architecture"],
                    "updates": row["updates"],
                    "seed": row["seed"],
                    "x": row["moment_max_error_to_truth"],
                    "y": float(bool(row["full_geometry_success"])),
                    "y_low": np.nan,
                    "y_high": np.nan,
                    "metric": "full_geometry_success",
                },
            ]
        )
    controls = frame[
        frame["geometry"].isin(CAPACITY_CONTROL_GEOMETRIES) & np.isclose(frame["sigma"], 0.1)
    ].merge(
        selection[["geometry", "architecture", "selected_updates"]],
        left_on=["geometry", "architecture", "updates"],
        right_on=["geometry", "architecture", "selected_updates"],
        how="inner",
    )
    for (geometry, architecture), group in controls.groupby(["geometry", "architecture"]):
        mean, low, high = mean_confidence_interval(group["test_score_rms_to_population"])
        rows.append(
            {
                "panel": "capacity_control",
                "geometry": geometry,
                "architecture": architecture,
                "updates": int(group["updates"].iloc[0]),
                "seed": -1,
                "x": parameter_count(architecture),
                "y": mean,
                "y_low": low,
                "y_high": high,
                "metric": "test_score_rms_to_population",
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["panel", "geometry", "architecture", "updates", "seed"])
        .reset_index(drop=True)
    )


def render_figure(figure_data: pd.DataFrame, path: Path) -> None:
    colors = {
        "plain": CATEGORICAL[0],
        "residual": CATEGORICAL[3],
        LARGE_ARCHITECTURE: CATEGORICAL[4],
    }
    markers = {"plain": "o", "residual": "s", LARGE_ARCHITECTURE: "^"}
    linestyles = {"plain": "-", "residual": "--", LARGE_ARCHITECTURE: ":"}
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(183 / 25.4, 135 / 25.4),
        constrained_layout=True,
    )
    ax = axes[0, 0]
    panel = figure_data[figure_data["panel"] == "updates_to_validation_score"]
    for architecture, group in panel.groupby("architecture"):
        group = group.sort_values("updates")
        ax.plot(
            group["x"],
            group["y"],
            marker=markers[architecture],
            linestyle=linestyles[architecture],
            linewidth=1.2,
            markersize=3.5,
            color=colors[architecture],
            label=architecture,
        )
        ax.fill_between(
            group["x"], group["y_low"], group["y_high"], color=colors[architecture], alpha=0.16
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="optimizer updates (log scale)",
        ylabel="validation normalized-score RMS (log scale)",
        title="Training convergence",
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    ax = axes[0, 1]
    panel = figure_data[figure_data["panel"] == "score_to_moment"]
    for architecture, group in panel.groupby("architecture"):
        ax.scatter(
            group["x"],
            group["y"],
            marker=markers[architecture],
            s=14,
            alpha=0.7,
            color=colors[architecture],
            label=architecture,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="test normalized-score RMS (log scale)",
        ylabel="maximum moment error (log scale)",
        title="Score-to-moment propagation",
    )

    ax = axes[1, 0]
    count = figure_data[figure_data["panel"] == "moment_to_count"].copy()
    full = figure_data[figure_data["panel"] == "moment_to_full"].copy()
    count["display"] = count["y"] + 0.025
    full["display"] = full["y"] - 0.025
    ax.scatter(
        count["x"],
        count["display"],
        marker="o",
        s=14,
        alpha=0.65,
        color=CATEGORICAL[0],
        label="count",
    )
    ax.scatter(
        full["x"],
        full["display"],
        marker="x",
        s=18,
        alpha=0.65,
        color=CATEGORICAL[1],
        label="full geometry",
    )
    ax.set(
        xscale="log",
        xlabel="maximum moment error (log scale)",
        ylabel="seed-level outcome",
        yticks=[0, 1],
        yticklabels=["fail", "pass"],
        title="Moment error and recovery",
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    ax = axes[1, 1]
    panel = figure_data[figure_data["panel"] == "capacity_control"]
    positions = {name: index for index, name in enumerate(CAPACITY_CONTROL_GEOMETRIES)}
    offsets = {"plain": -0.22, "residual": 0.0, LARGE_ARCHITECTURE: 0.22}
    for architecture, group in panel.groupby("architecture"):
        x = np.array([positions[name] + offsets[architecture] for name in group["geometry"]])
        yerr = np.vstack((group["y"] - group["y_low"], group["y_high"] - group["y"]))
        ax.errorbar(
            x,
            group["y"],
            yerr=yerr,
            fmt="o",
            capsize=3,
            color=colors[architecture],
            label=architecture,
        )
    ax.set_xticks(
        list(positions.values()),
        [name.replace("balanced_", "") for name in positions],
        rotation=15,
        ha="right",
    )
    ax.set(yscale="log", ylabel="test normalized-score RMS (log scale)", title="Capacity control")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    for label, panel_ax in zip("abcd", axes.flat):
        panel_ax.text(
            -0.14,
            1.05,
            label,
            transform=panel_ax.transAxes,
            fontsize=9,
            fontweight="bold",
            va="top",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def latex_table(frame: pd.DataFrame, selection: pd.DataFrame) -> str:
    keys = selection[selection["main_selected"]][["geometry", "architecture", "selected_updates"]]
    selected = frame.merge(
        keys,
        left_on=["geometry", "architecture", "updates"],
        right_on=["geometry", "architecture", "selected_updates"],
        how="inner",
    )
    selected = selected[np.isclose(selected["sigma"], 0.1)]
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Geometry & Arch. & Updates & Score RMS & Moment err. & Count & Full \\",
        r"\midrule",
    ]
    display_names = {
        "balanced_clustered_four": "clustered four",
        "regular_y": "regular Y",
        "weak_four": "weak four",
        "weak_y": "weak Y",
    }
    for (geometry, architecture, updates), group in selected.groupby(
        ["geometry", "architecture", "updates"], sort=True
    ):
        lines.append(
            f"{display_names[geometry]} & {architecture} & {int(updates):,} & "
            f"{group['test_score_rms_to_population'].mean():.3g} & "
            f"{group['moment_max_error_to_truth'].mean():.3g} & "
            f"{int(group['count_success'].sum())}/{len(group)} & "
            f"{int(group['full_geometry_success'].sum())}/{len(group)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def latex_constants(
    frame: pd.DataFrame,
    selection: pd.DataFrame,
    runs: pd.DataFrame,
) -> str:
    keys = selection[selection["main_selected"]][["geometry", "architecture", "selected_updates"]]
    selected = frame.merge(
        keys,
        left_on=["geometry", "architecture", "updates"],
        right_on=["geometry", "architecture", "selected_updates"],
        how="inner",
    )
    selected = selected[np.isclose(selected["sigma"], 0.1)]
    baseline = frame[np.isclose(frame["sigma"], 0.1) & (frame["updates"] == 5_000)][
        [
            "geometry",
            "architecture",
            "seed",
            "test_score_rms_to_population",
            "test_score_rms_to_empirical",
            "moment_max_error_to_empirical",
            "moment_max_error_to_truth",
        ]
    ]
    paired = selected.merge(
        baseline,
        on=["geometry", "architecture", "seed"],
        suffixes=("_selected", "_5k"),
    )
    divergent = (
        paired.test_score_rms_to_population_selected < paired.test_score_rms_to_population_5k
    ) & (paired.moment_max_error_to_truth_selected > paired.moment_max_error_to_truth_5k)
    empirical = (
        paired.test_score_rms_to_empirical_selected < paired.test_score_rms_to_empirical_5k
    ) & (paired.moment_max_error_to_empirical_selected > paired.moment_max_error_to_empirical_5k)
    group_means = paired.groupby("geometry")[
        [
            "test_score_rms_to_population_selected",
            "test_score_rms_to_population_5k",
            "moment_max_error_to_truth_selected",
            "moment_max_error_to_truth_5k",
        ]
    ].mean()
    score_improvement = 100.0 * (
        1.0
        - group_means["test_score_rms_to_population_selected"]
        / group_means["test_score_rms_to_population_5k"]
    )
    moment_improvement = 100.0 * (
        1.0
        - group_means["moment_max_error_to_truth_selected"]
        / group_means["moment_max_error_to_truth_5k"]
    )
    full_runs = runs[runs["mode"] == "full"]
    plateau_rate = 100.0 * full_runs["plateau_step"].notna().mean()
    parameter_counts = full_runs.groupby("architecture")["parameter_count"].first()
    main_runs = full_runs[full_runs["architecture"].isin(MAIN_ARCHITECTURES)]
    capacity_runs = full_runs[full_runs["architecture"] == LARGE_ARCHITECTURE]
    selected_outcomes = selected.groupby("geometry").agg(
        seeds=("seed", "nunique"),
        count_successes=("count_success", "sum"),
        full_successes=("full_geometry_success", "sum"),
    )
    seed_count = int(selected_outcomes["seeds"].iloc[0])
    full_success_min = int(selected_outcomes["full_successes"].min())
    full_success_max = int(selected_outcomes["full_successes"].max())
    weak_y_count = int(selected_outcomes.loc["weak_y", "count_successes"])
    selected_updates = selection.loc[selection["main_selected"], "selected_updates"].unique()
    if len(selected_updates) != 1:
        raise AssertionError("main selections do not share one checkpoint")
    lines = [
        rf"\providecommand{{\ConvergenceModels}}{{{len(full_runs):,}}}",
        rf"\providecommand{{\ConvergenceMainModels}}{{{len(main_runs):,}}}",
        rf"\providecommand{{\ConvergenceCapacityModels}}{{{len(capacity_runs):,}}}",
        rf"\providecommand{{\ConvergenceGeometryCount}}{{{selected_outcomes.shape[0]:,}}}",
        rf"\providecommand{{\ConvergenceCapacityGeometryCount}}{{{capacity_runs['geometry'].nunique():,}}}",
        rf"\providecommand{{\ConvergenceSeedCount}}{{{seed_count:,}}}",
        rf"\providecommand{{\ConvergenceSelectedUpdates}}{{{int(selected_updates[0]):,}}}",
        rf"\providecommand{{\ConvergencePlainParameters}}{{{int(parameter_counts['plain']):,}}}",
        rf"\providecommand{{\ConvergenceResidualParameters}}{{{int(parameter_counts['residual']):,}}}",
        rf"\providecommand{{\ConvergenceLargeParameters}}{{{int(parameter_counts[LARGE_ARCHITECTURE]):,}}}",
        rf"\providecommand{{\ConvergenceUpdates}}{{{int(full_runs['updates'].sum()):,}}}",
        rf"\providecommand{{\ConvergenceWallHours}}{{{full_runs['wall_clock_seconds'].sum() / 3600.0:.2f}}}",
        rf"\providecommand{{\ConvergencePlateauRate}}{{{plateau_rate:.0f}\%}}",
        rf"\providecommand{{\ConvergenceScoreImprovementMin}}{{{score_improvement.min():.1f}\%}}",
        rf"\providecommand{{\ConvergenceScoreImprovementMax}}{{{score_improvement.max():.1f}\%}}",
        rf"\providecommand{{\ConvergenceMomentImprovementMin}}{{{moment_improvement.min():.1f}\%}}",
        rf"\providecommand{{\ConvergenceMomentImprovementMax}}{{{moment_improvement.max():.1f}\%}}",
        rf"\providecommand{{\ConvergenceFullSuccessRange}}{{{full_success_min}--{full_success_max}/{seed_count}}}",
        rf"\providecommand{{\ConvergenceWeakYCount}}{{{weak_y_count}/{seed_count}}}",
        rf"\providecommand{{\ConvergencePairedRuns}}{{{len(paired)}}}",
        rf"\providecommand{{\ConvergenceDivergentRuns}}{{{divergent.sum()}}}",
        rf"\providecommand{{\ConvergenceDivergentEmpirical}}{{{(divergent & empirical).sum()}}}",
        "",
    ]
    return "\n".join(lines)


def write_full_outputs(
    frame: pd.DataFrame,
    monitor: pd.DataFrame,
    runs: pd.DataFrame,
) -> None:
    aggregate = aggregate_frame(frame)
    selection = selection_frame(frame)
    figure_data = figure_data_frame(frame, selection)
    write_csv(frame, ROWS_PATH)
    write_csv(monitor, MONITOR_PATH)
    write_csv(aggregate, AGGREGATE_PATH)
    write_csv(selection, SELECTION_PATH)
    if RUNS_PATH.exists():
        existing = pd.read_csv(RUNS_PATH)
        existing = existing[existing.get("mode", "") != "full"]
        runs = pd.concat([existing, runs.assign(mode="full")], ignore_index=True)
    else:
        runs = runs.assign(mode="full")
    write_csv(runs, RUNS_PATH)
    write_csv(figure_data, FIGURE_DATA_PATH)
    TABLE_PATH.write_text(latex_table(frame, selection), encoding="utf-8", newline="")
    CONSTANTS_PATH.write_text(latex_constants(frame, selection, runs), encoding="utf-8", newline="")
    render_figure(figure_data, FIGURE_PATH)


def write_pilot_outputs(frame: pd.DataFrame, monitor: pd.DataFrame, runs: pd.DataFrame) -> None:
    write_csv(frame, PILOT_ROWS_PATH)
    write_csv(monitor, PILOT_MONITOR_PATH)
    if RUNS_PATH.exists():
        existing = pd.read_csv(RUNS_PATH)
        existing = existing[existing.get("mode", "") != "pilot"]
        runs = pd.concat([existing, runs.assign(mode="pilot")], ignore_index=True)
    else:
        runs = runs.assign(mode="pilot")
    write_csv(runs, RUNS_PATH)


def check_outputs() -> None:
    required = (
        ORIGINAL / ROWS_PATH.name,
        ORIGINAL / MONITOR_PATH.name,
        ORIGINAL / AGGREGATE_PATH.name,
        ORIGINAL / SELECTION_PATH.name,
        ORIGINAL / RUNS_PATH.name,
        ORIGINAL / FIGURE_DATA_PATH.name,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing convergence outputs: " + ", ".join(missing))
    frame = pd.read_csv(ORIGINAL / ROWS_PATH.name)
    monitor = pd.read_csv(ORIGINAL / MONITOR_PATH.name)
    if frame.empty or monitor.empty:
        raise AssertionError("convergence rows and monitor must be nonempty")
    expected_updates = set(REQUIRED_CHECKPOINTS)
    if set(frame["updates"].unique()) != expected_updates:
        raise AssertionError("saved checkpoint set differs from the frozen protocol")
    grouped = monitor.groupby(["geometry", "architecture", "seed"])["updates"]
    for _, updates in grouped:
        values = updates.to_numpy(int)
        unique = np.unique(values)
        if not np.all(np.diff(unique) == EVALUATION_INTERVAL):
            raise AssertionError("monitor checkpoint numbering is not monotone by 500")
    validation_phi, _, _ = shell_grid("validation")
    test_phi, _, _ = shell_grid("test")
    circular = np.mod(validation_phi[:, None] - test_phi[None, :], 2.0 * math.pi)
    if np.min(np.minimum(circular, 2.0 * math.pi - circular)) < 1e-12:
        raise AssertionError("validation and test queries overlap")
    selection = selection_frame(frame)
    frame_equal_file(aggregate_frame(frame), ORIGINAL / AGGREGATE_PATH.name)
    frame_equal_file(selection, ORIGINAL / SELECTION_PATH.name)
    frame_equal_file(figure_data_frame(frame, selection), ORIGINAL / FIGURE_DATA_PATH.name)
    runs = pd.read_csv(ORIGINAL / RUNS_PATH.name)
    full_runs = runs.query("mode == 'full'")
    expected_models = sum(
        len(architectures_for_geometry(case.name)) * len(FULL_SEEDS) for case in geometry_cases()
    )
    if len(full_runs) != expected_models:
        raise AssertionError("full run table has the wrong model count")
    if not (full_runs["updates"] == MAX_UPDATES).all():
        raise AssertionError("not every model reached 50k updates")
    print("Learned-score convergence outputs are internally consistent.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--figure",
        action="store_true",
        help="Plot the published CSV without running the experiment",
    )
    parser.add_argument("--partial-only", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--reverse-tasks",
        action="store_true",
        help="process the deterministic task list from the tail for work stealing",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if sum(bool(value) for value in (args.pilot, args.check, args.finalize, args.figure)) > 1:
        parser.error("choose one of --pilot, --check, --finalize or --figure")
    if args.partial_only and (args.pilot or args.check or args.finalize or args.figure):
        parser.error("--partial-only is only valid for a full training shard")
    if args.finalize and (args.shard_index != 0 or args.shard_count != 1):
        parser.error("--finalize cannot be combined with sharding")
    if args.reverse_tasks and (args.pilot or args.check or args.finalize or args.figure):
        parser.error("--reverse-tasks is only valid for full partial generation")
    if args.shard_count != 1 and not args.partial_only:
        parser.error("sharded training requires --partial-only")
    if args.figure:
        render_figure(pd.read_csv(ORIGINAL / FIGURE_DATA_PATH.name), FIGURE_PATH)
        print(f"Wrote {FIGURE_PATH}")
        return
    if args.check:
        check_outputs()
        return
    device = resolve_device(args.device)
    frame, monitor, runs = build_frames(
        args.pilot,
        device,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        cache_only=args.finalize,
        reverse_tasks=args.reverse_tasks,
    )
    if args.pilot:
        write_pilot_outputs(frame, monitor, runs)
        print(f"Wrote {PILOT_ROWS_PATH}")
    elif args.partial_only:
        print(
            f"Completed shard {args.shard_index}/{args.shard_count}; "
            "partial model files are ready for finalization."
        )
    else:
        write_full_outputs(frame, monitor, runs)
        print(f"Wrote {ROWS_PATH}")


if __name__ == "__main__":
    main()

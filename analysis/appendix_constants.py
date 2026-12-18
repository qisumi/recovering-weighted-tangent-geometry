"""Recompute scalar manuscript constants from released CSV results."""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logsumexp, roots_legendre

if __package__:
    from .paths import ORIGINAL, RUNS, compare_csv
else:
    from paths import ORIGINAL, RUNS, compare_csv


OUTPUT_PATH = RUNS / "appendix_constants.csv"


def arc_speed_scaled(t: float, squared_ratio: float) -> float:
    return math.sqrt((2.0 * t * t + squared_ratio) / (t * t + squared_ratio))


def arc_second_moment(squared_ratio: float) -> float:
    def denominator(t: float) -> float:
        return arc_speed_scaled(t, squared_ratio) * math.exp(-t * t)

    def numerator(t: float) -> float:
        return t * t * denominator(t)

    denominator_value = (
        2.0 * quad(denominator, 0.0, np.inf, epsabs=2e-13, epsrel=2e-13, limit=400)[0]
    )
    numerator_value = 2.0 * quad(numerator, 0.0, np.inf, epsabs=2e-13, epsrel=2e-13, limit=400)[0]
    return numerator_value / denominator_value


def arc_critical_values() -> dict[str, float]:
    def critical_function(squared_ratio: float) -> float:
        return arc_second_moment(squared_ratio) + squared_ratio - 1.0

    squared_ratio = brentq(
        critical_function,
        math.sqrt(2.0) - 1.0,
        0.5,
        xtol=1e-14,
        rtol=1e-14,
    )
    ratio = math.sqrt(squared_ratio)
    return {
        "critical_squared_delta_over_sigma": squared_ratio,
        "critical_delta_over_sigma": ratio,
        "critical_sigma_over_delta": 1.0 / ratio,
        "analytic_derivative_lower_bound": (
            1.0 - (math.sqrt(2.0) - 1.0) / 4.0 * math.sqrt(3.0 * math.sqrt(2.0) / 4.0)
        ),
    }


def compact_far_field_values(
    sigma: float = 0.05,
    half_length: float = 1.0,
    query_y: float = 3.0,
) -> dict[str, float]:
    nodes, weights = roots_legendre(480)
    t = half_length * nodes
    quadrature_weights = half_length * weights
    log_weights = []
    support_x = []
    support_y = []
    for sign in (+1.0, -1.0):
        branch_y = sign * t
        exponent = -(t * t + (query_y - branch_y) ** 2) / (2.0 * sigma * sigma)
        log_weights.append(np.log(quadrature_weights / (4.0 * half_length)) + exponent)
        support_x.append(t)
        support_y.append(branch_y)
    all_log_weights = np.concatenate(log_weights)
    all_x = np.concatenate(support_x)
    all_y = np.concatenate(support_y)
    log_mass = float(logsumexp(all_log_weights))
    posterior = np.exp(all_log_weights - log_mass)
    mean = np.array(
        [
            float(np.sum(posterior * all_x)),
            float(np.sum(posterior * all_y)),
        ]
    )
    score = (mean - np.array([0.0, query_y])) / (sigma * sigma)
    log_density = -math.log(2.0 * math.pi * sigma * sigma) + log_mass
    return {
        "sigma": sigma,
        "half_length": half_length,
        "query_y": query_y,
        "log10_density": log_density / math.log(10.0),
        "score_norm": float(np.linalg.norm(score)),
    }


def loglog_slope(frame: pd.DataFrame, column: str) -> float:
    medians = frame.groupby("coverage")[column].median()
    selected = medians[medians.index >= 32.0]
    return float(np.polyfit(np.log(selected.index), np.log(selected), 1)[0])


def model_totals(frame: pd.DataFrame) -> tuple[int, int]:
    count = 0
    updates = 0
    learned = frame[~frame["source"].isin(("population", "empirical_kde"))]
    for source, group in learned.groupby("source"):
        keys = ["dataset_size", "width", "seed", "steps"]
        if source.startswith("specialist"):
            keys.append("sigma")
        models = group.drop_duplicates(keys)
        count += len(models)
        updates += int(models["steps"].sum())
    return count, updates


def weighted_rate(frame: pd.DataFrame, column: str) -> float:
    return float(np.average(frame[column], weights=frame["trials"]))


def experiment_statistics() -> dict[str, float | int]:
    finite = pd.read_csv(ORIGINAL / "finite_query_sweep.csv")
    certificate = pd.read_csv(ORIGINAL / "certificate_execution_sweep.csv")
    empirical = pd.read_csv(ORIGINAL / "empirical_kde_rows.csv")
    sensitivity = pd.read_csv(ORIGINAL / "learned_score_sensitivity_rows.csv")
    sensitivity_aggregate = pd.read_csv(ORIGINAL / "learned_score_sensitivity_aggregate.csv")
    evaluation = pd.read_csv(ORIGINAL / "learned_score_evaluation_rows.csv")
    evaluation_long = pd.read_csv(ORIGINAL / "learned_score_evaluation_long.csv")
    sensitivity_runs = pd.read_csv(ORIGINAL / "learned_score_sensitivity_runs.csv").set_index(
        "mode"
    )
    evaluation_runs = pd.read_csv(ORIGINAL / "learned_score_evaluation_runs.csv").set_index("mode")

    localization = finite[
        (finite["experiment"] == "localization")
        & np.isclose(finite["radius"], 3.0)
        & (finite["query_count"] == 32)
    ]
    center_curve = (
        localization.groupby("center_offset_norm")
        .apply(lambda group: weighted_rate(group, "success_rate"), include_groups=False)
        .sort_index()
    )
    perfect_offsets = center_curve[center_curve == 1.0]
    first_degraded = center_curve[center_curve < 1.0].index[0]

    coverage = empirical[empirical["experiment"] == "coverage"]
    perturbation = empirical[empirical["experiment"] == "perturbation"]
    coverage_reported = coverage[~coverage["rank_gate_abstained"].astype(bool)]
    perturbation_reported = perturbation[~perturbation["rank_gate_abstained"].astype(bool)]
    heldout = coverage[coverage["group"] == "heldout"]
    heldout_rates = {
        int(value): float(group["blind_success"].mean())
        for value, group in heldout.groupby("coverage")
        if value in (256.0, 512.0, 1024.0)
    }
    perturbation_rates = perturbation.groupby(["perturbation", "coverage"])["blind_success"].mean()

    seed_count = int(evaluation["seed"].nunique())
    parameters = (
        evaluation[evaluation["source"].str.startswith("learned")]
        .groupby("architecture")["parameter_count"]
        .first()
    )
    standard_models = evaluation[evaluation["source"] == "learned_standard"].drop_duplicates(
        ["geometry", "architecture", "dataset_size", "seed", "steps"]
    )
    long_models = evaluation[evaluation["source"] == "learned_long"].drop_duplicates(
        ["geometry", "architecture", "dataset_size", "seed", "steps"]
    )
    evaluation_updates = int(standard_models["steps"].sum() + long_models["steps"].sum())
    stagewise_geometries = []
    for geometry, group in evaluation_long.groupby("geometry"):
        if (group["long_count_success_rate"] >= 0.8).all() and (
            group["long_full_success_rate"] <= 0.4
        ).all():
            stagewise_geometries.append(geometry)
    stagewise = evaluation_long[evaluation_long["geometry"].isin(stagewise_geometries)]

    empirical_sensitivity = sensitivity_aggregate[
        sensitivity_aggregate["source"] == "empirical_kde"
    ]
    learned_sensitivity = sensitivity_aggregate[
        sensitivity_aggregate["source"].isin(("specialist", "time_conditioned"))
    ]
    standard_join = learned_sensitivity.merge(
        empirical_sensitivity[["dataset_size", "width", "sigma", "success_rate"]].rename(
            columns={"success_rate": "empirical_success_rate"}
        ),
        on=["dataset_size", "width", "sigma"],
        how="left",
    )
    undercount_settings = standard_join[
        (standard_join["empirical_success_rate"] >= 0.8)
        & (standard_join["undercount_rate"] >= 0.6 - 1e-12)
    ]
    long_sensitivity = sensitivity_aggregate[
        sensitivity_aggregate["source"].isin(("specialist_long", "time_conditioned_long"))
    ]
    long_join = long_sensitivity.merge(
        empirical_sensitivity[["dataset_size", "width", "sigma", "success_rate"]].rename(
            columns={"success_rate": "empirical_success_rate"}
        ),
        on=["dataset_size", "width", "sigma"],
        how="left",
    )
    long_distortion = long_join[
        (long_join["empirical_success_rate"] >= 0.8) & (long_join["success_rate"] <= 0.4)
    ]

    sensitivity_models, sensitivity_updates = model_totals(sensitivity)
    full_wall_seconds = (
        float(sensitivity_runs.loc["full", "wall_clock_seconds"]),
        float(evaluation_runs.loc["full", "wall_clock_seconds"]),
    )

    def long_count(geometry: str, architecture: str) -> int:
        value = evaluation_long[
            (evaluation_long["geometry"] == geometry)
            & (evaluation_long["architecture"] == architecture)
        ]["long_count_success_rate"].iloc[0]
        return round(seed_count * value)

    return {
        "finite_query_trials": int(finite["trials"].sum()),
        "finite_conditioning_trials": int(
            finite.loc[finite["experiment"] == "conditioning", "trials"].sum()
        ),
        "finite_localization_trials": int(
            finite.loc[finite["experiment"] == "localization", "trials"].sum()
        ),
        "certificate_execution_trials": len(certificate),
        "empirical_trials": len(empirical),
        "coverage_trials": len(coverage),
        "perturbation_trials": len(perturbation),
        "coverage_non_abstaining": len(coverage_reported),
        "coverage_correct_non_abstaining": int(coverage_reported["success"].sum()),
        "perturbation_non_abstaining": len(perturbation_reported),
        "perturbation_correct_non_abstaining": int(perturbation_reported["success"].sum()),
        "score_coverage_slope": loglog_slope(coverage, "score_error_rms"),
        "moment_coverage_slope": loglog_slope(coverage, "moment_error_max"),
        "heldout_blind_success_256": heldout_rates[256],
        "heldout_blind_success_512": heldout_rates[512],
        "heldout_blind_success_1024": heldout_rates[1024],
        "perturbation_blind_success_min": float(perturbation_rates.min()),
        "perturbation_blind_success_max": float(perturbation_rates.max()),
        "center_perfect_max_offset": float(perfect_offsets.index.max()),
        "center_perfect_success_rate": 1.0,
        "center_first_degraded_offset": float(first_degraded),
        "center_first_degraded_success_rate": float(center_curve.loc[first_degraded]),
        "learned_seed_count": seed_count,
        "learned_plain_parameter_count": int(parameters["plain"]),
        "learned_residual_parameter_count": int(parameters["residual"]),
        "learned_standard_model_count": len(standard_models),
        "learned_long_model_count": len(long_models),
        "learned_evaluation_rows": len(evaluation),
        "learned_optimizer_updates": evaluation_updates,
        "learned_total_model_count": sensitivity_models + len(standard_models) + len(long_models),
        "learned_total_optimizer_updates": sensitivity_updates + evaluation_updates,
        "sensitivity_wall_clock_seconds": full_wall_seconds[0],
        "learned_evaluation_wall_clock_seconds": full_wall_seconds[1],
        "learned_total_wall_clock_seconds": sum(full_wall_seconds),
        "learned_peak_cuda_reserved_bytes": int(
            max(
                sensitivity_runs.loc["full", "peak_cuda_reserved_bytes"],
                evaluation_runs.loc["full", "peak_cuda_reserved_bytes"],
            )
        ),
        "sensitivity_cpu_pilot_seconds": float(sensitivity_runs.loc["pilot", "wall_clock_seconds"]),
        "learned_evaluation_cpu_pilot_seconds": float(
            evaluation_runs.loc["pilot", "wall_clock_seconds"]
        ),
        "sensitivity_cpu_pilot_updates": int(sensitivity_runs.loc["pilot", "optimizer_updates"]),
        "learned_evaluation_cpu_pilot_updates": int(
            evaluation_runs.loc["pilot", "optimizer_updates"]
        ),
        "learned_stagewise_geometry_count": len(stagewise_geometries),
        "learned_stagewise_count_floor": round(
            seed_count * stagewise["long_count_success_rate"].min()
        ),
        "learned_stagewise_full_ceiling": round(
            seed_count * stagewise["long_full_success_rate"].max()
        ),
        "cluster_plain_long_count": long_count("balanced_clustered_four", "plain"),
        "cluster_residual_long_count": long_count("balanced_clustered_four", "residual"),
        "weak_four_plain_long_count": long_count("weak_four", "plain"),
        "weak_four_residual_long_count": long_count("weak_four", "residual"),
        "weak_y_plain_long_count": long_count("weak_y", "plain"),
        "weak_y_residual_long_count": long_count("weak_y", "residual"),
        "sensitivity_undercount_setting_count": len(undercount_settings),
        "sensitivity_undercount_seed_count": round(
            seed_count * undercount_settings["undercount_rate"].min()
        ),
        "sensitivity_long_control_count": len(long_distortion),
        "sensitivity_long_failure_min": float((1.0 - long_distortion["success_rate"]).min()),
        "sensitivity_long_failure_max": float((1.0 - long_distortion["success_rate"]).max()),
    }


def build_frame() -> pd.DataFrame:
    sections = {
        "arc_hessian_detector": arc_critical_values(),
        "compact_far_field": compact_far_field_values(),
        "experiment_statistics": experiment_statistics(),
    }
    rows = [
        {"section": section, "name": name, "value": value}
        for section, values in sections.items()
        for name, value in values.items()
    ]
    return pd.DataFrame(rows)


def csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")


def check_output() -> None:
    compare_csv(OUTPUT_PATH, build_frame())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_output()
        print("Appendix constants CSV matches the released results.")
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(csv_text(build_frame()), encoding="utf-8", newline="")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

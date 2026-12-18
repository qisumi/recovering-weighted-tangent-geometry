"""Recompute eleven sets of paper results without fitting any models."""

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.paths import ORIGINAL
from experiments.scale_and_convergence import evaluate
from scripts import tables
from scripts.tables import close, num, read, require


def fit_slope(x, y):
    x0, y0 = mean(x), mean(y)
    numerator = math.fsum((u - x0) * (v - y0) for u, v in zip(x, y))
    return numerator / math.fsum((u - x0) ** 2 for u in x)


def shell_and_bias():
    (metrics,) = read(ORIGINAL / "shell_hessian_metrics.csv", 1)
    close(metrics["hessian_operator_difference"], 0)
    close(metrics["max_tangential_log_gradient_difference"], 2.315337852316349)
    bias = read(ORIGINAL / "tangent_bias_rate.csv", 28)
    fits = read(ORIGINAL / "tangent_bias_rate_aggregate.csv", 4)
    for fit in fits:
        points = [r for r in bias if r["family"] == fit["family"] and num(r, "sigma") <= 0.05]
        x = [math.log(num(r, "sigma")) for r in points]
        y = [math.log(num(r, "score_ratio_l2_error_max")) for r in points]
        close(fit_slope(x, y), fit["score_ratio_slope"])
    require(
        [round(num(r, "score_ratio_slope"), 3) for r in fits] == [0.486, 0.741, 0.994, 0.995],
        "Bias exponents",
    )


def finite_queries():
    trials = Counter()
    for r in read(ORIGINAL / "finite_query_sweep.csv", 8724):
        trials[r["experiment"]] += int(r["trials"])
    require(trials == {"conditioning": 103680, "localization": 672}, "Finite-query sweeps")


def coverage():
    rows = read(ORIGINAL / "empirical_kde_rows.csv", 6528)
    constants = {r["name"]: num(r, "value") for r in read(ORIGINAL / "appendix_constants.csv", 62)}
    groups = defaultdict(list)
    for exp, expected in [("coverage", (4480, 810, 791)), ("perturbation", (2048, 413, 413))]:
        sample = [r for r in rows if r["experiment"] == exp]
        accepted = [r for r in sample if r["rank_gate_abstained"] == "False"]
        require(
            (len(sample), len(accepted), sum(r["success"] == "True" for r in accepted)) == expected,
            exp,
        )
    for row in rows:
        if row["experiment"] == "coverage" and num(row, "coverage") >= 32:
            groups[num(row, "coverage")].append(row)
    for field, key, target in [
        ("score_error_rms", "score", -0.490),
        ("moment_error_max", "moment", -0.499),
    ]:
        slope = fit_slope(
            [math.log(n) for n in groups],
            [math.log(median(num(r, field) for r in g)) for g in groups.values()],
        )
        close(slope, constants[key + "_coverage_slope"])
        require(round(slope, 3) == target, field)


def cross_geometry():
    rows = [
        r
        for r in read(ORIGINAL / "learned_score_evaluation_rows.csv", 520)
        if r["source"] == "learned_long"
    ]
    require(
        len(rows) == 40 and sum(r["count_success"] == "True" for r in rows) == 34,
        "Cross-geometry counts",
    )
    for entry in read(ORIGINAL / "learned_score_threshold_sensitivity.csv", 9):
        a, w = num(entry, "angle_tolerance_degrees"), num(entry, "weight_tolerance")
        wins = sum(
            r["count_success"] == "True"
            and num(r, "angle_error_degrees") <= a
            and num(r, "weight_error_max") <= w
            for r in rows
        )
        require(
            wins == int(entry["successes"]) and int(entry["trials"]) == len(rows), "Threshold sweep"
        )
        if (a, w) == (5, 0.05):
            require(wins == 6, "5k full recovery")


def main():
    checks = [
        (shell_and_bias, "Hessian collision and four tangent-bias rates"),
        (finite_queries, "104,352 finite-query trials"),
        (tables.certificates, "336 certificate trials at seven error bounds"),
        (coverage, "6,528 KDE trials; coverage slopes -0.490 and -0.499"),
        (tables.calibration, "265 calibration and reconstruction rows; 20/20 exact 3D cones"),
        (tables.paired, "estimated inputs: planar 94/96, spherical 16, 19 and 20 of 20"),
        (tables.learned5, "5D moment errors: medians 0.131 and 0.103 over five networks"),
        (cross_geometry, "5k cross-geometry: count 34/40, full 6/40"),
        (tables.spectrum, "1k to 5k: 4/20 divergent pairs, 3/4 with a worse score mode"),
        (
            tables.training,
            "110 full runs and four pilots; 5k to 50k: 10/40 divergent, 7/10 also vs KDE",
        ),
        (evaluate, "50k plain MLPs: 10, 19 and 20 of 40 fixed, 25/40 selected"),
    ]
    for i, (check, description) in enumerate(checks, 1):
        check()
        print(f"[{i:2d}/{len(checks)}] {description}")
    print("All checks passed.")


if __name__ == "__main__":
    main()

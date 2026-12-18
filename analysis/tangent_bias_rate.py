"""Executable tangent-bias sweeps for planar C^{1,beta} branch junctions."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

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

CATEGORICAL = ("#2166AC", "#B2182B", "#1B7837", "#F1A340")

ROWS_PATH = RUNS / "tangent_bias_rate.csv"
AGGREGATE_PATH = RUNS / "tangent_bias_rate_aggregate.csv"
FIGURE_DATA_PATH = RUNS / "tangent_bias_rate_figure_data.csv"
FIGURE_PATH = RUNS / "tangent_bias_rate.pdf"

SIGMAS = 0.2 * 0.5 ** np.arange(7)
FIT_SIGMA_MAX = 0.05
INTEGRATION_CAP = 14.0
INTEGRATION_ORDER = 512


@dataclass(frozen=True)
class BranchFamily:
    name: str
    beta: float
    angles: np.ndarray
    base_weights: np.ndarray
    curvature_coefficients: np.ndarray
    density_coefficients: np.ndarray
    description: str


def branch_families() -> tuple[BranchFamily, ...]:
    angles = np.array([0.20, 2.30, 4.45])
    weights = np.array([0.25, 0.35, 0.40])
    return (
        BranchFamily(
            "holder_half",
            0.5,
            angles,
            weights,
            np.array([0.32, -0.27, 0.22]),
            np.array([0.14, 0.20, 0.11]),
            "C1,1/2 arcs with C0,1/2 positive density",
        ),
        BranchFamily(
            "holder_three_quarters",
            0.75,
            angles,
            weights,
            np.array([0.34, -0.25, 0.20]),
            np.array([0.12, 0.18, 0.10]),
            "C1,3/4 arcs with C0,3/4 positive density",
        ),
        BranchFamily(
            "parabolic_c2_c1_density",
            1.0,
            angles,
            weights,
            np.array([0.38, -0.29, 0.24]),
            np.array([0.10, 0.16, 0.08]),
            "C2 parabolic arcs with C1 positive density",
        ),
        BranchFamily(
            "straight_c1_density",
            1.0,
            angles,
            weights,
            np.zeros(3),
            np.array([0.16, 0.11, 0.20]),
            "straight rays with C1 nonconstant positive density",
        ),
    )


def query_points() -> np.ndarray:
    points = [np.zeros(2)]
    for radius in (0.75, 1.5, 3.0):
        phi = 2.0 * math.pi * np.arange(32, dtype=float) / 32.0
        points.extend(np.column_stack((radius * np.cos(phi), radius * np.sin(phi))))
    return np.asarray(points)


def integration_rule() -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = leggauss(INTEGRATION_ORDER)
    u = 0.5 * INTEGRATION_CAP * (nodes + 1.0)
    quadrature = 0.5 * INTEGRATION_CAP * weights
    return u, quadrature


def branch_basis(family: BranchFamily) -> tuple[np.ndarray, np.ndarray]:
    tangent = np.column_stack((np.cos(family.angles), np.sin(family.angles)))
    normal = np.column_stack((-np.sin(family.angles), np.cos(family.angles)))
    return tangent, normal


def weighted_fields(
    family: BranchFamily,
    sigma: float,
    queries: np.ndarray,
    tangent: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return scaled denominator A, numerator B, and normalized ratio B/A."""

    u, quadrature = integration_rule()
    directions, normals = branch_basis(family)
    denominator = np.zeros(len(queries), dtype=float)
    numerator = np.zeros((len(queries), 2), dtype=float)
    for direction, normal, weight, curvature, density in zip(
        directions,
        normals,
        family.base_weights,
        family.curvature_coefficients,
        family.density_coefficients,
    ):
        if tangent:
            positions = u[:, None] * direction[None, :]
            factor = np.full_like(u, weight)
        else:
            radial = sigma * u
            positions = (
                u[:, None] * direction[None, :]
                + curvature
                * sigma**family.beta
                * u[:, None] ** (1.0 + family.beta)
                / (1.0 + family.beta)
                * normal[None, :]
            )
            jacobian = np.sqrt(1.0 + curvature**2 * radial ** (2.0 * family.beta))
            density_ratio = 1.0 + density * radial**family.beta
            factor = weight * jacobian * density_ratio
        difference = positions[None, :, :] - queries[:, None, :]
        gaussian = np.exp(-0.5 * np.sum(difference**2, axis=2))
        weighted = gaussian * (quadrature * factor)[None, :]
        denominator += np.sum(weighted, axis=1)
        numerator += np.sum(weighted[:, :, None] * difference, axis=1)
    ratio = numerator / denominator[:, None]
    return denominator, numerator, ratio


def build_rows() -> pd.DataFrame:
    queries = query_points()
    rows: list[dict[str, object]] = []
    for family in branch_families():
        tangent_a, tangent_b, tangent_ratio = weighted_fields(family, 0.0, queries, tangent=True)
        tangent_denominator_min = float(np.min(tangent_a))
        for sigma in SIGMAS:
            curved_a, curved_b, curved_ratio = weighted_fields(
                family, float(sigma), queries, tangent=False
            )
            a_error = float(np.max(np.abs(curved_a - tangent_a)))
            b_error = float(np.max(np.linalg.norm(curved_b - tangent_b, axis=1)))
            ratio_error = float(np.max(np.linalg.norm(curved_ratio - tangent_ratio, axis=1)))
            rows.append(
                {
                    "family": family.name,
                    "description": family.description,
                    "beta": family.beta,
                    "sigma": float(sigma),
                    "query_count": len(queries),
                    "integration_order": INTEGRATION_ORDER,
                    "integration_cap": INTEGRATION_CAP,
                    "tangent_denominator_min": tangent_denominator_min,
                    "A_absolute_error_max": a_error,
                    "B_l2_error_max": b_error,
                    "score_ratio_l2_error_max": ratio_error,
                    "A_error_scaled_by_sigma_beta": a_error / sigma**family.beta,
                    "B_error_scaled_by_sigma_beta": b_error / sigma**family.beta,
                    "score_error_scaled_by_sigma_beta": ratio_error / sigma**family.beta,
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["family", "sigma"], ascending=[True, False])
        .reset_index(drop=True)
    )


def loglog_fit(sigma: np.ndarray, error: np.ndarray) -> tuple[float, float, float]:
    x = np.log(sigma)
    y = np.log(error)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    residual = float(np.sum((y - fitted) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - residual / total if total > 0 else 1.0
    return float(slope), float(intercept), r2


def aggregate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (family, description, beta), group in frame.groupby(
        ["family", "description", "beta"], sort=True
    ):
        fit = group[group["sigma"] <= FIT_SIGMA_MAX].sort_values("sigma")
        row: dict[str, object] = {
            "family": family,
            "description": description,
            "expected_beta": beta,
            "fit_sigma_max": FIT_SIGMA_MAX,
            "fit_points": len(fit),
            "tangent_denominator_min": float(group["tangent_denominator_min"].min()),
        }
        for source, label in (
            ("A_absolute_error_max", "A"),
            ("B_l2_error_max", "B"),
            ("score_ratio_l2_error_max", "score_ratio"),
        ):
            slope, intercept, r2 = loglog_fit(
                fit["sigma"].to_numpy(float), fit[source].to_numpy(float)
            )
            row[f"{label}_slope"] = slope
            row[f"{label}_intercept"] = intercept
            row[f"{label}_r2"] = r2
        rows.append(row)
    return pd.DataFrame(rows).sort_values("family").reset_index(drop=True)


def figure_data_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame[
            [
                "family",
                "description",
                "beta",
                "sigma",
                "A_absolute_error_max",
                "B_l2_error_max",
                "score_ratio_l2_error_max",
            ]
        ]
        .sort_values(["family", "sigma"])
        .reset_index(drop=True)
    )


def render_figure(figure_data: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(183 / 25.4, 72 / 25.4),
        layout="constrained",
    )
    columns = (
        ("A_absolute_error_max", r"$\max|A_\sigma-A_0|$"),
        ("B_l2_error_max", r"$\max\|B_\sigma-B_0\|$"),
        ("score_ratio_l2_error_max", "normalized-score bias"),
    )
    colors = CATEGORICAL[:4]
    markers = ("o", "s", "^", "D")
    linestyles = ("-", "--", "-.", ":")
    labels = {
        "holder_half": r"$C^{1,1/2}$ branch",
        "holder_three_quarters": r"$C^{1,3/4}$ branch",
        "parabolic_c2_c1_density": r"$C^2$ curved branch",
        "straight_c1_density": r"$C^1$ varying density",
    }
    for ax, (column, ylabel) in zip(axes, columns):
        for index, (family, group) in enumerate(figure_data.groupby("family")):
            group = group.sort_values("sigma")
            ax.loglog(
                group["sigma"],
                group[column],
                marker=markers[index],
                markersize=3.5,
                markerfacecolor="white",
                markeredgewidth=0.8,
                linestyle=linestyles[index],
                linewidth=1.2,
                color=colors[index],
                label=labels[family],
            )
        ax.set(xlabel=r"noise scale $\sigma$", ylabel=ylabel)
        ax.grid(True, which="major", color="#DDDDDD", linewidth=0.45)
    for ax, title, panel in zip(
        axes,
        ("Denominator moment", "Numerator moment", "Score-ratio bias"),
        ("a", "b", "c"),
    ):
        ax.set_title(title, pad=3)
        ax.text(-0.18, 1.08, panel, transform=ax.transAxes, fontweight="bold", va="top")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="outside lower center",
        ncol=4,
        handlelength=2.4,
        columnspacing=1.0,
    )
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, bbox_inches="tight", dpi=300)
    plt.close(fig)


def csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(csv_text(frame), encoding="utf-8", newline="")


def check_csv(frame: pd.DataFrame, path: Path) -> None:
    pd.testing.assert_frame_equal(
        pd.read_csv(path),
        frame,
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-12,
    )


def write_outputs(frame: pd.DataFrame) -> None:
    aggregate = aggregate_frame(frame)
    figure_data = figure_data_frame(frame)
    write_csv(frame, ROWS_PATH)
    write_csv(aggregate, AGGREGATE_PATH)
    write_csv(figure_data, FIGURE_DATA_PATH)
    render_figure(figure_data)


def check_outputs() -> None:
    required = (
        ORIGINAL / ROWS_PATH.name,
        ORIGINAL / AGGREGATE_PATH.name,
        ORIGINAL / FIGURE_DATA_PATH.name,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing tangent-bias outputs: " + ", ".join(missing))
    saved = pd.read_csv(ORIGINAL / ROWS_PATH.name)
    regenerated = build_rows()
    pd.testing.assert_frame_equal(
        saved, regenerated, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12
    )
    aggregate = aggregate_frame(regenerated)
    check_csv(aggregate, ORIGINAL / AGGREGATE_PATH.name)
    check_csv(figure_data_frame(regenerated), ORIGINAL / FIGURE_DATA_PATH.name)
    if not (regenerated["tangent_denominator_min"] > 0.0).all():
        raise AssertionError("tangent denominator lower bound is not positive")
    print("Tangent-bias CSV files match the regenerated sweep.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--figure",
        action="store_true",
        help="Plot the published CSV without running the experiment",
    )
    args = parser.parse_args()
    if args.figure and args.check:
        parser.error("choose either --figure or --check")
    if args.figure:
        render_figure(pd.read_csv(ORIGINAL / FIGURE_DATA_PATH.name))
        print(f"Wrote {FIGURE_PATH}")
        return
    if args.check:
        check_outputs()
        return
    frame = build_rows()
    write_outputs(frame)
    print(f"Wrote {ROWS_PATH}")


if __name__ == "__main__":
    main()

"""Deterministic Hessian-collision and score-shell conditioning check.

Regular three-ray and four-ray junctions have the same vertex Hessian but
different score-shell harmonics. The script also reports the inverse
amplification of low circular Fourier modes as the normalized shell radius R
changes.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

if __package__:
    from .paths import ORIGINAL, RUNS, compare_csv
else:
    from paths import ORIGINAL, RUNS, compare_csv


METRICS_PATH = RUNS / "shell_hessian_metrics.csv"
CONDITIONING_PATH = RUNS / "harmonic_conditioning.csv"
COLLISION_PATH = RUNS / "hessian_collision.csv"

GRID_SIZE = 4_096
COLLISION_RADIUS = 2.0
RADII = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
MAX_MODE = 12


@dataclass(frozen=True)
class RayMeasure:
    angles: np.ndarray
    weights: np.ndarray


def regular_rays(count: int, rotation: float = 0.0) -> RayMeasure:
    """Return a unit-mass measure on a regular planar ray junction."""

    if count < 1:
        raise ValueError("count must be positive")
    angles = rotation + 2.0 * math.pi * np.arange(count, dtype=float) / count
    weights = np.full(count, 1.0 / count, dtype=float)
    return RayMeasure(angles=angles, weights=weights)


def kernel_d1(a: np.ndarray) -> np.ndarray:
    """Integral of exp(-r^2/2 + a r) over r >= 0."""

    a = np.asarray(a, dtype=float)
    return math.sqrt(2.0 * math.pi) * np.exp(0.5 * a * a) * ndtr(a)


def kernel_d1_prime(a: np.ndarray) -> np.ndarray:
    """Derivative of kernel_d1, using K'(a) = a K(a) + 1."""

    a = np.asarray(a, dtype=float)
    return a * kernel_d1(a) + 1.0


def shell_density_and_log_gradient(
    measure: RayMeasure,
    radius: float,
    phi: np.ndarray,
    center_offset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return q(b + R omega) and its derivative along the query circle."""

    if radius <= 0.0:
        raise ValueError("radius must be positive")
    offset = (
        np.zeros(2, dtype=float)
        if center_offset is None
        else np.asarray(center_offset, dtype=float)
    )
    if offset.shape != (2,):
        raise ValueError("center_offset must be a two-dimensional vector")
    omega = np.column_stack((np.cos(phi), np.sin(phi)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi)))
    directions = np.column_stack((np.cos(measure.angles), np.sin(measure.angles)))
    points = offset[None, :] + radius * omega
    point_derivative = radius * tangent
    a = points @ directions.T
    da_dphi = point_derivative @ directions.T
    common = np.exp(-0.5 * np.sum(points * points, axis=1))
    terms = kernel_d1(a)
    mixture = terms @ measure.weights
    density = common * mixture
    common_log_derivative = -np.sum(points * point_derivative, axis=1)
    mixture_log_derivative = ((kernel_d1_prime(a) * da_dphi) @ measure.weights) / mixture
    return density, common_log_derivative + mixture_log_derivative


def vertex_hessian(measure: RayMeasure) -> np.ndarray:
    """Return H(0) for a d=1 homogeneous planar cone."""

    theta = np.column_stack((np.cos(measure.angles), np.sin(measure.angles)))
    mean = measure.weights @ theta
    second = np.einsum("n,ni,nj->ij", measure.weights, theta, theta)
    a1_squared = 2.0 / math.pi
    return second - a1_squared * np.outer(mean, mean) - np.eye(2)


def fourier_coefficients(values: np.ndarray) -> np.ndarray:
    """Circular Fourier coefficients with f(phi)=sum_k fhat_k exp(i k phi)."""

    return np.fft.fft(np.asarray(values, dtype=float)) / values.size


def reconstruct_density_from_log_gradient(log_gradient: np.ndarray) -> np.ndarray:
    """Integrate a periodic log-gradient spectrally and normalize its mean."""

    count = log_gradient.size
    gradient_hat = fourier_coefficients(log_gradient)
    frequencies = np.fft.fftfreq(count, d=1.0 / count)
    log_density_hat = np.zeros(count, dtype=complex)
    nonzero = frequencies != 0.0
    log_density_hat[nonzero] = gradient_hat[nonzero] / (1j * frequencies[nonzero])
    log_density = (np.fft.ifft(log_density_hat) * count).real
    density = np.exp(log_density - np.max(log_density))
    return density / density.mean()


def kernel_multiplier(radius: float, mode: int, phi: np.ndarray) -> complex:
    """Return the circular Fourier multiplier of the d=1 shell kernel."""

    shell_kernel = math.exp(-0.5 * radius * radius) * kernel_d1(radius * np.cos(phi))
    return fourier_coefficients(shell_kernel)[mode]


def deconvolved_moment(
    density: np.ndarray,
    radius: float,
    mode: int,
    phi: np.ndarray,
) -> complex:
    """Recover an angular Fourier moment from an exact shell density."""

    return fourier_coefficients(density)[mode] / kernel_multiplier(radius, mode, phi)


def build_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    phi = 2.0 * math.pi * np.arange(GRID_SIZE, dtype=float) / GRID_SIZE
    junction_three = regular_rays(3)
    junction_four = regular_rays(4)

    q_three, g_three = shell_density_and_log_gradient(junction_three, COLLISION_RADIUS, phi)
    q_four, g_four = shell_density_and_log_gradient(junction_four, COLLISION_RADIUS, phi)
    q_three_normalized = q_three / q_three.mean()
    q_four_normalized = q_four / q_four.mean()

    reconstructed_three = reconstruct_density_from_log_gradient(g_three)
    reconstructed_four = reconstruct_density_from_log_gradient(g_four)

    hessian_three = vertex_hessian(junction_three)
    hessian_four = vertex_hessian(junction_four)
    hessian_difference = float(np.linalg.norm(hessian_three - hessian_four, ord=2))

    conditioning_rows: list[dict[str, float | int]] = []
    best_by_cutoff: dict[str, dict[str, float]] = {}
    for radius in RADII:
        multiplier_zero = abs(kernel_multiplier(radius, 0, phi))
        amplification_by_mode: list[float] = []
        for mode in range(1, MAX_MODE + 1):
            multiplier = abs(kernel_multiplier(radius, mode, phi))
            relative = multiplier / multiplier_zero
            amplification = multiplier_zero / multiplier
            amplification_by_mode.append(float(amplification))
            conditioning_rows.append(
                {
                    "radius": radius,
                    "mode": mode,
                    "multiplier_abs": float(multiplier),
                    "relative_to_dc": float(relative),
                    "inverse_amplification": float(amplification),
                }
            )
        for cutoff in (3, 4, 6, 8, 12):
            key = f"degree_{cutoff}"
            worst = max(amplification_by_mode[:cutoff])
            previous = best_by_cutoff.get(key)
            if previous is None or worst < previous["worst_inverse_amplification"]:
                best_by_cutoff[key] = {
                    "radius": float(radius),
                    "worst_inverse_amplification": float(worst),
                }

    collision_frame = pd.DataFrame(
        {
            "phi": phi,
            "three_ray_density_normalized": q_three_normalized,
            "four_ray_density_normalized": q_four_normalized,
            "three_ray_tangential_log_gradient": g_three,
            "four_ray_tangential_log_gradient": g_four,
            "tangential_log_gradient_difference": g_three - g_four,
        }
    )
    conditioning_frame = pd.DataFrame(conditioning_rows)

    moments = {
        "three_ray_abs_mode_3": float(abs(deconvolved_moment(q_three, COLLISION_RADIUS, 3, phi))),
        "three_ray_abs_mode_4": float(abs(deconvolved_moment(q_three, COLLISION_RADIUS, 4, phi))),
        "four_ray_abs_mode_3": float(abs(deconvolved_moment(q_four, COLLISION_RADIUS, 3, phi))),
        "four_ray_abs_mode_4": float(abs(deconvolved_moment(q_four, COLLISION_RADIUS, 4, phi))),
    }

    metrics = {
        "grid_size": GRID_SIZE,
        "collision_radius": COLLISION_RADIUS,
        "hessian_three_ray_00": hessian_three[0, 0],
        "hessian_three_ray_01": hessian_three[0, 1],
        "hessian_three_ray_10": hessian_three[1, 0],
        "hessian_three_ray_11": hessian_three[1, 1],
        "hessian_four_ray_00": hessian_four[0, 0],
        "hessian_four_ray_01": hessian_four[0, 1],
        "hessian_four_ray_10": hessian_four[1, 0],
        "hessian_four_ray_11": hessian_four[1, 1],
        "hessian_operator_difference": hessian_difference,
        "max_tangential_log_gradient_difference": float(np.max(np.abs(g_three - g_four))),
        "rms_tangential_log_gradient_difference": float(np.sqrt(np.mean((g_three - g_four) ** 2))),
        "three_ray_density_reconstruction_max_abs_error": float(
            np.max(np.abs(reconstructed_three - q_three_normalized))
        ),
        "four_ray_density_reconstruction_max_abs_error": float(
            np.max(np.abs(reconstructed_four - q_four_normalized))
        ),
        **moments,
    }
    for cutoff, values in best_by_cutoff.items():
        metrics[f"{cutoff}_best_radius"] = values["radius"]
        metrics[f"{cutoff}_worst_inverse_amplification"] = values["worst_inverse_amplification"]
    return pd.DataFrame([metrics]), conditioning_frame, collision_frame


def csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")


def write_outputs(
    metrics_frame: pd.DataFrame,
    conditioning_frame: pd.DataFrame,
    collision_frame: pd.DataFrame,
) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(csv_text(metrics_frame), encoding="utf-8", newline="")
    CONDITIONING_PATH.write_text(csv_text(conditioning_frame), encoding="utf-8", newline="")
    COLLISION_PATH.write_text(csv_text(collision_frame), encoding="utf-8", newline="")


def check_outputs(
    metrics_frame: pd.DataFrame,
    conditioning_frame: pd.DataFrame,
    collision_frame: pd.DataFrame,
) -> None:
    compare_csv(METRICS_PATH, metrics_frame)
    # Compare in multiplier space. At small radii the reciprocal exceeds 10^11.
    saved = pd.read_csv(ORIGINAL / CONDITIONING_PATH.name, float_precision="round_trip")
    for frame in (saved, conditioning_frame):
        np.testing.assert_allclose(
            frame.relative_to_dc * frame.inverse_amplification, 1, rtol=1e-12
        )
    cols = ["radius", "mode", "multiplier_abs", "relative_to_dc"]
    pd.testing.assert_frame_equal(
        saved[cols],
        conditioning_frame[cols],
        check_dtype=False,
        check_exact=False,
        atol=1e-15,
        rtol=1e-10,
    )
    compare_csv(COLLISION_PATH, collision_frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that saved CSV files match deterministic regeneration",
    )
    args = parser.parse_args()

    outputs = build_outputs()
    if args.check:
        check_outputs(*outputs)
        print("Score-shell CSV files match deterministic regeneration.")
    else:
        write_outputs(*outputs)
        print(f"Wrote {METRICS_PATH}, {CONDITIONING_PATH}, and {COLLISION_PATH}")


if __name__ == "__main__":
    main()

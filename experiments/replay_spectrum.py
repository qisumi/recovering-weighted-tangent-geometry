"""Re-query the four K.5 planar geometries at 1k and 5k updates on CPU."""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import finite_query_recovery as inverse
from analysis import learned_score_evaluation as k5
from analysis.paths import OUTPUTS


def spectrum(gradient):
    h = inverse.reconstruct_density_from_log_gradient(gradient)
    return (
        np.fft.fft(gradient) / len(gradient),
        np.fft.fft(h / h.mean()) / len(h),
        inverse.estimate_angular_moments(gradient, k5.RADIUS, k5.MAX_RAYS),
    )


def worker(job):
    case_index, seed = job
    torch.set_num_threads(1)
    k5.set_execution_device("cpu")
    case = k5.geometry_cases()[case_index]
    dataset = k5.sample_dataset(case.measure, 8192, k5.data_seed(case_index, seed))
    model_seed = k5.model_seed(case_index, seed)
    target = k5.population_gradient(case)
    g0, h0, m0 = spectrum(target)
    rows = []
    for steps in (1000, 5000):
        model, _, _ = k5.train_score_model(dataset, "plain", model_seed, steps)
        observed = k5.learned_gradient(model, 0.1)
        g, h, m = spectrum(observed)
        for order in range(1, k5.MAX_RAYS + 1):
            rho = (
                inverse.exact_multiplier(k5.RADIUS, order) / inverse.exact_multiplier(k5.RADIUS, 0)
            ).real
            np.testing.assert_allclose(
                h[order] - h0[order], rho * (m[order] - m0[order]), atol=1e-12
            )
            rows.append(
                {
                    "geometry": case.name,
                    "seed": seed,
                    "updates": steps,
                    "order": order,
                    "rho": rho,
                    "tangential_rms": np.sqrt(np.mean((observed - target) ** 2)),
                    "g_complex_error": abs(g[order] - g0[order]),
                    "h_complex_error": abs(h[order] - h0[order]),
                    "m_complex_error": abs(m[order] - m0[order]),
                    "estimated_mode_magnitude": abs(m[order]),
                    "moment_max_to_truth": np.max(abs(m - k5.angular_moments(case.measure))),
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--pilot", action="store_true", help="Run one seed at the original training budget"
    )
    args = parser.parse_args()
    out = OUTPUTS / "spectrum"
    if args.pilot:
        out = out / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, seed) for i in range(len(k5.geometry_cases())) for seed in k5.FULL_SEEDS]
    if args.pilot:
        jobs = [(0, 4)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for batch in pool.map(worker, jobs) for row in batch]
    with (out / "replayed-spectrum.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(jobs), "paired trajectories,", len(rows), "mode records.")

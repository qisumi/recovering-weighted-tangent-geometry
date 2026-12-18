"""Single-scale readout on a five-dimensional DSM field. All reported seeds are fixed here."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import gamma, ndtri, pbdv, roots_jacobi
from scipy.stats import qmc
from torch import nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import single_scale_joint_recovery as original
from analysis.paths import OUTPUTS

DIM, RAY_COUNT, RADIUS = 5, 6, 2.0
GEOMETRY_SEED = 66_420_000 + 5
SEEDS = tuple(range(910000, 910000 + 5))
SIGMA = original.EVALUATION_SIGMA
STEPS, BATCH, WIDTH = 5000, 256, 96
Q_SPHERE, Q_PATH = 4096, 16


def geometry():
    # Store the center in noise units. Convert only when generating physical data.
    cone = original.random_ray_cone(DIM, RAY_COUNT, GEOMETRY_SEED)
    assert np.linalg.matrix_rank(cone.directions) == DIM
    return cone


class Score(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM + 1, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, DIM),
        )

    def forward(self, x, sigma):
        return self.net(torch.cat((x, torch.log2(sigma / SIGMA)), dim=1))


def fit(model_cone, seed):
    original.seed_everything(seed)
    physical = original.RayCone(
        model_cone.center * SIGMA, model_cone.directions, model_cone.weights
    )
    clean = torch.tensor(
        original.sample_finite_rays(physical, original.DATASET_SIZE, seed + 101),
        dtype=torch.float32,
    )
    model = Score()
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1.0e-6)
    rng = torch.Generator().manual_seed(seed + 7919)
    scales = torch.tensor(original.NOISE_SCALES, dtype=torch.float32)
    for _ in range(STEPS):
        sample = clean[torch.randint(len(clean), (BATCH,), generator=rng)]
        sigma = scales[torch.randint(len(scales), (BATCH,), generator=rng), None]
        noise = torch.randn((BATCH, DIM), generator=rng)
        residual = model(sample / sigma + noise, sigma) + noise
        optim.zero_grad(set_to_none=True)
        residual.square().mean().backward()
        optim.step()
    return original.learned_score_function(model.eval(), SIGMA)


def sphere_nodes():
    cube = qmc.Sobol(DIM, scramble=True, seed=GEOMETRY_SEED + 1).random_base2(12)
    return original.normalize_rows(ndtri(np.clip(cube, 1.0e-14, 1 - 1.0e-14)))


def multipliers(degree):
    t, w = roots_jacobi(96, (DIM - 3) / 2, (DIM - 3) / 2)
    a = RADIUS * t
    kernel = gamma(degree) * np.exp(a * a / 4) * pbdv(-degree, -a)[0]
    weighted = w * kernel
    return (
        weighted @ t / weighted.sum(),
        weighted @ ((DIM * t * t - 1) / (DIM - 1)) / weighted.sum(),
    )


def read_moments(field, center, degree, omega):
    # Integrate the queried tangential score along the shortest meridian from e_1.
    pole = np.eye(DIM)[0]
    arc = np.arccos(omega[:, 0])
    meridian = (omega - omega[:, :1] * pole) / np.sin(arc)[:, None]
    nodes, weights = np.polynomial.legendre.leggauss(Q_PATH)
    s = (arc[:, None] * (nodes + 1) / 2)[:, :, None]
    direction = np.cos(s) * pole + np.sin(s) * meridian[:, None, :]
    derivative = -np.sin(s) * pole + np.cos(s) * meridian[:, None, :]
    queries = center + RADIUS * direction.reshape(-1, DIM)
    vectors = field(queries).reshape(direction.shape)
    potential = RADIUS * (np.einsum("ijk,ijk->ij", vectors, derivative) @ weights) * arc / 2
    weight = np.exp(potential - potential.max())
    weight /= weight.sum()
    rho1, rho2 = multipliers(degree)
    return weight @ omega / rho1, ((omega.T * weight) @ omega - np.eye(DIM) / DIM) / rho2


def run(seed):
    torch.set_num_threads(1)
    cone = geometry()
    omega = sphere_nodes()
    tests = original.calibration_test_centers(DIM, GEOMETRY_SEED + 2)

    def analytic(query):
        return original.conic_score(query, cone.center, cone.directions, cone.weights)

    started = perf_counter()
    field = analytic if seed is None else fit(cone, seed)
    training_time = perf_counter() - started if seed is not None else 0.0
    started = perf_counter()
    est, smin = original.weak_calibration(field, DIM, tests)
    calibration_time = perf_counter() - started
    first = cone.weights @ cone.directions
    second = (cone.directions.T * cone.weights) @ cone.directions - np.eye(DIM) / DIM
    queries = cone.center + RADIUS * omega
    shell_error = np.sqrt(np.mean((field(queries) - analytic(queries)) ** 2))
    row = {
        "source": "exact" if seed is None else "learned",
        "seed": seed,
        "degree": est[-1],
        "center_error": np.linalg.norm(est[:-1] - cone.center),
        "degree_error": abs(est[-1] - 1),
        "design_smin": smin,
        "shell_score_rms": shell_error,
        "first_truth_norm": np.linalg.norm(first),
        "second_truth_norm": np.linalg.norm(second),
        "train_seconds": training_time,
        "calibration_seconds": calibration_time,
        "calibration_queries": len(tests) * 8**5,
        "shell_queries": Q_SPHERE * Q_PATH,
        "center_estimate": " ".join(map(str, est[:-1])),
    }
    for name, center, degree in [("calibrated", est[:-1], est[-1]), ("oracle", cone.center, 1.0)]:
        started = perf_counter()
        if degree <= 0:
            row.update(
                {
                    name + "_first_l2": math.nan,
                    name + "_second_fro": math.nan,
                    name + "_seconds": math.nan,
                }
            )
        else:
            m1, m2 = read_moments(field, center, degree, omega)
            row.update(
                {
                    name + "_first_l2": np.linalg.norm(m1 - first),
                    name + "_second_fro": np.linalg.norm(m2 - second),
                    name + "_seconds": perf_counter() - started,
                }
            )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--pilot", action="store_true", help="Run one seed at the original training budget"
    )
    args = parser.parse_args()
    out = OUTPUTS / "learned_5d"
    if args.pilot:
        out = out / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, [None, *SEEDS[:1]] if args.pilot else [None, *SEEDS]))
    with (out / "learned-5d.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            r["source"],
            r["seed"],
            r["center_error"],
            r["degree_error"],
            r["calibrated_first_l2"],
            r["calibrated_second_fro"],
        )

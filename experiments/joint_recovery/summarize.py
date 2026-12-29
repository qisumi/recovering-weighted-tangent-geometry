"""Check the saved reconstructions against ground truth and summarize paired trials."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.paths import ORIGINAL, OUTPUTS, RESULTS

ARM_NAMES = {"true/true", "estimated/true", "true/estimated", "estimated/estimated"}


def verify_row(row):
    center_source, degree_source = row.arm.split("/")
    truth_center, estimate_center = (
        np.array(json.loads(value)) for value in (row.center_true, row.center_estimate)
    )
    np.testing.assert_array_equal(
        json.loads(row.center_used),
        estimate_center if center_source == "estimated" else truth_center,
    )
    np.testing.assert_equal(
        row.d_used, row.d_estimate if degree_source == "estimated" else row.d_true
    )
    np.testing.assert_allclose(
        row.center_error, np.linalg.norm(estimate_center - truth_center), atol=1e-13
    )
    np.testing.assert_allclose(row.d_error, abs(row.d_estimate - row.d_true), atol=1e-13)
    assert row.design_smin > 0 and row.d_used > 0
    if row.ambient_dim == 3:
        eigenvalues = np.array(json.loads(row.moment_matrix_eigenvalues))
        np.testing.assert_equal(row.raw_matrix_rank, np.sum(eigenvalues > row.rank_threshold))
    else:
        assert np.isfinite(row.moment_max_error)
    if pd.notna(row.failure):
        assert not row.full_success and not row.count_correct
        return
    true_directions, recovered = (
        np.array(json.loads(value)) for value in (row.truth_directions, row.directions_estimate)
    )
    true_weights, recovered_weights = (
        np.array(json.loads(value)) for value in (row.truth_weights, row.weights_estimate)
    )
    np.testing.assert_equal(len(recovered_weights), row.count_estimate)
    np.testing.assert_allclose(recovered_weights.sum(), 1.0, atol=5e-12)
    np.testing.assert_equal(len(true_weights) == len(recovered_weights), row.count_correct)
    if not row.count_correct:
        assert not row.full_success
        return
    if row.ambient_dim == 2:
        cost = abs(np.angle(np.exp(1j * (true_directions[:, None] - recovered[None, :]))))
        angle_limit, weight_limit = 5.0, 0.05
    else:
        dot = true_directions @ recovered.T
        sine = np.linalg.norm(np.cross(true_directions[:, None, :], recovered[None, :, :]), axis=2)
        cost = np.arctan2(sine, dot)
        angle_limit, weight_limit = 0.1, 0.001
    r, c = linear_sum_assignment(cost)
    angle = np.degrees(cost[r, c].max())
    weight_error = np.abs(true_weights[r] - recovered_weights[c]).max()
    np.testing.assert_allclose(row.angle_max_degrees, angle, atol=3e-6)
    np.testing.assert_allclose(row.weight_max_error, weight_error, atol=1e-14)
    np.testing.assert_equal(
        row.full_success, (angle <= angle_limit) and (weight_error <= weight_limit)
    )


def summarize(results, reference):
    summary = []
    keys = ["ambient_dim", "geometry", "source", "n_a", "n_b", "quadrature_order", "arm"]
    for labels, group in results.groupby(keys, sort=False):
        row = dict(zip(keys, labels))
        current = group.sort_values("seed").set_index("seed")
        oracle = reference[(row["geometry"], row["source"], row["n_a"])].loc[current.index]
        success = current.full_success
        matched = current[current.count_correct & current.failure.isna()]
        row.update(
            trials=len(current),
            count_correct=int(current.count_correct.sum()),
            full=int(success.sum()),
            both_success=int((success & oracle).sum()),
            only_current=int((success & ~oracle).sum()),
            only_oracle=int((~success & oracle).sum()),
            both_fail=int((~success & ~oracle).sum()),
            solver_rejections=int(current.failure.notna().sum()),
            matched=len(matched),
            median_angle_deg=matched.angle_max_degrees.median(),
            median_weight_error=matched.weight_max_error.median(),
            median_moment_error=current.moment_max_error.dropna().median()
            if row["ambient_dim"] == 2
            else np.nan,
            median_center_error=current.center_error.median(),
            median_d_error=current.d_error.median(),
            min_design_smin=current.design_smin.min(),
        )
        summary.append(row)
    return pd.DataFrame(summary)


def main(directory):
    planar = pd.read_csv(directory / "planar-trials.csv")
    sphere = pd.read_csv(directory / "sphere-trials.csv")
    planar["quadrature_order"] = 15
    assert set(planar.geometry) == {"asymmetric_y", "weak_four", "asymmetric_y_d1.5"}
    assert len(planar) == 1536 and len(sphere) == 120
    assert (planar.n_a == planar.n_b).all()
    assert set(planar[planar.source == "split_kde"].n_a) == {1152, 9216}
    assert set(planar[planar.source != "split_kde"].source) == {"exact", "smooth"}
    for _, part in planar.groupby(["geometry", "source", "n_a", "seed"]):
        assert len(part) == 4 and set(part.arm) == ARM_NAMES
        assert part.center_estimate.nunique() == part.d_estimate.nunique() == 1
    for keys, part in sphere.groupby(["seed", "quadrature_order"]):
        expected = ARM_NAMES if keys[1] == 13 else {"estimated/estimated"}
        assert set(part.arm) == expected and len(part) == len(expected)
    results = pd.concat([planar, sphere], ignore_index=True)
    for row in results.itertuples():
        verify_row(row)
    original = pd.read_csv(ORIGINAL / "single_scale_joint_recovery.csv")
    published = original[original.experiment == "spherical_recovery"].sort_values("seed")
    reproduced = sphere[sphere.arm == "true/true"].sort_values("seed")
    np.testing.assert_array_equal(published.seed, reproduced.seed)
    np.testing.assert_array_equal(published.ray_count_estimated, reproduced.count_estimate)
    np.testing.assert_array_equal(
        published.geometry_success.astype(str).str.lower(),
        reproduced.full_success.astype(str).str.lower(),
    )
    np.testing.assert_allclose(
        published.direction_error_degrees, reproduced.angle_max_degrees, atol=3e-6
    )
    np.testing.assert_allclose(published.weight_error_max, reproduced.weight_max_error, atol=1e-11)
    reference = {
        key: part.set_index("seed").full_success
        for key, part in results[results.arm == "true/true"].groupby(["geometry", "source", "n_a"])
    }
    summary = summarize(results, reference)
    assert (
        summary.both_success + summary.only_current + summary.only_oracle + summary.both_fail
        == summary.trials
    ).all()
    assert summary[summary.ambient_dim == 2].trials.eq(32).all()
    assert summary[summary.ambient_dim == 3].trials.eq(20).all()
    out = OUTPUTS / "joint_recovery"
    out.mkdir(parents=True, exist_ok=True)
    if directory.resolve() == (RESULTS / "joint_recovery").resolve():
        pd.testing.assert_frame_equal(
            summary,
            pd.read_csv(directory / "summary.csv"),
            check_dtype=False,
            check_exact=False,
            rtol=1e-8,
            atol=1e-11,
        )
    summary.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    print(
        f"Checked {len(planar)} planar and {len(sphere)} spherical records, directions, weights, inputs, "
        f"paired outcomes and 20 spherical baselines. Wrote {len(summary)} summaries."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS / "joint_recovery")
    main(parser.parse_args().results)

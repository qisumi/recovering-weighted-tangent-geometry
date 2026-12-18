"""Pair 5k and 50k fits and choose the noise scale on the validation shell."""

import csv
import math
import sys
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.paths import ORIGINAL, OUTPUTS, RESULTS

ARMS = ("balanced_clustered_four", "regular_y", "weak_four", "weak_y")
SCALES = (0.1, 0.2, 0.4)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def compare(rows, path, keys):
    def keyed(records):
        mapping = {tuple(str(r[k]) for k in keys): r for r in records}
        if len(mapping) != len(records):
            raise ValueError(f"Repeated key in {path.name}")
        return mapping

    actual = keyed(rows)
    expected = keyed(read_csv(path))
    if actual.keys() != expected.keys():
        raise ValueError(f"Different records in {path.name}")
    for key, row in actual.items():
        ref = expected[key]
        if row.keys() != ref.keys():
            raise ValueError(f"Different columns in {path.name}")
        for col, value in row.items():
            same = (
                math.isclose(value, float(ref[col]), rel_tol=1e-10, abs_tol=1e-12)
                if isinstance(value, float)
                else str(value) == ref[col]
            )
            if not same:
                raise ValueError(f"{path.name} {key} {col}: {value} != {ref[col]}")


def evaluate():
    rows = read_csv(ORIGINAL / "learned_score_convergence_rows.csv")
    choices = read_csv(ORIGINAL / "learned_score_convergence_selection.csv")
    short = read_csv(ORIGINAL / "learned_score_evaluation_rows.csv")
    harmonics = read_csv(ORIGINAL / "harmonic_conditioning.csv")
    runs = read_csv(ORIGINAL / "learned_score_convergence_runs.csv")
    full = [r for r in runs if r["mode"] == "full"]
    if len(full) != 110 or sum(r["mode"] == "pilot" for r in runs) != 4 or len(runs) != 114:
        raise ValueError("Unexpected training run counts")
    selected = [r for r in choices if r["main_selected"] == "True"]
    if (
        len(selected) != 4
        or {r["geometry"] for r in selected} != set(ARMS)
        or any(
            r["architecture"] != "plain" or int(r["selected_updates"]) != 50000 for r in selected
        )
    ):
        raise ValueError("Expected one plain MLP selection per geometry at 50k")
    by_case = {
        (r["geometry"], int(r["seed"]), int(r["updates"]), float(r["sigma"])): r
        for r in rows
        if r["architecture"] == "plain"
    }
    if len(by_case) != 4 * 10 * 5 * 3 or len(rows) != 1650:
        raise ValueError("Incomplete checkpoint grid")

    records = []
    scales = []
    for geom in ARMS:
        for seed in range(10):
            low, high = [by_case[geom, seed, t, 0.1] for t in (5000, 50000)]
            if (low["model_seed"], low["dataset_seed"]) != (
                high["model_seed"],
                high["dataset_seed"],
            ):
                raise ValueError("Different seeds within a checkpoint pair")
            row = {"geometry": geom, "seed": seed}
            for k, source_key in [
                ("rms", "test_score_rms_to_population"),
                ("val", "validation_score_rms_to_population"),
                ("moment", "moment_max_error_to_truth"),
            ]:
                row[k + "_5k"], row[k + "_50k"] = float(low[source_key]), float(high[source_key])
            row["diverges_test"] = int(
                row["rms_50k"] < row["rms_5k"] and row["moment_50k"] > row["moment_5k"]
            )
            row["diverges_validation"] = int(
                row["val_50k"] < row["val_5k"] and row["moment_50k"] > row["moment_5k"]
            )
            records.append(row)
            options = [by_case[geom, seed, 50000, scale] for scale in SCALES]
            best = min(
                options,
                key=lambda r: (float(r["validation_score_rms_to_empirical"]), float(r["sigma"])),
            )
            for label, r in list(zip(("fixed_0.1", "fixed_0.2", "fixed_0.4"), options)) + [
                ("validation_rule", best)
            ]:
                scales.append(
                    {
                        "geometry": geom,
                        "seed": seed,
                        "rule": label,
                        "sigma": float(r["sigma"]),
                        "validation_kde_discrepancy": float(r["validation_score_rms_to_empirical"]),
                        "test_moment_error": float(r["moment_max_error_to_truth"]),
                        "full": int(r["full_geometry_success"] == "True"),
                        "count": int(r["count_success"] == "True"),
                    }
                )

    if sum(r["diverges_test"] for r in records) != 10 or any(
        r["diverges_test"] != r["diverges_validation"] for r in records
    ):
        raise ValueError("Paired error counts differ")
    counts = Counter(r["rule"] for r in scales if r["full"])
    if [counts[k] for k in ("fixed_0.1", "fixed_0.2", "fixed_0.4", "validation_rule")] != [
        10,
        19,
        20,
        25,
    ]:
        raise ValueError("Unexpected recovery counts")
    # Before deconvolution, the magnitude at order k is rho_k times the moment magnitude.
    modes = []
    rho = {int(r["mode"]): float(r["relative_to_dc"]) for r in harmonics if float(r["radius"]) == 3}
    for r in short:
        if (
            int(r["dataset_size"]) != 8192
            or float(r["sigma"]) != 0.1
            or r["architecture"] not in ("plain", "reference")
        ):
            continue
        k = int(r["true_count"])
        m = float(r["mode_at_true_count_magnitude"])
        modes.append(
            {
                "geometry": r["geometry"],
                "seed": int(r["seed"]),
                "source": r["source"],
                "updates": int(r["steps"]),
                "k": k,
                "gradient_rms": float(r["score_rms_to_population"]),
                "rho": rho[k],
                "abs_m": m,
                "abs_h": rho[k] * m,
            }
        )
    if len(modes) != 4 * 5 * 4:
        raise ValueError("Incomplete mode grid")

    tables = {
        "scale_selection/paired-5k-50k.csv": (records, ("geometry", "seed")),
        "scale_selection/scale-diagnostic.csv": (scales, ("geometry", "seed", "rule")),
        "spectrum/k5-mode-amplitudes.csv": (modes, ("geometry", "seed", "source")),
    }
    for path, (data, keys) in tables.items():
        compare(data, RESULTS / path, keys)
    return {path: data for path, (data, keys) in tables.items()}


def main():
    tables = evaluate()
    for path, rows in tables.items():
        file = OUTPUTS / path
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        "5k to 50k: 10/40 paired divergences. Full recovery: 10/40, 19/40, 20/40 fixed; 25/40 selected."
    )


if __name__ == "__main__":
    main()

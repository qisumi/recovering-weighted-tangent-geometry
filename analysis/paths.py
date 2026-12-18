"""Locations relative to this checkout, independent of the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ORIGINAL = RESULTS / "original"
OUTPUTS = ROOT / "outputs"
RUNS = OUTPUTS / "original"


def compare_csv(path, frame):
    """Allow small floating-point differences across numerical libraries."""
    import pandas as pd

    pd.testing.assert_frame_equal(
        pd.read_csv(ORIGINAL / path.name),
        frame,
        check_dtype=False,
        check_exact=False,
        rtol=1e-8,
        atol=1e-10,
        obj=path.name,
    )

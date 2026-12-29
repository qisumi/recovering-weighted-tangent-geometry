"""Locations relative to this checkout, independent of the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ORIGINAL = RESULTS / "original"
OUTPUTS = ROOT / "outputs"
RUNS = OUTPUTS / "original"

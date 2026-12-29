"""Write the paper's quantitative tables and constants to outputs/tables."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.paths import OUTPUTS
from scripts import tables


def main():
    convergence, constants, scale = tables.training()
    evaluation, thresholds = tables.evaluation()
    files = {
        "single_scale_joint_recovery_table": tables.calibration(),
        "certificate_execution_table": tables.certificates(),
        "learned_score_evaluation_table": evaluation,
        "learned_score_threshold_sensitivity_table": thresholds,
        "learned_score_convergence_table": convergence,
        "appendix_constants": tables.appendix(),
        "paired_inputs_table": tables.paired(),
        "learned_5d_table": tables.learned5(),
        "replay_spectrum_table": tables.spectrum()[0],
        "scale_selection_table": scale,
        "learned_score_convergence_constants": constants,
    }
    output = OUTPUTS / "tables"
    output.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        with (output / (name + ".tex")).open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    print(f"Wrote {len(files)} files to {output}")


if __name__ == "__main__":
    main()

"""Plot changes in angular errors between 1k and 5k training updates."""

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.paths import OUTPUTS
from scripts.tables import spectrum

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

BLUE, RED, GOLD = "#2166AC", "#B2182B", "#B76709"
FIGURE = OUTPUTS / "figures" / "replay_spectrum.pdf"


def draw(output=FIGURE):
    _, points, shifts = spectrum()
    fig, (paired, modes) = plt.subplots(1, 2, figsize=(5.5, 2.45), layout="constrained")
    for ax in (paired, modes):
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=7, length=0, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.5, color="#DDE3E9")
        ax.axhline(0, linewidth=0.65, color="#526170", zorder=1)

    paired.set_title("(a) Paired changes (5k − 1k updates)", fontsize=8.5, pad=17)
    paired.set(xlim=(-0.22, 0.14), ylim=(-0.35, 0.20), xticks=[-0.2, -0.1, 0, 0.1])
    paired.set_xlabel("Change in tangential score RMS", fontsize=8)
    paired.set_ylabel("Change in max. moment error", fontsize=8)
    paired.grid(axis="x", linewidth=0.5, color="#DDE3E9")
    paired.axvline(0, linewidth=0.65, color="#526170", zorder=1)
    paired.fill_between([-0.22, 0], 0, 0.20, color="#FCECEF", zorder=0)

    rms, error = np.array(list(points.values())).T
    rising = (rms < 0) & (error > 0)
    paired.scatter(rms[~rising], error[~rising], s=14, color=BLUE, edgecolors="white", linewidths=0.4)
    paired.scatter(
        rms[rising],
        error[rising],
        s=16,
        marker="D",
        color=RED,
        edgecolors="white",
        linewidths=0.4,
        label=f"RMS fell, error rose ({rising.sum()}/{len(points)})",
    )

    modes.set_title("(b) Weak four, mean over five seeds", fontsize=8.5, pad=17)
    modes.set(xlim=(0.5, 4.5), ylim=(-0.04, 0.10), xticks=range(1, 5))
    modes.set_xlabel("Fourier order", fontsize=8)
    modes.set_ylabel("Mean change in mode error", fontsize=8)
    for key, name, color, marker, offset in [
        ("g", "Score", BLUE, "o", -0.18),
        ("h", "Density", GOLD, "s", 0),
        ("m", "Moment", RED, "D", 0.18),
    ]:
        orders = np.arange(1, 5) + offset
        modes.vlines(orders, 0, shifts[key], color=color, linewidth=1)
        modes.scatter(orders, shifts[key], color=color, marker=marker, s=15, label=name)

    for ax in (paired, modes):
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncols=3,
            frameon=False,
            fontsize=7,
            handlelength=1,
            handletextpad=0.3,
            columnspacing=0.9,
            borderaxespad=0,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=FIGURE, help="Output figure path")
    draw(parser.parse_args().output)

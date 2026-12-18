"""Draw the two panels at the 5.5-inch ICLR text width. Requires reportlab."""

import sys
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.paths import OUTPUTS
from scripts.tables import spectrum

INK, GRAY, GRID = "#1D2833", "#465564", "#DDE3E9"
BLUE, RED, GOLD = "#2166AC", "#B2182B", "#B76709"


def fonts():
    for folder, regular, bold in [
        ("/System/Library/Fonts/Supplemental", "Arial.ttf", "Arial Bold.ttf"),
        (
            "/usr/share/fonts/truetype/liberation2",
            "LiberationSans-Regular.ttf",
            "LiberationSans-Bold.ttf",
        ),
        ("C:/Windows/Fonts", "arial.ttf", "arialbd.ttf"),
    ]:
        if all((Path(folder) / n).is_file() for n in (regular, bold)):
            pdfmetrics.registerFont(TTFont("Text", str(Path(folder) / regular)))
            pdfmetrics.registerFont(TTFont("Bold", str(Path(folder) / bold)))
            return
    pdfmetrics.registerFont(TTFont("Text", "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("Bold", "VeraBd.ttf"))


def draw():
    _, points, shifts = spectrum()
    fonts()
    output = OUTPUTS / "figures"
    output.mkdir(parents=True, exist_ok=True)
    c = Canvas(
        str(output / "replay_spectrum.pdf"),
        pagesize=(396, 166),
        invariant=1,
        initialFontName="Text",
    )
    c.setTitle("Angular errors from 1k to 5k updates")
    c.setAuthor("")
    c.setCreator("draw_replay_spectrum.py")

    def text(x, y, s, size=8, color=INK, align="center", bold=False):
        c.setFont("Bold" if bold else "Text", size)
        c.setFillColor(HexColor(color))
        {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}[align](
            x, y, s
        )

    def line(x, y, u, v, color=GRID, width=0.45):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x, y, u, v)

    def dot(x, y, color, shape="circle", r=2.35):
        c.setFillColor(HexColor(color))
        c.setStrokeColor(HexColor("#FFFFFF"))
        c.setLineWidth(0.48)
        if shape == "square":
            c.rect(x - r, y - r, 2 * r, 2 * r, fill=1)
        elif shape == "diamond":
            p = c.beginPath()
            p.moveTo(x - r * 1.35, y)
            p.lineTo(x, y + r * 1.35)
            p.lineTo(x + r * 1.35, y)
            p.lineTo(x, y - r * 1.35)
            p.close()
            c.drawPath(p, fill=1)
        else:
            c.circle(x, y, r, fill=1)

    def axis_label(x, y, s):
        c.saveState()
        c.translate(x, y)
        c.rotate(90)
        text(0, 0, s)
        c.restoreState()

    def tick(x):
        return "0" if not x else f"{x:g}".replace("-", "−")

    bottom, top = 27, 127
    text(2, 154, "(a)  Paired changes across 20 runs", 9, align="left", bold=True)
    text(205, 154, "(b)  Weak four, mean over five seeds", 9, align="left", bold=True)
    left, right = 36, 188

    def X(x):
        return left + (x + 0.22) / 0.36 * (right - left)

    def Y(y):
        return bottom + (y + 0.35) / 0.55 * (top - bottom)

    c.setFillColor(HexColor("#FCECEF"))
    c.rect(left, Y(0), X(0) - left, top - Y(0), stroke=0, fill=1)
    for x in [-0.2, -0.1, 0, 0.1]:
        line(X(x), bottom, X(x), top, GRAY if not x else GRID)
        text(X(x), bottom - 10, tick(x), 7.5, GRAY)
    for y in [-0.3, -0.2, -0.1, 0, 0.1, 0.2]:
        line(left, Y(y), right, Y(y), GRAY if not y else GRID)
        text(left - 4, Y(y) - 2.4, tick(y), 7.5, GRAY, "right")
    for (g, i), (x, y) in points.items():
        dot(X(x), Y(y), RED if x < 0 < y else BLUE, "diamond" if x < 0 < y else "circle", 1.75)
    dot(39, 140, RED, "diamond")
    text(46, 137.3, "RMS fell, moment error rose (4/20)", 7.7, RED, "left")
    axis_label(8, 77, "Change in max. moment error")
    text((left + right) / 2, 4, "Change in tangential score RMS")
    left, right = 245, 392

    def V(y):
        return bottom + (y + 0.04) / 0.14 * (top - bottom)

    for y in [-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10]:
        line(left, V(y), right, V(y), GRAY if not y else GRID)
        text(left - 4, V(y) - 2.4, tick(y), 7.5, GRAY, "right")
    axis_label(212, 77, "Mean change in mode error")
    for i in range(4):
        x = left + (i + 0.5) * (right - left) / 4
        text(x, 17, str(i + 1), 7.5, GRAY)
        if i:
            line(x - (right - left) / 8, bottom, x - (right - left) / 8, top)
    for j, (name, key, color, shape) in enumerate(
        [
            ("Score", "g", BLUE, "circle"),
            ("Density", "h", GOLD, "square"),
            ("Moment", "m", RED, "diamond"),
        ]
    ):
        x = 249 + 49 * j
        dot(x, 140, color, shape)
        text(x + 5, 137.3, name, 7.7, INK, "left")
        for i, dy in enumerate(shifts[key]):
            x = left + (i + 0.5) * (right - left) / 4 + 7 * (j - 1)
            line(x, V(0), x, V(dy), color, 1)
            dot(x, V(dy), color, shape)
    text((left + right) / 2, 4, "Fourier order")
    c.showPage()
    c.save()


if __name__ == "__main__":
    draw()

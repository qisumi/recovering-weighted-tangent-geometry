"""Quantitative tables computed from the published runs."""

import csv
import json
import math
from collections import Counter, defaultdict
from itertools import permutations, product
from statistics import mean, median

from analysis.paths import ORIGINAL as BASE
from analysis.paths import RESULTS

JOINT = RESULTS / "joint_recovery"
GEOMS = ("balanced_clustered_four", "regular_y", "weak_four", "weak_y")
SCALES = (0.1, 0.2, 0.4)
ARMS = ("true/true", "estimated/true", "true/estimated", "estimated/estimated")
MOM = "moment_max_error_to_truth"
TEST = "test_score_rms_to_population"
VALID = "validation_score_rms_to_population"
SELECT = "validation_score_rms_to_empirical"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file, count):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    require(len(records) == count, f"{file.name}: {len(records)} rows, expected {count}")
    return records


def index(rows, key):
    out = {key(r): r for r in rows}
    require(len(rows) == len(out), "Duplicate record keys")
    return out


def close(x, y, tol=1e-12):
    require(math.isclose(float(x), float(y), rel_tol=0, abs_tol=tol), f"{x} vs {y}")


def num(row, field):
    x = float(row[field])
    require(math.isfinite(x), f"Non-finite {field}")
    return x


def table(label, caption, layout, body):
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\caption{" + caption + "}",
            r"\label{tab:" + label + "}",
            r"\begin{tabular}{@{}" + layout + "@{}}",
            r"\toprule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def row(*values):
    return " & ".join(map(str, values)) + r" \\"


def angle(a, b, dim):
    if dim == 2:
        return abs(math.remainder(a - b, 2 * math.pi))
    cross = [a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3)]
    return math.atan2(math.hypot(*cross), sum(x * y for x, y in zip(a, b)))


def recovery(r, dim):
    fields = {"true": "true", "estimated": "estimate"}
    center, degree = (fields[k] for k in r["arm"].split("/"))
    require(int(r["ambient_dim"]) == dim, "Ambient dimension")
    require(json.loads(r["center_used"]) == json.loads(r["center_" + center]), "Center input")
    close(r["d_used"], r["d_" + degree])
    close(
        math.dist(json.loads(r["center_true"]), json.loads(r["center_estimate"])), r["center_error"]
    )
    close(abs(num(r, "d_true") - num(r, "d_estimate")), r["d_error"])
    require(num(r, "design_smin") > 0 and num(r, "d_used") > 0, "Calibration")
    if dim == 3:
        rank = sum(v > num(r, "rank_threshold") for v in json.loads(r["moment_matrix_eigenvalues"]))
        require(rank == int(r["raw_matrix_rank"]), "Moment rank")
    else:
        num(r, "moment_max_error")
    correct = success = False
    if not r["failure"]:
        a, b, w, v = (
            json.loads(r[k])
            for k in (
                "truth_directions",
                "directions_estimate",
                "truth_weights",
                "weights_estimate",
            )
        )
        require(
            len(a) == len(w) == int(r["count_true"])
            and len(b) == len(v) == float(r["count_estimate"]),
            "Count",
        )
        close(sum(v), 1, 5e-12)
        correct = len(a) == len(b)
        if correct:
            # At most four rays. Enumerate assignments independently of the training code.
            cost = [[angle(x, y, dim) for y in b] for x in a]
            match = min(
                permutations(range(len(a))), key=lambda p: sum(cost[i][j] for i, j in enumerate(p))
            )
            err = math.degrees(max(cost[i][j] for i, j in enumerate(match)))
            weight = max(abs(w[i] - v[j]) for i, j in enumerate(match))
            close(err, r["angle_max_degrees"], 3e-6)
            close(weight, r["weight_max_error"], 1e-13)
            success = (
                (err <= 5 and weight <= 0.05) if dim == 2 else (err <= 0.1 and weight <= 0.001)
            )
    require(
        str(correct) == r["count_correct"] and str(success) == r["full_success"], "Success flags"
    )
    return success


def paired():
    planar = read(JOINT / "planar-trials.csv", 1536)
    sphere = read(JOINT / "sphere-trials.csv", 120)
    cases = {
        "asymmetric_y": r"Y, $d=1$",
        "weak_four": r"Weak four, $d=1$",
        "asymmetric_y_d1.5": r"Y, $d=1.5$",
    }
    values = defaultdict(dict)
    same = {}
    for dim, rows in ((2, planar), (3, sphere)):
        for r in rows:
            n = int(r["n_a"])
            require(n == int(r["n_b"]), "Unequal folds")
            tag = (
                (r["geometry"], r["source"], n)
                if dim == 2
                else ("sphere", int(r["quadrature_order"]))
            )
            seed = int(r["seed"])
            key = tag + (r["arm"],)
            require(seed not in values[key], f"Duplicate {key} seed {seed}")
            inputs = tuple(
                r[k]
                for k in [
                    "center_true",
                    "d_true",
                    "center_estimate",
                    "d_estimate",
                    "truth_directions",
                    "truth_weights",
                ]
            )
            require(same.setdefault((tag, seed), inputs) == inputs, "Mismatched arm pair")
            truth = (inputs[:2], inputs[4:])
            require(same.setdefault((dim, r["geometry"], seed), truth) == truth, "Geometry changed")
            values[key][seed] = recovery(r, dim)
    for name, arm, (src, n) in product(
        cases, ARMS, [("exact", 0), ("smooth", 0), ("split_kde", 1152), ("split_kde", 9216)]
    ):
        require(set(values[name, src, n, arm]) == set(range(32)), "Planar seed grid")
    for q in (13, 25, 49):
        for arm in ARMS if q == 13 else ARMS[-1:]:
            require(set(values["sphere", q, arm]) == set(range(70000, 70020)), "Sphere seed grid")
    base = {
        r["seed"]: r
        for r in read(BASE / "single_scale_joint_recovery.csv", 265)
        if r["experiment"] == "spherical_recovery"
    }
    for r in sphere:
        if r["arm"] == ARMS[0]:
            old = base[r["seed"]]
            close(old["direction_error_degrees"], r["angle_max_degrees"], 3e-6)
            close(old["weight_error_max"], r["weight_max_error"], 1e-11)

    def counts(tag):
        return [sum(values[tag + (arm,)].values()) for arm in ARMS]

    p = [counts((g, "split_kde", n)) for n in (1152, 9216) for g in cases]
    s = counts(("sphere", 13))
    extra = [sum(values["sphere", q, ARMS[-1]].values()) for q in (25, 49)]
    require(
        p
        == [
            [30, 28, 30, 28],
            [30, 21, 30, 20],
            [27, 24, 26, 22],
            [32, 31, 32, 32],
            [32, 31, 32, 31],
            [32, 29, 30, 31],
        ],
        "Planar regression",
    )
    require(s == [20, 13, 17, 16] and extra == [19, 20], "Sphere regression")
    high = [r for r in planar if r["arm"] == ARMS[-1] and int(r["n_a"]) == 9216]
    require(
        all(r["count_correct"] == "True" and num(r, "weight_max_error") <= 0.05 for r in high),
        "High coverage",
    )
    misses = sorted(
        round(num(r, "angle_max_degrees"), 2) for r in high if r["full_success"] == "False"
    )
    require(misses == [5.18, 6.41], "Angular errors")
    bad = Counter(
        int(r["quadrature_order"])
        for r in sphere
        if r["arm"] == ARMS[-1] and int(r["raw_matrix_rank"]) > 3
    )
    require(bad == {13: 4, 25: 1}, "3D rank failures")
    body = [
        row("Geometry / order", "Per fold", "Both true", "Center only", r"$d$ only", "Both est."),
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{Planar KDE, 32 trials per row ($5^\circ$, 0.05)}} \\",
    ]
    for i, ((n, g), v) in enumerate(zip(product((1152, 9216), cases), p)):
        if i == 3:
            body.append(r"\addlinespace")
        body.append(row(cases[g], f"{n:,}", *v))
    body.extend(
        [
            r"\midrule",
            r"\multicolumn{6}{@{}l}{\textit{Exact 3D cones, 20 trials per row ($0.1^\circ$, 0.001)}} \\",
            row("Order 13", "--", *s),
            row("Order 25", "--", "--", "--", "--", extra[0]),
            row("Order 49", "--", "--", "--", "--", extra[1]),
        ]
    )
    return table(
        "paired-inputs",
        r"""Full recovery requires the correct count and the angle and weight
tolerances shown below. The last three columns identify the estimated inputs.
The two planar folds are independent. The same 20 cones were tested at
prespecified Gauss--Hermite orders 13 and 25 per coordinate and at order 49
in a follow-up check. Dashes indicate inapplicable or untested settings.""",
        "lrrrrr",
        body,
    )


def learned5():
    records = read(RESULTS / "learned_5d/learned-5d.csv", 6)
    (exact,) = [r for r in records if r["source"] == "exact"]
    nets = [r for r in records if r["source"] == "learned"]
    require({int(r["seed"]) for r in nets} == set(range(910000, 910000 + 5)), "5D seeds")
    for r in records:
        close(abs(num(r, "degree") - 1), r["degree_error"])
        require(num(r, "design_smin") > 0 and num(r, "degree") > 0, "5D calibration")
        for key in (
            "first_truth_norm",
            "second_truth_norm",
            "calibration_queries",
            "shell_queries",
        ):
            close(r[key], exact[key])
    require(
        [
            round(median(num(r, key) for r in nets), 3)
            for key in (
                "center_error",
                "degree_error",
                "calibrated_first_l2",
                "calibrated_second_fro",
            )
        ]
        == [0.130, 0.035, 0.131, 0.103],
        "5D errors",
    )
    cal, sh = int(exact["calibration_queries"]), int(exact["shell_queries"])
    require((cal, sh) == (18 * 8**5, 4096 * 16), "5D query budget")
    body = [row("Error", "Analytic field", "MLP median", "MLP range"), r"\midrule"]
    for key, label in [
        ("center_error", r"Center ($\sigma$ units)"),
        ("degree_error", "Absolute degree error"),
        ("calibrated_first_l2", "First moment (Euclidean)"),
        ("calibrated_second_fro", "Traceless second moment (Frobenius)"),
    ]:
        x = [num(r, key) for r in nets]
        a = num(exact, key)
        ref = "$" + rf"{a * 1e6:.2f}\times10^{{-6}}$" if a < 1e-5 else f"{a:.4f}"
        body.append(row(label, ref, f"{median(x):.3f}", f"{min(x):.3f}--{max(x):.3f}"))
    body.extend(
        [
            r"\midrule",
            rf"\multicolumn{{4}}{{@{{}}l}}{{Vector queries per recovery: {cal:,} for calibration ({cal / (cal + sh):.0%}".replace(
                "%", r"\%"
            )
            + rf") and {sh:,} for both moments.}} \\",
        ]
    )
    return table(
        "learned-5d",
        r"""One six-ray junction in five dimensions at $\sigma=0.18$ and $R=2$.
Both the analytic field and the five independently trained MLPs use estimated
centers and degrees. The target moment norms are """
        + f"{num(exact, 'first_truth_norm'):.3f} and {num(exact, 'second_truth_norm'):.3f}, respectively.",
        "lrrr",
        body,
    )


def spectrum():
    records = read(RESULTS / "spectrum/replayed-spectrum.csv", 160)
    grid = index(
        records, lambda r: (r["geometry"], int(r["seed"]), int(r["updates"]), int(r["order"]))
    )
    require(set(grid) == set(product(GEOMS, range(5), (1000, 5000), range(1, 5))), "Spectrum grid")
    rho = {
        int(r["mode"]): num(r, "relative_to_dc")
        for r in read(BASE / "harmonic_conditioning.csv", 72)
        if float(r["radius"]) == 3
    }
    worst = 0
    for (g, i, t, k), r in grid.items():
        close(rho[k], r["rho"])
        for field in ("moment_max_to_truth", "tangential_rms"):
            close(r[field], grid[g, i, t, 1][field])
        diff = abs(num(r, "h_complex_error") - rho[k] * num(r, "m_complex_error"))
        worst = max(worst, diff)
    require(worst < 1e-12, "Density-to-moment identity")

    def delta(g, i, k, f):
        return num(grid[g, i, 5000, k], f) - num(grid[g, i, 1000, k], f)

    points = {
        (g, i): (delta(g, i, 1, "tangential_rms"), delta(g, i, 1, "moment_max_to_truth"))
        for g, i in product(GEOMS, range(5))
    }
    split = [key for key, (x, y) in points.items() if x < 0 < y]
    lost = [
        (g, i) for g, i in split if any(delta(g, i, k, "g_complex_error") > 0 for k in range(1, 5))
    ]
    require((len(split), len(lost)) == (4, 3), "Replay counts")
    require(
        Counter(g for g, i in split) == {"regular_y": 2, "balanced_clustered_four": 2},
        "Replay geometries",
    )
    body = [
        r"& \multicolumn{2}{c}{Regular Y, seed 4} & \multicolumn{2}{c@{}}{Weak four, mean of 5} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        row("Error", "1k", "5k", "1k", "5k"),
        r"\midrule",
    ]
    for label, k, key in [
        ("Tangential score RMS", 1, "tangential_rms"),
        (r"Score mode $g_1$", 1, "g_complex_error"),
        (r"Score mode $g_4$", 4, "g_complex_error"),
        (r"Density mode $h_4$", 4, "h_complex_error"),
        (r"Angular moment $m_4$", 4, "m_complex_error"),
        (r"Maximum error vs.\ true moments", 1, "moment_max_to_truth"),
    ]:
        vals = [
            mean(num(grid[g, i, t, k], key) for i in seeds)
            for g, seeds in [("regular_y", [4]), ("weak_four", range(5))]
            for t in (1000, 5000)
        ]
        body.append(row(label, *(f"{v:.3f}" for v in vals)))
        if k == 4 and key == "g_complex_error":
            body.append(
                row(r"Integrated log mode $\ell_4$ ($g_4/(4i)$)", *(f"{v / 4:.3f}" for v in vals))
            )
    cap = rf"""Paired 1k and 5k fits (Appendix K.5) at $\sigma=0.1$, $R=3$. Mode errors compare
complex coefficients with those from the analytic score on the same grid.
The maximum uses true moments as reference. In {len(split)} of {len(points)} pairs,
score RMS fell while maximum moment error rose. In {len(lost)} of those {len(split)}, at least
one of the first four score modes worsened. The weak four-ray comparison
is a group average. None of its five pairs met both conditions."""
    multiplier = 1 / rho[4]
    require(round(multiplier, 3) == 2.883, "Fourth harmonic")
    require(
        [
            round(num(grid["regular_y", 4, t, 4], k), 3)
            for k in ["tangential_rms", "g_complex_error", "h_complex_error", "m_complex_error"]
            for t in [1000, 5000]
        ]
        == [0.525, 0.326, 0.022, 0.085, 0.046, 0.065, 0.133, 0.187],
        "Regular Y spectrum",
    )
    body.extend(
        [
            r"\midrule",
            rf"\multicolumn{{5}}{{@{{}}l}}{{Fourth-mode amplification $1/\rho_4={multiplier:.3f}$.}} \\",
        ]
    )
    shifts = {
        key: [
            mean(delta("weak_four", i, k, key + "_complex_error") for i in range(5))
            for k in range(1, 5)
        ]
        for key in ("g", "h", "m")
    }
    return table("replay-spectrum", cap, "lrrrr", body), points, shifts


def training():
    runs = read(BASE / "learned_score_convergence_runs.csv", 114)

    def key(r):
        return r["geometry"], r["architecture"], int(r["seed"])

    full = index([r for r in runs if r["mode"] == "full"], key)
    designs = {
        (g, a, i)
        for g, a, i in product(GEOMS, ("plain", "residual", "large_residual"), range(10))
        if (g, a) != ("weak_four", "large_residual")
    }
    require(set(full) == designs, "Incomplete training grid")
    require(len(full) == 110 and sum(r["mode"] == "pilot" for r in runs) == 4, "Run modes")
    rows = read(BASE / "learned_score_convergence_rows.csv", 1650)

    def checkpoint(r):
        return (*key(r), int(r["updates"]), num(r, "sigma"))

    raw = index(rows, checkpoint)
    steps = (1000, 5000, 10000, 20000, 50000)
    loss = defaultdict(list)
    mon = read(BASE / "learned_score_convergence_monitor.csv", 33000)
    monitor = index(mon, checkpoint)
    for k, run in full.items():
        rms = []
        for t in range(500, 50001, 500):
            rms.append(mean(num(monitor[k + (t, s)], "score_rms_to_population") for s in SCALES))
        plateau = next(
            (i + 1) * 500
            for i in range(39, 100)
            if min(rms[i - 9 : i + 1]) > 0.99 * min(rms[: i - 9])
        )
        close(plateau, run["plateau_step"])
        ids = set()
        for t, s in product(steps, SCALES):
            r = raw[k + (t, s)]
            ids.add((r["dataset_seed"], r["model_seed"]))
            require(
                (int(r["dataset_size"]), int(r["radius"]), int(r["query_count"])) == (8192, 3, 32),
                "Study design",
            )
            close(r[VALID], monitor[k + (t, s)]["score_rms_to_population"])
            close(r[SELECT], monitor[k + (t, s)]["score_rms_to_empirical"])
            if t >= 20000 and k[1] in ("plain", "residual"):
                loss[k[0], k[1], t].append(num(r, VALID))
        require(len(ids) == 1, "Seed changed between checkpoints")
    for g in GEOMS:
        choice = min(
            (mean(loss[g, a, t]), a, t) for a, t in product(("plain", "residual"), steps[-2:])
        )
        require(choice[1:] == ("plain", 50000), f"Selection {g}: {choice}")
    pairs = list(product(GEOMS, range(10)))

    def at(k, t, s=0.1):
        return raw[k[0], "plain", k[1], t, s]

    def success(r):
        correct = float(r["estimated_count"]) == int(r["true_count"])
        ok = correct and num(r, "angle_error_degrees") <= 5 and num(r, "weight_error_max") <= 0.05
        require(
            str(correct) == r["count_success"] and str(ok) == r["full_geometry_success"],
            "Recovery flags",
        )
        return int(correct), int(ok)

    def split(k, score, moment=MOM):
        a, b = at(k, 5000), at(k, 50000)
        return num(b, score) < num(a, score) and num(b, moment) > num(a, moment)

    decreases = defaultdict(list)
    divergence = []
    wins = []
    for g in GEOMS:
        keys = [k for k in pairs if k[0] == g]
        for field in (TEST, MOM):
            low, high = [mean(num(at(k, t), field) for k in keys) for t in (5000, 50000)]
            decreases[field].append(100 * (1 - high / low))
        divergence.append(sum(split(k, TEST) for k in keys))
        wins.append(sum(success(at(k, 50000))[1] for k in keys))
    require(divergence == [2, 2, 3, 3] and wins == [2, 2, 4, 2], "Convergence counts")
    flagged = [k for k in pairs if split(k, VALID)]
    require(
        flagged == [k for k in pairs if split(k, TEST)], "Validation/test divergence sets differ"
    )
    empirical = sum(
        split(k, "test_score_rms_to_empirical", "moment_max_error_to_empirical") for k in flagged
    )
    require(empirical == 7, "Empirical reference")
    main = [r for k, r in full.items() if k[1] != "large_residual"]
    big = [r for k, r in full.items() if k[1] == "large_residual"]

    def params(arch):
        (value,) = {int(r["parameter_count"]) for k, r in full.items() if k[1] == arch}
        return f"{value:,}"

    (updates,) = {int(r["updates"]) for r in full.values()}
    seeds = len({k[1] for k in pairs})
    weak_count = sum(success(at(k, 50000))[0] for k in pairs if k[0] == "weak_y")
    constants = {
        "Models": len(full),
        "MainModels": len(main),
        "CapacityModels": len(big),
        "GeometryCount": len(GEOMS),
        "CapacityGeometryCount": len({r["geometry"] for r in big}),
        "SeedCount": seeds,
        "SelectedUpdates": f"{updates:,}",
        "PlainParameters": params("plain"),
        "ResidualParameters": params("residual"),
        "LargeParameters": params("large_residual"),
        "Updates": f"{updates * len(full):,}",
        "WallHours": f"{sum(num(r, 'wall_clock_seconds') for r in full.values()) / 3600:.2f}",
        "PlateauRate": rf"{sum(bool(r['plateau_step']) for r in full.values()) / len(full) * 100:.0f}\%",
    }
    for name, field in [("Score", TEST), ("Moment", MOM)]:
        for suffix, fn in [("Min", min), ("Max", max)]:
            constants[name + "Improvement" + suffix] = rf"{fn(decreases[field]):.1f}\%"
    constants["FullSuccessRange"] = f"{min(wins)}--{max(wins)}/{seeds}"
    constants["WeakYCount"] = f"{weak_count}/{seeds}"

    def macros(data):
        return "".join(
            rf"\providecommand{{\Convergence{name}}}{{{val}}}" + "\n" for name, val in data.items()
        )

    require(
        [
            round(v, 1)
            for field in (TEST, MOM)
            for v in (min(decreases[field]), max(decreases[field]))
        ]
        == [9.8, 25.9, 13.3, 31.2],
        "Improvement ranges",
    )
    constants.update(
        PairedRuns=len(pairs), DivergentRuns=len(flagged), DivergentEmpirical=empirical
    )
    options = {s: [at(k, 50000, s) for k in pairs] for s in SCALES}
    selected = [
        min(group, key=lambda r: (num(r, SELECT), num(r, "sigma")))
        for group in zip(*options.values())
    ]
    dist = Counter(num(r, "sigma") for r in selected)
    require(dist == {0.1: 1, 0.2: 13, 0.4: 26}, "Scale distribution")
    cross = Counter((success(a)[1], success(b)[1]) for a, b in zip(options[0.4], selected))
    require(cross == {(1, 1): 20, (0, 1): 5, (0, 0): 15}, "Paired comparison")
    body = [row("Scale", "Correct count", "Full recovery", "Mean max. moment error"), r"\midrule"]
    for j, group in enumerate([*options.values(), selected]):
        a, b = map(sum, zip(*(success(r) for r in group)))
        require((a, b) == [(36, 10), (39, 19), (37, 20), (39, 25)][j], "Scale recovery")
        if j == 3:
            body.append(r"\midrule")
        label = rf"Fixed $\sigma={SCALES[j]}$" if j < 3 else "Validation shell"
        body.append(
            row(
                label,
                f"{a}/{len(group)}",
                f"{b}/{len(group)}",
                f"{mean(num(r, MOM) for r in group):.4f}",
            )
        )
    short = [
        r
        for r in read(BASE / "learned_score_evaluation_rows.csv", 520)
        if r["source"] == "learned_long"
        and int(r["steps"]) == 5000
        and int(r["dataset_size"]) == 8192
        and float(r["sigma"]) == 0.1
    ]
    require(len(short) == 40 and sum(r["success"] == "True" for r in short) == 6, "K.5 cohort")
    cap = r"""Scale selection for the 40 plain MLPs at 50k updates (Appendix K.6).
The center and $d=1$ are given, with $R=3$. Each MLP selects the scale
minimizing normalized score RMS discrepancy from its training-sample KDE
on a rotated validation grid. Recovery uses disjoint test angles."""
    convergence = []
    for g in GEOMS:
        group = [at(k, 50000) for k in pairs if k[0] == g]
        count, full_count = map(sum, zip(*(success(r) for r in group)))
        convergence.append(
            row(
                NAMES[g],
                "plain",
                constants["SelectedUpdates"],
                f"{mean(num(r, TEST) for r in group):.3g}",
                f"{mean(num(r, MOM) for r in group):.3g}",
                f"{count}/{len(group)}",
                f"{full_count}/{len(group)}",
            )
        )
    header = row("Geometry", "Arch.", "Updates", "Score RMS", "Moment err.", "Count", "Full")
    return (
        tabular("llrrrrr", header, convergence),
        macros(constants),
        table("scale-selection", cap, "lrrr", body),
    )


def certificates():
    counts = defaultdict(lambda: [0, 0, 0])
    for r in read(BASE / "certificate_execution_sweep.csv", 336):
        v = counts[num(r, "moment_error_bound")]
        for i, f in enumerate(["count_certified", "direction_certified", "weight_certified"]):
            v[i] += int(r[f] == "True")
    expected = [[48, 48, 48]] * 3 + [[48, 48, 24], [48, 24, 0], [48, 0, 0], [0, 0, 0]]
    require([v for k, v in sorted(counts.items())] == expected, "Certificate stages")
    body = [
        row("$10^{" + str(round(math.log10(level))) + "}$", *(f"{x}/48" for x in values))
        for level, values in sorted(counts.items())
    ]
    return tabular("rccc", row("Moment-error bound", "Count", "Directions", "Full geometry"), body)


def tabular(layout, header, body):
    return "\n".join(
        [
            r"\begin{tabular}{" + layout + "}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )


NAMES = dict(zip(GEOMS, ["clustered four", "regular Y", "weak four", "weak Y"]))


def appendix():
    values = {r["name"]: num(r, "value") for r in read(BASE / "appendix_constants.csv", 62)}
    fields = {
        "ArcCriticalRatio": f"{values['critical_sigma_over_delta']:.10f}",
        "ArcCriticalR": f"{values['critical_delta_over_sigma']:.10f}",
        "ArcDerivativeLower": f"{values['analytic_derivative_lower_bound']:.5f}",
        "FarFieldLogDensity": f"{values['log10_density']:.2f}",
        "FarFieldScoreNorm": f"{values['score_norm']:.2f}",
        "FiniteQueryTrials": f"{values['finite_query_trials']:,.0f}",
        "FiniteConditioningTrials": f"{values['finite_conditioning_trials']:,.0f}",
        "FiniteLocalizationTrials": f"{values['finite_localization_trials']:,.0f}",
        "CertificateExecutionTrials": f"{values['certificate_execution_trials']:,.0f}",
        "EmpiricalKDETrials": f"{values['empirical_trials']:,.0f}",
        "CoverageTrials": f"{values['coverage_trials']:,.0f}",
        "PerturbationTrials": f"{values['perturbation_trials']:,.0f}",
        "CoverageNonAbstaining": f"{values['coverage_non_abstaining']:,.0f}",
        "CoverageCorrectReported": f"{values['coverage_correct_non_abstaining']:,.0f}",
        "PerturbationNonAbstaining": f"{values['perturbation_non_abstaining']:,.0f}",
        "PerturbationCorrectReported": f"{values['perturbation_correct_non_abstaining']:,.0f}",
        "ScoreCoverageSlope": f"{values['score_coverage_slope']:.3f}",
        "MomentCoverageSlope": f"{values['moment_coverage_slope']:.3f}",
        "HeldoutSuccessLow": f"{values['heldout_blind_success_256']:.2%}",
        "HeldoutSuccessMedium": f"{values['heldout_blind_success_512']:.2%}",
        "HeldoutSuccessHigh": f"{values['heldout_blind_success_1024']:.2%}",
        "PerturbationBlindMin": f"{values['perturbation_blind_success_min']:.0%}",
        "PerturbationBlindMax": f"{values['perturbation_blind_success_max']:.0%}",
        "CenterPerfectMaxOffset": f"{values['center_perfect_max_offset']:.1f}",
        "CenterPerfectSuccess": f"{values['center_perfect_success_rate']:.0%}",
        "CenterFirstDegradedOffset": f"{values['center_first_degraded_offset']:.1f}",
        "CenterFirstDegradedSuccess": f"{values['center_first_degraded_success_rate']:.2%}",
        "LearnedSeedCount": f"{values['learned_seed_count']:,.0f}",
        "LearnedPlainParameters": f"{values['learned_plain_parameter_count']:,.0f}",
        "LearnedResidualParameters": f"{values['learned_residual_parameter_count']:,.0f}",
        "LearnedStandardModels": f"{values['learned_standard_model_count']:,.0f}",
        "LearnedLongModels": f"{values['learned_long_model_count']:,.0f}",
        "LearnedEvaluationRows": f"{values['learned_evaluation_rows']:,.0f}",
        "LearnedOptimizerUpdates": f"{values['learned_optimizer_updates']:,.0f}",
        "LearnedTotalModels": f"{values['learned_total_model_count']:,.0f}",
        "LearnedTotalUpdates": f"{values['learned_total_optimizer_updates']:,.0f}",
        "SensitivityWallMinutes": f"{values['sensitivity_wall_clock_seconds'] / 60:.2f}",
        "LearnedEvaluationWallMinutes": f"{values['learned_evaluation_wall_clock_seconds'] / 60:.2f}",
        "LearnedTotalWallMinutes": f"{values['learned_total_wall_clock_seconds'] / 60:.2f}",
        "LearnedPeakCudaReservedMiB": f"{values['learned_peak_cuda_reserved_bytes'] / 2**20:.1f}",
        "SensitivityCpuPilotSeconds": f"{values['sensitivity_cpu_pilot_seconds']:.1f}",
        "LearnedEvaluationCpuPilotSeconds": f"{values['learned_evaluation_cpu_pilot_seconds']:.1f}",
        "SensitivityCpuPilotUpdates": f"{values['sensitivity_cpu_pilot_updates']:,.0f}",
        "LearnedEvaluationCpuPilotUpdates": f"{values['learned_evaluation_cpu_pilot_updates']:,.0f}",
        "LearnedStagewiseGeometryCount": f"{values['learned_stagewise_geometry_count']:,.0f}",
        "LearnedStagewiseCountFloor": f"{values['learned_stagewise_count_floor']:,.0f}/{values['learned_seed_count']:.0f}",
        "LearnedStagewiseFullCeiling": f"{values['learned_stagewise_full_ceiling']:,.0f}/{values['learned_seed_count']:.0f}",
        "ClusterPlainLongCount": f"{values['cluster_plain_long_count']:,.0f}/{values['learned_seed_count']:.0f}",
        "ClusterResidualLongCount": f"{values['cluster_residual_long_count']:,.0f}/{values['learned_seed_count']:.0f}",
        "WeakFourPlainLongCount": f"{values['weak_four_plain_long_count']:,.0f}/{values['learned_seed_count']:.0f}",
        "WeakFourResidualLongCount": f"{values['weak_four_residual_long_count']:,.0f}/{values['learned_seed_count']:.0f}",
        "WeakYPlainLongCount": f"{values['weak_y_plain_long_count']:,.0f}/{values['learned_seed_count']:.0f}",
        "WeakYResidualLongCount": f"{values['weak_y_residual_long_count']:,.0f}/{values['learned_seed_count']:.0f}",
        "SensitivityUndercountSettings": f"{values['sensitivity_undercount_setting_count']:,.0f}",
        "SensitivityUndercountSeeds": f"{values['sensitivity_undercount_seed_count']:,.0f}/{values['learned_seed_count']:.0f}",
        "SensitivityLongControls": f"{values['sensitivity_long_control_count']:,.0f}",
        "SensitivityLongFailureMin": f"{values['sensitivity_long_failure_min']:.0%}",
        "SensitivityLongFailureMax": f"{values['sensitivity_long_failure_max']:.0%}",
    }
    return "".join(
        rf"\providecommand{{\{key}}}{{{val}}}" + "\n" for key, val in fields.items()
    ).replace("%", r"\%")


def calibration():
    data = read(BASE / "single_scale_joint_recovery.csv", 265)
    body = []

    def entry(label, source, dim, noise):
        group = [
            r
            for r in data
            if r["experiment"] == "weak_calibration"
            and r["source"] == source
            and int(r["dimension"]) == dim
            and (noise is None or num(r, "score_noise_rms") == noise)
        ]
        require(len(group) == (5 if noise is None else 20), "Calibration sample size")

        def error(key):
            values = [num(r, key) for r in group]
            if source == "exact_cone":
                m, p = f"{max(values):.1e}".split("e")
                return "$" + m + r"\times10^{" + str(int(p)) + "}$"
            return "$" + f"{median(values):.3f}" + "$"

        body.append(
            row(
                label,
                dim,
                len(group),
                error("center_error_normalized"),
                error("dimension_error"),
                "--",
            )
        )

    for dim in [2, 3, 5]:
        entry("Exact weak calibration", "exact_cone", dim, 0.0)
    for dim in [2, 3, 5]:
        entry(r"Score perturbation ($\mathrm{RMS}=0.01$)", "perturbed_cone", dim, 0.01)
    group = [r for r in data if r["experiment"] == "spherical_recovery"]
    wins = sum(
        int(r["ray_count_true"]) == int(r["ray_count_estimated"])
        and num(r, "direction_error_degrees") <= 0.1
        and num(r, "weight_error_max") <= 0.001
        for r in group
    )
    require(wins == len(group) == 20, "3D recovery")
    body.append(
        row("Exact score-shell reconstruction", 3, len(group), "--", "--", f"{wins}/{len(group)}")
    )
    entry("Learned-score weak calibration", "learned_score", 3, None)
    header = row(
        "Task and field", "$D$", "Runs", "Center error", r"$|\widehat d-d|$", "Full geometry"
    )
    return tabular("@{}llrrrr@{}", header, body)


def evaluation():
    data = read(BASE / "learned_score_evaluation_rows.csv", 520)
    rows = [r for r in data if int(r["dataset_size"]) == 8192 and num(r, "sigma") == 0.1]
    body = []

    def rate(group, field):
        require(len(group) == 5, "Expected five seeds")
        return f"{sum(r[field] == 'True' for r in group)}/{len(group)}"

    for geom, arch in product(GEOMS, ("plain", "residual")):
        cell = [r for r in rows if r["geometry"] == geom]
        ref = [r for r in cell if r["source"] == "empirical_kde"]
        early, late = (
            [r for r in cell if r["architecture"] == arch and r["source"] == source]
            for source in ["learned_standard", "learned_long"]
        )
        matched = [r for r in late if r["count_success"] == "True"]
        body.append(
            row(
                NAMES[geom],
                arch,
                rate(ref, "success"),
                *(rate(early, f) + r"$\to$" + rate(late, f) for f in ["count_success", "success"]),
                *(
                    f"{median(num(r, f) for r in matched):.3f}"
                    for f in ["angle_error_degrees", "weight_error_max"]
                ),
            )
        )
    header = row(
        "Geometry",
        "Network",
        "Emp.",
        r"Count 1k$\to$5k",
        r"Full 1k$\to$5k",
        "Angle 5k",
        "Weight 5k",
    )
    long = [r for r in rows if r["source"] == "learned_long"]
    thresholds = []
    for angle_deg in (2, 5, 10):
        counts = [
            sum(
                r["count_success"] == "True"
                and num(r, "angle_error_degrees") <= angle_deg
                and num(r, "weight_error_max") <= w
                for r in long
            )
            for w in (0.02, 0.05, 0.1)
        ]
        thresholds.append(
            row("$" + str(angle_deg) + r"^\circ$", *(f"{v}/{len(long)}" for v in counts))
        )
    return tabular("llrccrr", header, body), tabular(
        "lccc", row("Angle tolerance", "$0.02$", "$0.05$", "$0.10$"), thresholds
    )

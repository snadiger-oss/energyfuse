"""Render the ICML-width figures from the exact source CSVs beside this file."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from math import isclose
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


BLUE = "#006e9a"
ORANGE = "#a25220"
PURPLE = "#65488c"
INK = "#192a39"
MUTED = "#455667"
GRID = "#e3e8eb"
SPINE = "#81919c"
GROUPS = ["#deedf3", "#eae3f3", "#dce6f5", "#e8e9f4"]
DIRECTION = {"Split win": BLUE, "Whole win": ORANGE, "Inconclusive": PURPLE}
FIGURES = ("01_stock_comparison", "02_split_vs_whole", "03_input_shape_and_plan_selection")
TEX = False


def configure(use_tex):
    global TEX
    TEX = use_tex
    family = "Times" if TEX else "DejaVu Serif"
    if not TEX:
        matplotlib.font_manager.findfont(family, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [family], "font.size": 8.3,
        "text.usetex": TEX, "text.latex.preamble": r"\usepackage{times}",
        "axes.labelsize": 9.5, "axes.labelcolor": INK, "axes.edgecolor": SPINE,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "axes.unicode_minus": False,
        "axes.linewidth": .55, "lines.linewidth": 1.05, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 3 if not TEX else 42,
    })


def text(value):
    if TEX:
        return value.replace("%", r"\%").replace("–", "--").replace("†", r"\textdagger{}")
    return value


def pct(value, digits=2):
    return text(f"{float(value):+.{digits}f}%")


def style(axis, grid):
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(length=2.5, width=.5, pad=2.5)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=.45)


def save(fig, name):
    pdf, png = [OUT / f"{name}.{ext}" for ext in ("pdf", "png")]
    fig.savefig(pdf, metadata={"Creator": "Matplotlib and EnergyFuse archived results"})
    fig.savefig(png, dpi=300)
    plt.close(fig)


def stock():
    data = read_csv(OUT / "01_stock_comparison.csv")
    # Label positions are frozen for these exact sixteen points. Leaders preserve measured coordinates.
    labels = {
        "C01": (-28, 22.7, "left"), "C02": (-58, 43, "left"),
        "C03": (-74.7, 80.5, "left"), "C04": (-61, 50.3, "left"),
        "C05": (-67, 59.5, "left"), "C06": (-97.5, 33, "left"),
        "C08": (-47, 14.5, "right"), "C09": (-8, 12.4, "right"),
        "C10": (-81, 69.6, "left"), "C11": (-56.9, 36.6, "left"),
        "C12": (-35.9, 32.7, "left"), "C13": (33, -41.4, "right"),
        "C14": (-62.9, 23.6, "right"), "C15": (7.5, 2.7, "left"),
        "C16": (12.4, -12.3, "left"), "C17": (-7.8, -9.1, "right"),
    }
    fig, ax = plt.subplots(figsize=(6.75, 3.35))
    fig.subplots_adjust(left=.096, right=.975, bottom=.147, top=.895)
    style(ax, "both")
    ax.axhline(0, color=SPINE, linewidth=.68, zorder=1)
    ax.axvline(0, color=SPINE, linewidth=.68, zorder=1)
    ax.set(xlim=(-103, 47), ylim=(-48, 88), xlabel=text("Median runtime change vs. torch.compile (%)"),
           ylabel=text("Median paired GPU energy saving (%)"))
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    counts = Counter(r["verdict"] for r in data)
    handles = [
        Line2D([], [], linestyle="none", marker=marker, color=color, markersize=5,
               label=f"{label} ({counts[key]})")
        for key, label, marker, color in (
            ("Planner win", "EnergyFuse win", "o", BLUE), ("Stock win", "torch.compile win", "D", ORANGE))
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2,
              borderaxespad=0, frameon=False, handletextpad=.35, columnspacing=1.6)
    for row in data:
        x, y = [float(row[k]) for k in ("runtime_change_pct", "saving_pct")]
        cid = row["case_id"]
        planner = row["verdict"] == "Planner win"
        color, marker = (BLUE, "o") if planner else (ORANGE, "D")
        ax.scatter(x, y, marker=marker, s=20, color=color, linewidths=.3, zorder=4)
        lx, ly, alignment = labels[cid]
        ax.annotate(row["label"], xy=(x, y), xytext=(lx, ly), ha=alignment, va="center",
                    fontsize=8, color=INK,
                    arrowprops={"arrowstyle": "-", "color": SPINE, "lw": .4, "shrinkA": 1.5,
                                "shrinkB": 2.0}, zorder=3)
    # Magnify the two close wins at their measured coordinates.
    inset = ax.inset_axes([.795, .475, .15, .22])
    inset.set(xlim=(-1.8, -.45), ylim=(1.15, 1.65), xticks=[-1.5, -1, -.5], yticks=[1.2, 1.6])
    inset.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    inset.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    inset.yaxis.tick_right()
    inset.tick_params(labelsize=7.1, length=2, width=.5, pad=1.5)
    inset.set_axisbelow(True)
    inset.grid(color=GRID, linewidth=.4)
    for row in data:
        if row["case_id"] in {"C09", "C17"}:
            inset.scatter(float(row["runtime_change_pct"]), float(row["saving_pct"]),
                          marker="o", s=20, color=BLUE, linewidths=.3)
    indicator = ax.indicate_inset_zoom(inset, edgecolor=SPINE, linewidth=.5)
    for index, connector in enumerate(indicator.connectors):
        connector.set_visible(index == 1)
    save(fig, FIGURES[0])


def round_labels(data, pairs):
    by_case = defaultdict(dict)
    for pair in pairs:
        rounds = by_case[pair["case_id"]]
        index = int(pair["round_index"])
        if index in rounds:
            raise ValueError(f"Duplicate validation round for {pair['case_id']}: {index}")
        rounds[index] = pair
    if by_case.keys() != {row["case_id"] for row in data}:
        raise ValueError("Paired validation cases differ from the plotted cases")
    labels = {}
    for row in data:
        case = row["case_id"]
        count = int(row["rounds"])
        rounds = by_case[case]
        if count != 10 or rounds.keys() != set(range(count)):
            raise ValueError(f"Expected ten unique paired rounds for {case}")
        savings = []
        for pair in rounds.values():
            if (pair["target"], pair["reference"]) != (row["split_plan"], row["whole_plan"]):
                raise ValueError(f"Different split or whole plan in the paired CSV for {case}")
            split = Fraction(int(pair["target_delta_mj"]), int(pair["target_calls"]))
            whole = Fraction(int(pair["reference_delta_mj"]), int(pair["reference_calls"]))
            savings.append(100 * (whole - split) / whole)
        split_wins = sum(value > 0 for value in savings)
        whole_wins = sum(value < 0 for value in savings)
        ties = count - split_wins - whole_wins
        stored = tuple(int(row[key]) for key in ("lower", "higher", "ties"))
        direction = ("Split win" if split_wins >= 9 else
                     "Whole win" if whole_wins >= 9 else "Inconclusive")
        if ((split_wins, whole_wins, ties) != stored or direction != row["direction"]
                or not isclose(float(median(savings)), float(row["saving_pct"]), abs_tol=1e-10)):
            raise ValueError(f"Paired validation differs from the archived Figure 2 results for {case}")
        if split_wins == whole_wins:
            labels[case] = f"Tie {split_wins}–{whole_wins}"
        else:
            leader = "Split" if split_wins > whole_wins else "Whole"
            labels[case] = f"{leader} {max(split_wins, whole_wins)}/{count}"
    return labels


def split_whole():
    data = read_csv(OUT / "02_split_vs_whole.csv")
    labels = round_labels(data, read_csv(OUT / "02_split_vs_whole_pairs.csv"))
    fig = plt.figure(figsize=(6.75, 3.56))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.63, 3.23, 1.48], left=.027, right=.982,
                           bottom=.136, top=.887, wspace=.10)
    names, ax, notes = [fig.add_subplot(grid[i]) for i in range(3)]
    for a in (names, ax, notes):
        a.set_ylim(len(data) - .54, -.54)
    for a in (names, notes):
        a.set_axis_off()
    names.text(0, 1.035, "Workload and input", transform=names.transAxes, fontweight="bold")
    notes.text(0, 1.035, "Lower-energy rounds", transform=notes.transAxes, fontweight="bold")
    style(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=SPINE, linewidth=.68)
    ax.set(xlim=(-10.1, 37.9), yticks=[], xlabel=text("Median paired GPU energy saving from splitting (%)"))
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.yaxis.set_visible(False)
    for i, row in enumerate(data):
        value, verdict = float(row["saving_pct"]), row["direction"]
        color = DIRECTION[verdict]
        mark = "*" if row["descriptive"] == "True" else ""
        if row["whole_validation_eligible"] == "False":
            mark += "†"
        names.text(0, i, text(row["label"] + mark), va="center", fontsize=8.15)
        ax.barh(i, value, height=.44, color=color)
        ax.annotate(pct(value), xy=(value, i), xytext=(2.8 if value >= 0 else -2.8, 0),
                    textcoords="offset points", va="center", ha="left" if value >= 0 else "right",
                    color=color, fontsize=8.15)
        notes.text(0, i, text(labels[row["case_id"]]), va="center", color=color, fontsize=8.15)
    save(fig, FIGURES[1])


STAGE_LABELS = {
    "softcap": "Softcap", "temperature": "Temperature", "softmax": "Softmax",
    "c_fc": "Up projection", "act": "GELU", "c_proj": "Down projection",
    "conv1": "Conv1", "bn1+relu": "BN1+ReLU", "conv2": "Conv2",
    "bn2+add+relu": "BN2+add\n+ReLU", "norm1+silu": "GN1+SiLU",
    "norm2+silu": "GN2+SiLU", "conv2+add": "Conv2+add",
}


def groups_at(axis, y, groups):
    start, width = .350, .358
    height = .92 if any("\n" in STAGE_LABELS[stage] for group in groups for stage in group) else .84
    if not groups:
        axis.add_patch(Rectangle((start, y - height / 2), width, height,
                                 facecolor="#e9ebed", edgecolor="#9ca8af", linewidth=.5))
        axis.text(start + width / 2, y, "torch.compile", ha="center", va="center", fontsize=8.25)
        return
    gap = .009
    stage_width = (width - gap * (len(groups) - 1)) / sum(map(len, groups))
    for i, group in enumerate(groups):
        axis.add_patch(Rectangle((start, y - height / 2), stage_width * len(group), height,
                                 facecolor=GROUPS[i], edgecolor="#8799ae", linewidth=.5))
        for offset, stage in enumerate(group):
            label = STAGE_LABELS[stage]
            axis.text(start + stage_width * (offset + .5), y, label,
                      ha="center", va="center", fontsize=7.1 if "\n" in label else 7.9, linespacing=.84)
        start += stage_width * len(group) + gap


def shapes():
    data = read_csv(OUT / "03_input_shape_and_plan_selection.csv")
    fig = plt.figure(figsize=(6.75, 2.94))
    layout = fig.add_axes([0, .142, 1, .715], frameon=False)
    bars = fig.add_axes([.744, .142, .228, .715])
    layout.set(xlim=(0, 1), ylim=(-.58, 9.77))
    layout.set_axis_off()
    bars.set(xlim=(-52, 100), ylim=layout.get_ylim(), yticks=[])
    bars.spines["left"].set_visible(False)
    style(bars, "x")
    bars.axvline(0, color=SPINE, linewidth=.68)
    bars.set_xticks([-40, 0, 40, 80])
    bars.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    layout.text(.021, 1.025, "Component", transform=layout.transAxes, fontweight="bold")
    layout.text(.224, 1.025, "Input", transform=layout.transAxes, fontweight="bold")
    layout.text(.350, 1.025, "Compilation groups", transform=layout.transAxes, fontweight="bold")
    bars.set_title(text("EnergyFuse candidate vs.\ntorch.compile\nGPU energy saving (%)"),
                   fontsize=8.4, fontweight="bold", loc="left", pad=4, linespacing=.94)
    row_positions = (9.0, 8.03, 6.49, 5.52, 4, 3.03, 1.49, .52)
    for index, (row, y) in enumerate(zip(data, row_positions, strict=True)):
        if index % 2 == 0:
            name = row["component"].replace(" residual block", "\nresidual block")
            center = (y + row_positions[index + 1]) / 2
            layout.text(.021, center, name, fontsize=8.55, va="center", fontweight="bold", linespacing=.9)
        layout.text(.224, y, row["shape_label"], va="center", fontsize=8.05)
        groups_at(layout, y, json.loads(row["groups"]))
        saving = float(row["saving_pct"])
        color = BLUE if saving >= 0 else ORANGE
        bars.barh(y, saving, height=.51, color=color)
        bars.annotate(pct(saving, 1), xy=(max(saving, 0), y), xytext=(2.2, 0),
                      textcoords="offset points", va="center", ha="left", color=color, fontsize=7.9)
    save(fig, FIGURES[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", choices=("latex", "builtin"), default="builtin")
    args = parser.parse_args()
    configure(args.font == "latex")
    stock()
    split_whole()
    shapes()
    row, = read_csv(OUT / "04_calibration_break_even.csv")
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    cost = float(row["calibration_kj"])
    cross = float(row["break_even_million_calls"])
    x = [0, 2 * cross]
    for label, start, slope, color in [
        ("EnergyFuse", cost, "cached_slope_kj_per_million", BLUE),
        ("Native torch.compile", 0, "stock_slope_kj_per_million", ORANGE),
    ]:
        ax.plot(x, [start + n * float(row[slope]) for n in x], label=label, color=color)
    ax.axvline(cross, color=MUTED, linestyle=":")
    ax.set(xlabel="GPT-2 block calls (millions)", ylabel="Cumulative GPU energy (kJ)", xlim=x)
    ax.legend(title=f"Break-even at {cross:.2f} million calls")
    save(fig, "04_calibration_break_even")


if __name__ == "__main__":
    main()

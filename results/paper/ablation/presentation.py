"""Paper figure for the offline ablation."""

import csv
from pathlib import Path

EFFECTS = ("A_to_B", "C_to_D", "A_to_C", "B_to_D")


def render(out, cases, effects_by):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    blue, orange, purple = "#006e9a", "#a25220", "#65488c"
    ink, muted, grid, spine = "#192a39", "#455667", "#e3e8eb", "#81919c"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.3,
                         "text.usetex": False, "text.latex.preamble": r"\usepackage{times}",
                         "axes.labelcolor": ink, "axes.edgecolor": spine, "text.color": ink,
                         "xtick.color": muted, "ytick.color": muted, "xtick.labelsize": 7.4,
                         "ytick.labelsize": 7.6, "axes.linewidth": .55, "axes.unicode_minus": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    labels = [r["case_id"] + "  " + r["label"] + (r"$^{*}$" if r["descriptive"] else "") for r in cases]
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 4.05), sharey=True)
    fig.subplots_adjust(left=.294, right=.98, bottom=.155, top=.83, wspace=.27)
    colors = {"target": blue, "reference": orange, "inconclusive": purple}
    titles = ("Whole\nLaunch to replay", "Split\nLaunch to replay", "Launch\nWhole to split", "Replay\nWhole to split")
    for i, (ax, key, title) in enumerate(zip(axes, EFFECTS[:4], titles)):
        ax.set_title(title, fontsize=8.0, pad=5)
        ax.yaxis.set_ticks(range(len(cases)), labels)
        ax.set_ylim(len(cases)-.5, -.5)
        ax.tick_params(axis="y", labelleft=i == 0, length=0, pad=4)
        ax.tick_params(axis="x", length=2.4, width=.5, pad=2.5)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.axvline(0, color=spine, linewidth=.6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, linewidth=.45)
        relevant = [effects_by[c["case_id"], k] for c in cases for k in
                    (EFFECTS[:2] if i < 2 else (key,))]
        left = min(0, min(v["saving_pct_ci_low"] for v in relevant))
        right = max(0, max(v["saving_pct_ci_high"] for v in relevant))
        margin = (right-left)*.055
        ax.set_xlim(left-margin, right+margin)
        for y, case in enumerate(cases):
            val = effects_by[case["case_id"], key]
            lo, point, hi = (val[f"saving_pct_{k}"] for k in ("ci_low", "median", "ci_high"))
            color = colors[val["direction"]]
            ax.hlines(y, lo, hi, color=color, lw=.80)
            ax.plot(point, y, "o", color=color, markersize=3.0)
    handles = [Line2D([0], [0], marker="o", color=color, lw=.8, markersize=3.0, label=label)
               for color, label in zip((blue, orange, purple),
                                       ("Target lower in $\\geq$9 rounds", "Reference lower in $\\geq$9 rounds",
                                        "Inconclusive"))]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.987, .99), ncol=3,
               frameon=False, fontsize=7.5, handlelength=1.2, handletextpad=.4, columnspacing=1.4)
    fig.text(.632, .067, r"Paired GPU energy saving (%)", ha="center", fontsize=8.6)
    fig.text(.294, .025, r"$^{*}$ Descriptive split. Eligibility is shown in the tables.", fontsize=7.3)
    fig.savefig(out / "grouping_replay_ablation.pdf")
    fig.savefig(out / "grouping_replay_ablation.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    with (out / "cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    for row in cases:
        row["descriptive"] = row["descriptive"] == "True"
    effects = {}
    with (out / "comparisons.csv").open() as f:
        for row in csv.DictReader(f):
            if row["comparison"] in EFFECTS:
                for field in ("ci_low", "median", "ci_high"):
                    key = "saving_pct_" + field
                    row[key] = float(row[key])
                effects[row["case_id"], row["comparison"]] = row
    render(out, cases, effects)

"""Audit the fresh paired readings and render the Section 6 figures."""

import argparse
import csv
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parent
STOCK = "stock_max_autotune_no_cudagraphs"
MEGA = "c05_single_kernel_graph"
CASES = {"C05": ("GPT-2 MLP", "b32"), "C12": ("ResNet-18", "b8")}
COLORS = {"EnergyFuse": "#006e9a", "torch.compile": "#a25220",
          "TensorRT": "#65488c", "Megakernel": "#65488c"}
INK, MUTED, GRID, SPINE = "#192a39", "#455667", "#e3e8eb", "#81919c"


def read(path):
    return json.loads(path.read_text())


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def route_name(name):
    if name == STOCK:
        return "torch.compile"
    if name == MEGA:
        return "Megakernel"
    if name.startswith("tensorrt_"):
        return "TensorRT"
    if name.startswith("p"):
        return "EnergyFuse"
    raise ValueError(f"Unexpected route {name}")


def observations(trials, kind, minimum):
    rounds = {}
    for trial in trials:
        if trial["kind"] != kind:
            continue
        idx = trial["round_index"]
        assert trial["status"] == "ok" and idx not in rounds, trial
        assert trial["elapsed_seconds"] >= minimum and trial["completed_iterations"] > 0, trial
        if kind == "energy":
            reading = Fraction(trial["energy_end_mj"] - trial["energy_start_mj"], trial["completed_iterations"])
            assert reading > 0 and isclose(float(reading), 1000 * trial["energy_joules_per_execution"])
        else:
            reading = trial["seconds_per_execution"] * 1e6
            assert reading > 0
        rounds[idx] = reading
    assert sorted(rounds) == list(range(10)), (kind, rounds)
    return list(map(rounds.__getitem__, range(10)))


def read_case(case, path):
    summary = read(path / "summary.json")
    manifest = read(path / "manifest.json")
    raw = read(path / "paired.json")
    candidates = read(path / "candidates.json")
    assert summary["status"] == "complete" and raw["complete"] and summary["case"] == case
    assert set(summary["medians"]) == set(candidates) == set(raw["candidates"])
    assert manifest["measurement"] == raw["config"]
    assert summary["planner_id"] == manifest["selected_route"] and manifest["stock_speed_reference"] == STOCK
    spec = manifest["input_spec"]
    shape = spec["inputs"][0]["shape"]
    assert len(spec["inputs"]) == 1 and spec["inputs"][0]["dtype"] == "bfloat16"
    assert shape == {"C05": [32, 1, 768], "C12": [8, 64, 56, 56]}[case]
    assert manifest["input_refresh"] == "on_change"
    minimum = raw["config"]["window_seconds"]
    inputs = " × ".join(map(str, shape))
    rows, effects, pairs = [], [], {}
    for route, stats in summary["medians"].items():
        candidate = candidates[route]
        trace = candidate["profiling"]
        trials = raw["candidates"][route]["trials"]
        timing = observations(trials, "timing", minimum)
        energy = observations(trials, "energy", minimum)
        pairs[route] = timing, energy
        assert isclose(median(timing), stats["runtime_us"])
        assert isclose(float(median(energy)), stats["energy_mj"])
        assert candidate["correctness"]["status"] == "passed"
        assert trace["status"] == "observed" and trace["replay_check"] == "passed"
        assert stats["within_stock_5_pct"] == (median(timing) <= summary["stock_limit_us"])
        rows.append(dict(case=case, workload=manifest["workload"], input_shape=inputs,
                         dtype="BF16", implementation=route_name(route), route=route,
                         execution="explicit CUDA Graph replay" if candidate["mode"] == "graph" else "ordinary launch",
                         compute_kernels=trace["kernel_launches_per_invocation"],
                         median_us=stats["runtime_us"], median_mj=stats["energy_mj"],
                         within_stock_5_pct=stats["within_stock_5_pct"],
                         within_fastest_tested_5_pct=stats["within_fastest_tested_5_pct"],
                         stock_limit_us=summary["stock_limit_us"],
                         setup_seconds=candidate["total_setup_seconds"], timing_rounds=10, energy_rounds=10,
                         step=f'{manifest["slurm_job_id"]}.{manifest["slurm_step_id"]}',
                         evidence=path.relative_to(OUT).as_posix()))
    time, energy = pairs[summary["planner_id"]]
    for route, comparison in summary["comparisons"].items():
        alt_time, alt_energy = pairs[route]
        savings = sorted(float(100 * (b - a) / b) for a, b in zip(energy, alt_energy))
        change = sorted(100 * (a / b - 1) for a, b in zip(time, alt_time))
        for name, samples in (("energy_saving_pct", savings), ("runtime_change_pct", change)):
            assert isclose(median(samples), comparison[f"median_{name}"], abs_tol=1e-10)
            expected = comparison[f"interval_{name}"]
            assert all(isclose(a, b, abs_tol=1e-10) for a, b in zip([samples[1], samples[-2]], expected))
        lower = sum(a < b for a, b in zip(energy, alt_energy))
        higher = sum(a > b for a, b in zip(energy, alt_energy))
        ties = 10 - lower - higher
        assert (lower, higher, ties) == tuple(comparison[f"{key}_lower_rounds"]
                                               for key in ("EnergyFuse", "alternative", "tie"))
        verdict = "EnergyFuse" if lower >= 9 else "alternative" if higher >= 9 else "inconclusive"
        assert verdict == comparison["energy_verdict"]
        effects.append(dict(case=case, energyfuse=summary["planner_id"], alternative=route_name(route),
                            alternative_route=route, median_energy_saving_pct=median(savings),
                            energy_ci_lo_pct=savings[1], energy_ci_hi_pct=savings[-2],
                            median_runtime_change_pct=median(change),
                            runtime_ci_lo_pct=change[1], runtime_ci_hi_pct=change[-2],
                            energyfuse_lower_rounds=lower, alternative_lower_rounds=higher, ties=ties,
                            energyfuse_within_5_pct_of_alternative=comparison["energyfuse_within_5_pct_of_alternative"],
                            energy_verdict=verdict))
    build = summary["engine_build"]
    return rows, effects, dict(case=case, engine_build_seconds=build["wall_seconds"],
                               engine_build_energy_j=build["energy_j"],
                               energy_start_mj=build["energy_start_mj"], energy_end_mj=build["energy_end_mj"],
                               evidence=(path / "summary.json").relative_to(OUT).as_posix())


def render_metrics(fig, slots, rows, cases, alternative, add_kernel_counts=False):
    implementations = ["EnergyFuse", alternative, "torch.compile"]
    for slot, (field, unit) in zip(slots, [("median_mj", r"GPU energy (mJ/call)"),
                                           ("median_us", r"Runtime ($\mu$s/call)")]):
        ax = fig.add_subplot(slot)
        width = .23
        data = {(row["case"], row["implementation"]): row for row in rows}
        maximum = max(data[(case, name)][field] for case in cases for name in implementations)
        for offset, name in enumerate(implementations, start=-1):
            ax.bar([i + offset * width for i in range(len(cases))],
                   [data[(case, name)][field] for case in cases], width=width * .89,
                   color=COLORS[name], zorder=3)
        ax.set_ylim(0, maximum * 1.14)
        ax.set_xlim(-.53, len(cases) - .47)
        if add_kernel_counts:
            labels = [f"{data[(cases[0], name)]['compute_kernels']}" for name in implementations]
            ax.set_xticks([-width, 0, width], labels)
        else:
            ax.set_xticks(range(len(cases)), ["\n".join(CASES[case]) for case in cases])
        ax.set_title(unit, fontsize=8.3, pad=5)
        ax.spines[["right", "top"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(length=2.5, width=.5, pad=2.5)
        ax.tick_params(axis="x", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.45)
    return [Patch(facecolor=COLORS[name], label=name) for name in implementations]


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", metadata={"Creator": "Matplotlib and EnergyFuse case-study results"})
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)


def render(rows):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.3,
        "text.usetex": False, "text.latex.preamble": r"\usepackage{times}",
        "axes.labelcolor": INK, "axes.edgecolor": SPINE, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6, "axes.unicode_minus": False,
        "axes.linewidth": .55, "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "legend.fontsize": 7.8, "legend.frameon": False,
    })
    configs = [(list(CASES), "TensorRT", False, "05_tensorrt_comparison"),
               (["C05"], "Megakernel", True, "06_megakernel_comparison")]
    for cases, alternative, with_counts, stem in configs:
        fig = plt.figure(figsize=(3.25, 1.93))
        slots = fig.add_gridspec(1, 2, left=.12, right=.98, top=.73, bottom=.18, wspace=.29)
        handles = render_metrics(fig, slots, rows, cases, alternative, with_counts)
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(.51, 1),
                   columnspacing=1, handlelength=1.15, handletextpad=.4)
        if with_counts:
            fig.text(.54, .040, "Compute kernels per call", ha="center", fontsize=7.6)
        save(fig, stem)

    fig = plt.figure(figsize=(6.75, 2.04))
    left, right = fig.add_gridspec(1, 2, left=.055, right=.989, top=.71, bottom=.175, wspace=.30)
    for slot, x, title, (cases, alternative, with_counts, _) in zip(
        (left, right), (.26, .79), ("(a) TensorRT", "(b) Megakernel"), configs
    ):
        handles = render_metrics(fig, slot.subgridspec(1, 2, wspace=.27), rows, cases, alternative, with_counts)
        fig.text(x, .94, title, ha="center")
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(x, .939),
                   columnspacing=1, handlelength=1.15, handletextpad=.4)
        if with_counts:
            fig.text(x, .047, "Compute kernels per call", ha="center", fontsize=7.6)
    save(fig, "05_06_alternative_execution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for case in CASES:
        parser.add_argument(f"--{case.lower()}", type=Path, default=OUT / case, help=f"{case} complete attempt directory")
    args = parser.parse_args()
    observations, effects, builds = [], [], []
    for case in CASES:
        metrics, comparisons, build = read_case(case, getattr(args, case.lower()).resolve())
        observations.extend(metrics)
        effects.extend(comparisons)
        builds.append(build)
    write_csv("implementations.csv", observations)
    write_csv("comparisons.csv", effects)
    write_csv("engine_builds.csv", builds)
    render(observations)


if __name__ == "__main__":
    main()

"""Reconstruct paper results from compact counter and timing windows on CPU."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
from statistics import median

from study import CASES, ROOT
from efficientfuse.planner.unified_selection import freeze, deploy

DATA = ROOT / "results/paper"


def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def check(x, y):
    if not isclose(float(x), float(y), abs_tol=1e-9):
        raise ValueError((x, y))


def effect(a, b):
    return sorted(100 * (1 - x / y) for x, y in zip(a, b, strict=True))


def interval(samples, row, keys):
    assert len(samples) == 10
    for value, key in zip([samples[1], median(samples), samples[-2]], keys.split(), strict=True):
        check(value, row[key])


def audit():
    windows = defaultdict(dict)
    for r in read("windows.csv"):
        key = r["case_id"], r["phase"], r["route"]
        i = int(r["round"])
        assert i not in windows[key] and min(float(r[k]) for k in ("timing_seconds", "energy_seconds")) >= 3
        windows[key][i] = (float(r["timing_seconds"]) / int(r["timing_calls"]),
                           Fraction(int(r["delta_mj"]), int(r["energy_calls"])))
    phases = defaultdict(dict)
    for (cid, phase, route), values in windows.items():
        assert sorted(values) == list(range(3 if phase == "initial" else 10))
        times, energies = zip(*(values[i] for i in sorted(values)))
        phases[cid, phase][route] = dict(seconds=median(times), joules=median(energies)/1000,
                                         family="planner" if route.startswith("p") else "stock",
                                         round_joules=[x/1000 for x in energies], mj=energies)

    wins, runtime, deployed, reasons = {}, [], [], Counter()
    for r in read("figures/01_stock_comparison.csv"):
        cid = r["case_id"]
        screen, rows = phases[cid, "initial"], phases[cid, "validation"]
        assert screen.keys() == rows.keys() and len(rows) == 2 * CASES[cid]["budget"] + 4
        result = deploy(freeze(screen), rows)
        chosen = result["selected_id"]
        assert chosen == CASES[cid]["selected"] == r["deployed"]
        assert result["verdict"] == r["unified_verdict"]
        reasons[result["verdict"]] += 1
        native = freeze({k: v for k, v in screen.items() if v["family"] == "stock"})
        ref = native["picks"]["stock"]
        assert ref == r["stock_energy_reference"] and native["fastest_id"] == r["stock_runtime_reference"]
        candidate = rows[r["energyfuse_plan"]]
        samples = effect(candidate["mj"], rows[ref]["mj"])
        interval(samples, r, "ci_low_pct saving_pct ci_high_pct")
        check(sum(x > 0 for x in samples), r["lower"])
        speed = 100 * (1 - candidate["seconds"] / rows[native["fastest_id"]]["seconds"])
        check(-speed, r["runtime_change_pct"])
        deployed.append(median(effect(rows[chosen]["mj"], rows[ref]["mj"])))
        if chosen.startswith("p"):
            wins[cid] = deployed[-1]
            runtime.append(speed)
        print(cid, r["case"], chosen, f"{float(deployed[-1]):.2f}%")
    assert len(deployed) == len(CASES)
    print(len(CASES), "cases,", len({x["case"].split("/")[0] for x in CASES.values()}), "components", reasons)
    print("Wins", len(wins), "median saving / runtime reduction", float(median(wins.values())), median(runtime))
    print("Deployed median", float(median(deployed)), "max", max(wins, key=wins.get), float(max(wins.values())))
    plans = [CASES[k]["selected"] for k in wins]
    print("Replay", sum(p.endswith("_graph") for p in plans), "split", sum("1" in p for p in plans))
    majority = split = 0
    for r in read("ablation/cases.csv"):
        cid = r["case_id"]
        rows = phases[cid, "validation"]
        base, whole, plan = (rows[r[k]]["mj"] for k in ("stock_energy", "B", "deployment"))
        if cid in wins:
            majority += median([x-y for x,y in zip(base,whole)]) > median([x-y for x,y in zip(base,plan)])/2
    for r in read("ablation/comparisons.csv"):
        if r["status"] != "paired":
            continue
        rows = phases[r["case_id"], "validation"]
        values = effect(rows[r["target"]]["mj"], rows[r["reference"]]["mj"])
        interval(values, r, "saving_pct_ci_low saving_pct_median saving_pct_ci_high")
        check(sum(x > 0 for x in values), r["target_lower_rounds"])
        if r["comparison"] == "B_to_D":
            split += values[1] > 0
            if r["case_id"] == "C12":
                print("ResNet-18 b8 split", float(median(values)))
    print("Whole replay majority", majority, "consistent split wins with replay", split)
    for r in read("figures/02_split_vs_whole.csv"):
        rows = phases[r["case_id"], "validation"]
        interval(effect(rows[r["split_plan"]]["mj"], rows[r["whole_plan"]]["mj"]),
                 r, "ci_low_pct saving_pct ci_high_pct")
    r, = read("figures/04_calibration_break_even.csv")
    rows = phases[r["case_id"], "validation"]
    delta = median([x-y for x,y in zip(rows[r["stock_reference"]]["mj"], rows[r["cached_route"]]["mj"])])
    cost = CASES[r["case_id"]]["calibration_cost"]["gpu_energy_j"] / 1000
    check(cost, r["calibration_kj"])
    crossing = cost / delta
    check(crossing, r["break_even_million_calls"])
    print("Calibration kJ / million calls to break even", r["calibration_kj"], crossing)
    for r in read("alternatives/comparisons.csv"):
        data = json.loads((DATA / "alternatives" / r["case"] / "paired.json").read_text())
        def series(route, kind):
            trials = sorted((t for t in data["candidates"][route]["trials"] if t["kind"] == kind),
                            key=lambda t: t["round_index"])
            assert [t["round_index"] for t in trials] == list(range(10))
            return [(t["energy_end_mj"] - t["energy_start_mj"]) / t["completed_iterations"]
                    if kind == "energy" else t["seconds_per_execution"] for t in trials]
        a, b = r["energyfuse"], r["alternative_route"]
        energy = effect(series(a, "energy"), series(b, "energy"))
        time = sorted(-x for x in effect(series(a, "timing"), series(b, "timing")))
        interval(energy, r, "energy_ci_lo_pct median_energy_saving_pct energy_ci_hi_pct")
        interval(time, r, "runtime_ci_lo_pct median_runtime_change_pct runtime_ci_hi_pct")
        count = sum(x > 0 for x in energy)
        check(count, r["energyfuse_lower_rounds"])
        print(r["case"], b, "saving / runtime change / lower rounds", median(energy), median(time), count)


if __name__ == "__main__":
    audit()

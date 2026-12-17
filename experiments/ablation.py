"""Compare the paper's fixed cuts using saved or newly calibrated validation windows."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys

from study import CASES, ROOT

DATA = ROOT / "results/paper"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Fresh study output root (default uses paper windows)")
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    with (DATA / "ablation/cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    with (DATA / "windows.csv").open() as f:
        saved = {(r["case_id"], r["route"], int(r["round"])): Fraction(int(r["delta_mj"]), int(r["energy_calls"]))
                 for r in csv.DictReader(f) if r["phase"] == "validation"}
    out = csv.writer(sys.stdout)
    out.writerow(["case", "reference", "target", "saving_pct", "low_pct", "high_pct", "lower_rounds"])
    for row in cases:
        cid = row["case_id"]
        if args.case and args.case != cid:
            continue
        if args.runs:
            path, = (args.runs / cid / "calibration").glob("*/validation.json")
            report = json.loads(path.read_text())
            if not report["complete"]:
                raise ValueError(f"Incomplete validation for {cid}")
            for name in "ABCD":
                route = row[name]
                trials = [t for t in report["candidates"][route]["trials"] if t["kind"] == "energy"]
                if sorted(t["round_index"] for t in trials if t["status"] == "ok") != list(range(10)):
                    raise ValueError(f"Missing valid energy windows for {cid} {route}")
                for t in trials:
                    if t["status"] == "ok":
                        saved[cid, route, t["round_index"]] = Fraction(
                            t["energy_end_mj"] - t["energy_start_mj"], t["completed_iterations"])
        for a, b in ("AB", "CD", "AC", "BD"):
            values = sorted(100 * (1 - saved[cid, row[b], i] / saved[cid, row[a], i]) for i in range(10))
            out.writerow([cid, row[a], row[b], float(median(values)), float(values[1]),
                          float(values[-2]), sum(x > 0 for x in values)])


if __name__ == "__main__":
    main()

"""Run one paper case per process to isolate compiler state and model caches."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CASES = json.loads((ROOT / "results/paper/cases.json").read_text())


def load_case(cid, device="cuda:0"):
    from compare_published_a40 import PINS, checkpoint_loaders, tensor_hash
    from efficientfuse.workloads.inputs import make_inputs
    from efficientfuse.workloads.registry import get_workload, get_workload_spec

    row = CASES[cid]
    name, shape = row["case"].split("/")
    checkpoint = row["checkpoint"]
    if "revision" in checkpoint:
        PINS[checkpoint["model_id"]] = checkpoint["revision"]
    loaded = checkpoint_loaders()
    cfg = row["input_spec"]
    spec = replace(get_workload_spec(name, shape, seed=cfg["seed"]), rtol=cfg["rtol"], atol=cfg["atol"])
    model = get_workload(name, shape, device=device).eval()
    inputs = make_inputs(spec, device=device)
    if (loaded != checkpoint or spec.to_dict() != cfg or tensor_hash(inputs) != row["inputs_sha256"]
            or tensor_hash(model.state_dict()) != row["weights_sha256"]):
        raise RuntimeError(f"{cid} checkpoint, input or model differs from paper manifest")
    return model, inputs, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("action", choices=["download", "calibrate", "reuse"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/paper")
    args = parser.parse_args()
    import torch
    from efficientfuse import prepare
    from prepare_stock_winners import check

    torch.set_num_threads(1)
    row = CASES[args.case]
    if args.action == "download":
        load_case(args.case, "cpu")
        print(args.case, "verified")
        return
    if torch.cuda.device_count() != 1:
        parser.error("Expose one exclusively reserved GPU")
    model, inputs, spec = load_case(args.case)
    cache = args.output / args.case
    if args.action == "calibrate" and cache.exists():
        parser.error("Use a new --output directory for fresh calibration")
    with prepare(model, inputs, cache_dir=cache, exclusive_gpu=True, workload=spec.name,
                 selection="unified", rounds=3, search_budget=row["budget"], seed=spec.seed,
                 gemm_backend=row["policy"], replay_input_refresh="on_change",
                 rtol=spec.rtol, atol=spec.atol, calibrate_on_miss=args.action == "calibrate",
                 progress=print) as plan:
        if args.action == "reuse" and (plan.cache_status != "hit" or plan.candidates_prepared != 1):
            raise RuntimeError("Expected one cached route")
        proof = check(SimpleNamespace(run=plan.run, device=next(iter(inputs.values())).device),
                      model, inputs, spec)
        print(args.case, plan.selected_id, plan.cache_status, proof)


if __name__ == "__main__":
    main()

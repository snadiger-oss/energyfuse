"""Paired measurement windows and single-kernel qualification."""
from dataclasses import asdict
import json
from statistics import median
import subprocess
from time import perf_counter

import torch
import triton
from c05_megakernel import BLOCK_H, BLOCK_K, BLOCK_M, BLOCK_N, MODEL_WIDTH, C05Megakernel
from efficientfuse.compiler.inspect import profile_executor
from efficientfuse.execution.buffers import synchronize
from efficientfuse.execution.graphs import GraphExecutor
from efficientfuse.measurement.correctness import check_correctness
from efficientfuse.measurement.energy import NvmlEnergyMeter, measure_energy
from efficientfuse.measurement.runner import trial_schedule
from efficientfuse.measurement.timing import calibrate_iterations, measure_timing
from efficientfuse.records import SCHEMA_VERSION, Trial, save_report

MEGA = "c05_single_kernel_graph"
NAMED_STOCK = "stock_max_autotune_no_cudagraphs"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def qualified_meter(cleanup):
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA A40",
            "Expected one visible NVIDIA A40")
    meter = NvmlEnergyMeter.open(torch.device("cuda:0"), exclusive_gpu=True)
    cleanup.callback(meter.close)
    reason = meter.qualification_reason(meter.snapshot()) if meter.available else meter.reason
    require(meter.available and not reason, f"Could not qualify A40 NVML energy: {reason}")
    require(subprocess.check_output(["nvidia-smi", "-i", meter.identity["nvml_uuid"],
                                      "--query-gpu=compute_mode", "--format=csv,noheader"],
                                    text=True).strip() == "Exclusive_Process",
            "Expected Exclusive_Process compute mode")
    return meter


def prepare_mega(output, inputs, workload, config, refresh, cleanup):
    record = {"status": "pending", "mode": "graph", "input_refresh": refresh,
              "tile": [BLOCK_M, BLOCK_N, BLOCK_H, BLOCK_K],
              "activation_recomputations_per_row": MODEL_WIDTH // BLOCK_N,
              "torch_version": str(torch.__version__), "triton_version": triton.__version__}
    stage = "prepare"
    try:
        compiled = C05Megakernel(workload.model, inputs)
        executor = GraphExecutor.prepare(compiled, inputs, warmup_iterations=config.warmup_iterations,
                                         input_refresh=refresh)
        cleanup.callback(executor.close)
        record["buffers"] = executor.buffer_contract()
        record["setup_seconds"] = executor.setup_seconds
        stage = "correctness"
        record["correctness"] = check_correctness(executor, workload, inputs, rtol=config.rtol, atol=config.atol)
        stage = "single-kernel trace"
        evidence = profile_executor(executor, inputs, output / "traces" / f"{MEGA}.json")
        record["profiling"] = evidence.to_dict()
        require(evidence.status == "observed" and evidence.replay_check == "passed"
                and evidence.graph_launch_api_events == 1 and evidence.kernel_launches_per_invocation == 1
                and "_gpt2_mlp_c05" in evidence.kernel_names[0],
                f"Expected one graph replay with one C05 compute kernel: {evidence.to_dict()}")
        record["status"] = "ready"
        print(f"C05 one-kernel preflight passed: {record['correctness']['checks']}, {evidence.kernel_names}", flush=True)
        return executor, record
    except Exception as error:
        record.update(status="failed", failure_stage=stage, reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "preflight.json", record)


def timed_window(kind, executor, inputs, iterations, meter, config):
    for _ in range(config.warmup_iterations):
        executor.run(inputs)
    synchronize(executor.device)
    if kind == "energy":
        trial = measure_energy(executor, inputs, iterations, meter)
    else:
        before = meter.snapshot()
        trial = measure_timing(executor, inputs, iterations)
        after = meter.snapshot()
        trial.environment_before, trial.environment_after = before, after
        reason = meter.qualification_reason(before) or meter.qualification_reason(after)
        if reason:
            trial.status, trial.reason = "invalid", reason
            trial.seconds_per_execution = None
    if trial.status == "ok" and trial.elapsed_seconds < config.window_seconds:
        trial.status, trial.reason = "invalid", "Window shorter than configured minimum"
        trial.seconds_per_execution = trial.energy_joules_per_execution = None
    return trial


def measure(path, labels, executors, records, inputs, meter, config):
    report = {
        "schema_version": SCHEMA_VERSION, "scope": "gpu", "requested_ids": list(labels),
        "config": asdict(config), "complete": False, "pilots": {}, "short_window_attempts": [],
        "candidates": {label: {"id": label, "role": "candidate", "candidate": key, "trials": []}
                       for label, key in labels.items()},
    }
    started = perf_counter()
    counts = {}
    for kind, rnd, order, label in trial_schedule(labels, config.rounds, config.seed):
        key = labels[label]
        if key in executors and key not in report["pilots"]:
            pilot = calibrate_iterations(executors[key], inputs, config.window_seconds,
                                         max_iterations=config.max_iterations)
            report["pilots"][key] = pilot
            counts[key] = pilot["iterations"]
        trial = Trial(kind, 0, label, rnd, order)
        if not counts.get(key):
            trial.status = "unavailable"
            trial.reason = report["pilots"].get(key, records[key]).get("reason")
        else:
            try:
                trial = timed_window(kind, executors[key], inputs, counts[key], meter, config)
                if trial.reason == "Window shorter than configured minimum":
                    trial.candidate_id, trial.round_index, trial.order_index = label, rnd, order
                    report["short_window_attempts"].append(trial.to_dict())
                    counts[key] = min(config.max_iterations, 2 * counts[key])
                    trial = timed_window(kind, executors[key], inputs, counts[key], meter, config)
            except Exception as error:
                trial.status, trial.reason = "failed", f"{type(error).__name__}: {error}"
        trial.candidate_id, trial.round_index, trial.order_index = label, rnd, order
        report["candidates"][label]["trials"].append(trial.to_dict())
        save_report(report, path)
        print(f"{path.stem} {kind} {rnd + 1}/{config.rounds} {order + 1}/{len(labels)} "
              f"{label}: {trial.status}" + (f" ({trial.reason})" if trial.reason else ""), flush=True)
    report["complete"] = True
    report["wall_seconds"] = perf_counter() - started
    save_report(report, path)
    return report


def values(report, label, kind):
    field = {"timing": "seconds_per_execution", "energy": "energy_joules_per_execution"}[kind]
    return {t["round_index"]: t[field] for t in report["candidates"][label]["trials"]
            if t["kind"] == kind and t["status"] == "ok"}


def medians(report):
    metrics = {}
    for label in report["candidates"]:
        timing, energy = (values(report, label, kind) for kind in ("timing", "energy"))
        metrics[label] = {
            "runtime_us": 1e6 * median(timing.values()) if timing else None,
            "energy_mj": 1e3 * median(energy.values()) if energy else None,
            "timing_rounds": len(timing), "energy_rounds": len(energy),
        }
    return metrics

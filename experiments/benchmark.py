"""Fresh C05 and C12 comparisons against the standardized planner selections."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from study import CASES, load_case
import torch
import trt_adapter as trt_pilot
from paired import MEGA, NAMED_STOCK, prepare_mega, qualified_meter, require, measure, medians, values, write_json
from compare_torch_compile import prepare_stock, read_json
import prepare_stock_winners as history
from efficientfuse.compiler.inductor import CompilerConfig
from efficientfuse.execution.buffers import InputContract, synchronize
from efficientfuse.execution.prepare import prepare_execution
from efficientfuse.graph.capture import capture_graph
from efficientfuse.measurement.environment import environment_report
from efficientfuse.measurement.runner import MeasurementConfig
from efficientfuse.partition.build import build_partition
from efficientfuse.partition.enumerate import PartitionSpec
from efficientfuse.workloads.registry import get_definition

SELECTIONS = {key: value["selected"] for key, value in CASES.items() if "partition" in value}


def resnet_engine(model, device, meter, output):
    """Build eval BasicBlock with BF16 boundaries and FP32 normalization."""
    trt = trt_pilot.trt
    require(not model.training and model.downsample is None, "Expected eval identity-shortcut block")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.max_aux_streams = 0
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    bf16, fp32 = trt.DataType.BF16, trt.DataType.FLOAT
    shape = (8, 64, 56, 56)
    storage = []

    def weights(value, dtype):
        tensor = value.detach().cpu().contiguous()
        storage.append(tensor)
        return trt.Weights(dtype, tensor.data_ptr(), tensor.numel())

    def conv(value, module, name):
        require(module.weight.dtype == torch.bfloat16 and module.bias is None, "Unexpected convolution weights")
        layer = network.add_convolution_nd(value, module.out_channels, tuple(module.kernel_size),
                                           weights(module.weight, bf16), trt.Weights(bf16))
        layer.name = name
        layer.stride_nd = tuple(module.stride)
        layer.padding_nd = tuple(module.padding)
        layer.dilation_nd = tuple(module.dilation)
        layer.num_groups = module.groups
        return layer.get_output(0)

    def elementwise(a, b, kind, name):
        layer = network.add_elementwise(a, b, kind)
        layer.name = name
        return layer.get_output(0)

    def batchnorm(value, module, name):
        require(not module.training and module.track_running_stats, "Expected pretrained eval BatchNorm")
        a = network.add_cast(value, fp32).get_output(0)
        scale = module.weight.detach().float() * torch.rsqrt(module.running_var.detach().float() + module.eps)
        # Preserve the eval computation in FP32, with BF16 rounding on its output.
        for kind, tensor, suffix in (
            (trt.ElementWiseOperation.SUB, module.running_mean, "mean"),
            (trt.ElementWiseOperation.PROD, scale, "scale"),
            (trt.ElementWiseOperation.SUM, module.bias, "bias"),
        ):
            constant = network.add_constant((1, 64, 1, 1), weights(tensor.float(), fp32))
            constant.name = f"{name}.{suffix}.constant"
            a = elementwise(a, constant.get_output(0), kind, f"{name}.{suffix}")
        return network.add_cast(a, bf16).get_output(0)

    def relu(value, name):
        layer = network.add_activation(value, trt.ActivationType.RELU)
        layer.name = name
        return layer.get_output(0)

    linear = 1 << int(trt.TensorFormat.LINEAR)
    x = network.add_input(trt_pilot.X_NAME, bf16, shape)
    x.allowed_formats = linear
    first = relu(batchnorm(conv(x, model.conv1, "conv1"), model.bn1, "bn1"), "relu1")
    second = batchnorm(conv(first, model.conv2, "conv2"), model.bn2, "bn2")
    y = relu(elementwise(second, x, trt.ElementWiseOperation.SUM, "residual_add"), "relu2")
    y.name = trt_pilot.Y_NAME
    network.mark_output(y)
    y.allowed_formats = linear

    synchronize(device)
    before = meter.snapshot()
    start_mj = meter.read_mj()
    start = perf_counter()
    serialized = builder.build_serialized_network(network, config)
    synchronize(device)
    end = perf_counter()
    end_mj = meter.read_mj()
    after = meter.snapshot()
    reason = meter.qualification_reason(before) or meter.qualification_reason(after)
    if end_mj <= start_mj:
        reason = "NVML counter did not increase"
    record = {
        "tensorrt_version": trt.__version__, "tensorrt_bindings_path": trt.__file__, "strongly_typed": True,
        "quantization": "disabled", "fp32_tf32_enabled": False,
        "network_scope": "conv1, BN1, ReLU, conv2, BN2, identity add, ReLU",
        "precision": "BF16 convolutions, activations and residual, FP32 eval normalization",
        "fallback": "none: the prepared call uses a TensorRT execution context",
        "serialized_network_build": dict(wall_seconds=end - start,
                                         energy_j=None if reason else (end_mj - start_mj) / 1000,
                                         energy_start_mj=start_mj, energy_end_mj=end_mj, energy_reason=reason,
                                         environment_before=before, environment_after=after),
    }
    write_json(output / "engine.json", record)
    require(serialized is not None, "TensorRT ResNet-18 engine construction failed")
    payload = bytes(serialized)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(payload)
    require(engine is not None and engine.num_io_tensors == 2, "Expected a single full-block engine")
    io = {}
    for name in (trt_pilot.X_NAME, trt_pilot.Y_NAME):
        require(engine.get_tensor_dtype(name) == bf16 and tuple(engine.get_tensor_shape(name)) == shape
                and engine.get_tensor_format(name) == trt.TensorFormat.LINEAR, f"Unexpected external I/O for {name}")
        io[name] = {"dtype": str(bf16), "shape": shape, "format": "LINEAR"}
    import json

    details = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    write_json(output / "tensorrt_layers.json", json.loads(details))
    record.update(io=io, num_engine_layers=engine.num_layers, num_aux_streams=engine.num_aux_streams,
                  serialized_bytes=len(payload), serialized_sha256=hashlib.sha256(payload).hexdigest())
    write_json(output / "engine.json", record)
    print(f"TensorRT ResNet engine built in {end - start:.2f} s", flush=True)
    return engine, runtime, logger


class ResNetTensorRTExecution(trt_pilot.TensorRTExecution):
    def __init__(self, serving_engine, inputs):
        super().__init__(serving_engine, {trt_pilot.X_NAME: inputs["x"]})
        self.contract = InputContract.from_inputs(inputs, ("x",))


def compare(report, plan, alternative):
    energy = {}
    for name in (plan, alternative):
        energy[name] = {t["round_index"]: Fraction(t["energy_end_mj"] - t["energy_start_mj"], t["completed_iterations"])
                        for t in report["candidates"][name]["trials"] if t["status"] == "ok" and t["kind"] == "energy"}
    plan_time, alt_time = (values(report, name, "timing") for name in (plan, alternative))
    rows = []
    for i in range(10):
        a, b = energy[plan][i], energy[alternative][i]
        rows.append({"round": i + 1, "energyfuse": plan, "alternative": alternative,
                     "energyfuse_mj": float(a), "alternative_mj": float(b),
                     "energyfuse_us": plan_time[i] * 1e6, "alternative_us": alt_time[i] * 1e6,
                     "energy_saving_pct": float(100 * (b - a) / b),
                     "runtime_change_pct": 100 * (plan_time[i] / alt_time[i] - 1),
                     "lower_energy": "EnergyFuse" if a < b else "alternative" if a > b else "tie"})
    result = {}
    for key in ("energy_saving_pct", "runtime_change_pct"):
        samples = sorted(r[key] for r in rows)
        result[f"median_{key}"] = median(samples)
        result[f"interval_{key}"] = [samples[1], samples[-2]]
    result.update({f"{label}_lower_rounds": sum(r["lower_energy"] == label for r in rows)
                   for label in ("EnergyFuse", "alternative", "tie")})
    count = result["EnergyFuse_lower_rounds"]
    result["energy_verdict"] = ("EnergyFuse" if count >= 9 else
                                "alternative" if result["alternative_lower_rounds"] >= 9 else "inconclusive")
    return result, rows


def run(case, output, mega_only=False):
    if not mega_only:
        import tensorrt_bindings
        trt_pilot.trt = tensorrt_bindings
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    row = CASES[case]
    plan = row["selected"]
    name = row["case"].split("/")[0]
    cfg = replace(MeasurementConfig(**row["config"]), seed={"C05": 673, "C12": 674}[case])
    refresh = "on_change"
    workload, inputs, spec = load_case(case)
    with ExitStack() as cleanup:
        meter = qualified_meter(cleanup)
        env = environment_report("cuda:0", exclusive_gpu=True)
        write_json(output / "manifest.json", {
            **row, "case_id": case, "workload": row["case"], "gpu": meter.identity, "environment": env,
            "input_refresh": refresh, "selected_route": plan, "stock_speed_reference": NAMED_STOCK,
            "measurement": asdict(cfg), "tensorrt": None if mega_only else trt_pilot.trt.__version__,
            "slurm_job_id": os.getenv("SLURM_JOB_ID", "local"), "slurm_step_id": os.getenv("SLURM_STEP_ID", "local"),
        })
        records, executors = {}, {}
        device = next(iter(inputs.values())).device
        if not mega_only:
            start = perf_counter()
            build = trt_pilot.build_engine if case == "C05" else resnet_engine
            engine = build(workload.model, device, meter, output)
            adapter = trt_pilot.TensorRTExecution if case == "C05" else ResNetTensorRTExecution
            with patch.object(trt_pilot, "TensorRTExecution", adapter):
                trt_name, executor, record = trt_pilot.prepare_tensorrt(engine, output, inputs, workload, spec, cfg, refresh, cleanup)
            record["total_setup_seconds"] = perf_counter() - start
            records[trt_name], executors[trt_name] = record, executor
            print(f"{case} {trt_name} passed correctness and replay inspection", flush=True)

        start = perf_counter()
        graph = capture_graph(workload, inputs, stages=get_definition(name).stages)
        part = row["partition"]
        require(graph.description.fingerprint == part["graph_fingerprint"], "Saved group stage bindings differ")
        built = build_partition(graph, PartitionSpec(part["graph_fingerprint"], tuple(part["cuts"]),
                                                     tuple(tuple(g) for g in part["groups"])))
        prepared = prepare_execution(built, inputs, mode="graph", reference=workload,
                                     config=CompilerConfig(gemm_backend=row["policy"]),
                                     input_refresh=refresh, warmup_iterations=cfg.warmup_iterations,
                                     rtol=cfg.rtol, atol=cfg.atol, trace_path=output / "traces" / f"{plan}.json")
        cleanup.callback(prepared.close)
        record = records[plan] = prepared.record.to_dict()
        require(record["status"] == "ready" and
                history.options(record["compilation"]) == row["options"],
                f"Saved {plan} preparation or options differ: {record.get('reason')}")
        trt_pilot.verify_trace(record["profiling"], "graph")
        record["correctness"] = history.check(prepared.executor, workload, inputs, spec)
        record["total_setup_seconds"] = perf_counter() - start
        executors[plan] = prepared.executor

        start = perf_counter()
        stock = prepare_stock(workload, inputs, trt_pilot.STOCK_MODE, graph.description.fingerprint,
                              output / "traces" / NAMED_STOCK, cfg.warmup_iterations, stock_api=True, reset_compiler=False)
        cleanup.callback(stock.close)
        record = records[NAMED_STOCK] = stock.record.to_dict()
        require(stock.executor is not None and record["mode"] == "launch"
                and record["compilation"]["options"] == row["native_options"],
                f"Native torch.compile mode differs: {record.get('reason')}")
        record["profiling"] = record["compilation"]["initial_mode_probe"]
        trt_pilot.verify_trace(record["profiling"], "launch")
        record["correctness"] = history.check(stock.executor, workload, inputs, spec)
        record["total_setup_seconds"] = perf_counter() - start
        executors[NAMED_STOCK] = stock.executor
        if case == "C05":
            start = perf_counter()
            executor, record = prepare_mega(output, inputs, workload, cfg, refresh, cleanup)
            record["correctness"] = history.check(executor, workload, inputs, spec)
            record["total_setup_seconds"] = perf_counter() - start
            records[MEGA], executors[MEGA] = record, executor
        write_json(output / "candidates.json", records)

        stats = torch._dynamo.utils.counters["stats"]
        graphs = stats["unique_graphs"]
        report = measure(output / "paired.json", {key: key for key in executors},
                         executors, records, inputs, meter, cfg)
        metrics = medians(report)
        require(cfg.rounds == 10 and all(r["timing_rounds"] == r["energy_rounds"] == 10 for r in metrics.values())
                and graphs == stats["unique_graphs"], "Each route must have ten valid paired rounds and no recompilation")
        speed_limit = 1.05 * metrics[NAMED_STOCK]["runtime_us"]
        overall_limit = 1.05 * min(m["runtime_us"] for m in metrics.values())
        comparisons, pairs = {}, []
        for route in executors:
            metrics[route].update(
                within_stock_5_pct=metrics[route]["runtime_us"] <= speed_limit,
                within_fastest_tested_5_pct=metrics[route]["runtime_us"] <= overall_limit)
            if route != plan:
                comparison, raw = compare(report, plan, route)
                comparison["energyfuse_within_5_pct_of_alternative"] = metrics[plan]["runtime_us"] <= 1.05 * metrics[route]["runtime_us"]
                comparisons[route] = comparison
                pairs.extend(raw)
        with (output / "paired_effects.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        summary = {"status": "complete", "case": case, "tensorrt_id": None if mega_only else trt_name, "planner_id": plan,
                   "medians": metrics, "comparisons": comparisons, "stock_limit_us": speed_limit,
                   "fastest_tested_limit_us": overall_limit,
                   "engine_build": None if mega_only else read_json(output / "engine.json")["serialized_network_build"]}
        write_json(output / "summary.json", summary)
        print(f"{case} verified: {metrics}; paired: {comparisons}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=SELECTIONS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mega-only", action="store_true", help="Skip TensorRT for C05")
    args = parser.parse_args()
    if args.mega_only and args.case != "C05":
        parser.error("The single kernel supports only C05")
    run(args.case, args.output, args.mega_only)

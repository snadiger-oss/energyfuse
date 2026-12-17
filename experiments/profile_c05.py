"""Collect optional Nsight Compute counters outside all measurement windows."""

from contextlib import ExitStack
from pathlib import Path
import sys

import benchmark as bench
import torch
from c05_megakernel import C05Megakernel
from efficientfuse.execution.graphs import GraphExecutor


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    row = bench.CASES["C05"]
    part = row["partition"]
    cfg = bench.MeasurementConfig(**row["config"])
    torch.set_num_threads(1)
    workload, inputs, spec = bench.load_case("C05")
    with ExitStack() as cleanup:
        bench.qualified_meter(cleanup)
        graph = bench.capture_graph(workload, inputs, stages=bench.get_definition("gpt2_mlp").stages)
        built = bench.build_partition(graph, bench.PartitionSpec(part["graph_fingerprint"], tuple(part["cuts"]),
                                                                 tuple(tuple(g) for g in part["groups"])))
        shared = dict(warmup_iterations=cfg.warmup_iterations, input_refresh="on_change")
        energyfuse = bench.prepare_execution(built, inputs, mode="graph", reference=workload,
                                            config=bench.CompilerConfig(gemm_backend=row["policy"]),
                                            rtol=cfg.rtol, atol=cfg.atol, **shared)
        cleanup.callback(energyfuse.close)
        record = energyfuse.record.to_dict()
        bench.require(energyfuse.executor is not None and record["status"] == "correct_profile_unverified" and
                      bench.history.options(record["compilation"]) == row["options"],
                      f"Profile preparation failed: {record['status']} {record.get('reason')}")
        megakernel = GraphExecutor.prepare(C05Megakernel(workload.model, inputs), inputs, **shared)
        cleanup.callback(megakernel.close)
        routes = [(row["selected"], energyfuse.executor), (bench.MEGA, megakernel)]
        correctness = {name: bench.history.check(executor, workload, inputs, spec) for name, executor in routes}
        bench.write_json(output / "profile_setup.json", {"correctness": correctness})
        for name, executor in routes:
            for _ in range(cfg.warmup_iterations):
                executor.run(inputs)
            bench.synchronize(executor.device)
            with torch.cuda.profiler.profile(), torch.cuda.nvtx.range(name):
                executor.run(inputs)
                bench.synchronize(executor.device)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

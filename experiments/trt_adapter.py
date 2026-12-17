"""Strongly typed TensorRT adapter for the fixed BF16 cases."""
import hashlib
import json
from time import perf_counter

import torch
from paired import require, write_json
import prepare_stock_winners as history
from efficientfuse.compiler.inspect import profile_executor
from efficientfuse.execution.buffers import InputContract, synchronize
from efficientfuse.execution.graphs import GraphExecutor
from efficientfuse.execution.launch import LaunchExecutor

trt = None  # Loaded by benchmark only for TensorRT runs.
STOCK_MODE = "max-autotune-no-cudagraphs"
X_NAME, Y_NAME = "hidden_states", "output"
SHAPE = (32, 1, 768)


def build_engine(model, device, meter, output):
    """Keep the eager BF16 operation boundaries, including in NewGELUActivation."""
    require(type(model.act).__name__ == "NewGELUActivation" and not model.training,
            "Expected the published GPT-2 tanh GELU and evaluation mode")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.max_aux_streams = 0
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    bf16, fp32 = trt.DataType.BF16, trt.DataType.FLOAT
    linear = 1 << int(trt.TensorFormat.LINEAR)
    constant_storage = []

    def constant(value, shape, dtype, name):
        value = value.detach().cpu().contiguous()
        constant_storage.append(value)
        weights = trt.Weights(dtype, value.data_ptr(), value.numel())
        layer = network.add_constant(shape, weights)
        layer.name = name
        return layer.get_output(0)

    def cast(value, dtype):
        return network.add_cast(value, dtype).get_output(0)

    def reshape(value, shape):
        layer = network.add_shuffle(value)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def op(kind, a, b, name):
        layer = network.add_elementwise(a, b, kind)
        layer.name = name
        return layer.get_output(0)

    product, add = trt.ElementWiseOperation.PROD, trt.ElementWiseOperation.SUM

    def projection(value, module, name):
        require(module.weight.dtype == module.bias.dtype == torch.bfloat16, f"{name} must use BF16 weights")
        weight = constant(module.weight, tuple(module.weight.shape), bf16, name + ".weight")
        bias = constant(module.bias, (1, module.bias.numel()), bf16, name + ".bias")
        layer = network.add_matrix_multiply(value, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.NONE)
        layer.name = name + ".matmul"
        return op(add, layer.get_output(0), bias, name + ".add_bias")

    def scale(value, coefficient, name):
        scalar = constant(torch.tensor([coefficient], dtype=torch.float32), (1, 1), fp32, name + ".scalar")
        return cast(op(product, cast(value, fp32), scalar, name), bf16)

    x = network.add_input(X_NAME, bf16, SHAPE)
    x.allowed_formats = linear
    up = projection(reshape(x, (32, 768)), model.c_fc, "up")
    up32 = cast(up, fp32)
    cube = cast(op(product, op(product, up32, up32, "gelu.square"), up32, "gelu.cube"), bf16)
    arg = scale(op(add, up, scale(cube, 0.044715, "gelu.scale_cube"), "gelu.add_cube"),
                0.7978845608028654, "gelu.scale_tanh_argument")
    tanh = network.add_activation(cast(arg, fp32), trt.ActivationType.TANH)
    tanh.name = "gelu.tanh"
    one = constant(torch.ones(1, dtype=torch.bfloat16), (1, 1), bf16, "gelu.one")
    gelu = op(product, scale(up, 0.5, "gelu.half_input"),
              op(add, one, cast(tanh.get_output(0), bf16), "gelu.one_plus_tanh"), "gelu.output")
    y = reshape(projection(gelu, model.c_proj, "down"), SHAPE)
    y.name = Y_NAME
    y.allowed_formats = linear
    network.mark_output(y)

    synchronize(device)
    before = meter.snapshot()
    start_mj = meter.read_mj()
    started = perf_counter()
    serialized = builder.build_serialized_network(network, config)
    synchronize(device)
    ended = perf_counter()
    end_mj = meter.read_mj()
    after = meter.snapshot()
    energy_reason = meter.qualification_reason(before) or meter.qualification_reason(after)
    if end_mj <= start_mj:
        energy_reason = "NVML counter did not increase"
    record = {
        "tensorrt_version": trt.__version__,
        "tensorrt_bindings_path": trt.__file__,
        "strongly_typed": True,
        "quantization": "disabled; no Q/DQ layers or quantized tensor types",
        "fp32_tf32_enabled": False,
        "activation_precision": "BF16 GELU at eager operation boundaries, FP32 cube, tanh, and scalar math",
        "network_scope": "full up projection with bias, tanh GELU, down projection with bias; eval dropout is identity",
        "matrix_multiply_io": "BF16",
        "max_aux_streams": config.max_aux_streams,
        "serialized_network_build": {
            "scope": "TensorRT builder call through CUDA synchronization, including tactic selection",
            "start_monotonic_seconds": started, "end_monotonic_seconds": ended,
            "wall_seconds": ended - started,
            "energy_start_mj": start_mj, "energy_end_mj": end_mj,
            "energy_j": (end_mj - start_mj) / 1000 if not energy_reason else None,
            "energy_reason": energy_reason, "environment_before": before, "environment_after": after,
        },
    }
    write_json(output / "engine.json", record)
    require(serialized is not None, "TensorRT builder failed; see Slurm log")
    payload = bytes(serialized)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(payload)
    require(engine is not None and engine.num_io_tensors == 2, "Expected one full TensorRT engine with two I/O tensors")
    io = {}
    for name in (X_NAME, Y_NAME):
        dtype, shape = engine.get_tensor_dtype(name), tuple(engine.get_tensor_shape(name))
        require(dtype == bf16 and shape == SHAPE, f"Unexpected engine signature for {name}: {dtype} {shape}")
        io[name] = {"dtype": str(dtype), "shape": shape, "format": str(engine.get_tensor_format(name))}
    inspector = engine.create_engine_inspector()
    details = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    write_json(output / "tensorrt_layers.json", json.loads(details))
    record.update(io=io, num_optimization_profiles=engine.num_optimization_profiles,
                  num_engine_layers=engine.num_layers, num_aux_streams=engine.num_aux_streams,
                  serialized_bytes=len(payload), serialized_sha256=hashlib.sha256(payload).hexdigest())
    write_json(output / "engine.json", record)
    print(f"TensorRT built: {engine.num_layers} layers; {ended - started:.2f} s", flush=True)
    return engine, runtime, logger


class TensorRTExecution:
    def __init__(self, serving_engine, inputs):
        self.engine, self.runtime, self.logger = serving_engine
        self.contract = InputContract.from_inputs(inputs, (X_NAME,))
        self.context = self.engine.create_execution_context()
        require(self.context is not None, "TensorRT execution context could not be created")
        self.output = torch.empty_like(inputs[X_NAME])

    def evaluate(self, ordered):
        (x,) = ordered
        require(self.context.set_tensor_address(X_NAME, x.data_ptr())
                and self.context.set_tensor_address(Y_NAME, self.output.data_ptr()), "TensorRT I/O binding failed")
        stream = torch.cuda.current_stream(x.device)
        require(self.context.execute_async_v3(stream.cuda_stream), "TensorRT enqueue failed")
        return self.output, ()

    def close(self):
        self.context = self.output = None


def prepare_tensorrt(engine, output, inputs, workload, spec, cfg, refresh, cleanup):
    adapter = TensorRTExecution(engine, inputs)
    record = {}
    try:
        executor = GraphExecutor.prepare(adapter, inputs, warmup_iterations=cfg.warmup_iterations,
                                         input_refresh=refresh)
    except Exception as error:
        # Qualify ordinary execution independently, with a new context.
        record["replay_capture_failure"] = f"{type(error).__name__}: {error}"
        write_json(output / "tensorrt_replay_failure.json", record)
        print(f"TensorRT replay failed; qualifying ordinary launches: {error}", flush=True)
        adapter.close()
        executor = LaunchExecutor(TensorRTExecution(engine, inputs))
        cleanup.callback(executor.close)
        executor.warmup(inputs, cfg.warmup_iterations)
    else:
        cleanup.callback(executor.close)
    name = "tensorrt_graph" if executor.mode == "graph" else "tensorrt_launch"
    record.update(mode=executor.mode, buffers=executor.buffer_contract(), setup_seconds=executor.setup_seconds)
    record["correctness"] = history.check(executor, workload, inputs, spec)
    evidence = profile_executor(executor, inputs, output / "traces" / f"{name}.json")
    record["profiling"] = evidence.to_dict()
    write_json(output / "tensorrt_preflight.json", record)
    verify_trace(record["profiling"], executor.mode)
    return name, executor, record


def verify_trace(trace, mode):
    require(trace["status"] == "observed" and trace["replay_check"] == "passed"
            and trace["graph_launch_api_events"] == int(mode == "graph")
            and trace["kernel_launches_per_invocation"] > 0, f"Could not verify {mode} execution: {trace}")

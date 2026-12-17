"""Single CTA-local implementation of the BF16 GPT-2 MLP decode_b32 case.

Each CTA owns 16 rows and 64 output columns. It recomputes c_fc and GELU for
its rows as it streams 64-wide hidden tiles into c_proj. The 12 output-column
tiles share no intermediates, so each row's expansion and GELU are evaluated
12 times. No expanded activation is materialized in global memory.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from efficientfuse.execution.buffers import InputContract

ROWS = 32
MODEL_WIDTH = 768
HIDDEN_WIDTH = 3072
BLOCK_M = 16
BLOCK_N = 64
BLOCK_H = 64
BLOCK_K = 64
NUM_WARPS = 4


@triton.jit
def _bf16_round(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gpt2_mlp_c05(
    x, up, up_bias, down, down_bias, out,
    width: tl.constexpr, hidden: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bh: tl.constexpr, bk: tl.constexpr,
):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    h_offsets = tl.arange(0, bh)
    k_offsets = tl.arange(0, bk)
    projected = tl.full((bm, bn), 0, tl.float32)
    for h_block in range(hidden // bh):
        h = h_block * bh + h_offsets
        expanded = tl.full((bm, bh), 0, tl.float32)
        for k_block in range(width // bk):
            k = k_block * bk + k_offsets
            x_tile = tl.load(x + rows[:, None] * width + k[None, :])
            w_tile = tl.load(up + k[:, None] * hidden + h[None, :])
            expanded = tl.dot(x_tile, w_tile, expanded)

        # Match the eager BF16 projection output and NewGELU operation boundaries.
        z = _bf16_round(expanded + tl.load(up_bias + h)[None, :].to(tl.float32))
        cube = _bf16_round(z * z * z)
        scaled = _bf16_round(0.044715 * cube)
        arg = _bf16_round(0.7978845608028654 * _bf16_round(z + scaled))
        gate = _bf16_round(1.0 + _bf16_round(libdevice.tanh(arg)))
        activation = (_bf16_round(0.5 * z) * gate).to(tl.bfloat16)
        down_tile = tl.load(down + h[:, None] * width + cols[None, :])
        projected = tl.dot(activation, down_tile, projected)

    result = projected + tl.load(down_bias + cols)[None, :].to(tl.float32)
    tl.store(out + rows[:, None] * width + cols[None, :], result.to(tl.bfloat16))


class C05Megakernel:
    """GraphExecutor adapter. One CTA computes an output tile and recomputes its activation."""

    def __init__(self, model, inputs):
        self.contract = InputContract.from_inputs(inputs, ("hidden_states",))
        x = inputs["hidden_states"]
        if x.shape != (ROWS, 1, MODEL_WIDTH) or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("C05 requires contiguous BF16 input of shape [32, 1, 768]")
        if (x.device.type != "cuda" or torch.cuda.get_device_name(x.device) != "NVIDIA A40"
                or torch.cuda.get_device_capability(x.device) != (8, 6)):
            raise ValueError("This candidate is qualified only on NVIDIA A40 (SM 8.6)")
        if model.training or type(model.act).__name__ != "NewGELUActivation":
            raise ValueError("Expected eval-mode GPT-2 MLP with the published NewGELU activation")
        self.parameters = (model.c_fc.weight, model.c_fc.bias, model.c_proj.weight, model.c_proj.bias)
        shapes = ((MODEL_WIDTH, HIDDEN_WIDTH), (HIDDEN_WIDTH,), (HIDDEN_WIDTH, MODEL_WIDTH),
                  (MODEL_WIDTH,))
        if any(t.shape != shape or t.dtype != x.dtype or t.device != x.device or not t.is_contiguous()
               for t, shape in zip(self.parameters, shapes)):
            raise ValueError("Unexpected GPT-2 Conv1D weight or bias layout")

    def evaluate(self, ordered_inputs):
        x, = ordered_inputs
        out = torch.empty_like(x)
        _gpt2_mlp_c05[(ROWS // BLOCK_M, MODEL_WIDTH // BLOCK_N)](
            x, *self.parameters, out, MODEL_WIDTH, HIDDEN_WIDTH, BLOCK_M, BLOCK_N, BLOCK_H, BLOCK_K,
            num_warps=NUM_WARPS, num_stages=2, enable_fp_fusion=False,
        )
        return out, ()

    def close(self):
        self.parameters = ()

"""BF16 linear layers with tensorwise FP8 products on a prewarmed training shape."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

TILE = 64
# Small products cannot amortize the weight casts. Bound the widest BF16 matrix below 2 GiB.
MIN_ROWS = 4096
MAX_ROWS = 65536
WEIGHTS = ((4096, 2560), (2560, 4096), (9728, 2560), (2560, 9728))
WIDTHS = frozenset(width for shape in WEIGHTS for width in shape)

_shared_input: ContextVar["_SharedInput | None"] = ContextVar("shared_fp8_input", default=None)


@dataclass
class _SharedInput:
    source: torch.Tensor
    version: int | None = None
    encoding: tuple | None = None


def supports_rows(rows: int) -> bool:
    return MIN_ROWS <= rows <= MAX_ROWS and rows % TILE == 0


def supports_operand(operand):
    return (
        operand.ndim == 2
        and (tuple(operand.shape) in WEIGHTS or (supports_rows(operand.shape[0]) and operand.shape[1] in WIDTHS))
        and operand.is_contiguous()
        and operand.dtype == torch.bfloat16
        and operand.is_cuda
    )


def _product(a, b, scale_a, scale_b):
    return F.scaled_mm(
        a,
        b,
        scale_a=scale_a,
        scale_recipe_a=F.ScalingType.TensorWise,
        scale_b=scale_b,
        scale_recipe_b=F.ScalingType.TensorWise,
        output_dtype=torch.bfloat16,
    )


@torch.no_grad()
def warm_fp8_linear(device, rows, weights, cast):
    """Compile both layouts and launch all three products before converting any modules."""

    def warm(shape):
        row, column, scale, kernel = cast(torch.zeros(shape, dtype=torch.bfloat16, device=device))
        ptx = kernel.asm["ptx"]
        if "st.shared" not in ptx or "ld.shared" not in ptx or "div." in ptx or "rcp." in ptx:
            raise RuntimeError(f"Unexpected FP8 cast layout for {shape}. Disable HALO_QWEN3_SFT_FP8_DUAL.")
        return row, column, scale

    for outputs, inputs in sorted(weights):
        x, cx, sx = warm((rows, inputs))
        w, cw, sw = warm((outputs, inputs))
        g, cg, sg = warm((rows, outputs))
        _product(x, w.T, sx, sw)
        _product(g, cw, sg, sw)
        _product(cg.T, cx, sg, sx)
    torch.cuda.synchronize(device)


def _rows(x):
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    # A sliced but contiguous tensor can select a new, unaligned kernel variant.
    return flat.clone() if flat.storage_offset() % 8 else flat


@contextmanager
def share_fp8_input(x):
    """Reuse the first projection's encoding only within this MLP call."""
    token = _shared_input.set(_SharedInput(x))
    try:
        yield
    finally:
        _shared_input.reset(token)


class _DualLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cast):
        shared = _shared_input.get()
        if shared is not None and x is shared.source:
            # A pre-hook can replace or modify a projection's input.
            if shared.encoding is None or shared.version != x._version:
                shared.version = x._version
                shared.encoding = cast(_rows(x))
            row_x, col_x, scale_x, _ = shared.encoding
        else:
            row_x, col_x, scale_x, _ = cast(_rows(x))
        row_w, col_w, scale_w, _ = cast(weight)
        output = _product(row_x, row_w.T, scale_x, scale_w)
        ctx.save_for_backward(col_x, col_w, scale_x, scale_w)
        ctx.input_shape = x.shape
        ctx.cast = cast
        return output.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        col_x, col_w, scale_x, scale_w = ctx.saved_tensors
        row_g, col_g, scale_g, _ = ctx.cast(_rows(grad))
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _product(row_g, col_w, scale_g, scale_w).reshape(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            dw = _product(col_g.T, col_x, scale_g, scale_x)
        return dx, dw, None


@cache
def _warn_bf16_fallback(rows):
    logger.warning("Qwen3 FP8 dual layout using BF16 for a training projection outside the warmed %d-row layout", rows)


class DualFP8Linear(torch.nn.Linear):
    def forward(self, input):
        if self.training and torch.is_grad_enabled():
            if (
                input.ndim in (2, 3)
                and input.shape[-1] == self.in_features
                and input.numel() == self.fp8_rows * self.in_features
                and input.dtype == self.weight.dtype == torch.bfloat16
                and input.device == self.weight.device
                and not input.is_inference()
                and self.weight.is_cuda
                and self.weight.shape == (self.out_features, self.in_features)
                and self.weight.is_contiguous()
                and self.weight.storage_offset() % 8 == 0
                and self.bias is None
            ):
                return _DualLinear.apply(input, self.weight, self.fp8_cast)
            _warn_bf16_fallback(self.fp8_rows)
        return super().forward(input)

"""Tensorwise Hopper FP8 encoding in row and column layout with a shared decoding scale."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from halo.kernels.fp8_linear import TILE, supports_operand

REDUCTION_BLOCK = 8192
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


@triton.jit(do_not_specialize=["count"])
def _partial_amax(values, partials, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    block = tl.load(values + offsets, offsets < count, other=0).to(tl.float32)
    tl.store(partials + tl.program_id(0), tl.max(tl.abs(block), axis=0))


def _amax_partials(operand: torch.Tensor) -> torch.Tensor:
    """Reduce a projection to at most one block of FP32 maxima."""
    count = triton.cdiv(operand.numel(), REDUCTION_BLOCK)
    partials = torch.empty(count, dtype=torch.float32, device=operand.device)
    _partial_amax[(count,)](operand, partials, operand.numel(), REDUCTION_BLOCK)
    if count > REDUCTION_BLOCK:
        second_count = triton.cdiv(count, REDUCTION_BLOCK)
        second = torch.empty(second_count, dtype=torch.float32, device=operand.device)
        _partial_amax[(second_count,)](partials, second, count, REDUCTION_BLOCK)
        return second
    return partials


@triton.jit
def _scale_and_inverse(partials, scale, inverse, COUNT: tl.constexpr, BLOCK: tl.constexpr, FP8_LIMIT: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    peak = tl.max(tl.load(partials + offsets, offsets < COUNT, other=0), axis=0)
    decoding_scale = tl.maximum(peak / FP8_LIMIT, 1.1754943508222875e-38)
    tl.store(scale, decoding_scale)
    tl.store(inverse, tl.math.div_rn(1.0, decoding_scale))


@gluon.jit
def _cast_both(
    source,
    inverse,
    row_output,
    column_output,
    ROWS: gl.constexpr,
    COLUMNS: gl.constexpr,
    BLOCK: gl.constexpr,
    LIMIT: gl.constexpr,
):
    row_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    col_layout: gl.constexpr = gl.BlockedLayout([4, 1], [8, 4], [1, 4], [0, 1])
    row_start = gl.program_id(0) * BLOCK
    col_start = gl.program_id(1) * BLOCK
    r = row_start + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, row_layout))
    c = col_start + gl.arange(0, BLOCK, layout=gl.SliceLayout(0, row_layout))
    row_offsets = r[:, None] * COLUMNS + c[None, :]
    values = gl.load(source + row_offsets).to(gl.float32)
    scaled = values * gl.load(inverse)
    # An infinite peak gives a zero inverse, so either sign of infinity scales to NaN.
    # Keep these and input NaNs visible to the products through both FP8 layouts.
    lower_bounded = gl.maximum(scaled, -LIMIT, propagate_nan=tl.PropagateNan.ALL)
    quantized = gl.minimum(lower_bounded, LIMIT, propagate_nan=tl.PropagateNan.ALL).to(gl.float8e4nv)
    gl.store(row_output + row_offsets, quantized)

    # The warp distribution changes across the two stores. Move FP8 bytes
    # between warps so each store has adjacent lanes on its contiguous axis.
    transposed_layout = gl.convert_layout(quantized, col_layout)
    r = row_start + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, col_layout))
    c = col_start + gl.arange(0, BLOCK, layout=gl.SliceLayout(0, col_layout))
    gl.store(column_output + c[None, :] * ROWS + r[:, None], transposed_layout)


def cast_both(operand):
    """Return row storage, column storage and a shared FP32 decoding scale."""
    if not supports_operand(operand):
        raise ValueError("dual cast requires a contiguous CUDA BF16 projection with complete tiles")

    rows, columns = operand.shape
    partials = _amax_partials(operand)
    count = partials.numel()
    device = operand.device
    scale = torch.empty(1, dtype=torch.float32, device=device)
    inverse = torch.empty_like(scale)
    row = torch.empty_like(operand, dtype=torch.float8_e4m3fn)
    column = torch.empty_strided((rows, columns), (1, rows), dtype=row.dtype, device=device)
    # Keep a masked zero, including when every partial is NaN
    # and count is already a power of two.
    block = triton.next_power_of_2(count + 1)
    _scale_and_inverse[(1,)](partials, scale, inverse, count, block, FP8_MAX)
    kernel = _cast_both[(rows // TILE, columns // TILE)](
        operand, inverse, row, column, rows, columns, TILE, FP8_MAX, num_warps=4
    )
    return row, column, scale, kernel

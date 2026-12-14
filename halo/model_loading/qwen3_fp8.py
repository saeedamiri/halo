"""Opt-in dual-layout products for single-device dense Qwen3 full SFT."""

import logging
from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
from torch import nn

from halo.env import env_flag
from halo.kernels.fp8_linear import DualFP8Linear, share_fp8_input, supports_rows, warm_fp8_linear

logger = logging.getLogger(__name__)

# K/V and attention backward retain the BF16 inputs to Q and O as well.
MAX_ATTENTION_SAVED_BYTES = 2 << 30
_PROJECTIONS = (
    ("mlp", "gate_proj", (9728, 2560)),
    ("mlp", "up_proj", (9728, 2560)),
    ("mlp", "down_proj", (2560, 9728)),
    ("self_attn", "q_proj", (4096, 2560)),
    ("self_attn", "o_proj", (2560, 4096)),
    ("self_attn", "k_proj", (1024, 2560)),
    ("self_attn", "v_proj", (1024, 2560)),
)


def _resolve_backend():
    if not (
        torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0)
        and "H200" in torch.cuda.get_device_name().split()
        and torch.__version__ == "2.11.0+cu130"
        and torch.version.cuda == "13.0"
    ):
        return None
    try:
        if version("triton") != "3.6.0+git5d72932fc5.nv26.3" or version("liger-kernel") != "0.8.4":
            return None
        import triton  # noqa: PLC0415

        if getattr(triton, "__version__", None) != "3.6.0":
            return None
        from liger_kernel.transformers.swiglu import LigerSwiGLUMLP  # noqa: PLC0415

        from halo.kernels.fp8_dual_cast import cast_both  # noqa: PLC0415
    except (PackageNotFoundError, ImportError):
        return None
    return torch.device("cuda", torch.cuda.current_device()), LigerSwiGLUMLP, cast_both


def _select_projections(layers, rows, device, mlp_type):
    mlp, attention = [], []
    for layer in layers:
        if type(getattr(layer, "mlp", None)) is not mlp_type or "forward" in vars(layer.mlp):
            return []
        for group, name, shape in _PROJECTIONS:
            linear = getattr(getattr(layer, group, None), name, None)
            if (
                type(linear) is not nn.Linear
                or "forward" in vars(linear)
                or linear.bias is not None
                or linear.weight.shape != shape
                or linear.weight.device != device
                or linear.weight.dtype != torch.bfloat16
                or not linear.weight.is_contiguous()
                or linear.weight.storage_offset() % 8
                or not linear.weight.requires_grad
            ):
                return []
            if group == "mlp":
                mlp.append(linear)
            elif name in ("q_proj", "o_proj"):
                attention.append(linear)
    if sum(p.weight.numel() + rows * p.in_features for p in attention) <= MAX_ATTENTION_SAVED_BYTES:
        mlp.extend(attention)
    return mlp


@cache
def _sharing_mlp(original):
    class _SharingMLP(original):
        def forward(self, x):
            with share_fp8_input(x):
                return super().forward(x)

    return _SharingMLP


def install_qwen3_fp8_sft(model, model_args, training_args, parallelism, script_args, *, vlm_run, init_from_scratch):
    """Warm the configured micro-batch before retyping. Unsupported runs retain stock training."""
    if not env_flag("HALO_QWEN3_SFT_FP8_DUAL"):
        return 0
    if (
        parallelism.world_size != 1
        or parallelism.lowp.precision != "bf16"
        or model_args.use_peft
        or init_from_scratch
        or vlm_run
        or script_args.tree_packing
        or script_args.mtp_head_request is not None
        or training_args.gradient_checkpointing
        or training_args.torch_compile
        or training_args.gradient_accumulation_steps != 1
        or getattr(model.config, "model_type", None) != "qwen3"
    ):
        logger.warning("Qwen3 FP8 using stock training for an unsupported SFT configuration")
        return 0
    rows = (training_args.max_length or 0) * training_args.per_device_train_batch_size
    if not supports_rows(rows):
        logger.warning("Qwen3 FP8 using stock training for an unsupported micro-batch of %d tokens", rows)
        return 0
    backend = _resolve_backend()
    if backend is None:
        logger.warning("Qwen3 FP8 using stock training without the supported H200 kernel stack")
        return 0
    device, mlp_type, cast = backend
    layers = getattr(getattr(model, "model", None), "layers", ())
    selected = _select_projections(layers, rows, device, mlp_type) if len(layers) == 36 else []
    if not selected:
        logger.warning("Qwen3 FP8 using stock training for an unsupported decoder layout")
        return 0
    warm_fp8_linear(device, rows, {tuple(p.weight.shape) for p in selected}, cast)
    for linear in selected:
        linear.__class__ = DualFP8Linear
        linear.fp8_rows = rows
        linear.fp8_cast = cast
    for layer in layers:
        layer.mlp.__class__ = _sharing_mlp(mlp_type)
    logger.info(
        "Enabled dual-layout FP8 compute on %d Qwen3 SFT projections at %d tokens per micro-batch", len(selected), rows
    )
    return len(selected)

#!/usr/bin/env python
"""One H200. Exercise both cast layouts, the installed SFT path and an ordinary BF16 optimizer step."""

import os
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from halo.kernels.fp8_dual_cast import cast_both
from halo.kernels.fp8_linear import DualFP8Linear
from halo.model_loading.qwen3_fp8 import install_qwen3_fp8_sft
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

NONFINITE_VALUES = (float("nan"), float("inf"), float("-inf"))


def test_cast_layouts():
    for rows in (4096, 9216):
        x = torch.randn(rows, 9728, dtype=torch.bfloat16, device="cuda")
        # At 9216 rows the last element needs a second reduction.
        x[-1, -1] = 112
        row, column, scale, _ = cast_both(x)
        assert scale.item() == 0.25
        expected = (x.float() * 4).to(torch.float8_e4m3fn).view(torch.uint8)
        assert row.is_contiguous() and column.T.is_contiguous()
        for actual in (row, column):
            assert torch.equal(actual.contiguous().view(torch.uint8), expected)
    row, column, scale, _ = cast_both(x.zero_())
    assert scale.item() == torch.finfo(torch.float32).tiny
    assert row.float().count_nonzero() == column.float().count_nonzero() == 0


def test_nonfinite_cast_layouts():
    x = torch.ones(4096, 2560, dtype=torch.bfloat16, device="cuda")
    for invalid in NONFINITE_VALUES:
        x[17, 33] = invalid
        row, column, _, _ = cast_both(x)
        for encoded in (row, column):
            value = encoded[17, 33].float()
            assert value.isnan().item(), f"expected an FP8 NaN for {invalid} in layout {encoded.stride()}"


def test_nonfinite_products():
    linear = DualFP8Linear(2560, 4096, bias=False, dtype=torch.bfloat16, device="cuda")
    linear.fp8_rows = 4096
    linear.fp8_cast = cast_both
    x = torch.ones(4096, 2560, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    with torch.no_grad():
        linear.weight.fill_(1)
    output = linear(x)
    grad = torch.ones_like(output)
    for invalid in NONFINITE_VALUES:
        grad[17, 33] = invalid
        dx, dw = torch.autograd.grad(output, (x, linear.weight), grad, retain_graph=True)
        assert not torch.linalg.vector_norm(dx[17], dtype=torch.float32).isfinite().item(), f"dx hid {invalid}"
        assert not torch.linalg.vector_norm(dw[33], dtype=torch.float32).isfinite().item(), f"dw hid {invalid}"

    for invalid in NONFINITE_VALUES:
        with torch.no_grad():
            x[17, 33] = invalid
        assert not linear(x)[17, 0].isfinite().item(), f"forward hid {invalid}"


def _install():
    config = Qwen3Config(
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        num_hidden_layers=36,
        hidden_act="silu",
    )
    with torch.device("meta"):
        layers = [SimpleNamespace(mlp=LigerSwiGLUMLP(config), self_attn=Qwen3Attention(config, i)) for i in range(36)]
    for layer in layers:
        for module in (layer.mlp, layer.self_attn):
            module.bfloat16().to_empty(device="cuda")
    mlp = layers[0].mlp
    for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        proj.reset_parameters()
    stock = deepcopy(mlp)
    model = SimpleNamespace(config=config, model=SimpleNamespace(layers=layers))
    training = SimpleNamespace(
        max_length=2048,
        per_device_train_batch_size=2,
        gradient_checkpointing=False,
        gradient_accumulation_steps=1,
        torch_compile=False,
    )
    with patch.dict(os.environ, HALO_QWEN3_SFT_FP8_DUAL="1"):
        assert (
            install_qwen3_fp8_sft(
                model,
                SimpleNamespace(use_peft=False),
                training,
                SimpleNamespace(world_size=1, lowp=SimpleNamespace(precision="bf16")),
                SimpleNamespace(tree_packing=False, mtp_head_request=None),
                vlm_run=False,
                init_from_scratch=False,
            )
            == 180
        )
    return mlp, stock


def _compare(mlp, stock, x, *, exact):
    ref = x.detach().clone().requires_grad_()
    actual, expected = mlp(x), stock(ref)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    for result, baseline in (
        (actual, expected),
        (x.grad, ref.grad),
        *((p.grad, q.grad) for p, q in zip(mlp.parameters(), stock.parameters(), strict=True)),
    ):
        assert result.dtype == baseline.dtype == torch.bfloat16
        if exact:
            assert torch.equal(result, baseline)
        else:
            error = torch.linalg.vector_norm(result.float() - baseline.float())
            assert error < 0.15 * torch.linalg.vector_norm(baseline.float())
    stock.zero_grad(set_to_none=True)


def test_installed_mlp():
    torch.manual_seed(207)
    mlp, stock = _install()
    x = torch.randn(2048, 2, 2560, dtype=torch.bfloat16, device="cuda").transpose(0, 1).requires_grad_()
    with patch.object(mlp.up_proj, "fp8_cast", wraps=cast_both) as calls:
        _compare(mlp, stock, x, exact=False)
        # Shared input leaves only this weight and its upstream gradient to cast.
        assert calls.call_count == 2

    optimizer = AdamWBF16(mlp.named_parameters(), lr=1e-4)
    optimizer.step()
    for p in mlp.parameters():
        state = optimizer.state[p]
        assert p.dtype == state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16
        assert state["step"] == 1
    optimizer.zero_grad(set_to_none=True)
    stock.load_state_dict(mlp.state_dict(), strict=True)
    restored = AdamWBF16(stock.named_parameters(), lr=1e-4)
    restored.load_state_dict(optimizer.state_dict())
    for module in (mlp, stock):
        module.up_proj.register_forward_pre_hook(lambda module, args: (-args[0],))
    _compare(mlp, stock, x.detach().requires_grad_(), exact=False)
    mlp.zero_grad(set_to_none=True)
    _compare(mlp, stock, x.detach()[:1].requires_grad_(), exact=True)
    assert torch.equal(mlp.eval()(x), stock.eval()(x))


@gpu_test_main(exact_world_size=1, prefix="qwen3_fp8_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "cast_layouts", test_cast_layouts)
    record_check(checks, "nonfinite_cast_layouts", test_nonfinite_cast_layouts)
    record_check(checks, "nonfinite_products", test_nonfinite_products)
    record_check(checks, "sft_projections", test_installed_mlp)
    return {"checks": checks}


if __name__ == "__main__":
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name().split():
        log("SKIP: the dual-layout SFT path requires one visible H200")
        sys.exit(0)
    run()

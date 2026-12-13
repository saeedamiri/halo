"""Single-device SFT projection selection, warmup atomicity and BF16 fallback."""

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from halo.kernels import fp8_linear
from halo.model_loading import qwen3_fp8


def _linear(inputs, outputs):
    return nn.Linear(inputs, outputs, bias=False, dtype=torch.bfloat16, device="meta")


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = _linear(2560, 9728)
        self.up_proj = _linear(2560, 9728)
        self.down_proj = _linear(9728, 2560)


def _model():
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3")
    model.model = nn.Module()
    model.model.layers = nn.ModuleList()
    for _ in range(36):
        layer = nn.Module()
        layer.mlp = _MLP()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = _linear(2560, 4096)
        layer.self_attn.o_proj = _linear(4096, 2560)
        layer.self_attn.k_proj = _linear(2560, 1024)
        layer.self_attn.v_proj = _linear(2560, 1024)
        model.model.layers.append(layer)
    return model


def _install(model, length=4096, batch=1, *, world_size=1):
    return qwen3_fp8.install_qwen3_fp8_sft(
        model,
        SimpleNamespace(use_peft=False),
        SimpleNamespace(
            max_length=length,
            per_device_train_batch_size=batch,
            gradient_checkpointing=False,
            gradient_accumulation_steps=1,
            torch_compile=False,
        ),
        SimpleNamespace(world_size=world_size, lowp=SimpleNamespace(precision="bf16")),
        SimpleNamespace(tree_packing=False, mtp_head_request=None),
        vlm_run=False,
        init_from_scratch=False,
    )


def test_default_and_distributed_runs_do_not_load_the_backend(monkeypatch, caplog):
    monkeypatch.setattr(qwen3_fp8, "_resolve_backend", lambda: pytest.fail("unexpected GPU import"))
    monkeypatch.delenv("HALO_QWEN3_SFT_FP8_DUAL", raising=False)
    assert _install(None) == 0
    assert not caplog.records
    monkeypatch.setenv("HALO_QWEN3_SFT_FP8_DUAL", "1")
    assert _install(None, world_size=2) == 0
    assert "unsupported SFT configuration" in caplog.text


@pytest.mark.parametrize(
    ("triton_dist", "triton_import", "torch_release", "cuda_release", "liger_dist", "supported"),
    [
        ("3.6.0+git5d72932fc5.nv26.3", "3.6.0", "2.11.0+cu130", "13.0", "0.8.4", True),
        ("3.6.0", "3.6.0", "2.11.0+cu130", "13.0", "0.8.4", False),
        ("3.6.0+gitdeadbeef.nv26.3", "3.6.0", "2.11.0+cu130", "13.0", "0.8.4", False),
        ("3.6.0+git5d72932fc5.nv26.3", "3.6.1", "2.11.0+cu130", "13.0", "0.8.4", False),
        ("3.6.0+git5d72932fc5.nv26.3", None, "2.11.0+cu130", "13.0", "0.8.4", False),
        (None, "3.6.0", "2.11.0+cu130", "13.0", "0.8.4", False),
        ("3.6.0+git5d72932fc5.nv26.3", "3.6.0", "2.11.0", "13.0", "0.8.4", False),
        ("3.6.0+git5d72932fc5.nv26.3", "3.6.0", "2.11.0+cu130", "13.2", "0.8.4", False),
        ("3.6.0+git5d72932fc5.nv26.3", "3.6.0", "2.11.0+cu130", "13.0", "0.8.5", False),
    ],
)
def test_backend_requires_the_exact_h200_stack(
    monkeypatch, tmp_path, triton_dist, triton_import, torch_release, cuda_release, liger_dist, supported
):
    for package, release in (("triton", triton_dist), ("liger-kernel", liger_dist)):
        if release is not None:
            directory = tmp_path / f"{package.replace('-', '_')}-{release}.dist-info"
            directory.mkdir()
            (directory / "METADATA").write_text(f"Name: {package}\nVersion: {release}\n", encoding="ascii")
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    monkeypatch.setattr(torch, "__version__", torch_release)
    monkeypatch.setattr(torch.version, "cuda", cuda_release)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA H200")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    triton = ModuleType("triton")
    if triton_import is not None:
        triton.__version__ = triton_import
    cast = object()
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.swiglu", SimpleNamespace(LigerSwiGLUMLP=_MLP))
    monkeypatch.setitem(sys.modules, "halo.kernels.fp8_dual_cast", SimpleNamespace(cast_both=cast))
    expected = (torch.device("cuda", 0), _MLP, cast) if supported else None
    assert qwen3_fp8._resolve_backend() == expected


@pytest.mark.parametrize("rows", [1024, 2048, 4097, 65600])
def test_unsupported_rows_never_warm(monkeypatch, caplog, rows):
    monkeypatch.setenv("HALO_QWEN3_SFT_FP8_DUAL", "1")
    monkeypatch.setattr(qwen3_fp8, "_resolve_backend", lambda: pytest.fail("unexpected GPU import"))
    model = _model()
    assert _install(model, rows) == 0
    assert f"Qwen3 FP8 using stock training for an unsupported micro-batch of {rows} tokens" in caplog.text
    assert all(type(p) is nn.Linear for p in model.modules() if isinstance(p, nn.Linear))


@pytest.fixture
def meta_model(monkeypatch):
    monkeypatch.setenv("HALO_QWEN3_SFT_FP8_DUAL", "1")
    monkeypatch.setattr(qwen3_fp8, "_resolve_backend", lambda: (torch.device("meta"), _MLP, pytest.fail))
    return _model()


@pytest.mark.parametrize(
    ("length", "batch", "count"), [(2048, 2, 180), (5760, 1, 180), (5824, 1, 108), (8192, 8, 108)]
)
def test_install_warms_before_retyping_and_preserves_parameters(meta_model, monkeypatch, caplog, length, batch, count):
    identities = {name: id(p) for name, p in meta_model.named_parameters()}
    warmed = []

    def warm(device, rows, weights, cast):
        assert all(type(p) is nn.Linear for p in meta_model.modules() if isinstance(p, nn.Linear))
        warmed.append((rows, weights))

    monkeypatch.setattr(qwen3_fp8, "warm_fp8_linear", warm)
    with caplog.at_level(logging.INFO):
        assert _install(meta_model, length, batch) == count
    assert f"Enabled dual-layout FP8 compute on {count} Qwen3 SFT projections" in caplog.text
    shapes = {(9728, 2560), (2560, 9728)}
    if count == 180:
        shapes.update({(4096, 2560), (2560, 4096)})
    assert warmed == [(length * batch, shapes)]
    assert {name: id(p) for name, p in meta_model.named_parameters()} == identities
    assert tuple(meta_model.state_dict()) == tuple(identities)
    for linear in meta_model.modules():
        if isinstance(linear, nn.Linear):
            if tuple(linear.weight.shape) in shapes:
                assert type(linear) is fp8_linear.DualFP8Linear and linear.fp8_rows == length * batch
            else:
                assert type(linear) is nn.Linear


def test_rejects_late_malformed_weight_and_warm_failure_atomically(meta_model, monkeypatch, caplog):
    def fail_warm(*args):
        raise RuntimeError("warm failure")

    monkeypatch.setattr(qwen3_fp8, "warm_fp8_linear", fail_warm)
    last = meta_model.model.layers[-1].self_attn.v_proj.weight
    last.requires_grad_(False)
    assert _install(meta_model) == 0
    assert "unsupported decoder layout" in caplog.text
    last.requires_grad_(True)
    with pytest.raises(RuntimeError, match="warm failure"):
        _install(meta_model)
    assert all(type(p) is nn.Linear for p in meta_model.modules() if isinstance(p, nn.Linear))
    assert all(type(layer.mlp) is _MLP for layer in meta_model.model.layers)


def test_cpu_fallback_keeps_forward_hooks_and_exact_gradients(monkeypatch, caplog):
    monkeypatch.setenv("HALO_QWEN3_SFT_FP8_DUAL", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _install(_model()) == 0
    assert "without the supported H200 kernel stack" in caplog.text
    linear = fp8_linear.DualFP8Linear(16, 32, bias=False, dtype=torch.bfloat16)
    linear.fp8_rows = 4096
    linear.fp8_cast = pytest.fail
    stock = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    stock.load_state_dict(linear.state_dict(), strict=True)
    inputs = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    ref = inputs.detach().clone().requires_grad_()
    linear.register_forward_pre_hook(lambda module, args: (args[0] * 2,))
    actual, expected = linear(inputs), stock(ref * 2)
    assert torch.equal(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert torch.equal(inputs.grad, ref.grad)
    assert torch.equal(linear.weight.grad, stock.weight.grad)
    assert "Qwen3 FP8 dual layout using BF16 for a training projection" in caplog.text


def test_three_product_orientations_and_shared_input_lifetime(monkeypatch):
    # Exercise the autograd path with eager tensorwise arithmetic on the CPU.
    casts = []

    def cast(t):
        casts.append(t.shape)
        scale = t.float().abs().amax() / 448
        row = (t.float() / scale).to(torch.float8_e4m3fn)
        return row, row.T.contiguous().T, scale, None

    def product(a, b, sa, sb):
        assert a.is_contiguous() and b.T.is_contiguous()
        return ((a.float() * sa) @ (b.float() * sb)).bfloat16()

    def decoded(t):
        scale = t.float().abs().amax() / 448
        return (t.float() / scale).to(torch.float8_e4m3fn).float() * scale

    monkeypatch.setattr(fp8_linear, "_product", product)
    x = torch.randn(3, 2, 16, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    weight = torch.randn(32, 16, dtype=torch.bfloat16, requires_grad=True)
    with fp8_linear.share_fp8_input(x):
        out = fp8_linear._DualLinear.apply(x, weight, cast)
        assert torch.equal(out, fp8_linear._DualLinear.apply(x, weight, cast))
        assert len(casts) == 3
        grad = torch.randn_like(out)
        out.backward(grad)
        a, b, g = decoded(x).flatten(0, 1), decoded(weight), decoded(grad).flatten(0, 1)
        assert torch.equal(out.flatten(0, 1), (a @ b.T).bfloat16())
        assert torch.equal(x.grad.flatten(0, 1), (g @ b).bfloat16())
        assert torch.equal(weight.grad, (g.T @ a).bfloat16())
        with torch.no_grad():
            x.neg_()
        changed = fp8_linear._DualLinear.apply(x, weight, cast)
        assert torch.equal(changed, -out)
    assert len(casts) == 6
    fp8_linear._DualLinear.apply(x, weight, cast)
    assert len(casts) == 8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

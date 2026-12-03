"""The fused linear + cross-entropy kernels against PyTorch in fp32.

Runs on CUDA when there is a GPU. Without one, on Linux, TRITON_INTERPRET=1
runs the same generated Triton code on CPU in Triton's interpreter. On macOS
(no Triton wheels) only the lowering test runs. Run with:

    uv run --group kernel pytest kernels
"""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("helion")
F = torch.nn.functional

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if torch.cuda.is_available():
    DEVICE = "cuda"
elif INTERPRET:
    DEVICE = "cpu"
    # Triton's interpreter patches tl and tl.math but not libdevice (_patch_lang
    # in triton/runtime/interpreter.py), so the libdevice.exp Helion emits
    # returns None there. tl.exp is patched, so route exp to it.
    import triton.language as tl
    from torch._inductor.runtime.triton_compat import libdevice

    libdevice.exp = lambda x: tl.exp(x)
else:
    DEVICE = None

# Settings are read when @helion.kernel runs, so this must come before the
# import. The default config is enough to check correctness; bench.py autotunes.
os.environ.setdefault("HELION_AUTOTUNE_EFFORT", "none")

from fused_linear_ce import (
    IGNORE_INDEX,
    ce_forward,
    ce_grad_weight,
    ce_grad_x,
    fused_linear_cross_entropy,
)

needs_device = pytest.mark.skipif(
    DEVICE is None, reason="needs CUDA, or TRITON_INTERPRET=1 with Triton (Linux)"
)


def make_inputs(n, h, v, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, h, generator=g)
    # Scaled so the logits are about N(0, 1), as in a trained model's head.
    weight = torch.randn(v, h, generator=g) / h**0.5
    targets = torch.randint(0, v, (n,), generator=g)
    targets[::5] = IGNORE_INDEX
    return (
        x.half().to(device),
        weight.half().to(device),
        targets.to(device),
    )


def test_lowers_to_triton():
    """Helion turns all three kernels into Triton source; no GPU needed."""
    x, weight, targets = make_inputs(37, 64, 100, "cpu")
    lse = torch.zeros(37)
    for kernel, args in (
        (ce_forward, (x, weight, targets, IGNORE_INDEX)),
        (ce_grad_x, (x, weight, targets, lse, IGNORE_INDEX)),
        (ce_grad_weight, (x, weight, targets, lse, IGNORE_INDEX)),
    ):
        bound = kernel.bind(args)
        code = bound.to_triton_code(bound.config_spec.default_config())
        assert "tl.dot" in code


# (N, H, V): N and V not multiples of any power-of-two tile, so the last token
# and vocab tiles are partial; then Qwen's vocabulary with a few tokens.
CASES = [(37, 64, 100), (130, 96, 1000), (16, 64, 151936)]


@needs_device
@pytest.mark.parametrize("n,h,v", CASES)
def test_matches_pytorch(n, h, v):
    if INTERPRET and v > 10_000:
        pytest.skip("too slow in Triton's interpreter")
    x, weight, targets = make_inputs(n, h, v, DEVICE)
    x.requires_grad_()
    weight.requires_grad_()
    loss = fused_linear_cross_entropy(x, weight, targets)
    loss.backward()

    x_ref = x.detach().float().requires_grad_()
    w_ref = weight.detach().float().requires_grad_()
    loss_ref = F.cross_entropy(F.linear(x_ref, w_ref), targets)
    loss_ref.backward()

    # The kernel and the reference both multiply exact fp16 values and sum in
    # fp32, so the loss differs only by summation order: rtol 1e-3 is loose.
    torch.testing.assert_close(loss.float(), loss_ref, rtol=1e-3, atol=0)
    # The gradients go through two fp16 roundings (softmax - onehot before the
    # matmul, the result after), each ~5e-4 relative. Allow 1e-2 of the
    # gradient's scale: a wrong index or a missing mask is off by O(1).
    for got, want in ((x.grad, x_ref.grad), (weight.grad, w_ref.grad)):
        assert got.dtype == torch.float16
        err = (got.float() - want).abs().max()
        assert err <= 1e-2 * want.abs().max(), (err, want.abs().max())
    # Ignored tokens contribute nothing, exactly.
    assert (x.grad[targets == IGNORE_INDEX] == 0).all()

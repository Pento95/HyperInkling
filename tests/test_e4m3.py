"""SM8x E4M3 KV: upstream's software encoder (`_fp32_to_e4m3_sw`, the store) at every
rounding midpoint and at saturation, and our decode (`_load_fp8_kv` on a uint8 cache, fp16 at
value * 2^-8) of every code, against PyTorch's float8_e4m3fn, bit for bit.

    venv/bin/python -m pytest -q tests/test_e4m3.py
"""

import torch

from vllm.models.inkling2.nvidia.ops.attention_sm90 import _load_fp8_kv
from vllm.models.inkling2.nvidia.ops.sconv import _fp32_to_e4m3_sw
from vllm.triton_utils import tl, triton


@triton.jit
def _encode(X, Codes, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(Codes + offs, _fp32_to_e4m3_sw(tl.load(X + offs, mask=mask, other=0.0)), mask=mask)


def _codes(x: torch.Tensor) -> torch.Tensor:
    x = x.cuda()
    codes = torch.empty(x.shape, dtype=torch.uint8, device="cuda")
    _encode[(triton.cdiv(x.numel(), 1024),)](x, codes, x.numel(), BLOCK=1024)
    return codes.cpu()


def _want(x: torch.Tensor) -> torch.Tensor:
    return x.cpu().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def test_encode_random():
    torch.manual_seed(0)
    x = torch.cat([torch.randn(1 << 20) * s for s in (0.003, 0.05, 1.0, 20.0, 150.0)])
    assert torch.equal(_codes(x), _want(x))


def test_encode_ties():
    """Every midpoint between neighbouring e4m3 values, and one fp32 ulp on
    either side: where an fp16 intermediate rounds twice (vLLM #69199)."""
    values = torch.arange(0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mids = (values[:-1] + values[1:]) / 2
    x = torch.cat([
        mids,
        torch.nextafter(mids, torch.full_like(mids, float("inf"))),
        torch.nextafter(mids, torch.zeros_like(mids)),
    ])
    x = torch.cat([x, -x])
    assert torch.equal(_codes(x), _want(x))


def test_encode_saturation():
    x = torch.tensor([500.0, -1e6, 448.0, 449.0, 464.0, 1e-9, -1e-9])
    assert torch.equal(_codes(x), _want(x))


@triton.jit
def _decode(Codes, Out, D: tl.constexpr):
    rows = tl.arange(0, 2)
    v = _load_fp8_kv(Codes, rows * D, rows < 2, tl.float16, D)
    tl.store(Out + rows[:, None] * D + tl.arange(0, D)[None, :], v.to(tl.float32) * 256.0)


def test_decode_every_code():
    codes = torch.arange(256, dtype=torch.int32, device="cuda").to(torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0  # NaN codes are never stored
    out = torch.empty(256, dtype=torch.float32, device="cuda")
    _decode[(1,)](codes, out, D=128)
    assert torch.equal(out, codes.view(torch.float8_e4m3fn).float())

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-side dispatch checks for gfx942 mixed FP8/MXFP4 Down decode."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("flydsl")

from aiter.ops.flydsl import moe_a8w4 as moe


@pytest.fixture
def weight(monkeypatch):
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: "gfx942")
    return SimpleNamespace(
        has_shared=True,
        hidden=5120,
        experts=384,
        inter=576,
        inter_padded=576,
        shared_w2=SimpleNamespace(shape=(5120, 640)),
    )


def test_mixed_down_vec4_layout(weight):
    mid = torch.empty(1, 7, 576, dtype=torch.float32)
    assert moe._mixed_down_vec4(mid, weight)
    assert not moe._mixed_down_vec4(mid.expand(2, -1, -1).contiguous(), weight)
    assert not moe._mixed_down_vec4(mid[:, :6], weight)
    assert not moe._mixed_down_vec4(mid[:, :, :512].contiguous(), weight)
    assert not moe._mixed_down_vec4(mid.bfloat16(), weight)
    assert not moe._mixed_down_vec4(torch.empty(1, 576, 7).transpose(1, 2), weight)
    unaligned = torch.empty(mid.numel() + 1)[1:].view_as(mid)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16 != 0
    assert not moe._mixed_down_vec4(unaligned, weight)


@pytest.mark.parametrize(
    "change",
    [
        {"has_shared": False},
        {"hidden": 4096},
        {"experts": 256},
        {"inter": 544},
        {"inter_padded": 640},
        {"shared_w2": SimpleNamespace(shape=(5120, 576))},
    ],
)
def test_mixed_down_vec4_weight(weight, change):
    assert not moe._mixed_down_vec4(
        torch.empty(1, 7, 576), SimpleNamespace(**(vars(weight) | change))
    )


def test_mixed_down_vec4_arch(weight, monkeypatch):
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: "gfx950")
    assert not moe._mixed_down_vec4(torch.empty(1, 7, 576), weight)


def test_mixed_down_prefetch():
    prefetch = moe.decode_a8w4.down_decode_mixed_prefetch
    assert prefetch(576, True, VEC4=True) == 5
    assert prefetch(576, True, PREFETCH=7, VEC4=True) == 7
    assert prefetch(576, True, PREFETCH=12, VEC4=True) == 9
    assert prefetch(576, True) == 9
    assert prefetch(576, False) == 3

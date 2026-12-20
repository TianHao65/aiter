# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.topk_ballot_gfx942 import try_ballot_topk


def test_cpu_fallback():
    logits = torch.empty((1, 16384), dtype=torch.float32, device="cpu")
    lengths = torch.tensor([16384], dtype=torch.int32, device="cpu")
    out = torch.full((1, 512), -7, dtype=torch.int32, device="cpu")
    assert not try_ballot_topk(logits, lengths, out)
    assert (out == -7).all()


gfx942 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    != "gfx942",
    reason="requires gfx942",
)


@gfx942
@pytest.mark.parametrize(
    "width,live", [(16384, 16384), (51200, 50000), (102400, 100000)]
)
def test_decode_and_graph_replay(width, live):
    # Many ties across workgroups. A larger value outside the live prefix
    # must never win. The final index order is ascending, independent of rank.
    logits = torch.arange(width, device="cuda").remainder(17).float()[None, :]
    logits[:, live:] = 100
    lengths = torch.tensor([live], dtype=torch.int32, device="cuda")
    out = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    assert try_ballot_topk(logits, lengths, out)
    winners = logits[0, :live].argsort(descending=True, stable=True)[:512]
    assert torch.equal(out[0], winners.sort().values.int())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert try_ballot_topk(logits, lengths, out)
    logits.zero_()
    expected = torch.arange(512, dtype=torch.int32, device="cuda")
    for n in (0, 17, 512, 513, live):
        lengths.fill_(n)
        graph.replay()
        assert torch.equal(out[0], expected.masked_fill(expected >= n, -1))


@gfx942
@pytest.mark.parametrize("width", [16384, 51200])
def test_single_wave_overflow_with_ties(width):
    # More tied winners in wave 0 than fit in its LDS region. Leave an
    # unaligned tail of strictly better keys and poison the padded columns.
    live = width - 3
    logits = torch.zeros((1, width), dtype=torch.float32, device="cuda")
    logits[:, 100:1000] = 1
    logits[:, live - 128 : live] = 2
    logits[:, live:] = 3
    lengths = torch.tensor([live], dtype=torch.int32, device="cuda")
    out = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    assert try_ballot_topk(logits, lengths, out)
    expected = list(range(100, 100 + 384)) + list(range(live - 128, live))
    assert out[0].tolist() == expected


@gfx942
def test_unsupported_layouts_leave_output_unchanged():
    logits = torch.empty((1, 16384), dtype=torch.float32, device="cuda")
    lengths = torch.tensor([16384], dtype=torch.int32, device="cuda")
    out = torch.full((1, 512), -7, dtype=torch.int32, device="cuda")
    assert not try_ballot_topk(logits[:, :8192], lengths, out)
    assert not try_ballot_topk(logits.half(), lengths, out)
    assert not try_ballot_topk(logits, lengths.long(), out)
    assert not try_ballot_topk(logits, lengths, out[:, :256])
    assert not try_ballot_topk(logits, out[0, :1], out)
    offset_row = logits.new_empty(16385)[1:].view(1, 16384)
    assert not try_ballot_topk(offset_row, lengths, out)
    assert (out == -7).all()

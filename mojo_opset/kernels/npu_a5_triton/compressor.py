# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 C2 pooling and in-place ring maintenance on Ascend 950.

Adapted from vllm-project/vllm-ascend at fc871e304, compressor_triton.py.
Each tile covers several independent pairs. The leading partial pair uses
the pre-update ring or the predecessor supplied by context parallelism.
"""

from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

STATE_RING_ROWS = 32


@al.register_custom_op
class _MojoC2LoadRows:
    """Use A5 streaming reads for the projections. BiShengIR links the inline LLVM IR at JIT time."""

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_MTE2
    mode = al.MODE.SIMD
    symbol = "c2_load_rows"
    bitcode = str(Path(__file__).with_name("c2_load_rows.ll"))


@triton.jit
def _read_tile(src, start, count, ROWS: tl.constexpr, D: tl.constexpr, STEP: tl.constexpr):
    # Only the first count rows are valid. A step of two selects one side of each pair.
    x = tl.full((ROWS, D), 0.0, tl.float32)
    return al.custom("_MojoC2LoadRows", src + start.to(tl.int64), count, D, STEP, out=x)


@triton.jit
def _task_bounds(tasks):
    # Consecutive tiles distribute short tails even when tiles divides the core count.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total = tasks // nprogs
    extra = tasks % nprogs
    low = pid * total + tl.minimum(extra, pid)
    return low, low + total + (pid < extra).to(tl.int32)


@triton.jit
def _weighted_pair(k0, k1, s0, s1):
    peak = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - peak)
    e1 = tl.exp(s1 - peak)
    denom = e0 + e1
    return ((e0 / denom) * k0 + (e1 / denom) * k1).to(tl.bfloat16)


@triton.jit(do_not_specialize=["tasks", "tiles", "requests", "blocks", "tokens"])
def _pool_kernel(
    kv,
    scores,
    state,
    meta,
    out,
    prev,
    indices,
    tasks,
    tiles,
    requests,
    blocks,
    tokens,
    D: tl.constexpr,
    PAIRS: tl.constexpr,
    RING: tl.constexpr,
    GATHERED: tl.constexpr,
):
    cols = tl.arange(0, D)
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    # Clear holes and invalid requests too. Every program reaches the barrier before pooling.
    CLEAR: tl.constexpr = 8192
    size = tokens.to(tl.int64) * D
    for part in range(pid, tl.cdiv(size, CLEAR), nprogs):
        offs = part * CLEAR + tl.arange(0, CLEAR)
        tl.store(out + offs, tl.full((CLEAR,), 0.0, tl.bfloat16), offs < size)
    al.sync_block_all("all_vector", 0)
    low, high = _task_bounds(tasks)
    for task in range(low, high):
        r = task // tiles
        tile = task - r * tiles
        start = tl.load(meta + r)
        used = tl.load(meta + requests + r)
        base = tl.load(meta + 3 * requests + r).to(tl.int64)
        block = tl.load(meta + 4 * requests + r).to(tl.int64)
        first = start % 2
        if (block > 0) & (block < blocks) & (used > 0):
            if (tile == 0) & (first != 0):
                hist = state + (block * RING + (start - 1) % RING) * (2 * D)
                if GATHERED:
                    idx = tl.load(indices + r)
                    if idx >= 0:
                        hist = prev + idx * (2 * D)
                row = base * D + cols
                s0 = tl.load(hist + D + cols)
                s1 = tl.load(scores + row)
                k0 = tl.load(hist + cols)
                k1 = tl.load(kv + row)
                tl.store(out + row, _weighted_pair(k0, k1, s0, s1))

            # After the leading odd position, every pair lies inside the request.
            offset = first + tile * (2 * PAIRS)
            if offset + 1 < used:
                rows = tl.arange(0, PAIRS)
                pos = (base + offset + 2 * rows)[:, None] * D + cols[None, :]
                count = tl.minimum((used - offset) // 2, PAIRS)
                src = (base + offset) * D
                left = _read_tile(scores, src, count, PAIRS, D, 2)
                right = _read_tile(scores, src + D, count, PAIRS, D, 2)
                a = _read_tile(kv, src, count, PAIRS, D, 2)
                b = _read_tile(kv, src + D, count, PAIRS, D, 2)
                pooled = _weighted_pair(a, b, left, right)
                if count == PAIRS:
                    tl.store(out + pos + D, pooled)
                else:
                    tl.store(out + pos + D, pooled, (rows < count)[:, None])


@triton.jit(do_not_specialize=["tasks", "tiles", "requests", "blocks"])
def _cache_update_kernel(
    kv,
    scores,
    state,
    meta,
    tasks,
    tiles,
    requests,
    blocks,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    RING: tl.constexpr,
):
    cols = tl.arange(0, D)
    low, high = _task_bounds(tasks)
    for task in range(low, high):
        r = task // tiles
        begin = (task - r * tiles) * ROWS
        used = tl.load(meta + requests + r)
        start = tl.load(meta + r)
        base = tl.load(meta + 3 * requests + r).to(tl.int64)
        block = tl.load(meta + 4 * requests + r).to(tl.int64)
        n = tl.minimum(used, RING)
        if (block > 0) & (block < blocks) & (begin < n):
            # Only the last turn of the ring survives. A slot has exactly one writer.
            j = tl.arange(0, ROWS)
            offset = used - n + begin
            page = state + block * (RING * 2 * D)
            slot = (start % RING + offset % RING) % RING
            count = tl.minimum(n - begin, ROWS)
            src = (base + offset) * D
            a = _read_tile(kv, src, count, ROWS, D, 1)
            b = _read_tile(scores, src, count, ROWS, D, 1)
            if (slot + ROWS <= RING) & (count == ROWS):
                dst = page + (slot + j)[:, None] * (2 * D) + cols[None, :]
                tl.store(dst, a)
                tl.store(dst + D, b)
            else:
                dst = page + ((slot + j) % RING)[:, None] * (2 * D) + cols[None, :]
                tl.store(dst, a, (j < count)[:, None])
                tl.store(dst + D, b, (j < count)[:, None])


_compiled = {}


def compressor_from_projected_fwd(
    kv, scores, state_cache, metadata, out, max_query_len, num_cores, prev_rows, prev_row_indices
):
    tokens, width = kv.shape
    requests = metadata.shape[1]
    blocks = state_cache.shape[0]
    if not tokens or not requests or not max_query_len:
        return out.zero_()

    # The cross-core clear barrier requires at most one resident program per vector core.
    props = torch.npu.get_device_properties(kv.device)
    num_cores = min(num_cores, getattr(props, "vector_core_num", None) or props.multi_processor_count)
    gathered = prev_rows is not None
    pairs = max(1, 4096 // width)
    rows = min(STATE_RING_ROWS, max(1, 2048 // width))
    tiles = triton.cdiv(max_query_len, 2 * pairs)
    tasks = requests * tiles
    copies = triton.cdiv(min(max_query_len, STATE_RING_ROWS), rows)
    writes = requests * copies
    pool_grid = (min(num_cores, tasks), 1, 1)
    update_grid = (min(num_cores, writes), 1, 1)
    pool_args = (
        kv,
        scores,
        state_cache,
        metadata,
        out,
        prev_rows,
        prev_row_indices,
        tasks,
        tiles,
        requests,
        blocks,
        tokens,
        width,
        pairs,
        STATE_RING_ROWS,
        gathered,
    )
    copy_args = (kv, scores, state_cache, metadata, writes, copies, requests, blocks, width, rows, STATE_RING_ROWS)

    # Reuse compiled launchers, never the tensors, pointers or streams.
    key = (kv.device.index, width, gathered, tuple(t.data_ptr() % 16 == 0 for t in pool_args[:7] if t is not None))
    kernels = _compiled.get(key)
    if kernels is None:
        pool = _pool_kernel[pool_grid](*pool_args)
        update = None if gathered else _cache_update_kernel[update_grid](*copy_args)
        _compiled[key] = pool, update
    else:
        pool, update = kernels
        stream = triton.runtime.driver.active.get_current_stream(kv.device.index)
        pool[pool_grid](*pool_args, stream=stream)
        if not gathered:
            update[update_grid](*copy_args, stream=stream)
    return out

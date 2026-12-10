# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the fused MoE MLP scatter and owner-tail Pallas kernel."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, use_abstract_mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.kernels.megablox.gmm_v2_mlp import (
    MlpOptions,
    MlpWeights,
    _mlp_vmem_bytes,
    gmm_v2_mlp,
    mlp_supported,
)
from vllm_torchtpu.kernels.megablox.gmm_v2_scatter import (
    SCATTER_CAPACITY_COLLECTIVE_ID,
    SCATTER_FULL_COLLECTIVE_ID,
    SCATTER_ROW_SUBLANES,
    OwnerRouteTable,
    OwnerTailInputs,
    OwnerTokenSumSpec,
    ScatterExtraInputs,
    ScatterInputs,
    ScatterOptions,
    ScatterTargets,
    _build_scatter_scratch_spec,
    _make_scatter_launch_plan,
    gmm_v2_mlp_scatter,
    member_device,
    mlp_scatter_supported,
    owner_token_sum,
    scatter_rows_supported,
)

_ALL_TPU_KINDS: tuple[str, ...] = ("TPU v6 lite", "TPU7x")


def _tpu_mesh(device_kind: str = "TPU7x") -> AbstractMesh:
    """Build a 1-device abstract TPU mesh for CPU admission and scratch tests.

    Args:
        device_kind: JAX abstract device kind string (e.g., ``"TPU7x"``).

    Returns:
        Single-device ``AbstractMesh`` matching the requested TPU generation.
    """
    return AbstractMesh(
        (), (), (), abstract_device=AbstractDevice(device_kind, 1, "tpu")
    )


def _require_tpu() -> None:
    """Fail if the active JAX backend is not TPU."""
    backend = jax.default_backend()
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


def _require_tpu_devices(min_devices: int) -> list[jax.Device]:
    """Return the first ``min_devices`` TPU devices or fail the test.

    Args:
        min_devices: Minimum number of TPU devices required.

    Returns:
        Slice of ``min_devices`` TPU devices.
    """
    _require_tpu()
    devices = jax.devices()
    if len(devices) < min_devices:
        pytest.fail(f"Expected at least {min_devices} TPU devices, got {len(devices)}.")
    return devices[:min_devices]


class _MlpShape(NamedTuple):
    """Geometry for block-scaled ``gmm_v2_mlp_scatter`` unit tests."""

    num_groups: int
    size_k: int
    size_inter: int
    size_n: int


def _make_block_scaled_mlp_weights(
    shape: _MlpShape,
    *,
    seed: int = 0,
    block_size: int = 256,
    dtype: jnp.dtype = jnp.float4_e2m1fn,
) -> MlpWeights:
    """Create concrete block-scaled quantized gate/up and down weights.

    Args:
        shape: Expert count and projection dimensions.
        seed: PRNG seed.
        block_size: Scale block size along the contracting dimension.
        dtype: Quantized weight storage dtype.

    Returns:
        ``MlpWeights`` holding ``(w1, w2, w1_scale, w2_scale)``.
    """
    keys = jax.random.split(jax.random.key(seed), 4)
    w1 = jax.random.uniform(
        keys[0],
        (shape.num_groups, shape.size_k, 2 * shape.size_inter),
        jnp.float32,
        -6.0,
        6.0,
    ).astype(dtype)
    w2 = jax.random.uniform(
        keys[1],
        (shape.num_groups, shape.size_inter, shape.size_n),
        jnp.float32,
        -6.0,
        6.0,
    ).astype(dtype)
    w1_scale = jax.random.uniform(
        keys[2],
        (shape.num_groups, shape.size_k // block_size, 1, 2 * shape.size_inter),
        jnp.float32,
        0.005,
        0.02,
    )
    w2_scale = jax.random.uniform(
        keys[3],
        (shape.num_groups, shape.size_inter // block_size, 1, shape.size_n),
        jnp.float32,
        0.005,
        0.02,
    )
    return MlpWeights(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale)


def _make_mlp_weight_specs(
    shape: _MlpShape,
    *,
    dtype: jnp.dtype = jnp.float4_e2m1fn,
    block_size: int = 256,
) -> MlpWeights:
    """Create abstract ``ShapeDtypeStruct`` weights for admission tests.

    Args:
        shape: Expert count and projection dimensions.
        dtype: Weight storage dtype.
        block_size: Scale block size along the contracting dimension.

    Returns:
        ``MlpWeights`` backed by ``ShapeDtypeStruct`` entries.
    """
    w1_blocks = max(1, shape.size_k // block_size) if shape.size_k > 0 else 1
    w2_blocks = max(1, shape.size_inter // block_size) if shape.size_inter > 0 else 1
    return MlpWeights(
        w1=jax.ShapeDtypeStruct(
            (shape.num_groups, shape.size_k, 2 * shape.size_inter), dtype
        ),
        w2=jax.ShapeDtypeStruct(
            (shape.num_groups, shape.size_inter, shape.size_n), dtype
        ),
        w1_scale=jax.ShapeDtypeStruct(
            (shape.num_groups, w1_blocks, 1, 2 * shape.size_inter), jnp.float32
        ),
        w2_scale=jax.ShapeDtypeStruct(
            (shape.num_groups, w2_blocks, 1, shape.size_n), jnp.float32
        ),
    )


def _two_call_gmm_v2_mlp(
    lhs: jax.Array,
    weights: MlpWeights,
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    *,
    fuse_act: str = "silu",
) -> jax.Array:
    """Compute reference two-call gmm_v2 gate/up + activation followed by down GMM.

    Args:
        lhs: Routed activation matrix ``[size_m, size_k]``.
        weights: Gate/up and down weights with block scales.
        group_sizes: Per-expert routed row counts.
        group_offset: Starting group index scalar or 1-element array.
        fuse_act: Activation function fused into the gate/up projection.

    Returns:
        Output activation matrix matching ``lhs.dtype``.
    """
    inter = gmm_v2(
        lhs,
        weights.w1,
        group_sizes,
        rhs_scale=weights.w1_scale,
        group_offset=group_offset,
        fuse_act=fuse_act,
        maybe_quantize_lhs=False,
        zero_initialize=False,
    )
    return gmm_v2(
        inter[:, : weights.w2.shape[1]],
        weights.w2,
        group_sizes,
        rhs_scale=weights.w2_scale,
        group_offset=group_offset,
        maybe_quantize_lhs=False,
        zero_initialize=False,
        preferred_element_type=lhs.dtype,
    )


class _OwnerTailCase(NamedTuple):
    """Mesh and workload geometry for ``gmm_v2_mlp_scatter`` owner-tail parity."""

    dp_size: int
    tp_size: int
    tokens_per_engine: int
    topk: int
    num_experts: int
    with_shared: bool
    zero_route_other_ranks: bool = False
    fits: bool = True


class _OwnerTailHostData(NamedTuple):
    """Host-constructed inputs and reference outputs for one owner-tail test."""

    lhs: np.ndarray
    group_sizes: np.ndarray
    dest_member: np.ndarray
    dest_row: np.ndarray
    expected_recv: np.ndarray
    extra_rows: np.ndarray | None
    extra_member: np.ndarray | None
    extra_row: np.ndarray | None
    extra_counts: np.ndarray | None
    tp_rank: np.ndarray
    dp_pos: np.ndarray
    sent: np.ndarray
    weight: np.ndarray
    tokens_per_tp_rank: int
    max_m: int


def _round_bf16_np(values: np.ndarray) -> np.ndarray:
    """Round a float32 NumPy array through bfloat16 and back to float32.

    Args:
        values: Input float32 NumPy array.

    Returns:
        Float32 array holding bfloat16-rounded values.
    """
    return values.astype(ml_dtypes.bfloat16).astype(np.float32)


def _sum_shared_partials_np(
    parts: list[np.ndarray],
    shared_rows: np.ndarray,
    item_idx: int,
) -> np.ndarray:
    """Combine per-rank routed partials with shared expert partials in NumPy.

    Args:
        parts: Per-rank rounded routed sums of length ``tp_size``.
        shared_rows: Shared expert partials ``[tp_size, N, ...]``.
        item_idx: Token index inside the owner block.

    Returns:
        Float32 sum across tensor-parallel ranks with bfloat16 rounding per rank.
    """
    out = np.zeros_like(parts[0], dtype=np.float32)
    for tp_idx, part in enumerate(parts):
        combined = shared_rows[tp_idx, item_idx].astype(np.float32) + part
        out = out + _round_bf16_np(combined)
    return out


def _reference_owner_single_token_np(
    tables: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    route_rows: np.ndarray,
    shared_rows: np.ndarray | None,
    item_idx: int,
    tp_size: int,
) -> np.ndarray:
    """Compute reference float32 owner sum for one owned token in NumPy.

    Args:
        tables: ``(tp_arr, dp_arr, sent_arr, weight_arr)`` each ``[topk, N]``.
        route_rows: Expert outputs ``[topk, N, ...]`` in bfloat16.
        shared_rows: Optional shared partials ``[tp_size, N, ...]``.
        item_idx: Token index inside the owner block.
        tp_size: Tensor-parallel group size.

    Returns:
        Float32 accumulated row matching ``owner_token_sum`` rounding.
    """
    tp_arr, dp_arr, sent_arr, weight_arr = tables
    topk = tp_arr.shape[0]
    row_shape = route_rows.shape[2:]
    out = np.zeros(row_shape, dtype=np.float32)
    parts = [np.zeros(row_shape, dtype=np.float32) for _ in range(tp_size)]
    acc_member = np.zeros(row_shape, dtype=np.float32)
    acc_rank = np.zeros(row_shape, dtype=np.float32)
    for route_pos in range(topk):
        rank_val = int(tp_arr[route_pos, item_idx])
        dp_val = int(dp_arr[route_pos, item_idx])
        if sent_arr[route_pos, item_idx] != 0:
            row_f32 = route_rows[route_pos, item_idx].astype(np.float32)
            acc_member = acc_member + weight_arr[route_pos, item_idx] * row_f32
        is_last = route_pos + 1 == topk
        end_rank = is_last or int(tp_arr[route_pos + 1, item_idx]) != rank_val
        end_member = end_rank or int(dp_arr[route_pos + 1, item_idx]) != dp_val
        in_group = 0 <= rank_val < tp_size
        if end_member:
            if in_group:
                acc_rank = acc_rank + _round_bf16_np(acc_member)
            acc_member = np.zeros(row_shape, dtype=np.float32)
        if end_rank:
            if in_group:
                rounded_rank = _round_bf16_np(acc_rank)
                if shared_rows is None:
                    out = out + rounded_rank
                else:
                    parts[rank_val] = rounded_rank
            acc_rank = np.zeros(row_shape, dtype=np.float32)
    if shared_rows is not None:
        return _sum_shared_partials_np(parts, shared_rows, item_idx)
    return out


def _reference_owner_token_sum_np(
    routes: OwnerRouteTable,
    route_rows: np.ndarray,
    shared_rows: np.ndarray | None,
    tp_size: int,
) -> np.ndarray:
    """Compute reference owner-token sum in NumPy matching owner-combine rounding.

    Args:
        routes: Owner-order route metadata arrays ``[topk, num_tokens]``.
        route_rows: Expert outputs ``[topk, num_tokens, ...]`` in bfloat16.
        shared_rows: Optional shared partials ``[tp_size, num_tokens, ...]``.
        tp_size: Tensor-parallel group size.

    Returns:
        Expected float32 sum ``[num_tokens, ...]`` before final output cast.
    """
    tables = (
        np.asarray(routes.tp_rank, dtype=np.int32),
        np.asarray(routes.dp_pos, dtype=np.int32),
        np.asarray(routes.sent, dtype=np.int32),
        np.asarray(routes.weight, dtype=np.float32),
    )
    num_items = tables[0].shape[1]
    return np.stack(
        [
            _reference_owner_single_token_np(
                tables, route_rows, shared_rows, item_idx, tp_size
            )
            for item_idx in range(num_items)
        ],
        axis=0,
    )


def _make_owner_route_fixture(
    num_items: int, topk: int, tp_size: int, dp_size: int
) -> OwnerRouteTable:
    """Build deterministic owner-order route tables with valid and padded entries.

    Args:
        num_items: Number of owned tokens.
        topk: Routes per token.
        tp_size: Tensor-parallel group size.
        dp_size: Data-parallel group size.

    Returns:
        ``OwnerRouteTable`` with sorted ``(tp_rank, dp_pos)`` columns.
    """
    rng = np.random.default_rng(17)
    tp_arr = np.full((topk, num_items), tp_size, dtype=np.int32)
    dp_arr = np.zeros((topk, num_items), dtype=np.int32)
    sent_arr = np.zeros((topk, num_items), dtype=np.int32)
    weight_arr = np.zeros((topk, num_items), dtype=np.float32)
    for item_idx in range(num_items):
        valid_count = 0 if item_idx == num_items - 1 else topk - (item_idx % 2)
        entries: list[tuple[int, int, int, float]] = []
        for route_idx in range(valid_count):
            rank_val = int(rng.integers(0, tp_size))
            dp_val = int(rng.integers(0, dp_size))
            sent_val = int(route_idx != 1 or item_idx % 2 == 0)
            w_val = float(rng.uniform(0.05, 0.4))
            entries.append((rank_val, dp_val, sent_val, w_val))
        entries.sort(key=lambda item: (item[0], item[1]))
        for pos, (rank_val, dp_val, sent_val, w_val) in enumerate(entries):
            tp_arr[pos, item_idx] = rank_val
            dp_arr[pos, item_idx] = dp_val
            sent_arr[pos, item_idx] = sent_val
            weight_arr[pos, item_idx] = w_val
    return OwnerRouteTable(
        tp_rank=jnp.asarray(tp_arr),
        dp_pos=jnp.asarray(dp_arr),
        sent=jnp.asarray(sent_arr),
        weight=jnp.asarray(weight_arr),
    )


def _sample_owner_tail_routing(
    case: _OwnerTailCase,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample routing expert IDs, weights, and owner-order permutations.

    Args:
        case: Mesh and workload dimensions.
        rng: NumPy random generator.

    Returns:
        Tuple ``(ids, weights, owner_orders)`` each ``[dp, tokens, topk]``.
    """
    members = case.dp_size * case.tp_size
    experts_per_rank = case.num_experts // members
    ids = np.zeros((case.dp_size, case.tokens_per_engine, case.topk), dtype=np.int32)
    weights = np.zeros(
        (case.dp_size, case.tokens_per_engine, case.topk), dtype=ml_dtypes.bfloat16
    )
    owner_orders = np.zeros_like(ids)
    for eng in range(case.dp_size):
        for tok in range(case.tokens_per_engine):
            chosen = (
                np.arange(case.topk, dtype=np.int32) % experts_per_rank
                if case.zero_route_other_ranks
                else rng.choice(case.num_experts, size=case.topk, replace=False).astype(
                    np.int32
                )
            )
            ids[eng, tok] = chosen
            raw_w = rng.uniform(0.05, 0.4, size=case.topk).astype(np.float32)
            weights[eng, tok] = (raw_w / raw_w.sum()).astype(ml_dtypes.bfloat16)
            route_keys = sorted(
                (
                    (
                        (
                            (int(chosen[k_idx]) // experts_per_rank)
                            % case.tp_size
                            * case.dp_size
                            + (int(chosen[k_idx]) // experts_per_rank) // case.tp_size
                        )
                        * experts_per_rank
                        + (int(chosen[k_idx]) % experts_per_rank),
                        k_idx,
                    ),
                    k_idx,
                )
                for k_idx in range(case.topk)
            )
            for pos, (_, k_idx) in enumerate(route_keys):
                owner_orders[eng, tok, k_idx] = pos
    return ids, weights, owner_orders


def _pack_per_rank_routes(
    case: _OwnerTailCase,
    x_engines: np.ndarray,
    ids: np.ndarray,
    owner_orders: np.ndarray,
    tokens_per_tp_rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pack routed activations and destination tables per serving rank.

    Args:
        case: Mesh and workload dimensions.
        x_engines: Engine activations ``[dp, tokens, hidden]``.
        ids: Expert IDs ``[dp, tokens, topk]``.
        owner_orders: Owner-order positions ``[dp, tokens, topk]``.
        tokens_per_tp_rank: Owned tokens per TP rank.

    Returns:
        Tuple ``(lhs, group_sizes, dest_member, dest_row, expected_recv, max_m)``.
    """
    members = case.dp_size * case.tp_size
    experts_per_rank = case.num_experts // members
    hidden_size = x_engines.shape[-1]
    per_rank_routes: list[list[tuple[int, int, int, int, int]]] = [
        [] for _ in range(members)
    ]
    for eng in range(case.dp_size):
        for tok in range(case.tokens_per_engine):
            owner_member = eng * case.tp_size + (tok // tokens_per_tp_rank)
            local_tok = tok % tokens_per_tp_rank
            for k_idx in range(case.topk):
                exp_id = int(ids[eng, tok, k_idx])
                serving_rank = exp_id // experts_per_rank
                dest_r = (
                    int(owner_orders[eng, tok, k_idx]) * tokens_per_tp_rank + local_tok
                )
                per_rank_routes[serving_rank].append(
                    (exp_id % experts_per_rank, eng, tok, owner_member, dest_r)
                )
    max_m = max((len(items) for items in per_rank_routes), default=1)
    max_m = max(1, max_m)
    lhs = np.zeros((members, max_m, hidden_size), dtype=ml_dtypes.bfloat16)
    group_sizes = np.zeros((members, experts_per_rank), dtype=np.int32)
    dest_member = np.zeros((members, max_m), dtype=np.int32)
    dest_row = np.zeros((members, max_m), dtype=np.int32)
    expected_recv = np.zeros((members, 1), dtype=np.int32)
    for rank_id in range(members):
        for row_idx, (local_exp, eng, tok, owner_m, d_row) in enumerate(
            sorted(per_rank_routes[rank_id])
        ):
            lhs[rank_id, row_idx] = x_engines[eng, tok]
            group_sizes[rank_id, local_exp] += 1
            dest_member[rank_id, row_idx] = owner_m
            dest_row[rank_id, row_idx] = d_row
            if owner_m != rank_id:
                expected_recv[owner_m, 0] += 1
    return lhs, group_sizes, dest_member, dest_row, expected_recv, max_m


def _pack_owner_tables(
    case: _OwnerTailCase,
    ids: np.ndarray,
    weights: np.ndarray,
    owner_orders: np.ndarray,
    tokens_per_tp_rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack per-rank owner-tail route tables ``(tp_rank, dp_pos, sent, weight)``.

    Args:
        case: Mesh and workload dimensions.
        ids: Expert IDs ``[dp, tokens, topk]``.
        weights: Routing weights ``[dp, tokens, topk]``.
        owner_orders: Owner-order positions ``[dp, tokens, topk]``.
        tokens_per_tp_rank: Owned tokens per TP rank.

    Returns:
        Tuple ``(tp_rank, dp_pos, sent, weight)`` each
        ``[members, topk, tokens_per_tp_rank]``.
    """
    members = case.dp_size * case.tp_size
    experts_per_rank = case.num_experts // members
    tp_rank = np.full(
        (members, case.topk, tokens_per_tp_rank), case.tp_size, dtype=np.int32
    )
    dp_pos = np.zeros((members, case.topk, tokens_per_tp_rank), dtype=np.int32)
    sent = np.zeros((members, case.topk, tokens_per_tp_rank), dtype=np.int32)
    weight_out = np.zeros((members, case.topk, tokens_per_tp_rank), dtype=np.float32)
    for eng in range(case.dp_size):
        for tp_idx in range(case.tp_size):
            rank_id = eng * case.tp_size + tp_idx
            for local_tok in range(tokens_per_tp_rank):
                tok = tp_idx * tokens_per_tp_rank + local_tok
                if tok >= case.tokens_per_engine:
                    continue
                for k_idx in range(case.topk):
                    pos = int(owner_orders[eng, tok, k_idx])
                    serving_rank = int(ids[eng, tok, k_idx]) // experts_per_rank
                    tp_rank[rank_id, pos, local_tok] = serving_rank % case.tp_size
                    dp_pos[rank_id, pos, local_tok] = serving_rank // case.tp_size
                    sent[rank_id, pos, local_tok] = 1
                    weight_out[rank_id, pos, local_tok] = float(
                        weights[eng, tok, k_idx]
                    )
    return tp_rank, dp_pos, sent, weight_out


def _build_owner_tail_host_data(
    case: _OwnerTailCase,
    hidden_size: int,
    seed: int = 11,
) -> _OwnerTailHostData:
    """Build per-rank inputs and routing tables for one owner-tail test case.

    Args:
        case: Mesh and workload dimensions.
        hidden_size: Model hidden dimension.
        seed: Random seed.

    Returns:
        Populated ``_OwnerTailHostData`` across all ``dp_size * tp_size`` ranks.
    """
    rng = np.random.default_rng(seed)
    members = case.dp_size * case.tp_size
    tokens_per_tp_rank = (case.tokens_per_engine + case.tp_size - 1) // case.tp_size
    x_engines = (
        rng.standard_normal((case.dp_size, case.tokens_per_engine, hidden_size)) * 0.25
    ).astype(ml_dtypes.bfloat16)
    ids, weights, owner_orders = _sample_owner_tail_routing(case, rng)
    lhs, group_sizes, dest_member, dest_row, expected_recv, max_m = (
        _pack_per_rank_routes(case, x_engines, ids, owner_orders, tokens_per_tp_rank)
    )
    tp_rank, dp_pos, sent, weight_out = _pack_owner_tables(
        case, ids, weights, owner_orders, tokens_per_tp_rank
    )
    extra_rows = extra_member = extra_row = extra_counts = None
    if case.with_shared:
        padded_tokens = case.tp_size * tokens_per_tp_rank
        shared = (
            rng.standard_normal(
                (case.dp_size, case.tp_size, padded_tokens, hidden_size)
            )
            * 0.125
        ).astype(ml_dtypes.bfloat16)
        extra_rows = shared.reshape(
            members,
            padded_tokens,
            SCATTER_ROW_SUBLANES,
            hidden_size // SCATTER_ROW_SUBLANES,
        )
        tok_idx = np.arange(padded_tokens, dtype=np.int32)
        eng_idx = np.arange(members, dtype=np.int32) // case.tp_size
        tp_id = np.arange(members, dtype=np.int32) % case.tp_size
        extra_member = (
            eng_idx[:, None] * case.tp_size + tok_idx // tokens_per_tp_rank
        ).astype(np.int32)
        extra_row = (
            tp_id[:, None] * tokens_per_tp_rank + tok_idx % tokens_per_tp_rank
        ).astype(np.int32)
        extra_counts = np.broadcast_to(
            np.array(
                [(case.tp_size - 1) * tokens_per_tp_rank, padded_tokens],
                dtype=np.int32,
            ),
            (members, 2),
        ).copy()
    return _OwnerTailHostData(
        lhs=lhs,
        group_sizes=group_sizes,
        dest_member=dest_member,
        dest_row=dest_row,
        expected_recv=expected_recv,
        extra_rows=extra_rows,
        extra_member=extra_member,
        extra_row=extra_row,
        extra_counts=extra_counts,
        tp_rank=tp_rank,
        dp_pos=dp_pos,
        sent=sent,
        weight=weight_out,
        tokens_per_tp_rank=tokens_per_tp_rank,
        max_m=max_m,
    )


def test_scatter_rows_supported_and_owner_token_sum_on_cpu() -> None:
    """Verify scatter row alignment, member coords, and owner_token_sum on CPU."""
    valid_width = 2048
    wide_width = 4096
    unaligned_width = 1024
    assert scatter_rows_supported(jnp.bfloat16, valid_width)
    assert scatter_rows_supported(jnp.bfloat16, wide_width)
    assert not scatter_rows_supported(jnp.bfloat16, unaligned_width)
    assert not scatter_rows_supported(jnp.bfloat16, 0)
    assert not scatter_rows_supported(jnp.float32, valid_width)

    expected_dp_1d = 3
    expected_tp_2d = 2
    coords_1d = member_device(jnp.int32(expected_dp_1d), ("dp",), (4,))
    assert int(coords_1d["dp"]) == expected_dp_1d
    coords_2d = member_device(jnp.int32(6), ("dp", "tp"), (2, 4))
    assert int(coords_2d["dp"]) == 1
    assert int(coords_2d["tp"]) == expected_tp_2d

    num_items = 5
    topk = 4
    tp_size = 4
    dp_size = 2
    row_shape = (4, 8)
    routes = _make_owner_route_fixture(num_items, topk, tp_size, dp_size)
    rng = np.random.default_rng(21)
    route_rows = (rng.standard_normal((topk, num_items, *row_shape)) * 0.5).astype(
        ml_dtypes.bfloat16
    )
    shared_rows = (rng.standard_normal((tp_size, num_items, *row_shape)) * 0.25).astype(
        ml_dtypes.bfloat16
    )
    route_jnp = jnp.asarray(route_rows)
    shared_jnp = jnp.asarray(shared_rows)
    spec = OwnerTokenSumSpec(
        topk=topk, tp_size=tp_size, dtype=jnp.bfloat16, row_shape=row_shape
    )
    for use_shared in (False, True):
        expected = _reference_owner_token_sum_np(
            routes, route_rows, shared_rows if use_shared else None, tp_size
        )
        for item_idx in range(num_items):
            actual = owner_token_sum(
                routes,
                item_idx,
                functools.partial(
                    lambda arr, idx, route_pos: arr[route_pos, idx], route_jnp, item_idx
                ),
                (
                    functools.partial(
                        lambda arr, idx, rank_pos: arr[rank_pos, idx],
                        shared_jnp,
                        item_idx,
                    )
                    if use_shared
                    else None
                ),
                spec,
            )
            np.testing.assert_array_equal(
                np.asarray(actual, dtype=np.float32), expected[item_idx]
            )

    # Negative tp_rank must be excluded identically with and without read_shared.
    neg_routes = OwnerRouteTable(
        tp_rank=jnp.array([[-1], [4]], dtype=jnp.int32),
        dp_pos=jnp.array([[0], [0]], dtype=jnp.int32),
        sent=jnp.array([[1], [0]], dtype=jnp.int32),
        weight=jnp.array([[0.5], [0.0]], dtype=jnp.float32),
    )
    neg_rows = jnp.ones((2, 2, 4), dtype=jnp.bfloat16)
    neg_spec = OwnerTokenSumSpec(
        topk=2, tp_size=4, dtype=jnp.bfloat16, row_shape=(2, 4)
    )
    out_without_shared = owner_token_sum(
        neg_routes, 0, lambda pos: neg_rows[pos], None, neg_spec
    )
    out_with_zero_shared = owner_token_sum(
        neg_routes,
        0,
        lambda pos: neg_rows[pos],
        lambda _tp: jnp.zeros((2, 4), dtype=jnp.bfloat16),
        neg_spec,
    )
    np.testing.assert_array_equal(
        np.asarray(out_without_shared, dtype=np.float32),
        np.zeros((2, 4), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(out_with_zero_shared, dtype=np.float32),
        np.zeros((2, 4), dtype=np.float32),
    )


@pytest.mark.parametrize("device_kind", _ALL_TPU_KINDS)
def test_mlp_scatter_supported_positive_and_boundaries_on_cpu(
    device_kind: str,
) -> None:
    """Verify positive admission, duplicate-axis guard, and tight VMEM boundaries."""
    valid_width = 2048
    tp_size = 4
    shape = _MlpShape(
        num_groups=4, size_k=valid_width, size_inter=512, size_n=valid_width
    )
    lhs_spec = jax.ShapeDtypeStruct((32, valid_width), jnp.bfloat16)
    weights_spec = _make_mlp_weight_specs(shape)
    sizes_spec = jax.ShapeDtypeStruct((4,), jnp.int32)
    base_opts = ScatterOptions(
        num_recv_rows=16,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
    )
    tail_opts = ScatterOptions(
        num_recv_rows=16,
        num_extra_recv_rows=4 * tp_size,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
        tail_topk=4,
        tail_extra_rows_per_token=tp_size,
    )
    with use_abstract_mesh(_tpu_mesh(device_kind)):
        assert mlp_scatter_supported(lhs_spec, weights_spec, sizes_spec, base_opts)
        assert mlp_scatter_supported(lhs_spec, weights_spec, sizes_spec, tail_opts)

        # Duplicate mesh axis names must be rejected fail-closed.
        dup_axes_opts = ScatterOptions(
            num_recv_rows=16,
            axes=("dp", "dp"),
            axis_sizes=(2, 2),
            mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
        )
        assert not mlp_scatter_supported(
            lhs_spec, weights_spec, sizes_spec, dup_axes_opts
        )

        # Tight VMEM boundary: exact required bytes passes; 1 byte less rejects.
        plan = _make_scatter_launch_plan(
            lhs_spec,
            weights_spec,
            sizes_spec,
            jax.ShapeDtypeStruct((1,), jnp.int32),
            tail_opts,
        )
        assert plan is not None
        assert weights_spec.w1_scale is not None
        assert weights_spec.w2_scale is not None
        tpu_info = pltpu.get_tpu_info()
        required = _mlp_vmem_bytes(
            plan.cfgs,
            weights_spec.w1_scale.shape[1],
            weights_spec.w2_scale.shape[1],
            scale_sublane_tiling=tpu_info.get_sublane_tiling(jnp.float32),
            stage_rows=plan.stage_rows,
        )
        exact_opts = ScatterOptions(
            num_recv_rows=16,
            num_extra_recv_rows=4 * tp_size,
            axes=("dp", "tp"),
            axis_sizes=(2, tp_size),
            mlp=MlpOptions(
                fuse_act="silu",
                vmem_limit_bytes=required,
                maybe_quantize_lhs=False,
            ),
            tail_topk=4,
            tail_extra_rows_per_token=tp_size,
        )
        under_opts = ScatterOptions(
            num_recv_rows=16,
            num_extra_recv_rows=4 * tp_size,
            axes=("dp", "tp"),
            axis_sizes=(2, tp_size),
            mlp=MlpOptions(
                fuse_act="silu",
                vmem_limit_bytes=required - 1,
                maybe_quantize_lhs=False,
            ),
            tail_topk=4,
            tail_extra_rows_per_token=tp_size,
        )
        assert mlp_scatter_supported(lhs_spec, weights_spec, sizes_spec, exact_opts)
        assert not mlp_scatter_supported(lhs_spec, weights_spec, sizes_spec, under_opts)

        # Invalid static option rejections.
        bad_opts = (
            ScatterOptions(
                num_recv_rows=16,
                axes=("dp",),
                axis_sizes=(2,),
                mlp=MlpOptions(fuse_act="silu", down_parts=2),
            ),
            ScatterOptions(
                num_recv_rows=16,
                axes=("dp",),
                axis_sizes=(2,),
                mlp=MlpOptions(fuse_act="silu"),
                collective_id=-1,
            ),
            ScatterOptions(
                num_recv_rows=16,
                axes=("dp", "tp"),
                axis_sizes=(2, tp_size),
                mlp=MlpOptions(fuse_act="silu"),
                tail_topk=0,
            ),
            ScatterOptions(
                num_recv_rows=16,
                axes=("dp", "tp"),
                axis_sizes=(2, tp_size),
                mlp=MlpOptions(fuse_act="silu"),
                tail_extra_rows_per_token=tp_size,
            ),
            ScatterOptions(
                num_recv_rows=16,
                axes=("ep",),
                axis_sizes=(8,),
                mlp=MlpOptions(fuse_act="silu"),
                tail_topk=4,
            ),
            ScatterOptions(
                num_recv_rows=10,
                axes=("dp", "tp"),
                axis_sizes=(2, tp_size),
                mlp=MlpOptions(fuse_act="silu"),
                tail_topk=4,
            ),
            ScatterOptions(
                num_recv_rows=16,
                num_extra_recv_rows=0,
                axes=("dp", "tp"),
                axis_sizes=(2, tp_size),
                mlp=MlpOptions(fuse_act="silu"),
                tail_topk=4,
                tail_extra_rows_per_token=tp_size,
            ),
            ScatterOptions(
                num_recv_rows=16,
                num_extra_recv_rows=16,
                axes=("dp", "tp"),
                axis_sizes=(2, tp_size),
                mlp=MlpOptions(fuse_act="silu"),
                tail_topk=4,
                tail_extra_rows_per_token=0,
            ),
        )
        for bad_opt in bad_opts:
            assert not mlp_scatter_supported(
                lhs_spec, weights_spec, sizes_spec, bad_opt
            )
        empty_lhs_spec = jax.ShapeDtypeStruct((0, valid_width), jnp.bfloat16)
        assert not mlp_scatter_supported(
            empty_lhs_spec, weights_spec, sizes_spec, base_opts
        )


@pytest.mark.parametrize("tokens_per_tp_rank", [16, 256, 1024, 4096])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_build_scatter_scratch_spec_tail_recv_sems_o1_on_cpu(
    tokens_per_tp_rank: int,
    tp_size: int,
) -> None:
    """Verify TP=4 allocates exactly 2 tail_recv_sems (O(1)) for any token block."""
    hidden_size = 2048
    topk = 8
    shape = _MlpShape(
        num_groups=4, size_k=hidden_size, size_inter=512, size_n=hidden_size
    )
    lhs_spec = jax.ShapeDtypeStruct((32, hidden_size), jnp.bfloat16)
    weights_spec = _make_mlp_weight_specs(shape)
    sizes_spec = jax.ShapeDtypeStruct((4,), jnp.int32)
    options = ScatterOptions(
        num_recv_rows=topk * tokens_per_tp_rank,
        num_extra_recv_rows=tp_size * tokens_per_tp_rank,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=MlpOptions(fuse_act="silu", tile_rows=16, maybe_quantize_lhs=False),
        tail_topk=topk,
        tail_extra_rows_per_token=tp_size,
    )
    with use_abstract_mesh(_tpu_mesh("TPU7x")):
        plan = _make_scatter_launch_plan(
            lhs_spec,
            weights_spec,
            sizes_spec,
            jax.ShapeDtypeStruct((1,), jnp.int32),
            options,
        )
        assert plan is not None
        dummy_inputs = ScatterInputs(
            lhs=jnp.zeros((32, hidden_size), dtype=jnp.bfloat16),
            group_sizes=jnp.zeros((4,), dtype=jnp.int32),
            group_offset=jnp.zeros((1,), dtype=jnp.int32),
            targets=ScatterTargets(
                dest_member=jnp.zeros((32,), dtype=jnp.int32),
                dest_row=jnp.zeros((32,), dtype=jnp.int32),
                member_id=jnp.zeros((1,), dtype=jnp.int32),
                expected_recv=jnp.zeros((1,), dtype=jnp.int32),
            ),
            tail=OwnerTailInputs(
                routes=OwnerRouteTable(
                    tp_rank=jnp.zeros((topk, tokens_per_tp_rank), dtype=jnp.int32),
                    dp_pos=jnp.zeros((topk, tokens_per_tp_rank), dtype=jnp.int32),
                    sent=jnp.zeros((topk, tokens_per_tp_rank), dtype=jnp.int32),
                    weight=jnp.zeros((topk, tokens_per_tp_rank), dtype=jnp.float32),
                ),
                fits=jnp.ones((1,), dtype=jnp.int32),
            ),
        )
        scratch = _build_scatter_scratch_spec(
            plan, weights_spec, dummy_inputs, jnp.bfloat16
        )
    assert scratch.tail_recv_sems is not None
    tp_pair_size = 4
    expected_sems = 2 if tp_size == tp_pair_size else 1
    assert scratch.tail_recv_sems.shape == (expected_sems,)


def test_gmm_v2_mlp_scatter_rejects_empty_and_invalid_inputs_on_cpu() -> None:
    """Verify gmm_v2_mlp_scatter fails closed on empty/non-2D lhs and empty extra."""
    hidden_size = 2048
    inter_size = 512
    num_groups = 4
    size_m = 16
    shape = _MlpShape(
        num_groups=num_groups,
        size_k=hidden_size,
        size_inter=inter_size,
        size_n=hidden_size,
    )
    weights = _make_block_scaled_mlp_weights(shape, seed=61)
    options = ScatterOptions(
        num_recv_rows=size_m,
        num_extra_recv_rows=4,
        axes=("dp", "tp"),
        axis_sizes=(2, 4),
        mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
    )

    with use_abstract_mesh(_tpu_mesh("TPU7x")):
        # Empty lhs must raise ValueError (not ZeroDivisionError).
        empty_lhs_inputs = ScatterInputs(
            lhs=jnp.zeros((0, hidden_size), dtype=jnp.bfloat16),
            group_sizes=jnp.zeros((num_groups,), dtype=jnp.int32),
            group_offset=jnp.zeros((1,), dtype=jnp.int32),
            targets=ScatterTargets(
                dest_member=jnp.zeros((0,), dtype=jnp.int32),
                dest_row=jnp.zeros((0,), dtype=jnp.int32),
                member_id=jnp.zeros((1,), dtype=jnp.int32),
                expected_recv=jnp.zeros((1,), dtype=jnp.int32),
            ),
        )
        with pytest.raises(ValueError, match="empty activations"):
            gmm_v2_mlp_scatter(empty_lhs_inputs, weights, options=options)

        # Non-2D lhs must raise ValueError.
        non_2d_inputs = ScatterInputs(
            lhs=jnp.zeros((4,), dtype=jnp.bfloat16),
            group_sizes=jnp.zeros((num_groups,), dtype=jnp.int32),
            group_offset=jnp.zeros((1,), dtype=jnp.int32),
            targets=ScatterTargets(
                dest_member=jnp.zeros((4,), dtype=jnp.int32),
                dest_row=jnp.arange(4, dtype=jnp.int32),
                member_id=jnp.zeros((1,), dtype=jnp.int32),
                expected_recv=jnp.zeros((1,), dtype=jnp.int32),
            ),
        )
        with pytest.raises(ValueError, match="2-D lhs"):
            gmm_v2_mlp_scatter(non_2d_inputs, weights, options=options)

        # Empty extra.rows must raise ValueError.
        empty_extra = ScatterExtraInputs(
            rows=jnp.zeros(
                (0, SCATTER_ROW_SUBLANES, hidden_size // SCATTER_ROW_SUBLANES),
                dtype=jnp.bfloat16,
            ),
            dest_member=jnp.zeros((0,), dtype=jnp.int32),
            dest_row=jnp.zeros((0,), dtype=jnp.int32),
            expected_counts=jnp.zeros((2,), dtype=jnp.int32),
        )
        extra_inputs = ScatterInputs(
            lhs=jnp.zeros((size_m, hidden_size), dtype=jnp.bfloat16),
            group_sizes=jnp.array([4, 4, 4, 4], dtype=jnp.int32),
            group_offset=jnp.zeros((1,), dtype=jnp.int32),
            targets=ScatterTargets(
                dest_member=jnp.zeros((size_m,), dtype=jnp.int32),
                dest_row=jnp.arange(size_m, dtype=jnp.int32),
                member_id=jnp.zeros((1,), dtype=jnp.int32),
                expected_recv=jnp.zeros((1,), dtype=jnp.int32),
            ),
            extra=empty_extra,
        )
        with pytest.raises(ValueError, match="positive leading row count"):
            gmm_v2_mlp_scatter(extra_inputs, weights, options=options)


@pytest.mark.tpu_test
@pytest.mark.parametrize("with_shared", [False, True])
def test_owner_token_sum_in_pallas_matches_reference(*, with_shared: bool) -> None:
    """Verify owner_token_sum inside a real Pallas TPU kernel matches NumPy.

    Args:
        with_shared: Whether to fuse TP shared-expert partials per rank.
    """
    _require_tpu()
    num_items = 6
    topk = 4
    tp_size = 4
    dp_size = 2
    row_shape = (SCATTER_ROW_SUBLANES, 128)
    routes = _make_owner_route_fixture(num_items, topk, tp_size, dp_size)
    rng = np.random.default_rng(33 + int(with_shared))
    route_rows = (rng.standard_normal((topk, num_items, *row_shape)) * 0.5).astype(
        ml_dtypes.bfloat16
    )
    shared_rows = (rng.standard_normal((tp_size, num_items, *row_shape)) * 0.25).astype(
        ml_dtypes.bfloat16
    )
    expected = _reference_owner_token_sum_np(
        routes, route_rows, shared_rows if with_shared else None, tp_size
    ).astype(ml_dtypes.bfloat16)
    spec = OwnerTokenSumSpec(
        topk=topk, tp_size=tp_size, dtype=jnp.bfloat16, row_shape=row_shape
    )

    def _sum_kernel(
        route_refs: OwnerRouteTable,
        rows_ref: jax.Array,
        shared_ref: jax.Array | None,
        out_ref: jax.Array,
    ) -> None:
        """Sum each owned token via ``owner_token_sum`` inside Pallas."""
        for item_idx in range(num_items):
            read_row = functools.partial(
                lambda ref, idx, route_pos: ref[route_pos, idx], rows_ref, item_idx
            )
            read_shared = (
                None
                if shared_ref is None
                else functools.partial(
                    lambda ref, idx, rank_pos: ref[rank_pos, idx], shared_ref, item_idx
                )
            )
            total = owner_token_sum(route_refs, item_idx, read_row, read_shared, spec)
            out_ref[item_idx] = total.astype(out_ref.dtype)

    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    in_specs = [vmem_spec, vmem_spec if with_shared else None]
    actual = pl.pallas_call(
        _sum_kernel,
        out_shape=jax.ShapeDtypeStruct((num_items, *row_shape), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=vmem_spec,
        ),
    )(
        routes,
        jnp.asarray(route_rows),
        jnp.asarray(shared_rows) if with_shared else None,
    )
    assert np.abs(expected.astype(np.float32)).max() > 0
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint16), expected.view(np.uint16)
    )


class _TwoRankScatterCase(NamedTuple):
    """Workload vector for two-rank ``gmm_v2_mlp_scatter`` parity tests."""

    size_m: int
    group_sizes: tuple[int, ...]
    zero_rank1: bool = False


@pytest.mark.multichip
@pytest.mark.parametrize(
    "case",
    [
        _TwoRankScatterCase(1, (1, 0, 0), zero_rank1=False),
        _TwoRankScatterCase(32, (11, 9, 12), zero_rank1=False),
        _TwoRankScatterCase(65, (25, 0, 40), zero_rank1=False),
        _TwoRankScatterCase(32, (10, 12, 10), zero_rank1=True),
    ],
    ids=["m1", "m32_unaligned_experts", "m65_cross_tile", "zero_route_rank1"],
)
def test_gmm_v2_mlp_scatter_two_rank_matches_two_call_reference(
    case: _TwoRankScatterCase,
) -> None:
    """Verify 2-rank gmm_v2_mlp_scatter remote and local DMA rows match gmm_v2.

    Args:
        case: Row count, per-expert counts, and zero-route rank flag.
    """
    devices = _require_tpu_devices(2)
    size_m = case.size_m
    hidden_size = 2048
    inter_size = 512
    num_groups = len(case.group_sizes)
    mesh = Mesh(np.asarray(devices), ("ep",))
    shape = _MlpShape(
        num_groups=num_groups,
        size_k=hidden_size,
        size_inter=inter_size,
        size_n=hidden_size,
    )
    w_r0 = _make_block_scaled_mlp_weights(shape, seed=41)
    w_r1 = _make_block_scaled_mlp_weights(shape, seed=42)
    stacked_weights = jax.tree_util.tree_map(
        lambda a, b: jnp.stack([a, b], axis=0), w_r0, w_r1
    )
    lhs_r0 = jax.random.uniform(
        jax.random.key(51), (size_m, hidden_size), jnp.bfloat16, -1.0, 1.0
    )
    lhs_r1 = jax.random.uniform(
        jax.random.key(52), (size_m, hidden_size), jnp.bfloat16, -1.0, 1.0
    )
    sizes_r0 = jnp.asarray(case.group_sizes, dtype=jnp.int32)
    sizes_r1 = (
        jnp.zeros((num_groups,), dtype=jnp.int32)
        if case.zero_rank1
        else jnp.asarray(case.group_sizes[::-1], dtype=jnp.int32)
    )
    dest_m0 = jnp.arange(size_m, dtype=jnp.int32) % 2
    dest_m1 = (jnp.arange(size_m, dtype=jnp.int32) + 1) % 2
    dest_r0 = jnp.arange(size_m, dtype=jnp.int32)
    dest_r1 = jnp.arange(size_m, dtype=jnp.int32) + size_m
    exp_r0 = int(jnp.sum(dest_m1 == 0)) if not case.zero_rank1 else 0
    exp_r1 = int(jnp.sum(dest_m0 == 1))
    num_recv_rows = 2 * size_m

    options = ScatterOptions(
        num_recv_rows=num_recv_rows,
        axes=("ep",),
        axis_sizes=(2,),
        mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
        collective_id=SCATTER_FULL_COLLECTIVE_ID,
    )

    def _run_shard(
        shard_bundle: tuple[jax.Array, ...],
        weights_s: MlpWeights,
    ) -> jax.Array:
        """Execute ``gmm_v2_mlp_scatter`` on one shard inside ``shard_map``."""
        lhs_s, sizes_s, dest_m_s, dest_r_s, me_s, exp_s = (
            arr[0] for arr in shard_bundle
        )
        unbatched_w = jax.tree_util.tree_map(lambda arr: arr[0], weights_s)
        inputs = ScatterInputs(
            lhs=lhs_s,
            group_sizes=sizes_s,
            group_offset=jnp.zeros((1,), dtype=jnp.int32),
            targets=ScatterTargets(
                dest_member=dest_m_s,
                dest_row=dest_r_s,
                member_id=me_s,
                expected_recv=exp_s,
            ),
        )
        out = gmm_v2_mlp_scatter(inputs, unbatched_w, options=options)
        assert isinstance(out, jax.Array)
        return out[None]

    spec = P("ep")
    actual = jax.jit(
        jax.shard_map(
            _run_shard,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=spec,
            check_vma=False,
        )
    )(
        (
            jnp.stack([lhs_r0, lhs_r1]),
            jnp.stack([sizes_r0, sizes_r1]),
            jnp.stack([dest_m0, dest_m1]),
            jnp.stack([dest_r0, dest_r1]),
            jnp.asarray([[0], [1]], dtype=jnp.int32),
            jnp.asarray([[exp_r0], [exp_r1]], dtype=jnp.int32),
        ),
        stacked_weights,
    )
    actual_2d = np.asarray(actual).reshape(2, num_recv_rows, hidden_size)

    ref_r0 = np.asarray(
        _two_call_gmm_v2_mlp(lhs_r0, w_r0, sizes_r0, jnp.zeros((1,), dtype=jnp.int32))
    )
    ref_r1 = np.asarray(
        _two_call_gmm_v2_mlp(lhs_r1, w_r1, sizes_r1, jnp.zeros((1,), dtype=jnp.int32))
    )
    assert np.abs(ref_r0.astype(np.float32)).max() > 0
    for row_idx in range(size_m):
        target_rank = int(dest_m0[row_idx])
        target_row = int(dest_r0[row_idx])
        np.testing.assert_array_equal(
            actual_2d[target_rank, target_row].view(np.uint16),
            ref_r0[row_idx].view(np.uint16),
        )
    if not case.zero_rank1:
        for row_idx in range(size_m):
            target_rank = int(dest_m1[row_idx])
            target_row = int(dest_r1[row_idx])
            np.testing.assert_array_equal(
                actual_2d[target_rank, target_row].view(np.uint16),
                ref_r1[row_idx].view(np.uint16),
            )


@pytest.mark.multichip
@pytest.mark.tpu_test
def test_gmm_v2_mlp_scatter_with_extra_no_tail_returns_both_buffers() -> None:
    """Verify gmm_v2_mlp_scatter with extra and no tail returns (recv, extra_recv)."""
    devices = _require_tpu_devices(2)
    size_m = 16
    num_extra = 4
    hidden_size = 2048
    inter_size = 512
    num_groups = 3
    row_lanes = hidden_size // SCATTER_ROW_SUBLANES
    mesh = Mesh(np.asarray(devices), ("ep",))
    shape = _MlpShape(
        num_groups=num_groups,
        size_k=hidden_size,
        size_inter=inter_size,
        size_n=hidden_size,
    )
    w_r0 = _make_block_scaled_mlp_weights(shape, seed=81)
    w_r1 = _make_block_scaled_mlp_weights(shape, seed=82)
    stacked_weights = jax.tree_util.tree_map(
        lambda a, b: jnp.stack([a, b], axis=0), w_r0, w_r1
    )
    lhs_all = jax.random.uniform(
        jax.random.key(83), (2, size_m, hidden_size), jnp.bfloat16, -1.0, 1.0
    )
    sizes_all = jnp.array([[5, 6, 5], [4, 7, 5]], dtype=jnp.int32)
    dest_m_all = jnp.stack(
        [
            jnp.arange(size_m, dtype=jnp.int32) % 2,
            (jnp.arange(size_m, dtype=jnp.int32) + 1) % 2,
        ]
    )
    dest_r_all = jnp.stack(
        [
            jnp.arange(size_m, dtype=jnp.int32),
            jnp.arange(size_m, dtype=jnp.int32) + size_m,
        ]
    )
    exp_recv = jnp.array(
        [[int(jnp.sum(dest_m_all[1] == 0))], [int(jnp.sum(dest_m_all[0] == 1))]],
        dtype=jnp.int32,
    )
    extra_rows_all = jax.random.uniform(
        jax.random.key(84),
        (2, num_extra, SCATTER_ROW_SUBLANES, row_lanes),
        jnp.bfloat16,
        -1.0,
        1.0,
    )
    extra_m_all = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=jnp.int32)
    extra_r_all = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    extra_counts_all = jnp.array([[2, num_extra], [2, num_extra]], dtype=jnp.int32)
    num_recv_rows = 2 * size_m
    num_extra_recv_rows = 2 * num_extra
    options = ScatterOptions(
        num_recv_rows=num_recv_rows,
        num_extra_recv_rows=num_extra_recv_rows,
        axes=("ep",),
        axis_sizes=(2,),
        mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
        collective_id=SCATTER_FULL_COLLECTIVE_ID,
    )

    def _run_extra_shard(
        shard_bundle: tuple[jax.Array, ...],
        extra_s: ScatterExtraInputs,
        weights_s: MlpWeights,
    ) -> tuple[jax.Array, jax.Array]:
        """Run ``gmm_v2_mlp_scatter`` with extra rows and no tail on one shard."""
        lhs_s, sizes_s, dest_m_s, dest_r_s, me_s, exp_s = (
            arr[0] for arr in shard_bundle
        )
        unbatched_extra = jax.tree_util.tree_map(lambda arr: arr[0], extra_s)
        unbatched_w = jax.tree_util.tree_map(lambda arr: arr[0], weights_s)
        inputs = ScatterInputs(
            lhs=lhs_s,
            group_sizes=sizes_s,
            group_offset=jnp.zeros((1,), dtype=jnp.int32),
            targets=ScatterTargets(
                dest_member=dest_m_s,
                dest_row=dest_r_s,
                member_id=me_s,
                expected_recv=exp_s,
            ),
            extra=unbatched_extra,
        )
        result = gmm_v2_mlp_scatter(inputs, unbatched_w, options=options)
        assert isinstance(result, tuple)
        recv_out, extra_out = result
        return recv_out[None], extra_out[None]

    spec = P("ep")
    recv_all, extra_recv_all = jax.jit(
        jax.shard_map(
            _run_extra_shard,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )
    )(
        (
            lhs_all,
            sizes_all,
            dest_m_all,
            dest_r_all,
            jnp.array([[0], [1]], dtype=jnp.int32),
            exp_recv,
        ),
        ScatterExtraInputs(
            rows=extra_rows_all,
            dest_member=extra_m_all,
            dest_row=extra_r_all,
            expected_counts=extra_counts_all,
        ),
        stacked_weights,
    )
    assert recv_all.shape == (2, num_recv_rows, SCATTER_ROW_SUBLANES, row_lanes)
    assert extra_recv_all.shape == (
        2,
        num_extra_recv_rows,
        SCATTER_ROW_SUBLANES,
        row_lanes,
    )
    recv_2d = np.asarray(recv_all).reshape(2, num_recv_rows, hidden_size)
    extra_recv_np = np.asarray(extra_recv_all)
    extra_src_np = np.asarray(extra_rows_all)
    for rank_id, rank_w in enumerate((w_r0, w_r1)):
        ref_r = np.asarray(
            _two_call_gmm_v2_mlp(
                lhs_all[rank_id],
                rank_w,
                sizes_all[rank_id],
                jnp.zeros((1,), dtype=jnp.int32),
            )
        )
        for row_idx in range(size_m):
            target_rank = int(dest_m_all[rank_id, row_idx])
            target_row = int(dest_r_all[rank_id, row_idx])
            np.testing.assert_array_equal(
                recv_2d[target_rank, target_row].view(np.uint16),
                ref_r[row_idx].view(np.uint16),
            )
        for extra_idx in range(num_extra):
            target_rank = int(extra_m_all[rank_id, extra_idx])
            target_row = int(extra_r_all[rank_id, extra_idx])
            np.testing.assert_array_equal(
                extra_recv_np[target_rank, target_row].view(np.uint16),
                extra_src_np[rank_id, extra_idx].view(np.uint16),
            )


def _compute_owner_tail_reference(
    case: _OwnerTailCase,
    data: _OwnerTailHostData,
    per_rank_weights: list[MlpWeights],
    hidden_size: int,
) -> np.ndarray:
    """Compute independent two-call gmm_v2 + NumPy owner-tail reference outputs.

    Args:
        case: Mesh and workload configuration.
        data: Per-rank host inputs and routing tables.
        per_rank_weights: Per-rank block-scaled MLP weights.
        hidden_size: Hidden width.

    Returns:
        Expected outputs ``[dp_size, tp_size * tokens_per_tp_rank, hidden_size]``
        in bfloat16.
    """
    members = case.dp_size * case.tp_size
    tokens_per_tp = data.tokens_per_tp_rank
    recv_ref = np.zeros(
        (members, case.topk * tokens_per_tp, hidden_size), dtype=ml_dtypes.bfloat16
    )
    for rank_id in range(members):
        active_rows = int(data.group_sizes[rank_id].sum())
        if active_rows == 0:
            continue
        expert_out = np.asarray(
            _two_call_gmm_v2_mlp(
                jnp.asarray(data.lhs[rank_id]),
                per_rank_weights[rank_id],
                jnp.asarray(data.group_sizes[rank_id]),
                jnp.zeros((1,), dtype=jnp.int32),
            )
        )
        for row_idx in range(active_rows):
            owner_m = int(data.dest_member[rank_id, row_idx])
            owner_r = int(data.dest_row[rank_id, row_idx])
            recv_ref[owner_m, owner_r] = expert_out[row_idx]

    shared_recv_ref = None
    if (
        case.with_shared
        and data.extra_rows is not None
        and data.extra_member is not None
        and data.extra_row is not None
    ):
        shared_recv_ref = np.zeros(
            (members, case.tp_size * tokens_per_tp, hidden_size),
            dtype=ml_dtypes.bfloat16,
        )
        extra_2d = data.extra_rows.reshape(
            members, case.tp_size * tokens_per_tp, hidden_size
        )
        for rank_id in range(members):
            for idx in range(case.tp_size * tokens_per_tp):
                owner_m = int(data.extra_member[rank_id, idx])
                owner_r = int(data.extra_row[rank_id, idx])
                shared_recv_ref[owner_m, owner_r] = extra_2d[rank_id, idx]

    expected = np.zeros(
        (case.dp_size, case.tp_size * tokens_per_tp, hidden_size),
        dtype=ml_dtypes.bfloat16,
    )
    for eng in range(case.dp_size):
        for tp_idx in range(case.tp_size):
            rank_id = eng * case.tp_size + tp_idx
            rank_routes = OwnerRouteTable(
                tp_rank=jnp.asarray(data.tp_rank[rank_id]),
                dp_pos=jnp.asarray(data.dp_pos[rank_id]),
                sent=jnp.asarray(data.sent[rank_id]),
                weight=jnp.asarray(data.weight[rank_id]),
            )
            route_slice = recv_ref[rank_id].reshape(
                case.topk, tokens_per_tp, hidden_size
            )
            shared_slice = (
                None
                if shared_recv_ref is None
                else shared_recv_ref[rank_id].reshape(
                    case.tp_size, tokens_per_tp, hidden_size
                )
            )
            owned_sum = _reference_owner_token_sum_np(
                rank_routes, route_slice, shared_slice, case.tp_size
            ).astype(ml_dtypes.bfloat16)
            expected[eng, tp_idx * tokens_per_tp : (tp_idx + 1) * tokens_per_tp] = (
                owned_sum
            )
    return expected


_OWNER_TAIL_CASES: tuple[_OwnerTailCase, ...] = (
    _OwnerTailCase(2, 4, 4, 4, 16, with_shared=True),
    _OwnerTailCase(2, 4, 13, 4, 24, with_shared=True),
    _OwnerTailCase(4, 2, 16, 6, 24, with_shared=False),
    _OwnerTailCase(2, 4, 8, 4, 16, with_shared=True, zero_route_other_ranks=True),
    _OwnerTailCase(2, 4, 4, 4, 16, with_shared=True, fits=False),
    _OwnerTailCase(2, 1, 5, 4, 8, with_shared=True),
    _OwnerTailCase(2, 4, 36, 3, 16, with_shared=True),
    _OwnerTailCase(2, 4, 64, 4, 16, with_shared=True),
    _OwnerTailCase(4, 2, 32, 4, 16, with_shared=True),
)


@pytest.mark.multichip
@pytest.mark.parametrize(
    "case",
    _OWNER_TAIL_CASES,
    ids=[
        "dp2_tp4_blk1_shared",
        "dp2_tp4_padded_blk_unaligned_experts",
        "dp4_tp2_cross_tile_no_shared",
        "dp2_tp4_zero_route_ranks",
        "dp2_tp4_fits_zero",
        "dp2_tp1_single_tp",
        "dp2_tp4_tokens36_blk9_chunk4",
        "dp2_tp4_tokens64_blk16_nfull4",
        "dp4_tp2_tokens32_blk16_nfull4",
    ],
)
def test_gmm_v2_mlp_scatter_owner_tail_matches_reference(
    case: _OwnerTailCase,
) -> None:
    """Verify gmm_v2_mlp_scatter + _owner_tail matches independent reference.

    Args:
        case: Mesh and workload configuration covering DP x TP owner-tail paths.
    """
    members = case.dp_size * case.tp_size
    devices = _require_tpu_devices(members)
    hidden_size = 2048
    inter_size = 512
    experts_per_rank = case.num_experts // members
    mesh = Mesh(np.asarray(devices).reshape(case.dp_size, case.tp_size), ("dp", "tp"))
    data = _build_owner_tail_host_data(case, hidden_size)
    tokens_per_tp = data.tokens_per_tp_rank
    shape = _MlpShape(
        num_groups=experts_per_rank,
        size_k=hidden_size,
        size_inter=inter_size,
        size_n=hidden_size,
    )
    per_rank_weights = [
        _make_block_scaled_mlp_weights(shape, seed=100 + idx) for idx in range(members)
    ]
    stacked_weights = jax.tree_util.tree_map(
        lambda *arrs: jnp.stack(arrs, axis=0).reshape(
            case.dp_size, case.tp_size, *arrs[0].shape
        ),
        *per_rank_weights,
    )

    def _reshape_mesh(arr: np.ndarray) -> jax.Array:
        """Reshape a per-member NumPy array onto ``(dp_size, tp_size, ...)``."""
        return jnp.asarray(arr.reshape(case.dp_size, case.tp_size, *arr.shape[1:]))

    options = ScatterOptions(
        num_recv_rows=case.topk * tokens_per_tp,
        num_extra_recv_rows=case.tp_size * tokens_per_tp if case.with_shared else 0,
        axes=("dp", "tp"),
        axis_sizes=(case.dp_size, case.tp_size),
        mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
        collective_id=SCATTER_CAPACITY_COLLECTIVE_ID,
        tail_topk=case.topk,
        tail_extra_rows_per_token=case.tp_size if case.with_shared else 0,
    )
    assert mlp_scatter_supported(
        jax.ShapeDtypeStruct(data.lhs.shape[1:], jnp.bfloat16),
        per_rank_weights[0],
        jax.ShapeDtypeStruct((experts_per_rank,), jnp.int32),
        options,
    )

    def _shard_fn(
        shard_bundle: tuple[jax.Array, ...],
        routes_s: OwnerRouteTable,
        weights_s: MlpWeights,
        extra_s: ScatterExtraInputs | None,
    ) -> jax.Array:
        """Run ``gmm_v2_mlp_scatter`` with owner tail on one mesh shard."""
        lhs_s, sizes_s, dest_m_s, dest_r_s, me_s, exp_s = (
            arr[0, 0] for arr in shard_bundle
        )
        unbatched_w = jax.tree_util.tree_map(lambda arr: arr[0, 0], weights_s)
        unbatched_r = jax.tree_util.tree_map(lambda arr: arr[0, 0], routes_s)
        unbatched_extra = (
            None
            if extra_s is None
            else jax.tree_util.tree_map(lambda arr: arr[0, 0], extra_s)
        )
        inputs = ScatterInputs(
            lhs=lhs_s,
            group_sizes=sizes_s,
            group_offset=jnp.zeros((1,), dtype=jnp.int32),
            targets=ScatterTargets(
                dest_member=dest_m_s,
                dest_row=dest_r_s,
                member_id=me_s,
                expected_recv=exp_s,
            ),
            extra=unbatched_extra,
            tail=OwnerTailInputs(
                routes=unbatched_r,
                fits=jnp.full((1,), int(case.fits), dtype=jnp.int32),
            ),
        )
        out = gmm_v2_mlp_scatter(inputs, unbatched_w, options=options)
        assert isinstance(out, jax.Array)
        return out[None, None]

    routes_mesh = OwnerRouteTable(
        tp_rank=_reshape_mesh(data.tp_rank),
        dp_pos=_reshape_mesh(data.dp_pos),
        sent=_reshape_mesh(data.sent),
        weight=_reshape_mesh(data.weight),
    )
    extra_mesh = (
        ScatterExtraInputs(
            rows=_reshape_mesh(data.extra_rows),
            dest_member=_reshape_mesh(data.extra_member),
            dest_row=_reshape_mesh(data.extra_row),
            expected_counts=_reshape_mesh(data.extra_counts),
        )
        if case.with_shared
        and data.extra_rows is not None
        and data.extra_member is not None
        and data.extra_row is not None
        and data.extra_counts is not None
        else None
    )
    spec = P("dp", "tp")
    actual = jax.jit(
        jax.shard_map(
            _shard_fn,
            mesh=mesh,
            in_specs=(spec, spec, spec, spec if extra_mesh is not None else None),
            out_specs=spec,
            check_vma=False,
        )
    )(
        (
            _reshape_mesh(data.lhs),
            _reshape_mesh(data.group_sizes),
            _reshape_mesh(data.dest_member),
            _reshape_mesh(data.dest_row),
            _reshape_mesh(np.arange(members, dtype=np.int32)[:, None]),
            _reshape_mesh(data.expected_recv),
        ),
        routes_mesh,
        stacked_weights,
        extra_mesh,
    )
    expected_shape = (
        case.dp_size,
        case.tp_size,
        case.tp_size * tokens_per_tp,
        SCATTER_ROW_SUBLANES,
        hidden_size // SCATTER_ROW_SUBLANES,
    )
    assert actual.shape == expected_shape
    if not case.fits:
        # When fits == 0, owner tail skips sums/pushes and tail_out is unspecified.
        return
    actual_2d = np.asarray(actual).reshape(
        case.dp_size, case.tp_size, case.tp_size * tokens_per_tp, hidden_size
    )
    expected = _compute_owner_tail_reference(case, data, per_rank_weights, hidden_size)
    assert np.abs(expected.astype(np.float32)).max() > 0
    for eng in range(case.dp_size):
        for tp_idx in range(case.tp_size):
            np.testing.assert_array_equal(
                actual_2d[eng, tp_idx, : case.tokens_per_engine].view(np.uint16),
                expected[eng, : case.tokens_per_engine].view(np.uint16),
            )


@pytest.mark.tpu_test
def test_mlp_scatter_supported_owner_tail_scratch_budget() -> None:
    """Verify mlp_scatter_supported checks owner-tail VMEM budget like launch."""
    _require_tpu()
    hidden_size = 2048
    inter_size = 512
    num_groups = 4
    size_m = 32
    tp_size = 4
    shape = _MlpShape(
        num_groups=num_groups,
        size_k=hidden_size,
        size_inter=inter_size,
        size_n=hidden_size,
    )
    lhs_spec = jax.ShapeDtypeStruct((size_m, hidden_size), jnp.bfloat16)
    weights_spec = _make_mlp_weight_specs(shape)
    sizes_spec = jax.ShapeDtypeStruct((num_groups,), jnp.int32)

    probe_mlp = MlpOptions(fuse_act="silu", tile_rows=32, maybe_quantize_lhs=False)
    probe_opts = ScatterOptions(
        num_recv_rows=64,
        num_extra_recv_rows=tp_size,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=probe_mlp,
    )
    base_plan = _make_scatter_launch_plan(
        lhs_spec,
        weights_spec,
        sizes_spec,
        jax.ShapeDtypeStruct((1,), jnp.int32),
        probe_opts,
    )
    assert base_plan is not None
    assert weights_spec.w1_scale is not None
    assert weights_spec.w2_scale is not None
    scale_tiling = pltpu.get_tpu_info().get_sublane_tiling(jnp.float32)
    base_vmem = _mlp_vmem_bytes(
        base_plan.cfgs,
        weights_spec.w1_scale.shape[1],
        weights_spec.w2_scale.shape[1],
        scale_sublane_tiling=scale_tiling,
        stage_rows=32,
    )
    oversized_vmem = _mlp_vmem_bytes(
        base_plan.cfgs,
        weights_spec.w1_scale.shape[1],
        weights_spec.w2_scale.shape[1],
        scale_sublane_tiling=scale_tiling,
        stage_rows=69,
    )
    tight_vmem = (base_vmem + oversized_vmem) // 2
    tight_mlp = MlpOptions(
        fuse_act="silu",
        tile_rows=32,
        vmem_limit_bytes=tight_vmem,
        maybe_quantize_lhs=False,
    )
    base_opts = ScatterOptions(
        num_recv_rows=64,
        num_extra_recv_rows=tp_size,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=tight_mlp,
    )
    assert mlp_scatter_supported(lhs_spec, weights_spec, sizes_spec, base_opts)

    valid_tail_opts = ScatterOptions(
        num_recv_rows=8,
        num_extra_recv_rows=2 * tp_size,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=tight_mlp,
        tail_topk=4,
        tail_extra_rows_per_token=tp_size,
    )
    assert mlp_scatter_supported(lhs_spec, weights_spec, sizes_spec, valid_tail_opts)

    oversized_tail_opts = ScatterOptions(
        num_recv_rows=64,
        num_extra_recv_rows=tp_size,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=tight_mlp,
        tail_topk=64,
        tail_extra_rows_per_token=tp_size,
    )
    assert not mlp_scatter_supported(
        lhs_spec, weights_spec, sizes_spec, oversized_tail_opts
    )

    extreme_topk = 16384
    extreme_tail_opts = ScatterOptions(
        num_recv_rows=extreme_topk,
        axes=("dp", "tp"),
        axis_sizes=(2, tp_size),
        mlp=MlpOptions(fuse_act="silu", maybe_quantize_lhs=False),
        tail_topk=extreme_topk,
    )
    assert not mlp_scatter_supported(
        lhs_spec, weights_spec, sizes_spec, extreme_tail_opts
    )

    weights = _make_block_scaled_mlp_weights(shape, seed=91)
    row_lanes = hidden_size // SCATTER_ROW_SUBLANES
    oversized_inputs = ScatterInputs(
        lhs=jnp.zeros((size_m, hidden_size), dtype=jnp.bfloat16),
        group_sizes=jnp.array([8, 8, 8, 8], dtype=jnp.int32),
        group_offset=jnp.zeros((1,), dtype=jnp.int32),
        targets=ScatterTargets(
            dest_member=jnp.zeros((size_m,), dtype=jnp.int32),
            dest_row=jnp.arange(size_m, dtype=jnp.int32),
            member_id=jnp.zeros((1,), dtype=jnp.int32),
            expected_recv=jnp.zeros((1,), dtype=jnp.int32),
        ),
        extra=ScatterExtraInputs(
            rows=jnp.zeros((1, SCATTER_ROW_SUBLANES, row_lanes), dtype=jnp.bfloat16),
            dest_member=jnp.zeros((1,), dtype=jnp.int32),
            dest_row=jnp.zeros((1,), dtype=jnp.int32),
            expected_counts=jnp.zeros((2,), dtype=jnp.int32),
        ),
        tail=OwnerTailInputs(
            routes=OwnerRouteTable(
                tp_rank=jnp.zeros((64, 1), dtype=jnp.int32),
                dp_pos=jnp.zeros((64, 1), dtype=jnp.int32),
                sent=jnp.zeros((64, 1), dtype=jnp.int32),
                weight=jnp.zeros((64, 1), dtype=jnp.float32),
            ),
            fits=jnp.ones((1,), dtype=jnp.int32),
        ),
    )
    with pytest.raises(ValueError, match="VMEM budget"):
        gmm_v2_mlp_scatter(oversized_inputs, weights, options=base_opts)


@pytest.mark.tpu_test
def test_gmm_v2_mlp_row_results_do_not_depend_on_their_neighbours() -> None:
    """Verify gmm_v2_mlp row bits stay invariant across buckets, tiles, and replicas."""
    _require_tpu()
    hidden_size = 2048
    inter_size = 512
    base_groups = 8
    shape = _MlpShape(
        num_groups=base_groups,
        size_k=hidden_size,
        size_inter=inter_size,
        size_n=hidden_size,
    )
    base_weights = _make_block_scaled_mlp_weights(shape, seed=71)
    experts = jnp.asarray([*range(base_groups), 3], dtype=jnp.int32)
    weights = jax.tree_util.tree_map(lambda arr: arr[experts], base_weights)
    target_rows = jax.random.uniform(
        jax.random.key(4), (20, hidden_size), jnp.bfloat16, -1.0, 1.0
    )
    other_rows = jax.random.uniform(
        jax.random.key(5), (320, hidden_size), jnp.bfloat16, -1.0, 1.0
    )
    options = MlpOptions(fuse_act="silu", maybe_quantize_lhs=False)

    def _build_layout(
        group_idx: int, before: int, after: int
    ) -> tuple[jax.Array, list[int], int]:
        """Place ``target_rows`` inside ``group_idx`` flanked by neighbor rows."""
        sizes = [3, 4, 0, 10, 5, 0, 2, 6, 0]
        sizes[group_idx] = before + target_rows.shape[0] + after
        parts: list[jax.Array] = []
        used = 0
        for g_idx, count in enumerate(sizes):
            if g_idx == group_idx:
                parts.append(other_rows[used : used + before])
                parts.append(target_rows)
                parts.append(other_rows[used + before : used + before + after])
                used += before + after
            else:
                parts.append(other_rows[used : used + count])
                used += count
        return jnp.concatenate(parts, axis=0), sizes, sum(sizes[:group_idx]) + before

    results: list[np.ndarray] = []
    for group_idx, before, after in ((3, 0, 0), (3, 20, 20), (3, 120, 160), (8, 0, 0)):
        lhs, sizes, start = _build_layout(group_idx, before, after)
        group_sizes = jnp.asarray(sizes, dtype=jnp.int32)
        assert mlp_supported(lhs, weights, group_sizes, options)
        out = gmm_v2_mlp(
            lhs, weights, group_sizes, jnp.zeros((1,), dtype=jnp.int32), options=options
        )
        bits = jax.lax.bitcast_convert_type(
            out[start : start + target_rows.shape[0]], jnp.uint16
        )
        results.append(np.asarray(bits))
    assert (results[0] != 0).any()
    for got in results[1:]:
        np.testing.assert_array_equal(got, results[0])

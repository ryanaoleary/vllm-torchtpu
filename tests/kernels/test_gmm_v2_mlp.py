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
"""Tests for the fused gate/up + down ``gmm_v2_mlp`` MoE Pallas kernel."""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.megablox.gmm_v2 import align_to, gmm_v2, is_valid_fuse_act
from vllm_torchtpu.kernels.megablox.gmm_v2_mlp import (
    MlpOptions,
    MlpWeights,
    _mlp_shapes_valid,
    _mlp_vmem_bytes,
    gmm_v2_mlp,
    make_mlp_configs,
    mlp_supported,
)

_ALL_TPU_KINDS: tuple[str, ...] = ("TPU v5 lite", "TPU v6 lite", "TPU7x")


def _tpu_mesh(device_kind: str = "TPU7x") -> AbstractMesh:
    """Build a 1-device abstract TPU mesh for CPU admission and tiling tests.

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


class _MlpShape(NamedTuple):
    """Geometry for block-scaled ``gmm_v2_mlp`` unit tests."""

    num_groups: int
    size_k: int
    size_inter: int
    size_n: int


class _MlpBatchCase(NamedTuple):
    """Batch-size and group-offset test vector for ``gmm_v2_mlp`` parity."""

    size_m: int
    sizes: tuple[int, ...]
    group_offset: int | None
    scalar_offset: bool = False


class _MlpParityCase(NamedTuple):
    """Combined options and batch vector for ``gmm_v2_mlp`` parity tests."""

    options: MlpOptions
    batch: _MlpBatchCase
    weight_dtype: jnp.dtype = jnp.float4_e2m1fn


def _make_block_scaled_mlp_weights(
    shape: _MlpShape,
    *,
    seed: int = 0,
    block_size: int = 256,
    dtype: jnp.dtype = jnp.float4_e2m1fn,
) -> MlpWeights:
    """Create block-scaled quantized gate/up and down weights for gmm_v2_mlp tests.

    Args:
        shape: Expert count and projection dimensions.
        seed: PRNG seed.
        block_size: Scale block size along the contracting dimension.
        dtype: Quantized weight storage dtype.

    Returns:
        ``MlpWeights`` holding ``(w1, w2, w1_scale, w2_scale)``.
    """
    keys = jax.random.split(jax.random.key(seed), 4)
    weight_bound = 6.0
    scale_low = 0.005
    scale_high = 0.02
    w1 = jax.random.uniform(
        keys[0],
        (shape.num_groups, shape.size_k, 2 * shape.size_inter),
        jnp.float32,
        -weight_bound,
        weight_bound,
    ).astype(dtype)
    w2 = jax.random.uniform(
        keys[1],
        (shape.num_groups, shape.size_inter, shape.size_n),
        jnp.float32,
        -weight_bound,
        weight_bound,
    ).astype(dtype)
    w1_scale = jax.random.uniform(
        keys[2],
        (shape.num_groups, shape.size_k // block_size, 1, 2 * shape.size_inter),
        jnp.float32,
        scale_low,
        scale_high,
    )
    w2_scale = jax.random.uniform(
        keys[3],
        (shape.num_groups, shape.size_inter // block_size, 1, shape.size_n),
        jnp.float32,
        scale_low,
        scale_high,
    )
    return MlpWeights(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale)


def _make_mlp_weight_specs(
    shape: _MlpShape,
    *,
    dtype: jnp.dtype = jnp.float4_e2m1fn,
    block_size: int = 256,
) -> MlpWeights:
    """Create abstract ``ShapeDtypeStruct`` weights for ``mlp_supported`` tests.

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
            (shape.num_groups, w1_blocks, 1, 2 * shape.size_inter),
            jnp.float32,
        ),
        w2_scale=jax.ShapeDtypeStruct(
            (shape.num_groups, w2_blocks, 1, shape.size_n),
            jnp.float32,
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


_MLP_BASE_OPTIONS: tuple[MlpOptions, ...] = (
    MlpOptions(fuse_act="silu", up_parts=1, down_parts=1),
    MlpOptions(fuse_act="silu", up_parts=2, down_parts=1),
    MlpOptions(fuse_act="silu", up_parts=4, down_parts=1),
    MlpOptions(fuse_act="silu", up_parts=2, down_parts=2),
    MlpOptions(
        fuse_act="silu",
        up_parts=2,
        down_parts=1,
        buckets=(16, 32),
        tile_rows=32,
    ),
    MlpOptions(
        fuse_act="silu",
        up_parts=2,
        down_parts=1,
        buckets=(64, 128, 192, 256),
        tile_rows=256,
    ),
)

_MLP_BASE_BATCHES: tuple[_MlpBatchCase, ...] = (
    _MlpBatchCase(1, (1, 0, 0, 0), 0),
    _MlpBatchCase(128, (9, 0, 21, 3, 0, 14, 1, 30), 0),
    _MlpBatchCase(128, (1,) * 8, 0),
    _MlpBatchCase(120, (0, 0, 0, 37, 0, 0, 0, 5), 0),
    _MlpBatchCase(128, (0,) * 8, 0),
    _MlpBatchCase(640, (15, 1, 300, 17, 0, 129, 31, 2), 0),
    _MlpBatchCase(128, (4, 6, 9, 3, 0, 14, 1, 30, 2, 5), 2),
)

_MLP_EXTRA_CASES: tuple[_MlpParityCase, ...] = (
    _MlpParityCase(
        MlpOptions(fuse_act="silu", up_parts=2, down_parts=1),
        _MlpBatchCase(128, (9, 0, 21, 3, 0, 14, 1, 30), 0, scalar_offset=True),
    ),
    _MlpParityCase(
        MlpOptions(fuse_act="swigluoai", up_parts=2, down_parts=1),
        _MlpBatchCase(128, (9, 0, 21, 3, 0, 14, 1, 30), 0),
    ),
    _MlpParityCase(
        MlpOptions(fuse_act="silu", up_parts=2, down_parts=1),
        _MlpBatchCase(512, (70, 80, 75, 0, 90, 85), 0),
    ),
    _MlpParityCase(
        MlpOptions(fuse_act="silu", up_parts=2, down_parts=1),
        _MlpBatchCase(4096, (512,) * 8, 0),
    ),
    _MlpParityCase(
        MlpOptions(fuse_act="silu", up_parts=2, down_parts=1, maybe_quantize_lhs=False),
        _MlpBatchCase(128, (9, 0, 21, 3, 0, 14, 1, 30), 0),
        weight_dtype=jnp.float8_e4m3fn,
    ),
    _MlpParityCase(
        MlpOptions(fuse_act="silu", up_parts=2, down_parts=1),
        _MlpBatchCase(128, (9, 0, 21, 3, 0, 14, 1, 30), None),
    ),
)

_MLP_PARITY_CASES: tuple[_MlpParityCase, ...] = (
    *(
        _MlpParityCase(options, batch)
        for options in _MLP_BASE_OPTIONS
        for batch in _MLP_BASE_BATCHES
    ),
    *_MLP_EXTRA_CASES,
)


@pytest.mark.parametrize(
    ("fuse_act", "expected"),
    [
        ("silu", True),
        ("silu_bf16", True),
        ("gelu", True),
        ("gelu_tanh", True),
        ("swigluoai", True),
        ("silu_and_mul_with_clamp", True),
        ("swiglustep:7.0", True),
        ("situ:4.0:none", True),
        ("situ:4.0:25.0", True),
        ("not_an_activation", False),
        ("swiglustep:", False),
        ("swiglustep:bad", False),
        ("swiglustep:4.0:extra", False),
        ("swiglustep:nan", False),
        ("situ:4.0", False),
        ("situ:bad:none", False),
        ("situ:4.0:bad", False),
    ],
)
def test_is_valid_fuse_act(fuse_act: str, *, expected: bool) -> None:
    """Verify is_valid_fuse_act accepts exactly apply_act_fn's supported names.

    Args:
        fuse_act: Candidate activation name.
        expected: Whether ``is_valid_fuse_act`` should admit ``fuse_act``.
    """
    assert is_valid_fuse_act(fuse_act) is expected


def test_gmm_v2_mlp_supported_prechecks_on_cpu() -> None:
    """Verify mlp_supported fast pre-checks reject invalid inputs without crashing."""
    shape = _MlpShape(num_groups=8, size_k=1024, size_inter=512, size_n=1024)
    lhs = jax.ShapeDtypeStruct((128, shape.size_k), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
    weights = _make_mlp_weight_specs(shape)
    silu_opts = MlpOptions(fuse_act="silu")

    assert not mlp_supported(lhs, weights, sizes, MlpOptions(fuse_act=None))
    assert not mlp_supported(
        lhs, weights, sizes, MlpOptions(fuse_act="not_an_activation")
    )
    assert not mlp_supported(
        lhs, dataclasses.replace(weights, w1_scale=None), sizes, silu_opts
    )
    assert not mlp_supported(
        lhs, dataclasses.replace(weights, w2_scale=None), sizes, silu_opts
    )
    mismatched_w2 = jax.ShapeDtypeStruct(
        (shape.num_groups - 1, shape.size_inter, shape.size_n), jnp.float4_e2m1fn
    )
    assert not mlp_supported(
        lhs, dataclasses.replace(weights, w2=mismatched_w2), sizes, silu_opts
    )
    short_sizes = jax.ShapeDtypeStruct((shape.num_groups - 1,), jnp.int32)
    assert not mlp_supported(lhs, weights, short_sizes, silu_opts)
    compact_scale = jax.ShapeDtypeStruct(
        (shape.num_groups, 4, 2 * shape.size_inter), jnp.uint8
    )
    assert not mlp_supported(
        lhs, dataclasses.replace(weights, w1_scale=compact_scale), sizes, silu_opts
    )
    assert not mlp_supported(
        lhs, weights, sizes, MlpOptions(fuse_act="silu", up_parts=0)
    )
    assert not mlp_supported(
        lhs, weights, sizes, MlpOptions(fuse_act="silu", down_parts=0)
    )
    assert not mlp_supported(
        lhs, weights, sizes, MlpOptions(fuse_act="silu", tile_rows=0)
    )
    assert not mlp_supported(
        lhs, weights, sizes, MlpOptions(fuse_act="silu", vmem_limit_bytes=0)
    )
    # Direct rank checks in _mlp_shapes_valid never raise IndexError.
    bad_w1_2d = jax.ShapeDtypeStruct(
        (shape.size_k, 2 * shape.size_inter), jnp.float4_e2m1fn
    )
    assert not _mlp_shapes_valid(
        lhs, dataclasses.replace(weights, w1=bad_w1_2d), sizes, silu_opts
    )
    assert not _mlp_shapes_valid(
        jax.ShapeDtypeStruct((shape.size_k,), jnp.bfloat16), weights, sizes, silu_opts
    )
    assert not _mlp_shapes_valid(
        lhs, weights, jax.ShapeDtypeStruct((shape.num_groups, 1), jnp.int32), silu_opts
    )
    # Non-integer and boolean group_sizes dtypes are rejected.
    assert not mlp_supported(
        lhs, weights, jax.ShapeDtypeStruct((shape.num_groups,), jnp.float32), silu_opts
    )
    assert not mlp_supported(
        lhs, weights, jax.ShapeDtypeStruct((shape.num_groups,), jnp.bool_), silu_opts
    )
    # Incompatible rhs_quant_dtype returns False without raising ValueError.
    assert not mlp_supported(
        lhs,
        weights,
        sizes,
        MlpOptions(fuse_act="silu", rhs_quant_dtype=jnp.float8_e4m3fn),
    )


def test_mlp_supported_returns_false_for_zero_rows() -> None:
    """Verify mlp_supported fails closed and gmm_v2_mlp rejects zero or non-2D rows."""
    shape = _MlpShape(num_groups=8, size_k=1024, size_inter=512, size_n=1024)
    sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
    weights = _make_mlp_weight_specs(shape)
    silu_opts = MlpOptions(fuse_act="silu")

    empty_spec = jax.ShapeDtypeStruct((0, shape.size_k), jnp.bfloat16)
    empty_array = jnp.zeros((0, shape.size_k), dtype=jnp.bfloat16)
    assert not mlp_supported(empty_spec, weights, sizes, silu_opts)
    assert not mlp_supported(empty_array, weights, sizes, silu_opts)
    with pytest.raises(ValueError, match="empty activations"):
        gmm_v2_mlp(
            empty_array,
            weights,
            jnp.zeros((shape.num_groups,), dtype=jnp.int32),
            options=silu_opts,
        )
    with pytest.raises(ValueError, match="2D activations"):
        gmm_v2_mlp(
            jnp.zeros((shape.size_k,), dtype=jnp.bfloat16),
            weights,
            jnp.zeros((shape.num_groups,), dtype=jnp.int32),
            options=silu_opts,
        )


@pytest.mark.parametrize("device_kind", _ALL_TPU_KINDS)
def test_mlp_supported_zero_dims_and_vmem_cap_across_tpu_generations(
    device_kind: str,
) -> None:
    """Verify zero group/K/inter/N dims, bad act, and VMEM over-cap fail closed.

    Args:
        device_kind: Abstract TPU device kind string.
    """
    with use_abstract_mesh(_tpu_mesh(device_kind)):
        vmem_cap = pltpu.get_tpu_info().vmem_capacity_bytes
        shape = _MlpShape(num_groups=4, size_k=1024, size_inter=512, size_n=1024)
        lhs = jax.ShapeDtypeStruct((64, shape.size_k), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
        weights = _make_mlp_weight_specs(shape)
        silu_opts = MlpOptions(fuse_act="silu")

        assert mlp_supported(lhs, weights, sizes, silu_opts)
        assert mlp_supported(
            lhs,
            weights,
            sizes,
            MlpOptions(fuse_act="silu", vmem_limit_bytes=vmem_cap),
        )
        assert not mlp_supported(
            lhs,
            weights,
            sizes,
            MlpOptions(fuse_act="silu", vmem_limit_bytes=vmem_cap + 1),
        )
        assert not mlp_supported(
            lhs,
            weights,
            sizes,
            MlpOptions(fuse_act="silu", vmem_limit_bytes=2 * vmem_cap),
        )
        assert not mlp_supported(
            lhs,
            _make_mlp_weight_specs(_MlpShape(0, 1024, 512, 1024)),
            sizes,
            silu_opts,
        )
        assert not mlp_supported(
            jax.ShapeDtypeStruct((64, 0), jnp.bfloat16),
            _make_mlp_weight_specs(_MlpShape(4, 0, 512, 1024)),
            sizes,
            silu_opts,
        )
        assert not mlp_supported(
            lhs,
            _make_mlp_weight_specs(_MlpShape(4, 1024, 0, 1024)),
            sizes,
            silu_opts,
        )
        assert not mlp_supported(
            lhs,
            _make_mlp_weight_specs(_MlpShape(4, 1024, 512, 0)),
            sizes,
            silu_opts,
        )
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="not_an_activation")
        )


def test_mlp_supported_rejects_non_fp32_scales() -> None:
    """Verify mlp_supported fails closed unless w1_scale and w2_scale are fp32."""
    with use_abstract_mesh(_tpu_mesh("TPU7x")):
        shape = _MlpShape(num_groups=4, size_k=512, size_inter=256, size_n=512)
        lhs = jax.ShapeDtypeStruct((64, shape.size_k), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
        weights = _make_mlp_weight_specs(shape)
        opts = MlpOptions(fuse_act="silu")
        assert mlp_supported(lhs, weights, sizes, opts)
        assert weights.w1_scale is not None
        assert weights.w2_scale is not None
        bf16_w1_scale = jax.ShapeDtypeStruct(weights.w1_scale.shape, jnp.bfloat16)
        bf16_w2_scale = jax.ShapeDtypeStruct(weights.w2_scale.shape, jnp.bfloat16)
        assert not mlp_supported(
            lhs, dataclasses.replace(weights, w1_scale=bf16_w1_scale), sizes, opts
        )
        assert not mlp_supported(
            lhs, dataclasses.replace(weights, w2_scale=bf16_w2_scale), sizes, opts
        )


@pytest.mark.parametrize("device_kind", _ALL_TPU_KINDS)
@pytest.mark.parametrize("size_m", [1, 7, 10, 15, 16, 17, 31, 32, 33, 64])
def test_make_mlp_configs_agrees_with_mlp_supported_on_unpadded_m(
    device_kind: str,
    size_m: int,
) -> None:
    """Verify make_mlp_configs and mlp_supported agree across unpadded row counts.

    Args:
        device_kind: Abstract TPU device kind string.
        size_m: Unpadded activation row count.
    """
    with use_abstract_mesh(_tpu_mesh(device_kind)):
        shape = _MlpShape(num_groups=4, size_k=1024, size_inter=512, size_n=1024)
        lhs = jax.ShapeDtypeStruct((size_m, shape.size_k), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
        offset = jax.ShapeDtypeStruct((1,), jnp.int32)
        weights = _make_mlp_weight_specs(shape)
        opts = MlpOptions(fuse_act="silu")
        cfgs = make_mlp_configs(lhs, weights, sizes, offset, opts)
        assert mlp_supported(lhs, weights, sizes, opts) is (cfgs is not None)
        assert cfgs is not None


def test_mlp_layout_supported_alignment_branches_on_cpu() -> None:
    """Verify every branch of _mlp_layout_supported rejects invalid configs."""
    with use_abstract_mesh(_tpu_mesh("TPU7x")):
        shape = _MlpShape(num_groups=4, size_k=1024, size_inter=512, size_n=1024)
        lhs = jax.ShapeDtypeStruct((64, shape.size_k), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
        weights = _make_mlp_weight_specs(shape)
        assert mlp_supported(lhs, weights, sizes, MlpOptions(fuse_act="silu"))

        # Reject indivisible gate/up part count.
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="silu", up_parts=3)
        )
        # Reject indivisible down-projection part count.
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="silu", down_parts=3)
        )
        # Reject gate/up part width below num_lanes and half of mxu_column_size.
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="silu", up_parts=8)
        )
        # Reject down part width below matmul_col_size (128 vs 256 on TPU7x).
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="silu", down_parts=8)
        )
        # Reject non-positive or unaligned row buckets.
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="silu", buckets=(0, 32))
        )
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="silu", buckets=(-16, 32))
        )
        assert not mlp_supported(
            lhs, weights, sizes, MlpOptions(fuse_act="silu", buckets=(24, 32))
        )
        # Reject tile_rows that does not divide up.tiles.tile_m (64 vs 48).
        assert not mlp_supported(
            lhs,
            weights,
            sizes,
            MlpOptions(fuse_act="silu", tile_rows=48, buckets=(16, 32)),
        )


def test_mlp_gmm_config_supported_branches_on_cpu() -> None:
    """Verify every branch of _mlp_gmm_config_supported rejects bad projections."""
    with use_abstract_mesh(_tpu_mesh("TPU7x")):
        shape = _MlpShape(num_groups=4, size_k=1024, size_inter=512, size_n=1024)
        lhs = jax.ShapeDtypeStruct((128, shape.size_k), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
        weights = _make_mlp_weight_specs(shape)
        silu_opts = MlpOptions(fuse_act="silu")
        assert mlp_supported(lhs, weights, sizes, silu_opts)

        # should_unpack: uint8 carrier packing 2 float4_e2m1fn values along K.
        packed_weights = MlpWeights(
            w1=jax.ShapeDtypeStruct((4, 512, 1024), jnp.uint8),
            w2=jax.ShapeDtypeStruct((4, 256, 1024), jnp.uint8),
            w1_scale=weights.w1_scale,
            w2_scale=weights.w2_scale,
        )
        assert not mlp_supported(
            lhs,
            packed_weights,
            sizes,
            MlpOptions(fuse_act="silu", rhs_quant_dtype=jnp.float4_e2m1fn),
        )

        # not should_dequantize_after_matmul: block_size < mxu_column_size (256).
        small_block_weights = _make_mlp_weight_specs(shape, block_size=16)
        assert not mlp_supported(lhs, small_block_weights, sizes, silu_opts)

        # lhs_cfgs.should_quantize: fp8 weights with maybe_quantize_lhs=True on TPU7x.
        fp8_weights = _make_mlp_weight_specs(shape, dtype=jnp.float8_e4m3fn)
        assert not mlp_supported(
            lhs,
            fp8_weights,
            sizes,
            MlpOptions(fuse_act="silu", maybe_quantize_lhs=True),
        )

        # Multi-tile K/N split in calculate_tiling: oversized fp8 (8192, 4096, 8192).
        oversized = _MlpShape(num_groups=4, size_k=8192, size_inter=4096, size_n=8192)
        oversized_lhs = jax.ShapeDtypeStruct((128, oversized.size_k), jnp.bfloat16)
        oversized_weights = _make_mlp_weight_specs(oversized, dtype=jnp.float8_e4m3fn)
        assert not mlp_supported(oversized_lhs, oversized_weights, sizes, silu_opts)

        # Padded intermediate width (w1 out_size_n > w2.shape[1]).
        padded_w1 = _make_mlp_weight_specs(_MlpShape(4, 1024, 768, 1024))
        assert not mlp_supported(
            lhs,
            dataclasses.replace(weights, w1=padded_w1.w1, w1_scale=padded_w1.w1_scale),
            sizes,
            silu_opts,
        )


def test_mlp_vmem_bytes_exact_boundary_and_accounting_on_cpu() -> None:
    """Verify exact VMEM limit boundary, scale sublane padding, and accumulator."""
    with use_abstract_mesh(_tpu_mesh("TPU7x")):
        tpu_info = pltpu.get_tpu_info()
        shape = _MlpShape(num_groups=4, size_k=4096, size_inter=2048, size_n=4096)
        lhs = jax.ShapeDtypeStruct((64, shape.size_k), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((shape.num_groups,), jnp.int32)
        offset = jax.ShapeDtypeStruct((1,), jnp.int32)
        weights = _make_mlp_weight_specs(shape, block_size=256)
        opts = MlpOptions(fuse_act="silu", tile_rows=64)

        cfgs = make_mlp_configs(lhs, weights, sizes, offset, opts)
        assert cfgs is not None
        assert weights.w1_scale is not None
        assert weights.w2_scale is not None
        scale_sublanes = align_to(1, tpu_info.get_sublane_tiling(jnp.float32))
        exact_bytes = _mlp_vmem_bytes(
            cfgs,
            weights.w1_scale.shape[1],
            weights.w2_scale.shape[1],
            scale_sublane_tiling=scale_sublanes,
        )
        # Independently verify FP32 scale 8-sublane padding (2.625 MiB delta)
        # plus FP32 matmul accumulator (1.0 MiB) on fp4 (4096, 2048, 4096, t=64).
        w1_blocks = 4096 // 256
        w2_blocks = 2048 // 256
        expected_bytes = (
            (2 * 2 * 4096 * 1024 * 4 // 8)
            + (2 * 2 * w1_blocks * scale_sublanes * 1024 * 4)
            + (1 * 2048 * 4096 * 4 // 8)
            + (1 * w2_blocks * scale_sublanes * 4096 * 4)
            + (64 * max(2 * 1024, 4096) * 4)
            + (64 * 2048 * 2)
            + (16 * 4096 * 2)
            + (2 * 64 * 4096 * 2)
            + (2 * 64 * 4096 * 2)
        )
        assert exact_bytes == expected_bytes
        assert mlp_supported(
            lhs,
            weights,
            sizes,
            dataclasses.replace(opts, vmem_limit_bytes=exact_bytes),
        )
        assert not mlp_supported(
            lhs,
            weights,
            sizes,
            dataclasses.replace(opts, vmem_limit_bytes=exact_bytes - 1),
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("case", _MLP_PARITY_CASES)
def test_gmm_v2_mlp_matches_two_call_reference(case: _MlpParityCase) -> None:
    """Verify gmm_v2_mlp matches two-call gmm_v2 bitwise on active rows.

    Args:
        case: Static MLP options paired with batch sizes and group offset.
    """
    _require_tpu()
    options, batch = case.options, case.batch
    hidden_size = 1024
    inter_size = 512
    offset_idx = 0 if batch.group_offset is None else batch.group_offset
    shape = _MlpShape(
        num_groups=len(batch.sizes) - offset_idx,
        size_k=hidden_size,
        size_inter=inter_size,
        size_n=hidden_size,
    )
    weights = _make_block_scaled_mlp_weights(shape, dtype=case.weight_dtype)
    lhs = jax.random.uniform(
        jax.random.key(1), (batch.size_m, hidden_size), jnp.bfloat16, -1.0, 1.0
    )
    group_sizes = jnp.asarray(batch.sizes, dtype=jnp.int32)
    if batch.group_offset is None:
        offset: jax.Array | None = None
    elif batch.scalar_offset:
        offset = jnp.int32(batch.group_offset)
    else:
        offset = jnp.asarray([batch.group_offset], dtype=jnp.int32)
    assert mlp_supported(lhs, weights, group_sizes, options)
    assert options.fuse_act is not None
    expected = _two_call_gmm_v2_mlp(
        lhs, weights, group_sizes, offset, fuse_act=options.fuse_act
    )
    actual = gmm_v2_mlp(lhs, weights, group_sizes, offset, options=options)
    assert actual.shape == expected.shape
    start = sum(batch.sizes[:offset_idx])
    stop = start + sum(batch.sizes[offset_idx:])
    expected_bits = jax.lax.bitcast_convert_type(expected[start:stop], jnp.uint16)
    actual_bits = jax.lax.bitcast_convert_type(actual[start:stop], jnp.uint16)
    np.testing.assert_array_equal(np.asarray(actual_bits), np.asarray(expected_bits))


@pytest.mark.tpu_test
def test_gmm_v2_mlp_rejects_unsupported_inputs() -> None:
    """Verify gmm_v2_mlp raises ValueError on unsupported options or scales."""
    _require_tpu()
    shape = _MlpShape(num_groups=8, size_k=1024, size_inter=512, size_n=1024)
    lhs = jnp.zeros((128, shape.size_k), dtype=jnp.bfloat16)
    group_sizes = jnp.full((shape.num_groups,), 16, dtype=jnp.int32)
    weights = _make_block_scaled_mlp_weights(shape)

    with pytest.raises(ValueError, match="does not support"):
        gmm_v2_mlp(lhs, weights, group_sizes, options=MlpOptions(fuse_act=None))
    with pytest.raises(ValueError, match="does not support"):
        gmm_v2_mlp(
            lhs,
            dataclasses.replace(weights, w1_scale=None),
            group_sizes,
            options=MlpOptions(fuse_act="silu"),
        )
    with pytest.raises(ValueError, match="does not support"):
        gmm_v2_mlp(
            lhs,
            dataclasses.replace(weights, w2_scale=None),
            group_sizes,
            options=MlpOptions(fuse_act="silu"),
        )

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
"""Canonical Ragged All-to-All expert-parallel exchange and owner combine.

Tokens are replicated across TP ranks of each DP engine, and each TP rank
exchanges only within its DP column so each token travels only to peers hosting
at least one of its routed experts. Capacity-bounded exchanges size buffers and
route plans to a multiple of the uniform mean and fall back via ``jax.lax.cond``
to the full-size exchange on overflow, keeping outputs invariant to capacity.

With ``owner_combine=True`` and block-scaled weights admitted by
``scatter_moe_supported`` (delegating to ``mlp_scatter_supported``), each rank
scatters route outputs to token owners and runs the fused owner-combine tail
(including optional shared-expert partials) inside ``fused_moe_scatter_planned``.
Unadmitted shapes or unscaled bfloat16 experts fall back cleanly to
``fused_moe_func`` with return partials and ``owner_tp_sum``.

Source provenance:
    Adapted from ``vllm-project/vllm-torchtpu#2821`` (Yin Lin). Key adaptations
    include splitting slot/replica packing, capacity sizing, owner-order
    routing, and exchange orchestration into dedicated submodules; importing
    canonical constants from ``kernels.ragged_a2a`` and ``layers.core.fused_moe_gmm``;
    gating balanced replica plans on ``replica_plan_supported`` (<= 1024 slots)
    with up-front shape/dtype validation; guarding ``primary_slots`` against
    disabled/duplicate table rows; masking zero/non-finite padded routes before
    exchange under ``skip_padded_tokens=True``; bounding ``primary_to_physical_slots``
    and ``pack_served_routes`` against int32/16-bit wrap; and plumbing explicit
    static ``owner_output_mode_enabled`` without JIT-time env reads.
"""

from __future__ import annotations

from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import EMPTY_ROUTE_WORD
from vllm_torchtpu.layers.core.ragged_a2a.capacity import (
    capacity_overflow,
    exchange_capacity,
    exchange_need,
)
from vllm_torchtpu.layers.core.ragged_a2a.exchange import (
    ragged_a2a_moe,
    ragged_a2a_moe_local,
)
from vllm_torchtpu.layers.core.ragged_a2a.owner_routes import (
    owner_dests,
    owner_order,
    owner_remote_routes,
    owner_route_key,
    owner_routes,
    owner_tp_sum,
    route_plan,
)
from vllm_torchtpu.layers.core.ragged_a2a.slots import (
    gather_routing,
    pack_served_routes,
    primary_slots,
    primary_to_physical_slots,
    serving_slots,
    unpack_route_words,
    unpack_served_routes,
)
from vllm_torchtpu.layers.core.ragged_a2a.types import (
    DP_AXIS,
    ROUTE_ORDER_BITS,
    TP_AXIS,
    GatheredRouting,
    OwnerRouteConfig,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    RoutePlanConfig,
    RoutePlanInputs,
)

__all__ = [
    "DP_AXIS",
    "EMPTY_ROUTE_WORD",
    "ROUTE_ORDER_BITS",
    "TP_AXIS",
    "GatheredRouting",
    "OwnerRouteConfig",
    "RaggedA2AConfig",
    "RaggedA2AInputs",
    "RaggedA2AMesh",
    "RaggedA2AWeights",
    "RoutePlanConfig",
    "RoutePlanInputs",
    "capacity_overflow",
    "exchange_capacity",
    "exchange_need",
    "gather_routing",
    "owner_dests",
    "owner_order",
    "owner_remote_routes",
    "owner_route_key",
    "owner_routes",
    "owner_tp_sum",
    "pack_served_routes",
    "primary_slots",
    "primary_to_physical_slots",
    "ragged_a2a_moe",
    "ragged_a2a_moe_local",
    "route_plan",
    "serving_slots",
    "unpack_route_words",
    "unpack_served_routes",
]

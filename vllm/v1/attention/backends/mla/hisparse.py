# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-resident sparse-MLA KV cache with a per-request device hot set.

This is a backport of the control plane introduced by vLLM PR #46326.  The
original change requires three CUDA kernels.  This version keeps the same
state and tensor contracts but also provides a device-agnostic PyTorch
fallback so out-of-tree devices can integrate a native implementation later.

The fallback is intentionally correctness-first: it copies the small LRU
metadata to CPU once per layer and performs host/device row copies with
``index_select``/``index_copy_``.  It is not graph-capture safe and is not a
performance replacement for a native NPU/CUDA kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# DeepSeek/GLM sparse MLA FP8 row layout:
# 512 B quantized NoPE + 16 B scales + 128 B RoPE.
FP8_DS_MLA_ROW_BYTES = 656
HOT_REGION_ALIGN = 128
HOT_BUFFER_DEVICE_WARN_FRACTION = 0.5
# Keep the public config compatible with the PR's CUDA ABI, where LRU slots
# are int16 and ``hot_size < 32767``.
MAX_DEVICE_BUFFER_SIZE = torch.iinfo(torch.int16).max - 1


def is_hisparse_decode_batch(
    *,
    max_query_len: int,
    num_reqs: int,
    num_actual_tokens: int,
) -> bool:
    """Return whether rows map one-to-one to non-speculative decode requests."""
    return max_query_len == 1 and num_reqs == num_actual_tokens


@dataclass(frozen=True)
class HiSparseConfig:
    top_k: int
    device_buffer_size: int
    host_pool_gib: float

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        model_top_k: int,
    ) -> HiSparseConfig | None:
        attention_config = getattr(vllm_config, "attention_config", None)
        raw_config = getattr(attention_config, "hisparse_config", None)
        if raw_config is None:
            return None
        if not isinstance(raw_config, dict):
            raise ValueError("attention_config.hisparse_config must be a dict.")

        known_keys = {"device_buffer_size", "host_pool_gib"}
        unknown_keys = set(raw_config) - known_keys
        if unknown_keys:
            raise ValueError(
                f"Unknown hisparse_config keys: {sorted(unknown_keys)}. "
                f"Known keys: {sorted(known_keys)}."
            )
        if model_top_k <= 0:
            raise ValueError(
                f"HiSparse index_topk must be positive, got {model_top_k}."
            )

        try:
            device_buffer_size = int(
                raw_config.get("device_buffer_size", 2 * model_top_k)
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("HiSparse device_buffer_size must be an integer.") from exc

        if raw_config.get("host_pool_gib") is None:
            raise ValueError(
                "HiSparse requires hisparse_config.host_pool_gib: size it as "
                "(usable node RAM - co-tenants) / ranks-per-node."
            )
        try:
            host_pool_gib = float(raw_config["host_pool_gib"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("HiSparse host_pool_gib must be a finite number.") from exc

        if device_buffer_size < model_top_k:
            raise ValueError(
                "HiSparse device_buffer_size must be at least the model's "
                f"index_topk. Got device_buffer_size={device_buffer_size}, "
                f"index_topk={model_top_k}."
            )
        if device_buffer_size > MAX_DEVICE_BUFFER_SIZE:
            raise ValueError(
                "HiSparse device_buffer_size exceeds the CUDA int16 LRU "
                "index range: "
                f"{device_buffer_size} > {MAX_DEVICE_BUFFER_SIZE}."
            )
        if not math.isfinite(host_pool_gib) or host_pool_gib <= 0:
            raise ValueError("HiSparse host_pool_gib must be finite and positive.")

        return cls(
            top_k=model_top_k,
            device_buffer_size=device_buffer_size,
            host_pool_gib=host_pool_gib,
        )


def _has_hisparse_ops() -> bool:
    """Whether the optional CUDA implementation from PR #46326 is available."""
    try:
        try:
            import vllm._C_stable_libtorch  # noqa: F401
        except ImportError:
            import vllm._C  # noqa: F401
    except ImportError:
        return False
    cache_ops = getattr(torch.ops, "_C_cache_ops", None)
    return cache_ops is not None and all(
        hasattr(cache_ops, name)
        for name in ("hisparse_swap_in", "hisparse_gather_plan", "hisparse_backup")
    )


def uses_hisparse_python_fallback(device: torch.device | str | None = None) -> bool:
    """Return whether HiSparse will use the PyTorch reference implementation."""
    if device is None:
        from vllm.platforms import current_platform

        if not current_platform.is_cuda():
            return True
    elif torch.device(device).type != "cuda":
        return True
    return not _has_hisparse_ops()


def _num_real_rows(
    num_real_reqs: torch.Tensor | None,
    max_rows: int,
) -> int:
    if num_real_reqs is None:
        return max_rows
    return max(0, min(max_rows, int(num_real_reqs.detach().to("cpu")[0])))


def _copy_rows(
    src_cache: torch.Tensor,
    src_indices: torch.Tensor,
    dst_cache: torch.Tensor,
    dst_indices: torch.Tensor,
) -> None:
    """Copy selected flattened rows across arbitrary torch devices."""
    src = src_cache.reshape(-1, src_cache.shape[-1])
    dst = dst_cache.reshape(-1, dst_cache.shape[-1])
    src_cpu = src_indices.detach().reshape(-1).to(device="cpu", dtype=torch.long)
    dst_cpu = dst_indices.detach().reshape(-1).to(device="cpu", dtype=torch.long)
    valid = (
        (src_cpu >= 0)
        & (dst_cpu >= 0)
        & (src_cpu < src.shape[0])
        & (dst_cpu < dst.shape[0])
    )
    if not bool(valid.any()):
        return
    src_cpu = src_cpu[valid]
    dst_cpu = dst_cpu[valid]
    src_device_indices = src_cpu.to(src.device)
    rows = src.index_select(0, src_device_indices)
    rows = rows.to(
        device=dst.device,
        dtype=dst.dtype,
        non_blocking=src.device.type == "cpu" and src.is_pinned(),
    )
    dst.index_copy_(0, dst_cpu.to(dst.device), rows)


def torch_hisparse_backup(
    src_cache: torch.Tensor,
    src_indices: torch.Tensor,
    host_cache: torch.Tensor,
    dst_slots: torch.Tensor,
) -> None:
    """PyTorch equivalent of ``hisparse_backup``."""
    _copy_rows(src_cache, src_indices, host_cache, dst_slots)


def torch_hisparse_gather_plan(
    host_cache: torch.Tensor,
    hot_cache: torch.Tensor,
    global_indices: torch.Tensor,
    hot_indices: torch.Tensor,
    miss_mask: torch.Tensor,
    num_real_reqs: torch.Tensor | None = None,
) -> None:
    """PyTorch equivalent of ``hisparse_gather_plan``."""
    rows = _num_real_rows(num_real_reqs, global_indices.shape[0])
    src = global_indices[:rows].reshape(-1)
    dst = hot_indices[:rows].reshape(-1)
    mask = miss_mask[:rows].reshape(-1).to(device="cpu") != 0
    if not bool(mask.any()):
        return
    _copy_rows(
        src_cache=host_cache,
        src_indices=src[mask.to(src.device)],
        dst_cache=hot_cache,
        dst_indices=dst[mask.to(dst.device)],
    )


def torch_hisparse_swap_in(
    host_cache: torch.Tensor,
    hot_cache: torch.Tensor,
    global_indices: torch.Tensor,
    newest_global_indices: torch.Tensor | None,
    hot_indices: torch.Tensor,
    device_global_indices: torch.Tensor,
    lru_slots: torch.Tensor,
    num_real_reqs: torch.Tensor | None,
    region_stride: int,
    device_buffer_size: int,
    miss_mask: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
) -> None:
    """Correctness-first PyTorch implementation of the HiSparse LRU resolver.

    The metadata is transferred to CPU once, updated there, and copied back.
    Duplicate top-k entries are handled deterministically and share one hot
    slot, which is more defensive than the original test-only reference.
    """
    max_rows, top_k = global_indices.shape
    rows = _num_real_rows(num_real_reqs, max_rows)
    hot_indices.fill_(-1)
    if miss_mask is not None:
        miss_mask.zero_()
    if rows == 0:
        return

    global_cpu = global_indices[:rows].detach().to("cpu", torch.int64).tolist()
    host_rows = host_cache.reshape(-1, host_cache.shape[-1]).shape[0]
    newest_cpu = (
        newest_global_indices[:rows].detach().to("cpu", torch.int64).tolist()
        if newest_global_indices is not None
        else [-1] * rows
    )
    dgi_cpu = device_global_indices[:rows].detach().to("cpu", torch.int64).tolist()
    lru_cpu = lru_slots[:rows].detach().to("cpu", torch.int64).tolist()
    out_cpu = [[-1] * top_k for _ in range(rows)]
    misses_cpu = [[0] * top_k for _ in range(rows)]

    miss_src: list[int] = []
    miss_dst: list[int] = []
    hit_count = 0
    miss_count = 0

    for row in range(rows):
        base = row * region_stride
        # Corruption tripwire: discard invalid/duplicate LRU slots and append
        # missing slots.  A bad native state therefore degrades to misses
        # instead of producing an out-of-bounds device row.
        valid_lru: list[int] = []
        seen_lru: set[int] = set()
        for slot in lru_cpu[row]:
            if 0 <= slot < device_buffer_size and slot not in seen_lru:
                valid_lru.append(slot)
                seen_lru.add(slot)
        valid_lru.extend(
            slot for slot in range(device_buffer_size) if slot not in seen_lru
        )

        slot_of_global = {
            int(global_id): slot
            for slot, global_id in enumerate(dgi_cpu[row])
            if 0 <= slot < device_buffer_size and global_id >= 0
        }
        hit_slot_set: set[int] = set()
        pending: dict[int, tuple[int, list[int]]] = {}

        for col, global_id_raw in enumerate(global_cpu[row]):
            global_id = int(global_id_raw)
            if global_id < 0 or global_id >= host_rows:
                continue
            if global_id == int(newest_cpu[row]):
                out_cpu[row][col] = base + device_buffer_size
                hit_count += 1
                continue
            slot = slot_of_global.get(global_id)
            if slot is not None:
                out_cpu[row][col] = base + slot
                if slot not in hit_slot_set:
                    hit_slot_set.add(slot)
                hit_count += 1
                continue
            if global_id in pending:
                pending[global_id][1].append(col)
            else:
                pending[global_id] = (-1, [col])

        hit_slots = [slot for slot in valid_lru if slot in hit_slot_set]
        evictables = [slot for slot in valid_lru if slot not in hit_slot_set]
        if len(pending) > len(evictables):
            raise RuntimeError(
                "HiSparse LRU has fewer evictable slots than unique misses: "
                f"row={row}, misses={len(pending)}, evictable={len(evictables)}, "
                f"top_k={top_k}, device_buffer_size={device_buffer_size}."
            )

        miss_slots: list[int] = []
        for (global_id, (_, columns)), slot in zip(pending.items(), evictables):
            miss_slots.append(slot)
            dgi_cpu[row][slot] = global_id
            miss_src.append(global_id)
            miss_dst.append(base + slot)
            for col in columns:
                out_cpu[row][col] = base + slot
                misses_cpu[row][col] = 1
                miss_count += 1

        lru_cpu[row] = evictables[len(miss_slots) :] + miss_slots + hit_slots

    hot_indices[:rows].copy_(
        torch.tensor(out_cpu, dtype=hot_indices.dtype, device=hot_indices.device)
    )
    device_global_indices[:rows].copy_(
        torch.tensor(
            dgi_cpu,
            dtype=device_global_indices.dtype,
            device=device_global_indices.device,
        )
    )
    lru_slots[:rows].copy_(
        torch.tensor(lru_cpu, dtype=lru_slots.dtype, device=lru_slots.device)
    )
    if miss_mask is not None:
        miss_mask[:rows].copy_(
            torch.tensor(misses_cpu, dtype=miss_mask.dtype, device=miss_mask.device)
        )
    if miss_src:
        _copy_rows(
            host_cache,
            torch.tensor(miss_src, dtype=torch.long),
            hot_cache,
            torch.tensor(miss_dst, dtype=torch.long, device=hot_cache.device),
        )
    if stats is not None:
        stats.add_(
            torch.tensor(
                [hit_count, miss_count], dtype=stats.dtype, device=stats.device
            )
        )


_NUM_REAL_REQS: dict[str, torch.Tensor] = {}
_REGISTERED_HOST_RANGES: list[tuple[int, int]] = []
_STATS: list[HiSparseCoordinator] = []
_STATS_INTERVAL = 2000
_stats_calls = 0
_stats_last = (0, 0, 0)


def _device_key(device: torch.device | str) -> str:
    return str(torch.device(device))


def get_num_real_reqs_tensor(device: torch.device | str) -> torch.Tensor:
    device = torch.device(device)
    key = _device_key(device)
    tensor = _NUM_REAL_REQS.get(key)
    if tensor is None:
        tensor = torch.full(
            (1,),
            torch.iinfo(torch.int32).max,
            dtype=torch.int32,
            device=device,
        )
        _NUM_REAL_REQS[key] = tensor
    return tensor


def set_num_real_reqs(num_reqs: int) -> None:
    global _stats_calls, _stats_last
    for tensor in _NUM_REAL_REQS.values():
        tensor.fill_(num_reqs)
    _stats_calls += 1
    if not _STATS or _stats_calls % _STATS_INTERVAL != 0:
        return
    hits = misses = gathered = 0
    for coordinator in _STATS:
        hit, miss = coordinator._swap_stats.detach().to("cpu").tolist()
        hits += int(hit)
        misses += int(miss)
        gathered += int(miss) * coordinator.stats_row_bytes
    delta = (
        hits - _stats_last[0],
        misses - _stats_last[1],
        gathered - _stats_last[2],
    )
    _stats_last = (hits, misses, gathered)
    total = delta[0] + delta[1]
    if total:
        logger.info(
            "HiSparse (last %d steps): hit rate %.1f%%, %.2f GiB gathered "
            "host->device (%d misses).",
            _STATS_INTERVAL,
            100.0 * delta[0] / total,
            delta[2] / 2**30,
            delta[1],
        )


def note_registered_host_range(ptr: int, nbytes: int) -> None:
    _REGISTERED_HOST_RANGES.append((ptr, nbytes))


def discard_registered_host_range(ptr: int) -> None:
    global _REGISTERED_HOST_RANGES
    _REGISTERED_HOST_RANGES = [
        (start, size) for start, size in _REGISTERED_HOST_RANGES if start != ptr
    ]


def _covers_registered_host_range(ptr: int, nbytes: int) -> bool:
    return any(
        start <= ptr and ptr + nbytes <= start + size
        for start, size in _REGISTERED_HOST_RANGES
    )


class _GroupPlan:
    __slots__ = ("global_indices", "hot_indices", "miss_mask", "valid_counts")

    def __init__(self, device: torch.device, max_rows: int, top_k: int) -> None:
        self.global_indices = torch.full(
            (max_rows, top_k), -1, dtype=torch.int32, device=device
        )
        self.hot_indices = torch.full_like(self.global_indices, -1)
        self.miss_mask = torch.zeros_like(self.global_indices)
        self.valid_counts: torch.Tensor | None = None


_GROUP_PLANS: dict[tuple[str, int, int], _GroupPlan] = {}
_GROUP_LEADERS: dict[str, Any] = {}


def _get_group_plan(device: torch.device, max_rows: int, top_k: int) -> _GroupPlan:
    key = (_device_key(device), max_rows, top_k)
    plan = _GROUP_PLANS.get(key)
    if plan is None:
        plan = _GroupPlan(device, max_rows, top_k)
        _GROUP_PLANS[key] = plan
    return plan


def set_hisparse_group_leader(namespace: str, leader: Any) -> None:
    _GROUP_LEADERS[namespace] = leader


def get_hisparse_group_leader(namespace: str) -> Any | None:
    return _GROUP_LEADERS.get(namespace)


def _leader_coordinators(static_forward_context: dict[str, Any]) -> list[Any]:
    leaders: list[Any] = []
    seen: set[int] = set()
    for layer in static_forward_context.values():
        coordinator = getattr(
            getattr(layer, "impl", None), "hisparse_coordinator", None
        )
        if coordinator is None or getattr(coordinator, "leader", None) is not None:
            continue
        if id(coordinator) not in seen:
            leaders.append(coordinator)
            seen.add(id(coordinator))
    return leaders


def invalidate_blocks(
    static_forward_context: dict[str, Any],
    block_ids: list[int],
    block_size: int,
) -> None:
    if not block_ids:
        return
    slots_by_device: dict[str, torch.Tensor] = {}
    for coordinator in _leader_coordinators(static_forward_context):
        key = _device_key(coordinator.device)
        slots = slots_by_device.get(key)
        if slots is None:
            blocks = torch.tensor(
                block_ids, dtype=torch.long, device=coordinator.device
            )
            offsets = torch.arange(
                block_size, dtype=torch.long, device=coordinator.device
            )
            slots = (blocks[:, None] * block_size + offsets[None, :]).flatten()
            slots_by_device[key] = slots
        coordinator.invalidate_slots(slots)


def reset_rows(static_forward_context: dict[str, Any], row_ids: list[int]) -> None:
    if not row_ids:
        return
    rows_by_device: dict[str, torch.Tensor] = {}
    for coordinator in _leader_coordinators(static_forward_context):
        key = _device_key(coordinator.device)
        rows = rows_by_device.get(key)
        if rows is None:
            rows = torch.tensor(row_ids, dtype=torch.long, device=coordinator.device)
            rows_by_device[key] = rows
        coordinator.reset_hot_rows(rows)


def release_pinned_state() -> bool:
    """Drop global coordinator state during in-process engine teardown."""
    global _stats_calls, _stats_last
    released = bool(_REGISTERED_HOST_RANGES)
    for leader in list(_STATS):
        for coordinator in (leader, *leader.group_shared):
            if coordinator._host_cache is not None:
                coordinator._host_cache = None
                released = True
    _STATS.clear()
    _NUM_REAL_REQS.clear()
    _GROUP_PLANS.clear()
    _GROUP_LEADERS.clear()
    _REGISTERED_HOST_RANGES.clear()
    _stats_calls = 0
    _stats_last = (0, 0, 0)
    return released


def convert_req_index_to_global_index(
    req_id_per_token: torch.Tensor,
    block_table: torch.Tensor,
    token_indices: torch.Tensor,
    block_size: int,
    *,
    return_valid_counts: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Device-agnostic logical-position to global-slot conversion."""
    if token_indices.ndim != 2:
        raise ValueError(
            "HiSparse token_indices must be rank 2 [tokens, top_k], got "
            f"{tuple(token_indices.shape)}."
        )
    num_tokens = token_indices.shape[0]
    req_ids = req_id_per_token[:num_tokens].to(
        device=token_indices.device, dtype=torch.long
    )
    table = block_table.to(token_indices.device)
    positions = token_indices.to(torch.long)
    block_indices = torch.div(positions.clamp(min=0), block_size, rounding_mode="floor")
    valid = (
        (positions >= 0)
        & (req_ids[:, None] >= 0)
        & (req_ids[:, None] < table.shape[0])
        & (block_indices < table.shape[1])
    )
    safe_reqs = req_ids.clamp(min=0, max=max(table.shape[0] - 1, 0))
    safe_blocks = block_indices.clamp(min=0, max=max(table.shape[1] - 1, 0))
    physical_blocks = table[safe_reqs[:, None], safe_blocks].to(torch.long)
    valid &= physical_blocks >= 0
    global_indices = physical_blocks * block_size + positions.remainder(block_size)
    global_indices = torch.where(valid, global_indices, -1).to(torch.int32)
    if return_valid_counts:
        return global_indices, valid.sum(dim=1, dtype=torch.int32)
    return global_indices


class HiSparseCoordinator:
    """Per-layer host pool and device hot-buffer coordinator."""

    def __init__(
        self,
        config: HiSparseConfig,
        max_num_reqs: int,
        row_width: int,
        kv_dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.config = config
        self.max_num_reqs = max_num_reqs
        self.row_width = row_width
        self.kv_dtype = kv_dtype
        self.device = torch.device(device)
        self._use_compiled_ops = self.device.type == "cuda" and _has_hisparse_ops()
        self.region_stride = round_up(config.device_buffer_size + 1, HOT_REGION_ALIGN)
        row_bytes = row_width * kv_dtype.itemsize
        if row_bytes % 16 != 0:
            raise ValueError(
                f"HiSparse requires 16-byte aligned KV rows, got {row_bytes}B."
            )

        hot_rows = max_num_reqs * self.region_stride
        self.hot_cache = torch.zeros(
            (hot_rows, row_width), dtype=kv_dtype, device=self.device
        )
        self.device_global_indices: torch.Tensor | None = torch.full(
            (max_num_reqs, config.device_buffer_size),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        lru_dtype = torch.int16 if self._use_compiled_ops else torch.int32
        self._lru_init: torch.Tensor | None = torch.arange(
            config.device_buffer_size, dtype=lru_dtype, device=self.device
        )
        self.lru_slots: torch.Tensor | None = self._lru_init.repeat(
            max_num_reqs, 1
        ).contiguous()
        self._newest_hot_slots = (
            torch.arange(max_num_reqs, dtype=torch.long, device=self.device)
            * self.region_stride
            + config.device_buffer_size
        )
        self.num_real_reqs = get_num_real_reqs_tensor(self.device)
        stats_dtype = torch.uint64 if self._use_compiled_ops else torch.int64
        self._swap_stats = torch.zeros(2, dtype=stats_dtype, device=self.device)
        self.stats_row_bytes = row_bytes
        _STATS.append(self)

        self._plan = _get_group_plan(self.device, max_num_reqs, config.top_k)
        self.group_shared: list[HiSparseCoordinator] = []
        self.leader: HiSparseCoordinator | None = None
        self._host_cache: torch.Tensor | None = None

    def join_group(self, leader: HiSparseCoordinator) -> None:
        self.leader = leader
        leader.group_shared.append(self)
        leader.stats_row_bytes += self.stats_row_bytes
        if self in _STATS:
            _STATS.remove(self)
        self.device_global_indices = None
        self.lru_slots = None
        self._lru_init = None

    def hot_cache_paged(self, block_size: int) -> torch.Tensor:
        if self.region_stride % block_size != 0:
            raise ValueError(
                f"HiSparse region_stride {self.region_stride} is not divisible "
                f"by block_size {block_size}."
            )
        return self.hot_cache.view(-1, block_size, self.row_width)

    def bind_source_cache(self, kv_cache: torch.Tensor) -> None:
        flat = kv_cache.reshape(-1, kv_cache.shape[-1])
        if self._host_cache is not None and (
            self._host_cache.data_ptr() == flat.data_ptr()
            and self._host_cache.shape == flat.shape
        ):
            return
        if kv_cache.dtype != self.kv_dtype or kv_cache.shape[-1] != self.row_width:
            raise ValueError(
                "HiSparse coordinator bound to a KV cache with mismatched "
                f"layout: expected ({self.row_width}, {self.kv_dtype}), got "
                f"({kv_cache.shape[-1]}, {kv_cache.dtype})."
            )
        if kv_cache.device.type != "cpu":
            raise ValueError(
                f"HiSparse requires a host-resident KV pool; got {kv_cache.device}."
            )
        if self._use_compiled_ops and not (
            kv_cache.is_pinned()
            or _covers_registered_host_range(kv_cache.data_ptr(), kv_cache.nbytes)
        ):
            raise ValueError(
                "The CUDA HiSparse kernel requires pinned host-resident KV memory."
            )
        self._host_cache = flat
        self.reset_hot_state()

    def reset_hot_state(self) -> None:
        if self.device_global_indices is None:
            return
        assert self.lru_slots is not None and self._lru_init is not None
        self.device_global_indices.fill_(-1)
        self.lru_slots.copy_(self._lru_init.expand_as(self.lru_slots))

    def reset_hot_rows(self, rows: torch.Tensor) -> None:
        if self.device_global_indices is None:
            return
        assert self.lru_slots is not None and self._lru_init is not None
        valid = rows[(rows >= 0) & (rows < self.max_num_reqs)].to(torch.long)
        if valid.numel() == 0:
            return
        self.device_global_indices[valid] = -1
        self.lru_slots[valid] = self._lru_init

    def invalidate_slots(self, slots: torch.Tensor) -> None:
        if self._host_cache is None or self.device_global_indices is None:
            return
        slots = slots.to(device=self.device, dtype=torch.int32)
        stale = torch.isin(self.device_global_indices, slots)
        self.device_global_indices[stale] = -1

    def _backup_rows(
        self,
        src_cache: torch.Tensor,
        src_indices: torch.Tensor,
        dst_slots: torch.Tensor,
    ) -> None:
        assert self._host_cache is not None
        if self._use_compiled_ops:
            torch.ops._C_cache_ops.hisparse_backup(
                src_cache, src_indices, self._host_cache, dst_slots
            )
        else:
            torch_hisparse_backup(src_cache, src_indices, self._host_cache, dst_slots)

    def write_raw_rows(
        self,
        rows: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        reserve_newest: bool,
    ) -> None:
        """Write already-formatted rows to host and optionally reserved slots."""
        if kv_cache.numel() == 0:
            return
        self.bind_source_cache(kv_cache)
        row_limit = self.max_num_reqs if reserve_newest else rows.shape[0]
        count = min(rows.shape[0], slot_mapping.numel(), row_limit)
        if count == 0:
            return
        rows = rows[:count].reshape(count, self.row_width).contiguous()
        global_slots = slot_mapping.reshape(-1)[:count].to(torch.long)
        if reserve_newest:
            hot_slots = self._newest_hot_slots[:count]
            self.hot_cache.index_copy_(0, hot_slots, rows)
            self._backup_rows(self.hot_cache, hot_slots, global_slots)
        else:
            src = torch.arange(count, dtype=torch.long, device=rows.device)
            self._backup_rows(rows, src, global_slots)

    def write_newest_rows(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
    ) -> None:
        if kv_cache_dtype == "fp8_ds_mla":
            from vllm import _custom_ops as ops

            self.bind_source_cache(kv_cache)
            count = min(kv_c_normed.shape[0], slot_mapping.numel(), self.max_num_reqs)
            newest_slots = self._newest_hot_slots[:count]
            ops.concat_and_cache_mla(
                kv_c_normed[:count],
                k_pe[:count].squeeze(1),
                self.hot_cache.view(-1, 1, self.row_width),
                newest_slots,
                kv_cache_dtype=kv_cache_dtype,
                scale=k_scale,
            )
            self._backup_rows(
                self.hot_cache,
                newest_slots,
                slot_mapping[:count].to(torch.long),
            )
            return
        rows = torch.cat([kv_c_normed, k_pe.squeeze(1)], dim=-1)
        self.write_raw_rows(rows, kv_cache, slot_mapping, reserve_newest=True)

    def write_rows_to_host(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
    ) -> None:
        if kv_cache_dtype == "fp8_ds_mla":
            from vllm import _custom_ops as ops

            count = min(kv_c_normed.shape[0], slot_mapping.numel())
            rows = torch.empty(
                (count, self.row_width), dtype=self.kv_dtype, device=self.device
            )
            ops.concat_and_cache_mla(
                kv_c_normed[:count],
                k_pe[:count].squeeze(1),
                rows.view(-1, 1, self.row_width),
                torch.arange(count, dtype=torch.long, device=self.device),
                kv_cache_dtype=kv_cache_dtype,
                scale=k_scale,
            )
        else:
            rows = torch.cat([kv_c_normed, k_pe.squeeze(1)], dim=-1)
        self.write_raw_rows(rows, kv_cache, slot_mapping, reserve_newest=False)

    def swap_in(
        self,
        *,
        kv_cache: torch.Tensor,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        block_size: int,
        slot_mapping: torch.Tensor | None,
        return_valid_counts: bool = False,
        produce_plan: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        if self.device_global_indices is None or self.lru_slots is None:
            raise RuntimeError("A shared HiSparse layer cannot resolve its own LRU.")
        if topk_indices.ndim == 3 and topk_indices.shape[1] == 1:
            topk_indices = topk_indices.squeeze(1)
        num_tokens, top_k = topk_indices.shape
        if top_k > self.config.device_buffer_size:
            raise ValueError(
                f"HiSparse top_k {top_k} exceeds device_buffer_size "
                f"{self.config.device_buffer_size}."
            )
        if num_tokens > self.max_num_reqs:
            raise ValueError(
                f"HiSparse got {num_tokens} rows, max_num_reqs is {self.max_num_reqs}."
            )
        self.bind_source_cache(kv_cache)
        converted = convert_req_index_to_global_index(
            req_id_per_token,
            block_table,
            topk_indices,
            block_size,
            return_valid_counts=return_valid_counts,
        )
        if return_valid_counts:
            global_indices, valid_counts = converted
        else:
            assert isinstance(converted, torch.Tensor)
            global_indices = converted
            valid_counts = None

        newest_global = (
            slot_mapping[:num_tokens].to(device=self.device, dtype=torch.int32)
            if slot_mapping is not None
            else None
        )
        if produce_plan:
            self._plan.global_indices[:num_tokens].copy_(global_indices)
            hot_indices = self._plan.hot_indices[:num_tokens]
            miss_mask = self._plan.miss_mask[:num_tokens]
        else:
            hot_indices = torch.full_like(global_indices, -1)
            miss_mask = None

        if self._use_compiled_ops:
            torch.ops._C_cache_ops.hisparse_swap_in(
                self._host_cache,
                self.hot_cache,
                global_indices,
                newest_global,
                hot_indices,
                self.device_global_indices,
                self.lru_slots,
                self.num_real_reqs,
                self.region_stride,
                miss_mask,
                self._swap_stats,
            )
        else:
            torch_hisparse_swap_in(
                self._host_cache,
                self.hot_cache,
                global_indices,
                newest_global,
                hot_indices,
                self.device_global_indices,
                self.lru_slots,
                self.num_real_reqs,
                self.region_stride,
                self.config.device_buffer_size,
                miss_mask,
                self._swap_stats,
            )

        if produce_plan:
            self._plan.valid_counts = valid_counts
        if valid_counts is None:
            return self.hot_cache_paged(block_size), hot_indices
        return self.hot_cache_paged(block_size), hot_indices, valid_counts

    def _gather_plan_into(self, num_tokens: int) -> None:
        assert self._host_cache is not None
        if self._use_compiled_ops:
            torch.ops._C_cache_ops.hisparse_gather_plan(
                self._host_cache,
                self.hot_cache,
                self._plan.global_indices[:num_tokens],
                self._plan.hot_indices[:num_tokens],
                self._plan.miss_mask[:num_tokens],
                self.num_real_reqs,
            )
        else:
            torch_hisparse_gather_plan(
                self._host_cache,
                self.hot_cache,
                self._plan.global_indices[:num_tokens],
                self._plan.hot_indices[:num_tokens],
                self._plan.miss_mask[:num_tokens],
                self.num_real_reqs,
            )

    def apply_plan(
        self,
        *,
        kv_cache: torch.Tensor,
        block_size: int,
        num_tokens: int,
        return_valid_counts: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        self.bind_source_cache(kv_cache)
        self._gather_plan_into(num_tokens)
        hot_indices = self._plan.hot_indices[:num_tokens]
        if return_valid_counts:
            if self._plan.valid_counts is None:
                raise RuntimeError("HiSparse shared plan has no valid-count tensor.")
            return (
                self.hot_cache_paged(block_size),
                hot_indices,
                self._plan.valid_counts[:num_tokens],
            )
        return self.hot_cache_paged(block_size), hot_indices


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        return torch.device("npu", npu.current_device())
    return torch.device("cpu")


def create_hisparse_coordinator(
    vllm_config: VllmConfig,
    model_top_k: int,
    *,
    row_width: int,
    kv_dtype: torch.dtype,
    device: torch.device | str | None = None,
) -> HiSparseCoordinator | None:
    config = HiSparseConfig.from_vllm_config(vllm_config, model_top_k)
    if config is None:
        return None

    hf_config = vllm_config.model_config.hf_config
    if not hasattr(hf_config, "index_topk"):
        raise ValueError("HiSparse is only supported for DSA models with index_topk.")
    if getattr(hf_config, "compress_ratios", None):
        raise ValueError(
            "This HiSparse path targets GLM-5/DeepSeek-V3.2 DSA, not "
            "compressed DeepSeek-V4 caches."
        )
    if device is None:
        device = _default_device()

    coordinator = HiSparseCoordinator(
        config=config,
        max_num_reqs=vllm_config.scheduler_config.max_num_seqs,
        row_width=row_width,
        kv_dtype=kv_dtype,
        device=device,
    )
    hot_bytes = coordinator.hot_cache.nbytes
    num_layers = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
    total_memory = None
    try:
        if coordinator.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(
                coordinator.device
            ).total_memory
        elif coordinator.device.type == "npu":
            total_memory = torch.npu.get_device_properties(  # type: ignore[attr-defined]
                coordinator.device
            ).total_memory
    except (AttributeError, RuntimeError):
        total_memory = None
    if (
        total_memory is not None
        and num_layers * hot_bytes > HOT_BUFFER_DEVICE_WARN_FRACTION * total_memory
    ):
        logger.warning_once(
            "HiSparse hot buffers need %.1f GiB (%d layers x max_num_seqs=%d "
            "x device_buffer_size=%d); lower max_num_seqs if model loading OOMs.",
            num_layers * hot_bytes / 2**30,
            num_layers,
            vllm_config.scheduler_config.max_num_seqs,
            config.device_buffer_size,
        )
    logger.info_once(
        "Enabled HiSparse host-resident sparse MLA: top_k=%d, "
        "device_buffer_size=%d, host_pool_gib=%s, backend=%s.",
        config.top_k,
        config.device_buffer_size,
        config.host_pool_gib,
        "native CUDA" if coordinator._use_compiled_ops else "PyTorch fallback",
    )
    return coordinator

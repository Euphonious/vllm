# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends.mla.hisparse import (
    HiSparseConfig,
    HiSparseCoordinator,
    get_hisparse_group_leader,
    is_hisparse_decode_batch,
    release_pinned_state,
    set_hisparse_group_leader,
)


@pytest.fixture(autouse=True)
def clean_hisparse_state():
    release_pinned_state()
    yield
    release_pinned_state()


def make_config(top_k: int = 4):
    return SimpleNamespace(
        attention_config=SimpleNamespace(
            hisparse_config={
                "host_pool_gib": 1.0,
                "device_buffer_size": 8,
            }
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(index_topk=top_k),
            get_num_layers=lambda parallel_config: 2,
        ),
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=2),
    )


def make_coordinator(*, top_k: int = 4, buffer_size: int = 8):
    return HiSparseCoordinator(
        config=HiSparseConfig(
            top_k=top_k,
            device_buffer_size=buffer_size,
            host_pool_gib=1.0,
        ),
        max_num_reqs=2,
        row_width=4,
        kv_dtype=torch.float32,
        device="cpu",
    )


def test_hisparse_config_validation():
    config = make_config()
    parsed = HiSparseConfig.from_vllm_config(config, model_top_k=4)
    assert parsed == HiSparseConfig(
        top_k=4,
        device_buffer_size=8,
        host_pool_gib=1.0,
    )

    config.attention_config.hisparse_config = {"device_buffer_size": 8}
    with pytest.raises(ValueError, match="host_pool_gib"):
        HiSparseConfig.from_vllm_config(config, model_top_k=4)

    config.attention_config.hisparse_config = {
        "host_pool_gib": float("nan"),
        "device_buffer_size": 8,
    }
    with pytest.raises(ValueError, match="finite and positive"):
        HiSparseConfig.from_vllm_config(config, model_top_k=4)

    config.attention_config.hisparse_config = {
        "host_pool_gib": 1,
        "device_buffer_size": 3,
    }
    with pytest.raises(ValueError, match="at least"):
        HiSparseConfig.from_vllm_config(config, model_top_k=4)

    config.attention_config.hisparse_config = {
        "host_pool_gib": 1,
        "device_buffer_size": 32767,
    }
    with pytest.raises(ValueError, match="int16"):
        HiSparseConfig.from_vllm_config(config, model_top_k=4)


def test_hisparse_decode_batch_detection():
    assert is_hisparse_decode_batch(max_query_len=1, num_reqs=2, num_actual_tokens=2)
    assert not is_hisparse_decode_batch(
        max_query_len=2, num_reqs=2, num_actual_tokens=4
    )
    assert not is_hisparse_decode_batch(
        max_query_len=1, num_reqs=2, num_actual_tokens=3
    )


def test_python_swap_in_hit_miss_newest_and_invalidation():
    block_size = 2
    pool = torch.arange(8 * block_size * 4, dtype=torch.float32).view(8, block_size, 4)
    flat_pool = pool.view(-1, 4)
    coordinator = make_coordinator(top_k=4, buffer_size=4)

    block_table = torch.tensor([[2, 0, 3]], dtype=torch.int32)
    req_ids = torch.tensor([0], dtype=torch.int32)
    newest_global = 3 * block_size
    slot_mapping = torch.tensor([newest_global], dtype=torch.int64)
    coordinator.write_raw_rows(
        flat_pool[newest_global].view(1, -1),
        pool,
        slot_mapping,
        reserve_newest=True,
    )

    topk = torch.tensor([[0, 3, 4, -1]], dtype=torch.int32)
    hot_cache, hot_indices = coordinator.swap_in(
        kv_cache=pool,
        req_id_per_token=req_ids,
        block_table=block_table,
        topk_indices=topk,
        block_size=block_size,
        slot_mapping=slot_mapping,
    )
    assert hot_indices[0, 3].item() == -1
    assert hot_indices[0, 2].item() == coordinator.config.device_buffer_size

    expected_global = torch.tensor([4, 1], dtype=torch.long)
    actual_rows = hot_cache.view(-1, 4)[hot_indices[0, :2].long()]
    torch.testing.assert_close(actual_rows, flat_pool[expected_global])

    old_state = coordinator.device_global_indices.clone()
    _, second_indices = coordinator.swap_in(
        kv_cache=pool,
        req_id_per_token=req_ids,
        block_table=block_table,
        topk_indices=topk,
        block_size=block_size,
        slot_mapping=slot_mapping,
    )
    torch.testing.assert_close(second_indices, hot_indices)
    torch.testing.assert_close(coordinator.device_global_indices, old_state)

    flat_pool[4].add_(1000)
    coordinator.invalidate_slots(torch.tensor([4]))
    _, refreshed = coordinator.swap_in(
        kv_cache=pool,
        req_id_per_token=req_ids,
        block_table=block_table,
        topk_indices=torch.tensor([[0, -1, -1, -1]], dtype=torch.int32),
        block_size=block_size,
        slot_mapping=slot_mapping,
    )
    torch.testing.assert_close(
        coordinator.hot_cache[refreshed[0, 0].long()], flat_pool[4]
    )


def test_python_plan_replay_gathers_layer_specific_rows():
    block_size = 2
    pool_a = torch.arange(8 * block_size * 4, dtype=torch.float32).view(
        8, block_size, 4
    )
    pool_b = pool_a + 10000
    producer = make_coordinator(top_k=4, buffer_size=8)
    shared = make_coordinator(top_k=4, buffer_size=8)
    shared.join_group(producer)

    block_table = torch.tensor([[1, 3], [2, 0]], dtype=torch.int32)
    req_ids = torch.tensor([0, 1], dtype=torch.int32)
    topk = torch.tensor([[0, 1, 3, -1], [0, 2, 3, -1]], dtype=torch.int32)

    hot_a, indices_a = producer.swap_in(
        kv_cache=pool_a,
        req_id_per_token=req_ids,
        block_table=block_table,
        topk_indices=topk,
        block_size=block_size,
        slot_mapping=None,
        produce_plan=True,
    )
    hot_b, indices_b = shared.apply_plan(
        kv_cache=pool_b,
        block_size=block_size,
        num_tokens=2,
    )
    torch.testing.assert_close(indices_a, indices_b)

    valid = indices_a >= 0
    torch.testing.assert_close(
        hot_b.view(-1, 4)[indices_b[valid].long()],
        hot_a.view(-1, 4)[indices_a[valid].long()] + 10000,
    )


def test_duplicate_topk_reuses_one_hot_slot():
    coordinator = make_coordinator(top_k=4, buffer_size=4)
    pool = torch.arange(8 * 2 * 4, dtype=torch.float32).view(8, 2, 4)
    _, hot_indices = coordinator.swap_in(
        kv_cache=pool,
        req_id_per_token=torch.tensor([0], dtype=torch.int32),
        block_table=torch.tensor([[1, 3]], dtype=torch.int32),
        topk_indices=torch.tensor([[0, 0, 1, -1]], dtype=torch.int32),
        block_size=2,
        slot_mapping=None,
    )
    assert hot_indices[0, 0].item() == hot_indices[0, 1].item()
    assert (coordinator.device_global_indices[0] == 2).sum().item() == 1


def test_release_clears_group_leader_registry():
    leader = object()
    set_hisparse_group_leader("test", leader)
    assert get_hisparse_group_leader("test") is leader
    release_pinned_state()
    assert get_hisparse_group_leader("test") is None


def test_prefill_write_is_not_truncated_to_max_num_reqs():
    coordinator = make_coordinator(top_k=4, buffer_size=8)
    pool = torch.zeros(8, 2, 4)
    rows = torch.arange(5 * 4, dtype=torch.float32).view(5, 4)
    coordinator.write_raw_rows(
        rows,
        pool,
        torch.arange(5, dtype=torch.int64),
        reserve_newest=False,
    )
    torch.testing.assert_close(pool.view(-1, 4)[:5], rows)


def test_out_of_range_global_slot_is_masked_without_cache_ownership():
    coordinator = make_coordinator(top_k=4, buffer_size=4)
    pool = torch.zeros(2, 2, 4)
    _, hot_indices = coordinator.swap_in(
        kv_cache=pool,
        req_id_per_token=torch.tensor([0], dtype=torch.int32),
        block_table=torch.tensor([[99]], dtype=torch.int32),
        topk_indices=torch.tensor([[0, -1, -1, -1]], dtype=torch.int32),
        block_size=2,
        slot_mapping=None,
    )
    assert hot_indices[0, 0].item() == -1
    assert torch.all(coordinator.device_global_indices == -1)

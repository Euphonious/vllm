# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from vllm.model_executor.models.deepseek_v2 import _should_skip_indexer_topk


def test_glm52_indexer_types_for_ten_layer_truncation():
    config = SimpleNamespace(
        indexer_types=[
            "full",
            "full",
            "full",
            "shared",
            "shared",
            "shared",
            "full",
            "shared",
            "shared",
            "shared",
        ]
    )
    assert [_should_skip_indexer_topk(config, layer_id) for layer_id in range(10)] == [
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
    ]


def test_glm52_frequency_and_offset_match_official_pattern():
    config = SimpleNamespace(
        indexer_types=None,
        index_topk_pattern=None,
        index_topk_freq=4,
        index_skip_topk_offset=3,
    )
    assert [_should_skip_indexer_topk(config, layer_id) for layer_id in range(10)] == [
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
    ]

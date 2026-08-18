# SPDX-License-Identifier: Apache-2.0

import queue
import threading
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)


class FakeStats:
    def __init__(self):
        self.failed = 0
        self.notifications = 0
        self.completed = 0

    def record_failed_transfer(self):
        self.failed += 1

    def record_failed_notification(self):
        self.notifications += 1

    def record_transfer(self, telemetry):
        self.completed += 1


class FakeNixlWrapper:
    def __init__(self):
        self.next_handle = 100
        self.prepared = []
        self.transferred = []
        self.released = []
        self.states = {}
        self.notifications = []

    def make_prepped_xfer(
        self,
        operation,
        local_handle,
        local_ids,
        remote_handle,
        remote_ids,
        notif_msg=None,
    ):
        handle = self.next_handle
        self.next_handle += 1
        self.prepared.append(
            (
                operation,
                local_handle,
                np.asarray(local_ids).tolist(),
                remote_handle,
                np.asarray(remote_ids).tolist(),
                notif_msg,
            )
        )
        return handle

    def transfer(self, handle):
        self.transferred.append(handle)

    def check_xfer_state(self, handle):
        return self.states[handle]

    def get_xfer_telemetry(self, handle):
        return {}

    def release_xfer_handle(self, handle):
        self.released.append(handle)

    def send_notif(self, agent_name, notif_msg):
        self.notifications.append((agent_name, notif_msg))


def make_worker():
    worker = object.__new__(NixlConnectorWorker)
    worker.nixl_wrapper = FakeNixlWrapper()
    worker.xfer_stats = FakeStats()
    worker._recving_transfers = defaultdict(list)
    worker._pending_recv_notifs = {}
    worker._failed_recv_pending = set()
    worker._failed_recv_reported = set()
    worker._failed_recv_lock = threading.Lock()
    worker._failed_recv_reqs = queue.Queue()
    worker._invalid_block_ids = queue.Queue()
    worker._recving_metadata = {}
    worker._is_hma_required = False
    worker._log_failure = lambda **kwargs: None
    return worker


def test_mixed_read_splits_dram_and_device_descriptors():
    worker = make_worker()
    worker._desc_is_dram_by_block_size = {64: np.array([True, True, False, False])}
    worker._desc_pos_by_block_size = {64: np.array([0, 1, 0, 1])}
    worker._dram_src_handles_by_block_size = {64: 10}

    worker._read_blocks_mixed(
        request_id="req",
        local_block_size_key=64,
        local_device_handle=20,
        remote_xfer_side_handle=30,
        local_block_descs_ids=np.array([0, 2, 1, 3]),
        remote_block_descs_ids=np.array([10, 12, 11, 13]),
        notif_agent="producer",
        notif_id=b"done",
    )

    assert worker.nixl_wrapper.prepared == [
        ("READ", 10, [0, 1], 30, [10, 11], None),
        ("READ", 20, [0, 1], 30, [12, 13], None),
    ]
    assert worker.nixl_wrapper.transferred == [100, 101]
    assert worker._recving_transfers["req"] == [100, 101]
    assert worker._pending_recv_notifs["req"] == [("producer", b"done")]


def test_split_read_notifies_only_after_all_handles_finish():
    worker = make_worker()
    worker._recving_transfers["req"] = [1, 2]
    worker._pending_recv_notifs["req"] = [("producer", b"done")]
    worker.nixl_wrapper.states = {1: "DONE", 2: "DONE"}

    done = worker._pop_done_transfers(worker._recving_transfers)

    assert done == {"req"}
    assert worker.nixl_wrapper.notifications == [("producer", b"done")]
    assert worker.nixl_wrapper.released == [1, 2]
    assert worker.xfer_stats.completed == 2


def test_split_read_failure_waits_for_live_sibling_before_reporting():
    worker = make_worker()
    worker._recving_transfers["req"] = [1, 2]
    worker._pending_recv_notifs["req"] = [("producer", b"done")]
    worker._recving_metadata["req"] = SimpleNamespace(local_block_ids=[[7, 8]])
    worker.nixl_wrapper.states = {1: "ERR", 2: "PROC"}

    done = worker._pop_done_transfers(worker._recving_transfers)
    assert done == set()
    assert worker._recving_transfers["req"] == [2]
    assert worker._failed_recv_reqs.empty()
    assert worker._invalid_block_ids.empty()

    worker.nixl_wrapper.states[2] = "DONE"
    done = worker._pop_done_transfers(worker._recving_transfers)
    assert done == set()
    assert worker._failed_recv_reqs.get_nowait() == "req"
    assert worker._invalid_block_ids.get_nowait() == {7, 8}
    assert worker.nixl_wrapper.notifications == []

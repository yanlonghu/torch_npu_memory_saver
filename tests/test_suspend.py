"""Exercise worker-visible failures at the Python/native boundary."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from torch_npu_memory_saver import saver
from torch_npu_memory_saver.state import PoolState


def test_scoped_allocator_preserves_other_options(monkeypatch):
    memory = Mock()
    monkeypatch.setenv(
        "PYTORCH_NPU_ALLOC_CONF",
        "base_addr_aligned_kb:8, expandable_segments:True, segment_size_mb:64, "
        "roundup_power2_divisions:[256:0, >:0], max_non_split_rounding_mb:128",
    )
    setter = saver._allocator_mode_setter(memory)
    for setting in ("expandable_segments:False", "expandable_segments:True"):
        setter(setting)
        memory._set_allocator_settings.assert_called_with(
            setting + ",max_non_split_rounding_mb:128"
        )


@pytest.mark.parametrize("rounding", ["4", "[256:0, >:4]"])
def test_nonrestorable_rounding_stops_before_switch(monkeypatch, rounding):
    memory = Mock()
    monkeypatch.setenv(
        "PYTORCH_NPU_ALLOC_CONF",
        f"expandable_segments:True,roundup_power2_divisions:{rounding}",
    )
    with pytest.raises(RuntimeError, match="cannot preserve custom roundup"):
        saver._allocator_mode_setter(memory)
    memory._set_allocator_settings.assert_not_called()
    monkeypatch.setenv(
        "PYTORCH_NPU_ALLOC_CONF",
        f"expandable_segments:False,roundup_power2_divisions:{rounding}",
    )
    assert saver._allocator_mode_setter(memory) is None


@pytest.mark.parametrize("operation", ["assert_active", "pause", "resume"])
def test_allocator_restore_failure_blocks_queued_saver_call(monkeypatch, operation):
    memory = Mock()
    memory.use_mem_pool.return_value = nullcontext()
    memory._set_allocator_settings.side_effect = [None, RuntimeError("restore failed")]
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setitem(sys.modules, "torch_npu.npu", SimpleNamespace(memory=memory))
    monkeypatch.setattr(saver.torch, "npu", Mock(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(saver, "_library_path", lambda: "test-library")
    monkeypatch.setattr(saver, "NativeBackend", Mock())
    device = saver.DeviceState(0)
    monkeypatch.setitem(saver._states, os.getpid(), device)
    controller = saver.NpuMemorySaver()
    lock, waiting = device.state.lock, Event()

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                waiting.set()  # Another thread still owns the real pool lock.
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    device.state.lock = ObservedLock()
    if operation == "resume":
        device.state.paused.add("kv_cache")
    paused_before = device.state.paused.copy()
    args = () if operation == "assert_active" else ("kv_cache",)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError, match="restore failed"):
            with controller.region("weights", enable_cpu_backup=True):
                queued = worker.submit(getattr(controller, operation), *args)
                assert waiting.wait(timeout=5), "caller did not reach the held pool lock"
        with pytest.raises(RuntimeError, match="restart this worker"):
            queued.result(timeout=5)
    with pytest.raises(RuntimeError, match="restart this worker"):
        controller.assert_active()
    device.native.pause.assert_not_called()
    device.native.resume.assert_not_called()
    saver.torch.npu.synchronize.assert_not_called()
    assert device.state.paused == paused_before
    assert not device.state.failed


def test_cache_trim_callback_fault_fails_pause(monkeypatch):
    library = Mock()
    library.saver_abi_version.return_value = 5
    library.saver_pause.return_value = 0
    library.saver_has_callback_fault.return_value = 0
    library.saver_stats.return_value = b'{"blocks":[{"phase":"paused","tag":"weights"}],"callback_error":"free failed"}'
    monkeypatch.setattr(saver.ctypes, "CDLL", lambda _: library)
    backend = saver.NativeBackend("test")
    state = PoolState(backend=backend, make_pool=Mock(), synchronize=Mock())

    def empty_cache():
        library.saver_has_callback_fault.return_value = 1

    monkeypatch.setattr(
        saver.torch, "npu", SimpleNamespace(empty_cache=empty_cache), raising=False
    )
    with pytest.raises(RuntimeError, match="restart this worker: free failed"):
        state.pause("weights")
    with pytest.raises(RuntimeError, match="Memory is unavailable"):
        state.assert_active()


def test_keep_communicator_alive_until_native_detach_succeeds(monkeypatch):
    native = Mock()
    native.close_hccl.side_effect = [RuntimeError("detach failed"), None]
    communicator = object()
    state = SimpleNamespace(
        native=native, synchronize=lambda: None, hccl_group=communicator
    )
    monkeypatch.setitem(saver._states, os.getpid(), state)
    controller = saver.NpuMemorySaver()

    with pytest.raises(RuntimeError, match="detach failed"):
        controller.close_hccl()
    assert state.hccl_group is communicator
    controller.close_hccl()
    assert state.hccl_group is None
    controller.close_hccl()
    assert native.close_hccl.call_count == 2

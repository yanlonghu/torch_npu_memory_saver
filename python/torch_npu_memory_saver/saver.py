# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Single-rank Ascend memory saver for PTA 2.9 on CANN 9."""

import ctypes
import json
import os
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import RLock

import torch

from torch_npu_memory_saver.state import (
    AllocationPolicy,
    OwnedPool,
    PoolKey,
    PoolState,
)


def _check_caching_allocator() -> None:
    if os.environ.get("PYTORCH_NO_NPU_MEMORY_CACHING", "").strip() == "1":
        raise RuntimeError(
            "Ascend memory saver requires PYTORCH_NO_NPU_MEMORY_CACHING=0 "
            "or unset so managed MemPools receive allocations"
        )


def _allocator_mode_setter(memory):
    """Resolve the startup mode and preserve settings changed by PTA's setter."""
    config = os.environ.get("PYTORCH_NPU_ALLOC_CONF", "").replace(" ", "")
    # Top-level options have named keys. Commas inside rounding tables are
    # followed by numeric boundaries or `>` and belong to the same value.
    options = [field.partition(":") for field in re.split(r",(?=[a-zA-Z_])", config)]
    mode = next(
        (value for key, _, value in reversed(options) if key == "expandable_segments"),
        None,
    )
    if mode == "False":
        return None
    if mode != "True":
        raise RuntimeError(
            "Set PYTORCH_NPU_ALLOC_CONF with expandable_segments:True or "
            "expandable_segments:False before startup"
        )
    setter = getattr(memory, "_set_allocator_settings", None)
    if not callable(setter):
        raise RuntimeError("This PTA build cannot switch expandable segments")

    extra = ""
    for key, _, value in options:
        if key == "roundup_power2_divisions":
            # Both supported PTA parsers reset the table on every switch and
            # their runtime setters cannot restore it. An all-zero table is safe.
            counts = (
                re.findall(r":([0-9]+)", value) if value.startswith("[") else [value]
            )
            if any(int(count) != 0 for count in counts):
                raise RuntimeError(
                    "PTA cannot preserve custom roundup_power2_divisions when "
                    "switching expandable_segments; use expandable_segments:False "
                    "to keep custom rounding"
                )
        elif key == "max_non_split_rounding_mb":
            # PTA builds accepting this option reset it to the large segment
            # size on each switch unless it is included in that same call.
            extra = f",{key}:{value}"
    return lambda setting: setter(setting + extra)


def _library_path() -> str:
    value = os.environ.get("TORCH_NPU_MEMORY_SAVER_LIBRARY")
    if not value:
        value = str(Path(__file__).parent / "lib" / "libascend_memory_saver.so")
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise RuntimeError(
            f"Expected an existing absolute saver library path: {value!r}"
        )
    return str(path)


class NativeBackend:
    def __init__(self, library: str):
        self.library = ctypes.CDLL(library)
        self._trimmed_tags: set[str] = set()
        self._hccl_library: ctypes.CDLL | None = None
        try:
            abi_version = self.library.saver_abi_version
        except AttributeError as exc:
            raise RuntimeError(
                f"Ascend memory saver requires native ABI 5; rebuild {library!r}"
            ) from exc
        abi_version.argtypes = []
        abi_version.restype = ctypes.c_int
        version = abi_version()
        if version != 5:
            raise RuntimeError(
                "Ascend memory saver requires native ABI 5 with KV content backup "
                "and fail-closed HCCL "
                f"registration; loaded ABI {version} from {library!r}. "
                "Rebuild the native library from the same revision as the Python code"
            )
        self.library.saver_has_callback_fault.argtypes = []
        self.library.saver_has_callback_fault.restype = ctypes.c_int
        for name in ("saver_pause", "saver_resume"):
            operation = getattr(self.library, name)
            operation.argtypes = [ctypes.c_char_p]
            operation.restype = ctypes.c_int
        for name in ("saver_last_error", "saver_stats"):
            operation = getattr(self.library, name)
            operation.argtypes = []
            operation.restype = ctypes.c_char_p

    def configure_hccl(self, communicator: int) -> None:
        self._hccl_library = ctypes.CDLL("libhccl.so")
        configure = self.library.saver_configure_hccl
        configure.argtypes = [ctypes.c_void_p] * 5
        configure.restype = ctypes.c_int
        functions = (
            "HcclCommSetMemoryRange",
            "HcclCommUnsetMemoryRange",
            "HcclCommActivateCommMemory",
            "HcclCommDeactivateCommMemory",
        )
        addresses = [
            ctypes.cast(getattr(self._hccl_library, name), ctypes.c_void_p)
            for name in functions
        ]
        if configure(communicator, *addresses) != 0:
            raise RuntimeError(self.library.saver_last_error().decode(errors="replace"))

    def close_hccl(self) -> None:
        close = self.library.saver_close_hccl
        close.argtypes = []
        close.restype = ctypes.c_int
        if close() != 0:
            raise RuntimeError(self.library.saver_last_error().decode(errors="replace"))
        self._hccl_library = None

    def check_health(self) -> None:
        if self.library.saver_has_callback_fault():
            error = self.stats().get("callback_error", "diagnostic unavailable")
            raise RuntimeError(
                f"Ascend allocator callback failed; restart this worker: {error}"
            )

    def _call(self, operation, tag: str | None) -> None:
        self.check_health()
        if operation(None if tag is None else tag.encode()) != 0:
            message = self.library.saver_last_error().decode(errors="replace")
            raise RuntimeError(f"Ascend memory transition failed: {message}")
        self.check_health()

    def pause(self, tag: str | None) -> None:
        self._call(self.library.saver_pause, tag)
        if self._trimmed_tags:
            return
        # Eager workers can have no graph allocation. Use the actual segments.
        blocks = self.stats()["blocks"]
        if blocks and all(block["phase"] == "paused" for block in blocks):
            torch.npu.empty_cache()
            # A void allocator callback can record a failure without raising here.
            self.check_health()
            self._trimmed_tags = {block["tag"] for block in blocks}

    def resume(self, tag: str | None) -> None:
        if tag is None or tag in self._trimmed_tags:
            # A failed native resume can still restore some mappings.
            self._trimmed_tags.clear()
        self._call(self.library.saver_resume, tag)

    def stats(self) -> dict:
        return json.loads(self.library.saver_stats().decode())


class DeviceState:
    def __init__(self, device: int):
        _check_caching_allocator()
        # Import only in the worker, after its device has been selected.
        try:
            from torch_npu.npu import memory

            self.pluggable_allocator = memory.NPUPluggableAllocator
            self.mem_pool = memory.MemPool
            self.use_mem_pool = memory.use_mem_pool
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "Ascend memory saver requires the PTA pluggable allocator and "
                "MemPool APIs documented in torch_npu_memory_saver/README.md"
            ) from exc
        self.set_allocator_mode = _allocator_mode_setter(memory)
        self.device = device
        self.library_path = _library_path()
        self.native = NativeBackend(self.library_path)
        self.hccl_group: "torch.distributed.ProcessGroup | None" = None
        self.state = PoolState(
            backend=self.native, make_pool=self.make_pool, synchronize=self.synchronize
        )

    def synchronize(self) -> None:
        if torch.npu.current_device() != self.device:
            raise RuntimeError("Ascend memory saver cannot switch devices")
        torch.npu.synchronize()

    @contextmanager
    def managed_pool_mode(self, owned: OwnedPool | None):
        # PoolState.region holds the worker's gate through route/capture teardown.
        # Resident allocations and ordinary inference retain the caller's mode.
        if owned is None or self.set_allocator_mode is None:
            yield
            return
        try:
            self.set_allocator_mode("expandable_segments:False")
            yield
        finally:
            try:
                self.set_allocator_mode("expandable_segments:True")
            except BaseException:
                # PoolState.region still holds the lock that queued callers must acquire.
                self.state.allocator_fault = True
                raise

    def make_pool(self, key: PoolKey) -> OwnedPool:
        names = {
            ("weights", AllocationPolicy.CPU_BACKUP): "weights_backup_malloc",
            ("weights", AllocationPolicy.DISCARD): "weights_discard_malloc",
            ("kv_cache", AllocationPolicy.DISCARD): "kv_malloc",
            ("kv_cache", AllocationPolicy.CPU_BACKUP): "kv_backup_malloc",
            ("acl_graph", AllocationPolicy.CPU_BACKUP): "graph_backup_malloc",
            ("acl_graph", AllocationPolicy.DISCARD): "graph_discard_malloc",
        }
        try:
            symbol = names[(key.tag, key.policy)]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported Ascend allocation policy for {key.tag}: {key.policy}"
            ) from exc
        allocator = self.pluggable_allocator(self.library_path, symbol, "saver_free")
        return OwnedPool(allocator, self.mem_pool(allocator.allocator()))


# Multiple adapters in a worker must share pool IDs and the pause gate.
_states: dict[int, DeviceState] = {}
_state_lock = RLock()


class NpuMemorySaver:
    """Single-process managed pools; callers own scheduling and rank agreement."""

    def _state(self) -> DeviceState:
        pid = os.getpid()
        device = torch.npu.current_device()
        with _state_lock:
            if pid not in _states:
                _states[pid] = DeviceState(device)
            state = _states[pid]
        if state.device != device:
            raise RuntimeError(
                "Ascend memory saver supports one NPU device per process"
            )
        state.state.check_allocator_health()
        state.native.check_health()
        return state

    @contextmanager
    def configure_subprocess(self):
        _check_caching_allocator()
        _library_path()
        yield

    def configure_hccl(self, group: "torch.distributed.ProcessGroup") -> None:
        """Bind a local HCCL domain before managed allocations can be registered implicitly."""
        import torch.distributed as dist

        state = self._state()
        with _state_lock:
            if state.hccl_group is not None:
                raise RuntimeError("HCCL memory registration is already configured")
            marker = torch.ones(
                1, dtype=torch.float32, device=torch.device("npu", state.device)
            )
            dist.all_reduce(marker, group=group)
            state.synchronize()
            backend = group._get_backend(marker.device)
            state.hccl_group = group  # Keep the communicator alive through cleanup.
            state.native.configure_hccl(backend.get_hccl_comm(state.device))

    def close_hccl(self) -> None:
        """Keep the communicator alive until the native detach succeeds."""
        # The native allocator decides whether registration state permits cleanup.
        with _state_lock:
            state = _states.get(os.getpid())
            if state is not None and state.hccl_group is not None:
                state.synchronize()
                state.native.close_hccl()
                state.hccl_group = None

    def region(self, tag: str | None = None, enable_cpu_backup: bool = False):
        if tag is None:
            raise ValueError("Ascend allocations require an explicit memory tag")
        policy = (
            AllocationPolicy.CPU_BACKUP
            if enable_cpu_backup
            else AllocationPolicy.DISCARD
        )
        return self.allocation_region(PoolKey(tag, policy, tag))

    @contextmanager
    def allocation_region(self, key: PoolKey):
        state = self._state()
        with state.state.region(key) as owned:
            route = state.use_mem_pool(owned.pool) if owned else nullcontext()
            with state.managed_pool_mode(owned), route:
                yield
        state.native.check_health()

    @contextmanager
    def npu_graph(
        self,
        graph,
        *,
        pool,
        stream,
        tag: str,
        policy: str,
        pool_scope: str,
        auto_dispatch_capture: bool,
    ):
        state = self._state()
        key = PoolKey(tag, AllocationPolicy(policy), pool_scope)
        with state.state.region(key) as owned:
            selected = state.state.graph_pool(owned=owned, requested=pool)
            with state.managed_pool_mode(owned), torch.npu.graph(
                graph,
                pool=selected,
                stream=stream,
                auto_dispatch_capture=auto_dispatch_capture,
            ):
                yield
        state.native.check_health()

    def pause(self, tag: str | None = None):
        self._state().state.pause(tag)

    def resume(self, tag: str | None = None):
        self._state().state.resume(tag)

    def assert_active(self):
        self._state().state.assert_active()

    def stats(self):
        return self._state().native.stats()

    def validate_allocations(self, allocations, *, graphs) -> None:
        """Validate (tag, name, pointer, byte_size) storage ranges and graph pools.

        Call after capture/allocation has finished. Raises on unmanaged storage.
        The caller decides which live tensors and graphs must be managed.
        """
        state = self._state()
        state.synchronize()
        state.native.check_health()
        blocks = state.native.stats()["blocks"]

        def require_managed(tag: str, name: str, pointer: int, size: int) -> None:
            for block in blocks:
                base = int(block["ptr"], 16)
                if (
                    block["tag"] == tag
                    and block["device"] == state.device
                    and block["phase"] == "active"
                    and block["reserved"]
                    and block["physical_live"]
                    and block["mapped"]
                    and block["contents_valid"]
                    and base <= pointer
                    and pointer + size <= base + block["aligned_bytes"]
                ):
                    return
            raise RuntimeError(
                f"Ascend memory saver {tag} storage {name!r} at "
                f"{pointer:#x} ({size} bytes) bypassed its live managed pool"
            )

        for tag, name, pointer, size in allocations:
            require_managed(tag, name, pointer, size)

        graph_pools = {graph.pool() for graph in graphs}
        if graph_pools:
            owned = {
                pool.pool.id
                for key, pool in state.state.pools.items()
                if key.tag == "acl_graph"
            }
            if not graph_pools <= owned:
                raise RuntimeError("ACL Graph capture bypassed its owned managed pool")
            # PTA retains graph scratch in its pool after Python tensors die.
            for segment in torch.npu.memory_snapshot():
                pool = tuple(segment["segment_pool_id"])
                if segment["device"] != state.device or pool not in graph_pools:
                    continue
                require_managed(
                    "acl_graph", str(pool), segment["address"], segment["total_size"]
                )
        state.native.check_health()

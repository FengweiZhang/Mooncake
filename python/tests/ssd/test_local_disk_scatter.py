"""Scatter from a real offload bucket with an isolated, offload-enabled master.

Set MASTER_SERVER and MOONCAKE_OFFLOAD_FILE_STORAGE_PATH. Use PutEnd offload,
no promotion, bucket storage and MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS=true.
"""

import ctypes
import os
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from zlib import crc32

from mooncake.store import MooncakeDistributedStore, ReplicaStatus

PAGE = 4096
TENANT = "default"
# The packed bucket includes the tenant, separator and key before each value.
VALUES = [b"".join(bytes([4 * i + j]) * PAGE for j in range(4)) for i in range(4)]
OFFSETS = [[(8 * i + j) * PAGE for j in (5, 1)] for i in range(4)]
SIZES = [[2 * PAGE, 2 * PAGE] for _ in VALUES]
GUARD = b"\xa5" * (32 * PAGE)
XFER_CONFIG = os.getenv("TUTTI_XFER_CONFIG")
GPU_XFER_CONFIG = os.getenv("TUTTI_XFER_GPU_CONFIG")


def expected_bytes():
    data = bytearray(GUARD)
    for value, offsets, sizes in zip(VALUES, OFFSETS, SIZES):
        cursor = 0
        for start, size in zip(offsets, sizes):
            data[start : start + size] = value[cursor : cursor + size]
            cursor += size
    return data


@unittest.skipUnless(os.getenv("MOONCAKE_OFFLOAD_FILE_STORAGE_PATH"), "needs SSD")
class OffloadStore(unittest.TestCase):
    def setUp(self):
        root = os.environ["MOONCAKE_OFFLOAD_FILE_STORAGE_PATH"]
        directory = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        suffix = uuid.uuid4().hex[:8]
        self.keys = [
            f"kv-{suffix}-{i}".ljust(PAGE - len(TENANT) - 1, "_")
            for i in range(len(VALUES))
        ]
        self.store = MooncakeDistributedStore()
        self.addCleanup(self.store.close)
        self.config = {
            "local_hostname": "127.0.0.1",
            "metadata_server": "P2PHANDSHAKE",
            "global_segment_size": 0,
            "local_buffer_size": 32 << 20,
            "protocol": "tcp",
            "rdma_devices": "",
            "master_server_addr": os.environ["MASTER_SERVER"],
            "enable_ssd_offload": True,
            "ssd_offload_path": str(self.path),
            "tenant_id": TENANT,
        }

    def wait_for_disk(self, keys):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            replicas = self.store.batch_get_replica_desc(keys)
            if all(
                any(
                    r.is_local_disk_replica() and r.status == ReplicaStatus.COMPLETE
                    for r in replicas.get(key, ())
                )
                for key in keys
            ):
                return
            time.sleep(0.1)
        self.fail("waiting for LOCAL_DISK replicas timed out")

    def offload(self, values=VALUES):
        segment = self.store.allocate_and_mount_segment(32 << 20)
        self.assertEqual(segment["ret"], 0)
        for key, value in zip(self.keys, values, strict=True):
            self.assertEqual(self.store.put(key, value), 0)
        self.wait_for_disk(self.keys)
        return segment["segment_ids"]

    def check_buckets(self):
        replicas = self.store.batch_get_replica_desc(self.keys)
        buckets = {p: p.read_bytes() for p in self.path.rglob("*.bucket")}
        owners = set()
        for key, value, offsets in zip(self.keys, VALUES, OFFSETS):
            (replica,) = replicas[key]
            self.assertTrue(replica.is_local_disk_replica())
            self.assertEqual(replica.status, ReplicaStatus.COMPLETE)
            disk = replica.get_local_disk_descriptor()
            owners.add((disk.client_id, disk.transport_endpoint))
            self.assertEqual(disk.object_size, len(value))
            prefix = f"{TENANT}\0{key}".encode()
            ((path, start),) = [
                (p, raw.index(prefix) + len(prefix))
                for p, raw in buckets.items()
                if prefix in raw
            ]
            self.assertEqual(start % PAGE, 0)
            self.assertEqual(buckets[path][start : start + len(value)], value)
            print(
                key.rstrip("_"),
                disk.client_id,
                disk.transport_endpoint,
                path.name,
                start,
                len(value),
                offsets,
            )
        self.assertEqual(len(owners), 1)

    def setup_direct(self, use_dict, gpu=False):
        self.cuda = ctypes.CDLL("libcudart.so")
        self.assertEqual(self.cuda.cudaSetDevice(0), 0)
        self.config.update(
            kv_transfer_mode="tutti_xfer_required",
            tutti_xfer_config_path=GPU_XFER_CONFIG if gpu else XFER_CONFIG,
            tutti_xfer_initiator="gpu" if gpu else "cpu",
        )
        status = (
            self.store.setup(self.config)
            if use_dict
            else self.store.setup(**self.config)
        )
        self.assertEqual(status, 0)
        ptr = ctypes.c_void_p()
        self.assertEqual(self.cuda.cudaMalloc(ctypes.byref(ptr), len(GUARD) + 65536), 0)
        self.addCleanup(self.cuda.cudaFree, ptr)
        self.addCleanup(self.store.close)
        base = (ptr.value + 65535) & ~65535
        self.assertEqual(self.store.register_buffer(base, len(GUARD)), 0)
        return base

    def wait_for_gpu_batch(self, handle):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            result = self.store.query_batch_get(handle)
            if result is not None:
                return result
            time.sleep(0.001)
        self.fail("GPU GET did not reach terminal state")

    def stream(self):
        stream = ctypes.c_void_p()
        self.assertEqual(
            self.cuda.cudaStreamCreateWithFlags(ctypes.byref(stream), 1), 0
        )
        self.addCleanup(self.cuda.cudaStreamDestroy, stream)
        return stream

    @contextmanager
    def gate(self, stream):
        driver = ctypes.CDLL("libcuda.so.1")
        gate = ctypes.c_void_p()
        self.assertEqual(self.cuda.cudaHostAlloc(ctypes.byref(gate), 4, 2), 0)
        word = ctypes.c_uint32.from_address(gate.value)
        word.value = 0
        timed_out = threading.Event()

        def release():
            word.value = 1

        def expire():
            timed_out.set()
            release()

        timeout = threading.Timer(10, expire)
        timeout.start()
        try:
            self.assertEqual(driver.cuStreamWaitValue32_v2(stream, gate, 1, 1), 0)
            yield release
            self.assertFalse(timed_out.is_set(), "stream gate timed out")
        finally:
            release()
            timeout.cancel()
            timeout.join()
            self.assertEqual(self.cuda.cudaStreamSynchronize(stream), 0)
            self.assertEqual(self.cuda.cudaFreeHost(gate), 0)


class LocalDiskScatter(OffloadStore):
    @unittest.skipUnless(XFER_CONFIG, "needs a reserved GPU and tutti-xfer")
    def test_registration(self):
        base = self.setup_direct(use_dict=False)
        self.assertEqual(self.store.register_buffer(base, len(GUARD)), 0)
        self.assertLess(self.store.register_buffer(base + PAGE, PAGE), 0)
        self.assertEqual(self.store.unregister_buffer(base), 0)
        self.assertLess(self.store.unregister_buffer(base), 0)
        self.assertLess(self.store.register_buffer(base, len(GUARD) - 1), 0)
        self.assertEqual(self.store.register_buffer(base, len(GUARD)), 0)
        self.assertEqual(self.store.close(), 0)

    @unittest.skipUnless(XFER_CONFIG, "needs a reserved GPU and tutti-xfer")
    def test_local_ssd_lookup(self):
        base = self.setup_direct(use_dict=True)
        self.keys = [f"model@tp_rank:0@group:0@{uuid.uuid4().hex}" for _ in VALUES]
        self.offload()
        for lookup in (
            self.store.batch_probe_local_ssd,
            self.store.batch_is_exist_local_ssd,
        ):
            self.assertEqual(lookup(self.keys + ["missing"]), [1, 1, 1, 1, 0])
        for key, value in zip(self.keys, VALUES):
            self.assertEqual(
                self.store.batch_get_into_multi_buffers(
                    [key], [[base]], [[len(value)]]
                ),
                [len(value)],
            )
            actual = ctypes.create_string_buffer(len(value))
            self.assertEqual(
                self.cuda.cudaMemcpy(actual, ctypes.c_void_p(base), len(value), 2), 0
            )
            self.assertEqual(actual.raw, value)
        for path in self.path.rglob("*.bucket"):
            path.write_bytes(b"")
        self.assertEqual(self.store.batch_probe_local_ssd(self.keys), [0] * 4)
        self.assertEqual(self.store.batch_is_exist_local_ssd(self.keys), [0] * 4)

    @unittest.skipUnless(XFER_CONFIG, "needs a reserved GPU and tutti-xfer")
    def test_direct(self):
        # Two CPU QPs, four contexts per request, at least three request slots.
        base = self.setup_direct(use_dict=True)
        addrs = [[base + offset for offset in row] for row in OFFSETS]
        segments = self.offload()
        plan = self.store.plan_get_batches
        get = self.store.batch_get_into_multi_buffers
        self.assertEqual(
            self.cuda.cudaMemset(ctypes.c_void_p(base), 0xA5, len(GUARD)), 0
        )
        self.assertEqual(self.cuda.cudaDeviceSynchronize(), 0)
        self.assertTrue(
            any(
                r.is_memory_replica() for r in self.store.get_replica_desc(self.keys[0])
            )
        )
        self.assertEqual(get(self.keys[:1], addrs[:1], SIZES[:1]), [4 * PAGE])
        cursor = 0
        for address, size in zip(addrs[0], SIZES[0]):
            actual = ctypes.create_string_buffer(size)
            self.assertEqual(
                self.cuda.cudaMemcpy(actual, ctypes.c_void_p(address), size, 2), 0
            )
            self.assertEqual(actual.raw, VALUES[0][cursor : cursor + size])
            cursor += size
        large = "large".ljust(len(self.keys[0]), "_")
        self.assertEqual(self.store.put(large, b"l" * (5 * PAGE)), 0)
        self.wait_for_disk([large])
        self.assertEqual(self.store.unmount_and_free_segment(segments), 0)
        self.check_buckets()
        too_many = plan([large], [[base + i * PAGE for i in range(5)]], [[PAGE] * 5])
        self.assertEqual(too_many.errors, {0: -10})
        self.assertFalse(too_many.batches)

        invalid = plan(
            self.keys,
            [[base + 1], [base], [base + len(GUARD)], [base]],
            [[4 * PAGE], [PAGE], [4 * PAGE], [PAGE - 1]],
        )
        self.assertEqual(list(invalid.errors), list(range(4)))
        self.assertFalse(invalid.batches)
        mixed = plan(
            [self.keys[0], "missing", self.keys[0], self.keys[1]],
            [addrs[0], [], addrs[1], addrs[0]],
            [SIZES[0], [], SIZES[1], SIZES[0]],
        )
        self.assertEqual(list(mixed.errors), [1, 3])
        self.assertEqual(mixed.batches[0].indices, [0, 2])
        self.assertEqual(get(mixed.batches[0]), [4 * PAGE] * 2)
        self.assertTrue(all(x < 0 for x in get(mixed.batches[0])))
        self.assertEqual(get(self.keys, addrs, SIZES), [-10] * 4)
        full = plan(self.keys, addrs, SIZES)
        self.assertEqual([b.indices for b in full.batches], [[0, 1], [2, 3]])
        self.assertFalse(full.errors)
        self.assertEqual(self.store.unregister_buffer(base), 0)
        self.assertEqual(self.store.register_buffer(base, len(GUARD)), 0)
        self.assertTrue(all(x < 0 for x in get(full.batches[0])))

        barrier = threading.Barrier(3, timeout=10)

        def submit(batch, qps):
            barrier.wait()
            return get(batch, allowed_qps=qps)

        with ThreadPoolExecutor(max_workers=3) as pool:
            for _ in range(8):
                batches = [
                    plan(self.keys[i:j], addrs[i:j], SIZES[i:j]).batches[0]
                    for i, j in ((0, 2), (2, 3), (3, 4))
                ]
                results = list(pool.map(submit, batches, [[0, 1], [1], [0]]))
                self.assertEqual(results, [[4 * PAGE] * 2, [4 * PAGE], [4 * PAGE]])
            batch = plan(self.keys[:1], addrs[:1], SIZES[:1]).batches[0]
            repeated = list(pool.map(submit, [batch] * 3, [[0, 1], [1], [0]]))
            self.assertEqual(repeated.count([4 * PAGE]), 1)
        self.assertEqual(
            get(self.keys[:1], addrs[:1], [[2 * PAGE, 3 * PAGE]]), [4 * PAGE]
        )
        target = ctypes.create_string_buffer(len(GUARD))
        self.assertEqual(
            self.cuda.cudaMemcpy(target, ctypes.c_void_p(base), len(GUARD), 2), 0
        )
        self.assertEqual(target.raw, expected_bytes())

        old = plan(self.keys, addrs, SIZES)
        for path in self.path.rglob("*.bucket"):
            replacement = path.with_suffix(".new")
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        for batch in old.batches:
            self.assertTrue(all(x < 0 for x in get(batch)))
        self.assertTrue(all(x < 0 for x in get(full.batches[1])))
        self.assertEqual(get(self.keys[:1], addrs[:1], SIZES[:1]), [4 * PAGE])
        self.assertEqual(self.store.close(), 0)
        self.assertTrue(all(x < 0 for x in get(full.batches[1])))

    @unittest.skipUnless(
        GPU_XFER_CONFIG, "needs a reserved GPU with a GPU-QP tutti-xfer config"
    )
    def test_gpu_submit_query(self):
        base = self.setup_direct(use_dict=True, gpu=True)
        addrs = [[base + offset for offset in row] for row in OFFSETS]
        segments = self.offload()
        self.assertEqual(self.store.unmount_and_free_segment(segments), 0)
        self.assertEqual(
            self.cuda.cudaMemset(ctypes.c_void_p(base), 0xA5, len(GUARD)), 0
        )
        self.assertEqual(self.cuda.cudaDeviceSynchronize(), 0)

        plan = self.store.plan_get_batches(self.keys, addrs, SIZES)
        self.assertFalse(plan.errors)
        self.assertEqual([batch.indices for batch in plan.batches], [[0, 1], [2, 3]])

        streams = [self.stream(), self.stream()]

        submit = self.store.submit_batch_get_into_multi_buffers
        query = self.store.query_batch_get
        # Warm up lazy CUDA module loading before gating stream A.
        warmup = submit(self.keys[:1], addrs[:1], SIZES[:1], streams[0].value)
        self.assertEqual(self.wait_for_gpu_batch(warmup), [4 * PAGE])
        with self.gate(streams[0]):
            a, b = [
                submit(batch, stream.value, [0])
                for batch, stream in zip(plan.batches, streams, strict=True)
            ]
            self.assertIsNone(query(a))
            self.assertLess(MooncakeDistributedStore().query_batch_get(a)[0], 0)
            self.assertLess(self.store.unregister_buffer(base), 0)
        for handle in (a, b):
            self.assertEqual(self.wait_for_gpu_batch(handle), [4 * PAGE] * 2)
            self.assertEqual(query(handle), [4 * PAGE] * 2)
        self.assertEqual(self.cuda.cudaDeviceSynchronize(), 0)
        target = ctypes.create_string_buffer(len(GUARD))
        self.assertEqual(
            self.cuda.cudaMemcpy(target, ctypes.c_void_p(base), len(GUARD), 2), 0
        )
        self.assertEqual(target.raw, expected_bytes())

        invalid = self.store.plan_get_batches(self.keys[:1], addrs[:1], SIZES[:1])
        bad_qp = self.store.submit_batch_get_into_multi_buffers(
            invalid.batches[0], streams[0].value, [99]
        )
        self.assertLess(bad_qp, 0)
        stream = streams[0].value
        self.assertEqual(query(submit(self.keys, addrs, SIZES, stream)), [-10] * 4)
        mixed = submit(
            [self.keys[0], "missing"], [addrs[0], []], [SIZES[0], []], stream
        )
        self.assertEqual(self.wait_for_gpu_batch(mixed), [4 * PAGE, -704])

        raced = self.store.plan_get_batches(self.keys[:1], addrs[:1], SIZES[:1])
        batch = raced.batches[0]
        with ThreadPoolExecutor(max_workers=4) as pool:
            attempts = list(
                pool.map(
                    lambda stream: self.store.submit_batch_get_into_multi_buffers(
                        batch, stream, [0]
                    ),
                    [stream.value for stream in streams] * 2,
                )
            )
        winners = [handle for handle in attempts if not isinstance(handle, int)]
        self.assertEqual(len(winners), 1)
        self.assertEqual(self.wait_for_gpu_batch(winners[0]), [4 * PAGE])

        # Four slots. Holding terminal handles without querying keeps each slot
        # occupied, independent of how fast the SSD is.
        batches = [
            self.store.plan_get_batches(
                self.keys[:1], [[base + i * 4 * PAGE]], [[4 * PAGE]]
            ).batches[0]
            for i in range(5)
        ]
        handles = [submit(batch, stream) for batch in batches[:4]]
        with self.assertRaises(BlockingIOError):
            submit(batches[-1], stream)
        self.assertEqual(self.wait_for_gpu_batch(handles[0]), [4 * PAGE])
        self.assertEqual(
            self.wait_for_gpu_batch(submit(batches[-1], stream)), [4 * PAGE]
        )
        del handles
        self.assertEqual(self.store.close(), 0)

    def test_restore(self):
        self.assertEqual(self.store.setup(self.config), 0)
        segments = self.offload()
        self.assertEqual(self.store.unmount_and_free_segment(segments), 0)
        self.check_buckets()
        target = ctypes.create_string_buffer(GUARD, len(GUARD))
        base = ctypes.addressof(target)
        self.assertEqual(self.store.register_buffer(base, len(target)), 0)
        try:
            addrs = [[base + offset for offset in row] for row in OFFSETS]
            results = self.store.batch_get_into_multi_buffers(self.keys, addrs, SIZES)
            self.assertEqual(results, list(map(len, VALUES)))
            self.assertEqual(target.raw, expected_bytes())
        finally:
            self.assertEqual(self.store.unregister_buffer(base), 0)


class LayerLoad:
    """One layer in a two-slot prefetch window, driven by one receiver."""

    def __init__(self, batches, sizes):
        self.pending = list(batches)
        self.inflight = []
        self.expected = [sum(row) for row in sizes]
        self.results = [None] * len(sizes)
        self.ready = threading.Event()
        self.computed = threading.Event()
        self.saved = threading.Event()

    def advance(self, submit, query, previous=None):
        if previous and not (
            previous.ready.is_set()
            and previous.computed.is_set()
            and previous.saved.is_set()
        ):
            return
        while self.pending:
            batch = self.pending[0]
            try:
                handle = submit(batch)
            except BlockingIOError:
                break  # Poll other handles before retrying this exact batch.
            self.pending.pop(0)
            if isinstance(handle, int):
                for index in batch.indices:
                    self.results[index] = handle
            else:
                self.inflight.append((batch, handle))
        remaining = []
        for batch, handle in self.inflight:
            values = query(handle)
            if values is None:
                remaining.append((batch, handle))
                continue
            for index, value in zip(batch.indices, values, strict=True):
                self.results[index] = value
        self.inflight = remaining
        if not self.pending and not self.inflight and self.results == self.expected:
            self.ready.set()


class LayerwiseScatter(OffloadStore):
    # Ascend PP=1 block keys contain a stack of four K/V pairs. The physical
    # block order differs from the key order, with one guard page per slice.
    block_ids = (2, 0, 3, 1)
    layers = range(4)

    def setup_layers(self, initiator):
        if initiator == "host":
            self.assertEqual(self.store.setup(self.config), 0)
            self.host = ctypes.create_string_buffer(GUARD, len(GUARD))
            self.base = ctypes.addressof(self.host)
            self.assertEqual(self.store.register_buffer(self.base, len(GUARD)), 0)
            self.addCleanup(self.store.unregister_buffer, self.base)
        else:
            self.base = self.setup_direct(use_dict=True, gpu=initiator == "gpu")
        self.keys = [f"model@{uuid.uuid4().hex}@0" for _ in self.block_ids]
        self.values = [
            b"".join(bytes([8 * i + j]) * PAGE for j in range(8))
            for i in range(len(self.keys))
        ]
        segments = self.offload(self.values)
        if initiator == "host":
            self.assertEqual(self.store.unmount_and_free_segment(segments), 0)
            replicas = self.store.batch_get_replica_desc(self.keys)
            for key in self.keys:
                (replica,) = replicas[key]
                self.assertTrue(replica.is_local_disk_replica())
        else:
            self.assertEqual(
                self.cuda.cudaMemset(ctypes.c_void_p(self.base), 0xA5, len(GUARD)), 0
            )
            self.assertEqual(self.cuda.cudaDeviceSynchronize(), 0)
        self.assertEqual(self.store.batch_get_session_start(self.keys), [0] * 4)

    def layer_args(self, layer):
        slot = self.base + (layer % 2) * 16 * PAGE
        addrs = [
            [slot + (8 * kv + 2 * block) * PAGE for kv in (0, 1)]
            for block in self.block_ids
        ]
        offsets = [(2 * layer + kv) * PAGE for kv in (0, 1)]
        return self.keys, addrs, [[PAGE, PAGE]] * 4, [offsets] * 4

    def expected_slot(self, layer):
        data = bytearray(GUARD[: 16 * PAGE])
        for value, block in zip(self.values, self.block_ids, strict=True):
            for kv in (0, 1):
                start = (8 * kv + 2 * block) * PAGE
                offset = (2 * layer + kv) * PAGE
                data[start : start + PAGE] = value[offset : offset + PAGE]
        return data

    def read_hbm(self, offset=0, length=len(GUARD)):
        data = ctypes.create_string_buffer(length)
        self.assertEqual(
            self.cuda.cudaMemcpy(data, ctypes.c_void_p(self.base + offset), length, 2),
            0,
        )
        return data.raw

    @unittest.skipUnless(XFER_CONFIG, "needs a reserved GPU and CPU QPs")
    def test_cpu_ranges(self):
        self.setup_layers("cpu")
        plan = self.store.plan_get_batches
        get = self.store.batch_get_into_multi_buffer_ranges
        self.assertEqual(get(*self.layer_args(0)), [-10] * 4)
        for batch in plan(*self.layer_args(0)).batches:
            self.assertEqual(get(batch, allowed_qps=[1]), [2 * PAGE] * 2)
        self.assertEqual(self.read_hbm(), self.expected_slot(0) + GUARD[16 * PAGE :])
        key = self.keys[0]
        addrs = [[self.base, self.base + PAGE], [self.base + 2 * PAGE]]
        self.assertEqual(
            get([key, key], addrs, [[PAGE, PAGE], [PAGE]], [[7 * PAGE, PAGE], [PAGE]]),
            [2 * PAGE, PAGE],
        )
        value = self.values[0]
        self.assertEqual(
            self.read_hbm()[: 3 * PAGE], value[-PAGE:] + value[PAGE : 2 * PAGE] * 2
        )
        self.assertEqual(self.store.batch_get_session_end(self.keys), 0)
        self.assertEqual(get([key], [[self.base]], [[PAGE]], [[0]]), [-600])

    @unittest.skipUnless(GPU_XFER_CONFIG, "needs a reserved GPU and GPU QPs")
    def test_gpu_layers(self):
        self.setup_layers("gpu")
        stream = self.stream()
        submit = self.store.submit_batch_get_into_multi_buffer_ranges
        expected = bytearray(GUARD)
        for layer in self.layers:
            plan = self.store.plan_get_batches(*self.layer_args(layer))
            self.assertFalse(plan.errors)
            self.assertEqual([b.indices for b in plan.batches], [[0, 1], [2, 3]])
            for batch in plan.batches:
                handle = submit(batch, stream=stream.value, allowed_qps=[0])
                self.assertEqual(self.wait_for_gpu_batch(handle), [2 * PAGE] * 2)
            start = (layer % 2) * 16 * PAGE
            expected[start : start + 16 * PAGE] = self.expected_slot(layer)
            self.assertEqual(self.read_hbm(), expected)
        self.assertEqual(self.store.batch_get_session_end(self.keys), 0)

    def exercise_prefetch(self, plan, submit, query, release_load, snapshot):
        batches = [plan(layer) for layer in self.layers]
        loads = [LayerLoad(batches[i], self.layer_args(i)[2]) for i in self.layers]
        first, second, third, fourth = loads
        computing = threading.Event()
        finish_compute = threading.Event()
        finish_save = threading.Event()
        delayed_batch = batches[1][1]

        def receive(layer, batch):
            # Hold one independent batch until computation actually starts.
            if layer == 1 and batch.indices == [2, 3]:
                self.assertIs(batch, delayed_batch)
                if not computing.is_set():
                    raise BlockingIOError
            return submit(layer, batch)

        def pump_until(done):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                for layer, load in enumerate(loads):
                    if load.ready.is_set():
                        continue
                    previous = loads[layer - 2] if layer >= 2 else None
                    load.advance(lambda batch: receive(layer, batch), query, previous)
                    if not load.pending and not load.inflight:
                        self.assertEqual(load.results, load.expected, f"layer {layer}")
                if done():
                    return
                time.sleep(0.001)
            self.fail(f"prefetch stalled: {[load.results for load in loads]}")

        def consume(layer):
            load = loads[layer]
            self.assertTrue(load.ready.wait(5), f"layer {layer} not ready")
            expected = self.expected_slot(layer)
            actual = snapshot(layer)
            self.assertEqual(actual, expected)
            checksum = crc32(actual)
            if layer == 0:
                computing.set()
                # Keep consuming this layer while the receiver loads layer 1.
                deadline = time.monotonic() + 5
                while not finish_compute.is_set():
                    self.assertLess(time.monotonic(), deadline)
                    self.assertEqual(crc32(actual), checksum)
            load.computed.set()
            if layer == 0:
                self.assertTrue(finish_save.wait(5))
            saved = snapshot(layer)
            self.assertEqual(crc32(saved), checksum)
            self.assertEqual(saved, expected)
            load.saved.set()

        with ThreadPoolExecutor(max_workers=1) as worker:
            consumer = worker.submit(consume, 0)
            try:
                pump_until(lambda: first.results[0] == second.results[0] == 2 * PAGE)
                self.assertEqual(first.results, [2 * PAGE] * 2 + [None, None])
                self.assertEqual(second.pending, [delayed_batch])
                self.assertFalse(first.ready.is_set())
                self.assertFalse(computing.is_set())
                self.assertEqual(len(third.pending), 2)
                release_load()
                pump_until(second.ready.is_set)
                self.assertTrue(computing.is_set())
                self.assertFalse(first.computed.is_set())
                self.assertEqual(len(third.pending), 2)
                finish_compute.set()
                self.assertTrue(first.computed.wait(5))
                third.advance(
                    lambda batch: self.fail("reuse before save"), query, first
                )
                self.assertFalse(first.saved.is_set())
                self.assertEqual(len(third.pending), 2)
                finish_save.set()
                consumer.result(timeout=5)
                pump_until(third.ready.is_set)
                self.assertEqual(len(fourth.pending), 2)
                consume(1)
                pump_until(fourth.ready.is_set)
                consume(2)
                consume(3)
            finally:
                finish_compute.set()
                finish_save.set()
                release_load()
        # Close one key after planning. Drain both batches and keep the failed
        # layer unavailable, including its otherwise valid blocks.
        failed = LayerLoad(plan(0), self.layer_args(0)[2])
        self.assertEqual(self.store.batch_get_session_end(self.keys[1:2]), 0)
        deadline = time.monotonic() + 5
        while failed.pending or failed.inflight:
            self.assertLess(time.monotonic(), deadline)
            failed.advance(lambda batch: submit(0, batch), query)
            time.sleep(0.001)
        self.assertEqual(failed.results, [2 * PAGE, -600, 2 * PAGE, 2 * PAGE])
        self.assertFalse(failed.ready.is_set())
        expected = self.expected_slot(0)
        for kv in (0, 1):
            offset = (8 * kv + 2 * self.block_ids[1]) * PAGE
            expected[offset : offset + PAGE] = self.expected_slot(2)[
                offset : offset + PAGE
            ]
        self.assertEqual(snapshot(0), expected)
        self.assertEqual(snapshot(1), self.expected_slot(3))
        self.assertEqual(self.store.batch_get_session_end(self.keys), 0)

    def test_host_prefetch(self):
        # Exercise the same ordering with ordinary LOCAL_DISK reads into DRAM.
        self.setup_layers("host")
        gate = threading.Event()

        def plan(layer):
            return [SimpleNamespace(indices=[i, i + 1]) for i in (0, 2)]

        def read(layer, batch):
            if layer == 0 and batch.indices == [2, 3]:
                self.assertTrue(gate.wait(5))
            args = [[rows[i] for i in batch.indices] for rows in self.layer_args(layer)]
            return self.store.batch_get_into_multi_buffer_ranges(*args)

        def snapshot(layer):
            offset = layer % 2 * 16 * PAGE
            return ctypes.string_at(self.base + offset, 16 * PAGE)

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.exercise_prefetch(
                plan,
                lambda layer, batch: pool.submit(read, layer, batch),
                lambda f: f.result() if f.done() else None,
                gate.set,
                snapshot,
            )

    @unittest.skipUnless(GPU_XFER_CONFIG, "needs a reserved GPU and GPU QPs")
    def test_gpu_prefetch(self):
        self.setup_layers("gpu")
        streams = [self.stream(), self.stream()]
        submit = self.store.submit_batch_get_into_multi_buffer_ranges

        def plan(layer):
            result = self.store.plan_get_batches(*self.layer_args(layer))
            self.assertFalse(result.errors)
            self.assertEqual([b.indices for b in result.batches], [[0, 1], [2, 3]])
            return result.batches

        # Warm up CUDA modules before blocking one stream.
        warmup = plan(0)[0]
        self.assertEqual(
            self.wait_for_gpu_batch(submit(warmup, streams[0].value)), [2 * PAGE] * 2
        )

        def launch(layer, batch):
            delayed = layer == 0 and batch.indices == [2, 3]
            stream = streams[1] if delayed else streams[0]
            return submit(batch, stream=stream.value, allowed_qps=[0])

        def snapshot(layer):
            return self.read_hbm(layer % 2 * 16 * PAGE, 16 * PAGE)

        with self.gate(streams[1]) as release:
            self.exercise_prefetch(
                plan, launch, self.store.query_batch_get, release, snapshot
            )
        self.assertEqual(self.store.unregister_buffer(self.base), 0)

    @unittest.skipUnless(GPU_XFER_CONFIG, "needs a reserved GPU and GPU QPs")
    def test_range_lifecycle(self):
        self.setup_layers("gpu")
        stream = self.stream()
        start = self.store.batch_get_session_start
        end = self.store.batch_get_session_end
        plan = self.store.plan_get_batches
        submit = self.store.submit_batch_get_into_multi_buffer_ranges
        key = self.keys[0]
        self.assertEqual(start([key, "missing"]), [0, -704])
        args = ([key], [[self.base]], [[PAGE]], [[0]])
        invalid = plan(
            [key] * 6,
            [[self.base]] * 5 + [[self.base + len(GUARD)]],
            [[PAGE]] * 6,
            [[], [1], [8 * PAGE], [2**64 - PAGE], [0], [0]],
        )
        self.assertEqual(invalid.errors, {0: -600, 1: -600, 2: -600, 3: -600, 5: -1104})
        self.assertEqual(invalid.batches[0].indices, [4])
        mixed = submit(
            [key, "missing", key],
            [[self.base]] * 3,
            [[PAGE]] * 3,
            [[0]] * 3,
            stream.value,
        )
        self.assertEqual(self.wait_for_gpu_batch(mixed), [PAGE, -600, -600])
        stale = plan(*args).batches[0]
        self.assertEqual(self.store.unregister_buffer(self.base), 0)
        self.assertEqual(self.store.register_buffer(self.base, len(GUARD)), 0)
        self.assertEqual(self.wait_for_gpu_batch(submit(stale, stream.value)), [-1104])
        old = plan(*self.layer_args(1)).batches[0]
        abandoned = plan(*args).batches[0]
        with self.gate(stream):
            handle = submit(*args, stream=stream.value)
            self.assertIsNone(self.store.query_batch_get(handle))
            self.assertEqual(end([key]), 0)
            self.assertEqual(self.store.unregister_buffer(self.base), -714)
            self.assertEqual(plan(*args).errors, {0: -600})
            self.assertEqual(start([key]), [0])
            self.assertEqual(
                self.store.query_batch_get(submit(abandoned, stream.value)), [-600]
            )
            partial = submit(old, stream.value)
        self.assertEqual(self.wait_for_gpu_batch(handle), [PAGE])
        self.assertEqual(self.wait_for_gpu_batch(partial), [-600, 2 * PAGE])
        self.assertEqual(self.wait_for_gpu_batch(submit(*args, stream.value)), [PAGE])
        submit(*args, stream.value)
        self.assertEqual(self.store.close(), 0)

    @unittest.skipUnless(
        GPU_XFER_CONFIG and os.getenv("TEST_KV_LEASE_MS"),
        "needs the master's lease TTL",
    )
    def test_range_lease_expiry(self):
        self.setup_layers("gpu")
        stream = self.stream()
        plan = self.store.plan_get_batches
        submit = self.store.submit_batch_get_into_multi_buffer_ranges
        args = (
            self.keys[:2],
            [[self.base], [self.base + PAGE]],
            [[PAGE]] * 2,
            [[0]] * 2,
        )
        delayed = plan(*self.layer_args(1)).batches[1]
        handle = submit(*args, stream.value)
        self.assertEqual(self.cuda.cudaStreamSynchronize(stream), 0)
        time.sleep(int(os.environ["TEST_KV_LEASE_MS"]) / 1000 + 0.05)
        self.assertEqual(self.store.batch_get_session_start(self.keys[:1]), [0])
        self.assertEqual(self.store.query_batch_get(handle), [-707, -707])
        self.assertEqual(
            self.store.query_batch_get(submit(delayed, stream.value)), [-707, -707]
        )
        self.assertEqual(plan(*self.layer_args(0)).errors, {1: -600, 2: -600, 3: -600})
        self.assertEqual(
            self.wait_for_gpu_batch(submit(*args, stream.value)), [PAGE, -600]
        )
        self.assertEqual(self.store.batch_get_session_end(self.keys), 0)


if __name__ == "__main__":
    unittest.main()

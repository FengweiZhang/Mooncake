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
from pathlib import Path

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
class LocalDiskScatter(unittest.TestCase):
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

    def offload(self):
        segment = self.store.allocate_and_mount_segment(32 << 20)
        self.assertEqual(segment["ret"], 0)
        for key, value in zip(self.keys, VALUES):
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

        streams = [ctypes.c_void_p(), ctypes.c_void_p()]
        for stream in streams:
            self.assertEqual(
                self.cuda.cudaStreamCreateWithFlags(ctypes.byref(stream), 1), 0
            )
            self.addCleanup(self.cuda.cudaStreamDestroy, stream)

        submit = self.store.submit_batch_get_into_multi_buffers
        query = self.store.query_batch_get
        # Warm up lazy CUDA module loading before gating stream A.
        warmup = submit(self.keys[:1], addrs[:1], SIZES[:1], streams[0].value)
        self.assertEqual(self.wait_for_gpu_batch(warmup), [4 * PAGE])
        driver = ctypes.CDLL("libcuda.so.1")
        gate = ctypes.c_void_p()
        self.assertEqual(self.cuda.cudaHostAlloc(ctypes.byref(gate), 4, 2), 0)
        self.addCleanup(self.cuda.cudaFreeHost, gate)
        word = ctypes.c_uint32.from_address(gate.value)
        word.value = 0
        timeout = threading.Timer(5, setattr, args=(word, "value", 1))
        timeout.start()
        try:
            self.assertEqual(driver.cuStreamWaitValue32_v2(streams[0], gate, 1, 1), 0)
            a, b = [
                submit(batch, stream.value, [0])
                for batch, stream in zip(plan.batches, streams, strict=True)
            ]
            self.assertIsNone(query(a))
            self.assertLess(MooncakeDistributedStore().query_batch_get(a)[0], 0)
            self.assertLess(self.store.unregister_buffer(base), 0)
        finally:
            word.value = 1
            timeout.cancel()
            timeout.join()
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


if __name__ == "__main__":
    unittest.main()

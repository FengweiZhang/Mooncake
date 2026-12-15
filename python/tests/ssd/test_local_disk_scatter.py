"""Scatter from a real offload bucket with an isolated, offload-enabled master.

Set MASTER_SERVER and MOONCAKE_OFFLOAD_FILE_STORAGE_PATH. Use PutEnd offload,
no promotion, bucket storage and MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS=true.
"""

import ctypes
import os
from pathlib import Path
import tempfile
import time
import unittest

from mooncake.store import MooncakeDistributedStore, ReplicaStatus

PAGE = 4096
TENANT = "default"
# The packed bucket includes the tenant, separator and key before each value.
KEYS = [f"kv-{i}".ljust(PAGE - len(TENANT) - 1, "_") for i in range(4)]
VALUES = [b"".join(bytes([4 * i + j]) * PAGE for j in range(4)) for i in range(4)]
OFFSETS = [[(8 * i + j) * PAGE for j in (5, 1)] for i in range(4)]
SIZES = [[2 * PAGE, 2 * PAGE] for _ in KEYS]
GUARD = b"\xa5" * (32 * PAGE)
XFER_CONFIG = os.getenv("TUTTI_XFER_CONFIG")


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
        self.store = MooncakeDistributedStore()
        self.addCleanup(self.store.close)
        self.config = dict(
            local_hostname="127.0.0.1",
            metadata_server="P2PHANDSHAKE",
            global_segment_size=0,
            local_buffer_size=32 << 20,
            protocol="tcp",
            rdma_devices="",
            master_server_addr=os.environ["MASTER_SERVER"],
            enable_ssd_offload=True,
            ssd_offload_path=str(self.path),
            tenant_id=TENANT,
        )

    def offload(self):
        segment = self.store.allocate_and_mount_segment(32 << 20)
        self.assertEqual(segment["ret"], 0)
        for key, value in zip(KEYS, VALUES):
            self.assertEqual(self.store.put(key, value), 0)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            replicas = self.store.batch_get_replica_desc(KEYS)
            if all(
                any(
                    r.is_local_disk_replica() and r.status == ReplicaStatus.COMPLETE
                    for r in replicas.get(key, ())
                )
                for key in KEYS
            ):
                return segment["segment_ids"]
            time.sleep(0.1)
        self.fail("waiting for LOCAL_DISK replicas timed out")

    def check_buckets(self):
        replicas = self.store.batch_get_replica_desc(KEYS)
        buckets = {p: p.read_bytes() for p in self.path.rglob("*.bucket")}
        owners = set()
        for key, value, offsets in zip(KEYS, VALUES, OFFSETS):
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

    def setup_direct(self, use_dict):
        self.cuda = ctypes.CDLL("libcudart.so")
        self.assertEqual(self.cuda.cudaSetDevice(0), 0)
        self.config.update(
            kv_transfer_mode="tutti_xfer_required",
            tutti_xfer_config_path=XFER_CONFIG,
            tutti_xfer_initiator="cpu",
        )
        status = (
            self.store.setup(self.config)
            if use_dict
            else self.store.setup(**self.config)
        )
        self.assertEqual(status, 0)
        ptr = ctypes.c_void_p()
        self.assertEqual(self.cuda.cudaMalloc(ctypes.byref(ptr), len(GUARD)), 0)
        self.addCleanup(self.cuda.cudaFree, ptr)
        self.addCleanup(self.store.close)
        self.assertEqual(self.store.register_buffer(ptr.value, len(GUARD)), 0)
        return ptr.value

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

    def test_restore(self):
        self.assertEqual(self.store.setup(**self.config), 0)
        segments = self.offload()
        self.assertEqual(self.store.unmount_and_free_segment(segments), 0)
        self.check_buckets()
        target = ctypes.create_string_buffer(GUARD, len(GUARD))
        base = ctypes.addressof(target)
        self.assertEqual(self.store.register_buffer(base, len(target)), 0)
        try:
            addrs = [[base + offset for offset in row] for row in OFFSETS]
            results = self.store.batch_get_into_multi_buffers(KEYS, addrs, SIZES)
            self.assertEqual(results, list(map(len, VALUES)))
            self.assertEqual(target.raw, expected_bytes())
        finally:
            self.assertEqual(self.store.unregister_buffer(base), 0)


if __name__ == "__main__":
    unittest.main()

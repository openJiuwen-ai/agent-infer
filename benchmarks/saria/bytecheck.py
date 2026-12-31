# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify single-GPU DRAM, GDS and mixed transfers using known per-layer bytes."""

import argparse
import json
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def verify(work: Path, split: bool = False, dram_write: bool = False, expedited: bool = False) -> dict:
    import torch
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
        GPULoadStoreSpec,
        make_offload_key,
    )
    from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker
    from vllm.v1.kv_offload.file_mapper import FileMapper
    from vllm.v1.kv_offload.fs.gds.worker import GDSOffloadingWorker
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    from agentinfer.agentcache.saria.gds_worker import PriorityGDSWorker
    from agentinfer.agentcache.saria.saria_vllm import Plan, Policy
    from agentinfer.agentcache.saria.saria_worker import SariaWorker

    device = torch.device("cuda:0")
    n, page, layers = 16, 65536, 8
    torch.manual_seed(17031)
    tensors = [torch.randint(-128, 128, (n + 1, page), dtype=torch.int8, device=device) for _ in range(layers)]
    kv = CanonicalKVCaches(
        [CanonicalKVCacheTensor(t, page) for t in tensors],
        [[CanonicalKVCacheRef(i, page) for i in range(layers)]],
    )
    mapper = FileMapper(str(work), "bytecheck", 64, 1, 1, 1, 1, 1, 0, "int8")
    cpu = CPUOffloadingWorker(kv, 1, n)
    backend = PriorityGDSWorker if split or dram_write or expedited else GDSOffloadingWorker
    gds = backend(
        file_mapper=mapper,
        blocks_per_file=1,
        device=device,
        kv_caches=kv,
        root_dir=str(work),
        extra_config={"gds_max_io_threads": 4, "gds_scheduler": {"write_threads": 4, "writes_during_reads": 1}},
    )
    worker = SariaWorker(cpu, gds, Policy(batch_blocks=2), device, write_from_dram=dram_write)
    release = threading.Event()

    def pointers(ids):
        return resolve_device_pointers(GPULoadStoreSpec(ids, group_sizes=[len(ids)], block_indices=[0]), kv)

    def wait(job):
        worker.wait({job})
        deadline = time.monotonic() + 30
        while not (entries := worker.get_finished()):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Missing completion for {job}")
            time.sleep(0.001)
        (entry,) = entries
        if entry.job_id != job or not entry.success:
            raise RuntimeError(f"Transfer failed for job {job}: {entry}")

    with ExitStack() as stack:
        stack.callback(worker.shutdown)
        if dram_write:
            worker.copied = set()
            if worker.pages is None:
                raise RuntimeError("DRAM write check requires host pages")
            direct_write = worker.pages.write

            def blocked_write(path: str, slot: int) -> None:
                if not release.wait(30):
                    raise TimeoutError("HBM reuse blocked on SSD")
                direct_write(path, slot)

            stack.enter_context(patch.object(worker.pages, "write", blocked_write))
            stack.callback(release.set)

        orig = torch.stack(tensors)[:, 1:].clone()
        files = [make_offload_key(i.to_bytes(32, "big"), 0) for i in range(n)]
        ids = list(range(n))
        store = Plan("write", ids, ids, ids, files)
        torch.cuda.synchronize(device)
        if not worker.submit_store(1, pointers(list(range(1, n + 1))), store):
            raise RuntimeError("Store rejected")
        if dram_write:
            worker.wait({1})
            if worker.get_finished() or worker.jobs[1].pending != {"disk"}:
                raise RuntimeError("Store committed while SSD was blocked")
            for t in tensors:
                t[1:].zero_()
            torch.cuda.synchronize(device)
            if worker.copied != {1}:
                raise RuntimeError("Missing host copy acknowledgement")
            if not worker.submit_load(6, Plan("concurrent", ids, ids), pointers(list(range(n, 0, -1)))):
                raise RuntimeError("Concurrent host read rejected")
            wait(6)
            actual = torch.stack(tensors)[:, 1:].flip(1)
            if (actual != orig).any().item() or worker.get_finished():
                raise RuntimeError("Concurrent read failed while SSD writes were blocked")
            print("PASS concurrent DRAM read while SSD writes blocked")
            release.set()
        wait(1)
        cases = {}
        for job, host in enumerate([ids, [], ids[::2], ids[1::2]], start=2):
            disk = [i for i in ids if i not in host]
            for t in tensors:
                t[1:].zero_()
            plan = Plan("read", host, host, disk, [files[i] for i in disk])
            # cuFile writes to the destination independently of the stream that zeroed it.
            torch.cuda.synchronize(device)
            if not worker.submit_load(job, plan, pointers(list(range(n, 0, -1))), expedited=expedited):
                raise RuntimeError(f"Load rejected for job {job}")
            wait(job)
            actual = torch.stack(tensors)[:, 1:].flip(1)
            errors = int((actual != orig).sum().item())
            cases[str(job)] = {"host": len(host), "ssd": len(disk), "bytes": actual.numel(), "mismatches": errors}
            if errors:
                raise RuntimeError(f"Byte check failed: {cases}")
        return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssd-dir", required=True, type=Path, help="Parent directory on a GDS-capable filesystem")
    parser.add_argument("--split", action="store_true", help="Use read-priority GDS dispatch")
    parser.add_argument("--dram-write", action="store_true", help="Overwrite HBM while DRAM writes are blocked")
    parser.add_argument("--expedited", action="store_true", help="Verify the independent synchronous read paths")
    args = parser.parse_args()
    args.ssd_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.ssd_dir.resolve(), prefix="saria-bytecheck-") as work:
        print(json.dumps(verify(Path(work), args.split, args.dram_write, args.expedited), indent=2))


if __name__ == "__main__":
    main()

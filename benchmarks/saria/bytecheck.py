# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify single-GPU DRAM, GDS and mixed transfers using known per-layer bytes."""

import argparse
import json
import tempfile
from pathlib import Path


def verify(work: Path, split: bool = False) -> dict:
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
    backend = PriorityGDSWorker if split else GDSOffloadingWorker
    gds = backend(
        file_mapper=mapper,
        blocks_per_file=1,
        device=device,
        kv_caches=kv,
        root_dir=str(work),
        extra_config={"gds_max_io_threads": 4, "gds_scheduler": {"write_threads": 4, "writes_during_reads": 1}},
    )
    worker = SariaWorker(cpu, gds, Policy(batch_blocks=2), device)

    def pointers(ids):
        return resolve_device_pointers(GPULoadStoreSpec(ids, group_sizes=[len(ids)], block_indices=[0]), kv)

    def wait(job):
        worker.wait({job})
        (entry,) = worker.get_finished()
        if entry.job_id != job or not entry.success:
            raise RuntimeError(f"Transfer failed for job {job}: {entry}")

    try:
        orig = torch.stack(tensors)[:, 1:].clone()
        files = [make_offload_key(i.to_bytes(32, "big"), 0) for i in range(n)]
        ids = list(range(n))
        store = Plan("write", ids, ids, ids, files)
        torch.cuda.synchronize(device)
        if not worker.submit_store(1, pointers(list(range(1, n + 1))), store):
            raise RuntimeError("Store rejected")
        wait(1)
        cases = {}
        for job, host in enumerate([ids, [], ids[::2], ids[1::2]], start=2):
            disk = [i for i in ids if i not in host]
            for t in tensors:
                t[1:].zero_()
            plan = Plan("read", host, host, disk, [files[i] for i in disk])
            # cuFile writes to the destination independently of the stream that zeroed it.
            torch.cuda.synchronize(device)
            if not worker.submit_load(job, plan, pointers(list(range(n, 0, -1)))):
                raise RuntimeError(f"Load rejected for job {job}")
            wait(job)
            actual = torch.stack(tensors)[:, 1:].flip(1)
            errors = int((actual != orig).sum().item())
            cases[str(job)] = {"host": len(host), "ssd": len(disk), "bytes": actual.numel(), "mismatches": errors}
            if errors:
                raise RuntimeError(f"Byte check failed: {cases}")
        return cases
    finally:
        worker.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssd-dir", required=True, type=Path, help="Parent directory on a GDS-capable filesystem")
    parser.add_argument("--split", action="store_true", help="Use read-priority GDS dispatch")
    args = parser.parse_args()
    args.ssd_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.ssd_dir.resolve(), prefix="saria-bytecheck-") as work:
        print(json.dumps(verify(Path(work), args.split), indent=2))


if __name__ == "__main__":
    main()

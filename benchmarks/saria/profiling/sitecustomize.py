# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Opt-in, process-local instrumentation for the KV benchmark."""

import functools
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

DIRECTORY = os.environ.get("KV_TRACE_DIR")
TRACE_ID = re.compile(r"kvtrace-(?:cold|warm)-\d{3}|agentx-replay-[0-9a-f-]{36}")
FD = None
FD_PID = None


def emit(event, req_id=None, **fields):
    global FD, FD_PID
    pid = os.getpid()
    if FD_PID != pid:
        if FD is not None:
            os.close(FD)
        FD = os.open(Path(DIRECTORY) / f"events-{pid}.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
        FD_PID = pid
    match = TRACE_ID.search(str(req_id)) if req_id is not None else None
    payload = {
        "event": event,
        "t_ns": time.monotonic_ns(),
        "pid": pid,
        "request_id": req_id,
        "trace_id": match[0] if match else None,
        **fields,
    }
    os.write(FD, (json.dumps(payload, separators=(",", ":"), default=str) + "\n").encode())


def obj_id(obj):
    return getattr(obj, "request_id", getattr(obj, "req_id", None))


def wrap(owner, name, hook):
    original = getattr(owner, name)

    @functools.wraps(original)
    def instrumented(*args, **kwargs):
        return hook(original, *args, **kwargs)

    setattr(owner, name, instrumented)


def prefill_result(original, self, output, *args, **kwargs):
    result = original(self, output, *args, **kwargs)
    prefill = output.prefill_stats
    if prefill is not None:
        emit(
            "prefill_tokens",
            output.request_id,
            gpu_tokens=prefill.num_local_cached_tokens,
            external_tokens=prefill.num_external_cached_tokens,
            computed_tokens=prefill.num_computed_tokens,
        )
    return result


def cache_hit_sources(original, self, request, num_external_tokens):
    result = original(self, request, num_external_tokens)
    if result:
        emit("external_hit_sources", obj_id(request), tokens={source.value: count for source, count in result.items()})
    return result


def submit(direction):
    def capture(original, self, job_id, *args, **kwargs):
        begin = time.monotonic_ns()
        result = original(self, job_id, *args, **kwargs)
        emit("io_submit", direction=direction, job_id=job_id, start_ns=begin, accepted=result)
        return result

    return capture


def completed(original, self):
    results = original(self)
    for r in results:
        emit("io_done", job_id=r.job_id, success=r.success, nbytes=r.transfer_size, seconds=r.transfer_time)
    return results


TARGETS = {
    "agentinfer.agentcache.saria.gds_worker",
    "vllm.v1.metrics.stats",
    "vllm.v1.kv_offload.fs.worker",
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector",
}


if DIRECTORY:
    from benchmarks.saria import phase2_hooks

    TARGETS |= phase2_hooks.TARGETS


def configure(module):
    if module.__name__ == "agentinfer.agentcache.saria.gds_worker":
        wrap(module.PriorityGDSWorker, "submit_host_store", submit("write"))
        return
    if module.__name__ in phase2_hooks.TARGETS:
        phase2_hooks.install(module, wrap, emit)
        return
    if module.__name__.endswith(".stats"):
        wrap(module.IterationStats, "update_from_output", prefill_result)
    elif module.__name__.endswith(".offloading_connector"):
        wrap(module.OffloadingConnector, "get_external_cache_hit_sources", cache_hit_sources)
    elif module.__name__.endswith(".worker"):
        wrap(module.FSOffloadingWorker, "submit_load", submit("read"))
        wrap(module.FSOffloadingWorker, "submit_store", submit("write"))
        wrap(module.FSOffloadingWorker, "get_finished", completed)


class TraceLoader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        try:
            configure(module)
            emit("hook_installed", module=module.__name__, source=module.__file__)
        except Exception:
            emit("hook_error", module=module.__name__, detail=traceback.format_exc())

    def __getattr__(self, attr):
        return getattr(self.loader, attr)


class TraceFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = TraceLoader(spec.loader)
                return spec
        return None


if DIRECTORY:
    sys.meta_path.insert(0, TraceFinder())

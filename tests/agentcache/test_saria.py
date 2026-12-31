# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Policy, tensor-layout, and fan-in tests. No model or GPU allocation."""

import json
import os
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

# AgentInfer's CPU-only and older vLLM environments lack the GDS offload API.
pytest.importorskip("vllm", minversion="0.35.0")

from vllm.config.kv_transfer import KVTransferConfig
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    DevicePointers,
    LookupResult,
    ReqContext,
    StoreTrigger,
    TransferResult,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.fs.gds.worker import GDSOffloadingWorker

from agentinfer.agentcache.saria.saria_vllm import DISK, HOST, Policy, SariaManager, SariaSpec
from agentinfer.agentcache.saria.saria_worker import Join, SariaWorker, select
from benchmarks.saria import smoke
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")
T = StoreTrigger.ON_COMPUTE
CONFIG_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "saria" / "configs"


def load_config(name: str) -> dict:
    return json.loads((CONFIG_DIR / f"{name}.json").read_text())


def test_configs_only_change_disk_admission():
    saria, fd = load_config("saria"), load_config("fd")
    assert saria["kv_connector_extra_config"]["saria"]["eviction_threshold"] == 2
    saria["kv_connector_extra_config"]["saria"]["eviction_threshold"] = 1
    assert fd == saria


def stub_gds_probe(monkeypatch):
    # Keep the native constructor, dispatch pools and shutdown path.
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(GDSOffloadingWorker, "_validate_gds", lambda *args: None)


def make_spec(name: str, **overrides) -> SariaSpec:
    transfer = KVTransferConfig(**load_config(name))
    assert transfer.kv_connector == ("EarlyDramConnector" if name == "fd_dram_early" else "OffloadingConnector")
    assert transfer.kv_role == "kv_both"
    assert transfer.kv_load_failure_policy == "recompute"
    extra = transfer.kv_connector_extra_config
    extra.update(overrides)
    assert extra["fs_backend"] == "gds"
    assert extra["block_size"] == 64
    # Same layout as the 2-rank reference workload, without allocating any KV tensors.
    config = OffloadingConfig(
        groups=(OffloadingGroupConfig(tokens_per_block=64, layer_names=("layer",), group_id=0),),
        worker_kv_bytes_per_block=3 * 2**20,
        enable_kv_cache_events=False,
        extra_config=extra,
        engine_id="unit-test",
        model=OffloadingModelConfig(name="test", dtype="bfloat16"),
        cache=OffloadingCacheConfig(tokens_per_hash=64, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=2,
            local_world_size=2,
            tp_size=2,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
    )
    spec = OffloadingSpecFactory.create_spec(config)
    assert isinstance(spec, SariaSpec)
    return spec


@pytest.mark.parametrize("name", ["saria", "fd"])
def test_vllm_loads_config_and_admits_first_write(name):
    spec = make_spec(name)
    manager = spec.get_manager()
    assert manager.capacity == 4096
    assert manager.disk_limit == 43690
    ctx = ReqContext("first")
    manager.on_new_request(ctx)
    out = manager.prepare_store([b"key"], ctx, trigger=T)
    assert out.store_spec.slots == [0]
    assert out.store_spec.files == ([b"key"] if name == "fd" else [])
    manager.complete_store(out.keys_to_store, ctx, trigger=T)
    assert manager.get_load_source(b"key", ctx) == HOST


def test_rank_private_cpu_storage_without_memfd(monkeypatch):
    monkeypatch.delattr(os, "memfd_create", raising=False)
    spec = make_spec("saria")
    assert not spec.cpu._uses_shared_region()
    assert spec.get_manager().capacity == 4096


@pytest.mark.parametrize(
    "options",
    [
        True,
        None,
        {},
        {"write_threads": 4},
        {"write_threads": True, "writes_during_reads": 1},
        {"write_threads": 4, "writes_during_reads": 0},
        {"write_threads": 4, "writes_during_reads": 5},
        {"write_threads": 4, "writes_during_reads": 1, "write_from_dram": 1},
    ],
)
def test_scheduler_rejects_bad_options_before_worker_startup(options):
    with pytest.raises(ValueError, match="gds_scheduler|write_threads|write_from_dram"):
        make_spec("fd", gds_scheduler=options)


@pytest.mark.parametrize("name", ["saria", "fd"])
def test_six_prompt_sequence_without_gpu(name, tmp_path):
    """Check the smoke script's expectations against the real policy in both modes."""
    extra = smoke.smoke_config(name, tmp_path)["kv_connector_extra_config"]
    assert extra["root_dir"] == str(tmp_path)
    assert extra["ssd_bytes_to_use"] == 4 << 30
    block_bytes = 6 * 2**20
    manager = SariaManager(
        extra["cpu_bytes_to_use"] // block_bytes, extra["ssd_bytes_to_use"] // block_bytes, Policy(**extra["saria"])
    )
    for step in smoke.steps(name):
        ctx = ReqContext(step.name)
        manager.on_new_request(ctx)
        # The three random prompts have distinct first tokens. Replays share their blocks.
        keys = [f"{step.prompt[0]}-{i}".encode() for i in range(len(step.prompt) // 64)]
        hits = []
        for key in keys:
            if manager.lookup(key, ctx) != LookupResult.HIT:
                break
            hits.append(key)
        load = manager.prepare_load(hits, ctx)
        assert (len(load.slots), len(load.files)) == (step.host_read, step.disk_read)
        manager.complete_load(hits, ctx)
        store = manager.prepare_store(keys, ctx, trigger=T)
        assert (len(store.store_spec.slots), len(store.store_spec.files)) == (step.host_write, step.disk_write)
        assert sum(keys[i] in hits for i in store.store_spec.host_indices) == step.promoted
        manager.complete_store(store.keys_to_store, ctx, trigger=T)


def test_cufile_counters_reject_posix_fallback():
    def counters(direct, posix):
        line = (
            f"GPU 0 Read: n=4 pcie p2pdma={direct} nvfs=0 posix={posix} err=0 MiB=288 "
            "Write: n=0 pcie p2pdma=0 nvfs=0 posix=0 err=0 MiB=0 BufRegister: n=10 err=0 MiB=1"
        )
        return smoke.parse_stats(line)

    mixed = smoke.steps("saria")[4]
    before = {0: {"read": {}, "write": {}}}
    smoke.check_direct(mixed, before, {0: counters(4, 0)})
    with pytest.raises(RuntimeError, match="cuFile read"):
        smoke.check_direct(mixed, before, {0: counters(3, 1)})


def test_dram_smoke_requires_direct_reads_but_no_cufile_writes():
    before = {0: {"read": {}, "write": {}}}
    blank = smoke.parse_stats(
        "GPU 0 Read: n=0 pcie p2pdma=0 nvfs=0 posix=0 err=0 MiB=0 "
        "Write: n=0 pcie p2pdma=0 nvfs=0 posix=0 err=0 MiB=0 BufRegister: n=0 err=0 MiB=0"
    )
    cold, _, reload = smoke.steps("fd_dram")[:3]
    smoke.check_direct(cold, before, {0: blank}, dram_write=True)
    with pytest.raises(RuntimeError, match="cuFile write"):
        smoke.check_direct(cold, before, {0: blank})
    stats = blank["write"]
    stats.update({"n": 1, "pcie p2pdma": 1, "MiB": 384})
    with pytest.raises(RuntimeError, match="cuFile write"):
        smoke.check_direct(cold, before, {0: blank}, dram_write=True)
    stats.clear()
    blank["read"].update({"n": 1, "pcie p2pdma": 1, "MiB": 384})
    smoke.check_direct(reload, before, {0: blank}, dram_write=True)
    blank["read"]["err"] = 1
    with pytest.raises(RuntimeError, match="cuFile read"):
        smoke.check_direct(reload, before, {0: blank}, dram_write=True)


def test_stream_must_finish_before_reset():
    step = smoke.steps("saria")[0]
    payload = {"choices": [{"token_ids": [123]}], "usage": {"prompt_tokens_details": {"cached_tokens": 0}}}
    chunk = f"data: {json.dumps(payload)}\n\n"
    replies = iter([chunk, chunk + "data: [DONE]\n\n"])

    def respond(request):
        assert request.url.path == "/v1/completions"
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, text=next(replies))

    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://localhost") as client:
        with pytest.raises(RuntimeError, match="incomplete SSE stream"):
            smoke.complete(client, step, "truncated")
        assert smoke.complete(client, step, "finished") == 123


def test_smoke_waits_for_async_store_after_done(tmp_path, monkeypatch):
    step = smoke.steps("saria")[2]
    request_id = "return"
    path = tmp_path / "saria-1.jsonl"
    plan = {"req": request_id, "event": "store_plan", "host": 128, "disk": 128, "promoted": 0}
    done = {"req": request_id, "event": "store_complete", "host": 128, "disk": 128, "success": True}
    path.write_text(json.dumps(plan) + "\n" + json.dumps(dict(done, req="other")) + "\n")

    def finish_store(_):
        with path.open("a") as stream:
            stream.write(json.dumps(done) + "\n")

    monkeypatch.setattr(smoke.time, "sleep", finish_store)
    records = smoke.wait_for_stores(tmp_path, request_id, step)
    assert records == [plan, done]
    smoke.check_events(step, records)


def test_smoke_reports_failed_store_without_waiting(tmp_path):
    step = smoke.steps("fd")[0]
    failed = {"req": "first", "event": "store_complete", "host": 128, "disk": 128, "success": False}
    (tmp_path / "saria-1.jsonl").write_text(json.dumps(failed) + "\n")
    with pytest.raises(RuntimeError, match="transfer or allocation failed"):
        smoke.check_events(step, smoke.wait_for_stores(tmp_path, "first", step))


@pytest.mark.parametrize(
    "invalid",
    [
        {"eviction_threshold": 0},
        {"batch_blocks": True},
        {"pace": "false"},
        {"dram_share": 1.1},
        {"protect_s": -1},
        {"disk_gbps": 12},
    ],
)
def test_invalid_policy(invalid):
    with pytest.raises(ValueError):
        Policy(**invalid)


class TestPolicy(unittest.TestCase):
    def setup_cache(self, capacity=4, disk_limit=16, **kwargs):
        self.m = SariaManager(capacity, disk_limit, Policy(**kwargs))
        self.id = 0

    def req(self):
        self.id += 1
        ctx = ReqContext(str(self.id))
        self.m.on_new_request(ctx)
        return ctx

    def save(self, keys, ctx=None, success=True):
        ctx = ctx or self.req()
        out = self.m.prepare_store(keys, ctx, trigger=T)
        self.m.complete_store(out.keys_to_store, ctx, trigger=T, success=success)
        return out

    def test_filter_and_prewrite(self):
        self.setup_cache(2)
        keys = [b"a", b"b"]
        self.assertEqual(self.save(keys).store_spec.files, [])
        self.save([b"c", b"d"])
        self.assertEqual(self.m.hist[b"a"].evictions, 1)
        self.assertEqual(self.save(keys).store_spec.files, keys)
        self.assertEqual(self.save(keys).keys_to_store, [])
        self.save([b"e", b"f"])
        self.assertEqual(self.m.get_load_source(b"a", self.req()), DISK)

    def test_reuse_threshold_and_no_double_count(self):
        self.setup_cache(reuse_threshold=2)
        self.save([b"a"])
        c = self.req()
        for _ in range(4):
            self.m.lookup(b"a", c)
        self.m.prepare_load([b"a"], c)
        self.m.complete_load([b"a"], c)
        self.assertEqual(self.save([b"a"], c).store_spec.files, [])
        self.assertEqual(self.m.hist[b"a"].reuses, 1)
        self.assertEqual(self.save([b"a"]).store_spec.files, [b"a"])

    def test_mixed_and_partial_promotion(self):
        self.setup_cache(4, eviction_threshold=1, dram_share=0.75)
        self.save("abcd")
        self.save("ef")
        c = self.req()
        plan = self.m.prepare_load("acbd", c)
        self.assertEqual(plan.disk_indices, [0, 2])
        self.assertEqual(plan.host_indices, [1, 3])
        self.assertEqual([self.m.get_load_source(k, c) for k in "acbd"], [DISK, HOST, DISK, HOST])
        self.m.complete_load("acbd", c)
        out = self.save("acbd", c)
        self.assertEqual(out.keys_to_store, ["a"])
        self.assertEqual(out.store_spec.files, [])
        self.assertEqual(self.m.prepare_load("abcd", self.req()).files, ["b"])

    def test_protect_recent_reuse(self):
        self.setup_cache(2, eviction_threshold=1, dram_share=1)
        self.save("ab")
        self.save("cd")
        ctx = self.req()
        self.m.prepare_load("cd", ctx)
        self.m.complete_load("cd", ctx)
        c = self.req()
        self.m.prepare_load("ab", c)
        self.m.complete_load("ab", c)
        self.assertFalse(self.save("ab", c).keys_to_store)
        self.assertEqual(set(self.m.host), set("cd"))

    def test_failed_promotion_scan_only_blocks_promotions_in_this_call(self):
        self.setup_cache(2, eviction_threshold=1, dram_share=1)
        self.save("ab")
        self.save("cd")
        self.save("ef")
        recent = self.req()
        self.m.prepare_load("ef", recent)
        self.m.complete_load("ef", recent)
        ctx = self.req()
        self.m.prepare_load("abcd", ctx)
        self.m.complete_load("abcd", ctx)
        out = self.save("abcxd", ctx)
        self.assertEqual(out.store_spec.files, ["x"])
        self.assertEqual(out.store_spec.host_indices, [0])
        self.assertEqual(out.evicted_keys, ["e"])
        # The newly stored block is eligible for eviction on the next call.
        self.assertEqual(self.save("abcd", ctx).keys_to_store, ["a"])

    def test_promotion_scans_protected_prefix_once_even_with_some_victims(self):
        class CountingLRU(OrderedDict):
            scans = 0

            def __iter__(self):
                self.scans += 1
                return super().__iter__()

        for protected in ("ef", "efgh"):
            with self.subTest(protected=protected):
                self.setup_cache(4, eviction_threshold=1, dram_share=1)
                self.save("abcd")
                self.save(protected)
                recent = self.req()
                self.m.prepare_load(protected, recent)
                self.m.complete_load(protected, recent)
                self.save("efgh"[len(protected) :])
                ctx = self.req()
                self.m.prepare_load("abcd", ctx)
                self.m.complete_load("abcd", ctx)
                idle = self.m.idle = CountingLRU(self.m.idle)
                out = self.save("abcd", ctx)
                self.assertEqual(idle.scans, 1)
                self.assertEqual(out.evicted_keys, list("efgh"[len(protected) :]))
                self.assertEqual(out.keys_to_store, list("abcd"[: 4 - len(protected)]))

    def test_interleaved_admission_and_reuse_skip_stale_promotion_candidates(self):
        self.setup_cache(4, eviction_threshold=1, dram_share=1)
        self.save("abcd")
        self.save("efgh")
        ctx = self.req()
        self.m.prepare_load("abcd", ctx)
        self.m.complete_load("abcd", ctx)
        # Promote a over e, admit x over f, touch g, then promote b over h.
        out = self.save("axgbcd", ctx)
        self.assertEqual(out.evicted_keys, list("efh"))
        self.assertEqual(out.keys_to_store, list("axb"))
        self.assertEqual(out.store_spec.files, ["x"])
        self.assertEqual(set(self.m.host), set("axgb"))

    def test_disabled_protection_uses_live_lru_for_promotions(self):
        self.setup_cache(3, eviction_threshold=1, dram_share=1, protect_s=0)
        self.save("abc")
        self.save("def")
        ctx = self.req()
        self.m.prepare_load("abc", ctx)
        self.m.complete_load("abc", ctx)
        # Touch e after promoting a so f becomes the next victim.
        out = self.save("aebc", ctx)
        self.assertEqual(out.evicted_keys, list("dfe"))
        self.assertEqual(out.keys_to_store, list("abc"))

    def test_speculative_lookup_and_invalid_load_do_not_pin_slots(self):
        self.setup_cache(1, eviction_threshold=1)
        self.save("a")
        ctx = self.req()
        self.assertEqual(self.m.lookup("a", ctx), LookupResult.HIT)
        with self.assertRaisesRegex(RuntimeError, "committed source"):
            self.m.prepare_load(iter("az"), ctx)
        self.assertEqual(self.m.host["a"].readers, 0)
        self.assertEqual(self.m.hist["a"].reuses, 0)
        self.assertEqual(self.save("b").evicted_keys, ["a"])
        self.assertEqual(self.m.prepare_load("a", ctx).files, ["a"])
        self.m.complete_load("a", ctx)

    def test_pending_and_failed_store(self):
        self.setup_cache(1, eviction_threshold=1, disk_limit=1)
        c = self.req()
        out = self.m.prepare_store("a", c, trigger=T)
        self.assertEqual(self.m.lookup("a", self.req()), LookupResult.HIT_PENDING)
        self.assertFalse(self.save("b").keys_to_store)
        self.m.complete_store(out.keys_to_store, c, trigger=T, success=False)
        self.assertEqual(self.m.lookup("a", self.req()), LookupResult.MISS)
        self.assertEqual(self.save("a").keys_to_store, ["a"])
        self.assertFalse(self.save("b").store_spec.files)

    def test_multiple_readers_pin_slot(self):
        self.setup_cache(1)
        self.save("a")
        a, b = self.req(), self.req()
        self.m.prepare_load("a", a)
        self.m.prepare_load("a", b)
        self.m.complete_load("a", a)
        self.assertFalse(self.save("b").keys_to_store)
        self.m.complete_load("a", b)
        self.assertEqual(self.save("b").keys_to_store, ["b"])

    def test_defer_promotion_until_finished_prefill(self):
        self.setup_cache(2, eviction_threshold=1, dram_share=0.5)
        self.save("ab")
        self.save("cd")

        class Ctx(ReqContext):
            num_prompt_tokens = 129
            num_computed_tokens = 129
            num_in_flight_tokens = 1

        ctx = Ctx("deferred")
        self.m.on_new_request(ctx)
        self.m.prepare_load("ab", ctx)
        self.m.complete_load("ab", ctx)
        self.assertEqual(self.save("ab", ctx).keys_to_retry, ["a", "b"])
        ctx.num_in_flight_tokens = 0
        self.assertEqual(self.save("ab", ctx).keys_to_store, ["a"])

    def test_reset_preserves_flush_fence_and_discards_request_state(self):
        self.setup_cache(1, eviction_threshold=1)
        ctx = self.req()
        self.m.prepare_store("a", ctx, trigger=T)
        self.m.reset_cache()
        out = self.m.prepare_store("b", ctx, trigger=T)
        self.assertEqual(out.keys_to_retry, ["b"])
        self.assertEqual(self.m.lookup("a", ctx), LookupResult.MISS)
        self.m.on_reset_flushed()
        self.assertEqual(self.save("a", ctx).keys_to_store, ["a"])
        self.assertEqual(self.m.get_load_source("a", ctx), HOST)

    def test_pointer_layout(self):
        p = DevicePointers(
            np.arange(12, dtype=np.uint64),
            np.arange(100, 112, dtype=np.uint64),
            (4,),
            (3,),
            (256,),
        )
        sub = select(p, [3, 0])
        self.assertEqual(sub.ptrs.tolist(), [3, 0, 7, 4, 11, 8])
        self.assertEqual(sub.sizes.tolist(), [103, 100, 107, 104, 111, 108])
        self.assertEqual(sub.group_block_counts, (2,))

    def test_join_waits_for_both_even_on_failure(self):
        w = SimpleNamespace(jobs={1: Join("example", True, {"disk", "host"})}, device="test", done=[])
        SariaWorker._finish(w, "disk", TransferResult(1, False))
        self.assertFalse(w.done)
        SariaWorker._finish(w, "host", TransferResult(1, True, 10))
        self.assertFalse(w.done[0].success)
        self.assertFalse(w.jobs)

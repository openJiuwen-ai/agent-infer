# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Exercise local FlashStates with native 0.31 scheduler objects and simulated model outputs."""

import random
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm") is None:
    pytest.skip("requires the optional vLLM engine", allow_module_level=True)

import vllm

if vllm.__version__.split("+")[0] != "0.31.0":
    pytest.skip("FlashStates adapter tests require the vLLM 0.31.0 ABI", allow_module_level=True)

import torch
from transformers import OPTConfig
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_coordinator, sched
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy, get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from agentinfer.agentcache.entrypoints.cli.serve_profile import (
    ASYNC_SCHEDULER_CLS,
    AgentInferServeError,
    inject_profile,
)
from agentinfer.agentcache.flashstates.config import WORKER_CLS, FlashSettings
from agentinfer.agentcache.flashstates.pool import FlashBlockPool
from agentinfer.agentcache.flashstates.scheduler import FlashStatesAsyncScheduler, FlashStatesScheduler
from agentinfer.agentcache.flashstates.vllm_compat import bind_factories
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")
BLOCK = 64


def flash_options():
    return {"mode": "frontier_gds", "prefill_cost_coefficients": [0.00013, 0.00015]}


def native_factories():
    return (
        sched.scheduler.KVCacheManager,
        kv_cache_coordinator.BlockPool,
        kv_cache_coordinator.get_manager_for_kv_cache_spec,
    )


@pytest.fixture
def make_scheduler(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENTCACHE_VLLM_LIFECYCLE_SOCKET", raising=False)
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    init_none_hash(sha256)
    engines = []

    def create(*, blocks=40, async_mode=True, batch=1024, pt="on", reserve_full_isl=True):
        # Build a CPU config without requiring a real Triton model runner.
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
        config = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            parallel_config=ParallelConfig(distributed_executor_backend="uni"),
            model_config=ModelConfig(model=str(tmp_path), dtype="float16", seed=42, skip_tokenizer_init=True),
            scheduler_config=SchedulerConfig(
                max_num_seqs=8,
                max_num_batched_tokens=batch,
                max_model_len=2048,
                enable_chunked_prefill=True,
                is_encoder_decoder=False,
                watermark=0.0,
                async_scheduling=async_mode,
                scheduler_reserve_full_isl=reserve_full_isl,
            ),
            cache_config=CacheConfig(block_size=BLOCK, enable_prefix_caching=True, mamba_cache_mode="align"),
            additional_config={"agentcache": {"progress_ttl": {"mode": pt}, "flashstates": flash_options()}},
        )
        # The CPU platform disables async scheduling. Simulate the requested GPU
        # scheduler settings here, without constructing a worker or a model runner.
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
        config.scheduler_config.async_scheduling = async_mode
        config.parallel_config.worker_cls = WORKER_CLS
        config.cache_config.num_gpu_blocks = blocks
        groups = [
            KVCacheGroupSpec(
                ["attn"], FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
            )
        ]
        for i in range(2):
            groups.append(
                KVCacheGroupSpec(
                    [f"mamba{i}"],
                    MambaSpec(
                        block_size=BLOCK,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                        mamba_cache_mode="align",
                        num_prefill_checkpoint_blocks=1,
                        prefill_checkpoint_alignment=16,
                    ),
                )
            )
        register_all_kvcache_specs(config)
        cls = FlashStatesAsyncScheduler if async_mode else FlashStatesScheduler
        before = native_factories()
        engine = cls(
            vllm_config=config,
            kv_cache_config=KVCacheConfig(
                num_blocks=blocks, kv_cache_tensors=[], kv_cache_groups=groups, prefix_cache_retention_interval=0
            ),
            structured_output_manager=StructuredOutputManager(config),
            block_size=BLOCK,
            hash_block_size=BLOCK,
            log_stats=True,
        )
        assert before == native_factories()
        engines.append(engine)
        return engine

    yield create
    for engine in engines:
        engine.shutdown()


def add(engine, rid, tokens, outputs=5, program=None, salt=None):
    extra = {"agentic_context": {"program_id": program, "request_id": rid}} if program else None
    params = SamplingParams(max_tokens=outputs, ignore_eos=True, extra_args=extra)
    params.update_from_generation_config({}, 2)
    request = Request(
        request_id=rid,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        cache_salt=salt,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )
    engine.add_request(request)
    return request


def step(engine):
    out = engine.schedule()
    finish_step(engine, out)
    return out


def finish_step(engine, out):
    ids = list(out.num_scheduled_tokens)
    engine.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)},
            sampled_token_ids=[[] if engine.requests[r].is_prefill_chunk else [9] for r in ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def run(engine, request):
    hit = None
    for _ in range(200):
        for new in step(engine).scheduled_new_reqs:
            if new.req_id == request.request_id:
                hit = new.num_computed_tokens
        if request.is_finished():
            assert hit is not None
            return hit
    raise AssertionError("Request failed to finish")


@pytest.mark.parametrize("pt", ["on", "off"])
@pytest.mark.parametrize("async_mode", [True, False])
def test_real_bridge_lookups_and_reset(make_scheduler, pt, async_mode):
    engine = make_scheduler(pt=pt, async_mode=async_mode)
    first = add(engine, "first", list(range(150)), 10, "agent")
    assert run(engine, first) == 0
    second = add(engine, "second", list(first.all_token_ids) + [8] * 40, 4, "agent")
    mgr = engine.kv_cache_manager
    blocks, hit, _ = mgr.coordinator.find_longest_cache_hit(second.block_hashes, 199)
    before = mgr.block_pool.get_num_free_blocks()
    assert hit == 128
    assert mgr.peek_frontier_tokens(second, blocks, hit, 199) == 159
    assert mgr.block_pool.get_num_free_blocks() == before
    (entry,) = engine.mamba_checkpoints.frontiers.entries.values()
    admitted, tokens, _ = mgr.get_computed_blocks(second)
    assert tokens == 159
    for group in engine.mamba_checkpoints.mamba_groups:
        table = admitted.blocks[group]
        assert len(table) == tokens // BLOCK + 1
        assert all(block is mgr.block_pool.null_block for block in table[:-1])
        assert table[-1] is entry.blocks[group]
    assert run(engine, second) == 159
    assert not engine.get_num_unfinished_requests()
    assert mgr.reset_prefix_cache()
    assert not engine.mamba_checkpoints.graph.units
    assert run(engine, add(engine, "cold", list(first.all_token_ids) + [8] * 40)) == 0


@pytest.mark.parametrize("length", [33, 150])
def test_frontier_respects_salt_and_read_bypass(make_scheduler, length):
    engine = make_scheduler(pt="off")
    first = add(engine, "seed", list(range(length)), outputs=4, salt="alice")
    run(engine, first)
    tokens = list(first.all_token_ids) + [8] * 20
    assert run(engine, add(engine, "other", tokens, salt="bob")) == 0
    continuation = add(engine, "same", tokens, salt="alice")
    assert run(engine, continuation) == length + 3
    bypass = add(engine, "bypass", tokens, salt="alice")
    bypass.skip_reading_prefix_cache = True
    assert run(engine, bypass) == 0


def test_pt_probe_and_repeated_lookup_do_not_charge_unallocated_hits(make_scheduler, monkeypatch):
    engine = make_scheduler()
    first = add(engine, "first", list(range(150)), outputs=10)
    run(engine, first)
    req = add(engine, "second", list(first.all_token_ids) + [8] * 20)
    index = engine.mamba_checkpoints.frontiers
    manager = engine.kv_cache_manager
    observed = []
    hooks = engine._agentcache
    monkeypatch.setattr(hooks.controller, "prefix_cache_candidates", lambda: [(req.request_id, req)])
    monkeypatch.setattr(hooks.controller, "on_prefix_cache_observation", lambda rid, n: observed.append((rid, n)))
    hooks._observe_retained_prefix_cache(engine)
    assert observed == [("second", 159)]
    assert not index._lookups
    for _ in range(3):
        assert manager.get_computed_blocks(req)[1] == 159
    assert index.num_hits == 0
    assert run(engine, req) == 159
    assert index.num_hits == 1 and index.num_hit_tokens == 31


@pytest.mark.parametrize("async_mode,pt", [(False, "off"), (True, "off"), (True, "on")])
@pytest.mark.parametrize("blocks,expected", [(39, 1856), (40, 1903)])
def test_frontier_falls_back_only_if_copy_cannot_fit(make_scheduler, blocks, expected, async_mode, pt):
    """An extra attention CoW page must not strand the head of an idle queue."""
    engine = make_scheduler(blocks=blocks, batch=2048, async_mode=async_mode, pt=pt)
    seed = add(engine, "seed", [7] * 1900, 4, "agent")
    run(engine, seed)
    req = add(engine, "next", list(seed.all_token_ids) + [8] * 136, 1, "agent")
    manager = engine.kv_cache_manager
    index = engine.mamba_checkpoints.frontiers
    pages, aligned, _ = manager.coordinator.find_longest_cache_hit(req.block_hashes, req.num_tokens - 1)
    assert aligned == 1856
    # One null block. The aligned hit needs 32 + 3 + 3 pages, the frontier 33 + 3 + 3.
    assert manager.peek_frontier_tokens(req, pages, aligned, req.num_tokens - 1) == expected
    assert not index._lookups
    assert run(engine, req) == expected
    assert index.num_hits == int(expected > aligned)
    assert index.num_hit_tokens == expected - aligned
    assert not engine.get_num_unfinished_requests()
    assert run(engine, add(engine, "following", [32] * 10, 1)) == 0


@pytest.mark.parametrize("blocks,expected", [(6, 0), (7, 36)])
def test_short_frontier_same_column_capacity(make_scheduler, blocks, expected):
    """One null block, two attention pages and two per Mamba group suffice in one column."""
    engine = make_scheduler(blocks=blocks, pt="off")
    first = add(engine, "first", [10] * 33, 4)
    run(engine, first)
    assert run(engine, add(engine, "second", list(first.all_token_ids) + [8] * 13, 1)) == expected
    assert engine.mamba_checkpoints.frontiers.num_hits == int(expected > 0)


def test_temporary_pressure_does_not_discard_feasible_frontier(make_scheduler):
    """A retry after another holder releases a block should still get the partial hit."""
    engine = make_scheduler(blocks=40, batch=2048, pt="off")
    pool = engine.mamba_checkpoints.pool
    seed = add(engine, "seed", [7] * 1900, 4)
    run(engine, seed)
    held = pool.get_new_blocks(1)
    req = add(engine, "next", list(seed.all_token_ids) + [8] * 136, 1)
    assert not step(engine).num_scheduled_tokens
    assert engine.mamba_checkpoints.frontiers.num_hits == 0
    pool.free_blocks(held)
    assert run(engine, req) == 1903
    assert engine.mamba_checkpoints.frontiers.num_hits == 1


def test_chunk_only_admission_can_afford_the_partial_hit(make_scheduler):
    """With full-input reservation off, the first chunk ends at the next boundary."""
    engine = make_scheduler(blocks=39, batch=2048, pt="off", reserve_full_isl=False)
    seed = add(engine, "seed", [7] * 1900, 4)
    run(engine, seed)
    assert run(engine, add(engine, "next", list(seed.all_token_ids) + [8] * 136, 1)) == 1903


def test_crossed_decode_boundary_survives_a_branch(make_scheduler):
    engine = make_scheduler()
    first = add(engine, "a", list(range(100)), 60)
    run(engine, first)
    assert run(engine, add(engine, "b", list(first.all_token_ids[:138]) + [11] * 40)) == 128


def test_async_stop_with_work_in_flight_does_not_publish_a_frontier(make_scheduler):
    engine = make_scheduler(pt="off")
    req = add(engine, "stop", [7] * 33, outputs=5)
    req.sampling_params.stop_token_ids = [9]
    first = engine.schedule()
    engine.schedule()
    engine.schedule()
    assert req.num_computed_tokens > req.num_tokens + 1
    finish_step(engine, first)
    assert req.is_finished()
    assert engine.mamba_checkpoints.frontiers.num_published == 0


@pytest.mark.parametrize("concurrent", [False, True])
def test_siblings_share_a_frontier_only_until_the_first_continuation_finishes(make_scheduler, concurrent):
    engine = make_scheduler(blocks=80, pt="off")
    seed = add(engine, "seed", [7] * 1100, 62)
    run(engine, seed)
    tokens = list(seed.all_token_ids)
    first = add(engine, "a", tokens + [8] * 80, 1)
    if concurrent:
        second = add(engine, "b", tokens + [10] * 80, 1)
        hits = {req.req_id: req.num_computed_tokens for req in step(engine).scheduled_new_reqs}
        assert hits == {"a": 1161, "b": 1161}
        step(engine)  # Complete the prefill after the shared tail boundary.
        assert first.is_finished() and second.is_finished()
    else:
        assert run(engine, first) == 1161
        assert run(engine, add(engine, "b", tokens + [10] * 80, 1)) == 1152


def test_abort_and_losing_one_frontier_page(make_scheduler):
    engine = make_scheduler()
    first = add(engine, "a", list(range(150)), 15)
    step(engine)
    engine.finish_requests([first.request_id], RequestStatus.FINISHED_ABORTED)
    index = engine.mamba_checkpoints.frontiers
    assert not index.entries
    run(engine, add(engine, "b", [10] * 150))
    (entry,) = index.entries.values()
    page, *states = entry.blocks.values()
    engine.kv_cache_manager.block_pool.evict_blocks({page.block_id})
    assert not index.entries
    assert all(block.block_hash is None for block in states)


def test_missing_attention_prefix_prevents_frontier_restore(make_scheduler):
    engine = make_scheduler()
    first = add(engine, "seed", list(range(150)), 10)
    run(engine, first)
    manager = engine.kv_cache_manager
    (entry,) = engine.mamba_checkpoints.frontiers.entries.values()
    # Losing a page before the tail makes the whole state unusable.
    page = manager.block_pool.get_cached_block(first.block_hashes[0], [0])[0]
    manager.block_pool.evict_blocks({page.block_id})
    assert engine.mamba_checkpoints.eviction.units[entry.key].dead
    assert run(engine, add(engine, "branch", list(first.all_token_ids) + [22] * 8)) == 0


def test_gds_recovers_only_after_all_missing_pages_return(make_scheduler):
    """Rebuilding a prefix with the same keys must restore the original unit's gain."""
    engine = make_scheduler(pt="off")
    seed = add(engine, "seed", [7] * 150, 10)
    run(engine, seed)
    checkpoints = engine.mamba_checkpoints
    pool, policy = checkpoints.pool, checkpoints.eviction
    (entry,) = checkpoints.frontiers.entries.values()
    unit = policy.units[entry.key]
    original_gain = policy._gain(unit)
    assert original_gain > 0
    pages = [pool.get_cached_block(key, [0])[0] for key in seed.block_hashes[:2]]
    pool.evict_blocks({page.block_id for page in pages})
    assert unit.dead and policy._gain(unit) == 0
    run(engine, add(engine, "first-page", [7] * 64 + [8] * 22, 2))
    assert unit.dead and policy._gain(unit) == 0
    run(engine, add(engine, "both-pages", [7] * 128 + [8] * 22, 2))
    assert not unit.dead
    assert policy._gain(unit) == pytest.approx(original_gain)
    assert run(engine, add(engine, "reuse", list(seed.all_token_ids) + [11] * 20, 1)) == 159


def test_gds_fresh_admission_respects_waiting_hit(make_scheduler):
    """A short, low-scoring unit can already be needed when admission runs."""
    engine = make_scheduler(blocks=40, pt="off")
    for i in range(12):
        run(engine, add(engine, str(i), [10 + i] * 45, 4))
    seed = add(engine, "short", [51] * 20, 2)
    run(engine, seed)
    req = add(engine, "waiting", list(seed.all_token_ids) + [1] * 17, 1)
    engine.mamba_checkpoints.eviction._pinned_at = float("-inf")
    assert run(engine, req) == 21
    assert engine.mamba_checkpoints.eviction._pinned_blocks


def test_gds_evicts_only_the_low_gain_tail_before_its_base(make_scheduler):
    engine = make_scheduler(blocks=80, pt="off")
    seed = add(engine, "seed", [7] * 1100, 62)
    run(engine, seed)
    pool, policy = engine.mamba_checkpoints.pool, engine.mamba_checkpoints.eviction
    policy.new_step()
    units = {unit.num_tokens: unit for unit in policy.units.values()}
    tail, base = units[1161], units[1152]
    assert policy._gain(tail) == pytest.approx(policy.cost.seconds(1152, 1161))
    score = policy._score(tail)
    assert policy.clock < score < policy._score(base)
    free = sum(block.block_hash is None for block in pool.free_block_queue.get_all_free_blocks())
    before = policy.num_evicted_units
    grabbed = pool.get_new_blocks(free + 2)
    assert policy.num_evicted_units == before + 1
    assert policy.clock == pytest.approx(score)
    assert tail.key not in policy.units and base.key in policy.units
    pool.free_blocks(grabbed)
    assert run(engine, add(engine, "next", list(seed.all_token_ids) + [8] * 20, 1)) == 1152


def test_pool_fallback_keeps_keyless_slots_and_skips_pins(make_scheduler):
    engine = make_scheduler(blocks=20, pt="off")
    run(engine, add(engine, "seed", [7] * 30, 4))
    pool, policy = engine.mamba_checkpoints.pool, engine.mamba_checkpoints.eviction
    policy.new_step()
    queue = pool.free_block_queue
    held = pool.get_new_blocks(15)
    keyless, pinned, victim, other = queue.get_all_free_blocks()
    assert keyless.block_hash is None and pinned.block_hash is not None
    policy._pinned_blocks = {pinned.block_id: 0}
    # Force a keyless slot between cached pages in the fallback path.
    queue.remove(pinned)
    queue.prepend_n([pinned])
    assert policy._pop() is None
    grabbed = pool.get_new_blocks(2)
    assert grabbed == [keyless, victim]
    assert {b.block_id for b in queue.get_all_free_blocks()} == {pinned.block_id, other.block_id}
    pool.free_blocks(held + grabbed)


def test_pinned_orphans_reenter_heap_after_refresh(make_scheduler):
    """A waiting prefix can lose its state before the next pin refresh."""
    engine = make_scheduler(pt="off")
    pool, policy = engine.mamba_checkpoints.pool, engine.mamba_checkpoints.eviction
    seed = add(engine, "seed", [10] * 150, 10)
    run(engine, seed)
    add(engine, "waiting", list(seed.all_token_ids) + [21] * 30, 1)
    policy._pinned_at = float("-inf")
    policy.new_step()
    pages = {pool.get_cached_block(key, [0])[0].block_id for key in seed.block_hashes}
    assert pages <= policy._pinned_blocks.keys()
    pool.evict_blocks({pool.get_cached_block(key, [1])[0].block_id for key in policy.units})
    assert all(policy._orphan(pool.blocks[i]) for i in pages)
    while (victims := policy._pop()) is not None:
        assert pages.isdisjoint(b.block_id for b in victims)
    assert all(pool.blocks[i].block_hash is not None for i in pages)
    policy._pinned_at = float("-inf")
    policy.new_step()
    assert not policy._pinned_blocks
    reclaimed = set()
    while (victims := policy._pop()) is not None:
        reclaimed.update(b.block_id for b in victims)
    assert pages <= reclaimed


@pytest.mark.parametrize("pinned", [False, True])
def test_free_invalidated_page_precedes_cached_victims(make_scheduler, pinned):
    """An invalidated free page deep in the queue can satisfy the entire allocation."""
    engine = make_scheduler(blocks=20, pt="off")
    checkpoints = engine.mamba_checkpoints
    pool, policy = checkpoints.pool, checkpoints.eviction
    seed = add(engine, "seed", [1] * 30, 4)
    run(engine, seed)
    run(engine, add(engine, "other", [2] * 30, 4))
    keep, drop = checkpoints.frontiers.entries.values()
    pool.evict_blocks({drop.blocks[0].block_id})
    req = add(engine, "next", list(seed.all_token_ids) + [3] * 4, 1)
    if pinned:
        policy._pinned_at = float("-inf")
        policy.new_step()
    keyless = {b.block_id for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash is None}
    assert len(keyless) == 16
    grabbed = pool.get_new_blocks(len(keyless))
    assert {b.block_id for b in grabbed} == keyless
    assert keep.key in checkpoints.frontiers.entries
    assert policy.num_evicted_units == 0
    pool.free_blocks(grabbed)
    assert run(engine, req) == 33


def test_gds_waiting_pins_and_index_clear_on_reset(make_scheduler):
    engine = make_scheduler()
    first = add(engine, "seed", list(range(150)), 10)
    run(engine, first)
    add(engine, "next", list(first.all_token_ids) + [8] * 40)
    checkpoints = engine.mamba_checkpoints
    policy = checkpoints.eviction
    policy._pinned_at = float("-inf")
    policy.new_step()
    (entry,) = checkpoints.frontiers.entries.values()
    assert all(block.block_id in policy._pinned_blocks for block in entry.blocks.values())
    assert not checkpoints.frontiers._lookups
    assert engine.reset_prefix_cache()
    assert not policy._pinned_blocks and not policy.paths and not policy.heap
    assert not checkpoints.frontiers.entries


def test_gds_keeps_long_session_and_returns_blocks(make_scheduler):
    engine = make_scheduler(blocks=40)
    first = add(engine, "long", [7] * 1000)
    run(engine, first)
    run(engine, add(engine, "short", [8] * 200))
    run(engine, add(engine, "fill", [10] * 600, 1))
    assert engine.mamba_checkpoints.eviction.num_evicted_units > 0
    assert run(engine, add(engine, "next", list(first.all_token_ids) + [11] * 50)) == 1004
    assert engine.kv_cache_manager.block_pool.get_num_free_blocks() == 39


def test_serve_mode_is_opt_in():
    ns = Namespace(additional_config={"agentcache": {"flashstates": flash_options()}})
    inject_profile(ns, set())
    assert ns.scheduler_cls.endswith("FlashStatesAsyncScheduler")
    assert ns.worker_cls == WORKER_CLS
    with pytest.raises(ValueError, match="prefill_cost_coefficients"):
        FlashSettings.parse({"mode": "frontier_gds"})


def test_bind_factories_reports_missing_upstream_name():
    with pytest.raises(RuntimeError, match="NotAName"):
        bind_factories(sched.scheduler.KVCacheManager.__init__, NotAName=int)


@pytest.mark.parametrize(
    ("strategy", "options"),
    [("mori", {}), (None, {"strategy": "mori"}), ("progress_ttl", {"mori": {"policy": "safe"}})],
)
def test_mori_conflict_precedes_worker_and_scheduler_injection(strategy, options):
    cache = {**options, "flashstates": flash_options()}
    ns = Namespace(agentinfer_strategy=strategy, additional_config={"agentcache": cache})
    with pytest.raises(AgentInferServeError, match="mutually exclusive"):
        inject_profile(ns, set())
    assert not hasattr(ns, "worker_cls") and not hasattr(ns, "scheduler_cls")
    assert not hasattr(ns, "kv_transfer_config")


def test_mori_with_flashstates_off_preserves_mori_dispatch(monkeypatch):
    monkeypatch.setattr(vllm, "__version__", "0.33.0")
    cache = {"strategy": "mori", "flashstates": {"mode": "off"}}
    ns = Namespace(additional_config={"agentcache": cache})
    inject_profile(ns, set())
    assert ns.scheduler_cls.endswith("MoriAsyncSchedulerBridge")
    assert ns.kv_transfer_config.kv_connector == "MoriCPUOffloadConnector"
    assert not hasattr(ns, "worker_cls")


def test_direct_scheduler_rejects_mori_before_initialization():
    config = SimpleNamespace(additional_config={"agentcache": {"strategy": "mori", "flashstates": flash_options()}})
    with pytest.raises(ValueError, match="mutually exclusive"):
        FlashStatesScheduler(config, None)


@pytest.mark.parametrize("settings", [{}, {"mode": "off"}])
def test_off_does_not_override_worker_or_check_vllm_version(monkeypatch, settings):
    monkeypatch.setattr(vllm, "__version__", "0.33.0")
    ns = Namespace(worker_cls="custom.Worker", additional_config={"agentcache": {"flashstates": settings}})
    injected = inject_profile(ns, set())
    assert ns.scheduler_cls == ASYNC_SCHEDULER_CLS
    assert ns.worker_cls == "custom.Worker" and "worker_cls" not in injected
    ns.additional_config["agentcache"]["flashstates"] = flash_options()
    with pytest.raises(AgentInferServeError, match="0.31.0"):
        inject_profile(ns, set())


def test_sync_profile_preserves_pt_and_rejects_worker_conflict():
    settings = {"progress_ttl": {"mode": "off"}, "flashstates": flash_options()}
    ns = Namespace(additional_config={"agentcache": settings}, async_scheduling=False, worker_cls="auto")
    injected = inject_profile(ns, {"async_scheduling"})
    assert ns.scheduler_cls.endswith(".FlashStatesScheduler")
    assert ns.additional_config["agentcache"] == settings
    assert injected["worker_cls"] == WORKER_CLS
    ns.worker_cls = "custom.Worker"
    with pytest.raises(AgentInferServeError, match="worker"):
        inject_profile(ns, {"worker_cls"})


def test_incompatible_engine_settings_are_rejected_before_injection(make_scheduler, monkeypatch):
    from agentinfer.agentcache.flashstates.scheduler import _check_config

    engine = make_scheduler()
    config = engine.vllm_config
    native = sched.scheduler.KVCacheManager
    for owner, name, value, error in (
        (config.cache_config, "enable_prefix_caching", False, "prefix caching"),
        (config.cache_config, "prefix_cache_retention_interval", 1, "interval 0"),
        (config, "kv_transfer_config", object(), "KV connectors"),
        (config, "speculative_config", object(), "speculative decoding"),
        (config.parallel_config, "pipeline_parallel_size", 2, "pipeline"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value)
            with pytest.raises(ValueError, match=error):
                _check_config(config, BLOCK)
            assert sched.scheduler.KVCacheManager is native


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "frontier_lru"},
        {"mode": "aligned_gds", "prefill_cost_coefficients": [1, 2]},
    ],
)
def test_reject_removed_modes_before_dispatch(settings):
    ns = Namespace(additional_config={"agentcache": {"flashstates": settings}})
    with pytest.raises(AgentInferServeError, match=r"flashstates\.mode must be off or frontier_gds"):
        inject_profile(ns, set())
    assert not hasattr(ns, "worker_cls") and not hasattr(ns, "scheduler_cls")


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "unknown"},
        {"mode": "off", "prefill_cost_coefficients": [1, 2]},
        {"mode": "frontier_gds", "prefill_cost_coefficients": [1, float("nan")]},
        {"mode": "frontier_gds", "prefill_cost_coefficients": [False, 1]},
        {"mode": "frontier_gds", "prefill_cost_coefficients": [0, 1]},
        {"mode": "frontier_gds", "prefill_cost_coefficients": [1, -1]},
        {"mode": "off", "unexpected": True},
    ],
)
def test_reject_invalid_profile_before_dispatch(settings):
    ns = Namespace(additional_config={"agentcache": {"flashstates": settings}})
    with pytest.raises(AgentInferServeError):
        inject_profile(ns, set())
    assert not hasattr(ns, "worker_cls")


def test_mori_can_construct_while_flashstates_builds_its_pool(make_scheduler, monkeypatch):
    from agentinfer.agentcache.mori.engine.kv.block_pool import MoriBlockPool
    from agentinfer.agentcache.mori.engine.kv.kv_cache_manager import MoriKVCacheManager
    from agentinfer.agentcache.mori.engine.vllm_compat import mori_gpu_constructors

    spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    cache = KVCacheConfig(8, [], [KVCacheGroupSpec(["layer"], spec)])
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=BLOCK), speculative_config=None
    )

    def create_mori():
        with mori_gpu_constructors(config, cache):
            return sched.scheduler.KVCacheManager(
                cache, max_model_len=256, scheduler_block_size=BLOCK, hash_block_size=BLOCK
            )

    init = FlashBlockPool.__init__
    with ThreadPoolExecutor(1) as other:

        def init_pool(pool, *args, **kwargs):
            # Both vLLM constructor bindings must still be native at this point.
            manager = other.submit(create_mori).result(timeout=10)
            assert type(manager) is MoriKVCacheManager
            assert type(manager.block_pool) is MoriBlockPool
            init(pool, *args, **kwargs)

        monkeypatch.setattr(FlashBlockPool, "__init__", init_pool)
        engine = make_scheduler()
        assert type(engine.kv_cache_manager.block_pool) is FlashBlockPool


def test_failed_flashstates_init_leaves_native_factories_untouched(make_scheduler, monkeypatch):
    before = native_factories()

    def fail(*args, **kwargs):
        assert before == native_factories()
        raise RuntimeError("setup failed")

    monkeypatch.setattr(FlashBlockPool, "__init__", fail)
    with pytest.raises(RuntimeError, match="setup failed"):
        make_scheduler()
    assert before == native_factories()


@pytest.mark.parametrize("pt", ["on", "off"])
def test_sessions_under_pressure_keep_only_complete_units(make_scheduler, pt):
    # Adapted from FutureMLS-Lab/vllm@3cfd432, test_gds_eviction.py.
    rng = random.Random(0)
    engine = make_scheduler(pt=pt, blocks=90, batch=512)
    checkpoints = engine.mamba_checkpoints
    pool = engine.kv_cache_manager.block_pool
    sessions = [rng.choices(range(3, 30000), k=rng.randrange(80, 700)) for _ in range(6)]
    for turn in range(30):
        batch = []
        for j in range(rng.randrange(1, 3)):
            index = rng.randrange(len(sessions))
            tokens = sessions[index]
            if rng.random() < 0.2:
                tokens = tokens[: rng.randrange(1, len(tokens))]
            prompt = tokens + rng.choices(range(3, 30000), k=rng.randrange(1, 300))
            req = add(engine, f"{turn}-{j}", prompt, rng.randrange(1, 90))
            batch.append((index, req))
        for _ in range(300):
            step(engine)
            assert all(checkpoints.complete(key) for key in checkpoints.graph.units)
            free = pool.free_block_queue.get_all_free_blocks()
            assert len(free) == sum(b.ref_cnt == 0 for b in pool.blocks if not b.is_null)
            assert all(block.ref_cnt == 0 and not block.is_null for block in free)
            if all(req.is_finished() for _, req in batch):
                break
        else:
            raise AssertionError("A session stalled under memory pressure")
        for index, req in batch:
            sessions[index] = list(req.all_token_ids) if req.num_tokens < 2000 else [turn + 99] * 300
    assert pool.get_num_free_blocks() == 89
    assert checkpoints.frontiers.num_published > 0
    assert checkpoints.eviction.num_evicted_units > 0


@pytest.fixture
def cpu_copy_indices(monkeypatch):
    # vLLM's async H2D staging uses pinned memory even for a CPU target.
    # Keep the view layout and the entire copy algorithm under test on CPU.
    from agentinfer.agentcache.flashstates import worker

    monkeypatch.setattr(worker, "async_tensor_h2d", torch.as_tensor)


def test_worker_copies_the_entire_overlaid_page(cpu_copy_indices):
    # An attention view can share the address of a narrower Mamba view.
    from agentinfer.agentcache.flashstates.worker import copy_kv_cache_blocks_inplace

    storage = torch.arange(128, dtype=torch.uint8).reshape(8, 16)
    wide = storage[:4]
    narrow = wide[:, :6]
    copy_kv_cache_blocks_inplace([narrow, wide], 4, [KVCacheBlockCopy(0, 2)])
    torch.testing.assert_close(wide[2], wide[0])


def test_worker_updates_only_its_runner_after_native_zeroing(cpu_copy_indices):
    from agentinfer.agentcache.flashstates.worker import install_block_copy

    pages = torch.arange(64, dtype=torch.uint8).reshape(4, 16)
    events = []

    def native_update(output):
        events.append(output)
        if output.new_block_ids_to_zero:
            pages[output.new_block_ids_to_zero] = 0

    runner = SimpleNamespace(
        kv_caches=[pages[:, :6], pages],
        kv_cache_config=SimpleNamespace(num_blocks=4),
        update_requests=native_update,
    )
    other = SimpleNamespace(update_requests=native_update)
    install_block_copy(runner)
    empty = SchedulerOutput.make_empty()
    runner.update_requests(empty)
    assert events[0] is empty
    output = SchedulerOutput.make_empty()
    output.new_block_ids_to_zero = [2]
    output.kv_cache_block_copies = [KVCacheBlockCopy(0, 2)]
    runner.update_requests(output)
    assert len(events) == 2 and events[-1].kv_cache_block_copies is None
    assert output.kv_cache_block_copies == [KVCacheBlockCopy(0, 2)]
    assert other.update_requests is native_update
    torch.testing.assert_close(pages[2], pages[0])

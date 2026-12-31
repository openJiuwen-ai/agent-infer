# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""CPU coverage of Hybrid layout resolution, physical Program budgets and admission."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig, SchedulerConfig
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    SlidingWindowSpec,
)

from agentinfer.agentcache.mori.engine.vllm_compat import _require_dense_kv_layout, _validate_kv_layout
from agentinfer.agentcache.mori.runtime.controller import InvalidMoriAdmission, MoriProgramAdmissionController
from agentinfer.scheduling import runtime
from agentinfer.scheduling.domain import ProgramRef, ProgramState, ProgramStatus, ProgramTokenObservation, ProgramView
from agentinfer.scheduling.mori.config import MoriConfig, MoriHybridKVLayout, parse_mori_program_config
from agentinfer.scheduling.mori.factors import MoriFactors, MoriGlobalFactors, MoriProgramFactors
from agentinfer.scheduling.mori.ledger import MoriLedger
from agentinfer.scheduling.mori.safe.relief import _acting_candidates, displacement_plan, pressure_relief_plan
from agentinfer.scheduling.mori.safe.reservations import age_holder, protected_backfill_room
from agentinfer.scheduling.mori.sections import EMPTY_SECTIONS, SectionBitmap, SectionSet
from agentinfer.scheduling.mori.strategy import MoriStrategy
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.transitions import ProgramPlacement
from tests.agentcache.core.test_mori_program_scheduling import ReliefHost, native
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def test_default_ledger_is_token_based():
    assert parse_mori_program_config({}) == MoriConfig(policy="safe", kv_layout=None)
    snapshot, factors, active, _, warm, holder = ledger_inputs()
    ledger = MoriLedger(snapshot, factors, kv_layout=None)
    ledger.update_shared_prefix(10)
    assert (ledger.hbm_room, ledger.dram_room, ledger.future_release) == (200 - 2 * 196 + 48, 40 - 96, 96)
    assert ledger.required(active) == 196
    assert ledger.program_dram_blocks(warm) == 96
    assert ledger.safety_required(holder) == 196


def native_configs(
    kind,
    *,
    gpu_blocks=96,
    cpu_blocks=128,
    step_blocks=2,
    failure_policy="recompute",
    swa_window_blocks=2,
    model_blocks=128,
):
    size = 16 if kind == "gemma" else 784
    step = size * step_blocks
    maximum = size * model_blocks
    fa = FullAttentionSpec(block_size=size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    if kind == "gemma":
        overlay = SlidingWindowSpec(
            block_size=size, num_kv_heads=1, head_size=8, dtype=torch.float16, sliding_window=size * swa_window_blocks
        )
        count = 5
    else:
        overlay = MambaSpec(
            block_size=size,
            shapes=((8,),),
            dtypes=(torch.float16,),
            page_size_padded=fa.page_size_bytes,
            mamba_cache_mode="align",
        )
        count = 3
    layers = [f"layer_{i}" for i in range(count + 1)]
    groups = [KVCacheGroupSpec([layer], spec) for layer, spec in zip(layers, [fa, *([overlay] * count)], strict=True)]
    bytes_per_block = fa.page_size_bytes
    kv = KVCacheConfig(gpu_blocks, [KVCacheTensor(bytes_per_block * gpu_blocks, layers, 0, bytes_per_block)], groups)
    extra = {"cpu_bytes_to_use": cpu_blocks * bytes_per_block}
    transfer = KVTransferConfig(
        kv_connector="MoriCPUOffloadConnector",
        kv_connector_module_path="agentinfer.agentcache.mori.engine.connector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
        kv_load_failure_policy=failure_policy,
    )
    config = SimpleNamespace(
        additional_config={"agentcache": {"strategy": "mori", "mori": {"policy": "safe"}}},
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=step,
            max_num_seqs=min(8, step),
            max_model_len=maximum,
            scheduler_reserve_full_isl=True,
            disable_hybrid_kv_cache_manager=False,
            async_scheduling=True,
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks=gpu_blocks,
            enable_prefix_caching=True,
            block_size=size,
            prefix_match_unit=None,
            mamba_cache_mode="align" if kind == "qwen" else "none",
            enable_mamba_shared_prefix_checkpoint=False,
        ),
        parallel_config=SimpleNamespace(
            world_size=1,
            tensor_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_index=0,
        ),
        model_config=SimpleNamespace(
            max_model_len=maximum,
            uses_mrope=False,
            is_encoder_decoder=False,
            is_diffusion=False,
            supports_multimodal_inputs=False,
            return_sampling_mask=False,
        ),
        observability_config=SimpleNamespace(per_request_spec_decode_metrics=0, kv_cache_metrics=False),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=transfer,
        kv_events_config=None,
        ec_transfer_config=None,
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        aux_output_config=SimpleNamespace(enabled=False),
        max_in_flight_tokens=2 * step,
        max_concurrent_batches=2,
        is_mm_encoder_only=False,
        num_speculative_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        use_v2_model_runner=False,
    )
    return config, kv


def ledger_inputs(tokens=96):
    a, b, warm, holder = (ProgramRef(name, 0) for name in ("a", "b", "warm", "holder"))
    views = tuple(
        ProgramView(
            ref,
            ProgramState.ACTIVE if ref in (a, b) else ProgramState.PAUSED,
            ProgramStatus.REASONING if ref != warm else ProgramStatus.ACTING,
            ProgramTokenObservation(tokens),
        )
        for ref in (a, b, warm, holder)
    )
    snapshot = SchedulingSnapshot(10, "cpu-test", 200, views, (warm, holder), total_dram_kv_tokens=40)
    state = MoriGlobalFactors(
        active={a: None, b: None},
        warm={warm: tokens},
        waiting={holder: None},
        prefix_lengths={"prefix": tokens // 2},
        queued_since={holder: 0},
    )
    factors = MoriFactors(state)
    for ref in (a, b, warm, holder):
        factors.set_program_factors(
            ref, MoriProgramFactors(tokens=tokens, retained_tokens=tokens, prefix_group="prefix")
        )
    factors.for_program(a).future_credit = tokens
    return snapshot, factors, a, b, warm, holder


@pytest.mark.parametrize(("kind", "size", "count", "bound"), [("gemma", 16, 5, 7), ("qwen", 784, 3, 3)])
def test_layout_ledger_and_relief_in_physical_blocks(kind, size, count, bound):
    config, kv = native_configs(kind)
    layout = _validate_kv_layout(config, kv)
    assert layout.block_size == size and layout.full_groups == 1
    assert layout.swa_admission_blocks == layout.swa_window_blocks
    assert (layout.swa_admission_blocks or layout.mamba_active_blocks) == (bound,) * count
    steady = 4 if kind == "gemma" else bound
    tokens = size * 12
    assert layout.hbm_working_set_blocks(tokens, decode_horizon=0) == 12 + count * bound
    assert layout.hbm_working_set_blocks(tokens) == 13 + count * bound
    assert layout.hbm_working_set_blocks(tokens, steady_swa=True) == 13 + count * steady
    swa = layout.swa_hit_blocks or layout.swa_steady_blocks or layout.swa_admission_blocks
    dram_blocks = 12 * layout.full_groups + 2 * (sum(min(12, b) for b in swa) + len(layout.mamba_active_blocks))
    assert layout.dram_resident_blocks(tokens) == dram_blocks
    assert layout.dram_resident_blocks(0) == 0
    assert layout.dram_resident_blocks(0, decode_horizon=1) == 1 + 2 * (len(swa) + len(layout.mamba_active_blocks))
    assert layout.shared_prefix_blocks(tokens - 1) == 11

    snapshot, factors, a, b, warm, holder = ledger_inputs(tokens)
    snapshot = replace(snapshot, total_dram_kv_tokens=2 * layout.dram_resident_blocks(tokens))
    ledger = MoriLedger(snapshot, factors, layout)
    state = factors.global_factors
    factors.for_program(a).future_credit = ledger.required(a)
    ledger.update_shared_prefix(10)
    footprint = 13 + count * steady + layout.buffer_blocks
    assert ledger.hbm_room == 200 - 2 * footprint
    assert ledger.dram_room == dram_blocks
    assert ledger.future_release == footprint
    assert list(ledger.release_prefixes((a, b), 10)) == [footprint, 2 * footprint]
    assert displacement_plan(ledger, (a,), holder)[0].placement is ProgramPlacement.ASYNC
    assert ledger.warm_dram_blocks(warm) == dram_blocks
    state.first_step_tokens[holder] = 10**9
    assert age_holder(ledger, 5) is None
    assert ledger.backfill_room(holder, room=2) == 0
    state.first_step_tokens[holder] = footprint + 1
    assert age_holder(ledger, None) is None
    assert state.drain_holder is None
    assert age_holder(ledger, 5) == holder
    assert ledger.safety_required(holder) == footprint + 1
    assert protected_backfill_room(2, 7, (3, 4, 5), usable_hbm_blocks=200) == 0
    assert protected_backfill_room(4, 9, (3, 3, 4), usable_hbm_blocks=200) == 1


def test_gemma_steady_slots_and_shared_transient_reserve():
    config, kv = native_configs("gemma", step_blocks=512)
    config.max_in_flight_tokens = 16_384
    config.model_config.max_model_len = 65_536
    for index, group in enumerate(kv.kv_cache_groups[1:], 1):
        kv.kv_cache_groups[index] = replace(group, kv_cache_spec=replace(group.kv_cache_spec, sliding_window=1024))
    layout = _validate_kv_layout(config, kv)
    assert layout.swa_steady_blocks == (66,) * 5
    assert layout.swa_transient_blocks == 5120
    assert layout.buffer_blocks == 7

    snapshot, factors, a, b, _, holder = ledger_inputs(32_767)
    snapshot = replace(snapshot, total_kv_tokens=49_151)
    ledger = MoriLedger(snapshot, factors, layout)
    steady = 2048 + 330 + 7
    for ref in (a, b, holder):
        factors.for_program(ref).prefill_pending[ref.program_id] = 32_767
    assert ledger.required(a) == ledger.required(b) == steady
    assert ledger.hbm_room == 49_151 - 2 * steady - 5120
    assert ledger.admission_blocks(holder) == steady
    assert ledger.future_release == steady + 2560
    assert list(ledger.release_prefixes((a, b), 10)) == [steady + 2560, 2 * steady + 5120]
    for ref in (a, b):
        factors.for_program(ref).prefill_pending.clear()
    ledger = MoriLedger(snapshot, factors, layout)
    assert ledger.hbm_room == 49_151 - 2 * steady
    assert ledger.admission_blocks(holder) == steady + 2560
    candidate = factors.for_program(holder)
    candidate.tokens = 441
    candidate.prefill_pending[holder.program_id] = 441
    ledger = MoriLedger(snapshot, factors, layout)
    assert ledger.admission_blocks(holder) == ledger.required(holder)
    candidate.prefill_pending[holder.program_id] = 67 * layout.block_size
    assert ledger._transient_reserve(ledger._prefill_demand(holder)) == 5


def _slots(bits: int) -> SectionSet:
    return SectionSet({0: bits}, bits.bit_count()) if bits else EMPTY_SECTIONS


def test_hybrid_physical_credit_ignores_hint_and_host_counts_shared_pairs_once():
    snapshot, factors, a, b, warm, holder = ledger_inputs(784 * 8)
    snapshot = replace(snapshot, total_dram_kv_tokens=25)
    layout = MoriHybridKVLayout(784, 1, (), (3, 3, 3))
    state = factors.global_factors
    facts = {a: (0b00111, 0), b: (0b11001, 0), warm: (0b100001, 0)}
    for ref in (a, b):
        factors.for_program(ref).prefix_group = "_empty_"
    state.prefix_lengths["_empty_"] = 99_999
    state.retained_sections = lambda ref, acting: tuple(_slots(bits) for bits in facts.get(ref, (0, 0)))
    full = {a: (10, 11, 12), b: (10, 11, 13), holder: (10, 20)}
    state.full_attachments = lambda ref, requests, idle: _slots(sum(1 << bit for bit in full.get(ref, ())))
    ledger = MoriLedger(snapshot, factors, layout)
    assert ledger._shared_credit(10) == 2
    assert ledger.admission_blocks(holder) == ledger.required(holder) - 1
    assert ledger.future_release == ledger.required(a) - 2
    assert list(ledger.release_prefixes((a, b), 10)) == [
        ledger.required(a) - 2,
        ledger.required(a) + ledger.required(b) - 2,
    ]
    assert ledger.dram_room == 23
    assert ledger.program_dram_blocks(a) == 2
    assert ledger.host_commitment((a, b, warm)) == 6
    state.warm[a] = 0
    assert ledger.warm_dram_blocks(a) == 2
    assert ledger.dram_room == 21


def test_acting_price_and_progress_with_guarded_idle_displacement():
    snapshot, factors, a, b, warm, holder = ledger_inputs(8 * 784)
    snapshot = replace(
        snapshot,
        total_kv_tokens=41,
        programs=tuple(
            replace(view, status=ProgramStatus.ACTING) if view.ref == a else view for view in snapshot.programs
        ),
    )
    layout = MoriHybridKVLayout(784, 1, (), (3, 3, 3), max_model_len=10 * 784)
    state = factors.global_factors
    state.retained_sections = lambda ref, acting: (
        _slots(0b111111 << (0 if ref == a else 6)),
        _slots(0b111111) if acting else EMPTY_SECTIONS,
    )
    state.full_attachments = lambda ref, requests, acting: (
        _slots(0b11111111 << 10) if ref == a and acting else EMPTY_SECTIONS
    )
    idle = factors.for_program(a)
    idle.future_credit = None
    idle.acting_since = 8
    idle.reasoning_history.append(2.0)
    active = factors.for_program(b)
    ledger = MoriLedger(snapshot, factors, layout)
    assert ledger.required(a) == 8 + 6
    assert ledger.required(b) == 9 + 9 + 1
    active.tokens = 10 * 784
    assert ledger.required(b) == 10 + 9 + 1
    assert ledger.dram_room >= ledger.program_dram_blocks(a)
    assert _acting_candidates(ledger, force=False) == (a,)
    plan = pressure_relief_plan(ledger, [(holder, "")], force=False)
    assert [(request.program, request.placement) for request in plan] == [
        (a, ProgramPlacement.ASYNC),
        (holder, ProgramPlacement.INTERACTIVE),
    ]
    idle.acting_since = 9
    assert _acting_candidates(ledger, force=False) == ()
    assert _acting_candidates(ledger, force=True) == ()
    assert pressure_relief_plan(ledger, [(holder, "")], force=False) is None


@pytest.mark.parametrize("reason", ["dp", "pcp", "policy", "prefix", "spec", "hash", "mamba", "mtp", "full"])
def test_layout_rejects_unsupported_native_configs(reason):
    config, kv = native_configs("qwen")
    if reason in {"dp", "pcp"}:
        attr = {"dp": "data_parallel_size", "pcp": "prefill_context_parallel_size"}[reason]
        setattr(config.parallel_config, attr, 2)
    elif reason == "policy":
        config.scheduler_config.policy = "priority"
    elif reason == "prefix":
        config.cache_config.enable_prefix_caching = False
    elif reason == "spec":
        config.speculative_config = object()
    elif reason == "hash":
        config.cache_config.prefix_match_unit = 16
    elif reason in {"mamba", "mtp", "full"}:
        group = kv.kv_cache_groups[0 if reason == "full" else 1]
        update = {
            "mamba": {"mamba_cache_mode": "none"},
            "mtp": {"num_speculative_blocks": 1},
            "full": {"attention_chunk_size": 10},
        }
        kv.kv_cache_groups[0 if reason == "full" else 1] = replace(
            group, kv_cache_spec=replace(group.kv_cache_spec, **update[reason])
        )
    message = "native FCFS waiting queue" if reason == "policy" else "MORI hybrid"
    with pytest.raises(ValueError, match=message):
        _validate_kv_layout(config, kv)


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
@pytest.mark.parametrize("tp", [2, 4])
def test_hybrid_layout_allows_tensor_parallel(kind, tp):
    config, kv = native_configs(kind)
    single_rank = _validate_kv_layout(config, kv)
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.world_size = tp
    assert _validate_kv_layout(config, kv) == single_rank


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
@pytest.mark.parametrize("dimension", ["data_parallel_size", "prefill_context_parallel_size"])
def test_hybrid_layout_rejects_dp_or_pcp_with_tensor_parallel(kind, dimension):
    config, kv = native_configs(kind)
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.world_size = 4
    setattr(config.parallel_config, dimension, 2)
    with pytest.raises(ValueError, match="DP=PCP=1"):
        _validate_kv_layout(config, kv)


def test_hybrid_parked_order_prioritizes_returners_then_new_by_admission_size():
    now = 100.0
    state = MoriGlobalFactors()
    factors = MoriFactors(state)
    views = []
    for name, tier, waited, tokens in (
        ("warm-fresh", "warm", 2, 100),
        ("warm-aged", "warm", 21, 150),
        ("return-fresh", "returning", 3, 100),
        ("return-aged", "returning", 22, 150),
        ("urgent-a", "new", 40, 95),
        ("urgent-b", "new", 50, 900),
        ("aged-a", "new", 20, 400),
        ("aged-b", "new", 30, 750),
        ("fresh-tie", "new", 5, 80),
        ("fresh-small", "new", None, 32),
    ):
        ref = ProgramRef(name, 0)
        views.append(ProgramView(ref, ProgramState.PAUSED, ProgramStatus.REASONING, ProgramTokenObservation(tokens)))
        factors.set_program_factors(ref, MoriProgramFactors(steps=1 if tier == "new" else 2, tokens=tokens))
        if tier == "warm":
            state.warm[ref] = tokens
        else:
            state.waiting[ref] = None
        if waited is not None:
            state.queued_since[ref] = now - waited
    snapshot = SchedulingSnapshot(now, "cpu-test", 500, tuple(views), tuple(view.ref for view in views))
    layout = MoriHybridKVLayout(16, 1, (), (2,))
    strategy = MoriStrategy(MoriConfig(policy="safe", kv_layout=layout))
    order = strategy._parked_order(MoriLedger(snapshot, factors, layout), now)
    expected = [
        "warm-fresh",
        "warm-aged",
        "return-fresh",
        "return-aged",
        "fresh-small",
        "urgent-a",
        "fresh-tie",
        "aged-a",
        "aged-b",
        "urgent-b",
    ]
    assert [ref.program_id for ref, _ in order] == expected
    dense = strategy._parked_order(MoriLedger(snapshot, factors), now)
    assert [ref.program_id for ref, _ in dense] == [
        *expected[:4],
        "fresh-small",
        "fresh-tie",
        "urgent-a",
        "aged-a",
        "aged-b",
        "urgent-b",
    ]


def test_dense_layout_remains_single_full_attention():
    config, kv = native_configs("qwen")
    dense = replace(kv, kv_cache_groups=kv.kv_cache_groups[:1])
    assert _validate_kv_layout(config, dense) is None


def test_host_reclaim_rechecks_victim_cost_without_section_observations():
    snapshot, factors, victim, _, warm, target = ledger_inputs(16)
    layout = MoriHybridKVLayout(16, 1, (), (3,))
    factors.for_program(victim).retained_tokens = 8 * 16
    # Three slots in the warm set. Reclaiming all three still cannot fit a ten-slot victim.
    ledger = MoriLedger(replace(snapshot, total_dram_kv_tokens=8), factors, layout)
    assert ledger.host_commitment([warm]) == 3
    assert ledger.host_commitment([victim]) == 10
    assert [(op.program, op.placement) for op in displacement_plan(ledger, (victim,), target)] == [
        (victim, ProgramPlacement.INACTIVE)
    ]


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_layout_does_not_enable_serving_or_aging(kind):
    config, kv = native_configs(kind)
    layout = _validate_kv_layout(config, kv)
    with pytest.raises(ValueError, match="one dense"):
        _require_dense_kv_layout(config, kv)
    for threshold in (0, 10):
        with pytest.raises(ValueError, match="aging_threshold_s=None"):
            MoriConfig(policy="safe", kv_layout=layout, aging_threshold_s=threshold)


def test_section_snapshots_keep_shared_slots_across_segment_updates():
    bitmap = SectionBitmap()
    for slot in (7, 4095, 4096, 4096):
        bitmap.set(slot, True)
    before = bitmap.snapshot()
    assert before.size == 3 and bitmap.snapshot() is before
    bitmap.set(4096, False)
    bitmap.set(4096, False)
    bitmap.set(8193, True)
    after = bitmap.snapshot()
    assert before.overlap(after) == before.intersection(after).size == 2
    assert before.union(after).size == 4 and after.size == 3
    assert before.segments[1] == 1 and 1 not in after.segments


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
@pytest.mark.parametrize("max_tokens", [64, 2048])
def test_all_acting_waits_for_eligibility_and_retries_one_atomic_placement(monkeypatch, kind, max_tokens):
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock.now))
    layout = _validate_kv_layout(*native_configs(kind))
    need = layout.hbm_working_set_blocks(3) + layout.buffer_blocks
    # Budget both idle checkpoints so the HBM overflow path cannot preempt relief.
    capacity = max(need, layout.dram_resident_blocks(4))
    assert capacity < 2 * need
    host = ReliefHost(capacity, 0)
    control = MoriProgramAdmissionController(host, MoriConfig(policy="safe", kv_layout=layout))
    dispatched = []

    def add(name):
        request = native(name, name, name, 100_000)
        request.sampling_params.max_tokens = max_tokens
        control.add_request(request, lambda child: dispatched.append(child.request_id))
        return request

    victim = add("victim")
    factors = control.runtime.strategy_factors
    program = factors.for_program(victim._mori_program_ref)
    assert program.prefill_pending == {"victim": 3}
    control.progress("victim", 1)
    control.native_output(victim, 1)
    assert program.tokens == 4 and not program.prefill_pending
    clock.now = 2
    waiting = add("waiting")
    ledger = MoriLedger(control.runtime._snapshot(), factors, layout)
    assert ledger.admission_blocks(waiting._mori_program_ref) == need
    clock.now = 11
    control.finish("victim", 4, 3, 0)
    assert not program.native_requests
    clock.now = 20
    control.tick()
    assert program.acting_ratio(clock.now) < 0.5 and dispatched == ["victim"] and not host.plans

    def reject(operations):
        raise ValueError("injected placement failure")

    clock.now = 21
    assert program.acting_ratio(clock.now) == 0.5
    with monkeypatch.context() as patch:
        patch.setattr(host, "apply_program_ops_atomic", reject)
        control.tick()
    assert factors.global_factors.atomic_rejections == 1 and dispatched == ["victim"]
    assert victim._mori_program_ref in factors.global_factors.active
    assert waiting._mori_program_ref in factors.global_factors.waiting
    clock.now = 22
    assert control.tick()
    assert dispatched == ["victim", "waiting"]
    assert host.operations[-2:] == [("victim", "inactive"), ("waiting", "interactive")]
    assert len(host.plans) == 1


def test_displacement_recomputes_waiter_overlap_at_each_boundary():
    snapshot, factors, a, b, _, c = ledger_inputs(8 * 784)
    state = factors.global_factors
    full = {a: (10, 11, 12), b: (10, 11, 13), c: (10, 12, 20)}
    state.full_attachments = lambda ref, requests, acting: _slots(sum(1 << slot for slot in full[ref]))
    ledger = MoriLedger(replace(snapshot, total_kv_tokens=36), factors, MoriHybridKVLayout(784, 1, (), (3, 3, 3)))
    assert (ledger.hbm_room, ledger.admission_blocks(c)) == (0, 17)
    rows = ledger.displacement_footprints((a, b))
    assert [(released, ledger.admission_delta(c, slots, demand)) for released, slots, demand in rows] == [
        (17, 18),
        (36, 19),
    ]
    assert ledger.future_release == 17
    factors.for_program(b).future_credit = ledger.required(b)
    assert ledger.future_release == 36


@pytest.mark.parametrize(
    ("hybrid", "capacity", "reported", "resumed", "displaced"),
    [
        (False, 1000, 350, False, False),
        (False, 1000, 650, True, True),
        (True, 7, 784, True, False),
        (True, 6, 784, False, False),
    ],
)
def test_safe_completion_and_next_tick(monkeypatch, hybrid, capacity, reported, resumed, displaced):
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock.now))
    layout = MoriHybridKVLayout(784, 1, (), (3,)) if hybrid else None
    host = ReliefHost(capacity, 0)
    control = MoriProgramAdmissionController(host, MoriConfig(policy="safe", kv_layout=layout))
    state = control.runtime.strategy_factors.global_factors
    if hybrid:
        state.full_attachments = lambda ref, ids, acting: _slots(1) if acting else EMPTY_SECTIONS
        state.retained_sections = lambda ref, acting: (EMPTY_SECTIONS, _slots(2) if acting else EMPTY_SECTIONS)
    dispatched = []
    for name, chars in (("a", 3000), ("c", 2000)):
        req = native(name, name, name, chars)
        if hybrid:
            req.num_prompt_tokens = 784
        control.add_request(req, lambda child: dispatched.append(child.request_id))
    assert dispatched == ["a"]
    clock.now = 11
    control.finish("a", reported, 784 if hybrid else 600, 0)
    assert dispatched == (["a", "c"] if resumed else ["a"])
    assert (ProgramRef("a", 0) not in state.active) == displaced
    assert bool(host.plans) == displaced
    clock.now = 21
    control.tick()
    assert dispatched == ["a", "c"]


@pytest.mark.parametrize("warm_first", [True, False])
def test_relief_preserves_waiter_order_and_reclaims_only_idle_warm_pages(warm_first):
    a, b, c, d, x, y = (ProgramRef(name, 0) for name in "abcdxy")
    state = MoriGlobalFactors(active={a: None, b: None}, warm={c: 0, x: 0, y: 0}, waiting={d: None})
    factors = MoriFactors(state)
    views = []
    for ref in (a, b, c, d, x, y):
        status = ProgramStatus.ACTING if ref in (a, b, x) else ProgramStatus.REASONING
        placement = ProgramState.ACTIVE if ref in state.active else ProgramState.PAUSED
        tokens = 784 if ref == c else 3
        views.append(ProgramView(ref, placement, status, ProgramTokenObservation(tokens)))
        factors.set_program_factors(ref, MoriProgramFactors(tokens=tokens))
    for ref, since in ((a, 7), (b, 8)):
        program = factors.for_program(ref)
        program.acting_since = since
        program.reasoning_history.append(1)
    gpu = {a: (1, 2, 3, 4), b: (1, 5, 6, 7), c: (2,)}
    host = {c: (5, 10), x: (1, 2, 3), y: (3, 4), a: (3, 5, 6, 7), b: (3, 7, 8, 9)}
    state.full_attachments = lambda ref, ids, acting: _slots(sum(1 << i for i in gpu.get(ref, ())))
    state.retained_sections = lambda ref, acting: (_slots(sum(1 << i for i in host.get(ref, ()))), EMPTY_SECTIONS)
    state.first_step_tokens[c] = 6
    snapshot = SchedulingSnapshot(10, "cpu", 9, tuple(views), (c, d, y), total_dram_kv_tokens=6)
    ledger = MoriLedger(snapshot, factors, MoriHybridKVLayout(784, 1, (), (3,)))
    assert (ledger.hbm_room, ledger.admission_blocks(c), ledger.admission_blocks(d)) == (2, 5, 3)
    ordered = [(c, ""), (d, "")]
    plan = pressure_relief_plan(ledger, ordered if warm_first else ordered[::-1], force=False)
    expected = [(x, ProgramPlacement.INACTIVE), (a, ProgramPlacement.ASYNC)]
    if warm_first:
        expected.append((b, ProgramPlacement.INACTIVE))
    expected.append((c if warm_first else d, ProgramPlacement.INTERACTIVE))
    assert [(op.program, op.placement) for op in plan] == expected


def test_hybrid_release_cancels_unadmitted_children_and_checks_waiters():
    control = MoriProgramAdmissionController(
        ReliefHost(3, 0), MoriConfig(policy="safe", kv_layout=MoriHybridKVLayout(784, 1, (), (3,)))
    )
    dispatched = []
    for name in ("resident", "cancelled", "waiting"):
        control.add_request(native(name, name, name, 3, n=2), dispatched.append)
    assert control.release("cancelled")
    with pytest.raises(InvalidMoriAdmission, match="cancelled before admission"):
        control.add_request(native("late", "cancelled", "cancelled", 3, n=2), dispatched.append)
    assert [r.request_id for r in dispatched] == ["resident"]
    assert control.release("resident")
    assert [r.request_id for r in dispatched] == ["resident", "waiting"]


def test_late_child_after_release_keeps_the_original_program_generation():
    layout = MoriHybridKVLayout(784, 1, (), (3,))
    control = MoriProgramAdmissionController(ReliefHost(16, 0), MoriConfig(policy="safe", kv_layout=layout))
    dispatched = []
    first = native("first", "old", "p", 3, n=2)
    current = native("current", "new", "p", 3)
    late = native("late", "old", "p", 3, n=2)
    control.add_request(first, dispatched.append)
    assert control.release("p")
    control.add_request(current, dispatched.append)
    control.add_request(late, dispatched.append)
    assert dispatched == [first, current, late]
    assert late._mori_program_ref == first._mori_program_ref != current._mori_program_ref

    control.native_output(late, 1)
    control.finish("old", 4, 3, 0)
    factors = control.runtime.strategy_factors
    assert factors.for_program(first._mori_program_ref) is None
    program = factors.for_program(current._mori_program_ref)
    assert program.tokens == 3 and program.native_requests == {"current"}
    assert program.prefill_pending == {"current": 3}


def test_dense_active_reentry_keeps_its_existing_admission():
    host = ReliefHost(200, 0, first_step=201)
    control = MoriProgramAdmissionController(host, MoriConfig(policy="safe"))
    dispatched = []
    first = native("first", "first", "program", 3)
    control.add_request(first, dispatched.append)
    control.finish("first", 4, 3, 0)
    second = native("waiting", "waiting", "program", 3)
    control.add_request(second, dispatched.append)
    assert dispatched == [first, second]
    assert first._mori_program_ref in control.runtime.strategy_factors.global_factors.active


@pytest.mark.parametrize("overlap", [True, False])
def test_reentry_can_only_park_a_program_whose_requests_are_all_waiting(overlap):
    layout = MoriHybridKVLayout(784, 1, (), (3,))
    host = ReliefHost(3, 0, first_step=4)
    control = MoriProgramAdmissionController(host, MoriConfig(policy="safe", kv_layout=layout))
    dispatched = []
    first = native("first", "first", "program", 3)
    control.add_request(first, dispatched.append)
    assert dispatched == [first]
    if not overlap:
        control.finish("first", 4, 3, 0)

    second = native("waiting", "waiting", "program", 3)
    control.add_request(second, dispatched.append)
    state = control.runtime.strategy_factors.global_factors
    ref = first._mori_program_ref
    if overlap:
        assert ref in state.active and dispatched == [first, second]
    else:
        assert ref in state.waiting and dispatched == [first]
        control.cancel("waiting")
        program = control.runtime.strategy_factors.for_program(ref)
        assert program is None or not (program.prefill_pending or program.native_requests)

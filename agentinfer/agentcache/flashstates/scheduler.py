# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Opt-in FlashStates adapters for the vLLM 0.31 V1 scheduler."""

from collections.abc import Callable

import vllm
from vllm.logger import init_logger
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_coordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched import scheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, get_manager_for_kv_cache_spec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request, RequestStatus

from agentinfer.agentcache.core.scheduler import AgentCacheAsyncSchedulerBridge, AgentCacheSyncSchedulerBridge

from .config import WORKER_CLS, FlashSettings, require_supported_version
from .manager import HybridCheckpointManager
from .pool import FlashBlockPool, FlashMambaManager
from .vllm_compat import bind_factories

logger = init_logger("vllm.agentinfer.flashstates.scheduler")


def _group_manager(kv_cache_spec, max_in_flight_tokens, max_model_len, role=None, **kwargs):
    if KVCacheSpecRegistry.get_manager_class(kv_cache_spec, role) is MambaManager:
        return FlashMambaManager(kv_cache_spec, **kwargs)
    return get_manager_for_kv_cache_spec(kv_cache_spec, max_in_flight_tokens, max_model_len, role, **kwargs)


class _FlashPoolInit(kv_cache_coordinator.KVCacheCoordinator):
    __init__ = bind_factories(
        kv_cache_coordinator.KVCacheCoordinator.__init__,
        BlockPool=FlashBlockPool,
        get_manager_for_kv_cache_spec=_group_manager,
    )


class _FlashCoordinator(kv_cache_coordinator.HybridKVCacheCoordinator, _FlashPoolInit):
    """HybridKVCacheCoordinator calls the private pool initializer via super()."""


class FlashKVCacheManager(KVCacheManager):
    checkpoints: HybridCheckpointManager
    drop_scratch: Callable[[], bool]

    # Keep the native layout selection and specialize only the hybrid case.
    _init_cache = bind_factories(
        KVCacheManager.__init__,
        get_kv_cache_coordinator=bind_factories(
            kv_cache_coordinator.get_kv_cache_coordinator, HybridKVCacheCoordinator=_FlashCoordinator
        ),
    )

    def __init__(self, *args, **kwargs):
        self._init_cache(*args, **kwargs)
        self._boundaries: list[tuple[Request, list[KVCacheBlock]]] = []

    def new_step_starts(self) -> None:
        super().new_step_starts()
        self.checkpoints.eviction.new_step()

    def peek_frontier_tokens(self, request: Request, blocks, hit: int, limit: int) -> int:
        """PT may sample a queued request repeatedly without committing its hit."""
        return self.checkpoints.frontiers.peek_blocks(request, blocks, hit, limit)[1]

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int, int]:
        blocks, hit, junction = super().get_computed_blocks(request)
        if self.prefix_cache_lookup_enabled(request):
            expanded, hit = self.checkpoints.frontiers.extend(request, blocks.blocks, hit, request.num_tokens - 1)
            if expanded is not blocks.blocks:
                blocks = self.create_kv_cache_blocks(expanded)
            if junction <= hit:
                junction = 0
        self.checkpoints.admitted(request, blocks, hit)
        return blocks, hit, junction

    def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None:
        # vLLM invokes this after actual admission, including with log_stats=False.
        super().record_prefix_cache_stats(request, num_hits)
        self.checkpoints.allocated(request, num_hits)

    def allocate_slots(self, request: Request, *args, **kwargs) -> KVCacheBlocks | None:
        running = request.status == RequestStatus.RUNNING
        sources = None
        if (
            running
            and request.num_computed_tokens > request.num_prompt_tokens
            and request.num_computed_tokens % self.checkpoints.block_size == 0
        ):
            # Save the old block identities before vLLM moves to the next column.
            sources = self.checkpoints.decode_boundary_sources(request)
        result = super().allocate_slots(request, *args, **kwargs)
        while result is None and running and self.drop_scratch():
            result = super().allocate_slots(request, *args, **kwargs)
        if result is not None and sources is not None:
            self._boundaries.append((request, sources))
        return result

    def flush_boundaries(self) -> None:
        # All running requests get first claim on the pool. A previous selection
        # can be preempted before the native running loop completes.
        for request, sources in self._boundaries:
            if request.status == RequestStatus.RUNNING:
                self.checkpoints.snapshot_decode_boundary(request, sources)
        self._boundaries.clear()

    def take_kv_cache_block_copies(self):
        # The waiting loop may be skipped when the step's token budget is spent.
        self.flush_boundaries()
        return super().take_kv_cache_block_copies()


def _check_config(config, block_size: int) -> None:
    require_supported_version()
    parallel = config.parallel_config
    cache = config.cache_config
    if (
        not cache.enable_prefix_caching
        or cache.mamba_cache_mode != "align"
        or cache.prefix_cache_retention_interval != 0
    ):
        raise ValueError("FlashStates requires prefix caching, Mamba align and retention interval 0")
    if not config.use_v2_model_runner or parallel.worker_cls != WORKER_CLS:
        raise ValueError("FlashStates requires the AgentInfer V2 GPU worker")
    if config.speculative_config is not None or cache.use_replayssm or config.kv_transfer_config is not None:
        raise ValueError("FlashStates does not support KV connectors, speculative decoding or ReplaySSM")
    if config.kv_events_config is not None and config.kv_events_config.enable_kv_cache_events:
        raise ValueError("FlashStates does not support KV cache events")
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
    ):
        raise ValueError("FlashStates requires pipeline and context parallel sizes of 1")
    if 0 < config.scheduler_config.long_prefill_token_threshold < block_size:
        raise ValueError("FlashStates requires a long prefill threshold of zero or at least one block")


class _FlashScheduler(scheduler.Scheduler):
    """Retain native scheduling and the PT bridge, changing only this engine's pool."""

    kv_cache_manager: FlashKVCacheManager

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        options = vllm_config.additional_config["agentcache"]
        settings = FlashSettings.from_agentcache(options)
        if settings.cost is None:
            raise ValueError("Use the native AgentCache bridge for flashstates.mode=off")
        block_size = kwargs["block_size"] if "block_size" in kwargs else args[1]
        _check_config(vllm_config, block_size)
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)

        manager = self.kv_cache_manager
        if not isinstance(manager, FlashKVCacheManager):
            raise RuntimeError("Failed to install the FlashStates KV manager")
        self.mamba_checkpoints = HybridCheckpointManager(
            manager.coordinator,
            get_hash_fn_by_name(self.cache_config.prefix_caching_hash_algo),
            lambda: self.waiting,
            settings.cost,
            reserve_full_isl=self.scheduler_reserve_full_isl,
        )
        manager.checkpoints = self.mamba_checkpoints
        manager.drop_scratch = self._drop_scratch
        self._report = options.get("observability", {}).get("enabled", False)
        logger.info(
            "FlashStates active mode=%s vLLM=%s blocks=%d block_size=%d recurrent_groups=%d",
            settings.mode,
            vllm.__version__,
            manager.block_pool.num_gpu_blocks,
            self.block_size,
            len(self.mamba_checkpoints.mamba_groups),
        )

    def _drop_scratch(self) -> bool:
        if self.policy == SchedulingPolicy.PRIORITY:
            order = sorted(self.running, key=lambda r: (r.priority, r.arrival_time), reverse=True)
        else:
            order = reversed(self.running)
        return any(self.mamba_checkpoints.drop_decode_boundary_scratch(r.request_id) for r in order)

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        self.kv_cache_manager.flush_boundaries()
        return super()._handle_blocked_waiting_request(request)

    def _free_request(self, request: Request, delay_free_blocks: bool = False):
        checkpoints = self.mamba_checkpoints
        checkpoints.request_finished(request)
        result = super()._free_request(request, delay_free_blocks)
        if self._report:
            index, policy = checkpoints.frontiers, checkpoints.eviction
            logger.info(
                "FlashStates counters units=%d published=%d frontier_hits=%d frontier_tokens=%d evicted_units=%d evicted_blocks=%d",
                len(checkpoints.graph.units),
                index.num_published,
                index.num_hits,
                index.num_hit_tokens,
                policy.num_evicted_units,
                policy.num_evicted_blocks,
            )
        return result


class _FlashCacheInit(scheduler.Scheduler):
    """Last in the bridge chain so both PT and AsyncScheduler still initialize."""

    __init__ = bind_factories(scheduler.Scheduler.__init__, KVCacheManager=FlashKVCacheManager)


class FlashStatesAsyncScheduler(_FlashScheduler, AgentCacheAsyncSchedulerBridge, _FlashCacheInit):
    """Asynchronous scheduling with local FlashStates."""


class FlashStatesScheduler(_FlashScheduler, AgentCacheSyncSchedulerBridge, _FlashCacheInit):
    """Synchronous scheduling with local FlashStates."""

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
# Adapted from FutureMLS-Lab/vllm@3cfd432 (FlashStates) for vLLM 0.31.0.
"""Checkpoint lifecycle for one native scheduler and its private KV pool."""

from collections.abc import Callable, Iterable
from typing import Any

from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import Request, RequestStatus

from .cost import PrefillCostModel
from .eviction import GreedyDualSizeEviction
from .frontier import FrontierIndex
from .pool import FlashBlockPool, FlashMambaManager
from .units import CheckpointGraph


class HybridCheckpointManager:
    def __init__(
        self,
        coordinator: KVCacheCoordinator,
        hash_fn: Callable[[Any], bytes],
        waiting: Callable[[], Iterable[Request]],
        cost: PrefillCostModel,
        *,
        reserve_full_isl: bool,
    ):
        groups = coordinator.single_type_managers
        self.pool = coordinator.block_pool
        self.block_size = coordinator.scheduler_block_size
        pages = [i for i, group in enumerate(groups) if type(group) is FullAttentionManager]
        states = [i for i, group in enumerate(groups) if isinstance(group, FlashMambaManager)]
        if not pages or not states or len(pages) + len(states) != len(groups):
            raise ValueError("FlashStates needs full attention and Mamba groups only")
        if not isinstance(self.pool, FlashBlockPool) or any(group.block_pool is not self.pool for group in groups):
            raise ValueError("FlashStates requires one shared GPU block pool")
        if self.pool.hash_block_size != self.block_size or any(group.block_size != self.block_size for group in groups):
            raise ValueError("FlashStates requires equal scheduler, hash and group block sizes")
        self.mamba_managers = [groups[i] for i in states]
        self.mamba_groups = frozenset(states)
        self.frontiers = FrontierIndex(coordinator, hash_fn, pages, states, reserve_full_isl=reserve_full_isl)
        self.eviction = GreedyDualSizeEviction(coordinator, self.frontiers, cost, waiting)
        self.graph = CheckpointGraph(self.block_size, self.eviction)
        self._resume: dict[str, BlockHash] = {}
        self._touched: dict[str, set[BlockHash]] = {}
        self.num_scratch_skipped = 0
        self.num_scratch_dropped = 0
        self.pool.checkpoints = self

    def complete(self, key: BlockHash) -> bool:
        cached = self.pool.cached_block_hash_to_block
        return all(
            cached.get_one_block(make_block_hash_with_group_id(key, m.kv_cache_group_id)) is not None
            for m in self.mamba_managers
        )

    def held(self, key: BlockHash) -> bool:
        cached = self.pool.cached_block_hash_to_block
        return any(
            block.ref_cnt
            for m in self.mamba_managers
            for block in cached.get_all_blocks(make_block_hash_with_group_id(key, m.kv_cache_group_id))
        )

    def state_cached(self, key: BlockHash, num_tokens: int, request: Request | None) -> None:
        if self.complete(key):
            self.graph.inserted(key, num_tokens)
        if request is not None:
            self.eviction.record(key, num_tokens, request)

    def keys_removed(self, keys: list[BlockHashWithGroupId]) -> None:
        self.frontiers.removed(keys)
        cached = self.pool.cached_block_hash_to_block
        for grouped in keys:
            if get_group_id(grouped) not in self.mamba_groups:
                continue
            key = get_block_hash(grouped)
            if key in self.graph.units and cached.get_one_block(grouped) is None:
                self.graph.removed(key)
        self.eviction.keys_removed(keys)

    def release(self, key: BlockHash) -> None:
        """A replaced aligned leaf stays eligible for GDS until eviction."""
        unit = self.graph.units.get(key)
        if unit is not None and not unit.frontier:
            self.graph.leaves.discard(key)
            return
        self.graph.removed(key)
        if self.frontiers.drop(key):
            return
        cached = self.pool.cached_block_hash_to_block
        for manager in self.mamba_managers:
            grouped = make_block_hash_with_group_id(key, manager.kv_cache_group_id)
            while (block := cached.get_one_block(grouped)) is not None:
                if block.ref_cnt or not self.pool._maybe_evict_cached_block(block):
                    break

    def admitted(self, request: Request, blocks: KVCacheBlocks, num_hits: int) -> None:
        """Track the current candidate, without marking a tentative lookup as a hit."""
        resume = self.frontiers.resumed_at(request.request_id, num_hits)
        if resume is None and num_hits:
            for group in blocks.blocks:
                if group and group[-1].block_hash is not None:
                    resume = get_block_hash(group[-1].block_hash)
                    break
        if resume is None:
            self._resume.pop(request.request_id, None)
        else:
            self._resume[request.request_id] = resume
        self.graph.admitted(request.request_id, resume)

    def allocated(self, request: Request, num_hits: int) -> None:
        """The request got its blocks ``num_hits`` tokens in: each unit it
        resumes at counts one hit per request, however often a refused
        allocation repeats the lookup."""
        self.frontiers.admitted(request, num_hits)
        resume = self._resume.pop(request.request_id, None)
        if resume is None:
            return
        counted = self._touched.setdefault(request.request_id, set())
        if resume not in counted:
            counted.add(resume)
            self.graph.touched(resume)

    def request_finished(self, request: Request) -> None:
        """Only publish valid, completed requests, before the native free."""
        request_id = request.request_id
        self._resume.pop(request_id, None)
        self._touched.pop(request_id, None)
        try:
            if request.status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
                self._publish(request)
        finally:
            self.graph.forget(request_id)
            self.frontiers.superseded.pop(request_id, None)
            self.frontiers.forget(request_id)

    def _publish(self, request: Request) -> None:
        request_id = request.request_id
        leaf = self._publish_decode_boundary(request)
        superseded = self.frontiers.superseded.pop(request_id, ())
        if superseded and self._resume:
            waiting = set(self._resume.values())
            superseded = tuple(k for k in superseded if k not in waiting)
        for key in superseded:
            unit = self.graph.units.get(key)
            if (
                unit is not None
                and unit.frontier
                and key in self.graph.leaves
                and not unit.children
                and not unit.hits
                and not self.held(key)
            ):
                self.release(key)
        graph = self.graph
        if leaf is not None and leaf in graph.units:
            graph.link(request_id, leaf)
            self._replace_leaf(request_id, leaf, boundary=True)
            # The scratch block was cached before its request path was known.
            self.eviction.record(leaf, graph.units[leaf].num_tokens, request)
        else:
            leaf = None
        frontier = self.frontiers.publish(request)
        if frontier is not None:
            self.state_cached(frontier, request.num_computed_tokens, request)
            graph.link(request_id, frontier)
            if leaf is None:
                self._replace_leaf(request_id, frontier)
            else:
                graph.leaves.add(frontier)

    def _replace_leaf(self, request_id: str, key: BlockHash, boundary: bool = False) -> None:
        """``key`` becomes its session's leaf; release the leaf the request
        resumed from unless it is a branch point or held. When that was a
        frontier and ``key`` a later boundary state, the boundary state the
        frontier extended goes too, unless another continuation reached it."""
        graph = self.graph
        graph.leaves.add(key)
        old = graph.resumed.get(request_id)
        if old is None or old == key or old not in graph.leaves:
            return
        unit = graph.units.get(old)
        if unit is None or unit.is_branch_point or self.held(old):
            return
        shadowed = None
        if boundary and unit.frontier and unit.parent is not None:
            parent = graph.units.get(unit.parent)
            if (
                parent is not None
                and not parent.frontier
                and not parent.children - {old}
                and not parent.hits
                and unit.parent in graph.leaves
                and not self.held(unit.parent)
            ):
                shadowed = unit.parent
        self.release(old)
        if shadowed is not None and shadowed in graph.units:
            self.release(shadowed)

    def reset(self) -> None:
        """The prefix cache was reset while no request held a block."""
        self.graph.clear()
        self._resume.clear()
        self._touched.clear()
        self.eviction.reset()
        self.frontiers.reset()

    # Decode-boundary states.
    def decode_boundary_sources(self, request: Request) -> list[KVCacheBlock] | None:
        """The block holding the request's running state in every Mamba
        group, or None unless every group has one."""
        running = []
        for manager in self.mamba_managers:
            block = _running_block(manager, request.request_id)
            if block is None:
                return None
            running.append(block)
        return running

    def snapshot_decode_boundary(
        self,
        request: Request,
        running: list[KVCacheBlock],
        position: int | None = None,
    ) -> None:
        """Copy the state at a block boundary (``running``, taken before this
        step's allocation) into the request's scratch block in every Mamba
        group, or in none. ``position``: the boundary (default the request's
        computed tokens). A snapshot leaves a block free."""
        request_id = request.request_id
        managers = self.mamba_managers
        new = sum(request_id not in m.decode_boundary_scratch for m in managers)
        if new and self.pool.get_num_free_blocks() <= new:
            self.num_scratch_skipped += 1
            return
        for manager, block in zip(managers, running, strict=True):
            entry = manager.decode_boundary_scratch.get(request_id)
            scratch = self.pool.get_new_blocks(1)[0] if entry is None else entry[0]
            manager.queue_block_copy(block, scratch)
            manager.decode_boundary_scratch[request_id] = (
                scratch,
                request.num_computed_tokens if position is None else position,
            )

    def drop_decode_boundary_scratch(self, request_id: str) -> bool:
        """Free the request's scratch blocks if no copy into them is in
        flight. Returns whether it did."""
        managers = [m for m in self.mamba_managers if request_id in m.decode_boundary_scratch]
        blocks = [m.decode_boundary_scratch[request_id][0] for m in managers]
        if not blocks or any(block.ref_cnt != 1 for block in blocks):
            return False
        for manager in managers:
            del manager.decode_boundary_scratch[request_id]
        self.pool.free_blocks(blocks)
        self.num_scratch_dropped += 1
        return True

    def _publish_decode_boundary(self, request: Request) -> BlockHash | None:
        """Cache the state at the last block boundary the output crossed in
        every Mamba group, or in none, and free the scratch blocks."""

        sources = [_decode_boundary(m, request) for m in self.mamba_managers]
        complete = (
            bool(sources)
            and all(source is not None for source in sources)
            and len({source[1] for source in sources if source is not None}) == 1
        )
        leaf = None
        for manager, source in zip(self.mamba_managers, sources, strict=True):
            if complete and source is not None:
                block, boundary = source
                published = self.pool.cache_partial_block(
                    request=request,
                    block=block,
                    num_tokens=boundary,
                    kv_cache_group_id=manager.kv_cache_group_id,
                    block_size=manager.block_size,
                    replace_existing_hashes=True,
                )
                if published is not None:
                    self.state_cached(
                        get_block_hash(published),
                        boundary,
                        None,
                    )
                    if leaf is None:
                        leaf = get_block_hash(published)
            entry = manager.decode_boundary_scratch.pop(request.request_id, None)
            if entry is not None:
                self.pool.free_blocks([entry[0]])
        return leaf


def _running_block(manager: FlashMambaManager, request_id: str) -> KVCacheBlock | None:
    blocks = manager.req_to_blocks.get(request_id)
    index = (len(blocks) if blocks else 0) - 1 - manager.num_speculative_blocks
    if blocks is None or index < 0 or blocks[index].is_null:
        return None
    return blocks[index]


def _decode_boundary(manager: FlashMambaManager, request: Request) -> tuple[KVCacheBlock, int] | None:
    """Use the running state at a boundary, otherwise the last snapshot."""
    unit = manager.block_pool.hash_block_size
    block_size = manager.block_size
    num_computed = request.num_computed_tokens
    prompt_tail = request.num_prompt_tokens // unit * unit
    source = None
    boundary = 0
    if num_computed % block_size == 0 and num_computed > request.num_prompt_tokens:
        running = _running_block(manager, request.request_id)
        if running is not None:
            source, boundary = running, num_computed
    entry = manager.decode_boundary_scratch.get(request.request_id)
    if source is None and entry is not None:
        snapshot_boundary = entry[1] // block_size * block_size
        if snapshot_boundary > prompt_tail:
            source, boundary = entry[0], snapshot_boundary
    if source is None or boundary <= prompt_tail or boundary // unit > len(request.block_hashes):
        return None
    return source, boundary

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
# Adapted from FutureMLS-Lab/vllm@3cfd432 (FlashStates) for vLLM 0.31.0.
"""vLLM 0.31 block-pool and Mamba hooks for local hybrid checkpoints."""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock, get_block_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import Request

if TYPE_CHECKING:
    from .manager import HybridCheckpointManager


class FlashBlockMap(BlockHashToBlockMap):
    def get_all_blocks(self, key: BlockHashWithGroupId) -> list[KVCacheBlock]:
        entry = self._cache.get(key)
        if entry is None:
            return []
        if isinstance(entry, KVCacheBlock):
            return [entry]
        return list(entry.values())


class FlashBlockPool(BlockPool):
    checkpoints: "HybridCheckpointManager"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cached_block_hash_to_block = FlashBlockMap()

    def reset_prefix_cache(self) -> bool:
        if not super().reset_prefix_cache():
            return False
        self.cached_block_hash_to_block = FlashBlockMap()
        self.checkpoints.reset()
        return True

    def cache_block_under_key(self, block: KVCacheBlock, key: BlockHashWithGroupId, num_tokens: int) -> None:
        # Only full-block hashing is supported. No alias can share the frontier page.
        assert not block.is_null and block.block_hash is None
        self._insert_block_hash(key, block, num_tokens)

    def _insert_block_hash(
        self, block_hash_with_group_id: BlockHashWithGroupId, block: KVCacheBlock, num_tokens: int | None
    ) -> None:
        """Notify dependent checkpoints after the page is visible to prefix lookups."""
        super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)
        self.checkpoints.eviction.key_cached(block_hash_with_group_id)

    def _emit_block_removed_events(self, block_hashes: list[BlockHashWithGroupId]) -> None:
        # v0.31 calls this for eviction, re-key and promotion, never for a move
        # to another block under the same key.
        super()._emit_block_removed_events(block_hashes)
        if block_hashes:
            self.checkpoints.keys_removed(block_hashes)

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """Keep free blocks without keys ahead of every cached victim.

        Explicit invalidation can strip a key anywhere in the queue. Move
        the page at that point so allocations only have to inspect the head.
        Blocks in use or already popped for allocation are off the queue.
        """
        removed = super()._maybe_evict_cached_block(block)
        if removed and block.ref_cnt == 0 and block.prev_free_block is not None:
            self.free_block_queue.remove(block)
            self.free_block_queue.prepend_n([block])
        return removed

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if 0 < num_blocks <= self.get_num_free_blocks():
            self.checkpoints.eviction.prepare_eviction(num_blocks)
        return super().get_new_blocks(num_blocks)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        # Missing Mamba columns are padding. Like free_blocks, never take
        # references to the shared sentinel when resuming a sparse hit.
        super().touch([block for block in blocks if not block.is_null])

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        # A CoW operation and its request can release the same block together.
        # The native pool owns the references and all queue mutations.
        blocks = [block for block in ordered_blocks if not block.is_null]
        super().free_blocks(blocks)
        released = {block.block_id: block for block in blocks if block.ref_cnt == 0 and block.block_hash is not None}
        if released:
            self.checkpoints.eviction.on_blocks_freed(list(released.values()))


class FlashMambaManager(MambaManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decode_boundary_scratch: dict[str, tuple[KVCacheBlock, int]] = {}
        self._unwritten: dict[str, int] = {}

    def queue_block_copy(self, source: KVCacheBlock, target: KVCacheBlock) -> None:
        # Native take_kv_cache_block_copies drains this queue and defers both
        # reference releases until the copy has actually run.
        source.ref_cnt += 1
        target.ref_cnt += 1
        self._pending_cow_copies.append((source, target))

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        count = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
        if not apply_admission_cap:
            index, offset = divmod(total_computed_tokens, self.block_size)
            if (
                offset
                and index >= self.num_cached_block.get(request_id, 0)
                and num_tokens_main_model > (index + 1) * self.block_size
            ):
                self._unwritten[request_id] = index
            else:
                self._unwritten.pop(request_id, None)
        return count

    def _cache_partial_tail_block(self, request, num_tokens, retention_interval):
        # A chunk crossing a boundary from a partial hit can leave the first
        # column at its *start* state. Remove the full-block key before vLLM
        # decides whether a dedicated prefill checkpoint actually wrote it.
        index = self._unwritten.pop(request.request_id, None)
        if index is not None and index < self.num_cached_block.get(request.request_id, 0):
            block = self.req_to_blocks[request.request_id][index]
            if not block.is_null and block.block_hash is not None:
                self.block_pool._maybe_evict_cached_block(block)
        return super()._cache_partial_tail_block(request, num_tokens, retention_interval)

    def cache_blocks(self, request: Request, num_tokens: int, retention_interval=None, *, replay_boundaries):
        previous = self.cached_blocks_this_step.copy()
        super().cache_blocks(request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
        for key in self.cached_blocks_this_step - previous:
            block = self.block_pool.cached_block_hash_to_block.get_one_block(key)
            if block is not None and block.block_hash_num_tokens:
                self.block_pool.checkpoints.state_cached(get_block_hash(key), block.block_hash_num_tokens, request)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._unwritten.pop(request_id, None)
        blocks = super().pop_blocks_for_free(request_id)
        scratch = self.decode_boundary_scratch.pop(request_id, None)
        if scratch is not None:
            blocks.append(scratch[0])
        return blocks

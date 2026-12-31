# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
# Adapted from FutureMLS-Lab/vllm@3cfd432 (FlashStates) for vLLM 0.31.0.
"""Keep all overlapping state and attention views when copying cached pages."""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.utils import async_tensor_h2d

logger = init_logger("vllm.agentinfer.flashstates.worker")


class FlashStatesWorker(Worker):
    def init_device(self) -> None:
        if not self.use_v2_model_runner:
            raise ValueError("FlashStates requires Model Runner V2")
        super().init_device()
        install_block_copy(self.model_runner)
        logger.info("FlashStates V2 block copy enabled on rank %d", self.rank)


def install_block_copy(runner) -> None:
    """Patch only this runner. Other engines in this process keep the native copy."""
    native_update = runner.update_requests

    def update_requests(scheduler_output: SchedulerOutput) -> None:
        copies = scheduler_output.kv_cache_block_copies
        if not copies:
            return native_update(scheduler_output)
        # v0.31 finishes update_requests with page zeroing followed by CoW.
        # Keep the zeroing and table writes in vLLM, then copy every view once.
        # Keep the original output intact for other consumers of this step.
        native_update(replace(scheduler_output, kv_cache_block_copies=None))
        copy_kv_cache_blocks_inplace(runner.kv_caches, runner.kv_cache_config.num_blocks, copies)

    runner.update_requests = update_requests


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
) -> None:
    """Adapt vllm.v1.worker.utils.copy_kv_cache_blocks_inplace for hybrid pages.

    Deduplicate by view geometry as well as address so a narrow Mamba view
    cannot suppress a wider attention copy over the same storage.
    """
    if not kv_cache_block_copies:
        return

    indices_np = np.array(kv_cache_block_copies, dtype=np.int64)
    indices: torch.Tensor | None = None
    seen: set[tuple[Any, ...]] = set()
    copied_storages: set[tuple[torch.device, int]] = set()
    for cache in kv_caches:
        # Layers sharing KV (cross-layer sharing) alias the same view; copy it
        # once. Hybrid models overlay layers of different kinds on one tensor,
        # so views at the same address can differ in geometry (a Mamba state
        # view spans only the leading bytes of a block that an attention view
        # spans in full); each geometry must be copied, so the key covers the
        # view's shape and strides and not just its address.
        key = (
            cache.device,
            cache.data_ptr(),
            tuple(cache.shape),
            tuple(cache.stride()),
            cache.element_size(),
        )
        if key in seen:
            continue
        seen.add(key)

        if indices is None:
            indices = async_tensor_h2d(indices_np, device=cache.device)
        assert cache.device == indices.device
        src, dst = indices.unbind(dim=1)

        kernel_blocks_per_block, remainder = divmod(cache.shape[0], num_blocks)
        assert remainder == 0, f"{cache.shape[0]} kernel blocks not divisible by {num_blocks} scheduler blocks"
        storage = cache.untyped_storage()
        storage_key = (cache.device, storage.data_ptr())
        scheduler_block_stride = cache.stride(0) * cache.element_size() * kernel_blocks_per_block
        if storage.nbytes() == num_blocks * scheduler_block_stride:
            if storage_key in copied_storages:
                continue
            copied_storages.add(storage_key)
            blocks = torch.empty(0, dtype=torch.uint8, device=cache.device)
            blocks.set_(storage)
            blocks = blocks.view(num_blocks, -1)
        else:
            # Fold virtual block splitting into the shape so that dim 0 counts
            # scheduler blocks; unflatten of dim 0 is always a view.
            blocks = cache.unflatten(0, (num_blocks, kernel_blocks_per_block))
        blocks[dst] = blocks[src]

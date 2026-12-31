# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Compare greedy generation after GDS eviction with a fresh-salt cold run."""

import os
from pathlib import Path

import pytest

from agentinfer.agentcache.flashstates.config import SYNC_CLS, WORKER_CLS
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="L20", num_cards=2, ci="local", timeout=900)


def test_greedy_tokens_after_gds_eviction(monkeypatch):
    model = os.environ.get("AGENTINFER_FLASHSTATES_MODEL")
    if not model:
        pytest.skip("Set AGENTINFER_FLASHSTATES_MODEL to a local Qwen3-Coder-Next-FP8 directory")
    assert Path(model).is_dir()
    # Keep the scheduler in this process to observe eviction and impose a
    # deterministic allocation without guessing how many fillers fit on a GPU.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        tensor_parallel_size=2,
        max_model_len=16384,
        max_num_batched_tokens=4096,
        max_num_seqs=2,
        gpu_memory_utilization=0.96,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        prefix_cache_retention_interval=0,
        scheduler_cls=SYNC_CLS,
        worker_cls=WORKER_CLS,
        additional_config={
            "agentcache": {
                "progress_ttl": {"mode": "off"},
                "flashstates": {"mode": "frontier_gds", "prefill_cost_coefficients": [0.00013, 0.00015]},
            }
        },
    )

    def generate(tokens, salt, count):
        (result,) = llm.generate(
            {"prompt_token_ids": tokens, "cache_salt": salt},
            SamplingParams(temperature=0, max_tokens=count, ignore_eos=True),
            use_tqdm=False,
        )
        assert len(result.outputs[0].token_ids) == count
        return result.num_cached_tokens, list(result.outputs[0].token_ids)

    checkpoints = llm.llm_engine.engine_core.engine_core.scheduler.mamba_checkpoints
    size = checkpoints.block_size
    prefix = [42, 315] * (size + size // 4)
    _, generated = generate(prefix, "session", 4)
    generate([47] * 8, "short", 2)
    policy, pool = checkpoints.eviction, checkpoints.pool
    policy.new_step()
    before = policy.num_evicted_units
    free = sum(block.block_hash is None for block in pool.free_block_queue.get_all_free_blocks())
    pool.free_blocks(pool.get_new_blocks(free + 1))
    assert policy.num_evicted_units > before

    prompt = prefix + generated + [13, 198]
    hits = checkpoints.frontiers.num_hits
    cached, warm = generate(prompt, "session", 16)
    assert cached == len(prefix) + len(generated) - 1
    assert checkpoints.frontiers.num_hits == hits + 1
    cached, cold = generate(prompt, "fresh", 16)
    assert cached == 0
    assert warm == cold

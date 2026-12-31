# Integrate with vLLM

This guide adds the current AgentInfer serving stack to an existing vLLM 0.31.0 deployment. AgentInfer and vLLM must
be installed in the same Python environment.

## Install AgentInfer into the vLLM Environment

For a source checkout, activate the environment used by the vLLM service and install AgentInfer in editable mode:

```bash
python -m pip install -e .
```

For an existing vLLM 0.23.0 deployment, use the published [AgentInfer 0.2.0 wheel][release-wheel] in that environment.

Confirm that both packages resolve from the same interpreter:

```bash
python -c "import agentinfer, vllm; print(vllm.__version__)"
```

The command should print `0.31.0` or a platform build of that version, such as `0.31.0+cu129`.

## Configure Lifecycle Transport

An Anthropic tool-use block signals that the Program can continue with the tool result, even if vLLM reports `end_turn`.

Choose a unique local Unix socket for lifecycle observations. The lifecycle middleware refuses to start when this
variable is absent:

```bash
export AGENTCACHE_VLLM_LIFECYCLE_SOCKET=/tmp/agentinfer-vllm-lifecycle.sock
```

Do not reuse a socket owned by another server. Remove a stale socket only after confirming that its previous process
has stopped.

## Start the AgentInfer Serving Path

Start the AgentInfer serving path with a single flag:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --agentinfer
```

The flag takes over serve parsing, then dispatches upstream vLLM normally. The agent-aware scheduler follows the
scheduling mode: pass `--no-async-scheduling` to serve synchronously with `AgentCacheSyncSchedulerBridge`.
When `AGENTCACHE_VLLM_LIFECYCLE_SOCKET` is unset it defaults to `/tmp/agentinfer-vllm-lifecycle.sock`, or to the
`agentcache.lifecycle_socket_path` from `--additional-config` when one is given (conflicting values are rejected);
export a distinct socket per server instance on one host. The shim prints an `[agentinfer]` line to stderr showing the injected
options, and `--agentinfer` cannot be combined with `--scheduler-cls`.

Append standard vLLM options such as tensor parallelism, port selection, model-specific tool parsing, and Prefix Cache
configuration as required by the deployment. See the
[vLLM Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart/) for upstream options.

The explicit long form remains supported and enables fine-grained control (for example omitting the lifecycle
middleware). The scheduler bridge builds the embedded Progress-TTL controller directly from
`additional_config.agentcache`; there is no controller factory setting:

```bash
export AGENTCACHE_VLLM_LIFECYCLE_SOCKET=/tmp/agentinfer-vllm-lifecycle.sock

vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --async-scheduling \
  --scheduler-cls agentinfer.agentcache.core.scheduler.AgentCacheAsyncSchedulerBridge \
  --middleware agentinfer.agentcache.core.api_adapter.AgentCacheIdentityMiddleware \
  --middleware agentinfer.agentcache.core.api_adapter.AgentCacheLifecycleMiddleware
```

### Configure Progress-TTL policy values

Policy settings belong to `additional_config.agentcache.progress_ttl`. The following example shows the principal
deployment-calibrated values and the work-ahead starvation bound introduced by the current policy:

```bash
--additional-config '{
  "agentcache": {
    "progress_ttl": {
      "ttl_min_seconds": 0.05,
      "ttl_max_seconds": 32,
      "resume_capacity_ratio": 1.0,
      "resume_order": "mru",
      "ttl_prefill_model_intercept_seconds": 0.042935,
      "ttl_prefill_model_linear_seconds_per_1k_tokens": 0.080027,
      "ttl_prefill_model_quadratic_seconds_per_1k_tokens_squared": 0.00220962,
      "decode_step_fixed_seconds": 0.012112,
      "decode_step_seconds_per_request": 0.0006939,
      "decode_step_seconds_per_context_token": 2.2516e-7,
      "force_resume_timeout_scale": 3.0,
      "force_resume_timeout_min_seconds": 30,
      "force_resume_timeout_max_seconds": 300
    }
  }
}'
```

The Prefill and Decode coefficients are deployment-specific and should be obtained by calibration. Force-resume now
freezes a deadline when a request first waits: it divides the remaining rounds ahead of the request by recent
aggregate request throughput, multiplies the result by `force_resume_timeout_scale`, and clamps it to the configured
minimum and maximum. Until the bounded throughput window is complete, it conservatively uses the maximum timeout.

The policy rejects removed legacy keys instead of silently ignoring them. Replace
`ttl_prefill_seconds_per_1k_uncached_tokens` with the three quadratic Prefill coefficients and replace
`force_resume_timeout_seconds` with the scale, minimum, and maximum shown above. Remove
`target_min_segment_rounds`, `privileged_lookahead_rounds`, `pause_capacity_lookahead_rounds`,
`resume_fairness_weight`, `resume_resource_penalty_weight`, `capacity_safety_margin_tokens`,
`ttl_impact_multiplier`, `uncached_ratio_default`, and configurable `decode_buffer_tokens`.

### Try the experimental FlashStates cache

> **For experiments only.** Frontier changes prefill segmentation. Token-for-token agreement with cold
> recomputation is not guaranteed. Greedy outputs have differed after GDS eviction, even with identical input.
> Compare the generated token IDs against a cold run with a fresh `cache_salt`.

This option targets upstream vLLM 0.31.0. AgentInfer injects a cache manager and GPU worker at startup through the
Progress-TTL bridge. FlashStates overrides cache factories only in its own constructors and leaves vLLM module
bindings intact. FlashStates and MORI are mutually exclusive on the same engine. Remove `agentcache.mori`
settings when enabling FlashStates.

Omit `agentcache.flashstates` or set its `mode` to `off` (the default) to keep native vLLM caching.
The only supported policy, `frontier_gds`, enables Frontier and GreedyDual-Size (GDS) together.
Frontier supplements native checkpoints with snapshots at decode block boundaries and the last processed token.
GDS ranks a recurrent checkpoint together with its attention KV dependencies by prefill time saved per block.

Reusing a partial tail needs extra space for copy-on-write. If even an idle pool cannot fit the reservation,
the scheduler falls back to an aligned prefix or recomputes from the start. Temporary contention follows normal
vLLM scheduling. Allocations use free pages without cache keys first. GDS prefers to retain pages needed by waiting
requests and restores a checkpoint's benefit only once all its missing attention pages are present again.

Under pressure, GDS can evict a short tail before its aligned checkpoint, leaving only the aligned prefix.
Concurrent branches can reuse the same tail, but a sibling arriving after the first continuation finishes
may fall back to the aligned prefix. If asynchronous decoding has scheduled past the final token when an EOS
arrives, the scheduler skips publishing that turn's frontier.

Set `prefill_cost_coefficients` when using `frontier_gds` and omit it when FlashStates is off.
The first value is the positive base time in seconds per token. The second is the
nonnegative increase in seconds per token for every 100,000 tokens of context. Calibrate these example values
for your model and hardware before comparing policies.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /path/to/Qwen3-Coder-Next-FP8 \
  --agentinfer --agentinfer-strategy progress_ttl --tensor-parallel-size 2 \
  --enable-prefix-caching --mamba-cache-mode align --prefix-cache-retention-interval 0 \
  --enable-prompt-tokens-details --enforce-eager \
  --additional-config '{
    "agentcache": {
      "progress_ttl": {"mode": "on"},
      "flashstates": {"mode": "frontier_gds", "prefill_cost_coefficients": [0.00013, 0.00015]},
      "observability": {"enabled": true}
    }
  }'
```

Set `progress_ttl.mode` to `off` to test the cache independently. Check for `FlashStates active` in the engine log
and `FlashStates V2 block copy enabled` on each worker. With observability enabled, `FlashStates counters` reports
`frontier_tokens` as additional hits beyond native block boundaries. The total prefix hits already include these
tokens. `evicted_units` counts GDS victims chosen to satisfy allocations.

Use Model Runner V2 and a single local pool shared by full attention and Mamba, with equal scheduling, hashing
and group block sizes. Disable speculation, ReplaySSM, external KV connectors, KV events, pipeline
parallelism and context parallelism.

With a local model and two L20 GPUs, run this check in a separate process with both devices free.
It forces a GDS eviction, verifies a frontier hit and compares 16 greedy token IDs against a fresh-salt run.
A match covers this input only.

```bash
AGENTINFER_FLASHSTATES_MODEL=/path/to/Qwen3-Coder-Next-FP8 \
  python -m pytest -q tests/agentcache/test_flashstates_e2e.py
```

## Understand CLI Delegation

AgentInfer installs a delegating `vllm` console script:

- Explicit `vllm bench serve --agentinfer` commands enter AgentBench.
- `vllm serve MODEL --agentinfer` activates the AgentInfer serving path described above; the agent-aware scheduler
  follows the explicit `--async-scheduling`/`--no-async-scheduling` choice.
- Other commands are delegated to upstream vLLM unchanged.
- An explicit `--scheduler-cls` is preserved in delegated commands, as in the long-form serving command above.

## Verify the Integration

After model loading completes, query the service from another terminal:

```bash
curl http://127.0.0.1:8000/v1/models
```

See [Architecture](../explanation/architecture.md) for component responsibilities and
[Python API](../reference/python-api.md) for class signatures. For a reproducible baseline/candidate comparison, see
[Run a benchmark](run-benchmark.md).

[release-wheel]: https://github.com/openjiuwen-ai/agent-infer/releases/download/0.2.0/agentinfer-0.2.0-py3-none-any.whl

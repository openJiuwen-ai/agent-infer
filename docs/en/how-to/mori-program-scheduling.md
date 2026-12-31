# Serve MORI with vLLM

Use the vLLM environment that will run the API server to install this AgentInfer checkout
(`python -m pip install -e .`). The engine adapter has been exercised with vLLM 0.31.0.
Startup checks the installed scheduler, KV cache and transfer interfaces. It requires one
data-parallel rank, a single dense full-attention KV group, FCFS queues, matching hash and
allocation page sizes, and non-speculative generation. The MORI engine accepts text inputs only.

With chunked prefill, the effective step budget must be a positive multiple of the KV page size.
vLLM bounds each step by both the scheduler issue limit and the worker input capacity. Without
chunking, that effective budget must cover the maximum model length. Short prompts and the
last chunk compute their actual token counts.

## Start the service

```bash
vllm serve "$MODEL" --agentinfer --agentinfer-strategy mori \
  --kv-transfer-config '{
    "kv_connector": "MoriCPUOffloadConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"cpu_bytes_to_use": 1073741824, "kv_offload_backend": "cpu", "lazy_offload": false}
  }'
```

Size the host KV budget for the model and available RAM. The example requests 1 GiB.
The profile enables prefix caching, installs the two-way CPU connector and starts Program scheduling
in EngineCore. Async scheduling is the default. Pass `--no-async-scheduling` for synchronous execution.
Both Bridge classes handle Program admission and inherit MORI request scheduling from the engine.
The existing Progress-TTL profile is still selected by `vllm serve "$MODEL" --agentinfer`.
[Progress-TTL deployment](integrate-vllm.md)

## Configure MORI

Use `--additional-config '{"agentcache":{"mori":{"interval_seconds":2.5}}}'` to change
the Program scheduling interval. MORI reads these settings from `agentcache.mori`.

| Setting | Values and default | Effect |
| --- | --- | --- |
| `interval_seconds` | Positive finite number, default `5` | Seconds between Program scheduling ticks. The legacy `scheduler_interval` key is accepted. Both values must agree if supplied together. |
| `policy` | `safe` (default) or `mori` | Select safe relief or the original MORI policy. |
| `aging_threshold_s` | `null` (default) or finite non-negative seconds | Enable an age reservation with the safe policy. |
| `max_prefill_tokens` | Positive integer, default `16384` | MORI's prefill selection budget. The vLLM step budget still applies. |
| `sglang_text_chat` | Boolean, default `false` | Use the SGLang-compatible text template. |
| `sglang_unseeded_chat` | Boolean, default `false` | Use the compatible text template and discard per-request seeds. This mode takes precedence when both template settings are enabled. |
| `joint_flashinfer_sampling` | Boolean, defaults to `true` in unseeded mode and `false` otherwise | Use FlashInfer joint top-k/top-p filtering. An explicit value takes precedence over the mode default. |

The flat keys `agentcache.mori_max_prefill_tokens` and
`agentcache.mori_joint_flashinfer_sampling` also work. If the same setting appears
under both names, the values must agree. Unknown keys under `agentcache.mori` fail at startup.

MORI fills omitted options and rejects explicit conflicts before starting the server.
Values supplied through vLLM's `--config` file follow the same rules.

- Prefix caching and prompt token details default to enabled.
  `--no-enable-prefix-caching` and `--no-enable-prompt-tokens-details` are rejected.
- `--kv-transfer-config` defaults to `MoriCPUOffloadConnector`, `kv_role=kv_both`,
  and module path `agentinfer.agentcache.mori.engine.connector`. If you explicitly name
  the connector, vLLM also requires `kv_role=kv_both` in that JSON. If your command
  names `SimpleCPUOffloadConnector`, change it to `MoriCPUOffloadConnector`.
  A different connector, role, or module path is rejected.
- To tune host offload, you can pass only the extras, for example
  `--kv-transfer-config '{"kv_connector_extra_config":{"cpu_bytes_to_use":1073741824}}'`.
  The vLLM 0.31.0 default budget is 8 GiB. The extras must use `kv_offload_backend=cpu`
  and `lazy_offload=false` if set. Use these extras for MORI in place of
  `--kv-offloading-size` and `--kv-offloading-backend`.
- AgentInfer selects the scheduler class. An explicit `--scheduler-cls` conflicts
  with `--agentinfer`. If you list `MoriSchedulingMiddleware` explicitly, list it
  once as the last middleware. The profile appends it when omitted.

Layerwise H2D is enabled through the connector extra `mori_layerwise_loads`.
To also select separate prefill and decode attention backends, explicitly pass
`--worker-cls agentinfer.agentcache.mori.engine.attention.MORIFlashAttentionPrefillWorker`.
Update any saved launch command that uses the worker's earlier module path.

## Send and release a Program

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "$(jq -n --arg model "$MODEL" \
    '{model:$model,program_id:"session-42",messages:[{role:"user",content:"Hello"}]}')"
curl http://localhost:8000/programs/release \
  -H 'Content-Type: application/json' -d '{"program_id":"session-42"}'
```

Include the same Program ID across turns. When the service has an API key, include the native
`Authorization: Bearer …` header on both endpoints. `released: true` acknowledges release for this generation.
A later Chat using the same ID starts a new generation. `GET /programs` shows live scheduling states,
`GET /agentinfer/mori/metrics` reports effective capacities, and `GET /agentinfer/mori/cache` shows
per-generation page ownership.

## Program admission and release

MORI checks the server's bearer credentials for Chat and `POST /programs/release` before
sending an event to EngineCore. Both endpoints read `program_id` from the request body, then
from `extra_body`. Null and blank values fall through to the next source. Chat uses
`default` when neither source supplies an ID. Release requires an explicit ID, including
`{"program_id":"default"}` to release the default Program.

The API derives the Program ID, character count and prefix group from the original Chat JSON.
The character count excludes output limits in the request body and `extra_body`.
MORI budgets KV for known tokens and keeps the fixed 100-token margin per active Program.
The batch scheduler uses the output cap only to skip another step when the final sample is already in flight.
vLLM enforces the requested generation limits.

Each HTTP Chat triggers one admission check for its Program when its first native ADD
reaches the Bridge. One Chat with `n=2` requests two choices and shares one admission
decision across both native sampling children. Two concurrent HTTP Chats with the same
`program_id` trigger two separate admission checks and share the Program generation and placement.
The first ADD also carries the time the API spent preparing this Chat. MORI accounts
for that interval when estimating Program idleness. A queued Program starts its
reasoning interval on promotion. The vLLM queues keep their own timestamps.
Waiting children enter the engine scheduler after the cache acknowledges their placement.
Concurrent Chats can arrive at the Bridge in a different order from their HTTP arrival.

Overlapping requests keep the Program in REASONING until its last request finishes.
A release that the cache cannot acknowledge returns `released: false` and can be retried.
Successful release aborts children awaiting admission. Children of an already admitted Chat
keep their original generation when a later Chat reuses the Program ID.

## Pressure relief and aging

Keep `--agentinfer-strategy mori` in the serve command. The default Program
policy is `safe`, with no age reservation. The following JSON shows the defaults.

```json
{"agentcache":{"mori":{"policy":"safe","aging_threshold_s":null}}}
```

Set `aging_threshold_s` to a finite non-negative number of seconds to enable
the original age reservation. When MORI rechecks a queued holder, it drops the
reservation if the Program has left `REASONING` or its first-step safety demand
exceeds total backend HBM capacity. A dispatched holder that remains active and
in `REASONING` keeps its reservation until the native scheduler commits its
first compute step, including while a KV load is pending. Use `"policy":"mori"`
to select the original MORI policy.

Safe MORI tries regular admission first, then can make an eligible ACTING
Program yield its HBM reservation. If ready work remains and zero active
Programs are REASONING, an ACTING Program can yield immediately. Placement
commits before dispatch, and a successful Program release triggers a check.

## Internal accounting for hybrid admission

Serving still requires a single dense full-attention group. The admission policy can be tested
independently with a Full + SWA or Full + Mamba layout derived from vLLM cache groups.

- Dense budgets use tokens. Hybrid budgets count physical slots separately for HBM and host memory.
  Each page occupies one slot in its tier. The adapter must exclude reserved null pages from capacity.
  The legacy capacity fields `hbm_capacity_tokens` and `dram_capacity_tokens` use the same units
  as the budget. This also applies to the `total_tokens_capacity` and `cpu_total_tokens_capacity`
  diagnostic metrics. Context length and generation progress remain token counts.
- For REASONING, estimate the next forward pass and add a buffer of 100 tokens rounded up to whole
  pages, with a minimum of one page. Use the first step as a lower bound. Charge only the increase
  in the bounded SWA prefill reserve. For ACTING, count retained pages when observed and use a layout
  estimate otherwise. The generation limit does not determine admission order.
- Each SWA group has a native admission limit, a trailing window for restoring a hit, and a steady
  estimate. The estimate includes up to two pages for window misalignment and forward growth, capped
  at the native limit. Each sampling child awaiting its first output contributes excess prefill
  demand to a shared per-group reserve. Overlapping prefill steps can exceed the estimate.
- Async Mamba scheduling raises each group's state page limit to at least three to allow overlapping
  steps. Short sequences still use the smaller page count. Retained checkpoints are charged separately.
- If an active Hybrid Program needs more capacity on reentry, MORI can park it only while all its
  outstanding requests are still waiting in the admission pool. Dense keeps its existing admission.
- Count shared pages by identity. If A and B both hold slot 7, displacing A alone frees no space in
  that slot. Recheck the waiter's overlap with the remaining Programs and the extra host commitment.
- Hybrid Safe keeps the usual relief rules, including `acting_ratio >= 0.5`, even when all active
  Programs are ACTING. Omit `aging_threshold_s` or set it to `null` for a hybrid layout.
  Dense Safe retains immediate displacement and optional age reservations.

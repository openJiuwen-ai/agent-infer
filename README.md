# AgentInfer

AgentInfer manages caches and schedules agent workflow requests in or in front of LLM serving engines such as vLLM.

[中文](README.zh.md)

## Core Features

- **Semantic Router**: a programmable Mixture-of-Models router for heterogeneous LLM inference. It optimizes
  multi-turn agent sessions through continuity-aware model selection, reducing disruptive and costly model switches.
- **Router**: a high-performance, lightweight router for large-scale vLLM deployments, with agent-aware scheduling
  policies and agent workflow modeling.
- **Agent Cache**: vLLM plugins that manage request scheduling and Ascend NPU-native KV cache management, pooling,
  and transfer under agentic workloads.
- **AgentBench**: a benchmark for inference engines under agentic workloads, driven by real agent runs or
  trace-dataset replay.

## Architecture

![AgentInfer architecture](docs/assets/agentinfer-architecture.png)

## Related Documentation

[Documentation](docs/README.md) · [Quick start](docs/en/tutorial/01-quick-start.md) ·
[vLLM integration](docs/en/how-to/integrate-vllm.md) · [Benchmark guide](docs/en/how-to/run-benchmark.md) ·
[AgentRouter WASM affinity + native patch](agentinfer/agentrouter/README.md) ·
[InferRSI workbench](docs/en/reference/inferrsi.md) · [Changelog](CHANGELOG.md)

## Requirements

- Operating system: Linux, or Windows with WSL 2.
- Python: 3.10 or later, matching `requires-python` in `pyproject.toml`.
- Inference runtime: vLLM 0.31.0.
- Hardware: a CUDA GPU supported by vLLM and large enough for the selected model.

Install AgentInfer in the same Python environment as vLLM.

## Installation

### Install from source

For development, activate the target vLLM environment and install AgentInfer in editable mode:

```bash
git clone https://github.com/openjiuwen-ai/agent-infer.git
cd agent-infer
python -m pip install -e .
```

### Install a release package

For vLLM 0.31.0, use the source installation above. The published [AgentInfer 0.2.0 wheel][release-wheel]
targets vLLM 0.23.0:

```bash
python -m pip install agentinfer-0.2.0-py3-none-any.whl
```

## Quick Start

Start the AgentInfer serving path with a single flag:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --agentinfer
```

The lifecycle socket defaults to `/tmp/agentinfer-vllm-lifecycle.sock` when
`AGENTCACHE_VLLM_LIFECYCLE_SOCKET` is unset; export a distinct socket per server instance on one host.
The equivalent repository example is available at [`examples/serve-progress-ttl.sh`](examples/serve-progress-ttl.sh).

The installed `vllm` command delegates ordinary commands to upstream vLLM. Explicit
`vllm bench serve --agentinfer` commands enter AgentBench; `vllm serve MODEL --agentinfer` activates the
AgentInfer serving path; other commands are delegated unchanged.
The installed `agentinfer-bench` command is a supplemental entry point to the same AgentBench subcommands, for when
installing upstream vLLM overwrote the `vllm` script; replace the `vllm bench serve --agentinfer` prefix with
`agentinfer-bench`. See the [Benchmark CLI](docs/en/reference/benchmark-cli.md) for the entry point rules.
See the [vLLM Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart/) for standard serving options.

## Router session affinity

Attach agent session affinity with the WASM `agent_hint_affinity` guest. This requires an upstream
vLLM Router build that includes `--wasm-middleware` ([#251](https://github.com/vllm-project/router/pull/251)
or later). Build the plugin and the start command are documented in
[`agentinfer/agentrouter`](agentinfer/agentrouter/README.md). Native `agent_hint_token_offsets` remains
an optional patch in that directory.

## License

This project is licensed under the [Apache License 2.0](LICENSE).

This product serves solely as a workflow orchestration tool and does not embed any AI model capabilities. When
users integrate AI models for specific business scenarios, they shall bear full responsibility for compliance
obligations under the EU AI Act and other relevant regulatory frameworks.

[release-wheel]: https://github.com/openjiuwen-ai/agent-infer/releases/download/0.2.0/agentinfer-0.2.0-py3-none-any.whl

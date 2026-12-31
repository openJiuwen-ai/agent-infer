# 接入 vLLM

本指南将当前 AgentInfer 服务栈接入已有的 vLLM 0.31.0 部署。AgentInfer 必须与 vLLM 安装在同一 Python
环境中。

## 将 AgentInfer 安装到 vLLM 环境

源码开发时，激活 vLLM 服务使用的环境，并以可编辑模式安装 AgentInfer：

```bash
python -m pip install -e .
```

已有 vLLM 0.23.0 部署可在原环境中使用已发布的 [AgentInfer 0.2.0 wheel][release-wheel]。

确认两个包由同一解释器加载：

```bash
python -c "import agentinfer, vllm; print(vllm.__version__)"
```

命令应输出 `0.31.0` 或同版本的平台构建号，例如 `0.31.0+cu129`。

## 配置生命周期传输

Anthropic 响应里的工具调用块表示 Program 可以在收到工具结果后继续，即使 vLLM 报告 `end_turn`。

为生命周期观测选择一个唯一的本地 Unix socket。缺少该变量时，生命周期中间件会拒绝启动：

```bash
export AGENTCACHE_VLLM_LIFECYCLE_SOCKET=/tmp/agentinfer-vllm-lifecycle.sock
```

不得复用其他服务正在使用的 socket。只有确认原进程已经停止后，才能删除遗留 socket。

## 启动 AgentInfer 服务路径

使用单一参数启动 AgentInfer 服务路径：

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --agentinfer
```

该参数接管 serve 解析，然后正常派发上游 vLLM。Agent 感知调度器跟随调度模式：传入 `--no-async-scheduling` 即以
`AgentCacheSyncSchedulerBridge` 进行同步服务。未设置 `AGENTCACHE_VLLM_LIFECYCLE_SOCKET` 时默认为
`/tmp/agentinfer-vllm-lifecycle.sock`；若 `--additional-config` 给出了 `agentcache.lifecycle_socket_path` 则以该值为准
（两者冲突时会报错）；同一主机上的
多个服务实例需分别导出不同的 socket。shim 会在 stderr 打印一条 `[agentinfer]` 行展示注入的参数；
`--agentinfer` 不能与 `--scheduler-cls` 组合使用。

根据部署需要追加张量并行、端口、模型专用工具解析和 Prefix Cache 等标准 vLLM 参数。上游参数见
[vLLM Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart/)。

显式长格式命令仍然受支持，适合需要精细控制的场景（例如省略生命周期中间件）。调度器桥接会直接根据
`additional_config.agentcache` 构建内嵌 Progress-TTL 控制器，不存在控制器工厂配置项：

```bash
export AGENTCACHE_VLLM_LIFECYCLE_SOCKET=/tmp/agentinfer-vllm-lifecycle.sock

vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --async-scheduling \
  --scheduler-cls agentinfer.agentcache.core.scheduler.AgentCacheAsyncSchedulerBridge \
  --middleware agentinfer.agentcache.core.api_adapter.AgentCacheIdentityMiddleware \
  --middleware agentinfer.agentcache.core.api_adapter.AgentCacheLifecycleMiddleware
```

### 配置 Progress-TTL 策略参数

策略参数位于 `additional_config.agentcache.progress_ttl`。下面的示例展示主要的部署标定参数和当前策略使用的工作量前视防饥饿边界：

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

Prefill 和 Decode 系数与部署环境相关，应通过标定获得。请求首次进入等待状态时，Force-resume 会冻结
deadline：用请求前方剩余轮数除以近期聚合请求吞吐，乘以 `force_resume_timeout_scale`，再限制到配置的
最小值和最大值之间。在有界吞吐窗口尚未完整时，策略保守地使用最大 timeout。

策略会拒绝已移除的历史字段，而不是静默忽略。请将
`ttl_prefill_seconds_per_1k_uncached_tokens` 替换为三个二次 Prefill 系数，并将
`force_resume_timeout_seconds` 替换为上述 scale、最小值和最大值。请删除
`target_min_segment_rounds`、`privileged_lookahead_rounds`、`pause_capacity_lookahead_rounds`、
`resume_fairness_weight`、`resume_resource_penalty_weight`、`capacity_safety_margin_tokens`、
`ttl_impact_multiplier`、`uncached_ratio_default` 和可配置的 `decode_buffer_tokens`。

### 试用 FlashStates 混合缓存

> **仅用于实验。** Frontier 会改变预填充分段，无法保证与冷重算的输出逐 token 一致。
> 实测中，GDS 淘汰后复用缓存时，即使输入完全相同，贪心输出也曾与冷重算不同。
> 请用相同的输入和新的 `cache_salt` 做冷重算对照，逐个核对生成的 token ID。

此选项仅面向官方 vLLM 0.31.0。AgentInfer 在启动时注入缓存管理器和 GPU Worker，保留原有的
Progress-TTL 调度入口。FlashStates 只在自己的构造函数中替换缓存组件，保留 vLLM 模块原有的绑定。
同一引擎无法同时开启 FlashStates 和 MORI。启用 FlashStates 时，请移除 `agentcache.mori` 配置。

省略 `agentcache.flashstates` 或将其 `mode` 设为 `off`（默认值）时，沿用 vLLM 原生缓存。
唯一支持的策略是 `frontier_gds`，同时启用 Frontier 和 GreedyDual-Size（GDS）。
Frontier 在原有整块检查点基础上，额外保存解码跨块时的快照和最后一个已计算 token 的状态。
GDS 将循环状态与其依赖的注意力 KV 块一起管理，按每个块可节省的预填充时间选择淘汰对象。

复用未填满的尾块需要额外的写时复制空间。如果整个块池也无法满足这次准入，调度器会回退到可用的
整块前缀，必要时从头计算。其他请求临时占用空间时，仍按 vLLM 的调度规则等待。
分配时优先使用没有缓存键的空闲块。GDS 尽量保留等待请求需要的块，所有缺失的注意力页补齐后才恢复检查点的收益评分。

空间紧张时，GDS 可能先淘汰较短的尾块快照，下一次只能复用到保留的整块检查点。
同时进入调度的分支可以共享同一个尾块，但在第一个续写请求完成后才到达的分支可能只命中整块前缀。
异步解码收到结束标记（EOS）时，如果调度进度已超过实际序列末尾，本轮不会发布尾块快照。

启用 `frontier_gds` 时必须填写 `prefill_cost_coefficients`，关闭时请省略该字段。
数组中的两个值分别表示每个 token 的基础耗时（秒）和上下文每增加十万 token 后的每 token 额外耗时（秒）。
前者为正，后者非负。下面的系数仅作示例，实际比较前请按模型和硬件标定。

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

将 `progress_ttl.mode` 设为 `off` 可单独测试缓存策略。检查引擎的 `FlashStates active` 和每个 Worker 的
`FlashStates V2 block copy enabled` 日志。启用观测后，`FlashStates counters` 中的 `frontier_tokens`
表示超过整块命中的额外复用量，已包含在总命中数内。`evicted_units` 统计分配空间时 GDS 选中的淘汰单元。

当前支持 Model Runner V2、本地单一块池、全注意力与 Mamba 混合模型，要求调度块、哈希块和各组块长相同。
请关闭推测解码、ReplaySSM、外部 KV 连接器、KV 事件、流水线和上下文并行。

准备好本地模型并确认两张 L20 均空闲后，在独立进程中运行以下测试。
测试会触发一次 GDS 淘汰，确认后续请求命中尾块快照，再用新的 `cache_salt` 冷重算，逐个比较 16 个贪心生成的 token ID。
结果一致仅代表这组输入通过验证。

```bash
AGENTINFER_FLASHSTATES_MODEL=/path/to/Qwen3-Coder-Next-FP8 \
  python -m pytest -q tests/agentcache/test_flashstates_e2e.py
```

## 了解 CLI 委托行为

AgentInfer 会安装一个委托型 `vllm` 控制台脚本：

- 显式的 `vllm bench serve --agentinfer` 命令进入 AgentBench。
- `vllm serve MODEL --agentinfer` 激活上文描述的 AgentInfer 服务路径；Agent 感知调度器跟随显式的
  `--async-scheduling`/`--no-async-scheduling` 选择。
- 其他命令原样委托给上游 vLLM。
- 显式传入的 `--scheduler-cls` 会在委托命令中被保留，如上面的长格式服务启动命令所示。

## 验证接入

模型加载完成后，在另一个终端查询服务：

```bash
curl http://127.0.0.1:8000/v1/models
```

组件职责和选择关系见[架构概述](../explanation/architecture.md)，类签名见
[Python API 参考](../reference/python-api.md)。如需进行可复现的基线和候选组比较，请阅读
[运行基准测试](run-benchmark.md)。

[release-wheel]: https://gitcode.com/openJiuwen/agent-infer/releases/download/0.2.0/agentinfer-0.2.0-py3-none-any.whl

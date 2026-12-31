# AgentBench 评测基准插件

[RFC #172](https://github.com/openJiuwen-ai/agent-infer/issues/172) 的第一版实现。
开发者通过 [agentbench-add-benchmark](../../../skills/agentbench-add-benchmark/SKILL.md)
生成独立目录。BenchKit 负责并发、会话、超时、请求代理和结果归档。
运行时无需调用编程助手。Replay 和服务端调度配置保持独立。

## 从旧接口迁移

Benchmark 表示一套评测基准，包含任务、环境要求、交付规则和官方评分。Dataset 仅指原始数据。
本次改名不提供兼容别名。

| 调用位置 | 迁移方式 |
| --- | --- |
| Python | 从 `benchkit.benchmark` 导入 `Task`、`PreparedBenchmark` 和 `prepare_benchmark`，使用 `BenchmarkPlugin`、`BenchmarkConfig` 和 `config.benchmark` |
| 插件 | 在 `plugin.yaml` 中声明 `entrypoint: benchmark.类名`，实现放在 `benchmark.py`。纯字段映射无需 Python 入口 |
| 运行 | YAML 顶层的 `dataset` 改为 `benchmark`，`run --dataset-name` 改为 `run --benchmark-name` |
| 任务与结果 | 标准 JSONL 使用 `benchmark`，运行清单使用 `config.benchmark.name`，值与插件 ID 一致 |

请用新的空目录执行 `prepare`。需要对比或重评旧运行时，先迁移副本中的清单和关联索引，或用原版本复核。
保留原始数据、Git 缓存和历史运行目录。第三方工具的原生参数保持不变。

## 用一个新评测基准验证接入

在安装了当前版本的 AgentInfer 的仓库根目录执行下列命令。示例使用 DSH 和一个本地 JSONL 样题。
请把插件根目录设为你信任的绝对路径。插件代码拥有当前进程权限，数据目录和运行结果不能作为插件根目录。

```bash
skill=skills/agentbench-add-benchmark
python "$skill/scripts/scaffold.py" notes_demo --root plugins --agent dsh
export AGENTBENCH_PLUGIN_ROOT="$PWD/plugins"
plugin=plugins/notes_demo
config="$plugin/configs/run.yaml"
python -m pytest "$plugin/tests" -q
vllm bench serve --agentinfer prepare notes_demo --config "$config"
python "$skill/scripts/validate.py" "$plugin"
```

默认准备目录是 `.cache/agentbench/notes_demo/`。
`instances.jsonl` 存题面和元数据，`task-lists/all.txt` 控制选题顺序，`manifest.json` 记录来源和版本。
更换数据版本时请在 YAML 中指定新的 `benchmark.output_dir`。

配置好实际模型、服务地址和可执行程序后，运行一题并核对证据。

```bash
run="$(mktemp -d)/run"
vllm bench serve --agentinfer run --config "$config" --task-num 1 --result-dir "$run"
python "$skill/scripts/validate.py" "$plugin" --run "$run" --base HEAD
```

`--base` 检查相对指定提交的变更，包括未跟踪文件。执行前确保工作树里只有该插件的改动。
已有提交时请使用接入前的基线。样题只测交付，未声明官方评分。

## 扩展边界

| 模块 | 如何复用 | 需要增加的内容 |
| --- | --- | --- |
| Benchmark | 标准 JSONL、字段映射、按题单选题 | 固定来源、版本、输入材料、可见指令和交付规则 |
| Environment | 单题文件副本、Git 缓存、兼容 SWE 的 DSH 容器 | 特殊运行环境或官方试验流程 |
| Agent Runtime | JiuwenSwarm、DSH、Claude Code、ZCode | 仅声明已验证的 Agent 和 Profile 组合 |
| 官方评测 | 运行中取回结果或运行后独立重评 | 适配官方入口、原始结果、分母和聚合方式 |

[五个核心方法](../benchkit/plugin.py) 可按需重写。
配置、样题、适配代码和测试全部放在 `plugins/<id>/`。
[接口说明](../../../skills/agentbench-add-benchmark/references/contract.md)
包括回调、环境和评分的扩展规则。

| 现有路径 | 复用边界 |
| --- | --- |
| [SWE-bench](swebench_verified/benchmark.py) 本地 | 保留原 Git 工作区、Agent 的编码提示词和补丁导出 |
| SWE-bench 容器 | 按实例与架构生成镜像名，使用既有 DSH 容器执行器。其他兼容插件可在声明或适配器中提供镜像 |
| [Terminal-Bench](terminalbench/benchmark.py) | 保留 Harbor、单题网关、镜像准备计时和环境内 Verifier |
| [Workspace-Bench](workspacebench/benchmark.py) | 保留 Linux 单题进程、角色目录、补交策略和官方 Judge，支持 JiuwenSwarm 和 DSH |

## 如何判断一题的结果

按 `selection.json` 查看选题。用 `tasks/<id>/result.json` 中的 `session_id`
关联 `requests.jsonl`。标准本地插件在 `delivery.json` 分开记录 Agent 状态和缺件。
文件交付物归档到 `output/`，补丁保存为 `model.patch`。原有适配器沿用各自的证据目录。

- `none` 只运行性能测试和交付检查。即使文件存在也不会生成正确率。
- `inline` 在运行时添加 `--with-correctness`。环境释放前执行官方评测，保存 `verifier.json`。
- `post_run` 使用 `agentinfer-bench evaluate --result-path "$run" --config "$eval_config"`
  读取归档证据。也可在运行时指定 `--with-correctness --evaluation-config "$eval_config"`。

标准评分器按所有选中任务计算覆盖率。有效零分计入已评分任务，跳过与评分异常分开统计。
官方有专用聚合口径时应由插件保留。

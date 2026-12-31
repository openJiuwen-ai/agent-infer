# 运行基准测试

本指南使用同一批 Claude Code 工作负载，对比冷启动的上游 vLLM 异步调度器和 AgentInfer
Progress-TTL Agent 感知调度器。BenchKit 通过相同的 Request Proxy 记录两个实验组，避免观测路径差异。
本指南同时介绍 SWE-bench Verified 精度评测，包括运行后自动评分。

办公文件任务可使用 [Workspace-Bench Full 运行与评分指南](#workspace-bench-full)。

## 准备环境

需要以下环境：

- Linux、Python 3.10 或更高版本，以及 vLLM 0.31.0。
- 可运行目标模型的 CUDA GPU；默认脚本使用两个张量并行进程。
- Claude Code、tmux 和 Git，并已完成 Claude Code 身份验证。
- 支持 Anthropic `POST /v1/messages` 的模型。

Claude 的 `plan-subagent` 模式必须使用非 root 账号运行（`id -u` 不为 `0`）。该模式使用
`--permission-mode bypassPermissions`，以 root/sudo 身份启动会被 Claude 拒绝，并提示
`--dangerously-skip-permissions cannot be used with root/sudo privileges for security reasons`。
请切换到有代码、数据读取权限及工作区、结果目录写入权限的普通账号。使用 `--with-correctness` 时，
同一账号还必须能访问 Docker，可先运行 `docker info` 验证；否则生成结束后，在有 Docker 权限的环境单独运行 `evaluate`。

Claude 启动时，框架会在工作区信任提示中选择 `Yes, I trust this folder`，确认选中后再继续，
兼容默认选中 `No, exit` 的界面。无法识别选项时不自动确认。
终端显示 `esc to interrupt` 时视为仍在执行，不因同时显示输入框而触发空闲终止。
计划审批提示兼容终端换行与大小写变化，包括 `Yes, and switch to BYPASS PERMISSIONS` 选项。
同一审批提示在确认后持续显示 5 秒时，最多重试一次，避免界面尚未就绪时丢失按键导致停滞。
文件编辑等已高亮 Yes 的确认框也采用相同的受限重试；提示消失后重置，未选中 Yes 时不重试确认。

在仓库根目录创建环境并安装 AgentInfer：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "vllm==0.31.0"
python -m pip install -e .
```

## 准备 SWE-bench 数据

```bash
vllm bench serve --agentinfer prepare swebench \
  --output-dir agentinfer/agentbench/data/swebench
```

题目源码缺失提交时，公共下载函数先直连 GitHub 两次，网络失败后再通过配置的代理尝试两次。
两条线路都使用 HTTP/1.1，单次 fetch 最多 60 秒。Buildkite 设置
`GITHUB_GIT_BASE_URL=https://gh-proxy.com/https://github.com/` 作为兜底，镜像不再写入全局 GitHub 地址重写规则。
未配置代理时只尝试直连两次。HTTP 429，以及明确提示限流或滥用检测的响应（包括二级限流 HTTP 403），
在剩余尝试次数内依次等待 20、40、80 秒，并增加最多 5 秒随机抖动。
HTTP 408、HTTP 5xx 和其他网络失败等待 5 秒；普通 HTTP 403、鉴权失败、所有权或缺失引用错误立即失败。
等待过程响应取消，并遵守调用方的整体截止时间。E2E 的 sudo 封装显式向 benchmark 子进程传递
`GITHUB_GIT_BASE_URL`。
宿主机 checkout 兜底也使用同一代理；更新宿主机时需要安装[检出策略](../../../.buildkite/agent-checkout/README.md)。

命令会生成 `instances.jsonl`、`task-lists/default.txt` 和 `manifest.json`。

再次准备同一目录时会复用完整的 SWE-bench Verified 数据。准备过程通过文件锁串行写入，
先发布题目索引和选题列表，最后发布 manifest，因此中断后可以重试。源码缓存按题目指定的
`base_commit` 复用，每次运行从该提交导出独立工作区供 Agent 修改。源码缓存写入会加锁，
并为缓存提交保留 Git 引用。

CI accuracy 服务把数据目录持久化到 Docker 宿主机的
`${AGENTINFER_SWEBENCH_CACHE_DIR:-/var/cache/agentinfer/swebench}`。
运行 Compose 前设置这个变量可以选择其他位置。后续构建复用同一宿主机上的题目数据和源码提交，
每次运行仍生成新的工作区和评分结果。

## 在官方 instance 容器内运行 SWE-bench

设置 `agent.sandbox: container` 后，DSH 不再使用宿主工作区，而是在官方 per-instance 镜像内运行。
宿主只负责：为每个任务启动一个容器、注入 Node 和 DSH、在 `/testbed` 内运行 DSH、收集 staged diff
作为 model patch。镜像已包含仓库和 conda 环境，agent 不需要花轮次安装 Python 或依赖。

```yaml
agent:
  type: dsh
  sandbox: container
  profile: single
  container:
    arch: arm64
    network: host
    node_executable: /opt/agentbench/node/bin/node
    dsh_package: /opt/agentbench/dsh   # npm 安装根，而不是只给 dsh 包目录
    workdir: /testbed
```

```bash
PYTHONPATH=. vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm_container.yaml
```

说明：

- Docker 必须能获取 `swebench/sweb.eval.<arch>.<instance>:latest`。可用
  `agent.container.registry.mirrors`、`username_env`、`password_env` 配置 mirror 或 Docker Hub 凭据；
  凭据只写入临时 Docker config。
- 必须使用 `network: host`，DSH 才能访问宿主 loopback 上的 Request Proxy。启用 host 网络后，
  任务内代码也能访问宿主机 loopback 上监听的其他服务；请仅在可接受该网络边界的场景启用容器模式。
- 镜像架构是显式配置：arm64 镜像不可用时，请同时把 `container.arch` 设为 `x86_64` 并提供匹配的
  x86_64 Node。不做自动架构回退。
- 容器模式先固定选择列表中的前 `task_num` 个实例，未设置时取全部。列表为空、选中实例缺失或
  在数据集索引中重复时，批次在执行前报错。
- 批量准备镜像发生在单任务启动之前，受已配置的 `run_timeout_seconds` 约束。每个 worker 的镜像
  复查、等待启动锁、启动容器、基线核验、Node/DSH 注入和执行共享 `task_timeout_seconds`。
  若更短的启动时限先到，则记为启动失败。收集证据和删除容器各自使用一份 `cleanup_timeout_seconds` 预算。
  如果宿主机等待 Docker 执行超时，AgentBench 会在收集补丁前向 GNU `timeout` 创建的进程组发送终止信号。
  若进程组不可用，则在任务容器内按 `dsh --profile headless` 查找并终止进程。
- 所有 worker 退出后，查看 `evidence/swebench-cleanup.json`。其中 `errors` 记录清理错误，
  `worker_errors` 按实例列出缺失或不一致的任务结果。批次结果不完整时命令返回非零，其他任务的结果仍保留。
- 两个评分入口均核验 `container.json` 中的实例及已验证基线与数据集是否一致，并将 `model.patch`
  的实际长度和 SHA-256 与 `container.json`、`dsh-run-status.json` 两份记录比对。缺少证据的旧容器任务需重新生成。
- 两个入口都根据生成配置和待评分实例的镜像记录推断架构。遇到冲突时，请核实记录或在评分 YAML 中显式设置
  `arch`。AgentBench 会包装 SWE-bench 4.1.0 的评分入口以使用选定架构。
- 本地 workspace 模式仍是默认值（`sandbox: local`）。
- 容器内 DSH 以 `danger-full-access` 运行：一次性容器本身就是隔离边界，官方镜像通常没有
  bubblewrap/Landlock 后端，headless 也没有审批通道。镜像的 `testbed` conda 环境会被加入 `PATH`
  前部，`python`/`pytest` 直接使用预装环境。

## 运行 Terminal-Bench 4.1.0

使用 Linux 宿主机，准备 Docker Compose、本机可达的 Docker 网桥和安装在 Python 3.12 环境中的
Harbor 0.25.0。Agent 二进制须与 Docker 平台匹配。用 `HARBOR_EXECUTABLE` 为 `prepare` 和 `run`
指定 Harbor 程序。默认数据目录是 `agentinfer/agentbench/data/terminalbench`。

```bash
vllm bench serve --agentinfer prepare terminalbench
vllm bench serve --agentinfer prepare terminalbench --with-images --task-nums 4
```

`--with-images` 可复用同版本的完整任务数据。增大 `--task-nums` 会扩大选题范围并复用兼容镜像。
Docker 按原生架构使用任务指定的镜像，准备记录保存在 `images.json`。导出中断后，使用相同的
`--output-dir` 重试。重新导出时选择空目录，并同步运行配置的数据路径。

示例默认使用 JiuwenSwarm 0.2.8 的 `agent.code.normal`。在已安装 WorkSwarm 0.2.8、OpenJiuwen 0.1.20 和 uv
的环境中构建一次容器运行时。已有运行时可直接将 `AGENTBENCH_JIUWENSWARM_RUNTIME` 指向其目录。

```bash
python -m agentinfer.agentbench.benchkit.jiuwenswarm_runtime --output-dir "$PWD/.runtime/jiuwen"
export AGENTBENCH_JIUWENSWARM_RUNTIME="$PWD/.runtime/jiuwen"
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/terminalbench_vllm.yaml \
  --task-num 4 --max-concurrency 2 --result-dir results/terminalbench
```

在示例配置中设置模型名和服务地址。需要 Claude `single` 或 DSH `single`/`plan-subagent` 时，
使用配置中对应的注释示例及端点。Claude 需要原生 Linux CLI。DSH 需要 0.2.1-rc.2，Node.js 支持 22.x 中的
22.19.0 及以上版本，或 24 及以上版本。可用 `DSH_NODE_EXECUTABLE` 指定 Node 程序。

`run` 默认只执行 Agent，保留任务提交、逐题日志和 `requests.jsonl`。镜像准备只补齐解题所需镜像，评分在汇总中标记为
`skipped`。加 `--with-correctness` 时，Harbor 对每题运行官方评分，并在 `correctness.json` 记录奖励和覆盖率，
执行中断时仍汇总已有奖励。两种模式都在测评计时前补齐所需镜像，并显示题目进度。

## Workspace-Bench Full

### 准备数据

在 Linux 仓库根目录执行以下命令。准备阶段需要能访问 GitHub、Hugging Face，并安装 Git 和 unzip。
两个语言版本的工作区压缩包合计约 38 GB，请同时为解压后的五种角色目录、标准副本及并发任务预留磁盘。
英文和中文使用各自的原始文件名。

```bash
vllm bench serve --agentinfer prepare workspacebench --config agentinfer/agentbench/configs/workspacebench_vllm.yaml
```

`prepare` 和 `run` 共用 YAML 中的 `dataset.output_dir`。自定义相对路径在代码仓内以仓库根目录为基准，在仓库外以当前工作目录为基准。
也可在两条命令中都传入 `--output-dir 路径` 临时覆盖。默认数据目录为 `agentinfer/agentbench/data/workspacebench/`。
无论如何指定目录，`prepare` 都将官方源码放在 `instances.jsonl` 同级的 `upstream/`。
运行时，宿主机上的任务进程从 `upstream/evaluation/src/` 加载官方 runner。
下载中断后可用相同参数继续。旧版已准备好且版本匹配的数据如果缺少 `upstream/`，在原目录重跑 `prepare` 即可补齐源码并复用题目数据。
数据目录的 `manifest.json` 记录任务、工作区与官方评测代码的版本。
Workspace-Bench 从准备好的数据目录读取 `task-lists/all.txt`，按题号排序，同一题号先英文、后中文。
设置 `--task-num N` 或 `experiment.task_num` 即可运行前 N 个实例。省略数量限制时运行全部 776 个实例。

### 在宿主机运行 JiuwenSwarm 或 DSH

示例默认使用 JiuwenSwarm 的 `agent.code.normal`。DeepSeek Harness（DSH）支持 `single` 和 `plan-subagent`。
三种模式均在 Linux 宿主机运行，模型端点为 `/v1/chat/completions`。

和 SWE-bench、Terminal-Bench 一样，先用 `prepare` 准备可复用的输入。Workspace-Bench 按语言和角色保存完整的标准目录。
每次 `run` 为各题复制一份可写工作目录，任务结束后收集交付物和轨迹，并清理副本。
文件系统支持写时复制时会自动使用，否则复制文件内容。同角色的下一题仍从标准目录开始。

使用 JiuwenSwarm 时，激活安装了 AgentInfer、WorkSwarm 0.2.8 和 OpenJiuwen 0.1.20 的 Python 环境，并确保
`jiuwenswarm` 和 `jiuwenbox-server` 可用。JiuwenSwarm 和 DSH 都需要 bubblewrap（`bwrap`）和 `uv`。
Workspace-Bench 使用 `/usr` 下的系统 Python，
在预检时自动准备独立环境，默认包含 `python-docx`、`pandas`、`openpyxl` 和 `python-pptx`。
首次预检会通过 `uv` 下载依赖，使用镜像源时可设置 `UV_DEFAULT_INDEX`。
任务沙箱以只读方式使用这个环境，并在启动 Agent 前检查 Python 和文档依赖。
如需增减依赖，在运行配置的 `dataset.workspacebench_python_packages` 中设置完整的 `包名==版本` 列表。
同一解释器和依赖清单可复用已准备的环境。LibreOffice、Poppler、Pandoc 等工具取决于宿主机的安装情况。
JiuwenSwarm 在 JiuwenBox 沙箱内调用文件和 Bash 工具。DSH 通过原生 `workspace-write` 沙箱执行，
预检在沙箱内启动 Office Python，验证已配置的文档依赖。
对 Word 题，框架会提示工作区中与原始附件逐字节一致的 Excel 文件相对路径。
如果工作簿把多行数据的使用范围声明为单个单元格，框架会在任务副本中修复范围声明。
Agent 正常结束但指定交付物缺失或无效时，框架在剩余任务时限内补做一次。
收集产物后，仍缺少有效交付物的任务记录为 `missing_deliverable`。
单个 worker 异常退出时，该题记录为 `harness_error`，其余任务继续运行。

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/workspacebench_vllm.yaml \
  --task-num 4 \
  --base-url http://127.0.0.1:8000 --model YOUR_MODEL \
  --result-dir results/wsb-jiuwen-host
```

使用 DSH 时，安装 `0.2.1-rc.2`，并在 `PATH` 中选择满足 `^22.19.0 || >=24` 的 Node。
`single` 直接生成交付物。`plan-subagent` 由主 Agent 委派只读探索，收齐报告并通过计划审批后再生成文件。
框架将主、子 Agent 的工具记录合并到官方轨迹，并在 `official/<id>/raw/` 中保存 DSH 原生日志。

```bash
for profile in single plan-subagent; do
  vllm bench serve --agentinfer run --config agentinfer/agentbench/configs/workspacebench_vllm.yaml \
    --agent-type dsh --agent-profile "$profile" --agent-executable dsh \
    --task-num 4 --max-concurrency 2 --result-dir "results/wsb-dsh-$profile"
done
```

### 独立评分与重评

评分固定使用 32 题验证时的上游裁判版本 `3fbd0f1a`，以便复现分数。适配器在该裁判转换分数前校验评分项索引和布尔判定。
官方评分需要 Docker。使用 `prepare` 下载的官方源码构建裁判镜像。
已有裁判镜像时，可通过 `AGENTBENCH_WORKSPACEBENCH_IMAGE` 指定。

```bash
DATA=agentinfer/agentbench/data/workspacebench  # 设置为实际准备好的数据目录
WSB_UPSTREAM="$DATA/upstream"
docker build -t workspace-bench:local -f "$WSB_UPSTREAM/evaluation/docker/Dockerfile" "$WSB_UPSTREAM"
docker build -t agentinfer/workspacebench:3fbd0f1 -f docker/workspacebench.Dockerfile .
```

使用受信任的 Anthropic 兼容裁判服务。裁判可读取题目输入、模型交付物和操作记录。
单独执行 `evaluate` 时，请保留结果目录中的 `manifest.json`。框架根据其中的 `config.dataset.name` 选择评分流程。

```bash
vllm bench serve --agentinfer evaluate --result-path results/wsb-jiuwen-host
```

首次在终端运行时，命令提示输入裁判服务根地址、模型 ID 和 API key。密钥输入隐藏。
配置以仅当前用户可读写的权限保存至 `~/.config/agentinfer/workspacebench-judge.yaml`，后续自动加载。
设置了 `XDG_CONFIG_HOME` 时，配置使用该目录。已完整设置的 `JUDGE_BASE_URL`、`JUDGE_MODEL` 和
`JUDGE_API_KEY` 优先于保存的配置，显式传入的 `--config` 优先级最高。

真实 API key 由宿主机上的代理持有。裁判容器通过本题的代理调用配置的模型，宿主机需要能访问裁判服务。

也可以给 `run` 添加 `--with-correctness`。两种方式均在性能采集结束后评分。
自定义配置使用 `evaluate --config` 或 `run --evaluation-config`，字段与官方 judge YAML 对齐，包括 `baseUrl`、`model`、`apiKey`，可使用
`${ENV_VAR}` 引用。可选的 `model_name` 用作结果文件名，`timeout_seconds` 控制每题裁判时限。

| 产物 | 用途 |
| --- | --- |
| `requests.jsonl`、`summary.json` | 被测模型的请求和运行性能 |
| `workspacebench.json` | 本次选题、数据来源、执行方式及对应环境 |
| `tasks/<实例>/official/<题号>/output/` | 实际交付的文件和目录 |
| 同目录的 `agent.json` 和 `raw/` | 官方执行轨迹及原生 Agent 日志 |
| `evaluations/<评测ID>/correctness.json` | 分语言评分项通过率、覆盖率和逐题错误 |
| 各评测实例下的 `rubrics_judge--*.json` | 官方逐项裁判证据 |

每次重评创建独立评测目录，复用原始交付物。请保留准备好的原始输入数据。历史容器运行的产物使用清单记录的镜像重评。
评分项通过率使用有效评分项作分母，覆盖率使用选中任务数作分母。裁判报错或缺少评分项时，命令返回非零并保留已评分任务的结果。
[官方评测代码](https://github.com/OpenDataBox/Workspace-Bench/tree/3fbd0f1a136720fece86786545983e26642c3db2/evaluation)

## 运行一次冷启动对比

仓库脚本会依次启动基线服务、运行任务、彻底停止服务，再启动候选服务并输出比较报告：

```bash
REPO=$PWD \
VENV=$PWD/.venv \
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
TASK_NUM=1 \
CONCURRENCY=1 \
bash tests/agentbench/run-scheduler-e2e-compare.sh
```

模型适合单卡时可添加 `TENSOR_PARALLEL_SIZE=1`。需要向 vLLM 追加部署参数时，设置 `VLLM_EXTRA_ARGS`。

脚本执行以下流程：

1. 使用 `vllm.v1.core.sched.async_scheduler.AsyncScheduler` 和 `--async-scheduling` 启动基线。
2. 运行 BenchKit，并将请求直接发送至基线 vLLM。
3. 停止基线进程，清除进程内累计指标和 Prefix Cache 状态。
4. 使用 `AgentCacheAsyncSchedulerBridge`、Progress-TTL 控制器和生命周期中间件启动候选服务。
5. 使用相同任务、模型、并发度和配置运行候选组，然后比较两个已完成的结果目录。

如已有目标模型或虚拟环境位于其他路径，可将 `MODEL` 和 `VENV` 设为绝对路径。脚本会拒绝复用同名 tmux
会话或已存在的生命周期套接字，避免污染实验。

## 扩大实验规模

确认单任务烟雾测试完成后，提高任务数和并发度：

```bash
REPO=$PWD \
VENV=$PWD/.venv \
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
TASK_NUM=64 \
CONCURRENCY=32 \
bash tests/agentbench/run-scheduler-e2e-compare.sh
```

发布决策应执行多次冷启动实验。每次实验使用新的结果目录，并保持提交、任务及顺序、模型、Agent profile、
超时、张量并行参数、vLLM 参数和硬件一致。

## 重新比较或汇总

比较一个或多个已完成实验：

```bash
vllm bench serve --agentinfer compare \
  --baseline results/vllm/run1 results/vllm/run2 \
  --candidate results/agentinfer/run1 results/agentinfer/run2
```

重装上游 vLLM 可能覆盖 `vllm` 脚本；此时使用独立的
[`agentinfer-bench`](../reference/benchmark-cli.md) 入口，它执行同一组 BenchKit 子命令：把
`vllm bench serve --agentinfer` 前缀替换为 `agentinfer-bench`。

```bash
# 补充入口，等价于上面的默认命令：
agentinfer-bench compare \
  --baseline results/vllm/run1 results/vllm/run2 \
  --candidate results/agentinfer/run1 results/agentinfer/run2
```

将运行摘要导出为 CSV：

```bash
vllm bench serve --agentinfer summarize \
  results/agentinfer/run1 results/agentinfer/run2 \
  --output-csv combined-summary.csv
```

命令参数见[基准命令行参考](../reference/benchmark-cli.md)，YAML 字段见
[基准配置参考](../reference/benchmark-config.md)，输出文件见[运行产物参考](../reference/run-artifacts.md)。
`completed` 只表示 Agent 进程完成，不表示补丁正确；发布结论前请阅读
[基准方法](../explanation/benchmark-methodology.md)。

## 验证 SWE-bench Verified 任务精度

使用官方 SWE-bench **4.1.0** 评测已有补丁，仅选择 outcome=completed 的任务。
整批运行可以包含失败任务，评测不重新调用模型。5.x 要求不同的数据集字段。
评测编排面向 Linux，使用 POSIX 进程组执行有界清理；Windows 请使用 WSL2 等 Linux 环境。

配置文件可选。省略时使用运行 AgentInfer 的当前 Python 环境，该环境需要安装 swebench==4.1.0：

```bash
vllm bench serve --agentinfer evaluate --result-path results/run-a
```

默认并发为 2，单实例超时 1800 秒，整体超时 7200 秒。
使用独立解释器或自定义参数时，再通过 --config 指定配置文件。

### 准备与执行

如需独立评测环境，安装固定版本，确保 Docker 可访问，并保存配置 evaluation.yaml：

```bash
uv venv --python 3.12 /path/to/swebench-venv
uv pip install --python /path/to/swebench-venv/bin/python 'swebench==4.1.0'
```

```yaml
harness_python: /path/to/swebench-venv/bin/python
expected_harness_version: "4.1.0"
max_workers: 2
timeout_seconds: 1800
overall_timeout_seconds: 7200
cleanup_timeout_seconds: 30
```

```bash
vllm bench serve --agentinfer evaluate \
  --result-path results/run-a \
  --config evaluation.yaml \
  --output-dir results/run-a/evaluations/eval-001
```

输入需要已结束的 manifest/summary、任务索引、逐任务 result/prompt 和 manifest 引用的
本地 Verified 数据集。核对任务 ID、仓库和 base commit；无成功任务时不生成成绩。
解释器相对路径以配置文件目录为基准，未知字段和不支持的版本会被拒绝。
预检查先确认已安装的 SWE-bench 版本，匹配后才导入评分模块并采集环境信息；版本不匹配时不启动评分。

省略 --output-dir 时，在原 run 的 evaluations/ 中创建唯一目录；已有目录不覆盖。
原始补丁、manifest 和性能 summary 不修改。首次使用会下载官方 Docker 镜像。
结束时批量清理本次评测遗留的容器；清理失败或超时会记录到评测 manifest，并使评测标记为 failed。

### 运行后自动评测

在 `run` 中添加 `--with-correctness`，可在一次命令中完成任务运行与精度评测：

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --result-dir results/run-a \
  --with-correctness
```

使用独立评测环境时，再添加 `--evaluation-config evaluation.yaml`。
`--config` 是运行配置，`--evaluation-config` 是上述评测配置；后者省略时使用当前 Python 和默认评测参数。
单独传入 `--evaluation-config` 而未开启 `--with-correctness` 会返回参数错误 2。
评测配置在模型运行前加载并校验；Docker 和已安装的 SWE-bench 等评分环境检查仍在评测阶段进行。

运行完成性能统计、产物写入和资源清理后，自动评测实际运行目录中的 completed 任务。
结果保存至该目录的 `evaluations/` 下，终端打印结果路径及精度摘要。
评分不计入运行阶段的耗时，评测超时和并发使用评测配置，原始性能 summary 和补丁保持不变。

未开启开关时沿用原有运行方式。运行编排异常或中断时，跳过自动评测并保留原始失败；
完整收尾的有效产物仍可事后使用独立 `evaluate` 评分。
部分任务失败但整批编排正常结束时，只评 completed 子集；没有 completed 任务时返回 1，不生成成绩。
正常评分中的 unresolved 或 empty_patch 返回 0，这不表示所有补丁均正确；评分错误和中断使用下述退出码。

### 结果

每个入选任务在 task_results.jsonl 中有一条记录。correctness.json 的 counts 仅包含
total、resolved、unresolved、empty_patch、error 五项。唯一汇总精度指标为
resolved_rate = resolved / total，error 不从分母删除。
该分数表示成功完成任务子集的解决率，不代表整个 Verified 数据集。

缺少 `model.patch` 时，若 JiuwenSwarm 任务正常完成，结果记录为 `has_patch=false`、`patch_bytes=0`，
且没有任务或补丁导出错误，则计为 `empty_patch`。DSH 还需要导出状态记录 `patch=no_changes`。
若结果记录有非空补丁但文件缺失，则计为 `error`。失败任务即使有补丁也不入选。F2P/P2P 明细保留在 raw/ 下官方逐题报告中。
实际命令、日志、版本、镜像身份和文件哈希全部保留。

退出码：0 表示评测无错误，unresolved 是正常结果；1 表示输入、执行或评测错误；
2 表示配置错误；130 表示中断。确定任务集合后的错误仍保存汇总。

### 对比

```bash
vllm bench serve --agentinfer compare-correctness \
  --baseline results/baseline/evaluations/eval-001/correctness.json \
  --candidate results/candidate/evaluations/eval-001/correctness.json
```

核对文件哈希、任务集合、题目内容、已记录的生成配置/提示词、评测环境和镜像身份。
范围不同或证据不完整时返回 insufficient_evidence，不静默取交集。
来源产物未记录的模型 checkpoint revision 无法被独立验证。

输出逐题退化和改善列表，即使总分持平也能发现退化。任何任务退化都会导致比较失败，改善不能抵消退化。
退出码为 0（通过）、1（发现任务退化）
或 2（证据不足）。该门禁只适用于固定任务集，不是模型总体能力的统计结论。

参考：[官方指南](https://www.swebench.com/SWE-bench/guides/evaluation/)、
[benchmark 方法](../explanation/benchmark-methodology.md)。

## 选择 Agent 与透明 Router

`agentinfer/agentbench/configs/swebench_vllm.yaml` 默认使用 JiuwenSwarm 的 `agent.code.normal` 单 Agent 模式。
切换到 Claude Code、DSH 或 ZCode 时，注释当前 Agent 字段并取消目标配置块的注释。
选择 Claude Code 时，同时将 `backend.endpoint` 切换为 `/v1/messages`。
Claude Code 的 `plan-subagent` 模式要求主 Agent 在计划获批后实施并验证修改，最后用纯文字汇报改动和测试结果，结束当前轮次。
Claude Code 也支持 `single`，需要 Claude CLI 和 tmux。

以下命令选择 WorkSwarm 团队模式运行一题，累计最多启动 8 个子 Agent，同时最多 4 个执行模型请求或工具。

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --agent-profile team.code.normal --max-subagents 8 --max-concurrent-subagents 4 \
  --task-num 1 --result-dir results/jiuwenswarm-smoke
```

JiuwenSwarm 需要 Linux 和 `bwrap`。运行环境安装 `workswarm==0.2.8`（依赖 `openjiuwen==0.1.20`，Python 3.11–3.13），
并在该环境安装 AgentInfer；入口命令仍为 `jiuwenswarm`。主 Agent、团队成员和后代统一使用本次配置的模型。
`code.normal`、`code.team` 分别归一为 `agent.code.normal`、`team.code.normal`。

两个模式都以无人值守方式运行，执行期间保持普通代码模式。AgentBench 对模型隐藏
`switch_mode`、`enter_plan_mode` 和 `exit_plan_mode`。主 Agent、团队 Leader、队员或子 Agent
如果仍尝试调用这些工具，会收到工具错误，可以继续在原模式下完成任务。AgentBench 不会自动批准请求。
如果运行时实际发出 `chat.ask_user_question` 或 `plan.approval_required` 事件，
即使已经生成补丁，任务仍会以 `confirmation_hang` 失败。

两个模式均支持 `--max-subagents N --max-concurrent-subagents C`（默认 1/1，要求 C ≤ N）。
N 统计整个任务累计成功启动的子执行实例，包含团队成员和后代，不包含主 Agent/Leader；
关闭实例不返还累计额度，同一实例恢复不重复计数。C 限制同时执行模型或实际工具工作的子执行实体，
排队、空闲和纯等待不占槽位。团队动态组队、成员可以继续委派；队员共享任务工作区，关闭独立 worktree。
登记团队成员时先预留启动名额，启动失败则释放名额。配额耗尽会返回给调用工具，便于 Agent 调整剩余工作安排。
子 Agent 构造模型请求时会记录父 Agent 是否正在等待且没有其他工作，也会标记队员和异步子 Agent 能否继续接收工作。

在 `team.code.normal` 模式下，新队员收到首条普通点对点消息后，启动阶段的 `ready` 只表示已就绪。
AgentBench 会等队员进入 `busy` 并完成本次工作，再接受基于 Leader 回复或团队空闲状态推断的结束信号。
仅创建队员不会触发等待。每名队员有独立的 30 秒启动等待时间，从首次推迟结束时开始计算。
此后才收到首条普通点对点消息的队员从收到消息时起算，重复消息不会重置计时。
超时只解除对该队员的启动等待。如果团队恢复工作，AgentBench 会丢弃旧的结束信号，等待新的结束信号。
任务超时和取消机制仍然生效。

DSH live run 固定支持 **0.2.1-rc.2**，Node 要求为 `^22.19.0 || >=24`。
先将受支持的 Node 加入 `PATH`；激活 Python 虚拟环境不会自动切换 Node。
即使 `--agent-executable` 使用绝对路径，DSH 和运行时预检仍会通过 `PATH` 查找 `node`。
在外部环境安装指定版本的 DSH，并检查版本：

```bash
node --version
npm install --global @deepseek-ai/dsh@0.2.1-rc.2
DSH_EXECUTABLE="$(command -v dsh)"
"$DSH_EXECUTABLE" --version
```

先准备上述 SWE-bench 数据和 vLLM 服务，并在 `swebench_vllm.yaml` 中设置数据集路径、后端地址和模型名。
将下面字段合并到现有 YAML，确保 `agent:` 是未被注释的顶层配置：

```yaml
agent:
  type: dsh
  profile: plan-subagent
  executable: dsh
  context_window: 262144
  max_tokens: 8192
backend:
  endpoint: /v1/chat/completions
```

示例的上下文和输出容量须按实际后端调整；可用 `/v1/models` 返回的 `max_model_len` 核对上下文上限。
模型服务支持较长上下文时，过小的 `context_window` 会限制客户端的可用输出预算。
字段含义见[基准配置参考](../reference/benchmark-config.md)。

以下示例执行 2 个任务，任务并发为 1；子 Agent 可在同一任务内并行探索：

```bash
RESULT_DIR="results/dsh-plan-subagent-$(date +%Y%m%d-%H%M%S)"
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --base-url http://127.0.0.1:8000 \
  --agent-type dsh --agent-profile plan-subagent --endpoint /v1/chat/completions \
  --agent-executable "$DSH_EXECUTABLE" \
  --task-num 2 --max-concurrency 1 --result-dir "$RESULT_DIR"
```

结果目录必须尚不存在，由 BenchKit 创建。使用全局安装时，将 `--agent-executable` 改为实际 DSH 路径。
使用 `--agent-profile single` 可运行单 Agent 模式。该模式直接执行任务，模型的工具清单中没有 `exit_plan_mode`。
`plan-subagent` 强制初始计划模式、子 Agent 只读工具和计划审批；主 Agent 必须等待所有子 Agent 正常完成，
再提交计划并获得审批。只有明确的 plan-review 问题会自动批准。
实施和验证结束后，主 Agent 用纯文本总结改动和测试结果，说明哪些必测项失败或未运行，最终回复中不调用工具。

主 Agent 最多执行 200 个步骤（`agent_step_limit`），探索子 Agent 最多执行 100 个步骤；最近 8 次工具调用中，第 4 次读取相同文件、offset 和 limit 时会终止任务，
并分别记录为 `subagent_step_limit` 或 `subagent_read_loop`。其他子 Agent 异常结束记录为 `subagent_failed`。
主 Agent 在子 Agent 全部完成后仍停留在计划模式并尝试结束时，会收到一次提交计划的恢复提醒；
再次结束仍未获批则记录为 `plan_not_approved`。提醒不会自动退出计划模式，原有审批要求继续生效。
主、子 Agent 最近 8 次工具结果中，同一工具的同类参数错误或计划模式已关闭后的退出调用错误达到 4 次，
会记录为 `validation_error_loop` 并终止。有效调用会将旧错误逐步移出窗口。
在 `plan-subagent` 中，主 Agent 在计划模式关闭后调用 `exit_plan_mode` 会收到继续实施或直接回复最终结果的提示。
模型长度截断明确记录为 `max_tokens`。这些规则使用 DSH 生命周期事件执行，不改变整次任务超时。

DSH 通过 pi-ai Chat Completions 请求 Request Proxy，prompt 经 stdin 发送，运行时版本和 npm lockfile 哈希
记录在 `evidence/dsh-runtime.json`。当前 DSH run 不支持非空的 `backend.api_key_env`。

DSH 默认收尾预算为 10 秒，可通过 YAML 的 `experiment.cleanup_timeout_seconds` 调整。
例如，日志较大或存储较慢时可设置：

```yaml
experiment:
  cleanup_timeout_seconds: 60.0
```

日志收集、补丁刷新等待和补丁导出共用该预算；刷新等待不超过 `patch_flush_seconds` 和预算的一半。
预算耗尽会记录为 `cleanup_timeout`，已有的执行超时或取消原因会保留。
清理详情见 `tasks/<instance_id>/dsh-run-status.json`，任务成功仍要求会话证据通过校验。

通过 Router 运行时使用 `swebench_agentinfer.yaml`，设置 `backend.base_url` 和直接指向 vLLM 的 `backend.metrics_url`。Router
仅透明转发，不需要旧注册/清理接口。

已有请求 trace 可使用[Trace Replay](run-trace-replay.md)。

## 本地烟雾验证

执行 `python -m pytest tests/agentbench/test_benchmark_smoke.py -q`，无需模型服务即可验证
生产 CLI、配置、工作区、分派、请求代理及结果汇总。测试使用本地运行时和 loopback 后端，
不提供真实模型质量或性能结论。调度对比脚本使用目标仓库现有 controller factory 支持的字段。

## DSH 并发运行记录（2026-10-29）

本节记录 `test-dsh-20261029-102951` 的最终结果，作为执行链路的观测实例。
运行时间为 2026-10-29 10:29:52 至 11:30:06（Asia/Shanghai）。
使用 SWE-bench Verified 的 16 个 Astropy 实例，任务并发为 8，单任务超时为 3600 秒，未另设整次运行超时。
代理为 DSH `0.2.1-rc.2` 的 `plan-subagent`，Node `24.22.1`，Python `3.12.13`；
模型为 `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8`，上下文配置为 `262144`，输出上限为 `8192` tokens。

### 结果摘要

| 指标 | 本次结果 |
| --- | --- |
| 任务执行完成 / 失败 | 14 / 2；执行完成率 87.5% |
| 导出补丁 | 14 个任务 |
| 整次运行耗时 | 3614.25 秒，约 60 分 14 秒 |
| 单任务耗时 | 平均 739.97 秒；P50 538.78 秒 |
| 模型请求 | 1,972 次；成功 1,971 次，失败 1 次 |
| 请求耗时（Request Proxy） | 平均 8.333 秒；P50 3.897 秒；P95 34.876 秒 |
| TTFT（Request Proxy） | 平均 1.201 秒；P50 0.844 秒；P95 2.887 秒 |
| 输入 / 输出 tokens | 122,046,278 / 295,020 |
| 已完成请求的缓存命中 tokens | 119,865,936 |
| 前缀缓存查询 token 命中率 | 98.22%，按 vLLM 起止计数器差值计算 |
| 运行收尾 | 正常完成；1,972 条请求事实全部写入，无待写入记录或收尾异常 |

`manifest.status=completed` 表示整批流程已收尾；各任务状态以 `task_index.json` 为准。
本轮没有正确性评测产物，`correctness.available=false`，因此 87.5% 仅为代理执行完成率。
补丁正确性仍需在匹配的 SWE-bench 实例环境中评测。

### 两个失败任务

| 实例 | 最终分类 | 原因与证据 |
| --- | --- | --- |
| `astropy__astropy-13033` | `timeout` | 一个只读子代理持续重复读取同一文件，导致 DSH 无法结束；最终触发 3600 秒单任务超时，无补丁。 |
| `astropy__astropy-13579` | `harness_error` | 4 个子代理均正常结束，但主代理未完成计划审批即退出，触发 `plan-subagent completed without an approved plan` 校验，无补丁。 |

`13033` 的异常子代理为 `55c296a1-ec3f-492f-b021-4ccbc0fe892d`。
其持久化日志记录了 939 次 `read`，末尾仍在交替读取 `astropy/timeseries/core.py` 的相同两段内容。
该子代理关联 953 次模型请求，其中 952 次成功，最后一次在超时收尾时被取消，记录为 `request cancelled`。
该失败请求的 HTTP 状态虽然为 200，但流式响应未完整结束，仍按失败请求统计。
长尾任务显著影响整批耗时和聚合指标，不能据本轮数据推断正常工作负载的并发扩展收益。

### 参数与证据范围

同参数重跑时，先按前文准备受支持的 Node、DSH、数据集和后端，并将 YAML 中的上下文设为实际模型容量。
使用新结果目录，例如：

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --base-url http://127.0.0.1:8000 \
  --agent-executable "$DSH_EXECUTABLE" \
  --task-num 16 --max-concurrency 8 --timeout 3600 \
  --result-dir "results/dsh-16-c8-$(date +%Y%m%d-%H%M%S)"
```

此命令用于重现参数，不表示上述循环问题已修复。本节未重新执行任务，也未对两份失败结果做成功回填。
收尾时采集的工作区快照为 `b74bd42b221804f3ba6b5fabe7fb6b559665250e`，`dirty=true`；
该证据未保存本地修改差异，不能据此证明某个干净提交已完整通过本轮验收。

原始产物位于本机结果目录 `/home/yangjianjuan/AgentInfer/test-dsh-20261029-102951`，未纳入代码仓库。
以下路径均相对于该结果目录；跨机器评审需另行提供原始产物：

- `manifest.json`、`summary.json`、`task_index.json`：运行配置、汇总指标和 16 个任务的最终状态。
- `requests.jsonl`、`evidence/vllm_metrics_start.prom`、`evidence/vllm_metrics_end.prom`：请求事实与计数器差值来源。
- `evidence/dsh-runtime.json`、`evidence/source_control.json`：运行时预检和工作区快照。
- `tasks/<instance_id>/` 下的 `result.json`、`dsh-run-status.json`、`dsh-lineage.json`：逐任务状态与计划审批记录。
- `tasks/astropy__astropy-13033/dsh-sessions/session-55c296a1-ec3f-492f-b021-4ccbc0fe892d.jsonl`：循环子代理日志。

## ZCode

ZCode 接入对应 [RFC #71](https://github.com/openJiuwen-ai/agent-infer/issues/71)，支持 Linux 上的
`single` 和 `plan-subagent`。使用源码提交 `a9fe401eede6e6e5e01be9048679c206fe6f02d9`
（CLI `0.17.1`），按 ZCode 的说明使用 Node `24.14.0` 和 pnpm `10.33.2` 构建 CLI。
`agent.executable` 指向可执行启动脚本，脚本通过固定 Node 路径运行构建的 `zcode.cjs`，并转发全部参数。
启动脚本须保留 `NODE_OPTIONS`。适配器通过 Node 预加载模块在进程内读取 `prompt.txt`，
避免长题面超过操作系统的单参数长度限制；预检会验证该能力。原生 SEA 二进制不支持此接入方式。

当前仅适配 CLI `0.17.1`。预检要求 `--version` 的输出精确匹配；包括 `0.17.10` 在内的其他版本都会
报 `Expected ZCode CLI 0.17.1, got ...`，本轮不会开始执行任务。请使用上述已验证源码和工具链重新构建，
或在完成兼容性验证后再更新适配器支持版本，不要直接跳过检查。
预检只校验 CLI 版本和所需能力，**不验证实际构建物来自指定 Git 提交**；记录的 `launcher_sha256`
是启动脚本摘要，不是 `zcode.cjs` 摘要。复现实验时还需保存实际构建物摘要和构建版本记录。
所有预检 CLI 调用使用临时工作目录、独立 HOME 和 ZCode 状态路径，避免继承个人配置与凭证。

```bash
vllm bench serve --agentinfer run \
  --config agentinfer/agentbench/configs/swebench_vllm.yaml \
  --agent-type zcode --agent-profile single \
  --agent-executable /absolute/path/to/zcode-launcher \
  --endpoint /v1/chat/completions --task-num 1 --result-dir results/zcode-single
```

配置中的 `context_window`、`max_tokens` 须匹配后端模型。当前仅支持无鉴权本地服务，
`backend.api_key_env` 应为空。每个任务创建独立的 ZCode 状态目录，并经任务专属适配入口向 Request Proxy
发送规范身份信息。这里的适配入口也处理官方同步 Hook，无需修改 ZCode 源码。

`single` 禁止委派；`plan-subagent` 默认委派一次只读 Explore，批准计划后由主 Agent
修改代码。Explore 只展示并允许 Read、Glob、Grep，以最终文本返回报告；主 Agent 的工具检查与审批由任务 Hook 处理。两种模式均关闭后台任务。
权限模式不提供操作系统隔离，正式评测须使用外部沙箱或容器。

可在 YAML 的 `agent` 下设置两个正整数上限，或使用 CLI 的 `--max-subagents` 和
`--max-concurrent-subagents` 覆盖。例如：

```yaml
agent:
  type: zcode
  profile: plan-subagent
  max_subagents: 4
  max_concurrent_subagents: 2
```

上述配置允许每题最多接受四次探索委派、最多同时运行两个；默认均为 1，不要求用满预算。
子 Agent 可以在同一次响应中并行启动，也可分批启动。满额时在执行前拒绝新调用，不排队；
失败的委派仍消耗累计预算。已有成功报告后可继续探索或提交计划，但必须等全部子 Agent 完成且无失败才能批准。
计划批准后禁止继续委派。非默认上限仅支持 ZCode 的 `plan-subagent`，`single` 始终禁用委派。
`--max-concurrency` 仍控制任务并发，与每任务子 Agent 并发分别计数。
`zcode-lineage.json` 记录限额、累计启动数、峰值并发及各次委派状态；超时或取消时保留未完成委派记录。

任务目录包含原始 `transcript.jsonl`、`zcode.stderr.log`、`zcode-hooks.jsonl`、`zcode-lineage.json`、
`zcode-config.json` 和 `zcode-run-status.json`。代码修改仍导出为 `model.patch`；当前会话自动生成的计划文件
不会混入补丁。`completed` 表示执行完成，代码是否正确仍需独立评分。

ZCode 的原生 `turn.failed` 错误保存在 `zcode-run-status.json` 的 `native_error` 字段；
上下文压缩或容量错误分类为 `model_context_exceeded`。模型工具列表随规划阶段变化，
子代理类型限定为本任务的只读探索配置，最多执行 8 轮工具调用，随后只返回报告。
规划阶段通过 `tool_choice` 约束探索或提交计划。子 Agent 并发上限大于 1 时，首次探索使用
`required` 和 `parallel_tool_calls: true`，允许模型在同一响应中输出多个委派；单子 Agent 及计划审批仍指定工具名称。
`required` 只要求至少一次调用，不保证模型用满并发上限；以实际调用时序和峰值并发验证。
任务的测试依赖需要由执行环境预先准备。
预检精确匹配 CLI 版本 `0.17.1`。未产生更具体错误的非零退出归为 `harness_error`，不再归为未批准计划。
模型 SSE 流每空闲 15 秒发送一次注释心跳，避免底层 HTTP 连接因无字节输出提前超时；
心跳不产生模型内容，任务时限和 ZCode 自身的模型无进展检查继续生效。
`zcode-run-status.json` 记录 `prompt_loaded`、`execution_phase`、`model_stream_error_count` 和
`last_model_error`；即使最终超时，也能查看此前的 SDK 流错误及日志位置。
辅助日志中的损坏行、缺字段和读取异常记录到 `model_log_warnings`，不覆盖任务状态或取消结果。
错误计数只包含成功解析的记录；有解析告警时，不能将计数为 0 理解为没有模型错误。

### JiuwenSwarm 0.2.8 适配验证

无需模型服务的适配器测试：

```bash
python -m pytest tests/agentbench/agents/jiuwenswarm -q
```

在安装了 WorkSwarm 0.2.8 和 AgentInfer 的运行环境中执行真实依赖、受控 HTTP 模型、服务启动及取消测试：

```bash
AGENTBENCH_JIUWEN_NATIVE=1 python -m pytest tests/e2e/function/agentbench/jiuwenswarm/test_native_runtime.py -q
```

真实 SWE-bench 测试使用 `AGENTBENCH_VLLM_URL`、`AGENTBENCH_VLLM_MODEL`、
`AGENTBENCH_JIUWENSWARM_EXECUTABLE`。测试读取 `swebench_vllm.yaml`，通过命令行参数选择 JiuwenSwarm。
可以用 `AGENTBENCH_JIUWEN_TEST_CONFIG` 指定其他 YAML 文件。
准备数据与官方评测环境后执行 `test_live_swebench.py`；两个模式使用同一任务清单的第一题。
缺少真实模型服务时，该项跳过，不代表已完成实题精度验证。

## 精度 CI 配置

四个 Agent 的精度 E2E 共用 `swebench_vllm.yaml`。各用例通过命令行指定 Agent、运行模式、可执行文件和端点。
DSH、ZCode 和 JiuwenSwarm 精度用例通过 `--context-window` 与 serve 上限对齐。
Claude 精度用例通过环境变量传入 serve 上下文上限及 `8192` 的输出预算。
pytest 按 root 运行时，E2E 公共 helper 在每个 case 开始前收回缓存所有权，运行时交给指定普通用户，
并在 case 结束的 `finally` 中交回 root；case 失败时同样恢复。
用例使用 `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8`，serve 上限为 65536，每组自动申请一个本地端口。
ready 只执行九问精度，nightly 执行四个 agent。九问在 CI 中按 root 运行，
已跟踪的原生沙箱问题仍可能导致用例失败。

`docker/Dockerfile` 提供 `ci`、`accuracy-jiuwen`、`accuracy` 三个 target，复用公共依赖 stage。
ready 精度增加评分环境和九问 SDK，nightly 在此基础上补齐其他 agent CLI。
两个精度 target 均使用 WorkSwarm 0.2.8 和 OpenJiuwen 0.1.20，与主仓适配器保持一致。
预检先初始化独立临时目录，再检查模型客户端和执行 hook。
触发方式、评分产物及命令见[精度 E2E 文档](../../../tests/e2e/acc/README.md)。

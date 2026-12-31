# MORI Program 调度

`vllm serve MODEL --agentinfer --agentinfer-strategy mori` 选择 MORI。省略策略选项时使用 Progress-TTL。
MORI 的 MoriProgramAdmissionController 在单个 EngineCore 内负责 Program 准入。
同步与异步 Bridge 分别继承 MoriScheduler 和 MoriAsyncScheduler，处理原生 ADD 上的 Program 准入。
引擎选择请求批次，由请求 KV manager 的 HiRadix 记录 HBM/RAM 副本。
公开服务通过一个端口接收 Chat 和 Program 释放。

在运行 vLLM 的环境中用 `python -m pip install -e .` 安装此检出。已验证 vLLM 0.31.0。启动时检查实际 ABI。
当前支持单 DP rank、一个 dense full-attention KV 组、FCFS、哈希和分配页相同、非推测解码。MORI 引擎仅支持文本输入。
启用分块 prefill 时，有效步预算须为 KV 页长的正整数倍；它取 scheduler 发放上限与 worker 输入容量中的较小值。关闭分块时，有效步预算须覆盖模型最大长度。短请求和末段依实际 token 数计算。
以下示例给 Host KV 分配 1 GiB，实际可按模型和可用 RAM 调整。

```bash
vllm serve "$MODEL" --agentinfer --agentinfer-strategy mori \
  --kv-transfer-config '{
    "kv_connector": "MoriCPUOffloadConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"cpu_bytes_to_use": 1073741824, "kv_offload_backend": "cpu", "lazy_offload": false}
  }'
```

默认异步调度，也可显式使用 `--no-async-scheduling` 选择同步调度。

## MORI 启动配置

例如使用 `--additional-config '{"agentcache":{"mori":{"interval_seconds":2.5}}}'` 设置 Program 调度间隔。
以下参数放在 `agentcache.mori` 下。

| 参数 | 取值和默认值 | 作用 |
| --- | --- | --- |
| `interval_seconds` | 有限正数，默认 `5` | Program 周期调度的间隔，单位为秒。兼容旧键 `scheduler_interval`，同时指定时两值须一致。 |
| `policy` | 默认 `safe`，可选 `mori` | 选择压力缓解或原 MORI 策略。 |
| `aging_threshold_s` | 默认 `null`，可选有限非负秒数 | 在 safe 策略下启用账龄预约。 |
| `max_prefill_tokens` | 正整数，默认 `16384` | MORI 选批的 prefill 预算，仍受 vLLM 单步总预算约束。 |
| `sglang_text_chat` | 布尔值，默认 `false` | 使用与 SGLang 兼容的文本模板。 |
| `sglang_unseeded_chat` | 布尔值，默认 `false` | 使用兼容模板并忽略请求 seed。两种模板模式均开启时，以此模式为准。 |
| `joint_flashinfer_sampling` | 布尔值，unseeded 模式默认 `true`，其他模式默认 `false` | 使用 FlashInfer 联合 top-k/top-p 过滤。显式取值优先于模式默认值。 |

也可使用平铺的 `agentcache.mori_max_prefill_tokens` 和 `agentcache.mori_joint_flashinfer_sampling`。
同一个参数写在两处时取值须一致。`agentcache.mori` 下的未知参数会在启动时报错。

MORI 只在缺省时补默认值。显式配置与 MORI 的要求冲突时，服务会在启动前报错。
通过 vLLM 的 `--config` 文件提供的配置也适用这些规则。

- 前缀缓存和 prompt token 明细默认启用。显式传入
  `--no-enable-prefix-caching` 或 `--no-enable-prompt-tokens-details` 会报错。
- `--kv-transfer-config` 默认使用 `MoriCPUOffloadConnector`、`kv_role=kv_both`
  和模块路径 `agentinfer.agentcache.mori.engine.connector`。在 JSON 里显式指定 connector 时，
  vLLM 同时要求写明 `kv_role=kv_both`。旧命令中的 `SimpleCPUOffloadConnector` 须改成
  `MoriCPUOffloadConnector`。指定其他 connector、角色或模块路径会报错。
- Host 卸载容量可只传 extras，例如
  `--kv-transfer-config '{"kv_connector_extra_config":{"cpu_bytes_to_use":1073741824}}'`。
  vLLM 0.31.0 的默认容量为 8 GiB。显式配置 extras 时，`kv_offload_backend` 须为 `cpu`，
  `lazy_offload` 须为 `false`。使用 extras 配置 MORI 卸载，传入
  `--kv-offloading-size` 或 `--kv-offloading-backend` 会报错。
- AgentInfer 按运行模式选择 scheduler 类，`--scheduler-cls` 与 `--agentinfer` 冲突。
  手动配置 `MoriSchedulingMiddleware` 时须只配置一次并放在最后，省略时会自动追加。

逐层 H2D 通过 connector extra `mori_layerwise_loads` 启用。分阶段选择 attention backend 可通过
`--worker-cls agentinfer.agentcache.mori.engine.attention.MORIFlashAttentionPrefillWorker` 显式启用。
如保存的启动命令使用了该 worker 的旧模块路径，请更新为上述路径。

## 发送和释放 Program

客户端在 Chat 请求体中提供 `program_id`，结束时向同一地址的 `/programs/release` 提交 `{"program_id":"…"}`。
启用 API key 时，Chat、释放和查询请求均须携带 vLLM 的 `Authorization: Bearer …`。
同 ID 在释放成功后重用会创建新代次。
`GET /programs` 查询 Program 状态，`GET /agentinfer/mori/metrics` 查询容量，
`GET /agentinfer/mori/cache` 查询每个 Program 代次的页归属。

## 和 ThunderAgent 的对应关系

| 阶段 | 外置 ThunderAgent | 内嵌 SchedulerBridge |
| --- | --- | --- |
| Chat 到达 | Router 解析原始 HTTP JSON，从 Program ID、字符数和前缀分组决定准入。 | API 从原始 Chat JSON 提取估算值。模板和分词完成后，在第一个原生 ADD 上做一次 Program 准入。 |
| 生成进度 | Router 观察下游 SSE，每 20 条合格记录更新一次 Program token 估算。 | API middleware 观察返回的 SSE，用 `Progress` 上报同样的计数。 |
| 请求完成 | Router 消费 usage，将 Program 记为 ACTING，等待下一轮。 | API 把 usage 或无 usage 的响应结束上报为 `Finish`，Runtime 更新相同的调度状态。 |
| Program 结束 | 客户端显式请求 `/programs/release`，Router 清理队列及 KV 状态。 | 同一 HTTP 接口通过 `Release` 进入 Core。API 断开时用 `Cancel` 清理该请求的准入等待。 |
| 周期调度 | Router 自己计时，读取后端容量后执行五个阶段。 | Core 内的 MORI 计时器投递本地唤醒，Core 读取有效容量并执行同一顺序。 |

API 统计上下文字符数时排除请求体和 `extra_body` 中的输出长度限制。MORI 按已知 token 核算 KV，
保留每个活跃 Program 的 100 token 固定余量。批次调度只用输出上限判断异步末步是否已发出，避免重复调度。
vLLM 继续执行请求指定的生成限制。

API 把 Program ID、上下文字符数、前缀组、Chat 标识和采样子请求数随原生 ADD 交给 Bridge。
首个 ADD 还记录 API 在本进程内测得的准备时长。策略用它修正 Program 的活跃与空闲时长，
排队 Program 从实际唤醒开始计 reasoning，各原生队列继续使用自己的时间戳。
每次 HTTP Chat 的首个原生 ADD 触发一次准入检查，策略根据该 Program 的状态判断能否放行。
一条 Chat 的 `n=2` 表示请求两个候选输出，两个原生采样子请求共享一次准入决定。
同一个 `program_id` 的两条并发 HTTP Chat 各自触发一次准入，共享 Program 代次和放置状态。
排队期间请求保留在 Bridge，
缓存确认放置后才进入引擎的 waiting 队列。并发 Chat 的模板处理时间不同，
所以到达 Core 的顺序可能与到达 HTTP 的顺序不同。生成进度、响应结束和显式释放通过 vLLM utility IPC 上报。
周期检查和 HBM／DRAM 容量全部留在 Core 内。

## 计时和本地缓存接口

MORI 用异步计时器向 EngineCore 的本地输入队列投递唤醒。
Core 空闲等待输入时可以被唤醒。Core 正等待 GPU batch 的 future 时，唤醒保留在队列，
等 owner 解阻后再执行决策。同步和异步 Scheduler 都由这个 Core owner 提交迁移。

`ProgramCacheAdapter` 提供本地健康及有效 HBM／DRAM，并提交有序的 Program 放置与释放。
它对应外置 ThunderAgent 的后端容量读取和 KV 操作接口。
策略和 Bridge 测试注入独立的记录型 adapter，生产服务由所选 KV 后端提供实现。
MORI 引擎在构造 HiRadix 后装配 adapter。有效容量取两级池扣除保留页后可容纳的 token 数。

对暂时失败的 placement，Bridge 保留有序操作并重试，相关准入等待确认。
adapter 应允许按同一 Program 代次重放操作。
显式 release 失败时返回 `released: false`，保留 Program 以便重试。
排队中的 Program 释放成功后，其尚未获准的请求结束等待。
已准入 Chat 的其余采样子请求继续使用原代次派发。

原版规则的对应方法标在 [策略](../../../agentinfer/scheduling/mori/strategy.py)、
[预算](../../../agentinfer/scheduling/mori/ledger.py)、
[API 观察](../../../agentinfer/agentcache/mori/serving/admission_api.py) 和
[IPC](../../../agentinfer/agentcache/mori/ipc.py) 的函数注释中。

`MoriProgramAdmissionController` 处理 Program 准入。Chat 和 `POST /programs/release`
在向 EngineCore 发送事件前校验服务配置的 Bearer 凭据。两个接口都先读顶层 `program_id`，
再读 `extra_body.program_id`，跳过 null 和空白值。Chat 缺省使用 `default`；
释放必须显式给出 ID，包括释放默认 Program 时的 `{"program_id":"default"}`。
同代 Program 有并发请求时，最后一个请求完成后才转为 ACTING。

## 压力缓解与账龄预约

启动命令继续使用 `--agentinfer-strategy mori`。Program 策略默认启用
`safe`，账龄预约默认关闭，等价配置如下。

```json
{"agentcache":{"mori":{"policy":"safe","aging_threshold_s":null}}}
```

把 `aging_threshold_s` 设为有限非负秒数可开启原版账龄预约。MORI 复查仍在排队的
holder 时，如果 Program 已退出 `REASONING`，或首步安全需求超过后端 HBM 总容量，
就会撤销预约。派发后，仍活跃且处于 `REASONING` 的 holder 会保留预约，直到原生
调度器提交首个计算步，等待 KV 加载期间也保留。设置 `"policy":"mori"` 可切回原 MORI 策略。

`safe` 先执行常规 MORI 准入。必要时，符合条件的 ACTING Program 可以让位。
如果还有就绪请求但活跃的 REASONING Program 为零，ACTING Program 可以立即让位。
放置成功后才派发请求，成功释放 Program 后立即再做一次调度检查。

## Hybrid 准入的内部计量方式

当前服务入口仍要求单个 Dense Full Attention 组。下面的多组账本用于独立验证准入策略。
它从 vLLM 的分组信息推导 Full + SWA 或 Full + Mamba 布局，无需用户填写每组的容量。

- Dense 按 token 计量。Hybrid 的 HBM 和 Host 分别按可用物理槽计量，一页占用所在层的一个槽。
  适配器需要提供已扣除保留空页的容量。沿用的容量字段 `hbm_capacity_tokens` 和 `dram_capacity_tokens`
  与诊断指标 `total_tokens_capacity`、`cpu_total_tokens_capacity` 都沿用这一计量方式。
  上下文长度和生成进度仍以 token 表示。
- REASONING 按下一步估算工作集，另留至少一页的余量，相当于将 100 个 token 向上取整到页。
  首步需求是准入下界。SWA 临时页按批次边界限制，只计加入新请求后的增量。
  ACTING 有观测时按保留页计费，缺少观测时使用布局估算。生成上限不参与准入排序。
- 每个 SWA 组分别记录原生准入上限、恢复命中所需的尾部窗口和稳态估算。稳态估算为窗口错位和下一步增长
  最多额外预留两页，受原生上限约束。首个输出前，每个采样子请求的额外预填需求计入该组共享的临时预算。
  多个预填步骤交叠时，实际持有页数可能超过估算。
- 异步 Mamba 为容纳交叠步骤，将每组状态页预算上限提高到至少三页。短序列仍按较小的页数计，
  额外保留的检查点另计。
- 活跃的 Hybrid Program 重入时若容量不足，只有尚未完成的请求都在准入池等待时才允许因此暂停。
  Dense 沿用已有准入资格。
- 共享页按身份去重。例如 A、B 都引用第 7 槽，只移走 A 不会释放这个槽。
  置换时要重新核算等待者与剩余 Program 的交集，Host 也要能容纳新增的保留页。
- Hybrid Safe 保留常规压力缓解。即使全部活跃 Program 都在 ACTING，候选仍须满足
  `acting_ratio >= 0.5` 等条件。Hybrid 配置要求省略 `aging_threshold_s` 或设为 `null`。
  Dense 仍支持立即让位和可选账龄预约。

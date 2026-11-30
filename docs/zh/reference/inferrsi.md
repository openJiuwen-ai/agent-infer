# InferRSI 源码快照

[`inferrsi/`](../../../inferrsi/README.md) 包含推理优化工作台
[InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI) 的完整受 Git 跟踪源码。

## 来源与目录

- 来源版本：[`5798ec47650442c3303f16f423d64328bcd1b08d`][source-revision]（`main`，于 2026-11-30 同步）。
- 全部 2,973 个跟踪文件在 `inferrsi/` 下保留原始内容和相对路径，包括隐藏文件、源码、测试、文档、
  示例、证据、插件、打包技能及许可证声明。
- `inferrsi` 发行包使用 [`inferrsi/pyproject.toml`](../../../inferrsi/pyproject.toml)，
  与仓根目录的 `agentinfer` 发行包分别安装。
- `inferrsi/.github/` 保留上游工作流和 Issue 模板。GitHub 从仓根目录的 `.github/workflows/` 发现活动工作流，
  嵌套目录中的工作流作为源码参考保留。
- 主仓库的 pre-commit 钩子跳过此快照以保留上游格式；InferRSI 使用下述自身检查命令。

### 本地补丁

在快照之上携带一处小补丁，待其进入 [InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)
后移除；下次快照同步会覆盖它，届时需重新应用或丢弃：

- `apps/host/targets/git.py` — `repository_identity(repo, exclude=...)` 对排除根和每个未跟踪候选路径都做
  `resolve()`（循环符号链接无法解析时按未排除处理，直接对其目标文本求哈希），因此经符号链接命名的排除根
  与它指向的目录过滤出相同的输出。回归用例见 `tests/apps/test_runtime.py::RuntimeTests`：
  `test_exclude_reached_through_a_symlink_covers_its_target`、
  `test_exclude_does_not_swallow_a_sibling_of_the_symlink_target`、
  `test_exclude_tolerates_an_untracked_symlink_loop`。

## 安装与本地检查

使用 Python 3.10 或更高版本。`setuptools-scm` 通常从 InferRSI 自己的 Git 标签推导版本号。
安装这份快照时需要传入对应的版本号。在 Bash 中从 AgentInfer 仓根目录执行以下命令。

```bash
cd inferrsi
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERRSI=0.3.5.dev41+g5798ec476 python -m pip install -e ".[dev]"
```

使用 PowerShell 时，从 AgentInfer 仓根目录执行以下命令。

```powershell
cd inferrsi
$env:SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERRSI = '0.3.5.dev41+g5798ec476'
python -m pip install -e ".[dev]"
Remove-Item Env:SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERRSI
```

在 `inferrsi/` 目录运行 CPU 冒烟测试和静态检查。

```bash
python -m inferrsi --help
python -m pytest tests/repository/test_smoke.py tests/contracts/test_claim.py
python -m ruff check src tests tools
```

CPU 测试验证工作台行为；加速器实验和性能结论需要各自的目标环境与证据。
导入的历史结果保留上游原有的验证范围。

## 文档入口

从 [InferRSI README](../../../inferrsi/README.md)、
[快速开始](../../../inferrsi/docs/quickstart.md)、
[操作指南](../../../inferrsi/docs/guides/operations.md)及
[贡献指南](../../../inferrsi/docs/contributing.md)开始。

[source-revision]: https://github.com/InferMatrixLab/InferRSI/tree/5798ec47650442c3303f16f423d64328bcd1b08d

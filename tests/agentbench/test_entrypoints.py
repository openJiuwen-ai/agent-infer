# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import argparse
import subprocess
import sys
import types
from pathlib import Path

import pytest

from agentinfer.agentcache.entrypoints.bench import (
    _normalize_delegated_argv,
    _normalize_direct_argv,
    main as bench_main,
)
from agentinfer.agentcache.entrypoints.cli import main as cli_main, serve_profile
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

try:  # `tomllib` entered the standard library in 3.11; the package still supports 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on the 3.10 floor
    import tomli as tomllib  # type: ignore[no-redef]


def _declared_scripts() -> dict[str, str]:
    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    return tomllib.loads(pyproject.read_text())["project"]["scripts"]


def test_only_explicit_agentinfer_benchmark_is_intercepted() -> None:
    assert cli_main._is_bench_delegation(["vllm", "bench", "serve", "--model", "m"]) is False
    assert cli_main._is_bench_delegation(["vllm", "bench", "serve", "--agentinfer", "--config", "c"]) is True
    assert cli_main._is_bench_delegation(["/usr/bin/vllm", "bench", "serve", "--agentinfer"]) is True
    assert cli_main._is_bench_delegation(["vllm", "bench", "serve", "--agentcache", "--config", "c"]) is False


def test_serve_takeover_detection_scope() -> None:
    assert cli_main._serve_takeover_args(["vllm", "serve", "MODEL", "--agentinfer"]) == ["MODEL", "--agentinfer"]
    assert cli_main._serve_takeover_args(["vllm", "serve", "--agentinfer", "MODEL"]) == ["--agentinfer", "MODEL"]
    assert cli_main._serve_takeover_args(["/usr/bin/vllm", "serve", "MODEL", "--agentinfer"]) == [
        "MODEL",
        "--agentinfer",
    ]
    assert cli_main._serve_takeover_args(["vllm", "serve", "MODEL"]) is None
    assert cli_main._serve_takeover_args(["vllm", "bench", "serve", "--agentinfer"]) is None
    assert cli_main._serve_takeover_args(["vllm", "serve", "MODEL", "--agentinferx"]) is None


def test_serve_takeover_conflict_exits_with_code_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def make_arg_parser(parser):
        parser.add_argument("model_tag", nargs="?", default=None)
        parser.add_argument("--scheduler-cls", dest="scheduler_cls", default=None)
        return parser

    monkeypatch.setattr(serve_profile, "_setup_cli_env", lambda: None)
    monkeypatch.setattr(serve_profile, "_import_make_arg_parser", lambda: make_arg_parser)
    monkeypatch.setattr(serve_profile, "_build_parser", argparse.ArgumentParser)

    assert cli_main.main(["vllm", "serve", "MODEL", "--agentinfer", "--scheduler-cls", "other.Other"]) == 2
    assert "--scheduler-cls" in capsys.readouterr().err


def test_delegated_argv_normalizes_implicit_and_explicit_commands() -> None:
    implicit, metadata = _normalize_delegated_argv(["vllm", "bench", "serve", "--agentinfer", "--config", "c"])
    explicit, _ = _normalize_delegated_argv(["vllm", "bench", "serve", "--agentinfer", "compare"])
    replay, _ = _normalize_delegated_argv(["vllm", "bench", "serve", "--agentinfer", "replay", "--config", "r"])
    assert implicit == ["run", "--config", "c"]
    assert explicit == ["compare"]
    assert replay == ["replay", "--config", "r"]
    assert metadata["entrypoint"] == "vllm bench serve --agentinfer"


def test_direct_agentinfer_bench_normalizes_its_own_entrypoint() -> None:
    argv, metadata = _normalize_direct_argv(["agentinfer-bench", "compare", "--baseline", "a", "--candidate", "b"])
    assert argv == ["compare", "--baseline", "a", "--candidate", "b"]
    assert metadata == {
        "entrypoint": "agentinfer-bench",
        "argv": ["agentinfer-bench", "compare", "--baseline", "a", "--candidate", "b"],
    }
    # The direct command names no upstream command, so unrecognized arguments still go to BenchKit, which reports
    # them through its own parser rather than the delegating entry point's ValueError.
    assert _normalize_direct_argv(["agentinfer-bench", "--help"]) == (
        ["--help"],
        {"entrypoint": "agentinfer-bench", "argv": ["agentinfer-bench", "--help"]},
    )


def test_omitted_run_is_inserted_only_by_the_delegating_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one documented difference between the two entry points: an implicit ``run``.

    ``vllm bench serve --agentinfer`` inserts ``run`` when no BenchKit command follows the flag; the standalone
    ``agentinfer-bench`` passes its arguments to BenchKit unchanged, so its parser reports the missing command.
    """

    seen: list[list[str]] = []
    fake = types.ModuleType("agentinfer.agentbench.benchkit.cli")
    fake.main = lambda argv, *, cli_metadata: seen.append(list(argv)) or 0
    monkeypatch.setitem(sys.modules, "agentinfer.agentbench.benchkit.cli", fake)

    assert bench_main(["vllm", "bench", "serve", "--agentinfer", "--config", "c"]) == 0
    assert bench_main(["vllm", "bench", "serve", "--agentinfer"]) == 0
    assert bench_main(["agentinfer-bench", "--config", "c"]) == 0
    assert bench_main(["agentinfer-bench"]) == 0
    assert seen == [
        ["run", "--config", "c"],
        ["run"],
        ["--config", "c"],
        [],
    ]


def test_help_through_both_entry_points_reaches_benchkit_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    fake = types.ModuleType("agentinfer.agentbench.benchkit.cli")
    fake.main = lambda argv, *, cli_metadata: seen.append(list(argv)) or 0
    monkeypatch.setitem(sys.modules, "agentinfer.agentbench.benchkit.cli", fake)

    assert bench_main(["vllm", "bench", "serve", "--agentinfer", "--help"]) == 0
    assert bench_main(["agentinfer-bench", "--help"]) == 0
    # Delegated help lands on `run` because the flag implies that command; standalone help is top-level usage.
    assert seen == [["run", "--help"], ["--help"]]


@pytest.mark.parametrize("launcher", ["agentinfer-bench.exe", "agentinfer-bench.EXE"])
def test_direct_agentinfer_bench_is_reachable_through_a_windows_launcher(
    monkeypatch: pytest.MonkeyPatch, launcher: str
) -> None:
    # `pip` writes console scripts as `<name>.exe` on Windows, so the bare name comparison would send the standalone
    # entry point down the delegating path, where it raises ValueError.
    fake = types.ModuleType("agentinfer.agentbench.benchkit.cli")
    fake.main = lambda argv, *, cli_metadata: 0
    monkeypatch.setitem(sys.modules, "agentinfer.agentbench.benchkit.cli", fake)

    argv, metadata = _normalize_direct_argv([f"C:\\Python\\Scripts\\{launcher}", "compare"])
    assert argv == ["compare"]
    assert metadata["entrypoint"] == "agentinfer-bench"
    assert bench_main([f"C:\\Python\\Scripts\\{launcher}", "compare"]) == 0


def test_declared_console_scripts_include_the_bench_entrypoint() -> None:
    scripts = _declared_scripts()
    assert scripts["agentinfer-bench"] == "agentinfer.agentcache.entrypoints.bench:main"
    # The delegating `vllm` script and the standalone benchmark entry point must reach different mains: an upstream
    # vLLM install also declares `vllm`, and whichever package installs last overwrites the script.
    assert scripts["vllm"] == "agentinfer.agentcache.entrypoints.cli.main:main"


def test_direct_entrypoint_dispatches_to_benchkit(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], dict[str, object]]] = []
    fake = types.ModuleType("agentinfer.agentbench.benchkit.cli")
    fake.main = lambda argv, *, cli_metadata: seen.append((list(argv), cli_metadata)) or 0
    monkeypatch.setitem(sys.modules, "agentinfer.agentbench.benchkit.cli", fake)

    assert bench_main(["agentinfer-bench", "summarize", "run-a", "run-b"]) == 0
    assert bench_main(["agentinfer-bench", "not-a-command"]) == 0
    assert seen == [
        (
            ["summarize", "run-a", "run-b"],
            {"entrypoint": "agentinfer-bench", "argv": ["agentinfer-bench", "summarize", "run-a", "run-b"]},
        ),
        (["not-a-command"], {"entrypoint": "agentinfer-bench", "argv": ["agentinfer-bench", "not-a-command"]}),
    ]
    # The delegating entry point still refuses anything that is not an explicit AgentInfer benchmark.
    with pytest.raises(ValueError, match="expected an explicit AgentInfer benchmark invocation"):
        bench_main(["vllm", "bench", "serve", "--model", "m"])


def test_vllm_delegation_restores_sys_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ["pytest"]
    seen = []
    monkeypatch.setattr(sys, "argv", original)
    fake = types.ModuleType("vllm.entrypoints.cli.main")
    fake.main = lambda: seen.append(list(sys.argv))
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.entrypoints", types.ModuleType("vllm.entrypoints"))
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli", types.ModuleType("vllm.entrypoints.cli"))
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", fake)

    assert cli_main.main(["vllm", "serve", "model"]) == 0
    assert seen == [["vllm", "serve", "model"]]
    assert sys.argv is original


def test_vllm_delegation_restores_sys_argv_after_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ["pytest"]
    monkeypatch.setattr(sys, "argv", original)
    fake = types.ModuleType("vllm.entrypoints.cli.main")

    def fail():
        raise RuntimeError("failed")

    fake.main = fail
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", fake)
    with pytest.raises(RuntimeError, match="failed"):
        cli_main.main(["vllm", "serve", "model"])
    assert sys.argv is original


def test_absent_vllm_import_and_benchmark_help_in_isolated_interpreter() -> None:
    repo = str(Path.cwd())
    script = f"""
import builtins
import sys
sys.path.insert(0, {repo!r})
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'vllm' or name.startswith('vllm.'):
        raise ModuleNotFoundError("No module named 'vllm'", name='vllm')
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
import agentinfer.agentbench
from agentinfer.agentbench.benchkit.cli import main
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
"""
    result = subprocess.run([sys.executable, "-I", "-c", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr

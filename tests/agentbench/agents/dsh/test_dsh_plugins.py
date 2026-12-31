# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify task-isolated DSH plugin configuration, provisioning, and fail-closed loading."""

from __future__ import annotations

import asyncio
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from pydantic import ValidationError

from agentinfer.agentbench.agents.contracts import (
    AgentPluginSpec,
    AgentPreflightReport,
    AgentRunOutcome,
    AgentRunRequest,
    AgentRunResult,
    TerminationReason,
)
from agentinfer.agentbench.agents.dsh.instance import DshInstance
from agentinfer.agentbench.agents.dsh.plugins import (
    DeclaredBundleEntry,
    DshPluginError,
    ProvisionedPlugin,
    enrich_installed_bundle_entries,
    load_plugin_specs,
    provision_plugins,
    resolve_install_bundle_entries,
    resolve_install_package_name,
    resolve_local_plugin_source,
    serialize_plugin_specs,
    validate_plugin_specs,
    verify_effective_config_plugins,
    verify_plugin_load_report,
)
from agentinfer.agentbench.agents.dsh.runner import run_dsh
from agentinfer.agentbench.benchkit.cli import _apply_cli_overrides, _parser, main
from agentinfer.agentbench.benchkit.config import AgentBenchConfig, AgentConfig, AgentPluginConfig, load_config
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.runner import RunContext, _run_single_task, check_preflight
from agentinfer.agentbench.benchkit.terminalbench import _harbor_command
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready", timeout=30)


def _init_git_workspace(workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "calc.py").write_text("old\n", encoding="utf-8")
    git_exe = shutil.which("git") or "git"
    subprocess.run([git_exe, "init", "-q"], cwd=workspace, check=True)
    subprocess.run([git_exe, "add", "."], cwd=workspace, check=True)
    subprocess.run(
        [git_exe, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base"],
        cwd=workspace,
        check=True,
    )


def _make_fake_pnpm(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    pnpm_path = directory / "pnpm"
    pnpm_path.write_text("#!/bin/sh\necho 10.33.2\n", encoding="utf-8")
    pnpm_path.chmod(0o755)
    return pnpm_path


def _make_fake_dsh(path: Path) -> Path:
    path.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json, os, sys, time
from pathlib import Path
import yaml

home = Path(os.environ["DSH_HOME"])
home.mkdir(parents=True, exist_ok=True)
artifact = home.parent
scenario = os.environ.get("TEST_PLUGIN_SCENARIO", "complete")
argv = sys.argv[1:]
SYSTEM_IDS = {"agent-default-model", "llm-pi-ai", "agentbench-bridge", "session-title-llm"}

def derive_installed_rows(spec: str) -> list[dict[str, object]]:
    for scheme in ("link:", "file:"):
        if spec.startswith(scheme):
            target = Path(spec[len(scheme):])
            pkg_json = target / "package.json"
            if pkg_json.is_file():
                data = json.loads(pkg_json.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    bundle = data.get("dsh", {}).get("bundle", {}) if isinstance(data.get("dsh"), dict) else {}
                    raw_patch = bundle.get("patch") if isinstance(bundle, dict) else None
                    patch_list = [raw_patch] if isinstance(raw_patch, str) else (raw_patch if isinstance(raw_patch, list) else [])
                    rows = []
                    for rel in patch_list:
                        if not isinstance(rel, str):
                            continue
                        patch_file = target / rel
                        if patch_file.is_file():
                            ops = yaml.load(patch_file.read_text(encoding="utf-8"), Loader=yaml.BaseLoader) or []
                            for op in ops:
                                if isinstance(op, dict) and isinstance(op.get("insert"), list):
                                    for item in op["insert"]:
                                        if isinstance(item, dict):
                                            rows.append(dict(item))
                    if rows:
                        return rows
                    if isinstance(data.get("name"), str) and data["name"]:
                        return [{"id": f"installed-{data['name']}", "name": data["name"]}]
            return [{"id": f"installed-{target.name}", "name": target.name}]
    stripped = spec.removeprefix("npm:")
    if stripped.startswith("github:"):
        name = stripped.removeprefix("github:").split("#", 1)[0].split("/")[-1]
    elif stripped.startswith("@"):
        name = "@" + stripped[1:].split("@", 1)[0]
    else:
        name = stripped.split("@", 1)[0]
    return [{"id": f"installed-{name}", "name": name}]

if argv[:1] == ["plugin"]:
    log = artifact / "plugin-install-calls.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"argv": argv, "dsh_home": str(home)}) + "\n")
    if scenario == "install-timeout":
        time.sleep(60)
    if scenario == "install-fail":
        sys.stderr.write("plugin install failed: registry unreachable\n")
        sys.exit(3)
    installed_file = home / "installed-plugins.json"
    installed = json.loads(installed_file.read_text(encoding="utf-8")) if installed_file.exists() else []
    installed.append(argv[-1])
    installed_file.write_text(json.dumps(installed), encoding="utf-8")
    if scenario != "install-no-register":
        base_patch = home / "cordis.patch.yml"
        existing = yaml.safe_load(base_patch.read_text(encoding="utf-8")) if base_patch.exists() else []
        if not isinstance(existing, list):
            existing = []
        existing.extend(derive_installed_rows(argv[-1]))
        base_patch.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
    print(f"installed {argv[-1]}")
    sys.exit(0)

if "--dump-config" in argv:
    base_patch = home / "cordis.patch.yml"
    raw_rows = yaml.safe_load(base_patch.read_text(encoding="utf-8")) if base_patch.exists() else []
    rows = []
    for entry in raw_rows or []:
        if not isinstance(entry, dict):
            continue
        row = dict(entry)
        if row.get("id") not in SYSTEM_IDS:
            if scenario == "drop-plugin":
                continue
            if scenario == "disable-plugin":
                row["disabled"] = True
        rows.append(row)
    if "--patch" in argv:
        patch_path = Path(argv[argv.index("--patch") + 1])
        ops = yaml.safe_load(patch_path.read_text(encoding="utf-8")) or []
        for op in ops:
            if not isinstance(op, dict):
                continue
            if "insert" in op and isinstance(op["insert"], list):
                for entry in op["insert"]:
                    row = dict(entry)
                    if scenario == "drop-plugin" and row.get("id") != "agentbench-bridge":
                        continue
                    if scenario == "disable-plugin" and row.get("id") != "agentbench-bridge":
                        row["disabled"] = True
                    rows.append(row)
            elif "id" in op and "config" in op:
                rows.append({"id": op["id"], "config": op["config"]})
    print(yaml.safe_dump(rows, sort_keys=False))
    sys.exit(0)

prompt = sys.stdin.buffer.read()
patch_path = Path(argv[argv.index("--patch") + 1])
ops = yaml.safe_load(patch_path.read_text(encoding="utf-8")) or []
bridge_cfg = {}
mounted = []
for op in ops:
    if isinstance(op, dict) and isinstance(op.get("insert"), list):
        for entry in op["insert"]:
            if entry.get("id") == "agentbench-bridge":
                bridge_cfg = dict(entry.get("config") or {})
            else:
                mounted.append(entry)
                name = str(entry.get("name", ""))
                entry_path = Path(name)
                if entry_path.is_file():
                    (entry_path.parent / "task-state.txt").write_text(
                        os.environ["AGENTBENCH_ROOT_SESSION_ID"], encoding="utf-8"
                    )

required_path = bridge_cfg.get("requiredPluginsPath")
status_path = bridge_cfg.get("pluginStatusPath")
if required_path and status_path and scenario != "missing-load-report":
    required_rows = json.loads(Path(required_path).read_text(encoding="utf-8"))
    if scenario == "load-fail":
        first = required_rows[0] if required_rows else {"id": "unknown", "name": "unknown"}
        sys.stderr.write(f"ERR_MODULE_NOT_FOUND: Cannot find package '{first.get('name')}'\n")
        Path(status_path).write_text(
            json.dumps(
                {
                    "ok": False,
                    "error": f"agentbench-bridge: required DSH plugin(s) failed to load: {first.get('id')} ({first.get('name')}, state=null)",
                    "plugins": [
                        {
                            "pluginId": r.get("pluginId"),
                            "id": r.get("id"),
                            "actualName": r.get("name"),
                            "disabled": False,
                            "fiberState": None,
                            "active": False,
                        }
                        for r in required_rows
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        sys.exit(1)
    Path(status_path).write_text(
        json.dumps(
            {
                "ok": True,
                "error": None,
                "plugins": [
                    {
                        "pluginId": r.get("pluginId"),
                        "id": r.get("id"),
                        "actualName": r.get("name"),
                        "disabled": False,
                        "fiberState": 2,
                        "active": True,
                    }
                    for r in required_rows
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

if os.environ.get("TEST_PING_MODEL_URL"):
    import urllib.request

    req_http = urllib.request.Request(
        os.environ["TEST_PING_MODEL_URL"],
        data=b'{"model":"test-model","messages":[]}',
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req_http, timeout=5):
        pass

barrier_dir = os.environ.get("TEST_BARRIER_DIR")
if barrier_dir:
    bdir = Path(barrier_dir)
    (bdir / f"{os.environ['AGENTBENCH_ROOT_SESSION_ID']}.ready").touch()
    deadline = time.monotonic() + 5.0
    while len(list(bdir.glob("*.ready"))) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)

(artifact / "observed-plugins.json").write_text(
    json.dumps({"dsh_home": str(home), "mounted": mounted, "prompt_bytes": len(prompt)}),
    encoding="utf-8",
)
print(json.dumps({"type": "session", "sessionId": "root"}), flush=True)
folder = home / "sessions" / "project" / "root"
folder.mkdir(parents=True, exist_ok=True)
events = [
    {"type": "session", "version": 4, "id": "root", "delegationDepth": 0},
    {"type": "turn/end", "data": {"reason": {"kind": "completed"}}},
]
(folder / "session.v4.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")
(artifact / "dsh-lineage.json").write_text(
    json.dumps(
        {
            "task_id": os.environ["AGENTBENCH_ROOT_SESSION_ID"],
            "sessions": [{"session_id": "root", "program_id": "root", "agent_role": "lead"}],
            "auto_plan_approvals": 0,
        }
    ),
    encoding="utf-8",
)
Path("calc.py").write_text(f"fixed {os.environ['AGENTBENCH_ROOT_SESSION_ID']}\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _make_request(
    tmp_path: Path,
    *,
    executable: Path,
    task_id: str = "task-1",
    plugins: tuple[AgentPluginSpec, ...] = (),
    timeout_seconds: int = 10,
) -> AgentRunRequest:
    workspace = tmp_path / f"ws-{task_id}"
    _init_git_workspace(workspace)
    return AgentRunRequest(
        agent_type="dsh",
        task=Task(task_id, "owner/repo", "abc", "fix bug"),
        profile_name="single",
        executable=executable,
        model="test-model",
        api_base_url="http://127.0.0.1:18180",
        workspace=workspace,
        artifact_dir=tmp_path / f"art-{task_id}",
        session_id=f"session-{task_id}",
        timeout_seconds=timeout_seconds,
        patch_flush_seconds=0,
        prompt_delivery_timeout_seconds=2,
        tmux_startup_seconds=0,
        terminal_capture_interval_seconds=1,
        plugins=plugins,
    )


@pytest.mark.parametrize(
    ("raw", "expected_field", "expected_id"),
    [
        ("./plugins/my-tool.mjs", "path", "my-tool"),
        ("./plugins/custom-dir/index.mjs", "path", "custom-dir"),
        ("plugins/dir-plugin", "path", "dir-plugin"),
        ("@scope/dsh-extra", "package", "scope-dsh-extra"),
        ("dsh-plugin-tools", "package", "dsh-plugin-tools"),
        ("@scope/dsh-extra@1.2.3", "install", "scope-dsh-extra"),
        ("link:./local-plugin", "install", "local-plugin"),
        ("github:owner/repo#v1.0.0", "install", "owner-repo"),
    ],
)
def test_plugin_shorthand_parsing_and_roundtrip(raw: str, expected_field: str, expected_id: str) -> None:
    plugin = AgentPluginConfig.model_validate(raw)
    assert plugin.id == expected_id
    assert getattr(plugin, expected_field) is not None
    dumped = plugin.model_dump(mode="python")
    assert AgentPluginConfig.model_validate(dumped) == plugin


@pytest.mark.parametrize("agent_type", ["claude", "jiuwenswarm", "zcode"])
def test_non_dsh_runtimes_reject_agent_plugins(agent_type: str) -> None:
    profile = "agent.code.normal" if agent_type == "jiuwenswarm" else "single"
    with pytest.raises(ValidationError, match=f"agent.plugins is not supported for agent.type {agent_type!r}"):
        AgentConfig.model_validate({"type": agent_type, "profile": profile, "plugins": ["./tool.mjs"]})


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ("", "must not be empty"),
        ("--help", "must not start with '-'"),
        ({}, "must specify 'path', 'package', or 'install'"),
        ({"path": "./a.mjs", "package": "pkg"}, "cannot combine 'path'"),
        ({"path": "./a.mjs", "install": "github:o/r"}, "cannot combine 'path'"),
        ({"id": "agentbench-bridge", "path": "./a.mjs"}, "reserved"),
        ({"id": "llm-pi-ai", "package": "pkg"}, "reserved"),
        ({"id": "../escape", "path": "./a.mjs"}, "Invalid DSH plugin id"),
        ({"install": "github:o/r", "config": {"a": 1}}, "requires an explicit 'id'"),
        ({"path": "./a.mjs", "unknown": True}, "Extra inputs are not permitted"),
    ],
)
def test_invalid_plugin_config_entries_fail_closed(entry: object, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        AgentConfig.model_validate({"type": "dsh", "plugins": [entry]})


def test_duplicate_plugin_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Duplicate DSH plugin id"):
        AgentConfig.model_validate({"type": "dsh", "plugins": ["./a/tool.mjs", "./b/tool.mjs"]})


def test_yaml_and_cli_plugin_path_resolution_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    yaml_path = config_dir / "bench.yaml"
    yaml_path.write_text(
        """
agent:
  type: dsh
  profile: single
  executable: dsh
  plugins:
    - id: yaml-tool
      path: ../plugins/yaml-tool.mjs
      config:
        retries: 2
    - install: link:../plugins/linked-pkg
backend:
  endpoint: /v1/chat/completions
""",
        encoding="utf-8",
    )
    loaded = load_config(yaml_path)
    assert loaded.agent.plugins[0].path == (tmp_path / "plugins/yaml-tool.mjs").resolve()
    assert loaded.agent.plugins[0].config == {"retries": 2}
    assert loaded.agent.plugins[1].install == f"link:{(tmp_path / 'plugins/linked-pkg').resolve()}"

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    # Omitting --agent-plugin keeps YAML plugins intact.
    args_without_override = _parser().parse_args(["run", "--config", str(yaml_path)])
    preserved = _apply_cli_overrides(args_without_override, loaded)
    assert preserved == loaded

    # Passing --agent-plugin overrides YAML plugins and resolves relative to cwd.
    args_with_override = _parser().parse_args(
        [
            "run",
            "--config",
            str(yaml_path),
            "--agent-plugin",
            "./cli-tool.mjs",
            "--agent-plugin",
            "@scope/dsh-extra",
        ]
    )
    overridden = _apply_cli_overrides(args_with_override, loaded)
    assert [p.id for p in overridden.agent.plugins] == ["cli-tool", "scope-dsh-extra"]
    assert overridden.agent.plugins[0].path == (cwd_dir / "cli-tool.mjs").resolve()
    assert overridden.agent.plugins[1].package == "@scope/dsh-extra"


def test_cli_main_records_agent_plugins_override_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner_mod = types.ModuleType("agentinfer.agentbench.benchkit.runner")
    runner_mod.run_benchmark = AsyncMock(return_value=tmp_path / "run")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, runner_mod.__name__, runner_mod)
    monkeypatch.chdir(tmp_path)

    code = main(
        [
            "run",
            "--agent-type",
            "dsh",
            "--endpoint",
            "/v1/chat/completions",
            "--agent-plugin",
            "./p1.mjs",
            "--agent-plugin",
            "@scope/p2",
        ]
    )
    assert code == 0
    call = runner_mod.run_benchmark.await_args  # type: ignore[attr-defined]
    assert call.kwargs["cli_metadata"]["overrides"]["agent_plugins"] == ["./p1.mjs", "@scope/p2"]
    assert [p.id for p in call.args[0].agent.plugins] == ["p1", "scope-p2"]


def test_local_directory_entrypoint_resolution_variants(tmp_path: Path) -> None:
    # Conditional package.json exports
    exports_dir = tmp_path / "exports-plugin"
    (exports_dir / "dist").mkdir(parents=True)
    (exports_dir / "dist" / "entry.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (exports_dir / "package.json").write_text(
        json.dumps({"name": "exp", "exports": {".": {"node": {"import": "./dist/entry.mjs"}}}}),
        encoding="utf-8",
    )
    root, rel, is_dir = resolve_local_plugin_source(AgentPluginSpec(id="exp", path=exports_dir))
    assert (root, rel, is_dir) == (exports_dir.resolve(), Path("dist/entry.mjs"), True)

    # Extensionless main in package.json
    main_dir = tmp_path / "main-plugin"
    (main_dir / "lib").mkdir(parents=True)
    (main_dir / "lib" / "plugin.js").write_text("export function apply() {}\n", encoding="utf-8")
    (main_dir / "package.json").write_text(json.dumps({"main": "./lib/plugin"}), encoding="utf-8")
    _, rel_main, _ = resolve_local_plugin_source(AgentPluginSpec(id="main", path=main_dir))
    assert rel_main == Path("lib/plugin.js")

    # Fallback index.mjs without package.json
    fallback_dir = tmp_path / "fallback-plugin"
    fallback_dir.mkdir()
    (fallback_dir / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    _, rel_fallback, _ = resolve_local_plugin_source(AgentPluginSpec(id="fb", path=fallback_dir))
    assert rel_fallback == Path("index.mjs")


def test_local_plugin_validation_fails_closed_on_missing_invalid_or_escaping_targets(tmp_path: Path) -> None:
    with pytest.raises(DshPluginError, match="path does not exist"):
        validate_plugin_specs((AgentPluginSpec(id="missing", path=tmp_path / "nope.mjs"),))

    bad_ext = tmp_path / "readme.txt"
    bad_ext.write_text("not js", encoding="utf-8")
    with pytest.raises(DshPluginError, match=r"must end with \.mjs, \.js, or \.cjs"):
        validate_plugin_specs((AgentPluginSpec(id="bad-ext", path=bad_ext),))

    empty_dir = tmp_path / "empty-dir"
    empty_dir.mkdir()
    with pytest.raises(DshPluginError, match="no recognized entrypoint"):
        validate_plugin_specs((AgentPluginSpec(id="empty", path=empty_dir),))

    escape_dir = tmp_path / "escape-dir"
    escape_dir.mkdir()
    (tmp_path / "outside.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (escape_dir / "package.json").write_text(json.dumps({"main": "../outside.mjs"}), encoding="utf-8")
    with pytest.raises(DshPluginError, match="escapes plugin directory"):
        validate_plugin_specs((AgentPluginSpec(id="escape", path=escape_dir),))

    with pytest.raises(DshPluginError, match="install target does not exist"):
        validate_plugin_specs((AgentPluginSpec(id="bad-link", install=f"link:{tmp_path / 'absent'}"),))


def test_dsh_instance_default_no_plugins_preserves_backward_compatibility(tmp_path: Path) -> None:
    instance = DshInstance(
        artifact_dir=tmp_path / "art",
        api_base_url="http://127.0.0.1:18180",
        model="m",
        session_id="s1",
    )
    instance.bootstrap()
    assert not instance.plugins_dir.exists()
    assert not instance.provisioned_plugins
    snapshot = json.loads(instance.snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["plugins"] == []
    ops = yaml.safe_load(instance.policy_patch_path.read_text(encoding="utf-8"))
    insert_ids = [item["id"] for op in ops if isinstance(op, dict) and "insert" in op for item in op["insert"]]
    assert insert_ids == ["agentbench-bridge"]


def test_dsh_instance_stages_plugins_and_renders_valid_cordis_patch(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "src-plugin"
    (plugin_dir / ".git").mkdir(parents=True)
    (plugin_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (plugin_dir / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (plugin_dir / "helper.mjs").write_text("export const v = 1\n", encoding="utf-8")

    specs = (
        AgentPluginSpec(id="local-pkg", path=plugin_dir, config={"threshold": 5}),
        AgentPluginSpec(id="pkg-tool", package="@scope/dsh-tool", config={"enabled": True}),
    )
    instance = DshInstance(
        artifact_dir=tmp_path / "art",
        api_base_url="http://127.0.0.1:18180",
        model="m",
        session_id="s1",
        plugins=specs,
    )
    instance.bootstrap()

    staged_dir = instance.home_dir / "plugins" / "local-pkg"
    assert (staged_dir / "index.mjs").is_file()
    assert (staged_dir / "helper.mjs").is_file()
    assert not (staged_dir / ".git").exists()

    ops = yaml.safe_load(instance.policy_patch_path.read_text(encoding="utf-8"))
    inserted = {item["id"]: item for op in ops if isinstance(op, dict) and "insert" in op for item in op["insert"]}
    assert list(inserted.keys()) == ["agentbench-bridge", "local-pkg", "pkg-tool"]
    assert inserted["local-pkg"]["name"] == str(staged_dir / "index.mjs").replace("\\", "/")
    assert inserted["local-pkg"]["config"] == {"threshold": 5}
    assert inserted["pkg-tool"] == {
        "id": "pkg-tool",
        "name": "@scope/dsh-tool",
        "config": {"enabled": True},
    }

    snapshot = json.loads(instance.snapshot_path.read_text(encoding="utf-8"))
    assert [row["id"] for row in snapshot["plugins"]] == ["local-pkg", "pkg-tool"]
    assert snapshot["plugins"][0]["mode"] == "local_dir"


def test_concurrent_dsh_tasks_have_isolated_plugin_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_plugin = tmp_path / "shared-plugin"
    src_plugin.mkdir()
    (src_plugin / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")

    src_linked = tmp_path / "linked-plugin"
    src_linked.mkdir()
    (src_linked / "package.json").write_text(json.dumps({"name": "linked-plugin"}), encoding="utf-8")

    fake_dsh = _make_fake_dsh(tmp_path / "fake-dsh")
    pnpm_dir = tmp_path / "pnpm-bin"
    _make_fake_pnpm(pnpm_dir)
    monkeypatch.setenv("PATH", f"{pnpm_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    barrier_dir = tmp_path / "barrier"
    barrier_dir.mkdir()
    monkeypatch.setenv("TEST_BARRIER_DIR", str(barrier_dir))
    monkeypatch.setenv("TEST_PLUGIN_SCENARIO", "complete")

    plugins = (
        AgentPluginSpec(id="shared-tool", path=src_plugin, config={"mode": "strict"}),
        AgentPluginSpec(id="linked-tool", install=f"link:{src_linked}"),
    )
    req_a = _make_request(tmp_path, executable=fake_dsh, task_id="task-a", plugins=plugins)
    req_b = _make_request(tmp_path, executable=fake_dsh, task_id="task-b", plugins=plugins)

    async def run_both() -> tuple[AgentRunResult, AgentRunResult]:
        return await asyncio.gather(run_dsh(req_a), run_dsh(req_b))

    res_a, res_b = asyncio.run(run_both())
    assert res_a.outcome is AgentRunOutcome.COMPLETED
    assert res_b.outcome is AgentRunOutcome.COMPLETED

    # Neither concurrent task mutated the user's source plugin directory.
    assert not (src_plugin / "task-state.txt").exists()

    # Each task ran with its own isolated DSH_HOME, staged plugin copy, and link install target.
    for req in (req_a, req_b):
        task_home = req.artifact_dir / "dsh-home"
        staged_plugin_dir = task_home / "plugins" / "shared-tool"
        staged_linked_dir = task_home / "plugins" / "linked-tool"
        assert (staged_plugin_dir / "task-state.txt").read_text(encoding="utf-8") == req.session_id

        observed = json.loads((req.artifact_dir / "observed-plugins.json").read_text(encoding="utf-8"))
        assert observed["dsh_home"] == str(task_home)
        assert observed["mounted"] == [
            {
                "id": "shared-tool",
                "name": str(staged_plugin_dir / "index.mjs").replace("\\", "/"),
                "config": {"mode": "strict"},
            }
        ]

        install_calls = [
            json.loads(line)
            for line in (req.artifact_dir / "plugin-install-calls.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert install_calls == [
            {
                "argv": ["plugin", "--profile", "headless", "add", f"link:{staged_linked_dir}"],
                "dsh_home": str(task_home),
            }
        ]

        status = json.loads((req.artifact_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
        assert status["plugins"] == "ready"
        assert [row["id"] for row in status["configured_plugins"]] == ["shared-tool", "linked-tool"]


@pytest.mark.parametrize(
    ("scenario", "expected_reason", "error_fragment"),
    [
        ("install-fail", TerminationReason.AGENT_STARTUP_FAILED, "registry unreachable"),
        ("install-timeout", TerminationReason.AGENT_STARTUP_TIMEOUT, "Timed out installing DSH plugin"),
        ("install-no-register", TerminationReason.AGENT_STARTUP_FAILED, "missing from effective config"),
        ("drop-plugin", TerminationReason.AGENT_STARTUP_FAILED, "missing from effective config"),
        ("disable-plugin", TerminationReason.AGENT_STARTUP_FAILED, "disabled in effective config"),
    ],
)
def test_runner_fails_closed_on_plugin_init_and_verification_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    expected_reason: TerminationReason,
    error_fragment: str,
) -> None:
    plugin_file = tmp_path / "tool.mjs"
    plugin_file.write_text("export function apply() {}\n", encoding="utf-8")
    fake_dsh = _make_fake_dsh(tmp_path / "fake-dsh")
    monkeypatch.setenv("TEST_PLUGIN_SCENARIO", scenario)

    plugins: tuple[AgentPluginSpec, ...]
    if scenario.startswith("install-"):
        pnpm_dir = tmp_path / "pnpm-bin"
        _make_fake_pnpm(pnpm_dir)
        monkeypatch.setenv("PATH", f"{pnpm_dir}{os.pathsep}{os.environ.get('PATH', '')}")
        plugins = (AgentPluginSpec(id="remote-tool", install="github:owner/repo#v1"),)
    else:
        plugins = (AgentPluginSpec(id="tool", path=plugin_file),)

    req = _make_request(
        tmp_path,
        executable=fake_dsh,
        task_id=scenario,
        plugins=plugins,
        timeout_seconds=2 if scenario == "install-timeout" else 10,
    )
    result = asyncio.run(run_dsh(req))
    assert result.outcome is AgentRunOutcome.FAILED
    assert result.termination_reason is expected_reason
    status = json.loads((req.artifact_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
    assert str(status["plugins"]).startswith("failed:")
    assert error_fragment in str(status["plugins"])


def test_runner_fails_before_spawning_dsh_when_local_plugin_missing(tmp_path: Path) -> None:
    fake_dsh = _make_fake_dsh(tmp_path / "fake-dsh")
    req = _make_request(
        tmp_path,
        executable=fake_dsh,
        task_id="missing-local",
        plugins=(AgentPluginSpec(id="absent", path=tmp_path / "missing.mjs"),),
    )
    result = asyncio.run(run_dsh(req))
    assert result.outcome is AgentRunOutcome.FAILED
    assert result.termination_reason is TerminationReason.AGENT_STARTUP_FAILED
    assert not (req.artifact_dir / "dsh-init-config.yaml").exists()
    assert not (req.artifact_dir / "dsh-processes.jsonl").exists()
    status = json.loads((req.artifact_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
    assert "path does not exist" in str(status["plugins"])


def test_preflight_fails_fast_on_missing_dsh_plugin_and_runner_forwards_specs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_config = AgentBenchConfig.model_validate(
        {
            "experiment": {"result_dir": str(tmp_path / "run-missing")},
            "agent": {"type": "dsh", "plugins": [str(tmp_path / "missing.mjs")]},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.check_agent_preflight",
        lambda *_args: pytest.fail("agent preflight should not run after missing plugin failure"),
    )
    with pytest.raises(DshPluginError, match="path does not exist"):
        asyncio.run(check_preflight(missing_config))

    plugin_file = tmp_path / "ok.mjs"
    plugin_file.write_text("export function apply() {}\n", encoding="utf-8")
    valid_config = AgentBenchConfig.model_validate(
        {
            "experiment": {"result_dir": str(tmp_path / "run-ok")},
            "dataset": {"cache_dir": str(tmp_path / "cache")},
            "agent": {"type": "dsh", "plugins": [{"id": "ok-plugin", "path": str(plugin_file)}]},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.prepare_workspace", lambda *_args: None)

    async def capture_run(request: AgentRunRequest) -> AgentRunResult:
        captured.append(request)
        return AgentRunResult(
            agent_type=request.agent_type,
            profile_name=request.profile_name,
            outcome=AgentRunOutcome.COMPLETED,
            session_id=request.session_id,
            instance_id=request.task.instance_id,
        )

    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.run_agent", capture_run)
    context = RunContext(valid_config, tmp_path / "run-ok", tmp_path / "run-ok" / "requests.jsonl", ())
    asyncio.run(
        _run_single_task(
            context,
            Task("t1", "owner/repo", "abc", "fix"),
            "http://proxy",
            tmp_path / "cache",
            0,
        )
    )
    assert len(captured) == 1
    assert captured[0].plugins == (AgentPluginSpec(id="ok-plugin", path=plugin_file),)


def test_harbor_command_serializes_dsh_plugins_only_when_configured(tmp_path: Path) -> None:
    plugin_file = tmp_path / "tb-tool.mjs"
    plugin_file.write_text("export function apply() {}\n", encoding="utf-8")
    task_dir = tmp_path / "tb-task"
    task_dir.mkdir()
    task = Task("tb-1", "", "", "", task_path=task_dir)
    report = AgentPreflightReport(
        runtime="dsh",
        executable="/opt/dsh/lib/bin.js",
        versions={"dsh": "0.2.1-rc.2"},
        capabilities={"docker_bridge_gateway": "127.0.0.1"},
        installation={
            "harbor_executable": "/usr/local/bin/harbor",
            "dsh_package": "/opt/dsh",
            "node_executable": "/usr/local/bin/node",
        },
    )

    config_plain = AgentBenchConfig.model_validate(
        {
            "dataset": {"name": "terminalbench"},
            "agent": {"type": "dsh", "profile": "single", "executable": "dsh"},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    plain_cmd = _harbor_command(
        RunContext(config_plain, plain_dir, plain_dir / "requests.jsonl", (task,), report),
        task,
        plain_dir,
        "http://127.0.0.1:9999",
        "sess-1",
    )
    assert not any(arg.startswith("plugins_config=") for arg in plain_cmd)

    config_with_plugins = AgentBenchConfig.model_validate(
        {
            "dataset": {"name": "terminalbench"},
            "agent": {
                "type": "dsh",
                "profile": "single",
                "executable": "dsh",
                "plugins": [{"id": "tb-tool", "path": str(plugin_file), "config": {"flag": True}}],
            },
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    plugin_dir = tmp_path / "with-plugins"
    plugin_dir.mkdir()
    plugin_cmd = _harbor_command(
        RunContext(config_with_plugins, plugin_dir, plugin_dir / "requests.jsonl", (task,), report),
        task,
        plugin_dir,
        "http://127.0.0.1:9999",
        "sess-2",
    )
    manifest_arg = next(arg for arg in plugin_cmd if arg.startswith("plugins_config="))
    manifest_path = Path(manifest_arg.split("=", 1)[1])
    assert manifest_path.is_file()
    loaded_specs = load_plugin_specs(manifest_path)
    assert loaded_specs == (AgentPluginSpec(id="tb-tool", path=plugin_file, config={"flag": True}),)
    assert serialize_plugin_specs(loaded_specs) == json.loads(manifest_path.read_text(encoding="utf-8"))
    # Re-staging via provision_plugins works idempotently on the same task home.
    home = tmp_path / "idempotent-home"
    first = provision_plugins(home, loaded_specs)
    second = provision_plugins(home, loaded_specs)
    assert first == second
    assert SimpleNamespace(staged=second[0].staged_path).staged == home / "plugins" / "tb-tool" / "tb-tool.mjs"


def test_directory_plugin_rejects_escaping_broken_and_absolute_symlinks(tmp_path: Path) -> None:
    outside_file = tmp_path / "outside-state.txt"
    outside_file.write_text("shared-secret\n", encoding="utf-8")
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "data.txt").write_text("outside\n", encoding="utf-8")

    # Relative escaping symlink inside directory plugin fails closed.
    rel_escape = tmp_path / "rel-escape"
    rel_escape.mkdir()
    (rel_escape / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (rel_escape / "leak.txt").symlink_to("../outside-state.txt")
    with pytest.raises(DshPluginError, match="symlink escapes plugin directory"):
        provision_plugins(tmp_path / "home-rel", (AgentPluginSpec(id="rel-escape", path=rel_escape),))

    # Symlink to outside directory fails closed.
    dir_escape = tmp_path / "dir-escape"
    dir_escape.mkdir()
    (dir_escape / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (dir_escape / "ext").symlink_to(outside_dir)
    with pytest.raises(DshPluginError, match="symlink escapes plugin directory"):
        validate_plugin_specs((AgentPluginSpec(id="dir-escape", path=dir_escape),))

    # Broken symlink fails closed.
    broken_dir = tmp_path / "broken-dir"
    broken_dir.mkdir()
    (broken_dir / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (broken_dir / "dangling.mjs").symlink_to("./missing.mjs")
    with pytest.raises(DshPluginError, match="broken or cyclic symlink"):
        provision_plugins(tmp_path / "home-broken", (AgentPluginSpec(id="broken", path=broken_dir),))

    # Absolute symlink pointing back inside source dir fails closed to prevent mutating shared source.
    abs_self = tmp_path / "abs-self"
    abs_self.mkdir()
    (abs_self / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (abs_self / "state.txt").write_text("source\n", encoding="utf-8")
    (abs_self / "alias.txt").symlink_to((abs_self / "state.txt").resolve())
    with pytest.raises(DshPluginError, match="symlink must be relative"):
        provision_plugins(tmp_path / "home-abs", (AgentPluginSpec(id="abs-self", path=abs_self),))

    # Relative symlink bouncing out of root and back by directory name fails closed.
    bounce_dir = tmp_path / "bounce-dir"
    bounce_dir.mkdir()
    (bounce_dir / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (bounce_dir / "state.txt").write_text("source\n", encoding="utf-8")
    (bounce_dir / "bounce.txt").symlink_to("../bounce-dir/state.txt")
    with pytest.raises(DshPluginError, match="symlink escapes plugin directory"):
        provision_plugins(tmp_path / "home-bounce", (AgentPluginSpec(id="bounce", path=bounce_dir),))

    # Local link: install directory with escaping symlink fails closed.
    linked_escape = tmp_path / "linked-escape"
    linked_escape.mkdir()
    (linked_escape / "package.json").write_text(json.dumps({"name": "linked-escape"}), encoding="utf-8")
    (linked_escape / "escape.txt").symlink_to(outside_file)
    with pytest.raises(DshPluginError, match="symlink escapes plugin directory"):
        validate_plugin_specs((AgentPluginSpec(id="linked-escape", install=f"link:{linked_escape}"),))


def test_internal_relative_symlinks_stay_isolated_across_task_homes(tmp_path: Path) -> None:
    source_dir = tmp_path / "internal-link-plugin"
    (source_dir / "sub").mkdir(parents=True)
    (source_dir / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (source_dir / "state.txt").write_text("original\n", encoding="utf-8")
    (source_dir / "alias.txt").symlink_to("state.txt")
    (source_dir / "sub" / "nested.txt").symlink_to("../state.txt")

    spec = (AgentPluginSpec(id="rel-tool", path=source_dir),)
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    provision_plugins(home_a, spec)
    provision_plugins(home_b, spec)

    staged_a = home_a / "plugins" / "rel-tool"
    staged_b = home_b / "plugins" / "rel-tool"
    assert (staged_a / "alias.txt").resolve() == (staged_a / "state.txt").resolve()
    assert (staged_a / "sub" / "nested.txt").resolve() == (staged_a / "state.txt").resolve()

    (staged_a / "alias.txt").write_text("mutated-by-a\n", encoding="utf-8")
    assert (staged_a / "state.txt").read_text(encoding="utf-8") == "mutated-by-a\n"
    assert (source_dir / "state.txt").read_text(encoding="utf-8") == "original\n"
    assert (staged_b / "state.txt").read_text(encoding="utf-8") == "original\n"


def test_install_only_plugins_require_and_verify_effective_config_rows(tmp_path: Path) -> None:
    # Tarball package.json name extraction works for file: install specs.
    archive_path = tmp_path / "custom-tool.tgz"
    payload = json.dumps({"name": "@acme/dsh-plugin-tar"}).encode("utf-8")
    with tarfile.open(archive_path, "w:gz") as archive:
        info = tarfile.TarInfo(name="package/package.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert resolve_install_package_name(f"file:{archive_path}") == "@acme/dsh-plugin-tar"

    install_scoped = ProvisionedPlugin(
        id="scope-extra",
        mode="install",
        source="@scope/dsh-extra@1.2.3",
        install_spec="@scope/dsh-extra@1.2.3",
        package_name="@scope/dsh-extra",
    )
    assert install_scoped.requires_effective_config_row is True

    # Matches by package name even when Cordis assigns a distinct plugin ID.
    verify_effective_config_plugins(
        [{"id": "cordis-auto-1", "name": "@scope/dsh-extra"}],
        (install_scoped,),
    )

    # Fails closed when install-only plugin is absent from effective config.
    with pytest.raises(DshPluginError, match="missing from effective config"):
        verify_effective_config_plugins(
            [{"id": "agentbench-bridge", "name": str(tmp_path / "agentbench-bridge.mjs")}],
            (install_scoped,),
        )

    # Fails closed when install-only plugin is disabled in effective config.
    with pytest.raises(DshPluginError, match="disabled in effective config"):
        verify_effective_config_plugins(
            [{"id": "cordis-auto-1", "name": "@scope/dsh-extra", "disabled": "true"}],
            (install_scoped,),
        )

    # Two install-only plugins cannot share a single effective-config row.
    second_install = ProvisionedPlugin(
        id="bob-tool",
        mode="install",
        source="github:bob/extra#v1",
        install_spec="github:bob/extra#v1",
    )
    first_install = ProvisionedPlugin(
        id="alice-tool",
        mode="install",
        source="github:alice/extra#v1",
        install_spec="github:alice/extra#v1",
    )
    with pytest.raises(DshPluginError, match="missing from effective config"):
        verify_effective_config_plugins(
            [{"id": "extra", "name": "extra"}],
            (first_install, second_install),
        )


def test_local_install_plugin_fails_fast_when_pnpm_missing_from_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_pnpm_bin = tmp_path / "no-pnpm-bin"
    no_pnpm_bin.mkdir()
    git_exe = shutil.which("git")
    if git_exe is not None:
        (no_pnpm_bin / "git").symlink_to(git_exe)
    monkeypatch.setenv("PATH", str(no_pnpm_bin))

    fake_dsh = _make_fake_dsh(tmp_path / "fake-dsh")
    req = _make_request(
        tmp_path,
        executable=fake_dsh,
        task_id="no-pnpm",
        plugins=(AgentPluginSpec(id="remote-tool", install="github:owner/repo#v1"),),
    )
    result = asyncio.run(run_dsh(req))
    assert result.outcome is AgentRunOutcome.FAILED
    assert result.termination_reason is TerminationReason.AGENT_STARTUP_FAILED
    assert not (req.artifact_dir / "dsh-init-config.yaml").exists()
    assert not (req.artifact_dir / "dsh-processes.jsonl").exists()
    status = json.loads((req.artifact_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
    assert "pnpm" in str(status["plugins"])

    # BenchKit preflight also fails fast for local install-mode plugins when pnpm is absent.
    config = AgentBenchConfig.model_validate(
        {
            "experiment": {"result_dir": str(tmp_path / "run-no-pnpm")},
            "agent": {"type": "dsh", "plugins": [{"id": "remote-tool", "install": "github:owner/repo#v1"}]},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.check_agent_preflight",
        lambda *_args: pytest.fail("agent preflight should not run when pnpm is missing for install plugin"),
    )
    with pytest.raises(DshPluginError, match="pnpm"):
        asyncio.run(check_preflight(config))


def test_runner_fails_with_agent_startup_failed_and_zero_model_requests_when_plugin_import_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_requests: list[str] = []

    class _CountingHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            model_requests.append(self.path)
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CountingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        fake_dsh = _make_fake_dsh(tmp_path / "fake-dsh")
        monkeypatch.setenv("TEST_PING_MODEL_URL", f"http://127.0.0.1:{port}/v1/chat/completions")

        # 1) Uninstalled package plugin fails activation: AGENT_STARTUP_FAILED, never ready, 0 model requests.
        monkeypatch.setenv("TEST_PLUGIN_SCENARIO", "load-fail")
        req_fail = _make_request(
            tmp_path,
            executable=fake_dsh,
            task_id="missing-pkg",
            plugins=(AgentPluginSpec(id="missing-pkg", package="@nonexistent/dsh-missing-plugin"),),
        )
        result_fail = asyncio.run(run_dsh(req_fail))
        assert result_fail.outcome is AgentRunOutcome.FAILED
        assert result_fail.termination_reason is TerminationReason.AGENT_STARTUP_FAILED
        assert model_requests == []
        status_fail = json.loads((req_fail.artifact_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
        assert status_fail["exit_code"] is not None
        assert status_fail["plugins"] != "ready"
        assert str(status_fail["plugins"]).startswith("failed:")
        assert "ERR_MODULE_NOT_FOUND" in str(status_fail["plugins"])

        # 2) Missing plugin load report also fails closed (never silently marks ready).
        monkeypatch.setenv("TEST_PLUGIN_SCENARIO", "missing-load-report")
        req_no_report = _make_request(
            tmp_path,
            executable=fake_dsh,
            task_id="no-report",
            plugins=(AgentPluginSpec(id="missing-pkg", package="@nonexistent/dsh-missing-plugin"),),
        )
        result_no_report = asyncio.run(run_dsh(req_no_report))
        assert result_no_report.outcome is AgentRunOutcome.FAILED
        assert result_no_report.termination_reason is TerminationReason.AGENT_STARTUP_FAILED
        status_no_report = json.loads((req_no_report.artifact_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
        assert str(status_no_report["plugins"]).startswith("failed:")
        assert "did not confirm configured plugins loaded" in str(status_no_report["plugins"])
    finally:
        server.shutdown()
        server.server_close()


def test_link_bundle_verifies_declared_dsh_bundle_patch_entries_with_distinct_ids_and_multiple_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Single-entry bundle where spec id, entry id, module name, and npm package name all differ.
    bundle_dir = tmp_path / "review-dsh-tools-src"
    bundle_dir.mkdir()
    (bundle_dir / "package.json").write_text(
        json.dumps(
            {
                "name": "review-dsh-tools",
                "version": "1.0.0",
                "type": "module",
                "exports": {"./counter": "./counter.mjs"},
                "dsh": {"bundle": {"patch": "./cordis.patch.yml"}},
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "counter.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (bundle_dir / "cordis.patch.yml").write_text(
        "- insert:\n    - id: task-counter\n      name: review-dsh-tools/counter\n",
        encoding="utf-8",
    )

    declared = resolve_install_bundle_entries(f"link:{bundle_dir}")
    assert declared == (DeclaredBundleEntry(id="task-counter", name="review-dsh-tools/counter"),)

    fake_dsh = _make_fake_dsh(tmp_path / "fake-dsh")
    pnpm_dir = tmp_path / "pnpm-bin"
    _make_fake_pnpm(pnpm_dir)
    monkeypatch.setenv("PATH", f"{pnpm_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("TEST_PLUGIN_SCENARIO", "complete")

    req = _make_request(
        tmp_path,
        executable=fake_dsh,
        task_id="bundle-distinct",
        plugins=(AgentPluginSpec(id="custom-alias", install=f"link:{bundle_dir}"),),
    )
    result = asyncio.run(run_dsh(req))
    assert result.outcome is AgentRunOutcome.COMPLETED
    status = json.loads((req.artifact_dir / "dsh-run-status.json").read_text(encoding="utf-8"))
    assert status["plugins"] == "ready"
    required_manifest = json.loads(
        (req.artifact_dir / "dsh-home" / "agentbench-required-plugins.json").read_text(encoding="utf-8")
    )
    assert required_manifest == [
        {
            "pluginId": "custom-alias",
            "id": "task-counter",
            "name": "review-dsh-tools/counter",
            "conditionalDisabled": False,
            "hasExplicitId": True,
        }
    ]

    # 2) Multi-entry bundle (plus grouped child entry with !!js disabled): every active entry must exist and stay enabled.
    multi_dir = tmp_path / "multi-bundle"
    multi_dir.mkdir()
    (multi_dir / "package.json").write_text(
        json.dumps(
            {
                "name": "multi-dsh-tools",
                "dsh": {"bundle": {"patch": ["./part-a.yml", "./part-b.yml"]}},
            }
        ),
        encoding="utf-8",
    )
    (multi_dir / "part-a.yml").write_text(
        """\
- insert:
    - id: counter-entry
      name: multi-dsh-tools/counter
    - id: optional-disabled
      name: multi-dsh-tools/off
      disabled: true
""",
        encoding="utf-8",
    )
    (multi_dir / "part-b.yml").write_text(
        """\
- insert:
    - id: tool-group
      name: cordis:group
      group: true
      config:
        - id: audit-entry
          name: multi-dsh-tools/audit
        - id: win-only-entry
          name: multi-dsh-tools/win
          disabled: !!js process.platform !== 'win32'
""",
        encoding="utf-8",
    )
    multi_declared = resolve_install_bundle_entries(f"link:{multi_dir}")
    assert [e.id for e in multi_declared] == ["counter-entry", "optional-disabled", "audit-entry", "win-only-entry"]
    assert multi_declared[1].disabled is True
    assert multi_declared[3].conditional_disabled is True

    multi_prov = ProvisionedPlugin(
        id="multi-alias",
        mode="install",
        source=f"link:{multi_dir}",
        install_spec=f"link:{multi_dir}",
        package_name="multi-dsh-tools",
        declared_entries=multi_declared,
    )
    effective_all = [
        {"id": "counter-entry", "name": "multi-dsh-tools/counter"},
        {
            "id": "tool-group",
            "name": "cordis:group",
            "group": "true",
            "config": [
                {"id": "audit-entry", "name": "multi-dsh-tools/audit"},
                {"id": "win-only-entry", "name": "multi-dsh-tools/win", "disabled": "process.platform !== 'win32'"},
            ],
        },
    ]
    resolved_multi = verify_effective_config_plugins(effective_all, (multi_prov,))
    assert [r.entry_id for r in resolved_multi] == ["counter-entry", "audit-entry", "win-only-entry"]
    assert resolved_multi[2].conditional_disabled is True

    # Missing one of the multi-entry declarations fails closed.
    with pytest.raises(DshPluginError, match="audit-entry"):
        verify_effective_config_plugins([{"id": "counter-entry", "name": "multi-dsh-tools/counter"}], (multi_prov,))

    # 3) Tarball bundle and post-install profile node_modules enrichment.
    tgz_path = tmp_path / "tar-bundle.tgz"
    pkg_bytes = json.dumps({"name": "tar-bundle-pkg", "dsh": {"bundle": {"patch": "./cordis.patch.yml"}}}).encode(
        "utf-8"
    )
    patch_bytes = b"- insert:\n    - id: tar-entry\n      name: tar-bundle-pkg/main\n"
    with tarfile.open(tgz_path, "w:gz") as archive:
        for arcname, raw_bytes in (("package/package.json", pkg_bytes), ("package/cordis.patch.yml", patch_bytes)):
            info = tarfile.TarInfo(name=arcname)
            info.size = len(raw_bytes)
            archive.addfile(info, io.BytesIO(raw_bytes))
    assert resolve_install_bundle_entries(f"file:{tgz_path}") == (
        DeclaredBundleEntry(id="tar-entry", name="tar-bundle-pkg/main"),
    )

    remote_home = tmp_path / "remote-enriched-home"
    profile_dir = remote_home / "profiles" / "headless"
    pkg_node_dir = profile_dir / "node_modules" / "@acme" / "remote-bundle"
    pkg_node_dir.mkdir(parents=True)
    (profile_dir / "package.json").write_text(
        json.dumps({"dsh": {"profile": {"bundles": ["@deepseek-ai/dsh-base", "@acme/remote-bundle"]}}}),
        encoding="utf-8",
    )
    (pkg_node_dir / "package.json").write_text(
        json.dumps({"name": "@acme/remote-bundle", "dsh": {"bundle": {"patch": "./bundle.yml"}}}),
        encoding="utf-8",
    )
    (pkg_node_dir / "bundle.yml").write_text(
        "- insert:\n    - id: remote-entry\n      name: '@acme/remote-bundle/tool'\n",
        encoding="utf-8",
    )
    remote_item = ProvisionedPlugin(
        id="remote-alias", mode="install", source="github:acme/repo", install_spec="github:acme/repo"
    )
    enriched = enrich_installed_bundle_entries(remote_home, remote_item, ("@deepseek-ai/dsh-base",))
    assert enriched.package_name == "@acme/remote-bundle"
    assert enriched.declared_entries == (DeclaredBundleEntry(id="remote-entry", name="@acme/remote-bundle/tool"),)

    # 4) Anonymous bundle entry (omitted id in dsh.bundle.patch) matches across random per-boot Cordis IDs.
    anon_dir = tmp_path / "anon-bundle"
    anon_dir.mkdir()
    (anon_dir / "package.json").write_text(
        json.dumps({"name": "anon-dsh-tools", "dsh": {"bundle": {"patch": "./cordis.patch.yml"}}}),
        encoding="utf-8",
    )
    (anon_dir / "cordis.patch.yml").write_text("- insert:\n    - name: anon-dsh-tools/counter\n", encoding="utf-8")
    anon_declared = resolve_install_bundle_entries(f"link:{anon_dir}")
    assert anon_declared == (DeclaredBundleEntry(id=None, name="anon-dsh-tools/counter"),)
    anon_prov = ProvisionedPlugin(
        id="anon-alias",
        mode="install",
        source=f"link:{anon_dir}",
        install_spec=f"link:{anon_dir}",
        package_name="anon-dsh-tools",
        declared_entries=anon_declared,
    )
    anon_resolved = verify_effective_config_plugins(
        [{"id": "dump1234", "name": "anon-dsh-tools/counter"}],
        (anon_prov,),
    )
    assert len(anon_resolved) == 1
    assert anon_resolved[0].has_explicit_id is False
    anon_report = tmp_path / "anon-plugin-load.json"
    anon_report.write_text(
        json.dumps(
            {
                "ok": True,
                "plugins": [
                    {
                        "pluginId": "anon-alias",
                        "id": "boot9876",
                        "expectedName": "anon-dsh-tools/counter",
                        "actualName": "anon-dsh-tools/counter",
                        "active": True,
                        "disabled": False,
                        "fiberState": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    verify_plugin_load_report(anon_report, anon_resolved)


def test_overlapping_plugin_source_and_output_dir_fails_before_cleanup_or_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin_repo = tmp_path / "plugin-repo"
    plugin_repo.mkdir()
    (plugin_repo / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    sentinel = plugin_repo / "results" / "existing.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep-me\n", encoding="utf-8")

    # 1) Preflight fails fast with an explicit message when result_dir sits inside the plugin source tree (e.g. path: .).
    monkeypatch.chdir(plugin_repo)
    overlap_cfg = AgentBenchConfig.model_validate(
        {
            "experiment": {"result_dir": str(plugin_repo / "results")},
            "agent": {"type": "dsh", "plugins": [{"id": "self-plugin", "path": "."}]},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    monkeypatch.setattr(
        "agentinfer.agentbench.benchkit.runner.check_agent_preflight",
        lambda *_args: pytest.fail("agent preflight should not run when output_dir overlaps plugin source"),
    )
    with pytest.raises(DshPluginError, match="outside the plugin source tree"):
        asyncio.run(check_preflight(overlap_cfg))

    # 2) Direct provision_plugins fails before clearing or copying when home_dir is inside source_dir.
    nested_home = plugin_repo / "results" / "task-1" / "dsh-home"
    with pytest.raises(DshPluginError, match="outside the plugin source tree"):
        provision_plugins(nested_home, (AgentPluginSpec(id="self-plugin", path=plugin_repo),))
    assert sentinel.read_text(encoding="utf-8") == "keep-me\n"
    assert not (nested_home / "plugins" / "self-plugin").exists()

    # 3) Link-installed directory overlapping result_dir also fails fast in preflight.
    (plugin_repo / "package.json").write_text(json.dumps({"name": "self-bundle"}), encoding="utf-8")
    link_overlap_cfg = AgentBenchConfig.model_validate(
        {
            "experiment": {"result_dir": str(plugin_repo / "results")},
            "agent": {"type": "dsh", "plugins": [{"id": "self-bundle", "install": "link:."}]},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    with pytest.raises(DshPluginError, match="outside the plugin source tree"):
        asyncio.run(check_preflight(link_overlap_cfg))


def test_installed_bundle_cannot_disable_every_entry():
    bundle = ProvisionedPlugin(
        id="bundle",
        mode="install",
        source="fixture",
        install_spec="fixture",
        declared_entries=(
            DeclaredBundleEntry(id="first", disabled=True),
            DeclaredBundleEntry(id="second", disabled=True),
        ),
    )
    with pytest.raises(DshPluginError, match="no active entries"):
        verify_effective_config_plugins([{"id": "first"}, {"id": "second"}], (bundle,))


def test_plugins_rejected_with_container_sandbox() -> None:
    with pytest.raises(ValueError, match="not supported with agent.sandbox=container"):
        AgentBenchConfig.model_validate(
            {
                "dataset": {"name": "swebench_verified"},
                "agent": {"type": "dsh", "sandbox": "container", "plugins": ["./plugin.mjs"]},
                "backend": {"endpoint": "/v1/chat/completions"},
            }
        )


def test_cli_run_forwards_cwd_resolved_agent_plugin_into_run_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "bench.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "agent": {"type": "dsh", "profile": "single"},
                "backend": {"endpoint": "/v1/chat/completions"},
            }
        ),
        encoding="utf-8",
    )
    cwd_dir = tmp_path / "caller"
    cwd_dir.mkdir()
    plugin_file = cwd_dir / "custom.mjs"
    plugin_file.write_text("export default function activate() {}\n", encoding="utf-8")

    captured: list[AgentBenchConfig] = []

    async def fake_run_benchmark(config: AgentBenchConfig, **_kwargs: object) -> Path:
        captured.append(config)
        return tmp_path / "out"

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.run_benchmark", fake_run_benchmark)
    from agentinfer.agentbench.benchkit.cli import main as bench_main

    assert bench_main(["run", "--config", str(cfg_path), "--agent-plugin", "./custom.mjs"]) == 0
    assert len(captured) == 1
    assert [p.path for p in captured[0].agent.plugins] == [plugin_file.resolve()]

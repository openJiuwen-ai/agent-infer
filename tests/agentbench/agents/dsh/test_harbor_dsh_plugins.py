# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify Harbor DSH plugin ordering, fail-closed config verification, and pnpm provisioning."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import BaseModel

from agentinfer.agentbench.agents.contracts import AgentPluginSpec
from agentinfer.agentbench.agents.dsh.plugins import DshPluginError, serialize_plugin_specs
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready", timeout=30)


def _load_harbor_dsh_module(monkeypatch: pytest.MonkeyPatch):
    """Import ``harbor_dsh``, installing lightweight Harbor base stubs only when Harbor is absent."""

    try:
        return importlib.import_module("agentinfer.agentbench.benchkit.harbor_dsh")
    except ModuleNotFoundError as exc:
        if exc.name != "harbor" and not str(exc.name).startswith("harbor."):
            raise

    class _StubAgentOptions(BaseModel):
        pass

    class _StubBaseAgent:
        options_model: type[BaseModel] = _StubAgentOptions

        def __init__(
            self,
            logs_dir: Path,
            model_name: str | None = None,
            skip_model_parsing: bool = False,
            **kwargs: object,
        ) -> None:
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name
            self.skip_model_parsing = skip_model_parsing
            self.options = self.options_model(**kwargs)

    class _StubBaseEnvironment:
        pass

    class _StubAgentContext:
        metadata: dict[str, object]

        def __init__(self) -> None:
            self.metadata = {}

    harbor_pkg = types.ModuleType("harbor")
    agents_pkg = types.ModuleType("harbor.agents")
    agents_base = types.ModuleType("harbor.agents.base")
    agents_options = types.ModuleType("harbor.agents.options")
    envs_pkg = types.ModuleType("harbor.environments")
    envs_base = types.ModuleType("harbor.environments.base")
    models_pkg = types.ModuleType("harbor.models")
    models_agent_pkg = types.ModuleType("harbor.models.agent")
    models_context = types.ModuleType("harbor.models.agent.context")

    agents_base.BaseAgent = _StubBaseAgent  # type: ignore[attr-defined]
    agents_options.AgentOptions = _StubAgentOptions  # type: ignore[attr-defined]
    envs_base.BaseEnvironment = _StubBaseEnvironment  # type: ignore[attr-defined]
    models_context.AgentContext = _StubAgentContext  # type: ignore[attr-defined]

    stub_modules = {
        "harbor": harbor_pkg,
        "harbor.agents": agents_pkg,
        "harbor.agents.base": agents_base,
        "harbor.agents.options": agents_options,
        "harbor.environments": envs_pkg,
        "harbor.environments.base": envs_base,
        "harbor.models": models_pkg,
        "harbor.models.agent": models_agent_pkg,
        "harbor.models.agent.context": models_context,
    }
    for name, module in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "agentinfer.agentbench.benchkit.harbor_dsh", raising=False)
    loaded = importlib.import_module("agentinfer.agentbench.benchkit.harbor_dsh")
    monkeypatch.setitem(sys.modules, "agentinfer.agentbench.benchkit.harbor_dsh", loaded)
    return loaded


def _write_manifest(path: Path, specs: tuple[AgentPluginSpec, ...]) -> Path:
    path.write_text(json.dumps(serialize_plugin_specs(specs)), encoding="utf-8")
    return path


class _FakeHarborEnvironment:
    """Stateful fake Harbor container simulating file uploads, cordis.patch.yml, and DSH CLI."""

    def __init__(
        self,
        *,
        has_pnpm: bool = True,
        emit_effective_stdout: bool = True,
        drop_installed: bool = False,
        disable_installed: bool = False,
        dump_config_exit_code: int = 0,
        install_exit_code: int = 0,
        install_stderr_log: str = "",
        raw_effective_yaml: str | None = None,
        installed_rows: list[dict[str, object]] | None = None,
        run_exit_code: int = 0,
        remote_log_files: dict[str, str] | None = None,
        remote_home: str = "/tmp/agentbench-dsh-home",  # noqa: S108
    ) -> None:
        self.has_pnpm = has_pnpm
        self.emit_effective_stdout = emit_effective_stdout
        self.drop_installed = drop_installed
        self.disable_installed = disable_installed
        self.dump_config_exit_code = dump_config_exit_code
        self.install_exit_code = install_exit_code
        self.install_stderr_log = install_stderr_log
        self.raw_effective_yaml = raw_effective_yaml
        self.installed_rows = installed_rows
        self.run_exit_code = run_exit_code
        self.remote_log_files = dict(remote_log_files or {})
        self.remote_home = remote_home
        self.events: list[tuple[str, str]] = []
        self.uploaded_files: dict[str, bytes] = {}
        self.uploaded_dirs: dict[str, str] = {}
        self.uploaded_dir_entries: dict[str, list[str]] = {}
        self.final_run_effective_rows: list[dict[str, object]] = []

    async def upload_file(self, source: str | Path, destination: str) -> None:
        self.events.append(("upload_file", destination))
        source_path = Path(source)
        self.uploaded_files[destination] = source_path.read_bytes() if source_path.is_file() else b""

    async def upload_dir(self, source: str, destination: str) -> None:
        self.events.append(("upload_dir", destination))
        self.uploaded_dirs[destination] = source
        source_root = Path(source)
        if source_root.is_dir():
            self.uploaded_dir_entries[destination] = sorted(
                path.relative_to(source_root).as_posix() for path in source_root.rglob("*")
            )

    def _effective_rows(self) -> list[dict[str, object]]:
        cordis_key = f"{self.remote_home}/cordis.patch.yml"
        patch_key = f"{self.remote_home}/agentbench.patch.yml"
        rows: list[dict[str, object]] = []
        if cordis_key in self.uploaded_files:
            base = yaml.safe_load(self.uploaded_files[cordis_key].decode("utf-8")) or []
            if isinstance(base, list):
                rows.extend(dict(entry) for entry in base if isinstance(entry, dict))
        if patch_key in self.uploaded_files:
            ops = yaml.safe_load(self.uploaded_files[patch_key].decode("utf-8")) or []
            for op in ops:
                if isinstance(op, dict) and isinstance(op.get("insert"), list):
                    rows.extend(dict(entry) for entry in op["insert"] if isinstance(entry, dict))
        return rows

    def _handle_plugin_add(self, command: str) -> SimpleNamespace:
        if self.install_exit_code:
            if self.install_stderr_log:
                for token in command.split():
                    if token.endswith(".stderr.log"):
                        self.remote_log_files[token.strip("'\"")] = self.install_stderr_log
            return SimpleNamespace(return_code=self.install_exit_code, stdout="", stderr="")
        cordis_key = f"{self.remote_home}/cordis.patch.yml"
        existing = (
            yaml.safe_load(self.uploaded_files[cordis_key].decode("utf-8")) if cordis_key in self.uploaded_files else []
        )
        if not isinstance(existing, list):
            existing = []
        if not self.drop_installed:
            rows_to_add: list[dict[str, object]] = (
                [dict(entry) for entry in self.installed_rows]
                if self.installed_rows is not None
                else [{"id": "cordis-installed-linked", "name": "linked-plugin"}]
            )
            for row in rows_to_add:
                if self.disable_installed:
                    row["disabled"] = True
                existing.append(row)
        self.uploaded_files[cordis_key] = yaml.safe_dump(existing, sort_keys=False).encode("utf-8")
        return SimpleNamespace(return_code=0, stdout=f"installed via {command}\n", stderr="")

    async def exec(self, command: str, **_kwargs: object) -> SimpleNamespace:
        self.events.append(("exec", command))
        if command == "command -v pnpm >/dev/null 2>&1":
            return SimpleNamespace(return_code=0 if self.has_pnpm else 1, stdout="", stderr="")
        if command.endswith("node --version"):
            return SimpleNamespace(return_code=0, stdout="v24.0.0\n", stderr="")
        if command in {"dsh --version", "pnpm --version"}:
            return SimpleNamespace(return_code=0, stdout="1.0.0\n", stderr="")
        if command.endswith("/init-config.yaml") and command.startswith("cat "):
            return SimpleNamespace(return_code=0, stdout="- id: headless-runner\n", stderr="")
        if command.startswith(("tail -c ", "head -c ")):
            for remote_path, content in self.remote_log_files.items():
                if remote_path in command:
                    sliced = content[-4096:] if command.startswith("tail -c ") else content[:65536]
                    return SimpleNamespace(return_code=0, stdout=sliced, stderr="")
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        if command.startswith("dsh plugin --profile headless add "):
            return self._handle_plugin_add(command)
        if "--dump-config" in command and "--patch" in command:
            if self.dump_config_exit_code:
                return SimpleNamespace(return_code=self.dump_config_exit_code, stdout="", stderr="invalid config")
            rendered = (
                self.raw_effective_yaml
                if self.raw_effective_yaml is not None
                else yaml.safe_dump(self._effective_rows(), sort_keys=False)
            )
            stdout = rendered if (self.emit_effective_stdout and "&& cat " in command) else ""
            return SimpleNamespace(return_code=0, stdout=stdout, stderr="")
        if "--json <" in command:
            self.final_run_effective_rows = self._effective_rows()
            manifest = self.uploaded_files.get(f"{self.remote_home}/agentbench-required-plugins.json")
            if manifest and not self.run_exit_code:
                entries = json.loads(manifest)
                self.remote_log_files.setdefault(
                    "/logs/agent/agentbench-dsh/dsh-plugin-load.json",
                    json.dumps(
                        {"ok": True, "plugins": [{**row, "active": True, "actualName": row["name"]} for row in entries]}
                    ),
                )
            if self.run_exit_code:
                return SimpleNamespace(return_code=self.run_exit_code, stdout="", stderr="")
            return SimpleNamespace(return_code=0, stdout='{"type":"session","sessionId":"root"}\n', stderr="")
        return SimpleNamespace(return_code=0, stdout="", stderr="")


def _make_agent(
    harbor_dsh_mod,
    tmp_path: Path,
    *,
    plugins_config: Path | None = None,
    host_pnpm_executable: str | None = None,
):
    return harbor_dsh_mod.DshHarborAgent(
        logs_dir=tmp_path / "logs",
        model_name="test-model",
        skip_model_parsing=True,
        proxy_url="http://127.0.0.1:9999",
        task_session_id="trial-1",
        host_dsh_package=str(tmp_path / "dsh"),
        host_node_executable=str(tmp_path / "node"),
        plugins_config=str(plugins_config) if plugins_config is not None else None,
        host_pnpm_executable=host_pnpm_executable,
    )


def test_harbor_uploads_cordis_patch_before_plugin_add_and_preserves_installed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    linked_dir = tmp_path / "linked-src"
    linked_dir.mkdir()
    (linked_dir / "package.json").write_text(json.dumps({"name": "linked-plugin"}), encoding="utf-8")
    manifest = _write_manifest(
        tmp_path / "plugins.json",
        (AgentPluginSpec(id="linked-tool", install=f"link:{linked_dir}"),),
    )

    agent = _make_agent(harbor_dsh, tmp_path, plugins_config=manifest)
    env = _FakeHarborEnvironment(has_pnpm=True, emit_effective_stdout=True)
    context = SimpleNamespace(metadata={})

    asyncio.run(agent.run("Solve task.", env, context))

    cordis_idx = env.events.index(("upload_file", f"{env.remote_home}/cordis.patch.yml"))
    add_idx = next(
        idx
        for idx, (kind, target) in enumerate(env.events)
        if kind == "exec" and target.startswith("dsh plugin --profile headless add ")
    )
    patch_idx = env.events.index(("upload_file", f"{env.remote_home}/agentbench.patch.yml"))
    assert cordis_idx < add_idx < patch_idx
    assert any(row.get("name") == "linked-plugin" for row in env.final_run_effective_rows)
    assert context.metadata["plugins"] == ["linked-tool"]


def test_harbor_effective_config_verification_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    plugin_file = tmp_path / "tool.mjs"
    plugin_file.write_text("export function apply() {}\n", encoding="utf-8")
    manifest = _write_manifest(tmp_path / "plugins.json", (AgentPluginSpec(id="my-tool", path=plugin_file),))

    # Missing host effective-config file AND empty stdout must fail closed (never skip verification).
    agent_empty = _make_agent(harbor_dsh, tmp_path / "case-empty", plugins_config=manifest)
    env_empty = _FakeHarborEnvironment(emit_effective_stdout=False)
    with pytest.raises(DshPluginError, match="effective config output is unavailable"):
        asyncio.run(agent_empty.run("Solve task.", env_empty, SimpleNamespace(metadata={})))

    # Missing host file with valid container stdout verifies and succeeds.
    agent_stdout = _make_agent(harbor_dsh, tmp_path / "case-stdout", plugins_config=manifest)
    env_stdout = _FakeHarborEnvironment(emit_effective_stdout=True)
    asyncio.run(agent_stdout.run("Solve task.", env_stdout, SimpleNamespace(metadata={})))

    # Install-only plugin omitted from effective config stdout fails closed even when host file is absent.
    linked_dir = tmp_path / "linked-drop"
    linked_dir.mkdir()
    (linked_dir / "package.json").write_text(json.dumps({"name": "linked-plugin"}), encoding="utf-8")
    install_manifest = _write_manifest(
        tmp_path / "install-plugins.json",
        (AgentPluginSpec(id="linked-tool", install=f"link:{linked_dir}"),),
    )
    agent_drop = _make_agent(harbor_dsh, tmp_path / "case-drop", plugins_config=install_manifest)
    env_drop = _FakeHarborEnvironment(has_pnpm=True, emit_effective_stdout=True, drop_installed=True)
    with pytest.raises(DshPluginError, match="missing from effective config"):
        asyncio.run(agent_drop.run("Solve task.", env_drop, SimpleNamespace(metadata={})))

    # Install-only plugin marked disabled in effective config stdout fails closed.
    agent_disabled = _make_agent(harbor_dsh, tmp_path / "case-disabled", plugins_config=install_manifest)
    env_disabled = _FakeHarborEnvironment(has_pnpm=True, emit_effective_stdout=True, disable_installed=True)
    with pytest.raises(DshPluginError, match="disabled in effective config"):
        asyncio.run(agent_disabled.run("Solve task.", env_disabled, SimpleNamespace(metadata={})))

    # Fallback to host file still verifies and fails closed when stdout is empty.
    agent_fallback = _make_agent(harbor_dsh, tmp_path / "case-fallback", plugins_config=manifest)
    host_effective = agent_fallback.logs_dir / "agentbench-dsh" / "effective-config.yaml"
    host_effective.parent.mkdir(parents=True, exist_ok=True)
    host_effective.write_text(yaml.safe_dump([{"id": "agentbench-bridge"}]), encoding="utf-8")
    env_fallback = _FakeHarborEnvironment(emit_effective_stdout=False)
    with pytest.raises(DshPluginError, match="missing from effective config"):
        asyncio.run(agent_fallback.run("Solve task.", env_fallback, SimpleNamespace(metadata={})))

    # Non-zero exit from --dump-config propagates without being masked.
    agent_fail = _make_agent(harbor_dsh, tmp_path / "case-fail", plugins_config=manifest)
    env_fail = _FakeHarborEnvironment(dump_config_exit_code=2)
    with pytest.raises(RuntimeError, match="DSH profile configuration failed"):
        asyncio.run(agent_fail.run("Solve task.", env_fail, SimpleNamespace(metadata={})))


def test_harbor_setup_provisions_standalone_and_node_package_pnpm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    install_manifest = _write_manifest(
        tmp_path / "install-plugins.json",
        (AgentPluginSpec(id="remote-tool", install="github:owner/repo#v1"),),
    )

    # 1) Standalone binary pnpm
    standalone_dir = tmp_path / "standalone-bin"
    standalone_dir.mkdir()
    standalone_pnpm = standalone_dir / "pnpm"
    standalone_pnpm.write_bytes(b"\x7fELF\x02\x01\x01\x00standalone-pnpm")
    standalone_pnpm.chmod(0o755)

    monkeypatch.setenv("PATH", str(standalone_dir))
    monkeypatch.delenv("DSH_PNPM_EXECUTABLE", raising=False)
    agent_bin = _make_agent(harbor_dsh, tmp_path / "bin-case", plugins_config=install_manifest)
    env_bin = _FakeHarborEnvironment()
    asyncio.run(agent_bin.setup(env_bin))
    assert "/opt/agentbench-pnpm/bin/pnpm" in env_bin.uploaded_files
    assert any(
        "ln -sfn /opt/agentbench-pnpm/bin/pnpm /usr/local/bin/pnpm" in cmd
        for kind, cmd in env_bin.events
        if kind == "exec"
    )
    assert ("exec", "pnpm --version") in env_bin.events

    # 2) Node-based pnpm package (npm install -g pnpm layout with symlinked bin/pnpm.cjs)
    npm_prefix = tmp_path / "npm-prefix"
    pnpm_pkg = npm_prefix / "lib" / "node_modules" / "pnpm"
    (pnpm_pkg / "bin").mkdir(parents=True)
    (pnpm_pkg / "dist").mkdir(parents=True)
    (pnpm_pkg / "package.json").write_text(
        json.dumps({"name": "pnpm", "version": "10.33.2", "bin": {"pnpm": "bin/pnpm.cjs"}}),
        encoding="utf-8",
    )
    (pnpm_pkg / "bin" / "pnpm.cjs").write_text(
        "#!/host/specific/node\nrequire('../dist/pnpm.cjs');\n", encoding="utf-8"
    )
    (pnpm_pkg / "bin" / "pnpm.cjs").chmod(0o755)
    (pnpm_pkg / "dist" / "pnpm.cjs").write_text("console.log('10.33.2');\n", encoding="utf-8")
    (npm_prefix / "bin").mkdir(parents=True)
    symlink_pnpm = npm_prefix / "bin" / "pnpm"
    symlink_pnpm.symlink_to("../lib/node_modules/pnpm/bin/pnpm.cjs")

    monkeypatch.setenv("PATH", str(npm_prefix / "bin"))
    agent_pkg = _make_agent(harbor_dsh, tmp_path / "pkg-case", plugins_config=install_manifest)
    env_pkg = _FakeHarborEnvironment()
    asyncio.run(agent_pkg.setup(env_pkg))
    assert env_pkg.uploaded_dirs["/opt/agentbench-pnpm"] == str(pnpm_pkg.resolve())
    wrapper_text = env_pkg.uploaded_files["/usr/local/bin/pnpm"].decode("utf-8")
    assert "exec /opt/agentbench-node/bin/node /opt/agentbench-pnpm/bin/pnpm.cjs" in wrapper_text
    assert str(tmp_path) not in wrapper_text
    assert ("exec", "pnpm --version") in env_pkg.events

    # 3) No plugins configured: setup does not upload pnpm or execute pnpm --version.
    agent_plain = _make_agent(harbor_dsh, tmp_path / "plain-case", plugins_config=None)
    env_plain = _FakeHarborEnvironment()
    asyncio.run(agent_plain.setup(env_plain))
    assert "/opt/agentbench-pnpm" not in env_plain.uploaded_dirs
    assert "/usr/local/bin/pnpm" not in env_plain.uploaded_files
    assert ("exec", "pnpm --version") not in env_plain.events


def test_harbor_install_remote_plugin_fails_fast_when_pnpm_missing_in_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    install_manifest = _write_manifest(
        tmp_path / "install-plugins.json",
        (AgentPluginSpec(id="remote-tool", install="github:owner/repo#v1"),),
    )
    agent = _make_agent(harbor_dsh, tmp_path / "missing-pnpm", plugins_config=install_manifest)
    env = _FakeHarborEnvironment(has_pnpm=False)

    with pytest.raises(DshPluginError, match="pnpm"):
        asyncio.run(agent.run("Solve task.", env, SimpleNamespace(metadata={})))
    assert all(
        not (kind == "exec" and cmd.startswith("dsh plugin --profile headless add ")) for kind, cmd in env.events
    )


def test_harbor_reads_real_dsh_dump_config_with_js_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    plugin_file = tmp_path / "my-tool.mjs"
    plugin_file.write_text("export function apply() {}\n", encoding="utf-8")
    manifest = _write_manifest(tmp_path / "plugins.json", (AgentPluginSpec(id="my-tool", path=plugin_file),))

    # Realistic DSH 0.2.1-rc.2 --profile headless --dump-config output containing !!js tags.
    real_dsh_yaml = """\
# == @deepseek-ai/dsh-base
- id: tool-plugin-manager
  name: '@deepseek-ai/dsh-plugin-manager/tools'
  disabled: true
- id: plugin-manager
  name: '@deepseek-ai/dsh-plugin-manager'
  disabled: !!js '!ctx.get(''profileContext'')'
- id: headless-runner
  name: '@deepseek-ai/dsh-headless'
  config:
    sessionId: !!js ctx.headlessStartup.sessionId
    json: !!js ctx.headlessStartup.json
- id: agentbench-bridge
  name: /tmp/agentbench-dsh-home/agentbench-bridge.mjs
- id: my-tool
  name: /tmp/agentbench-dsh-home/plugins/my-tool/my-tool.mjs
"""
    agent = _make_agent(harbor_dsh, tmp_path / "js-tag-case", plugins_config=manifest)
    env = _FakeHarborEnvironment(emit_effective_stdout=True, raw_effective_yaml=real_dsh_yaml)
    context = SimpleNamespace(metadata={})

    asyncio.run(agent.run("Solve task.", env, context))
    assert context.metadata["plugins"] == ["my-tool"]
    required_manifest = json.loads(
        env.uploaded_files[f"{env.remote_home}/agentbench-required-plugins.json"].decode("utf-8")
    )
    assert required_manifest == [
        {
            "pluginId": "my-tool",
            "id": "my-tool",
            "name": "/tmp/agentbench-dsh-home/plugins/my-tool/my-tool.mjs",
            "conditionalDisabled": False,
            "hasExplicitId": True,
        }
    ]


def test_harbor_directory_uploads_exclude_git_metadata_for_path_and_link_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    path_plugin_dir = tmp_path / "local-repo-plugin"
    (path_plugin_dir / ".git").mkdir(parents=True)
    (path_plugin_dir / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n", encoding="utf-8")
    (path_plugin_dir / "index.mjs").write_text("export function apply() {}\n", encoding="utf-8")
    (path_plugin_dir / "helper.mjs").write_text("export const x = 1\n", encoding="utf-8")

    link_bundle_dir = tmp_path / "linked-repo-bundle"
    (link_bundle_dir / ".git").mkdir(parents=True)
    (link_bundle_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (link_bundle_dir / "package.json").write_text(
        json.dumps(
            {
                "name": "review-dsh-tools",
                "dsh": {"bundle": {"patch": "./cordis.patch.yml"}},
            }
        ),
        encoding="utf-8",
    )
    (link_bundle_dir / "cordis.patch.yml").write_text(
        "- insert:\n    - id: task-counter\n      name: review-dsh-tools/counter\n",
        encoding="utf-8",
    )
    (link_bundle_dir / "counter.mjs").write_text("export function apply() {}\n", encoding="utf-8")

    manifest = _write_manifest(
        tmp_path / "git-plugins.json",
        (
            AgentPluginSpec(id="repo-path", path=path_plugin_dir),
            AgentPluginSpec(id="repo-link", install=f"link:{link_bundle_dir}"),
        ),
    )
    agent = _make_agent(harbor_dsh, tmp_path / "git-case", plugins_config=manifest)
    env = _FakeHarborEnvironment(
        has_pnpm=True,
        emit_effective_stdout=True,
        installed_rows=[{"id": "task-counter", "name": "review-dsh-tools/counter"}],
    )
    asyncio.run(agent.run("Solve task.", env, SimpleNamespace(metadata={})))

    path_entries = env.uploaded_dir_entries[f"{env.remote_home}/plugins/repo-path"]
    assert "index.mjs" in path_entries
    assert "helper.mjs" in path_entries
    assert not any(entry == ".git" or entry.startswith(".git/") for entry in path_entries)

    link_entries = env.uploaded_dir_entries[f"{env.remote_home}/plugins/repo-link"]
    assert "package.json" in link_entries
    assert "cordis.patch.yml" in link_entries
    assert "counter.mjs" in link_entries
    assert not any(entry == ".git" or entry.startswith(".git/") for entry in link_entries)


def test_harbor_install_failure_retains_log_path_and_stderr_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    manifest = _write_manifest(
        tmp_path / "fail-install.json",
        (AgentPluginSpec(id="broken-pkg", install="github:owner/repo#badref"),),
    )

    # Case 1: stderr log only exists inside the container (fetched via tail fallback).
    agent_remote = _make_agent(harbor_dsh, tmp_path / "fail-remote", plugins_config=manifest)
    env_remote = _FakeHarborEnvironment(
        has_pnpm=True,
        install_exit_code=1,
        install_stderr_log="ERR_PNPM_FETCH_404 GET https://registry.example/badref: Not Found - 404\n",
    )
    with pytest.raises(DshPluginError) as exc_remote:
        asyncio.run(agent_remote.run("Solve task.", env_remote, SimpleNamespace(metadata={})))
    msg_remote = str(exc_remote.value)
    assert "/logs/agent/agentbench-dsh/plugin-install-0-broken-pkg.stderr.log" in msg_remote
    assert "ERR_PNPM_FETCH_404" in msg_remote

    # Case 2: stderr log mirrored under host logs_dir.
    agent_host = _make_agent(harbor_dsh, tmp_path / "fail-host", plugins_config=manifest)
    host_log = agent_host.logs_dir / "agentbench-dsh" / "plugin-install-0-broken-pkg.stderr.log"
    host_log.parent.mkdir(parents=True, exist_ok=True)
    host_log.write_text("ERR_PNPM_NO_MATCHING_VERSION No matching version found\n", encoding="utf-8")
    env_host = _FakeHarborEnvironment(has_pnpm=True, install_exit_code=1)
    with pytest.raises(DshPluginError) as exc_host:
        asyncio.run(agent_host.run("Solve task.", env_host, SimpleNamespace(metadata={})))
    msg_host = str(exc_host.value)
    assert "plugin-install-0-broken-pkg.stderr.log" in msg_host
    assert "ERR_PNPM_NO_MATCHING_VERSION" in msg_host


def test_harbor_surfaces_plugin_load_failure_from_bridge_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harbor_dsh = _load_harbor_dsh_module(monkeypatch)
    manifest = _write_manifest(
        tmp_path / "missing-pkg.json",
        (AgentPluginSpec(id="missing-pkg", package="@nonexistent/dsh-missing-plugin"),),
    )
    agent = _make_agent(harbor_dsh, tmp_path / "missing-pkg-case", plugins_config=manifest)
    env = _FakeHarborEnvironment(
        run_exit_code=1,
        remote_log_files={
            "/logs/agent/agentbench-dsh/stderr.log": "ERR_MODULE_NOT_FOUND: Cannot find package '@nonexistent/dsh-missing-plugin'\n",
            "/logs/agent/agentbench-dsh/dsh-plugin-load.json": json.dumps(
                {
                    "ok": False,
                    "error": "agentbench-bridge: required DSH plugin(s) failed to load: missing-pkg (@nonexistent/dsh-missing-plugin, state=null)",
                    "plugins": [{"id": f"filler-{i}", "active": True, "note": "x" * 100} for i in range(45)],
                }
            ),
        },
    )
    with pytest.raises(DshPluginError) as exc_info:
        asyncio.run(agent.run("Solve task.", env, SimpleNamespace(metadata={})))
    assert "failed to load: missing-pkg" in str(exc_info.value)
    assert "ERR_MODULE_NOT_FOUND" in str(exc_info.value)
    assert any(
        kind == "exec" and cmd.startswith("head -c 65536 ") and "dsh-plugin-load.json" in cmd
        for kind, cmd in env.events
    )


@pytest.mark.parametrize("report", ["", "{", '{"ok":false}', '{"ok":true,"plugins":[]}'])
def test_harbor_rejects_unconfirmed_plugins_on_zero_exit(tmp_path, monkeypatch, report):
    module = _load_harbor_dsh_module(monkeypatch)
    manifest = _write_manifest(tmp_path / "plugins.json", (AgentPluginSpec(id="demo", package="demo"),))
    agent = _make_agent(module, tmp_path, plugins_config=manifest)
    env = _FakeHarborEnvironment(remote_log_files={"/logs/agent/agentbench-dsh/dsh-plugin-load.json": report})
    with pytest.raises(DshPluginError, match="confirm|load report|activate"):
        asyncio.run(agent.run("Task", env, SimpleNamespace(metadata={})))
    assert env.final_run_effective_rows


def test_harbor_rejects_builtin_id_before_launch(tmp_path, monkeypatch):
    module = _load_harbor_dsh_module(monkeypatch)
    manifest = _write_manifest(tmp_path / "plugins.json", (AgentPluginSpec(id="headless-runner", package="demo"),))
    agent = _make_agent(module, tmp_path, plugins_config=manifest)
    env = _FakeHarborEnvironment()
    with pytest.raises(DshPluginError, match="already exists"):
        asyncio.run(agent.run("Task", env, SimpleNamespace(metadata={})))
    assert not env.final_run_effective_rows

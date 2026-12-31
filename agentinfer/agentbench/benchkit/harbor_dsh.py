# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Harbor agent adapter that runs DSH inside the Terminal-Bench task container."""

import json
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field

from ..agents.contracts import AgentPluginSpec
from ..agents.dsh.bridge import AGENTBENCH_BRIDGE
from ..agents.dsh.instance import DEFAULT_CONTEXT_WINDOW, DEFAULT_MAX_TOKENS, build_dsh_settings
from ..agents.dsh.plugins import (
    DshPluginError,
    ProvisionedPlugin,
    ResolvedPluginEntry,
    build_plugins_patch,
    check_profile_plugin_ids,
    find_host_pnpm,
    load_plugin_specs,
    parse_effective_config_yaml,
    parse_local_install_target,
    resolve_install_bundle_entries,
    resolve_install_package_name,
    resolve_local_plugin_source,
    stage_local_plugin_copy,
    verify_effective_config_plugins,
    verify_plugin_load_payload,
)
from ..agents.dsh.profiles import get_profile
from ..agents.dsh.runtime import DSH_NODE_VERSION_RANGE, DSH_VERSION, node_version_supported

_REMOTE_HOME = "/tmp/agentbench-dsh-home"
_REMOTE_LOGS = "/logs/agent/agentbench-dsh"
_REMOTE_PNPM_ROOT = "/opt/agentbench-pnpm"
_NODE_SCRIPT_EXTENSIONS = frozenset({".cjs", ".mjs", ".js"})
_PNPM_PACKAGE_SUBDIRS = frozenset({"bin", "dist", "lib"})


@dataclass(frozen=True)
class _HostPnpmPayload:
    kind: Literal["binary", "node_script", "node_package"]
    source: Path
    entry_relpath: Path


def _is_node_entrypoint(path: Path) -> bool:
    if path.suffix.lower() in _NODE_SCRIPT_EXTENSIONS:
        return True
    try:
        with path.open("rb") as handle:
            first_line = handle.readline(256)
    except OSError:
        return False
    return first_line.startswith(b"#!") and b"node" in first_line.lower()


def _is_pnpm_package_dir(directory: Path) -> bool:
    manifest_path = directory / "package.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    name = str(manifest.get("name", "")).lower()
    bins = manifest.get("bin")
    return "pnpm" in name or (isinstance(bins, dict) and "pnpm" in bins)


def _classify_host_pnpm(pnpm_path: Path) -> _HostPnpmPayload:
    resolved = pnpm_path.resolve()
    if not _is_node_entrypoint(resolved):
        return _HostPnpmPayload(kind="binary", source=resolved, entry_relpath=Path("bin/pnpm"))
    candidate_roots = [resolved.parent]
    if resolved.parent.name in _PNPM_PACKAGE_SUBDIRS:
        candidate_roots.append(resolved.parent.parent)
    for root in candidate_roots:
        if _is_pnpm_package_dir(root):
            return _HostPnpmPayload(kind="node_package", source=root, entry_relpath=resolved.relative_to(root))
    return _HostPnpmPayload(kind="node_script", source=resolved, entry_relpath=Path("bin") / resolved.name)


class DshHarborOptions(AgentOptions):
    profile: str = "single"
    proxy_url: str
    task_session_id: str
    host_dsh_package: str
    host_node_executable: str
    context_window: int = Field(default=DEFAULT_CONTEXT_WINDOW, ge=1)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1)
    version: str = Field(default=DSH_VERSION)
    plugins_config: str | None = None
    host_pnpm_executable: str | None = None


class DshHarborAgent(BaseAgent):
    """Use Harbor's task container for both DSH tools and the official verifier."""

    DEFAULT_SETUP_TIMEOUT_SEC = 1200.0
    options_model = DshHarborOptions

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.profile = get_profile(self.options.profile)
        self.proxy_url = self.options.proxy_url.rstrip("/")

    @staticmethod
    def name() -> str:
        return "agentbench-dsh"

    def version(self) -> str:
        return self.options.version

    def _has_install_plugins(self) -> bool:
        if not self.options.plugins_config:
            return False
        specs = load_plugin_specs(Path(self.options.plugins_config))
        return any(spec.install is not None for spec in specs)

    def _resolve_host_pnpm_payload(self) -> _HostPnpmPayload | None:
        if self.options.host_pnpm_executable is None and not self._has_install_plugins():
            return None
        found = find_host_pnpm(
            explicit=self.options.host_pnpm_executable,
            node_executable=self.options.host_node_executable,
            dsh_package=self.options.host_dsh_package,
        )
        return _classify_host_pnpm(found) if found is not None else None

    async def _provision_host_pnpm(self, environment: BaseEnvironment, payload: _HostPnpmPayload) -> str:
        if payload.kind == "binary":
            remote_binary = f"{_REMOTE_PNPM_ROOT}/bin/pnpm"
            await environment.upload_file(payload.source, remote_binary)
            return f"chmod 755 {remote_binary}; ln -sfn {remote_binary} /usr/local/bin/pnpm; "
        remote_entry = f"{_REMOTE_PNPM_ROOT}/{payload.entry_relpath.as_posix()}"
        if payload.kind == "node_package":
            await environment.upload_dir(str(payload.source), _REMOTE_PNPM_ROOT)
        else:
            await environment.upload_file(payload.source, remote_entry)
        wrapper = self.logs_dir / "pnpm-wrapper.sh"
        wrapper.parent.mkdir(parents=True, exist_ok=True)
        wrapper.write_text(
            f'#!/bin/sh\nexec /opt/agentbench-node/bin/node {shlex.quote(remote_entry)} "$@"\n',
            encoding="utf-8",
        )
        await environment.upload_file(wrapper, "/usr/local/bin/pnpm")
        return "chmod 755 /usr/local/bin/pnpm; "

    async def setup(self, environment: BaseEnvironment) -> None:
        """Copy the pinned host DSH, Node, and optional pnpm runtime into the task image."""

        pnpm_payload = self._resolve_host_pnpm_payload()
        dirs = "/opt/agentbench-dsh /opt/agentbench-node/bin /usr/local/bin"
        if pnpm_payload is not None:
            dirs += f" {_REMOTE_PNPM_ROOT}" if pnpm_payload.kind == "node_package" else f" {_REMOTE_PNPM_ROOT}/bin"
        prepared = await environment.exec(f"mkdir -p {dirs}", timeout_sec=30, user="root")
        if prepared.return_code:
            raise RuntimeError(f"DSH setup failed: {prepared.stderr or prepared.stdout}")
        await environment.upload_dir(self.options.host_dsh_package, "/opt/agentbench-dsh")
        await environment.upload_file(self.options.host_node_executable, "/opt/agentbench-node/bin/node")
        pnpm_setup_cmd = await self._provision_host_pnpm(environment, pnpm_payload) if pnpm_payload is not None else ""
        command = (
            "set -eu; "
            "chmod 755 /opt/agentbench-node/bin/node; "
            "ln -sfn /opt/agentbench-node/bin/node /usr/local/bin/node; "
            "ln -sfn /opt/agentbench-dsh/lib/bin.js /usr/local/bin/dsh; "
            f"{pnpm_setup_cmd}"
            "node --version"
        )
        await self._verify_container_runtime(environment, command, verify_pnpm=pnpm_payload is not None)

    async def _verify_container_runtime(
        self, environment: BaseEnvironment, node_setup_command: str, *, verify_pnpm: bool
    ) -> None:
        node_check = await environment.exec(node_setup_command, timeout_sec=60, user="root")
        if node_check.return_code:
            raise RuntimeError(f"DSH setup failed: {node_check.stderr or node_check.stdout}")
        node_version = node_check.stdout.strip()
        if not node_version_supported(node_version):
            raise RuntimeError(f"DSH requires Node.js {DSH_NODE_VERSION_RANGE}; found {node_version} in the container")
        dsh_check = await environment.exec("dsh --version", timeout_sec=60, user="root")
        if dsh_check.return_code:
            raise RuntimeError(f"DSH setup failed: {dsh_check.stderr or dsh_check.stdout}")
        if verify_pnpm:
            pnpm_check = await environment.exec("pnpm --version", timeout_sec=60, user="root")
            if pnpm_check.return_code:
                raise RuntimeError(f"DSH pnpm setup failed: {pnpm_check.stderr or pnpm_check.stdout}")

    async def _upload_text(self, environment: BaseEnvironment, name: str, content: str) -> None:
        source = self.logs_dir / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(content, encoding="utf-8")
        await environment.upload_file(source, f"{_REMOTE_HOME}/{name}")

    async def _ensure_remote_dir(self, environment: BaseEnvironment, path: str, label: str) -> None:
        created = await environment.exec(f"mkdir -p {shlex.quote(path)}", timeout_sec=30)
        if created.return_code:
            raise RuntimeError(f"DSH plugin directory setup failed for {label}: {created.stderr or created.stdout}")

    async def _upload_staged_plugin_dir(
        self,
        environment: BaseEnvironment,
        source_dir: Path,
        plugin_id: str,
        remote_plugin_dir: str,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix=f"agentbench-dsh-plugin-{plugin_id}-") as tmp_dir:
            staged = stage_local_plugin_copy(Path(tmp_dir), plugin_id, source_dir, is_dir=True)
            await environment.upload_dir(str(staged), remote_plugin_dir)

    async def _read_remote_log_tail(
        self,
        environment: BaseEnvironment,
        env: dict[str, str],
        log_name: str,
        remote_path: str,
    ) -> str:
        host_log = self.logs_dir / "agentbench-dsh" / log_name
        if host_log.is_file():
            try:
                content = host_log.read_bytes()[-4096:].decode(errors="replace").strip()
                if content:
                    return content
            except OSError:
                pass
        tailed = await environment.exec(
            f"tail -c 4096 {shlex.quote(remote_path)} 2>/dev/null || true", env=env, timeout_sec=15
        )
        return (tailed.stdout or "").strip() if tailed.return_code == 0 else ""

    async def _read_remote_config(self, environment: BaseEnvironment, env: dict[str, str], name: str) -> str:
        result = await environment.exec(f"cat {_REMOTE_LOGS}/{name}", env=env, timeout_sec=15)
        if result.return_code:
            raise DshPluginError("Cannot read DSH initial profile")
        return result.stdout or ""

    async def _read_remote_json_file(
        self,
        environment: BaseEnvironment,
        env: dict[str, str],
        log_name: str,
        remote_path: str,
    ) -> str:
        host_log = self.logs_dir / "agentbench-dsh" / log_name
        if host_log.is_file():
            try:
                content = host_log.read_bytes()[:65536].decode(errors="replace").strip()
                if content:
                    return content
            except OSError:
                pass
        fetched = await environment.exec(
            f"head -c 65536 {shlex.quote(remote_path)} 2>/dev/null || true", env=env, timeout_sec=15
        )
        return (fetched.stdout or "").strip() if fetched.return_code == 0 else ""

    async def _stage_local_path_plugin(
        self, environment: BaseEnvironment, spec: AgentPluginSpec, remote_plugin_dir: str
    ) -> ProvisionedPlugin:
        source_root, rel_entry, is_dir = resolve_local_plugin_source(spec)
        if is_dir:
            await self._upload_staged_plugin_dir(environment, source_root, spec.id, remote_plugin_dir)
            remote_entry = f"{remote_plugin_dir}/{rel_entry.as_posix()}"
        else:
            await self._ensure_remote_dir(environment, remote_plugin_dir, repr(spec.id))
            remote_entry = f"{remote_plugin_dir}/{rel_entry.name}"
            await environment.upload_file(source_root, remote_entry)
        return ProvisionedPlugin(
            id=spec.id,
            mode="local_dir" if is_dir else "local_file",
            source=str(source_root),
            mount_name=remote_entry,
            config=dict(spec.config),
        )

    async def _require_remote_pnpm(
        self, environment: BaseEnvironment, env: dict[str, str], spec: AgentPluginSpec
    ) -> None:
        checked = await environment.exec("command -v pnpm >/dev/null 2>&1", env=env, timeout_sec=30)
        if checked.return_code:
            raise DshPluginError(
                f"DSH plugin {spec.id!r} ({spec.install}) requires 'pnpm' on PATH inside the Harbor container; "
                "install pnpm on the host for automatic setup provisioning or include pnpm in the task image"
            )

    async def _install_remote_plugin(
        self,
        environment: BaseEnvironment,
        env: dict[str, str],
        spec: AgentPluginSpec,
        index: int,
        remote_plugin_dir: str,
    ) -> str:
        install_spec = spec.install
        if install_spec is None:
            raise DshPluginError(f"DSH plugin {spec.id!r} is missing an install specifier")
        await self._require_remote_pnpm(environment, env, spec)
        local = parse_local_install_target(install_spec)
        if local is not None:
            scheme, target = local
            resolved_target = target.expanduser().resolve()
            if resolved_target.is_dir():
                await self._upload_staged_plugin_dir(environment, resolved_target, spec.id, remote_plugin_dir)
                install_spec = f"{scheme}{remote_plugin_dir}"
            else:
                await self._ensure_remote_dir(environment, remote_plugin_dir, repr(spec.id))
                remote_file = f"{remote_plugin_dir}/{resolved_target.name}"
                await environment.upload_file(resolved_target, remote_file)
                install_spec = f"{scheme}{remote_file}"
        stdout_name = f"plugin-install-{index}-{spec.id}.stdout.log"
        stderr_name = f"plugin-install-{index}-{spec.id}.stderr.log"
        remote_stdout = f"{_REMOTE_LOGS}/{stdout_name}"
        remote_stderr = f"{_REMOTE_LOGS}/{stderr_name}"
        install_cmd = (
            f"dsh plugin --profile headless add {shlex.quote(install_spec)}"
            f" > {shlex.quote(remote_stdout)}"
            f" 2> {shlex.quote(remote_stderr)}"
        )
        installed = await environment.exec(install_cmd, env=env, timeout_sec=180)
        if installed.return_code:
            detail = (
                await self._read_remote_log_tail(environment, env, stderr_name, remote_stderr)
                or await self._read_remote_log_tail(environment, env, stdout_name, remote_stdout)
                or (installed.stderr or installed.stdout or "").strip()
            )
            message = (
                f"DSH plugin install failed for {spec.id!r} ({install_spec}) "
                f"(exit {installed.return_code}; logs: {remote_stderr})"
            )
            raise DshPluginError(f"{message}\n{detail}" if detail else message)
        return install_spec

    async def _provision_single_plugin(
        self,
        environment: BaseEnvironment,
        env: dict[str, str],
        spec: AgentPluginSpec,
        index: int,
    ) -> ProvisionedPlugin:
        remote_plugin_dir = f"{_REMOTE_HOME}/plugins/{spec.id}"
        if spec.path is not None:
            return await self._stage_local_path_plugin(environment, spec, remote_plugin_dir)
        package_name = resolve_install_package_name(spec.install) if spec.install is not None else None
        declared_entries = resolve_install_bundle_entries(spec.install) if spec.install is not None else ()
        effective_install = (
            await self._install_remote_plugin(environment, env, spec, index, remote_plugin_dir)
            if spec.install is not None
            else None
        )
        if spec.package is not None:
            return ProvisionedPlugin(
                id=spec.id,
                mode="install_package" if effective_install is not None else "package",
                source=spec.install or spec.package,
                mount_name=spec.package,
                install_spec=effective_install,
                config=dict(spec.config),
                package_name=package_name,
                declared_entries=declared_entries,
            )
        if effective_install is not None:
            return ProvisionedPlugin(
                id=spec.id,
                mode="install",
                source=spec.install or effective_install,
                install_spec=effective_install,
                config=dict(spec.config),
                package_name=package_name,
                declared_entries=declared_entries,
            )
        raise DshPluginError(f"DSH plugin {spec.id!r} has neither package nor install specifier")

    async def _provision_plugins(
        self, environment: BaseEnvironment, env: dict[str, str]
    ) -> tuple[ProvisionedPlugin, ...]:
        """Stage and install configured DSH plugins inside the task container's DSH_HOME."""

        if not self.options.plugins_config:
            return ()
        specs = load_plugin_specs(Path(self.options.plugins_config))
        if not specs:
            return ()
        baseline = await self._read_remote_config(environment, env, "init-config.yaml")
        check_profile_plugin_ids(baseline, specs)
        await self._ensure_remote_dir(environment, f"{_REMOTE_HOME}/plugins", "plugins root")
        provisioned = [
            await self._provision_single_plugin(environment, env, spec, index) for index, spec in enumerate(specs)
        ]
        return tuple(provisioned)

    def _build_policy_patch(self, remote_url: str, provisioned_plugins: tuple[ProvisionedPlugin, ...]) -> str:
        plugin_guard_config = ""
        if provisioned_plugins:
            plugin_guard_config = (
                f"        requiredPluginsPath: {_REMOTE_HOME}/agentbench-required-plugins.json\n"
                f"        pluginStatusPath: {_REMOTE_LOGS}/dsh-plugin-load.json\n"
            )
        bridge_patch = (
            "\n- insert:\n"
            "    - id: agentbench-bridge\n"
            f"      name: {_REMOTE_HOME}/agentbench-bridge.mjs\n"
            "      config:\n"
            f"        enforcePlanMode: {str(self.profile.enforce_plan_mode).lower()}\n"
            f"        apiBaseURL: {remote_url!r}\n"
            f"        lineagePath: {_REMOTE_LOGS}/dsh-lineage.json\n"
            f"{plugin_guard_config}"
        )
        plugins_patch = build_plugins_patch(provisioned_plugins)
        return "- id: session-title-llm\n  disabled: true\n" + self.profile.policy_patch + bridge_patch + plugins_patch

    def _build_prompt(self, instruction: str) -> str:
        if self.profile.enforce_plan_mode:
            prefix = (
                "You are the lead agent solving this Terminal-Bench task. "
                "Your first tool call must be subagent; delegate focused exploration before inspecting files yourself. "
                "Each subagent is read-only: ask it to inspect the task environment and return concise findings. "
                "Wait for its report, then call exit_plan_mode with your implementation plan. "
                "Implement the task yourself after planning. Do not ask the user questions.\n\n"
            )
        else:
            prefix = (
                "You are an agent solving this Terminal-Bench task. Work directly in the task environment. "
                "Do not create subagents or ask the user questions.\n\n"
            )
        return prefix + instruction + "\n"

    def _verify_effective_config(
        self, checked_stdout: str, provisioned_plugins: tuple[ProvisionedPlugin, ...]
    ) -> tuple[ResolvedPluginEntry, ...]:
        if not provisioned_plugins:
            return ()
        raw_config = checked_stdout
        if not raw_config.strip():
            effective_config_path = self.logs_dir / "agentbench-dsh" / "effective-config.yaml"
            if effective_config_path.is_file():
                raw_config = effective_config_path.read_text(encoding="utf-8")
        if not raw_config.strip():
            raise DshPluginError("DSH effective config output is unavailable; cannot verify configured plugins")
        rows = parse_effective_config_yaml(raw_config)
        return verify_effective_config_plugins(rows, provisioned_plugins)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        """Configure the isolated DSH profile and execute the supplied task."""

        if not self.model_name:
            raise ValueError("DSH requires a model name")
        remote_url = self.proxy_url
        env = {
            "DSH_HOME": _REMOTE_HOME,
            "DSH_PERMISSION_MODE": self.profile.permission_mode,
            "AGENTBENCH_DSH_API_KEY": "agentbench",
            "AGENTBENCH_ROOT_SESSION_ID": self.options.task_session_id,
            "NO_COLOR": "1",
            "TERM": "dumb",
            "PAGER": "cat",
            "GIT_PAGER": "cat",
        }
        init = await environment.exec(
            f"mkdir -p {_REMOTE_HOME} {_REMOTE_LOGS} && dsh --profile headless --dump-config"
            f" > {_REMOTE_LOGS}/init-config.yaml 2> {_REMOTE_LOGS}/init.stderr.log",
            env=env,
            timeout_sec=120,
        )
        if init.return_code:
            raise RuntimeError(f"DSH profile initialization failed: {init.stderr or init.stdout}")
        settings = build_dsh_settings(
            remote_url,
            self.model_name,
            context_window=self.options.context_window,
            max_tokens=self.options.max_tokens,
        )
        await self._upload_text(
            environment,
            "cordis.patch.yml",
            yaml.safe_dump([{"id": name, "config": value} for name, value in settings.items()], sort_keys=False),
        )
        await self._upload_text(environment, "agentbench-bridge.mjs", AGENTBENCH_BRIDGE)
        provisioned_plugins = await self._provision_plugins(environment, env)
        await self._upload_text(
            environment,
            "agentbench.patch.yml",
            self._build_policy_patch(remote_url, provisioned_plugins),
        )
        await self._upload_text(environment, "prompt.txt", self._build_prompt(instruction))
        patch = shlex.quote(f"{_REMOTE_HOME}/agentbench.patch.yml")
        dump_cmd = (
            f"dsh --profile headless --patch {patch} --dump-config"
            f" > {_REMOTE_LOGS}/effective-config.yaml 2> {_REMOTE_LOGS}/config.stderr.log"
        )
        if provisioned_plugins:
            dump_cmd += f" && cat {_REMOTE_LOGS}/effective-config.yaml"
        checked = await environment.exec(dump_cmd, env=env, timeout_sec=120)
        if checked.return_code:
            raise RuntimeError(f"DSH profile configuration failed: {checked.stderr or checked.stdout}")
        resolved_plugins = self._verify_effective_config(checked.stdout, provisioned_plugins)
        if provisioned_plugins:
            await self._upload_text(
                environment,
                "agentbench-required-plugins.json",
                json.dumps([entry.to_manifest_row() for entry in resolved_plugins], indent=2) + "\n",
            )
        completed = await environment.exec(
            f"dsh --profile headless --patch {patch} --json < {_REMOTE_HOME}/prompt.txt"
            f" > {_REMOTE_LOGS}/stdout.jsonl 2> {_REMOTE_LOGS}/stderr.log",
            env=env,
        )
        metadata: dict[str, object] = {"profile": self.profile.name, "dsh_version": self.options.version}
        if provisioned_plugins:
            metadata["plugins"] = [item.id for item in provisioned_plugins]
        context.metadata = metadata
        stderr_tail = ""
        if completed.return_code:
            stderr_tail = (
                await self._read_remote_log_tail(environment, env, "stderr.log", f"{_REMOTE_LOGS}/stderr.log")
                or (completed.stderr or completed.stdout or "").strip()
            )
        if provisioned_plugins:
            load_status_raw = await self._read_remote_json_file(
                environment, env, "dsh-plugin-load.json", f"{_REMOTE_LOGS}/dsh-plugin-load.json"
            )
            verify_plugin_load_payload(load_status_raw, resolved_plugins, stderr_tail=stderr_tail)
        if completed.return_code:
            raise RuntimeError(f"DSH exited with status {completed.return_code}: {stderr_tail}")

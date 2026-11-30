# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Harbor agent adapter that runs DSH inside the Terminal-Bench task container."""

import shlex
from pathlib import Path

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
    build_plugins_patch,
    load_plugin_specs,
    parse_local_install_target,
    resolve_local_plugin_source,
    verify_effective_config_plugins,
)
from ..agents.dsh.profiles import get_profile
from ..agents.dsh.runtime import DSH_NODE_VERSION_RANGE, DSH_VERSION, node_version_supported

_REMOTE_HOME = "/tmp/agentbench-dsh-home"
_REMOTE_LOGS = "/logs/agent/agentbench-dsh"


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

    async def setup(self, environment: BaseEnvironment) -> None:
        """Copy the pinned host DSH and Node runtime into the task image."""

        prepared = await environment.exec(
            "mkdir -p /opt/agentbench-dsh /opt/agentbench-node/bin /usr/local/bin",
            timeout_sec=30,
            user="root",
        )
        if prepared.return_code:
            raise RuntimeError(f"DSH setup failed: {prepared.stderr or prepared.stdout}")
        await environment.upload_dir(self.options.host_dsh_package, "/opt/agentbench-dsh")
        await environment.upload_file(self.options.host_node_executable, "/opt/agentbench-node/bin/node")
        command = (
            "set -eu; "
            "chmod 755 /opt/agentbench-node/bin/node; "
            "ln -sfn /opt/agentbench-node/bin/node /usr/local/bin/node; "
            "ln -sfn /opt/agentbench-dsh/lib/bin.js /usr/local/bin/dsh; "
            "node --version"
        )
        node_check = await environment.exec(command, timeout_sec=60, user="root")
        if node_check.return_code:
            raise RuntimeError(f"DSH setup failed: {node_check.stderr or node_check.stdout}")
        node_version = node_check.stdout.strip()
        if not node_version_supported(node_version):
            raise RuntimeError(f"DSH requires Node.js {DSH_NODE_VERSION_RANGE}; found {node_version} in the container")
        dsh_check = await environment.exec("dsh --version", timeout_sec=60, user="root")
        if dsh_check.return_code:
            raise RuntimeError(f"DSH setup failed: {dsh_check.stderr or dsh_check.stdout}")

    async def _upload_text(self, environment: BaseEnvironment, name: str, content: str) -> None:
        source = self.logs_dir / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(content, encoding="utf-8")
        await environment.upload_file(source, f"{_REMOTE_HOME}/{name}")

    async def _ensure_remote_dir(self, environment: BaseEnvironment, path: str, label: str) -> None:
        created = await environment.exec(f"mkdir -p {shlex.quote(path)}", timeout_sec=30)
        if created.return_code:
            raise RuntimeError(f"DSH plugin directory setup failed for {label}: {created.stderr or created.stdout}")

    async def _stage_local_path_plugin(
        self, environment: BaseEnvironment, spec: AgentPluginSpec, remote_plugin_dir: str
    ) -> ProvisionedPlugin:
        source_root, rel_entry, is_dir = resolve_local_plugin_source(spec)
        if is_dir:
            await environment.upload_dir(str(source_root), remote_plugin_dir)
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
        local = parse_local_install_target(install_spec)
        if local is not None:
            scheme, target = local
            resolved_target = target.expanduser().resolve()
            if resolved_target.is_dir():
                await environment.upload_dir(str(resolved_target), remote_plugin_dir)
                install_spec = f"{scheme}{remote_plugin_dir}"
            else:
                await self._ensure_remote_dir(environment, remote_plugin_dir, repr(spec.id))
                remote_file = f"{remote_plugin_dir}/{resolved_target.name}"
                await environment.upload_file(resolved_target, remote_file)
                install_spec = f"{scheme}{remote_file}"
        install_cmd = (
            f"dsh plugin --profile headless add {shlex.quote(install_spec)}"
            f" > {_REMOTE_LOGS}/plugin-install-{index}-{spec.id}.stdout.log"
            f" 2> {_REMOTE_LOGS}/plugin-install-{index}-{spec.id}.stderr.log"
        )
        installed = await environment.exec(install_cmd, env=env, timeout_sec=180)
        if installed.return_code:
            raise RuntimeError(
                f"DSH plugin install failed for {spec.id!r} ({install_spec}): {installed.stderr or installed.stdout}"
            )
        return install_spec

    async def _provision_plugins(
        self, environment: BaseEnvironment, env: dict[str, str]
    ) -> tuple[ProvisionedPlugin, ...]:
        """Stage and install configured DSH plugins inside the task container's DSH_HOME."""

        if not self.options.plugins_config:
            return ()
        specs = load_plugin_specs(Path(self.options.plugins_config))
        if not specs:
            return ()
        await self._ensure_remote_dir(environment, f"{_REMOTE_HOME}/plugins", "plugins root")
        provisioned: list[ProvisionedPlugin] = []
        for index, spec in enumerate(specs):
            remote_plugin_dir = f"{_REMOTE_HOME}/plugins/{spec.id}"
            if spec.path is not None:
                provisioned.append(await self._stage_local_path_plugin(environment, spec, remote_plugin_dir))
                continue
            effective_install = (
                await self._install_remote_plugin(environment, env, spec, index, remote_plugin_dir)
                if spec.install is not None
                else None
            )
            if spec.package is not None:
                provisioned.append(
                    ProvisionedPlugin(
                        id=spec.id,
                        mode="install_package" if effective_install is not None else "package",
                        source=spec.install or spec.package,
                        mount_name=spec.package,
                        install_spec=effective_install,
                        config=dict(spec.config),
                    )
                )
            elif effective_install is not None:
                provisioned.append(
                    ProvisionedPlugin(
                        id=spec.id,
                        mode="install",
                        source=spec.install or effective_install,
                        install_spec=effective_install,
                        config=dict(spec.config),
                    )
                )
            else:
                raise DshPluginError(f"DSH plugin {spec.id!r} has neither package nor install specifier")
        return tuple(provisioned)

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
        provisioned_plugins = await self._provision_plugins(environment, env)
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
        bridge_patch = (
            "\n- insert:\n"
            "    - id: agentbench-bridge\n"
            f"      name: {_REMOTE_HOME}/agentbench-bridge.mjs\n"
            "      config:\n"
            f"        enforcePlanMode: {str(self.profile.enforce_plan_mode).lower()}\n"
            f"        apiBaseURL: {remote_url!r}\n"
            f"        lineagePath: {_REMOTE_LOGS}/dsh-lineage.json\n"
        )
        plugins_patch = build_plugins_patch(provisioned_plugins)
        await self._upload_text(
            environment,
            "agentbench.patch.yml",
            "- id: session-title-llm\n  disabled: true\n" + self.profile.policy_patch + bridge_patch + plugins_patch,
        )
        if self.profile.enforce_plan_mode:
            prompt = (
                "You are the lead agent solving this Terminal-Bench task. "
                "Your first tool call must be subagent; delegate focused exploration before inspecting files yourself. "
                "Each subagent is read-only: ask it to inspect the task environment and return concise findings. "
                "Wait for its report, then call exit_plan_mode with your implementation plan. "
                "Implement the task yourself after planning. Do not ask the user questions.\n\n"
            )
        else:
            prompt = (
                "You are an agent solving this Terminal-Bench task. Work directly in the task environment. "
                "Do not create subagents or ask the user questions.\n\n"
            )
        await self._upload_text(environment, "prompt.txt", prompt + instruction + "\n")
        patch = shlex.quote(f"{_REMOTE_HOME}/agentbench.patch.yml")
        checked = await environment.exec(
            f"dsh --profile headless --patch {patch} --dump-config"
            f" > {_REMOTE_LOGS}/effective-config.yaml 2> {_REMOTE_LOGS}/config.stderr.log",
            env=env,
            timeout_sec=120,
        )
        if checked.return_code:
            raise RuntimeError(f"DSH profile configuration failed: {checked.stderr or checked.stdout}")
        effective_config_path = self.logs_dir / "agentbench-dsh" / "effective-config.yaml"
        if provisioned_plugins and effective_config_path.is_file():
            rows = yaml.safe_load(effective_config_path.read_text(encoding="utf-8"))
            verify_effective_config_plugins(rows, provisioned_plugins)
        completed = await environment.exec(
            f"dsh --profile headless --patch {patch} --json < {_REMOTE_HOME}/prompt.txt"
            f" > {_REMOTE_LOGS}/stdout.jsonl 2> {_REMOTE_LOGS}/stderr.log",
            env=env,
        )
        metadata: dict[str, object] = {"profile": self.profile.name, "dsh_version": self.options.version}
        if provisioned_plugins:
            metadata["plugins"] = [item.id for item in provisioned_plugins]
        context.metadata = metadata
        if completed.return_code:
            raise RuntimeError(
                f"DSH exited with status {completed.return_code}: {completed.stderr or completed.stdout}"
            )

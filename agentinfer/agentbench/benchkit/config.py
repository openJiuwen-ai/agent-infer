# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Strict benchmark configuration loaded from YAML and CLI overrides."""

from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..agents.contracts import AgentPluginSpec
from ..proxy_headers import normalize_forward_headers


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentPluginConfig(StrictModel):
    id: str | None = None
    path: Path | None = None
    package: str | None = None
    install: str | None = None
    config: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def coerce_shorthand(cls, value: object) -> object:
        """Accept shorthand strings or paths alongside structured plugin objects."""

        from ..agents.dsh.plugins import parse_plugin_shorthand

        if isinstance(value, Path):
            return parse_plugin_shorthand(str(value))
        if isinstance(value, str):
            return parse_plugin_shorthand(value)
        return value

    @model_validator(mode="after")
    def validate_plugin_entry(self) -> "AgentPluginConfig":
        """Validate source selection, config pairing, and plugin identifier."""

        from ..agents.dsh.plugins import (
            derive_plugin_id,
            validate_plugin_id,
            validate_plugin_install,
            validate_plugin_package,
        )

        if self.path is None and self.package is None and self.install is None:
            raise ValueError("agent.plugins entry must specify 'path', 'package', or 'install'")
        if self.path is not None and (self.package is not None or self.install is not None):
            raise ValueError("agent.plugins entry cannot combine 'path' with 'package' or 'install'")
        if self.package is not None:
            self.package = validate_plugin_package(self.package)
        if self.install is not None:
            self.install = validate_plugin_install(self.install)
        if self.install is not None and self.package is None and self.config and not self.id:
            raise ValueError("agent.plugins install-only entry with 'config' requires an explicit 'id'")
        if self.id is None:
            self.id = derive_plugin_id(path=self.path, package=self.package, install=self.install)
        else:
            self.id = validate_plugin_id(self.id)
        return self

    def to_spec(self) -> AgentPluginSpec:
        """Convert this validated configuration entry into an immutable runtime spec."""

        if self.id is None:
            raise ValueError("agent.plugins entry is missing a validated id")
        return AgentPluginSpec(
            id=self.id,
            path=self.path,
            package=self.package,
            install=self.install,
            config=dict(self.config),
        )


def resolve_plugin_config_paths(plugin: AgentPluginConfig, base_dir: Path) -> AgentPluginConfig:
    """Resolve relative plugin paths and local install targets against ``base_dir``."""

    from ..agents.dsh.plugins import parse_local_install_target

    if plugin.path is not None:
        expanded = plugin.path.expanduser()
        plugin.path = expanded if expanded.is_absolute() else (base_dir / expanded).resolve()
    if plugin.install is not None:
        local = parse_local_install_target(plugin.install)
        if local is not None:
            scheme, target = local
            expanded = target.expanduser()
            resolved = expanded if expanded.is_absolute() else (base_dir / expanded).resolve()
            plugin.install = f"{scheme}{resolved}"
    return plugin


class ExperimentConfig(StrictModel):
    task_num: int | None = Field(None, ge=1, json_schema_extra={"cli": True})
    result_dir: Path = Field(Path("results"), json_schema_extra={"cli": True})
    max_concurrency: int = Field(1, ge=1, json_schema_extra={"cli": True})
    task_timeout_seconds: int = Field(3600, ge=1, json_schema_extra={"cli": {"flag": "--timeout"}})
    run_timeout_seconds: int | None = Field(None, ge=1)
    patch_flush_seconds: int = Field(15, ge=0)
    cleanup_timeout_seconds: float = Field(10.0, gt=0, allow_inf_nan=False)
    prompt_delivery_timeout_seconds: int = Field(30, ge=1)


class DatasetConfig(StrictModel):
    name: Literal["swebench_verified", "smoke", "terminalbench"] = Field(
        "swebench_verified", json_schema_extra={"cli": {"flag": "--dataset-name"}}
    )
    index_path: Path = Field(Path("data/swebench/instances.jsonl"), json_schema_extra={"cli": True})
    selection_path: Path = Field(Path("data/swebench/task-lists/default.txt"), json_schema_extra={"cli": True})
    cache_dir: Path = Path("data/swebench/repo-cache")


class ContainerRegistryConfig(StrictModel):
    """Optional registry access used only while preparing images."""

    mirrors: list[str] = Field(
        default_factory=list,
        description="Docker registry mirror tried before the official image name",
        json_schema_extra={"cli": {"flag": "--container-mirror"}},
    )
    username_env: str | None = Field(
        None,
        description="Environment variable holding the registry username",
        json_schema_extra={"cli": {"flag": "--docker-username-env"}},
    )
    password_env: str | None = Field(
        None,
        description="Environment variable holding the registry password",
        json_schema_extra={"cli": {"flag": "--docker-password-env"}},
    )


class ContainerConfig(StrictModel):
    """SWE-bench instance-container execution settings."""

    arch: Literal["arm64", "x86_64"] | None = Field(
        None, description="SWE-bench container architecture", json_schema_extra={"cli": {"flag": "--container-arch"}}
    )
    network: Literal["host", "bridge"] = Field("host", json_schema_extra={"cli": {"flag": "--container-network"}})
    node_executable: Path | None = Field(
        None,
        description="Node binary copied into the container",
        json_schema_extra={"cli": {"flag": "--container-node-executable"}},
    )
    dsh_package: Path | None = Field(
        None,
        description="DSH package directory copied into the container",
        json_schema_extra={"cli": {"flag": "--container-dsh-package"}},
    )
    workdir: str = Field(
        "/testbed",
        description="Repository path inside the container",
        json_schema_extra={"cli": {"flag": "--container-workdir"}},
    )
    startup_timeout_seconds: float = Field(
        120.0, gt=0, allow_inf_nan=False, json_schema_extra={"cli": {"flag": "--container-startup-timeout-seconds"}}
    )
    registry: ContainerRegistryConfig = Field(default_factory=ContainerRegistryConfig)


class AgentConfig(StrictModel):
    type: Literal["claude", "jiuwenswarm", "dsh", "zcode"] = Field(
        "claude", json_schema_extra={"cli": {"flag": "--agent-type", "dest": "agent_type"}}
    )
    sandbox: Literal["local", "container"] = Field("local", json_schema_extra={"cli": {"flag": "--agent-sandbox"}})
    container: ContainerConfig = Field(default_factory=ContainerConfig)
    profile: str = Field("single", json_schema_extra={"cli": {"flag": "--agent-profile", "dest": "agent_profile"}})
    executable: Path = Field(
        Path("claude"), json_schema_extra={"cli": {"flag": "--agent-executable", "dest": "agent_executable"}}
    )
    tmux_startup_seconds: float = Field(2.0, ge=0)
    terminal_capture_interval_seconds: int = Field(30, ge=1)
    context_window: int = Field(
        262144, ge=1, description="Context capacity for runtimes supporting this field", json_schema_extra={"cli": True}
    )
    max_tokens: int = Field(
        8192,
        ge=1,
        description="Output token budget for runtimes supporting this field",
        json_schema_extra={"cli": True},
    )
    max_subagents: int = Field(
        1,
        ge=1,
        description="Maximum child launches per task for profiles supporting subagent limits",
        json_schema_extra={"cli": True},
    )
    max_concurrent_subagents: int = Field(
        1,
        ge=1,
        description="Maximum concurrent children per task for profiles supporting subagent limits",
        json_schema_extra={"cli": True},
    )
    plugins: list[AgentPluginConfig] = Field(
        default_factory=list,
        description="Plugins provisioned automatically into each task-local DSH instance",
    )

    @model_validator(mode="after")
    def validate_runtime_profile(self) -> "AgentConfig":
        """Validate the profile against the selected runtime."""

        from ..agents.registry import get_runtime

        runtime = get_runtime(self.type)
        if self.max_concurrent_subagents > self.max_subagents:
            raise ValueError("agent.max_concurrent_subagents must not exceed agent.max_subagents")
        try:
            profile = runtime.get_profile(self.profile)
        except ValueError as exc:
            raise ValueError(f"agent.profile {self.profile!r} is invalid for agent.type {self.type!r}") from exc
        self.profile = profile.name
        # Defaults are also serialized by CLI overrides for profiles without limit support.
        if (self.max_subagents, self.max_concurrent_subagents) != (1, 1) and not profile.supports_subagent_limits:
            raise ValueError(
                f"agent.profile {self.profile!r} for agent.type {self.type!r} does not support subagent limits"
            )
        if self.sandbox == "container":
            if self.type != "dsh":
                raise ValueError("agent.sandbox=container is only supported for agent.type=dsh")
            if self.plugins:
                raise ValueError("agent.plugins is not supported with agent.sandbox=container")
        if self.plugins:
            if not runtime.supports_plugins:
                raise ValueError(f"agent.plugins is not supported for agent.type {self.type!r}")
            from ..agents.dsh.plugins import DshPluginError, validate_plugin_specs

            try:
                validate_plugin_specs([plugin.to_spec() for plugin in self.plugins], check_filesystem=False)
            except DshPluginError as exc:
                raise ValueError(str(exc)) from exc
        return self


class BackendConfig(StrictModel):
    type: Literal["vllm"] = "vllm"
    base_url: str = Field("http://127.0.0.1:8000", json_schema_extra={"cli": True})
    metrics_url: str | None = Field(None, json_schema_extra={"cli": {"flag": "--metrics-url"}})
    model: str = Field("Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", json_schema_extra={"cli": True})
    endpoint: str = Field("/v1/messages", json_schema_extra={"cli": True})
    api_key_env: str | None = None

    @property
    def effective_metrics_url(self) -> str:
        """Return the complete Prometheus endpoint used for vLLM evidence."""

        return self.metrics_url or f"{self.base_url.rstrip('/')}/metrics"


class RequestProxyConfig(StrictModel):
    listen_url: str = "http://127.0.0.1:0"
    record_routing_headers: bool = False
    request_timeout_seconds: int = Field(3600, ge=1)
    startup_timeout_seconds: float = Field(120.0, ge=0)
    shutdown_timeout_seconds: float = Field(30.0, gt=0)
    forward_request_headers: tuple[str, ...] = ()

    @field_validator("forward_request_headers")
    @classmethod
    def validate_forward_headers(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_forward_headers(names)

    @model_validator(mode="after")
    def validate_loopback_listener(self) -> "RequestProxyConfig":
        """Require the Request Proxy to bind to an HTTP loopback address."""

        parsed = urlparse(self.listen_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError("request_proxy.listen_url must be an HTTP loopback URL")
        try:
            loopback = ip_address(parsed.hostname).is_loopback
        except ValueError:
            loopback = parsed.hostname.lower() == "localhost"
        if not loopback:
            raise ValueError("request_proxy.listen_url must bind to loopback")
        return self

    @property
    def host(self) -> str:
        """Return the configured listener hostname."""

        return urlparse(self.listen_url).hostname or "127.0.0.1"

    @property
    def port(self) -> int:
        """Return the configured listener port, including zero for auto-selection."""

        return urlparse(self.listen_url).port or 0


class AgentBenchConfig(StrictModel):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    request_proxy: RequestProxyConfig = Field(default_factory=RequestProxyConfig)

    @model_validator(mode="after")
    def validate_agent_endpoint(self) -> "AgentBenchConfig":
        """Validate the selected runtime's backend protocol and authentication."""

        from ..agents.registry import get_runtime

        runtime = get_runtime(self.agent.type)
        required_endpoint = runtime.required_endpoint
        if self.backend.endpoint != required_endpoint:
            raise ValueError(
                f"backend.endpoint {self.backend.endpoint!r} is invalid for "
                f"agent.type {self.agent.type!r}; expected {required_endpoint!r}"
            )
        if self.backend.api_key_env and not runtime.supports_api_key_env:
            raise ValueError(
                f"agent.type {self.agent.type!r} does not yet support backend.api_key_env; "
                "use an unauthenticated local backend"
            )
        if self.agent.sandbox == "container" and self.dataset.name != "swebench_verified":
            raise ValueError("agent.sandbox=container is only supported for dataset.name=swebench_verified")
        return self


def resolve_config_paths(config: AgentBenchConfig, base_dir: Path) -> AgentBenchConfig:
    """Resolve filesystem paths relative to the configuration file directory."""

    for owner, name in (
        (config.dataset, "index_path"),
        (config.dataset, "selection_path"),
        (config.dataset, "cache_dir"),
        (config.experiment, "result_dir"),
    ):
        value = getattr(owner, name)
        if not value.is_absolute():
            setattr(owner, name, (base_dir / value).resolve())
    executable = config.agent.executable
    if not executable.is_absolute() and len(executable.parts) > 1:
        config.agent.executable = (base_dir / executable).resolve()
    for name in ("node_executable", "dsh_package"):
        value = getattr(config.agent.container, name)
        if value is not None and not value.is_absolute():
            setattr(config.agent.container, name, (base_dir / value).resolve())
    for plugin in config.agent.plugins:
        resolve_plugin_config_paths(plugin, base_dir)
    return config


def merge_config(base: dict, overrides: dict) -> dict:
    """Merge explicit fields while preserving malformed sections for schema validation."""

    merged = dict(base)
    for key, value in overrides.items():
        if key not in base or not isinstance(value, dict):
            merged[key] = value
        elif isinstance(base[key], dict):
            merged[key] = merge_config(base[key], value)
    return merged


def load_config(path: Path | None = None, *, overrides: dict | None = None) -> AgentBenchConfig:
    """Load, validate, and resolve a benchmark YAML configuration.

    When ``path`` is ``None``, build the config from model defaults and resolve
    relative paths against the current working directory. Passing a path keeps
    the YAML-anchored resolution where relative paths resolve from the file's
    directory.
    """

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path is not None else None
    if raw is None:
        raw = {}
    if overrides and isinstance(raw, dict):
        raw = merge_config(raw, overrides)
    config = AgentBenchConfig.model_validate(raw)
    base_dir = path.resolve().parent if path is not None else Path.cwd()
    return resolve_config_paths(config, base_dir)

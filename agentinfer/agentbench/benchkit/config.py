# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Strict benchmark configuration loaded from YAML and CLI overrides."""

from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..proxy_headers import normalize_forward_headers
from .discovery import BUILTINS, declaration

DATA_DIR = Path("agentinfer/agentbench/data")


def resolve_repo_path(path: Path) -> Path:
    """Use the checkout root, falling back to package data only for built-in directories."""
    if path.is_absolute():
        return path
    cwd = Path.cwd()
    for root in (cwd, *cwd.parents):
        if (root / "agentinfer/agentbench/benchkit/config.py").is_file():
            return (root / path).resolve()
    if path in (DATA_DIR / "terminalbench", DATA_DIR / "workspacebench"):
        return (Path(__file__).resolve().parents[3] / path).resolve()
    return (cwd / path).resolve()


def default_data_dir(name: str) -> Path:
    """Keep external datasets outside the installed package and source tree."""
    if name in {"terminalbench", "workspacebench"}:
        return resolve_repo_path(DATA_DIR / name)
    return resolve_repo_path(Path(".cache/agentbench") / name)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExperimentConfig(StrictModel):
    task_num: int | None = Field(None, ge=1, json_schema_extra={"cli": True})
    result_dir: Path = Field(Path("results"), json_schema_extra={"cli": True})
    max_concurrency: int = Field(1, ge=1, json_schema_extra={"cli": True})
    task_timeout_seconds: int = Field(3600, ge=1, json_schema_extra={"cli": {"flag": "--timeout"}})
    run_timeout_seconds: int | None = Field(None, ge=1)
    patch_flush_seconds: int = Field(15, ge=0)
    cleanup_timeout_seconds: float = Field(10.0, gt=0, allow_inf_nan=False)
    prompt_delivery_timeout_seconds: int = Field(30, ge=1)


class BenchmarkConfig(StrictModel):
    name: str = Field("swebench_verified", json_schema_extra={"cli": {"flag": "--benchmark-name"}})
    index_path: Path = Field(Path("data/swebench/instances.jsonl"), json_schema_extra={"cli": True})
    # The manifest stores the resolved index_path. Omitting this shorthand from
    # serialization also lets a later --index-path override the YAML directory.
    output_dir: Path | None = Field(
        None, exclude=True, description="Prepared data directory", json_schema_extra={"cli": True}
    )
    selection_path: Path = Field(Path("data/swebench/task-lists/default.txt"), json_schema_extra={"cli": True})
    cache_dir: Path = Path("data/swebench/repo-cache")
    workspacebench_python_packages: list[str] | None = None

    @model_validator(mode="after")
    def resolve_benchmark_paths(self) -> "BenchmarkConfig":
        declaration(self.name)
        if self.name == "workspacebench":
            if self.output_dir is not None or "index_path" not in self.model_fields_set:
                root = resolve_repo_path(self.output_dir or DATA_DIR / "workspacebench")
                self.index_path = root / "instances.jsonl"
            self.output_dir = self.index_path.parent
            self.selection_path = self.output_dir / "task-lists" / "all.txt"
        elif self.name not in {"swebench_verified", "smoke", "terminalbench"}:
            root = self.output_dir or default_data_dir(self.name)
            if self.output_dir is not None or "index_path" not in self.model_fields_set:
                self.index_path = root / "instances.jsonl"
            if "selection_path" not in self.model_fields_set:
                self.selection_path = self.index_path.parent / "task-lists" / "all.txt"
            self.output_dir = self.index_path.parent
        elif self.output_dir is not None:
            raise ValueError("benchmark.output_dir applies to Workspace-Bench and standard plugins")
        return self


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

    @model_validator(mode="after")
    def validate_runtime_profile(self) -> "AgentConfig":
        """Validate the profile against the selected runtime."""

        from ..agents.registry import get_runtime

        if self.max_concurrent_subagents > self.max_subagents:
            raise ValueError("agent.max_concurrent_subagents must not exceed agent.max_subagents")
        try:
            profile = get_runtime(self.type).get_profile(self.profile)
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
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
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
        spec, directory = declaration(self.benchmark.name)
        if directory.parent != BUILTINS:
            spec.check_agent(self.agent)
        if self.agent.sandbox == "container" and "swebench_container" not in spec.environments:
            raise ValueError("agent.sandbox=container is only supported for benchmark.name=swebench_verified")
        return self


def resolve_config_paths(config: AgentBenchConfig, base_dir: Path) -> AgentBenchConfig:
    """Resolve filesystem paths relative to the configuration file directory."""

    for owner, name in (
        (config.benchmark, "output_dir"),
        (config.benchmark, "index_path"),
        (config.benchmark, "selection_path"),
        (config.benchmark, "cache_dir"),
        (config.experiment, "result_dir"),
    ):
        value = getattr(owner, name)
        if value is not None and not value.is_absolute():
            setattr(owner, name, (base_dir / value).resolve())
    executable = config.agent.executable
    if not executable.is_absolute() and len(executable.parts) > 1:
        config.agent.executable = (base_dir / executable).resolve()
    for name in ("node_executable", "dsh_package"):
        value = getattr(config.agent.container, name)
        if value is not None and not value.is_absolute():
            setattr(config.agent.container, name, (base_dir / value).resolve())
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


def load_config(
    path: Path | None = None, *, overrides: dict | None = None, benchmark_name: str | None = None
) -> AgentBenchConfig:
    """Load, validate, and resolve a benchmark YAML configuration.

    When ``path`` is ``None``, build the config from model defaults and resolve
    relative paths against the current working directory. Passing a path keeps
    the YAML-anchored resolution where relative paths resolve from the file's
    directory. Custom Workspace-Bench benchmark.output_dir paths use the repository
    root inside a checkout and the current directory elsewhere.
    """

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path is not None else None
    if raw is None:
        raw = {}
    if benchmark_name is not None and isinstance(raw, dict):
        raw = merge_config(raw, {"benchmark": {"name": benchmark_name}})
    if overrides and isinstance(raw, dict):
        raw = merge_config(raw, overrides)
    config = AgentBenchConfig.model_validate(raw)
    base_dir = path.resolve().parent if path is not None else Path.cwd()
    return resolve_config_paths(config, base_dir)

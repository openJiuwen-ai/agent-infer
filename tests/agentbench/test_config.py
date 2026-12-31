# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentinfer.agentbench.agents.registry import get_runtime
from agentinfer.agentbench.benchkit.config import (
    AgentBenchConfig,
    AgentConfig,
    RequestProxyConfig,
    load_config,
    resolve_config_paths,
)
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def test_zcode_subagent_limits():
    config = AgentConfig(type="zcode", profile="plan-subagent", max_subagents=4, max_concurrent_subagents=2)
    assert (config.max_subagents, config.max_concurrent_subagents) == (4, 2)
    assert (AgentConfig().max_subagents, AgentConfig().max_concurrent_subagents) == (1, 1)


@pytest.mark.parametrize(
    ("agent_type", "profile_name", "supports_limits"),
    [
        ("claude", "single", False),
        ("claude", "plan-subagent", False),
        ("dsh", "single", False),
        ("dsh", "plan-subagent", False),
        ("jiuwenswarm", "code.normal", True),
        ("jiuwenswarm", "team.code.normal", True),
        ("zcode", "single", False),
        ("zcode", "plan-subagent", True),
    ],
)
def test_subagent_limits_preserve_profile_defaults(agent_type: str, profile_name: str, supports_limits: bool) -> None:
    config = AgentConfig.model_validate({"type": agent_type, "profile": profile_name})
    payload = config.model_dump(mode="python")
    assert (config.max_subagents, config.max_concurrent_subagents) == (1, 1)
    assert AgentConfig.model_validate(payload) == config

    payload.update(max_subagents=4, max_concurrent_subagents=2)
    if supports_limits:
        updated = AgentConfig.model_validate(payload)
        assert (updated.max_subagents, updated.max_concurrent_subagents) == (4, 2)
    else:
        with pytest.raises(ValidationError, match="does not support subagent limits"):
            AgentConfig.model_validate(payload)


@pytest.mark.parametrize(
    ("agent_type", "profile_name", "supports_limits"), [("dsh", "single", True), ("zcode", "plan-subagent", False)]
)
def test_subagent_limits_follow_profile_capability(
    agent_type: str, profile_name: str, supports_limits: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = get_runtime(agent_type)
    profile = replace(runtime.get_profile(profile_name), supports_subagent_limits=supports_limits)
    monkeypatch.setattr(runtime, "get_profile", lambda name: profile)
    payload = {"type": agent_type, "profile": profile_name, "max_subagents": 4, "max_concurrent_subagents": 2}

    if supports_limits:
        config = AgentConfig.model_validate(payload)
        assert (config.max_subagents, config.max_concurrent_subagents) == (4, 2)
    else:
        with pytest.raises(ValidationError, match="does not support subagent limits"):
            AgentConfig.model_validate(payload)


@pytest.mark.parametrize(
    "values",
    [
        {"max_subagents": 0},
        {"max_concurrent_subagents": 0},
        {"max_subagents": 1, "max_concurrent_subagents": 2},
        {"type": "dsh", "max_subagents": 4},
        {"profile": "single", "max_subagents": 4},
    ],
)
def test_invalid_subagent_limits(values):
    with pytest.raises(ValueError):
        AgentConfig.model_validate({"type": "zcode", "profile": "plan-subagent", **values})


def test_defaults_and_nested_overrides() -> None:
    default = AgentBenchConfig()
    overridden = AgentBenchConfig.model_validate(
        {
            "experiment": {"task_num": 4, "max_concurrency": 2},
            "agent": {"profile": "plan-subagent"},
            "backend": {"base_url": "http://127.0.0.1:9000"},
        }
    )

    assert default.experiment.task_num is None
    assert default.experiment.max_concurrency == 1
    assert overridden.experiment.task_num == 4
    assert overridden.experiment.max_concurrency == 2
    assert overridden.agent.profile == "plan-subagent"
    assert overridden.backend.base_url == "http://127.0.0.1:9000"
    assert default.backend.effective_metrics_url == "http://127.0.0.1:8000/metrics"
    assert overridden.backend.effective_metrics_url == "http://127.0.0.1:9000/metrics"


def test_explicit_metrics_url_is_used_as_complete_endpoint() -> None:
    config = AgentBenchConfig.model_validate(
        {"backend": {"base_url": "http://router:8400", "metrics_url": "http://vllm:8000/metrics"}}
    )

    assert config.backend.effective_metrics_url == "http://vllm:8000/metrics"


def test_jiuwenswarm_profile_and_openai_endpoint() -> None:
    config = AgentBenchConfig.model_validate(
        {
            "agent": {
                "type": "jiuwenswarm",
                "profile": "code.normal",
                "executable": "jiuwenswarm",
            },
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )

    assert config.agent.type == "jiuwenswarm"
    assert config.agent.profile == "agent.code.normal"
    assert config.backend.endpoint == "/v1/chat/completions"


@pytest.mark.parametrize(
    ("name", "canonical"),
    [
        ("code.normal", "agent.code.normal"),
        ("code.team", "team.code.normal"),
        ("agent.code.normal", "agent.code.normal"),
        ("team.code.normal", "team.code.normal"),
    ],
)
def test_jiuwen_modes_normalize_config_and_accept_shared_limits(name, canonical):
    config = AgentConfig(type="jiuwenswarm", profile=name, max_subagents=8, max_concurrent_subagents=4)
    assert config.profile == canonical
    assert config.model_dump()["profile"] == canonical


def test_dsh_profile_and_openai_endpoint() -> None:
    config = AgentBenchConfig.model_validate(
        {
            "agent": {
                "type": "dsh",
                "profile": "plan-subagent",
                "executable": "dsh",
            },
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )

    assert config.agent.type == "dsh"
    assert config.agent.profile == "plan-subagent"
    assert config.backend.endpoint == "/v1/chat/completions"


def test_dsh_authenticated_backend_is_rejected_before_execution(tmp_path: Path) -> None:
    output = tmp_path / "run"
    with pytest.raises(ValidationError, match="does not yet support backend.api_key_env"):
        AgentBenchConfig.model_validate(
            {
                "experiment": {"result_dir": output},
                "agent": {"type": "dsh"},
                "backend": {"endpoint": "/v1/chat/completions", "api_key_env": "TEST_SECRET_NAME"},
            }
        )
    assert not output.exists()


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan")])
def test_cleanup_budget_must_be_positive_and_finite(budget: float) -> None:
    with pytest.raises(ValidationError, match="cleanup_timeout_seconds"):
        AgentBenchConfig.model_validate({"experiment": {"cleanup_timeout_seconds": budget}})


@pytest.mark.parametrize(
    ("agent_type", "profile"),
    [
        ("claude", "code.normal"),
        ("jiuwenswarm", "single"),
        ("jiuwenswarm", "code.plan"),
        ("dsh", "code.normal"),
        ("claude", "autonomous"),
    ],
)
def test_agent_type_profile_mismatch_is_rejected(agent_type: str, profile: str) -> None:
    with pytest.raises(ValidationError, match="agent.profile"):
        AgentBenchConfig.model_validate({"agent": {"type": agent_type, "profile": profile}})


@pytest.mark.parametrize(
    ("agent_type", "profile", "endpoint"),
    [
        ("claude", "single", "/v1/chat/completions"),
        ("jiuwenswarm", "code.normal", "/v1/messages"),
        ("dsh", "single", "/v1/messages"),
    ],
)
def test_agent_endpoint_mismatch_is_rejected(
    agent_type: str,
    profile: str,
    endpoint: str,
) -> None:
    with pytest.raises(ValidationError, match="backend.endpoint"):
        AgentBenchConfig.model_validate(
            {
                "agent": {"type": agent_type, "profile": profile},
                "backend": {"endpoint": endpoint},
            }
        )


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": True},
        {"experiment": {"unknown": True}},
        {"request_proxy": {"router_url": "http://127.0.0.1:8400"}},
        {"router": {"enabled": True, "base_url": "http://127.0.0.1:8400"}},
    ],
)
def test_unknown_fields_are_rejected(raw: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        AgentBenchConfig.model_validate(raw)


def test_request_proxy_header_names_are_opt_in(tmp_path: Path) -> None:
    assert RequestProxyConfig().forward_request_headers == ()
    path = tmp_path / "bench.yaml"
    path.write_text("request_proxy:\n  forward_request_headers: [X-Job-Label, Traceparent]\n", encoding="utf-8")
    config = load_config(path)
    assert config.request_proxy.forward_request_headers == ("x-job-label", "traceparent")
    path.write_text('request_proxy:\n  forward_request_headers: ["*"]\n', encoding="utf-8")
    assert load_config(path).request_proxy.forward_request_headers == ("*",)


@pytest.mark.parametrize(
    "names",
    [
        "X-Job",
        ["X-Job", "x-job"],
        [""],
        ["X-*"],
        "*",
        ["*", "X-Job"],
        ["X-Job", "*"],
        ["*", "*"],
        ["Bad Name"],
        ["X-Job\r\nHost"],
        ["Host"],
        ["Content-Length"],
        ["Transfer-Encoding"],
        ["Connection"],
        ["Authorization"],
        ["X-API-Key"],
        ["Cookie"],
        ["Proxy-Authorization"],
        ["X-Forwarded-For"],
    ],
)
def test_invalid_proxy_header_configuration_fails_before_startup(names) -> None:
    with pytest.raises(ValidationError, match="forward_request_headers"):
        RequestProxyConfig.model_validate({"forward_request_headers": names})


@pytest.mark.parametrize(
    "listen_url",
    [
        "http://127.0.0.1:0",
        "http://[::1]:8000",
        "http://localhost:9000",
    ],
)
def test_request_proxy_accepts_loopback_listener(listen_url: str) -> None:
    assert RequestProxyConfig(listen_url=listen_url).port >= 0


@pytest.mark.parametrize(
    "listen_url",
    [
        "https://127.0.0.1:8000",
        "http://0.0.0.0:8000",
        "not-a-url",
    ],
)
def test_request_proxy_rejects_non_http_or_non_loopback_listener(listen_url: str) -> None:
    with pytest.raises(ValidationError, match="HTTP loopback|bind to loopback"):
        RequestProxyConfig(listen_url=listen_url)


def test_load_config_resolves_yaml_relative_paths(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "benchmark.yaml"
    config_path.write_text(
        """experiment:
  result_dir: ../runs
benchmark:
  index_path: ../data/instances.jsonl
  selection_path: ../data/tasks.txt
  cache_dir: ../cache
agent:
  executable: ../bin/claude
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.experiment.result_dir == (tmp_path / "runs").resolve()
    assert config.benchmark.index_path == (tmp_path / "data/instances.jsonl").resolve()
    assert config.benchmark.selection_path == (tmp_path / "data/tasks.txt").resolve()
    assert config.benchmark.cache_dir == (tmp_path / "cache").resolve()
    assert config.agent.executable == (tmp_path / "bin/claude").resolve()


def test_load_config_none_resolves_cwd_relative_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    config = load_config(None)

    assert config.benchmark.index_path == (tmp_path / "data/swebench/instances.jsonl").resolve()
    assert config.benchmark.selection_path == (tmp_path / "data/swebench/task-lists/default.txt").resolve()
    assert config.benchmark.cache_dir == (tmp_path / "data/swebench/repo-cache").resolve()
    assert config.experiment.result_dir == (tmp_path / "results").resolve()
    # Bare executable stays a name for PATH lookup, not resolved against cwd.
    assert config.agent.executable == Path("claude")


def test_bare_executable_remains_for_path_lookup(tmp_path: Path) -> None:
    config = resolve_config_paths(AgentBenchConfig(), tmp_path)

    assert config.agent.executable == Path("claude")


@pytest.mark.parametrize(
    ("filename", "base_url", "metrics_url", "agent_type", "endpoint"),
    [
        ("swebench_vllm.yaml", "http://127.0.0.1:8000", None, "jiuwenswarm", "/v1/chat/completions"),
        (
            "swebench_agentinfer.yaml",
            "http://127.0.0.1:8400",
            "http://127.0.0.1:8000/metrics",
            "claude",
            "/v1/messages",
        ),
    ],
)
def test_sample_yaml_loads(
    filename: str,
    base_url: str,
    metrics_url: str | None,
    agent_type: str,
    endpoint: str,
) -> None:
    config = load_config(Path("agentinfer/agentbench/configs") / filename)

    assert config.backend.base_url == base_url
    assert config.backend.metrics_url == metrics_url
    assert config.agent.type == agent_type
    assert config.backend.endpoint == endpoint


@pytest.mark.parametrize(
    "agent_type,profile,endpoint",
    [
        ("claude", "single", "/v1/messages"),
        ("jiuwenswarm", "code.normal", "/v1/chat/completions"),
    ],
)
def test_authenticated_backend_is_allowed_by_runtime(agent_type, profile, endpoint):
    config = AgentBenchConfig.model_validate(
        {
            "agent": {"type": agent_type, "profile": profile},
            "backend": {"endpoint": endpoint, "api_key_env": "TEST_SECRET_NAME"},
        }
    )
    assert config.backend.api_key_env == "TEST_SECRET_NAME"


def test_authentication_validation_uses_runtime_capability(monkeypatch):
    from agentinfer.agentbench.agents.registry import get_runtime

    monkeypatch.setattr(get_runtime("claude"), "supports_api_key_env", False)
    with pytest.raises(ValidationError, match="does not yet support backend.api_key_env"):
        AgentBenchConfig.model_validate({"backend": {"api_key_env": "TEST_SECRET_NAME"}})

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Unit and regression tests for Replay cross-agent gap scaling, capping, and warnings."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from agentinfer.agentbench.benchkit.cli import _apply_replay_cli_overrides, _parser
from agentinfer.agentbench.replay.analyzer import analyze_replay_trace
from agentinfer.agentbench.replay.config import (
    ReplayBenchConfig,
    builtin_replay_config_path,
    load_replay_config,
)
from agentinfer.agentbench.replay.converters.agentx import AgentXConverter, analyze_agentx_trace_ir
from agentinfer.agentbench.replay.executor import ReplayExecutor
from agentinfer.agentbench.replay.planner import (
    LARGE_IDLE_GAP_WARNING_SECONDS,
    ReplayPlan,
    build_replay_plan,
)
from agentinfer.agentbench.replay.prompt import SyntheticPrompt
from agentinfer.agentbench.replay.schema import ReplayRequest
from agentinfer.agentbench.replay.timing import build_interval_model, effective_interval_seconds
from agentinfer.agentbench.replay.transport import TransportResult
from agentinfer.agentbench.replay.unified_trace_ir import validate_trace_ir
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

_DependencyKind = Literal[
    "session_root",
    "same_agent",
    "parent_to_subagent",
    "blocking_subagent_to_parent",
    "cross_agent_completion",
]


def _make_request(
    *,
    key: str = "req-1",
    send_after: str | None = "prior",
    delay_seconds: float = 4207.959,
    dependency_kind: _DependencyKind = "cross_agent_completion",
    same_agent_gap_seconds: float | None = None,
) -> ReplayRequest:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return ReplayRequest(
        key=key,
        source_line=1,
        source_request_id=key,
        actor_id="lead",
        actor_role="lead",
        parent_actor_id=None,
        started_at=base,
        finished_at=base + timedelta(seconds=1),
        historical_status="success",
        source_input_tokens=16,
        source_output_tokens=2,
        source_cached_tokens=None,
        input_tokens=16,
        output_tokens=2,
        replay_kind="request",
        prompt_kind="continuation",
        prompt_kind_source="explicit",
        prompt_kind_inference_rule=None,
        retry_match_key=None,
        prompt_recipe_key=key,
        prompt_ref=None,
        send_after=send_after,
        context_after=None,
        delay_seconds=delay_seconds,
        dependency_kind=dependency_kind,
        same_agent_gap_seconds=same_agent_gap_seconds,
        parallel_with=(),
    )


def _replay_config(
    *,
    scale: float = 1.0,
    offset_seconds: float = 0.0,
    trace_gap_scale: float | None = None,
    max_replay_idle_seconds: float | None = None,
) -> ReplayBenchConfig:
    return ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1},
            "replay": {
                "trace_path": "requests.jsonl",
                "trace_same_agent_gap_scale": scale,
                "trace_same_agent_gap_offset_seconds": offset_seconds,
                "trace_gap_scale": trace_gap_scale,
                "max_replay_idle_seconds": max_replay_idle_seconds,
            },
        }
    )


def _agentx_request(t: float, duration: float, hashes: list[int], *, output: int = 3) -> dict[str, object]:
    return {
        "t": t,
        "api_time": duration,
        "in": 64 * len(hashes),
        "out": output,
        "hash_ids": hashes,
        "model": "model-a",
        "type": "n",
    }


@pytest.mark.parametrize("field", ["trace_gap_scale", "max_replay_idle_seconds"])
@pytest.mark.parametrize("value", [None, 0.0, 0.5, 60.0])
def test_replay_gap_controls_accept_valid_values(field: str, value: float | None) -> None:
    config = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1},
            "replay": {"trace_path": "source.jsonl", field: value},
        }
    )
    assert getattr(config.replay, field) == value


@pytest.mark.parametrize("field", ["trace_gap_scale", "max_replay_idle_seconds"])
@pytest.mark.parametrize("value", [-0.1, -1.0, float("inf"), float("-inf"), float("nan")])
def test_replay_gap_controls_reject_negative_or_nonfinite_values(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        ReplayBenchConfig.model_validate(
            {
                "experiment": {"task_num": 1},
                "replay": {"trace_path": "source.jsonl", field: value},
            }
        )


@pytest.mark.parametrize("trace_type", ["agentinfer", "tracelab", "agentX"])
def test_builtin_trace_templates_default_gap_controls_to_none(
    trace_type: Literal["agentinfer", "tracelab", "agentX"],
) -> None:
    config = load_replay_config(
        builtin_replay_config_path(trace_type),
        overrides={"experiment": {"task_num": 1}},
    )
    assert config.replay.trace_gap_scale is None
    assert config.replay.max_replay_idle_seconds is None


def test_replay_cli_overrides_trace_gap_scale_and_max_replay_idle_seconds() -> None:
    config = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1},
            "replay": {
                "trace_same_agent_gap_scale": 1.0,
                "trace_gap_scale": None,
                "max_replay_idle_seconds": None,
            },
        }
    )
    args = _parser().parse_args(
        [
            "replay",
            "--config",
            "replay.yaml",
            "--trace-gap-scale",
            "0.25",
            "--max-replay-idle-seconds",
            "45.5",
        ]
    )
    overridden = _apply_replay_cli_overrides(args, config)
    assert overridden.replay.trace_gap_scale == 0.25
    assert overridden.replay.max_replay_idle_seconds == 45.5


@pytest.mark.parametrize(
    "dependency_kind",
    ["parent_to_subagent", "blocking_subagent_to_parent", "cross_agent_completion", "session_root"],
)
def test_trace_gap_scale_scales_cross_agent_and_delayed_root_gaps(
    dependency_kind: _DependencyKind,
) -> None:
    request = _make_request(
        send_after=None if dependency_kind == "session_root" else "prior",
        delay_seconds=4207.959,
        dependency_kind=dependency_kind,
        same_agent_gap_seconds=None,
    )
    legacy = _replay_config(scale=0.0, trace_gap_scale=None)
    collapsed = _replay_config(scale=1.0, trace_gap_scale=0.0)
    halved = _replay_config(scale=1.0, trace_gap_scale=0.5)

    assert effective_interval_seconds(legacy.replay, request) == pytest.approx(4207.959)
    assert effective_interval_seconds(collapsed.replay, request) == 0.0
    assert effective_interval_seconds(halved.replay, request) == pytest.approx(2103.9795)


def test_trace_gap_scale_composes_with_same_agent_scale_and_offset() -> None:
    request = _make_request(
        delay_seconds=2.0,
        dependency_kind="same_agent",
        same_agent_gap_seconds=2.0,
    )

    collapsed_all = _replay_config(scale=1.0, offset_seconds=0.0, trace_gap_scale=0.0)
    scaled_all = _replay_config(scale=1.0, offset_seconds=0.0, trace_gap_scale=0.5)
    composed = _replay_config(scale=0.5, offset_seconds=1.0, trace_gap_scale=0.5)
    same_zero_cross_scaled = _replay_config(scale=0.0, offset_seconds=0.0, trace_gap_scale=0.5)

    assert effective_interval_seconds(collapsed_all.replay, request) == 0.0
    assert effective_interval_seconds(scaled_all.replay, request) == 1.0
    assert effective_interval_seconds(composed.replay, request) == 1.5
    assert effective_interval_seconds(same_zero_cross_scaled.replay, request) == 0.0


def test_max_replay_idle_seconds_caps_trace_and_lognormal_intervals() -> None:
    cross_request = _make_request(
        delay_seconds=4207.959,
        dependency_kind="cross_agent_completion",
        same_agent_gap_seconds=None,
    )
    same_request = _make_request(
        delay_seconds=2.0,
        dependency_kind="same_agent",
        same_agent_gap_seconds=2.0,
    )

    capped = _replay_config(max_replay_idle_seconds=30.0)
    capped_and_scaled = _replay_config(trace_gap_scale=0.01, max_replay_idle_seconds=30.0)
    below_cap = _replay_config(trace_gap_scale=0.01, max_replay_idle_seconds=60.0)
    zero_cap = _replay_config(offset_seconds=5.0, max_replay_idle_seconds=0.0)

    assert effective_interval_seconds(capped.replay, cross_request) == 30.0
    assert effective_interval_seconds(capped_and_scaled.replay, cross_request) == 30.0
    assert effective_interval_seconds(below_cap.replay, cross_request) == pytest.approx(42.07959)
    assert effective_interval_seconds(zero_cap.replay, same_request) == 0.0
    assert effective_interval_seconds(zero_cap.replay, cross_request) == 0.0

    lognormal_config = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1},
            "replay": {
                "trace_path": "requests.jsonl",
                "interval_mode": "lognormal",
                "interval_lognormal": {"p50_seconds": 2, "p95_seconds": 30, "p99_seconds": 90},
                "max_replay_idle_seconds": 1.0,
            },
        }
    )
    model = build_interval_model(lognormal_config.replay)
    sampled = [
        effective_interval_seconds(
            lognormal_config.replay,
            _make_request(
                key=f"request-{index}",
                delay_seconds=0.0,
                dependency_kind="same_agent",
                same_agent_gap_seconds=0.0,
            ),
            model,
            "runtime-session",
        )
        for index in range(100)
    ]
    assert all(0.0 <= value <= 1.0 for value in sampled)
    assert any(value == 1.0 for value in sampled)


def test_plan_warns_on_large_idle_gap_and_roundtrips_with_plan_loader(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = tmp_path / "long-gap.jsonl"
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [
        {
            "request_id": "lead-1",
            "session_id": "s-gap",
            "actor_id": "lead",
            "actor_role": "lead",
            "started_at": base.isoformat(),
            "finished_at": (base + timedelta(seconds=1)).isoformat(),
            "input_tokens": 10,
            "output_tokens": 2,
            "status": "success",
        },
        {
            "request_id": "child-1",
            "session_id": "s-gap",
            "actor_id": "child",
            "actor_role": "subagent",
            "started_at": (base + timedelta(seconds=2)).isoformat(),
            "finished_at": (base + timedelta(seconds=3)).isoformat(),
            "input_tokens": 12,
            "output_tokens": 2,
            "status": "success",
        },
        {
            "request_id": "lead-2",
            "session_id": "s-gap",
            "actor_id": "lead",
            "actor_role": "lead",
            "started_at": (base + timedelta(seconds=4210.959)).isoformat(),
            "finished_at": (base + timedelta(seconds=4211.959)).isoformat(),
            "input_tokens": 16,
            "output_tokens": 2,
            "status": "success",
        },
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    analysis = analyze_replay_trace(source)

    unmitigated = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1, "result_dir": tmp_path / "unmitigated"},
            "replay": {"trace_path": source, "trace_same_agent_gap_scale": 0.0},
        }
    )
    with caplog.at_level(logging.WARNING, logger="agentinfer.agentbench.replay.planner"):
        plan = build_replay_plan(unmitigated, analysis)
    tail_node = plan.tasks[0].requests[-1]
    assert tail_node.effective_interval_seconds == pytest.approx(4207.959)
    assert f"planned idle gap 4208.0s before request {tail_node.runtime_request_id}" in caplog.text
    assert "blocking_subagent_to_parent" in caplog.text

    caplog.clear()
    above_boundary = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1, "result_dir": tmp_path / "above-boundary"},
            "replay": {
                "trace_path": source,
                "max_replay_idle_seconds": LARGE_IDLE_GAP_WARNING_SECONDS + 0.1,
            },
        }
    )
    with caplog.at_level(logging.WARNING, logger="agentinfer.agentbench.replay.planner"):
        build_replay_plan(above_boundary, analysis)
    assert "planned idle gap 300.1s before request" in caplog.text

    caplog.clear()
    at_boundary = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1, "result_dir": tmp_path / "boundary"},
            "replay": {
                "trace_path": source,
                "max_replay_idle_seconds": LARGE_IDLE_GAP_WARNING_SECONDS,
            },
        }
    )
    with caplog.at_level(logging.WARNING, logger="agentinfer.agentbench.replay.planner"):
        boundary_plan = build_replay_plan(at_boundary, analysis)
    assert boundary_plan.tasks[0].requests[-1].effective_interval_seconds == LARGE_IDLE_GAP_WARNING_SECONDS
    assert "planned idle gap" not in caplog.text
    assert boundary_plan.workload_fingerprint != plan.workload_fingerprint

    caplog.clear()
    scaled = ReplayBenchConfig.model_validate(
        {
            "experiment": {"task_num": 1, "result_dir": tmp_path / "scaled"},
            "replay": {"trace_path": source, "trace_gap_scale": 0.0},
        }
    )
    with caplog.at_level(logging.WARNING, logger="agentinfer.agentbench.replay.planner"):
        scaled_plan = build_replay_plan(scaled, analysis)
    assert [node.effective_interval_seconds for node in scaled_plan.tasks[0].requests] == [0.0, 0.0, 0.0]
    assert "planned idle gap" not in caplog.text
    assert scaled_plan.workload_fingerprint != plan.workload_fingerprint

    plan_path = tmp_path / "scaled-plan.json"
    plan_path.write_text(json.dumps(scaled_plan.to_dict()), encoding="utf-8")
    reloaded = ReplayPlan.load(plan_path)
    assert reloaded.workload_fingerprint == scaled_plan.workload_fingerprint
    assert [node.effective_interval_seconds for node in reloaded.tasks[0].requests] == [0.0, 0.0, 0.0]


def test_agentx_cross_agent_idle_gap_scaling_capping_and_execution(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify AgentX subagent->lead cross-agent gaps can be scaled, capped, and warned cleanly."""

    source = tmp_path / "agentx-long-gap.jsonl"
    source.write_text(
        json.dumps(
            {
                "id": "stalled-session",
                "models": ["model-a"],
                "block_size": 64,
                "hash_id_scope": "local",
                "requests": [
                    _agentx_request(0.0, 1.0, [0]),
                    {
                        "t": 2.0,
                        "type": "subagent",
                        "agent_id": "child",
                        "requests": [
                            _agentx_request(2.0, 1.0, [0, 1]),
                            _agentx_request(5.0, 1.0, [0, 1, 2]),
                        ],
                    },
                    _agentx_request(4213.959, 1.0, [0, 3]),
                    _agentx_request(4224.959, 1.0, [0, 3, 4]),
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    AgentXConverter().convert(source, tmp_path / "convert")
    ir = validate_trace_ir(tmp_path / "convert/requests.jsonl")
    analysis = analyze_agentx_trace_ir(ir)
    reqs = analysis.sessions[0].requests
    assert reqs[3].dependency_kind == "cross_agent_completion"
    assert reqs[3].delay_seconds == pytest.approx(4207.959)
    assert reqs[4].dependency_kind == "same_agent"
    assert reqs[4].same_agent_gap_seconds == pytest.approx(10.0)

    def agentx_config(
        result_name: str,
        *,
        same_scale: float = 1.0,
        gap_scale: float | None = None,
        max_idle: float | None = None,
    ) -> ReplayBenchConfig:
        return ReplayBenchConfig.model_validate(
            {
                "experiment": {"task_num": 1, "result_dir": tmp_path / result_name},
                "backend": {
                    "base_url": "http://127.0.0.1:8000",
                    "model": "served-model",
                    "endpoint": "/v1/completions",
                },
                "replay": {
                    "trace_type": "agentX",
                    "trace_path": source,
                    "trace_same_agent_gap_scale": same_scale,
                    "trace_gap_scale": gap_scale,
                    "max_replay_idle_seconds": max_idle,
                },
            }
        )

    # Backward-compatible default: trace_same_agent_gap_scale=0.0 leaves cross-agent gap intact and warns.
    same_only = agentx_config("same-only", same_scale=0.0)
    with caplog.at_level(logging.WARNING, logger="agentinfer.agentbench.replay.planner"):
        same_only_plan = build_replay_plan(same_only, analysis, ir)
    assert same_only_plan.tasks[0].requests[3].effective_interval_seconds == pytest.approx(4207.959)
    assert same_only_plan.tasks[0].requests[4].effective_interval_seconds == 0.0
    assert (
        f"planned idle gap 4208.0s before request {same_only_plan.tasks[0].requests[3].runtime_request_id}"
        in caplog.text
    )
    assert "cross_agent_completion" in caplog.text

    # Scaling all trace gaps collapses both cross-agent and same-agent gaps and suppresses the warning.
    caplog.clear()
    scaled = agentx_config("scaled", gap_scale=0.0)
    with caplog.at_level(logging.WARNING, logger="agentinfer.agentbench.replay.planner"):
        scaled_plan = build_replay_plan(scaled, analysis, ir)
    assert [node.effective_interval_seconds for node in scaled_plan.tasks[0].requests] == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert "planned idle gap" not in caplog.text

    # Capping bounds the 4208s cross-agent gap while preserving smaller gaps.
    caplog.clear()
    capped = agentx_config("capped", max_idle=30.0)
    with caplog.at_level(logging.WARNING, logger="agentinfer.agentbench.replay.planner"):
        capped_plan = build_replay_plan(capped, analysis, ir)
    assert [node.effective_interval_seconds for node in capped_plan.tasks[0].requests] == [
        0.0,
        1.0,
        2.0,
        30.0,
        10.0,
    ]
    assert "planned idle gap" not in caplog.text

    class FakeClock:
        def __init__(self) -> None:
            self.now = 0.0
            self.sleeps: list[float] = []

        def monotonic(self) -> float:
            return self.now

        async def sleep(self, seconds: float) -> None:
            self.sleeps.append(seconds)
            self.now += seconds
            await asyncio.sleep(0)

    class FakePrompts:
        async def build(self, task: object, node: object, context: object) -> SyntheticPrompt:
            return SyntheticPrompt(system=None, tools=(), messages=(), calibration=None, token_ids=(1,) * 64)

    class FakeTransport:
        def __init__(self, clock: FakeClock) -> None:
            self.clock = clock

        async def send(self, task: object, node: object, prompt: SyntheticPrompt) -> TransportResult:
            return TransportResult(
                True,
                "ok",
                self.clock.monotonic(),
                200,
                None,
                input_tokens=64,
                output_tokens=3,
            )

    capped_clock = FakeClock()
    capped_executor = ReplayExecutor(
        capped,
        capped_plan,
        FakePrompts(),  # type: ignore[arg-type]
        FakeTransport(capped_clock),  # type: ignore[arg-type]
        clock=capped_clock,
    )
    capped_results = asyncio.run(capped_executor.execute())
    assert capped_results[0].status == "completed"
    assert max(capped_clock.sleeps) == 30.0
    assert capped_clock.now == pytest.approx(43.0)

    scaled_clock = FakeClock()
    scaled_executor = ReplayExecutor(
        scaled,
        scaled_plan,
        FakePrompts(),  # type: ignore[arg-type]
        FakeTransport(scaled_clock),  # type: ignore[arg-type]
        clock=scaled_clock,
    )
    scaled_results = asyncio.run(scaled_executor.execute())
    assert scaled_results[0].status == "completed"
    assert max(scaled_clock.sleeps) == 0.0
    assert scaled_clock.now == 0.0

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Build finalized run summary artifacts from normalized metrics."""

from dataclasses import asdict, field
from typing import Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from ..measurement import MeasurementSummary
from ..metrics.request import RequestMetrics
from ..metrics.schema import SourceHealth
from ..metrics.task import TaskMetrics
from ..metrics.vllm import VllmMetrics


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class CorrectnessSummary:
    available: bool
    reason: str | None
    metadata: dict[str, object]


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LifecycleSummary:
    status: Literal["finalizing", "completed", "failed", "summarized"]
    error: str | None
    finalization_errors: tuple[str, ...] = ()
    proxy_close: dict[str, object] | None = None


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class RouterSummary:
    applicable: bool
    events: dict[str, int]
    prediction: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class ExecutionSummary:
    """Describe execution-metric availability, its reason, and supporting metadata."""

    available: bool
    reason: str | None
    metadata: dict[str, object]


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class RunSummary:
    schema_version: Literal["1"]
    run_id: str
    tasks: TaskMetrics
    requests: RequestMetrics
    router: RouterSummary
    vllm: VllmMetrics
    correctness: CorrectnessSummary
    source_health: SourceHealth
    lifecycle: LifecycleSummary
    run_wall_time_seconds: float
    request_throughput_per_second: float | None
    input_token_throughput_per_second: float | None
    output_token_throughput_per_second: float | None
    execution: ExecutionSummary | None = None
    cli: dict[str, object] | None = None
    measurement: MeasurementSummary | None = None

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        if self.measurement is None:
            data.pop("measurement")
        return data


def _coerce_execution(
    execution: ExecutionSummary | dict[str, object] | None,
) -> ExecutionSummary:
    """Normalize an execution summary and provide the default state."""

    if execution is None:
        return ExecutionSummary(
            available=True,
            reason=None,
            metadata={},
        )
    if isinstance(execution, ExecutionSummary):
        return execution
    return ExecutionSummary(**execution)


def build_run_summary(
    run_id: str,
    tasks: TaskMetrics,
    requests: RequestMetrics,
    vllm: VllmMetrics,
    correctness: CorrectnessSummary | dict[str, object],
    health: SourceHealth,
    lifecycle: LifecycleSummary | dict[str, object],
    run_wall_time_seconds: float,
    execution: ExecutionSummary | dict[str, object] | None = None,
    router_prediction: dict[str, object] | None = None,
    *,
    measurement: MeasurementSummary | None = None,
) -> RunSummary:
    duration = measurement.duration_seconds if measurement else run_wall_time_seconds
    return RunSummary(
        schema_version="1",
        run_id=run_id,
        tasks=tasks,
        requests=requests,
        router=RouterSummary(router_prediction is not None, {}, router_prediction or {}),
        vllm=vllm,
        correctness=(correctness if isinstance(correctness, CorrectnessSummary) else CorrectnessSummary(**correctness)),
        source_health=health,
        lifecycle=lifecycle if isinstance(lifecycle, LifecycleSummary) else LifecycleSummary(**lifecycle),
        run_wall_time_seconds=run_wall_time_seconds,
        request_throughput_per_second=requests.requests / duration if duration is not None else None,
        input_token_throughput_per_second=requests.input_tokens / duration if duration is not None else None,
        output_token_throughput_per_second=requests.output_tokens / duration if duration is not None else None,
        execution=_coerce_execution(execution),
        measurement=measurement,
    )

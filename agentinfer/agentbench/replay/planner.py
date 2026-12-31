# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Build and validate deterministic structural Replay plans."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

from .config import ReplayBenchConfig
from .sampler import sample_replay_sessions
from .schema import PromptKind, ReplayAnalysis, ReplayRequest, ReplaySession, SampledSession, required_request_keys
from .timing import (
    IntervalModel,
    backend_sampling_seed,
    build_interval_model,
    effective_interval_seconds,
)
from .unified_trace_ir import PromptReference, UnifiedTraceIR

logger = logging.getLogger(__name__)

LARGE_IDLE_GAP_WARNING_SECONDS = 300.0
_MAX_WARNING_REPRESENTATIVES = 5
ContextMode = Literal["none", "independent", "append", "trim", "reset"]
_CONTEXT_FREE_PROMPT_KINDS = frozenset({"lead_title", "lead_name"})

# Enumerated values a loaded plan must accept. These mirror the Literal
# contracts on the dataclass fields and are the fail-closed source of truth
# for ``from_dict`` so a corrupted artifact raises instead of round-tripping.
_CONTEXT_MODES = frozenset({"none", "independent", "append", "trim", "reset"})
_ACTOR_ROLES = frozenset({"lead", "subagent", "unknown"})
_NODE_TYPES = frozenset({"request", "timing_dependency"})
_INTERVAL_MODES = frozenset({"trace", "lognormal"})
_PROMPT_KINDS = frozenset({"lead_title", "lead_name", "lead_main", "subagent_first", "continuation", "none"})
# A timing node never issues a request, so its prompt kind is the neutral one.
# Narrowing this set means an artifact carrying a request-shaped kind on a
# timing node is rejected rather than silently reinterpreted.
_TIMING_PROMPT_KINDS = frozenset({"none"})
# Fields only a ``request`` node serializes. A timing node never issues a
# request, so ``to_dict`` omits them and ``from_dict`` rejects them rather than
# silently dropping whatever an artifact carries. ``prompt_kind`` and the actor
# identity are carried on timing nodes too and are validated separately.
_REQUEST_ONLY_NODE_FIELDS = frozenset(
    {
        "source_status",
        "prompt_recipe_key",
        "prompt_ref",
        "context_after",
        "context_mode",
        "planned_input_tokens",
        "planned_output_tokens",
        "source_output_tokens",
        "backend_sampling_seed",
        "response_validation",
        "effective_output_tokens",
        "source_prefix_tokens",
    }
)
# Fields a request node's ``to_dict`` writes unconditionally, several of them
# nullable. Their key must therefore be present in an artifact: a missing key is
# truncation, and defaulting it to null would silently change the plan (a dropped
# ``context_after`` turns a dependent request into a root one, and a dropped
# ``source_output_tokens`` changes the zero-output accounting in the run
# summary). ``send_after`` is required the same way but has its own accessor
# because it never carries a value-less meaning beyond ``null``.
# Both released versions that carry a Replay planner (0.2.0 onward) write all of
# them, so this rejects no artifact those versions produced.
_REQUEST_REQUIRED_NODE_FIELDS = (
    "prompt_recipe_key",
    "prompt_kind",
    "actor_id",
    "actor_role",
    "parent_actor_id",
    "context_after",
    "context_mode",
    "source_output_tokens",
    "backend_sampling_seed",
)
_RESPONSE_VALIDATIONS = frozenset({"exact_tokens"})
# ``prompt_calibration.status`` values the planner and runner actually write.
_CALIBRATION_STATUSES = frozenset({"pending", "active", "completed", "failed"})
_PLAN_KINDS = frozenset({"structural"})
_SCHEMA_VERSIONS = frozenset({"1", "2"})


@dataclass(frozen=True)
class ReplayPlanNode:
    """One request or timing dependency in a Replay task plan."""

    runtime_request_id: str
    source_key: str
    source_status: str
    prompt_recipe_key: str
    prompt_ref: PromptReference | None
    node_type: Literal["request", "timing_dependency"]
    prompt_kind: PromptKind
    actor_id: str
    actor_role: Literal["lead", "subagent", "unknown"]
    parent_actor_id: str | None
    send_after: str | None
    context_after: str | None
    context_mode: ContextMode
    effective_interval_seconds: float
    effective_duration_seconds: float | None
    planned_input_tokens: int | None
    planned_output_tokens: int | None
    backend_sampling_seed: int | None
    response_validation: Literal["exact_tokens"] | None = None
    source_prefix_tokens: int | None = None
    source_output_tokens: int | None = None
    source_request_purpose: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize only the materialized fields required to execute the node."""

        value: dict[str, object] = {
            "runtime_request_id": self.runtime_request_id,
            "source_key": self.source_key,
            "node_type": self.node_type,
            "send_after": self.send_after,
            "effective_interval_seconds": self.effective_interval_seconds,
        }
        if self.node_type == "timing_dependency":
            value["effective_duration_seconds"] = self.effective_duration_seconds
            # Emitted explicitly so the artifact round-trips losslessly. Omitting
            # it left a reloaded timing node reporting "none" regardless of the
            # build-time value, which made any aggregate over nodes diverge
            # between a run and the plan it wrote.
            value["prompt_kind"] = self.prompt_kind
            # Actor identity says which agent the wait belongs to. The executor
            # never reads it for a timing node (no request is issued), but it is
            # structural information about the workload, and dropping it made a
            # reloaded plan unable to answer "whose wait is this?".
            value["actor_id"] = self.actor_id
            value["actor_role"] = self.actor_role
            value["parent_actor_id"] = self.parent_actor_id
            return value

        value.update(
            {
                "prompt_recipe_key": self.prompt_recipe_key,
                "prompt_kind": self.prompt_kind,
                "actor_id": self.actor_id,
                "actor_role": self.actor_role,
                "parent_actor_id": self.parent_actor_id,
                "context_after": self.context_after,
                "context_mode": self.context_mode,
                "planned_input_tokens": self.planned_input_tokens,
                "planned_output_tokens": self.planned_output_tokens,
                "source_output_tokens": self.source_output_tokens,
                "backend_sampling_seed": self.backend_sampling_seed,
            }
        )
        if self.prompt_ref is not None:
            value["prompt_ref"] = self.prompt_ref.to_dict()
        if self.response_validation is not None:
            value["response_validation"] = self.response_validation
            if self.planned_output_tokens == 0:
                value["effective_output_tokens"] = self.planned_output_tokens
        if self.source_prefix_tokens is not None:
            value["source_prefix_tokens"] = self.source_prefix_tokens
        if self.source_request_purpose is not None:
            value["source_request_purpose"] = self.source_request_purpose
        return value

    @classmethod
    def from_dict(cls, value: object) -> ReplayPlanNode:
        """Reconstruct a node from a serialized plan artifact.

        Mirrors :meth:`to_dict` presence rules exactly: a ``timing_dependency``
        carries its clock/duration plus ``prompt_kind`` and actor identity, while
        a ``request`` carries the full materialized prompt/actor/context set.
        Fields the build path populates but ``to_dict`` omits are restored to
        execution-neutral defaults; the executor's send path never reads them for
        a loaded plan, and :func:`_validate_plan` is not re-run on load (it needs
        the original source).

        For a ``timing_dependency`` node those omitted fields are
        ``source_status`` and ``prompt_recipe_key``. The builder does set them
        there (they describe the source row the node was derived from), but a
        timing node never reaches the transport: the executor sleeps for its
        duration and completes without issuing a request, and the request-only
        prompt preparation never runs for it. Restoring them as neutral defaults
        is therefore observably equivalent at execution time, though a loaded
        timing node does not compare equal to its build-time original on those
        two fields.

        ``prompt_kind`` and the actor identity (``actor_id``, ``actor_role``,
        ``parent_actor_id``) are written by ``to_dict`` and parsed rather than
        defaulted, so an artifact carrying an unexpected value there is rejected
        instead of silently rewritten. A timing node written before one of those
        fields was carried omits the key entirely; that loads as the neutral
        value the previous loader used (``"none"``, ``""``, ``"unknown"``,
        ``None``), which is exact for ``prompt_kind`` -- a timing node can only
        hold ``"none"``.

        One presence exception, documented for the reviewer asking "why does
        this key not raise?": ``to_dict`` writes ``effective_output_tokens`` when
        ``planned_output_tokens == 0`` and ``response_validation`` is set;
        ``from_dict`` accepts it (it round-trips losslessly and ``to_dict``
        regenerates it) but deliberately ignores it -- ``planned_output_tokens``
        is the authoritative output target.
        """

        if not isinstance(value, dict):
            raise ValueError("plan node must be an object")
        node_type = value.get("node_type")
        if not isinstance(node_type, str) or node_type not in _NODE_TYPES:
            raise ValueError(f"node node_type must be one of {sorted(_NODE_TYPES)}")
        runtime_request_id = _node_str(value, "runtime_request_id")
        source_key = _node_str(value, "source_key")
        send_after = _node_required_key_optional_str(value, "send_after")
        effective_interval = _node_nonneg_finite(value, "effective_interval_seconds")

        if node_type == "timing_dependency":
            _reject_request_path_fields(value)
            return cls(
                runtime_request_id=runtime_request_id,
                source_key=source_key,
                source_status="unknown",
                prompt_recipe_key="",
                prompt_ref=None,
                node_type=node_type,
                prompt_kind=_timing_prompt_kind(value),
                actor_id=_timing_actor_field(value, "actor_id"),
                actor_role=_timing_actor_role(value),
                parent_actor_id=_timing_actor_field(value, "parent_actor_id", nullable=True),
                send_after=send_after,
                context_after=None,
                context_mode="none",
                effective_interval_seconds=effective_interval,
                effective_duration_seconds=_node_nonneg_finite(value, "effective_duration_seconds"),
                planned_input_tokens=None,
                planned_output_tokens=None,
                backend_sampling_seed=None,
            )

        prompt_ref = value.get("prompt_ref")
        # Nullable, but unconditionally written by ``to_dict``: a missing key is
        # a truncated artifact, not "no value". Reading it as null would, for
        # ``context_after``, silently turn a dependent request into a root one.
        for field in _REQUEST_REQUIRED_NODE_FIELDS:
            _require_key(value, field)
        context_after = _node_optional_str(value, "context_after")
        planned_input_tokens = _node_required_nonneg_int(value, "planned_input_tokens")
        planned_output_tokens = _node_required_nonneg_int(value, "planned_output_tokens")
        backend_sampling_seed = _node_optional_nonneg_int(value, "backend_sampling_seed")
        source_prefix_tokens = _node_optional_nonneg_int(value, "source_prefix_tokens")
        source_output_tokens = _node_optional_nonneg_int(value, "source_output_tokens")
        response_validation = value.get("response_validation")
        if response_validation is not None and (
            not isinstance(response_validation, str) or response_validation not in _RESPONSE_VALIDATIONS
        ):
            raise ValueError(f"node response_validation must be one of {sorted(_RESPONSE_VALIDATIONS)}")

        return cls(
            runtime_request_id=runtime_request_id,
            source_key=source_key,
            source_status="unknown",
            prompt_recipe_key=_node_str(value, "prompt_recipe_key"),
            prompt_ref=PromptReference.from_dict(prompt_ref) if prompt_ref is not None else None,
            node_type=node_type,
            prompt_kind=_node_enum(value, "prompt_kind", _PROMPT_KINDS),
            actor_id=_node_str(value, "actor_id"),
            actor_role=_node_enum(value, "actor_role", _ACTOR_ROLES),
            parent_actor_id=_node_optional_str(value, "parent_actor_id"),
            send_after=send_after,
            context_after=context_after,
            context_mode=_node_enum(value, "context_mode", _CONTEXT_MODES),
            effective_interval_seconds=effective_interval,
            effective_duration_seconds=None,
            planned_input_tokens=planned_input_tokens,
            planned_output_tokens=planned_output_tokens,
            backend_sampling_seed=backend_sampling_seed,
            response_validation=response_validation,
            source_prefix_tokens=source_prefix_tokens,
            source_output_tokens=source_output_tokens,
        )


@dataclass(frozen=True)
class ReplayTaskPlan:
    """One sampled source session materialized as a Replay task."""

    task_id: str
    task_index: int
    sample_ordinal: int
    runtime_session_id: str
    source_session_id: str
    source_task_id: str | None
    requests: tuple[ReplayPlanNode, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize the task and its request nodes for JSON artifacts."""

        return {
            "task_id": self.task_id,
            "task_index": self.task_index,
            "sample_ordinal": self.sample_ordinal,
            "runtime_session_id": self.runtime_session_id,
            "source_session_id": self.source_session_id,
            "source_task_id": self.source_task_id,
            "requests": [request.to_dict() for request in self.requests],
        }

    @classmethod
    def from_dict(cls, value: object) -> ReplayTaskPlan:
        """Reconstruct one task plan from its serialized form.

        ``source_task_id`` is nullable but always written, so its key must be
        present for the same reason as the request-node fields: a truncated
        artifact must not read as "this session has no source task id".
        """

        if not isinstance(value, dict):
            raise ValueError("task plan must be an object")
        requests = value.get("requests")
        if not isinstance(requests, list):
            raise ValueError(f"task {value.get('task_id')!r} requests must be a list")
        _require_key(value, "source_task_id")
        return cls(
            task_id=_node_str(value, "task_id"),
            task_index=_nonneg_int_field(value, "task_index"),
            sample_ordinal=_nonneg_int_field(value, "sample_ordinal"),
            runtime_session_id=_node_str(value, "runtime_session_id"),
            source_session_id=_node_str(value, "source_session_id"),
            source_task_id=_node_optional_str(value, "source_task_id"),
            requests=tuple(ReplayPlanNode.from_dict(node) for node in requests),
        )


@dataclass(frozen=True)
class ReplayPlan:
    """A validated deterministic Replay workload plan."""

    schema_version: Literal["1", "2"]
    plan_kind: Literal["structural"]
    planner_version: str
    execution_ready: bool
    execution_unavailable_reason: str | None
    source: str
    source_sha256: str
    source_bundle_sha256: str | None
    source_sessions: int
    replayable_source_sessions: int
    sample_seed: int
    plan_namespace: str
    workload_fingerprint: str
    prompt_calibration: dict[str, str | None]
    interval_model: IntervalModel
    tasks: tuple[ReplayTaskPlan, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize the complete plan while preserving its artifact schema."""

        value = {
            "schema_version": self.schema_version,
            "plan_kind": self.plan_kind,
            "planner_version": self.planner_version,
            "execution_ready": self.execution_ready,
            "execution_unavailable_reason": self.execution_unavailable_reason,
            "source": self.source,
            "source_sha256": self.source_sha256,
            "source_bundle_sha256": self.source_bundle_sha256,
            "source_sessions": self.source_sessions,
            "replayable_source_sessions": self.replayable_source_sessions,
            "sample_seed": self.sample_seed,
            "plan_namespace": self.plan_namespace,
            "workload_fingerprint": self.workload_fingerprint,
            "prompt_calibration": dict(self.prompt_calibration),
            "interval_model": self.interval_model.to_dict(),
            "tasks": [task.to_dict() for task in self.tasks],
        }
        return value

    @classmethod
    def from_dict(cls, value: object) -> ReplayPlan:
        """Reconstruct a plan from its serialized artifact.

        Fail-closed on every field; callers must still run
        :func:`validate_loaded_plan` for cross-field invariants (reference
        closure, acyclicity, session uniqueness) that per-field parsing cannot
        see.
        """

        if not isinstance(value, dict):
            raise ValueError("replay plan must be an object")
        schema_version = value.get("schema_version")
        if not isinstance(schema_version, str) or schema_version not in _SCHEMA_VERSIONS:
            raise ValueError(f"plan schema_version must be one of {sorted(_SCHEMA_VERSIONS)}")
        plan_kind = value.get("plan_kind")
        if not isinstance(plan_kind, str) or plan_kind not in _PLAN_KINDS:
            raise ValueError(f"plan plan_kind must be one of {sorted(_PLAN_KINDS)}")
        execution_ready = value.get("execution_ready")
        if not isinstance(execution_ready, bool):
            raise ValueError("plan execution_ready must be a boolean")
        prompt_calibration = value.get("prompt_calibration")
        if not isinstance(prompt_calibration, dict):
            raise ValueError("plan prompt_calibration must be an object")
        tasks = value.get("tasks")
        if not isinstance(tasks, list):
            raise ValueError("plan tasks must be a list")
        # Nullable plan-level fields written unconditionally by ``to_dict``.
        for field in ("execution_unavailable_reason", "source_bundle_sha256"):
            _require_key(value, field)
        return cls(
            schema_version=schema_version,
            plan_kind=plan_kind,
            planner_version=_str_field(value, "planner_version"),
            execution_ready=execution_ready,
            execution_unavailable_reason=_opt_str_field(value, "execution_unavailable_reason"),
            source=_str_field(value, "source"),
            source_sha256=_str_field(value, "source_sha256"),
            source_bundle_sha256=_opt_str_field(value, "source_bundle_sha256"),
            source_sessions=_nonneg_int_field(value, "source_sessions"),
            replayable_source_sessions=_nonneg_int_field(value, "replayable_source_sessions"),
            sample_seed=_int_field(value, "sample_seed"),
            plan_namespace=_str_field(value, "plan_namespace"),
            workload_fingerprint=_str_field(value, "workload_fingerprint"),
            prompt_calibration=dict(prompt_calibration),
            interval_model=_interval_model_from_dict(value.get("interval_model")),
            tasks=tuple(ReplayTaskPlan.from_dict(task) for task in tasks),
        )

    @classmethod
    def load(cls, path: str | Path) -> ReplayPlan:
        """Load and structurally validate a plan from a ``replay-plan.json`` file.

        This is the convenience entry for resuming from disk; it reads the
        JSON, reconstructs the plan, and runs :func:`validate_loaded_plan`.
        The plan it returns is the structural artifact -- execution readiness
        and Prompt calibration are still established by the runner, not here.
        """

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        plan = cls.from_dict(data)
        validate_loaded_plan(plan)
        return plan


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _workload_config(config: ReplayBenchConfig, planner_version: str) -> dict[str, object]:
    replay = config.replay.model_dump(mode="json")
    replay.pop("trace_path", None)
    replay.pop("program_release_path", None)
    if config.replay.trace_type != "agentX":
        replay.pop("max_inflight_requests", None)
    if config.replay.trace_gap_scale is None:
        replay.pop("trace_gap_scale", None)
    if config.replay.max_replay_idle_seconds is None:
        replay.pop("max_replay_idle_seconds", None)
    return {
        "task_num": config.experiment.task_num,
        "max_concurrency": config.experiment.max_concurrency,
        "model": config.backend.model,
        "chat_template_kwargs": config.backend.chat_template_kwargs,
        "replay": replay,
        "sampler_version": "agentinfer-replay-sampler",
        "planner_version": planner_version,
    }


def _required_requests(session: ReplaySession) -> tuple[ReplayRequest, ...]:
    required = required_request_keys(session)
    return tuple(request for request in session.requests if request.key in required)


def _runtime_request_id(runtime_session_id: str, source_key: str) -> str:
    return str(uuid.uuid5(uuid.UUID(runtime_session_id), source_key))


def _context_plan(
    config: ReplayBenchConfig,
    request: ReplayRequest,
    token_targets: dict[str, tuple[int | None, int | None]],
) -> tuple[str | None, ContextMode]:
    """Choose the context predecessor and mode using source token targets."""

    source_context = request.context_after
    if request.replay_kind != "request":
        return source_context, "none"
    if config.replay.prompt_shape in {"inferact_synthetic", "tracelab_synthetic"}:
        if source_context is None:
            return None, "independent"
        return source_context, "append"
    if source_context is None or request.prompt_kind in _CONTEXT_FREE_PROMPT_KINDS:
        return None, "independent"
    if config.replay.context_adjustment_mode == "strict":
        return source_context, "append"

    target_input, _ = token_targets[request.key]
    context_input, context_output = token_targets[source_context]
    assert target_input is not None
    assert context_input is not None
    assert context_output is not None
    extra_tokens = (
        config.replay.extra_system_tokens(request.key, request.actor_role) if config.replay.uses_token_ids else 0
    )
    deficit = max(0, context_input + context_output + extra_tokens - target_input)
    if deficit == 0:
        return source_context, "append"
    if deficit <= config.replay.context_micro_trim_limit(target_input):
        return source_context, "trim"
    return None, "reset"


@dataclass(frozen=True)
class _LongWaitSample:
    """One runtime-only record of a long planned wait or placeholder duration."""

    seconds: float
    node_type: Literal["request", "timing_dependency"]
    runtime_request_id: str
    task_id: str
    session_id: str
    dependency_kind: str | None = None

    def format_entry(self) -> str:
        """Render one representative node using runtime identifiers only."""

        details = (
            f"{self.node_type} {self.runtime_request_id} "
            f"({self.seconds:.1f}s, task_id={self.task_id}, session_id={self.session_id}"
        )
        if self.dependency_kind is not None:
            details += f", dependency_kind={self.dependency_kind}"
        return f"{details})"


class _LongWaitBucket:
    """Track total count, maximum duration, and top representative nodes."""

    def __init__(self, limit: int = _MAX_WARNING_REPRESENTATIVES) -> None:
        self._limit = limit
        self.count = 0
        self.max_seconds = 0.0
        self._samples: list[_LongWaitSample] = []

    def record(self, sample: _LongWaitSample) -> None:
        self.count += 1
        if sample.seconds > self.max_seconds:
            self.max_seconds = sample.seconds
        self._samples.append(sample)
        self._samples.sort(key=lambda item: (-item.seconds, item.task_id, item.runtime_request_id))
        if len(self._samples) > self._limit:
            del self._samples[self._limit :]

    def top_samples(self) -> tuple[_LongWaitSample, ...]:
        return tuple(self._samples)


def _emit_wait_bucket(
    bucket: _LongWaitBucket,
    *,
    noun_singular: str,
    noun_plural: str,
    guidance: str,
) -> None:
    if bucket.count == 0:
        return
    noun = noun_singular if bucket.count == 1 else noun_plural
    samples = bucket.top_samples()
    preview = "; ".join(sample.format_entry() for sample in samples)
    extra = bucket.count - len(samples)
    suffix = f"; +{extra} more" if extra > 0 else ""
    logger.warning(
        "Replay plan contains %d %s exceeding %.0fs (max=%.1fs; examples: %s%s); "
        "%s; inspect replay-plan.json by runtime_request_id for full details",
        bucket.count,
        noun,
        LARGE_IDLE_GAP_WARNING_SECONDS,
        bucket.max_seconds,
        preview,
        suffix,
        guidance,
    )


class _PlanTimingWarnings:
    """Aggregate long planned waits and placeholder durations across a plan."""

    def __init__(self) -> None:
        self.trace_gaps = _LongWaitBucket()
        self.lognormal_gaps = _LongWaitBucket()
        self.placeholder_durations = _LongWaitBucket()

    def record_task(
        self,
        task: ReplayTaskPlan,
        requests: tuple[ReplayRequest, ...],
        interval_mode: str,
    ) -> None:
        for node, request in zip(task.requests, requests, strict=True):
            if node.effective_interval_seconds > LARGE_IDLE_GAP_WARNING_SECONDS:
                sample = _LongWaitSample(
                    seconds=node.effective_interval_seconds,
                    node_type=node.node_type,
                    runtime_request_id=node.runtime_request_id,
                    task_id=task.task_id,
                    session_id=task.runtime_session_id,
                    dependency_kind=request.dependency_kind,
                )
                bucket = (
                    self.lognormal_gaps
                    if interval_mode == "lognormal" and request.dependency_kind == "same_agent"
                    else self.trace_gaps
                )
                bucket.record(sample)
            if (
                node.node_type == "timing_dependency"
                and node.effective_duration_seconds is not None
                and node.effective_duration_seconds > LARGE_IDLE_GAP_WARNING_SECONDS
            ):
                self.placeholder_durations.record(
                    _LongWaitSample(
                        seconds=node.effective_duration_seconds,
                        node_type=node.node_type,
                        runtime_request_id=node.runtime_request_id,
                        task_id=task.task_id,
                        session_id=task.runtime_session_id,
                    )
                )

    def emit(self) -> None:
        _emit_wait_bucket(
            self.trace_gaps,
            noun_singular="planned pre-request idle gap from historical trace timing",
            noun_plural="planned pre-request idle gaps from historical trace timing",
            guidance=(
                "set replay.trace_gap_scale or replay.max_replay_idle_seconds to scale or cap historical trace gaps"
            ),
        )
        _emit_wait_bucket(
            self.lognormal_gaps,
            noun_singular="planned pre-request idle gap from lognormal same-agent sampling",
            noun_plural="planned pre-request idle gaps from lognormal same-agent sampling",
            guidance=(
                "set replay.max_replay_idle_seconds or adjust replay.interval_lognormal anchors "
                "(p50_seconds/p95_seconds/p99_seconds) to bound sampled same-agent gaps"
            ),
        )
        _emit_wait_bucket(
            self.placeholder_durations,
            noun_singular="timing_dependency placeholder simulated duration",
            noun_plural="timing_dependency placeholder simulated durations",
            guidance=(
                "replay.max_replay_idle_seconds caps only pre-request waits (effective_interval_seconds) "
                "and does not cap timing_dependency simulated durations (effective_duration_seconds)"
            ),
        )


def _task_plan(
    config: ReplayBenchConfig,
    sampled: SampledSession,
    interval_model: IntervalModel,
    warnings: _PlanTimingWarnings | None = None,
) -> ReplayTaskPlan:
    task_id = f"replay-{sampled.task_index:06d}"
    requests = _required_requests(sampled.source)
    token_targets = {request.key: (request.input_tokens, request.output_tokens) for request in requests}
    nodes: list[ReplayPlanNode] = []
    for request in requests:
        context_after, context_mode = _context_plan(
            config,
            request,
            token_targets,
        )
        planned_input_tokens, planned_output_tokens = token_targets[request.key]
        if config.replay.prompt_shape == "agentX_snapshot" and planned_output_tokens == 0:
            planned_output_tokens = 1
        runtime_request_id = _runtime_request_id(
            sampled.runtime_session_id,
            request.key,
        )
        interval = effective_interval_seconds(
            config.replay,
            request,
            interval_model,
            sampled.runtime_session_id,
        )
        nodes.append(
            ReplayPlanNode(
                runtime_request_id=runtime_request_id,
                source_key=request.key,
                source_status=request.historical_status,
                prompt_recipe_key=request.prompt_recipe_key,
                prompt_ref=request.prompt_ref,
                node_type=request.replay_kind,
                prompt_kind=request.prompt_kind,
                actor_id=request.actor_id,
                actor_role=request.actor_role,
                parent_actor_id=request.parent_actor_id,
                send_after=request.send_after,
                context_after=context_after,
                context_mode=context_mode,
                effective_interval_seconds=interval,
                effective_duration_seconds=(
                    (request.finished_at - request.started_at).total_seconds()
                    if request.replay_kind == "timing_dependency"
                    else None
                ),
                planned_input_tokens=planned_input_tokens,
                planned_output_tokens=planned_output_tokens,
                source_output_tokens=request.source_output_tokens,
                backend_sampling_seed=(
                    backend_sampling_seed(
                        config.replay,
                        request,
                        sampled.runtime_session_id,
                    )
                    if request.replay_kind == "request"
                    else None
                ),
                response_validation="exact_tokens" if config.replay.uses_token_ids else None,
                source_prefix_tokens=(
                    request.source_cached_tokens if config.replay.prompt_shape == "tracelab_synthetic" else None
                ),
                source_request_purpose=request.source_request_purpose,
            )
        )
    task = ReplayTaskPlan(
        task_id=task_id,
        task_index=sampled.task_index,
        sample_ordinal=sampled.sample_ordinal,
        runtime_session_id=sampled.runtime_session_id,
        source_session_id=sampled.source.source_session_id,
        source_task_id=sampled.source.source_task_id,
        requests=tuple(nodes),
    )
    if warnings is not None:
        warnings.record_task(task, requests, config.replay.interval_mode)
    return task


def _validate_acyclic(nodes: Iterable[ReplayPlanNode]) -> None:
    """Check that the full wait-for graph (``send_after`` + ``context_after``) is acyclic.

    A cycle through either reference type deadlocks the executor: the node
    waits on its predecessor's completion while that predecessor (directly
    or transitively) waits on it. ``context_after`` self-references are the
    simplest instance -- the node would wait on its own completion.
    """

    by_key = {node.source_key: node for node in nodes}
    edges = {
        key: tuple(dep for dep in (node.send_after, node.context_after) if dep is not None)
        for key, node in by_key.items()
    }
    # Iterative depth-first search with an explicit stack. The recursive form
    # depended on the nodes happening to be ordered predecessor-first: a valid
    # 1000-request chain loads when it is written in build order and raises
    # ``RecursionError`` when the same chain is serialized in reverse. Node order
    # does not change the dependency graph, so it must not change the verdict,
    # and the interpreter's recursion limit is not a property of the plan.
    #
    # Frames are ``(key, index of the next predecessor to follow)``; the stack
    # itself is the current path, so the cycle message is formed from it without
    # copying a path tuple per edge.
    visited: set[str] = set()
    on_path: set[str] = set()
    for root in by_key:
        if root in visited:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        on_path.add(root)
        while stack:
            key, index = stack[-1]
            predecessors = edges[key]
            if index < len(predecessors):
                stack[-1] = (key, index + 1)
                predecessor = predecessors[index]
                if predecessor in on_path:
                    cycle = [frame[0] for frame in stack] + [predecessor]
                    start = cycle.index(predecessor)
                    raise ValueError(f"dependency cycle detected: {' -> '.join(cycle[start:])}")
                if predecessor not in visited:
                    stack.append((predecessor, 0))
                    on_path.add(predecessor)
                continue
            stack.pop()
            on_path.discard(key)
            visited.add(key)


def _validate_task(
    task: ReplayTaskPlan, *, allow_unknown_context: bool = False, allow_hash_snapshot: bool = False
) -> None:
    nodes = task.requests
    keys = [node.source_key for node in nodes]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate source request key in {task.task_id}")
    runtime_ids = [node.runtime_request_id for node in nodes]
    if len(runtime_ids) != len(set(runtime_ids)):
        raise ValueError(f"duplicate runtime request id in {task.task_id}")
    by_key = {node.source_key: node for node in nodes}
    for node in nodes:
        for field, reference in (
            ("send_after", node.send_after),
            ("context_after", node.context_after),
            ("prompt_recipe_key", node.prompt_recipe_key),
        ):
            if field == "prompt_recipe_key" and allow_hash_snapshot:
                if not reference.isdecimal():
                    raise ValueError("hash snapshot prompt_recipe_key must be a byte offset")
                continue
            if reference is not None and reference not in by_key:
                raise ValueError(f"{field} reference {reference} is missing in {task.task_id}")
        if node.node_type == "request":
            if not isinstance(node.planned_input_tokens, int) or node.planned_input_tokens <= 0:
                raise ValueError("real Replay request has no positive input target")
            minimum_output = 0 if allow_unknown_context else 1
            if not isinstance(node.planned_output_tokens, int) or node.planned_output_tokens < minimum_output:
                raise ValueError("real Replay request has an invalid output target")
            if node.source_prefix_tokens is not None and (
                node.source_prefix_tokens < 0 or node.source_prefix_tokens > node.planned_input_tokens
            ):
                raise ValueError("TraceLab prefix_tokens must fit the input target")
        interval = node.effective_interval_seconds
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("Replay interval must be finite and non-negative")
        context_after = node.context_after
        if context_after is not None:
            context = by_key[context_after]
            if context.actor_id != node.actor_id:
                raise ValueError("context_after must reference the same actor")
            # TraceLab has no historical success evidence; execution still requires a live success.
            allowed_statuses = {"success", "unknown"} if allow_unknown_context else {"success"}
            if context.source_status not in allowed_statuses:
                raise ValueError("context_after must reference a source success")
        if node.context_mode in {"independent", "reset"} and context_after is not None:
            raise ValueError(f"{node.context_mode} context must not reference context_after")
        if node.context_mode in {"append", "trim"} and context_after is None:
            raise ValueError(f"{node.context_mode} context requires context_after")
    _validate_acyclic(nodes)


def _node_str(node: dict[str, object], field: str) -> str:
    value = node.get(field)
    if not isinstance(value, str):
        raise ValueError(f"node {field} must be a string")
    return value


def _node_optional_str(node: dict[str, object], field: str) -> str | None:
    value = node.get(field)
    if value is None or isinstance(value, str):
        return value
    raise ValueError(f"node {field} must be a string or null")


def _node_enum(node: dict[str, object], field: str, allowed: frozenset[str]) -> str:
    value = node.get(field)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"node {field} must be one of {sorted(allowed)}")
    return value


def _reject_request_path_fields(node: dict[str, object]) -> None:
    """Reject request-only fields on a ``timing_dependency`` node.

    ``to_dict`` never writes these for a timing node, so a well-formed artifact
    cannot contain them. A hand-edited or future-artifact plan that does is
    rejected instead of having the values silently discarded -- discarding them
    would accept an artifact whose content disagrees with what loads. The set is
    deliberately request-path only: ``prompt_kind`` is carried and validated
    separately, and ``effective_duration_seconds`` is the timing node's own.
    """

    present = sorted(field for field in _REQUEST_ONLY_NODE_FIELDS if field in node)
    if present:
        raise ValueError(f"timing_dependency node must not carry request fields: {', '.join(present)}")


def _timing_actor_field(node: dict[str, object], field: str, *, nullable: bool = False) -> str | None:
    """Read a timing node's actor field, defaulting an absent key.

    Artifacts written before actor identity was carried on timing nodes omit the
    key; they load with the same neutral defaults the previous loader used
    (``""`` for ``actor_id``, ``None`` for ``parent_actor_id``). Once present the
    value is validated strictly, so a malformed identity still fails closed.
    """

    if field not in node:
        return None if nullable else ""
    return _node_optional_str(node, field) if nullable else _node_str(node, field)


def _timing_actor_role(node: dict[str, object]) -> str:
    """Read a timing node's ``actor_role``, defaulting an absent key to ``unknown``."""

    if "actor_role" not in node:
        return "unknown"
    return _node_enum(node, "actor_role", _ACTOR_ROLES)


def _timing_prompt_kind(node: dict[str, object]) -> str:
    """Read a timing node's ``prompt_kind``, defaulting an absent key to ``none``.

    Artifacts written before the field was carried on timing nodes omit it; a
    timing node can only hold the neutral kind, so the default is exact rather
    than a guess. Once present, the value is validated strictly.
    """

    if "prompt_kind" not in node:
        return "none"
    return _node_enum(node, "prompt_kind", _TIMING_PROMPT_KINDS)


def _node_finite(node: dict[str, object], field: str) -> float:
    value = node.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"node {field} must be a finite number")
    return float(value)


def _node_nonneg_finite(node: dict[str, object], field: str) -> float:
    value = _node_finite(node, field)
    if value < 0:
        raise ValueError(f"node {field} must be non-negative")
    return value


def _node_optional_nonneg_int(node: dict[str, object], field: str) -> int | None:
    value = node.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"node {field} must be a non-negative integer or null")
    return value


def _node_required_nonneg_int(node: dict[str, object], field: str) -> int:
    value = _node_optional_nonneg_int(node, field)
    if value is None:
        raise ValueError(f"node {field} is required and must be a non-negative integer")
    return value


def _node_required_key_optional_str(node: dict[str, object], field: str) -> str | None:
    if field not in node:
        raise ValueError(f"node {field} key must be present (use null for no reference)")
    value = node[field]
    if value is not None and not isinstance(value, str):
        raise ValueError(f"node {field} must be a string or null")
    return value


def _require_key(value: dict[str, object], field: str) -> None:
    """Require a key ``to_dict`` always writes, without constraining its value.

    Same rule as :func:`_node_required_key_optional_str` for fields read by an
    accessor that already validates the value: absence and an explicit null mean
    different things, so a truncated artifact must not be read as "the field is
    null". Only for unconditional ``to_dict`` output -- conditionally emitted
    fields (``prompt_ref``, ``response_validation``, ``effective_output_tokens``,
    ``source_prefix_tokens``) legitimately omit the key and stay optional.
    """

    if field not in value:
        raise ValueError(f"{field} key must be present (use null for no value)")


def _str_field(plan: dict[str, object], field: str) -> str:
    value = plan.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"plan {field} must be a non-empty string")
    return value


def _opt_str_field(plan: dict[str, object], field: str) -> str | None:
    value = plan.get(field)
    if value is None or isinstance(value, str):
        return value
    raise ValueError(f"plan {field} must be a string or null")


def _nonneg_int_field(plan: dict[str, object], field: str) -> int:
    value = plan.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"plan {field} must be a non-negative integer")
    return value


def _int_field(plan: dict[str, object], field: str) -> int:
    value = plan.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"plan {field} must be an integer")
    return value


def _opt_finite_field(plan: dict[str, object], field: str) -> float | None:
    value = plan.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"plan interval_model {field} must be a finite number or null")
    return float(value)


def _opt_positive_field(plan: dict[str, object], field: str) -> float | None:
    value = _opt_finite_field(plan, field)
    if value is not None and value <= 0:
        raise ValueError(f"plan interval_model {field} must be positive when present")
    return value


def _opt_float_map_field(plan: dict[str, object], field: str) -> dict[str, float] | None:
    value = plan.get(field)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"plan interval_model {field} must be an object or null")
    checked: dict[str, float] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"plan interval_model {field} keys must be non-empty strings")
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"plan interval_model {field}.{key} must be a finite number")
        checked[key] = float(item)
    return checked


def _interval_model_from_dict(value: object) -> IntervalModel:
    """Reconstruct an :class:`IntervalModel` from ``IntervalModel.to_dict()``.

    ``IntervalModel.to_dict`` is ``asdict(self)``; any field not declared on the
    dataclass (or a mistyped value) is rejected so a drifted artifact cannot
    load silently. Every field is validated: ``mode`` is checked against the
    interval modes the config layer accepts, and the remaining fields are
    type-checked with the same rules ``IntervalModel`` construction would
    enforce if the dataclass were not frozen.

    The mode's own required fields are then checked against what the interval
    sampler actually reads. ``build_interval_model`` emits ``mu`` and ``sigma``
    for ``lognormal`` and leaves every fit field null for ``trace``, so an
    artifact with the mode and its parameters out of step is rejected here
    rather than at the first mid-run ``effective_interval_seconds`` call --
    :func:`timing.effective_interval_seconds` asserts ``mu``/``sigma`` are not
    ``None`` and would fail only once execution had already started.
    """

    if not isinstance(value, dict):
        raise ValueError("plan interval_model must be an object")
    known = {item.name for item in fields(IntervalModel)}
    for key in value:
        if key not in known:
            raise ValueError(f"interval_model has unknown field {key!r}")
    mode = _node_enum(value, "mode", _INTERVAL_MODES)
    mu = _opt_finite_field(value, "mu")
    sigma = _opt_positive_field(value, "sigma")
    if mode == "lognormal":
        if mu is None or sigma is None:
            raise ValueError("interval_model mode 'lognormal' requires both mu and sigma")
    elif mu is not None or sigma is not None:
        # ``trace`` samples the recorded gap directly; a mu/sigma here means the
        # artifact was built by a different mode than it claims.
        raise ValueError("interval_model mode 'trace' must not carry mu or sigma")
    return IntervalModel(
        mode=mode,
        fit_version=_str_field(value, "fit_version"),
        mu=mu,
        sigma=sigma,
        anchors=_opt_float_map_field(value, "anchors"),
        anchor_predictions=_opt_float_map_field(value, "anchor_predictions"),
        anchor_residual_ratios=_opt_float_map_field(value, "anchor_residual_ratios"),
        log_space_rmse=_opt_finite_field(value, "log_space_rmse"),
        mean_predicted=_opt_finite_field(value, "mean_predicted"),
        u_clamp=_opt_finite_field(value, "u_clamp"),
        cdf_version=_opt_str_field(value, "cdf_version"),
    )


def validate_loaded_plan(plan: ReplayPlan) -> None:
    """Structurally validate a plan reconstructed via ``ReplayPlan.from_dict``.

    This is the load-time counterpart to :func:`_validate_plan`. It checks the
    facts recoverable from the serialized artifact alone -- type/enum
    well-formedness (already enforced by ``from_dict``), reference closure,
    ``send_after`` acyclicity, and node target sanity. It intentionally does
    **not** re-run :func:`_validate_plan`: that pass needs the original source
    (``source_status``, context token targets, hash-snapshot offsets) which a
    standalone artifact does not carry. Likewise it does not re-derive
    ``workload_fingerprint``/``plan_namespace`` -- both embed the build-time
    workload config, so they are checked for presence only; build-side stability
    is already covered by the existing planner tests.

    Each node-level rule in :func:`_validate_task` is either mirrored here or
    listed below as not recoverable from the artifact, so the two validators do
    not drift apart a check at a time:

    - ``planned_output_tokens >= 1`` is enforced for ``schema_version == "1"``
      only. The exemption exists for the trace-record shapes (TraceLab
      structural plans legitimately allow a zero output target), and every
      builder that writes those emits schema 2, which the artifact records. The
      build-time ``allow_unknown_context`` flag is not needed: schema 1 plus a
      zero output target is not a combination any builder can produce.
    - ``context_after`` must reference a source ``success`` is **not** enforced:
      ``from_dict`` restores ``source_status="unknown"`` for every node, so the
      check would be vacuous. Everything about the target that *is* recoverable
      -- it exists, it is a request node, and it carries the same actor -- is
      checked.
    - ``prompt_recipe_key`` must name an existing source key is **not** enforced:
      under ``allow_hash_snapshot`` (AgentX) the field holds the byte offset of
      a snapshot inside the bundle, not a source key, and the artifact does not
      record which prompt shape built it -- the executor picks the reader from
      the run-time config. A membership check here would reject every AgentX
      plan, so the rule stays build-time only. The part that *is* mode-neutral
      -- the key must be non-empty -- is enforced, along with the other
      identity fields.
    """

    if plan.plan_kind not in _PLAN_KINDS:
        raise ValueError(f"plan plan_kind must be one of {sorted(_PLAN_KINDS)}")
    if plan.schema_version not in _SCHEMA_VERSIONS:
        raise ValueError(f"plan schema_version must be one of {sorted(_SCHEMA_VERSIONS)}")
    if not isinstance(plan.workload_fingerprint, str) or not plan.workload_fingerprint:
        raise ValueError("plan workload_fingerprint must be a non-empty string")
    if not isinstance(plan.plan_namespace, str) or not plan.plan_namespace:
        raise ValueError("plan plan_namespace must be a non-empty string")
    if not isinstance(plan.prompt_calibration, dict):
        raise ValueError("plan prompt_calibration must be an object")
    if not plan.tasks:
        raise ValueError("plan must have at least one task")
    # ``execution_ready`` and its reason are written as a pair by both builders
    # (the planner leaves ``False`` with an explanation; the runner replaces both
    # together). One flipped without the other describes a plan that is claimed
    # runnable and simultaneously declared unbuildable.
    if plan.execution_ready and plan.execution_unavailable_reason is not None:
        raise ValueError("plan execution_ready=True must not carry an execution_unavailable_reason")
    if not plan.execution_ready and not plan.execution_unavailable_reason:
        raise ValueError("plan execution_ready=False requires an execution_unavailable_reason")
    # ``prompt_calibration.status`` is the only key the runner rewrites
    # (``pending`` -> ``active`` -> ``completed``/``failed``); an unknown value
    # would make a reloaded artifact report a state no run can produce.
    status = plan.prompt_calibration.get("status")
    # ``from_dict`` copies the calibration mapping through without inspecting
    # it, so a hand-edited artifact can carry ``[]`` or ``{}`` here. The
    # membership test alone would raise ``TypeError: unhashable type`` for those,
    # which contradicts the documented ``ValueError`` contract and slips past a
    # caller that catches what the docstring promises.
    if not isinstance(status, str) or status not in _CALIBRATION_STATUSES:
        raise ValueError(f"plan prompt_calibration.status must be one of {sorted(_CALIBRATION_STATUSES)}")
    # Both counts are reported as coverage, and a plan claiming more replayable
    # sessions than it saw is impossible for any builder to have written.
    if plan.replayable_source_sessions > plan.source_sessions:
        raise ValueError("plan replayable_source_sessions must not exceed source_sessions")

    runtime_sessions: set[str] = set()
    task_indexes: set[int] = set()
    task_ids: set[str] = set()
    runtime_request_ids: set[str] = set()
    sampled_sessions: set[tuple[str, int]] = set()
    for task in plan.tasks:
        if task.task_index < 0:
            raise ValueError(f"task {task.task_id} task_index must be non-negative")
        # task_id is derived from task_index by the planner and becomes the
        # result row's instance_id, so two tasks sharing an index are
        # indistinguishable once executed.
        if task.task_index in task_indexes:
            raise ValueError(f"task {task.task_id} task_index {task.task_index} must be unique")
        task_indexes.add(task.task_index)
        # The builder derives task_id from task_index, but the loader reads the
        # two fields independently, so an edited artifact can pair a distinct
        # index with a repeated or empty id. Both land in the result row, so
        # they are checked in their own right rather than inferred from the
        # index check above.
        if not task.task_id:
            raise ValueError(f"task at index {task.task_index} task_id must be non-empty")
        if task.task_id in task_ids:
            raise ValueError(f"task task_id {task.task_id!r} must be unique")
        task_ids.add(task.task_id)
        # Both identity fields are written non-empty by every planning path and
        # both end up in report rows: an empty runtime session id collapses the
        # per-session grouping, and an empty source session id makes distinct
        # draws indistinguishable in the trace-coverage report.
        for field in ("runtime_session_id", "source_session_id"):
            if not getattr(task, field):
                raise ValueError(f"task {task.task_id} {field} must be non-empty")
        if task.runtime_session_id in runtime_sessions:
            raise ValueError("runtime session ids must be unique")
        runtime_sessions.add(task.runtime_session_id)
        # ``(source_session_id, sample_ordinal)`` is what the sampler feeds into
        # ``runtime_session_id``, so a repeated pair means two tasks describe the
        # same draw of the same session -- the second adds no coverage while the
        # task counts and workload fingerprint say it does.
        sampled = (task.source_session_id, task.sample_ordinal)
        if sampled in sampled_sessions:
            raise ValueError(
                f"task {task.task_id} repeats source session {sampled[0]!r} at sample ordinal {sampled[1]}"
            )
        sampled_sessions.add(sampled)
        nodes = task.requests
        by_key = {node.source_key: node for node in nodes}
        if len(by_key) != len(nodes):
            raise ValueError(f"duplicate source request key in {task.task_id}")
        runtime_ids = [node.runtime_request_id for node in nodes]
        if len(runtime_ids) != len(set(runtime_ids)):
            raise ValueError(f"duplicate runtime request id in {task.task_id}")
        for node in nodes:
            # Identity fields are written non-empty by every planning path and
            # the executor keys its per-node prompt namespace and result rows on
            # them; an empty value collapses "<session>:" across every node of
            # the task, so two requests would share one recipe cache.
            for field in ("source_key", "runtime_request_id"):
                if not getattr(node, field):
                    raise ValueError(f"node {field} must be non-empty in {task.task_id}")
            # The per-task check above misses an id reused by another task. The
            # rule is stated for every node type, not just requests: a timing
            # node is keyed on this id too (the executor drops its per-node
            # preparation records by it at task end, and the tokenizer cancels
            # in-flight work by it), so a timing node sharing a request's id
            # deletes the other node's state. Checking before the node-type
            # branch means a future node type inherits the rule instead of
            # silently escaping it.
            if node.runtime_request_id in runtime_request_ids:
                raise ValueError(f"{node.node_type} runtime_request_id {node.runtime_request_id} must be unique")
            runtime_request_ids.add(node.runtime_request_id)
            # ``_execution_metadata()`` flattens every task's requests into one
            # mapping keyed on this id, so the later task silently replaces the
            # earlier one and first/continuation cache stats are computed
            # against the wrong node.
            if node.node_type == "request":
                # Same reasoning for the actor: an empty actor_id makes the
                # same-actor context check below compare "" against "" and pass.
                for field in ("prompt_recipe_key", "actor_id"):
                    if not getattr(node, field):
                        raise ValueError(f"request {node.source_key} {field} must be non-empty in {task.task_id}")
                # ``prompt_kind`` is set to "none" precisely when the analyzer
                # could not resolve token targets, which also forces the node to
                # be a timing dependency. "none" on a request node is therefore
                # unproducible: the prompt builder reads it as a continuation and
                # silently renders a different prompt than the plan describes.
                if node.prompt_kind == "none":
                    raise ValueError(f"request {node.source_key} prompt_kind must not be 'none' in {task.task_id}")
                # "none" is the timing node's context mode; a request with it
                # skips both context branches below while still naming a
                # predecessor, so the target is neither used nor validated.
                if node.context_mode == "none":
                    raise ValueError(f"request {node.source_key} context_mode must not be 'none' in {task.task_id}")
            references = [("send_after", node.send_after), ("context_after", node.context_after)]
            for field, reference in references:
                if reference is not None and reference not in by_key:
                    raise ValueError(f"{field} reference {reference} is missing in {task.task_id}")
            if node.node_type == "request" and not (
                isinstance(node.planned_input_tokens, int) and node.planned_input_tokens > 0
            ):
                raise ValueError(f"request {node.source_key} has no positive input target")
            # A zero output target is only producible by the trace-record shapes
            # (TraceLab structural plans), and those write schema 2. The schema
            # version is in the artifact, so the exemption can be scoped without
            # reaching for build-time flags: a schema-1 request promising no
            # output is a hand-edited artifact, not a plan any builder wrote.
            if (
                node.node_type == "request"
                and plan.schema_version == "1"
                and not (isinstance(node.planned_output_tokens, int) and node.planned_output_tokens >= 1)
            ):
                raise ValueError(f"request {node.source_key} must have a positive output target in a schema-1 plan")
            if node.node_type == "request":
                if node.source_prefix_tokens is not None and (
                    node.source_prefix_tokens < 0 or node.source_prefix_tokens > node.planned_input_tokens
                ):
                    raise ValueError(f"request {node.source_key} source_prefix_tokens must fit the input target")
                if node.context_mode in {"independent", "reset"} and node.context_after is not None:
                    raise ValueError(f"{node.context_mode} context must not reference context_after in {task.task_id}")
                if node.context_mode in {"append", "trim"} and node.context_after is None:
                    raise ValueError(f"{node.context_mode} context requires context_after in {task.task_id}")
            if node.context_after is not None:
                context = by_key[node.context_after]
                # A timing node carries no prompt exchange, so using one as the
                # context target would only fail later inside the executor.
                if context.node_type != "request":
                    raise ValueError(f"context_after must reference a request node in {task.task_id}")
                if context.actor_id != node.actor_id:
                    raise ValueError(f"context_after must reference the same actor in {task.task_id}")
        if not nodes:
            raise ValueError(f"task {task.task_id} must have at least one request node")
        _validate_acyclic(nodes)


def _validate_plan(
    tasks: Iterable[ReplayTaskPlan], *, allow_unknown_context: bool = False, allow_hash_snapshot: bool = False
) -> None:
    runtime_sessions: set[str] = set()
    for task in tasks:
        runtime_session_id = task.runtime_session_id
        if runtime_session_id in runtime_sessions:
            raise ValueError("runtime session ids must be unique")
        runtime_sessions.add(runtime_session_id)
        _validate_task(task, allow_unknown_context=allow_unknown_context, allow_hash_snapshot=allow_hash_snapshot)


def build_replay_plan(
    config: ReplayBenchConfig,
    analysis: ReplayAnalysis,
    trace_ir: UnifiedTraceIR | None = None,
) -> ReplayPlan:
    """Build a deterministic structural plan without sending Backend requests."""

    if config.replay.prompt_shape in {"inferact_synthetic", "tracelab_synthetic", "agentX_snapshot"}:
        if trace_ir is None:
            raise ValueError(f"{config.replay.prompt_shape} planning requires a validated unified Trace IR")
    elif trace_ir is not None:
        raise ValueError("a unified Trace IR was supplied for a non-trace-record Replay mode")
    interval_model = build_interval_model(config.replay)
    replayable_count = sum(session.replayable for session in analysis.sessions)
    total_tasks = config.experiment.task_num
    if total_tasks is None:  # Defensive for unchecked model construction.
        raise ValueError("experiment.task_num is required for Replay")
    if total_tasks <= 0:
        raise ValueError("the Replay trace has no usable sessions")

    if config.replay.prompt_shape == "tracelab_synthetic":
        if trace_ir is None or trace_ir.prompt_source_kind != "token_recipe":
            raise ValueError("token_recipe planning requires token_recipe unified Trace IR")
    if config.replay.prompt_shape == "agentX_snapshot":
        if trace_ir is None or trace_ir.prompt_source_kind != "hash_snapshot":
            raise ValueError("AgentX planning requires hash_snapshot unified Trace IR")
    planner_version = "agentinfer-replay-structural"
    workload_config = _workload_config(config, planner_version)
    plan_namespace = _sha256_json(
        {
            "source_sha256": analysis.source_sha256,
            "source_bundle_sha256": trace_ir.bundle_sha256 if trace_ir is not None else None,
            "workload_config": workload_config,
            "interval_model": interval_model.to_dict(),
        }
    )
    sampled = sample_replay_sessions(
        analysis.sessions,
        total_tasks=total_tasks,
        seed=config.replay.sample_seed,
        plan_namespace=plan_namespace,
    )
    warnings = _PlanTimingWarnings()
    tasks = tuple(_task_plan(config, sampled_session, interval_model, warnings) for sampled_session in sampled)
    _validate_plan(
        tasks,
        allow_unknown_context=config.replay.prompt_shape == "tracelab_synthetic",
        allow_hash_snapshot=config.replay.prompt_shape == "agentX_snapshot",
    )
    warnings.emit()
    workload = {
        "source_sha256": analysis.source_sha256,
        "source_bundle_sha256": trace_ir.bundle_sha256 if trace_ir is not None else None,
        "workload_config": workload_config,
        "interval_model": interval_model.to_dict(),
        "tasks": [task.to_dict() for task in tasks],
    }
    return ReplayPlan(
        schema_version="2" if config.replay.prompt_shape in {"tracelab_synthetic", "agentX_snapshot"} else "1",
        plan_kind="structural",
        planner_version=planner_version,
        execution_ready=False,
        execution_unavailable_reason="structural plan requires runtime Prompt calibration",
        source=str(config.replay.trace_path),
        source_sha256=analysis.source_sha256,
        source_bundle_sha256=trace_ir.bundle_sha256 if trace_ir is not None else None,
        source_sessions=len(analysis.sessions),
        replayable_source_sessions=replayable_count,
        sample_seed=config.replay.sample_seed,
        plan_namespace=plan_namespace,
        workload_fingerprint=_sha256_json(workload),
        prompt_calibration={
            "status": "pending",
            "model": config.backend.model,
            "tokenizer_base_url": config.backend.resolved_tokenizer_base_url,
        },
        interval_model=interval_model,
        tasks=tasks,
    )

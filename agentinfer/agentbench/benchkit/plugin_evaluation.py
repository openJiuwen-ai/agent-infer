# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Preserve official results, missing evidence and valid zero scores separately."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .benchmark import Task
from .common import atomic_write_json

if TYPE_CHECKING:
    from .environment import TaskContext
    from .plugin import BenchmarkPlugin


@dataclass(frozen=True)
class EvaluationContext:
    instance_id: str
    artifacts: Path
    config: object
    workspace: Path | None = None


@dataclass(frozen=True)
class EvaluationResult:
    score: float | None
    raw: dict
    status: Literal["scored", "skipped", "error"] = "scored"
    reason: str | None = None

    def __post_init__(self):
        if self.status == "scored":
            if type(self.score) not in (float, int) or self.score is None or not math.isfinite(self.score):
                raise ValueError("Expected a finite official score")
        elif self.status not in ("error", "skipped") or self.score is not None or not self.reason:
            raise ValueError("An unscored result requires a reason and no score")
        if not isinstance(self.raw, dict):
            raise ValueError("Expected raw official evidence")
        json.dumps(self.raw, allow_nan=False)


def _score(plugin: BenchmarkPlugin, context: EvaluationContext) -> EvaluationResult:
    try:
        result = plugin.evaluate(context)
        if not isinstance(result, EvaluationResult):
            raise TypeError("Expected EvaluationResult")
        return result
    except Exception as exc:
        return EvaluationResult(None, {}, "error", f"{type(exc).__name__}: {exc}")


async def evaluate_inline(plugin: BenchmarkPlugin, context: TaskContext, result) -> None:
    from .environment import _file_operation

    evaluation = EvaluationContext(result.instance_id, context.output_dir, {}, context.workspace)
    score = await _file_operation(_score, plugin, evaluation)
    atomic_write_json(context.output_dir / "verifier.json", asdict(score))


def _write_summary(plugin: BenchmarkPlugin, output: Path, rows: list[dict]) -> int:
    scored = [r["score"] for r in rows if r["status"] == "scored"]
    errors = sum(r["status"] == "error" for r in rows)
    summary = {
        "benchmark": plugin.manifest.id,
        "scope": "selected_tasks",
        "planned_trials": len(rows),
        "scored_trials": len(scored),
        "error_trials": errors,
        "skipped_trials": len(rows) - len(scored) - errors,
        "evaluation_coverage": len(scored) / len(rows) if rows else None,
        "mean_score": sum(scored) / len(scored) if scored else None,
        "trials": rows,
    }
    atomic_write_json(output / "correctness.json", summary)
    return int(not scored or errors > 0)


def aggregate_inline(plugin: BenchmarkPlugin, context):
    rows = []
    for task in context.tasks:
        path = context.output_dir / "tasks" / task.instance_id / "verifier.json"
        if path.is_file():
            result = EvaluationResult(**json.loads(path.read_text(encoding="utf-8")))
        else:
            result = EvaluationResult(None, {}, "skipped", "Verifier did not run")
        rows.append({"instance_id": task.instance_id, **asdict(result)})
    return _write_summary(plugin, context.output_dir, rows)


def evaluate_run(plugin: BenchmarkPlugin, run_dir: Path, config, output_dir: Path | None):
    """Use the frozen selection, including tasks with no artifacts in the denominator."""
    import uuid

    ids = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid archived task selection")
    output = output_dir or run_dir / "evaluations" / uuid.uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for iid in ids:
        task = Task(iid, benchmark=plugin.manifest.id)
        directory = run_dir / "tasks" / task.instance_id
        if not (directory / "result.json").is_file():
            result = EvaluationResult(None, {}, "skipped", "Missing task result")
        else:
            result = _score(plugin, EvaluationContext(iid, directory, config))
        rows.append({"instance_id": iid, **asdict(result)})
    return output, _write_summary(plugin, output, rows)

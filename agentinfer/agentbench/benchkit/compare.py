# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Compare finalized benchmark run summaries."""

import json
import math
import warnings
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from pydantic import TypeAdapter, ValidationError

from .artifacts import RunManifest, RunSummary
from .metrics.vllm import parse_prometheus

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
_METRIC_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("completed_tasks", ("tasks", "completed")),
    ("failed_tasks", ("tasks", "failed")),
    ("tasks_with_patch", ("tasks", "with_patch")),
    ("mean_task_duration_seconds", ("tasks", "duration_seconds", "mean")),
    ("p50_task_duration_seconds", ("tasks", "duration_seconds", "p50")),
    ("p95_task_duration_seconds", ("tasks", "duration_seconds", "p95")),
    ("p99_task_duration_seconds", ("tasks", "duration_seconds", "p99")),
    ("run_wall_time_seconds", ("run_wall_time_seconds",)),
    ("request_throughput_per_second", ("request_throughput_per_second",)),
    ("input_token_throughput_per_second", ("input_token_throughput_per_second",)),
    ("output_token_throughput_per_second", ("output_token_throughput_per_second",)),
    ("requests", ("requests", "requests")),
    ("successful_requests", ("requests", "successful_requests")),
    ("failed_requests", ("requests", "failed_requests")),
    ("input_tokens", ("requests", "input_tokens")),
    ("output_tokens", ("requests", "output_tokens")),
    ("cache_creation_input_tokens", ("requests", "cache_creation_input_tokens")),
    ("cached_input_tokens", ("requests", "cached_input_tokens")),
    ("prefix_cache_hit_rate", ("requests", "prefix_cache_hit_rate")),
    ("vllm_prefix_cache_hit_rate", ("vllm", "prefix_cache_hit_rate")),
    ("vllm_prompt_token_hit_rate", ("vllm", "prompt_token_hit_rate")),
    ("latency_mean_seconds", ("requests", "latency_seconds", "mean")),
    ("latency_p50_seconds", ("requests", "latency_seconds", "p50")),
    ("latency_p95_seconds", ("requests", "latency_seconds", "p95")),
    ("latency_p99_seconds", ("requests", "latency_seconds", "p99")),
    ("ttft_mean_seconds", ("requests", "ttft_seconds", "mean")),
    ("ttft_p50_seconds", ("requests", "ttft_seconds", "p50")),
    ("ttft_p95_seconds", ("requests", "ttft_seconds", "p95")),
    ("ttft_p99_seconds", ("requests", "ttft_seconds", "p99")),
)
_VLLM_COMPONENTS = ("queue_time", "prefill_time", "decode_time", "inference_time")
_EXECUTION_METRIC_ROOTS = {
    "tasks",
    "requests",
    "vllm",
    "request_throughput_per_second",
    "input_token_throughput_per_second",
    "output_token_throughput_per_second",
}
_SUMMARY_ADAPTER = TypeAdapter(RunSummary)
_MANIFEST_ADAPTER = TypeAdapter(RunManifest)
_SCORING_SENSITIVE_METRICS = frozenset(
    label
    for label, path in _METRIC_SPECS
    if path[:2] == ("tasks", "duration_seconds")
    or label == "run_wall_time_seconds"
    or label.endswith("throughput_per_second")
)


def load_summary(run_dir: Path) -> dict[str, Any]:
    """Load finalized, consistent artifacts from completed or failed runs."""

    summary, _ = _load_run(run_dir)
    return summary


def _load_run(run_dir: Path) -> tuple[dict[str, Any], RunManifest]:
    path = run_dir / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"summary.json not found in {run_dir}")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {run_dir}")
    try:
        manifest = _MANIFEST_ADAPTER.validate_json(manifest_path.read_bytes())
        summary_data = json.loads(path.read_bytes())
    except (ValidationError, json.JSONDecodeError) as exc:
        raise ValueError(f"run artifacts in {run_dir} do not match the finalized schemas") from exc
    if not isinstance(summary_data, dict):
        raise ValueError(f"run artifacts in {run_dir} do not match the finalized schemas")
    if manifest.status == "running":
        raise ValueError(f"run in {run_dir} is still running; compare requires finalized artifacts")
    if manifest.finished_at is None:
        raise ValueError(f"{manifest.status} run in {run_dir} has no finish timestamp")
    if "run_wall_time_seconds" not in summary_data:
        warnings.warn(
            "comparing legacy summary without run-level throughput metrics; manifest fallback is deprecated",
            DeprecationWarning,
            stacklevel=2,
        )
        wall_time = (manifest.finished_at - manifest.created_at).total_seconds()
        if wall_time <= 0:
            raise ValueError(f"{manifest.status} run in {run_dir} has non-positive wall time")
        requests = summary_data.get("requests")
        if not isinstance(requests, dict):
            raise ValueError(f"run artifacts in {run_dir} do not match the finalized schemas")
        summary_data.update(
            run_wall_time_seconds=wall_time,
            request_throughput_per_second=requests.get("requests", 0) / wall_time,
            input_token_throughput_per_second=requests.get("input_tokens", 0) / wall_time,
            output_token_throughput_per_second=requests.get("output_tokens", 0) / wall_time,
        )
    vllm = summary_data.get("vllm")
    if isinstance(vllm, dict):
        vllm.setdefault("prefix_cache_hit_rate", None)
        vllm.setdefault("prompt_token_hit_rate", None)
    try:
        summary = _SUMMARY_ADAPTER.validate_python(summary_data)
    except ValidationError as exc:
        raise ValueError(f"run artifacts in {run_dir} do not match the finalized schemas") from exc
    if summary.run_id != manifest.run_id or summary.run_id != run_dir.name:
        raise ValueError(f"run artifacts in {run_dir} identify different runs")
    if summary.lifecycle.status != manifest.status:
        raise ValueError(f"run artifacts in {run_dir} have inconsistent lifecycle statuses")
    return asdict(summary), manifest


def _terminalbench_scoring_mode(summary: dict[str, Any], manifest: RunManifest) -> str | None:
    dataset = manifest.config.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("name") != "terminalbench":
        return None
    enabled = manifest.config.get("with_correctness")
    if isinstance(enabled, bool):
        return "enabled" if enabled else "skipped"
    correctness = summary["correctness"]
    if correctness["reason"] == "skipped":
        return "skipped"
    if correctness["available"] or correctness["metadata"].get("scope") == "selected_tasks":
        return "enabled"
    return "unknown"


def _as_dirs(runs: Path | str | list[Path] | list[str]) -> list[Path]:
    return [Path(run) for run in runs] if isinstance(runs, (list, tuple)) else [Path(runs)]


def _extract(summary: dict, keys: tuple[str, ...]) -> float | None:
    execution = summary.get("execution")
    if keys[0] in _EXECUTION_METRIC_ROOTS and isinstance(execution, dict) and execution.get("available") is False:
        return None
    current: Any = summary
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current if isinstance(current, (int, float)) else None


def _t_crit(n: int, confidence: float) -> float:
    if confidence != 0.95:
        raise ValueError("compare supports confidence=0.95 only")
    if n - 1 not in _T95:
        raise ValueError("compare supports at most 11 runs per arm")
    return _T95[n - 1]


def _aggregate(
    values: list[float | None], confidence: float, *, diagnostic_only: bool = False
) -> dict[str, Any] | None:
    samples = [value for value in values if value is not None]
    if not samples:
        return None
    mean = fmean(samples)
    if diagnostic_only:
        return {"mean": mean, "ci": None, "n": len(samples)}
    if len(samples) == 1:
        return {"mean": mean, "stddev": 0.0, "ci": [mean, mean], "n": 1}
    stddev = stdev(samples)
    half_width = _t_crit(len(samples), confidence) * stddev / math.sqrt(len(samples))
    return {"mean": mean, "stddev": stddev, "ci": [mean - half_width, mean + half_width], "n": len(samples)}


def _comparison(base: dict[str, Any] | None, candidate: dict[str, Any] | None, confidence: float) -> dict[str, Any]:
    entry = {
        "baseline": base["mean"] if base else None,
        "candidate": candidate["mean"] if candidate else None,
        "baseline_ci": base["ci"] if base else None,
        "candidate_ci": candidate["ci"] if candidate else None,
        "n_baseline": base["n"] if base else 0,
        "n_candidate": candidate["n"] if candidate else 0,
    }
    if not base or not candidate:
        return entry
    delta = candidate["mean"] - base["mean"]
    entry["delta_absolute"] = delta
    entry["delta_percent"] = delta / base["mean"] * 100 if base["mean"] else None
    if base["ci"] is None or candidate["ci"] is None:
        entry.update({"delta_ci": None, "significant": None, "low_power": True})
        return entry
    if base["n"] < 2 or candidate["n"] < 2:
        entry.update({"delta_ci": [delta, delta], "significant": False, "low_power": True})
        return entry
    standard_error = math.sqrt(base["stddev"] ** 2 / base["n"] + candidate["stddev"] ** 2 / candidate["n"])
    half_width = _t_crit(min(base["n"], candidate["n"]), confidence) * standard_error
    interval = [delta - half_width, delta + half_width]
    entry.update({"delta_ci": interval, "significant": interval[0] > 0 or interval[1] < 0, "low_power": False})
    return entry


def _cold_confirmed(run_dir: Path) -> bool:
    path = run_dir / "evidence" / "vllm_metrics_start.prom"
    if not path.exists():
        return False
    try:
        metrics = parse_prometheus(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    query_values = [
        value for (name, _labels), value in metrics.samples.items() if name == "vllm:prefix_cache_queries_total"
    ]
    return bool(query_values) and sum(query_values) < 1


def _run_diagnostics(run_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    """Expose run status and available coverage without inventing missing plans."""

    execution = summary.get("execution") or {}
    metadata = execution.get("metadata", {})
    planned = metadata.get("planned_requests")
    successful = summary["requests"]["successful_requests"]
    result = {
        "run_id": summary["run_id"],
        "status": summary["lifecycle"]["status"],
        "error": summary["lifecycle"]["error"],
        "completed_tasks": summary["tasks"]["completed"],
        "failed_tasks": summary["tasks"]["failed"],
        "planned_requests": planned,
        "attempted_requests": summary["requests"]["requests"],
        "successful_requests": successful,
        "failed_requests": summary["requests"]["failed_requests"],
        "pre_send_failed_requests": metadata.get("pre_send_failed_requests"),
        "dependency_skipped_requests": metadata.get("dependency_skipped_requests"),
        "request_completion_ratio": successful / planned if type(planned) is int and planned > 0 else None,
        "complete_replay": metadata.get("complete_replay"),
        "workload_fingerprint": metadata.get("workload_fingerprint"),
        "failed_nodes": [],
    }
    path = run_dir / "replay-execution.json"
    if result["status"] == "failed" and path.exists():
        result["failure_evidence"] = str(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
                raise ValueError("expected a tasks array")
            failures = []
            for task in payload["tasks"]:
                if not isinstance(task, dict) or not isinstance(task.get("nodes"), list):
                    raise ValueError("expected task objects with node arrays")
                for node in task["nodes"]:
                    if not isinstance(node, dict):
                        raise ValueError("expected node objects")
                    if node.get("status") == "failed":
                        failures.append(
                            {
                                "task_id": task.get("task_id"),
                                **{key: node.get(key) for key in ("source_key", "runtime_request_id", "error")},
                            }
                        )
            result["failed_nodes"] = failures
        except (OSError, UnicodeError, ValueError) as exc:
            result["failure_details_error"] = f"could not read {path}: {exc}"
    return result


def compare(
    baseline: Path | str | list[Path] | list[str],
    candidate: Path | str | list[Path] | list[str],
    *,
    as_json: bool = False,
    confidence: float = 0.95,
) -> str:
    if confidence != 0.95:
        raise ValueError("compare supports confidence=0.95 only")
    base_dirs = _as_dirs(baseline)
    candidate_dirs = _as_dirs(candidate)
    if not base_dirs:
        raise ValueError("baseline must contain at least one run directory")
    if not candidate_dirs:
        raise ValueError("candidate must contain at least one run directory")
    base_runs = [_load_run(path) for path in base_dirs]
    candidate_runs = [_load_run(path) for path in candidate_dirs]
    base_summaries = [summary for summary, _ in base_runs]
    candidate_summaries = [summary for summary, _ in candidate_runs]
    scoring_modes = [_terminalbench_scoring_mode(*run) for run in (*base_runs, *candidate_runs)]
    mode_diagnostics = any(mode is not None for mode in scoring_modes) and (
        len(set(scoring_modes)) > 1 or "unknown" in scoring_modes
    )
    windows = [(s.get("measurement") or {}).get("first_tasks") for s in base_summaries + candidate_summaries]
    mixed_windows = len(set(windows)) > 1
    failed_runs = any(summary["lifecycle"]["status"] == "failed" for summary in base_summaries + candidate_summaries)
    diagnostic_only = mixed_windows or failed_runs
    specs = list(_METRIC_SPECS)
    if any(summary["vllm"].get("available") for summary in base_summaries + candidate_summaries):
        specs.extend(
            (f"vllm_{name}_mean_seconds", ("vllm", "latency_breakdown_seconds", name, "mean"))
            for name in _VLLM_COMPONENTS
        )
    metrics = {}
    for label, path in specs:
        scoring_sensitive = mode_diagnostics and label in _SCORING_SENSITIVE_METRICS
        descriptive = diagnostic_only or scoring_sensitive
        metrics[label] = _comparison(
            _aggregate(
                [_extract(summary, path) for summary in base_summaries], confidence, diagnostic_only=descriptive
            ),
            _aggregate(
                [_extract(summary, path) for summary in candidate_summaries],
                confidence,
                diagnostic_only=descriptive,
            ),
            confidence,
        )
        if scoring_sensitive or mixed_windows:
            metrics[label]["diagnostic_only"] = True
    cold_confirmed = {path: _cold_confirmed(path) for path in (*base_dirs, *candidate_dirs)}
    warnings = []
    run_diagnostics = {}
    if mode_diagnostics:
        warnings.append(
            "Terminal-Bench scoring modes differ or are unknown. "
            "Task duration, run wall time and throughput are diagnostic only."
        )
    if mixed_windows:
        warnings.append("Measurement windows differ. Metrics and deltas are diagnostic only.")
    if failed_runs:
        warnings.append(
            "Failed runs included: diagnostic comparison only. Request populations may differ; "
            "metrics and deltas are descriptive, with no confidence intervals or significance conclusions."
        )
    for label, directories in (("baseline", base_dirs), ("candidate", candidate_dirs)):
        missing = [str(path) for path in directories if not cold_confirmed[path]]
        if missing:
            warnings.append(f"{label} cold start could not be confirmed for: {', '.join(missing)}")
    for label, directories, summaries in (
        ("baseline", base_dirs, base_summaries),
        ("candidate", candidate_dirs, candidate_summaries),
    ):
        run_diagnostics[label] = [
            _run_diagnostics(path, summary) for path, summary in zip(directories, summaries, strict=True)
        ]
        loaded_runs = base_runs if label == "baseline" else candidate_runs
        for diagnostic, loaded_run in zip(run_diagnostics[label], loaded_runs, strict=True):
            measurement = loaded_run[0].get("measurement")
            diagnostic["measurement_window"] = (
                f"first {measurement['first_tasks']} tasks" if measurement else "full run"
            )
            if (mode := _terminalbench_scoring_mode(*loaded_run)) is not None:
                diagnostic["scoring_mode"] = mode
        for run in run_diagnostics[label]:
            if run.get("failure_details_error"):
                warnings.append(f"{label} {run['failure_details_error']}")
        unavailable = [
            str(path)
            for path, summary in zip(directories, summaries, strict=True)
            if isinstance(summary.get("execution"), dict) and summary["execution"].get("available") is False
        ]
        if unavailable:
            warnings.append(f"{label} execution metrics unavailable for: {', '.join(unavailable)}")
    report: dict[str, Any] = {
        "baseline": [str(path) for path in base_dirs],
        "candidate": [str(path) for path in candidate_dirs],
        "warnings": warnings,
        "metrics": metrics,
        "metadata": {
            "diagnostic_only": diagnostic_only,
            "baseline_runs": run_diagnostics["baseline"],
            "candidate_runs": run_diagnostics["candidate"],
            "baseline_router": base_summaries[0]["router"],
            "candidate_router": candidate_summaries[0]["router"],
            "baseline_execution": base_summaries[0]["execution"],
            "candidate_execution": candidate_summaries[0]["execution"],
            "confidence": confidence,
            "n_baseline": len(base_summaries),
            "n_candidate": len(candidate_summaries),
            "baseline_cold_confirmed": cold_confirmed[base_dirs[0]],
            "candidate_cold_confirmed": cold_confirmed[candidate_dirs[0]],
        },
    }
    if as_json:
        return json.dumps(report, indent=2)
    lines = ["AgentCache Benchmark Comparison"]
    lines.extend(f"WARNING: {warning}" for warning in warnings)
    if any(window is not None for window in windows):
        for label, runs in run_diagnostics.items():
            for run in runs:
                lines.append(f"{label} {run['run_id']}: {run['measurement_window']}")
    if diagnostic_only:
        for label, runs in run_diagnostics.items():
            for run in runs:
                planned = run["planned_requests"] if run["planned_requests"] is not None else "unknown"
                lines.append(
                    f"{label} {run['run_id']}: status={run['status']} "
                    f"completed_tasks={run['completed_tasks']} failed_tasks={run['failed_tasks']} "
                    f"successful_requests={run['successful_requests']}/{planned} "
                    f"attempted_requests={run['attempted_requests']} "
                    f"pre_send_failed_requests={run['pre_send_failed_requests']} "
                    f"dependency_skipped_requests={run['dependency_skipped_requests']}"
                )
                if run["error"]:
                    lines.append(f"{label} {run['run_id']} error: {run['error']}")
                for node in run["failed_nodes"][:5]:
                    lines.append(f"{label} failed node {node['task_id']}/{node['source_key']}: {node['error']}")
                if len(run["failed_nodes"]) > 5:
                    lines.append(f"{label}: additional failed nodes are listed in {run['failure_evidence']}")
    for label, metric in metrics.items():
        lines.append(f"{label}: baseline={metric['baseline']} candidate={metric['candidate']}")
    lines.append(f"baseline router.applicable: {report['metadata']['baseline_router'].get('applicable')}")
    lines.append(f"candidate router.applicable: {report['metadata']['candidate_router'].get('applicable')}")
    return "\n".join(lines)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Run BenchKit benchmarks, prepare datasets, and validate completed runs."""

from __future__ import annotations

import json
import os
import subprocess
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agentinfer.agentbench.benchkit.compare import load_summary

from .case_loader import (
    E2EConfig,
    _chown_tree,
    build_benchmark_argv,
    build_benchmark_env,
    build_prepare_argv,
    ensure_directory,
    grant_benchmark_user_dataset_access,
    prepare_runs_as_root,
    resolve_benchmark_run_as_user,
)
from .ci_output import print_log_tail
from .server import managed_vllm


def run_benchmark(
    config: E2EConfig,
    *,
    result_dir: Path | None = None,
    manage_server: bool = True,
) -> Path:
    """Execute a benchmark; set manage_server=False when a fixture owns serve."""

    blockers = config.validate_prerequisites()
    if blockers:
        raise RuntimeError("; ".join(blockers))

    with _repo_cache_owner(config):
        ensure_benchmark_inputs_prepared(config)
        hardware_slug = config.resolve_run_hardware_slug()
        print(f"[benchmark:{config.scenario.value}] hardware slug: {hardware_slug}", flush=True)
        output_dir = result_dir or config.make_result_dir(hardware_slug=hardware_slug)
        if result_dir is not None:
            ensure_directory(output_dir.parent, run_as_user=config.effective_benchmark_run_as_user())
        if output_dir.exists():
            raise FileExistsError(f"result directory already exists: {output_dir}")

        argv = build_benchmark_argv(config, output_dir)
        with managed_vllm(config) if manage_server else nullcontext():
            _invoke_benchmark(config, argv, output_dir)

    return output_dir


@contextmanager
def _repo_cache_owner(config: E2EConfig):
    """Return the cache to root after each case, including failed benchmarks."""
    if os.name == "nt" or os.geteuid() != 0 or config.prepare_benchmark == "terminalbench":
        yield
        return

    from agentinfer.agentbench.benchkit.config import load_config

    cache = load_config(config.bench_config).benchmark.cache_dir
    uid, gid = os.geteuid(), os.getegid()
    try:
        # Also recover a cache left to the benchmark user by an interrupted run.
        _chown_tree(cache, uid, gid)
        yield
    finally:
        _chown_tree(cache, uid, gid)


def _invoke_benchmark(config: E2EConfig, argv: list[str], output_dir: Path) -> None:
    prefix = f"[benchmark:{config.scenario.value}] "
    if len(argv) >= 2 and argv[0] == "sudo":
        print(f"{prefix}running bench via sudo -u {argv[2]}", flush=True)
    else:
        print(f"{prefix}running: {' '.join(argv)}", flush=True)
    reported: set[Path] = set()
    with (
        TemporaryDirectory() as temporary_dir,
        (Path(temporary_dir) / "benchmark.log").open("w+b") as log,
        subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=build_benchmark_env()) as process,
    ):
        try:
            while True:
                try:
                    status = process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    _report_finished_tasks(output_dir, config.task_num, reported, prefix)
        except BaseException:
            process.kill()
            raise
        _report_finished_tasks(output_dir, config.task_num, reported, prefix)
        if status:
            print_log_tail("Benchmark command output", log)
            raise RuntimeError(f"benchmark exited with code {status}")

    try:
        summary = load_summary(output_dir)
    except (OSError, ValueError):
        return
    tasks = summary["tasks"]
    print(
        f"{prefix}completed={tasks['completed']} failed={tasks['failed']} "
        f"requests={summary['requests']['requests']} elapsed={summary['run_wall_time_seconds']:.1f}s",
        flush=True,
    )


def _report_finished_tasks(output_dir: Path, task_num: int, reported: set[Path], prefix: str) -> None:
    for path in sorted((output_dir / "tasks").glob("*/result.json")):
        if path in reported:
            continue
        try:
            result = json.loads(path.read_bytes())
            task = result["instance_id"]
            outcome = result["outcome"]
            elapsed = float(result["duration_seconds"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        reported.add(path)
        reason = result.get("termination_reason")
        failure = f" reason={reason!r}" if reason else ""
        print(
            f"{prefix}finished={len(reported)} requested={task_num} "
            f"task={task!r} outcome={outcome!r} elapsed={elapsed:.1f}s{failure}",
            flush=True,
        )


def dataset_marker_paths(output_dir: Path, dataset: str = "swebench") -> tuple[Path, ...]:
    """Return local files that must exist after a BenchKit prepare command.

    Terminal-Bench exports a full selection list and a versioned task index.
    SWE-bench also requires a full task index and manifest. Other Git-based
    suites use ``task-lists/default.txt`` without requiring a manifest.
    """

    if dataset == "terminalbench":
        return (output_dir / "task-lists" / "all.txt", output_dir / "instances.jsonl", output_dir / "manifest.json")
    if dataset == "swebench":
        return (output_dir / "task-lists" / "default.txt", output_dir / "instances.jsonl", output_dir / "manifest.json")
    return (output_dir / "task-lists" / "default.txt",)


def dataset_is_ready(output_dir: Path, dataset: str = "swebench") -> bool:
    """Return whether local dataset inputs are present."""

    return all(path.is_file() for path in dataset_marker_paths(output_dir, dataset))


def ensure_benchmark_inputs_prepared(config: E2EConfig) -> Path:
    """Prepare dataset metadata and repo-cache inputs before the benchmark run."""

    output_dir = ensure_dataset_prepared(config)
    repo_cache_dir = ensure_repo_cache_prepared(config)
    grant_benchmark_user_dataset_access(config, repo_cache_dir=repo_cache_dir)
    return output_dir


def ensure_dataset_prepared(config: E2EConfig) -> Path:
    """Prepare dataset inputs when missing, using the case-configured prepare dataset."""

    output_dir = config.dataset_output_dir.resolve()
    if dataset_is_ready(output_dir, config.prepare_benchmark):
        return output_dir
    if (
        config.prepare_benchmark not in {"terminalbench", "swebench"}
        and output_dir.exists()
        and any(output_dir.iterdir())
    ):
        raise RuntimeError(
            f"dataset directory exists but is incomplete: {output_dir}; "
            "remove it or run prepare manually:\n"
            f"  vllm bench serve --agentinfer prepare {config.prepare_benchmark} "
            f"--output-dir {output_dir}"
        )
    directory_owner = (
        None
        if prepare_runs_as_root(config)
        else resolve_benchmark_run_as_user(
            agent_profile=config.agent_profile,
            benchmark_run_as_user=config.benchmark_run_as_user,
        )
    )
    ensure_directory(output_dir.parent, run_as_user=directory_owner)
    prefix = f"[benchmark:{config.scenario.value}] "
    if prepare_runs_as_root(config):
        print(f"{prefix}preparing dataset as root", flush=True)
    completed = subprocess.run(
        build_prepare_argv(config),
        check=False,
        text=True,
        capture_output=True,
        env=build_benchmark_env(),
    )
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "dataset prepare failed"
        raise RuntimeError(f"prepare {config.prepare_benchmark} exited with code {completed.returncode}: {message}")
    if not dataset_is_ready(output_dir, config.prepare_benchmark):
        raise RuntimeError(f"prepare {config.prepare_benchmark} did not create expected files under {output_dir}")
    return output_dir


def ensure_repo_cache_prepared(config: E2EConfig) -> Path | None:
    """Warm the shared SWE-bench repo cache as root before a sudo-wrapped benchmark run."""

    if config.prepare_benchmark == "terminalbench" or not prepare_runs_as_root(config):
        return None

    from agentinfer.agentbench.benchkit.benchmark import load_tasks
    from agentinfer.agentbench.benchkit.config import load_config
    from agentinfer.agentbench.benchkit.workspace import WorkspaceProcessOwner, ensure_repo_cache

    if not config.bench_config.exists():
        raise RuntimeError(f"bench config does not exist: {config.bench_config}")

    bench = load_config(config.bench_config)
    tasks = load_tasks(
        bench.benchmark.index_path,
        bench.benchmark.selection_path,
        config.task_num,
    )
    cache_dir = bench.benchmark.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"[benchmark:{config.scenario.value}] "
    print(f"{prefix}warming repo-cache as root ({len(tasks)} tasks)", flush=True)
    deadline = time.monotonic() + config.task_timeout_seconds * max(len(tasks), 1)
    owner = WorkspaceProcessOwner(deadline)
    for task in tasks:
        try:
            ensure_repo_cache(task, cache_dir, owner)
        except TimeoutError as exc:
            raise RuntimeError(f"repo-cache warmup timed out for {task.repo}@{task.base_commit}: {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"repo-cache warmup failed for {task.repo}@{task.base_commit}: {exc}") from exc
    return cache_dir


def validate_completed_run(run_dir: Path) -> dict[str, Any]:
    """Return summary JSON when a run directory contains a completed benchmark."""

    summary = load_summary(run_dir)
    status = summary["lifecycle"]["status"]
    if status != "completed":
        raise RuntimeError(f"benchmark run {run_dir} did not complete (status={status!r})")
    completed = summary["tasks"]["completed"]
    if completed <= 0:
        raise RuntimeError(f"benchmark run {run_dir} has no completed tasks")
    requests = summary["requests"]["requests"]
    if requests <= 0:
        raise RuntimeError(f"benchmark run {run_dir} has no requests")
    return summary

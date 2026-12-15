# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run a scored Terminal-Bench task through JiuwenSwarm, Harbor, and vLLM."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from agentinfer.agentbench.benchkit.compare import load_summary
from agentinfer.agentbench.request_proxy.request_trace import load_request_facts
from tests.e2e.helpers.benchmark import run_benchmark
from tests.e2e.helpers.case_loader import BenchmarkCase, E2EConfig
from tests.e2e.helpers.ci_artifacts import upload_case_artifacts_on_exit

TASK_ID = "terminal-bench__batched-eval-parity"


@pytest.mark.usefixtures("terminalbench_ci_environment")
def test_terminalbench_with_correctness(
    case_file: Path, benchmark_case: BenchmarkCase, correctness_artifacts: Path
) -> None:
    assert benchmark_case.benchmark_params.get("with-correctness") is True, case_file
    correctness_artifacts.mkdir(parents=True, exist_ok=True)
    dataset_dir = correctness_artifacts / "dataset"
    selection = correctness_artifacts / "selection.txt"
    selection.write_text(f"{TASK_ID}\n", encoding="utf-8")
    case = replace(
        benchmark_case,
        benchmark_params={
            **benchmark_case.benchmark_params,
            "index-path": dataset_dir / "instances.jsonl",
            "selection-path": selection,
        },
    )
    config = replace(
        E2EConfig.from_case(case),
        dataset_output_dir=dataset_dir,
        vllm_log_dir=correctness_artifacts / "vllm-logs",
    )
    output_dir = correctness_artifacts / "run"
    with upload_case_artifacts_on_exit(output_dir):
        run_dir = run_benchmark(config, result_dir=output_dir)
        summary = load_summary(run_dir)
        assert summary["lifecycle"]["status"] == "completed", summary["lifecycle"]
        task = json.loads((run_dir / "tasks" / TASK_ID / "result.json").read_text(encoding="utf-8"))
        requests = load_request_facts(run_dir / "requests.jsonl", session_id=task["session_id"])
        assert any(request.status == "success" for request in requests), "expected a successful task model request"

        correctness = json.loads((run_dir / "correctness.json").read_text(encoding="utf-8"))
        print(
            f"[terminalbench] scored={correctness['scored_trials']}/{correctness['planned_trials']}",
            flush=True,
        )
        for trial in correctness["trials"]:
            exception = trial.get("exception") or {}
            print(
                f"[terminalbench] task={trial['instance_id']!r} rewards={trial['rewards']} "
                f"error={exception.get('exception_type')!r}",
                flush=True,
            )
        assert correctness["task_ids"] == [TASK_ID], correctness
        assert correctness["planned_trials"] == correctness["scored_trials"] == 1, correctness
        (trial,) = correctness["trials"]
        assert trial["available"] and trial["rewards"], trial

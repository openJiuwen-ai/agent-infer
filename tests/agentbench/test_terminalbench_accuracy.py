# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Validate Terminal-Bench accuracy assertions with bounded agent execution."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from tests.e2e.acc.terminalbench import test_terminalbench_accuracy as accuracy
from tests.e2e.helpers.case_loader import load_case_file
from tests.helpers.marks import test_marks

from .request_proxy.test_request_trace import fact
from .test_compare import write_run

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.mark.parametrize("mode", ["completed", "timeout", "unscored", "verifier_error", "no_requests", "failed_run"])
def test_accuracy_accepts_scored_timeouts_and_rejects_incomplete_runs(tmp_path, monkeypatch, mode):
    case_path = Path(__file__).resolve().parents[1] / "e2e/acc/terminalbench/cases/qwen3_coder_fp8_1x1_jiuwenswarm.json"

    def benchmark(config, *, result_dir):
        completed = mode == "completed"
        write_run(
            result_dir,
            completed=int(completed),
            failed=int(not completed),
            status="failed" if mode == "failed_run" else "completed",
        )
        task_dir = result_dir / "tasks" / accuracy.TASK_ID
        task_dir.mkdir(parents=True)
        task = {"session_id": "session", "outcome": "completed" if completed else "failed"}
        task["termination_reason"] = None if completed else "timeout"
        (task_dir / "result.json").write_text(json.dumps(task), encoding="utf-8")
        if mode != "no_requests":
            request = replace(fact(), session_id="session")
            (result_dir / "requests.jsonl").write_text(json.dumps(asdict(request)) + "\n", encoding="utf-8")
        correctness = {
            "task_ids": [accuracy.TASK_ID],
            "planned_trials": 1,
            "scored_trials": 0 if mode == "unscored" else 1,
            "trials": [
                {
                    "instance_id": accuracy.TASK_ID,
                    "available": mode not in {"unscored", "verifier_error"},
                    "rewards": {"reward": 0.0},
                    "exception": {"exception_type": "AgentTimeoutError"} if mode == "timeout" else None,
                }
            ],
        }
        (result_dir / "correctness.json").write_text(json.dumps(correctness), encoding="utf-8")
        return result_dir

    monkeypatch.setattr(accuracy, "run_benchmark", benchmark)
    case = load_case_file(case_path)
    if mode in {"completed", "timeout"}:
        accuracy.test_terminalbench_with_correctness(case_path, case, tmp_path)
    else:
        with pytest.raises(AssertionError):
            accuracy.test_terminalbench_with_correctness(case_path, case, tmp_path)

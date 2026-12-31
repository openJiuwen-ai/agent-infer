# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Validate completed tasks and freeze the exact inputs supplied to the harness."""

import hashlib
import json
import re
from pathlib import Path

from ..artifacts.task_index import load_task_results
from ..artifacts.task_result import TaskResultArtifact
from ..benchmark import Task
from ..common import atomic_write_json
from ..compare import load_summary
from ..swebench.images import ARCHES, image_key


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_digest(value: object) -> str:
    return digest(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def read_object(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def container_image_arch(iid: str, image: object) -> str:
    for arch in ARCHES:
        if image == image_key(iid, arch):
            return arch
    raise ValueError(f"container image differs from task: {iid}")


def _container_patch(task_dir: Path, base_commit: str, source_hashes: dict[str, str]) -> bytes:
    """Verify the exact bytes that will be frozen against both generation receipts."""
    iid = task_dir.name

    def evidence(name: str) -> dict:
        path = task_dir / name
        if not path.is_file():
            raise ValueError(f"container evidence is missing: {iid}/{name}; regenerate the task")
        raw = path.read_bytes()
        source_hashes[f"tasks/{iid}/{name}"] = digest(raw)
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise ValueError(f"expected a JSON object: {path}")
        return record

    container = evidence("container.json")
    # An official image can have an environment commit above the dataset base.
    # The generator verifies that relationship before launching the agent.
    if (
        not isinstance(container.get("base_commit"), str)
        or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", container["base_commit"])
        or not base_commit
        or container.get("task_base_commit") != base_commit
        or container.get("base_commit_verified") is not True
    ):
        raise ValueError(f"container base commit is missing, unverified or differs from dataset: {iid}")
    container_image_arch(iid, container.get("image"))
    status = evidence("dsh-run-status.json")
    for receipt in (container, status):
        if (
            type(receipt.get("exit_code")) is not int
            or receipt["exit_code"] != 0
            or receipt.get("timed_out") is not False
            or receipt.get("termination_reason") is not None
            or receipt.get("failure") is not None
            or receipt.get("error") is not None
        ):
            raise ValueError(f"container execution evidence conflicts with completed task: {iid}")
    # Both receipts are written with the task session. A receipt group that is
    # internally consistent but was restored from another run of the same
    # instance cannot vouch for this result, even when the patch has equal length.
    session_id = json.loads((task_dir / "result.json").read_bytes()).get("session_id")
    if any(receipt.get("session_id") != session_id for receipt in (container, status)):
        raise ValueError(f"container evidence is not bound to the task session: {iid}; regenerate the task")

    patch = (task_dir / "model.patch").read_bytes()
    sha256 = digest(patch)
    records = [container.get("patch"), {"sha256": status.get("patch_sha256"), "bytes": status.get("patch_bytes")}]
    if (task_dir / "patch.json").exists():
        records.append(evidence("patch.json"))
    if status.get("patch") != ("exported" if patch else "no_changes"):
        raise ValueError(f"container patch state differs from generation evidence: {iid}")
    for recorded in records:
        if (
            not isinstance(recorded, dict)
            or recorded.get("sha256") != sha256
            or type(recorded.get("bytes")) is not int
            or recorded["bytes"] != len(patch)
        ):
            raise ValueError(f"container patch differs from generation evidence or lacks a digest: {iid}")
    return patch


def _confirmed_empty_export(task_dir: Path, result: TaskResultArtifact, agent_type: str) -> bool:
    if result.has_patch or result.patch_bytes != 0:
        return False
    if result.agent.type == "jiuwenswarm":
        # Older JiuwenSwarm runs omitted empty diffs and failed the task on export errors.
        return (
            agent_type == "jiuwenswarm"
            and result.outcome == "completed"
            and result.termination_reason is None
            and result.error is None
            and not (task_dir / "jiuwenswarm-patch-error.log").exists()
        )
    status_path = task_dir / "dsh-run-status.json"
    return status_path.is_file() and read_object(status_path).get("patch") == "no_changes"


def prepare_inputs(run: Path) -> dict:
    """Read without changing the original run or substituting reference patches."""
    summary = load_summary(run)
    manifest = read_object(run / "manifest.json")
    config = manifest["config"]
    if config["benchmark"]["name"] != "swebench_verified":
        raise ValueError("evaluate supports swebench_verified only")
    index = read_object(run / "task_index.json")
    if index.get("run_id") != manifest["run_id"] or index.get("schema_version") != "1":
        raise ValueError("task_index identifies a different run or unsupported schema")
    rows = index["tasks"]
    ids = [row["instance_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task ID in task_index")
    loaded_results = load_task_results(run)
    results = {result.instance_id: result for result in loaded_results}
    if len(results) != len(loaded_results):
        raise ValueError("duplicate task ID in result files")
    if set(results) != set(ids):
        raise ValueError("task_index and task results differ")
    for row in rows:
        result = results[row["instance_id"]]
        if (row["outcome"], row["session_id"], row["task_position"]) != (
            result.outcome,
            result.session_id,
            result.task_position,
        ):
            raise ValueError("task_index and task result identity/status differ")
    selected = [row["instance_id"] for row in rows if row["outcome"] == "completed"]
    if len(selected) != summary["tasks"]["completed"]:
        raise ValueError("completed task count differs from summary")
    if not selected:
        raise ValueError("no_completed_tasks")
    container_mode = (config.get("agent") or {}).get("sandbox") == "container"
    dataset_path = Path(config["benchmark"]["index_path"])
    if not dataset_path.is_absolute():
        raise ValueError("source dataset index_path must be absolute for reproducible evaluation")
    dataset_manifest = read_object(dataset_path.with_name("manifest.json"))
    if (dataset_manifest.get("variant"), dataset_manifest.get("split")) != ("verified", "test"):
        raise ValueError("dataset manifest must identify Verified/test")
    if dataset_manifest.get("source") not in {"princeton-nlp/SWE-bench_Verified", "SWE-bench/SWE-bench_Verified"}:
        raise ValueError("unsupported dataset source")
    dataset = {}
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        iid = item["instance_id"]
        if iid in selected:
            if iid in dataset:
                raise ValueError("duplicate selected ID in dataset")
            # Reuse the existing task validation, including filesystem-safe IDs.
            Task(iid, item["repo"], item["base_commit"], item["problem_statement"])
            for key in ("version", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS"):
                if key not in item:
                    raise ValueError(f"dataset missing {key}: {iid}")
            dataset[iid] = item
    if set(dataset) != set(selected):
        raise ValueError("selected tasks are absent from dataset")

    tasks, predictions, patches, prompts = [], [], {}, {}
    source_hashes = {
        name: digest((run / name).read_bytes()) for name in ("manifest.json", "summary.json", "task_index.json")
    }
    for iid in selected:
        result = results[iid]
        task_dir = run / "tasks" / iid
        result_bytes = (task_dir / "result.json").read_bytes()
        if json.loads(result_bytes)["instance_id"] != iid:
            raise ValueError("task directory and result ID differ")
        prompt = (task_dir / "prompt.txt").read_bytes()
        source_hashes[f"tasks/{iid}/result.json"] = digest(result_bytes)
        source_hashes[f"tasks/{iid}/prompt.txt"] = digest(prompt)
        text = prompt.decode("utf-8")
        for label, expected in (
            ("Instance", iid),
            ("Repository", dataset[iid]["repo"]),
            ("Base commit", dataset[iid]["base_commit"]),
        ):
            if not re.search(rf"^{label}: {re.escape(expected)}\s*$", text, flags=re.MULTILINE):
                raise ValueError(f"source prompt {label} differs from dataset: {iid}")
        prompts[iid] = source_hashes[f"tasks/{iid}/prompt.txt"]
        record = {"instance_id": iid, "status": "error", "patch_sha256": None, "reason": None}
        if container_mode and (result.termination_reason is not None or result.error is not None):
            raise ValueError(f"container result conflicts with completed task: {iid}")
        if not container_mode and (task_dir / "container.json").exists():
            raise ValueError(f"container evidence conflicts with local run manifest: {iid}")
        verified_patch = (
            _container_patch(task_dir, dataset[iid]["base_commit"], source_hashes) if container_mode else None
        )
        try:
            path = task_dir / "model.patch"
            if verified_patch is not None:
                patch = verified_patch
            elif path.exists():
                patch = path.read_bytes()
            else:
                if not _confirmed_empty_export(task_dir, result, config["agent"]["type"]):
                    raise ValueError("missing_artifact")
                patch = b""
            if len(patch) != result.patch_bytes or bool(patch) != result.has_patch:
                raise ValueError("artifact_mismatch")
            prediction = patch.decode("utf-8")
            patches[iid] = patch
            predictions.append(
                {"instance_id": iid, "model_name_or_path": config["backend"]["model"], "model_patch": prediction}
            )
            record.update(
                patch_sha256=digest(patch),
                status="empty_patch" if not patch else "error",
                reason=None if not patch else "not_evaluated",
            )
        except (OSError, ValueError) as exc:
            record["reason"] = f"input_error: {exc}"
        tasks.append(record)
    generation = {
        "agent": config["agent"],
        "backend": {k: v for k, v in config["backend"].items() if k not in {"base_url", "metrics_url", "api_key_env"}},
        "experiment": {k: v for k, v in config["experiment"].items() if k != "result_dir"},
        "prompts": prompts,
    }
    return {
        "source_run_id": manifest["run_id"],
        "instance_ids": selected,
        "source_hashes": source_hashes,
        "dataset": [dataset[iid] for iid in selected],
        "dataset_source": dataset_manifest,
        "generation": generation,
        "tasks": tasks,
        "predictions": predictions,
        "patches": patches,
    }


def freeze_inputs(output: Path, prepared: dict) -> dict[str, str]:
    directory = output / "inputs"
    (directory / "patches").mkdir(parents=True)
    atomic_write_json(directory / "task_plan.json", prepared["instance_ids"])
    atomic_write_json(directory / "dataset.json", prepared["dataset"])
    predictions = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in prepared["predictions"])
    (directory / "predictions.jsonl").write_text(predictions, encoding="utf-8")
    for iid, patch in prepared["patches"].items():
        (directory / "patches" / f"{iid}.patch").write_bytes(patch)
    return {
        str(path.relative_to(output)): digest(path.read_bytes())
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }

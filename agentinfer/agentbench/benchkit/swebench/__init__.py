# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""SWE-bench dataset preparation plus container execution support.

``prepare_swebench`` stays importable from this package so the public benchmark
command keeps working; image planning, Docker runtime, DSH injection, and patch
collection live in the sibling modules.
"""

import json
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

from filelock import FileLock

from ..benchmark import PreparedBenchmark, _as_tuple


def prepare_swebench(output_dir: Path) -> PreparedBenchmark:
    """Download SWE-bench Verified metadata and write benchkit local inputs.

    The command writes `instances.jsonl`, `task-lists/default.txt`, and
    `manifest.json`. `default.txt` includes every prepared task ID in upstream
    dataset iteration order; `experiment.task_num` can later choose the first N
    tasks from that generated list.
    """

    if output_dir.exists() and not output_dir.is_dir():
        raise FileExistsError(f"Output path already exists and is not an empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(output_dir / ".prepare.lock"):
        return _prepare_swebench(output_dir)


def _prepare_swebench(output_dir: Path) -> PreparedBenchmark:
    allowed = {".prepare.lock", "repo-cache", "instances.jsonl", "task-lists", "manifest.json"}
    if any(path.name not in allowed and not path.name.startswith(".prepare-") for path in output_dir.iterdir()):
        raise FileExistsError(f"Output path already exists and is not an empty directory: {output_dir}")

    task_list_dir = output_dir / "task-lists"
    task_list_dir.mkdir(parents=True, exist_ok=True)

    index_path = output_dir / "instances.jsonl"
    selection_path = task_list_dir / "default.txt"
    manifest_path = output_dir / "manifest.json"

    if all(path.is_file() for path in (index_path, selection_path, manifest_path)):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("benchmark") != "swebench_verified" or manifest.get("variant") != "verified":
            raise ValueError(f"Incompatible SWE-bench manifest: {manifest_path}")
        return PreparedBenchmark(index_path, selection_path, manifest_path, manifest["rows"])

    dataset = _load_swebench_verified()
    rows = [_normalize_swebench_row(row) for row in dataset]
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output_dir) as directory:
        staging = Path(directory)
        index = staging / "instances.jsonl"
        with index.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        selection = staging / "default.txt"
        selection.write_text("\n".join(cast(str, row["instance_id"]) for row in rows) + "\n", encoding="utf-8")
        manifest = staging / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "benchmark": "swebench_verified",
                    "variant": "verified",
                    "source": "princeton-nlp/SWE-bench_Verified",
                    "split": "test",
                    "rows": len(rows),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        index.replace(index_path)
        selection.replace(selection_path)
        manifest.replace(manifest_path)

    return PreparedBenchmark(
        index_path=index_path,
        selection_path=selection_path,
        manifest_path=manifest_path,
        rows=len(rows),
    )


def _load_swebench_verified() -> Iterable[Mapping[str, object]]:
    from datasets import load_dataset

    dataset = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    return cast(Iterable[Mapping[str, object]], dataset)


def _normalize_swebench_row(row: Mapping[str, object]) -> dict[str, object]:
    fail_to_pass = list(_as_tuple(row.get("fail_to_pass", row.get("FAIL_TO_PASS", []))))
    pass_to_pass = list(_as_tuple(row.get("pass_to_pass", row.get("PASS_TO_PASS", []))))
    return {
        "repo": row.get("repo", ""),
        "instance_id": row.get("instance_id", ""),
        "base_commit": row.get("base_commit", ""),
        "patch": row.get("patch", ""),
        "test_patch": row.get("test_patch", ""),
        "problem_statement": row.get("problem_statement", ""),
        "created_at": row.get("created_at"),
        "version": row.get("version"),
        "FAIL_TO_PASS": fail_to_pass,
        "PASS_TO_PASS": pass_to_pass,
        "fail_to_pass": fail_to_pass,
        "pass_to_pass": pass_to_pass,
        "environment_setup_commit": row.get("environment_setup_commit"),
        "difficulty": row.get("difficulty"),
    }

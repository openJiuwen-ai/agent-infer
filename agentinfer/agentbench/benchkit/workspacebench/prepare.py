# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Materialize two independent Full workspaces with the pinned official scripts."""

import json
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

from filelock import FileLock

from ..benchmark import PreparedBenchmark
from ..common import atomic_write_json
from . import FILES_REVISION, LANGUAGES, REVISION, TASK_REVISION, UPSTREAM


def prepare(output: Path) -> PreparedBenchmark:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".prepare.lock"), timeout=0):
        return _prepare(output)


def _prepare(output: Path) -> PreparedBenchmark:
    manifest = output / "manifest.json"
    index = output / "instances.jsonl"
    selection = output / "task-lists" / "all.txt"
    marker = output / ".workspacebench-preparing"
    checkout = output / "upstream"
    versions = {"evaluation_revision": REVISION, "task_revision": TASK_REVISION, "workspace_revision": FILES_REVISION}
    if manifest.exists():
        # Older exports could keep their pinned checkout outside the data directory.
        if not checkout.exists() and index.is_file() and selection.is_file():
            source = json.loads(manifest.read_text(encoding="utf-8"))
            if source.get("benchmark") == "workspacebench" and all(source.get(k) == v for k, v in versions.items()):
                rows_count = int(source["rows"])
                with tempfile.TemporaryDirectory(dir=output) as temp_dir:
                    staging = Path(temp_dir) / "upstream"
                    _prepare_upstream(staging)
                    staging.rename(checkout)
                return PreparedBenchmark(index, selection, manifest, rows_count)
        raise FileExistsError(f"Choose an empty Workspace-Bench destination: {output}")
    reserved = {".prepare.lock"}
    if not marker.exists() and (checkout / ".git").exists():
        evaluation_path(checkout)
        reserved.update({"upstream", "upstream.lock"})
    if not marker.exists() and any(p.name not in reserved for p in output.iterdir()):
        raise FileExistsError(f"Choose an empty Workspace-Bench destination: {output}")
    marker.touch()
    evaluation = _prepare_upstream(checkout)
    roles = runpy.run_path(str(evaluation / "scripts/build_run_config.py"))["ROLE_DIRS"]
    make_filesys = runpy.run_path(str(evaluation / "src/filesys_utils.py"))["make_filesys"]
    rows = []
    for language in LANGUAGES:
        root = output / language
        root.mkdir(exist_ok=True)
        _assets(evaluation, root, language)
        language_rows = _index(root, language, roles)
        for role, prefix in roles.items():
            standard = root / "filesys" / f"{prefix}_standard"
            if not standard.exists():
                staging = standard.with_suffix(".preparing")
                make_filesys(str(root / "filesys" / f"{prefix}_raw"), str(staging), role, str(root / "tasks"))
                staging.rename(standard)
        rows.extend(language_rows)
    rows.sort(key=lambda row: (row["absolute_id"], LANGUAGES.index(row["language"])))
    temp = index.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    os.replace(temp, index)
    selection.parent.mkdir(exist_ok=True)
    all_ids = [row["instance_id"] for row in rows]
    selection.write_text("\n".join(all_ids) + "\n")
    atomic_write_json(
        manifest,
        {
            "benchmark": "workspacebench",
            "split": "full",
            "rows": len(rows),
            "languages": LANGUAGES,
            **versions,
        },
    )
    marker.unlink()
    return PreparedBenchmark(index, selection, manifest, len(rows))


def _prepare_upstream(checkout: Path) -> Path:
    if not (checkout / ".git").exists():
        subprocess.run(["git", "init", str(checkout)], check=True)
    git = ["git", "-C", str(checkout)]
    if subprocess.run([*git, "cat-file", "-e", REVISION], capture_output=True).returncode:
        subprocess.run([*git, "fetch", "--depth=1", UPSTREAM, REVISION], check=True)
    subprocess.run([*git, "checkout", "--detach", REVISION], check=True)
    return evaluation_path(checkout)


def evaluation_path(checkout: Path) -> Path:
    """Resolve the pinned, unmodified upstream evaluation code."""
    if not (checkout / ".git").exists():
        raise FileNotFoundError(f"Run 'prepare workspacebench' to populate {checkout}")
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if (
        revision != REVISION
        or subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "evaluation"]).returncode
    ):
        raise ValueError(f"Workspace-Bench requires the unmodified evaluation sources at {REVISION}")
    return checkout.resolve() / "evaluation"


def _assets(evaluation: Path, root: Path, language: str) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    official = runpy.run_path(str(evaluation / "scripts/download_hf_assets.py"))
    if not (root / "tasks").is_dir():
        directory = f"task_clean_{language}"
        staging = root / ".download"
        snapshot_download(
            "Workspace-Bench/Workspace-Bench",
            repo_type="dataset",
            revision=TASK_REVISION,
            allow_patterns=[f"{directory}/**"],
            local_dir=staging,
        )
        official["_normalize_task_metadata_files"](staging / directory, expected_language=language)
        (staging / directory).rename(root / "tasks")
    if not (root / "filesys").is_dir():
        archive = hf_hub_download(
            "Workspace-Bench/Workspace-Bench-Workspaces",
            f"filesys_{language}.zip",
            repo_type="dataset",
            revision=FILES_REVISION,
        )
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp) / "filesys"
            official["_extract_workspace_archive"](Path(archive), staging, False, language)
            staging.rename(root / "filesys")


def _index(root: Path, language: str, roles: dict[str, str]) -> list[dict]:
    rows = {}
    for path in sorted((root / "tasks").glob("*/metadata.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        number = int(meta["absolute_id"])
        if number in rows or meta.get("language") != language:
            raise ValueError(f"Duplicate task or wrong language: {path}")
        for item in meta.get("data_manifest", []):
            source = (path.parent / item["stored_relpath"]).resolve()
            if not source.is_relative_to(path.parent.resolve()) or not source.is_file():
                raise ValueError(f"Missing task input at {source}")
        prefix = roles[meta["file_system"]]
        rows[number] = {
            "instance_id": f"wsb-{language}-{number:04d}",
            "absolute_id": number,
            "language": language,
            "problem_statement": meta["task"],
            "difficulty": meta.get("task_diff"),
            "metadata_path": str(path.relative_to(root.parent)),
            "standard_path": f"{language}/filesys/{prefix}_standard",
        }
    if set(rows) != set(range(1, 389)):
        raise ValueError(f"Incomplete {language} Full dataset ({len(rows)}/388)")
    return list(rows.values())

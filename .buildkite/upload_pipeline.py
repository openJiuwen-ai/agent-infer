#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Expand hardware presets and optionally filter PR jobs before uploading.

Buildkite does not read hardware.yml. This script is the step that turns
`mirror_hardwares: l20_1` into agents, plugins, and env.
With --filter-pr-changes, each job declares its own PR path rules in
`source_file_dependencies`. Jobs without that key always run.
Use --gpu to upload the selected GPU tests and their shared image steps together.
"""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyyaml"],
        check=True,
    )
    import yaml


class _Dumper(yaml.SafeDumper):
    """Dump YAML null as ``~`` so a wait step stays ``wait: ~``."""


def _represent_none(dumper, _data):
    return dumper.represent_scalar("tag:yaml.org,2002:null", "~")


_Dumper.add_representer(type(None), _represent_none)

ROOT = Path(__file__).resolve().parent
GPU_LANES = {"ready": "test-ready.yml", "nightly-test": "test-nightly.yml"}
DOC_SUFFIXES = (".md", ".rst")


def _load(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must be a YAML mapping")
    return data


def resolve_changed_files(env: Mapping[str, str]) -> list[str] | None:
    """Resolve the full PR diff, keeping all jobs when it cannot be verified."""
    pr = env.get("BUILDKITE_PULL_REQUEST", "false")
    base = env.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "")
    if (
        not pr.isdecimal()
        or int(pr) == 0
        or not base
        or env.get("NIGHTLY") == "1"
        or env.get("BUILDKITE_SOURCE") == "schedule"
    ):
        return None

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=ROOT.parent, stderr=subprocess.PIPE, timeout=60)

    try:
        git("check-ref-format", "--branch", base)
        # Fetch on every build: a local target ref can be missing or stale.
        git("fetch", "--no-tags", "origin", f"refs/heads/{base}")
        ancestor = git("merge-base", "FETCH_HEAD", "HEAD").decode("ascii").strip()
        # Treat renames as delete/add so both the old and new paths can match.
        diff = git("diff", "--name-status", "--no-renames", "-z", ancestor, "HEAD", "--")
        if not diff.endswith(b"\0"):
            return None
        fields = diff[:-1].decode("utf-8", errors="surrogateescape").split("\0")
        if len(fields) % 2:
            return None
        paths = fields[1::2]
        added = {
            path
            for status, path in zip(fields[::2], paths, strict=True)
            if status == "A" and path.startswith("agentinfer/") and not path.endswith(DOC_SUFFIXES)
        }
        if added and _has_unclassified_sources(added):
            return None
        return paths
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        print(f"Could not resolve the PR diff ({exc}).", file=sys.stderr)
        return None


def _matches_changes(dependencies: list[str], changed_files: list[str] | None, label: str) -> bool:
    """A job needs at least one changed path that it includes and does not exclude."""
    if not isinstance(dependencies, list) or any(
        not isinstance(path, str) or not path.removeprefix("!").strip() for path in dependencies
    ):
        raise SystemExit(f"source_file_dependencies must be a list of paths in {label!r}")
    included = [path for path in dependencies if not path.startswith("!")]
    excluded = [path[1:] for path in dependencies if path.startswith("!")]
    if not included:
        raise SystemExit(f"source_file_dependencies must include at least one path in {label!r}")

    def matches(path: str, rules: list[str]) -> bool:
        if path in rules:
            return True
        if path.endswith(DOC_SUFFIXES):
            return False
        # Match dir/* only for direct children, even when an adapter lives under dir/.
        parent = path.rpartition("/")[0]
        return f"{parent}/*" in rules or any(rule.endswith("/") and path.startswith(rule) for rule in rules)

    # An exclusion only removes that path. Other files in the PR can still select this job.
    return not changed_files or any(matches(path, included) and not matches(path, excluded) for path in changed_files)


def _apply_preset(step: dict, presets: dict) -> None:
    name = step.pop("mirror_hardwares")
    try:
        preset = copy.deepcopy(presets[name])
    except KeyError as exc:
        known = ", ".join(sorted(presets))
        raise SystemExit(f"unknown mirror_hardwares {name!r}; known: {known}") from exc

    host_only = bool(step.pop("host_only", False))
    image_build = step.pop("docker_compose_build", None)

    env = dict(preset.get("env") or {})
    env.update(step.get("env") or {})

    if "agents" not in step:
        step["agents"] = preset["agents"]

    if host_only:
        if env:
            step["env"] = env
        return

    # Bake plus the containerd image store fails with `image "...": already
    # exists` when a build replaces a tag. Test steps do not build; this still
    # covers a plugin build.
    env.setdefault("COMPOSE_BAKE", "false")
    env.setdefault("BUILDX_NO_DEFAULT_ATTESTATIONS", "1")
    step["env"] = env

    # Explicit job plugins override the hardware preset's defaults.
    plugins = copy.deepcopy(step.get("plugins", preset.get("plugins")) or [])
    if image_build:
        for plugin in plugins:
            for config in plugin.values():
                if isinstance(config, dict):
                    config.pop("run", None)
                    config["build"] = image_build
    if plugins:
        step["plugins"] = plugins


def _expand_steps(steps: list, presets: dict, changed_files: list[str] | None) -> list:
    expanded = []
    for step in steps:
        if not isinstance(step, dict):
            expanded.append(step)
            continue
        step = step.copy()
        if "source_file_dependencies" in step:
            label = step.get("label") or step.get("key") or step.get("group") or "<unlabeled>"
            if not _matches_changes(step.pop("source_file_dependencies"), changed_files, label):
                print(f"Skipping {label!r}: no matching PR changes.", file=sys.stderr)
                continue
        if step.get("steps"):
            step["steps"] = _expand_steps(step["steps"], presets, changed_files)
            if not step["steps"]:
                continue
        if "mirror_hardwares" in step:
            _apply_preset(step, presets)
        expanded.append(step)
    return expanded


def _prepare_pipeline(pipeline_path: Path, hardware_path: Path, changed_files: list[str] | None) -> dict:
    hardware = _load(hardware_path)
    presets = hardware.get("mirror_hardwares")
    if not isinstance(presets, dict) or not presets:
        raise SystemExit(f"{hardware_path} has no mirror_hardwares presets")
    pipeline = _load(pipeline_path)
    if "steps" in pipeline:
        pipeline["steps"] = _expand_steps(pipeline["steps"], presets, changed_files)
    return pipeline


def _gpu_jobs(steps: list):
    for step in steps:
        if "steps" in step:
            yield from _gpu_jobs(step["steps"])
        else:
            yield step


def _has_unclassified_sources(added: set[str]) -> bool:
    """Check both lanes so a Nightly-only adapter never forces Ready jobs."""
    for lane in GPU_LANES.values():
        for job in _gpu_jobs(_load(ROOT / lane)["steps"]):
            if "source_file_dependencies" in job:
                rules = job["source_file_dependencies"]
                added = {path for path in added if not _matches_changes(rules, [path], job["key"])}
                if not added:
                    return False
    print(f"New source paths without a GPU job: {sorted(added)!r}. Keeping all jobs.", file=sys.stderr)
    return True


def gpu_pipeline(hardware_path: Path, env: Mapping[str, str], changed_files: list[str] | None = None) -> dict:
    """Select both lanes before scheduling the image shared by their consumers."""
    labels = {label.strip() for label in env.get("BUILDKITE_PULL_REQUEST_LABELS", "").split(",")}
    if env.get("NIGHTLY") == "1":
        labels.add("nightly-test")
    lanes = [lane for label, lane in GPU_LANES.items() if label in labels]
    if not lanes:
        raise SystemExit("GPU upload requires the ready or nightly-test label or NIGHTLY=1")

    tests = []
    for lane in lanes:
        tests.extend(_prepare_pipeline(ROOT / lane, hardware_path, changed_files)["steps"])
    if not tests:
        return {"steps": []}

    build, cleanup = _load(ROOT / "pipeline.yml")["gpu_image_steps"]
    cleanup["depends_on"].extend(job["key"] for job in _gpu_jobs(tests))
    return {"steps": [build, *tests, cleanup]}


def _dump(pipeline: dict) -> str:
    return yaml.dump(pipeline, Dumper=_Dumper, sort_keys=False)


def render(pipeline_path: Path, hardware_path: Path, *, changed_files: list[str] | None = None) -> str:
    return _dump(_prepare_pipeline(pipeline_path, hardware_path, changed_files))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group()
    target.add_argument("pipeline", nargs="?", type=Path)
    target.add_argument("--gpu", action="store_true", help="select GPU lanes and manage the shared image")
    parser.add_argument(
        "--hardware",
        default=str(ROOT / "hardware.yml"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the expanded pipeline instead of uploading",
    )
    parser.add_argument(
        "--filter-pr-changes",
        action="store_true",
        help="omit opted-in jobs when no PR changes match their source dependencies",
    )
    args = parser.parse_args(argv)

    changed_files = resolve_changed_files(os.environ) if args.filter_pr_changes else None
    if args.filter_pr_changes and not changed_files:
        print("PR path filtering bypassed. Keeping all jobs.", file=sys.stderr)
    if args.gpu:
        pipeline = gpu_pipeline(Path(args.hardware), os.environ, changed_files)
    else:
        pipeline = _prepare_pipeline(args.pipeline or ROOT / "test-ready.yml", Path(args.hardware), changed_files)
    if args.dry_run or not os.environ.get("BUILDKITE_JOB_ID"):
        sys.stdout.write(_dump(pipeline))
        return
    # Nightly has no unconditional GPU steps. An unrelated PR can omit the entire group.
    if changed_files and pipeline.get("steps") == []:
        print("No matching PR jobs. Skipping upload.", file=sys.stderr)
        return

    subprocess.run(
        ["buildkite-agent", "pipeline", "upload"],
        input=_dump(pipeline),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()

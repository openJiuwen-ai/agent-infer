#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Expand hardware presets and optionally filter PR jobs before uploading.

Buildkite does not read hardware.yml. This script is the step that turns
`mirror_hardwares: l20_1` into agents, plugins, and env.
Ready and Nightly jobs declare their PR path rules in
`source_file_dependencies`. Jobs without that key always run.
"""

from __future__ import annotations

import argparse
import copy
import os
import re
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
READY_PATH = ".buildkite/test-ready.yml"
GPU_PIPELINES = ("test-ready.yml", "test-nightly.yml")
DOC_SUFFIXES = (".md", ".rst")


def _load(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must be a YAML mapping")
    return data


def _checkout_base(fetch_head: Path, base: str, head: bytes) -> str | None:
    """Only trust a target fetched together with this checkout's commit."""
    entries = [line.split(b"\t", 2) for line in fetch_head.read_bytes().splitlines()]
    if not any(entry[0] == head for entry in entries):
        return None
    prefix = f"branch '{base}' of ".encode()
    for entry in entries:
        if len(entry) == 3 and entry[2].startswith(prefix) and re.fullmatch(rb"[0-9a-f]{40}", entry[0]):
            return entry[0].decode("ascii")
    return None


def _exclude_unchanged_ready_jobs(base: dict, current: dict) -> None:
    """Compare jobs in place only when their enclosing pipeline and groups match."""
    if not isinstance(base, dict) or not isinstance(current, dict):
        return
    old, new = base.get("steps"), current.get("steps")
    if not isinstance(old, list) or not isinstance(new, list) or len(old) != len(new):
        return
    if {**base, "steps": None} != {**current, "steps": None}:
        return
    for before, after in zip(old, new, strict=True):
        if not isinstance(after, dict):
            continue
        if "steps" in after:
            _exclude_unchanged_ready_jobs(before, after)
        elif isinstance(after.get("source_file_dependencies"), list) and before == after:
            after["source_file_dependencies"] = [*after["source_file_dependencies"], f"!{READY_PATH}"]


def resolve_changed_files(env: Mapping[str, str], *, ready_pipeline: dict | None = None) -> list[str] | None:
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
        fetch_head = git("rev-parse", "--git-path", "FETCH_HEAD").rstrip(b"\n")
        head = git("rev-parse", "HEAD").strip()
        target = _checkout_base(ROOT.parent / os.fsdecode(fetch_head), base, head)
        if not target:
            print("PR base missing from checkout. Keeping all jobs.", file=sys.stderr)
            return None
        ancestor = git("merge-base", target, "HEAD").decode("ascii").strip()
        print(f"Using checkout base {target[:12]} for PR path filtering.", file=sys.stderr)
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
        if ready_pipeline is not None and READY_PATH in paths:
            previous = yaml.safe_load(git("show", f"{ancestor}:{READY_PATH}"))
            _exclude_unchanged_ready_jobs(previous, ready_pipeline)
        return paths
    except (OSError, subprocess.SubprocessError, UnicodeError, yaml.YAMLError) as exc:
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


def _prepare_pipeline(pipeline: dict, hardware_path: Path, changed_files: list[str] | None) -> dict:
    hardware = _load(hardware_path)
    presets = hardware.get("mirror_hardwares")
    if not isinstance(presets, dict) or not presets:
        raise SystemExit(f"{hardware_path} has no mirror_hardwares presets")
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
    for lane in GPU_PIPELINES:
        for job in _gpu_jobs(_load(ROOT / lane)["steps"]):
            if "source_file_dependencies" in job:
                rules = job["source_file_dependencies"]
                added = {path for path in added if not _matches_changes(rules, [path], job["key"])}
                if not added:
                    return False
    print(f"New source paths without a GPU job: {sorted(added)!r}. Keeping all jobs.", file=sys.stderr)
    return True


def _dump(pipeline: dict) -> str:
    return yaml.dump(pipeline, Dumper=_Dumper, sort_keys=False)


def render(pipeline_path: Path, hardware_path: Path, *, changed_files: list[str] | None = None) -> str:
    return _dump(_prepare_pipeline(_load(pipeline_path), hardware_path, changed_files))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pipeline", nargs="?", type=Path, default=ROOT / "test-ready.yml")
    parser.add_argument(
        "--hardware",
        default=str(ROOT / "hardware.yml"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the expanded pipeline instead of uploading",
    )
    args = parser.parse_args(argv)

    pipeline = _load(args.pipeline)
    changed_files = None
    if args.pipeline.name in GPU_PIPELINES:
        ready = pipeline if args.pipeline.name == "test-ready.yml" else None
        changed_files = resolve_changed_files(os.environ, ready_pipeline=ready)
    pipeline = _prepare_pipeline(pipeline, Path(args.hardware), changed_files)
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

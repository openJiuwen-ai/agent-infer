# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Grade frozen task outputs in separate official Claude judge containers."""

import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
import warnings
from getpass import GetPassWarning, getpass
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from filelock import FileLock
from pydantic import ConfigDict, Field, SecretStr

from ..common import atomic_write_json
from ..config import StrictModel
from . import IMAGE, LANGUAGES
from .judge_worker import RELAY_PORT, RELAY_SOCKET

_JUDGE_ENV = {"baseUrl": "JUDGE_BASE_URL", "model": "JUDGE_MODEL", "apiKey": "JUDGE_API_KEY"}


class JudgeConfig(StrictModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    baseUrl: str = Field(min_length=1)
    model: str = Field(min_length=1)
    apiKey: SecretStr
    model_name: str = "official"
    timeout_seconds: int = Field(3600, ge=1)


def load_judge_config(path: Path | None) -> JudgeConfig:
    """Load explicit, environment, or saved judge settings, prompting once on a terminal."""
    if path is not None:
        return _validate_judge_config(_read_judge_yaml(path))

    environment = {key: value for key, variable in _JUDGE_ENV.items() if (value := os.environ.get(variable))}
    if len(environment) == len(_JUDGE_ENV):
        return _validate_judge_config(environment)
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    saved = config_home / "agentinfer" / "workspacebench-judge.yaml"
    if saved.exists():
        return _validate_judge_config(_read_judge_yaml(saved))
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        raise ValueError(
            "Configure the Workspace-Bench judge once in a terminal, set JUDGE_BASE_URL, "
            "JUDGE_MODEL, and JUDGE_API_KEY, or pass --config"
        )

    saved.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with FileLock(saved.with_suffix(".lock")):
        if saved.exists():
            return _validate_judge_config(_read_judge_yaml(saved))
        print(f"Workspace-Bench judge setup. Settings are saved to {saved}.", file=sys.stderr)
        try:
            for key, label in (("baseUrl", "Judge service base URL"), ("model", "Judge model ID")):
                if key not in environment:
                    print(f"{label}: ", end="", file=sys.stderr, flush=True)
                    environment[key] = input().strip()
            if "apiKey" not in environment:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", GetPassWarning)
                    environment["apiKey"] = getpass("Judge API key: ").strip()
        except (EOFError, KeyboardInterrupt, GetPassWarning):
            raise ValueError("Workspace-Bench judge setup requires an interactive terminal") from None
        config = _validate_judge_config(environment)
        handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=saved.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                yaml.safe_dump(environment, handle)
            temporary.replace(saved)
        finally:
            temporary.unlink(missing_ok=True)
        return config


def _read_judge_yaml(path: Path) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f":{mark.line + 1}:{mark.column + 1}" if mark else ""
        raise ValueError(f"Invalid Workspace-Bench judge YAML at {path}{location}") from None


def _validate_judge_config(data: object) -> JudgeConfig:
    if not isinstance(data, dict):
        raise ValueError("Expected Workspace-Bench judge YAML")
    for key, value in data.items():
        if isinstance(value, str) and (variable := re.fullmatch(r"\$\{(\w+)\}", value)):
            data[key] = os.environ.get(variable[1])
            if not data[key]:
                raise ValueError(f"Missing judge environment variable {variable[1]}")
    if "model_name" not in data and isinstance(data.get("model"), str):
        data["model_name"] = re.sub(r"[^\w.-]+", "_", data["model"]).strip("._") or "judge"
    config = JudgeConfig.model_validate(data)
    if not config.apiKey.get_secret_value() or not re.fullmatch(r"[\w.-]+", config.model_name):
        raise ValueError("A judge API key and a filename-safe model_name are required")
    try:
        url = urlsplit(config.baseUrl)
        valid_url = url.scheme in {"http", "https"} and bool(url.hostname)
    except ValueError:
        valid_url = False
    if not valid_url:
        raise ValueError("Workspace-Bench judge baseUrl must be an absolute HTTP(S) URL")
    return config


def score(raw: dict, rubrics: list[str]) -> int:
    judge = raw.get("judge") or {}
    if not rubrics or not judge or judge.get("error"):
        raise ValueError("Official judge failed or returned no judge evidence")
    items = raw["rubrics"]
    by_index = {row["index"]: row for row in items if isinstance(row, dict) and type(row.get("index")) is int}
    if len(items) != len(rubrics) or set(by_index) != set(range(len(rubrics))):
        raise ValueError("Missing, duplicate or extra rubric indices")
    for index, text in enumerate(rubrics):
        row = by_index[index]
        if row.get("rubric") != text or type(row.get("passed")) is not bool:
            raise ValueError(f"Invalid official evidence for rubric {index}")
    return sum(row["passed"] for row in items)


def image_id() -> str:
    """Resolve the configured local judge image."""
    name = os.environ.get("AGENTBENCH_WORKSPACEBENCH_IMAGE", IMAGE)
    try:
        return subprocess.check_output(
            ["docker", "image", "inspect", "-f", "{{.Id}}", name], text=True, stderr=subprocess.PIPE, timeout=15
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Cannot resolve local Workspace-Bench judge image {name}: {exc.stderr.strip()}") from None


def _judge_container_args(name: str, model: str) -> list[str]:
    uid, gid = (os.getuid(), os.getgid()) if os.getuid() else (65534, 65534)
    args = [
        "docker",
        "run",
        "--rm",
        "--init",
        "-i",
        "--name",
        name,
        "--network",
        "none",
        "--user",
        f"{uid}:{gid}",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--cpus",
        "2",
        "--memory",
        "8g",
        "--pids-limit",
        "512",
        "--tmpfs",
        "/tmp:rw,exec,mode=1777",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
    ]
    # The SDK makes auxiliary requests such as Haiku calls using the same relay.
    for key in (
        "CLAUDE_CODE_SUBAGENT_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
    ):
        args.extend(["-e", f"{key}={model}"])
    return args


def _judge_one(run: Path, row: dict, directory: Path, config: JudgeConfig, image: str) -> tuple[int, int]:
    from .judge_relay import judge_relay

    root = run / "tasks" / row["instance_id"]
    case = root / "official" / str(row["absolute_id"])
    metadata = json.loads((root / "metadata.json").read_text())
    source = Path(row["metadata_path"]).parent / "data"
    if not (case / "agent.json").is_file() or not (case / "output").is_dir():
        raise ValueError("No official execution evidence")
    if not source.is_dir() and metadata.get("data_manifest"):
        raise FileNotFoundError(f"Original task inputs unavailable: {source}")
    directory.mkdir(parents=True)
    if os.getuid() == 0:
        os.chown(directory, 65534, 65534)
    name = f"agentbench-wsb-judge-{uuid.uuid4().hex}"
    with (
        tempfile.TemporaryDirectory() as tmp,
        judge_relay(
            Path(tmp) / RELAY_SOCKET.name,
            config.baseUrl,
            config.model,
            config.apiKey.get_secret_value(),
            config.timeout_seconds,
        ) as token,
    ):
        settings = Path(tmp) / "evaluation.yaml"
        settings.write_text(
            yaml.safe_dump(
                {
                    "model": config.model,
                    "model_name": config.model_name,
                    "baseUrl": f"http://127.0.0.1:{RELAY_PORT}",
                    "apiKey": token,
                }
            )
        )
        settings.chmod(0o400)
        if os.getuid() == 0:
            os.chown(settings, 65534, 65534)
        # Use the current launcher with older recorded images as well.
        launcher = Path(__file__).with_name("judge_worker.py").resolve()
        command = [
            *_judge_container_args(name, config.model),
            "-v",
            f"{settings}:/evaluation.yaml:ro",
            "-v",
            f"{Path(tmp) / RELAY_SOCKET.name}:{RELAY_SOCKET}:ro",
            "-v",
            f"{launcher}:/judge-worker.py:ro",
            "-v",
            f"{root / 'metadata.json'}:/evidence/metadata.json:ro",
            "-v",
            f"{case / 'agent.json'}:/evidence/agent.json:ro",
            "-v",
            f"{case / 'output'}:/evidence/output:ro",
            "-v",
            f"{directory}:/scores:rw",
        ]
        if source.exists():
            command += ["-v", f"{source}:/inputs/data:ro"]
        with (directory / "judge.log").open("wb") as log:
            try:
                subprocess.run(
                    [*command, image, "python", "/judge-worker.py"],
                    check=True,
                    timeout=config.timeout_seconds,
                    stdout=log,
                    stderr=log,
                )
            finally:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False, timeout=30)
    raw = json.loads((directory / f"rubrics_judge--{config.model_name}.json").read_text())
    rubrics = metadata["rubrics"]
    return score(raw, rubrics), len(rubrics)


def evaluate(run: Path, config: JudgeConfig, output_dir: Path | None = None) -> tuple[Path, int]:
    run = run.resolve()
    manifest = json.loads((run / "workspacebench.json").read_text())
    judge_image = manifest.get("image_id") or image_id()
    directory = (output_dir or run / "evaluations" / f"eval-{uuid.uuid4().hex}").resolve()
    directory.mkdir(parents=True, exist_ok=False)
    tasks = []
    summary = {lang: {"planned": 0, "scored": 0, "passed_rubrics": 0, "evaluated_rubrics": 0} for lang in LANGUAGES}
    for row in manifest["tasks"]:
        language = row["language"]
        counts = summary[language]
        counts["planned"] += 1
        record = {"instance_id": row["instance_id"], "language": language}
        try:
            passed, total = _judge_one(run, row, directory / row["instance_id"], config, judge_image)
            record.update(status="scored", passed=passed, total=total)
            counts["passed_rubrics"] += passed
            counts["evaluated_rubrics"] += total
            counts["scored"] += 1
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            record.update(status="error", error=str(exc))
        tasks.append(record)
    languages = {
        lang: {
            **counts,
            "rubric_pass_rate": counts["passed_rubrics"] / counts["evaluated_rubrics"]
            if counts["evaluated_rubrics"]
            else None,
            "coverage": counts["scored"] / counts["planned"] if counts["planned"] else None,
        }
        for lang, counts in summary.items()
    }
    complete = bool(tasks) and all(task["status"] == "scored" for task in tasks)
    atomic_write_json(
        directory / "correctness.json",
        {
            "benchmark": "workspacebench",
            "source_run_id": run.name,
            "source": manifest["source"],
            "image_id": judge_image,
            "judge_model": config.model,
            "complete": complete,
            "languages": languages,
            "tasks": tasks,
        },
    )
    return directory, 0 if complete else 1

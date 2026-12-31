# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Discover trusted benchmark declarations without importing their Python code."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

BUILTINS = Path(__file__).resolve().parents[1] / "plugins"
PLUGIN_ROOT = "AGENTBENCH_PLUGIN_ROOT"
ID_PATTERN = r"^[a-z][a-z0-9_-]*$"
Entry = Annotated[str, Field(pattern=r"^[a-zA-Z_]\w*\.[a-zA-Z_]\w*$")]


class Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Evaluation(Declaration):
    mode: Literal["none", "inline", "post_run"] = "none"
    entrypoint: Entry | None = None


class Execution(Declaration):
    entrypoint: Entry | None = None


class Output(Declaration):
    type: Literal["files", "patch", "trial"] = "files"
    directory: str = "model_output"
    required_field: str = "output_files"
    required: list[str] | None = None


class PluginManifest(Declaration):
    id: str = Field(pattern=ID_PATTERN)
    api_version: int = Field(ge=1, le=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+([-+][\w.-]+)?$")
    entrypoint: Entry | None = None
    environments: list[str] = Field(min_length=1)
    environment_adapter: Entry | None = None
    agents: dict[str, list[str]] = Field(min_length=1)
    execution: Execution = Execution()
    output: Output = Output()
    evaluation: Evaluation = Evaluation()
    image: str | None = None
    source: str | None = None
    revision: str | None = None
    fields: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_capabilities(self) -> PluginManifest:
        from ..agents.registry import get_runtime

        for agent, profiles in self.agents.items():
            runtime = get_runtime(agent)
            if not profiles or any(runtime.get_profile(p).name != p for p in profiles):
                raise ValueError(f"{self.id}: expected canonical profiles for {agent}")
        if len(self.environments) != len(set(self.environments)):
            raise ValueError("Duplicate plugin environment")
        if self.environment_adapter is None and set(self.environments) - {
            "git",
            "file_workspace",
            "swebench_container",
            "harbor",
        }:
            raise ValueError("Unknown environment requires environment_adapter")
        if "swebench_container" in self.environments:
            if self.output.type != "patch" or self.evaluation.mode == "inline" or self.execution.entrypoint:
                raise ValueError("Instance containers require patch output and the DSH runner without inline scoring")
            if not self.image and not self.entrypoint:
                raise ValueError("Provide a trusted image or an image-resolving plugin")
        if self.evaluation.mode == "none" and self.evaluation.entrypoint:
            raise ValueError("An evaluator requires inline or post_run mode")
        if self.evaluation.mode != "none" and not (self.entrypoint or self.evaluation.entrypoint):
            raise ValueError("Missing official evaluation entrypoint")
        return self

    def check_agent(self, agent) -> None:
        if agent.profile not in self.agents.get(agent.type, []):
            raise ValueError(f"{self.id} does not support {agent.type}/{agent.profile}")
        if agent.sandbox == "local" and self.environments == ["swebench_container"]:
            raise ValueError(f"{self.id} requires agent.sandbox=container")
        if agent.sandbox == "container" and "swebench_container" not in self.environments:
            raise ValueError(f"{self.id} does not support agent.sandbox=container")


def discover() -> dict[str, Path]:
    """Only installation and operator-configured roots are trusted, never data/run directories."""
    roots = [BUILTINS]
    for value in os.environ.get(PLUGIN_ROOT, "").split(os.pathsep):
        if value:
            root = Path(value).expanduser()
            if not root.is_absolute() or not root.is_dir():
                raise ValueError(f"{PLUGIN_ROOT} requires an absolute directory: {value}")
            roots.append(root.resolve())
    paths: dict[str, Path] = {}
    for root in dict.fromkeys(roots):
        for path in sorted(root.glob("*/plugin.yaml")):
            name = path.parent.name
            if name == "swebench" or not re.fullmatch(ID_PATTERN, name):
                raise ValueError(f"Invalid or reserved benchmark ID: {name}")
            if name in paths:
                raise ValueError(f"Duplicate benchmark ID {name}: {paths[name]} and {path}")
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                raise ValueError(f"Expected local plugin declaration: {path}")
            paths[name] = path
    return paths


def declaration(name: str) -> tuple[PluginManifest, Path]:
    path = discover().get(name)
    if path is None:
        raise ValueError(f"unsupported benchmark dataset: {name}")
    try:
        manifest = PluginManifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"Invalid plugin declaration {path}: {exc}") from exc
    if manifest.id != name:
        raise ValueError(f"Plugin ID {manifest.id!r} does not match directory {name!r}")
    if "harbor" in manifest.environments and not (manifest.entrypoint or manifest.environment_adapter):
        raise ValueError("Harbor requires a dedicated trial adapter")
    return manifest, path.parent


def resolve_entry(directory: Path, entry: str):
    """Load a sibling module under a private package, supporting relative imports without sys.path edits."""
    module, symbol = entry.split(".")
    source = directory / f"{module}.py"
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Plugin entrypoint must be a local Python file: {source}")
    package = "_agentbench_" + hashlib.sha256(os.fsencode(directory)).hexdigest()
    if package not in sys.modules:
        namespace = ModuleType(package)
        namespace.__path__ = [str(directory)]
        sys.modules[package] = namespace
    target = getattr(import_module(f"{package}.{module}"), symbol, None)
    if not callable(target):
        raise ValueError(f"Invalid plugin entrypoint {entry} in {directory}")
    return target

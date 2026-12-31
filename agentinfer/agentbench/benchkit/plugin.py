# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Version 1 benchmark API. Entry points come exclusively from trusted declarations."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml
from filelock import FileLock

from .benchmark import PreparedBenchmark, Task, validate_row
from .common import atomic_write_json
from .discovery import PluginManifest, declaration, resolve_entry

if TYPE_CHECKING:
    from .config import AgentBenchConfig
    from .environment import Environment, TaskContext
    from .plugin_evaluation import EvaluationContext, EvaluationResult


@dataclass(frozen=True)
class PrepareConfig:
    output_dir: Path
    with_images: bool = False
    task_nums: int | None = None


@dataclass(frozen=True)
class EnvironmentSpec:
    kind: str
    input_dir: Path | None = None
    image: str | None = None


def relative_path(name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name.strip()
        or "\\" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
        or Path(name).is_absolute()
        or Path(name).drive
    ):
        raise ValueError(f"Expected a relative path below the workspace: {name!r}")
    return Path(name)


@dataclass(frozen=True)
class OutputSpec:
    type: Literal["files", "patch", "trial"]
    directory: str = "model_output"
    required: tuple[str, ...] = ()

    def __post_init__(self):
        if self.type == "files":
            relative_path(self.directory)
            if not self.required or len(self.required) != len(set(self.required)):
                raise ValueError("Expected a nonempty list of unique output files")
            for name in self.required:
                relative_path(name)


@dataclass(frozen=True)
class TaskInstruction:
    text: str
    verbatim: bool = False


def prepare_rows(
    config: PrepareConfig, benchmark: str, rows: Iterable[dict], *, source: str, revision: str
) -> PreparedBenchmark:
    """Stage a standard index, preserving upstream order. Publish its manifest last."""
    root = config.output_dir
    root.mkdir(parents=True, exist_ok=True)
    index = root / "instances.jsonl"
    selection = root / "task-lists" / "all.txt"
    manifest = root / "manifest.json"
    if not source or not revision:
        raise ValueError("Dataset source and revision are required")
    with FileLock(root / ".prepare.lock"), tempfile.TemporaryDirectory(dir=root) as staging:
        if any(path.exists() for path in (index, selection, manifest)):
            raise FileExistsError(f"Choose a new prepared data directory: {root}")
        ids: set[str] = set()
        staged = Path(staging)
        with (
            (staged / "instances.jsonl").open("w", encoding="utf-8") as data,
            (staged / "all.txt").open("w", encoding="utf-8") as tasks,
        ):
            for row in rows:
                validate_row(row, benchmark)
                iid = row["instance_id"]
                if iid in ids:
                    raise ValueError(f"Duplicate benchmark index entry: {iid}")
                ids.add(iid)
                data.write(json.dumps(row, ensure_ascii=False) + "\n")
                tasks.write(iid + "\n")
        if not ids:
            raise ValueError("Empty benchmark dataset")
        selection.parent.mkdir(exist_ok=True)
        (staged / "instances.jsonl").replace(index)
        (staged / "all.txt").replace(selection)
        atomic_write_json(manifest, {"benchmark": benchmark, "source": source, "revision": revision, "rows": len(ids)})
    return PreparedBenchmark(index, selection, manifest, len(ids))


class BenchmarkPlugin:
    """Override just the benchmark-specific hooks. A local JSONL mapping needs no Python."""

    standard = True
    supports_image_prepare = False

    def __init__(self, manifest: PluginManifest, directory: Path):
        self.manifest = manifest
        self.directory = directory
        execution = manifest.execution.entrypoint
        evaluation = manifest.evaluation.entrypoint
        self._execute = resolve_entry(directory, execution) if execution else None
        self._evaluate = resolve_entry(directory, evaluation) if evaluation else None
        if (
            self.standard
            and manifest.evaluation.mode != "none"
            and not self._evaluate
            and type(self).evaluate is BenchmarkPlugin.evaluate
        ):
            raise ValueError(f"{manifest.id} declares scoring without an official evaluator")

    def prepare(self, config: PrepareConfig) -> PreparedBenchmark:
        name = self.manifest.id
        if not self.manifest.source or not self.manifest.revision:
            raise ValueError(f"{name} requires a local JSONL source and revision or a prepare() adapter")
        path = self.directory / relative_path(self.manifest.source)
        fields = self.manifest.fields

        def rows():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        original = json.loads(line)
                        row = {key: original[value] for key, value in fields.items()} if fields else original
                        yield {"benchmark": name, **row}

        return prepare_rows(config, name, rows(), source=self.manifest.source, revision=self.manifest.revision)

    def select_tasks(self, config, output_dir, loader) -> tuple[Task, ...]:
        benchmark = config.benchmark
        return tuple(
            loader(
                benchmark.index_path,
                benchmark.selection_path,
                config.experiment.task_num,
                strict_selection=self.standard or config.agent.sandbox == "container",
                benchmark=self.manifest.id,
                standard=self.standard,
            )
        )

    def get_environment(self, task: Task, config: AgentBenchConfig) -> EnvironmentSpec:
        if config.agent.sandbox == "container":
            return EnvironmentSpec("swebench_container", image=self.manifest.image)
        kind = next(kind for kind in self.manifest.environments if kind != "swebench_container")
        source = task.metadata.get("input_dir")
        if source is None:
            return EnvironmentSpec(kind)
        if not isinstance(source, str):
            raise ValueError("input_dir must be a relative directory")
        return EnvironmentSpec(kind, config.benchmark.index_path.parent / relative_path(source))

    def get_output_spec(self, task: Task) -> OutputSpec:
        output = self.manifest.output
        if output.type != "files":
            return OutputSpec(output.type)
        files = output.required if output.required is not None else task.metadata.get(output.required_field)
        if not isinstance(files, list) or not all(isinstance(name, str) for name in files):
            raise ValueError(f"{task.instance_id}: expected file names in metadata.{output.required_field}")
        return OutputSpec(output.type, output.directory, tuple(files))

    def build_instruction(self, task: Task, output_spec: OutputSpec) -> TaskInstruction:
        return TaskInstruction(task.instruction)

    def environment(self, config: AgentBenchConfig) -> Environment:
        from .environment import Environment

        adapter = self.manifest.environment_adapter
        if adapter:
            return resolve_entry(self.directory, adapter)()
        if config.agent.sandbox == "container":
            from .swebench.environment import InstanceContainer

            return InstanceContainer()
        return Environment()

    async def execute(self, task: Task, context: TaskContext):
        if self._execute:
            return await self._execute(task, context)
        return await context.run_agent()

    def evaluation_config(self, path: Path | None):
        try:
            return yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid evaluation YAML: {path}") from exc

    def evaluate(self, context: EvaluationContext) -> EvaluationResult:
        if not self._evaluate:
            raise ValueError(f"{self.manifest.id} has no official evaluator")
        return self._evaluate(context)

    def aggregate(self, context):
        from .plugin_evaluation import aggregate_inline

        return aggregate_inline(self, context)

    def evaluate_run(self, run_dir: Path, config, output_dir: Path | None):
        from .plugin_evaluation import evaluate_run

        return evaluate_run(self, run_dir, config, output_dir)


def load_plugin(name: str, *, agent=None) -> BenchmarkPlugin:
    manifest, directory = declaration(name)
    if agent is not None:
        manifest.check_agent(agent)
    factory = resolve_entry(directory, manifest.entrypoint) if manifest.entrypoint else BenchmarkPlugin
    if not isinstance(factory, type) or not issubclass(factory, BenchmarkPlugin):
        raise ValueError(f"Expected a BenchmarkPlugin class for {name}")
    return factory(manifest, directory)

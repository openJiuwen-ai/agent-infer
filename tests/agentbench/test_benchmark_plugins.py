# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Exercise RFC 172 using a new directory, real CLI and proxy, and deterministic fixtures."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import yaml

from agentinfer.agentbench.agents import AgentRunOutcome, AgentRunResult
from agentinfer.agentbench.agents.registry import RUNTIMES
from agentinfer.agentbench.benchkit import runner
from agentinfer.agentbench.benchkit.cli import main
from agentinfer.agentbench.benchkit.config import AgentBenchConfig, load_config
from agentinfer.agentbench.benchkit.dataset import Task, load_tasks, prepare_dataset
from agentinfer.agentbench.benchkit.discovery import PLUGIN_ROOT, declaration, discover
from agentinfer.agentbench.benchkit.plugin import OutputSpec, load_plugin
from agentinfer.agentbench.benchkit.plugin_evaluation import EvaluationResult
from agentinfer.scheduling.identity import AgentIdentity, encode_agent_identity
from tests.agentbench.helpers.mock_benchmark import FakeAgentRuntime, FakeModelServer, ThreadRequestProxyProcess
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")
SCRIPTS = Path(__file__).resolve().parents[2] / "skills/agentbench-add-benchmark/scripts"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def external(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SCRIPTS.parents[2]))
    root = tmp_path / "plugins"
    root.mkdir()
    monkeypatch.setenv(PLUGIN_ROOT, str(root))
    path = root / "notes"
    path.mkdir()
    (path / "plugin.yaml").write_text(
        """id: notes
api_version: 1
version: "1.0.0"
source: upstream.jsonl
revision: "2026.1"
environments: [file_workspace]
agents:
  jiuwenswarm: [agent.code.normal]
  dsh: [single]
  claude: [single]
  zcode: [single]
output:
  type: files
fields: {instance_id: id, instruction: question, metadata: files}
"""
    )
    (path / "upstream.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "id": name,
                    "question": f"Prepare {name}",
                    "answer": "private",
                    "files": {"output_files": ["note.txt"], "input_dir": "inputs", "rubric": "hidden"},
                }
            )
            + "\n"
            for name in ("second", "first")
        )
    )
    return path


def _adapter(path, mode):
    with (path / "plugin.yaml").open("a") as handle:
        handle.write(f"evaluation:\n  mode: {mode}\n  entrypoint: evaluator.evaluate\n")
    (path / "evaluator.py").write_text(
        """from agentinfer.agentbench.benchkit.plugin_evaluation import EvaluationResult

def evaluate(context):
    # A deterministic fixture for the upstream result format, never a fallback scorer.
    if context.workspace is not None:
        assert (context.workspace / "model_output/note.txt").is_file()
    else:
        assert context.config["version"] == "test"
    assert (context.artifacts / "output/note.txt").read_text() == "done"
    return EvaluationResult(0, {"fixture_reward": 0})
"""
    )


def _result(request):
    return AgentRunResult(
        request.agent_type,
        request.profile_name,
        AgentRunOutcome.COMPLETED,
        session_id=request.session_id,
        instance_id=request.task.instance_id,
    )


@pytest.mark.parametrize("mode", ["inline", "post_run", "none"])
def test_external_cli_lifecycle(tmp_path, external, monkeypatch, mode):
    if mode != "none":
        _adapter(external, mode)
    monkeypatch.setattr("agentinfer.agentbench.request_proxy.lifecycle.RequestProxyProcess", ThreadRequestProxyProcess)
    data, run, config = tmp_path / "data", tmp_path / "run", tmp_path / "run.yaml"
    runtime = FakeAgentRuntime()

    async def run_agent(request):
        assert request.task.metadata == {} and request.task.benchmark == "notes"
        assert "Prepare second" in request.prompt_override and "model_output/note.txt" in request.prompt_override
        assert not request.collect_patch and "hidden" not in request.prompt_override
        assert (request.workspace / "start").read_text() == "original"
        (request.workspace / "start").write_text("updated")
        identity = AgentIdentity(
            program_id=f"{request.session_id}:lead",
            task_id=request.session_id,
            session_id=request.session_id,
            agent_id="lead",
            agent_role="lead",
            blocks_parent=False,
            expected_resume=True,
        )
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                request.api_base_url + runtime.required_endpoint,
                json={
                    "model": request.model,
                    "messages": [{"role": "user", "content": request.prompt_override}],
                    "vllm_xargs": {"agentic_context": encode_agent_identity(identity)},
                },
            )
            response.raise_for_status()
        (request.workspace / "model_output").mkdir()
        (request.workspace / "model_output/note.txt").write_text("done")
        return _result(request)

    monkeypatch.setattr(runtime, "run", run_agent)
    monkeypatch.setitem(RUNTIMES, "jiuwenswarm", runtime)
    with FakeModelServer(tmp_path / "backend") as backend:
        config.write_text(
            yaml.safe_dump(
                {
                    "dataset": {"name": "notes", "output_dir": "data"},
                    "agent": {"type": "jiuwenswarm", "profile": "agent.code.normal"},
                    "backend": {
                        "base_url": backend.base_url,
                        "model": "fake-model",
                        "endpoint": runtime.required_endpoint,
                    },
                }
            )
        )
        assert main(["prepare", "notes", "--config", str(config)]) == 0
        assert "private" not in (data / "instances.jsonl").read_text()
        (data / "inputs").mkdir()
        (data / "inputs/start").write_text("original")
        flags = ["--dataset-name", "notes"]
        if mode == "inline":
            flags.append("--with-correctness")
        assert main(["run", "--config", str(config), "--task-num", "1", "--result-dir", str(run), *flags]) == 0
    task = run / "tasks/second"
    session = _json(task / "result.json")["session_id"]
    assert _json(run / "requests.jsonl")["session_id"] == session
    assert (task / "output/note.txt").read_text() == "done"
    assert _json(task / "delivery.json")["valid"]
    assert not (run / "workspaces/second").exists()
    assert (data / "inputs/start").read_text() == "original"
    saved = _json(run / "manifest.json")["config"]
    assert saved["dataset"]["name"] == "notes" and "benchmark" not in saved
    assert saved["plugin"]["data"]["revision"] == "2026.1"
    assert _json(data / "manifest.json")["benchmark"] == "notes"
    assert _json(run / "selection.json") == ["second"]
    subprocess.run(
        [sys.executable, str(SCRIPTS / "validate.py"), str(external), "--config", str(config), "--run", str(run)],
        check=True,
    )
    args = ["evaluate", "--result-path", str(run)]
    if mode == "post_run":
        assert not (run / "correctness.json").exists()
        shutil.rmtree(data)
        evaluation = tmp_path / "evaluation.yaml"
        evaluation.write_text("version: test\n")
        output = tmp_path / "evaluated"
        assert main([*args, "--config", str(evaluation), "--output-dir", str(output)]) == 0
    else:
        assert main(args) == 1
        output = run
    if mode == "none":
        assert not (run / "correctness.json").exists()
        with pytest.raises(SystemExit):
            main(["run", "--config", str(config), "--with-correctness"])
    else:
        summary = _json(output / "correctness.json")
        assert summary["benchmark"] == "notes"
        assert summary["evaluation_coverage"] == 1 and summary["mean_score"] == 0
        assert summary["trials"][0]["raw"] == {"fixture_reward": 0}
    shutil.rmtree(external)
    assert "notes" not in discover()
    assert load_plugin("swebench_verified").manifest.id == "swebench_verified"


def test_benchmark_plugin_uses_existing_dataset_api(tmp_path, external):
    from agentinfer.agentbench.benchkit.config import DatasetConfig
    from agentinfer.agentbench.benchkit.dataset import PreparedDataset
    from agentinfer.agentbench.benchkit.plugin import BenchmarkPlugin

    config = load_config(overrides={"dataset": {"name": "notes"}})
    assert isinstance(config.dataset, DatasetConfig)
    plugin = load_plugin(config.dataset.name)
    assert isinstance(plugin, BenchmarkPlugin)
    prepared = prepare_dataset(config.dataset.name, tmp_path / "data")
    assert isinstance(prepared, PreparedDataset)
    tasks = load_tasks(
        dataset_path=prepared.index_path,
        task_ids_path=prepared.selection_path,
        benchmark=plugin.manifest.id,
        standard=True,
    )
    assert tasks[0].benchmark == config.dataset.name == "notes"
    assert _json(prepared.manifest_path)["benchmark"] == plugin.manifest.id


def test_existing_indexes_do_not_require_plugin_metadata(tmp_path):
    from agentinfer.agentbench.benchkit.config import DatasetConfig

    index = tmp_path / "instances.jsonl"
    selection = tmp_path / "selected.txt"
    index.write_text(
        json.dumps({"instance_id": "old", "repo": "org/repo", "base_commit": "abc", "problem_statement": "Fix"})
    )
    selection.write_text("old\n")
    config = AgentBenchConfig(dataset=DatasetConfig(index_path=index, selection_path=selection))
    plugin = load_plugin(config.dataset.name)
    (tmp_path / "manifest.json").write_text(json.dumps({"dataset": "swebench", "variant": "verified"}))
    assert runner._provenance(plugin, index)["id"] == "swebench_verified"
    (task,) = plugin.select_tasks(config, tmp_path, load_tasks)
    assert task.benchmark == config.dataset.name
    assert task.public_dict() == Task("old", "org/repo", "abc", "Fix").public_dict()


def test_discovery_is_lazy_and_rejects_unsupported_combinations(external, monkeypatch, tmp_path):
    with (external / "plugin.yaml").open("a") as handle:
        handle.write("entrypoint: benchmark.Notes\n")
    (external / "benchmark.py").write_text("raise AssertionError('imported')\n")
    assert "notes" in discover()
    assert load_plugin("workspacebench").manifest.evaluation.mode == "post_run"
    with pytest.raises(ValueError, match="does not support"):
        load_plugin("notes", agent=AgentBenchConfig(agent={"profile": "plan-subagent"}).agent)
    root = tmp_path / "duplicate"
    shutil.copytree(external, root / "notes")
    monkeypatch.setenv(PLUGIN_ROOT, os.pathsep.join(map(str, [external.parent, root])))
    with pytest.raises(ValueError, match="Duplicate benchmark ID"):
        discover()


@pytest.mark.parametrize(
    "old,new",
    [
        ("api_version: 1", "api_version: 2"),
        ("api_version: 1", "api_version: true"),
        ("id: notes", "id: mismatch"),
        ("1.0.0", "invalid"),
        ("[file_workspace]", "[unknown]"),
        ("dsh: [single]", "dsh: [unknown]"),
        ("id: notes", "id: notes\nentrypoint: ../bad.code"),
    ],
)
def test_invalid_manifest(external, old, new):
    path = external / "plugin.yaml"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        declaration("notes")


@pytest.mark.parametrize("name", ["../target", "/tmp/file", "a//b", "", "a/../b", "a\\b"])
def test_delivery_path_cannot_escape(name):
    with pytest.raises(ValueError):
        OutputSpec("files", required=(name,))


def test_standard_index_order_identity_and_extra_fields(tmp_path, external):
    data = prepare_dataset("notes", tmp_path / "prepared")
    data.selection_path.write_text("first\nsecond\n")
    tasks = load_tasks(data.index_path, data.selection_path, benchmark="notes", standard=True, strict_selection=True)
    assert [t.instruction for t in tasks] == ["Prepare first", "Prepare second"]
    row = json.loads(data.index_path.read_text().splitlines()[0])
    for extra in ({"entrypoint": "bad.code"}, {"benchmark": "another"}, {"instruction": " "}):
        data.index_path.write_text(json.dumps({**row, **extra}))
        with pytest.raises(ValueError):
            load_tasks(data.index_path, data.selection_path, benchmark="notes", standard=True)


@pytest.mark.parametrize("mode", ["missing", "symlink", "timeout", "cancel", "retry", "exception"])
def test_cleanup_and_delivery(tmp_path, external, monkeypatch, mode):
    if mode == "retry":
        with (external / "plugin.yaml").open("a") as handle:
            handle.write("execution: {entrypoint: hooks.execute}\n")
        (external / "hooks.py").write_text(
            "async def execute(task, context):\n    await context.run_agent()\n    return await context.run_agent('retry')\n"
        )
    config = AgentBenchConfig(dataset={"name": "notes"}, experiment={"task_timeout_seconds": 1})
    task = Task("item", benchmark="notes", instruction="Make note", metadata={"output_files": ["note.txt"]})
    context = runner.RunContext(config, tmp_path, tmp_path / "requests.jsonl", (task,))
    requests = []
    entered = asyncio.Event()

    async def agent(request):
        requests.append(request)
        entered.set()
        if mode in ("timeout", "cancel"):
            await asyncio.Event().wait()
        if mode == "exception":
            raise RuntimeError("fixture failure")
        out = request.workspace / "model_output"
        out.mkdir(exist_ok=True)
        if mode == "symlink":
            (out / "note.txt").symlink_to(external / "upstream.jsonl")
        if request.prompt_override == "retry":
            (out / "note.txt").write_text("done")
        return _result(request)

    async def scenario():
        job = asyncio.create_task(runner._run_single_task(context, task, "http://proxy", tmp_path / "cache", 0))
        if mode == "cancel":
            await asyncio.wait_for(entered.wait(), 5)
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job
        elif mode == "exception":
            with pytest.raises(RuntimeError):
                await job
        else:
            await job

    monkeypatch.setattr(runner, "run_agent", agent)
    asyncio.run(scenario())
    assert not requests[0].workspace.exists()
    result = _json(tmp_path / "tasks/item/result.json")
    if mode == "retry":
        assert len(requests) == 2 and requests[0].session_id == requests[1].session_id
        assert requests[0].workspace == requests[1].workspace
        assert result["outcome"] == "completed"
    elif mode in ("missing", "symlink"):
        assert result["termination_reason"] == "missing_deliverable"
        assert _json(tmp_path / "tasks/item/delivery.json")["agent_outcome"] == "completed"
        assert not (tmp_path / "tasks/item/output/note.txt").exists()
    else:
        assert (
            result["termination_reason"]
            == {"timeout": "timeout", "cancel": "cancelled", "exception": "harness_error"}[mode]
        )


def test_post_run_denominator_includes_skipped_and_errors(tmp_path, external, monkeypatch):
    _adapter(external, "post_run")
    plugin = load_plugin("notes")
    (tmp_path / "selection.json").write_text('["ok","error","missing"]')
    for name in ("ok", "error"):
        directory = tmp_path / "tasks" / name
        directory.mkdir(parents=True)
        (directory / "result.json").write_text("{}")

    def evaluate(context):
        if context.instance_id == "error":
            raise ValueError("bad evidence")
        return EvaluationResult(0, {"reward": 0})

    monkeypatch.setattr(plugin, "evaluate", evaluate)
    output, code = plugin.evaluate_run(tmp_path, {}, None)
    summary = _json(output / "correctness.json")
    assert code == 1
    assert (
        summary["planned_trials"],
        summary["scored_trials"],
        summary["error_trials"],
        summary["skipped_trials"],
    ) == (3, 1, 1, 1)
    assert summary["evaluation_coverage"] == 1 / 3 and summary["mean_score"] == 0


def test_skill_scaffold_and_scope(tmp_path, monkeypatch):
    tmp_path = tmp_path / "checkout"
    monkeypatch.setenv("PYTHONPATH", str(SCRIPTS.parents[2]))
    root = tmp_path / "plugins"
    monkeypatch.delenv(PLUGIN_ROOT, raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "base",
        ],
        cwd=tmp_path,
        check=True,
    )
    script = [sys.executable, str(SCRIPTS / "scaffold.py"), "letters", "--root", str(root)]
    subprocess.run(script, check=True)
    assert subprocess.run(script, capture_output=True).returncode != 0
    monkeypatch.setenv(PLUGIN_ROOT, str(root))
    directory = root / "letters"
    config = directory / "configs/run.yaml"
    config.write_text(
        config.read_text().replace(
            "  name: letters", "  name: letters\n  output_dir: " + str(tmp_path.parent / (tmp_path.name + "-prepared"))
        )
    )
    assert main(["prepare", "letters", "--config", str(config)]) == 0
    assert load_config(config).dataset.name == "letters"
    check = [sys.executable, str(SCRIPTS / "validate.py"), str(directory), "--base", "HEAD"]
    subprocess.run(check, cwd=tmp_path, check=True)
    (tmp_path / "unexpected.py").write_text("# extra")
    assert subprocess.run(check, cwd=tmp_path, capture_output=True).returncode != 0


@pytest.mark.parametrize("builtin", [True, False])
def test_container_policy_precedes_image_pull(tmp_path, external, monkeypatch, builtin):
    from agentinfer.agentbench.benchkit.swebench import runner as container

    path = external / "plugin.yaml"
    spec = yaml.safe_load(path.read_text())
    spec.update(
        environments=["swebench_container"],
        agents={"dsh": ["single"]},
        image="example.org/labs/fix:1",
        output={"type": "patch"},
    )
    path.write_text(yaml.safe_dump(spec))
    config = AgentBenchConfig.model_validate(
        {
            "dataset": {"name": "swebench_verified" if builtin else "notes"},
            "agent": {"type": "dsh", "sandbox": "container", "container": {"arch": "arm64"}},
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    task = Task(
        "repo__1",
        "org/repo",
        "abc123",
        "Fix error",
        metadata={
            "image": "untrusted",
            "repo": "org/repo",
            "base_commit": "abc123",
        },
    )
    context = runner.RunContext(config, tmp_path, tmp_path / "requests.jsonl", (task,))
    captured = []

    async def launch(context, proxy, results, *, plans):
        captured.extend(plans)

    monkeypatch.setattr(container, "run_swebench_container_tasks", launch)
    asyncio.run(runner._run_tasks(context, "http://proxy", []))
    (plan,) = captured
    assert plan.arch == "arm64"
    if builtin:
        assert plan.image == "swebench/sweb.eval.arm64.repo_1776_1:latest"
        assert plan.prompt_override is None
    else:
        assert plan.image == "example.org/labs/fix:1"
        assert "Fix error" in plan.prompt_override and "SWE-bench" not in plan.prompt_override


def test_git_adapter_exports_patch_from_pinned_commit(tmp_path, external, monkeypatch):
    from agentinfer.agentbench.benchkit.workspace import export_patch
    from tests.agentbench.test_benchmark_smoke import _seed_benchmark

    index, _, cache = _seed_benchmark(tmp_path, ("issue",))
    spec = yaml.safe_load((external / "plugin.yaml").read_text())
    spec.update(environments=["git"], output={"type": "patch"})
    (external / "plugin.yaml").write_text(yaml.safe_dump(spec))
    config = AgentBenchConfig(dataset={"name": "notes", "cache_dir": cache})
    task = Task("issue", benchmark="notes", instruction="Edit tracked file", metadata=_json(index))
    context = runner.RunContext(config, tmp_path, tmp_path / "requests.jsonl", (task,))

    async def agent(request):
        assert request.collect_patch and "Edit tracked file" in request.prompt_override
        (request.workspace / "tracked.txt").write_text("changed")
        (request.artifact_dir / "model.patch").write_text(export_patch(request.workspace))
        return _result(request)

    monkeypatch.setattr(runner, "run_agent", agent)
    asyncio.run(runner._run_tasks(context, "http://proxy", []))
    assert "+changed" in (tmp_path / "tasks/issue/model.patch").read_text()
    assert not (tmp_path / "workspaces/issue").exists()
    assert (cache / "owner__repo").is_dir()


def test_custom_benchmark_and_environment_hooks_share_one_workspace(tmp_path, monkeypatch, external):
    with (external / "plugin.yaml").open("a") as handle:
        handle.write("entrypoint: adapter.Notes\nenvironment_adapter: adapter.NotesEnvironment\n")
    (external / "instructions.py").write_text('TEXT = "Complete official instruction"\n')
    (external / "adapter.py").write_text(
        """from .instructions import TEXT
from agentinfer.agentbench.benchkit.environment import Environment
from agentinfer.agentbench.benchkit.plugin import BenchmarkPlugin, TaskInstruction

class Notes(BenchmarkPlugin):
    def build_instruction(self, task, output_spec):
        assert output_spec.required == ("note.txt",)
        return TaskInstruction(TEXT, verbatim=True)

class NotesEnvironment(Environment):
    async def prepare_resources(self, plans, cache, owner, ensure_cache):
        self.initialized = True

    async def setup(self, context, cache, owner, prepare_workspace):
        assert self.initialized
        await super().setup(context, cache, owner, prepare_workspace)
        (context.workspace / "marker").touch()

    async def cleanup(self, context):
        (context.output_dir / "cleanup").touch()
        await super().cleanup(context)
"""
    )
    config = AgentBenchConfig(dataset={"name": "notes"})
    task = Task("item", benchmark="notes", instruction="placeholder", metadata={"output_files": ["note.txt"]})
    context = runner.RunContext(config, tmp_path, tmp_path / "requests.jsonl", (task,))

    async def agent(request):
        assert request.prompt_override == "Complete official instruction"
        assert (request.workspace / "marker").exists()
        (request.workspace / "model_output").mkdir()
        (request.workspace / "model_output/note.txt").write_text("done")
        return _result(request)

    monkeypatch.setattr(runner, "run_agent", agent)
    asyncio.run(runner._run_tasks(context, "http://proxy", []))
    assert (tmp_path / "tasks/item/cleanup").is_file()
    assert not (tmp_path / "workspaces/item").exists()

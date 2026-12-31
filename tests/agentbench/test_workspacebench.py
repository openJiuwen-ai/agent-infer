# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import asyncio
import io
import json
import os
import runpy
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import yaml

from agentinfer.agentbench.agents.contracts import (
    AgentPreflightReport,
    AgentRunOutcome,
    AgentRunResult,
    TerminationReason,
)
from agentinfer.agentbench.agents.registry import get_runtime
from agentinfer.agentbench.benchkit import cli, runner as bench_runner
from agentinfer.agentbench.benchkit.config import load_config
from agentinfer.agentbench.benchkit.dataset import Task
from agentinfer.agentbench.benchkit.workspacebench import (
    FILES_REVISION,
    REVISION,
    TASK_REVISION,
    evaluation,
    judge_relay,
    judge_worker,
    office_runtime,
    prepare,
    runner,
    worker,
)
from agentinfer.agentbench.benchkit.workspacebench.trace import dsh_trace, jiuwen_trace
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")
CONFIG = Path(__file__).resolve().parents[2] / "agentinfer/agentbench/configs/workspacebench_vllm.yaml"


def test_full_pair_index_and_selection(tmp_path):
    root = tmp_path / "en"
    standard = root / "filesys/kaifa_standard"
    standard.mkdir(parents=True)
    for i in range(1, 389):
        td = root / "tasks" / str(i)
        td.mkdir(parents=True)
        (td / "metadata.json").write_text(
            json.dumps({"absolute_id": i, "task": "merge files", "language": "en", "file_system": "dev"})
        )
    rows = prepare._index(root, "en", {"dev": "kaifa"})
    index = tmp_path / "instances.jsonl"
    index.write_text("\n".join(json.dumps(row) for row in rows))
    lists = tmp_path / "task-lists"
    lists.mkdir()
    all_tasks = lists / "all.txt"
    all_tasks.write_text("\n".join(f"wsb-en-{n:04d}" for n in range(1, 389)))
    legacy = lists / "selected.txt"
    legacy.write_text("wsb-en-0002\nwsb-en-0001")
    args = cli._parser().parse_args(
        ["run", "--index-path", str(index), "--selection-path", str(legacy), "--task-num", "5"]
    )
    cfg = cli._apply_cli_overrides(args, load_config(CONFIG))
    assert cfg.dataset.selection_path == all_tasks
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": "workspacebench",
                "task_revision": TASK_REVISION,
                "workspace_revision": FILES_REVISION,
                "evaluation_revision": REVISION,
            }
        )
    )
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/jiuwenswarm-runtime.json").write_text('{"installation":{"evaluation_checkout":"/test"}}')
    tasks = runner.select_tasks(cfg, tmp_path)
    assert [task.instance_id for task in tasks] == [f"wsb-en-{n:04d}" for n in range(1, 6)]
    assert tasks[0].standard_path == standard
    manifest = json.loads((tmp_path / "workspacebench.json").read_text())
    assert manifest["execution_environment"] == "host"
    assert manifest["evaluation_checkout"] == "/test"
    assert manifest["tasks"][0]["absolute_id"] == 1
    all_tasks.write_text("wsb-en-0999")
    with pytest.raises(ValueError, match="unknown"):
        runner.select_tasks(cfg, tmp_path)
    (root / "tasks/388/metadata.json").unlink()
    with pytest.raises(ValueError, match="387/388"):
        prepare._index(root, "en", {"dev": "kaifa"})


@pytest.mark.parametrize(
    "args",
    [
        ["prepare", "workspacebench", "--upstream-checkout"],
        ["prepare", "workspacebench", "--workspacebench-checkout"],
        ["run", "--workspacebench-checkout"],
    ],
)
def test_checkout_override_is_rejected(args, tmp_path):
    with pytest.raises(SystemExit) as error:
        cli._parser().parse_args([*args, str(tmp_path)])
    assert error.value.code == 2


def test_workspacebench_requires_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(ValueError, match="Linux"):
        runner.preflight(load_config(CONFIG))


def test_jiuwen_probe_rejects_unexpected_sdk_version(monkeypatch):
    monkeypatch.setattr(get_runtime("jiuwenswarm"), "preflight", AsyncMock())
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "version", {"workswarm": "0.2.8", "openjiuwen": "0.1.19"}.__getitem__)
    with pytest.raises(ValueError, match="Unexpected Jiuwen versions"):
        worker.probe(Path("jiuwenswarm"))


def test_office_python_requires_package_pins():
    with pytest.raises(ValueError, match="name==version"):
        office_runtime.prepare_office_python(["python-docx>=1.2.0"])


def test_office_python_setup_retries_and_probes_in_sandbox_directory(tmp_path, monkeypatch):
    uv = tmp_path / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        """import os, sys
from pathlib import Path
if sys.argv[1] == "venv":
    Path(sys.argv[-1]).mkdir()
elif sys.argv[2] == "install":
    assert sys.argv[-1] == "python-docx==1.2.0"
    if "FAIL_INSTALL" in os.environ:
        sys.exit(1)
elif sys.argv[2] == "freeze":
    print("python-docx==1.2.0")
"""
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("FAIL_INSTALL", "1")
    packages = ["python-docx==1.2.0"]
    with pytest.raises(subprocess.CalledProcessError):
        office_runtime.prepare_office_python(packages)
    monkeypatch.delenv("FAIL_INSTALL")
    office, installed = office_runtime.prepare_office_python(packages)
    assert installed == packages
    uv.unlink()
    assert office_runtime.prepare_office_python(packages) == (office, packages)

    sandbox = tmp_path / "workspace"
    sandbox.mkdir()
    saved = []

    class Document:
        def __init__(self, path=None):
            if path:
                self.paragraphs = [SimpleNamespace(text=path.read_text())]

        def add_paragraph(self, text):
            self.text = text

        def save(self, path):
            saved.append(path)
            path.write_text(self.text)

    monkeypatch.setitem(sys.modules, "docx", SimpleNamespace(Document=Document))
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.2.0")
    monkeypatch.setattr(sys, "prefix", str(office))
    monkeypatch.setattr(sys, "argv", ["probe.py", str(sandbox)])
    runpy.run_path(str(office / "probe.py"))
    assert saved[0].parent.parent == sandbox
    assert not saved[0].exists()


@pytest.fixture
def dsh_config(tmp_path):
    config = load_config(CONFIG)
    config.agent.type = "dsh"
    config.agent.profile = "plan-subagent"
    config.agent.executable = tmp_path / "dsh"
    config.agent.executable.touch(mode=0o755)
    config.dataset.index_path = tmp_path / "instances.jsonl"
    return config


@pytest.mark.parametrize("sandbox", ["full", "partial", None])
def test_dsh_preflight_requires_full_sandbox_for_office_python(tmp_path, monkeypatch, dsh_config, sandbox):
    evaluation_dir = tmp_path / "upstream/evaluation"
    (evaluation_dir / "src").mkdir(parents=True)
    (evaluation_dir / "src/agent_runner.py").touch()
    office = tmp_path / "office"
    monkeypatch.setattr(prepare, "evaluation_path", lambda checkout: checkout / "evaluation")
    monkeypatch.setattr(office_runtime, "prepare_office_python", lambda packages: (office, ["python-docx==1.2.0"]))
    executable = dsh_config.agent.executable
    probe = AsyncMock(
        return_value=AgentPreflightReport("dsh", str(executable), {"node": "24"}, {"sandbox": sandbox}, {})
    )
    monkeypatch.setattr(get_runtime("dsh"), "preflight", probe)
    monkeypatch.setattr(sys, "platform", "linux")
    if sandbox == "full":
        report = runner.preflight(dsh_config)
        assert report.capabilities["sandbox"] == "full"
        assert report.versions == {"node": "24"}
        assert report.installation["office_python"] == str(office)
    else:
        with pytest.raises(RuntimeError, match="workspace-write sandbox"):
            runner.preflight(dsh_config)
    probe.assert_awaited_once_with(
        executable, sandbox_command=(str(office / "bin/python"), str(office / "probe.py"), ".")
    )


@pytest.mark.parametrize(
    "status, error, approvals, exit_code, expected",
    [
        ("ok", None, 2, 0, None),
        ("error", "agent_step_limit", 1, 0, TerminationReason.AGENT_STEP_LIMIT),
        ("timeout", None, 1, 0, TerminationReason.TIMEOUT),
        ("timeout", None, None, 0, TerminationReason.TIMEOUT),
        ("ok", None, None, 0, TerminationReason.HARNESS_ERROR),
        ("ok", None, 1, 19, TerminationReason.HARNESS_ERROR),
    ],
)
def test_dsh_host_worker_path_and_approvals(
    tmp_path, monkeypatch, dsh_config, status, error, approvals, exit_code, expected
):
    office = tmp_path / "office"
    (tmp_path / "workspacebench.json").write_text('{"evaluation_checkout":"evaluation"}')
    evidence = {
        "executable": str(dsh_config.agent.executable),
        "installation": {"office_python": str(office), "office_python_packages": []},
    }
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/dsh-runtime.json").write_text(json.dumps(evidence))
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps({"absolute_id": 1, "task": "report", "language": "en", "file_system": "dev", "output_files": []})
    )
    task = Task("wsb-en-0001", "", "", "report", metadata_path=metadata, standard_path=tmp_path)
    output = tmp_path / "tasks" / task.instance_id
    output.mkdir(parents=True)

    async def communicate(data):
        payload = worker.WorkerPayload.model_validate_json(data)
        assert payload.sandbox_python == str(office)
        assert payload.session_id == "session"
        assert payload.cleanup_timeout == dsh_config.experiment.cleanup_timeout_seconds
        case = output / "official/1"
        case.mkdir()
        report = {"runnerStatus": status, "errorMessage": error}
        if approvals is not None:
            report["trace"] = {"raw": {"runner": {"autoPlanApprovals": approvals}}}
        (case / "agent.json").write_text(json.dumps(report))

    spawn = AsyncMock(return_value=SimpleNamespace(communicate=communicate, returncode=exit_code))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    result = asyncio.run(runner.run_case(dsh_config, task, "http://proxy", output, "session"))
    assert spawn.await_args.kwargs["env"]["PATH"] == os.pathsep.join([str(office / "bin"), os.environ["PATH"]])
    assert result.termination_reason == expected
    assert result.auto_plan_approvals == (approvals or 0)


def test_jiuwen_trace_preserves_nested_ids_and_failed_tools(tmp_path):
    frames = [
        (
            "chat.tool_call",
            {"execution_id": who, "tool_call": {"name": "read", "arguments": '{"path":"a"}', "tool_call_id": "1"}},
        )
        for who in ("root", "child")
    ]
    frames += [
        ("chat.tool_update", {"execution_id": "root", "tool_call_id": "1", "arguments": {"path": "src/a"}}),
        ("chat.tool_result", {"execution_id": "root", "tool_call_id": "1", "result": "contents", "success": True}),
        ("chat.tool_result", {"execution_id": "child", "tool_call_id": "1", "result": "missing", "success": False}),
        ("chat.delta", {"content": "done"}),
    ]
    raw = tmp_path / "jiuwenswarm.jsonl"
    raw.write_text("\n".join(json.dumps({"event": event, "payload": payload}) for event, payload in frames))
    trace = jiuwen_trace(raw)
    first, second, text = trace["executionTrace"]
    assert first["input"] == {"path": "src/a"} and first["output"]["result"] == "contents"
    assert second["input"] == {"path": "a"} and second["output"]["success"] is False
    assert text["content"] == trace["lastText"] == "done"


def test_dsh_trace_pairs_calls_within_each_session(tmp_path):
    sessions = tmp_path / "dsh-sessions"
    sessions.mkdir()
    for role, start in (("lead", 2), ("child", 1)):
        message = {"toolCallId": "call1", "content": [{"type": "text", "text": role}], "isError": role == "child"}
        rows = [
            {"type": "session", "id": role, "delegationDepth": int(role == "child")},
            {"type": "tool/call", "time": start, "data": {"callId": "call1", "name": "read", "arguments": '{"x":1}'}},
            {"type": "tool/result", "time": 3, "data": {"message": message}},
            {"type": "assistant/message", "time": 4, "data": {"message": {"content": message["content"]}}},
        ]
        (sessions / f"session-{role}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    trace = dsh_trace(tmp_path)
    child, lead = trace["executionTrace"][:2]
    assert child["output"] == {"content": [{"type": "text", "text": "child"}], "success": False}
    assert lead["status"] == "completed" and lead["input"] == {"x": 1}
    assert trace["lastText"] == "lead"


@pytest.mark.parametrize("timed_out", [False, True])
def test_native_bridge_uses_official_prompt(monkeypatch, tmp_path, timed_out):
    workdir = tmp_path / "workdir"
    (workdir / "model_output").mkdir(parents=True)
    (workdir / "report.txt").write_text("old report")
    (workdir / "input.xlsx").write_text("original")
    monkeypatch.setattr(worker, "_repair_spreadsheet_dimensions", lambda path: path.write_text("normalized"))

    def official(**kwargs):
        assert kwargs["eval_while_running"] is False and kwargs["isolated_workdir"]
        result = kwargs["run_fn"](
            prompt="生成月报", work_dir=str(workdir), sandbox_dir=str(tmp_path), timeout_s=15, api_provider={}
        )
        assert result["status"] == ("timeout" if timed_out else "ok")
        assert not (workdir / "input.xlsx").exists()
        if timed_out:
            assert result["trace"]["lastText"] == "draft"
            assert (workdir / "report.txt").read_text() == "partial report"
        else:
            assert not (workdir / "report.txt").exists()
            assert (workdir / "model_output/report.txt").read_text() == "new report"
        return {"case": {"status": "passed"}, "summary": {"passed": 1}}

    monkeypatch.setitem(sys.modules, "agent_runner", SimpleNamespace(_run_one_case=official))

    async def run(request):
        assert request.collect_patch is False
        assert (request.workspace / "input.xlsx").read_text() == "normalized"
        assert (request.workspace / "report.txt").read_text() == "old report"
        if timed_out:
            request.artifact_dir.mkdir()
            (request.artifact_dir / "jiuwenswarm.jsonl").write_bytes(
                b'{"event":"chat.delta","payload":{"content":"draft"}}\n{"event":"chat.delta","payload":"\xe4'
            )
            (request.workspace / "report.txt").write_text("partial report")
            return AgentRunResult("jiuwenswarm", "agent.code.normal", termination_reason=TerminationReason.TIMEOUT)
        (request.workspace / "model_output/report.txt").write_text("new report")
        return AgentRunResult("jiuwenswarm", "agent.code.normal", outcome=AgentRunOutcome.COMPLETED)

    execute = AsyncMock(side_effect=run)
    monkeypatch.setattr(get_runtime("jiuwenswarm"), "run", execute)
    opts = load_config(CONFIG).agent.model_dump(mode="json")
    sandbox_python = tmp_path / "office"
    worker.run_case(
        worker.WorkerPayload(
            agent=opts,
            task={"id": "1", "task": "test", "file_system": "dev", "output_files": ["report.txt"]},
            input_spreadsheets=["input.xlsx"],
            model="test",
            proxy="http://test",
            session_id="s",
            timeout=15,
            prompt_timeout=5,
            sandbox_python=str(sandbox_python),
        ),
        tmp_path,
        tmp_path,
    )
    request = execute.await_args.args[0]
    assert request.prompt_override == "生成月报"
    assert request.sandbox_python == sandbox_python
    assert request.session_id == "s"


def test_host_workers_isolate_failures_timeouts_and_role_directories(tmp_path, monkeypatch, caplog):
    config = load_config(CONFIG)
    monkeypatch.setenv("PATH", str(tmp_path))
    executable = tmp_path / "jiuwenswarm"
    executable.touch(mode=0o755)
    standard = tmp_path / "standard"
    standard.mkdir()
    (standard / "input.txt").write_text("original")

    # Exercise the host worker command without a system Agent installation.
    config.dataset.index_path = tmp_path / "custom-data" / "instances.jsonl"
    evaluation_dir = config.dataset.index_path.parent / "upstream" / "evaluation"
    src = evaluation_dir / "src"
    src.mkdir(parents=True)
    (src / "agent_runner.py").write_text(
        """import json
import shutil
import time
from pathlib import Path

def _run_one_case(meta, runs_root, standard_work_dir_map, isolated_workdir, **kwargs):
    assert isolated_workdir
    assert "rubrics" not in meta
    if meta["id"] == "2":
        raise SystemExit(19)
    if meta["id"] == "4":
        time.sleep(60)
    case = Path(runs_root) / meta["id"]
    workdir = case / "workdir"
    shutil.copytree(standard_work_dir_map[meta["file_system"]], workdir)
    source = workdir / "input.txt"
    (case / "output").mkdir()
    (case / "output" / "report.txt").write_text(source.read_text())
    source.write_text(meta["id"])
    if meta["id"] != "5":
        reports = {"6": "{", "7": "{}"}
        (case / "agent.json").write_text(reports.get(meta["id"], json.dumps({"runnerStatus": "ok"})))
    return {"summary": {"passed": 1}, "case": {"status": "passed"}}
"""
    )
    monkeypatch.setattr(prepare, "evaluation_path", lambda checkout: checkout / "evaluation")
    monkeypatch.setattr(worker, "probe", lambda executable: {"workswarm": "0.2.8", "openjiuwen": "0.1.20"})
    monkeypatch.setattr(office_runtime, "prepare_office_python", lambda packages: (tmp_path / "office", []))
    with monkeypatch.context() as platform:
        platform.setattr(sys, "platform", "linux")
        report = runner.preflight(config)
    assert report.executable == str(executable)
    assert report.capabilities["execution_environment"] == "host"
    assert report.installation["office_python"] == str(tmp_path / "office")
    assert report.installation["evaluation_checkout"] == str(evaluation_dir)
    (tmp_path / "workspacebench.json").write_text(json.dumps(report.installation))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "jiuwenswarm-runtime.json").write_text(json.dumps(asdict(report)))

    config.experiment.max_concurrency = 2
    config.experiment.task_timeout_seconds = 5
    config.experiment.cleanup_timeout_seconds = 2
    tasks = []
    for number in (1, 2, 5, 6, 7, 3, 4):
        instance_id = f"wsb-en-{number:04d}"
        metadata = tmp_path / f"{number}.json"
        metadata.write_text(
            json.dumps(
                {
                    "absolute_id": number,
                    "task": "report",
                    "file_system": "dev",
                    "language": "en",
                    "output_files": ["report.txt"],
                    "rubrics": ["judge only"],
                }
            )
        )
        tasks.append(Task(instance_id, "", "", "report", metadata_path=metadata, standard_path=standard))
    context = bench_runner.RunContext(config, tmp_path, tmp_path / "requests.jsonl", tuple(tasks))
    results = []
    asyncio.run(bench_runner._run_tasks(context, "http://localhost", results))
    assert {result.instance_id: result.termination_reason for result in results} == {
        "wsb-en-0001": None,
        "wsb-en-0002": TerminationReason.HARNESS_ERROR,
        "wsb-en-0003": None,
        "wsb-en-0004": TerminationReason.TIMEOUT,
        "wsb-en-0005": TerminationReason.HARNESS_ERROR,
        "wsb-en-0006": TerminationReason.HARNESS_ERROR,
        "wsb-en-0007": TerminationReason.HARNESS_ERROR,
    }
    for number in (5, 6, 7):
        task_dir = tmp_path / "tasks" / f"wsb-en-{number:04d}"
        assert str(task_dir / "official" / str(number) / "agent.json") in caplog.text
    assert "worker exited 19" in (tmp_path / "tasks/wsb-en-0002/worker.log").read_text()
    for number in (1, 3):
        output = tmp_path / "tasks" / f"wsb-en-{number:04d}"
        case = output / "official" / str(number)
        assert json.loads((output / "result.json").read_text())["outcome"] == "completed"
        assert (case / "output" / "report.txt").read_text() == "original"
        assert not (case / "workdir").exists()
        assert json.loads((output / "metadata.json").read_text())["rubrics"] == ["judge only"]
    assert (standard / "input.txt").read_text() == "original"


@pytest.mark.skipif(sys.platform != "linux", reason="Workspace-Bench host workers use Linux process groups")
def test_worker_timeout_stops_detached_agent_child():
    import psutil

    async def exercise():
        script = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                         start_new_session=True, stdout=subprocess.DEVNULL)
print(child.pid, flush=True)
time.sleep(60)
"""
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", script, start_new_session=True, stdout=asyncio.subprocess.PIPE
        )
        assert process.stdout is not None
        child = psutil.Process(int(await asyncio.wait_for(process.stdout.readline(), 5)))
        try:
            await runner._stop_host_worker(process, 2)
            for _ in range(100):
                if not child.is_running() or child.status() == psutil.STATUS_ZOMBIE:
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("Agent child survived its worker")
        finally:
            if child.is_running():
                child.kill()

    asyncio.run(exercise())


def test_host_collector_rejects_links_outside_workdir(tmp_path):
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "report.txt").symlink_to(tmp_path / "outside.txt")
    with pytest.raises(ValueError, match="outside the task directory"):
        worker._validate_workspace_links(workdir)


@pytest.mark.parametrize(
    ("name", "member", "root", "schema"),
    [
        ("report.docx", "word/document.xml", "document", "wordprocessingml"),
        ("deck.pptx", "ppt/presentation.xml", "presentation", "presentationml"),
        ("sheet.xlsx", "xl/workbook.xml", "workbook", "spreadsheetml"),
    ],
)
def test_delivery_requires_exact_names_and_valid_office_files(tmp_path, name, member, root, schema):
    expected = ["summary.md", name]
    (tmp_path / "summary.md").write_text("summary")
    (tmp_path / "report.txt").write_text("report")
    assert worker.missing_deliverables(tmp_path, expected) == [name]

    document = tmp_path / name
    document.write_bytes(b"PK\x03\x04")
    assert worker.missing_deliverables(tmp_path, expected) == [name]
    with zipfile.ZipFile(document, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(member, b'<?xml version="1.0" encoding="unknown-codec"?><root/>')
    assert worker.missing_deliverables(tmp_path, expected) == [name]
    with zipfile.ZipFile(document, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(member, f"<{root} xmlns='http://schemas.openxmlformats.org/{schema}/2006/main'/>")
    assert worker.missing_deliverables(tmp_path, expected) == []


def test_duplicate_deliverables_require_separate_files(tmp_path):
    expected = ["report.txt"] * 2
    (tmp_path / "report.txt").write_text("one")
    assert worker.missing_deliverables(tmp_path, expected) == ["report.txt"]
    (tmp_path / "second").mkdir()
    (tmp_path / "second/report.txt").write_text("two")
    assert worker.missing_deliverables(tmp_path, expected) == []


def test_word_prompt_uses_the_configured_python_packages():
    task = {"language": "cn", "output_files": ["report.docx"]}
    prompt = worker._delivery_instructions(task, ["openpyxl==3.1.5", "python-docx==1.2.0"], ["桌面/input.xlsx"])
    assert "model_output/report.docx" in prompt and "docx.Document" in prompt
    assert "桌面/input.xlsx" in prompt
    assert "docx.Document" not in worker._delivery_instructions(task, [])
    for lang in ("en", "cn"):
        instructions = worker._delivery_instructions({**task, "language": lang}, office_runtime.DEFAULT_PACKAGES)
        assert "docx.Document" in instructions and ".xlsx" not in instructions and "openpyxl" not in instructions


def test_spreadsheet_hints_require_original_workbook_bytes(tmp_path):
    task_dir = tmp_path / "task"
    standard = tmp_path / "standard"
    original = task_dir / "data" / "source.xlsx"
    for directory in (original.parent, standard / "desktop", standard / "elsewhere"):
        directory.mkdir(parents=True)
    original.write_bytes(b"original workbook")
    (standard / "desktop" / "sales.xlsx").write_bytes(original.read_bytes())
    (standard / "elsewhere" / "sales.xlsx").write_bytes(b"different workbook")
    (standard / "sales.xlsx").symlink_to(original)
    metadata = {
        "output_files": ["report.docx"],
        "data_manifest": [{"filename": "sales.xlsx", "stored_relpath": "data/source.xlsx"}],
    }
    task = Task("wsb-en-0001", "", "", "", metadata_path=task_dir / "metadata.json", standard_path=standard)
    assert runner._spreadsheet_paths(task, metadata) == ["desktop/sales.xlsx"]


@pytest.mark.parametrize("end", [b"/>", b"></dimension>"])
def test_workbook_repairs_stale_dimensions_without_changing_cells(tmp_path, end):
    workbook = tmp_path / "source.xlsx"
    sheet = (
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<dimension ref="A1"' + end + b'<sheetData><row r="2"><c r="Z2"><v>1</v></c></row>'
        b'<row r="10"><c r="AA10"><v>42</v></c></row></sheetData></worksheet>'
    )
    with zipfile.ZipFile(workbook, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
        archive.writestr("xl/styles.xml", b"<styles/>")

    worker._repair_spreadsheet_dimensions(workbook)

    with zipfile.ZipFile(workbook) as archive:
        assert archive.read("xl/worksheets/sheet1.xml") == sheet.replace(b'ref="A1"', b'ref="A1:AA10"')
        assert archive.read("xl/styles.xml") == b"<styles/>"


@pytest.mark.parametrize(
    ("agent", "profile"), [("jiuwenswarm", "agent.code.normal"), ("dsh", "single"), ("dsh", "plan-subagent")]
)
def test_completed_agent_gets_one_delivery_retry(monkeypatch, tmp_path, agent, profile):
    requests = []

    async def run(request):
        assert request.collect_patch is False
        assert (request.agent_type, request.profile_name) == (agent, profile)
        requests.append(request)
        return AgentRunResult(
            agent, profile, outcome=AgentRunOutcome.COMPLETED, auto_plan_approvals=int(profile == "plan-subagent")
        )

    def official(**kwargs):
        assert kwargs["agent_name"] == agent
        instructions = kwargs["prompt_tail_by_language"]["en"]
        assert "model_output/report.docx" in instructions
        assert (f"Office Python interpreter: {tmp_path / 'office/bin/python'}" in instructions) == (agent == "dsh")
        assert ("exit_plan_mode" in instructions) == (profile == "plan-subagent")
        result = kwargs["run_fn"](
            prompt=f"Write the report.\n{instructions}",
            work_dir=str(tmp_path),
            sandbox_dir=str(tmp_path),
            timeout_s=30,
            api_provider={},
        )
        assert result["status"] == "ok"
        if agent == "dsh":
            assert result["trace"]["autoPlanApprovals"] == (2 if profile == "plan-subagent" else 0)
        return {"case": {"status": "failed"}, "summary": {"failed": 1}}

    (tmp_path / "model_output").mkdir()
    (tmp_path / "model_output/report.docx").write_text("invalid Word file")
    monkeypatch.setattr(get_runtime(agent), "run", run)
    monkeypatch.setitem(sys.modules, "agent_runner", SimpleNamespace(_run_one_case=official))
    worker.run_case(
        worker.WorkerPayload(
            agent={**load_config(CONFIG).agent.model_dump(mode="json"), "type": agent, "profile": profile},
            task={"id": "1", "task": "report", "file_system": "dev", "output_files": ["report.docx"]},
            model="test",
            proxy="http://test",
            session_id="s",
            timeout=30,
            prompt_timeout=5,
            sandbox_python=str(tmp_path / "office"),
        ),
        tmp_path,
        tmp_path,
    )
    assert len(requests) == 2
    first, retry = requests
    assert first.workspace == retry.workspace and first.session_id == retry.session_id
    assert retry.artifact_dir == first.artifact_dir / "delivery-retry"
    assert 0 < retry.timeout_seconds < first.timeout_seconds
    assert retry.prompt_override.startswith(first.prompt_override)
    assert "missing or invalid" in retry.prompt_override and "model_output/report.docx" in retry.prompt_override
    assert retry.prompt_override.count("exit_plan_mode") == int(profile == "plan-subagent")


def test_worker_rejects_renamed_payload_field_before_execution():
    data = {
        "agent": {},
        "task": {},
        "model": "test",
        "proxy": "http://test",
        "session": "s",
        "timeout": 30,
        "prompt_timeout": 5,
        "sandbox_python": "/office",
    }
    with pytest.raises(ValueError, match="session_id"):
        worker.WorkerPayload.model_validate_json(json.dumps(data))


def test_workspacebench_rejects_other_agents():
    config = load_config(CONFIG)
    config.agent.type = "zcode"
    config.agent.profile = "single"
    with pytest.raises(ValueError, match="DSH single/plan-subagent"):
        runner.preflight(config)


@pytest.mark.parametrize(
    ("host", "error"),
    [
        (False, ValueError("incomplete rubric")),
        (True, FileNotFoundError()),
        (True, subprocess.CalledProcessError(1, "docker")),
    ],
)
def test_evaluate_dispatch_regrade_and_coverage(tmp_path, monkeypatch, host, error):
    rows = [{"instance_id": f"wsb-{lang}-0001", "absolute_id": 1, "language": lang} for lang in ("en", "cn")]
    (tmp_path / "manifest.json").write_text('{"config":{"dataset":{"name":"workspacebench"}}}')
    manifest = {"tasks": rows[::-1], "source": {}}
    if not host:
        manifest["image_id"] = "digest"
    (tmp_path / "workspacebench.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(evaluation, "image_id", lambda: "host-judge")
    for key, val in {"JUDGE_API_KEY": "test", "JUDGE_BASE_URL": "http://test", "JUDGE_MODEL": "my/model"}.items():
        monkeypatch.setenv(key, val)

    def grade(run, row, directory, config, image):
        assert image == ("host-judge" if host else "digest")
        if row["language"] == "cn":
            raise error
        return 2, 3

    monkeypatch.setattr(evaluation, "_judge_one", grade)
    for i in (1, 2):
        dest = tmp_path / f"eval{i}"
        assert cli.main(["evaluate", "--result-path", str(tmp_path), "--output-dir", str(dest)]) == 1
        out = json.loads((dest / "correctness.json").read_text())
        assert out["languages"]["en"]["rubric_pass_rate"] == 2 / 3
        assert out["languages"]["cn"]["coverage"] == 0 and out["languages"]["cn"]["rubric_pass_rate"] is None
        assert not out["complete"] and len(out["tasks"]) == 2


def test_judge_container_uses_read_only_evidence_and_relay_credentials(tmp_path, monkeypatch):
    task = tmp_path / "tasks/wsb-en-0001"
    case = task / "official/1"
    (case / "output").mkdir(parents=True)
    (case / "agent.json").write_text("{}")
    (task / "metadata.json").write_text(json.dumps({"rubrics": ["complete"]}))
    (tmp_path / "data").mkdir()
    row = {"instance_id": task.name, "absolute_id": 1, "metadata_path": str(tmp_path / "metadata.json")}
    scores = tmp_path / "scores"
    config = evaluation.JudgeConfig(baseUrl="http://example.test", model="judge", apiKey="host-test-key")

    @contextmanager
    def relay(socket, base_url, model, api_key, timeout):
        assert api_key == "host-test-key"
        yield "task-test-token"

    def docker(argv, **kwargs):
        if argv[:2] == ["docker", "rm"]:
            return
        assert argv[argv.index("--network") + 1] == "none"
        mounts = {
            argv[i + 1].split(":", 1)[1]: Path(argv[i + 1].split(":", 1)[0])
            for i, arg in enumerate(argv)
            if arg == "-v"
        }
        for destination in (
            "/evidence/metadata.json",
            "/evidence/agent.json",
            "/evidence/output",
            "/inputs/data",
            "/judge-worker.py",
            "/judge-relay.sock",
            "/evaluation.yaml",
        ):
            assert destination + ":ro" in mounts
        assert mounts["/scores:rw"] == scores
        settings = mounts["/evaluation.yaml:ro"].read_text()
        assert yaml.safe_load(settings)["apiKey"] == "task-test-token"
        assert "host-test-key" not in settings and "host-test-key" not in str(argv)
        (scores / "rubrics_judge--official.json").write_text(
            json.dumps({"judge": {"model": "judge"}, "rubrics": [{"index": 0, "rubric": "complete", "passed": True}]})
        )

    monkeypatch.setattr(judge_relay, "judge_relay", relay)
    monkeypatch.setattr(evaluation.subprocess, "run", docker)
    assert evaluation._judge_one(tmp_path, row, scores, config, "judge-image") == (1, 1)


def test_judge_result_requires_all_rubrics():
    rows = [{"index": i, "rubric": t, "passed": i == 0} for i, t in enumerate(["a", "b"])]
    assert evaluation.score({"judge": {"error": None}, "rubrics": rows}, ["a", "b"]) == 1
    with pytest.raises(ValueError, match="rubric 1"):
        evaluation.score({"judge": {"model": "a"}, "rubrics": rows}, ["a", "different"])
    with pytest.raises(ValueError, match="indices"):
        evaluation.score({"judge": {"model": "a"}, "rubrics": [None]}, ["a"])
    for changes in ({"rubrics": [rows[0], rows[0]]}, {"rubrics": rows[:1]}, {"judge": {"error": "service failed"}}):
        with pytest.raises(ValueError):
            evaluation.score({"judge": {"model": "a"}, "rubrics": rows, **changes}, ["a", "b"])


@pytest.mark.parametrize("passed", [True, False, "true", None])
def test_judge_checks_rubric_reply_before_upstream_coercion(passed):
    raw = {"rubrics": [{"index": 0, "passed": passed}]}
    reply = {"status": "ok", "trace": {"lastText": json.dumps(raw)}}
    checked = judge_worker._checked_reply(lambda: reply, json.loads, 1)
    if type(passed) is bool:
        assert checked is reply
    else:
        assert checked["status"] == "error"
        assert checked["trace"]["lastText"] == ""


def test_judge_config_yaml_error_redacts_literal_key(tmp_path, capsys):
    config = tmp_path / "judge.yaml"
    secret = "test-secret-value"
    config.write_text(f'apiKey: "{secret}\n')
    (tmp_path / "manifest.json").write_text('{"config":{"dataset":{"name":"workspacebench"}}}')
    with pytest.raises(SystemExit) as exc:
        cli.main(["evaluate", "--result-path", str(tmp_path), "--config", str(config)])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "Invalid Workspace-Bench judge YAML" in error
    assert secret not in error


def test_judge_model_name_is_filename_safe():
    settings = {"model": "org/judge:2", "baseUrl": "https://judge.test", "apiKey": "test"}
    assert evaluation._validate_judge_config(settings).model_name == "org_judge_2"
    with pytest.raises(ValueError, match="filename-safe"):
        evaluation._validate_judge_config({**settings, "model_name": "../judge"})


def test_judge_rejects_failed_result_even_with_rubric_path(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "metadata.json").write_text('{"absolute_id":1,"rubrics":["ready"]}')
    adapter = SimpleNamespace(run=lambda: None)
    result = {"success": False, "rubricsPath": "/tmp/scores.json", "error": "grading failed"}
    upstream = SimpleNamespace(
        _claudecode=adapter, _json_first_object=json.loads, evaluate_task=lambda *a, **kw: result
    )
    monkeypatch.setitem(sys.modules, "agent_as_a_judge", upstream)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(judge_worker, "Path", lambda path: tmp_path / path.lstrip("/"))
    with pytest.raises(RuntimeError, match="grading failed"):
        judge_worker._judge()


def test_judge_setup_saves_private_config_and_reuses_it(tmp_path, monkeypatch, capsys):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    for variable in ("JUDGE_BASE_URL", "JUDGE_MODEL", "JUDGE_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    terminal = Terminal()
    # Restore the streams before capsys closes its capture buffers under pytest -s.
    with monkeypatch.context() as prompt:
        prompt.setattr(sys, "stdin", Terminal("https://judge.test\nfirst-model\n"))
        prompt.setattr(sys, "stderr", terminal)
        prompt.setattr(evaluation, "getpass", lambda prompt: "test-hidden-key")
        initial = evaluation.load_judge_config(None)
    assert initial.model == "first-model"
    assert initial.apiKey.get_secret_value() == "test-hidden-key"
    saved = tmp_path / "agentinfer" / "workspacebench-judge.yaml"
    assert saved.stat().st_mode & 0o777 == 0o600
    assert "test-hidden-key" not in terminal.getvalue()
    assert not capsys.readouterr().out

    monkeypatch.setattr(sys, "stdin", io.StringIO())
    monkeypatch.setattr(evaluation, "getpass", lambda prompt: pytest.fail("saved settings should prevent prompting"))
    assert evaluation.load_judge_config(None) == initial

    monkeypatch.setenv("JUDGE_BASE_URL", "https://override.test")
    monkeypatch.setenv("JUDGE_MODEL", "override-model")
    monkeypatch.setenv("JUDGE_API_KEY", "override-key")
    assert evaluation.load_judge_config(None).model == "override-model"
    assert evaluation.load_judge_config(saved) == initial


def test_noninteractive_evaluation_requires_existing_judge_settings(tmp_path, monkeypatch):
    for variable in ("JUDGE_BASE_URL", "JUDGE_MODEL", "JUDGE_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    with pytest.raises(ValueError, match="Configure the Workspace-Bench judge once in a terminal"):
        evaluation.load_judge_config(None)
    assert not (tmp_path / "agentinfer").exists()


def test_judge_relay_auth_and_streaming(tmp_path, monkeypatch):
    upstream_requests = []

    def upstream(request):
        upstream_requests.append(request)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b"data: test\n\n")

    client_type = httpx.Client
    monkeypatch.setattr(
        judge_relay.httpx, "Client", lambda **kwargs: client_type(transport=httpx.MockTransport(upstream), **kwargs)
    )
    path = tmp_path / "judge.sock"
    # Pytest's temporary paths are longer than the maximum Linux socket path.
    monkeypatch.chdir(tmp_path)
    with (
        judge_relay.judge_relay(Path(path.name), "https://judge.test/prefix", "judge", "upstream-key", 10) as token,
        client_type(transport=httpx.HTTPTransport(uds=path.name), base_url="http://localhost") as client,
    ):
        headers = {"x-api-key": token, "Anthropic-Beta": "test-beta"}
        assert token != "upstream-key"
        assert client.post("/v1/messages", json={"model": "judge"}).status_code == 401
        assert client.post("/v1/models", headers=headers, json={"model": "judge"}).status_code == 404
        assert client.post("/v1/messages", headers=headers, json={"model": "other"}).status_code == 403
        with client.stream("POST", "/v1/messages?beta=true", headers=headers, json={"model": "judge"}) as response:
            assert response.headers["Content-Type"] == "text/event-stream"
            assert response.read() == b"data: test\n\n"
        assert client.post("/v1/messages/count_tokens", headers=headers, json={"model": "judge"}).status_code == 200
    messages, count_tokens = upstream_requests
    assert str(messages.url) == "https://judge.test/prefix/v1/messages?beta=true"
    assert messages.headers["x-api-key"] == "upstream-key"
    assert messages.headers["Anthropic-Beta"] == "test-beta"
    assert count_tokens.url.path == "/prefix/v1/messages/count_tokens"


def test_prepare_retries_and_keeps_full_role_snapshots(tmp_path, monkeypatch):
    # Use the official helper signatures with a small filesystem fixture.
    upstream = tmp_path / "upstream"
    evaluation_dir = upstream / "evaluation"
    (evaluation_dir / "scripts").mkdir(parents=True)
    (evaluation_dir / "src").mkdir()
    (evaluation_dir / "scripts/build_run_config.py").write_text("ROLE_DIRS={'开发人员':'kaifa'}")
    (evaluation_dir / "src/filesys_utils.py").write_text(
        "from shutil import copytree\ndef make_filesys(raw, standard, role, tasks):\n    copytree(raw, standard)\n"
    )
    subprocess.run(["git", "init", "-q", str(upstream)], check=True)
    subprocess.run(["git", "-C", str(upstream), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(upstream),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    monkeypatch.setattr(
        prepare,
        "REVISION",
        subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip(),
    )
    monkeypatch.setattr(prepare, "UPSTREAM", upstream.as_uri())
    attempts = []

    def assets(evaluation, root, language):
        attempts.append(language)
        if attempts == ["en", "cn"]:
            raise OSError("download interrupted")
        if (root / "tasks").exists():
            return
        raw = root / "filesys/kaifa_raw"
        raw.mkdir(parents=True)
        (raw / "noise.md").write_text("role filesystem")
        for i in range(1, 389):
            case = root / "tasks" / str(i)
            case.mkdir(parents=True)
            (case / "metadata.json").write_text(
                json.dumps({"absolute_id": i, "language": language, "file_system": "开发人员", "task": "x"})
            )

    monkeypatch.setattr(prepare, "_assets", assets)
    out = tmp_path / "data"
    with pytest.raises(OSError, match="interrupted"):
        prepare.prepare(out)
    assert not (out / "manifest.json").exists()
    assert prepare.evaluation_path(out / "upstream") == out / "upstream/evaluation"
    monkeypatch.setattr(prepare, "UPSTREAM", (tmp_path / "offline").as_uri())
    prepared = prepare.prepare(out)
    assert prepared.rows == 776
    assert prepared.selection_path == out / "task-lists" / "all.txt"
    assert prepared.selection_path.read_text().splitlines() == [
        f"wsb-{lang}-{n:04d}" for n in range(1, 389) for lang in ("en", "cn")
    ]
    assert not (out / "task-lists" / "selected.txt").exists()
    for lang in ("en", "cn"):
        assert (out / lang / "filesys/kaifa_standard/noise.md").read_text() == "role filesystem"
    with pytest.raises(FileExistsError):
        prepare.prepare(out)

    # A previous export using a shared checkout can be upgraded without downloading assets.
    (out / "upstream").rename(tmp_path / "previous-checkout")
    with pytest.raises(subprocess.CalledProcessError):
        prepare.prepare(out)
    assert not (out / "upstream").exists()
    monkeypatch.setattr(prepare, "UPSTREAM", upstream.as_uri())
    attempts.clear()
    assert prepare.prepare(out) == prepared
    assert prepare.evaluation_path(out / "upstream") == out / "upstream/evaluation"
    assert attempts == []

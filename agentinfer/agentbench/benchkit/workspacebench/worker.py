# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run an official Workspace-Bench case with the selected host agent."""

import asyncio
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from copy import copy
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from ...agents.contracts import AgentRunOutcome, AgentRunRequest, TerminationReason
from ..dataset import Task
from .trace import dsh_trace, jiuwen_trace

_SINGLE_CELL_DIMENSION = re.compile(rb"""<(?:[\w.-]+:)?dimension\b[^>]*\bref=["'](?P<ref>A1(?::A1)?)["'][^>]*>""")
_SPREADSHEET_CELL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"


def probe(executable: Path) -> dict[str, str]:
    """Verify the Jiuwen runtime, sandbox, and pinned package versions."""
    from ...agents.registry import get_runtime

    asyncio.run(get_runtime("jiuwenswarm").preflight(executable))
    subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "--unshare-user", "--unshare-pid", "--proc", "/proc", "true"],
        check=True,
    )
    versions = {pkg: version(pkg) for pkg in ("workswarm", "openjiuwen")}
    if versions != {"workswarm": "0.2.8", "openjiuwen": "0.1.20"}:
        raise ValueError(f"Unexpected Jiuwen versions: {versions}")
    return versions


_OFFICE_PARTS = {
    ".docx": ("word/document.xml", "document"),
    ".pptx": ("ppt/presentation.xml", "presentation"),
    ".xlsx": ("xl/workbook.xml", "workbook"),
}


def missing_deliverables(output: Path, filenames: list[str]) -> list[str]:
    """Return required filenames with no nonempty artifact in the expected format."""
    expected = {Path(filename.strip()).name for filename in filenames if filename.strip()}
    if not expected:
        return []
    for path in output.rglob("*"):
        if path.name not in expected or not path.is_file() or path.stat().st_size == 0:
            continue
        if office_part := _OFFICE_PARTS.get(path.suffix.lower()):
            member, root_name = office_part
            try:
                with zipfile.ZipFile(path) as archive:
                    archive.getinfo("[Content_Types].xml")
                    with archive.open(member) as content:
                        if not ElementTree.parse(content).getroot().tag.endswith("}" + root_name):
                            continue
            except (OSError, KeyError, RuntimeError, zipfile.BadZipFile, ElementTree.ParseError):
                continue
        expected.remove(path.name)
        if not expected:
            break
    return sorted(expected)


def _repair_spreadsheet_dimensions(workbook: Path) -> None:
    """Restore the actual used range of a task-local workbook declared as one cell."""
    try:
        with zipfile.ZipFile(workbook) as source:
            replacements = {}
            for member in source.infolist():
                if not re.fullmatch(r"xl/worksheets/[^/]+\.xml", member.filename):
                    continue
                xml = source.read(member)
                dimension = _SINGLE_CELL_DIMENSION.search(xml)
                if dimension is None:
                    continue
                sheet = ElementTree.fromstring(xml)
                coordinates = [
                    (match[1], int(match[2]))
                    for cell in sheet.iter(_SPREADSHEET_CELL)
                    if (match := re.fullmatch(r"([A-Z]+)([1-9]\d*)", cell.get("r", "")))
                ]
                if not coordinates:
                    continue
                column = max((col for col, _ in coordinates), key=lambda col: (len(col), col))
                row = max(row for _, row in coordinates)
                if (column, row) != ("A", 1):
                    actual = f"A1:{column}{row}".encode()
                    replacements[member.filename] = xml[: dimension.start("ref")] + actual + xml[dimension.end("ref") :]
            if not replacements:
                return
            with TemporaryDirectory(dir=workbook.parent, prefix=".xlsx-") as directory:
                normalized = Path(directory) / "workbook.xlsx"
                with zipfile.ZipFile(normalized, "w") as dest:
                    for member in source.infolist():
                        if member.filename in replacements:
                            dest.writestr(copy(member), replacements[member.filename])
                        else:
                            with source.open(member) as original, dest.open(copy(member), "w") as target:
                                shutil.copyfileobj(original, target)
                shutil.copymode(workbook, normalized)
                normalized.replace(workbook)
    except (zipfile.BadZipFile, ElementTree.ParseError):
        # Preserve an unreadable source for the task to diagnose.
        return


def _delivery_instructions(meta: dict, packages: list[str], spreadsheets: list[str] | None = None) -> str:
    names = [f"model_output/{Path(name.strip()).name}" for name in meta.get("output_files", []) if name.strip()]
    if not names:
        return ""
    targets = json.dumps(names, ensure_ascii=False)
    word = any(Path(name).suffix.lower() == ".docx" for name in names)
    word_tools = {"openpyxl", "python-docx"} <= {pin.split("==", 1)[0] for pin in packages}
    chinese = meta.get("language") == "cn"
    if chinese:
        instructions = (
            "请使用文件和 shell 工具，先用相对路径找到任务的原始输入并核对数据。"
            f"必须实际生成这些交付文件：{targets}。完成前用工具检查每个文件存在且非空。"
        )
        if word and word_tools:
            instructions += (
                "核对原始 .xlsx 的表头、单位和当月合计，报表数值须取自原始工作簿。"
                "通过 bash 运行 python -c 'import docx, openpyxl' 可核对已装依赖。"
                "用 openpyxl 读取原始工作簿、用 docx.Document 生成 Word，再用 Document 重新打开验收。"
            )
    else:
        instructions = (
            "Use the file and shell tools. Locate the original task inputs with relative paths "
            f"and check their data. Create these deliverables: {targets}. Before finishing, verify every file exists "
            "and is nonempty."
        )
        if word and word_tools:
            instructions += (
                " Read the original .xlsx headers, units, and totals for the requested month and derive the report "
                "figures from those workbooks. "
                "Check the installed tools with python -c 'import docx, openpyxl'. Read the inputs with openpyxl, "
                "save the Word file with docx.Document, and reopen it with Document to verify the file format."
            )
    if spreadsheets:
        sources = json.dumps(spreadsheets, ensure_ascii=False)
        label = (
            "下列相对路径指向本题的原始工作簿"
            if chinese
            else "Original task spreadsheets at these workspace-relative paths"
        )
        instructions += f"\n{label}: {sources}"
    return instructions


def run_case(payload: dict, destination: Path, standard: Path) -> None:
    import agent_runner

    options = payload["agent"]
    meta = payload["task"]
    session = payload["session_id"]
    role = meta["file_system"]
    sandbox_python = Path(payload["sandbox_python"])
    spreadsheets = payload.get("input_spreadsheets", [])

    def attempt(request: AgentRunRequest, prompt: str):
        if request.agent_type == "dsh":
            from ...agents.dsh.runner import run_dsh

            result = asyncio.run(run_dsh(request, workspace_prompt=prompt, collect_patch=False))
            _validate_workspace_links(request.workspace)
            trace = dsh_trace(request.artifact_dir)
            trace["autoPlanApprovals"] = result.auto_plan_approvals
        else:
            from ...agents.jiuwenswarm.runner import run_jiuwenswarm

            result = asyncio.run(
                run_jiuwenswarm(request, workspace_prompt=prompt, sandbox_python=sandbox_python, collect_patch=False)
            )
            _validate_workspace_links(request.workspace)
            trace = jiuwen_trace(
                request.artifact_dir / "jiuwenswarm.jsonl",
                session,
                allow_truncated_tail=result.termination_reason == TerminationReason.TIMEOUT,
            )
        return result, trace

    def run_native(*, prompt, work_dir, sandbox_dir, timeout_s, api_provider):
        deadline = time.monotonic() + timeout_s
        raw = Path(sandbox_dir) / "raw"
        request = AgentRunRequest(
            agent_type=options["type"],
            profile_name=options["profile"],
            executable=Path(options["executable"]),
            task=Task(meta["id"], "", "", meta["task"]),
            model=payload["model"],
            api_base_url=payload["proxy"],
            workspace=Path(work_dir),
            artifact_dir=raw,
            session_id=session,
            timeout_seconds=int(timeout_s),
            cleanup_timeout_seconds=payload.get("cleanup_timeout", 10),
            patch_flush_seconds=0,
            prompt_delivery_timeout_seconds=payload["prompt_timeout"],
            tmux_startup_seconds=0,
            terminal_capture_interval_seconds=1,
            context_window=options["context_window"],
            max_tokens=options["max_tokens"],
            max_subagents=options["max_subagents"],
            max_concurrent_subagents=options["max_concurrent_subagents"],
        )
        _validate_workspace_links(request.workspace)
        for spreadsheet in spreadsheets:
            _repair_spreadsheet_dimensions(request.workspace / spreadsheet)
        result, trace = attempt(request, prompt)
        if result.outcome == AgentRunOutcome.COMPLETED:
            missing = missing_deliverables(request.workspace / "model_output", meta.get("output_files", []))
            remaining = int(deadline - time.monotonic())
            if missing and remaining > 0:
                retry = replace(request, artifact_dir=raw / "delivery-retry", timeout_seconds=remaining)
                names = json.dumps([f"model_output/{name}" for name in missing], ensure_ascii=False)
                instruction = (
                    f"上次交付检查发现以下文件缺失或格式无效：{names}。请调用工具实际生成并验证这些文件。"
                    if meta.get("language") == "cn"
                    else f"The prior delivery check found these files missing or invalid: {names}. "
                    "Use the tools to create and verify the actual files before finishing."
                )
                result, repaired = attempt(retry, f"{prompt}\n\n{instruction}")
                trace["executionTrace"].extend(repaired["executionTrace"])
                trace["lastText"] = repaired["lastText"]
                if "autoPlanApprovals" in repaired:
                    trace["autoPlanApprovals"] += repaired["autoPlanApprovals"]
        status = "ok" if result.outcome == AgentRunOutcome.COMPLETED else "error"
        if result.termination_reason == TerminationReason.TIMEOUT:
            status = "timeout"
        return {"status": status, "errorMessage": result.termination_reason, "trace": trace, "paths": []}

    provider = {
        "model": payload["model"],
        "provider_type": "openai",
        "baseUrl": payload["proxy"],
    }
    instructions = _delivery_instructions(meta, payload.get("office_python_packages", []), spreadsheets)
    if options["type"] == "dsh":
        instructions += f"\nOffice Python interpreter: {sandbox_python / 'bin/python'}"
    report = agent_runner._run_one_case(
        idx=0,
        meta=meta,
        runs_root=str(destination),
        run_fn=run_native,
        prompt_head="",
        prompt_tail="",
        prompt_tail_by_language={meta.get("language", "en"): instructions},
        task_target_output_dir="model_output",
        timeout_sec=payload["timeout"],
        api_provider=provider,
        eval_while_running=False,
        eval_yaml="",
        work_dir_map={role: str(standard)},
        standard_work_dir_map={role: str(standard)},
        agent_name=options["type"],
        model_name=payload["model"],
        isolated_workdir=True,
        task_workdir_cleanup="always",
    )
    (destination / "agent_runner_report.json").write_text(
        json.dumps({"summary": report["summary"], "cases": [report["case"]]}, ensure_ascii=False)
    )


def _validate_workspace_links(workspace: Path) -> None:
    # The official collector runs with host access and follows file symlinks.
    root = workspace.resolve()
    if workspace.is_symlink():
        raise ValueError(f"Workspace must be a directory: {workspace}")
    for path in workspace.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            raise ValueError(f"Workspace link points outside the task directory: {path}")


def main() -> None:
    evaluation, destination, standard = (Path(arg) for arg in sys.argv[1:])
    sys.path.insert(0, str(evaluation / "src"))
    run_case(json.load(sys.stdin), destination, standard)


if __name__ == "__main__":
    main()

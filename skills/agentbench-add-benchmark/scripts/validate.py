# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Verify a selected trusted plugin, optional submission scope and one completed run."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from agentinfer.agentbench.benchkit.benchmark import load_tasks
from agentinfer.agentbench.benchkit.config import load_config
from agentinfer.agentbench.benchkit.discovery import BUILTINS, PLUGIN_ROOT
from agentinfer.agentbench.benchkit.environment import plan_task
from agentinfer.agentbench.benchkit.plugin import load_plugin


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_scope(plugin: Path, base: str):
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    changed: list[str] = []
    for command in (
        ["diff", "--name-only", "-z", "--no-renames", base, "--"],
        ["ls-files", "-z", "--others", "--exclude-standard"],
    ):
        paths = subprocess.check_output(["git", *command], cwd=root).split(b"\0")
        changed.extend(
            os.fsdecode(name)
            for name in paths
            if name and not (root / os.fsdecode(name)).resolve().is_relative_to(plugin)
        )
    if changed:
        raise ValueError(f"Changes outside the plugin: {changed}")


def check_run(run: Path, plugin, plans):
    manifest = read(run / "manifest.json")
    config = manifest["config"]
    if (
        manifest["status"] != "completed"
        or config["plugin"]["id"] != plugin.manifest.id
        or config.get("benchmark", {}).get("name") != plugin.manifest.id
        or "dataset" in config
    ):
        raise ValueError("Unexpected plugin or incomplete run")
    selected = read(run / "selection.json")
    sessions = {json.loads(line).get("session_id") for line in (run / "requests.jsonl").read_text().splitlines()}
    if not selected or selected != [plan.task.instance_id for plan in plans[: len(selected)]]:
        raise ValueError("Run selection differs from the prepared task list")
    for plan in plans[: len(selected)]:
        iid = plan.task.instance_id
        directory = run / "tasks" / iid
        result = read(directory / "result.json")
        if result["instance_id"] != iid or not result["session_id"] or result["session_id"] not in sessions:
            raise ValueError(f"Unmatched request session for {iid}")
        if result["outcome"] != "completed" or (
            plan.spec.kind != "swebench_container" and not read(directory / "delivery.json")["valid"]
        ):
            raise ValueError(f"Failed execution or delivery for {iid}")
        if plan.output.type == "files":
            for name in plan.output.required:
                if not (directory / "output" / name).stat().st_size:
                    raise ValueError(f"Empty delivery: {name}")
        if plan.output.type == "patch" and not (directory / "model.patch").is_file():
            raise ValueError(f"Missing patch for {iid}")
    print(f"Matched {len(selected)} task(s), sessions and deliverables")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--base", help="Check tracked and untracked changes against this Git revision")
    args = parser.parse_args()
    directory = args.plugin.resolve()
    if directory.parent != BUILTINS:
        os.environ[PLUGIN_ROOT] = str(directory.parent)
    if args.base:
        check_scope(directory, args.base)
    config = load_config(args.config or directory / "configs/run.yaml")
    if config.benchmark.name != directory.name:
        parser.error("The YAML must select the plugin being checked")
    plugin = load_plugin(directory.name, agent=config.agent)
    if plugin.directory != directory or not plugin.standard:
        parser.error("Expected a standard plugin at the requested path")
    tasks = plugin.select_tasks(config, directory, load_tasks)
    plans = [plan_task(plugin, task, config) for task in tasks]
    if args.run:
        check_run(args.run, plugin, plans)
    print(
        f"{directory.name} {plugin.manifest.version}: {len(plans)} task(s), {config.agent.type}/{config.agent.profile}"
    )


if __name__ == "__main__":
    main()

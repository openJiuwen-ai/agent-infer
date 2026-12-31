# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Build the filesystem view inherited by ZCode, its tools and subprocesses."""

import os
import shutil
import sys
from pathlib import Path

from ...benchkit.sandbox import mount_runtime, system_sandbox


def sandbox_command(executable: Path, workspace: Path, prompt: Path, home: Path) -> list[str]:
    task_paths = tuple(path.resolve() for path in (workspace, home, prompt))
    command = system_sandbox(*task_paths)
    launcher = shutil.which(str(executable))
    if not launcher:
        raise FileNotFoundError(f"ZCode executable not found: {executable}")
    launcher_path = Path(launcher).absolute()
    workspace = workspace.resolve(strict=True)
    home = home.resolve(strict=True)
    prompt = prompt.resolve(strict=True)
    command.append("--share-net")  # ZCode uses the authenticated task bridge on host loopback.
    runtime_paths = [path for path in (Path("/opt/zcode"), Path("/opt/zcode-node")) if path.exists()]
    # The hook only imports the standard library. Bypass venv shims without
    # exposing a shim's parent prefix (which can be the user's entire home).
    runtime_paths.extend(
        [
            Path(sys.executable).resolve(strict=True),
            Path(sys.base_prefix).resolve(strict=True) / "lib",
            Path(__file__).with_name("hook.py"),
            Path(__file__).with_name("prompt.cjs"),
            launcher_path,
        ]
    )
    # A custom launcher may reference its Node binary and CLI bundle by absolute path.
    for value in os.getenv("AGENTBENCH_ZCODE_RUNTIME_PATHS", "").split(os.pathsep):
        if value:
            extra = Path(value)
            if extra.resolve().is_relative_to(workspace.parent) or extra.resolve().is_relative_to(home.parent.parent):
                raise ValueError(f"Cannot expose task data as a ZCode runtime path: {extra}")
            runtime_paths.append(extra)
    mount_runtime(command, runtime_paths, task_paths)
    for writable in (workspace, home):
        command.extend(["--bind", str(writable), str(writable)])
    command.extend(["--ro-bind", str(prompt), str(prompt)])
    command.extend(["--remount-ro", "/", "--chdir", str(workspace), "--", str(launcher_path)])
    return command

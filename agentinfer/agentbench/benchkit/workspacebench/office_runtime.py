# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Prepare the isolated Python environment used by Workspace-Bench task tools."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

DEFAULT_PACKAGES = ("python-docx==1.2.0", "openpyxl==3.1.5", "pandas==2.3.3", "python-pptx==1.0.2")

_PROBE = """\
from importlib import import_module, metadata
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

if Path(sys.prefix) != Path(__file__).parent:
    raise RuntimeError(f"Unexpected task Python environment: {sys.prefix}")
metadata.version("pip")
for package in PACKAGES:
    metadata.version(package)
    module = {"python-docx": "docx", "python-pptx": "pptx", "openpyxl": "openpyxl", "pandas": "pandas"}.get(package)
    if module:
        import_module(module)
if "python-docx" in PACKAGES:
    from docx import Document

    with TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else "/tmp") as directory:
        path = Path(directory) / "probe.docx"
        document = Document()
        document.add_paragraph("Workspace-Bench")
        document.save(path)
        if Document(path).paragraphs[0].text != "Workspace-Bench":
            raise RuntimeError("Cannot read back the generated Word document")
"""


def prepare_office_python(packages: list[str] | None) -> tuple[Path, list[str]]:
    """Build or reuse a read-only task venv keyed by interpreter and package pins."""
    pins = sorted(set(DEFAULT_PACKAGES if packages is None else packages))
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9.+!_-]+", pin) for pin in pins):
        raise ValueError("Workspace-Bench Python packages must use name==version pins")
    executable = shutil.which("python3", path="/usr/bin:/usr/local/bin")
    if executable is None or not Path(executable).resolve().is_relative_to("/usr"):
        raise FileNotFoundError("Workspace-Bench requires a host Python 3 executable under /usr")
    interpreter = Path(executable).resolve()
    identity = json.dumps([str(interpreter), interpreter.stat().st_mtime_ns, pins, _PROBE])
    key = hashlib.sha256(identity.encode()).hexdigest()[:24]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").resolve()
    cache = cache / "agentinfer" / "workspacebench" / "office"
    cache.mkdir(parents=True, exist_ok=True)
    runtime = cache / key
    lock = runtime / "requirements.lock"
    with FileLock(cache / f"{key}.lock"):
        if not lock.is_file():
            uv = shutil.which("uv")
            if uv is None:
                raise FileNotFoundError("uv is required to prepare Workspace-Bench Python packages")
            with TemporaryDirectory(dir=cache, prefix=".build-") as directory:
                staging = Path(directory) / "venv"
                subprocess.run(
                    [
                        uv,
                        "venv",
                        "--relocatable",
                        "--seed",
                        "--no-python-downloads",
                        "--python",
                        str(interpreter),
                        str(staging),
                    ],
                    check=True,
                    timeout=60,
                )
                python = staging / "bin" / "python"
                if pins:
                    subprocess.run(
                        [
                            uv,
                            "pip",
                            "install",
                            "--python",
                            str(python),
                            "--only-binary",
                            ":all:",
                            "--link-mode",
                            "copy",
                            *pins,
                        ],
                        check=True,
                        timeout=300,
                    )
                resolved = subprocess.check_output(
                    [uv, "pip", "freeze", "--python", str(python)], text=True, timeout=30
                )
                names = [re.sub(r"[-_.]+", "-", pin.split("==", 1)[0]).lower() for pin in pins]
                (staging / "probe.py").write_text(f"PACKAGES = {names!r}\n" + _PROBE, encoding="utf-8")
                (staging / "requirements.lock").write_text(resolved, encoding="utf-8")
                staging.rename(runtime)
        return runtime, lock.read_text(encoding="utf-8").splitlines()

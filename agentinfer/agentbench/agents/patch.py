# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Persist exported workspace patches for SWE-bench evaluation."""

import asyncio
from pathlib import Path

from .contracts import AgentRunResult


async def write_patch_artifact(artifact_dir: Path, patch: str, result: AgentRunResult) -> None:
    """Keep a zero-byte file as evidence that export succeeded with no changes."""

    path = artifact_dir / "model.patch"
    result.patch_bytes = await asyncio.to_thread(path.write_bytes, patch.encode("utf-8"))
    result.has_patch = bool(patch)

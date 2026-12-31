# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Persist exported workspace patches for SWE-bench evaluation."""

import asyncio
from pathlib import Path

from .contracts import AgentRunResult


async def write_patch_artifact(
    artifact_dir: Path, patch: str | bytes, result: AgentRunResult, *, staging_dir: Path | None = None
) -> None:
    """Preserve Git's exact bytes, including an empty file when export found no changes."""

    def write() -> int:
        path = (staging_dir or artifact_dir) / "model.patch"
        size = path.write_bytes(patch.encode("utf-8") if isinstance(patch, str) else patch)
        if staging_dir is not None:
            path.replace(artifact_dir / "model.patch")
        return size

    result.patch_bytes = await asyncio.to_thread(write)
    result.has_patch = bool(patch)

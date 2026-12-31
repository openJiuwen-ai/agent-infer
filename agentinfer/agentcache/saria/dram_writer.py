# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Direct SSD writes from the existing rank-local vLLM DRAM cache."""

from __future__ import annotations

import os
import uuid
from contextlib import suppress
from dataclasses import dataclass


class DramPages:
    """Zero-copy row views in the same layer order as vLLM's one-block GDS files."""

    def __init__(self, handler):
        (refs,) = handler.layer_refs_per_group
        self.layers = []
        sizes = {ref.page_size_bytes for ref in refs}
        if len(sizes) != 1 or handler.blocks_per_chunk != 1:
            raise ValueError("DRAM writes require uniform pages and one block per file")
        (page,) = sizes
        for ref in refs:
            # Rows can be separated by a larger stride in the shared mmap.
            layer = handler.cpu_tensors[ref.tensor_idx].numpy()[:, :page]
            if (
                layer.itemsize != 1
                or layer.shape[1] != page
                or layer.strides[1] != 1
                or page % 4096
                or layer.ctypes.data % 4096
                or layer.strides[0] % 4096
            ):
                raise ValueError("DRAM rows must be 4 KiB aligned for O_DIRECT")
            self.layers.append(layer)
        self.size_bytes = page * len(self.layers)

    def write(self, path: str, slot: int) -> None:
        if os.path.exists(path):
            if os.stat(path).st_size != self.size_bytes:
                raise OSError(f"Unexpected existing KV file size: {path}")
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}_{uuid.uuid4().hex}.tmp"
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_DIRECT, 0o644)
        try:
            try:
                offset = 0
                for layer in self.layers:
                    row = layer[slot]
                    written = os.pwrite(fd, row, offset)
                    if written != row.nbytes:
                        raise OSError(f"Short DRAM write: {written}/{row.nbytes}")
                    offset += written
            finally:
                os.close(fd)
            os.replace(tmp, path)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(tmp)
            raise


@dataclass(slots=True)
class HostBlock:
    pages: DramPages
    slot: int

    @property
    def size_bytes(self) -> int:
        return self.pages.size_bytes

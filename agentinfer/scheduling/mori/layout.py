# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Length-based budgets for the KV groups sharing each Hybrid block pool."""

from dataclasses import dataclass

BUFFER_PER_PROGRAM = 100


@dataclass(frozen=True)
class MoriHybridKVLayout:
    """Resolved KV groups sharing one physical block pool per tier."""

    block_size: int
    full_groups: int
    swa_window_blocks: tuple[int, ...]
    mamba_active_blocks: tuple[int, ...]
    buffer_blocks: int | None = None
    swa_steady_blocks: tuple[int, ...] = ()
    swa_hit_blocks: tuple[int, ...] = ()
    swa_transient_blocks: int = 0
    swa_inflight_pages: int = 0
    max_model_len: int | None = None
    swa_prefill_step_pages: int = 0

    def __post_init__(self) -> None:
        if self.buffer_blocks is None:
            object.__setattr__(self, "buffer_blocks", max(1, self.sequence_blocks(BUFFER_PER_PROGRAM)))

    @property
    def swa_admission_blocks(self) -> tuple[int, ...]:
        """Native per-request limits. Keep swa_window_blocks as the constructor keyword."""
        return self.swa_window_blocks

    def sequence_blocks(self, tokens: int) -> int:
        return (max(tokens, 0) + self.block_size - 1) // self.block_size

    def full_blocks_for_tokens(self, tokens: int) -> int:
        """Full capacity for an uncapped length, including a partial tail."""
        return self.full_groups * self.sequence_blocks(tokens)

    def forward_pages(self, tokens: int) -> int:
        """Cap the next forward at the maximum context before rounding to pages."""
        return self.sequence_blocks(min(tokens, self.max_model_len) if self.max_model_len is not None else tokens)

    def hbm_working_set_blocks(self, prompt_tokens: int, decode_horizon: int = 1, *, steady_swa: bool = False) -> int:
        """Estimate a single forward. The ledger pools transient prefill demand across Programs."""
        pages = self.forward_pages(prompt_tokens + decode_horizon)
        swa_bounds = self.swa_steady_blocks if steady_swa and self.swa_steady_blocks else self.swa_window_blocks
        return pages * self.full_groups + sum(min(pages, bound) for bound in (*swa_bounds, *self.mamba_active_blocks))

    def hbm_hit_bundle_blocks(self, materialized_tokens: int) -> int:
        """Estimate one aligned checkpoint, assuming all required groups are present."""
        pages = max(0, materialized_tokens) // self.block_size
        swa = self.swa_hit_blocks or self.swa_steady_blocks or self.swa_window_blocks
        return (
            self.full_groups * pages
            + sum(min(pages, bound) for bound in swa)
            + (len(self.mamba_active_blocks) if pages else 0)
        )

    def dram_resident_blocks(self, prompt_tokens: int, decode_horizon: int = 0) -> int:
        # Share the Full prefix between the prompt replay and turn-end checkpoints.
        pages = self.sequence_blocks(prompt_tokens + decode_horizon)
        swa = self.swa_hit_blocks or self.swa_steady_blocks or self.swa_window_blocks
        sparse = sum(min(pages, bound) for bound in swa) + (len(self.mamba_active_blocks) if pages else 0)
        return pages * self.full_groups + 2 * sparse

    def shared_prefix_blocks(self, prefix_tokens: int) -> int:
        """Count potentially shared Full blocks. Only observed identities earn ledger credit."""
        # A common prefix length alone proves neither overlapping SWA windows
        # nor a shared Mamba state at the active sequence boundary.
        return max(prefix_tokens, 0) // self.block_size * self.full_groups

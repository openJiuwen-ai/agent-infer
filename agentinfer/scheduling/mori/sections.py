# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Compact physical and logical section membership for Hybrid MORI."""

from dataclasses import dataclass

_SEGMENT_BITS = 4096


@dataclass(frozen=True, slots=True)
class SectionSet:
    """A sparse union of fixed-size bit segments with a cached cardinality."""

    segments: dict[int, int]
    size: int

    def overlap(self, other: "SectionSet") -> int:
        return sum(
            (self.segments[index] & other.segments[index]).bit_count()
            for index in self.segments.keys() & other.segments.keys()
        )

    def union(self, other: "SectionSet") -> "SectionSet":
        if not self.size:
            return other
        if not other.size or self is other:
            return self
        segments = self.segments | other.segments
        size = self.size + other.size
        for index in self.segments.keys() & other.segments.keys():
            previous, added = self.segments[index], other.segments[index]
            size -= (previous & added).bit_count()
            segments[index] = previous | added
        return SectionSet(segments, size)

    def intersection(self, other: "SectionSet") -> "SectionSet":
        segments = {}
        for index in self.segments.keys() & other.segments.keys():
            if common := self.segments[index] & other.segments[index]:
                segments[index] = common
        return SectionSet(segments, sum(bits.bit_count() for bits in segments.values())) if segments else EMPTY_SECTIONS


EMPTY_SECTIONS = SectionSet({}, 0)


class SectionBitmap:
    """Update individual slots and freeze only the segments that changed."""

    def __init__(self) -> None:
        self._segments: dict[int, bytearray] = {}
        self._dirty: set[int] = set()
        self._snapshot = EMPTY_SECTIONS
        self._size = 0

    def set(self, slot: int, present: bool) -> None:
        segment, offset = divmod(slot, _SEGMENT_BITS)
        index, bit = divmod(offset, 8)
        row = self._segments.get(segment)
        if row is None:
            if not present:
                return
            self._segments[segment] = row = bytearray(_SEGMENT_BITS // 8)
        mask = 1 << bit
        previous = row[index]
        current = previous | mask if present else previous & ~mask
        if current != previous:
            row[index] = current
            self._size += 1 if present else -1
            self._dirty.add(segment)

    def snapshot(self) -> SectionSet:
        if self._dirty:
            segments = self._snapshot.segments.copy()
            for index in self._dirty:
                if bits := int.from_bytes(self._segments[index], "little"):
                    segments[index] = bits
                else:
                    del self._segments[index]
                    segments.pop(index, None)
            self._snapshot = SectionSet(segments, self._size)
            self._dirty.clear()
        return self._snapshot


@dataclass(slots=True)
class RetainedSections:
    """Host tracks logical (node, group) pairs. Full and sparse track physical GPU block IDs."""

    host: SectionBitmap
    full: SectionBitmap
    sparse: SectionBitmap
    checkpoints: int = 0

    @classmethod
    def empty(cls) -> "RetainedSections":
        return cls(SectionBitmap(), SectionBitmap(), SectionBitmap())

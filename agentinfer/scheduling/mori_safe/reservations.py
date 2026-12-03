# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Headroom that survives the earliest capacity-releasing completion order."""


def protected_backfill_room(room: int, holder: int, releases: tuple[int, ...]) -> int:
    """Return exclusive slack, which a backfill's footprint must be strictly below.

    If the holder is blocked, any subset of marked requests could release first.
    Preserve the first feasible release boundary in every order. The subset-sum
    bitset retains only sums below the deficit. Larger sums can only increase
    slack and do not need storage.
    """
    if room <= 0:
        return 0
    deficit = holder - room
    if deficit <= 0:
        return -deficit
    releases = tuple(value for value in releases if value > 0)
    total = sum(releases)
    if total <= deficit:
        return 0
    if total - min(releases) < deficit:
        return min(room, total - deficit)
    reachable = 1
    mask = (1 << deficit) - 1
    best = total - deficit
    for value in releases:
        if value >= deficit:
            best = min(best, value - deficit)
        else:
            eligible = reachable >> (deficit - value)
            if eligible:
                best = min(best, (eligible & -eligible).bit_length() - 1)
            reachable |= (reachable << value) & mask
        if best == 0:
            break
    return min(room, best)

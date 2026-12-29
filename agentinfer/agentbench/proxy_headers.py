# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Header policy shared by benchmark configuration and the request proxy."""

import re
from collections.abc import Iterable

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_RESERVED = HOP_BY_HOP_HEADERS | {
    "authorization",
    "cookie",
    "expect",
    "forwarded",
    "host",
    "set-cookie",
    "via",
    "x-api-key",
    "x-auth-token",
    "x-http-method-override",
    "x-real-ip",
}

# Wildcard mode cannot rely on the operator having reviewed each field.
_CREDENTIAL_NAMES = ("api-key", "apikey", "auth", "authorization", "cookie", "cookie2", "password", "secret", "token")
_CREDENTIAL_SUFFIXES = tuple(f"-{name}" for name in _CREDENTIAL_NAMES)


def _is_metadata_name(name: str) -> bool:
    key = name.lower()
    return (
        re.fullmatch(r"[A-Za-z0-9-]+", name) is not None
        and key not in _RESERVED
        and not key.startswith(("content-", "proxy-", "x-forwarded-"))
    )


def normalize_forward_headers(names: tuple[str, ...]) -> tuple[str, ...]:
    """Accept exact metadata names or a single explicit wildcard."""
    if "*" in names:
        if names != ("*",):
            raise ValueError("forward_request_headers wildcard must be the only entry")
        return names

    normalized = []
    for name in names:
        key = name.lower()
        if not _is_metadata_name(name):
            raise ValueError(f"invalid or reserved forward_request_headers name: {name!r}")
        if key in normalized:
            raise ValueError(f"duplicate forward_request_headers name: {name!r}")
        normalized.append(key)
    return tuple(normalized)


def select_extra_headers(
    items: Iterable[tuple[str, str]], names: tuple[str, ...], excluded: set[str]
) -> dict[str, str]:
    """Collect unambiguous metadata in one pass, without overriding protocol or identity headers."""
    wildcard = names == ("*",)
    allowed = set(names)
    values: dict[str, str] = {}
    for name, value in items:
        key = name.lower()
        if key in excluded:
            continue
        if wildcard:
            if not _is_metadata_name(name) or key in _CREDENTIAL_NAMES or key.endswith(_CREDENTIAL_SUFFIXES):
                continue
        elif key not in allowed:
            continue
        # Even an empty first occurrence makes a repeated field ambiguous.
        values[key] = "" if key in values else value.strip(" \t")
    return {k: v for k, v in values.items() if v and v.isascii() and v.isprintable()}

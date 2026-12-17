# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Header policy shared by benchmark configuration and the request proxy."""

import re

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


def normalize_forward_headers(names: tuple[str, ...]) -> tuple[str, ...]:
    """Accept exact, case-insensitive names for additional end-to-end metadata."""

    normalized = []
    for name in names:
        key = name.lower()
        if (
            not re.fullmatch(r"[A-Za-z0-9-]+", name)
            or key in _RESERVED
            or key.startswith(("content-", "proxy-", "x-forwarded-"))
        ):
            raise ValueError(f"invalid or reserved forward_request_headers name: {name!r}")
        if key in normalized:
            raise ValueError(f"duplicate forward_request_headers name: {name!r}")
        normalized.append(key)
    return tuple(normalized)

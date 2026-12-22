# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Scoped vLLM engine construction shared by AgentCache integrations."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock, get_ident

# Building a scheduler nests manager and block-pool construction. All adapters
# changing the same vLLM bindings must acquire this same reentrant lock.
CONSTRUCTION_LOCK = RLock()


@contextmanager
def scoped_constructors(bindings) -> Iterator[None]:
    """Override vLLM factory calls only on the engine construction thread."""
    # Native schedulers constructed concurrently in another thread still get
    # the original components, including when they never import AgentInfer.
    constructor_thread = get_ident()

    def scoped_constructor(native, replacement):
        def create(*args, **kwargs):
            cls = replacement if get_ident() == constructor_thread else native
            return cls(*args, **kwargs)

        return create

    with CONSTRUCTION_LOCK:
        originals = [(module, name, getattr(module, name)) for module, name, _ in bindings]
        try:
            for (module, name, original), (_, _, replacement) in zip(originals, bindings, strict=True):
                setattr(module, name, scoped_constructor(original, replacement))
            yield
        finally:
            for module, name, original in reversed(originals):
                setattr(module, name, original)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Private factory bindings for the vLLM 0.31 FlashStates constructors."""

from collections.abc import Callable
from types import FunctionType


def bind_factories(init: Callable, **factories: Callable) -> Callable:
    """Run the upstream initializer with private globals, including in nested generators.

    Independent locks cannot protect module attributes patched by other engines.
    Reuse the original code and closure (including the cell used by super()) and
    override only the factory names in this function's namespace.
    """
    missing = factories.keys() - init.__globals__.keys()
    if missing:
        raise RuntimeError(f"Missing vLLM factories for {init.__qualname__}: {sorted(missing)}")
    local = FunctionType(
        init.__code__, {**init.__globals__, **factories}, init.__name__, init.__defaults__, init.__closure__
    )
    local.__kwdefaults__ = init.__kwdefaults__
    return local

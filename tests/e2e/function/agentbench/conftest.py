# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Reuse the functional suite's model service within one pytest session."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest

from tests.agentbench.helpers.zcode_mock_server import ZCodeMockServer
from tests.e2e.helpers.case_loader import E2EConfig
from tests.e2e.helpers.server import VllmServer


@pytest.fixture(scope="session")
def agentbench_server() -> Iterator[Callable[[E2EConfig], E2EConfig]]:
    """Own scripted ZCode models and a shared live model for this session."""
    server: VllmServer | None = None
    scripted_models = ExitStack()

    def use(config: E2EConfig) -> E2EConfig:
        """Bind each benchmark entry to the session's one deployment."""
        nonlocal server
        mock_model = config.case.benchmark_params.get("mock_model", False)
        if not isinstance(mock_model, bool):
            raise ValueError("mock_model must be a boolean")
        if mock_model:
            if config.case.benchmark_params.get("agent-type") != "zcode":
                raise ValueError("scripted smoke models currently support only ZCode")
            source = (Path(__file__).parent / "smoke_task" / "addition.py").read_text(encoding="utf-8")
            model = scripted_models.enter_context(
                ZCodeMockServer(
                    config.agent_profile,
                    source_file="addition.py",
                    fixed_source=source.replace("return a - b", "return a + b"),
                    verify_command="python3 -B addition.py",
                )
            )
            print(f"[model:mock] ZCode {config.agent_profile}: {model.base_url}", flush=True)
            return replace(config, host="127.0.0.1", port=model.server_port, wait_for_vllm_ready=False)
        if server is None:
            server = VllmServer(config=config)
            server.start()
        elif (
            config.case.deploy != server.config.case.deploy
            or config.host != server.config.host
            or config.case.benchmark_params.get("port") != server.config.case.benchmark_params.get("port")
        ):
            raise ValueError("functional benchmarks in one pytest session must share the same deployment")
        if server.proc is None or server.proc.poll() is not None:
            raise RuntimeError("functional vLLM service has exited")
        return replace(
            config,
            host=server.config.host,
            port=server.config.port,
            lifecycle_socket=server.config.lifecycle_socket,
        )

    try:
        yield use
    finally:
        try:
            if server is not None:
                server.stop()
        finally:
            scripted_models.close()

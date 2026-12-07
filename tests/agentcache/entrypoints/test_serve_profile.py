# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import argparse
import json
import os
import re
import sys
import types
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

from agentinfer.agentcache.entrypoints.cli import main as cli_main, serve_profile
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _stub_parser() -> argparse.ArgumentParser:
    """Serve parser stub with the upstream dests injection interacts with."""

    parser = argparse.ArgumentParser(prog="vllm serve")
    parser.add_argument("model_tag", nargs="?", default=None)
    parser.add_argument("--scheduler-cls", dest="scheduler_cls", default=None)
    parser.add_argument("--middleware", dest="middleware", action="append", type=str, default=[])
    parser.add_argument("--additional-config", dest="additional_config", type=json.loads, default={})
    parser.add_argument(
        "--async-scheduling",
        dest="async_scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    serve_profile.add_agentinfer_arguments(parser)
    return parser


def _parse(argv: list[str]) -> tuple[argparse.Namespace, set[str]]:
    return serve_profile.parse_args_with_explicit_keys(_stub_parser(), argv)


def _install_stub_vllm(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install a stub vLLM surface exposing make_arg_parser, cli_env_setup, and ServeSubcommand."""

    recorded: dict[str, Any] = {}

    def make_arg_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser.add_argument("model_tag", nargs="?", default=None)
        parser.add_argument("--port", type=int, default=None)
        parser.add_argument("--host")
        parser.add_argument("--scheduler-cls", dest="scheduler_cls", default=None)
        parser.add_argument("--middleware", dest="middleware", action="append", type=str, default=[])
        parser.add_argument("--additional-config", dest="additional_config", type=json.loads, default={})
        parser.add_argument(
            "--async-scheduling",
            dest="async_scheduling",
            action=argparse.BooleanOptionalAction,
            default=None,
        )
        return parser

    def cli_env_setup() -> None:
        recorded["cli_env_setup"] = True

    class ServeSubcommand:
        def validate(self, args: argparse.Namespace) -> None:
            recorded["validated"] = True

        def cmd(self, args: argparse.Namespace) -> None:
            recorded["namespace"] = args

    cli_args = types.ModuleType("vllm.entrypoints.launchers.cli_args")
    vars(cli_args)["make_arg_parser"] = make_arg_parser
    entrypoints_utils = types.ModuleType("vllm.entrypoints.serve.utils.api_utils")
    vars(entrypoints_utils)["cli_env_setup"] = cli_env_setup
    serve_mod = types.ModuleType("vllm.entrypoints.cli.serve")
    vars(serve_mod)["ServeSubcommand"] = ServeSubcommand
    for name, module in {
        "vllm": types.ModuleType("vllm"),
        "vllm.entrypoints": types.ModuleType("vllm.entrypoints"),
        "vllm.entrypoints.launchers": types.ModuleType("vllm.entrypoints.launchers"),
        "vllm.entrypoints.launchers.cli_args": cli_args,
        "vllm.entrypoints.serve": types.ModuleType("vllm.entrypoints.serve"),
        "vllm.entrypoints.serve.utils": types.ModuleType("vllm.entrypoints.serve.utils"),
        "vllm.entrypoints.serve.utils.api_utils": entrypoints_utils,
        "vllm.entrypoints.cli": types.ModuleType("vllm.entrypoints.cli"),
        "vllm.entrypoints.cli.serve": serve_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return recorded


def test_bare_flag_pins_async_and_async_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(serve_profile.LIFECYCLE_SOCKET_ENV, raising=False)
    namespace, _ = _parse(["MODEL", "--agentinfer"])
    injected = serve_profile.inject_profile(namespace, set())

    assert namespace.async_scheduling is True
    assert namespace.scheduler_cls == serve_profile.ASYNC_SCHEDULER_CLS
    assert namespace.middleware == list(serve_profile.DEFAULT_SERVE_PROFILE.middlewares)
    assert namespace.additional_config == {"agentcache": {}}
    assert injected["async_scheduling"] is True


def test_explicit_async_choice_is_preserved_with_matching_bridge() -> None:
    namespace, explicit = _parse(["MODEL", "--agentinfer", "--async-scheduling"])
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.async_scheduling is True
    assert namespace.scheduler_cls == serve_profile.ASYNC_SCHEDULER_CLS

    namespace, explicit = _parse(["MODEL", "--agentinfer", "--no-async-scheduling"])
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.async_scheduling is False
    assert namespace.scheduler_cls == serve_profile.SYNC_SCHEDULER_CLS


def test_upstream_default_async_mode_uses_async_bridge_without_forcing() -> None:
    namespace, explicit = _parse(["MODEL", "--agentinfer"])
    assert "async_scheduling" not in explicit
    assert namespace.async_scheduling is None
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.async_scheduling is True


def test_explicit_scheduler_cls_conflicts(monkeypatch: pytest.MonkeyPatch) -> None:
    namespace, explicit = _parse(["MODEL", "--agentinfer", "--scheduler-cls", "other.Other"])
    with pytest.raises(serve_profile.AgentInferServeError, match="--scheduler-cls"):
        serve_profile.inject_profile(namespace, explicit)


def test_user_middleware_order_is_preserved_and_duplicates_removed() -> None:
    namespace, explicit = _parse(
        [
            "MODEL",
            "--agentinfer",
            "--middleware",
            "custom.Mid",
            "--middleware",
            serve_profile.IDENTITY_MIDDLEWARE,
        ]
    )
    injected = serve_profile.inject_profile(namespace, explicit)

    assert namespace.middleware == [
        "custom.Mid",
        serve_profile.IDENTITY_MIDDLEWARE,
        serve_profile.LIFECYCLE_MIDDLEWARE,
    ]
    assert injected["middleware"] == [serve_profile.LIFECYCLE_MIDDLEWARE]


def test_user_additional_config_merges_with_user_priority() -> None:
    user_config = {
        "other": {"flag": True},
        "agentcache": {"observability": {"enabled": True}},
    }
    namespace, explicit = _parse(["MODEL", "--agentinfer", "--additional-config", json.dumps(user_config)])
    serve_profile.inject_profile(namespace, explicit)

    assert namespace.additional_config == {
        "other": {"flag": True},
        "agentcache": {"observability": {"enabled": True}},
    }


def test_non_object_agentcache_is_rejected() -> None:
    namespace, explicit = _parse(["MODEL", "--agentinfer", "--additional-config", '{"agentcache": "on"}'])
    with pytest.raises(serve_profile.AgentInferServeError, match="agentcache must be a JSON object"):
        serve_profile.inject_profile(namespace, explicit)


@pytest.mark.parametrize(("value", "error"), [("{not json", "invalid"), ("[1, 2]", "JSON object")])
def test_invalid_additional_config_json_is_rejected(value: str, error: str) -> None:
    namespace = argparse.Namespace(additional_config=value)
    with pytest.raises(serve_profile.AgentInferServeError, match=error):
        serve_profile.inject_profile(namespace, set())


def test_run_agentinfer_serve_dispatches_enriched_namespace(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded = _install_stub_vllm(monkeypatch)
    monkeypatch.delenv(serve_profile.LIFECYCLE_SOCKET_ENV, raising=False)

    exit_code = serve_profile.run_agentinfer_serve(
        ["MODEL", "--agentinfer", "--port", "8001", "--middleware", "custom.Mid"]
    )

    assert exit_code == 0
    assert recorded["validated"] is True
    served = recorded["namespace"]
    assert served.model_tag == "MODEL"
    assert served.scheduler_cls == serve_profile.ASYNC_SCHEDULER_CLS
    assert served.async_scheduling is True
    assert served.middleware == ["custom.Mid", *serve_profile.DEFAULT_SERVE_PROFILE.middlewares]
    assert served.additional_config == {"agentcache": {}}
    assert os.environ[serve_profile.LIFECYCLE_SOCKET_ENV] == serve_profile.DEFAULT_LIFECYCLE_SOCKET
    err = capsys.readouterr().err
    assert "[agentinfer] --agentinfer injected:" in err
    assert serve_profile.ASYNC_SCHEDULER_CLS in err


def test_run_agentinfer_serve_preserves_existing_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_stub_vllm(monkeypatch)
    monkeypatch.setenv(serve_profile.LIFECYCLE_SOCKET_ENV, "/tmp/custom.sock")

    serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer"])

    assert os.environ[serve_profile.LIFECYCLE_SOCKET_ENV] == "/tmp/custom.sock"


def test_run_agentinfer_serve_requires_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_stub_vllm(monkeypatch)
    with pytest.raises(serve_profile.AgentInferServeError, match="--agentinfer"):
        serve_profile.run_agentinfer_serve(["MODEL"])


def test_run_agentinfer_serve_applies_upstream_cli_env_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded = _install_stub_vllm(monkeypatch)
    monkeypatch.delenv(serve_profile.LIFECYCLE_SOCKET_ENV, raising=False)

    serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer"])

    assert recorded["cli_env_setup"] is True


def test_missing_vllm_cli_initializer_returns_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded = _install_stub_vllm(monkeypatch)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.serve.utils.api_utils", None)

    assert cli_main.main(["vllm", "serve", "MODEL", "--agentinfer"]) == 2

    error = capsys.readouterr().err
    assert "could not import the vLLM serving CLI initializer" in error
    assert "vLLM 0.31.0" in error
    assert "Traceback" not in error
    assert "validated" not in recorded


def test_lifecycle_socket_env_defaults_to_config_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_vllm(monkeypatch)
    monkeypatch.delenv(serve_profile.LIFECYCLE_SOCKET_ENV, raising=False)
    config_path = "/tmp/config-driven.sock"
    user_config = {"agentcache": {"lifecycle_socket_path": config_path}}

    serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer", "--additional-config", json.dumps(user_config)])

    assert os.environ[serve_profile.LIFECYCLE_SOCKET_ENV] == config_path
    err = capsys.readouterr().err
    assert f"defaulting {serve_profile.LIFECYCLE_SOCKET_ENV}={config_path}" in err
    assert "from --additional-config" in err


def test_lifecycle_socket_env_and_config_conflict_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_stub_vllm(monkeypatch)
    monkeypatch.setenv(serve_profile.LIFECYCLE_SOCKET_ENV, "/tmp/env.sock")
    user_config = {"agentcache": {"lifecycle_socket_path": "/tmp/config.sock"}}

    with pytest.raises(serve_profile.AgentInferServeError, match="lifecycle socket"):
        serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer", "--additional-config", json.dumps(user_config)])


def test_transparency_line_omits_empty_agentcache_fragment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_vllm(monkeypatch)
    monkeypatch.delenv(serve_profile.LIFECYCLE_SOCKET_ENV, raising=False)

    serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer"])

    err = capsys.readouterr().err
    assert "[agentinfer] --agentinfer injected:" in err
    assert "--additional-config.agentcache" not in err

    user_config = {"agentcache": {"lifecycle_socket_path": "/tmp/config-driven.sock"}}
    monkeypatch.setenv(serve_profile.LIFECYCLE_SOCKET_ENV, "/tmp/config-driven.sock")
    serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer", "--additional-config", json.dumps(user_config)])

    err = capsys.readouterr().err
    assert '--additional-config.agentcache {"lifecycle_socket_path": "/tmp/config-driven.sock"}' in err


def test_empty_lifecycle_socket_env_is_treated_as_unset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_vllm(monkeypatch)
    monkeypatch.setenv(serve_profile.LIFECYCLE_SOCKET_ENV, "")

    serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer"])

    assert os.environ[serve_profile.LIFECYCLE_SOCKET_ENV] == serve_profile.DEFAULT_LIFECYCLE_SOCKET
    err = capsys.readouterr().err
    assert f"defaulting {serve_profile.LIFECYCLE_SOCKET_ENV}=" in err


def test_dispatch_serve_reports_missing_subcommand_as_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _install_stub_vllm(monkeypatch)
    monkeypatch.delitem(sys.modules, "vllm.entrypoints.cli.serve")
    monkeypatch.setitem(
        sys.modules,
        "vllm.entrypoints.cli.serve",
        types.ModuleType("vllm.entrypoints.cli.serve"),
    )

    with pytest.raises(serve_profile.AgentInferServeError, match="long-form"):
        serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer"])
    assert "namespace" not in recorded


def test_transparency_line_omits_user_config_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_vllm(monkeypatch)
    monkeypatch.delenv(serve_profile.LIFECYCLE_SOCKET_ENV, raising=False)
    user_config = {"secret_backend": {"api_token": "sk-super-secret"}}

    serve_profile.run_agentinfer_serve(["MODEL", "--agentinfer", "--additional-config", json.dumps(user_config)])

    err = capsys.readouterr().err
    assert "sk-super-secret" not in err
    assert "secret_backend" not in err


@pytest.mark.parametrize("sync", [True, False])
@pytest.mark.parametrize("use_flag", [False, True])
def test_public_mori_serve_uses_single_listener_and_embedded_policy(monkeypatch, sync, use_flag):
    from contextlib import nullcontext
    from dataclasses import dataclass, field

    from agentinfer.agentcache.mori.serving import profile as mori_serve

    @dataclass
    class Transfer:
        kv_role: str = "kv_both"
        kv_connector: str = "SimpleCPUOffloadConnector"
        kv_connector_module_path: str | None = None
        kv_connector_extra_config: dict = field(default_factory=lambda: {"cpu_bytes_to_use": 4096})

    recorded = _install_stub_vllm(monkeypatch)
    configure = mori_serve.configure_embedded

    def configure_with_transfer(namespace, agentcache):
        namespace.kv_transfer_config = Transfer()
        return configure(namespace, agentcache)

    monkeypatch.setattr(mori_serve, "configure_embedded", configure_with_transfer)
    monkeypatch.setattr(mori_serve, "embedded_runtime", nullcontext)
    argv = [
        "MODEL",
        "--agentinfer",
        "--port",
        "8300",
        "--host",
        "0.0.0.0",
        "--additional-config",
        '{"backend":{"trace":true},"agentcache":{"strategy":"mori","mori":{"interval_seconds":3,'
        '"sglang_unseeded_chat":true}}}',
    ]
    if use_flag:
        argv.extend(["--agentinfer-strategy", "mori"])
    if sync:
        argv.append("--no-async-scheduling")
    assert serve_profile.run_agentinfer_serve(argv) == 0
    served = recorded["namespace"]
    assert (served.host, served.port) == ("0.0.0.0", 8300)
    bridge = "MoriSyncSchedulerBridge" if sync else "MoriAsyncSchedulerBridge"
    assert served.scheduler_cls == f"agentinfer.agentcache.mori.runtime.bridge.{bridge}"
    assert served.middleware == ["agentinfer.agentcache.mori.serving.admission_api.MoriSchedulingMiddleware"]
    assert served.agentinfer_mori_chat_mode == "sglang_unseeded_chat"
    assert served.kv_transfer_config.kv_connector == "MoriCPUOffloadConnector"
    assert served.kv_transfer_config.kv_connector_module_path == "agentinfer.agentcache.mori.engine.connector"
    assert served.additional_config["agentcache"]["mori"] == {"interval_seconds": 3}
    assert served.additional_config["agentcache"]["mori_joint_flashinfer_sampling"]
    assert served.additional_config["agentcache"]["strategy"] == "mori"
    assert served.additional_config["backend"] == {"trace": True}


def test_mori_requires_a_two_way_offload_connector() -> None:
    namespace, explicit = _parse(["MODEL", "--agentinfer", "--agentinfer-strategy", "mori"])
    with pytest.raises(serve_profile.AgentInferServeError, match="kv_role=kv_both"):
        serve_profile.inject_profile(namespace, explicit)


@pytest.mark.skipif(find_spec("vllm") is None, reason="requires the native vLLM class resolver")
@pytest.mark.parametrize("async_flag", ["--async-scheduling", "--no-async-scheduling"])
def test_mori_profile_and_documented_worker_resolve_directly(async_flag: str) -> None:
    from vllm.config import KVTransferConfig
    from vllm.utils.import_utils import resolve_obj_by_qualname

    namespace, explicit = _parse(["MODEL", "--agentinfer", "--agentinfer-strategy", "mori", async_flag])
    namespace.kv_transfer_config = KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both")
    serve_profile.inject_profile(namespace, explicit)
    transfer = namespace.kv_transfer_config

    docs = Path(__file__).resolve().parents[3] / "docs"
    documented_workers = []
    for language in ("en", "zh"):
        guide = docs / language / "how-to" / "mori-program-scheduling.md"
        (worker_path,) = re.findall(r"--worker-cls\s+([\w.]+)", guide.read_text(encoding="utf-8"))
        documented_workers.append(worker_path)
    assert documented_workers[0] == documented_workers[1]

    paths = (
        namespace.scheduler_cls,
        *namespace.middleware,
        f"{transfer.kv_connector_module_path}.{transfer.kv_connector}",
        documented_workers[0],
    )
    for path in paths:
        assert resolve_obj_by_qualname(path).__module__ == path.rpartition(".")[0], path


def test_conflicting_strategy_does_not_install_an_engine() -> None:
    namespace, explicit = _parse(
        [
            "MODEL",
            "--agentinfer",
            "--agentinfer-strategy",
            "progress_ttl",
            "--additional-config",
            '{"agentcache":{"strategy":"mori"}}',
        ]
    )
    with pytest.raises(serve_profile.AgentInferServeError, match="Conflicting AgentInfer strategy"):
        serve_profile.inject_profile(namespace, explicit)
    assert namespace.scheduler_cls is None


@pytest.mark.parametrize(
    ("text", "unseeded", "joint", "mode"),
    [
        (False, False, False, None),
        (True, False, True, "sglang_text_chat"),
        (False, True, False, "sglang_unseeded_chat"),
        (True, True, True, "sglang_unseeded_chat"),
    ],
)
def test_mori_can_select_joint_sampling_independently(monkeypatch, text, unseeded, joint, mode):
    from agentinfer.agentcache.mori.serving import profile as mori_serve

    monkeypatch.setattr(mori_serve, "_configure_kv", lambda namespace: None)
    namespace, explicit = _parse(["MODEL", "--agentinfer", "--agentinfer-strategy", "mori"])
    namespace.additional_config = {
        "agentcache": {
            "mori": {"sglang_text_chat": text, "sglang_unseeded_chat": unseeded, "joint_flashinfer_sampling": joint}
        }
    }
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.additional_config["agentcache"]["mori_joint_flashinfer_sampling"] is joint
    assert namespace.agentinfer_mori_chat_mode == mode


def test_mori_response_framing_wraps_user_middlewares(monkeypatch):
    from agentinfer.agentcache.mori.serving import profile as mori_serve

    monkeypatch.setattr(mori_serve, "_configure_kv", lambda namespace: None)
    path = "agentinfer.agentcache.mori.serving.admission_api.MoriSchedulingMiddleware"
    namespace, explicit = _parse(
        ["MODEL", "--agentinfer", "--agentinfer-strategy", "mori", "--middleware", path, "--middleware", "example.GZip"]
    )
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.middleware == ["example.GZip", path]


@pytest.mark.parametrize("phase", ["config", "runtime"])
def test_mori_cli_reports_setup_errors(monkeypatch, capsys, phase):
    from agentinfer.agentcache.mori.serving import profile as mori_serve

    recorded = _install_stub_vllm(monkeypatch)
    if phase == "runtime":
        monkeypatch.setattr(mori_serve, "_configure_kv", lambda namespace: None)

        def unavailable_runtime():
            raise mori_serve.MoriServeError("Engine ABI unavailable")

        monkeypatch.setattr(mori_serve, "embedded_runtime", unavailable_runtime)
    error = "kv_role=kv_both" if phase == "config" else "Engine ABI unavailable"
    assert cli_main.main(["serve", "MODEL", "--agentinfer", "--agentinfer-strategy", "mori"]) == 2
    assert error in capsys.readouterr().err
    assert "namespace" not in recorded

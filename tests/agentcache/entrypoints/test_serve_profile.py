# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import argparse
import json
import os
import re
import sys
import types
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

from agentinfer.agentcache.entrypoints.cli import main as cli_main, serve_profile
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@dataclass
class _StubKVTransferConfig:
    kv_connector: str | None = None
    kv_role: str | None = None
    kv_connector_module_path: str | None = None
    kv_connector_extra_config: dict = field(default_factory=dict)


def _add_stub_serve_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("model_tag", nargs="?", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host")
    parser.add_argument("--scheduler-cls", dest="scheduler_cls", default=None)
    parser.add_argument("--middleware", dest="middleware", action="append", type=str, default=[])
    parser.add_argument("--additional-config", dest="additional_config", type=json.loads, default={})
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--enable-prompt-tokens-details", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--kv-transfer-config", type=lambda raw: _StubKVTransferConfig(**json.loads(raw)))
    parser.add_argument("--kv-offloading-size", type=float)
    parser.add_argument("--kv-offloading-backend", choices=("native", "lmcache"), default="native")
    parser.add_argument(
        "--async-scheduling",
        dest="async_scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser


def _parse(argv: list[str]) -> tuple[argparse.Namespace, set[str]]:
    parser = _add_stub_serve_args(argparse.ArgumentParser(prog="vllm serve"))
    serve_profile.add_agentinfer_arguments(parser)
    return serve_profile.parse_args_with_explicit_keys(parser, argv)


def _install_stub_vllm(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install a stub vLLM surface exposing make_arg_parser, cli_env_setup, and ServeSubcommand."""

    recorded: dict[str, Any] = {}

    def cli_env_setup() -> None:
        recorded["cli_env_setup"] = True

    class ServeSubcommand:
        def validate(self, args: argparse.Namespace) -> None:
            recorded["validated"] = True

        def cmd(self, args: argparse.Namespace) -> None:
            recorded["namespace"] = args

    cli_args = types.ModuleType("vllm.entrypoints.launchers.cli_args")
    vars(cli_args)["make_arg_parser"] = _add_stub_serve_args
    vllm_config = types.ModuleType("vllm.config")
    vars(vllm_config)["KVTransferConfig"] = _StubKVTransferConfig
    entrypoints_utils = types.ModuleType("vllm.entrypoints.serve.utils.api_utils")
    vars(entrypoints_utils)["cli_env_setup"] = cli_env_setup
    serve_mod = types.ModuleType("vllm.entrypoints.cli.serve")
    vars(serve_mod)["ServeSubcommand"] = ServeSubcommand
    for name, module in {
        "vllm": types.ModuleType("vllm"),
        "vllm.config": vllm_config,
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
@pytest.mark.parametrize(
    ("options", "policy", "age"),
    [({}, "safe", None), ({"policy": "mori"}, "mori", None), ({"aging_threshold_s": 60}, "safe", 60)],
)
def test_public_mori_serve_uses_single_listener_and_embedded_policy(monkeypatch, sync, use_flag, options, policy, age):
    from contextlib import nullcontext

    from agentinfer.agentcache.mori.serving import profile as mori_serve

    recorded = _install_stub_vllm(monkeypatch)
    monkeypatch.setattr(mori_serve, "embedded_runtime", nullcontext)
    argv = [
        "MODEL",
        "--agentinfer",
        "--port",
        "8300",
        "--host",
        "0.0.0.0",
        "--additional-config",
        json.dumps(
            {
                "backend": {"trace": True},
                "agentcache": {
                    "strategy": "mori",
                    "mori": {"interval_seconds": 3, "sglang_unseeded_chat": True, **options},
                },
            }
        ),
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
    assert served.enable_prefix_caching and served.enable_prompt_tokens_details
    assert served.kv_transfer_config.kv_connector == "MoriCPUOffloadConnector"
    assert served.kv_transfer_config.kv_role == "kv_both"
    assert served.kv_transfer_config.kv_connector_module_path == "agentinfer.agentcache.mori.engine.connector"
    assert served.additional_config["agentcache"]["mori"] == {
        "interval_seconds": 3,
        "policy": policy,
        "aging_threshold_s": age,
    }
    assert served.additional_config["agentcache"]["mori_joint_flashinfer_sampling"]
    assert served.additional_config["agentcache"]["strategy"] == "mori"
    assert served.additional_config["backend"] == {"trace": True}


@pytest.mark.parametrize("explicit_connector", [True, False])
def test_mori_preserves_compatible_kv_configuration(explicit_connector):
    extras = {"cpu_bytes_to_use": 4096, "kv_offload_backend": "cpu", "lazy_offload": False}
    config = {"kv_connector_extra_config": extras}
    if explicit_connector:
        config.update(
            kv_connector="MoriCPUOffloadConnector",
            kv_role="kv_both",
            kv_connector_module_path="agentinfer.agentcache.mori.engine.connector",
        )
    namespace, explicit = _parse(
        [
            "MODEL",
            "--agentinfer",
            "--agentinfer-strategy",
            "mori",
            "--enable-prefix-caching",
            "--enable-prompt-tokens-details",
            "--kv-transfer-config",
            json.dumps(config),
        ]
    )
    transfer = namespace.kv_transfer_config
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.enable_prefix_caching and namespace.enable_prompt_tokens_details
    assert namespace.kv_transfer_config.kv_connector == "MoriCPUOffloadConnector"
    assert namespace.kv_transfer_config.kv_role == "kv_both"
    assert namespace.kv_transfer_config.kv_connector_module_path == "agentinfer.agentcache.mori.engine.connector"
    assert namespace.kv_transfer_config.kv_connector_extra_config == extras
    if explicit_connector:
        assert namespace.kv_transfer_config is transfer


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--no-enable-prefix-caching"], "--enable-prefix-caching"),
        (["--no-enable-prompt-tokens-details"], "--enable-prompt-tokens-details"),
        (["--kv-offloading-size", "2"], "cannot be combined with --kv-offloading-size"),
        (["--kv-offloading-backend", "lmcache"], "cannot be combined with --kv-offloading-backend"),
        (
            ["--kv-transfer-config", '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both"}'],
            "kv_connector=MoriCPUOffloadConnector",
        ),
        (
            ["--kv-transfer-config", '{"kv_connector":"MoriCPUOffloadConnector","kv_role":"kv_producer"}'],
            "kv_role=kv_both",
        ),
        (
            ["--kv-transfer-config", '{"kv_connector_module_path":"custom.connector"}'],
            "kv_connector_module_path=agentinfer.agentcache.mori.engine.connector",
        ),
        (
            ["--kv-transfer-config", '{"kv_connector_extra_config":{"kv_offload_backend":"ssd"}}'],
            "kv_offload_backend=cpu",
        ),
        (["--kv-transfer-config", '{"kv_connector_extra_config":{"lazy_offload":true}}'], "lazy_offload=false"),
    ],
)
def test_mori_cli_rejects_conflicting_kv_options(monkeypatch, capsys, args, error):
    recorded = _install_stub_vllm(monkeypatch)
    assert cli_main.main(["serve", "MODEL", "--agentinfer", "--agentinfer-strategy", "mori", *args]) == 2
    assert error in capsys.readouterr().err
    assert "namespace" not in recorded


@pytest.mark.skipif(find_spec("vllm") is None, reason="requires native vLLM serve argument normalization")
@pytest.mark.parametrize("from_yaml", [False, True])
def test_mori_rejects_explicit_conflicts_after_native_argument_normalization(monkeypatch, tmp_path, from_yaml):
    from vllm.engine.arg_utils import _compute_kwargs
    from vllm.platforms import current_platform

    argv = ["MODEL", "--agentinfer", "--agentinfer-strategy", "mori"]
    if from_yaml:
        config = tmp_path / "serve.yaml"
        config.write_text("enable-prompt-tokens-details: false\n", encoding="utf-8")
        argv.extend(["--config", str(config)])
    else:
        argv.append("--no-enable_prompt_tokens_details")
    # Building the native parser constructs DeviceConfig(auto) to collect CLI defaults.
    with monkeypatch.context() as patch:
        patch.setattr(current_platform, "device_type", "cpu")
        try:
            parser = serve_profile._import_make_arg_parser()(serve_profile._build_parser())
        finally:
            _compute_kwargs.cache_clear()
    serve_profile.add_agentinfer_arguments(parser)
    namespace, explicit = serve_profile.parse_args_with_explicit_keys(parser, argv)
    with pytest.raises(serve_profile.AgentInferServeError, match="remove --no-enable-prompt-tokens-details"):
        serve_profile.inject_profile(namespace, explicit)


@pytest.mark.skipif(find_spec("vllm") is None, reason="requires the native vLLM class resolver")
@pytest.mark.parametrize("async_flag", ["--async-scheduling", "--no-async-scheduling"])
def test_mori_profile_and_documented_worker_resolve_directly(async_flag: str) -> None:
    from vllm.config import KVTransferConfig
    from vllm.utils.import_utils import resolve_obj_by_qualname

    namespace, explicit = _parse(["MODEL", "--agentinfer", "--agentinfer-strategy", "mori", async_flag])
    namespace.kv_transfer_config = KVTransferConfig(kv_connector_extra_config={"cpu_bytes_to_use": 4096})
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
    _install_stub_vllm(monkeypatch)
    namespace, explicit = _parse(["MODEL", "--agentinfer", "--agentinfer-strategy", "mori"])
    namespace.additional_config = {
        "agentcache": {
            "mori": {"sglang_text_chat": text, "sglang_unseeded_chat": unseeded, "joint_flashinfer_sampling": joint}
        }
    }
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.additional_config["agentcache"]["mori_joint_flashinfer_sampling"] is joint
    assert namespace.agentinfer_mori_chat_mode == mode


@pytest.mark.parametrize("nested", [{}, {"joint_flashinfer_sampling": False, "max_prefill_tokens": 4096}])
def test_mori_preserves_explicit_runtime_settings(monkeypatch, nested):
    _install_stub_vllm(monkeypatch)
    agentcache = {
        "mori": {"sglang_unseeded_chat": True, **nested},
        "mori_joint_flashinfer_sampling": False,
        "mori_max_prefill_tokens": 4096,
    }
    namespace, explicit = _parse(
        [
            "MODEL",
            "--agentinfer",
            "--agentinfer-strategy",
            "mori",
            "--additional-config",
            json.dumps({"agentcache": agentcache}),
        ]
    )
    serve_profile.inject_profile(namespace, explicit)
    resolved = namespace.additional_config["agentcache"]
    assert resolved["mori_joint_flashinfer_sampling"] is False
    assert resolved["mori_max_prefill_tokens"] == 4096


@pytest.mark.parametrize("explicit_mori", [False, True])
def test_mori_response_framing_wraps_user_middlewares(monkeypatch, explicit_mori):
    _install_stub_vllm(monkeypatch)
    from agentinfer.agentcache.mori.serving import profile as mori_serve

    argv = ["MODEL", "--agentinfer", "--agentinfer-strategy", "mori", "--middleware", "example.GZip"]
    if explicit_mori:
        argv.extend(["--middleware", mori_serve.MIDDLEWARE])
    namespace, explicit = _parse(argv)
    serve_profile.inject_profile(namespace, explicit)
    assert namespace.middleware == ["example.GZip", mori_serve.MIDDLEWARE]


@pytest.mark.parametrize("last", ["example.GZip", "mori"])
def test_mori_rejects_explicit_middleware_ordering_conflicts(last):
    from agentinfer.agentcache.mori.serving import profile as mori_serve

    last = mori_serve.MIDDLEWARE if last == "mori" else last
    namespace, explicit = _parse(
        [
            "MODEL",
            "--agentinfer",
            "--agentinfer-strategy",
            "mori",
            "--middleware",
            mori_serve.MIDDLEWARE,
            "--middleware",
            last,
        ]
    )
    with pytest.raises(serve_profile.AgentInferServeError, match="must appear exactly once and last"):
        serve_profile.inject_profile(namespace, explicit)


@pytest.mark.parametrize(
    ("settings", "interval"),
    [
        ({}, 5),
        ({"interval_seconds": 2.5}, 2.5),
        ({"scheduler_interval": 7}, 7),
        ({"interval_seconds": 3, "scheduler_interval": 3.0}, 3),
    ],
)
def test_mori_cli_interval_reaches_timer(monkeypatch, settings, interval):
    from agentinfer.agentcache.mori.runtime import timer
    from agentinfer.agentcache.mori.runtime.controller import BackendObservation, MoriProgramAdmissionController

    _install_stub_vllm(monkeypatch)
    namespace, explicit = _parse(
        [
            "MODEL",
            "--agentinfer",
            "--agentinfer-strategy",
            "mori",
            "--additional-config",
            json.dumps({"agentcache": {"mori": settings}}),
        ]
    )
    serve_profile.inject_profile(namespace, explicit)
    agentcache = namespace.additional_config["agentcache"]
    assert agentcache["mori"] == {"interval_seconds": interval, "policy": "safe", "aging_threshold_s": None}
    cache = types.SimpleNamespace(observe_backend=lambda: BackendObservation(True, 128, 256))
    controller = MoriProgramAdmissionController.from_settings(cache, agentcache, "test")
    deadlines = []
    mori_timer = timer.MoriTimer(controller, lambda: None)
    monkeypatch.setattr(timer.time, "monotonic", lambda: 100)
    monkeypatch.setattr(mori_timer, "_arm", deadlines.append)
    mori_timer.start()
    assert deadlines == [100 + interval]


@pytest.mark.parametrize(
    ("agentcache", "error"),
    [
        ({"mori": {"policy": "unknown"}}, "policy must be"),
        ({"mori": {"aging_threshold_s": -1}}, "finite and non-negative"),
        ({"mori": {"policy": "mori", "aging_threshold_s": 60}}, "requires policy="),
        ({"mori": {"interval_seconds": 2, "scheduler_interval": 3}}, "must agree"),
        ({"mori": {"interval_seconds": 0}}, "interval_seconds must be positive and finite"),
        ({"mori": {"interval_seconds": 2, "scheduler_interval": True}}, "scheduler_interval must be positive"),
        ({"mori": {"max_prefill_tokens": True}}, "max_prefill_tokens must be a positive integer"),
        ({"mori": {"max_prefill_tokens": 4096}, "mori_max_prefill_tokens": 8192}, "max_prefill_tokens.*disagree"),
        (
            {"mori": {"joint_flashinfer_sampling": True}, "mori_joint_flashinfer_sampling": False},
            "joint_flashinfer_sampling.*disagree",
        ),
    ],
)
def test_mori_rejects_invalid_or_conflicting_strategy_parameters(agentcache, error):
    namespace, explicit = _parse(
        [
            "MODEL",
            "--agentinfer",
            "--agentinfer-strategy",
            "mori",
            "--additional-config",
            json.dumps({"agentcache": agentcache}),
        ]
    )
    with pytest.raises(serve_profile.AgentInferServeError, match=error):
        serve_profile.inject_profile(namespace, explicit)


def test_mori_cli_reports_runtime_setup_error(monkeypatch, capsys):
    from agentinfer.agentcache.mori.serving import profile as mori_serve

    recorded = _install_stub_vllm(monkeypatch)

    def unavailable_runtime():
        raise mori_serve.MoriServeError("Engine ABI unavailable")

    monkeypatch.setattr(mori_serve, "embedded_runtime", unavailable_runtime)
    assert cli_main.main(["serve", "MODEL", "--agentinfer", "--agentinfer-strategy", "mori"]) == 2
    assert "Engine ABI unavailable" in capsys.readouterr().err
    assert "namespace" not in recorded

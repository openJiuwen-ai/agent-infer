# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Grading policy checks without installing the harness or Docker SDK."""

import json
from unittest.mock import Mock

import pytest

from agentinfer.agentbench.benchkit.container_resources import ContainerResources
from agentinfer.agentbench.benchkit.evaluation import compare, harness_arch, runner
from agentinfer.agentbench.benchkit.evaluation.config import EvaluationConfig
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


@pytest.mark.parametrize("arch", ["arm64", "x86_64"])
def test_policy_for_both_architectures_and_original_unrestricted_command(arch):
    config = EvaluationConfig(arch=arch)
    original = runner._harness_prefix(config)
    shim = [str(config.harness_python), str(runner._HARNESS_ARCH_SHIM), arch]
    if arch == "x86_64":
        assert original == [str(config.harness_python), "-m", "swebench.harness.run_evaluation"]
    else:
        assert original == shim
    config.network_disabled = True
    assert json.loads(runner._harness_prefix(config)[-1]) == {
        "create": {"network_mode": "none"},
        "expect": {"NetworkMode": "none"},
    }
    config.network_disabled = False
    config.resources = ContainerResources(cpus=0.5)
    command = runner._harness_prefix(config)
    assert command[:-1] == [*shim, "--agentbench-docker-policy"]
    assert json.loads(command[-1]) == {
        "create": {"cpu_period": 100000, "cpu_quota": 50000},
        "expect": {"CpuPeriod": 100000, "CpuQuota": 50000},
    }


def test_grading_container_has_limits_before_the_harness_can_start_it(monkeypatch):
    options = ContainerResources(
        cpus=1, memory_mib=1024, cpuset_cpus="1,3", cpuset_mems="0", cgroup_parent="/bench", pids_limit=256
    ).docker_kwargs()
    options["network_mode"] = "none"
    host_config = {
        "CpuPeriod": 100000,
        "CpuQuota": 100000,
        "Memory": 2**30,
        "MemorySwap": 2**30,
        "CpusetCpus": "1,3",
        "CpusetMems": "0",
        "CgroupParent": "/bench",
        "PidsLimit": 256,
        "NetworkMode": "none",
    }
    container = Mock(attrs={"HostConfig": host_config})

    class Collection:
        def create(self, image, **kwargs):
            assert image == "test"
            assert kwargs == {"detach": True, **options}
            return container

    def run():
        assert Collection().create("test", detach=True) is container
        container.reload.assert_called_once()
        container.remove.assert_not_called()

    original = Collection.create
    monkeypatch.setattr(harness_arch, "_run_harness", run)
    harness_arch._run_with_policy(Collection, options, host_config)
    assert Collection.create is original


@pytest.mark.parametrize("skip", [True, False])
def test_missing_or_ignored_limit_fails_even_if_harness_reports_success(monkeypatch, skip):
    container = Mock(attrs={"HostConfig": {"Memory": 0}})

    class Collection:
        def create(self, **kwargs):
            return container

    def run():
        if not skip:
            with pytest.raises(RuntimeError, match="Memory"):
                Collection().create()
            container.remove.assert_called_once_with(force=True)

    monkeypatch.setattr(harness_arch, "_run_harness", run)
    with pytest.raises(RuntimeError, match="not verified"):
        harness_arch._run_with_policy(Collection, {"mem_limit": 2**30}, {"Memory": 2**30})


def test_grading_preserves_harness_errors_and_restores_the_sdk(monkeypatch):
    class Collection:
        def create(self):
            raise AssertionError("no container expected")

    original = Collection.create
    monkeypatch.setattr(harness_arch, "_run_harness", Mock(side_effect=RuntimeError("invalid dataset")))
    with pytest.raises(RuntimeError, match="invalid dataset"):
        harness_arch._run_with_policy(Collection, {"cpu_quota": 50000}, {"CpuQuota": 50000})
    assert Collection.create is original


def test_old_manifests_match_defaults_but_distinguish_generation_and_grading_limits(monkeypatch):
    old = {"agent": {"sandbox": "container", "container": {"arch": "arm64"}}}
    new = {"agent": {"sandbox": "container", "container": {"arch": "arm64", "resources": None}}}
    manifest = {"status": "completed", "errors": [], "dataset_sha256": "d", "harness": "h", "adapter_version": "1"}
    config = {"resources": None, "network_disabled": False}
    baseline = dict(manifest, generation=old, config={})
    candidate = dict(manifest, generation=new, config=config)
    summary = Mock(resolved_rate=1, counts=Mock(error=0))
    monkeypatch.setattr(compare, "load_evaluation", lambda m: (summary, m, {}))
    assert compare.compare_correctness(baseline, candidate)["status"] == "passed"
    config["network_disabled"] = True
    reasons = compare.compare_correctness(baseline, candidate)["reasons"]
    assert "evaluation configuration differs: network_disabled" in reasons
    config["resources"] = {"cpus": 1}
    new["agent"]["container"]["resources"] = {"cpus": 2}
    reasons = compare.compare_correctness(baseline, candidate)["reasons"]
    assert "evaluation configuration differs: resources" in reasons
    assert "incompatible or missing generation" in reasons


@pytest.mark.parametrize("explicit", [False, True])
def test_combined_run_inherits_missing_grading_limits(monkeypatch, tmp_path, explicit):
    from unittest.mock import AsyncMock

    from agentinfer.agentbench.benchkit import cli
    from agentinfer.agentbench.benchkit.config import AgentBenchConfig

    run_config = AgentBenchConfig.model_validate(
        {
            "agent": {
                "type": "dsh",
                "sandbox": "container",
                "container": {"resources": {"cpus": 1.0, "memory_mib": 512, "cgroup_parent": "/batch"}},
            },
            "backend": {"endpoint": "/v1/chat/completions"},
        }
    )
    grading = EvaluationConfig(resources=ContainerResources(cpus=0.5) if explicit else None)
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: run_config)
    monkeypatch.setattr(cli, "_evaluation_config", lambda *a: grading)
    monkeypatch.setattr("agentinfer.agentbench.benchkit.runner.run_benchmark", AsyncMock(return_value=tmp_path))
    evaluate = Mock(return_value=0)
    monkeypatch.setattr(cli, "_evaluate", evaluate)
    assert cli.main(["run", "--with-correctness"]) == 0
    effective = evaluate.call_args.args[1]
    assert effective.resources == ContainerResources(
        cpus=0.5 if explicit else 1.0, memory_mib=512, cgroup_parent="/batch"
    )
    assert run_config.agent.container.resources.cpus == 1


@pytest.mark.parametrize("limits", [None, ContainerResources(cpus=1)])
def test_standalone_evaluation_requires_explicit_limits_before_launch(monkeypatch, tmp_path, limits):
    resources = {"cpus": 1, "memory_mib": 512, "cpuset_cpus": None, "cgroup_parent": "/old"}
    prepared = {"generation": {"agent": {"sandbox": "container", "container": {"resources": resources}}}}
    monkeypatch.setattr(runner, "prepare_inputs", lambda run: prepared)
    with pytest.raises(ValueError, match="cgroup_parent.*memory_mib"):
        runner.evaluate(tmp_path, EvaluationConfig(resources=limits))
    assert not (tmp_path / "evaluations").exists()
    configured = EvaluationConfig(resources=ContainerResources(cpus=2, memory_mib=1024, cgroup_parent="/new"))
    runner._check_grading_limits(configured, prepared)
    assert configured.resources.cgroup_parent == "/new"

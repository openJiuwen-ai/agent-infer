# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Process-local adapters for the pinned SWE-bench 4.1.0 harness.

The official CLI has no image architecture or Docker resource flags. This
script runs with the harness Python, which need not have AgentInfer installed.
"""

import json
import runpy
import sys

_HOST_KEYS = {
    "cpu_period": "CpuPeriod",
    "cpu_quota": "CpuQuota",
    "cpuset_cpus": "CpusetCpus",
    "cpuset_mems": "CpusetMems",
    "mem_limit": "Memory",
    "memswap_limit": "MemorySwap",
    "pids_limit": "PidsLimit",
    "cgroup_parent": "CgroupParent",
    "network_mode": "NetworkMode",
}


def _run_harness() -> None:
    runpy.run_module("swebench.harness.run_evaluation", run_name="__main__")


def _run_with_policy(collection, options: dict) -> None:
    """Check the daemon's response before handing any container to the harness."""
    expected = {_HOST_KEYS[key]: value for key, value in options.items()}
    original = collection.create
    verified = []

    def create(*args, **kwargs):
        container = None
        try:
            container = original(*args, **{**kwargs, **options})
            container.reload()
            actual = container.attrs["HostConfig"]
            mismatches = [key for key, value in expected.items() if actual.get(key) != value]
            if mismatches:
                raise RuntimeError(f"grading container policy mismatch: {', '.join(mismatches)}")
        except Exception:
            verified.append(False)
            if container is not None:
                container.remove(force=True)
            raise
        verified.append(True)
        return container

    collection.create = create
    try:
        _run_harness()
    finally:
        collection.create = original
    # The harness can catch per-task creation errors and still return normally.
    # Leave propagating harness exceptions intact so the original diagnostic survives.
    if not verified or not all(verified):
        raise RuntimeError("grading container policy was not verified for every creation")


def main() -> None:
    from swebench.harness.test_spec.test_spec import make_test_spec

    arch, *args = sys.argv[1:]
    defaults = list(make_test_spec.__defaults__)
    defaults[-1] = arch
    make_test_spec.__defaults__ = tuple(defaults)
    if args[:1] == ["--agentbench-docker-policy"]:
        from docker.models.containers import ContainerCollection

        sys.argv = ["run_evaluation", *args[2:]]
        _run_with_policy(ContainerCollection, json.loads(args[1]))
    else:
        sys.argv = ["run_evaluation", *args]
        _run_harness()


if __name__ == "__main__":
    main()

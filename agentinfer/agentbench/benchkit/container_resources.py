# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Resource policy shared by Docker CLI work containers and Docker SDK graders."""

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PERIOD_US = 100_000


class ContainerResources(BaseModel):
    """Opt in to limits per container. An optional parent must be provisioned by the operator."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    cpus: float | None = Field(None, ge=0.01, le=1_000_000, allow_inf_nan=False)
    memory_mib: int | None = Field(None, ge=6, lt=2**43)
    cpuset_cpus: str | None = None
    cpuset_mems: str | None = None
    pids_limit: int | None = Field(None, ge=1, lt=2**31)
    cgroup_parent: str | None = Field(None, max_length=255)

    @field_validator("cpuset_cpus", "cpuset_mems")
    @classmethod
    def validate_set(cls, value: str | None) -> str | None:
        if value is None:
            return value
        for part in value.split(","):
            if not re.fullmatch(r"[0-9]{1,9}(?:-[0-9]{1,9})?", part):
                raise ValueError("expected a comma-separated list of CPU or NUMA IDs or ranges")
            first, _, last = part.partition("-")
            if last and int(last) < int(first):
                raise ValueError("descending resource range")
        return value

    @field_validator("cgroup_parent")
    @classmethod
    def validate_parent(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(
            r"/?[a-zA-Z0-9_][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*", value
        ):
            raise ValueError("invalid cgroup parent")
        return value

    @model_validator(mode="after")
    def require_limit(self) -> "ContainerResources":
        if not self.docker_kwargs():
            raise ValueError("specify a resource limit or omit resources")
        return self

    def docker_kwargs(self) -> dict[str, int | str]:
        opts: dict[str, int | str] = {}
        if self.cpus is not None:
            opts.update(cpu_period=_PERIOD_US, cpu_quota=round(self.cpus * _PERIOD_US))
        if self.memory_mib is not None:
            # Docker interprets memory-swap as the sum of RAM and swap.
            limit = self.memory_mib * 1024**2
            opts.update(mem_limit=limit, memswap_limit=limit)
        for key in ("cpuset_cpus", "cpuset_mems", "pids_limit", "cgroup_parent"):
            if (value := getattr(self, key)) is not None:
                opts[key] = value
        return opts

    def host_config(self) -> dict[str, int | str]:
        aliases = {"mem_limit": "Memory", "memswap_limit": "MemorySwap"}
        return {aliases.get(k, k.title().replace("_", "")): value for k, value in self.docker_kwargs().items()}

    def docker_args(self) -> list[str]:
        aliases = {"mem_limit": "memory", "memswap_limit": "memory-swap"}
        args = []
        for key, value in self.docker_kwargs().items():
            args.extend(["--" + aliases.get(key, key.replace("_", "-")), str(value)])
        return args

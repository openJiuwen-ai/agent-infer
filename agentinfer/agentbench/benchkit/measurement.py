# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Measure the first tasks admitted to a concurrent benchmark."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice

from .common import utc_now
from .dataset import Task

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MeasurementSummary:
    first_tasks: int
    started_at: str | None
    cutoff_at: str | None
    duration_seconds: float | None


@dataclass
class Admission:
    start_order: int
    measured: bool
    admitted_at: str
    ended_at: str | None = None


@dataclass
class TaskMeasurement:
    limit: int
    on_cutoff: Callable[[], Awaitable[None]] | None = None
    admissions: dict[str, Admission] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list, init=False)
    started_at: str | None = None
    cutoff_at: str | None = None
    duration_seconds: float | None = None

    def summary(self) -> MeasurementSummary:
        return MeasurementSummary(self.limit, self.started_at, self.cutoff_at, self.duration_seconds)

    def includes(self, instance_id: str) -> bool:
        entry = self.admissions.get(instance_id)
        return entry is not None and entry.measured

    async def run(
        self,
        tasks: Sequence[Task],
        concurrency: int,
        execute: Callable[[Task, int], Awaitable[None]],
        cancel_setup: Callable[[], None] | None = None,
    ) -> None:
        remaining = iter(enumerate(tasks))
        active: set[asyncio.Task[None]] = set()
        finished = 0
        started = 0.0

        async def run_one(position: int, task: Task) -> None:
            nonlocal finished, started
            # A previously scheduled coroutine may first run after the cutoff.
            if self.cutoff_at is not None:
                return
            order = len(self.admissions) + 1
            entry = Admission(order, order <= self.limit, utc_now().isoformat())
            self.admissions[task.instance_id] = entry
            if order == 1:
                self.started_at = entry.admitted_at
                started = time.monotonic()
            try:
                await execute(task, position)
            except Exception as exc:
                if entry.measured:
                    raise
                warning = f"Refill {task.instance_id}: {type(exc).__name__}: {exc}"
                self.warnings.append(warning)
                logger.warning("%s", warning)
            finally:
                entry.ended_at = utc_now().isoformat()
            if entry.measured:
                finished += 1
                if finished == self.limit:
                    self.cutoff_at = entry.ended_at
                    self.duration_seconds = time.monotonic() - started

        async def publish() -> None:
            if self.on_cutoff is not None:
                try:
                    await self.on_cutoff()
                except Exception as exc:
                    # The finalizer retries from the closed trace if the early snapshot failed.
                    self.warnings.append(f"Cutoff snapshot: {type(exc).__name__}: {exc}")

        try:
            while self.cutoff_at is None:
                for position, task in islice(remaining, concurrency - len(active)):
                    active.add(asyncio.create_task(run_one(position, task)))
                if not active:
                    break
                done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                for job in done:
                    job.result()
                active.difference_update(done)
        finally:
            # Terminate workspace processes as well as their asyncio wrappers.
            for job in active:
                job.cancel()
            pending: list[Awaitable[None]] = list(active)
            if self.cutoff_at is not None and self.on_cutoff is not None:
                pending.append(publish())
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="workspace-stop") as cleanup:
                if active and cancel_setup is not None:
                    # Workspace preparation can occupy every default executor worker.
                    pending.append(asyncio.get_running_loop().run_in_executor(cleanup, cancel_setup))
                # A run deadline can expire during Harbor teardown. Join the original
                # cleanup even if the caller cancels again.
                drain = asyncio.gather(*pending, return_exceptions=True)
                cancelled = None
                while not drain.done():
                    try:
                        await asyncio.shield(drain)
                    except asyncio.CancelledError as exc:
                        cancelled = exc
                outcomes = drain.result()
            if cancelled is not None:
                raise cancelled
        for outcome in outcomes:
            if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                raise outcome

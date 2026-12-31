# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run the pinned official harness and finalize an independent evaluation."""

import json
import os
import platform
import signal
import subprocess
import time
import uuid
from contextlib import suppress
from pathlib import Path

from ..artifacts.correctness import EvaluationSummary
from ..collectors.correctness import collect_swebench_reports
from ..common import atomic_write_json, utc_now
from ..metrics.correctness import correctness_metrics
from .config import EvaluationConfig
from .inputs import container_image_arch, digest, freeze_inputs, json_digest, prepare_inputs, read_object

_PROBE = """
import hashlib, importlib.metadata as m, json, pathlib, platform, sys
# Check version before importing any version-specific harness module.
version = m.version('swebench')
if version != sys.argv[2]:
    sys.exit(f'expected SWE-bench {sys.argv[2]}, got {version}')
import swebench
from swebench.harness.test_spec.test_spec import make_test_spec
root = pathlib.Path(swebench.__file__).parent
h = hashlib.sha256()
for p in sorted(root.rglob('*.py')):
    h.update(str(p.relative_to(root)).encode())
    h.update(p.read_bytes())
rows = json.loads(pathlib.Path(sys.argv[1]).read_bytes())
print(json.dumps({
    'version': version, 'source_sha256': h.hexdigest(),
    'python': platform.python_version(),
    'packages': {d.metadata['Name']: d.version for d in m.distributions()},
    'images': {r['instance_id']: make_test_spec(r, namespace='swebench', arch=sys.argv[3]).instance_image_key
               for r in rows}
}))
"""

_HARNESS_ARCH_SHIM = Path(__file__).with_name("harness_arch.py")


def _resolve_arch(config: EvaluationConfig) -> str:
    if config.arch:
        return config.arch
    return "arm64" if platform.machine().lower() in {"aarch64", "arm64"} else "x86_64"


def _harness_prefix(config: EvaluationConfig) -> list[str]:
    arch = _resolve_arch(config)
    options = config.resources.docker_kwargs() if config.resources is not None else {}
    expected = config.resources.host_config() if config.resources is not None else {}
    if config.network_disabled:
        options["network_mode"] = "none"
        expected["NetworkMode"] = "none"
    python = str(config.harness_python)
    if arch == "x86_64" and not options:
        return [python, "-m", "swebench.harness.run_evaluation"]
    prefix = [python, str(_HARNESS_ARCH_SHIM), arch]
    if options:
        payload = json.dumps({"create": options, "expect": expected}, sort_keys=True)
        prefix.extend(["--agentbench-docker-policy", payload])
    return prefix


def _check_grading_limits(config: EvaluationConfig, prepared: dict) -> None:
    """Fail closed on a standalone grade without importing placement from an artifact."""
    agent = (prepared.get("generation") or {}).get("agent") or {}
    if agent.get("sandbox") != "container":
        return
    recorded = (agent.get("container") or {}).get("resources")
    if recorded is None:
        return
    if not isinstance(recorded, dict):
        raise ValueError("invalid recorded container resources")
    provided = config.resources.model_dump(exclude_none=True) if config.resources else {}
    missing = sorted(key for key, value in recorded.items() if value is not None and key not in provided)
    if missing:
        raise ValueError(f"set evaluation resources for the recorded limits: {', '.join(missing)}")


def _recorded_arch(run: Path, prepared: dict) -> str | None:
    """Return the architecture recorded for the exact instances being graded."""

    generation = prepared.get("generation") or {}
    agent = generation.get("agent") if isinstance(generation, dict) else None
    if not isinstance(agent, dict) or agent.get("sandbox") != "container":
        # A local run carries no instance image and keeps the historical
        # x86_64 harness default.
        return None
    instance_ids = [str(value) for value in prepared.get("instance_ids") or []]
    if not instance_ids:
        raise ValueError("container run has no instance IDs; set evaluation.arch explicitly")
    generation_arch = None
    container = agent.get("container")
    if isinstance(container, dict) and container.get("arch") in ("arm64", "x86_64"):
        generation_arch = container["arch"]
    plan_arches: dict[str, set[str]] = {}
    try:
        document = json.loads((run / "evidence" / "swebench-images.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        document = {}
    for plan in document.get("plans") or []:
        if not isinstance(plan, dict):
            continue
        iid = plan.get("instance_id")
        arch = plan.get("arch") or plan.get("requested_arch")
        if iid in instance_ids and arch in ("arm64", "x86_64"):
            plan_arches.setdefault(str(iid), set()).add(arch)
    found: dict[str, set[str]] = {}
    for iid in instance_ids:
        values: set[str] = set(plan_arches.get(iid, set()))
        if generation_arch:
            values.add(generation_arch)
        path = run / "tasks" / iid / "container.json"
        if path.is_file():
            receipt = read_object(path)
            if "image" in receipt:
                values.add(container_image_arch(iid, receipt["image"]))
            if receipt.get("arch") in ("arm64", "x86_64"):
                values.add(receipt["arch"])
        if not values:
            raise ValueError(f"container architecture evidence is missing for {iid}; set evaluation.arch explicitly")
        found[iid] = values
    architectures = set().union(*found.values())
    if len(architectures) > 1:
        raise ValueError("container architecture evidence conflicts; set evaluation.arch explicitly")
    return architectures.pop()


def _effective_arch(run: Path, config: EvaluationConfig, prepared: dict) -> str:
    """Resolve the grading arch once for image probing and harness launch."""

    if config.arch:
        return config.arch
    recorded = _recorded_arch(run, prepared)
    if recorded is not None:
        return recorded
    # Historical local manifests carry no generation arch. The official
    # SWE-bench 4.1.0 harness defaults to x86_64 when --arch is omitted, so a
    # re-evaluation must keep that default even on an arm64 host.
    return "x86_64"


def harness_identity(config: EvaluationConfig, dataset: Path, timeout: float) -> dict:
    result = subprocess.run(
        [
            str(config.harness_python),
            "-c",
            _PROBE,
            str(dataset),
            config.expected_harness_version,
            _resolve_arch(config),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode:
        raise ValueError(f"harness preflight failed: {result.stderr[-2000:]}")
    return json.loads(result.stdout)


def image_identities(images: dict[str, str], timeout: float) -> dict:
    """Inspect unique image names in one bounded call and map them to task IDs.

    Docker may return JSON for available images with a nonzero exit code when
    other images are missing. Preserve that evidence and mark only missing names
    unavailable; never assign results by position after a partial response.
    """
    if not images:
        return {}
    probe = subprocess.run(
        ["docker", "image", "inspect", *dict.fromkeys(images.values())],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    items = json.loads(probe.stdout) if probe.stdout.strip() else []
    if not isinstance(items, list) or (not items and probe.returncode == 0):
        raise ValueError("docker image inspect returned no image identity list")
    by_name = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("Id"), str):
            raise ValueError("docker image inspect returned an invalid image identity")
        for name in [item["Id"], *(item.get("RepoTags") or []), *(item.get("RepoDigests") or [])]:
            by_name[name] = item
    result = {}
    for iid, name in images.items():
        item = by_name.get(name)
        result[iid] = (
            {"name": name, "id": None}
            if item is None
            else {
                "name": name,
                "id": item["Id"],
                "digests": item.get("RepoDigests") or [],
            }
        )
    return result


def run_harness(command: list[str], output: Path, timeout: float, cleanup_timeout: int) -> int:
    """Bound the process tree, retaining logs even if the parent is interrupted."""
    with (output / "harness.stdout.log").open("wb") as stdout, (output / "harness.stderr.log").open("wb") as stderr:
        process = subprocess.Popen(command, cwd=output / "raw", stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            try:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=cleanup_timeout)
            finally:
                # The parent can exit before descendants that ignore SIGTERM.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise


def cleanup_containers(run_id: str, timeout: int) -> list[str]:
    """Only remove containers ending in this unique harness run ID."""
    deadline = time.monotonic() + timeout
    result = subprocess.run(
        ["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=timeout, check=True
    )
    names = [
        name for name in result.stdout.splitlines() if name.startswith("sweb.eval.") and name.endswith("." + run_id)
    ]
    if not names:
        return []
    result = subprocess.run(
        ["docker", "rm", "-f", *names],
        capture_output=True,
        text=True,
        timeout=max(0.1, deadline - time.monotonic()),
    )
    return [f"{result.args}: exit {result.returncode}: {result.stderr.strip()}"] if result.returncode else []


def evaluate(run: Path, config: EvaluationConfig, output_dir: Path | None = None) -> tuple[Path, int]:
    run = run.resolve()
    prepared = prepare_inputs(run)
    _check_grading_limits(config, prepared)
    # A standalone evaluate must grade with the architecture the run was
    # generated on; only an explicit evaluation config overrides it.
    config = config.model_copy(update={"arch": _effective_arch(run, config, prepared)})
    evaluation_id = "eval-" + uuid.uuid4().hex
    output = (output_dir or run / "evaluations" / evaluation_id).absolute()
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    hashes = freeze_inputs(output, prepared)
    manifest = {
        "schema_version": "1",
        "adapter_version": "1",
        "evaluation_id": evaluation_id,
        "source_run_id": prepared["source_run_id"],
        "status": "preparing",
        "created_at": utc_now().isoformat(),
        "finished_at": None,
        "source_hashes": prepared["source_hashes"],
        "input_hashes": hashes,
        "instance_ids": prepared["instance_ids"],
        "dataset_source": prepared["dataset_source"],
        "dataset_sha256": json_digest(sorted(prepared["dataset"], key=lambda row: row["instance_id"])),
        "generation": prepared["generation"],
        "config": config.model_dump(mode="json"),
        "harness": None,
        "images": {},
        "command": [],
        "returncode": None,
        "errors": [],
    }
    manifest_path = output / "evaluation_manifest.json"
    atomic_write_json(manifest_path, manifest)
    started = time.monotonic()
    launched = False
    interrupted = False
    has_patches = any(p["model_patch"] for p in prepared["predictions"])
    try:
        manifest["harness"] = harness_identity(config, output / "inputs/dataset.json", config.overall_timeout_seconds)
        if has_patches:
            command = [
                *_harness_prefix(config),
                "--dataset_name",
                str(output / "inputs/dataset.json"),
                "--split",
                "test",
                "--predictions_path",
                str(output / "inputs/predictions.jsonl"),
                "--instance_ids",
                *[p["instance_id"] for p in prepared["predictions"]],
                "--max_workers",
                str(config.max_workers),
                "--cache_level",
                "instance",
                "--timeout",
                str(config.timeout_seconds),
                "--run_id",
                evaluation_id,
            ]
            manifest.update(command=command, status="running")
            atomic_write_json(manifest_path, manifest)
            launched = True
            remaining = max(0.1, config.overall_timeout_seconds - (time.monotonic() - started))
            manifest["returncode"] = run_harness(command, output, remaining, config.cleanup_timeout_seconds)
            if manifest["returncode"] != 0:
                manifest["errors"].append(f"harness exited with {manifest['returncode']}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        manifest["errors"].append(f"{type(exc).__name__}: {exc}")
    except KeyboardInterrupt:
        interrupted = True
        manifest["errors"].append("evaluation interrupted")
    finally:
        if launched:
            try:
                manifest["errors"].extend(cleanup_containers(evaluation_id, config.cleanup_timeout_seconds))
            except (OSError, subprocess.SubprocessError) as exc:
                manifest["errors"].append(f"container cleanup failed: {exc}")
        if manifest["harness"] and has_patches:
            try:
                manifest["images"] = image_identities(manifest["harness"]["images"], config.cleanup_timeout_seconds)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                manifest["errors"].append(f"image capture failed: {exc}")

    model = prepared["generation"]["backend"]["model"]
    results = collect_swebench_reports(output, evaluation_id, model, prepared["tasks"])
    summary = EvaluationSummary(
        source_run_id=prepared["source_run_id"],
        evaluation_id=evaluation_id,
        **correctness_metrics(results, prepared["instance_ids"]),
    )
    # Raw evidence and normalized results are bound by the final manifest.
    temporary = output / "task_results.tmp"
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    temporary.replace(output / "task_results.jsonl")
    atomic_write_json(output / "correctness.json", summary.model_dump())
    manifest["output_hashes"] = {
        str(path.relative_to(output)): digest(path.read_bytes())
        for path in sorted(output.rglob("*"))
        if path.is_file()
        and (
            path.is_relative_to(output / "raw")
            or path.name in {"correctness.json", "task_results.jsonl", "harness.stdout.log", "harness.stderr.log"}
        )
    }
    manifest["finished_at"] = utc_now().isoformat()
    manifest["status"] = "failed" if summary.counts.error or manifest["errors"] else "completed"
    atomic_write_json(manifest_path, manifest)
    return output, 130 if interrupted else int(manifest["status"] != "completed")

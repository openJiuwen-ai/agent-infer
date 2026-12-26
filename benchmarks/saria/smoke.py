# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run six synthetic prompts against a private vLLM server and verify cuFile transfers."""

import argparse
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

import httpx

CONFIGS = Path(__file__).resolve().parent / "configs"
MIB = 1 << 20
TP = 2
BLOCK_MIB = 6  # 64 tokens of Qwen3-Coder-30B-A3B, all TP ranks combined


class Step(NamedTuple):
    name: str
    prompt: list[int]
    host_read: int
    disk_read: int
    host_write: int
    disk_write: int
    promoted: int = 0


def steps(mode: str) -> list[Step]:
    rng = random.Random(184385)
    a, b, c = [[rng.randrange(500, 10000) for _ in range(n * 64 + 1)] for n in (128, 128, 96)]
    fd = mode in ("fd", "fd_phase2", "fd_dram", "fd_dram_early")
    return [
        Step("cold", a, 0, 0, 128, 128 if fd else 0),
        Step("evict", b, 0, 0, 128, 128 if fd else 0),
        Step("return", a, 0, 128, 51, 0, 51) if fd else Step("return", a, 0, 0, 128, 128),
        Step("partial", c, 0, 0, 96, 96 if fd else 0),
        Step("mixed", a, 32, 96, 19, 0, 19),
        Step("promoted", a, 51, 77, 0, 0),
    ]


def smoke_config(mode: str, root: Path) -> dict:
    config = json.loads((CONFIGS / f"{mode}.json").read_text())
    config["kv_connector_extra_config"].update(
        root_dir=str(root), cpu_bytes_to_use=128 * BLOCK_MIB * MIB, ssd_bytes_to_use=4 << 30
    )
    return config


@contextmanager
def serve(model: str, mode: str, work: Path, socket: Path):
    # Expose the cache reset endpoint only on a private Unix socket.
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model,
        "--uds",
        str(socket),
        "--served-model-name",
        "saria-smoke",
        "--tensor-parallel-size",
        str(TP),
        "--kv-cache-memory-bytes",
        str(12 << 30),
        "--block-size",
        "64",
        "--max-model-len",
        "118784",
        "--max-num-seqs",
        "64",
        "--max-num-batched-tokens",
        "8192",
        "--async-scheduling",
        "--enable-prefix-caching",
        "--prefix-caching-hash-algo",
        "sha256",
        "--no-enable-extensible-kv-cache",
        "--enable-request-id-headers",
        "--enable-prompt-tokens-details",
        "--shutdown-timeout",
        "20",
        "--kv-transfer-config",
        json.dumps(smoke_config(mode, work / "ssd")),
    ]
    env = os.environ | {"SARIA_TRACE_DIR": str(work), "VLLM_SERVER_DEV_MODE": "1"}
    if "CUFILE_ENV_PATH_JSON" not in env:
        settings = {
            "properties": {"allow_compat_mode": False, "force_compat_mode": False, "use_pci_p2pdma": True},
            "block": {"nvme": {"use_pci_p2pdma": True}},
            "profile": {"cufile_stats": 3},
            "logging": {"dir": str(work)},
        }
        path = work / "cufile.json"
        path.write_text(json.dumps(settings))
        env["CUFILE_ENV_PATH_JSON"] = str(path)
    server = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        transport = httpx.HTTPTransport(uds=str(socket))
        with httpx.Client(transport=transport, base_url="http://localhost", timeout=240) as client:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited during startup (code {server.returncode})")
                with suppress(httpx.TransportError):
                    if client.get("/health", timeout=2).is_success:
                        break
                time.sleep(1)
            else:
                raise TimeoutError("vLLM did not become ready")
            yield client
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGKILL)
            server.wait()


def events(work: Path, request_id: str = ""):
    for path in work.glob("saria-*.jsonl"):
        with path.open() as stream:
            for line in stream:
                if line.endswith("\n") and request_id in line:
                    yield json.loads(line)


def complete(client: httpx.Client, step: Step, request_id: str) -> int:
    payload = {
        "model": "saria-smoke",
        "prompt": step.prompt,
        "max_tokens": 1,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    response = client.post("/v1/completions", json=payload, headers={"X-Request-Id": request_id})
    response.raise_for_status()
    if not response.text.rstrip().endswith("data: [DONE]"):
        raise RuntimeError(f"{step.name}: incomplete SSE stream")
    chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    tokens = [t for chunk in chunks for choice in chunk["choices"] for t in (choice.get("token_ids") or [])]
    usage = next(chunk["usage"] for chunk in chunks if chunk.get("usage"))
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if len(tokens) != 1 or cached != 64 * (step.host_read + step.disk_read):
        raise RuntimeError(f"{step.name}: unexpected token count or cache hit: {tokens}, {usage}")
    return tokens[0]


def reset_hbm(client: httpx.Client) -> None:
    # A successful reset only confirms that vLLM released its prefix blocks.
    for _ in range(120):
        response = client.post("/reset_prefix_cache", params={"reset_external": "false"})
        response.raise_for_status()
        if response.json()["success"]:
            return
        time.sleep(0.25)
    raise TimeoutError("vLLM still holds HBM blocks after the request")


def wait_for_stores(work: Path, request_id: str, step: Step) -> list[dict]:
    # [DONE] can precede the scheduler's acknowledgement of asynchronous GDS writes.
    # Wait for the actual completion events before resetting HBM or sampling cuFile.
    deadline = time.monotonic() + 60
    while True:
        records = list(events(work, request_id))
        if any(not row.get("success", True) or row.get("no_slot") or row.get("no_disk") for row in records):
            return records  # check_events reports the failed allocation or transfer
        stores = [row for row in records if row["event"] == "store_complete"]
        host = sum(row["host"] for row in stores)
        disk = sum(row["disk"] for row in stores)
        if host >= step.host_write and disk >= step.disk_write:
            return records
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"{step.name}: completed DRAM/SSD stores {(host, disk)}, expected {(step.host_write, step.disk_write)}"
            )
        time.sleep(0.05)


def check_events(step: Step, records: list[dict]) -> None:
    for row in records:
        if not row.get("success", True) or row.get("no_slot") or row.get("no_disk"):
            raise RuntimeError(f"{step.name}: transfer or allocation failed: {row}")
        if row.get("promoted") and row["computed"] < row["prompt"]:
            raise RuntimeError(f"{step.name}: premature promotion")

    def total(event: str, field: str) -> int:
        return sum(row[field] for row in records if row["event"] == event)

    for event, expected in (
        ("load_plan", (step.host_read, step.disk_read)),
        ("store_plan", (step.host_write, step.disk_write)),
        ("store_complete", (step.host_write, step.disk_write)),
    ):
        actual = (total(event, "host"), total(event, "disk"))
        if actual != expected:
            raise RuntimeError(f"{step.name}: {event} expected {expected}, got {actual}")
    host_bytes = total("host_read", "nbytes")
    if total("store_plan", "promoted") != step.promoted or host_bytes != step.host_read * BLOCK_MIB * MIB:
        raise RuntimeError(f"{step.name}: unexpected promotion count or DRAM read size")


def parse_stats(output: str) -> dict[str, Counter[str]]:
    counters: dict[str, Counter[str]] = {"read": Counter(), "write": Counter()}
    for line in output.splitlines():
        if not line.startswith("GPU ") or " Read: " not in line:
            continue
        read, write = line.split(" Read: ", 1)[1].split(" Write: ", 1)
        for direction, values in (("read", read), ("write", write.split(" BufRegister:")[0])):
            fields = re.findall(r"\b(n|pcie p2pdma|nvfs|posix|err|MiB)=(\d+)", values)
            if len(fields) != 6:
                raise RuntimeError(f"Unsupported gds_stats format: {line}")
            counters[direction].update({name: int(value) for name, value in fields})
    if not counters["read"]:
        raise RuntimeError("No per-GPU cuFile counters. Enable profile.cufile_stats=3.")
    return counters


def snapshot(tool: str, pids: set[int]) -> dict:
    result = {}
    for pid in pids:
        stats = subprocess.run(
            [tool, "-p", str(pid), "-l", "3"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
            check=True,
        )
        result[pid] = parse_stats(stats.stdout)
    return result


def check_direct(step: Step, before: dict, after: dict, dram_write: bool = False) -> None:
    if not before or before.keys() != after.keys():
        raise RuntimeError(f"{step.name}: missing cuFile worker counters")
    for pid, current in after.items():
        for direction, blocks in (("read", step.disk_read), ("write", 0 if dram_write else step.disk_write)):
            delta = current[direction].copy()
            delta.subtract(before[pid][direction])
            if (
                delta["err"]
                or delta["posix"]
                or delta["MiB"] != blocks * BLOCK_MIB // TP
                or delta["n"] != delta["pcie p2pdma"] + delta["nvfs"]
                or bool(blocks) != (delta["n"] > 0)
            ):
                raise RuntimeError(f"{step.name}: unexpected cuFile {direction} on worker {pid}: {delta}")


def run(client: httpx.Client, work: Path, mode: str, tool: str) -> None:
    pids = {e["pid"] for e in events(work) if e["event"] == "worker_ready"}
    if len(pids) != TP or not any(e["event"] == "capacity" and e["dram"] == 128 for e in events(work)):
        raise RuntimeError("Expected two TP workers and 128 DRAM slots. Check the model and KV layout.")
    previous = snapshot(tool, pids)
    reference = None
    for step in steps(mode):
        rid = str(uuid4())
        token = complete(client, step, rid)
        if step.name == "cold":
            reference = token
        if step.name in ("return", "mixed", "promoted") and token != reference:
            raise RuntimeError(f"{step.name}: first token changed from {reference} to {token}")
        check_events(step, wait_for_stores(work, rid, step))
        reset_hbm(client)
        current = snapshot(tool, pids)
        check_direct(step, previous, current, dram_write=mode in ("fd_dram", "fd_dram_early"))
        previous = current
        print(
            f"PASS {step.name}: DRAM read {step.host_read} blocks, promoted {step.promoted}, "
            f"cuFile read {step.disk_read * BLOCK_MIB} MiB, "
            f"{'DRAM' if mode in ('fd_dram', 'fd_dram_early') else 'cuFile'} write {step.disk_write * BLOCK_MIB} MiB",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Qwen3-Coder-30B-A3B-Instruct-FP8 name or local model path")
    parser.add_argument("--mode", choices=("saria", "fd", "fd_phase2", "fd_dram", "fd_dram_early"), default="saria")
    parser.add_argument("--ssd-dir", type=Path, required=True, help="Parent directory on a GDS-capable filesystem")
    parser.add_argument("--gds-stats", default="gds_stats", help="NVIDIA gds_stats executable")
    args = parser.parse_args()
    tool = shutil.which(args.gds_stats)
    if not tool:
        parser.error("gds_stats missing. Add it to PATH or pass --gds-stats.")
    args.ssd_dir.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=args.ssd_dir.resolve(), prefix="saria-smoke-") as work,
        tempfile.TemporaryDirectory(prefix="saria-api-") as rpc,
        serve(args.model, args.mode, Path(work), Path(rpc) / "server.sock") as client,
    ):
        run(client, Path(work), args.mode, tool)


if __name__ == "__main__":
    main()

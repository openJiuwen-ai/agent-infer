# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Run the SARIA GPU checks on an explicitly configured NVMe GDS mount."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="L20", num_cards=2, ci="nightly")
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def ssd_dir():
    root = os.getenv("SARIA_GDS_SSD_DIR")
    if not root:
        pytest.skip("Set SARIA_GDS_SSD_DIR to a GDS-capable scratch directory")
    pytest.importorskip("vllm", minversion="0.35.0")
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip("SARIA TP2 requires two GPUs")
    check = shutil.which("gdscheck")
    if not check:
        pytest.skip("gdscheck is not on PATH")
    info = subprocess.run([check, "-p"], check=True, capture_output=True, text=True, timeout=60)
    if not re.search(r"^\s*NVMe(?: P2PDMA)?\s*:\s*Supported\b", info.stdout, re.MULTILINE):
        pytest.skip("gdscheck reports no NVMe GDS support")
    # vLLM's direct-path probe must succeed on the actual directory. Never
    # turn a failed transfer, bad counter or byte mismatch into a skip.
    return str(Path(root).resolve(strict=True))


@pytest.mark.parametrize("option", ["--split", "--dram-write", "--expedited"])
def test_bytecheck(ssd_dir, option):
    subprocess.run(
        [sys.executable, "-m", "benchmarks.saria.bytecheck", option, "--ssd-dir", ssd_dir],
        cwd=ROOT,
        check=True,
        timeout=300,
    )


@pytest.mark.parametrize("mode", ["fd_phase2", "fd_dram", "fd_dram_early"])
def test_two_rank_smoke(ssd_dir, mode):
    model = os.getenv("SARIA_GDS_MODEL")
    if not model or not shutil.which("gds_stats"):
        pytest.skip("Set SARIA_GDS_MODEL and add gds_stats to PATH for the two-rank smoke test")
    subprocess.run(
        [sys.executable, "-m", "benchmarks.saria.smoke", "--mode", mode, "--model", model, "--ssd-dir", ssd_dir],
        cwd=ROOT,
        check=True,
    )

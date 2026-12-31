# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Exercise Ready and Nightly job selection through the bootstrap's upload commands."""

from __future__ import annotations

import importlib.util
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.e2e.helpers.case_loader import load_case_group
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")
ROOT = Path(__file__).resolve().parents[2]
BUILDKITE = ROOT / ".buildkite"
FUNCTION = "function-agentbench"
SWE = "ready-accuracy-jiuwenswarm"
TERMINAL = "ready-accuracy-terminalbench-jiuwenswarm"
TWO_GPU = {FUNCTION, SWE, TERMINAL}
BASELINE = "nightly-accuracy-baseline"
AGENTINFER = "nightly-accuracy-agentinfer"
NIGHTLY_JOBS = {BASELINE, AGENTINFER}
ALL_ACCURACY = {SWE, TERMINAL} | NIGHTLY_JOBS
ALL_TWO_GPU = TWO_GPU | NIGHTLY_JOBS
ONE_GPU = {"smoke: agentinfer serve", "mori-tests"}
PR_ENV = {"BUILDKITE_PULL_REQUEST": "7", "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "main"}


@pytest.fixture
def uploader():
    spec = importlib.util.spec_from_file_location("upload_pipeline", BUILDKITE / "upload_pipeline.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job_id(step):
    return step.get("key") or step["label"]


def leaf_steps(steps):
    for step in steps:
        if isinstance(step, dict):
            if "steps" in step:
                yield from leaf_steps(step["steps"])
            else:
                yield step


@pytest.fixture
def upload(monkeypatch, uploader):
    monkeypatch.setattr(uploader, "_checkout_base", lambda *args: "a" * 40)
    bootstrap = yaml.safe_load((BUILDKITE / "pipeline.yml").read_text(encoding="utf-8"))
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("BUILDKITE_JOB_ID", "test-job")
    monkeypatch.setenv("BUILDKITE_SOURCE", "webhook")
    monkeypatch.delenv("NIGHTLY", raising=False)
    for name, value in PR_ENV.items():
        monkeypatch.setenv(name, value)

    def invoke(labels, changed_files, *, added=(), expect_diff=True, cpu=False, ready_base=None):
        keys = []
        if cpu:
            keys.append("upload-cpu-pipeline")
        else:
            if "ready" in labels.split(","):
                keys.append("upload-ready-pipeline")
            if "nightly-test" in labels.split(",") or not labels:
                keys.append("upload-nightly-pipeline")
        monkeypatch.setenv("BUILDKITE_PULL_REQUEST_LABELS", labels)
        git_calls = []
        uploads = []

        def git(command, **kwargs):
            assert command[1] != "fetch"
            git_calls.append(command[1])
            if changed_files is None:
                raise subprocess.CalledProcessError(1, command)
            if command[1] == "show":
                assert command[2] == "abc123:.buildkite/test-ready.yml"
                if ready_base is None:
                    raise subprocess.CalledProcessError(1, command)
                return ready_base
            if command[1] == "diff":
                assert "--name-status" in command and "--no-renames" in command
                return b"".join((b"A\0" if path in added else b"M\0") + path.encode() + b"\0" for path in changed_files)
            return b"abc123\n"

        def run(command, *, input, text, check):
            assert command == ["buildkite-agent", "pipeline", "upload"]
            assert text and check
            assert "source_file_dependencies" not in input and "mirror_hardwares" not in input
            uploads.append(yaml.safe_load(input))

        monkeypatch.setattr(uploader.subprocess, "check_output", git)
        monkeypatch.setattr(uploader.subprocess, "run", run)
        for key in keys:
            step = next(step for step in bootstrap["steps"] if step.get("key") == key)
            python, script, *args = shlex.split(step["command"])
            assert (python, script) == ("python3", ".buildkite/upload_pipeline.py")
            git_calls.clear()
            uploader.main(args)
            assert bool(git_calls) == expect_diff
            if expect_diff and changed_files is not None:
                assert git_calls.count("diff") == 1
        if not uploads:
            return None
        if len(uploads) == 1:
            return uploads[0]
        return {"steps": [step for pipeline in uploads for step in pipeline["steps"]]}

    return invoke


@pytest.mark.parametrize(
    ("changed_files", "expected"),
    [
        (None, TWO_GPU),
        ([], TWO_GPU),
        (["README.md", "docs/zh/explanation/benchmark-methodology.md"], set()),
        (["tests/agentbench/test_correctness_ci.py"], set()),
        (["tests/tools/test_buildkite_pipeline.py"], set()),
        (["tests/helpers/test_marks.py"], TWO_GPU),
        (["tests/e2e/perf/run_benchmark.py"], set()),
        ([".buildkite/test-nightly.yml"], set()),
        ([".buildkite/test-cpu.yml"], set()),
        (["agentinfer/agentcache/core/scheduler.py"], {SWE}),
        (["agentinfer/agentbench/agents/jiuwenswarm/runtime.py"], TWO_GPU),
        (["agentinfer/scheduling/runtime.py"], TWO_GPU),
        (["agentinfer-other/file.py"], set()),
        (["setup.py.bak"], set()),
        (["docker/Dockerfile"], TWO_GPU),
        (["docker/docker-compose.yml"], TWO_GPU),
        ([".dockerignore"], TWO_GPU),
        (["pyproject.toml"], TWO_GPU),
        (["setup.py"], TWO_GPU),
        ([".buildkite/upload_pipeline.py"], TWO_GPU),
        ([".buildkite/test-ready.yml"], TWO_GPU),
        ([".buildkite/pipeline.yml"], TWO_GPU),
        ([".buildkite/hooks/pre-command"], TWO_GPU),
        (["tests/conftest.py"], TWO_GPU),
        (["tests/helpers/marks.py"], TWO_GPU),
        (["tests/e2e/conftest.py"], TWO_GPU),
        (["tests/e2e/helpers/server.py"], TWO_GPU),
        (["tests/e2e/helpers/benchmark.py"], TWO_GPU),
        (["tests/e2e/acc/__init__.py"], {SWE, TERMINAL}),
        (["tests/e2e/function/__init__.py"], {FUNCTION}),
        (["tests/e2e/function/agentbench/jiuwenswarm/test_native_runtime.py"], {FUNCTION}),
        (["tests/e2e/function/agentbench/test_smoke_task.py"], {FUNCTION}),
        (["tests/e2e/function/agentbench/jiuwenswarm/test_live_swebench.py"], {FUNCTION}),
        (["tests/e2e/function/tracereplay/test_replay.py"], set()),
        (["tests/e2e/function/agentbench/cases/qwen3_coder_agents_1x1.json"], {FUNCTION}),
        (["tests/e2e/function/agentbench/smoke_task/addition.py"], {FUNCTION}),
        (["tests/e2e/acc/test_correctness.py"], {SWE, TERMINAL}),
        (["tests/e2e/acc/cases/qwen3_coder_fp8_2x1_agentinfer_correctness.json"], {SWE}),
        (["tests/e2e/acc/cases/qwen3_coder_fp8_2x1_baseline_correctness.json"], {SWE}),
        (["tests/e2e/acc/conftest.py"], {SWE, TERMINAL}),
        (["tests/e2e/acc/output.py"], {SWE, TERMINAL}),
        (["tests/e2e/acc/terminalbench/test_terminalbench_accuracy.py"], {TERMINAL}),
        (["tests/e2e/acc/terminalbench/cases/qwen3_coder_fp8_1x1_jiuwenswarm.json"], {TERMINAL}),
        (["tests/e2e/function/agentbench/conftest.py", "tests/e2e/acc/test_correctness.py"], TWO_GPU),
    ],
)
def test_ready_upload_selects_two_gpu_jobs(upload, uploader, changed_files, expected):
    selected = list(leaf_steps(upload("ready", changed_files)["steps"]))
    full = yaml.safe_load(uploader.render(BUILDKITE / "test-ready.yml", BUILDKITE / "hardware.yml"))
    omitted = TWO_GPU - expected
    assert selected == [step for step in leaf_steps(full["steps"]) if step.get("key") not in omitted]
    assert {step["key"] for step in selected if step.get("key") in TWO_GPU} == expected
    assert all(step["agents"]["queue"] == "L20-2-small" for step in selected if step.get("key") in TWO_GPU)


@pytest.mark.parametrize(
    ("changed_files", "expected"),
    [
        (None, NIGHTLY_JOBS),
        ([], NIGHTLY_JOBS),
        (["README.md", "docs/guide.md"], set()),
        ([".buildkite/test-ready.yml", ".buildkite/test-cpu.yml"], set()),
        (["tests/e2e/function/agentbench/jiuwenswarm/test_native_runtime.py"], set()),
        (["tests/e2e/acc/terminalbench/test_terminalbench_accuracy.py"], set()),
        (["tests/e2e/acc/cases/qwen3_coder_fp8_2x1_baseline_correctness.json"], NIGHTLY_JOBS),
        (["tests/e2e/acc/cases/qwen3_coder_fp8_2x1_agentinfer_correctness.json"], NIGHTLY_JOBS),
        (["tests/e2e/acc/test_correctness.py"], NIGHTLY_JOBS),
        (["tests/e2e/acc/conftest.py"], NIGHTLY_JOBS),
        (["tests/e2e/helpers/ci_artifacts.py"], NIGHTLY_JOBS),
        (["agentinfer/agentcache/core/scheduler.py"], {AGENTINFER}),
        (["docker/Dockerfile"], NIGHTLY_JOBS),
        ([".buildkite/test-nightly.yml"], NIGHTLY_JOBS),
        ([".buildkite/pipeline.yml"], NIGHTLY_JOBS),
    ],
)
def test_nightly_pr_upload_selects_accuracy_jobs(upload, uploader, changed_files, expected):
    pipeline = upload("nightly-test", changed_files)
    if not expected:
        assert pipeline is None  # No agent upload for an empty pipeline.
        return
    full = yaml.safe_load(uploader.render(BUILDKITE / "test-nightly.yml", BUILDKITE / "hardware.yml"))
    (group,) = full["steps"]
    group["steps"] = [step for step in group["steps"] if step["key"] in expected]
    assert pipeline == full


@pytest.mark.parametrize(
    "overrides",
    [
        {"BUILDKITE_SOURCE": "schedule", "NIGHTLY": "1", "BUILDKITE_PULL_REQUEST": "false"},
        {"BUILDKITE_SOURCE": "schedule"},
        {"NIGHTLY": "1"},
    ],
)
def test_scheduled_and_explicit_nightly_upload_all_jobs_without_git(upload, uploader, monkeypatch, overrides):
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    labels = "" if overrides.get("NIGHTLY") == "1" else "nightly-test"
    pipeline = upload(labels, ["README.md"], expect_diff=False)
    assert pipeline == yaml.safe_load(uploader.render(BUILDKITE / "test-nightly.yml", BUILDKITE / "hardware.yml"))
    assert {job_id(job) for job in leaf_steps(pipeline["steps"])} == NIGHTLY_JOBS


def test_cpu_upload_remains_unfiltered(upload, uploader):
    pipeline = upload("nightly-test", ["README.md"], expect_diff=False, cpu=True)
    assert pipeline == yaml.safe_load(uploader.render(BUILDKITE / "test-cpu.yml", BUILDKITE / "hardware.yml"))


def test_separate_uploads_share_the_original_image_cleanup():
    bootstrap = yaml.safe_load((BUILDKITE / "pipeline.yml").read_text(encoding="utf-8"))
    steps = {step["key"]: step for step in bootstrap["steps"]}
    for lane in ("ready", "nightly"):
        step = steps[f"upload-{lane}-pipeline"]
        assert step["command"] == f"python3 .buildkite/upload_pipeline.py .buildkite/test-{lane}.yml"
    cleanup = steps["cleanup-gpu-image"]
    assert cleanup["checkout"]["skip"] is True
    assert set(cleanup["depends_on"]) == {"ci-image", "upload-ready-pipeline", "upload-nightly-pipeline"}


@pytest.mark.parametrize(
    ("change", "other_paths", "expected"),
    [
        ("comment", [], set()),
        ("mori-tests", [], set()),
        (FUNCTION, [], {FUNCTION}),
        (SWE, ["agentinfer/agentbench/benchkit/terminalbench.py"], {SWE, TERMINAL}),
        ("accuracy-group", [], {SWE, TERMINAL}),
        ("pipeline", [], TWO_GPU),
        ("invalid", [], TWO_GPU),
    ],
)
def test_ready_pipeline_diff_keeps_affected_jobs(upload, change, other_paths, expected):
    base = yaml.safe_load((BUILDKITE / "test-ready.yml").read_bytes())
    if change == "accuracy-group":
        group = next(step for step in base["steps"] if any(job.get("key") == SWE for job in step.get("steps", [])))
        group["depends_on"] = "old-image"
    elif change == "pipeline":
        base["env"] = {"OLD": "1"}
    elif change not in {"comment", "invalid"}:
        job = next(job for job in leaf_steps(base["steps"]) if job_id(job) == change)
        job["commands"] = ["echo previous"]
    previous = b"[" if change == "invalid" else b"# previous comment\n" + yaml.safe_dump(base).encode()
    pipeline = upload("ready", [".buildkite/test-ready.yml", *other_paths], ready_base=previous)
    assert {job_id(job) for job in leaf_steps(pipeline["steps"])} == ONE_GPU | expected


def test_documentation_pr_only_uploads_single_gpu_tests(upload):
    docs = ["README.md", ".buildkite/README.md", "tests/e2e/acc/README.md", "agentinfer/agentbench/README.md"]
    assert upload("nightly-test", docs) is None
    pipeline = upload("nightly-test,ready", docs)
    assert {job_id(job) for job in leaf_steps(pipeline["steps"])} == ONE_GPU


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["agentbench/agents/claude/runner.py"], NIGHTLY_JOBS | {FUNCTION}),
        (["agentbench/agents/zcode/prompt.cjs"], NIGHTLY_JOBS | {FUNCTION}),
        (["agentbench/agents/dsh/profiles.py"], NIGHTLY_JOBS | {FUNCTION}),
        (["agentbench/agents/jiuwenswarm/hooks.py"], TWO_GPU | {BASELINE}),
        (["agentbench/agents/registry.py"], ALL_TWO_GPU),
        (["agentbench/agents/contracts.py"], ALL_TWO_GPU),
        (["agentbench/agents/jiuwenswarm/terminalbench_entry.py"], TWO_GPU | {BASELINE}),
        (["agentbench/benchkit/terminalbench.py"], {TERMINAL}),
        (["agentbench/benchkit/terminalbench_images.py"], {TERMINAL}),
        (["agentbench/benchkit/harbor_environment.py"], {TERMINAL}),
        (["agentbench/benchkit/harbor_claude.py"], {TERMINAL}),
        (["agentbench/benchkit/harbor_dsh.py"], {TERMINAL}),
        (["agentbench/benchkit/harbor_jiuwenswarm.py"], {TERMINAL}),
        (["agentbench/benchkit/jiuwenswarm_runtime.py"], {TERMINAL}),
        (["agentbench/benchkit/swebench/container.py"], {SWE} | NIGHTLY_JOBS),
        (["agentbench/benchkit/swebench/images.py", "agentbench/benchkit/terminalbench.py"], ALL_ACCURACY),
        (["agentbench/benchkit/swebench/runner.py", "agentbench/benchkit/config.py"], ALL_TWO_GPU),
        (["agentbench/benchkit/runner.py"], ALL_TWO_GPU),
        (["agentbench/benchkit/evaluation/runner.py"], {SWE} | NIGHTLY_JOBS),
        (["agentbench/benchkit/metrics/router.py"], ALL_TWO_GPU),
        (["agentbench/request_proxy/server.py"], ALL_TWO_GPU),
        (["agentbench/configs/terminalbench_vllm.yaml"], ALL_ACCURACY),
        (["agentbench/configs/swebench_vllm_jiuwenswarm.yaml"], ALL_ACCURACY),
        (["agentbench/replay/runner.py"], ALL_TWO_GPU),
        (["agentbench/replay/converters/adapter.py"], set()),
        (["agentcache/entrypoints/bench.py"], ALL_TWO_GPU),
        (["agentcache/core/controller.py"], {SWE, AGENTINFER}),
        (["agentcache/mori/serving/profile.py"], set()),
        (["agentrouter/agent_hint_affinity/src/lib.rs"], set()),
        (["scheduling/progress_ttl/strategy.py"], {SWE, AGENTINFER}),
        (["scheduling/mori/strategy.py"], set()),
        (["scheduling/headers.py"], ALL_TWO_GPU),
        (["scheduling/identity.py"], ALL_TWO_GPU),
        (["agentbench/agents/dsh/runtime.py", "agentcache/core/scheduler.py"], NIGHTLY_JOBS | {FUNCTION, SWE}),
    ],
)
def test_both_uploads_select_jobs_independently(upload, paths, expected):
    pipeline = upload("ready,nightly-test", [f"agentinfer/{path}" for path in paths])
    assert {job_id(job) for job in leaf_steps(pipeline["steps"])} == ONE_GPU | expected


@pytest.mark.parametrize(
    "new_source",
    [
        "agentinfer/agentbench/agents/new_agent/runtime.py",
        "agentinfer/agentbench/agents/jiuwenswarm-extra/runner.py",
        "agentinfer/new_module/feature.py",
        "agentinfer/agentbench/new_module/feature.py",
    ],
)
def test_unclassified_additions_keep_all_jobs_even_in_mixed_diffs(upload, new_source):
    changed = ["agentinfer/agentbench/agents/dsh/runner.py", new_source]
    pipeline = upload("ready,nightly-test", changed, added=[new_source])
    assert {job_id(job) for job in leaf_steps(pipeline["steps"])} == ONE_GPU | ALL_TWO_GPU


def test_new_paths_check_dependencies_in_both_lanes_before_falling_back(upload):
    paths = ["agentinfer/agentbench/agents/dsh/new.py", "agentinfer/agentbench/README.md"]
    ready = upload("ready", paths, added=paths)
    assert {job_id(job) for job in leaf_steps(ready["steps"])} == ONE_GPU | {FUNCTION}
    assert upload("nightly-test", ["agentinfer/scheduling/mori/strategy.py"]) is None
    terminal = ["tests/e2e/acc/terminalbench/new_test.py"]
    assert upload("nightly-test", terminal, added=terminal) is None


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/e2e/acc/cases/new.json", {SWE} | NIGHTLY_JOBS),
        ("tests/e2e/acc/terminalbench/cases/new.json", {TERMINAL}),
        ("tests/e2e/function/agentbench/jiuwenswarm/new_test.py", {FUNCTION}),
        ("agentinfer/agentbench/agents/dsh/tools/new.py", NIGHTLY_JOBS | {FUNCTION}),
        ("agentinfer/agentbench/agents/new_shared.py", ALL_TWO_GPU),
        ("agentinfer/agentcache/core/new.py", {SWE, AGENTINFER}),
    ],
)
def test_new_files_follow_their_directory_without_listing_filenames(upload, path, expected):
    pipeline = upload("ready,nightly-test", [path], added=[path])
    assert {job_id(job) for job in leaf_steps(pipeline["steps"])} == ONE_GPU | expected


def test_each_swe_job_tracks_its_adapters_and_configs(upload):
    inputs = {}
    for path in (ROOT / "tests/e2e/acc/cases").rglob("*.json"):
        for case in load_case_group(path):
            if case.mark.get("ci") == "nightly":
                job = f"nightly-accuracy-{case.scenario.value}"
            elif case.mark.get("ci") == "ready" and case.benchmark_params["agent-type"] == "jiuwenswarm":
                job = SWE
            else:
                continue
            name = case.benchmark_params["agent-type"]
            inputs.setdefault(f"agentinfer/agentbench/agents/{name}/runtime.py", set()).add(job)
            inputs.setdefault(case.benchmark_params["config"], set()).add(job)
    for source, expected in inputs.items():
        pipeline = upload("ready,nightly-test", [source])
        selected = {job_id(step) for step in leaf_steps(pipeline["steps"])}
        assert expected <= selected, source


@pytest.mark.parametrize(("lane", "expected"), [("ready", TWO_GPU), ("nightly", NIGHTLY_JOBS)])
def test_declared_dependencies_exist_and_only_two_gpu_jobs_opt_in(lane, expected):
    source = yaml.safe_load((BUILDKITE / f"test-{lane}.yml").read_text(encoding="utf-8"))
    opted_in = set()
    paths = set()
    for step in leaf_steps(source["steps"]):
        assert ("source_file_dependencies" in step) == (step["mirror_hardwares"] == "l20_2")
        if "source_file_dependencies" in step:
            opted_in.add(step["key"])
            assert not {"agentinfer/", "agentinfer/agentbench/"} & set(step["source_file_dependencies"])
            paths.update(step["source_file_dependencies"])
    assert opted_in == expected
    for rule in paths:
        dependency = rule.removeprefix("!")
        if dependency.startswith(("agentinfer/", "tests/")) and not rule.startswith("!agentinfer/agentbench/benchkit/"):
            assert dependency.endswith(("/", "/*")), dependency
        dependency = dependency.removesuffix("*")
        path = ROOT / dependency
        assert path.relative_to(ROOT).as_posix() == dependency.removesuffix("/")
        assert path.is_dir() if dependency.endswith("/") else path.is_file(), dependency


def test_jobs_filter_shared_inputs_independently(uploader):
    steps = [
        {"key": "first", "source_file_dependencies": ["agentinfer/", "!agentinfer/skip.py"]},
        {"key": "second", "source_file_dependencies": ["agentinfer/"]},
        {"key": "third", "source_file_dependencies": ["tests/"]},
    ]
    changed = ["agentinfer/skip.py"]
    assert uploader._expand_steps(steps, {}, changed) == [{"key": "second"}]
    assert uploader._expand_steps(steps, {}, changed + ["agentinfer/skip.py.bak"]) == [
        {"key": "first"},
        {"key": "second"},
    ]


@pytest.mark.parametrize("dependencies", [None, [], [""], ["  "], "agentinfer/", [123], ["!src/"], ["src/", "!"]])
def test_invalid_dependency_lists_fail_before_upload(uploader, dependencies):
    with pytest.raises(SystemExit, match="source_file_dependencies"):
        uploader._expand_steps([{"label": "bad", "source_file_dependencies": dependencies}], {}, None)


def test_empty_groups_are_removed_and_wait_steps_preserved(uploader):
    steps = [
        {"group": "empty", "steps": [{"label": "GPU", "source_file_dependencies": ["src/"]}]},
        {"wait": None},
        "wait",
        {"label": "CPU", "command": "true"},
    ]
    assert uploader._expand_steps(steps, {}, ["README.md"]) == steps[1:]


@pytest.mark.parametrize(
    "overrides",
    [
        {"BUILDKITE_PULL_REQUEST": "false"},
        {"BUILDKITE_PULL_REQUEST": "0"},
        {"BUILDKITE_PULL_REQUEST_BASE_BRANCH": ""},
        {"NIGHTLY": "1"},
        {"BUILDKITE_SOURCE": "schedule"},
    ],
)
def test_non_pr_and_explicit_full_builds_do_not_resolve_a_diff(uploader, monkeypatch, overrides):
    def unexpected(*args, **kwargs):
        pytest.fail("this build must keep all jobs without calling git")

    monkeypatch.setattr(uploader.subprocess, "check_output", unexpected)
    assert uploader.resolve_changed_files(PR_ENV | overrides) is None


@pytest.mark.parametrize("failure_at", range(4))
def test_diff_resolution_failure_keeps_all_jobs(uploader, monkeypatch, failure_at):
    monkeypatch.setattr(uploader, "_checkout_base", lambda *args: "a" * 40)
    calls = []

    def git(command, **kwargs):
        calls.append(command)
        if len(calls) - 1 == failure_at:
            raise subprocess.CalledProcessError(1, command)
        return b"abc123\n"

    monkeypatch.setattr(uploader.subprocess, "check_output", git)
    assert uploader.resolve_changed_files(PR_ENV) is None
    assert len(calls) == failure_at + 1


@pytest.mark.parametrize("error", [OSError("git unavailable"), subprocess.TimeoutExpired("git", 60)])
def test_git_unavailable_or_timeout_keeps_all_jobs(uploader, monkeypatch, error):
    def git(*args, **kwargs):
        raise error

    monkeypatch.setattr(uploader.subprocess, "check_output", git)
    assert uploader.resolve_changed_files(PR_ENV) is None


@pytest.mark.parametrize(
    ("diff", "expected"),
    [
        (b"M\0src/a\nb.py\0D\0src/\xff.py\0", ["src/a\nb.py", "src/\udcff.py"]),
        (b"A\0partial", None),
        (b"M\0", None),
        (b"", None),
    ],
)
def test_diff_paths_preserve_special_names_and_empty_diff_keeps_all(uploader, monkeypatch, diff, expected):
    monkeypatch.setattr(uploader, "_checkout_base", lambda *args: "a" * 40)
    outputs = iter([b"main\n", b"", b"abc123\n", diff])
    monkeypatch.setattr(uploader.subprocess, "check_output", lambda *args, **kwargs: next(outputs))
    assert uploader.resolve_changed_files(PR_ENV) == expected


def test_real_git_diff_covers_all_pr_commits_and_both_rename_paths(uploader, monkeypatch, tmp_path):
    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=CI Test",
                "-c",
                "user.email=ci@example.com",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=",
                *args,
            ],
            cwd=tmp_path,
            stderr=subprocess.PIPE,
        )

    def commit(message):
        git("add", ".")
        git("commit", "--signoff", "-m", message)

    git("init", "-b", "main")
    (tmp_path / "old.py").write_text("original\n", encoding="utf-8")
    (tmp_path / "deleted.py").write_text("deleted\n", encoding="utf-8")
    commit("initial")
    git("remote", "add", "origin", str(tmp_path))
    git("checkout", "-b", "feature")
    (tmp_path / "first.py").write_text("first PR commit\n", encoding="utf-8")
    commit("first")
    (tmp_path / "old.py").rename(tmp_path / "moved.py")
    (tmp_path / "deleted.py").unlink()
    commit("rename")
    git("checkout", "main")
    (tmp_path / "target-only.py").write_text("target advanced\n", encoding="utf-8")
    commit("advance target")
    git("checkout", "feature")
    monkeypatch.setattr(uploader, "ROOT", tmp_path / ".buildkite")
    git("fetch", "origin", "refs/heads/main")
    assert uploader.resolve_changed_files(PR_ENV) is None  # Stale target without the PR head.
    git("fetch", "origin", "refs/heads/feature")
    assert uploader.resolve_changed_files(PR_ENV) is None  # No target in this checkout.
    git("fetch", "origin", "refs/heads/feature", "refs/heads/main")
    git("remote", "remove", "origin")
    assert set(uploader.resolve_changed_files(PR_ENV)) == {"first.py", "old.py", "moved.py", "deleted.py"}

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Validate declared pytest labels without importing the test modules."""

from __future__ import annotations

import ast
import json
import shlex
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from _pytest.mark.expression import Expression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.e2e.helpers.case_loader import benchmark_param_variants  # noqa: E402
from tests.helpers.marks import LANES, registered_names, resolve_pytest_marks, test_marks, validate_marks  # noqa: E402

MECHANISM_MARKS = ("filterwarnings", "parametrize", "skip", "skipif", "timeout", "usefixtures", "xfail")
SHARED_RULES = frozenset(
    Path(name)
    for name in (
        "pyproject.toml",
        "tests/helpers/marks.py",
        "tests/e2e/helpers/case_loader.py",
        "tools/pre_commit/check_test_marks.py",
    )
)


@dataclass(frozen=True)
class Selection:
    paths: tuple[str, ...]
    markers: Expression | None
    keywords: Expression | None
    ignored_paths: tuple[str, ...] = ()
    deselected_nodes: tuple[str, ...] = ()

    def matches(self, nodeid: str, names: list[str]) -> bool:
        if nodeid.startswith(self.deselected_nodes):
            return False
        path_and_node = nodeid.split("[", 1)[0]
        file_path = path_and_node.split("::", 1)[0]
        if any(file_path == path or file_path.startswith(path + "/") for path in self.ignored_paths):
            return False
        if not any(path_and_node == path or path_and_node.startswith((path + "/", path + "::")) for path in self.paths):
            return False
        keywords = (nodeid.lower(), *(name.lower() for name in names))
        return (self.markers is None or self.markers.evaluate(names.__contains__)) and (
            self.keywords is None
            or self.keywords.evaluate(lambda term: any(term.lower() in keyword for keyword in keywords))
        )


def selections(root: Path) -> list[Selection]:
    def walk(steps, inherited):
        for step in steps:
            if isinstance(step, dict):
                env = inherited | step.get("env", {})
                yield step, env
                yield from walk(step.get("steps", []), env)

    result = []
    for file in sorted((root / ".buildkite").rglob("test-*.yml")):
        pipeline = yaml.safe_load(file.read_text(encoding="utf-8"))
        for step, env in walk(pipeline["steps"], pipeline.get("env", {})):
            commands = step.get("commands", step.get("command", []))
            for command in [commands] if isinstance(commands, str) else commands:
                for line in command.replace("\\\n", " ").splitlines():
                    if "pytest" not in line:
                        continue
                    args = shlex.split(line, comments=True)
                    while args and "=" in args[0]:
                        args.pop(0)
                    if args and Path(args[0]).name == "pytest":
                        args = args[1:]
                    elif args and Path(args[0]).name.startswith("python") and args[1:3] == ["-m", "pytest"]:
                        args = args[3:]
                    else:
                        continue
                    options = shlex.split(env.get("PYTEST_ADDOPTS", "")) + args
                    filters = {
                        key: Expression.compile(value)
                        for key, value in pairwise(options)
                        if key in {"-m", "-k"} and value
                    }
                    targets = (
                        arg.removeprefix("./").rstrip("/")
                        for previous, arg in pairwise(["", *args])
                        if previous not in {"--ignore", "--deselect"}
                    )
                    paths = tuple(arg for arg in targets if arg == "tests" or arg.startswith("tests/"))
                    exclusions: dict[str, list[str]] = {"--ignore": [], "--deselect": []}
                    for option, argument in pairwise([*options, ""]):
                        flag, separator, value = option.partition("=")
                        excluded = value if separator else argument
                        if flag in exclusions and excluded:
                            exclusions[flag].append(excluded)
                    ignored_paths = tuple(path.removeprefix("./").rstrip("/") for path in exclusions["--ignore"])
                    deselected_nodes = tuple(exclusions["--deselect"])
                    result.append(
                        Selection(
                            paths or ("tests",), filters.get("-m"), filters.get("-k"), ignored_paths, deselected_nodes
                        )
                    )
    if not result:
        raise ValueError("no pytest commands found in the Buildkite test pipelines")
    return result


def validate(nodeid: str, names: list[str], config: pytest.Config, ci: list[Selection]) -> None:
    validate_marks([SimpleNamespace(name=name) for name in names], config)
    if not LANES.intersection(names):
        raise ValueError('missing CI lane; declare ci="ready", ci="nightly", or ci="local"')
    if "local" in names:
        if any(selection.matches(nodeid, names) for selection in ci):
            raise ValueError("declared local but selected by a Buildkite pytest command")
    elif not any(selection.matches(nodeid, names) for selection in ci):
        raise ValueError(f"no Buildkite pytest command selects markers {', '.join(names)}")


@dataclass(frozen=True)
class TestDeclaration:
    nodeid: str
    line: int
    names: list[str]
    fixtures: set[str]


def collection_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Inspect marks applied at collection time and skip test bodies."""
    yield node
    children: Iterable[ast.AST | None]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
        children = [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]
    else:
        children = ast.iter_child_nodes(node)
    for child in children:
        if child is not None:
            yield from collection_nodes(child)


def python_declarations(path: Path, relative: Path, config: pytest.Config) -> list[TestDeclaration]:
    tree = ast.parse(path.read_bytes(), filename=str(relative))
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            aliases.update({name.asname or name.name: name.name for name in node.names if name.name == "pytest"})
        elif isinstance(node, ast.ImportFrom) and node.module in {"pytest", "tests.helpers.marks"}:
            prefix = "pytest." if node.module == "pytest" else ""
            aliases.update({name.asname or name.name: prefix + name.name for name in node.names})

    def qualified(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{qualified(node.value)}.{node.attr}"
        return ""

    def mark_names(value: ast.expr, *, decorator: bool = False) -> list[str]:
        if isinstance(value, (ast.List, ast.Tuple)):
            return [name for item in value.elts for name in mark_names(item)]
        if isinstance(value, ast.Starred):
            return mark_names(value.value)
        name = qualified(value.func if isinstance(value, ast.Call) else value)
        if name.startswith("pytest.mark."):
            return [name.removeprefix("pytest.mark.")]
        if name == "test_marks" and isinstance(value, ast.Call) and not value.args:
            try:
                fields = {}
                for keyword in value.keywords:
                    if keyword.arg is None:
                        raise ValueError("use explicit keywords in test_marks declarations")
                    fields[keyword.arg] = ast.literal_eval(keyword.value)
                return [mark.name for mark in test_marks(**fields)]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"line {value.lineno}: invalid test_marks declaration: {exc}") from exc
        if decorator:
            return []
        raise ValueError(f"line {value.lineno}: declare pytestmark with literal test_marks(...) or pytest.mark labels")

    def parameter_marks(decorators: list[ast.expr]):
        groups = []
        for decorator in decorators:
            if not isinstance(decorator, ast.Call) or qualified(decorator.func) != "pytest.mark.parametrize":
                continue
            kwargs = {key.arg: key.value for key in decorator.keywords}
            values = decorator.args[1] if len(decorator.args) > 1 else kwargs.get("argvalues")
            if not isinstance(values, (ast.List, ast.Tuple)):
                continue
            options = []
            for index, value in enumerate(values.elts):
                marks = []
                label = str(index)
                if isinstance(value, ast.Call) and qualified(value.func) == "pytest.param":
                    attributes = {key.arg: key.value for key in value.keywords}
                    if "marks" in attributes:
                        marks = mark_names(attributes["marks"])
                    identifier = attributes.get("id")
                    if isinstance(identifier, ast.Constant) and isinstance(identifier.value, str):
                        label = identifier.value
                options.append((label, marks))
            if any(marks for _, marks in options):
                groups.append(options)
        return product(*groups)

    def declarations(nodes: list[ast.stmt], inherited: list[str], prefix: str):
        names = inherited.copy()
        for node in nodes:
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            if node.value is not None and any(
                isinstance(target, ast.Name) and target.id == "pytestmark" for target in targets
            ):
                names.extend(mark_names(node.value))
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                decorators = [name for value in node.decorator_list for name in mark_names(value, decorator=True)]
                fixtures = {arg.arg for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
                for variant in parameter_marks(node.decorator_list):
                    suffix = "[" + "-".join(label for label, _ in variant) + "]" if variant else ""
                    labels = names + decorators + [name for _, marks in variant for name in marks]
                    yield TestDeclaration(f"{prefix}::{node.name}{suffix}", node.lineno, labels, fixtures)
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                decorators = [name for value in node.decorator_list for name in mark_names(value, decorator=True)]
                yield from declarations(node.body, names + decorators, f"{prefix}::{node.name}")

    # Check spelling in decorators and parameter-level marks even on skipped tests.
    registered = registered_names(config)
    for mark_node in collection_nodes(tree):
        if (
            isinstance(mark_node, ast.Attribute)
            and qualified(mark_node.value) == "pytest.mark"
            and mark_node.attr not in registered
        ):
            raise ValueError(f"line {mark_node.lineno}: unregistered marker {mark_node.attr!r}")
    return list(declarations(tree.body, [], relative.as_posix()))


def is_python_test(path: Path) -> bool:
    return path.suffix == ".py" and (
        path.stem.startswith("test_") or path.stem.endswith("_test") or path.stem == "run_benchmark"
    )


def case_directory(path: Path) -> Path | None:
    if path.suffix == ".json" and "cases" in path.parts and path.is_relative_to("tests/e2e"):
        return Path(*path.parts[: path.parts.index("cases") + 1])
    return None


def case_declarations(path: Path, relative: Path, case_dir: Path, tests: list[TestDeclaration], config: pytest.Config):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("case JSON must be an object")
    base = payload.get("mark")
    resolve_pytest_marks(base, config)
    assert isinstance(base, dict)
    candidates = [test for test in tests if Path(test.nodeid.split("::", 1)[0]).parent == case_dir.parent]
    if not candidates:
        raise ValueError("no case-backed pytest test loads this case")
    case_id = relative.relative_to(case_dir).with_suffix("").as_posix()
    for test in candidates:
        if isinstance(payload.get("benchmark_params"), list) and not test.fixtures & {
            "benchmark_case",
            "benchmark_index",
        }:
            raise ValueError(f"{test.nodeid} does not support benchmark_params arrays")
        for entry in benchmark_param_variants(payload):
            override = entry.get("mark", {})
            if not isinstance(override, dict) or not set(override) <= {"ci"}:
                raise ValueError("benchmark_params.mark may only override ci")
            if override and "benchmark_case" not in test.fixtures:
                raise ValueError(f"{test.nodeid} does not use benchmark_params.mark overrides")
            names = [mark.name for mark in resolve_pytest_marks(base | override, config)]
            variant_id = case_id
            if "benchmark_case" in test.fixtures:
                variant_id += f"-{entry.get('agent-type', 'claude')}"
            elif "benchmark_index" in test.fixtures:
                variant_id += f"/{entry.get('agent-type', 'agent')}/{entry.get('agent-profile', 'single')}"
            yield f"{test.nodeid}[{variant_id}]", test.names + names


def check(root: Path, paths: list[Path], *, changed: set[Path] | None = None) -> list[str]:
    config = pytest.Config.fromdictargs({}, ["-p", "no:capture", "--noconftest", "-c", str(root / "pyproject.toml")])
    for mark in MECHANISM_MARKS:
        config.addinivalue_line("markers", mark)
    ci = selections(root)
    errors = []
    uses_cases = []
    if changed is None or any(
        path in SHARED_RULES or path.is_relative_to(".buildkite") or path.name == "conftest.py" for path in changed
    ):
        targets = set(paths)
    else:
        targets = changed
    changed_suites = {path.parent for path in targets if path.is_relative_to("tests/e2e") and is_python_test(path)}
    cases = {
        path: directory
        for path in paths
        if (directory := case_directory(path)) is not None and (path in targets or directory.parent in changed_suites)
    }
    case_suites = {directory.parent for directory in cases.values()}
    for relative in paths:
        if not is_python_test(relative) or (relative not in targets and relative.parent not in case_suites):
            continue
        try:
            tests = python_declarations(root / relative, relative, config)
        except (OSError, SyntaxError, ValueError) as exc:
            errors.append(f"{relative.as_posix()}: {exc}")
            continue
        for test in tests:
            if test.fixtures & {"case_file", "benchmark_case", "benchmark_index"} and relative.is_relative_to(
                "tests/e2e"
            ):
                uses_cases.append(test)
            elif relative in targets:
                try:
                    validate(test.nodeid, test.names, config, ci)
                except ValueError as exc:
                    errors.append(f"{relative.as_posix()}:{test.line}: {test.nodeid}: {exc}")
    for relative, directory in cases.items():
        try:
            for nodeid, names in case_declarations(root / relative, relative, directory, uses_cases, config):
                try:
                    validate(nodeid, names, config, ci)
                except ValueError as exc:
                    errors.append(f"{relative.as_posix()}: {nodeid}: {exc}")
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"{relative.as_posix()}: {exc}")
    return errors


def main() -> int:
    try:
        changed = {Path(name).resolve().relative_to(ROOT) for name in sys.argv[1:]} or None
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "tests"], cwd=ROOT).decode().split("\0")
    candidates = {Path(name) for name in tracked if name} | (changed or set())
    paths = sorted(path for path in candidates if path.is_relative_to("tests") and (ROOT / path).is_file())
    errors = check(ROOT, paths, changed=changed)
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

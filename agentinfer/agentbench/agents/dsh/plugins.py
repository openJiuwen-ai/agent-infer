# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Validate, stage, and render Cordis plugin specs for task-local DSH instances.

Each benchmark task gets a private ``DSH_HOME`` and its own staged copy of any
local plugin under ``<DSH_HOME>/plugins/<plugin_id>/``. Concurrent tasks never
share mutable plugin state or write into the user's source plugin directory.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from ..contracts import AgentPluginSpec

PLUGINS_DIR_NAME = "plugins"
RESERVED_PLUGIN_IDS = frozenset(
    {
        "agentbench-bridge",
        "agent-default-model",
        "llm-pi-ai",
        "session-title-llm",
    }
)
SUPPORTED_PLUGIN_EXTENSIONS = frozenset({".mjs", ".js", ".cjs"})
DEFAULT_DIR_ENTRYPOINTS = ("index.mjs", "index.js", "index.cjs")

_INSTALL_PREFIXES = ("link:", "file:", "github:", "npm:", "git+", "http://", "https://")
_ASCII_PRINTABLE_MIN = 32
_ASCII_DEL = 127
_WINDOWS_DRIVE_PREFIX_LEN = 2
_PLUGIN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SCOPED_PACKAGE_RE = re.compile(r"^@[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_BARE_PACKAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VERSIONED_PACKAGE_RE = re.compile(r"^(?:@[A-Za-z0-9._-]+/)?[A-Za-z0-9][A-Za-z0-9._-]*@[^\s]+$")

PluginMode = Literal["local_file", "local_dir", "package", "install", "install_package"]


class DshPluginError(RuntimeError):
    """Raised when a configured DSH plugin fails validation, staging, or loading."""


@dataclass(frozen=True)
class ProvisionedPlugin:
    """Record one plugin staged or prepared for a single task-local DSH home."""

    id: str
    mode: PluginMode
    source: str
    staged_path: Path | None = None
    mount_name: str | None = None
    install_spec: str | None = None
    config: dict[str, object] = field(default_factory=dict)

    @property
    def requires_effective_config_row(self) -> bool:
        """Return whether ``--dump-config`` must contain an active row for this plugin."""

        return self.mount_name is not None or bool(self.config)

    def to_evidence(self) -> dict[str, object]:
        """Serialize task-local plugin evidence without leaking unrelated host state."""

        return {
            "id": self.id,
            "mode": self.mode,
            "source": self.source,
            "staged_path": str(self.staged_path) if self.staged_path is not None else None,
            "mount_name": self.mount_name,
            "install_spec": self.install_spec,
            "has_config": bool(self.config),
        }


def _has_control_chars(value: str) -> bool:
    return any(ord(char) < _ASCII_PRINTABLE_MIN or ord(char) == _ASCII_DEL for char in value)


def _looks_like_plugin_path(text: str) -> bool:
    return (
        text.lower().endswith(tuple(SUPPORTED_PLUGIN_EXTENSIONS))
        or text.startswith((".", "/", "~", "\\"))
        or "\\" in text
        or (len(text) >= _WINDOWS_DRIVE_PREFIX_LEN and text[1] == ":")
    )


def parse_local_install_target(spec: str) -> tuple[str, Path] | None:
    """Return ``(scheme, local_path)`` for ``link:`` or ``file:`` install specs."""

    for scheme in ("link:", "file:"):
        if spec.startswith(scheme):
            remainder = spec.removeprefix(scheme)
            if scheme == "file:" and remainder.startswith("///"):
                remainder = remainder[2:]
            if not remainder.strip():
                raise ValueError(f"DSH plugin install spec {spec!r} is missing a local target path")
            return scheme, Path(remainder)
    return None


def parse_plugin_shorthand(raw: str) -> dict[str, object]:
    """Classify a shorthand plugin string into ``path``, ``package``, or ``install``."""

    text = raw.strip()
    if not text:
        raise ValueError("DSH plugin entry must not be empty")
    if _has_control_chars(text):
        raise ValueError(f"DSH plugin entry contains invalid control characters: {raw!r}")
    if text.startswith("-"):
        raise ValueError(f"DSH plugin entry must not start with '-': {text!r}")
    if text.startswith(_INSTALL_PREFIXES):
        parse_local_install_target(text)
        return {"install": text}
    if _looks_like_plugin_path(text):
        return {"path": text}
    if "/" in text:
        if _SCOPED_PACKAGE_RE.fullmatch(text):
            return {"package": text}
        return {"install": text} if _VERSIONED_PACKAGE_RE.fullmatch(text) else {"path": text}
    if _VERSIONED_PACKAGE_RE.fullmatch(text):
        return {"install": text}
    if _BARE_PACKAGE_RE.fullmatch(text):
        return {"package": text}
    raise ValueError(f"Unsupported DSH plugin specifier: {text!r}")


def validate_plugin_id(plugin_id: str) -> str:
    """Validate that a Cordis plugin ID is safe for YAML patches and staging dirs."""

    cleaned = plugin_id.strip()
    if not cleaned:
        raise ValueError("DSH plugin id must not be empty")
    if ".." in cleaned or not _PLUGIN_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid DSH plugin id {plugin_id!r}; use ASCII letters, digits, '.', '_', or '-' "
            "starting with alphanumeric"
        )
    if cleaned in RESERVED_PLUGIN_IDS:
        raise ValueError(f"DSH plugin id {cleaned!r} is reserved by AgentBench")
    return cleaned


def validate_plugin_package(package: str) -> str:
    """Validate a Node/DSH package name mounted via Cordis."""

    cleaned = package.strip()
    if not cleaned:
        raise ValueError("DSH plugin package must not be empty")
    if cleaned.startswith("-") or _has_control_chars(cleaned) or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid DSH plugin package specifier: {package!r}")
    if cleaned.startswith((".", "/", "~")) or "\\" in cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"DSH plugin package must be a package name, not a filesystem path: {package!r}")
    return cleaned


def validate_plugin_install(install: str) -> str:
    """Validate a ``dsh plugin add`` specifier."""

    cleaned = install.strip()
    if not cleaned:
        raise ValueError("DSH plugin install spec must not be empty")
    if cleaned.startswith("-") or _has_control_chars(cleaned):
        raise ValueError(f"Invalid DSH plugin install specifier: {install!r}")
    parse_local_install_target(cleaned)
    return cleaned


def _sanitize_derived_id(candidate: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", candidate)
    sanitized = re.sub(r"\.{2,}", ".", sanitized)
    return sanitized.strip(".-_")


def _derive_path_candidate(target: Path) -> str:
    stem = target.stem if target.suffix.lower() in SUPPORTED_PLUGIN_EXTENSIONS else target.name
    if stem == "index" and target.parent.name not in {"", ".", ".."}:
        return target.parent.name
    return stem or target.name


def _derive_install_candidate(install: str) -> str:
    local = parse_local_install_target(install)
    if local is not None:
        return _derive_path_candidate(local[1])
    stripped = install
    for prefix in _INSTALL_PREFIXES:
        if stripped.startswith(prefix):
            stripped = stripped.removeprefix(prefix)
            break
    stripped = stripped.split("#", 1)[0].split("?", 1)[0].rstrip("/").removeprefix("@")
    return stripped.split("@", 1)[0].replace("/", "-")


def derive_plugin_id(
    *,
    path: Path | None = None,
    package: str | None = None,
    install: str | None = None,
) -> str:
    """Derive a deterministic Cordis plugin ID from ``path``, ``package``, or ``install``."""

    raw_candidate = ""
    if path is not None:
        raw_candidate = _derive_path_candidate(path)
    elif package is not None:
        raw_candidate = package.lstrip("@").replace("/", "-")
    elif install is not None:
        raw_candidate = _derive_install_candidate(install)
    derived = _sanitize_derived_id(raw_candidate)
    if not derived or not _PLUGIN_ID_RE.fullmatch(derived):
        raise ValueError("Unable to derive a valid DSH plugin id; specify an explicit 'id' for this plugin")
    return validate_plugin_id(derived)


def _resolve_export_target(target: object, *, top_level: bool = False) -> str | None:
    if isinstance(target, str):
        return target
    if isinstance(target, list):
        for item in target:
            resolved = _resolve_export_target(item)
            if resolved is not None:
                return resolved
        return None
    if isinstance(target, dict):
        if top_level and "." in target:
            return _resolve_export_target(target["."])
        for key in ("import", "node", "default", "require"):
            if key in target:
                resolved = _resolve_export_target(target[key])
                if resolved is not None:
                    return resolved
    return None


def _resolve_declared_dir_entry(root: Path, candidate: str, plugin_id: str) -> Path:
    resolved_root = root.resolve()
    raw_entry = (resolved_root / candidate).resolve()
    try:
        raw_entry.relative_to(resolved_root)
    except ValueError as exc:
        raise DshPluginError(f"DSH plugin {plugin_id!r} entrypoint escapes plugin directory: {candidate!r}") from exc
    if raw_entry.is_file():
        entry = raw_entry
    elif not raw_entry.suffix:
        entry = next(
            (raw_entry.with_suffix(ext) for ext in (".mjs", ".js", ".cjs") if raw_entry.with_suffix(ext).is_file()),
            raw_entry,
        )
    else:
        entry = raw_entry
    if not entry.is_file():
        raise DshPluginError(f"DSH plugin {plugin_id!r} entrypoint declared in package.json does not exist: {entry}")
    if entry.suffix.lower() not in SUPPORTED_PLUGIN_EXTENSIONS:
        raise DshPluginError(f"DSH plugin {plugin_id!r} entrypoint must end with .mjs, .js, or .cjs: {entry}")
    return entry.relative_to(resolved_root)


def _resolve_manifest_entry(resolved_dir: Path, plugin_id: str) -> Path | None:
    package_json = resolved_dir / "package.json"
    if not package_json.is_file():
        return None
    try:
        manifest = json.loads(package_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DshPluginError(f"DSH plugin {plugin_id!r} has invalid package.json at {package_json}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise DshPluginError(f"DSH plugin {plugin_id!r} package.json must be a JSON object: {package_json}")
    candidate = _resolve_export_target(manifest.get("exports"), top_level=True)
    if candidate is None and isinstance(manifest.get("module"), str):
        candidate = manifest["module"]
    if candidate is None and isinstance(manifest.get("main"), str):
        candidate = manifest["main"]
    return _resolve_declared_dir_entry(resolved_dir, candidate, plugin_id) if candidate is not None else None


def resolve_local_plugin_source(plugin: AgentPluginSpec) -> tuple[Path, Path, bool]:
    """Validate and resolve a local plugin file or directory and its relative entrypoint."""

    if plugin.path is None:
        raise DshPluginError(f"DSH plugin {plugin.id!r} has no local path")
    source = plugin.path.expanduser()
    if not source.exists():
        raise DshPluginError(f"DSH plugin {plugin.id!r} path does not exist: {source}")
    resolved = source.resolve()
    if resolved.is_file():
        if resolved.suffix.lower() not in SUPPORTED_PLUGIN_EXTENSIONS:
            raise DshPluginError(f"DSH plugin {plugin.id!r} file must end with .mjs, .js, or .cjs: {resolved}")
        return resolved, Path(resolved.name), False
    if not resolved.is_dir():
        raise DshPluginError(f"DSH plugin {plugin.id!r} path must be a regular file or directory: {resolved}")
    manifest_entry = _resolve_manifest_entry(resolved, plugin.id)
    if manifest_entry is not None:
        return resolved, manifest_entry, True
    for name in DEFAULT_DIR_ENTRYPOINTS:
        entry = (resolved / name).resolve()
        if entry.is_file():
            try:
                return resolved, entry.relative_to(resolved), True
            except ValueError as exc:
                raise DshPluginError(f"DSH plugin {plugin.id!r} entrypoint escapes plugin directory: {name!r}") from exc
    raise DshPluginError(
        f"DSH plugin {plugin.id!r} directory has no recognized entrypoint "
        f"(package.json exports/module/main or index.mjs/index.js/index.cjs): {resolved}"
    )


def _validate_single_plugin_spec(plugin: AgentPluginSpec, seen_ids: set[str], *, check_filesystem: bool) -> None:
    try:
        plugin_id = validate_plugin_id(plugin.id)
    except ValueError as exc:
        raise DshPluginError(str(exc)) from exc
    if plugin_id in seen_ids:
        raise DshPluginError(f"Duplicate DSH plugin id {plugin_id!r}; assign a unique 'id' to each plugin")
    seen_ids.add(plugin_id)
    if plugin.path is None and plugin.package is None and plugin.install is None:
        raise DshPluginError(f"DSH plugin {plugin_id!r} must specify 'path', 'package', or 'install'")
    if plugin.path is not None and (plugin.package is not None or plugin.install is not None):
        raise DshPluginError(f"DSH plugin {plugin_id!r} cannot combine 'path' with 'package' or 'install'")
    try:
        if plugin.package is not None:
            validate_plugin_package(plugin.package)
        if plugin.install is not None:
            validate_plugin_install(plugin.install)
    except ValueError as exc:
        raise DshPluginError(str(exc)) from exc
    if not check_filesystem:
        return
    if plugin.path is not None:
        resolve_local_plugin_source(plugin)
    if plugin.install is not None:
        local = parse_local_install_target(plugin.install)
        if local is not None and not local[1].expanduser().exists():
            raise DshPluginError(f"DSH plugin {plugin_id!r} install target does not exist: {local[1].expanduser()}")


def validate_plugin_specs(plugins: Sequence[AgentPluginSpec], *, check_filesystem: bool = True) -> None:
    """Validate structural invariants and, optionally, local filesystem targets."""

    seen_ids: set[str] = set()
    for plugin in plugins:
        _validate_single_plugin_spec(plugin, seen_ids, check_filesystem=check_filesystem)


def _stage_local_target(plugins_root: Path, plugin_id: str, source: Path, *, is_dir: bool) -> Path:
    plugins_root.mkdir(parents=True, exist_ok=True)
    target_dir = plugins_root / plugin_id
    resolved_root = plugins_root.resolve()
    resolved_target = target_dir.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise DshPluginError(f"DSH plugin {plugin_id!r} staging path escapes task home") from exc
    if target_dir.exists():
        shutil.rmtree(target_dir)
    if is_dir:
        shutil.copytree(source, target_dir, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        return target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    staged_file = target_dir / source.name
    shutil.copy2(source, staged_file)
    return staged_file


def provision_plugins(home_dir: Path, plugins: Sequence[AgentPluginSpec]) -> tuple[ProvisionedPlugin, ...]:
    """Validate and stage all configured plugins into one task-local ``DSH_HOME``."""

    if not plugins:
        return ()
    validate_plugin_specs(plugins, check_filesystem=True)
    plugins_root = home_dir / PLUGINS_DIR_NAME
    provisioned: list[ProvisionedPlugin] = []
    for plugin in plugins:
        if plugin.path is not None:
            source_root, rel_entry, is_dir = resolve_local_plugin_source(plugin)
            staged = _stage_local_target(plugins_root, plugin.id, source_root, is_dir=is_dir)
            staged_entry = staged / rel_entry if is_dir else staged
            mount_name = str(staged_entry).replace("\\", "/")
            provisioned.append(
                ProvisionedPlugin(
                    id=plugin.id,
                    mode="local_dir" if is_dir else "local_file",
                    source=str(source_root),
                    staged_path=staged_entry,
                    mount_name=mount_name,
                    config=dict(plugin.config),
                )
            )
            continue
        effective_install = plugin.install
        staged_install_path: Path | None = None
        if plugin.install is not None:
            local = parse_local_install_target(plugin.install)
            if local is not None:
                scheme, target = local
                resolved_target = target.expanduser().resolve()
                staged_install_path = _stage_local_target(
                    plugins_root, plugin.id, resolved_target, is_dir=resolved_target.is_dir()
                )
                effective_install = f"{scheme}{str(staged_install_path).replace(chr(92), '/')}"
        if plugin.package is not None:
            mode: PluginMode = "install_package" if effective_install is not None else "package"
            provisioned.append(
                ProvisionedPlugin(
                    id=plugin.id,
                    mode=mode,
                    source=plugin.install or plugin.package,
                    staged_path=staged_install_path,
                    mount_name=plugin.package,
                    install_spec=effective_install,
                    config=dict(plugin.config),
                )
            )
        elif effective_install is not None:
            provisioned.append(
                ProvisionedPlugin(
                    id=plugin.id,
                    mode="install",
                    source=plugin.install or effective_install,
                    staged_path=staged_install_path,
                    install_spec=effective_install,
                    config=dict(plugin.config),
                )
            )
        else:
            raise DshPluginError(f"DSH plugin {plugin.id!r} has neither package nor install specifier")
    return tuple(provisioned)


def build_plugins_patch(provisioned: Sequence[ProvisionedPlugin]) -> str:
    """Render Cordis patch operations for all mounted or configured task plugins."""

    insert_rows: list[dict[str, object]] = []
    override_rows: list[dict[str, object]] = []
    for item in provisioned:
        if item.mount_name is not None:
            row: dict[str, object] = {"id": item.id, "name": item.mount_name}
            if item.config:
                row["config"] = dict(item.config)
            insert_rows.append(row)
        elif item.config:
            override_rows.append({"id": item.id, "config": dict(item.config)})
    operations: list[dict[str, object]] = []
    if insert_rows:
        operations.append({"insert": insert_rows})
    operations.extend(override_rows)
    if not operations:
        return ""
    return "\n" + yaml.safe_dump(operations, allow_unicode=True, sort_keys=False)


def verify_effective_config_plugins(rows: object, provisioned: Sequence[ProvisionedPlugin]) -> None:
    """Verify every mounted/configured plugin is active in ``dsh --dump-config`` output."""

    required = [item for item in provisioned if item.requires_effective_config_row]
    if not required:
        return
    if not isinstance(rows, list):
        raise DshPluginError("DSH effective config did not return a plugin list")
    rows_by_id: dict[str, dict[str, object]] = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            rows_by_id[row["id"]] = row
    for item in required:
        matched = rows_by_id.get(item.id)
        if matched is None:
            raise DshPluginError(f"Configured DSH plugin {item.id!r} is missing from effective config")
        if str(matched.get("disabled", "")).lower() == "true":
            raise DshPluginError(f"Configured DSH plugin {item.id!r} is disabled in effective config")


def serialize_plugin_specs(plugins: Sequence[AgentPluginSpec]) -> list[dict[str, object]]:
    """Serialize plugin specs into a JSON-compatible manifest for Harbor adapters."""

    return [
        {
            "id": plugin.id,
            "path": str(plugin.path) if plugin.path is not None else None,
            "package": plugin.package,
            "install": plugin.install,
            "config": dict(plugin.config),
        }
        for plugin in plugins
    ]


def load_plugin_specs(path: Path) -> tuple[AgentPluginSpec, ...]:
    """Load serialized plugin specs written for a Harbor task execution."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise DshPluginError(f"Expected a JSON list in DSH plugin manifest: {path}")
    specs: list[AgentPluginSpec] = []
    for entry in raw:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise DshPluginError(f"Invalid DSH plugin manifest entry in {path}")
        raw_path = entry.get("path")
        raw_package = entry.get("package")
        raw_install = entry.get("install")
        raw_config = entry.get("config", {})
        if raw_path is not None and not isinstance(raw_path, str):
            raise DshPluginError(f"Invalid DSH plugin path in {path}")
        if raw_package is not None and not isinstance(raw_package, str):
            raise DshPluginError(f"Invalid DSH plugin package in {path}")
        if raw_install is not None and not isinstance(raw_install, str):
            raise DshPluginError(f"Invalid DSH plugin install spec in {path}")
        if not isinstance(raw_config, dict):
            raise DshPluginError(f"Invalid DSH plugin config in {path}")
        specs.append(
            AgentPluginSpec(
                id=entry["id"],
                path=Path(raw_path) if raw_path is not None else None,
                package=raw_package,
                install=raw_install,
                config=dict(raw_config),
            )
        )
    validate_plugin_specs(specs, check_filesystem=True)
    return tuple(specs)

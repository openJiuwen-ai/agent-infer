# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Validate, stage, and render Cordis plugin specs for task-local DSH instances.

Each benchmark task gets a private ``DSH_HOME`` and its own staged copy of any
local plugin under ``<DSH_HOME>/plugins/<plugin_id>/``. Concurrent tasks never
share mutable plugin state or write into the user's source plugin directory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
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
_MAX_TAR_MANIFEST_BYTES = 1_048_576
_PLUGIN_PREFIXES = ("dsh-plugin-", "cordis-plugin-")
_PLUGIN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SCOPED_PACKAGE_RE = re.compile(r"^@[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_BARE_PACKAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VERSIONED_PACKAGE_RE = re.compile(r"^(?:@[A-Za-z0-9._-]+/)?[A-Za-z0-9][A-Za-z0-9._-]*@[^\s]+$")

PluginMode = Literal["local_file", "local_dir", "package", "install", "install_package"]


class DshPluginError(RuntimeError):
    """Raised when a configured DSH plugin fails validation, staging, or loading."""


@dataclass(frozen=True)
class DeclaredBundleEntry:
    """Represent one Cordis plugin entry declared in a bundle's ``dsh.bundle.patch``."""

    id: str | None = None
    name: str | None = None
    disabled: bool = False
    conditional_disabled: bool = False


@dataclass(frozen=True)
class ResolvedPluginEntry:
    """Represent one active Cordis entry expected to load at DSH startup."""

    plugin_id: str
    entry_id: str
    entry_name: str | None = None
    conditional_disabled: bool = False
    has_explicit_id: bool = True

    def to_manifest_row(self) -> dict[str, object]:
        """Serialize one required plugin entry for ``agentbench-bridge`` startup checks."""

        return {
            "pluginId": self.plugin_id,
            "id": self.entry_id,
            "name": self.entry_name,
            "conditionalDisabled": self.conditional_disabled,
            "hasExplicitId": self.has_explicit_id,
        }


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
    package_name: str | None = None
    declared_entries: tuple[DeclaredBundleEntry, ...] = ()

    @property
    def requires_effective_config_row(self) -> bool:
        """Return whether ``--dump-config`` must contain an active row for this plugin."""

        return self.mount_name is not None or self.install_spec is not None or bool(self.config)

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


def _relative_symlink_escapes_root(rel_parent: Path, raw_target: str) -> bool:
    depth = len(rel_parent.parts)
    for part in Path(raw_target).parts:
        if part in ("", "."):
            continue
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        else:
            depth += 1
    return False


def _validate_single_symlink(resolved_root: Path, entry: Path, plugin_id: str) -> None:
    rel_entry = entry.relative_to(resolved_root).as_posix()
    try:
        raw_target = os.readlink(entry)
    except OSError as exc:
        raise DshPluginError(f"DSH plugin {plugin_id!r} contains unreadable symlink: {rel_entry}") from exc
    try:
        resolved_target = entry.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise DshPluginError(f"DSH plugin {plugin_id!r} contains broken or cyclic symlink: {rel_entry}") from exc
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise DshPluginError(f"DSH plugin {plugin_id!r} symlink escapes plugin directory: {rel_entry}") from exc
    if os.path.isabs(raw_target) or Path(raw_target).is_absolute():
        raise DshPluginError(f"DSH plugin {plugin_id!r} symlink must be relative to stay isolated: {rel_entry}")
    rel_parent = entry.parent.relative_to(resolved_root)
    if _relative_symlink_escapes_root(rel_parent, raw_target):
        raise DshPluginError(f"DSH plugin {plugin_id!r} symlink escapes plugin directory: {rel_entry}")


def validate_plugin_directory_symlinks(root: Path, plugin_id: str) -> None:
    """Reject broken, cyclic, absolute, or escaping symlinks inside a directory plugin."""

    resolved_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(resolved_root, topdown=True, followlinks=False):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for name in dirnames:
            if name == ".git":
                continue
            entry = current / name
            if entry.is_symlink():
                _validate_single_symlink(resolved_root, entry, plugin_id)
            else:
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            if name == ".git":
                continue
            entry = current / name
            if entry.is_symlink():
                _validate_single_symlink(resolved_root, entry, plugin_id)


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
    validate_plugin_directory_symlinks(resolved, plugin.id)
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


def _validate_plugin_filesystem(plugin: AgentPluginSpec, plugin_id: str) -> None:
    if plugin.path is not None:
        resolve_local_plugin_source(plugin)
    if plugin.install is None:
        return
    local = parse_local_install_target(plugin.install)
    if local is None:
        return
    target = local[1].expanduser()
    if not target.exists():
        raise DshPluginError(f"DSH plugin {plugin_id!r} install target does not exist: {target}")
    resolved_target = target.resolve()
    if resolved_target.is_dir():
        validate_plugin_directory_symlinks(resolved_target, plugin_id)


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
    if check_filesystem:
        _validate_plugin_filesystem(plugin, plugin_id)


def _paths_overlap(source: Path, target: Path) -> bool:
    resolved_source = source.resolve()
    resolved_target = target.resolve()
    return (
        resolved_target == resolved_source
        or resolved_target.is_relative_to(resolved_source)
        or resolved_source.is_relative_to(resolved_target)
    )


def _check_staging_overlap(source: Path, target: Path, plugin_id: str, *, target_label: str) -> None:
    if _paths_overlap(source, target):
        raise DshPluginError(
            f"DSH plugin {plugin_id!r} source directory ({source.resolve()}) overlaps with "
            f"{target_label} ({target.resolve()}); place benchmark output/result_dir outside the plugin source tree"
        )


def validate_plugin_staging_overlap(plugins: Sequence[AgentPluginSpec], output_dir: Path) -> None:
    """Reject local directory plugins whose source tree overlaps the benchmark output directory."""

    for plugin in plugins:
        if plugin.path is not None:
            source = plugin.path.expanduser()
            if source.exists() and source.resolve().is_dir():
                _check_staging_overlap(source, output_dir, plugin.id, target_label="task output directory")
        if plugin.install is not None:
            local = parse_local_install_target(plugin.install)
            if local is not None:
                target = local[1].expanduser()
                if target.exists() and target.resolve().is_dir():
                    _check_staging_overlap(target, output_dir, plugin.id, target_label="task output directory")


def validate_plugin_specs(
    plugins: Sequence[AgentPluginSpec],
    *,
    check_filesystem: bool = True,
    output_dir: Path | None = None,
) -> None:
    """Validate structural invariants and, optionally, local filesystem targets and output overlap."""

    seen_ids: set[str] = set()
    for plugin in plugins:
        _validate_single_plugin_spec(plugin, seen_ids, check_filesystem=check_filesystem)
    if check_filesystem and output_dir is not None:
        validate_plugin_staging_overlap(plugins, output_dir)


def _remove_existing_target(target_dir: Path) -> None:
    if target_dir.is_symlink() or target_dir.is_file():
        target_dir.unlink()
    elif target_dir.exists():
        shutil.rmtree(target_dir)


def stage_local_plugin_copy(plugins_root: Path, plugin_id: str, source: Path, *, is_dir: bool) -> Path:
    """Copy a validated local plugin file or directory (excluding ``.git``) into ``plugins_root``."""

    resolved_source = source.resolve()
    if is_dir:
        _check_staging_overlap(resolved_source, plugins_root / plugin_id, plugin_id, target_label="staging directory")
    plugins_root.mkdir(parents=True, exist_ok=True)
    target_dir = plugins_root / plugin_id
    resolved_root = plugins_root.resolve()
    resolved_target = target_dir.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise DshPluginError(f"DSH plugin {plugin_id!r} staging path escapes task home") from exc
    if is_dir:
        _check_staging_overlap(resolved_source, resolved_target, plugin_id, target_label="staging directory")
    _remove_existing_target(target_dir)
    if is_dir:
        validate_plugin_directory_symlinks(resolved_source, plugin_id)
        shutil.copytree(resolved_source, target_dir, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        try:
            validate_plugin_directory_symlinks(target_dir, plugin_id)
        except Exception:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise
        return target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    staged_file = target_dir / resolved_source.name
    shutil.copy2(resolved_source, staged_file)
    return staged_file


def _stage_local_target(plugins_root: Path, plugin_id: str, source: Path, *, is_dir: bool) -> Path:
    return stage_local_plugin_copy(plugins_root, plugin_id, source, is_dir=is_dir)


def _read_package_name_from_json(raw_text: str) -> str | None:
    try:
        manifest = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(manifest, dict):
        return None
    name = manifest.get("name")
    return name.strip() if isinstance(name, str) and name.strip() else None


def _read_tarball_package_name(archive_path: Path) -> str | None:
    if not tarfile.is_tarfile(archive_path):
        return None
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            for member in archive.getmembers():
                normalized = member.name.lstrip("./")
                parts = [part for part in normalized.split("/") if part]
                if not member.isfile() or not parts or parts[-1] != "package.json" or len(parts) > 2:
                    continue
                if member.size > _MAX_TAR_MANIFEST_BYTES:
                    return None
                extracted = archive.extractfile(member)
                if extracted is None:
                    return None
                return _read_package_name_from_json(extracted.read(_MAX_TAR_MANIFEST_BYTES).decode("utf-8"))
    except (OSError, tarfile.TarError, UnicodeDecodeError):
        return None
    return None


def resolve_install_package_name(spec: str | None) -> str | None:
    """Resolve the declared npm package name for a local or registry ``install`` specifier."""

    if not spec:
        return None
    local = parse_local_install_target(spec)
    if local is not None:
        target = local[1].expanduser()
        if target.is_dir():
            manifest_path = target / "package.json"
            if manifest_path.is_file():
                try:
                    return _read_package_name_from_json(manifest_path.read_text(encoding="utf-8"))
                except OSError:
                    return None
            return None
        return _read_tarball_package_name(target) if target.is_file() else None
    stripped = spec.removeprefix("npm:")
    if stripped.startswith(("github:", "git+", "http://", "https://")):
        return None
    if stripped.startswith("@"):
        rest = stripped[1:]
        pkg = "@" + (rest.split("@", 1)[0] if "@" in rest else rest)
        return pkg if _SCOPED_PACKAGE_RE.fullmatch(pkg) else None
    pkg = stripped.split("@", 1)[0]
    return pkg if _BARE_PACKAGE_RE.fullmatch(pkg) else None


def parse_effective_config_yaml(raw_yaml: str) -> list[object]:
    """Parse ``dsh --dump-config`` YAML with ``yaml.BaseLoader`` so ``!!js`` tags stay plain text."""

    try:
        parsed = yaml.load(raw_yaml, Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        raise DshPluginError(f"DSH effective config is not valid YAML: {exc}") from exc
    if not isinstance(parsed, list):
        raise DshPluginError("DSH effective config did not return a plugin list")
    return parsed


def _disabled_flags(raw_disabled: object) -> tuple[bool, bool]:
    """Classify a Cordis ``disabled`` field into ``(statically_disabled, conditional_js)``."""

    if raw_disabled is None:
        return False, False
    if isinstance(raw_disabled, bool):
        return raw_disabled, False
    text = str(raw_disabled).strip()
    if not text or text.lower() == "false":
        return False, False
    if text.lower() == "true":
        return True, False
    return False, True


def _extract_bundle_patch_paths(manifest: object) -> list[str]:
    if not isinstance(manifest, dict):
        return []
    dsh_section = manifest.get("dsh")
    if not isinstance(dsh_section, dict):
        return []
    bundle_section = dsh_section.get("bundle")
    if not isinstance(bundle_section, dict):
        return []
    raw_patch = bundle_section.get("patch")
    if isinstance(raw_patch, str) and raw_patch.strip():
        return [raw_patch.strip()]
    if isinstance(raw_patch, list):
        return [item.strip() for item in raw_patch if isinstance(item, str) and item.strip()]
    return []


def _append_declared_entries(
    entries: list[DeclaredBundleEntry],
    raw_items: object,
    *,
    parent_disabled: bool = False,
    parent_conditional: bool = False,
) -> None:
    if not isinstance(raw_items, list):
        return
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        row_disabled, row_conditional = _disabled_flags(raw.get("disabled"))
        eff_disabled = parent_disabled or row_disabled
        eff_conditional = (not eff_disabled) and (parent_conditional or row_conditional)
        is_group = str(raw.get("group", "")).strip().lower() == "true"
        if is_group and isinstance(raw.get("config"), list):
            _append_declared_entries(
                entries,
                raw["config"],
                parent_disabled=eff_disabled,
                parent_conditional=eff_conditional,
            )
            continue
        raw_id = raw.get("id")
        raw_name = raw.get("name")
        entry_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
        entry_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
        if entry_id is None and entry_name is None:
            continue
        entries.append(
            DeclaredBundleEntry(
                id=entry_id,
                name=entry_name,
                disabled=eff_disabled,
                conditional_disabled=eff_conditional,
            )
        )


def _collect_bundle_patch_entries(patch_texts: Sequence[str]) -> tuple[DeclaredBundleEntry, ...]:
    entries: list[DeclaredBundleEntry] = []
    for raw_text in patch_texts:
        try:
            ops = yaml.load(raw_text, Loader=yaml.BaseLoader)
        except yaml.YAMLError:
            continue
        if not isinstance(ops, list):
            continue
        for op in ops:
            if not isinstance(op, dict):
                continue
            if "insert" in op:
                _append_declared_entries(entries, op.get("insert"))
                continue
            target_id = op.get("id")
            if not isinstance(target_id, str) or not target_id.strip():
                continue
            cleaned_id = target_id.strip()
            if str(op.get("remove", "")).strip().lower() == "true":
                entries = [entry for entry in entries if entry.id != cleaned_id]
                continue
            if "disabled" in op:
                disabled, conditional = _disabled_flags(op.get("disabled"))
                entries = [
                    replace(entry, disabled=disabled, conditional_disabled=conditional)
                    if entry.id == cleaned_id
                    else entry
                    for entry in entries
                ]
    return tuple(entries)


def resolve_bundle_declared_entries_from_dir(package_dir: Path) -> tuple[DeclaredBundleEntry, ...]:
    """Read declared Cordis entries from a bundle package's ``dsh.bundle.patch`` files."""

    resolved_dir = package_dir.resolve()
    manifest_path = resolved_dir / "package.json"
    if not manifest_path.is_file():
        return ()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    patch_relpaths = _extract_bundle_patch_paths(manifest)
    if not patch_relpaths:
        return ()
    patch_texts: list[str] = []
    for relpath in patch_relpaths:
        candidate = (resolved_dir / relpath).resolve()
        if not candidate.is_relative_to(resolved_dir) or not candidate.is_file():
            continue
        try:
            patch_texts.append(candidate.read_text(encoding="utf-8"))
        except OSError:
            continue
    return _collect_bundle_patch_entries(patch_texts)


def _read_tarball_bundle_entries(archive_path: Path) -> tuple[DeclaredBundleEntry, ...]:
    if not tarfile.is_tarfile(archive_path):
        return ()
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            members = [m for m in archive.getmembers() if m.isfile()]
            pkg_member = None
            pkg_prefix: list[str] = []
            for member in members:
                parts = [p for p in member.name.lstrip("./").split("/") if p]
                if parts and parts[-1] == "package.json" and len(parts) <= 2:
                    pkg_member = member
                    pkg_prefix = parts[:-1]
                    break
            if pkg_member is None or pkg_member.size > _MAX_TAR_MANIFEST_BYTES:
                return ()
            extracted = archive.extractfile(pkg_member)
            if extracted is None:
                return ()
            manifest = json.loads(extracted.read(_MAX_TAR_MANIFEST_BYTES).decode("utf-8"))
            patch_relpaths = _extract_bundle_patch_paths(manifest)
            if not patch_relpaths:
                return ()
            member_map: dict[tuple[str, ...], tarfile.TarInfo] = {}
            for member in members:
                member_parts = tuple(p for p in member.name.lstrip("./").split("/") if p)
                if member_parts and ".." not in member_parts:
                    member_map[member_parts] = member
            patch_texts: list[str] = []
            for relpath in patch_relpaths:
                rel_parts = [p for p in relpath.replace("\\", "/").lstrip("./").split("/") if p]
                if not rel_parts or ".." in rel_parts:
                    continue
                target_member = member_map.get(tuple(pkg_prefix + rel_parts))
                if target_member is None or target_member.size > _MAX_TAR_MANIFEST_BYTES:
                    continue
                patch_stream = archive.extractfile(target_member)
                if patch_stream is not None:
                    patch_texts.append(patch_stream.read(_MAX_TAR_MANIFEST_BYTES).decode("utf-8"))
            return _collect_bundle_patch_entries(patch_texts)
    except (OSError, tarfile.TarError, UnicodeDecodeError, json.JSONDecodeError):
        return ()


def resolve_install_bundle_entries(spec: str | None) -> tuple[DeclaredBundleEntry, ...]:
    """Resolve declared Cordis entries from a local ``link:`` or ``file:`` bundle package."""

    if not spec:
        return ()
    local = parse_local_install_target(spec)
    if local is None:
        return ()
    target = local[1].expanduser()
    if target.is_dir():
        return resolve_bundle_declared_entries_from_dir(target)
    if target.is_file():
        return _read_tarball_bundle_entries(target)
    return ()


def read_profile_bundles(home_dir: Path, profile: str = "headless") -> tuple[str, ...]:
    """Read ``dsh.profile.bundles`` from ``<home_dir>/profiles/<profile>/package.json``."""

    manifest_path = home_dir / "profiles" / profile / "package.json"
    if not manifest_path.is_file():
        return ()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    if not isinstance(manifest, dict):
        return ()
    dsh_section = manifest.get("dsh")
    profile_section = dsh_section.get("profile") if isinstance(dsh_section, dict) else None
    bundles = profile_section.get("bundles") if isinstance(profile_section, dict) else None
    if not isinstance(bundles, list):
        return ()
    return tuple(item.strip() for item in bundles if isinstance(item, str) and item.strip())


def enrich_installed_bundle_entries(
    home_dir: Path,
    plugin: ProvisionedPlugin,
    before_bundles: Sequence[str],
    profile: str = "headless",
) -> ProvisionedPlugin:
    """Inspect a newly installed package in ``<DSH_HOME>/profiles/<profile>/node_modules`` for ``dsh.bundle.patch``."""

    after_bundles = read_profile_bundles(home_dir, profile=profile)
    added_bundles = [name for name in after_bundles if name not in set(before_bundles)]
    candidate_names: list[str] = []
    if len(added_bundles) == 1:
        candidate_names.append(added_bundles[0])
    if plugin.package_name and plugin.package_name not in candidate_names:
        candidate_names.append(plugin.package_name)
    for name in added_bundles:
        if name not in candidate_names:
            candidate_names.append(name)

    node_modules = home_dir / "profiles" / profile / "node_modules"
    resolved_pkg = plugin.package_name
    declared_entries = plugin.declared_entries
    for pkg_name in candidate_names:
        pkg_dir = node_modules / Path(*pkg_name.split("/"))
        if pkg_dir.is_dir():
            if resolved_pkg is None:
                resolved_pkg = pkg_name
            found = resolve_bundle_declared_entries_from_dir(pkg_dir)
            if found:
                declared_entries = found
                resolved_pkg = pkg_name
                break
    if resolved_pkg == plugin.package_name and declared_entries == plugin.declared_entries:
        return plugin
    return replace(plugin, package_name=resolved_pkg, declared_entries=declared_entries)


def _provision_local_path_plugin(plugins_root: Path, plugin: AgentPluginSpec) -> ProvisionedPlugin:
    source_root, rel_entry, is_dir = resolve_local_plugin_source(plugin)
    staged = _stage_local_target(plugins_root, plugin.id, source_root, is_dir=is_dir)
    staged_entry = staged / rel_entry if is_dir else staged
    mount_name = str(staged_entry).replace("\\", "/")
    return ProvisionedPlugin(
        id=plugin.id,
        mode="local_dir" if is_dir else "local_file",
        source=str(source_root),
        staged_path=staged_entry,
        mount_name=mount_name,
        config=dict(plugin.config),
    )


def _stage_install_spec(plugins_root: Path, plugin_id: str, install_spec: str) -> tuple[str, Path | None]:
    local = parse_local_install_target(install_spec)
    if local is None:
        return install_spec, None
    scheme, target = local
    resolved_target = target.expanduser().resolve()
    staged_path = _stage_local_target(plugins_root, plugin_id, resolved_target, is_dir=resolved_target.is_dir())
    return f"{scheme}{str(staged_path).replace(chr(92), '/')}", staged_path


def _provision_single_plugin(plugins_root: Path, plugin: AgentPluginSpec) -> ProvisionedPlugin:
    if plugin.path is not None:
        return _provision_local_path_plugin(plugins_root, plugin)
    effective_install = plugin.install
    staged_install_path: Path | None = None
    package_name = resolve_install_package_name(plugin.install) if plugin.install is not None else None
    declared_entries = resolve_install_bundle_entries(plugin.install) if plugin.install is not None else ()
    if plugin.install is not None:
        effective_install, staged_install_path = _stage_install_spec(plugins_root, plugin.id, plugin.install)
    if plugin.package is not None:
        mode: PluginMode = "install_package" if effective_install is not None else "package"
        return ProvisionedPlugin(
            id=plugin.id,
            mode=mode,
            source=plugin.install or plugin.package,
            staged_path=staged_install_path,
            mount_name=plugin.package,
            install_spec=effective_install,
            config=dict(plugin.config),
            package_name=package_name,
            declared_entries=declared_entries,
        )
    if effective_install is not None:
        return ProvisionedPlugin(
            id=plugin.id,
            mode="install",
            source=plugin.install or effective_install,
            staged_path=staged_install_path,
            install_spec=effective_install,
            config=dict(plugin.config),
            package_name=package_name,
            declared_entries=declared_entries,
        )
    raise DshPluginError(f"DSH plugin {plugin.id!r} has neither package nor install specifier")


def provision_plugins(home_dir: Path, plugins: Sequence[AgentPluginSpec]) -> tuple[ProvisionedPlugin, ...]:
    """Validate and stage all configured plugins into one task-local ``DSH_HOME``."""

    if not plugins:
        return ()
    validate_plugin_specs(plugins, check_filesystem=True)
    plugins_root = home_dir / PLUGINS_DIR_NAME
    return tuple(_provision_single_plugin(plugins_root, plugin) for plugin in plugins)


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


def _add_package_candidates(candidates: set[str], pkg: str) -> None:
    candidates.add(pkg)
    sanitized = _sanitize_derived_id(pkg.lstrip("@").replace("/", "-"))
    if sanitized:
        candidates.add(sanitized)
    unscoped = pkg.split("/", 1)[1] if "/" in pkg else pkg
    candidates.add(unscoped)
    for prefix in _PLUGIN_PREFIXES:
        if unscoped.startswith(prefix) and len(unscoped) > len(prefix):
            candidates.add(unscoped.removeprefix(prefix))


def _add_remote_spec_candidates(candidates: set[str], spec: str) -> None:
    if spec.startswith("github:"):
        repo_ref = spec.removeprefix("github:").split("#", 1)[0].split("?", 1)[0].strip("/")
        if repo_ref:
            candidates.add(repo_ref)
            candidates.add(f"@{repo_ref}")
            derived = _sanitize_derived_id(repo_ref.replace("/", "-"))
            if derived:
                candidates.add(derived)
            if "/" in repo_ref:
                candidates.add(repo_ref.split("/", 1)[1])
        return
    if spec.startswith(("git+", "http://", "https://")):
        cleaned = spec.split("#", 1)[0].split("?", 1)[0].rstrip("/")
        tail = cleaned.rsplit("/", 1)[-1]
        for suffix in (".git", ".tar.gz", ".tgz"):
            if tail.endswith(suffix):
                tail = tail[: -len(suffix)]
        if tail:
            candidates.add(tail)


def _install_row_candidates(item: ProvisionedPlugin) -> frozenset[str]:
    candidates: set[str] = {item.id}
    if item.install_spec:
        candidates.add(item.install_spec)
        _add_remote_spec_candidates(candidates, item.install_spec)
    if item.source:
        candidates.add(item.source)
        _add_remote_spec_candidates(candidates, item.source)
    if item.staged_path is not None:
        candidates.add(str(item.staged_path).replace("\\", "/"))
        if item.staged_path.name:
            candidates.add(item.staged_path.name)
    pkg = (
        item.package_name
        or resolve_install_package_name(item.install_spec)
        or resolve_install_package_name(item.source)
    )
    if pkg:
        _add_package_candidates(candidates, pkg)
    candidates.discard("")
    candidates.difference_update(RESERVED_PLUGIN_IDS)
    return frozenset(candidates)


def _match_exact_id_row(
    dict_rows: Sequence[tuple[int, dict[str, object]]],
    claimed: set[int],
    plugin_id: str,
) -> tuple[int, dict[str, object]] | tuple[None, None]:
    for index, row in dict_rows:
        if index not in claimed and row.get("id") == plugin_id:
            return index, row
    return None, None


def _match_install_only_row(
    dict_rows: Sequence[tuple[int, dict[str, object]]],
    claimed: set[int],
    item: ProvisionedPlugin,
    reserved_ids: frozenset[str],
) -> tuple[int, dict[str, object]] | tuple[None, None]:
    exact = _match_exact_id_row(dict_rows, claimed, item.id)
    if exact[1] is not None:
        return exact
    candidates = _install_row_candidates(item)
    if item.package_name:
        for index, row in dict_rows:
            row_id = row.get("id")
            if index in claimed or (isinstance(row_id, str) and row_id in reserved_ids):
                continue
            if row.get("name") == item.package_name:
                return index, row
    for field_name in ("name", "id"):
        for index, row in dict_rows:
            row_id = row.get("id")
            if index in claimed or (isinstance(row_id, str) and row_id in reserved_ids):
                continue
            value = row.get(field_name)
            if isinstance(value, str) and value in candidates:
                return index, row
    return None, None


def _flatten_effective_rows(
    rows: Sequence[object],
    *,
    parent_disabled: bool = False,
    parent_conditional: bool = False,
) -> list[tuple[int, dict[str, object], bool, bool]]:
    """Flatten top-level and ``cordis:group`` nested rows while preserving effective disabled state."""

    flat: list[tuple[int, dict[str, object], bool, bool]] = []

    def _walk(items: Sequence[object], inherited_disabled: bool, inherited_conditional: bool) -> None:
        for row in items:
            if not isinstance(row, dict):
                continue
            row_disabled, row_conditional = _disabled_flags(row.get("disabled"))
            eff_disabled = inherited_disabled or row_disabled
            eff_conditional = (not eff_disabled) and (inherited_conditional or row_conditional)
            flat.append((len(flat), row, eff_disabled, eff_conditional))
            if str(row.get("group", "")).strip().lower() == "true" and isinstance(row.get("config"), list):
                _walk(row["config"], eff_disabled, eff_conditional)

    _walk(rows, parent_disabled, parent_conditional)
    return flat


def _match_declared_bundle_entry(
    flat_rows: Sequence[tuple[int, dict[str, object], bool, bool]],
    claimed: set[int],
    declared: DeclaredBundleEntry,
    reserved_ids: frozenset[str],
) -> tuple[int, dict[str, object], bool, bool] | None:
    if declared.id is not None and declared.name is not None:
        for entry in flat_rows:
            index, row, _, _ = entry
            if index not in claimed and row.get("id") == declared.id and row.get("name") == declared.name:
                return entry
    if declared.id is not None:
        for entry in flat_rows:
            index, row, _, _ = entry
            if index not in claimed and row.get("id") == declared.id:
                return entry
    if declared.name is not None:
        for entry in flat_rows:
            index, row, _, _ = entry
            row_id = row.get("id")
            if index in claimed or (isinstance(row_id, str) and row_id in reserved_ids):
                continue
            if row.get("name") == declared.name:
                return entry
    return None


def _row_to_resolved_entry(
    plugin_id: str,
    row: dict[str, object],
    *,
    conditional_disabled: bool,
    has_explicit_id: bool = True,
) -> ResolvedPluginEntry:
    raw_id = row.get("id")
    raw_name = row.get("name")
    entry_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else plugin_id
    entry_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
    return ResolvedPluginEntry(
        plugin_id=plugin_id,
        entry_id=entry_id,
        entry_name=entry_name,
        conditional_disabled=conditional_disabled,
        has_explicit_id=has_explicit_id,
    )


def _assert_flat_row_active(
    item: ProvisionedPlugin,
    matched: tuple[int, dict[str, object], bool, bool] | None,
    *,
    entry_label: str | None = None,
) -> tuple[int, dict[str, object], bool]:
    label = f"{item.id!r} (entry {entry_label!r})" if entry_label else repr(item.id)
    if matched is None:
        raise DshPluginError(f"Configured DSH plugin {label} is missing from effective config")
    index, row, eff_disabled, eff_conditional = matched
    if eff_disabled:
        raise DshPluginError(f"Configured DSH plugin {label} is disabled in effective config")
    return index, row, eff_conditional


def check_profile_plugin_ids(raw_yaml: str, specs: Sequence[AgentPluginSpec]) -> None:
    """Do not let a custom entry silently replace a built-in Cordis entry."""
    rows = _flatten_effective_rows(parse_effective_config_yaml(raw_yaml))
    occupied = {row["id"] for _, row, _, _ in rows if isinstance(row.get("id"), str)}
    for spec in specs:
        if spec.id in occupied:
            raise DshPluginError(f"DSH plugin ID {spec.id!r} already exists in the headless profile")


def verify_effective_config_plugins(
    rows: object, provisioned: Sequence[ProvisionedPlugin]
) -> tuple[ResolvedPluginEntry, ...]:
    """Verify every provisioned plugin is active in ``dsh --dump-config`` and return resolved entries."""

    required = [item for item in provisioned if item.requires_effective_config_row]
    if not required:
        return ()
    if not isinstance(rows, list):
        raise DshPluginError("DSH effective config did not return a plugin list")
    flat_rows = _flatten_effective_rows(rows)
    dict_rows = [(index, row) for index, row, _, _ in flat_rows]
    flat_by_index = dict(enumerate(flat_rows))
    claimed: set[int] = set()
    resolved: list[ResolvedPluginEntry] = []

    exact_items = [item for item in required if item.mount_name is not None or bool(item.config)]
    install_only_items = [item for item in required if item.mount_name is None and not item.config]
    for item in exact_items:
        matched_index, _ = _match_exact_id_row(dict_rows, claimed, item.id)
        matched = flat_by_index.get(matched_index) if matched_index is not None else None
        index, row, eff_conditional = _assert_flat_row_active(item, matched)
        claimed.add(index)
        resolved.append(_row_to_resolved_entry(item.id, row, conditional_disabled=eff_conditional))

    reserved_ids = RESERVED_PLUGIN_IDS | frozenset(item.id for item in exact_items)
    for item in install_only_items:
        if item.declared_entries:
            active_declared = [entry for entry in item.declared_entries if not entry.disabled]
            if not active_declared:
                raise DshPluginError(
                    f"Configured DSH plugin bundle {item.id!r} declares no active entries in dsh.bundle.patch"
                )
            for declared in active_declared:
                entry_label = declared.id or declared.name
                matched = _match_declared_bundle_entry(flat_rows, claimed, declared, reserved_ids)
                index, row, eff_conditional = _assert_flat_row_active(item, matched, entry_label=entry_label)
                claimed.add(index)
                resolved.append(
                    _row_to_resolved_entry(
                        item.id,
                        row,
                        conditional_disabled=eff_conditional or declared.conditional_disabled,
                        has_explicit_id=declared.id is not None,
                    )
                )
            continue
        matched_index, _ = _match_install_only_row(dict_rows, claimed, item, reserved_ids)
        if matched_index is None:
            raise DshPluginError(
                f"DSH plugin {item.id!r} missing from effective config after install: "
                "no active dsh.bundle.patch entry found. Add package: to mount the installed plugin."
            )
        matched = flat_by_index.get(matched_index) if matched_index is not None else None
        index, row, eff_conditional = _assert_flat_row_active(item, matched)
        claimed.add(index)
        resolved.append(_row_to_resolved_entry(item.id, row, conditional_disabled=eff_conditional))
    return tuple(resolved)


def write_required_plugins_manifest(path: Path, entries: Sequence[ResolvedPluginEntry]) -> None:
    """Write the resolved Cordis plugin entries required by ``agentbench-bridge`` before model requests."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [entry.to_manifest_row() for entry in entries]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _format_load_failure_message(base: str, stderr_tail: str) -> str:
    detail = stderr_tail.strip()
    return f"{base}\n{detail}" if detail else base


def verify_plugin_load_report(
    report_path: Path,
    expected: Sequence[ResolvedPluginEntry],
    *,
    stderr_tail: str = "",
) -> None:
    """Fail closed unless DSH confirmed every required plugin activated before model execution."""

    if not expected:
        return
    if not report_path.is_file():
        raise DshPluginError(
            _format_load_failure_message(
                "DSH did not confirm configured plugins loaded before execution",
                stderr_tail,
            )
        )
    try:
        raw = report_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DshPluginError(f"Cannot read DSH plugin load report: {exc}") from exc
    verify_plugin_load_payload(raw, expected, stderr_tail=stderr_tail)


def verify_plugin_load_payload(raw: str, expected: Sequence[ResolvedPluginEntry], *, stderr_tail: str = "") -> None:
    """Both local and Harbor runs require evidence for each configured plugin."""
    if not raw.strip():
        raise DshPluginError(
            _format_load_failure_message("DSH did not confirm configured plugins loaded before execution", stderr_tail)
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DshPluginError(
            _format_load_failure_message(f"Invalid DSH plugin load report: {exc}", stderr_tail)
        ) from exc
    if not isinstance(payload, dict):
        raise DshPluginError(_format_load_failure_message("Malformed DSH plugin load report", stderr_tail))
    if payload.get("ok") is not True:
        error = str(payload.get("error") or "One or more configured DSH plugins failed to activate")
        raise DshPluginError(_format_load_failure_message(error, stderr_tail))

    rows = payload.get("plugins")
    if not isinstance(rows, list):
        raise DshPluginError(
            _format_load_failure_message("DSH plugin load report is missing 'plugins' entries", stderr_tail)
        )
    dict_rows = [row for row in rows if isinstance(row, dict)]
    claimed_rows: set[int] = set()
    active_by_plugin: dict[str, int] = {}
    for item in expected:
        matched_row: dict[str, object] | None = None
        for idx, row in enumerate(dict_rows):
            if idx in claimed_rows:
                continue
            if item.has_explicit_id and row.get("id") == item.entry_id:
                matched_row = row
                claimed_rows.add(idx)
                break
            if (
                not item.has_explicit_id
                and row.get("pluginId") == item.plugin_id
                and item.entry_name is not None
                and (row.get("expectedName") == item.entry_name or row.get("actualName") == item.entry_name)
            ):
                matched_row = row
                claimed_rows.add(idx)
                break
        if matched_row is None:
            raise DshPluginError(
                _format_load_failure_message(
                    f"Configured DSH plugin {item.plugin_id!r} (entry {item.entry_id!r}) missing from load report",
                    stderr_tail,
                )
            )
        is_active = matched_row.get("active") is True
        is_disabled = matched_row.get("disabled") is True
        if is_active:
            active_by_plugin[item.plugin_id] = active_by_plugin.get(item.plugin_id, 0) + 1
            continue
        if item.conditional_disabled and is_disabled:
            continue
        raise DshPluginError(
            _format_load_failure_message(
                f"Configured DSH plugin {item.plugin_id!r} (entry {item.entry_id!r}, "
                f"module {matched_row.get('actualName') or item.entry_name!r}) failed to activate "
                f"(disabled={is_disabled}, fiberState={matched_row.get('fiberState')!r})",
                stderr_tail,
            )
        )
    for plugin_id in {item.plugin_id for item in expected}:
        if active_by_plugin.get(plugin_id, 0) < 1:
            raise DshPluginError(
                _format_load_failure_message(
                    f"Configured DSH plugin {plugin_id!r} had no active entries after startup",
                    stderr_tail,
                )
            )


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _resolve_configured_pnpm(explicit: str | None, search_path: str | None) -> Path | None:
    for configured, is_explicit in ((explicit, True), (os.environ.get("DSH_PNPM_EXECUTABLE"), False)):
        if not configured:
            continue
        found = shutil.which(configured, path=search_path)
        if found is not None:
            return Path(found)
        candidate = Path(configured).expanduser()
        if _is_executable_file(candidate):
            return candidate
        if is_explicit:
            raise DshPluginError(f"Configured pnpm executable not found or not executable: {configured!r}")
    return None


def _adjacent_pnpm_candidates(
    node_executable: Path | str | None,
    dsh_package: Path | str | None,
) -> list[Path]:
    candidates: list[Path] = []
    if node_executable is not None:
        node_path = Path(node_executable).expanduser()
        candidates.append(node_path.parent / "pnpm")
        candidates.append(node_path.resolve().parent / "pnpm")
    if dsh_package is not None:
        pkg_path = Path(dsh_package).expanduser().resolve()
        for parent in pkg_path.parents:
            if parent.name == "node_modules":
                candidates.append(parent.parent / "bin" / "pnpm")
                if parent.parent.name == "lib":
                    candidates.append(parent.parent.parent / "bin" / "pnpm")
                break
    return candidates


def find_host_pnpm(
    *,
    explicit: str | None = None,
    node_executable: Path | str | None = None,
    dsh_package: Path | str | None = None,
    search_path: str | None = None,
) -> Path | None:
    """Locate a host ``pnpm`` executable for DSH ``install``-mode plugins."""

    configured = _resolve_configured_pnpm(explicit, search_path)
    if configured is not None:
        return configured
    for candidate in _adjacent_pnpm_candidates(node_executable, dsh_package):
        if _is_executable_file(candidate):
            return candidate
    found_on_path = shutil.which("pnpm", path=search_path)
    return Path(found_on_path) if found_on_path is not None else None


def require_pnpm_on_path(search_path: str | None = None) -> Path:
    """Require ``pnpm`` on ``PATH`` before running ``dsh plugin add``."""

    found = shutil.which("pnpm", path=search_path)
    if found is None:
        raise DshPluginError(
            "DSH install-mode plugins require 'pnpm' on PATH for 'dsh plugin --profile headless add'; "
            "install pnpm and make it available on PATH"
        )
    return Path(found)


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

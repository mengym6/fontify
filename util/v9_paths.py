"""Logical root alias encoding, resolution, and portability assertions for Fontify v9."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

ALLOWED_ROOT_ALIASES = (
    "cp_root",
    "font_root",
    "src_root",
    "bcss_root",
    "mmh_root",
    "pkg_root",
)


def encode_alias_path(alias: str, rel_path: str | Path) -> str:
    """Encode a relative path under a logical root alias (`alias:<posix_rel>`)."""
    if alias not in ALLOWED_ROOT_ALIASES:
        raise ValueError(f"Unknown root alias: {alias}")
    rel = Path(rel_path).as_posix().lstrip("/")
    if rel.startswith("..") or "/../" in f"/{rel}/":
        raise ValueError(f"Relative path escapes root alias {alias}: {rel_path}")
    return f"{alias}:{rel}"


def split_alias_path(spec: str) -> tuple[str, str]:
    """Split `alias:<rel>` into `(alias, rel)` and reject raw absolute paths."""
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(f"Expected logical root alias path (`alias:<rel>`), got: {spec!r}")
    alias, rel = spec.split(":", 1)
    if alias not in ALLOWED_ROOT_ALIASES:
        raise ValueError(f"Unsupported root alias {alias!r} in {spec!r}")
    if rel.startswith("/") or rel.startswith("\\") or ".." in Path(rel).parts:
        raise ValueError(f"Unsafe relative path under {alias}: {spec!r}")
    return alias, rel


def resolve_alias_path(spec: str, roots: Mapping[str, str | Path]) -> Path:
    """Resolve `alias:<rel>` against a root mapping."""
    alias, rel = split_alias_path(spec)
    if alias not in roots or not roots[alias]:
        raise KeyError(f"Root alias {alias!r} missing from roots mapping")
    return Path(roots[alias]) / rel


def load_roots_from_config(config_path: str | Path, pkg_root: str | Path | None = None) -> Dict[str, Path]:
    """Load root alias mapping from a v9 config JSON."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    raw_roots = cfg.get("roots", cfg)
    out: Dict[str, Path] = {}
    for key in ("cp_root", "font_root", "src_root", "bcss_root", "mmh_root"):
        if key in raw_roots and raw_roots[key]:
            out[key] = Path(raw_roots[key])
    if pkg_root is not None:
        out["pkg_root"] = Path(pkg_root)
    elif "pkg_root" in raw_roots and raw_roots["pkg_root"]:
        out["pkg_root"] = Path(raw_roots["pkg_root"])
    return out


def build_roots_example() -> Dict[str, Any]:
    """Return portable placeholder roots mapping for `roots.example.json`."""
    return {
        "schema": "fontify-v9-roots-v1",
        "note": "Copy to a local untracked JSON (e.g. configs/v9_data_local.json) and fill machine-specific absolute paths.",
        "roots": {
            "cp_root": "/path/to/fontdata_runb_reviewed_no_leak",
            "font_root": "/path/to/fontdata_example/font",
            "src_root": "/path/to/fontdata_example/ttf/SourceHanSansSC-Regular",
            "bcss_root": "/path/to/fontdata_bcss",
            "mmh_root": "/path/to/fontdata_mmh",
            "pkg_root": ".",
        },
    }


def _scan_strings(obj: Any, path: str = "$") -> Iterable[tuple[str, str]]:
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _scan_strings(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _scan_strings(v, f"{path}[{i}]")


def find_forbidden_absolute_paths(
    obj: Any,
    forbidden_prefixes: Iterable[str] = ("/Users/", "/home/", "/root/", "/mnt/", "/Volumes/", "C:\\", "D:\\"),
) -> list[tuple[str, str]]:
    """Detect any hardcoded machine absolute paths inside JSON/JSONL structures."""
    bad: list[tuple[str, str]] = []
    prefixes = tuple(forbidden_prefixes)
    for loc, s in _scan_strings(obj):
        if any(p in s for p in prefixes):
            bad.append((loc, s))
    return bad


def assert_package_portable(pkg_dir: str | Path) -> None:
    """Verify no manifest/index/eval JSON or JSONL inside `pkg_dir` contains machine absolute paths."""
    pkg = Path(pkg_dir)
    prefixes = ("/Users/", "/home/", "/root/", "/mnt/", "/Volumes/", "C:\\", "D:\\")
    violations: list[str] = []
    for p in sorted(pkg.rglob("*")):
        if not p.is_file() or p.name == "roots.example.json":
            continue
        if p.suffix == ".json":
            text = p.read_text(encoding="utf-8")
            if any(pref in text for pref in prefixes):
                data = json.loads(text)
                for loc, val in find_forbidden_absolute_paths(data, prefixes):
                    violations.append(f"{p.relative_to(pkg)}:{loc} -> {val!r}")
        elif p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    if not any(pref in line for pref in prefixes):
                        continue
                    data = json.loads(line)
                    for loc, val in find_forbidden_absolute_paths(data, prefixes):
                        violations.append(f"{p.relative_to(pkg)}:{line_no}:{loc} -> {val!r}")
                        if len(violations) >= 20:
                            break
                    if len(violations) >= 20:
                        break
        if len(violations) >= 20:
            break
    if violations:
        raise ValueError(
            "Hardcoded machine absolute paths detected in dataset package:\n"
            + "\n".join(violations[:20])
        )

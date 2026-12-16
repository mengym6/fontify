#!/usr/bin/env python3
"""从 Google Drive (Fontify_Archive) 一键查询并拉回 Fontify 权重或数据集。

用法示例:
  python tools/restore_from_gdrive.py --list
  python tools/restore_from_gdrive.py --list model/
  python tools/restore_from_gdrive.py --get model/v8_130_best
  python tools/restore_from_gdrive.py --get dataset/runb_reviewed
  python tools/restore_from_gdrive.py --get model/v8_ep79 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "cloud_manifest.json"


def human_size(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        sys.exit(f"未找到映射清单：{MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def cmd_list(manifest: dict, keyword: str | None) -> None:
    items = manifest["items"]
    kw = (keyword or "").lower()
    rows = []
    for it in items:
        hay = f"{it['id']} {it['title']} {it['cloud_path']} {it['local_dir']}".lower()
        if kw and kw not in hay:
            continue
        rows.append(it)
    print(f"共匹配 {len(rows)} / {len(items)} 项（云端总目录：{manifest['root_folder_url']}）\n")
    print(f"{'ID':<42} {'模式':<7} {'大小':>10}  {'云端位置'}")
    print("-" * 115)
    for it in rows:
        print(f"{it['id']:<42} {it['mode']:<7} {human_size(it['size_bytes']):>10}  {it['cloud_path']}")


def restore_item(it: dict, *, dry_run: bool, target_override: str | None) -> None:
    file_id = it["drive_file_id"]
    expected_sha = it["sha256"]
    expected_size = int(it["size_bytes"])
    restore_target = Path(target_override) if target_override else Path(it["restore_path"])

    print(f"==> 条目: {it['id']} ({it['title']})")
    print(f"    云端路径: Fontify_Archive/{it['cloud_path']}")
    print(f"    云端链接: {it['drive_url']}")
    print(f"    预期大小: {human_size(expected_size)} | SHA-256: {expected_sha[:16]}...")
    print(f"    还原目标: {restore_target}")

    if dry_run:
        print("    [dry-run] 跳过下载与解压。\n")
        return

    if it["mode"] == "file":
        restore_target.parent.mkdir(parents=True, exist_ok=True)
        if restore_target.exists() and restore_target.stat().st_size == expected_size:
            if sha256_file(restore_target) == expected_sha:
                print("    [已存在且校验一致] 无需重复下载。\n")
                return
        tmp = restore_target.with_suffix(restore_target.suffix + ".downloading")
        tmp.unlink(missing_ok=True)
        subprocess.run(["gdrive", "readonly", "download", file_id, "--out", str(tmp)], check=True)
        got_sha = sha256_file(tmp)
        if got_sha != expected_sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 校验失败: expected={expected_sha}, got={got_sha}")
        tmp.replace(restore_target)
        print(f"    [完成] 已还原至 {restore_target}（SHA-256 校验通过）\n")
    elif it["mode"] == "tar_gz":
        restore_target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="fontify_restore_") as td:
            tar_file = Path(td) / it["cloud_name"]
            subprocess.run(["gdrive", "readonly", "download", file_id, "--out", str(tar_file)], check=True)
            got_sha = sha256_file(tar_file)
            if got_sha != expected_sha:
                raise RuntimeError(f"压缩包 SHA-256 校验失败: expected={expected_sha}, got={got_sha}")
            print("    [校验通过] 正在解压到目标目录...")
            subprocess.run(["tar", "-xzf", str(tar_file), "-C", str(restore_target)], check=True)
        print(f"    [完成] 已解压还原至 {restore_target}\n")
    else:
        raise ValueError(f"未知模式: {it['mode']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="从 Google Drive 拉回 Fontify 归档权重或数据集")
    ap.add_argument("--list", nargs="?", const="", default=None, metavar="KEYWORD", help="列出云端条目（可按关键字筛选）")
    ap.add_argument("--get", nargs="+", metavar="ITEM_ID", help="按条目 ID（或前缀）拉回并校验还原")
    ap.add_argument("--to", default=None, help="覆盖默认还原目标路径（仅限拉回单个条目时使用）")
    ap.add_argument("--dry-run", action="store_true", help="仅预览对应关系与目标路径，不执行下载")
    args = ap.parse_args()

    manifest = load_manifest()
    if args.list is not None:
        cmd_list(manifest, args.list)
        return
    if not args.get:
        ap.print_help()
        return

    by_id = {it["id"]: it for it in manifest["items"]}
    targets: list[dict] = []
    for req in args.get:
        if req in by_id:
            targets.append(by_id[req])
        else:
            matches = [it for it in manifest["items"] if it["id"].startswith(req)]
            if not matches:
                sys.exit(f"未找到匹配的条目 ID: {req}（请先运行 --list 查看可用 ID）")
            targets.extend(matches)

    if args.to and len(targets) > 1:
        sys.exit("--to 仅支持单个条目覆盖目标路径。")

    for it in targets:
        restore_item(it, dry_run=args.dry_run, target_override=args.to)


if __name__ == "__main__":
    main()

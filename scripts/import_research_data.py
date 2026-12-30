"""Copy the authoritative research files into data/raw (read-only on the source).

Usage:
    python -m scripts.import_research_data --source "<path to the research folder>"

The source folder is never modified. A MANIFEST.json with SHA-256 checksums is
written next to the copies so every model run can be traced to exact inputs.
The first validation submissions listed in ``config.SUPERSEDED_FILES`` are never
overwritten; their checksums are recorded under "superseded".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src import config


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Research folder containing the workbooks")
    args = parser.parse_args()
    source = Path(args.source)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    protected = set(config.SUPERSEDED_FILES.values())
    clash = protected & {target for _, target in config.SOURCE_FILES.values()}
    if clash:
        raise SystemExit(f"Import would overwrite superseded evidence files: {sorted(clash)}")

    manifest = {"imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": {}, "superseded": {}}
    for name, (rel, target_name) in config.SOURCE_FILES.items():
        src = source / rel
        if not src.exists():
            raise SystemExit(f"Missing source file: {src}")
        dst = config.RAW_DIR / target_name
        shutil.copy2(src, dst)
        manifest["files"][name] = {
            "source_relative_path": rel,
            "copied_to": str(dst.relative_to(config.REPO_ROOT)) if dst.is_relative_to(config.REPO_ROOT) else str(dst),
            "sha256": sha256(dst),
            "source_modified": datetime.fromtimestamp(src.stat().st_mtime).isoformat(timespec="seconds"),
            "bytes": dst.stat().st_size,
        }
        print(f"copied {rel} -> {dst}")
    for name, file_name in config.SUPERSEDED_FILES.items():
        kept = config.RAW_DIR / file_name
        if kept.exists():
            manifest["superseded"][name] = {
                "file": file_name,
                "sha256": sha256(kept),
                "modified": datetime.fromtimestamp(kept.stat().st_mtime).isoformat(timespec="seconds"),
                "bytes": kept.stat().st_size,
                "note": "first submission of 10 Dec 2026; kept as evidence, not used by the pipeline",
            }
    (config.RAW_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written to {config.RAW_DIR / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()

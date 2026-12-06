"""Backup and restore of the runtime data (SQLite databases + snapshots).

    findmystuff backup                      # -> backups/findmystuff-YYYYmmdd-HHMMSS.tar.gz
    findmystuff backup --out /mnt/usb/fms.tar.gz --keep 7
    findmystuff restore backups/findmystuff-20261206-101500.tar.gz

Backups are safe to take while the server is running: each database is copied with SQLite's online
backup API, which produces a consistent copy even while the pipeline is writing. Restore checks the
archive first (no paths escaping the data folder, every database passes ``PRAGMA integrity_check``),
and moves the current data aside instead of deleting it, so a bad restore can be undone.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

MANIFEST = "manifest.json"
FORMAT = 1


def _copy_db(src: Path, dst: Path) -> None:
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    try:
        d = sqlite3.connect(dst)
        try:
            s.backup(d)
        finally:
            d.close()
    finally:
        s.close()


def _integrity_ok(db: Path) -> bool:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    except sqlite3.DatabaseError:
        return False
    finally:
        c.close()


def create_backup(data_dir: str | Path, out: str | Path | None = None, keep: int | None = None) -> Path:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data folder {data_dir} does not exist")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(out) if out else Path("backups") / f"findmystuff-{stamp}.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fms-backup-") as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        dbs = sorted(data_dir.glob("*.db"))
        for db in dbs:
            _copy_db(db, stage / db.name)
        snaps = data_dir / "snapshots"
        if snaps.is_dir():
            shutil.copytree(snaps, stage / "snapshots")
        manifest = {"format": FORMAT, "created": time.time(), "databases": [d.name for d in dbs]}
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2))
        partial = out.with_name(out.name + ".partial")
        with tarfile.open(partial, "w:gz") as tar:
            for f in sorted(stage.rglob("*")):
                tar.add(f, arcname=str(f.relative_to(stage)), recursive=False)
        partial.replace(out)  # only a complete archive ever gets the final name

    if keep:
        old = sorted(out.parent.glob("findmystuff-*.tar.gz"))
        for f in old[:-keep]:
            f.unlink()
    return out


def _safe_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for m in tar.getmembers():
        p = PurePosixPath(m.name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"unsafe path in backup: {m.name}")
        if not (m.isfile() or m.isdir()):
            raise ValueError(f"unsupported entry in backup: {m.name}")
        members.append(m)
    return members


def restore_backup(archive: str | Path, data_dir: str | Path) -> dict:
    archive, data_dir = Path(archive), Path(data_dir)
    with tempfile.TemporaryDirectory(prefix="fms-restore-") as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        with tarfile.open(archive, "r:gz") as tar:
            members = _safe_members(tar)
            try:
                tar.extractall(stage, members=members, filter="data")
            except TypeError:  # Python without extraction filters; members were already checked above
                tar.extractall(stage, members=members)
        manifest_file = stage / MANIFEST
        if not manifest_file.is_file():
            raise ValueError("not a FindMyStuff backup (no manifest.json)")
        manifest = json.loads(manifest_file.read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported backup format {manifest.get('format')}")
        for name in manifest.get("databases", []):
            db = stage / name
            if not db.is_file() or not _integrity_ok(db):
                raise ValueError(f"database {name} in the backup is missing or damaged")
        manifest_file.unlink()

        moved_to = None
        if data_dir.exists() and any(data_dir.iterdir()):
            moved_to = data_dir.with_name(f"{data_dir.name}.before-restore-{time.strftime('%Y%m%d-%H%M%S')}")
            data_dir.rename(moved_to)
        data_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage, data_dir)
    return {"restored": manifest.get("databases", []), "previous_data_moved_to": str(moved_to) if moved_to else None}

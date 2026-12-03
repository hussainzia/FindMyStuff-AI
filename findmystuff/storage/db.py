"""SQLite persistence for objects, locations, sightings, events and settings.

A single connection is shared behind a re-entrant lock: the vision pipeline
writes from a background thread while the API reads. WAL mode lets readers
proceed while a write is in progress.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    class_name TEXT NOT NULL,
    color TEXT DEFAULT '#3b82f6',
    aliases TEXT DEFAULT '[]',
    prototype BLOB,
    n_features INTEGER DEFAULT 0,
    registered_from TEXT DEFAULT 'manual',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS object_state (
    object_id INTEGER PRIMARY KEY REFERENCES objects(id) ON DELETE CASCADE,
    x REAL, y REAL,
    zone TEXT,
    confidence REAL DEFAULT 0,
    last_seen REAL,
    first_seen REAL,
    last_detection_conf REAL,
    status TEXT DEFAULT 'unknown',
    snapshot_path TEXT,
    source TEXT,
    updated_at REAL
);
CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id INTEGER NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    x REAL, y REAL,
    zone TEXT,
    confidence REAL,
    match_score REAL,
    box TEXT,
    source TEXT
);
CREATE INDEX IF NOT EXISTS idx_sightings_obj_ts ON sightings(object_id, ts);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id INTEGER REFERENCES objects(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    type TEXT NOT NULL,
    from_zone TEXT,
    to_zone TEXT,
    distance_cm REAL,
    confidence REAL,
    source TEXT,
    details TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_obj ON events(object_id, ts);
CREATE TABLE IF NOT EXISTS zones (
    name TEXT PRIMARY KEY COLLATE NOCASE,
    polygon TEXT NOT NULL,
    color TEXT,
    kind TEXT,
    aliases TEXT DEFAULT '[]',
    sort INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def _feat_to_blob(feature) -> bytes | None:
    if feature is None:
        return None
    return np.asarray(feature, dtype=np.float32).tobytes()


def _blob_to_feat(blob) -> np.ndarray | None:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32).astype(float)


class Database:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # ------------------------------------------------------------------ utils
    def _q(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def _x(self, sql: str, params: tuple = ()) -> int:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur.lastrowid

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ---------------------------------------------------------------- objects
    def add_object(self, name: str, class_name: str, color: str = "#3b82f6",
                   aliases: list[str] | None = None, prototype=None,
                   registered_from: str = "manual") -> int:
        oid = self._x(
            "INSERT INTO objects (name, class_name, color, aliases, prototype, n_features, registered_from, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (name.strip(), class_name.strip(), color, json.dumps(aliases or []), _feat_to_blob(prototype),
             0 if prototype is None else 1, registered_from, time.time()),
        )
        self._x("INSERT INTO object_state (object_id, status, updated_at) VALUES (?, 'unknown', ?)", (oid, time.time()))
        return oid

    def update_object(self, object_id: int, **fields) -> None:
        allowed = {"name", "class_name", "color", "aliases"}
        sets, vals = [], []
        for k, v in fields.items():
            if k in allowed and v is not None:
                sets.append(f"{k} = ?")
                vals.append(json.dumps(v) if k == "aliases" else v)
        if sets:
            self._x(f"UPDATE objects SET {', '.join(sets)} WHERE id = ?", (*vals, object_id))

    def set_prototype(self, object_id: int, prototype, n_features: int) -> None:
        self._x("UPDATE objects SET prototype = ?, n_features = ? WHERE id = ?",
                (_feat_to_blob(prototype), n_features, object_id))

    def delete_object(self, object_id: int) -> None:
        self._x("DELETE FROM objects WHERE id = ?", (object_id,))

    def _object_row(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        d["aliases"] = json.loads(d.get("aliases") or "[]")
        d["prototype"] = _blob_to_feat(d.get("prototype"))
        return d

    def list_objects(self, with_prototype: bool = False) -> list[dict]:
        rows = self._q(
            "SELECT o.*, s.x, s.y, s.zone, s.confidence, s.last_seen, s.first_seen, s.last_detection_conf,"
            " s.status, s.snapshot_path, s.source FROM objects o LEFT JOIN object_state s ON s.object_id = o.id"
            " ORDER BY o.id"
        )
        out = []
        for r in rows:
            d = self._object_row(r)
            if not with_prototype:
                d.pop("prototype", None)
            out.append(d)
        return out

    def get_object(self, object_id: int, with_prototype: bool = False) -> dict | None:
        rows = self._q(
            "SELECT o.*, s.x, s.y, s.zone, s.confidence, s.last_seen, s.first_seen, s.last_detection_conf,"
            " s.status, s.snapshot_path, s.source FROM objects o LEFT JOIN object_state s ON s.object_id = o.id"
            " WHERE o.id = ?", (object_id,))
        if not rows:
            return None
        d = self._object_row(rows[0])
        if not with_prototype:
            d.pop("prototype", None)
        return d

    def find_object_by_name(self, name: str) -> dict | None:
        rows = self._q("SELECT id FROM objects WHERE name = ?", (name,))
        return self.get_object(rows[0]["id"]) if rows else None

    # ------------------------------------------------------------------ state
    def update_state(self, object_id: int, **fields) -> None:
        allowed = {"x", "y", "zone", "confidence", "last_seen", "first_seen", "last_detection_conf",
                   "status", "snapshot_path", "source"}
        sets, vals = [], []
        for k, v in fields.items():
            if k in allowed:
                sets.append(f"{k} = ?")
                vals.append(float(v) if isinstance(v, np.floating) else v)
        sets.append("updated_at = ?")
        vals.append(time.time())
        self._x(f"UPDATE object_state SET {', '.join(sets)} WHERE object_id = ?", (*vals, object_id))

    # -------------------------------------------------------------- sightings
    def add_sighting(self, object_id: int, ts: float, x: float, y: float, zone: str | None,
                     confidence: float, match_score: float, box, source: str) -> None:
        self._x(
            "INSERT INTO sightings (object_id, ts, x, y, zone, confidence, match_score, box, source)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (object_id, ts, float(x), float(y), zone, float(confidence), float(match_score),
             json.dumps([round(float(v), 1) for v in box]), source),
        )

    def sightings(self, object_id: int, since: float | None = None, limit: int = 500) -> list[dict]:
        if since is None:
            rows = self._q("SELECT * FROM sightings WHERE object_id = ? ORDER BY ts DESC LIMIT ?", (object_id, limit))
        else:
            rows = self._q("SELECT * FROM sightings WHERE object_id = ? AND ts >= ? ORDER BY ts DESC LIMIT ?",
                           (object_id, since, limit))
        out = []
        for r in rows:
            d = dict(r)
            d["box"] = json.loads(d["box"]) if d["box"] else None
            out.append(d)
        return out

    def zone_dwell(self, object_id: int) -> dict[str, int]:
        """Number of recorded sightings per zone (the object's habits)."""
        rows = self._q("SELECT zone, COUNT(*) AS n FROM sightings WHERE object_id = ? AND zone IS NOT NULL"
                       " GROUP BY zone", (object_id,))
        return {r["zone"]: r["n"] for r in rows}

    # ----------------------------------------------------------------- events
    def add_event(self, object_id: int | None, ts: float, type_: str, from_zone=None, to_zone=None,
                  distance_cm=None, confidence=None, source: str = "camera", details: dict | None = None) -> int:
        return self._x(
            "INSERT INTO events (object_id, ts, type, from_zone, to_zone, distance_cm, confidence, source, details)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (object_id, ts, type_, from_zone, to_zone,
             None if distance_cm is None else float(distance_cm),
             None if confidence is None else float(confidence), source, json.dumps(details or {})),
        )

    def events(self, object_id: int | None = None, since: float | None = None, limit: int = 100,
               types: list[str] | None = None) -> list[dict]:
        sql = ("SELECT e.*, o.name AS object_name, o.color AS object_color FROM events e"
               " LEFT JOIN objects o ON o.id = e.object_id WHERE 1=1")
        params: list[Any] = []
        if object_id is not None:
            sql += " AND e.object_id = ?"
            params.append(object_id)
        if since is not None:
            sql += " AND e.ts >= ?"
            params.append(since)
        if types:
            sql += f" AND e.type IN ({','.join('?' * len(types))})"
            params.extend(types)
        sql += " ORDER BY e.ts DESC, e.id DESC LIMIT ?"
        params.append(limit)
        out = []
        for r in self._q(sql, tuple(params)):
            d = dict(r)
            d["details"] = json.loads(d.get("details") or "{}")
            out.append(d)
        return out

    def zone_transitions(self, object_id: int) -> list[tuple[str, str]]:
        rows = self._q("SELECT from_zone, to_zone FROM events WHERE object_id = ? AND type = 'moved'"
                       " AND from_zone IS NOT NULL AND to_zone IS NOT NULL ORDER BY ts", (object_id,))
        return [(r["from_zone"], r["to_zone"]) for r in rows]

    # ------------------------------------------------------------------ zones
    def zones(self) -> list[dict]:
        out = []
        for r in self._q("SELECT * FROM zones ORDER BY sort, name"):
            d = dict(r)
            d["polygon"] = json.loads(d["polygon"])
            d["aliases"] = json.loads(d.get("aliases") or "[]")
            d.pop("sort", None)
            out.append(d)
        return out

    def replace_zones(self, zones: list[dict]) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM zones")
            for i, z in enumerate(zones):
                self.conn.execute(
                    "INSERT INTO zones (name, polygon, color, kind, aliases, sort) VALUES (?, ?, ?, ?, ?, ?)",
                    (z["name"], json.dumps(z["polygon"]), z.get("color", "#6b7280"), z.get("kind", "surface"),
                     json.dumps(z.get("aliases", [])), i),
                )
            self.conn.commit()

    # --------------------------------------------------------------- settings
    def get_setting(self, key: str, default=None):
        rows = self._q("SELECT value FROM settings WHERE key = ?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def set_setting(self, key: str, value) -> None:
        self._x("INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)))

    # ------------------------------------------------------------ maintenance
    def prune_sightings(self, keep_days: float) -> int:
        cutoff = time.time() - keep_days * 86400
        with self._lock:
            cur = self.conn.execute("DELETE FROM sightings WHERE ts < ?", (cutoff,))
            self.conn.commit()
            return cur.rowcount

    def reset_memory(self, source: str | None = None) -> None:
        """Forget locations, sightings and events (objects and zones are kept)."""
        with self._lock:
            if source:
                self.conn.execute("DELETE FROM sightings WHERE source = ?", (source,))
                self.conn.execute("DELETE FROM events WHERE source = ?", (source,))
            else:
                self.conn.execute("DELETE FROM sightings")
                self.conn.execute("DELETE FROM events")
            self.conn.execute("UPDATE object_state SET x = NULL, y = NULL, zone = NULL, confidence = 0,"
                              " last_seen = NULL, first_seen = NULL, status = 'unknown', snapshot_path = NULL")
            self.conn.commit()

    def counts(self) -> dict:
        r = self._q("SELECT (SELECT COUNT(*) FROM objects) AS objects, (SELECT COUNT(*) FROM sightings) AS sightings,"
                    " (SELECT COUNT(*) FROM events) AS events")[0]
        return dict(r)

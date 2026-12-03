"""Turn parsed queries into structured answers and plain-English replies."""

from __future__ import annotations

import time

from ..storage.db import Database
from .memory import SpatialMemory, decayed_confidence
from .query import ParsedQuery, QueryParser
from .search import rank_zones


def fmt_time(ts: float | None, now: float | None = None) -> str:
    if not ts:
        return "never"
    now = time.time() if now is None else now
    lt, ln = time.localtime(ts), time.localtime(now)
    clock = time.strftime("%I:%M %p", lt).lstrip("0")
    if (lt.tm_year, lt.tm_yday) == (ln.tm_year, ln.tm_yday):
        return f"{clock} today"
    if now - ts < 6 * 86400:
        return f"{time.strftime('%A', lt)} at {clock}"
    return f"{time.strftime('%d %b %Y', lt)} at {clock}"


def fmt_ago(ts: float | None, now: float) -> str:
    if not ts:
        return "never"
    d = max(0, now - ts)
    if d < 60:
        return f"{int(d)} s ago"
    if d < 3600:
        return f"{int(d // 60)} min ago"
    if d < 86400:
        return f"{d / 3600:.1f} h ago"
    return f"{d / 86400:.1f} days ago"


def _be(name: str) -> str:
    """'was' or 'were' — plural-looking names (keys, glasses, headphones) take 'were'."""
    last = name.lower().split()[-1] if name.strip() else ""
    return "were" if last.endswith("s") and not last.endswith("ss") else "was"


def _pron(name: str) -> str:
    return "they haven't" if _be(name) == "were" else "it hasn't"


def _zone_phrase(zone: str | None) -> str:
    if not zone:
        return "somewhere outside the mapped zones"
    return f"the {zone.lower()}" if not zone.lower().startswith("the ") else zone.lower()


class QueryEngine:
    def __init__(self, db: Database, memory: SpatialMemory):
        self.db = db
        self.memory = memory

    def describe_object(self, obj: dict, now: float) -> dict:
        conf = decayed_confidence(obj.get("confidence") or 0.0, obj.get("last_seen"), now,
                                  self.memory.config.half_life_s)
        return {
            "id": obj["id"], "name": obj["name"], "class_name": obj["class_name"], "color": obj["color"],
            "zone": obj.get("zone"), "x": obj.get("x"), "y": obj.get("y"), "status": obj.get("status"),
            "last_seen": obj.get("last_seen"), "confidence": round(conf, 3), "source": obj.get("source"),
            "has_snapshot": bool(obj.get("snapshot_path")),
        }

    def lost_search(self, object_id: int) -> list[dict]:
        obj = self.db.get_object(object_id)
        if obj is None:
            return []
        vanish = None
        if obj.get("status") == "missing":
            ev = self.db.events(object_id=object_id, types=["missing"], limit=1)
            if ev:
                vanish = ev[0]["details"].get("vanish_xy")
        return rank_zones(self.db.zones(), obj.get("zone"), self.db.zone_dwell(object_id),
                          self.db.zone_transitions(object_id), obj.get("status") or "unknown", vanish)

    def answer(self, text: str, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        objects = self.db.list_objects()
        parser = QueryParser(objects, self.db.zones())
        q = parser.parse(text, now)
        handler = getattr(self, f"_{q.intent}")
        result = handler(q, objects, now)
        result.update({"intent": q.intent, "query": text})
        return result

    # ---------------------------------------------------------------- intents
    def _locate(self, q: ParsedQuery, objects, now) -> dict:
        by_id = {o["id"]: o for o in objects}
        lines, items = [], []
        for oid in q.object_ids:
            o = by_id[oid]
            d = self.describe_object(o, now)
            if not o.get("last_seen"):
                lines.append(f"I haven't seen your {o['name'].lower()} yet.")
                d["suggestions"] = self.lost_search(oid)[:3]
            elif o.get("status") == "missing":
                sugg = self.lost_search(oid)[:3]
                d["suggestions"] = sugg
                where = ", ".join(f"{s['zone'].lower()} ({s['probability']:.0%})" for s in sugg)
                lines.append(
                    f"Your {o['name'].lower()} {_be(o['name'])} last seen on {_zone_phrase(o.get('zone'))} at "
                    f"{fmt_time(o['last_seen'], now)}, but {_pron(o['name'])} been visible since. "
                    f"Most likely places: {where}."
                )
            else:
                lines.append(
                    f"Your {o['name'].lower()} {_be(o['name'])} last detected on {_zone_phrase(o.get('zone'))} at "
                    f"{fmt_time(o['last_seen'], now)} ({fmt_ago(o['last_seen'], now)}, confidence {d['confidence']:.0%})."
                )
            items.append(d)
        return {"answer": " ".join(lines), "objects": items}

    def _history(self, q: ParsedQuery, objects, now) -> dict:
        by_id = {o["id"]: o for o in objects}
        lines, items = [], []
        for oid in q.object_ids:
            o = by_id[oid]
            evs = list(reversed(self.db.events(object_id=oid, since=q.since, limit=50)))
            if not evs:
                lines.append(f"No recorded movements for your {o['name'].lower()}"
                             f"{' in that period' if q.since else ''}.")
            else:
                steps = []
                for e in evs:
                    when = fmt_time(e["ts"], now)
                    src, dst = (e["from_zone"] or "?").lower(), (e["to_zone"] or "?").lower()
                    if e["type"] in ("first_seen", "reappeared"):
                        steps.append(f"{e['type'].replace('_', ' ')} on {dst} at {when}")
                    elif e["type"] == "moved":
                        steps.append(f"moved {src} → {dst} at {when}")
                    elif e["type"] == "missing":
                        steps.append(f"went missing from {src} at {when}")
                lines.append(f"Your {o['name'].lower()}: " + "; ".join(steps) + ".")
            items.append({**self.describe_object(o, now), "events": evs})
        return {"answer": " ".join(lines), "objects": items}

    def _zone_contents(self, q: ParsedQuery, objects, now) -> dict:
        here = [self.describe_object(o, now) for o in objects
                if (o.get("zone") or "").lower() == q.zone.lower() and o.get("status") == "present"]
        if not here:
            return {"answer": f"I don't remember anything on {_zone_phrase(q.zone)} right now.", "objects": [],
                    "zone": q.zone}
        names = ", ".join(o["name"].lower() for o in here)
        return {"answer": f"On {_zone_phrase(q.zone)}: {names}.", "objects": here, "zone": q.zone}

    def _recent_changes(self, q: ParsedQuery, objects, now) -> dict:
        evs = self.db.events(since=q.since, limit=50, types=["moved", "missing", "reappeared", "first_seen"])
        if not evs:
            return {"answer": "Nothing has changed in that period.", "events": []}
        parts = []
        for e in evs[:8]:
            n = (e.get("object_name") or "something").lower()
            if e["type"] == "moved":
                parts.append(f"{n} moved to {(e['to_zone'] or '?').lower()} ({fmt_ago(e['ts'], now)})")
            elif e["type"] == "missing":
                parts.append(f"{n} went missing ({fmt_ago(e['ts'], now)})")
            else:
                parts.append(f"{n} appeared on {(e['to_zone'] or '?').lower()} ({fmt_ago(e['ts'], now)})")
        return {"answer": f"{len(evs)} change(s): " + "; ".join(parts) + ".", "events": evs}

    def _missing(self, q: ParsedQuery, objects, now) -> dict:
        miss = [self.describe_object(o, now) for o in objects if o.get("status") == "missing"]
        if not miss:
            return {"answer": "Nothing is currently marked as missing.", "objects": []}
        return {"answer": "Missing: " + ", ".join(
            f"{o['name'].lower()} (last on {(o['zone'] or '?').lower()})" for o in miss) + ".", "objects": miss}

    def _list(self, q: ParsedQuery, objects, now) -> dict:
        items = [self.describe_object(o, now) for o in objects]
        if not items:
            return {"answer": "I'm not tracking any objects yet. Register one from the dashboard.", "objects": []}
        return {"answer": f"I'm tracking {len(items)} object(s): " + ", ".join(o["name"].lower() for o in items) + ".",
                "objects": items}

    def _unknown(self, q: ParsedQuery, objects, now) -> dict:
        names = ", ".join(o["name"].lower() for o in objects[:6]) or "none registered yet"
        return {"answer": "I couldn't match that to an object or place. Try “Where are my keys?”, "
                          f"“What's on the study table?” or “What moved in the last hour?”. Known objects: {names}.",
                "objects": []}

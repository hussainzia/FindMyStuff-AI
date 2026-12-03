"""Offline natural-language queries over the spatial memory.

A small rule-based parser (no cloud, no LLM) turns questions into intents:

==================  ==============================================
Intent              Example
==================  ==============================================
``locate``          "Where are my keys?", "find wallet", "keys?"
``history``         "Where has my phone been today?", "history of glasses"
``zone_contents``   "What's on the study table?", "what is in the drawer"
``recent_changes``  "What moved in the last hour?", "what changed today"
``missing``         "What's missing?", "what have I lost"
``list``            "What do you track?", "list objects"
==================  ==============================================

Object and zone names are matched against registered names and aliases with
plural-insensitive exact matching first, then fuzzy matching
(``difflib`` ratio ≥ 0.75) so "where r my glases" still works.
"""

from __future__ import annotations

import difflib
import re
import time
from dataclasses import dataclass, field

_STOP = {"my", "the", "a", "an", "is", "are", "where", "did", "i", "put", "leave", "left", "last", "see", "seen",
         "find", "locate", "show", "me", "of", "for", "please", "can", "you", "what", "whats", "what's", "on",
         "in", "at", "has", "have", "been", "was", "were", "it", "they", "them", "today", "now", "r", "u",
         "history", "timeline", "and", "to", "be", "do", "does", "lately", "recently"}

_SYNONYMS = {
    "specs": "glasses", "spectacles": "glasses", "sunglasses": "glasses",
    "mobile": "phone", "cellphone": "phone", "smartphone": "phone", "cell": "phone",
    "purse": "wallet", "billfold": "wallet", "key": "keys", "keychain": "keys",
    "tv remote": "remote", "remote control": "remote", "earbuds": "headphones", "airpods": "headphones",
}


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _variants(name: str) -> set[str]:
    n = _norm(name)
    words = n.split()
    out = {n, " ".join(_singular(w) for w in words)}
    return {v for v in out if v}


@dataclass
class ParsedQuery:
    intent: str
    text: str
    object_ids: list[int] = field(default_factory=list)
    zone: str | None = None
    since: float | None = None
    terms: list[str] = field(default_factory=list)


class QueryParser:
    def __init__(self, objects: list[dict], zones: list[dict]):
        self.objects = objects
        self.zones = zones
        self._obj_index: dict[str, set[int]] = {}
        for o in objects:
            for alias in [o["name"], *o.get("aliases", [])]:
                for v in _variants(alias):
                    self._obj_index.setdefault(v, set()).add(o["id"])
        self._zone_index: dict[str, str] = {}
        for z in zones:
            for alias in [z["name"], *z.get("aliases", [])]:
                for v in _variants(alias):
                    self._zone_index[v] = z["name"]

    # ------------------------------------------------------------ matching
    def _apply_synonyms(self, text: str) -> str:
        for k, v in sorted(_SYNONYMS.items(), key=lambda kv: -len(kv[0])):
            text = re.sub(rf"\b{re.escape(k)}\b", v, text)
        return text

    def match_objects(self, text: str) -> list[int]:
        text = self._apply_synonyms(_norm(text))
        found: list[int] = []
        tokens = [_singular(w) for w in text.split()]
        joined = " " + " ".join(tokens) + " "
        # Longest names first so "car keys" beats "keys".
        for variant in sorted(self._obj_index, key=len, reverse=True):
            if f" {variant} " in joined:
                for oid in sorted(self._obj_index[variant]):
                    if oid not in found:
                        found.append(oid)
                joined = joined.replace(f" {variant} ", " ")
        if found:
            return found
        content = [t for t in tokens if t not in _STOP]
        vocab = list(self._obj_index)
        for i in range(len(content)):
            for j in (2, 1):
                phrase = " ".join(content[i:i + j])
                if not phrase:
                    continue
                hit = difflib.get_close_matches(phrase, vocab, n=1, cutoff=0.75)
                if hit:
                    for oid in sorted(self._obj_index[hit[0]]):
                        if oid not in found:
                            found.append(oid)
        return found

    def match_zone(self, text: str) -> str | None:
        text = _norm(text)
        tokens = " " + " ".join(_singular(w) for w in text.split()) + " "
        for variant in sorted(self._zone_index, key=len, reverse=True):
            if f" {variant} " in tokens:
                return self._zone_index[variant]
        content = " ".join(t for t in tokens.split() if t not in _STOP)
        hit = difflib.get_close_matches(content, list(self._zone_index), n=1, cutoff=0.75)
        return self._zone_index[hit[0]] if hit else None

    @staticmethod
    def parse_since(text: str, now: float) -> float | None:
        text = _norm(text)
        m = re.search(r"(?:last|past)\s+(\d+)?\s*(second|sec|minute|min|hour|hr|day)s?", text)
        if m:
            n = int(m.group(1) or 1)
            unit = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600, "day": 86400}[m.group(2)]
            return now - n * unit
        if "today" in text:
            lt = time.localtime(now)
            return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
        if "yesterday" in text:
            lt = time.localtime(now - 86400)
            return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
        return None

    # -------------------------------------------------------------- parsing
    def parse(self, text: str, now: float | None = None) -> ParsedQuery:
        now = time.time() if now is None else now
        t = _norm(text)
        since = self.parse_since(t, now)
        objs = self.match_objects(t)

        if re.search(r"\b(missing|lost|can'?t find|cannot find)\b", t) and not objs:
            return ParsedQuery("missing", text, since=since)
        if re.search(r"\b(list|track|tracking|all objects|everything you know|what do you (know|remember))\b", t) \
                and not objs:
            return ParsedQuery("list", text)
        if re.search(r"\b(moved|changed|happened|activity|new)\b", t) and not objs:
            return ParsedQuery("recent_changes", text, since=since or now - 3600)
        if objs and re.search(r"\b(history|timeline|been|movements?|moved|path|journey|today|yesterday|last \d+|past)\b", t):
            return ParsedQuery("history", text, object_ids=objs, since=since)
        if objs:
            return ParsedQuery("locate", text, object_ids=objs)
        zone = self.match_zone(t)
        if zone and re.search(r"\b(what|whats|what's|anything|which|show|on|in)\b", t):
            return ParsedQuery("zone_contents", text, zone=zone)
        return ParsedQuery("unknown", text, terms=[w for w in t.split() if w not in _STOP])

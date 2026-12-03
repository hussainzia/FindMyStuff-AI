import time

import pytest

from findmystuff.core.query import QueryParser

OBJECTS = [
    {"id": 1, "name": "Keys", "aliases": ["house keys"]},
    {"id": 2, "name": "Car keys", "aliases": []},
    {"id": 3, "name": "Glasses", "aliases": []},
    {"id": 4, "name": "Phone", "aliases": []},
    {"id": 5, "name": "Wallet", "aliases": []},
]
ZONES = [{"name": "Study table", "aliases": ["desk"]}, {"name": "Sofa", "aliases": ["couch"]}]


@pytest.fixture
def parser():
    return QueryParser(OBJECTS, ZONES)


@pytest.mark.parametrize("text,ids", [
    ("Where are my keys?", [1]),
    ("where is my wallet", [5]),
    ("find my car keys", [2]),
    ("where r my glases", [3]),          # typo
    ("where's my mobile", [4]),          # synonym
    ("where did I leave my specs", [3]),
    ("wallet?", [5]),
])
def test_locate(parser, text, ids):
    q = parser.parse(text)
    assert q.intent == "locate"
    assert q.object_ids == ids


def test_history(parser):
    q = parser.parse("Where has my phone been today?")
    assert q.intent == "history" and q.object_ids == [4] and q.since is not None


def test_zone_contents_with_alias(parser):
    q = parser.parse("What's on the desk?")
    assert q.intent == "zone_contents" and q.zone == "Study table"


def test_recent_changes_window(parser):
    now = time.time()
    q = parser.parse("What moved in the last 2 hours?", now)
    assert q.intent == "recent_changes"
    assert q.since == pytest.approx(now - 7200)


def test_missing_list_unknown(parser):
    assert parser.parse("What's missing?").intent == "missing"
    assert parser.parse("list everything you track").intent == "list"
    assert parser.parse("what is the meaning of life").intent == "unknown"

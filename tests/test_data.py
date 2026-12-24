import hashlib
import json
import zipfile

import pytest

from jlsql import data
from jlsql.data import SplitLocked, load_split, parse_schema

M = json.loads(data.MANIFEST.read_text(encoding="utf-8"))
needs_spider = pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")


def test_test_split_is_locked():
    with pytest.raises(SplitLocked):
        load_split("test")


@pytest.mark.parametrize("value", [False, None, 1, "True"])
def test_only_a_literal_true_unlocks_it(value):
    with pytest.raises(SplitLocked):
        load_split("test", final_test=value)


def test_unlocking_works_on_a_fake_zip(tmp_path, monkeypatch):
    """Checks the final-run path without ever opening the real dev file."""
    fake = tmp_path / "fake.zip"
    with zipfile.ZipFile(fake, "w") as z:
        z.writestr("spider_data/dev.json", json.dumps([{"db_id": "d", "question": "q", "query": "s"}]))
    monkeypatch.setattr(data, "ZIP", fake)
    assert [q.qid for q in load_split("test", final_test=True)] == ["test-00000"]


def test_splits_are_disjoint_by_database():
    assert not set(M["build_dbs"]) & set(M["tune_dbs"])
    assert not set(M["build"]) & set(M["tune"])
    assert sorted(M["build"] + M["tune"]) == list(range(7000))
    assert len(set(M["pilot_pool"])) == 800 and set(M["pilot_pool"]) <= set(M["build"])


@needs_spider
def test_manifest_matches_the_data():
    raw = (data.SPIDER / "train_spider.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == M["source_sha256"]
    assert {q.db_id for q in load_split("build")} == set(M["build_dbs"])
    assert {q.db_id for q in load_split("tune")} == set(M["tune_dbs"])


@needs_spider
def test_only_train_databases_are_unpacked():
    on_disk = {p.name for p in (data.SPIDER / "database").iterdir()}
    assert on_disk == set(M["build_dbs"]) | set(M["tune_dbs"]) == set(data.load_schemas())


def test_unknown_split():
    with pytest.raises(ValueError):
        load_split("dev")


def test_parse_schema_drops_star_and_shifts_keys():
    s = parse_schema({
        "db_id": "d", "table_names_original": ["singer", "concert"],
        "column_names_original": [[-1, "*"], [0, "id"], [0, "name"], [1, "name"], [1, "singer_id"]],
        "column_types": ["text", "number", "text", "text", "number"],
        "primary_keys": [1], "foreign_keys": [[4, 1]],
    })
    assert [c.full_name for c in s.columns] == ["singer.id", "singer.name", "concert.name", "concert.singer_id"]
    assert s.primary_keys == (0,) and s.foreign_keys == ((3, 0),)


@pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")
def test_extra_pilot_questions_come_from_build_only():
    ids = {s: [q.qid for q in data.load_split(s)] for s in ("pilot_pool", "pilot_extra", "build", "tune")}
    assert not set(ids["pilot_extra"]) & (set(ids["pilot_pool"]) | set(ids["tune"]))
    assert set(ids["pilot_pool"]) | set(ids["pilot_extra"]) | {"train-00000"} == set(ids["build"])

"""SQL runner and labeler, on a small database made here."""

import sqlite3

import pytest

from jlsql.data import Column, Schema
from jlsql.labeler import label_query
from jlsql.sqlrun import NotASelect, has_outer_order_by, run_select, same_result

SCHEMA = Schema("d", ("singer", "concert"), (
    Column("singer", "id", "number"), Column("singer", "name", "text"), Column("singer", "age", "number"),
    Column("concert", "singer_id", "number"), Column("concert", "name", "text")), (), ())


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "d.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE singer (id INTEGER, name TEXT, age INTEGER);
        CREATE TABLE concert (singer_id INTEGER, name TEXT);
        INSERT INTO singer VALUES (1, 'Ann', 30), (2, 'Bob', 40);
        INSERT INTO concert VALUES (1, 'Gala'), (2, 'Fest');""")
    conn.close()
    return path


@pytest.mark.parametrize("sql", [
    "DELETE FROM singer", "INSERT INTO singer VALUES (3, 'C', 1)", "DROP TABLE singer", "UPDATE singer SET age = 1",
    "PRAGMA writable_schema = 1", "ATTACH 'x.db' AS x", "", "SELECT load_extension('x')",
    "WITH a AS (SELECT 1) DELETE FROM singer",
])
def test_anything_but_a_select_is_refused(db, sql):
    before = db.read_bytes()
    with pytest.raises(NotASelect):
        run_select(db, sql)
    assert db.read_bytes() == before


def test_two_statements_never_run(db):
    before = db.read_bytes()
    assert run_select(db, "SELECT 1; DROP TABLE singer").status == "error"
    assert db.read_bytes() == before


def test_endless_query_times_out(db):
    sql = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    assert run_select(db, sql, timeout_s=0.3).status == "timeout"


def test_aliases_resolve_to_real_columns(db):
    r = run_select(db, "SELECT T2.name FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.singer_id")
    assert r.columns_read == {("concert", "name"), ("singer", "id"), ("concert", "singer_id")}


def test_same_result_rules():
    assert same_result(((1,), (2,)), ((2,), (1,)), ordered=False)
    assert not same_result(((1,), (2,)), ((2,), (1,)), ordered=True)
    assert same_result((("a", 1), ("b", 2)), ((2, "b"), (1, "a")), ordered=False)      # columns swapped
    assert not same_result(((1, 2), (2, 1)), ((1, 1), (2, 2)), ordered=False)          # rows really differ
    assert not same_result(((1,), (1,)), ((1,),), ordered=False)                       # duplicates count
    assert same_result(((0.1 + 0.2,),), ((0.3,),), ordered=False)


def test_outer_order_by():
    assert has_outer_order_by("SELECT a FROM t ORDER BY a")
    assert not has_outer_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)")
    assert not has_outer_order_by("SELECT a FROM t WHERE b = 'order by'")


@pytest.mark.parametrize("sql, label, extra", [
    ("SELECT name FROM singer", "correct", []),
    ("SELECT T1.name FROM singer AS T1", "correct", []),
    ("SELECT name FROM concert", "wrong_column", ["concert.name"]),        # right name, wrong table
    ("SELECT age FROM singer", "wrong_column", ["singer.age"]),
    ("SELECT name FROM singer WHERE id > 0", "correct", ["singer.id"]),    # extra column, same answer
    ("SELECT name FROM singer LIMIT 1", "other_wrong", []),
    ("SELECT * FROM singer", "other_wrong", []),                           # never names a column
    ("SELECT nope FROM singer", "invalid", []),
    ("DROP TABLE singer", "invalid", []),
    ("", "invalid", []),
])
def test_labels(db, sql, label, extra):
    got = label_query(db, SCHEMA, sql, "SELECT name FROM singer")
    assert got.label == label
    assert [SCHEMA.columns[i].full_name for i in got.extra] == extra


def test_gold_star_covers_every_column(db):
    got = label_query(db, SCHEMA, "SELECT id, name FROM singer", "SELECT * FROM singer")
    assert got.label == "other_wrong" and got.extra == ()


def test_broken_gold_and_empty_results_are_flagged(db):
    assert label_query(db, SCHEMA, "SELECT 1", "SELECT nope FROM singer").label == "gold_failed"
    assert label_query(db, SCHEMA, "SELECT age FROM singer WHERE id = 9", "SELECT name FROM singer WHERE id = 9").empty_result

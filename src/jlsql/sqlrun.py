"""Run one SELECT on a bundled SQLite database, read-only, and see which columns it used.

SQLite can call back before it touches anything (an "authorizer"). We use that twice:
  - safety: everything except reading is denied, on top of opening the file read-only;
  - columns: it names the real table and column behind every reference, so aliases like T1.name
    are resolved by SQLite itself instead of by our own SQL parser.
"""

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

from jlsql.data import SPIDER

ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
MAX_ROWS = 200_000


class NotASelect(ValueError):
    """The query is not a single read-only SELECT."""


@dataclass(frozen=True)
class Result:
    status: str  # "ok", "error" or "timeout"
    rows: tuple[tuple, ...] = ()
    columns_read: frozenset[tuple[str, str]] = frozenset()  # (table, column), lower case
    error: str = ""


def db_path(db_id: str) -> Path:
    return SPIDER / "database" / db_id / f"{db_id}.sqlite"


def run_select(path: Path, sql: str, *, timeout_s: float = 10.0) -> Result:
    if not re.match(r"\s*(select|with)\b", sql, re.IGNORECASE):
        raise NotASelect(sql[:80])
    read, denied = set(), []

    def authorize(action, arg1, arg2, _db, _source):
        if action not in ALLOWED or (action == sqlite3.SQLITE_FUNCTION and arg2 == "load_extension"):
            denied.append(action)
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and arg2:  # count(*) reports an empty column name
            read.add((arg1.lower(), arg2.lower()))
        return sqlite3.SQLITE_OK

    # A fresh connection each time: a cached statement would skip the authorizer.
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        conn.set_authorizer(authorize)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        rows = conn.execute(sql).fetchmany(MAX_ROWS + 1)
    except (sqlite3.Error, sqlite3.Warning) as e:
        if denied:
            raise NotASelect(sql[:80]) from e
        return Result("timeout" if "interrupted" in str(e) else "error", error=str(e))
    finally:
        conn.close()
    if len(rows) > MAX_ROWS:
        return Result("error", error=f"more than {MAX_ROWS} rows")
    return Result("ok", tuple(rows), frozenset(read))


def has_outer_order_by(sql: str) -> bool:
    """ORDER BY on the query itself, not only inside a subquery or a quoted string."""
    sql = re.sub(r"'[^']*'|\"[^\"]*\"", "", sql)
    while True:
        inner_removed = re.sub(r"\([^()]*\)", "", sql)
        if inner_removed == sql:
            return bool(re.search(r"\border\s+by\b", sql, re.IGNORECASE))
        sql = inner_removed


def same_result(got: tuple, gold: tuple, *, ordered: bool) -> bool:
    """Same rows, in any order unless `ordered`. The order of the output columns is ignored,
    as in Spider's official evaluator: SELECT a, b and SELECT b, a answer the same question."""
    def clean(rows):
        return [tuple(round(v, 6) if isinstance(v, float) else v for v in row) for row in rows]

    got, gold = clean(got), clean(gold)
    if len(got) != len(gold):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if len(got[0]) != width:
        return False
    match = (lambda a, b: a == b) if ordered else (lambda a, b: Counter(a) == Counter(b))
    if match(got, gold):
        return True
    # Try other column orders, but only those where each column holds the same values.
    got_cols, gold_cols = ([Counter(r[i] for r in rows) for i in range(width)] for rows in (got, gold))
    if width > 6 or any(c not in got_cols for c in gold_cols):
        return False
    return any(
        all(got_cols[p] == gold_cols[i] for i, p in enumerate(order))
        and match([tuple(r[p] for p in order) for r in got], gold)
        for order in permutations(range(width))
    )

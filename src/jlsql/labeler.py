"""Label one generated query against gold.

wrong_column = its result differs from gold AND it names a column gold doesn't use
(docs/DESIGN.md, Labels). Queries that fail to run get their own label: the study is about
queries that run but quietly use the wrong column.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from jlsql.data import Schema
from jlsql.sqlrun import NotASelect, has_outer_order_by, run_select, same_result

LABELS = (
    "correct",       # same result as gold
    "wrong_column",  # different result, and names a column gold doesn't use
    "other_wrong",   # different result, but every named column is also in gold
    "invalid",       # no SQL, not a SELECT, or SQLite refused it (e.g. no such column)
    "timeout",
    "gold_failed",   # gold itself doesn't run here, so nothing can be judged
)


@dataclass(frozen=True)
class Label:
    label: str
    written: tuple[int, ...] = ()  # schema columns the query names, as indices into schema.columns
    extra: tuple[int, ...] = ()    # the written columns that gold doesn't use: the wrong ones
    gold: tuple[int, ...] = ()     # schema columns gold uses
    empty_result: bool = False     # gold returns no rows, so a match says little
    error: str = ""


def names_in(sql: str) -> set[str]:
    """Every identifier written in the SQL, lower case. Text in single quotes is skipped."""
    sql = re.sub(r"'[^']*'", " ", sql)
    quoted = {next(filter(None, g)).lower() for g in re.findall(r'"([^"]+)"|`([^`]+)`|\[([^\]]+)\]', sql)}
    return quoted | {w.lower() for w in re.findall(r"\w+", sql)}


def label_query(db: Path, schema: Schema, sql: str, gold_sql: str, *, timeout_s: float = 10.0) -> Label:
    index = {(c.table.lower(), c.name.lower()): i for i, c in enumerate(schema.columns)}

    def used(result) -> set[int]:
        return {index[c] for c in result.columns_read if c in index}

    gold = run_select(db, gold_sql, timeout_s=timeout_s)
    if gold.status != "ok":
        return Label("gold_failed", error=gold.error)
    # SELECT * in gold counts as using every column, so naming one of them is never "extra".
    gold_used = used(gold)
    base = {"gold": tuple(sorted(gold_used)), "empty_result": not gold.rows}

    try:
        got = run_select(db, sql, timeout_s=timeout_s)
    except NotASelect:
        return Label("invalid", error="not a SELECT" if sql else "no SQL", **base)
    if got.status != "ok":
        return Label("timeout" if got.status == "timeout" else "invalid", error=got.error, **base)

    # SQLite says which columns were read; keep those the query names. This drops the columns
    # that SELECT * pulls in, which the model never wrote.
    names = names_in(sql)
    written = {i for i in used(got) if schema.columns[i].name.lower() in names}
    extra = written - gold_used
    if same_result(got.rows, gold.rows, ordered=has_outer_order_by(gold_sql)):
        label = "correct"
    else:
        label = "wrong_column" if extra else "other_wrong"
    return Label(label, tuple(sorted(written)), tuple(sorted(extra)), **base)

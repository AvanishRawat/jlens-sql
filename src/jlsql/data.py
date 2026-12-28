"""The only way to read Spider. The test split (Spider dev) is locked."""

import json
import zipfile
from dataclasses import dataclass

from jlsql.config import ROOT
from jlsql.hardness import hardness

SPIDER = ROOT / "data/spider"
MANIFEST = ROOT / "configs/split_manifest.json"
ZIP = ROOT / "data/raw/spider_data.zip"


class SplitLocked(RuntimeError):
    """Raised when code asks for the test split without final_test=True."""


@dataclass(frozen=True)
class Question:
    qid: str
    db_id: str
    question: str
    gold_sql: str
    hardness: str | None = None  # Spider's official level


@dataclass(frozen=True)
class Column:
    table: str
    name: str
    type: str

    @property
    def full_name(self) -> str:
        return f"{self.table}.{self.name}"


@dataclass(frozen=True)
class Schema:
    db_id: str
    tables: tuple[str, ...]
    columns: tuple[Column, ...]
    primary_keys: tuple[int, ...]              # indices into columns
    foreign_keys: tuple[tuple[int, int], ...]  # (column index, referenced column index)


def load_split(split: str, *, final_test: bool = False) -> list[Question]:
    """Return the questions of "pilot_pool", "pilot_extra", "build", "tune" or "test".

    "test" is Spider dev. It raises unless final_test=True, which only Avanish sets, once.
    """
    if split == "test":
        if final_test is not True:
            raise SplitLocked("Spider dev is the test split. Only the final run may load it.")
        with zipfile.ZipFile(ZIP) as z:
            rows = json.loads(z.read("spider_data/dev.json"))
        return [_question("test", i, r) for i, r in enumerate(rows)]
    if split not in ("pilot_pool", "pilot_extra", "build", "tune"):
        raise ValueError(f"unknown split {split!r}")
    indices = json.loads(MANIFEST.read_text(encoding="utf-8"))[split]
    rows = json.loads((SPIDER / "train_spider.json").read_text(encoding="utf-8"))
    return [_question("train", i, rows[i]) for i in indices]


def _question(source: str, i: int, row: dict) -> Question:
    return Question(f"{source}-{i:05d}", row["db_id"], row["question"], row["query"],
                    hardness(row["sql"]) if "sql" in row else None)


def load_schemas() -> dict[str, Schema]:
    """Schemas of the train databases only (dev schemas are never unpacked)."""
    rows = json.loads((SPIDER / "tables_train.json").read_text(encoding="utf-8"))
    return {r["db_id"]: parse_schema(r) for r in rows}


def parse_schema(row: dict) -> Schema:
    tables = tuple(row["table_names_original"])
    # Spider's column 0 is "*", which belongs to no table. Drop it and shift indices by one.
    columns = tuple(
        Column(tables[t], name, typ)
        for (t, name), typ in zip(row["column_names_original"], row["column_types"])
        if t >= 0
    )
    flat_keys = [k for pk in row["primary_keys"] for k in (pk if isinstance(pk, list) else [pk])]
    return Schema(
        row["db_id"],
        tables,
        columns,
        tuple(k - 1 for k in flat_keys),
        tuple((a - 1, b - 1) for a, b in row["foreign_keys"]),
    )

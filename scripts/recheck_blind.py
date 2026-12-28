"""Step 3 of docs/RECHECK.md: the sheet for the blind label check. Never opens a score file.

    python scripts/recheck_blind.py data/recheck/recheck_qwen3.5-2b

Writes data/recheck/blind_sheet.json (not in git: it holds Spider text). The judge answers in
data/recheck/verdicts.json, as {question ID: verdict}, before scripts/recheck_confirm.py is run.
"""

import json
import random
import sys
from pathlib import Path

from jlsql import recheck
from jlsql.data import load_schemas

VERDICTS = {
    "clear": "the wrong column is a real mistake, and the gold column is the one the question asks for",
    "gold": "gold is wrong, or the question allows both columns",
    "other": "the query is wrong for another reason, or the column makes no difference",
}


def main(run_dir: Path) -> None:
    schemas, sheet = load_schemas(), []
    records = {r["qid"]: r for r in recheck.fresh_records(run_dir)}
    for c in recheck.cases_of(list(records.values())):
        if not c.missing:
            continue  # only check 1 needs the gold column to be right
        r, schema = records[c.qid], schemas[c.db_id]
        tables = {t: [x.name for x in schema.columns if x.table == t] for t in schema.tables}
        sheet.append({"qid": c.qid, "question": r["question"], "gold": r["gold_sql"], "written": r["sql"],
                      "wrong_column": [schema.columns[i].full_name for i in c.wrong],
                      "gold_column": [schema.columns[i].full_name for i in c.missing], "tables": tables})
    random.Random(42).shuffle(sheet)
    out = run_dir.parent / "blind_sheet.json"
    out.write_text(json.dumps({"verdicts": VERDICTS, "cases": sheet}, indent=1), encoding="utf-8")
    print(f"{len(sheet)} cases to judge in {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

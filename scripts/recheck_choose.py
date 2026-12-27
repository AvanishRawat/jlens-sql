"""Step 1 of docs/RECHECK.md: choose one setup per check on the first 2,400 pilot questions.

    python scripts/recheck_choose.py data/pilot/pilot_qwen3.5-2b     # CPU only

Writes the choice to configs/recheck_setup.json and logs the run. It refuses to run twice, so the
setup can't be changed once fresh questions have been seen.
"""

import json
import sys
from pathlib import Path

from jlsql import pilot, recheck
from jlsql.config import ROOT, log_result, new_run
from jlsql.data import load_schemas

MODEL = "qwen3.5-2b"
OUT = ROOT / "configs/recheck_setup.json"


def main(run_dir: Path) -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists: the setup was chosen and is now fixed")
    records = pilot.load_records(run_dir)
    if len(records) != 2400:
        raise SystemExit(f"expected the 2,400 pilot questions in {run_dir}, found {len(records)}")
    # Only the question IDs come from cases_to_read: some of its copies carry a secondary label.
    was_read, schemas = {r["qid"] for r in pilot.cases_to_read(records)}, load_schemas()
    read = [r for r in records if r["qid"] in was_read]
    cases = [c for r in read if (c := recheck.make_case(schemas[r["db_id"]], r))]
    setups, raw = recheck.raw_scores(run_dir, MODEL, read)
    scores = recheck.remove_habit(raw, raw, {r["qid"]: r for r in read}, [c.qid for c in cases])
    result = recheck.choose(cases, scores, setups)
    result["cases"] = {"with_a_comparison": len(cases), "with_enough_other_questions": len(scores)}
    result["unnamed_tables"] = recheck.unnamed_tables(pilot.separation_cases(records), raw, setups, result["check1"]["setup"])
    log = new_run("recheck_choose", {"model": MODEL, "questions": len(records), "bars": [recheck.PLAN_BAR, recheck.GAIN_BAR],
                                     "min_other_questions": recheck.MIN_OTHERS, "status": "exploratory: chooses the setup"})
    log_result(log, result)
    OUT.write_text(json.dumps({"model": MODEL, "chosen_in": log.name, **{
        c: {k: result[c][k] for k in ("setup", "weights") if k in result[c]} for c in ("check1", "check2")}}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

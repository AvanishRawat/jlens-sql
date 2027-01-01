"""The follow-up's one result (step 3 of docs/FOLLOWUP.md), computed once.

    python scripts/followup_confirm.py data/lead_final/lead_final_qwen3.5-2b

Needs the finished Colab run and two sets of blind verdicts next to it, both as {question ID: verdict}:
verdicts.json (Claude, every compared query) and verdicts_avanish.json (Avanish, 20 drawn at random).
Refuses to run a second time.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from jlsql import followup, pilot
from jlsql.config import ROOT, log_result, new_run

HUMAN_CHECKED = 20


def main(run_dir: Path) -> None:
    if done := list((ROOT / "runs").glob("*_followup_confirm/run.json")):
        raise SystemExit(f"the result was already computed: {done[0]}")
    wanted, have = {q.qid for q in followup.tune_questions()}, {r["qid"] for r in pilot.load_records(run_dir)}
    if wanted != have:
        raise SystemExit(f"the run isn't complete: {len(have)} of {len(wanted)} questions")
    verdicts, human = (json.loads((run_dir.parent / name).read_text(encoding="utf-8")) for name in ("verdicts.json", "verdicts_avanish.json"))
    if len(human) != HUMAN_CHECKED or set(human) - set(verdicts):
        raise SystemExit(f"expected {HUMAN_CHECKED} human verdicts on judged queries, found {len(human)}")
    rows = [json.loads(line) for line in open(run_dir / "columns.jsonl", encoding="utf-8")]

    result = followup.confirm(rows, verdicts, np.load(followup.FROZEN))
    result["labels"] = {
        "claude": dict(Counter(verdicts.values())), "avanish": dict(Counter(human.values())),
        "same_verdict": sum(verdicts[q] == v for q, v in human.items()), "judged_by_both": len(human),
        "same_on_clear_or_not": sum((verdicts[q] == "clear") == (v == "clear") for q, v in human.items()),
    }
    result["verdict_by_question"] = {q: [v, human[q]] if q in human else [v] for q, v in verdicts.items()}
    config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"]
    log_result(new_run("followup_confirm", config), result)
    print(json.dumps({k: v for k, v in result.items() if k != "verdict_by_question"}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

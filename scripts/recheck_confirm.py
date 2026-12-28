"""Step 2's result (docs/RECHECK.md): the locked setups on fresh questions, computed once.

    python scripts/recheck_confirm.py data/recheck/recheck_qwen3.5-2b data/pilot/pilot_qwen3.5-2b

Needs the finished fresh run, the blind verdicts, and the pilot's scores, which give each column's
usual score. Refuses to run a second time.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from jlsql import pilot, recheck
from jlsql.config import ROOT, log_result, new_run


def main(fresh_dir: Path, pilot_dir: Path) -> None:
    if done := list((ROOT / "runs").glob("*_recheck_confirm/run.json")):
        raise SystemExit(f"the result was already computed: {done[0]}")
    chosen = json.loads((ROOT / "configs/recheck_setup.json").read_text(encoding="utf-8"))
    fresh = recheck.fresh_records(fresh_dir)
    cases = recheck.cases_of(fresh)
    verdicts = json.loads((fresh_dir.parent / "verdicts.json").read_text(encoding="utf-8"))
    if unjudged := {c.qid for c in cases if c.missing} - set(verdicts):
        raise SystemExit(f"{len(unjudged)} check 1 cases have no blind verdict yet")

    old = pilot.load_records(pilot_dir)
    was_read = {r["qid"] for r in pilot.cases_to_read(old)}
    old = [r for r in old if r["qid"] in was_read]
    setups, usual = recheck.raw_scores(pilot_dir, recheck.MODEL, old)
    ids = {c.qid for c in cases}
    fresh_setups, raw = recheck.raw_scores(fresh_dir, recheck.MODEL, [r for r in fresh if r["qid"] in ids])
    assert fresh_setups == setups
    scores = recheck.remove_habit(raw, usual, {r["qid"]: r for r in old + fresh}, sorted(ids))

    result = recheck.confirm(cases, scores, setups, chosen)
    clear = [c for c in cases if c.missing and c.qid in scores and verdicts[c.qid] == "clear"]
    s = chosen["check1"]["setup"]
    k = setups.index((s["lens"], s["layer"], s["method"], s["spelling"]))
    result["check1_blind_confirmed_only"] = recheck.result1(clear, scores, k) if clear else None
    result["blind_verdicts"] = dict(Counter(verdicts[c.qid] for c in cases if c.missing))
    result["cases"] = {"questions": len(fresh), "with_a_comparison": len(cases), "with_enough_other_questions": len(scores)}
    result["verdict_by_question"] = {c.qid: verdicts[c.qid] for c in cases if c.missing}
    log = new_run("recheck_confirm", {"model": recheck.MODEL, "setups": chosen, "bars": [recheck.PLAN_BAR, recheck.GAIN_BAR],
                                      "judge": "Claude (Opus 5.6), scores hidden. Not a human check"})
    log_result(log, result)
    print(json.dumps({k: v for k, v in result.items() if k != "verdict_by_question"}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

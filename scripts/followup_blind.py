"""The follow-up's blind label check (step 3 of docs/FOLLOWUP.md). Never opens the scores.

    python scripts/followup_blind.py data/lead_final/lead_final_qwen3.5-2b

Writes two files next to the run (not in git: they hold Spider text):
  blind_sheet.json   every compared query, for Claude, who answers in verdicts.json
  label_sheet.html   20 of them drawn at random, for Avanish. Its button saves verdicts_avanish.json
"""

import html
import json
import random
import sys
from pathlib import Path

from jlsql import pilot, probe, recheck
from jlsql.data import load_schemas
from jlsql.models import load_tokenizer

HUMAN_CHECKED, SEED = 20, 42
VERDICTS = {
    "clear": ("Real mistake", "The marked column is wrong for this question."),
    "gold": ("Not really wrong", "The marked column is fine too, or the reference query is the one that's wrong."),
    "other": ("Wrong for another reason", "The query is wrong, but not because of the marked column."),
}
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Label check</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:820px;margin:0 auto;padding:24px 16px 120px;color:#191919;background:#fff}
section{border-top:1px solid #ddd;padding:24px 0}h2{font-size:18px;margin:0 0 8px}pre{background:#f5f5f5;padding:10px;white-space:pre-wrap;border-radius:6px;margin:4px 0 12px}
.q{font-size:18px;font-weight:600}.m{background:#fff3cd;padding:2px 6px;border-radius:4px;font-family:monospace}label{display:block;padding:6px 0;cursor:pointer}
details{margin:8px 0;color:#555}footer{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #ddd;padding:12px 16px;text-align:center}
button{font:inherit;padding:8px 16px;border-radius:6px;border:1px solid #257de0;background:#257de0;color:#fff;cursor:pointer}button:disabled{opacity:.4;cursor:default}
</style>
<h1>Label check: __N__ queries</h1>
<p>Each query was marked as using a wrong column. Is the marked column a real mistake? Judge by the question, not by whether the
two queries look alike. Your answers are kept in this browser as you go.</p>
__CASES__
<footer><span id="n"></span> &nbsp; <button id="save" disabled>Save my answers</button></footer>
<script>
const key = "jlsql-labels-__RUN__", total = __N__, answers = JSON.parse(localStorage.getItem(key) || "{}");
const show = () => { const n = Object.keys(answers).length; document.getElementById("n").textContent = n + " of " + total + " answered"; document.getElementById("save").disabled = n < total; };
for (const r of document.querySelectorAll("input[type=radio]")) {
  r.checked = answers[r.name] === r.value;
  r.onchange = () => { answers[r.name] = r.value; localStorage.setItem(key, JSON.stringify(answers)); show(); };
}
document.getElementById("save").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(answers, null, 1)], {type: "application/json"}));
  a.download = "verdicts_avanish.json"; a.click();
};
show();
</script></html>"""


def case_html(n: int, c: dict) -> str:
    e = html.escape
    tables = "<br>".join(f"<b>{e(t)}</b>: {e(', '.join(cols))}" for t, cols in c["tables"].items())
    marked = " ".join(f'<span class="m">{e(x)}</span>' for x in c["wrong_column"])
    choices = "".join(f'<label><input type="radio" name="{e(c["qid"])}" value="{v}"> <b>{name}.</b> {what}</label>' for v, (name, what) in VERDICTS.items())
    return (f'<section><h2>{n}</h2><p class="q">{e(c["question"])}</p>The model wrote:<pre>{e(c["written"])}</pre>'
            f'The reference query:<pre>{e(c["gold"])}</pre><p>Marked as wrong: {marked}</p>'
            f"<details><summary>All tables and columns</summary>{tables}</details>{choices}</section>")


def main(run_dir: Path, tokenizer=None) -> None:
    records, schemas, sheet = pilot.load_records(run_dir), load_schemas(), []
    items, _ = probe.pick_queries(records, tokenizer or load_tokenizer(recheck.MODEL))
    for item in items:
        if item.case:
            r, schema = item.record, schemas[item.record["db_id"]]
            sheet.append({"qid": r["qid"], "question": r["question"], "gold": r["gold_sql"], "written": r["sql"],
                          "wrong_column": [schema.columns[i].full_name for i in item.case.wrong],
                          "tables": {t: [x.name for x in schema.columns if x.table == t] for t in schema.tables}})
    sheet.sort(key=lambda c: c["qid"])
    random.Random(SEED).shuffle(sheet)
    out = run_dir.parent
    (out / "blind_sheet.json").write_text(json.dumps({"verdicts": VERDICTS, "cases": sheet}, indent=1), encoding="utf-8")
    drawn = random.Random(SEED + 1).sample(sheet, min(HUMAN_CHECKED, len(sheet)))
    page = PAGE.replace("__N__", str(len(drawn))).replace("__RUN__", run_dir.name)
    (out / "label_sheet.html").write_text(page.replace("__CASES__", "\n".join(case_html(n, c) for n, c in enumerate(drawn, 1))), encoding="utf-8")
    print(f"{len(sheet)} queries for Claude in {out / 'blind_sheet.json'}, {len(drawn)} for Avanish in {out / 'label_sheet.html'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""The whole pilot on the CPU: real gpt2 internals and real Spider databases, scripted SQL.

gpt2 can't write SQL, so a stand-in "writes" gold, or gold with one column swapped. The scores
mean nothing; this checks the plumbing, resuming after a disconnect included.
"""

import json
import re

import pytest

from jlsql import data, pilot
from jlsql.analysis import load_separation, print_report, separation_items
from jlsql.generate import Generation, encode
from jlsql.models import load_model
from jlsql.prompt import build_prompt
from jlsql.readout import column_scores, make_candidates
from jlsql.store import load_scores

pytestmark = [pytest.mark.gpt2, pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")]


class Disconnect(Exception):
    pass


@pytest.fixture(scope="module")
def m():
    return load_model("gpt2")


def swap_column(q, schema):
    """Gold with its first column replaced by another column of the same table, or None."""
    for c in schema.columns:
        others = [o.name for o in schema.columns if o.table == c.table and o.name != c.name and o.name.lower() not in q.gold_sql.lower()]
        if others and re.search(rf"(?<!\w){re.escape(c.name)}(?!\w)", q.gold_sql):
            return re.sub(rf"(?<!\w){re.escape(c.name)}(?!\w)", others[0], q.gold_sql)
    return None


def test_pilot_end_to_end_with_a_disconnect(m, tmp_path, monkeypatch, capsys):
    schemas = data.load_schemas()
    questions, script = [], {}
    for q in pilot.pilot_questions(800):
        prompt = build_prompt(m.tokenizer, schemas[q.db_id], q.question, thinking=False)
        broken = swap_column(q, schemas[q.db_id])
        if len(m.tokenizer(prompt.text)["input_ids"]) < 600 and broken:
            script[prompt.text] = broken if len(questions) % 2 else q.gold_sql
            questions.append(q)
        if len(questions) == 28:
            break
    calls = {"n": 0, "stop_at": 9}

    def scripted(model, prompt, **_):
        calls["n"] += 1
        if calls["n"] == calls["stop_at"]:
            raise Disconnect
        prompt_ids, _ = encode(model.tokenizer, prompt.text, 8192)
        text = " " + script[prompt.text] + "; This lists them."
        return Generation(prompt_ids, model.tokenizer(text)["input_ids"], text, script[prompt.text], 0, True)

    monkeypatch.setattr(pilot, "generate_sql", scripted)
    monkeypatch.setattr(pilot, "pilot_questions", lambda n=None: questions[:n])
    run = lambda step, n: pilot.run_model("gpt2", tmp_path, step, n, device="cpu")

    with pytest.raises(Disconnect):
        run("write", 20)
    with pytest.raises(ValueError, match="write"):  # can't read before the SQL is there
        run("read", 20)
    run_dir = tmp_path / "pilot_gpt2"
    assert len(pilot.load_records(run_dir)) == 8
    with open(run_dir / "generations.jsonl", "a") as f:
        f.write('{"qid": "train-0')  # a line cut off while being written

    run("write", 20)  # the same call continues
    assert not list((run_dir / "scores").iterdir())  # writing never reads the internals
    run("write", 28)  # too few cases: more questions are added
    records = pilot.load_records(run_dir)
    assert [r["qid"] for r in records] == [q.qid for q in questions] and calls["n"] == 29
    assert len(json.loads((run_dir / "run.json").read_text())["sessions"]) == 4
    assert "wrong-column cases: config half" in capsys.readouterr().out

    run("read", 28)
    cases = pilot.cases_to_read(records)
    assert {r["qid"] for r in cases} >= {r["qid"] for r in records if r["label_rule1"] == "wrong_column"}
    swaps = [r["qid"] for r in pilot.swaps_only(records) if r["label"] == "wrong_column"]
    wrong = {r["qid"] for r in records if r["label"] == "wrong_column"}
    assert swaps and set(swaps) <= wrong and wrong <= {r["qid"] for r in cases}
    assert not {r["qid"] for r in pilot.select_cases(pilot.swaps_only(records))} & (wrong - set(swaps))
    for_tables = pilot.separation_cases(records)
    assert for_tables and all(r["label"] == "correct" and r["half"] == "test" for r in for_tables)
    assert {r["qid"] for r in for_tables} <= {r["qid"] for r in cases}
    files = {p: p.stat().st_mtime_ns for p in (run_dir / "scores").iterdir()}
    assert len(files) == 2 * len(cases)
    run("read", 28)  # nothing left to do
    assert files == {p: p.stat().st_mtime_ns for p in (run_dir / "scores").iterdir()}

    # every written column is looked up at the token just before its name starts
    r = next(r for r in cases if r["written"])
    _, meta = load_scores(run_dir, r["qid"], "jlens")
    ids = [None] * r["prompt_tokens"] + r["new_ids"]
    last = load_scores(run_dir, r["qid"], "jlens")[0].positions[-1]
    assert "This lists" not in m.tokenizer.decode(ids[r["prompt_tokens"] : last + 1])  # stops with the SQL
    for position, name in meta["column_steps"]:
        rest = m.tokenizer.decode(ids[position + 1 :]).lower()
        assert re.match(rf"[^\w]?(\w*\W)?{re.escape(name)}", rest), (name, rest[:30])

    # table separation, worked out the long way for one query
    r = for_tables[0]
    schema = schemas[r["db_id"]]
    scores, meta = load_scores(run_dir, r["qid"], "jlens")
    row = column_scores(scores, make_candidates(m.tokenizer, schema), "B", "space")[5, scores.positions.index(meta["sql_start"] - 1)]
    hits = [max(same, key=lambda j: row[j]) == i for i, same in separation_items(schema, r["written"], r["gold"])]
    got = load_separation(run_dir, "gpt2", [r], ["jlens"])["jlens", 5, "B", "space"][0]
    assert hits and [h for h, _ in got] == hits

    report = pilot.analyse_runs(tmp_path, ["gpt2"], 28)
    assert {"gpt2 under label rule 1", "gpt2 swaps only"} <= set(report["secondary"])
    assert sum(report["secondary"]["gpt2 swaps only"]["cases"][h][0] for h in ("config_half", "test_half")) == len(swaps)
    assert report["models"]["gpt2"]["separation"]["n_columns"] >= len(for_tables)
    with pytest.raises(ValueError, match="already computed"):  # no more questions once a result exists
        run("write", 30)
    print_report(report)
    out = capsys.readouterr().out
    (tmp_path / "printed.txt").write_text(out, encoding="utf-8")
    assert "GO/NO-GO" in out and "under the target of 60" in out
    assert (tmp_path / "pilot_report.json").exists()


def test_a_run_refuses_a_changed_config(tmp_path):
    pilot.open_run("x", {"a": 1}, tmp_path)
    pilot.open_run("x", {"a": 1}, tmp_path)
    with pytest.raises(ValueError, match="different config"):
        pilot.open_run("x", {"a": 2}, tmp_path)

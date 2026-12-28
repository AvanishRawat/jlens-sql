"""The pilot re-check on made-up scores where the right answer is known."""

import numpy as np
import pytest

from jlsql import data, recheck
from jlsql.data import Column, Schema
from jlsql.readout import Scores, column_scores, make_candidates
from jlsql.recheck import Case, check1_values, choose, confirm, fit_weights, interval, make_case, remove_habit, win_rate, words
from jlsql.store import save_scores

SCHEMA = Schema("shop", ("customer", "orders"), (
    Column("customer", "id", "number"), Column("customer", "name", "text"), Column("customer", "city", "text"),
    Column("orders", "customer_id", "number"), Column("orders", "total", "number"), Column("orders", "day", "text"),
), (0,), ((3, 0),))
SETUPS = recheck.all_setups(("jlens", "logit"), 3)  # 24 setups, 16 of them allowed


def record(sql, gold_sql, written, extra, gold, **more):
    return {"qid": "q", "db_id": "shop", "half": "config", "label": "wrong_column", "question": "Which cities are customers in?",
            "sql": sql, "gold_sql": gold_sql, "written": written, "extra": extra, "gold": gold, **more}


def test_words():
    assert words("Customer_Names") == {"customer", "name"} and words("orderDate 2") == {"order", "date", "2"}


def test_make_case_leaves_out_join_keys():
    r = record("SELECT T1.name, T2.day FROM customer T1 JOIN orders T2 ON T1.id = T2.customer_id",
               "SELECT T1.name, T2.total FROM customer T1 JOIN orders T2 ON T1.id = T2.customer_id",
               [0, 1, 3, 5], [5], [0, 1, 3, 4])
    c = make_case(SCHEMA, r)
    assert (c.wrong, c.missing, c.right) == ((5,), (4,), (1,))
    assert make_case(SCHEMA, {**r, "label": "correct"}) is None


def test_make_case_leaves_out_the_other_side_of_a_gold_key():
    r = record("SELECT customer_id FROM orders", "SELECT id FROM customer", [3], [3], [0])
    assert make_case(SCHEMA, r) is None


def test_win_rate_counts_ties_as_half():
    assert win_rate(np.array([[2.0, 1.0]]), np.array([[1.0]])).tolist() == [0.75]


def test_habit_is_removed_and_rephrasings_are_left_out():
    rng, habit = np.random.default_rng(0), np.array([10.0, 0, 0, 0, 0, -10])
    raw = {f"q{i}": (habit + rng.normal(size=6) * 0.01)[None] for i in range(8)}
    raw["twin"] = raw["q0"] + 1000  # same gold SQL as q0, so it must not count
    recs = {q: {"db_id": "shop", "gold_sql": f"SELECT {q}"} for q in raw} | {"twin": {"db_id": "shop", "gold_sql": "select  q0 ;"}}
    assert np.abs(remove_habit(raw, raw, recs, ["q0"])["q0"]).max() < 0.1
    few = {q: raw[q] for q in ("q0", "q1", "q2", "q3", "q4", "twin")}  # only 4 others left
    assert remove_habit(raw, few, recs, ["q0"]) == {}


def test_weights_ignore_a_lens_that_points_the_other_way():
    rng = np.random.default_rng(0)
    word, lens, one = rng.normal(1, 1, 400), rng.normal(1, 1, 400), np.ones(400)
    a, b = fit_weights(word, lens, one)
    assert a > 0 and b > 0
    a, b = fit_weights(word, -lens, one)
    assert a > 0 and b == 0


def test_weights_match_a_plain_optimiser():
    rng = np.random.default_rng(1)
    word, lens, w = rng.normal(0.5, 1, 300), rng.normal(0.3, 2, 300), rng.uniform(0.2, 1, 300)
    best = np.array(fit_weights(word, lens, w))

    def loss(v):
        return (w * np.logaddexp(0, -(v[0] * word + v[1] * lens))).sum()
    assert all(loss(best) <= loss(best + d) + 1e-2 for d in 0.1 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]))


def test_interval_is_wider_when_a_database_moves_together():
    dbs = [f"d{i // 10}" for i in range(200)]
    together, mixed = np.array([float(i // 10 % 2) for i in range(200)]), np.array([float(i % 2) for i in range(200)])
    a, b = interval(together, dbs), interval(mixed, dbs)
    assert a[1] - a[0] > 0.3 and b[1] - b[0] < 0.01


def planted(n, seed, signal1=0.0, signal2=0.0, setup=5):
    """Cases with random scores, plus a real signal in one setup if asked for."""
    rng, cases, scores = np.random.default_rng(seed), [], {}
    for i in range(n):
        db = i % 40
        c = Case(f"q{i}", f"d{db}", "config" if db % 2 else "test", rng.integers(0, 2, 6).astype(float), (0,), (1,), (2, 3))
        s = rng.normal(size=(len(SETUPS), 6))
        s[setup, 0] += signal1
        s[setup, [2, 3]] += signal2
        cases.append(c)
        scores[c.qid] = s
    return cases, scores


def test_a_real_signal_is_found_and_confirmed():
    old, fresh = planted(300, 0, signal1=1.5), planted(120, 1, signal1=1.5)
    chosen = choose(*old, SETUPS)
    assert "passes" not in str(chosen)  # only fresh questions give a verdict
    assert chosen["check1"]["setup"] == dict(zip(("lens", "layer", "method", "spelling"), SETUPS[5]))
    assert confirm(*fresh, SETUPS, chosen)["check1"]["passes"]
    old, fresh = planted(300, 0, signal2=2), planted(120, 1, signal2=2)
    chosen = choose(*old, SETUPS)
    assert chosen["check2"]["setup"] == dict(zip(("lens", "layer", "method", "spelling"), SETUPS[5]))
    r = confirm(*fresh, SETUPS, chosen)
    assert r["check2"]["passes"] and r["then"].startswith("study built") and not r["check1"]["passes"]


def test_a_random_lens_rarely_passes():
    passed = np.zeros(2)
    for seed in range(20):
        chosen = choose(*planted(200, seed), SETUPS)
        r = confirm(*planted(120, 1000 + seed), SETUPS, chosen)
        passed += [r["check1"]["passes"], r["check2"]["passes"]]
    assert passed.max() <= 2  # 10% of 20


def test_the_last_layer_is_never_chosen():
    k = SETUPS.index(("jlens", 2, "A", "space"))
    chosen = choose(*planted(300, 0, signal1=3, setup=k), SETUPS)
    assert chosen["check1"]["setup"]["layer"] < 2 and chosen["check1"]["model_output"] is not None


@pytest.mark.gpt2
@pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")
def test_raw_scores_are_in_the_order_of_the_setups(tmp_path):
    from jlsql.models import load_tokenizer
    schema = data.load_schemas()["department_management"]
    cand, rng = make_candidates(load_tokenizer("gpt2"), schema), np.random.default_rng(0)
    saved = {}
    for lens in ("jlens", "logit"):
        s = Scores(lens, (7, 8, 9), cand.token_ids, rng.normal(size=(3, 3, len(cand.token_ids))).astype(np.float32), rng.normal(size=(3, 3)).astype(np.float32))
        save_scores(tmp_path, "q", s, {"sql_start": 9})
        saved[lens] = s
    setups, raw = recheck.raw_scores(tmp_path, "gpt2", [{"qid": "q", "db_id": "department_management"}])
    assert setups == SETUPS and raw["q"].shape == (24, len(schema.columns))
    for k, (lens, layer, method, form) in enumerate(setups):
        assert np.allclose(raw["q"][k], column_scores(saved[lens], cand, method, form)[layer, 1])  # position 8


def test_check1_is_per_query_and_setup():
    cases, scores = planted(6, 0)
    assert check1_values(cases, scores).shape == (6, len(SETUPS))


@pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")
def test_fresh_questions_share_nothing_with_the_pilot():
    from jlsql import pilot
    old, fresh = pilot.pilot_questions(2400), recheck.fresh_questions()
    assert len(fresh) == 1501 and not {q.qid for q in old} & {q.qid for q in fresh}
    assert not {recheck.sql_key(q.db_id, q.gold_sql) for q in old} & {recheck.sql_key(q.db_id, q.gold_sql) for q in fresh}


@pytest.mark.gpt2
@pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")
def test_fresh_run_on_gpt2_with_a_disconnect(tmp_path, monkeypatch, capsys):
    from test_pilot import Disconnect, swap_column

    from jlsql import pilot
    from jlsql.generate import Generation, encode
    from jlsql.models import load_tokenizer
    from jlsql.prompt import build_prompt

    tok, schemas, questions, script = load_tokenizer("gpt2"), data.load_schemas(), [], {}
    for q in recheck.fresh_questions():
        text, broken = build_prompt(tok, schemas[q.db_id], q.question, thinking=False).text, swap_column(q, schemas[q.db_id])
        if broken and len(tok(text)["input_ids"]) < 250:
            script[text] = broken if len(questions) % 2 else q.gold_sql
            questions.append(q)
        if len(questions) == 8:
            break
    calls = {"n": 0}

    def scripted(model, prompt, **_):
        calls["n"] += 1
        if calls["n"] == 5:
            raise Disconnect
        sql = script[prompt.text]
        return Generation(encode(model.tokenizer, prompt.text, 8192)[0], model.tokenizer(" " + sql)["input_ids"], " " + sql, sql, 0, True)

    monkeypatch.setattr(pilot, "generate_sql", scripted)
    monkeypatch.setattr(recheck, "fresh_questions", lambda: questions)
    with pytest.raises(Disconnect):
        recheck.run_fresh(tmp_path, key="gpt2", device="cpu")
    with pytest.raises(ValueError, match="no SQL yet"):
        recheck.fresh_records(tmp_path / "recheck_gpt2")
    run_dir = recheck.run_fresh(tmp_path, key="gpt2", device="cpu")
    records = recheck.fresh_records(run_dir)
    wanted = {c.qid for c in recheck.cases_of(records)}
    assert len(records) == 8 and calls["n"] == 9 and wanted
    files = list((run_dir / "scores").iterdir())
    assert {f.name.split(".")[0] for f in files} == wanted and len(files) == 2 * len(wanted)
    assert "No result is shown" in capsys.readouterr().out
    files[0].unlink()
    with pytest.raises(ValueError, match="read yet"):
        recheck.fresh_records(run_dir)

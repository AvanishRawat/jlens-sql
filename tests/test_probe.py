"""The trained probe, on made-up vectors where the right answer is known, and end to end on gpt2."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jlsql import data, probe
from jlsql.data import Column, Schema
from jlsql.links import mentions
from jlsql.probe import Data, analyse, fit_probes, fit_small, make_folds, make_pairs, scales, search

SCHEMA = Schema("shop", ("customer", "orders"), (
    Column("customer", "id", "number"), Column("customer", "name", "text"), Column("orders", "customer_id", "number"),
    Column("orders", "name", "text"), Column("orders", "ship day", "text"),
), (0,), ((2, 0),))


def test_mentions_follow_aliases():
    sql = "SELECT T2.name, T1.name FROM customer T1 JOIN orders T2 ON T1.id = T2.customer_id WHERE T2.\"ship day\" = 'T1.name' ORDER BY T1.name"
    found = mentions(SCHEMA, sql)
    assert set(found) == {0, 1, 2, 3, 4}
    assert len(found[1]) == 2 and found[3] == [(10, 14)] and found[1][0] == (19, 23)
    assert all(sql[a:b].strip('"').lower() == SCHEMA.columns[c].name for c, places in found.items() for a, b in places)
    assert mentions(SCHEMA, "SELECT FROM WHERE (") == {}


def test_plain_facts():
    assert [probe.plain_facts(SCHEMA, c) for c in range(5)] == [(1, 0), (0, 1), (1, 0), (0, 1), (0, 0)]


def made_up(signal: float, *, queries=150, layers=3, d=60, seed=0, free_strength=1.0) -> Data:
    """Queries with 2 right and 1 wrong column. Layer 1 says which is which, as strongly as `signal`."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=d) / np.sqrt(d)
    rows, free, vectors, items = [], [], [], []
    for q in range(2 * queries):
        compared, db = q < queries, f"db{q % 25}"
        roles = ["right", "right", "wrong"] if compared else ["used", "used"]
        items.append(SimpleNamespace(record={"qid": f"q{q}", "db_id": db}, case=compared or None))
        shared = rng.normal(size=(layers, d))  # what all columns of a query have in common
        for c, role in enumerate(roles):
            good = role != "wrong"
            rows.append({"qid": f"q{q}", "db_id": db, "column": c, "role": role})
            free.append(rng.normal(size=5) + [free_strength * good, 0, 0, 0, 0])
            v = shared + rng.normal(size=(layers, d))
            v[1] += signal * good * direction * np.sqrt(d)
            vectors.append(v)
    v = torch.tensor(np.array(vectors)).float()
    return Data(rows, np.array(free), {"before": v, "last": v.clone()}, items)


def test_the_probe_regression_matches_a_direct_solution():
    rng = np.random.default_rng(1)
    d = torch.tensor(rng.normal(size=(40, 90)) + 0.2) / 90**0.5
    weight = torch.tensor(np.where(np.arange(40) < 30, rng.uniform(0.2, 1, 40), 0))
    amounts = fit_probes(d @ d.T, weight[None], (0.1, 10.0))[0]
    for a, penalty in zip(amounts, (0.1, 10.0)):
        w = torch.zeros(90, dtype=torch.double, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            value = (weight * torch.nn.functional.softplus(-(d @ w))).sum() + penalty / 2 * (w @ w)
            value.backward()
            return value

        opt.step(loss)
        assert torch.allclose(a @ d, w.detach(), atol=1e-5)
    assert (amounts[:, 30:] == 0).all()  # pairs with no weight are never used


def test_a_probe_never_sees_the_fold_it_is_judged_on():
    made = made_up(0.5)
    folds = make_folds([i.record["db_id"] for i in made.items if i.case])
    pairs = make_pairs(made.rows, folds)
    queries_fold = np.array([folds[d] for d in pairs.dbs])
    before = search(made, pairs, "before", [1])
    changed = made_up(0.5)
    for i, row in enumerate(changed.rows):  # wreck the free signals and vectors of fold 0's queries
        if folds[row["db_id"]] == 0 and row["role"] != "used":
            changed.vectors["before"][i] *= -3
            changed.free[i] *= -3
    after = search(changed, pairs, "before", [1])
    weights = lambda m: fit_probes(probe.pair_products(m.vectors["before"], scales(m.vectors["before"], m.rows), pairs, 1, "cpu")[1],
                                   probe.set_weights(pairs, "cpu"))
    hides_0 = [i for i, s in enumerate(probe.hidden_sets()) if 0 in s]
    assert torch.allclose(weights(made)[hides_0], weights(changed)[hides_0])
    assert not torch.allclose(before[0][:, queries_fold == 0], after[0][:, queries_fold == 0])  # the change does show


def test_folds_keep_databases_whole_and_even():
    dbs = [f"db{i}" for i in range(20) for _ in range(i + 1)]
    folds = make_folds(dbs)
    sizes = np.bincount([folds[d] for d in dbs])
    assert len(folds) == 20 and len(sizes) == 5 and sizes.max() - sizes.min() <= 5


def test_a_pointless_extra_signal_is_ignored_not_flipped():
    rng = np.random.default_rng(3)
    free, weight = torch.tensor(rng.normal(size=(200, 2)) + [1, 0]), torch.ones(200, dtype=torch.double)
    good = torch.tensor(rng.normal(size=200) + 1)
    alone, both = probe.combine(free, torch.stack([good, -good]), weight)
    assert both[0, -1] > 0 and both[1, -1] == 0 and torch.allclose(both[1, :-1], alone)
    assert torch.allclose(alone, fit_small(free[None], weight)[0])


@pytest.fixture
def no_detection(monkeypatch):
    monkeypatch.setattr(probe, "detection", lambda *a: {})


def test_a_real_signal_is_found_on_the_right_layer(no_detection):
    made = made_up(1.0)
    report, chosen = analyse(made, shuffles=6)
    assert report["chosen"]["layer"] == 1 and report["go_to_step_3"] and report["gain"]["value"] > 0.08
    more = report["not_part_of_the_decision"]
    assert more["gain_if_each_fold_had_no_say_in_the_choice"]["value"] > 0.05
    assert max(more["best_gain_with_right_and_wrong_swapped_at_random"]) < report["gain"]["value"] / 2
    x = made.vectors["before"][:, 1].double().numpy() @ chosen["probe"]
    role = np.array([r["role"] for r in made.rows])
    assert x[role == "right"].mean() > x[role == "wrong"].mean()


def test_noise_gives_no_real_gain(no_detection):
    gains = [analyse(made_up(0.0, seed=s, layers=4), shuffles=0)[0] for s in range(1, 5)]
    honest = [g["not_part_of_the_decision"]["gain_if_each_fold_had_no_say_in_the_choice"]["value"] for g in gains]
    assert abs(np.mean(honest)) < 0.02 and np.mean([g["gain"]["value"] for g in gains]) < 0.03


def gpt2_records(m) -> list[dict]:
    """Real questions, each with its gold SQL and a copy with one column swapped for a wrong one."""
    from dataclasses import asdict

    from test_pilot import swap_column

    from jlsql import pilot
    from jlsql.labeler import label_query
    from jlsql.prompt import build_prompt
    from jlsql.sqlrun import db_path

    schemas, records, seen = data.load_schemas(), [], {}
    for q in pilot.pilot_questions():
        prompt, broken = build_prompt(m.tokenizer, schemas[q.db_id], q.question, thinking=False).text, swap_column(q, schemas[q.db_id])
        n = len(m.tokenizer(prompt)["input_ids"])
        if not broken or n > 300 or seen.get(q.db_id, 0) >= 4:
            continue
        seen[q.db_id] = seen.get(q.db_id, 0) + 1
        for tag, sql in (("bad", broken), ("ok", q.gold_sql)):
            records.append({"qid": f"{q.qid}-{tag}", "db_id": q.db_id, "half": pilot.pilot_half(q.db_id), "hardness": q.hardness, "question": q.question,
                            "gold_sql": q.gold_sql, "sql": sql, "text": " " + sql, "new_ids": m.tokenizer(" " + sql)["input_ids"], "sql_token_start": 0,
                            "prompt_tokens": n, "thinking": False, **asdict(label_query(db_path(q.db_id), schemas[q.db_id], sql, q.gold_sql))})
        if len(records) >= 120:
            break
    return records


@pytest.mark.gpt2
@pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")
def test_step1_on_gpt2(tmp_path, capsys):
    from jlsql.models import load_model
    from jlsql.prompt import build_prompt

    m, schemas = load_model("gpt2"), data.load_schemas()
    records = gpt2_records(m)
    items, counts = probe.pick_queries(records, m.tokenizer)
    assert counts["compared"] >= 10 and counts["correct"] >= 10

    # the vectors and the confidence are what the model really computes
    item = next(i for i in items if i.case)
    made = probe.collect(m, [item])
    r, row = item.record, 0
    first, last = item.places[made.rows[row]["column"]]
    prompt = build_prompt(m.tokenizer, schemas[r["db_id"]], r["question"], thinking=False).text
    ids = m.tokenizer(prompt)["input_ids"] + r["new_ids"]
    with torch.no_grad():
        out = m.hf(torch.tensor([ids]), output_hidden_states=True)
    a, b = r["prompt_tokens"] + first, r["prompt_tokens"] + last
    for layer in (0, 5):
        assert torch.allclose(made.vectors["before"][row, layer].float(), out.hidden_states[layer + 1][0, a - 1], rtol=2e-3, atol=1e-2)
        assert torch.allclose(made.vectors["last"][row, layer].float(), out.hidden_states[layer + 1][0, b], rtol=2e-3, atol=1e-2)
    logp = out.logits[0].log_softmax(-1)
    assert made.free[row, 1] == pytest.approx(sum(float(logp[p - 1, ids[p]]) for p in range(a, b + 1)), abs=1e-2)

    report = probe.run_step1(tmp_path, key="gpt2", device="cpu", records=records, shuffles=1)
    out = capsys.readouterr().out
    assert "STEP 1:" in out and report["queries"] == counts["compared"]
    run_dir = tmp_path / "probe_gpt2"
    assert sorted(p.name for p in run_dir.iterdir()) == ["columns.jsonl", "report.json", "run.json", "scores", "weights.npz"]
    assert sum(p.stat().st_size for p in run_dir.rglob("*")) < 1e6  # no vectors on disk
    assert len([json.loads(x) for x in open(run_dir / "columns.jsonl")]) >= 2 * counts["compared"]
    with pytest.raises(FileNotFoundError, match="USE_DRIVE"):
        probe.old_records(tmp_path)

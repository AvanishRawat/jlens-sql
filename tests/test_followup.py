"""The follow-up's step 1, on made-up vectors where the right answer is known, and end to end on gpt2."""

import json

import numpy as np
import pytest
import torch

from jlsql import data, followup
from jlsql.followup import analyse_lead
from test_probe import gpt2_records, made_up


def with_layers(made, *, zero):
    """Layer 0 either says nothing, or already says everything layer 1 does."""
    v = made.vectors["last"]
    v[:, 0] = v[:, 1] if zero else v[:, 0]
    made.vectors["before"] = torch.full_like(v, float("nan"))  # must never be used here
    return made


def test_a_real_signal_passes_all_three():
    made = with_layers(made_up(1.0), zero=False)
    report, chosen, queries = analyse_lead(made, shuffles=6, layer=1)
    assert report["go_to_step_3"] and all(report["conditions"].values())
    assert max(report["gain_with_right_and_wrong_swapped_at_random"]) < report["gain"]["value"] / 2
    assert len(queries) == report["queries"] == 150
    assert np.mean([q["with_probe"] - q["free"] for q in queries]) == pytest.approx(report["gain"]["value"], abs=6e-4)
    assert np.mean([q["with_probe"] - q["with_layer_0"] for q in queries]) == pytest.approx(report["gain_over_free_signals_plus_layer_0"]["value"], abs=6e-4)
    x = made.vectors["last"][:, 1].double().numpy() @ chosen["probe"]
    role = np.array([r["role"] for r in made.rows])
    assert x[role == "right"].mean() > x[role == "wrong"].mean() and np.isfinite(chosen["probe"]).all()


def test_a_signal_that_layer_0_already_has_is_stopped():
    report, _, _ = analyse_lead(with_layers(made_up(1.0), zero=True), shuffles=2, layer=1)
    assert list(report["conditions"].values()) == [True, True, False] and not report["go_to_step_3"]


def test_noise_is_stopped():
    stopped = [not analyse_lead(with_layers(made_up(0.0, seed=s), zero=False), shuffles=3, layer=1)[0]["go_to_step_3"] for s in range(1, 5)]
    assert all(stopped)


def test_the_setup_is_the_approved_one():
    assert (followup.LAYER, followup.PENALTY, followup.PLACE, followup.SHUFFLES, followup.BAR) == (18, 0.1, "last", 10, 0.03)


def final_rows(strength: float, *, queries=230, seed=0):
    """Made-up tune results: per query 2 right and 1 wrong column, then as many correct queries."""
    rng, rows = np.random.default_rng(seed), []
    for q in range(2 * queries):
        for c, role in enumerate(["right", "right", "wrong"] if q < queries else ["used"] * 3):
            good = role != "wrong"
            rows.append({"qid": f"q{q}", "db_id": f"db{q % 37}", "column": c, "role": role, "probe": float(rng.normal() + strength * good),
                         **dict.fromkeys(followup.probe.FREE, 0.0), "word_match": float(rng.normal() + 1.5 * good)})
    return rows, {f"q{q}": "clear" if q % 10 else "gold" for q in range(queries)}


WEIGHTS = {"free_only": np.array([1.0, 0, 0, 0, 0]), "combined": np.array([1.0, 0, 0, 0, 0, 1.0])}


def test_the_final_check_uses_the_frozen_weights_and_nothing_else():
    rows, verdicts = final_rows(1.5)
    result = followup.confirm(rows, verdicts, WEIGHTS)
    assert result["confirmed"] and result["queries"] == 230 and result["databases"] == 37
    by_hand = lambda s: np.mean([np.mean([s(rows[i]) > s(rows[i + 2]), s(rows[i + 1]) > s(rows[i + 2])]) for i in range(0, 690, 3)])
    a, b = by_hand(lambda r: r["word_match"]), by_hand(lambda r: r["word_match"] + r["probe"])
    assert result["free_signals"]["value"] == pytest.approx(a, abs=6e-4) and result["gain"]["value"] == pytest.approx(b - a, abs=6e-4)
    more = result["not_part_of_the_decision"]
    assert more["blind_confirmed_only"]["queries"] == 207
    assert more["wrong_queries_from_correct_ones_auc"]["number_of_columns"] == 0.5
    assert more["wrong_queries_from_correct_ones_auc"]["with_probe"] > more["wrong_queries_from_correct_ones_auc"]["free_signals"] > 0.5


def test_a_useless_probe_is_not_confirmed():
    for seed in range(4):
        rows, verdicts = final_rows(0.0, seed=seed)
        assert not followup.confirm(rows, verdicts, WEIGHTS)["confirmed"]


def test_the_final_check_needs_every_verdict():
    rows, verdicts = final_rows(0.0)
    with pytest.raises(ValueError, match="1 compared queries have no blind verdict"):
        followup.confirm(rows, {q: v for q, v in verdicts.items() if q != "q3"}, WEIGHTS)
    with pytest.raises(ValueError, match="unknown"):
        followup.confirm(rows, {**verdicts, "q3": "yes"}, WEIGHTS)


def test_the_frozen_probe():
    w = np.load(followup.FROZEN)
    assert w["probe"].shape == (2048,) and w["free_only"].shape == (5,) and w["combined"].shape == (6,)
    assert all(np.isfinite(w[k]).all() for k in w.files) and w["combined"][-1] > 0


@pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")
def test_tune_is_new_to_the_study():
    tune, build = followup.tune_questions(), data.load_split("build")
    assert len(tune) == 1943 and len({q.db_id for q in tune}) == 37
    assert not {q.db_id for q in tune} & {q.db_id for q in build}


@pytest.mark.gpt2
@pytest.mark.skipif(not data.SPIDER.exists(), reason="run scripts/prepare_spider.py first")
def test_step1_on_gpt2(tmp_path, capsys):
    from jlsql.models import load_model

    records = gpt2_records(load_model("gpt2"))
    report = followup.run_lead(tmp_path, key="gpt2", device="cpu", records=records, shuffles=2, layer=5)
    assert "STEP 1:" in capsys.readouterr().out and report["setup"] == {"layer": 5, "penalty": 0.1, "place": "last"}
    run_dir = tmp_path / "lead_gpt2"
    assert sorted(p.name for p in run_dir.iterdir()) == ["queries.jsonl", "report.json", "run.json", "scores", "weights.npz"]
    assert sum(p.stat().st_size for p in run_dir.rglob("*")) < 1e6  # no vectors on disk
    assert len([json.loads(x) for x in open(run_dir / "queries.jsonl")]) == report["queries"]
    again = followup.run_lead(tmp_path, key="gpt2", device="cpu", records=records, shuffles=2, layer=5)
    assert again == report and "already computed" in capsys.readouterr().out

    # step 3 with that probe: the SQL is already written, so this covers the reading and the scores
    with open(run_dir / "queries.jsonl") as f:
        assert json.loads(next(f))["free"] >= 0
    questions = [data.Question(r["qid"], r["db_id"], r["question"], r["gold_sql"], r["hardness"]) for r in records]
    final_dir = tmp_path / "lead_final_gpt2"
    final_dir.mkdir()
    (final_dir / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    final = lambda: followup.run_final(tmp_path, key="gpt2", device="cpu", questions=questions, frozen=run_dir / "weights.npz", layer=5)
    assert final() == final_dir
    out = capsys.readouterr().out
    assert "No result is shown" in out and "%" not in out and "gain" not in out
    rows = [json.loads(x) for x in open(final_dir / "columns.jsonl")]
    verdicts = {r["qid"]: "clear" for r in rows if r["role"] == "right"}
    result = followup.confirm(rows, verdicts, np.load(run_dir / "weights.npz"))
    assert result["queries"] == report["queries"] and result["probe_alone"]["value"] > 0.8  # it was trained on these
    written = (final_dir / "columns.jsonl").read_bytes()
    final()  # after a finished run, nothing is read again
    assert (final_dir / "columns.jsonl").read_bytes() == written

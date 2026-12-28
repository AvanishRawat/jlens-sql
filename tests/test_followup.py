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

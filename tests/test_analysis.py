"""The pilot analysis on made-up data where the right answer is known."""

import numpy as np
import pytest

from jlsql.analysis import (analyse_model, auc, configs, decide, permutation_p, separation_items, separation_result,
                            warning_gaps)
from jlsql.data import Column, Schema
from jlsql.pilot import select_cases

LENSES, N_LAYERS = ("jlens", "logit"), 6


def fake(signal: float, seed: int = 0, n: int = 30):
    """n wrong + n correct per half. Only (jlens, 3, B, combined) carries signal; the rest is noise."""
    rng = np.random.default_rng(seed)
    cases = [{"half": h, "label": lab, "written": [0, 1], "extra": [1] if lab == "wrong_column" else []}
             for h in ("config", "test") for lab in ("wrong_column", "correct") for _ in range(n)]
    wrong = np.array([c["label"] == "wrong_column" for c in cases])
    data = {"gap": {}, "top_is_wrong": {}, "separation": {}}
    for key in configs(LENSES, N_LAYERS + 1):  # includes the last layer
        gap = rng.normal(size=len(cases))
        data["gap"][key] = gap + signal * wrong if key == ("jlens", 3, "B", "combined") else gap
        data["top_is_wrong"][key] = list(rng.random(len(cases)) < 0.5)
        data["separation"][key] = [[(bool(rng.random() < 0.8), 0.5)] for _ in cases]
    return data, cases


def test_auc_by_hand():
    s, wrong = np.array([3.0, 1.0, 2.0, 1.0]), np.array([True, True, False, False])
    assert auc(s, wrong) == pytest.approx((1 + 1 + 0 + 0.5) / 4)
    assert auc(np.array([-np.inf, -np.inf]), np.array([True, False])) == 0.5


def test_permutation_p():
    wrong = np.array([True] * 5 + [False] * 5)
    assert permutation_p(np.arange(10.0)[::-1], wrong) == pytest.approx(1 / 252, abs=0.003)  # 1 of C(10,5) orders
    assert permutation_p(np.zeros(10), wrong) == 1.0


def test_a_planted_signal_is_found_and_passes():
    data, cases = fake(signal=2.0)
    r = analyse_model(data, cases, LENSES, N_LAYERS)
    assert r["chosen"] == {"lens": "jlens", "layer": 3, "method": "B", "spelling": "combined"}
    assert decide({"m": r})["verdict"] == "GO"


def test_noise_rarely_passes_although_the_best_config_looks_good():
    rs = [analyse_model(*fake(signal=0.0, seed=s), LENSES, N_LAYERS) for s in range(40)]
    assert np.mean([r["config_half_auc"] for r in rs]) > 0.60          # picking the best flatters it
    assert abs(np.mean([r["auc"] for r in rs]) - 0.5) < 0.04           # the held-out half doesn't
    assert sum(decide({"m": r})["verdict"] == "GO" for r in rs) <= 5   # about 5% expected


def test_better_model_is_chosen_on_the_config_half():
    base = {"separation": {"above_chance": 0.3}, "p": 0.01, "cases": {"config_half": [30, 30], "test_half": [30, 30]}}
    d = decide({"a": {**base, "config_half_auc": 0.8, "auc": 0.55}, "b": {**base, "config_half_auc": 0.7, "auc": 0.9}})
    assert d["better_model"] == "a" and d["verdict"] == "STOP OR PIVOT" and d["enough_cases"]


@pytest.mark.parametrize("change", [{"auc": 0.59}, {"p": 0.05}, {"separation": {"above_chance": 0.09}},
                                    {"separation": {"above_chance": None}}])
def test_every_part_of_the_rule_can_stop_it(change):
    good = {"config_half_auc": 0.7, "auc": 0.7, "p": 0.01, "separation": {"above_chance": 0.10},
            "cases": {"config_half": [30, 30], "test_half": [30, 30]}}
    assert decide({"m": good})["verdict"] == "GO"
    assert decide({"m": {**good, **change}})["verdict"] == "STOP OR PIVOT"


def test_warning_gap_ignores_other_columns_the_query_uses():
    gaps, rival = warning_gaps(np.array([5.0, 1.0, 3.0, 2.0]), [0, 1])
    np.testing.assert_allclose(gaps, [-2.0, 2.0])  # rival is column 2 (3.0), not column 0 (5.0)
    assert rival == 2


def test_separation():
    s = Schema("d", ("a", "b", "c"), tuple(Column(t, n, "text") for t, n in
               [("a", "name"), ("b", "Name"), ("c", "name"), ("a", "id"), ("b", "id"), ("a", "x")]), (), ())
    assert separation_items(s, [0, 5]) == [(0, [0, 1, 2])]
    assert separation_items(s, [3, 4]) == []  # both ids are used, so either table is right
    assert separation_items(s, [0, 5], agrees_with=[1, 5]) == []  # gold takes this name from another table
    assert separation_items(s, [0, 5], agrees_with=[0]) == [(0, [0, 1, 2])]
    r = separation_result([[(True, 1 / 3)], [], [(False, 0.5), (True, 0.5)]])
    assert r["n_columns"] == 3 and r["accuracy"] == 0.667 and r["chance"] == 0.444


def test_cases_are_matched_on_difficulty_inside_each_half():
    def rec(i, half, label, level, **kw):
        return {"qid": f"q{i:03d}", "half": half, "label": label, "hardness": level, "written": [0], "empty_result": False, **kw}
    records = [rec(i, "config", "wrong_column", "hard") for i in range(3)]
    records += [rec(10 + i, "config", "correct", "hard") for i in range(2)]
    records += [rec(20 + i, "config", "correct", "easy") for i in range(9)]
    records += [rec(30, "config", "correct", "medium"), rec(31, "test", "correct", "hard")]
    records += [rec(40, "config", "correct", "hard", empty_result=True), rec(41, "config", "correct", "hard", written=[])]
    chosen = [r for r in select_cases(records) if r["label"] == "correct"]
    assert sorted(r["qid"] for r in chosen) == ["q010", "q011", "q030"]  # two hard, then the nearest level

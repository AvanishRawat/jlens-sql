"""Fast tests with made-up numbers: no downloads."""

import numpy as np
import pytest
import torch

from jlsql.data import Column, Schema
from jlsql.generate import extract_sql
from jlsql.lens import LensMismatch, check_lens
from jlsql.prompt import schema_text
from jlsql.readout import Candidates, Scores, column_scores
from jlsql.store import is_done, load_scores, save_scores

# singer.name, concert.name, concert.year; tokens: name=10, year=11+12, singer=20, concert=21
COLS = ((10,), (10,), (11, 12))
TABS = ((20,), (21,), (21,))
CAND = Candidates(("singer.name", "concert.name", "concert.year"),
                  {"space": COLS, "dot": COLS, "paren": COLS}, TABS, (10, 11, 12, 20, 21))


def scores():
    logits = np.array([[[4.0, 1.0, 3.0, 0.5, 2.5]]], dtype=np.float32)  # 1 layer, 1 position
    return Scores("jlens", (7,), CAND.token_ids, logits, np.array([[1.0]], dtype=np.float32))


def test_method_a_averages_column_tokens_and_ties_same_names():
    a = column_scores(scores(), CAND, "A", "space")[0, 0]
    np.testing.assert_allclose(a, [3.0, 3.0, 1.0])  # log-probs: 4-1, 4-1, mean(1-1, 3-1)


def test_method_b_adds_the_table_and_separates_same_names():
    b = column_scores(scores(), CAND, "B", "space")[0, 0]
    np.testing.assert_allclose(b, [2.5, 4.5, 2.5])  # A + (0.5-1), (2.5-1), (2.5-1)


def test_store_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    s = Scores("jlens", (5, 6, 9), (1, 2), rng.random((4, 3, 2), dtype=np.float32), rng.random((4, 3), dtype=np.float32))
    assert not is_done(tmp_path, "q1", ["jlens"])
    save_scores(tmp_path, "q1", s, {"model": "x"})
    assert is_done(tmp_path, "q1", ["jlens"])
    back, info = load_scores(tmp_path, "q1", "jlens")
    np.testing.assert_array_equal(back.logits, s.logits)
    np.testing.assert_array_equal(back.logz, s.logz)
    assert back.positions == s.positions and back.token_ids == s.token_ids and info["model"] == "x"


def lens_files(model_id="Qwen/Qwen3.5-4B", layers=3, width=8, target=None):
    J = {i: torch.zeros(width, width) for i in range(layers)}
    return {"hf_model_name": model_id, "fit": {"target_layer": target}}, {"J": J, "d_model": width}


def test_lens_check_accepts_the_exact_model():
    check_lens("Qwen/Qwen3.5-4B", 4, 8, *lens_files())


@pytest.mark.parametrize("files", [
    lens_files(model_id="Qwen/Qwen3.5-4B-Base"),  # a close relative is still the wrong model
    lens_files(model_id=None), lens_files(width=16), lens_files(layers=2), lens_files(target=2),
])
def test_lens_check_fails_on_a_mismatch(files):
    with pytest.raises(LensMismatch):
        check_lens("Qwen/Qwen3.5-4B", 4, 8, *files)


@pytest.mark.parametrize("text, thinking, sql", [
    ("SELECT 1;", False, "SELECT 1"),
    ("```sql\nSELECT a\nFROM t;\n```", False, "SELECT a\nFROM t"),
    ("hmm SELECT 2\n</think>\n\nSELECT 1", True, "SELECT 1"),
    ("still thinking about SELECT", True, ""),
    ("SELECT a FROM t;\n\nThis query lists a.", False, "SELECT a FROM t"),
    ("SELECT a FROM t WHERE b = 'x;y' AND c = \"p;q\"; Done", False, "SELECT a FROM t WHERE b = 'x;y' AND c = \"p;q\""),
    ("SELECT a FROM t WHERE b = 'it", False, "SELECT a FROM t WHERE b = 'it"),
    ("", False, ""),
])
def test_extract_sql(text, thinking, sql):
    got, start = extract_sql(text, thinking=thinking)
    assert got == sql
    assert text[start:].startswith(sql) if sql else start is None


def test_schema_text():
    s = Schema("d", ("singer", "concert"),
               (Column("singer", "id", "number"), Column("singer", "full name", "text"), Column("concert", "singer_id", "number")),
               (0,), ((2, 0),))
    assert schema_text(s) == (
        'CREATE TABLE singer (\n  id number,\n  "full name" text,\n  PRIMARY KEY (id)\n);\n\n'
        "CREATE TABLE concert (\n  singer_id number,\n  FOREIGN KEY (singer_id) REFERENCES singer(id)\n);"
    )


def test_combined_spelling_adds_probabilities():
    cand = Candidates(("t.name",), {"space": ((1,),), "dot": ((2,),), "paren": ((3,),)}, ((4,),), (1, 2, 3, 4))
    p = np.array([[[0.2, 0.1, 0.05, 0.3]]], dtype=np.float32)
    s = Scores("jlens", (0,), cand.token_ids, np.log(p), np.zeros((1, 1), dtype=np.float32))
    np.testing.assert_allclose(column_scores(s, cand, "A", "combined"), np.log([[[0.35]]]), rtol=1e-5)

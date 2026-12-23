"""Real model + real pre-fitted lens on the CPU, checked against Anthropic's reference code."""

import copy

import numpy as np
import pytest
import torch

from jlsql.config import load_pinned
from jlsql.data import Column, Schema
from jlsql.lens import LensMismatch, load_lens
from jlsql.models import load_model
from jlsql.readout import column_scores, make_candidates, read

pytestmark = pytest.mark.gpt2
SCHEMA = Schema("d", ("singer", "concert"), (
    Column("singer", "name", "text"), Column("concert", "name", "text"), Column("concert", "year", "number")), (), ())
TEXT = "The singer performed at a concert. What is the name of the singer? SELECT"
POSITIONS = [3, 8, 14]


@pytest.fixture(scope="module")
def m():
    return load_model("gpt2")


@pytest.fixture(scope="module")
def result(m):
    ids = m.tokenizer(TEXT)["input_ids"]
    cand = make_candidates(m.tokenizer, SCHEMA)
    return ids, cand, read(m, ids, POSITIONS, cand, [load_lens(m, "jlens"), load_lens(m, "logit")])


def test_shapes(m, result):
    _, cand, scores = result
    for s in scores:
        assert s.logits.shape == (12, len(POSITIONS), len(cand.token_ids))
        assert s.logz.shape == (12, len(POSITIONS))
        assert (s.logprobs < 0).all()
    assert column_scores(scores[0], cand, "B", "bare").shape == (12, len(POSITIONS), 3)


@pytest.mark.parametrize("which, use_jacobian", [(0, True), (1, False)])
def test_candidate_scores_match_full_vocabulary_reference(m, result, which, use_jacobian):
    """Our candidate-only scores = the reference code's full-vocabulary scores for those tokens."""
    jlens = pytest.importorskip("jlens")
    pin = load_pinned()
    ref = jlens.JacobianLens.from_pretrained(
        pin["lens_repo"]["id"], filename=pin["lenses"]["gpt2"]["jlens"]["file"], revision=pin["lens_repo"]["revision"])
    full, final, ids = ref.apply(jlens.from_hf(m.hf, m.tokenizer, force_bos=False), TEXT,
                                 positions=POSITIONS, use_jacobian=use_jacobian)
    assert ids[0].tolist() == result[0]
    _, cand, scores = result
    s, pick = scores[which], list(cand.token_ids)
    for layer, logits in {**full, 11: final}.items():
        np.testing.assert_allclose(s.logits[layer], logits[:, pick], rtol=1e-4, atol=2e-3)
        np.testing.assert_allclose(s.logz[layer], logits.logsumexp(-1), rtol=1e-4, atol=2e-3)


def test_last_layer_is_the_models_own_prediction(m, result):
    ids, cand, scores = result
    with torch.no_grad():
        want = m.hf(torch.tensor([ids])).logits[0, POSITIONS].log_softmax(-1)[:, list(cand.token_ids)]
    for s in scores:
        np.testing.assert_allclose(s.logprobs[-1], want, atol=2e-3)


def test_lens_for_another_model_is_refused(m):
    other = copy.copy(m)
    other.model_id = "openai-community/gpt2-medium"
    with pytest.raises(LensMismatch, match="fitted on"):
        load_lens(other, "jlens")


def test_changed_lens_file_is_refused(m):
    pin = copy.deepcopy(load_pinned())
    pin["lenses"]["gpt2"]["jlens"]["sha256"] = "0" * 64
    with pytest.raises(LensMismatch, match="sha256"):
        load_lens(m, "jlens", pinned=pin)

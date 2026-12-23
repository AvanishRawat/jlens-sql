"""Qwen3.5 checks that need no GPU: tokenizer, thinking switch, pinned lens IDs, and the full
code path on a tiny random model with the real (hybrid attention) architecture."""

import numpy as np
import pytest
import torch
import yaml
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from jlsql.config import load_pinned
from jlsql.data import Column, Schema
from jlsql.generate import encode, generate_sql, token_at_char
from jlsql.lens import LogitLens, MatrixLens
from jlsql.models import wrap
from jlsql.prompt import build_prompt
from jlsql.readout import make_candidates, read
from jlsql.smoke import positions_to_read

PIN = load_pinned()
QWEN = ["qwen3.5-4b", "qwen3.5-2b"]
SCHEMA = Schema("d", ("singer", "concert"), (
    Column("singer", "name", "text"), Column("concert", "name", "text"), Column("concert", "year", "number")), (), ())


@pytest.fixture(scope="module")
def tokenizers():
    return {k: AutoTokenizer.from_pretrained(PIN["models"][k]["id"], revision=PIN["models"][k]["revision"]) for k in QWEN}


@pytest.mark.parametrize("key", QWEN)
def test_thinking_switch(tokenizers, key):
    on = build_prompt(tokenizers[key], SCHEMA, "How many singers?", thinking=True)
    off = build_prompt(tokenizers[key], SCHEMA, "How many singers?", thinking=False)
    assert on.text.endswith("<|im_start|>assistant\n<think>\n")
    assert off.text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_both_models_get_the_same_prompt(tokenizers):
    a, b = (build_prompt(tokenizers[k], SCHEMA, "How many singers?", thinking=False) for k in QWEN)
    assert a == b


def test_too_long_prompt_raises_instead_of_being_cut(tokenizers):
    with pytest.raises(ValueError, match="over the limit"):
        encode(tokenizers["qwen3.5-2b"], "SELECT " * 50, 10)


def test_token_at_char_finds_sql_after_a_code_fence(tokenizers):
    tok = tokenizers["qwen3.5-2b"]
    text = "```sql\nSELECT name FROM singer"
    ids = tok(text, add_special_tokens=False)["input_ids"]
    i = token_at_char(tok, ids, text.index("SELECT"))
    assert tok.decode(ids[i:]) == "SELECT name FROM singer"


@pytest.mark.parametrize("form, sql", [
    ("space", "SELECT {} FROM singer"), ("dot", "SELECT T1.{} FROM singer AS T1"), ("paren", "SELECT count({}) FROM singer")])
def test_spellings_match_the_tokens_in_real_sql(tokenizers, form, sql):
    tok = tokenizers["qwen3.5-4b"]
    names = ("name", "Name", "singer_id", "Budget_in_Billions")
    schema = Schema("d", ("singer",), tuple(Column("singer", n, "text") for n in names), (), ())
    cand = make_candidates(tok, schema)
    for name, want in zip(names, cand.column_tokens[form]):
        ids = tok(sql.format(name), add_special_tokens=False)["input_ids"]
        assert any(tuple(ids[i : i + len(want)]) == want for i in range(len(ids))), (name, tok.decode(ids))


@pytest.mark.parametrize("key, name", [(k, n) for k in PIN["lenses"] for n in PIN["lenses"][k]])
def test_every_pinned_lens_names_its_exact_model(key, name):
    folder = PIN["lenses"][key][name]["file"].rsplit("/", 1)[0]
    path = hf_hub_download(PIN["lens_repo"]["id"], folder + "/config.yaml", revision=PIN["lens_repo"]["revision"])
    with open(path, encoding="utf-8") as f:
        assert yaml.safe_load(f)["hf_model_name"] == PIN["models"][key]["id"]


@pytest.mark.parametrize("dtype, tolerance", [(torch.float32, 1e-3), (torch.float16, 5e-2)])  # Colab uses fp16
def test_full_path_on_a_tiny_random_qwen(tokenizers, dtype, tolerance):
    pin = PIN["models"]["qwen3.5-2b"]
    config = AutoConfig.from_pretrained(pin["id"], revision=pin["revision"]).get_text_config()
    config.update({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
                   "layer_types": config.layer_types[:4], "num_attention_heads": 2, "num_key_value_heads": 1,
                   "head_dim": 32, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
                   "linear_key_head_dim": 32, "linear_value_head_dim": 32,
                   "rope_parameters": {**config.rope_parameters, "mrope_section": [2, 1, 1]}})
    torch.manual_seed(0)
    tok = tokenizers["qwen3.5-2b"]
    m = wrap("tiny", "tiny", "none", AutoModelForCausalLM.from_config(config, dtype=dtype), tok)
    assert m.n_layers == 4 and set(config.layer_types) == {"linear_attention", "full_attention"}

    prompt = build_prompt(tok, SCHEMA, "How many singers are there?", thinking=False)
    gen = generate_sql(m, prompt, max_new_tokens=5, max_prompt_tokens=8192)
    ids, offsets = encode(tok, prompt.text, 8192)
    assert gen.prompt_ids == ids
    positions, n_template = positions_to_read(prompt, offsets, len(ids))
    assert tok.decode([ids[p] for p in positions[:-n_template]]).strip() == "How many singers are there?"
    assert tok.decode(ids[-n_template:]) == prompt.text[prompt.question_end:]

    cand = make_candidates(tok, SCHEMA)
    identity = MatrixLens("identity", {i: torch.eye(64) for i in range(3)})
    a, b = read(m, ids, positions, cand, [LogitLens(), identity])
    np.testing.assert_allclose(a.logits, b.logits, atol=1e-5)  # J = identity is the logit lens
    with torch.no_grad():
        want = m.hf(torch.tensor([ids])).logits[0, positions].float().log_softmax(-1)[:, list(cand.token_ids)]
    np.testing.assert_allclose(a.logprobs[-1], want, atol=tolerance)

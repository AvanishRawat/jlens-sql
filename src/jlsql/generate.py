"""Greedy SQL generation. TODO (later task): K extra samples for self-consistency."""

import re
from dataclasses import dataclass

import torch

from jlsql.models import LoadedModel
from jlsql.prompt import Prompt


@dataclass(frozen=True)
class Generation:
    prompt_ids: list[int]
    new_ids: list[int]
    text: str                  # everything the model wrote, without the end token
    sql: str                   # text without thinking, code fence or trailing semicolon
    sql_token_start: int | None  # index into new_ids of the first SQL token; None if no SQL
    finished: bool             # False if it hit max_new_tokens


def encode(tokenizer, text: str, max_tokens: int):
    """Tokenize without ever cutting the prompt: a cut prompt would silently lose schema."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) > max_tokens:
        raise ValueError(f"prompt has {len(enc['input_ids'])} tokens, over the limit of {max_tokens}")
    return enc["input_ids"], enc["offset_mapping"]


def extract_sql(text: str, *, thinking: bool) -> tuple[str, int | None]:
    """Return (sql, character offset where it starts in text)."""
    start = 0
    if thinking:
        end = text.find("</think>")
        if end < 0:
            return "", None  # still thinking when the token limit hit
        start = end + len("</think>")
    start += re.match(r"\s*(```\w*\s*)?", text[start:]).end()
    # Stop at a closing fence or the first semicolon outside quotes: some replies add an explanation.
    sql = re.match(r"""(?:'[^']*'|"[^"]*"|(?!```)[^;])*""", text[start:]).group().strip()
    return (sql, start) if sql else ("", None)


def token_at_char(tokenizer, ids: list[int], char: int) -> int:
    """Index of the token whose text contains character `char` of the decoded ids."""
    for i in range(len(ids)):
        if len(tokenizer.decode(ids[: i + 1])) > char:
            return i
    raise ValueError("character offset is past the end of the text")


@torch.no_grad()
def generate_sql(m: LoadedModel, prompt: Prompt, *, max_new_tokens: int, max_prompt_tokens: int) -> Generation:
    prompt_ids, _ = encode(m.tokenizer, prompt.text, max_prompt_tokens)
    x = torch.tensor([prompt_ids], device=m.device)
    out = m.hf.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        max_new_tokens=max_new_tokens,
        do_sample=False,  # greedy; the Nones clear the sampling defaults the model ships with
        temperature=None, top_p=None, top_k=None,
        pad_token_id=m.tokenizer.pad_token_id or m.tokenizer.eos_token_id,
    )
    new_ids = out[0, len(prompt_ids):].tolist()
    eos = m.hf.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {m.tokenizer.eos_token_id}
    finished = any(t in eos for t in new_ids)
    if finished:
        new_ids = new_ids[: next(i for i, t in enumerate(new_ids) if t in eos)]
    text = m.tokenizer.decode(new_ids)
    sql, char = extract_sql(text, thinking=prompt.thinking)
    start = None if char is None else token_at_char(m.tokenizer, new_ids, char)
    return Generation(prompt_ids, new_ids, text, sql, start, finished)

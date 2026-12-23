"""Score a schema's table and column tokens at every layer, without storing activations."""

from dataclasses import dataclass

import numpy as np
import torch

from jlsql.data import Schema
from jlsql.lens import Lens
from jlsql.models import LoadedModel

# Qwen merges the character before a name into its first token, so SELECT name, T1.name and
# count(name) contain three different tokens: " name", ".name" and "(name".
FORMS = {"space": " ", "dot": ".", "paren": "("}


@dataclass(frozen=True)
class Candidates:
    """Token IDs of every column name, in each written form, and of its table name."""

    names: tuple[str, ...]                             # "table.column"
    column_tokens: dict[str, tuple[tuple[int, ...], ...]]  # form -> token IDs per column
    table_tokens: tuple[tuple[int, ...], ...]          # its table, always " table" (as in FROM table)
    token_ids: tuple[int, ...]                         # all distinct IDs; the order scores are saved in


def make_candidates(tokenizer, schema: Schema) -> Candidates:
    def ids(text: str) -> tuple[int, ...]:
        return tuple(tokenizer(text, add_special_tokens=False)["input_ids"])

    cols = {form: tuple(ids(before + c.name) for c in schema.columns) for form, before in FORMS.items()}
    tabs = tuple(ids(" " + c.table) for c in schema.columns)
    distinct = sorted({t for names in (*cols.values(), tabs) for toks in names for t in toks})
    return Candidates(tuple(c.full_name for c in schema.columns), cols, tabs, tuple(distinct))


@dataclass(frozen=True)
class Scores:
    lens: str
    positions: tuple[int, ...]  # token positions that were read
    token_ids: tuple[int, ...]
    logits: np.ndarray          # [layer, position, token], raw
    logz: np.ndarray            # [layer, position]: log-sum-exp over the whole vocabulary

    @property
    def logprobs(self) -> np.ndarray:
        """Raw scores differ in scale between layers and questions; these are comparable."""
        return self.logits - self.logz[..., None]


def score_tokens(m: LoadedModel, h: torch.Tensor, token_ids: torch.Tensor, chunk: int = 32768):
    """Final norm + unembedding for some tokens only, plus the full-vocabulary normalizer.

    The normalizer needs every token's score, so it is summed over slices of the vocabulary:
    nothing the size of the vocabulary is kept. All in fp32, because fp16 can overflow here.
    """
    h = m.final_norm(h.float()).float()
    logits = h @ m.unembed[token_ids].float().T
    logz = torch.full(h.shape[:-1], -torch.inf, device=h.device)
    for i in range(0, m.unembed.shape[0], chunk):
        part = h @ m.unembed[i : i + chunk].float().T
        logz = torch.logaddexp(logz, part.logsumexp(-1))
    return logits, logz


@torch.no_grad()
def read(m: LoadedModel, ids: list[int], positions: list[int], cand: Candidates, lenses: list[Lens]) -> list[Scores]:
    """One forward pass over `ids`; every lens scores every layer as the pass goes by.

    A hook on each block scores its output and drops it, so activations are never stored.
    The last layer needs no lens: there, the scores are the model's own next-token scores.
    """
    token_ids = torch.tensor(cand.token_ids, device=m.device)
    shape = (len(lenses), m.n_layers, len(positions))
    logits = np.empty((*shape, len(cand.token_ids)), dtype=np.float32)
    logz = np.empty(shape, dtype=np.float32)

    def make_hook(layer: int):
        def hook(_module, _args, output):
            h = (output[0] if isinstance(output, tuple) else output)[0, positions].float()
            for k, lens in enumerate(lenses):
                moved = h if layer == m.n_layers - 1 else lens.transport(h, layer)
                a, b = score_tokens(m, moved, token_ids)
                logits[k, layer], logz[k, layer] = a.cpu().numpy(), b.cpu().numpy()
        return hook

    handles = [block.register_forward_hook(make_hook(i)) for i, block in enumerate(m.blocks)]
    try:
        x = torch.tensor([ids], device=m.device)
        m.hf(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    if not (np.isfinite(logits).all() and np.isfinite(logz).all()):
        raise FloatingPointError("readout has inf or NaN scores (fp16 overflow?)")
    return [Scores(l.name, tuple(positions), cand.token_ids, logits[k], logz[k]) for k, l in enumerate(lenses)]


def column_scores(scores: Scores, cand: Candidates, method: str, form: str) -> np.ndarray:
    """One score per column: [layer, position, column].

    A: mean over the column name's tokens. singer.name and concert.name always tie.
    B: A + mean over the table name's tokens, equal weight, which can tell them apart.
    form is one spelling, or "combined": the probabilities of the three spellings added up.
    """
    if method not in ("A", "B"):
        raise ValueError(f"unknown multi-token method {method!r}")
    index = {t: i for i, t in enumerate(scores.token_ids)}
    logprobs = scores.logprobs

    def mean_over(token_lists):
        return np.stack([logprobs[..., [index[t] for t in toks]].mean(-1) for toks in token_lists], axis=-1)

    if form == "combined":
        result = np.logaddexp.reduce([mean_over(cand.column_tokens[f]) for f in FORMS])
    else:
        result = mean_over(cand.column_tokens[form])
    return result if method == "A" else result + mean_over(cand.table_tokens)

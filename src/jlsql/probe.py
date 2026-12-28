"""The trained-probe study, step 1 (docs/PROBE.md): train on build and choose one setup.

A probe is a weighted sum of the numbers inside the model, with weights learned from examples. It
learns from pairs: in the same query, one right and one wrong column. It then has to add something
to the free signals (word matching, the model's confidence, and three plain facts).

The vectors are kept in memory only. What is saved: the free signals, the probes' scores and the
chosen probe's weights.
"""

import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from jlsql import pilot, recheck
from jlsql.analysis import auc
from jlsql.config import load_pinned, open_run
from jlsql.data import Schema, load_schemas
from jlsql.generate import encode
from jlsql.links import mentions
from jlsql.models import LoadedModel
from jlsql.pilot import LEVELS
from jlsql.prompt import build_prompt
from jlsql.readout import score_tokens
from jlsql.recheck import Case, interval, word_scores

SEED, FOLDS, SHUFFLES = 42, 5, 10
PENALTIES = (0.01, 0.1, 1.0, 10.0)  # how strongly large weights are held back; range set on made-up data
FREE = ("word_match", "confidence", "is_key", "shared_name", "place_in_query")
PLACES = ("before", "last")  # the token before the name (decides), the name's last token (reported)


# --- which queries, and where each column is written -----------------------------------------

def locate(tokenizer, schema: Schema, r: dict) -> dict[int, tuple[int, int]]:
    """Each column's first mention in the SQL: (its first token, its last token), as indices into
    the reply's tokens."""
    offset, ends = pilot.token_ends(tokenizer, r)
    token = lambda char: next(i for i, end in enumerate(ends) if end > char)
    return {c: (token(offset + places[0][0]), token(offset + places[0][1] - 1))
            for c, places in mentions(schema, r["sql"]).items()}


@dataclass(frozen=True)
class Item:
    record: dict
    case: Case | None  # None for a correct query
    places: dict[int, tuple[int, int]]


def pick_queries(records: list[dict], tokenizer) -> tuple[list[Item], dict]:
    """Every query with a right and a wrong column to compare, plus as many correct ones of the
    same difficulty."""
    schemas = load_schemas()
    cases = {c.qid: c for c in recheck.cases_of(records) if c.right}
    items, dropped = [], 0
    for r in pilot.select_cases([r for r in records if r["qid"] in cases or r["label"] == "correct"]):
        case, places = cases.get(r["qid"]), locate(tokenizer, schemas[r["db_id"]], r)
        needed = set(case.right + case.wrong) if case else set(r["written"])
        if needed <= set(places):
            items.append(Item(r, case, places))
        else:
            dropped += 1
    counts = Counter("compared" if i.case else "correct" for i in items)
    return items, {**counts, "dropped_because_a_column_could_not_be_traced": dropped}


# --- reading the model -----------------------------------------------------------------------

@torch.no_grad()
def read_vectors(m: LoadedModel, ids: list[int], positions: list[int], names: list[tuple[int, int]]):
    """One forward pass. Returns every layer's vectors at `positions` [position, layer, d], and how
    sure the model was of each name: the log-probability of its tokens, for names given as
    (first, last) positions."""
    vectors = [None] * m.n_layers
    asked = sorted({p for a, b in names for p in range(a, b + 1)})
    sure = {}

    def make_hook(layer: int):
        def hook(_module, _args, output):
            h = (output[0] if isinstance(output, tuple) else output)[0]
            vectors[layer] = h[positions].float().cpu()
            if layer == m.n_layers - 1:  # a token is predicted at the position before it
                wanted = torch.tensor([ids[p] for p in asked], device=m.device)
                logits, logz = score_tokens(m, h[[p - 1 for p in asked]].float(), wanted)
                sure.update(zip(asked, (logits.diagonal() - logz).tolist()))
        return hook

    handles = [block.register_forward_hook(make_hook(i)) for i, block in enumerate(m.blocks)]
    try:
        x = torch.tensor([ids], device=m.device)
        m.hf(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    out = torch.stack(vectors, dim=1)
    if not torch.isfinite(out).all():
        raise FloatingPointError("the vectors have inf or NaN values (fp16 overflow?)")
    return out, [sum(sure[p] for p in range(a, b + 1)) for a, b in names]


def plain_facts(schema: Schema, column: int) -> tuple[float, float]:
    """Is it a key, and does another table have a column with the same name?"""
    keys = set(schema.primary_keys) | {c for pair in schema.foreign_keys for c in pair}
    name = schema.columns[column].name.lower()
    return float(column in keys), float(sum(c.name.lower() == name for c in schema.columns) > 1)


@dataclass
class Data:
    rows: list[dict]           # one per column mention: qid, db_id, column, role
    free: np.ndarray           # [row, free signal]
    vectors: dict              # place -> [row, layer, d], in memory only
    items: list[Item]


def collect(m: LoadedModel, items: list[Item]) -> Data:
    """Read every query once. Nothing is written to disk."""
    cfg, schemas = load_pinned()["generation"], load_schemas()
    rows, free, vectors, start = [], [], {p: [] for p in PLACES}, time.time()
    for n, item in enumerate(items, 1):
        t, r = time.time(), item.record
        schema = schemas[r["db_id"]]
        prompt = build_prompt(m.tokenizer, schema, r["question"], thinking=r["thinking"])
        prompt_ids, _ = encode(m.tokenizer, prompt.text, cfg["max_prompt_tokens"])
        if len(prompt_ids) != r["prompt_tokens"]:
            raise ValueError(f"{r['qid']}: the prompt changed since its SQL was generated")
        columns = sorted(set(r["written"]) & set(item.places))
        spans = [tuple(len(prompt_ids) + i for i in item.places[c]) for c in columns]
        end = max(b for _, b in spans) + 1
        out, sure = read_vectors(m, (prompt_ids + r["new_ids"])[:end], [a - 1 for a, _ in spans] + [b for _, b in spans], spans)
        vectors["before"].append(out[: len(columns)].half())
        vectors["last"].append(out[len(columns) :].half())
        words = word_scores(schema, r["question"])
        for c, confidence in zip(columns, sure):
            role = "used" if item.case is None else "right" if c in item.case.right else "wrong" if c in item.case.wrong else "other"
            rows.append({"qid": r["qid"], "db_id": r["db_id"], "column": c, "role": role})
            free.append([words[c], confidence, *plain_facts(schema, c), item.places[c][0] / len(r["new_ids"])])
        pilot.report_speed(n, len(items), "read", start, time.time() - t)
    return Data(rows, np.array(free, dtype=float), {p: torch.cat(v) for p, v in vectors.items()}, items)


# --- pairs and folds -------------------------------------------------------------------------

@dataclass
class Pairs:
    right: np.ndarray   # row of the right column
    wrong: np.ndarray   # row of the wrong column
    query: np.ndarray   # which query the pair is from
    weight: np.ndarray  # each query counts once
    dbs: list[str]      # database per query
    fold: np.ndarray    # fold per pair


def make_folds(dbs: list[str]) -> dict[str, int]:
    """Whole databases go to one fold, largest first into the emptiest fold."""
    count, size, fold = Counter(dbs), [0] * FOLDS, {}
    names = sorted(count)
    random.Random(SEED).shuffle(names)
    for db in sorted(names, key=lambda d: -count[d]):
        fold[db] = size.index(min(size))
        size[fold[db]] += count[db]
    return fold


def make_pairs(rows: list[dict], folds: dict[str, int]) -> Pairs:
    by_query = defaultdict(lambda: {"right": [], "wrong": []})
    for i, row in enumerate(rows):
        if row["role"] in ("right", "wrong"):
            by_query[row["qid"]][row["role"]].append(i)
    right, wrong, query, weight, dbs = [], [], [], [], []
    for q, side in enumerate(by_query.values()):
        pairs = [(a, b) for a in side["right"] for b in side["wrong"]]
        dbs.append(rows[pairs[0][0]]["db_id"])
        for a, b in pairs:
            right.append(a), wrong.append(b), query.append(q), weight.append(1 / len(pairs))
    query = np.array(query)
    return Pairs(np.array(right), np.array(wrong), query, np.array(weight), dbs, np.array([folds[d] for d in dbs])[query])


def query_wins(margin: torch.Tensor, pairs: Pairs) -> torch.Tensor:
    """[..., pair] -> [..., query]: how often the right column beats the wrong one (ties half)."""
    win = (margin > 1e-9).double() + 0.5 * (margin.abs() <= 1e-9).double()
    out = torch.zeros(*margin.shape[:-1], len(pairs.dbs), dtype=torch.double, device=margin.device)
    where = torch.as_tensor(pairs.query, device=margin.device).expand(margin.shape)
    return out.scatter_add(-1, where, win * torch.as_tensor(pairs.weight, device=margin.device))


# --- the two kinds of regression -------------------------------------------------------------

def fit_probes(K: torch.Tensor, weight: torch.Tensor, penalties=PENALTIES) -> torch.Tensor:
    """Logistic regression on pairs with a penalty on large weights: [set, penalty, pair] amounts a,
    so that a probe's weights are the sum of a * (right vector - wrong vector).

    There are more numbers per vector (2,048) than pairs, so it is solved per pair rather than per
    number, which gives the same answer. K holds the products between the pairs' differences.
    weight is [set, pair], 0 for pairs that set may not see.
    Method: Rasmussen & Williams, Gaussian Processes for Machine Learning, algorithm 3.1.
    """
    n = K.shape[0]
    lam = torch.tensor(penalties, dtype=K.dtype, device=K.device)
    scaled = K / lam[:, None, None]                                   # [penalty, pair, pair]
    c = weight[:, None, :]                                            # [set, 1, pair]
    a = torch.zeros(len(weight), len(lam), n, dtype=K.dtype, device=K.device)
    eye = torch.eye(n, dtype=K.dtype, device=K.device)
    for _ in range(30):
        f = torch.einsum("pij,spj->spi", scaled, a)
        miss = torch.sigmoid(-f)                                      # how wrong each pair still is
        h = c * miss * (1 - miss)
        root = h.sqrt()
        b = h * f + c * miss
        inner = root * torch.einsum("pij,spj->spi", scaled, b)
        lower = torch.linalg.cholesky(eye + root[..., :, None] * scaled * root[..., None, :])
        new = b - root * torch.cholesky_solve(inner[..., None], lower)[..., 0]
        change = (new - a).abs().max()
        a = new
        if change < 1e-6:
            break
    else:
        raise ArithmeticError("the probe regression did not converge")
    return a / lam[:, None]


def fit_small(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Combine a handful of signals: x is [setup, pair, signal]. Returns [setup, signal] weights."""
    scale = ((weight[:, None] * x**2).sum(1) / weight.sum()).sqrt().clamp_min(1e-9)
    z = x / scale[:, None]
    b = torch.zeros(z.shape[0], z.shape[2], dtype=z.dtype, device=z.device)
    ridge = 1e-3 * torch.eye(z.shape[2], dtype=z.dtype, device=z.device)
    for _ in range(50):
        miss = torch.sigmoid(-(z @ b[..., None])[..., 0])
        grad = ((weight * miss)[..., None] * z).sum(1) - 1e-3 * b
        curve = torch.einsum("sni,sn,snj->sij", z, weight * miss * (1 - miss), z) + ridge
        step = torch.linalg.solve(curve, grad).clamp(-5, 5)
        b = b + step
        if step.abs().max() < 1e-8:
            break
    return b / scale


def combine(free: torch.Tensor, extra: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights for the free signals alone [signal], and with one extra score [setup, signal + 1].
    A probe that points the wrong way gets weight 0. It isn't flipped after the fact."""
    alone = fit_small(free[None], weight)[0]
    both = fit_small(torch.cat([free.expand(len(extra), -1, -1), extra[..., None]], -1), weight)
    ignored = torch.cat([alone, alone.new_zeros(1)])
    return alone, torch.where(both[:, -1:] > 0, both, ignored)


# --- cross-validation ------------------------------------------------------------------------

def hidden_sets() -> list[tuple[int, ...]]:
    """The folds each probe is not trained on: none, one, or two. Judging fold f needs a combination
    learned on the other folds, from probes that saw neither f nor the fold they score."""
    return [(), *((f,) for f in range(FOLDS)), *((f, g) for f in range(FOLDS) for g in range(f + 1, FOLDS))]


def cross_validate(free: torch.Tensor, scores: torch.Tensor, pairs: Pairs) -> tuple[torch.Tensor, torch.Tensor]:
    """free [pair, signal], scores [hidden set, setup, pair]: right minus wrong.
    Returns each query's result on its own held-out fold: free alone [query], with probe [setup, query]."""
    sets, fold = {s: i for i, s in enumerate(hidden_sets())}, torch.as_tensor(pairs.fold, device=free.device)
    weight = torch.as_tensor(pairs.weight, device=free.device)
    alone, both = torch.zeros(len(fold), dtype=free.dtype, device=free.device), torch.zeros(scores.shape[1:], dtype=free.dtype, device=free.device)
    for f in range(FOLDS):
        clean = torch.zeros_like(both)  # every pair scored by a probe that saw neither f nor its own fold
        for g in range(FOLDS):
            here = fold == g
            clean[:, here] = scores[sets[tuple(sorted({f, g}))]][:, here]
        train, test = fold != f, fold == f
        w1, w2 = combine(free[train], clean[:, train], weight[train])
        alone[test] = free[test] @ w1
        both[:, test] = (free[test] @ w2[:, :-1].T).T + clean[:, test] * w2[:, -1:]
    return query_wins(alone, pairs), query_wins(both, pairs)


def scales(vectors: torch.Tensor, rows: list[dict]) -> torch.Tensor:
    """[layer, d]: each number's usual spread, measured on correct queries only, so that no number
    dominates just because it is large and the compared queries stay untouched."""
    x = vectors[[i for i, r in enumerate(rows) if r["role"] == "used"]].float()
    spread = x.std(0)
    return spread.clamp_min(1e-3 * spread.median(-1, keepdim=True).values + 1e-9) * x.shape[-1] ** 0.5


def pair_products(vectors: torch.Tensor, scale: torch.Tensor, pairs: Pairs, layer: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    x = vectors[:, layer].to(device).double() / scale[layer].to(device).double()
    d = x[pairs.right] - x[pairs.wrong]
    return d, d @ d.T


def set_weights(pairs: Pairs, device) -> torch.Tensor:
    return torch.stack([torch.as_tensor(np.where(np.isin(pairs.fold, s), 0, pairs.weight), device=device) for s in hidden_sets()])


def shuffled_signs(pairs: Pairs, seed: int) -> np.ndarray:
    """For the control: right and wrong swapped in a random half of the queries, for the vectors only.
    The swap holds in training and in judging, so the vectors really say nothing about which column
    is right, while the free signals stay true."""
    return np.random.default_rng(seed).choice([-1.0, 1.0], len(pairs.dbs))[pairs.query]


def search(data: Data, pairs: Pairs, place: str, layers: list[int], penalties=PENALTIES, shuffles: int = 0, device="cpu"):
    """Every layer and penalty. Returns [setup, query] results with the probe, free alone [query], the
    probe by itself [setup, query], and the same search on swapped labels [shuffle, setup, query]."""
    free = torch.as_tensor(data.free[pairs.right] - data.free[pairs.wrong], device=device)
    scale, weight = scales(data.vectors[place], data.rows), set_weights(pairs, device)
    results, solo, swapped, start = [], [], [[] for _ in range(shuffles)], time.time()
    own = [hidden_sets().index((f,)) for f in pairs.fold]
    for n, layer in enumerate(layers, 1):
        t = time.time()
        _, K = pair_products(data.vectors[place], scale, pairs, layer, device)
        for k in range(-1, shuffles):  # -1 is the real labels
            sign = torch.as_tensor(shuffled_signs(pairs, k) if k >= 0 else np.ones(len(pairs.query)), device=device)
            products = K * sign[:, None] * sign
            scores = fit_probes(products, weight, penalties) @ products
            alone, both = cross_validate(free, scores, pairs)
            (results if k < 0 else swapped[k]).append(both.cpu())
            if k < 0:
                solo.append(query_wins(scores[own, :, range(len(own))].T, pairs).cpu())
        if place == PLACES[0]:
            pilot.report_speed(n, len(layers), "layers tried", start, time.time() - t)
    return torch.cat(results), alone.cpu(), torch.cat(solo), [torch.cat(s) for s in swapped]


# --- the result ------------------------------------------------------------------------------

def preview(gains: np.ndarray, pairs: Pairs) -> np.ndarray:
    """Per query, the gain when its own fold had no say in which setup is chosen."""
    fold = np.zeros(len(pairs.dbs), dtype=int)
    fold[pairs.query] = pairs.fold
    out = np.zeros(gains.shape[1])
    for f in range(FOLDS):
        out[fold == f] = gains[gains[:, fold != f].mean(1).argmax()][fold == f]
    return out


def summary(values: np.ndarray, pairs: Pairs) -> dict:
    return {"value": round(float(values.mean()), 3), "ci": interval(values, pairs.dbs)}


def final_probe(data: Data, pairs: Pairs, layer: int, penalty: float, device, place: str = "before") -> dict:
    """The chosen probe trained on everything, as weights for raw vectors, plus how to combine it."""
    scale = scales(data.vectors[place], data.rows)
    d, K = pair_products(data.vectors[place], scale, pairs, layer, device)
    amounts = fit_probes(K, set_weights(pairs, device), (penalty,))[:, 0]
    raw = (amounts @ d).cpu() / scale[layer].double()  # [hidden set, d]
    free = torch.as_tensor(data.free[pairs.right] - data.free[pairs.wrong])
    own = [hidden_sets().index((f,)) for f in pairs.fold]
    x = data.vectors[place][:, layer].double()
    held_out = ((raw @ x.T)[:, pairs.right] - (raw @ x.T)[:, pairs.wrong])[own, range(len(own))]
    alone, both = combine(free, held_out[None], torch.as_tensor(pairs.weight))
    return {"probe": raw[0].numpy(), "by_hidden_set": raw.numpy(), "free_only": alone.numpy(), "combined": both[0].numpy()}


def detection(data: Data, chosen: dict, folds: dict[str, int], layer: int) -> dict:
    """Not part of the decision: does the query have a wrong column at all? Each query's warning is its
    most suspicious column. The baseline also knows difficulty, column count and schema size."""
    schemas, sets = load_schemas(), hidden_sets()
    x = data.vectors["before"][:, layer].double().numpy()
    rows_of = defaultdict(list)
    for i, row in enumerate(data.rows):
        rows_of[row["qid"]].append(i)
    items = [i for i in data.items if i.record["db_id"] in folds]
    base, full, wrong, dbs = [], [], [], []
    for item in items:
        r, i = item.record, rows_of[item.record["qid"]]
        probe = x[i] @ chosen["by_hidden_set"][sets.index((folds[r["db_id"]],))]
        plain = [LEVELS.index(r["hardness"]), len(r["written"]), len(schemas[r["db_id"]].columns)]
        base.append([-(data.free[i] @ chosen["free_only"]).min(), *plain])
        full.append([-(data.free[i] @ chosen["combined"][:-1] + probe * chosen["combined"][-1]).min(), *plain])
        wrong.append(item.case is not None), dbs.append(r["db_id"])
    wrong, fold = np.array(wrong), np.array([folds[d] for d in dbs])

    def held_out(features):
        f, out = np.array(features, dtype=float), np.zeros(len(features))
        for k in range(FOLDS):
            a, b = f[(fold != k) & wrong], f[(fold != k) & ~wrong]
            z = torch.as_tensor((a[:, None] - b[None]).reshape(-1, f.shape[1]))  # every wrong-correct pair
            out[fold == k] = f[fold == k] @ fit_small(z[None], torch.full((len(z),), 1 / len(z) * len(a), dtype=torch.double))[0].numpy()
        # compare within a fold only: each fold has its own weights
        return np.array([np.mean([(s > t) + 0.5 * (s == t) for t in out[(fold == g) & ~wrong]]) for s, g in zip(out[wrong], fold[wrong])])

    a, b, names = held_out(base), held_out(full), [d for d, w in zip(dbs, wrong) if w]
    return {"wrong": int(wrong.sum()), "correct": int((~wrong).sum()), "auc_free": round(float(a.mean()), 3),
            "auc_with_probe": round(float(b.mean()), 3), "gain_ci": interval(b - a, names)}


def analyse(data: Data, *, device: str = "cpu", shuffles: int = SHUFFLES) -> tuple[dict, dict]:
    """The step 1 result, and the chosen probe's weights."""
    folds = make_folds([i.record["db_id"] for i in data.items if i.case])
    pairs, n_layers = make_pairs(data.rows, folds), data.vectors["before"].shape[1]
    layers = list(range(1, n_layers))
    both, alone, solo, swapped = search(data, pairs, "before", layers, shuffles=shuffles, device=device)
    both, alone, solo = both.numpy(), alone.numpy(), solo.numpy()
    gains = both - alone
    k = int(gains.mean(1).argmax())
    layer, penalty = layers[k // len(PENALTIES)], PENALTIES[k % len(PENALTIES)]
    zero = search(data, pairs, "before", [0], device=device)[0].numpy() - alone
    last = search(data, pairs, "last", [layer], (penalty,), device=device)[0].numpy()[0] - alone
    luck = sorted(float((s.numpy() - alone).mean(1).max()) for s in swapped)
    gain = float(gains[k].mean())
    chosen = final_probe(data, pairs, layer, penalty, device)
    report = {
        "queries": len(pairs.dbs), "databases": len(set(pairs.dbs)), "pairs": len(pairs.query),
        "free_signals": summary(alone, pairs),
        "chosen": {"layer": layer, "penalty": penalty, "place": "before"},
        "with_probe": summary(both[k], pairs), "gain": {"value": round(gain, 4), "ci": interval(gains[k], pairs.dbs)},
        "bar": recheck.GAIN_BAR, "go_to_step_3": gain >= recheck.GAIN_BAR,
        "not_part_of_the_decision": {
            "gain_if_each_fold_had_no_say_in_the_choice": summary(preview(gains, pairs), pairs),
            "probe_alone": summary(solo[k], pairs),
            "best_gain_with_right_and_wrong_swapped_at_random": [round(x, 4) for x in luck],
            "best_gain_on_layer_0": round(float(zero.mean(1).max()), 4),
            "gain_at_the_names_last_token": summary(last, pairs),
            "whole_query": detection(data, chosen, folds, layer),
            "best_gain_by_layer": {l: round(float(gains[i * len(PENALTIES) : (i + 1) * len(PENALTIES)].mean(1).max()), 4) for i, l in enumerate(layers)},
        },
    }
    return report, chosen


# --- the Colab run ---------------------------------------------------------------------------

def old_records(root: Path) -> list[dict]:
    """Every build question that already has SQL: the pilot's first 2,400 and the re-check's 1,501."""
    wanted = {f"pilot_{recheck.MODEL}": pilot.pilot_questions(recheck.OLD_QUESTIONS), f"recheck_{recheck.MODEL}": recheck.fresh_questions()}
    out = []
    for name, questions in wanted.items():
        have = {r["qid"]: r for r in pilot.load_records(Path(root) / name)}
        missing = [q.qid for q in questions if q.qid not in have]
        if missing:
            raise FileNotFoundError(f"{Path(root) / name / 'generations.jsonl'} lacks {len(missing)} of {len(questions)} questions. "
                                    "Turn USE_DRIVE on and sign in with the account the earlier runs used")
        out += [have[q.qid] for q in questions]
    return out


def self_test(device: str) -> None:
    """Train on made-up vectors first, so that a problem with the GPU shows up before the long read."""
    rng, rows, v = np.random.default_rng(0), [], []
    for q in range(60):
        for c, role in enumerate(("right", "wrong") if q < 40 else ("used", "used")):
            rows.append({"qid": q, "db_id": f"db{q % 10}", "column": c, "role": role})
            v.append(rng.normal(size=(2, 2048)) + 0.2 * (role != "wrong"))
    data = Data(rows, rng.normal(size=(len(rows), len(FREE))), {"before": torch.tensor(np.array(v)).half()}, [])
    pairs = make_pairs(rows, make_folds([r["db_id"] for r in rows if r["role"] == "right"]))
    both, alone, _, _ = search(data, pairs, "before", [0, 1], shuffles=1, device=device)
    final_probe(data, pairs, 1, 1.0, device)
    if both.mean() < alone.mean() + 0.2:
        raise RuntimeError("the self-test failed: the probe missed an obvious made-up signal")
    print("Self-test passed")


def run_step1(root: Path, *, key: str = recheck.MODEL, device: str = "cuda", records: list[dict] | None = None, shuffles: int = SHUFFLES) -> dict:
    """Read, train, choose, save. The vectors are never saved, so after a disconnect the reading
    starts again. Once there is a result, it is shown and not computed again."""
    from jlsql.models import load_model

    pin = load_pinned()
    config = {"model": pin["models"][key]["id"], "model_revision": pin["models"][key]["revision"], "seed": SEED, "folds": FOLDS,
              "penalties": list(PENALTIES), "free_signals": list(FREE), "shuffles": shuffles, "bar": recheck.GAIN_BAR}
    run_dir = open_run(f"probe_{key}", config, root)
    path = run_dir / "report.json"
    if path.exists():
        print("Step 1 was already computed. This is the saved result.")
    else:
        self_test(device)
        records = records or old_records(root)
        m = load_model(key, device=device)
        items, counts = pick_queries(records, m.tokenizer)
        print(f"1 of 2: reading {counts}")
        data = collect(m, items)
        del m  # frees the GPU for the training
        torch.cuda.empty_cache()
        print("\n2 of 2: training")
        report, chosen = analyse(data, device=device, shuffles=shuffles)
        report["queries_read"] = counts
        held = data.vectors["before"][:, report["chosen"]["layer"]].double().numpy() @ chosen["probe"]
        with open(run_dir / "columns.jsonl", "w", encoding="utf-8") as f:
            for row, free, score in zip(data.rows, data.free, held):
                f.write(json.dumps({**row, **dict(zip(FREE, free.tolist())), "probe": float(score)}) + "\n")
        np.savez(run_dir / "weights.npz", **chosen)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")  # last, so it marks a finished run
    report = json.loads(path.read_text(encoding="utf-8"))
    print_step1(report)
    return report


def print_step1(r: dict) -> None:
    more, pct = r["not_part_of_the_decision"], lambda v: f"{100 * v:.1f}"
    span = lambda s: f"{pct(s['value'])} ({pct(s['ci'][0])} to {pct(s['ci'][1])})"
    print(f"\n{r['queries']} queries compared, from {r['databases']} databases")
    print(f"Free signals: {span(r['free_signals'])}%")
    print(f"With the probe: {span(r['with_probe'])}%  [layer {r['chosen']['layer']}, penalty {r['chosen']['penalty']:g}]")
    print(f"Best gain: {span(r['gain'])} points. Bar: {pct(r['bar'])}")
    print("STEP 1: " + ("GO ON to the final test" if r["go_to_step_3"] else "STOP, the best gain is under the bar"))
    print("\nNot part of the decision:")
    print(f"  gain when each fold has no say in the choice: {span(more['gain_if_each_fold_had_no_say_in_the_choice'])}")
    print(f"  best gain with labels swapped at random, each try: {', '.join(pct(v) for v in more['best_gain_with_right_and_wrong_swapped_at_random'])}")
    print(f"  best gain on layer 0: {pct(more['best_gain_on_layer_0'])}")
    print(f"  probe alone: {span(more['probe_alone'])}%")
    print(f"  gain at the name's last token: {span(more['gain_at_the_names_last_token'])}")
    q = more["whole_query"]
    print(f"  spotting wrong queries (AUC): {q['auc_free']} free, {q['auc_with_probe']} with the probe")

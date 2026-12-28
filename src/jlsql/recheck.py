"""The pilot re-check (docs/RECHECK.md): does the lens know anything about the wrong column?

The pilot compared different queries, so queries with more columns or bigger databases got bigger
warnings whatever the lens said. Here, columns are only compared with others in the same query.
Everything is read at one position, the token just before the SQL. Runs on the CPU.
"""

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jlsql import pilot
from jlsql.analysis import FORMS_COMPARED, METHODS, SEED, SHARED_LENSES, separation_items
from jlsql.config import load_pinned, open_run
from jlsql.data import Question, Schema, load_schemas
from jlsql.labeler import RULE
from jlsql.links import Links, real_uses
from jlsql.models import load_tokenizer
from jlsql.readout import Scores, column_scores, make_candidates
from jlsql.store import is_done, load_scores

PLAN_BAR, GAIN_BAR, MIN_OTHERS = 0.60, 0.03, 5  # set by Avanish on 2026-12-27, before any re-check score
MODEL, OLD_QUESTIONS = "qwen3.5-2b", 2400


# --- word matching, the cheap rival ---------------------------------------------------------

def words(text: str) -> set[str]:
    """Lower-case words; splits snake_case and camelCase, and drops a plural s."""
    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ").lower()
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z]+|\d+", split)}


def overlap(name: str, question: set[str]) -> float:
    return len(words(name) & question) / max(1, len(words(name)))


def word_scores(schema: Schema, question: str) -> np.ndarray:
    """Per column: share of its name's words that are in the question, plus the same for its table."""
    q = words(question)
    return np.array([overlap(c.name, q) + overlap(c.table, q) for c in schema.columns])


# --- which columns are compared --------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    qid: str
    db_id: str
    half: str
    word: np.ndarray           # word-matching score per schema column
    wrong: tuple[int, ...]     # really used, not in gold, and not just the other side of a gold key
    missing: tuple[int, ...]   # gold really needs it, and the query never names it
    right: tuple[int, ...]     # really used by the query, and gold uses it too


def make_case(schema: Schema, r: dict) -> Case | None:
    """None unless the query has a wrong column and something in the same query to compare it with."""
    if r["label"] != "wrong_column":
        return None
    gold, found = real_uses(schema, r["gold_sql"]), real_uses(schema, r["sql"])
    if gold is None or found is None:
        return None
    links = Links(schema)
    wrong = tuple(i for i in r["extra"] if not any(links.normal(i, j) for j in r["gold"]))
    missing = tuple(sorted(gold[0] - found[0] - set(r["written"])))
    right = tuple(sorted((found[0] & set(r["gold"])) - set(r["extra"])))
    if not wrong or not (missing or right):
        return None
    return Case(r["qid"], r["db_id"], r["half"], word_scores(schema, r["question"]), wrong, missing, right)


# --- lens scores, with each column's habit removed --------------------------------------------

def all_setups(lenses, n_layers: int) -> list[tuple]:
    """(lens, layer, method, spelling), the last layer included: it is the model's own output,
    reported for comparison but never chosen."""
    return list(itertools.product(lenses, range(n_layers), METHODS, FORMS_COMPARED))


def raw_scores(run_dir: Path, model_key: str, records: list[dict], lenses=SHARED_LENSES) -> tuple[list[tuple], dict]:
    """The setups, and for each question an array [setup, column], just before the SQL."""
    schemas, tokenizer, candidates, out, n_layers = load_schemas(), load_tokenizer(model_key), {}, {}, None
    for r in records:
        db = r["db_id"]
        if db not in candidates:
            candidates[db] = make_candidates(tokenizer, schemas[db])
        rows = []
        for lens in lenses:
            s, meta = load_scores(run_dir, r["qid"], lens)
            p = s.positions.index(meta["sql_start"] - 1)
            here = Scores(s.lens, (s.positions[p],), s.token_ids, s.logits[:, [p]], s.logz[:, [p]])
            n_layers = s.logits.shape[0]
            # [layer, method and spelling, column], in the order of all_setups
            rows.append(np.stack([column_scores(here, candidates[db], method, form)[:, 0]
                                  for method, form in itertools.product(METHODS, FORMS_COMPARED)], axis=1))
        stacked = np.stack(rows)
        out[r["qid"]] = stacked.reshape(-1, stacked.shape[-1])
    return all_setups(lenses, n_layers), out


def sql_key(db_id: str, gold_sql: str) -> tuple[str, str]:
    """Spider asks the same thing in several ways; those rephrasings share their gold SQL."""
    return db_id, re.sub(r"\s+", " ", gold_sql.lower().strip(" ;"))


def same_sql(r: dict) -> tuple[str, str]:
    return sql_key(r["db_id"], r["gold_sql"])


def remove_habit(raw: dict, pool_raw: dict, records: dict[str, dict], qids) -> dict:
    """A column's score minus its average over other questions on the same database.

    Some columns always score high, for example because their names are short. What is left is what
    this question changed. Leaves out rephrasings; skips a case with fewer than MIN_OTHERS others.
    """
    by_db = defaultdict(list)
    for q in pool_raw:
        by_db[records[q]["db_id"]].append(q)
    out = {}
    for q in qids:
        others = [pool_raw[o] for o in by_db[records[q]["db_id"]]
                  if o != q and same_sql(records[o]) != same_sql(records[q])]
        if len(others) >= MIN_OTHERS:
            out[q] = raw[q] - np.mean(others, axis=0)
    return out


# --- check 1 and check 2 --------------------------------------------------------------------

def win_rate(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Over all pairs, how often the first group's column scores above the second's (ties half).
    Both are [setup, column]; one number per setup."""
    a, b = high[:, :, None], low[:, None, :]
    return ((a > b) + 0.5 * (a == b)).mean((1, 2))


def check1_values(cases: list[Case], scores: dict) -> np.ndarray:
    """[query, setup]: how often the wrong column scores above the gold one it replaced."""
    return np.array([win_rate(scores[c.qid][:, c.wrong], scores[c.qid][:, c.missing]) for c in cases])


def check2_pairs(case: Case, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right column minus wrong column, for word matching [pair] and for the lens [setup, pair]."""
    a, b = map(list, zip(*itertools.product(case.right, case.wrong)))
    return case.word[a] - case.word[b], scores[:, a] - scores[:, b]


def fit_weights(word: np.ndarray, lens: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """How much to trust each signal: logistic regression on "the right column wins this pair".

    Weights can't be negative. Check 2 says the wrong column scores lower, so a lens that points
    the other way gets weight 0 and adds nothing, instead of being flipped after the fact.
    """
    x = np.stack([word, lens])
    scale = np.maximum(np.sqrt((weight * x**2).sum(1) / weight.sum()), 1e-9)
    x = x / scale[:, None]

    def solve(use: list[int]) -> np.ndarray:
        b, z = np.zeros(len(use)), x[use]
        for _ in range(50):  # Newton steps; the small ridge keeps weights finite if a signal never errs
            p = 1 / (1 + np.exp(np.clip(b @ z, -30, 30)))
            grad = (weight * p * z).sum(1) - 1e-3 * b
            step = np.linalg.solve((weight * p * (1 - p) * z) @ z.T + 1e-3 * np.eye(len(use)), grad)
            b = b + np.clip(step, -5, 5)
            if np.abs(step).max() < 1e-8:
                break
        full = np.zeros(2)
        full[use] = b
        return full

    b = solve([0, 1])
    if b[1] < 0:
        b = solve([0])
    elif b[0] < 0:
        b = solve([1])
    return tuple(float(v) for v in np.maximum(b, 0) / scale)


def pair_wins(margin: np.ndarray) -> float:
    return float(((margin > 0) + 0.5 * (margin == 0)).mean())


def fit_on(cases: list[Case], scores: dict, setup: int) -> tuple[float, float]:
    pairs = [check2_pairs(c, scores[c.qid][[setup]]) for c in cases]
    return fit_weights(np.concatenate([w for w, _ in pairs]), np.concatenate([s[0] for _, s in pairs]),
                       np.concatenate([np.full(len(w), 1 / len(w)) for w, _ in pairs]))  # each query counts once


def check2_values(cases: list[Case], scores: dict, setup: int, weights: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Per query: how often the right column beats the wrong one, by word matching and by both signals."""
    word, both = [], []
    for c in cases:
        w, s = check2_pairs(c, scores[c.qid][[setup]])
        word.append(pair_wins(w))
        both.append(pair_wins(weights[0] * w + weights[1] * s[0]))
    return np.array(word), np.array(both)


def interval(values: np.ndarray, dbs: list[str], n: int = 5000) -> list[float]:
    """95% interval from resampling whole databases: questions on one database aren't independent."""
    names, which = np.unique(dbs, return_inverse=True)
    total, count = np.bincount(which, values), np.bincount(which)
    pick = np.random.default_rng(SEED).integers(0, len(names), (n, len(names)))
    return [round(float(x), 3) for x in np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])]


# --- results ---------------------------------------------------------------------------------

def split_cases(cases: list[Case], scores: dict) -> tuple[list[Case], list[Case]]:
    known = [c for c in cases if c.qid in scores]
    return [c for c in known if c.missing], [c for c in known if c.right]


def result1(cases: list[Case], scores: dict, setup: int) -> dict:
    v, dbs = check1_values(cases, scores)[:, setup], [c.db_id for c in cases]
    ci = interval(v, dbs)
    word = np.array([win_rate(c.word[None, c.wrong], c.word[None, c.missing])[0] for c in cases])
    return {"queries": len(v), "databases": len(set(dbs)), "wrong_above_gold": round(float(v.mean()), 3), "ci": ci,
            "word_matching": round(float(word.mean()), 3)}


def result2(cases: list[Case], scores: dict, setup: int, weights: tuple[float, float]) -> dict:
    word, both = check2_values(cases, scores, setup, weights)
    dbs, gain = [c.db_id for c in cases], float((both - word).mean())
    ci = interval(both - word, dbs)
    alone = np.array([win_rate(scores[c.qid][[setup]][:, c.right], scores[c.qid][[setup]][:, c.wrong])[0] for c in cases])
    return {"queries": len(word), "databases": len(set(dbs)), "word_matching": round(float(word.mean()), 3),
            "with_lens": round(float(both.mean()), 3), "gain": round(gain, 3), "gain_ci": ci,
            "lens_alone": round(float(alone.mean()), 3)}


def _gains(cases: list[Case], scores: dict, options: list[int]) -> np.ndarray:
    """Average gain over word matching, always with weights fitted on the other half's databases."""
    halves = [[c for c in cases if c.half == h] for h in ("config", "test")]
    out = []
    for k in options:
        gain = [np.subtract(*check2_values(b, scores, k, fit_on(a, scores, k))[::-1]) for a, b in (halves, halves[::-1])]
        out.append(np.concatenate(gain).mean())
    return np.array(out)


def choose(cases: list[Case], scores: dict, setups: list[tuple]) -> dict:
    """Step 1: pick one setup per check on the old questions. Exploratory, so it never says "pass":
    even with random scores, the best of 184 setups clears both bars here.

    "preview" picks on one half of the databases and scores the other half, so it isn't inflated
    by picking the best of many. "best_random" shows how good the best of as many random lenses looks.
    """
    last = max(s[1] for s in setups)
    options = [i for i, s in enumerate(setups) if s[1] != last]
    c1, c2 = split_cases(cases, scores)
    rng = np.random.default_rng(SEED)
    noise = {c.qid: rng.normal(size=(len(options), len(c.word))) for c in c1 + c2}

    def own_output(k: int) -> int:
        return setups.index((setups[k][0], last, *setups[k][2:]))

    def describe(k: int) -> dict:
        return dict(zip(("lens", "layer", "method", "spelling"), setups[k]))

    def half(cs, name):
        return [c for c in cs if c.half == name]

    k1 = options[int(np.argmax(check1_values(c1, scores)[:, options].mean(0)))]
    p1 = options[int(np.argmax(check1_values(half(c1, "config"), scores)[:, options].mean(0)))]
    k2 = options[int(np.argmax(_gains(c2, scores, options)))]
    p2 = options[int(np.argmax([np.subtract(*check2_values(half(c2, "config"), scores, k, fit_on(half(c2, "config"), scores, k))[::-1]).mean()
                                for k in options]))]
    weights = fit_on(c2, scores, k2)
    return {
        "setups_tried": len(options),
        "check1": {"setup": describe(k1), "on_all_old_questions": result1(c1, scores, k1),
                   "preview": {"setup": describe(p1), **result1(half(c1, "test"), scores, p1)},
                   "model_output": result1(c1, scores, own_output(k1))["wrong_above_gold"],
                   "best_random": round(float(check1_values(c1, noise).mean(0).max()), 3)},
        "check2": {"setup": describe(k2), "weights": {"words": weights[0], "lens": weights[1]},
                   "on_all_old_questions": result2(c2, scores, k2, weights),
                   "preview": {"setup": describe(p2), **result2(half(c2, "test"), scores, p2, fit_on(half(c2, "config"), scores, p2))},
                   "model_output_gain": round(float(_gains(c2, scores, [own_output(k2)])[0]), 3),
                   "best_random_gain": round(float(_gains(c2, noise, list(range(len(options)))).max()), 3)},
    }


def confirm(cases: list[Case], scores: dict, setups: list[tuple], chosen: dict) -> dict:
    """Step 2: the frozen setups and weights, scored once on fresh questions. This is the verdict."""
    def index(check: str) -> int:
        s = chosen[check]["setup"]
        return setups.index((s["lens"], s["layer"], s["method"], s["spelling"]))

    c1, c2 = split_cases(cases, scores)
    w = chosen["check2"]["weights"]
    r1, r2 = result1(c1, scores, index("check1")), result2(c2, scores, index("check2"), (w["words"], w["lens"]))
    r1["passes"] = bool(r1["wrong_above_gold"] >= PLAN_BAR and r1["ci"][0] > 0.5)
    r2["passes"] = bool(r2["gain"] >= GAIN_BAR and r2["gain_ci"][0] > 0)
    then = {(True, True): "full study as planned, with the warning score rebuilt on check 2",
            (True, False): "narrower study: how early and is it causal, with no warning demo",
            (False, True): "study built around the warning; H1 is reported as failed",
            (False, False): "pivot to the trained probe"}
    return {"check1": r1, "check2": r2, "then": then[r1["passes"], r2["passes"]]}


def unnamed_tables(records: list[dict], raw: dict, setups: list[tuple], setup: dict) -> dict:
    """Table separation, only where no word of the right table's name is in the question. Not part
    of the decision. Method B, because A can't tell same-name columns apart."""
    k, schemas, hit, chance = setups.index((setup["lens"], setup["layer"], "B", setup["spelling"])), load_schemas(), [], []
    for r in records:
        schema, q = schemas[r["db_id"]], words(r["question"])
        for i, same in separation_items(schema, r["written"], r["gold"]):
            if overlap(schema.columns[i].table, q) == 0:
                hit.append(same[int(np.argmax(raw[r["qid"]][k, same]))] == i)
                chance.append(1 / len(same))
    return {"columns": len(hit), "accuracy": round(float(np.mean(hit)), 3) if hit else None,
            "chance": round(float(np.mean(chance)), 3) if hit else None}


# --- step 2: fresh questions, on the GPU -----------------------------------------------------

def fresh_questions() -> list[Question]:
    """Build questions the pilot never used, without rephrasings of ones it did."""
    everything = pilot.pilot_questions()
    used = {sql_key(q.db_id, q.gold_sql) for q in everything[:OLD_QUESTIONS]}
    return [q for q in everything[OLD_QUESTIONS:] if sql_key(q.db_id, q.gold_sql) not in used]


def cases_of(records: list[dict]) -> list[Case]:
    schemas = load_schemas()
    return [c for r in records if (c := make_case(schemas[r["db_id"]], r))]


def run_fresh(root: Path, *, key: str = MODEL, device: str = "cuda") -> Path:
    """Write SQL for every fresh question, then read the internals of the queries the two checks
    need. Safe to call again after a disconnect. Prints counts only, never a result: the labels
    are checked blind first."""
    from jlsql.lens import load_lens
    from jlsql.models import load_model

    pinned = load_pinned()
    config = {"model": pinned["models"][key]["id"], "model_revision": pinned["models"][key]["revision"],
              "lenses": list(SHARED_LENSES), "seed": pinned["seed"], "generation": pinned["generation"], "label_rule": RULE}
    run_dir = open_run(f"recheck_{key}", config, root)
    m = load_model(key, device=device)
    print("1 of 2: writing SQL")
    records = pilot.generate_stage(m, run_dir, questions=fresh_questions())
    wanted = {c.qid for c in cases_of(records)}
    print("\n2 of 2: reading the internals")
    pilot.readout_stage(m, run_dir, [r for r in records if r["qid"] in wanted], [load_lens(m, name) for name in SHARED_LENSES])
    print(f"\nDone: {len(records)} questions written, {len(wanted)} queries read. No result is shown here on purpose.")
    return run_dir


def fresh_records(run_dir: Path) -> list[dict]:
    """The finished fresh run. Refuses a partial one, so nobody can peek and then add questions."""
    records = {r["qid"]: r for r in pilot.load_records(run_dir)}
    questions = fresh_questions()
    if missing := [q.qid for q in questions if q.qid not in records]:
        raise ValueError(f"{len(missing)} of {len(questions)} fresh questions have no SQL yet; finish the run first")
    records = [records[q.qid] for q in questions]
    if unread := [c.qid for c in cases_of(records) if not is_done(run_dir, c.qid, list(SHARED_LENSES))]:
        raise ValueError(f"{len(unread)} queries haven't been read yet; finish the run first")
    return records

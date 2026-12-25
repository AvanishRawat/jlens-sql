"""Pilot analysis and the go/no-go rule (docs/DESIGN.md, Pilot). Runs on the CPU from saved scores.

The rule was fixed before the pilot. Nothing here may change after seeing results.
"""

import itertools
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from jlsql.data import load_schemas
from jlsql.models import load_tokenizer
from jlsql.readout import column_scores, make_candidates
from jlsql.store import load_scores

AUC_BAR, P_BAR, SEPARATION_BAR, MIN_WRONG = 0.60, 0.05, 0.10, 60
SHARED_LENSES = ("jlens", "logit")   # the only ones used to choose the model and to decide go/no-go
METHODS, FORMS_COMPARED = ("A", "B"), ("space", "combined")
SEED = 42


# --- statistics ---------------------------------------------------------------------------

def auc(scores: np.ndarray, wrong: np.ndarray) -> np.ndarray:
    """Chance that a random wrong query scores above a random correct one (ties count half).

    scores may be [case] or [case, config]; returns one AUC per config.
    """
    a, b = scores[wrong], scores[~wrong]
    return ((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])).mean((0, 1))


def permutation_p(scores: np.ndarray, wrong: np.ndarray, n: int = 10_000) -> float:
    """How often shuffled wrong/correct labels give an AUC at least this high (one-sided)."""
    rng = np.random.default_rng(SEED)
    observed = auc(scores, wrong)
    greater = scores[:, None] > scores[None, :]
    wins = greater + 0.5 * (scores[:, None] == scores[None, :])
    hits = 0
    for _ in range(n):
        w = rng.permutation(wrong)
        hits += wins[np.ix_(w, ~w)].mean() >= observed - 1e-12
    return (hits + 1) / (n + 1)


def bootstrap_ci(values_fn, n_items: int, n: int = 2000) -> list[float]:
    """95% interval from resampling questions with replacement."""
    rng = np.random.default_rng(SEED)
    stats = [values_fn(rng.integers(0, n_items, n_items)) for _ in range(n)]
    return [round(float(x), 3) for x in np.nanpercentile(stats, [2.5, 97.5])]


def auc_ci(scores: np.ndarray, wrong: np.ndarray) -> list[float]:
    def one(i):
        return auc(scores[i], wrong[i]) if 0 < wrong[i].sum() < len(i) else np.nan
    return bootstrap_ci(one, len(wrong))


# --- per-query measures ---------------------------------------------------------------------

def warning_gaps(columns: np.ndarray, written: list[int]) -> tuple[np.ndarray, int]:
    """For each written column: best rival's score minus its own. A rival is any schema column
    the query doesn't use. Returns the gaps and the index of the best rival.

    The query's warning score is its largest gap: "you wrote this, but another column looked better".
    """
    rivals = np.setdiff1d(np.arange(len(columns)), written)
    if len(rivals) == 0:
        return np.full(len(written), -np.inf), -1
    best = rivals[np.argmax(columns[rivals])]
    return columns[best] - columns[written], int(best)


def separation_items(schema, written: list[int], gold: list[int]) -> list[tuple[int, list[int]]]:
    """(written column, all columns sharing its name) wherever the table has to be told apart.
    Skipped if the query uses the name from two tables, since then either table is right, and if
    gold doesn't use the column: a query can be correct through an unneeded join, and then its
    table isn't known to be the right one."""
    groups = defaultdict(list)
    for i, c in enumerate(schema.columns):
        groups[c.name.lower()].append(i)
    items = []
    for i in written:
        same = groups[schema.columns[i].name.lower()]
        if len(same) > 1 and len(set(same) & set(written)) == 1 and i in gold:
            items.append((i, same))
    return items


def configs(lenses, n_layers: int) -> list[tuple]:
    """Every (lens, layer, method, spelling). The last layer is left out: there the readout is
    the model's own output, not a lens."""
    return list(itertools.product(lenses, range(n_layers - 1), METHODS, FORMS_COMPARED))


# --- one model ------------------------------------------------------------------------------

def load_case_data(run_dir: Path, model_key: str, cases: list[dict], lenses) -> dict:
    """Reduce the saved scores to what the analysis needs, at the position just before the SQL."""
    schemas, tokenizer = load_schemas(), load_tokenizer(model_key)
    out = {"gap": defaultdict(list), "top_is_wrong": defaultdict(list), "next_column": defaultdict(list)}
    for r in cases:
        schema = schemas[r["db_id"]]
        cand = make_candidates(tokenizer, schema)
        names = np.array([c.name.lower() for c in schema.columns])
        for lens in lenses:
            scores, meta = load_scores(run_dir, r["qid"], lens)
            pos = {p: i for i, p in enumerate(scores.positions)}
            before_sql = pos[meta["sql_start"] - 1]
            for method, form in itertools.product(METHODS, FORMS_COMPARED):
                table = column_scores(scores, cand, method, form)  # [layer, position, column]
                for layer in range(table.shape[0]):
                    key, row = (lens, layer, method, form), table[layer, before_sql]
                    gaps, _ = warning_gaps(row, r["written"])
                    out["gap"][key].append(gaps.max())
                    out["top_is_wrong"][key].append(r["written"][int(gaps.argmax())] in r["extra"])
            # Lens quality: does the best column name match the name written next? Names, not
            # tables, so method A is enough.
            table = column_scores(scores, cand, "A", "combined")
            for layer in range(table.shape[0]):
                out["next_column"][lens, layer].append(
                    [names[int(np.argmax(table[layer, pos[p]]))] == name for p, name in meta["column_steps"]])
    return {k: dict(v) for k, v in out.items()}


def load_separation(run_dir: Path, model_key: str, cases: list[dict], lenses) -> dict:
    """For each configuration and query: did the written column beat its namesakes in other tables,
    at the position just before the SQL? With method B, since A always ties them."""
    schemas, tokenizer = load_schemas(), load_tokenizer(model_key)
    out = defaultdict(list)
    for r in cases:
        schema = schemas[r["db_id"]]
        cand = make_candidates(tokenizer, schema)
        items = separation_items(schema, r["written"], r["gold"])
        for lens in lenses:
            scores, meta = load_scores(run_dir, r["qid"], lens)
            p = scores.positions.index(meta["sql_start"] - 1)
            before_sql = replace(scores, positions=scores.positions[p : p + 1],
                                 logits=scores.logits[:, p : p + 1], logz=scores.logz[:, p : p + 1])
            for form in FORMS_COMPARED:
                for layer, row in enumerate(column_scores(before_sql, cand, "B", form)[:, 0]):
                    out[lens, layer, "B", form].append(
                        [(same[int(np.argmax(row[same]))] == i, 1 / len(same)) for i, same in items])
    return dict(out)


def separation_result(per_case: list[list[tuple[bool, float]]]) -> dict:
    flat = [x for items in per_case for x in items]
    if not flat:
        return {"n_columns": 0, "accuracy": None, "chance": None, "above_chance": None}
    hit, chance = np.array(flat, dtype=float).T

    def above(i):
        chosen = [x for k in i for x in per_case[k]]
        return np.mean([h - c for h, c in chosen]) if chosen else np.nan
    return {"n_columns": len(flat), "accuracy": round(hit.mean(), 3), "chance": round(chance.mean(), 3),
            "above_chance": round((hit - chance).mean(), 3), "above_chance_ci": bootstrap_ci(above, len(per_case))}


def analyse_model(data: dict, cases: list[dict], lenses, n_layers: int) -> dict:
    """Choose the configuration on the config half, then test it once on the other half."""
    wrong = np.array([r["label"] == "wrong_column" for r in cases])
    test = np.array([r["half"] == "test" for r in cases])
    for half, mask in (("config", ~test), ("test", test)):
        if not wrong[mask].any() or wrong[mask].all():
            raise ValueError(f"the {half} half needs both wrong-column and correct cases")
    options = configs(lenses, n_layers)
    gaps = np.array([data["gap"][c] for c in options]).T  # [case, config]
    config_auc = auc(gaps[~test], wrong[~test])
    best = int(np.argmax(config_auc))  # first one on a tie
    lens, layer, method, form = options[best]
    held, held_wrong = gaps[test, best], wrong[test]

    caught = [i for i in np.flatnonzero(test) if wrong[i]]
    top = data["top_is_wrong"][options[best]]
    n_written = np.array([len(r["written"]) for r in cases], dtype=float)
    last = (lens, n_layers - 1, method, form)
    return {
        "chosen": {"lens": lens, "layer": layer, "method": method, "spelling": form},
        "configs_tried": len(options),
        "cases": {"config_half": [int(wrong[~test].sum()), int((~wrong[~test]).sum())],
                  "test_half": [int(held_wrong.sum()), int((~held_wrong).sum())]},
        "config_half_auc": round(float(config_auc[best]), 3),
        "auc": round(float(auc(held, held_wrong)), 3),
        "auc_ci": auc_ci(held, held_wrong),
        "p": round(permutation_p(held, held_wrong), 4),
        # On every correct test-half query with a table to tell apart, not only the matched ones.
        "separation": separation_result(data["separation"].get((lens, layer, "B", form), [])),
        # Not part of the rule; shown so a good AUC can be judged against cheap explanations.
        "reference": {
            "auc_number_of_columns_written": round(float(auc(n_written[test], held_wrong)), 3),
            "auc_model_output_no_lens": round(float(auc(np.array(data["gap"][last])[test], held_wrong)), 3),
        },
        "localization_preview": {
            "n": len(caught),
            "names_a_wrong_column": round(float(np.mean([top[i] for i in caught])), 3),
            "chance": round(float(np.mean([len(cases[i]["extra"]) / len(cases[i]["written"]) for i in caught])), 3),
        },
    }


def lens_quality(data: dict, cases: list[dict], lenses, n_layers: int) -> dict:
    """Top-1 accuracy at naming the column written next, by layer, on the config half."""
    keep = [i for i, r in enumerate(cases) if r["half"] == "config"]
    out = {}
    for lens in lenses:
        by_layer = [[x for i in keep for x in data["next_column"][lens, layer][i]] for layer in range(n_layers)]
        out[lens] = [round(float(np.mean(v)), 3) if v else None for v in by_layer]
    return out


# --- the decision ---------------------------------------------------------------------------

def decide(models: dict[str, dict]) -> dict:
    """Apply the go/no-go rule. The better model is picked on the config half, so picking it
    can't borrow luck from the test half."""
    better = max(models, key=lambda k: models[k]["config_half_auc"])
    r = models[better]
    above = r["separation"]["above_chance"]
    checks = {
        f"held-out AUC >= {AUC_BAR}": r["auc"] >= AUC_BAR,
        f"permutation p < {P_BAR}": r["p"] < P_BAR,
        f"table separation >= chance + {SEPARATION_BAR:.0%}": above is not None and above >= SEPARATION_BAR,
    }
    n_wrong = r["cases"]["config_half"][0] + r["cases"]["test_half"][0]
    return {"better_model": better, "checks": checks, "verdict": "GO" if all(checks.values()) else "STOP OR PIVOT",
            "wrong_column_cases": n_wrong, "enough_cases": n_wrong >= MIN_WRONG}


def analyse(runs: dict[str, dict]) -> dict:
    """runs: model key -> {"run_dir", "cases", "other_labels", "separation_cases", "lenses",
    "n_layers"}. other_labels: name -> cases under a secondary wrong-column label."""
    report = {"models": {}, "secondary": {}, "too_few_cases": [], "lens_quality": {}}
    for key, run in runs.items():
        # Correct queries are the same under every label, so this is shared.
        separation = load_separation(run["run_dir"], key, run["separation_cases"], run["lenses"])
        data = {**load_case_data(run["run_dir"], key, run["cases"], run["lenses"]), "separation": separation}
        report["models"][key] = analyse_model(data, run["cases"], SHARED_LENSES, run["n_layers"])
        report["lens_quality"][key] = lens_quality(data, run["cases"], run["lenses"], run["n_layers"])
        for lens in run["lenses"]:
            if lens not in SHARED_LENSES:
                report["secondary"][f"{key}/{lens}"] = analyse_model(data, run["cases"], (lens,), run["n_layers"])
        for name, cases in run["other_labels"].items():  # would another label have changed the answer?
            if len({(r["half"], r["label"] == "wrong_column") for r in cases}) < 4:
                report["too_few_cases"].append(f"{key} {name}")  # a half lacks wrong or correct cases
                continue
            data = {**load_case_data(run["run_dir"], key, cases, SHARED_LENSES), "separation": separation}
            report["secondary"][f"{key} {name}"] = analyse_model(data, cases, SHARED_LENSES, run["n_layers"])
    report["decision"] = decide(report["models"])
    return report


def print_report(report: dict) -> None:
    for key, n in report.get("labels", {}).items():
        print(f"{key}: {n['questions']} questions, " + ", ".join(f"{k} {v}" for k, v in n.items() if k != "questions"))
    for title, group in (("", report["models"]), ("SECONDARY (not used for the decision) ", report["secondary"])):
        for key, r in group.items():
            c, s, ref, loc = r["chosen"], r["separation"], r["reference"], r["localization_preview"]
            print(f"\n=== {title}{key} ===")
            print(f"Cases (wrong, correct): config half {r['cases']['config_half']}, test half {r['cases']['test_half']}")
            print(f"Chosen on the config half from {r['configs_tried']} configs: {c['lens']}, layer {c['layer']}, "
                  f"method {c['method']}, spelling {c['spelling']} (AUC there {r['config_half_auc']}, which is optimistic)")
            print(f"Held-out AUC      {r['auc']}  95% CI {r['auc_ci']}  permutation p {r['p']}")
            print(f"  for comparison: number of columns written {ref['auc_number_of_columns_written']}, "
                  f"model's own output {ref['auc_model_output_no_lens']}")
            if s["n_columns"]:
                print(f"Table separation  {s['accuracy']} vs chance {s['chance']}: {s['above_chance']:+} "
                      f"95% CI {s['above_chance_ci']} on {s['n_columns']} columns")
            else:
                print("Table separation  no columns to test")
            print(f"Largest gap is on a wrong column: {loc['names_a_wrong_column']} vs chance {loc['chance']} (n={loc['n']})")
    for name in report["too_few_cases"]:
        print(f"\n=== SECONDARY {name}: not analysed, because a half has no wrong-column or no correct cases ===")
    print("\n=== Lens quality: names the next column written, best layer (config half) ===")
    for key, lenses in report["lens_quality"].items():
        for lens, acc in lenses.items():
            top = max((a for a in acc[:-1] if a is not None), default=None)
            print(f"{key} {lens}: {top} at layer {acc.index(top) if top is not None else '-'} | model's own output {acc[-1]}")
    d = report["decision"]
    print(f"\n=== GO/NO-GO: {d['verdict']} (better model on the config half: {d['better_model']}) ===")
    for name, ok in d["checks"].items():
        print(f"  {'pass' if ok else 'FAIL'}  {name}")
    if not d["enough_cases"]:
        print(f"  WARNING: only {d['wrong_column_cases']} wrong-column cases, under the target of {MIN_WRONG}. "
              "Don't act on this verdict without discussing it.")


def save_report(report: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2, default=lambda x: x.item()) + "\n", encoding="utf-8")

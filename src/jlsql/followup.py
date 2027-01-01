"""The follow-up study (docs/FOLLOWUP.md). Step 1: try to break the last-token lead on build.
Step 3: test the frozen probe once on tune.

The lead: read at the last token of a column's name, a probe on layer 18 gained 4.6 points over the
free signals. At that token the model has just read the name itself, so two checks were missing: the
same probe with right and wrong swapped at random, and a probe on layer 0, which mostly sees the
token. Nothing is searched for layer 18: its setup is fixed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from jlsql import pilot, probe, recheck
from jlsql.analysis import auc
from jlsql.config import ROOT, load_pinned, open_run
from jlsql.data import Question, load_split
from jlsql.labeler import RULE
from jlsql.links import has_star
from jlsql.probe import PENALTIES, Data, Pairs, make_folds, make_pairs, search, summary

LAYER, PENALTY, PLACE, SHUFFLES, BAR = 18, 0.1, "last", 10, recheck.GAIN_BAR
FROZEN = ROOT / "configs/lead_probe.npz"  # step 1's probe, and how it combines with the free signals
VERDICTS = ("clear", "gold", "other")       # as in scripts/recheck_blind.py


def analyse_lead(data: Data, *, device: str = "cpu", shuffles: int = SHUFFLES, layer: int = LAYER) -> tuple[dict, dict, list[dict]]:
    """The three conditions, the probe's weights, and each query's results."""
    folds = make_folds([i.record["db_id"] for i in data.items if i.case])
    pairs = make_pairs(data.rows, folds)
    both, alone, solo, swapped = search(data, pairs, PLACE, [layer], (PENALTY,), shuffles=shuffles, device=device)
    zero = search(data, pairs, PLACE, [0], device=device)[0].numpy()  # its best penalty of four: harder to beat
    both, alone, solo = both.numpy()[0], alone.numpy(), solo.numpy()[0]
    z = int(zero.mean(1).argmax())
    gain, over_zero = float((both - alone).mean()), float((both - zero[z]).mean())
    luck = sorted(float((s.numpy()[0] - alone).mean()) for s in swapped)
    conditions = {
        "gain_over_free_signals_at_least_the_bar": gain >= BAR,
        "larger_than_every_swapped_try": all(gain > x for x in luck),
        "gain_over_free_signals_plus_layer_0_at_least_the_bar": over_zero >= BAR,
    }
    report = {
        "queries": len(pairs.dbs), "databases": len(set(pairs.dbs)), "pairs": len(pairs.query), "bar": BAR,
        "setup": {"layer": layer, "penalty": PENALTY, "place": PLACE},
        "free_signals": summary(alone, pairs), "with_probe": summary(both, pairs), "gain": summary(both - alone, pairs),
        "gain_with_right_and_wrong_swapped_at_random": [round(x, 4) for x in luck],
        "layer_0": {"penalty": PENALTIES[z], "gain": summary(zero[z] - alone, pairs)},
        "gain_over_free_signals_plus_layer_0": summary(both - zero[z], pairs),
        "conditions": conditions, "go_to_step_3": all(conditions.values()),
        "not_part_of_the_decision": {"probe_alone": summary(solo, pairs)},
    }
    return report, probe.final_probe(data, pairs, layer, PENALTY, device, PLACE), per_query(data, pairs, alone, both, zero[z])


def per_query(data: Data, pairs: Pairs, alone, both, zero) -> list[dict]:
    """How each query came out, so that the gains can be recomputed without the model."""
    qids = {q: data.rows[i]["qid"] for q, i in zip(pairs.query, pairs.right)}
    return [{"qid": qids[q], "db_id": db, "free": float(alone[q]), "with_probe": float(both[q]), "with_layer_0": float(zero[q])}
            for q, db in enumerate(pairs.dbs)]


def run_lead(root: Path, *, key: str = recheck.MODEL, device: str = "cuda", records: list[dict] | None = None,
             shuffles: int = SHUFFLES, layer: int = LAYER) -> dict:
    """Read, train, check, save. No vectors are saved, so a disconnect means reading again. Once
    there is a result, it is shown and not computed again."""
    from jlsql.models import load_model

    pin = load_pinned()
    config = {"model": pin["models"][key]["id"], "model_revision": pin["models"][key]["revision"], "seed": probe.SEED, "folds": probe.FOLDS,
              "layer": layer, "penalty": PENALTY, "place": PLACE, "layer_0_penalties": list(PENALTIES),
              "free_signals": list(probe.FREE), "shuffles": shuffles, "bar": BAR}
    run_dir = open_run(f"lead_{key}", config, root)
    path = run_dir / "report.json"
    if path.exists():
        print("This was already computed. This is the saved result.")
    else:
        probe.self_test(device)
        records = records or probe.old_records(root)
        m = load_model(key, device=device)
        items, counts = probe.pick_queries(records, m.tokenizer)
        print(f"1 of 2: reading {counts}")
        data = probe.collect(m, items)
        del m  # frees the GPU for the training
        torch.cuda.empty_cache()
        print("\n2 of 2: training")
        report, chosen, queries = analyse_lead(data, device=device, shuffles=shuffles, layer=layer)
        report["queries_read"] = counts
        with open(run_dir / "queries.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(q) + "\n" for q in queries)
        np.savez(run_dir / "weights.npz", **chosen)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")  # last, so it marks a finished run
    report = json.loads(path.read_text(encoding="utf-8"))
    print_lead(report)
    return report


def print_lead(r: dict) -> None:
    pct = lambda v: f"{100 * v:.1f}"
    span = lambda s: f"{pct(s['value'])} ({pct(s['ci'][0])} to {pct(s['ci'][1])})"
    mark = lambda name: "holds" if r["conditions"][name] else "FAILS"
    a, b, c = r["conditions"]
    print(f"\n{r['queries']} queries compared, from {r['databases']} databases. Layer {r['setup']['layer']}, the name's last token")
    print(f"Free signals: {span(r['free_signals'])}%.  With the probe: {span(r['with_probe'])}%")
    print(f"1. Gain over the free signals: {span(r['gain'])} points, bar {pct(r['bar'])}: {mark(a)}")
    print(f"2. Larger than with right and wrong swapped at random ({', '.join(pct(v) for v in r['gain_with_right_and_wrong_swapped_at_random'])}): {mark(b)}")
    print(f"3. Gain over the free signals plus a layer 0 probe: {span(r['gain_over_free_signals_plus_layer_0'])} points, bar {pct(r['bar'])}: {mark(c)}")
    print(f"   (layer 0 by itself gains {span(r['layer_0']['gain'])})")
    print("STEP 1: " + ("GO ON to the one test on tune" if r["go_to_step_3"] else "STOP, the lead is not confirmed"))


# --- step 3: one test on tune ----------------------------------------------------------------

def tune_questions() -> list[Question]:
    """Tune questions, without those whose gold query has SELECT * (as in the pilot)."""
    return [q for q in load_split("tune") if not has_star(q.gold_sql)]


def run_final(root: Path, *, key: str = recheck.MODEL, device: str = "cuda", questions: list[Question] | None = None,
              frozen: Path = FROZEN, layer: int = LAYER) -> Path:
    """Write SQL for every tune question, then score the columns with the frozen probe. Safe to call
    again after a disconnect. Prints counts only, never a result: the labels are judged blind first."""
    from jlsql.models import load_model

    pin, weights = load_pinned(), np.load(frozen)
    config = {"model": pin["models"][key]["id"], "model_revision": pin["models"][key]["revision"], "seed": pin["seed"],
              "generation": pin["generation"], "label_rule": RULE, "layer": layer, "place": PLACE, "free_signals": list(probe.FREE),
              "frozen_probe": hashlib.sha256(weights["probe"].tobytes() + weights["combined"].tobytes()).hexdigest()[:12]}
    run_dir = open_run(f"lead_final_{key}", config, root)
    m = load_model(key, device=device)
    print("1 of 2: writing SQL")
    records = pilot.generate_stage(m, run_dir, questions=questions or tune_questions())
    items, counts = probe.pick_queries(records, m.tokenizer)
    path = run_dir / "columns.jsonl"
    if not path.exists():
        print(f"\n2 of 2: reading {counts}")
        data = probe.collect(m, items)
        scores = data.vectors[PLACE][:, layer].double().numpy() @ weights["probe"]
        part = run_dir / "columns.part"
        with open(part, "w", encoding="utf-8") as f:
            for row, free, score in zip(data.rows, data.free, scores):
                f.write(json.dumps({**row, **dict(zip(probe.FREE, free.tolist())), "probe": float(score)}) + "\n")
        part.replace(path)  # so the file only exists once it is complete
    print(f"\nDone: {len(records)} questions written, {counts['compared']} queries to compare. No result is shown here on purpose.")
    return run_dir


def confirm(rows: list[dict], verdicts: dict[str, str], weights) -> dict:
    """The one result: the frozen weights on tune, with nothing trained. Gain of at least the bar
    and a 95% interval above 0, or it is not confirmed."""
    free, score = np.array([[r[k] for k in probe.FREE] for r in rows]), np.array([r["probe"] for r in rows])
    alone, both = free @ weights["free_only"], free @ weights["combined"][:-1] + score * weights["combined"][-1]

    def compare(kept: list[int]) -> dict:
        pairs = make_pairs([rows[i] for i in kept], dict.fromkeys((r["db_id"] for r in rows), 0))
        wins = lambda s: probe.query_wins(torch.as_tensor(s[kept][pairs.right] - s[kept][pairs.wrong]), pairs).numpy()
        a, b = wins(alone), wins(both)
        gain = summary(b - a, pairs)
        return {"queries": len(pairs.dbs), "databases": len(set(pairs.dbs)), "free_signals": summary(a, pairs), "with_probe": summary(b, pairs),
                "gain": gain, "probe_alone": summary(wins(score), pairs),
                "confirmed": bool((b - a).mean() >= BAR and gain["ci"][0] > 0), "rules_out_the_bar": gain["ci"][1] < BAR}

    compared = {r["qid"] for r in rows if r["role"] == "right"}
    if missing := compared - set(verdicts):
        raise ValueError(f"{len(missing)} compared queries have no blind verdict yet")
    if odd := set(verdicts.values()) - set(VERDICTS):
        raise ValueError(f"unknown verdicts: {odd}")
    main = compare([i for i, r in enumerate(rows) if r["qid"] in compared])
    clear = compare([i for i, r in enumerate(rows) if r["qid"] in compared and verdicts[r["qid"]] == "clear"])

    by_query = {}
    for i, r in enumerate(rows):
        by_query.setdefault(r["qid"], []).append(i)
    wrong = np.array([q in compared for q in by_query])
    warning = lambda s: np.array([-s[i].min() for i in by_query.values()])  # a query is as suspicious as its worst column
    area = lambda w: round(float(auc(w, wrong)), 3)
    return {**main, "bar": BAR, "not_part_of_the_decision": {
        "blind_confirmed_only": clear,
        "wrong_queries_from_correct_ones_auc": {"wrong": int(wrong.sum()), "correct": int((~wrong).sum()), "free_signals": area(warning(alone)),
                                               "with_probe": area(warning(both)), "number_of_columns": area(np.array([float(len(i)) for i in by_query.values()]))}}}

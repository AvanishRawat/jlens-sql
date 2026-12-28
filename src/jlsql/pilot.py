"""The pilot's GPU stages: write and label SQL, pick cases, read the internals.

Writing and reading are separate steps. After writing, only the number of wrong-column cases is
known; if there are too few, more questions are added before anyone sees whether the lens works.

Every question is saved as soon as it is done, so after a Colab disconnect the same call
continues where it stopped. The analysis (jlsql.analysis) then needs no GPU.
"""

import json
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from jlsql.analysis import separation_items
from jlsql.config import load_pinned, open_run
from jlsql.data import MANIFEST, Question, load_schemas, load_split
from jlsql.generate import encode, generate_sql
from jlsql.hardness import LEVELS
from jlsql.labeler import RULE, label_query
from jlsql.lens import Lens
from jlsql.links import has_star, is_swap
from jlsql.models import LoadedModel
from jlsql.prompt import build_prompt
from jlsql.readout import make_candidates, read
from jlsql.smoke import positions_to_read
from jlsql.sqlrun import db_path
from jlsql.store import is_done, save_scores


def pilot_half(db_id: str) -> str:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return "config" if db_id in manifest["pilot_config_dbs"] else "test"


def pilot_questions(n: int | None = None) -> list[Question]:
    """The first n pilot questions: the pool, then the rest of build, both in a fixed order.

    Leaves out questions whose gold query has SELECT *: it uses every column of its tables, so
    a wrong column there can't be recognised.
    """
    everything = load_split("pilot_pool") + load_split("pilot_extra")
    return [q for q in everything if not has_star(q.gold_sql)][:n]


def load_records(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "generations.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line cut off by a disconnect; that question simply runs again
    return records


def report_speed(n: int, total: int, verb: str, start: float, last: float) -> None:
    """Print progress. The first few are shown one by one, because the first is much slower."""
    if n <= 3 or n % (10 if total <= 200 else 50) == 0 or n == total:
        average = (time.time() - start) / n
        print(f"  {n}/{total} {verb}, last one {last:.1f} s, average {average:.1f} s, "
              f"about {average * (total - n) / 60:.0f} min left", flush=True)


def generate_stage(m: LoadedModel, run_dir: Path, *, thinking: bool = False, limit: int | None = None,
                   max_new_tokens: int | None = None, questions: list[Question] | None = None) -> list[dict]:
    """Greedy SQL for the pilot questions, in their fixed order, each query labelled against gold."""
    cfg = load_pinned()["generation"]
    schemas = load_schemas()
    questions = (questions or pilot_questions())[:limit]
    done = {r["qid"] for r in load_records(run_dir)}
    todo = [q for q in questions if q.qid not in done]
    print(f"{len(questions)} questions, {len(questions) - len(todo)} already done")
    path, start = Path(run_dir) / "generations.jsonl", time.time()
    if path.exists() and not path.read_bytes().endswith(b"\n"):
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n")  # close a line cut off by a disconnect
    for n, q in enumerate(todo, 1):
        t = time.time()
        prompt = build_prompt(m.tokenizer, schemas[q.db_id], q.question, thinking=thinking)
        gen = generate_sql(m, prompt, max_new_tokens=max_new_tokens or cfg["max_new_tokens"],
                           max_prompt_tokens=cfg["max_prompt_tokens"])
        label = label_query(db_path(q.db_id), schemas[q.db_id], gen.sql, q.gold_sql)
        record = {
            "qid": q.qid, "db_id": q.db_id, "half": pilot_half(q.db_id), "hardness": q.hardness,
            "question": q.question, "gold_sql": q.gold_sql, "sql": gen.sql, "text": gen.text,
            "new_ids": gen.new_ids, "sql_token_start": gen.sql_token_start, "finished": gen.finished,
            "prompt_tokens": len(gen.prompt_ids), "thinking": thinking, "seconds": round(time.time() - t, 2),
            **asdict(label),
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        report_speed(n, len(todo), "written", start, time.time() - t)
    wanted = {q.qid for q in questions}
    return [r for r in load_records(run_dir) if r["qid"] in wanted]


def label_counts(records: list[dict]) -> dict:
    return {
        "questions": len(records), **Counter(r["label"] for r in records),
        "crashed on a column that doesn't exist": sum("no such column" in r["error"] for r in records),
        "wrong_column under rule 1": sum(r["label_rule1"] == "wrong_column" for r in records),
        "wrong_column that are swaps": sum(r["label"] == "wrong_column" for r in swaps_only(records)),
    }


def print_case_count(key: str, records: list[dict], target_per_half: int = 30) -> None:
    """How many wrong-column cases there are, and roughly how many questions would be enough."""
    print(f"\n{key} labels: " + ", ".join(f"{k} {v}" for k, v in label_counts(records).items()))
    found = {h: sum(r["half"] == h and r["label"] == "wrong_column" for r in records) for h in ("config", "test")}
    print(f"{key} wrong-column cases: config half {found['config']}, test half {found['test']} "
          f"(target: at least {target_per_half} in each)")
    fewest = min(found.values())
    if fewest >= target_per_half:
        print(f"{key}: enough cases for the reading step")
    elif fewest:
        print(f"{key}: at this rate about {round(len(records) * target_per_half / fewest, -2)} questions would be needed")
    else:
        print(f"{key}: a half has no cases yet, so the number needed can't be estimated")


def under_rule1(records: list[dict]) -> list[dict]:
    """The same records with the labels the first, looser rule gives."""
    return [{**r, "label": r["label_rule1"], "extra": r["extra_rule1"]} for r in records]


def swaps_only(records: list[dict]) -> list[dict]:
    """The same records, but a wrong-column query counts only if it misses a needed column and
    uses a different one. The others become "other_wrong", so they are never used as correct."""
    schemas = load_schemas()
    return [{**r, "label": "other_wrong"} if r["label"] == "wrong_column" and not is_swap(
        schemas[r["db_id"]], r["gold_sql"], r["sql"], r["gold"], r["written"], r["extra"]) else r for r in records]


def usable_correct(r: dict) -> bool:
    """A correct case must name a column (otherwise there is nothing to score) and must not match
    gold only because both returned no rows."""
    return bool(r["label"] == "correct" and r["written"] and not r["empty_result"])


def separation_cases(records: list[dict]) -> list[dict]:
    """Every correct test-half query that has a table to tell apart. The matched sample in
    select_cases holds too few of these to judge the go/no-go's 10-point bar."""
    schemas = load_schemas()
    return [r for r in records if r["half"] == "test" and usable_correct(r)
            and separation_items(schemas[r["db_id"]], r["written"], r["gold"])]


def select_cases(records: list[dict]) -> list[dict]:
    """Every wrong-column case, plus as many correct ones with the same difficulty.

    Done inside each half, so both halves stay balanced. Without the matching, the readout
    could look good only because hard questions are both wrong more often and read differently.
    """
    cases = []
    for half in ("config", "test"):
        rows = [r for r in records if r["half"] == half]
        wrong = [r for r in rows if r["label"] == "wrong_column"]
        pool = defaultdict(list)
        for r in rows:
            if usable_correct(r):
                pool[r["hardness"]].append(r)
        rng = random.Random(load_pinned()["seed"])
        for level in LEVELS:
            pool[level].sort(key=lambda r: r["qid"])
            rng.shuffle(pool[level])
        correct = []
        still_needed = []
        for r in wrong:  # exact matches first
            if pool[r["hardness"]]:
                correct.append(pool[r["hardness"]].pop())
            else:
                still_needed.append(LEVELS.index(r["hardness"]))
        for i in still_needed:  # then the closest level that has any left
            near = [lv for lv in sorted(LEVELS, key=lambda lv: abs(LEVELS.index(lv) - i)) if pool[lv]]
            if near:
                correct.append(pool[near[0]].pop())
        cases += wrong + correct
    return cases


def token_ends(tokenizer, record: dict) -> tuple[int, list[int]]:
    """Where the SQL starts in the reply, and where each reply token ends (both in characters)."""
    text, sql = record["text"], record["sql"]
    offset = len(tokenizer.decode(record["new_ids"][: record["sql_token_start"]]))
    offset = text.index(sql, max(offset - 5, 0))  # the first SQL token may begin with a space
    return offset, [len(tokenizer.decode(record["new_ids"][: i + 1])) for i in range(len(record["new_ids"]))]


def written_column_steps(tokenizer, record: dict, names: list[str]) -> tuple[list[tuple[int, str]], int]:
    """Where each column name starts in the SQL: (index into new_ids of its first token, name).
    Also returns the index just past the SQL's last token."""
    sql = record["sql"]
    offset, ends = token_ends(tokenizer, record)
    masked = re.sub(r"'[^']*'", lambda s: " " * len(s.group()), sql)
    steps = []
    for name in sorted({n.lower() for n in names}):
        for found in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", masked, re.IGNORECASE):
            char = offset + found.start()
            steps.append((next(i for i, end in enumerate(ends) if end > char), name))
    sql_end = next(i for i, end in enumerate(ends) if end >= offset + len(sql)) + 1
    return sorted(steps), sql_end


def readout_stage(m: LoadedModel, run_dir: Path, cases: list[dict], lenses: list[Lens]) -> None:
    """Score every layer from the question to the end of the SQL, one forward pass per case."""
    cfg, schemas = load_pinned()["generation"], load_schemas()
    names = [lens.name for lens in lenses]
    todo = [r for r in cases if not is_done(run_dir, r["qid"], names)]
    print(f"{len(cases)} cases, {len(cases) - len(todo)} already read")
    start = time.time()
    for n, r in enumerate(todo, 1):
        t = time.time()
        schema = schemas[r["db_id"]]
        prompt = build_prompt(m.tokenizer, schema, r["question"], thinking=r["thinking"])
        prompt_ids, offsets = encode(m.tokenizer, prompt.text, cfg["max_prompt_tokens"])
        if len(prompt_ids) != r["prompt_tokens"]:
            raise ValueError(f"{r['qid']}: the prompt changed since its SQL was generated")
        sql_start = len(prompt_ids) + r["sql_token_start"]  # position of the first SQL token
        before, n_template = positions_to_read(prompt, offsets, sql_start)
        if r["thinking"]:
            before = before[-1:]  # skip the reasoning itself: it can be thousands of tokens
        cand = make_candidates(m.tokenizer, schema)
        steps, sql_end = written_column_steps(m.tokenizer, r, [schema.columns[i].name for i in r["written"]])
        ids = prompt_ids + r["new_ids"][:sql_end]
        positions = before + list(range(sql_start, len(ids)))
        meta = {
            "model": m.model_id, "sql_start": sql_start, "n_template_positions": n_template,
            # the position that predicts each written column name is the one just before it
            "column_steps": [[len(prompt_ids) + i - 1, name] for i, name in steps],
        }
        for scores in read(m, ids, positions, cand, lenses):
            save_scores(run_dir, r["qid"], scores, meta)
        report_speed(n, len(todo), "read", start, time.time() - t)


# --- whole runs, used by notebooks/01_pilot.ipynb --------------------------------------------

LENSES = {"qwen3.5-4b": ("jlens", "logit", "jpp", "rlens")}  # J++ and R-lens: secondary, 4B only
DEFAULT_LENSES = ("jlens", "logit")


def run_model(key: str, root: Path, step: str, questions: int, *, device: str = "cuda") -> None:
    """One step for one model: "write" the SQL, or "read" the internals. Safe to call again
    after a disconnect, and with more questions as long as no result has been computed."""
    from jlsql.lens import load_lens
    from jlsql.models import load_model

    if step not in ("write", "read"):
        raise ValueError(f'step must be "write" or "read", not {step!r}')
    refuse_changes_after_results(Path(root), key, questions)
    pinned = load_pinned()
    lens_names = LENSES.get(key, DEFAULT_LENSES)
    config = {"model": pinned["models"][key]["id"], "model_revision": pinned["models"][key]["revision"],
              "lenses": list(lens_names), "seed": pinned["seed"], "generation": pinned["generation"], "label_rule": RULE}
    run_dir = open_run(f"pilot_{key}", config, root)
    chosen = pilot_questions(questions)
    if step == "write":
        done = {r["qid"] for r in load_records(run_dir)}
        m = load_model(key, device=device) if any(q.qid not in done for q in chosen) else None
        print_case_count(key, generate_stage(m, run_dir, questions=chosen))
        return
    wanted = {q.qid for q in chosen}
    records = [r for r in load_records(run_dir) if r["qid"] in wanted]
    if len(records) < len(chosen):
        raise ValueError(f'{key}: only {len(records)} of {len(chosen)} questions have SQL; run the "write" step first')
    print_case_count(key, records)
    m = load_model(key, device=device)
    readout_stage(m, run_dir, cases_to_read(records), [load_lens(m, name) for name in lens_names])


def cases_to_read(records: list[dict]) -> list[dict]:
    """The cases, those the two secondary labels would pick, and the ones for table separation."""
    chosen = (select_cases(records) + select_cases(under_rule1(records)) + select_cases(swaps_only(records))
              + separation_cases(records))
    cases = {r["qid"]: r for r in chosen}
    return [cases[q] for q in sorted(cases)]


def refuse_changes_after_results(root: Path, key: str, questions: int) -> None:
    """Adding questions after seeing the result would let us stop when it looks good."""
    path = root / "pilot_report.json"
    if path.exists():
        used = json.loads(path.read_text(encoding="utf-8"))["labels"].get(key, {}).get("questions")
        if used is not None and used != questions:
            raise ValueError(f"the pilot result for {key} was already computed on {used} questions, "
                             "so the number of questions can't change any more")


def run_thinking_check(key: str, root: Path, *, device: str = "cuda", limit: int = 100, max_new_tokens: int = 2048) -> None:
    """Accuracy with thinking on, for the first `limit` pilot questions."""
    from jlsql.models import load_model

    pinned = load_pinned()
    config = {"model": pinned["models"][key]["id"], "model_revision": pinned["models"][key]["revision"],
              "thinking": True, "max_new_tokens": max_new_tokens, "seed": pinned["seed"]}
    run_dir = open_run(f"pilot_thinking_{key}", config, root)
    generate_stage(load_model(key, device=device), run_dir, thinking=True, limit=limit, max_new_tokens=max_new_tokens)
    on = {r["qid"]: r for r in load_records(run_dir)}
    off = {r["qid"]: r for r in load_records(Path(root) / f"pilot_{key}") if r["qid"] in on}
    for name, rows in (("on", on), ("off", off)):
        if rows:
            right = sum(r["label"] == "correct" for r in rows.values()) / len(rows)
            seconds = sum(r["seconds"] for r in rows.values()) / len(rows)
            cut = sum(not r["finished"] for r in rows.values())
            print(f"{key} thinking {name}: {right:.1%} correct on {len(rows)} questions, {seconds:.1f} s each, {cut} cut off")


def analyse_runs(root: Path, keys: list[str], questions: int) -> dict:
    """Rebuild the cases from disk, analyse them and save pilot_report.json. Needs no GPU."""
    from jlsql.analysis import analyse, save_report
    from jlsql.store import load_scores

    runs, labels = {}, {}
    wanted = {q.qid for q in pilot_questions(questions)}
    for key in keys:
        refuse_changes_after_results(Path(root), key, questions)
        run_dir = Path(root) / f"pilot_{key}"
        records = [r for r in load_records(run_dir) if r["qid"] in wanted]
        cases = select_cases(records)
        lenses = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"]["lenses"]
        missing = [r["qid"] for r in cases_to_read(records) if not is_done(run_dir, r["qid"], lenses)]
        if missing or len(records) < len(wanted):
            raise ValueError(f"{key}: {len(missing)} cases have no readout yet; run the GPU cell again")
        n_layers = load_scores(run_dir, cases[0]["qid"], lenses[0])[0].logits.shape[0] if cases else 0
        runs[key] = {"run_dir": run_dir, "cases": cases,
                     "other_labels": {"under label rule 1": select_cases(under_rule1(records)),
                                      "swaps only": select_cases(swaps_only(records))},
                     "separation_cases": separation_cases(records), "lenses": lenses, "n_layers": n_layers}
        labels[key] = label_counts(records)
    report = analyse(runs)
    report["labels"] = labels
    save_report(report, Path(root) / "pilot_report.json")
    return report

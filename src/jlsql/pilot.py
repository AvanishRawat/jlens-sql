"""The pilot's GPU stages: write and label SQL, pick cases, read the internals.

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

from jlsql.config import load_pinned, open_run
from jlsql.data import MANIFEST, Question, load_schemas, load_split
from jlsql.generate import encode, generate_sql
from jlsql.hardness import LEVELS
from jlsql.labeler import label_query
from jlsql.lens import Lens
from jlsql.models import LoadedModel
from jlsql.prompt import build_prompt
from jlsql.readout import make_candidates, read
from jlsql.smoke import positions_to_read
from jlsql.sqlrun import db_path
from jlsql.store import is_done, save_scores


def pilot_half(db_id: str) -> str:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return "config" if db_id in manifest["pilot_config_dbs"] else "test"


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
    if n <= 3 or n % 10 == 0 or n == total:
        average = (time.time() - start) / n
        print(f"  {n}/{total} {verb}, last one {last:.1f} s, average {average:.1f} s, "
              f"about {average * (total - n) / 60:.0f} min left", flush=True)


def generate_stage(m: LoadedModel, run_dir: Path, *, thinking: bool = False, limit: int | None = None,
                   max_new_tokens: int | None = None, questions: list[Question] | None = None) -> list[dict]:
    """Greedy SQL for the pilot pool, in its fixed order, each query labelled against gold."""
    cfg = load_pinned()["generation"]
    schemas = load_schemas()
    questions = (questions or load_split("pilot_pool"))[:limit]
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
    records = load_records(run_dir)
    print("labels:", dict(Counter(r["label"] for r in records)))
    return records


def select_cases(records: list[dict]) -> list[dict]:
    """Every wrong-column case, plus as many correct ones with the same difficulty.

    Done inside each half, so both halves stay balanced. Without the matching, the readout
    could look good only because hard questions are both wrong more often and read differently.
    A correct case must name a column (otherwise there is nothing to score) and must not match
    gold only because both returned no rows.
    """
    cases = []
    for half in ("config", "test"):
        rows = [r for r in records if r["half"] == half]
        wrong = [r for r in rows if r["label"] == "wrong_column"]
        pool = defaultdict(list)
        for r in rows:
            if r["label"] == "correct" and r["written"] and not r["empty_result"]:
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


def written_column_steps(tokenizer, record: dict, names: list[str]) -> tuple[list[tuple[int, str]], int]:
    """Where each column name starts in the SQL: (index into new_ids of its first token, name).
    Also returns the index just past the SQL's last token."""
    text, sql = record["text"], record["sql"]
    offset = len(tokenizer.decode(record["new_ids"][: record["sql_token_start"]]))
    offset = text.index(sql, max(offset - 5, 0))  # the first SQL token may begin with a space
    ends = [len(tokenizer.decode(record["new_ids"][: i + 1])) for i in range(len(record["new_ids"]))]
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


def run_model(key: str, root: Path, *, device: str = "cuda", limit: int | None = None) -> None:
    """Both GPU stages for one model. Safe to call again after a disconnect."""
    from jlsql.lens import load_lens
    from jlsql.models import load_model

    pinned = load_pinned()
    lens_names = LENSES.get(key, DEFAULT_LENSES)
    config = {"model": pinned["models"][key]["id"], "model_revision": pinned["models"][key]["revision"],
              "lenses": list(lens_names), "seed": pinned["seed"], "generation": pinned["generation"]}
    run_dir = open_run(f"pilot_{key}", config, root)
    m = load_model(key, device=device)
    lenses = [load_lens(m, name) for name in lens_names]
    records = generate_stage(m, run_dir, limit=limit)
    cases = select_cases(records)
    print("cases:", dict(Counter((r["half"], r["label"]) for r in cases)))
    readout_stage(m, run_dir, cases, lenses)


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


def analyse_runs(root: Path, keys: list[str]) -> dict:
    """Rebuild the cases from disk, analyse them and save pilot_report.json. Needs no GPU."""
    from jlsql.analysis import analyse, save_report
    from jlsql.store import load_scores

    runs, labels = {}, {}
    for key in keys:
        run_dir = Path(root) / f"pilot_{key}"
        records = load_records(run_dir)
        cases = select_cases(records)
        lenses = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"]["lenses"]
        missing = [r["qid"] for r in cases if not is_done(run_dir, r["qid"], lenses)]
        if missing:
            raise ValueError(f"{key}: {len(missing)} cases have no readout yet; run the GPU cell again")
        n_layers = load_scores(run_dir, cases[0]["qid"], lenses[0])[0].logits.shape[0] if cases else 0
        runs[key] = {"run_dir": run_dir, "cases": cases, "lenses": lenses, "n_layers": n_layers}
        labels[key] = {"questions": len(records), **Counter(r["label"] for r in records)}
    report = analyse(runs)
    report["labels"] = labels
    save_report(report, Path(root) / "pilot_report.json")
    return report

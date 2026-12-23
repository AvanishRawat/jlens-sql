"""Setup check: one question, end to end, for one model. It is not the pilot and tests nothing."""

import time

import numpy as np
import torch

from jlsql.config import load_pinned, log_result, new_run
from jlsql.data import Question, Schema, load_schemas, load_split
from jlsql.generate import encode, generate_sql
from jlsql.lens import load_lens
from jlsql.models import LoadedModel
from jlsql.prompt import build_prompt
from jlsql.readout import column_scores, make_candidates, read
from jlsql.store import save_scores


def pick_question() -> tuple[Question, Schema]:
    """First build question outside the pilot pool whose schema repeats a column name.

    Outside the pool, so the setup check never looks at a pilot question. A repeated name
    shows the difference between methods A and B.
    """
    pilot = {q.qid for q in load_split("pilot_pool")}
    schemas = load_schemas()
    for q in load_split("build"):
        names = [c.name.lower() for c in schemas[q.db_id].columns]
        if q.qid not in pilot and len(set(names)) < len(names):
            return q, schemas[q.db_id]
    raise LookupError("no suitable question")


def positions_to_read(prompt, offsets, n_before_sql: int) -> tuple[list[int], int]:
    """Every token from the start of the question up to the one just before the SQL.

    Earlier tokens are the instruction and schema, which can't reflect the question. Also
    returns how many of these are fixed template tokens (after the question), because lead
    time must not count them.
    """
    first = next(i for i, (_, end) in enumerate(offsets) if end > prompt.question_start)
    after_question = next(i for i, (start, _) in enumerate(offsets) if start >= prompt.question_end)
    return list(range(first, n_before_sql)), n_before_sql - after_question


def check_thinking(m: LoadedModel, schema: Schema, question: str, max_new_tokens: int) -> dict:
    """Can thinking be switched on and off cleanly?"""
    if not m.tokenizer.chat_template:
        return {"supported": False}
    limit = load_pinned()["generation"]["max_prompt_tokens"]
    out = {"supported": True, "max_new_tokens": max_new_tokens}
    for name, on in (("off", False), ("on", True)):
        prompt = build_prompt(m.tokenizer, schema, question, thinking=on)
        gen = generate_sql(m, prompt, max_new_tokens=max_new_tokens, max_prompt_tokens=limit)
        out[name] = {
            "prompt_ends_with": prompt.text[prompt.question_end:],
            "output_has_think_tag": "<think>" in gen.text or "</think>" in gen.text,
            "new_tokens": len(gen.new_ids),
            "finished": gen.finished,
            "sql": gen.sql,
        }
    # Clean = off never emits a think tag, and on closes its thinking and then gives SQL.
    out["clean"] = not out["off"]["output_has_think_tag"] and bool(out["on"]["sql"])
    return out


def run_smoke(m: LoadedModel, lens_names=("jlens", "logit"), *, thinking_tokens: int = 1024) -> dict:
    pinned = load_pinned()
    gen_cfg = pinned["generation"]
    cuda = m.device.type == "cuda"
    torch.manual_seed(pinned["seed"])
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    lenses = [load_lens(m, name) for name in lens_names]
    q, schema = pick_question()
    cand = make_candidates(m.tokenizer, schema)
    prompt = build_prompt(m.tokenizer, schema, q.question, thinking=False)
    _, offsets = encode(m.tokenizer, prompt.text, gen_cfg["max_prompt_tokens"])

    timings = []
    for _ in range(2):  # the first pass includes one-off GPU warm-up; report the second
        t0 = time.perf_counter()
        gen = generate_sql(m, prompt, max_new_tokens=gen_cfg["max_new_tokens"],
                           max_prompt_tokens=gen_cfg["max_prompt_tokens"])
        t1 = time.perf_counter()
        n_before_sql = len(gen.prompt_ids) + (gen.sql_token_start or 0)
        ids = (gen.prompt_ids + gen.new_ids)[:n_before_sql]
        positions, n_template = positions_to_read(prompt, offsets, n_before_sql)
        scores = read(m, ids, positions, cand, lenses)
        t2 = time.perf_counter()
        timings.append({"generate_s": round(t1 - t0, 2), "readout_s": round(t2 - t1, 2)})

    config = {"model": m.model_id, "model_revision": m.revision, "lenses": list(lens_names),
              "dtype": str(m.unembed.dtype), "device": torch.cuda.get_device_name() if cuda else "cpu",
              "qid": q.qid, "seed": pinned["seed"], "generation": gen_cfg}
    run_dir = new_run(f"smoke_{m.key}", config)
    meta = {"model": m.model_id, "candidates": list(cand.names), "n_template_positions": n_template}
    files = {s.lens: save_scores(run_dir, q.qid, s, meta) for s in scores}

    top5 = {}
    for s in scores:
        for method in ("A", "B"):
            last = column_scores(s, cand, method, "space")[:, -1]  # position just before the SQL
            top5[f"{s.lens}/{method}"] = [
                [cand.names[i] for i in np.argsort(-row, kind="stable")[:5]] for row in last
            ]
    results = {
        "qid": q.qid, "db_id": q.db_id, "question": q.question, "gold_sql": q.gold_sql,
        "generated_sql": gen.sql, "raw_output": gen.text, "finished": gen.finished,
        "prompt_tokens": len(gen.prompt_ids), "new_tokens": len(gen.new_ids),
        "columns": len(cand.names), "candidate_tokens": len(cand.token_ids),
        "layers": m.n_layers, "positions_read": len(positions), "template_positions": n_template,
        "time_warm": timings[1], "time_first": timings[0],
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "score_file_kb": {k: round(p.stat().st_size / 1024, 1) for k, p in files.items()},
        "top5_before_sql": top5,
        "thinking": check_thinking(m, schema, q.question, thinking_tokens),
    }
    log_result(run_dir, results)
    return {**results, "run_dir": str(run_dir), "model": m.model_id}


def print_report(r: dict) -> None:
    print(f"=== {r['model']} | {r['qid']} ({r['db_id']}) ===")
    print("Question :", r["question"])
    print("Gold     :", r["gold_sql"])
    print("Generated:", r["generated_sql"] or f"(no SQL) raw output: {r['raw_output']!r}")
    print(f"Prompt {r['prompt_tokens']} tokens, output {r['new_tokens']} tokens, finished: {r['finished']}")
    print(f"Read {r['positions_read']} positions ({r['template_positions']} after the question) x "
          f"{r['layers']} layers x {r['candidate_tokens']} tokens, for {r['columns']} columns")
    print("Time per question:", r["time_warm"], "| first run:", r["time_first"])
    print("Peak GPU memory  :", r["peak_gpu_gb"], "GB")
    print("Saved scores     :", r["score_file_kb"], "KB per lens")
    t = r["thinking"]
    print("Thinking switch  :", "not supported" if not t["supported"] else
          f"clean={t['clean']} | off: {t['off']['new_tokens']} tokens, finished={t['off']['finished']}"
          f" | on: {t['on']['new_tokens']} tokens, finished={t['on']['finished']}")
    for key, layers in r["top5_before_sql"].items():
        print(f"\nTop 5 columns at the position just before the SQL: {key}")
        for i, names in enumerate(layers):
            print(f"  L{i:02d}  " + ", ".join(names))
    print("\nLog:", r["run_dir"])

"""Scores on disk: one Parquet file per question and lens. Never activations.

Each file is written whole or not at all, so after a Colab disconnect a run resumes by
skipping the questions that already have files.
"""

import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from jlsql.readout import Scores


def score_path(run_dir: Path, qid: str, lens: str) -> Path:
    return Path(run_dir) / "scores" / f"{qid}.{lens}.parquet"


def is_done(run_dir: Path, qid: str, lenses: list[str]) -> bool:
    return all(score_path(run_dir, qid, name).exists() for name in lenses)


def save_scores(run_dir: Path, qid: str, scores: Scores, meta: dict) -> Path:
    """One row per (layer, position): the normalizer and a list of raw candidate scores."""
    n_layers, n_pos, n_tok = scores.logits.shape
    table = pa.table({
        "layer": pa.array(np.repeat(np.arange(n_layers, dtype=np.int16), n_pos)),
        "position": pa.array(np.tile(np.asarray(scores.positions, dtype=np.int32), n_layers)),
        "logz": pa.array(scores.logz.reshape(-1)),
        "logits": pa.FixedSizeListArray.from_arrays(pa.array(scores.logits.reshape(-1)), n_tok),
    })
    info = {**meta, "qid": qid, "lens": scores.lens, "token_ids": list(scores.token_ids)}
    table = table.replace_schema_metadata({"jlsql": json.dumps(info)})
    path = score_path(run_dir, qid, scores.lens)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)  # atomic
    return path


def load_scores(run_dir: Path, qid: str, lens: str) -> tuple[Scores, dict]:
    table = pq.read_table(score_path(run_dir, qid, lens))
    info = json.loads(table.schema.metadata[b"jlsql"])
    n_layers = table["layer"].to_numpy().max() + 1
    logz = table["logz"].to_numpy().reshape(n_layers, -1)
    logits = table["logits"].combine_chunks().flatten().to_numpy().reshape(*logz.shape, -1)
    positions = tuple(table["position"].to_numpy()[: logz.shape[1]].tolist())
    return Scores(info["lens"], positions, tuple(info["token_ids"]), logits, logz), info

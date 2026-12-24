"""Write configs/split_manifest.json: build / tune / pilot pool, all from Spider train.

Whole databases go to one side. Spider has several phrasings of the same query on the same
database, so a question-level split would leak near-duplicates from build into tune.
The manifest holds only question indices and database names, no Spider text.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BUILD_FRACTION = 0.70
PILOT_POOL = 800


def make_manifest(db_ids: list[str], source_sha256: str) -> dict:
    counts = Counter(db_ids)
    dbs = sorted(counts)
    random.Random(SEED).shuffle(dbs)
    build_dbs, n = set(), 0
    for db in dbs:  # add whole databases until build reaches its share of the questions
        if n >= BUILD_FRACTION * len(db_ids):
            break
        build_dbs.add(db)
        n += counts[db]
    build = [i for i, db in enumerate(db_ids) if db in build_dbs]
    tune = [i for i, db in enumerate(db_ids) if db not in build_dbs]
    # Kept in random order: the pilot works through the pool from the start.
    pilot = random.Random(SEED + 1).sample(build, PILOT_POOL)
    # Every other build question, in a fixed random order: used only if the pool has too few
    # wrong-column cases. Question 0 is left out because the setup check already ran it.
    extra = sorted(set(build) - set(pilot) - {0})
    random.Random(SEED + 3).shuffle(extra)
    # Pilot halves, also by whole database: the readout's configuration is chosen on one half
    # and tested on the other. Fixed here, before any query is generated.
    pilot_counts = Counter(db_ids[i] for i in pilot)
    pilot_dbs = sorted(pilot_counts)
    random.Random(SEED + 2).shuffle(pilot_dbs)
    halves, sizes = ([], []), [0, 0]
    for db in sorted(pilot_dbs, key=lambda d: -pilot_counts[d]):  # largest first keeps them even
        k = sizes.index(min(sizes))
        halves[k].append(db)
        sizes[k] += pilot_counts[db]
    return {
        "source": "spider_data/train_spider.json",
        "source_sha256": source_sha256,
        "seed": SEED,
        "split_by": "database",
        "test": "Spider dev (1,034 questions): not listed here, never loaded before the final run",
        "build_dbs": sorted(build_dbs),
        "tune_dbs": sorted(set(dbs) - build_dbs),
        "build": build,
        "tune": tune,
        "pilot_pool": pilot,
        "pilot_extra": extra,
        "pilot_config_dbs": sorted(halves[0]),
        "pilot_test_dbs": sorted(halves[1]),
    }


if __name__ == "__main__":
    raw = (ROOT / "data/spider/train_spider.json").read_bytes()
    m = make_manifest([q["db_id"] for q in json.loads(raw)], hashlib.sha256(raw).hexdigest())
    text = json.dumps({k: v for k, v in m.items()}, separators=(",", ":"))
    text = text.replace('],"', '],\n"').replace(',"build_dbs"', ',\n"build_dbs"')
    (ROOT / "configs/split_manifest.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print({k: len(m[k]) for k in ("build_dbs", "tune_dbs", "build", "tune", "pilot_pool", "pilot_extra", "pilot_config_dbs", "pilot_test_dbs")})

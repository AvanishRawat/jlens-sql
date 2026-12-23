"""Unpack ONLY the Spider train questions, schemas and databases from the official zip.

Dev is the test split, so its questions and databases stay inside the zip, unread.

    python scripts/prepare_spider.py            # expects data/raw/spider_data.zip
"""

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/raw/spider_data.zip"
OUT = ROOT / "data/spider"


def main() -> None:
    pinned = yaml.safe_load((ROOT / "configs/pinned.yaml").read_text(encoding="utf-8"))["spider"]
    if not ZIP.exists():
        raise SystemExit(f"Download {pinned['source']} and save it as {ZIP}")
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    if digest != pinned["zip_sha256"]:
        raise SystemExit(f"Hash mismatch for {ZIP}: got {digest}")

    with zipfile.ZipFile(ZIP) as z:
        train_bytes = z.read("spider_data/train_spider.json")
        train = json.loads(train_bytes)
        train_dbs = {q["db_id"] for q in train}
        # tables.json also describes the dev databases, so keep only the train ones.
        tables = [t for t in json.loads(z.read("spider_data/tables.json")) if t["db_id"] in train_dbs]
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "train_spider.json").write_bytes(train_bytes)
        (OUT / "tables_train.json").write_text(json.dumps(tables), encoding="utf-8")

        n_db = 0
        for name in z.namelist():
            parts = PurePosixPath(name).parts
            if len(parts) != 4 or parts[1] != "database" or parts[2] not in train_dbs:
                continue
            if parts[3] != f"{parts[2]}.sqlite":
                continue
            target = OUT / "database" / parts[2] / parts[3]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
            n_db += 1

    print("train questions:", len(train))
    print("train databases:", len(train_dbs), "| schemas:", len(tables), "| sqlite files:", n_db)
    print("train_spider.json sha256:", hashlib.sha256(train_bytes).hexdigest())


if __name__ == "__main__":
    main()

# jlens-sql

When a text-to-SQL model is about to use the wrong column, do its readable internals show it first?

This is an interpretability study of three questions: **which** column a query will get wrong, **how early** that shows
before the column is written, and whether the signal is **causal**. The main instrument is the
[Jacobian lens](https://github.com/anthropics/jacobian-lens), which turns a model's activations at any layer into
the tokens it is leaning towards. The full spec and decision log are in [docs/DESIGN.md](docs/DESIGN.md).

**Status (2026-12-28):** the pilot passed its go/no-go rule, but an audit found that random scores often pass it too. A fairer [re-check](docs/RECHECK.md) on 1,501 fresh questions, with its bars fixed in advance, failed both of its checks: just before the SQL, the lens ranked the wrong column above the right one 51% of the time (bar: 60%), and it added 1.6 points to simple word matching (bar: 3). A [trained probe](docs/PROBE.md) then gained 2.1 points over free signals (word matching, the model's own confidence and three plain facts), under its bar of 3, so the final check was not run. Every run is logged in [runs/](runs/).

## Set up

Python 3.11 or newer. No GPU is needed for the tests.

```
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux or Mac: source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Save the official [Spider zip](https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view) (196 MB) as
`data/raw/spider_data.zip`, then:

```
python scripts/prepare_spider.py  # checks the hash, unpacks the train questions and databases only
pytest                            # first run downloads gpt2 (about 550 MB)
```

The GPU work runs on free Colab: first [00_setup_check.ipynb](notebooks/00_setup_check.ipynb), then [01_pilot.ipynb](notebooks/01_pilot.ipynb), then [02_recheck.ipynb](notebooks/02_recheck.ipynb), then [03_probe_train.ipynb](notebooks/03_probe_train.ipynb).

## Layout

| Path | What it is |
| --- | --- |
| `src/jlsql/` | prompt builder, generator, lenses, readout engine, split loader, score store; SQL runner, labeler (and `links.py`, its rule for joins) and pilot analysis |
| `configs/pinned.yaml` | model revisions, lens files and hashes, seed |
| `configs/split_manifest.json` | build, tune and pilot questions (indices only), and the two pilot halves |
| `requirements.lock` | exact library versions the local tests ran with |
| `runs/` | one folder per run: config, commit and results in `run.json`; scores are not committed |

The test split (Spider dev) is locked: the loader raises unless the final run unlocks it.

## Credits

- Data: [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018), CC BY-SA 4.0. Any Spider text shown here,
  including in run logs, keeps that license.
- Method: the Jacobian lens (Gurnee et al., 2026), with pre-fitted lenses from
  [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens).
- Built with Claude Code as a coding assistant. The research design, decisions and evaluation are my own.

Code license: [Apache-2.0](LICENSE).

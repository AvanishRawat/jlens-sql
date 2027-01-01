# jlens-sql

When a text-to-SQL model is about to use the wrong column, do its readable internals show it first?

This is an interpretability study of three questions: **which** column a query will get wrong, **how early** that shows
before the column is written, and whether the signal is **causal**. The main instrument is the
[Jacobian lens](https://github.com/anthropics/jacobian-lens), which turns a model's activations at any layer into
the tokens it is leaning towards. The full spec and decision log are in [docs/DESIGN.md](docs/DESIGN.md).

## Result

**Not well enough to be useful, in this study.** On Qwen3.5-2B:

- **The pilot passed, but the pass meant little.** An audit found that random scores clear the same bar 71% of the time.
- **The lens failed a fairer test** on 1,501 new questions. Before the SQL starts, it ranked the wrong column above the
  right one 51% of the time, a coin flip. It added 1.6 points to simple word matching (bar: 3).
- **A trained probe gained 2.1 points** over free signals such as word matching and the model's own confidence (bar: 3).

![Best probe gain at each layer, peaking at 2.1 points under a bar of 3](docs/figures/probe_by_layer.svg)

The bars were set before each result. **[Read the write-up](docs/WRITEUP.md)** for the details, the limits and one
untested lead. Every run is logged in [runs/](runs/).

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

The GPU work runs on free Colab: first [00_setup_check.ipynb](notebooks/00_setup_check.ipynb), then [01_pilot.ipynb](notebooks/01_pilot.ipynb), then [02_recheck.ipynb](notebooks/02_recheck.ipynb), then [03_probe_train.ipynb](notebooks/03_probe_train.ipynb). [04_lead_check.ipynb](notebooks/04_lead_check.ipynb) and [05_lead_final.ipynb](notebooks/05_lead_final.ipynb) run the [follow-up](docs/FOLLOWUP.md).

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

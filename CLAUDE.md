# CLAUDE.md — J-lens text-to-SQL wrong-column study

## What this project is
An interpretability study, with a demo, of whether a model's readable internals (the Jacobian lens) show
WHICH column a text-to-SQL query will get wrong, HOW EARLY before it is written, and whether that signal is
CAUSAL. Full spec: `docs/DESIGN.md`. Read it before any task.

## Who decides
- Avanish owns every design decision. You propose; he decides. If a task needs a choice the design doc
  doesn't settle, stop and ask with 2–3 options and a recommendation. Don't pick silently.
- Every decision Avanish makes gets a row in the Decision log section of `docs/DESIGN.md` (date, decision, reason, rejected).
- Never edit these locked sections of `docs/DESIGN.md` without Avanish's explicit OK: hypotheses, pilot go/no-go
  rule, splits, labels, baselines, metrics, success targets.

## Hard rules (these protect the results)
1. **Never load the test split (Spider dev).** All data access goes through the split loader, which raises
   unless called with `final_test=True`. Only Avanish sets that, once, for the final run.
2. **Thresholds and targets are fixed in advance.** Never tune, choose or report anything using test data.
   Never change a threshold after seeing results.
3. **Report every run**, including bad ones. Log each run's config, seed, git commit and results under `runs/`.
4. **Never store raw activations.** Score candidate schema tokens on the fly and save scores only (Parquet).
5. **Checkpoint every few questions**; jobs must resume after a Colab disconnect.
6. **Pin everything:** model revision, lens file + its hash, library versions, seeds, in `configs/pinned.yaml`.
7. **Lens must match the exact model ID.** Check it in code; fail loudly on a mismatch.
8. **No secrets in the repo.** `.gitignore` + secret scanning (pre-commit) from the first commit. Never print
   or commit tokens.
9. **Read-only SQL only:** connections to bundled SQLite databases are opened read-only; anything that isn't a
   SELECT is refused.
10. **No raw data or model weights in git.** `data/`, `models/`, `runs/*/scores/` are gitignored; record where
    each came from instead.

## Where code runs
- This machine has no GPU. Write and unit-test logic locally on CPU using **gpt2 with its pre-fitted lens**
  (from `neuronpedia/jacobian-lens`) as the tiny stand-in model.
- Real runs happen on **free Google Colab (T4, 16 GB)** through notebooks in `notebooks/` that install this repo
  from GitHub. Avanish runs them and pastes results back. Use fp16 on T4 (no bf16).

## How to work with Avanish
- Small, reviewable diffs. After each change, explain in plain words what changed and why.
- Avanish must be able to explain every part: when you use a non-obvious technique, say what it
  is and why in a short comment or in your reply.
- Before running anything slow or big, say what it costs (time, disk, GPU memory).
- If a step fails twice, stop and report instead of trying workarounds.
- Don't start the next phase on your own. Each task ends with a short report and waits.

## Key references
- J-lens reference code: https://github.com/anthropics/jacobian-lens (Apache-2.0)
- Pre-fitted lenses: https://huggingface.co/neuronpedia/jacobian-lens
- Spider: CC BY-SA 4.0. Credit it anywhere its data appears.

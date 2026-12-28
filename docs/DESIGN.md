# J-lens text-to-SQL wrong-column flagger: design doc

Dec 14, 2026 · @Avanish

## Overview

An interpretability study, with a demo, of whether a model's readable internals warn about a wrong SQL column before the model writes it: which column, how early, and whether the warning is causal. It is not pitched as a product for data teams, because the method needs model internals that hosted models like GPT or Claude don't expose.

- **Pitch:** readable, label-free early warnings of wrong-column errors in self-hosted text-to-SQL models. They matter most where running a query is expensive, such as a cloud warehouse billed per query.
- **Status:** design reviewed adversarially on 2026-12-14 (26 issues, all addressed below). Next step: the pilot and its go/no-go rule.
- **Owner:** Avanish. Claude is the sparring partner and reviewer; Claude Code builds from this spec.
- **Rule for this doc:** every design decision is Avanish's and goes in the decision log with its reason. Sections marked *proposed* are options to react to, not decisions.

## Problem and users

Text-to-SQL models often write queries that run but use the wrong column, so the answer is quietly wrong. Checks after generation (rerunning, sampling several queries) catch some of this but cost time and money on large warehouses, and they can't say *why* the model went wrong. Avanish settled this section on 2026-12-22.

**Problem statement:** researchers and engineers have no readable, early signal of which column a text-to-SQL model is about to get wrong, or why.

**Who it’s for:** interpretability and reliability researchers first. The README and demo explain the results for ML engineers and general readers. Only people running open models could use the method, since it needs internals.

**Answers:**

- **Primary user:** researchers first; engineers and general readers through the README and demo.
- **What people do today:** sample several queries and check agreement, run the query and inspect the result, or use a second model as a checker. All three are baselines.
- **What a warning says:** the column that looks wrong and the column the model was also considering, e.g. "singer.name looks wrong; the model was also considering concert.name."
- **Lead pitch:** explaining the error (“see which column the model is about to get wrong, and why”). Pre-execution warnings are a secondary benefit.
- **"The study works" means:** the readout names the wrong column in at least X% of wrong-column queries, at least N tokens before it is written. X and N are set in Baselines and metrics.
- **Audience:** both general readers and research reviewers; the write-up meets a research reviewer’s standard, and the README gives the 30-second version.

## Research question and hypotheses

**Question:** can a model's readable internals say *which* column a text-to-SQL query will get wrong, *how early* before it is written, and is that signal *causal*? These three parts are what separate this project from [Foreword](https://arxiv.org/abs/2610.28187), which predicts task failure in general.

*Changed by Avanish on 2026-12-28, after the re-check failed: the main question is now the one in [PROBE.md](PROBE.md). H1 is reported as not supported, and H2 to H5 as worded for the lens are dropped. The original text is kept below.*

**Hypotheses, ranked by importance (confirmed by Avanish on 2026-12-22):**

1. **H1, localization (main):** on queries with a wrong column, the readout ranks the wrong column above the gold one, and so points to the error.
2. **H2, lead time:** that signal appears a measurable number of tokens before the wrong column is written, not only at the moment of writing, when ordinary token probability already shows it.
3. **H3, causal:** swapping the wrong column's direction in the readout for the gold column's direction changes the generated SQL toward the gold column.
4. **H4, value over cheap signals:** the readout adds detection power beyond difficulty-only features and self-consistency, and comes close to a trained probe on the same activations while needing no labels.
5. **H5, linking (supporting):** gold columns rank high in the readout beyond what lexical overlap with the question explains. This is expected and not novel ([AttnLink](https://arxiv.org/pdf/2608.00693) shows something similar with attention), so it serves as a sanity check.

**Framing:** "readable internals as a SQL error signal," with the J-lens as the main instance. The lens is swappable, and the project makes no claims about consciousness or a "workspace."

**Any outcome is publishable:** a null result on H1–H3 is reported honestly; the demo then shows the best signal found and where the readout falls short.

## Pilot and go/no-go

Before building the full pipeline, a pilot answers the questions critique can't: can the readout tell columns apart, does it work on SQL prompts, and is there any signal? Both Qwen3.5-4B and Qwen3.5-2B run on the same pilot questions. The pilot is enriched so it has enough errors to judge: SQL is generated for about 700–800 build-split questions, then the readout is analysed on every wrong-column case (target at least 60) plus an equal number of correct ones. The configuration (lens, layers, multi-token method) is chosen on half of these cases and tested once on the other half. Thresholds were set by Avanish on 2026-12-22, before any results.

| Check | What it measures | Why it could sink the project |
| --- | --- | --- |
| Table-qualified columns | Whether the readout separates `singer.name` from `concert.name`, and columns with shared prefixes | Wrong-table errors would be invisible |
| Lens quality on SQL | How well each lens (J-lens, J++, R-lens, logit lens) predicts the column actually written next, on schema-plus-SQL prompts | Pre-fitted lenses were fitted on prose |
| Any signal | Whether wrong-column cases look different from correct ones at all | No signal, no project |
| Compute | Time and storage per question with on-the-fly scoring | Sets what fits on free Colab |
| Thinking mode | Accuracy and readout with thinking on vs. off | Decides whether visible reasoning is a baseline |

**Go/no-go rule (set by Avanish on 2026-12-22, before the pilot):**

- **Table separation** is top-1 accuracy at picking the right table among candidate columns that share a name. Chance is the mean of 1/k, where k is the number of same-name candidates. The bar is chance + 10 percentage points. It is measured with multi-token method B.
- **AUC** is measured on the held-out half of the pilot cases, with the configuration already fixed on the other half.

- **Stop or pivot** if, for the better model, table separation is less than 10 percentage points above chance, **or** if the held-out AUC for telling wrong-column queries from correct ones is below 0.60, **or** if its permutation-test p-value is 0.05 or higher.
- **Pivot option:** keep the dataset and harness, and make the study "which internal signal best catches SQL errors," with a trained probe as the main method.
- **Go** otherwise, with the model, lens and multi-token method that won the pilot. The model is chosen using only the lenses compared for both models (J-lens and logit lens), plus running reliably on a free T4, using build-split data only. J++ and R-lens are secondary analyses on the 4B only.

The pilot also produces the early public milestone: a public repo plus one finding, whichever way it goes.

## Scope

v1 is the pilot, the full study on Spider (H1–H5), and an honest demo. Everything else waits. *Proposed; Avanish decides.*

| Tier | In it |
| --- | --- |
| **v1 (must ship)** | Pilot with go/no-go; full evaluation of H1–H5 against all baselines; causal swap test on \~30–50 cases (full test set as a stretch goal); demo of randomly chosen test examples, failures included; Colab notebook; public repo with results |
| **Early milestone (target early Jan)** | Public repo plus pilot results and one finding |
| **Later (if v1 lands)** | BIRD as a second dataset; a second model to test whether results hold; a live hosted mode; a short write-up or preprint |
| **Out of scope** | User-uploaded databases; write queries (INSERT, UPDATE, DELETE, DROP); fine-tuning; claims about hosted models; any paid tier, ads, sponsorships or client work |

## Architecture

One shared core runs the model once per question and scores everything from that pass, so every signal sees the same query. The research harness and the demo only consume its output. *Proposed; Avanish decides the parts.*

*Diagram: One shared core feeds both the study and the demo (proposed) (proposed pipeline · 8 parts, flag before execution)*

Shared core: one forward pass per question\
Prompt builder · fixed schema format · thinking on or off\
Generator · greedy + K samples · pinned model revision\
Readout engine · swappable lens · scores schema tokens\
Signal library · lens, probe, samples, · difficulty, overlap\
Research harness (offline)\
Score store · scores only, Parquet · checkpoint often\
Labeler · wrong result AND · column differs\
Evaluator · PR-AUC, lead time, · bootstrap by question\
Blind review · hand-check sample, · scores hidden\
Demo path\
Flagger · threshold set on · the tune split\
Read-only SELECT · sample databases, · SELECT only\
Exporter · random test examples, · misses included\
Static site · Vercel, free · + Colab notebook

The readout engine is highlighted because it is the part under test. It sits behind one interface, so the J-lens, J++, R-lens or logit lens plug in without other changes.

| Component | Job | Design choice | Fixes |
| --- | --- | --- | --- |
| Prompt builder | Turns question + schema into a prompt | One schema format fixed on the build split, a second for a robustness rerun; thinking mode set by the pilot | Format artifacts; visible reasoning as a confound |
| Generator | Writes SQL | Greedy for the main query, K extra samples for self-consistency; model revision, lens file and seeds pinned | Missing strong baseline; reproducibility |
| Readout engine | Reads internals at every layer and position | Scores only the schema's table and column tokens, not the full vocabulary; table and column scored together; multi-token method chosen in the pilot | Compute cost; table ambiguity; shared prefixes |
| Signal library | Turns readouts into scores | J-lens, logit lens, token confidence, attention, self-consistency, self-verification, lexical overlap, difficulty-only, trained probe | Weak baselines; difficulty confound; probe comparison |
| Score store | Saves results | Scores only, never raw activations; Parquet, written every few questions | Storage; Colab disconnects |
| Labeler | Marks wrong-column queries | Wrong execution result AND a column difference from gold | Equivalent SQL counted as wrong |
| Evaluator | Computes results | PR-AUC and ROC-AUC; lead time in tokens; localization accuracy; bootstrap resampling by question | Inflated AUC; dependent columns; missing lead-time metric |
| Blind review | Hand-checks labels | Random mix of flagged and unflagged queries, scores hidden | Labeler bias |
| Flagger | Decides warnings in the demo | Threshold set on the tune split, never on test | Leakage |
| Read-only SELECT | Runs approved queries | Bundled sample databases; anything but SELECT refused | Safety |
| Exporter + static site | Publishes the demo | Test examples chosen at random, misses and false alarms shown, Spider credited under CC BY-SA | Cherry-picking; license |

## Model, data, splits and labels

**Models: Qwen3.5-4B and Qwen3.5-2B both run in the pilot; the winner goes forward**, with pre-fitted lenses from [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) (J-lens and J++ for both models; R-lens for the 4B only, checked 2026-12-22). The 4B default is the 417-prompt J-lens, fitted with the same recipe as the 2B's. The lens must match the exact model ID, so no fine-tuned variants. A SQL fine-tune of this model reached [81.82% on Spider dev, 4.7–9.9 points above the base](https://huggingface.co/EuricoGVP/Qwen3.5-4B_text2sql), so the base model makes enough real errors to study. Both models have pre-fitted lenses, and the choice uses build-split data only. Pin the model revision, lens file and seeds in the repo.

**Thinking mode:** decided by the pilot. If thinking is on, "read the visible reasoning" becomes a baseline; if off, the accuracy cost is reported.

**Proposed data: Spider** ([CC BY-SA 4.0](https://huggingface.co/datasets/xlangai/spider)) as the main set. **BIRD** (also [CC BY-SA 4.0](https://bird-bench.github.io)) comes later, because its answer keys are noisier. Any data shown in the demo credits Spider and keeps its license.

**Splits, fixed before any code (approved by Avanish on 2026-12-22):** drawn from the 7,000 questions in `train_spider.json`, split **by database** so no database (and no rephrasing of the same query) appears in two splits. About 70% build and 30% tune, seed 42. The pilot pool is a subset of build.

*Changed by Avanish on 2026-12-28, after the re-check failed: the trained probe is trained and chosen on build, and confirmed once on tune. Any later threshold comes from build. Test is unchanged. See [PROBE.md](PROBE.md).*

| Split | Source | Used for |
| --- | --- | --- |
| Pilot | Drawn from build: SQL for \~700–800 questions; readout on every wrong-column case (target ≥60) plus as many correct ones | Go/no-go checks |
| Build | Spider train, a subset | Choosing the lens, layers, multi-token method and prompt format |
| Tune | Spider train, a separate subset | Thresholds, the trained probe, the self-consistency K |
| Test | Spider dev (1,034 questions) | Final numbers, run once |

**Labels:** a query is *wrong-column* only if its execution result differs from gold **and** it uses a column the gold query doesn't, other than for a normal join or for counting rows. A normal join matches columns the database declares as linked or, where no link is declared between the two tables, columns with the same name (except `id` and `name`). A key that is shown, filtered, grouped or sorted on, or joined to a column it doesn't belong with, does count. Each column also gets its own label. Equivalent queries, like COUNT(\*) vs COUNT(id) or a different valid join, are not counted as wrong.

**First rule, kept for comparison:** before 2026-12-24, any column the gold query doesn't use counted. In the 20-question trial that caught 7 of the 2B's queries, of which 5 were unneeded joins or an equivalent query. Every query keeps both labels, and the pilot reports the result under both.

**Known gaps in the rule:** a query can use a wrong column and also be wrong for another reason, and selecting a key's twin from a joined table (`b.x` instead of `a.x` when `a.x = b.x`) counts as a wrong column although the values are equal. The blind hand-check measures how often this happens.

**Expected positives:** at roughly 75% accuracy, about 250 of the 1,034 test questions are wrong, and only some of those are column errors. Plan for about 100–150 positives, which means wide confidence intervals. If that's too few, add BIRD's dev set as a second test set rather than tuning on test.

**Blind labeling:** a random mix of flagged and unflagged queries is hand-checked with scores hidden. The label error rate is reported.

**Contamination:** Qwen may have seen Spider during training. This is stated as a limitation and checked against a small set of hand-written questions on the same databases.

## Baselines and metrics

The readout counts as a result only if it adds something beyond the cheap signals and comes close to a trained probe without needing labels. This section is locked before code is written; any later change goes in the decision log with a reason. *Proposed; Avanish decides.*

**Signals compared:**

| Signal | Role | Why it's included |
| --- | --- | --- |
| J-lens (or the pilot's winning lens) | Main method | Label-free and readable |
| Logit lens | Baseline | Closest cheap alternative; it [matched the J-lens on one code task](https://aroramrinaal.com/ai/j-lens) |
| Token confidence | Baseline | The simplest error signal, and the right comparison at the moment a column is written |
| Self-consistency (K samples) | Strong baseline | Disagreement across samples is a well-known text-to-SQL error detector |
| Self-verification | Strong baseline | The model checks its own query |
| Lexical overlap | Control | Shows whether linking is just the question's words echoed |
| Difficulty-only | Control | Spider difficulty level, schema size, question length; rules out "it just detects hard questions" |
| Attention ([AttnLink](https://arxiv.org/pdf/2608.00693)-style) | Baseline | Prior work on schema linking from internals |
| Visible reasoning | Baseline, if thinking is on | The plan may simply be written out |
| Trained linear probe | Upper reference | Needs labels and isn't readable; sets the ceiling the readout is compared to |

**Metrics:**

- **Localization (H1):** top-1 accuracy at naming the wrong column on wrong-column queries.
- **Lead time (H2):** generated SQL tokens between the first warning above threshold and the moment the wrong column is written. Chat-template tokens before the SQL don't count and are reported separately.
- **Causal swap (H3):** share of swapped cases where the SQL changes toward the gold column, with a random-direction swap as control.
- **Detection (H4):** PR-AUC (main, since positives are scarce) and ROC-AUC; the readout's added value over difficulty + self-consistency in a combined model.
- **Linking (H5):** recall@k of gold columns minus the lexical-overlap prediction.
- **Uncertainty:** 95% bootstrap intervals, resampling questions rather than columns, because columns in one query aren't independent.

*Changed by Avanish on 2026-12-28, after the re-check failed: the bar is now the one in [PROBE.md](PROBE.md). The targets below are reported as not reached or not tested.*

**Success targets (set by Avanish on 2026-12-22, ambitious):**

- Names the wrong column (top-1) in at least 65% of wrong-column queries; chance is roughly 30%.
- Median lead time of at least 10 tokens before the wrong column is written.
- PR-AUC within 0.05 of the trained probe.
- Demo flag catches 60% of wrong-column queries at no more than 15% false alarms.

These targets stay fixed once results arrive. A miss is reported as a miss.

**Reporting rule:** every run is logged and reported, including the ones that look bad. The test split is run once.

## Compute and deployment

Research runs on free Colab by storing only scores, and the demo is a free static site with randomly chosen real examples, because free live hosting for a model with internals got much worse in 2026. *Proposed; Avanish decides.*

**Compute plan for the study:**

- **Never store raw activations.** Per layer and position, one full-vocabulary normalizer (log-sum-exp) is saved with the raw candidate scores, so scores can be compared across questions. All layers and positions for one question come to roughly 90 MB, or hundreds of GB across the splits. The readout engine scores schema tokens on the fly and saves only those scores.
- **Score candidate tokens only,** not the full \~150k-token vocabulary.
- **Checkpoint every few questions,** since free Colab sessions get cut off without warning.
- **Budget self-consistency separately:** K samples multiply generation cost by K, so K is set on the tune split from cost vs. benefit.
- **Measure the real cost in the pilot** and size the build and tune splits to fit.

**Deployment:**

| Layer | Where | Cost | Notes |
| --- | --- | --- | --- |
| Static demo | Vercel | Free | Test examples chosen at random, with misses and false alarms shown and labeled. Loads instantly and can't break |
| Run it yourself | Colab notebook | Free (T4) | Full pipeline on a sample database |
| Live mode (optional) | Hugging Face Space on ZeroGPU | About $9/month PRO, only when needed | Visitors use their own GPU quota |

**Why not free live hosting:** new free Hugging Face accounts [can't host Gradio or Docker Spaces on CPU Basic without PRO](https://discuss.huggingface.co/t/docker-sdk-now-marked-as-paid-when-creating-a-new-space/177580), and free [ZeroGPU quota is a few minutes a day](https://huggingface.co/docs/hub/spaces-zerogpu). Oracle's free ARM tier [was cut to 2 OCPU / 12 GB for new signups](https://buttondown.com/freetierwatch/archive/oracle-quietly-halved-its-famous-free-tier-and/), which is too slow for a 4B model.

**Safety in every mode:** read-only connections to bundled sample databases only; anything but a SELECT is refused; no API keys in the repo (`.gitignore` and secret scanning from the first commit).

## Risks and constraints

The risks that can still sink the project are empirical: table ambiguity, lens quality on SQL, and whether any signal exists. The pilot tests all three before the main build.

| Risk | Effect | Plan |
| --- | --- | --- |
| Readout can't separate `table.column` | Wrong-table errors invisible | Pilot check; score table and column together; stop or pivot if it fails |
| Lens fitted on prose transfers poorly to SQL | Weak or noisy readout | Pilot compares J-lens, J++, R-lens and logit lens on SQL prompts |
| No signal at all | No positive result | Go/no-go rule; pivot to a probe-based study on the same harness |
| Flag only detects hard questions | Spurious result | Difficulty-only control; readout must add beyond it |
| Trained probe beats the readout | "Why use the J-lens?" | Claim is readable and label-free, close to the probe, not best overall |
| Few positives (\~100–150) | Wide intervals | PR-AUC; question-level bootstrap; BIRD dev as a second test set if needed |
| Labels wrong (equivalent SQL, answer-key errors) | Noisy results | Execution AND column labels; blind hand-check; report the error rate |
| Spider seen in training | Inflated accuracy | Hand-written question set as a check; stated as a limitation |
| Compute exceeds free Colab | Stalls | Scores only, candidate tokens only, checkpoints; real cost measured in the pilot |
| J-lens superseded or discredited mid-project | Framing goes stale | Swappable lens; framing is "readable internals," not one tool |
| One model, one dataset | Generalization questioned | Stated plainly; a second model is the first "later" item |
| Getting scooped | Novelty shrinks | Early public milestone; localization + lead time + causal swap set it apart |

**Constraints (personal, non-commercial project):** no revenue of any kind; not built for or with a company.


## Related work

As of 2026-12-14, no published work applies the J-lens to text-to-SQL schema linking or wrong-column prediction. Novelty should be checked again before any write-up.

| Work | What it does | How this project differs |
| --- | --- | --- |
| [Gurnee et al. 2026, global workspace paper](https://transformer-circuits.pub/2026/workspace/) | Introduces the J-lens; reference code [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) (Apache 2.0) | The method used here, applied to a new task |
| [Foreword (Oct 2026)](https://arxiv.org/abs/2610.28187) | Predicts LLM task failures before generation from J-lens features; ten tasks, none involving SQL | Adds localization (which column), lead time and a causal swap, and compares against a trained probe as Foreword did |
| [Before It Codes (blog)](https://aroramrinaal.com/ai/j-lens) | J-lens on Qwen3.5-4B finds algorithm plans and future identifiers before code is written | Tests whether the readout predicts errors, which that study did not find for plans |
| [AttnLink](https://arxiv.org/pdf/2608.00693) | Schema linking from attention scores | Used here as a baseline; also why linking alone (H5) isn't a novel claim |
| [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/html/2610.31955) | Uses SQL schemas only as one source of real Jacobians | Theory, not a task study |
| [T-Lens](https://arxiv.org/html/2611.41747) | Uses J-lens directions to decide when to withhold a tool call | Different task; a possible design idea for the flag |
| [GPT-2 critique (LessWrong)](https://www.lesswrong.com/posts/GeKveaNdruATcj2Fj) | Argues some workspace tests follow from how the J-lens is built | Reason this project makes no workspace claims |
| [Neuronpedia lens variants (J++, R-lens)](https://huggingface.co/neuronpedia/jacobian-lens) | Alternative pre-fitted lenses for the same Qwen models | Compared in the pilot; the readout engine can swap between them |

## Decision log

Only decisions Avanish has made are listed here, newest first. Proposals elsewhere in the doc become rows once he confirms them.

| Date | Decision | Reason | Rejected |
| --- | --- | --- | --- |
| 2026-12-28 | Run the [follow-up](FOLLOWUP.md): one setup (layer 18, penalty 0.1, the name's last token), three conditions on build first, then one try on tune. Bar: 3 points with the 95% interval above 0. The modelling ends either way | It is cheap and replaces a loose end with a number from new databases, even though a true 4.6 would pass only about 61% of the time | Leaving the lead untested; a one-sided interval; skipping the checks on build |
| 2026-12-28 | For the follow-up, Claude judges every label blind and Avanish judges 20 at random without seeing those answers | No human has checked the labels so far | Claude only |
| 2026-12-28 | Stop at step 1 and [write it up](WRITEUP.md). Then test the last-token lead as a separate follow-up, with its own plan and bar approved first and one try on tune | Step 1 gained 2.1 points against a bar of 3. The lead (4.6) was fixed in advance as not deciding, so it can't change this study's conclusion | Testing the lead before the write-up; dropping it |
| 2026-12-28 | Pivot to a [trained probe](PROBE.md), as the re-check's decision table says. Bar: 3 points over the free signals (word matching, the model's confidence and three plain facts), with the interval above 0 | Both re-check checks failed. Confidence already adds about 3 points to word matching, so it belongs in the baseline | Stopping now; a 5-point bar; word matching as the only baseline |
| 2026-12-28 | Train the probe on build and confirm once on tune. Changes the locked splits | Build has about twice the examples, and tune's 37 databases are new to the study | Training on tune and confirming on build |
| 2026-12-28 | The probe question replaces H1 as the main one, H1 is reported as not supported, H2 to H5 are dropped, and the old success targets are reported as not reached or not tested. Changes the locked hypotheses and targets | They were written for the lens, and one target compares it with the probe | Keeping them and reporting each as not tested |
| 2026-12-28 | Still no stored activations: they stay in Colab's memory, and only the probe's weights and scores are saved | Saving them would make it easy to keep trying until something works | Saving about 1.5 GB of vectors |
| 2026-12-28 | Stop after training if the best gain on build is under 3 points, and try no third method | Trying methods until one passes would make a pass meaningless | Running the final check anyway; a further pivot |
| 2026-12-27 | Run the [pilot re-check](RECHECK.md) before the full study: two checks inside the same query, 2B only, bars of 60% and 3 points over word matching, and a narrower study if only one passes. The pilot's official GO is still reported | The audit found that a random lens passes the pilot's AUC bar 71% of the time on the 2B, and word matching beats the lens on both pilot checks | Acting on the GO; pivoting right away; both models; stricter bars; requiring both checks |
| 2026-12-25 | Add a second, stricter wrong-column result ("swaps only"): the query misses a column gold needs and uses a different one. The main label and the go/no-go rule stay the same | In the blind check, 20 of 40 wrong-column labels were clear column mistakes: 13 of 19 swaps, 7 of 21 others. Decided before any lens result was seen | Only the main label; changing the main label |
| 2026-12-25 | Claude does the pilot's blind label hand-check, and it is reported as Claude's, not a human's | It is slow manual work, and Avanish judged Claude better at it | Avanish checking the labels |
| 2026-12-25 | Thinking mode is decided after the pilot's go/no-go | It uses scarce GPU time and doesn't affect the go/no-go | Testing it before the go/no-go |
| 2026-12-24 | Table separation uses every correct test-half query with a table to tell apart, not only the matched sample. The bar and the AUC's cases stay the same | At 800 questions the 4B's matched sample had 9 such columns and all its correct queries have 140; with so few, a lens that knows nothing would often pass by luck. Decided before any lens result was seen | Only the matched sample |
| 2026-12-24 | How the pilot code reads the rules: the seven ticked points under "To confirm before the pilot runs" | They fill gaps in the go/no-go rule, and were settled before any lens result was seen | Leaving them to the code |
| 2026-12-24 | Wrong-column label ignores columns used only for a normal join or to count rows; the first rule's label is kept and reported too | In the trial, 5 of 7 wrong-column labels were unneeded joins or an equivalent query, so the pilot would have tested the wrong thing. Decided before any lens result was seen | Any extra column counts; ignoring key columns altogether, which would miss wrong ID columns |
| 2026-12-24 | Pilot leaves out questions whose gold query has SELECT \* (53 of 5,048 in build) | Gold then uses every column of its tables, so a wrong column can't be recognised | Keeping them |
| 2026-12-24 | Pilot writes all SQL first and counts wrong-column cases; if there are too few, more build questions are added, in a fixed order, before any internals are read. No questions can be added once a result exists | The trial suggests 800 questions may give fewer than 60 cases, above all for the 4B. Stopping on the case count can't favour the lens | Fixed 800 questions; adding questions after seeing a result |
| 2026-12-22 | Pilot warning score: for each column a query writes, the best rival column's score minus its own, read just before the SQL starts; the query's score is the largest gap | Needs no labels, and names both the suspect column and the alternative | — |
| 2026-12-22 | Pilot halves split by database, fixed in the split manifest before any query is generated | Rephrased questions would otherwise leak from the config half into the test half | Split by question |
| 2026-12-22 | Correct pilot cases are matched to the wrong ones on Spider difficulty | Otherwise the AUC may only be detecting hard questions | Random correct cases |
| 2026-12-22 | Results are compared ignoring row order unless gold uses `ORDER BY` | Usual practice for Spider | Always comparing row order |
| 2026-12-22 | Column spelling: compare space only and all three combined on the config half | Settles it without touching the test half | Fixing one in advance |
| 2026-12-22 | Build the pilot code before the Colab setup check has run | Saves a day; run settings can still change in the notebook | Waiting for the setup check |
| 2026-12-22 | Score three spellings of each column: after a space, a dot and an opening bracket (`" name"`, `".name"`, `"(name"`). Table names use the space spelling | Qwen merges the character before a name into its first token, so each spelling is a different token | Scoring the bare `name`, which rarely appears in SQL |
| 2026-12-22 | Commit locally on a branch; Avanish reviews and pushes. Public repo, with private details kept out of the public design doc | Avanish reviews everything before it is public | Claude pushing directly |
| 2026-12-22 | Provisional prompt: `CREATE TABLE` schema first, question last, SQL-only output | The model reads left to right, so only tokens after the question can reflect it. The final format is chosen on build | Question first |
| 2026-12-22 | Apache-2.0 for the code; Spider data stays CC BY-SA 4.0 | Matches the reference lens code | MIT |
| 2026-12-22 | Model choice uses only J-lens and logit lens; J++ and R-lens are secondary analyses on the 4B only | Same comparison for both models; the 2B has no R-lens | Uneven comparison across models |
| 2026-12-22 | Lead time counts generated SQL tokens only; template tokens reported separately | Fixed template tokens would inflate the lead | Counting from the end of the question |
| 2026-12-22 | Table separation = top-1 accuracy at the right table among same-name candidates; chance = mean 1/k; bar = chance + 10 points | Gives the go/no-go check an exact definition | Leaving it undefined |
| 2026-12-22 | Pilot: choose the config on half the cases, test on the other half; need AUC ≥ 0.60 and permutation p < 0.05; enrich to ≥ 60 wrong-column cases (\~700–800 questions) | With 30 vs. 30 cases a useless signal passes 0.60 about 9% of the time, and choosing among many configs makes that worse | One AUC bar on all cases; ≥ 30 cases |
| 2026-12-22 | 4B default lens = 417-prompt J-lens | Same recipe as the 2B's lens, so the models compare fairly | The 1,000-prompt lens as default |
| 2026-12-22 | Save one full-vocabulary normalizer per layer and position | Makes scores comparable across questions | Raw candidate scores only |
| 2026-12-22 | Multi-token methods: A = mean score over the column's tokens; B = mean over the column's tokens + mean over the table's tokens, equal weight. B is the table-separation method | A scores `singer.name` and `concert.name` the same, so it can't separate tables | Using A for table separation |
| 2026-12-22 | Pilot pool drawn from build | Settles an ambiguity in the setup task | A separate pilot split |
| 2026-12-22 | Split by database: 7,000 `train_spider` questions, about 70% build and 30% tune, seed 42 | Spider often has two phrasings of one query, which would leak across a question-level split | Split by question |
| 2026-12-22 | Causal swap in v1 on \~30–50 cases; full test set as a stretch goal | Turns correlation into cause and separates the study from Foreword | Deferring it to later |
| 2026-12-22 | Multi-token: compare average over tokens vs. table + column together | Handles shared prefixes and tells singer.name from concert.name | First token; max over tokens |
| 2026-12-22 | Pilot both Qwen3.5-4B and 2B; pick by go/no-go metrics + reliability on a free T4 | See which gives better results and doesn’t break | One model only |
| 2026-12-22 | Ambitious success targets: ≥65% localization, ≥10-token median lead, PR-AUC within 0.05 of probe, demo 60% at ≤15% false alarms | Aim high; fixed in advance, misses reported | Moderate and modest targets |
| 2026-12-22 | Enriched pilot; go/no-go = table separation ≥10 pts above chance AND wrong-vs-correct AUC ≥0.60 | Rules out noise without demanding a big effect from a small pilot | Strict and lenient bars; a 100-question random pilot |
| 2026-12-22 | Keep hypotheses H1–H5 as ranked | H1 and H2 match the definition of success; H3–H5 support them | Dropping H4; making H3 the headline |
| 2026-12-22 | Pitch leads with explaining the error; warnings name the wrong column and the alternative; success = names the wrong column early; audience is both, at a research standard | The contributions are localization, lead time and causality, so the pitch should show them | Leading with pre-execution warnings; flag-only warnings; demo-only polish |
| 2026-12-22 | Primary user: researchers first | After the redesign the project is a research study with a demo; engineers can’t use it in production yet | ML engineer first |
| 2026-12-14 | Red-team the design and rework it before any code | Find failure points while they are cheap to fix | Building straight from the first draft |
| 2026-12-14 | Go ahead after feasibility checks | Novelty, tooling, data and licenses passed; hosting needs a static-first plan | — |
| 2026-12-14 | Design decisions made with Claude in this doc; Claude Code builds from it | Keeps a record and makes the decisions Avanish's own | Letting Claude Code decide the design |
| 2026-12-14 | Fine if the project takes longer than about two weeks | Scope can grow; ship a v1 early and add to it | A two-week cap |
| 2026-12-14 | Add a deployable app on top of the research | Wants something useful that people can click | Research only |
| 2026-11-30 | Text-to-SQL schema linking with the J-lens | DS-relevant, novel, runs on free Colab | Time-series workspace study (riskier); quantization, Qwen's internal language, training checkpoints, tool calls, probes vs. J-lens (already done) |

## Open questions

The first group must be answered before the pilot runs, because the pilot's thresholds and checks depend on them.

**Before the pilot:**

All settled by Avanish on 2026-12-22; see the decision log. Multi-token methods compared in the pilot: average over tokens, and table + column scored together.

**To confirm before the pilot runs** (how the pilot code reads the rules where they leave room). The first seven were confirmed by Avanish on 2026-12-24; the last only matters if thinking mode is tested:

- [x] A "rival" column is any schema column the query doesn't use.
- [x] The model's last layer can't be chosen, because there the readout is the model's own output, not a lens. It is reported for comparison.
- [x] Table separation is judged on the test half's correct queries, where the written table and the gold table agree. All of them are read, not only the ones matched to wrong-column cases.
- [x] The better model is the one with the higher config-half AUC, so choosing it can't borrow luck from the test half.
- [x] Queries that fail to run are labelled *invalid*, not wrong-column, since the study is about queries that run.
- [x] A correct case must name at least one column, and gold must return at least one row.
- [x] The order of output columns is ignored when comparing results, as in Spider's official evaluator.
- [ ] Thinking mode: accuracy only, on the first 100 pilot questions, up to 2,048 tokens each.

**During or after the pilot:**

- [ ] Thinking mode on or off.
- [ ] Which lens wins: J-lens, J++, R-lens or logit lens.
- [ ] Self-consistency K, set from cost vs. benefit on the tune split.
- [ ] Demo framework and look: a static page, Streamlit or Gradio.
- [ ] Project name.

**Admin and learning:**

- [ ] Learn the J-lens math well enough to whiteboard it: how the Jacobian is averaged, and what the readout does and doesn't show.

## Timeline

The build starts after Dec 21. The pilot's go/no-go is the key gate, and it also produces the early-January public milestone. Dates after Dec 21 are Avanish's to set. *Proposed.*

*Diagram: The pilot's go/no-go decides everything after it (proposed, not to scale) (roadmap · 5 phases, 4 gates, not to scale)*

Pilot plan · answer open · questions\
Pilot · enriched set · 4B vs 2B\
Harness · all signals on · build + tune\
Evaluation · test split · run once\
Demo + v1 · static demo · + notebook\
thresholds · set\
go / no-go · + public repo\
runs end · to end\
results · reported\
v1 live\

Each phase ends only when its gate is met. A no-go at the pilot means a pivot to the probe-based study on the same harness, not a restart.

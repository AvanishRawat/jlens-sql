# Can you see a wrong SQL column coming inside the model?

*Draft, 2026-12-28. Every number is from a logged run in [runs/](../runs/).*

**Short answer: not well enough to be useful, in this study.** A lens that reads the model's internals, and then a
probe trained on them, both fell short of bars set in advance. Most of what they found was already available for free,
from matching words with the question and from how confident the model was in the name it wrote.

## The question

A text-to-SQL model can write a query that runs and still uses the wrong column, so the answer is quietly wrong. The
study asked whether the model's internals show this before the column is written.

**Setup.** The model is Qwen3.5-2B, run on questions from the train part of [Spider](https://yale-lily.github.io/spider),
a public text-to-SQL dataset. (Qwen3.5-4B was in the pilot only.) A query counts as having a wrong column if its result
differs from the reference query's and it uses a column the reference doesn't, other than for joins.

**Two ways of looking inside:**

- **The lens.** The [Jacobian lens](https://github.com/anthropics/jacobian-lens) turns the activations at any layer
  into the tokens the model is leaning towards. It needs no labels. The simpler logit lens was tried alongside it.
- **A trained probe.** A weighted sum of a layer's 2,048 numbers, with the weights learned from labelled right and
  wrong columns.

## What happened

### 1. The pilot passed its rule

The lens's warning score told wrong-column queries from correct ones with an AUC of 0.623 (chance is 0.5, the bar was
0.60), on 193 queries of each kind. It also picked the right table for columns that share a name 55.3% of the time,
against 43.2% by chance. By the rule set in advance, that was a go.

### 2. An audit showed the pass meant little

| On the same pilot queries | Warning AUC | Right table |
| --- | --- | --- |
| Lens | 0.623 | 55.3% |
| Random scores in place of the lens | 0.615 on average | |
| Matching words with the question | 0.756 | 79.9% |
| Counting the columns written | 0.760 | |

Random scores cleared the 0.60 bar 71% of the time. The warning score took the largest gap over a query's columns, so
it rose with the number of columns, and wrong-column queries write more of them (5.1 against 3.1). The permutation
test missed this because it didn't hold the number of columns fixed.

### 3. A fairer test of the lens failed

The [re-check](RECHECK.md) compared columns inside the same query, so column count and database size couldn't leak in.
The setups and bars were fixed first, then it was computed once on 1,501 new questions
on the same databases.

| Check | Result | 95% interval | Bar |
| --- | --- | --- | --- |
| Before the SQL starts, is the wrong column ranked above the right one it replaced? | 50.8% of 101 queries | 40.6% to 61.1% | 60% |
| Does the lens help word matching pick out the wrong column? | +1.6 points on 170 queries | -0.6 to +4.2 | +3 points |

The first is a coin flip, so the main hypothesis was not supported.

### 4. A trained probe helped a little, but not enough

The [probe](PROBE.md) read the token just before each column's name. It had to beat five free signals together: word
matching, the model's confidence, whether the column is a key, whether another table has the same column name, and how
early in the query it appears.

| On 457 queries | Picks out the wrong column | 95% interval |
| --- | --- | --- |
| Free signals | 87.6% | 84.8% to 90.3% |
| Probe alone | 82.6% | 79.5% to 85.6% |
| Both | 89.6% | 86.9% to 92.1% |
| **Gain** | **+2.1 points** (bar: +3) | 0.4 to 3.6 |

![Best probe gain at each layer. It stays near zero up to layer 12, then rises to 2.1 points at layer 18, under the 3-point bar.](figures/probe_by_layer.svg)

The probe does pick something up: with the labels scrambled, ten full repeats gained at most 0.8 points. But 2.1 is the
best of 92 setups, which flatters it. When the held-out databases have no say in choosing the setup, the gain is 1.0
point (-0.7 to 2.6). The plan said to stop below 3 points and to try no third method, so the final check on 37 unused
databases was not run.

## What it means

- **Some information is there, but little of it is new.** The probe alone reaches 82.6%, yet adds about 1 to 2 points to
  signals that cost nothing.
- **Cheap baselines come first.** Judged against chance, the lens looked promising. Judged against word matching, it
  didn't.
- **Passing a rule set in advance isn't enough if the rule can be passed by luck.** Trying random scores before the
  pilot would have caught it.

## An untested lead

Read at the last token of the column's name instead of just before it, the probe gained **4.6 points** (1.5 to 7.2).
This is not a result. The plan fixed in advance that this reading wouldn't count, it had no scrambled-label control, and
it comes after the column is written, so it isn't an early warning. It could still matter for catching a mistake before
the query runs. A separate follow-up is planned, with its own bar set first and one try on the 37 unused databases. It
will be reported either way, and it won't change the conclusion above.

## Limits

- **One small model and one public dataset.** This says nothing about larger models or real company databases, and the
  model may have seen Spider in training.
- **Small samples.** The tests could miss a small gain. The result means "no large gain", not "nothing is there".
- **Imperfect labels.** In blind checks, 20 of 40 of the pilot's wrong-column labels were clear column mistakes, and 93 of
  110 in the re-check. Wrong labels weaken any real signal. The re-check's first result was the same on the confirmed
  cases (51.0%).
- **An AI did the label checks.** Claude judged them with the scores hidden. No human has checked them yet.
- **Straight-line patterns only.** A more flexible probe might find more, but would need more data.
- **Not tested:** how early a signal appears, and whether changing it changes the SQL. Both needed a signal first.
- Spider's dev set, kept for a final test, was never used.

## How it was made

Avanish set the question and approved every plan, bar and stopping rule before the result it applied to. Claude Code wrote
the code, drafted the re-check and probe plans and this page, ran the audit, and judged the labels. Decisions are logged
in [DESIGN.md](DESIGN.md).

Data: Spider (Yu et al., 2018), CC BY-SA 4.0. Lens: Gurnee et al., 2026, with pre-fitted lenses from
[neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens).

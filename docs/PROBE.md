# Trained-probe study

*Drafted by Claude and approved by Avanish on 2026-12-28, before any probe had been trained. The baseline numbers come
from questions that were already used.*

## Why

The [re-check](RECHECK.md) failed both of its checks, so the approved plan is to pivot to a trained probe. The new
question:

> Does anything inside the model say which column is wrong, beyond what we can already get for free?

**What a probe is.** At every token, each layer of the model holds a list of 2,048 numbers. A probe is a weighted
sum of those numbers, with the weights learned from labelled examples (here, right and wrong columns). The lens
needed no training but could only look for fixed patterns. A probe can find any straight-line pattern, but it
can't say what the pattern means, and it can memorise noise. Most of this plan guards against that.

## What it has to beat

Two signals are free, because writing the SQL already produces them: whether the column's name matches words in the
question, and how confident the model was when it wrote the name. Measured inside the same query (right column vs.
wrong column) on 453 already-used questions, with 95% intervals:

| Signal | Picks the wrong column out | |
| --- | --- | --- |
| Chance | 50% | |
| Confidence alone | 64.5% | 59.0% to 69.3% |
| Word matching alone | 81.9% | 79.2% to 84.6% |
| **Both** | **85.0%** | gain over word matching: +3.1 points (1.2 to 4.8) |

So the probe's bar starts at about 85%, not at 82%. The re-check compared the lens with word matching only. These
numbers aren't a rematch, because confidence is read later, as the name is written.

The final baseline also gets three plain facts: whether the column is a key, whether another table has a column
with the same name, and how early in the query it appears. Otherwise the probe could pass by learning those.

## The test

- **Compares** the right and wrong columns in the same query, as in the re-check, so column count and database size
  can't leak in. A query counts once.
- **Reads** the token just before a column's name is first written, so it is still a warning before the column is
  written. This is later than the re-check, which read before the whole query.
- **Passes** if the probe plus the free signals beat the free signals alone by at least **3 points**, and the lower
  end of the gain's 95% interval is above 0. Intervals resample whole databases.

**Reported, but not part of the decision:** the probe alone; the same probe read at the name's last token; the lens
at the same position; detection across queries (does the query have a wrong column at all), with difficulty and
column count in the baseline.

**Controls:** the whole search repeated with right and wrong swapped at random, which should gain nothing, and a
probe on layer 0, which mostly sees the token before the name.

## Steps

1. **Train and choose on build (103 databases).** Read about 1,050 queries: the ones with a same-query comparison,
   plus as many correct ones. Choose the layer and the strength of the penalty on large weights by 5-fold
   cross-validation, with whole databases held out together.
   **Stop here if the best gain is under 3 points.** Picking the best of many options flatters the result, so
   missing the bar even then is a clear no.
2. **Freeze.** Commit the chosen setup, the probe's weights and the baseline's weights.
3. **Confirm once on tune (37 databases the study has never used).** Write SQL for its 1,943 usable questions and
   read the ones that count, about 230. Labels are judged blind before any score is computed. The result is
   computed once.

**Settled while building step 1, on 2026-12-28, before any probe had read the model:**

- With columns traced through table aliases and the three plain facts added, the free signals reach **87.3%**
  (84.5% to 90.1%) on 457 queries, not 85%. The bar is still 3 points above them.
- Four penalties are tried (0.01, 0.1, 1 and 10), a range set on made-up data. Layer 0 is a control and can't be
  chosen.
- The control swaps right and wrong for the vectors only, in training and in judging, and is repeated 10 times.
  Swapping during training only let a real signal through in a test.
- Because no vectors are stored, a disconnect means reading again from the start.

## Decision

| Result | Then |
| --- | --- |
| Step 1 stops, or step 3 fails | End the modelling. Write up the negative result: a passing pilot, the audit that undid it, and two methods with no clear gain over free signals |
| Step 3 passes | Full study: add the paid baselines (sampling several queries, asking the model to check itself), how early the signal appears, and whether changing it changes the SQL. Then the test split, once |

There is no third method after this one. Trying methods until one passes would make a pass meaningless.

## How likely a clear answer is

About 230 comparisons is not many. Estimated from how much the gain varied in the table above:

| True gain | Chance step 3 passes |
| --- | --- |
| 0 points | 1-2% |
| 3 points | 37-50% |
| 5 points | 77-94% |
| 7 points | 97% or more |

So this can find a gain worth having, and will often miss a small one. A fail means "no large gain", not "nothing
is there".

## Cost

All on a free T4, 2B only. Reading took 2.9 s per query and writing about 2 s per question in the last run.

| Step | GPU time |
| --- | --- |
| 1 | about 1 hour |
| 3 (only if step 1 passes) | about 1.5 hours |

## Limits

- Same dataset and one model, so this says nothing about other models or real company databases.
- In the last blind check, 93 of 110 labels were clear column mistakes. The rest weaken any real signal.
- Claude writes the code and judges the labels. Avanish checking 20 random labels would make that much easier to defend.
- Where a right and a wrong column share a name, the query's table aliases decide which mention is which. Queries
  where that fails are dropped and counted.

## Decided by Avanish on 2026-12-28

Each recommended option was approved. The first three change sections of [DESIGN.md](DESIGN.md) that are locked.

- [x] **Splits.** DESIGN.md trains the probe on tune. Recommended: train on build and confirm on tune, because
  build has about twice the examples, and tune's databases are new. Cost: no unused train databases are left, so
  any later threshold comes from build. *Alternative: keep it as written, and confirm on build.*
- [x] **Main question.** The probe question above replaces H1 as the main one, H1 is reported as not supported, and
  H2 to H5 as worded for the lens are dropped. *Alternative: keep them and report each as not tested.*
- [x] **Targets.** "Within 0.05 of the trained probe" no longer makes sense with the probe as the main method. The
  bar above replaces it, and the others are reported as not reached or not tested.
- [x] **Bar.** 3 points over the free signals, the same as in the re-check. *Alternative: 5 points, a more useful
  gain, but a true 5 would then fail about half the time.*
- [x] **No stored activations (hard rule 4).** Recommended: keep the rule. The vectors stay in Colab's memory
  (about 1.5 GB at most), and only the probe's weights and scores are saved. *Alternative: save them, so new ideas
  need no GPU, but that also makes it easy to keep trying until something works.*
- [x] **Stopping rule.** Stop after step 1 if it misses the bar, and no third method.

## Result of step 1 (2026-12-28)

**Stop.** The best probe gained 2.1 points and the bar was 3, so step 3 is not run and tune stays unused.

| On 457 queries, 93 databases | Picks the wrong column out | 95% interval |
| --- | --- | --- |
| Free signals | 87.6% | 84.8% to 90.3% |
| Probe alone (layer 18) | 82.6% | 79.5% to 85.6% |
| Free signals and probe | 89.6% | 86.9% to 92.1% |
| **Best gain** | **+2.1 points** | 0.4 to 3.6 |

Not part of the decision:

- The probe does pick something up: with right and wrong swapped at random, the best gain was at most 0.8 points in
  10 tries, and gains only appear from layer 13 on. But picking the best of 92 setups flatters it. When each fold has
  no say in the choice, the gain is 1.0 point (-0.7 to 2.6).
- The lens at the same position gains 0.2 points at best.
- Read at the name's last token, the probe gains **4.6 points** (1.5 to 7.2), over the bar. It doesn't change the
  decision: this reading was fixed in advance as not deciding, it comes after the column is written, and it had no
  swapped control. It is a lead for later work, not a result.

Log: `runs/20261228_probe_step1`.

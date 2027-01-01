# Follow-up: one test of the last-token lead

*Drafted by Claude and approved by Avanish on 2026-12-28, before any of its steps had been run. The check under "What is
already known" used old questions only.*

## Why

The [main study](WRITEUP.md) is finished, and its answer stands: no large gain from looking inside the model before a
column is written. One side reading went the other way. Read at the **last token of the column's name**, the probe gained
4.6 points (1.5 to 7.2) over the free signals. It was fixed in advance as not deciding, so it is only a lead. This plan
gives it one fair test:

> Just after a column is written, does the model's inside say it is the wrong one, beyond the free signals?

That is a different claim from the main study's. It would not be an early warning. It could still catch a mistake
before the query runs.

## What is already known

- **The 4.6 was not picked from many tries.** It used the setup chosen for the other reading (layer 18, penalty 0.1).
  But it was noticed because it was large, so it will probably shrink.
- **It is not explained by the name's words, its data type or where it is written.** At the last token the probe has just
  read the name, so it could have learned that some names are often wrong. On the same 457 queries, the name's words
  gained -0.4 points, the data type 0.0 and the part of the query 0.3, each at its best penalty.
  Log: `runs/20261228_lead_name_check`.
- **Not checked yet:** scrambled labels, and a probe on layer 0, which mostly sees the name's last token itself.

## The test

- **One setup, no search:** layer 18, penalty 0.1, the name's last token (its first mention in the query).
- **Compares** right and wrong columns inside the same query, as before. A query counts once.
- **Baseline:** the same five free signals: word matching, confidence, key, shared name and place in the query.

## Steps

1. **Try to break it on build** (questions already used). Read the same 914 queries again, since no vectors were stored,
   and run the two missing checks. Go on only if all three hold:
   - the gain over the free signals is at least 3 points (this should simply repeat the 4.6);
   - it is larger than in each of 10 tries with right and wrong swapped at random;
   - it is still at least 3 points better than the free signals plus a layer 0 probe.
2. **Freeze.** Commit the probe's weights and how it combines with the free signals.
3. **Test once on tune** (37 databases never used). Write SQL for its 1,943 usable questions and score the queries that
   have a right and a wrong column, about 230. No result is shown on Colab. The labels are judged blind, and then the
   result is computed once.

**Settled while building step 1, on 2026-12-28, before running it:** the layer 0 probe gets the best of four penalties
(0.01, 0.1, 1, 10), which makes it harder to beat, while layer 18 keeps its one fixed penalty.

## What each result means

| Result on tune | Then we say |
| --- | --- |
| Gain of at least 3 points, and its 95% interval is above 0 | Confirmed on new databases, for this model and dataset |
| Anything else | Not confirmed. The gain and its interval are reported, along with whether they rule out 3 points |

Step 1 stopping counts as "not confirmed" too. Either way, the result is added to the write-up, **the modelling ends**,
and the main study's conclusion doesn't change. No extra questions are added after seeing the result.

**Reported, but not part of the decision:** the result on blind-confirmed labels only, the probe alone, and telling
wrong queries from correct ones.

## How likely a clear answer is

This reading is noisier than the last one: with about 230 queries, the gain has to come out near 4 points for its
interval to stay above 0. Estimated from the lead's own interval on build:

| True gain | Chance it passes |
| --- | --- |
| 0 points | 2% |
| 2.3 points (the lead shrinks by half) | 20% |
| 3 points | 31% |
| 4.6 points (the lead doesn't shrink) | 61% |
| 6 points | 83% |

**So it is more likely than not to end as "not confirmed", even if something real is there.** The case for running it is
that it is cheap, and it replaces a loose end with a number from new databases.

## Cost

| Step | Free T4 time |
| --- | --- |
| 1 | about 20 minutes |
| 3 | about 1.5 hours, nearly all of it writing SQL |

## Limits

- It uses up tune. After this, only Spider's dev set is unused, and it stays locked.
- It compares columns in queries that are known to have a mistake. Passing would not make it a working detector.
- The limits in the [write-up](WRITEUP.md#limits) apply here too: one small model, one public dataset, imperfect labels.

## Decided by Avanish on 2026-12-28

Each recommended option was approved.

- [x] **Run it at all.** Recommended: yes, given the cost. *Alternative: leave it as an untested lead in the write-up.*
- [x] **Bar.** Recommended: 3 points with the 95% interval above 0, the same as before. *Alternative: count only the
  lower side (one-sided 95%). A true 4.6 would then pass 72% of the time, but a true 0 would pass 5% of the time, and
  it is a looser rule than the main study's.*
- [x] **Step 1's three conditions,** including the layer 0 one. *Alternative: skip step 1's checks and go straight to
  tune. That saves little and could waste the only unused databases.*
- [x] **Labels.** Recommended: Claude judges all of them blind, and Avanish judges 20 at random without seeing Claude's
  answers. How often the two agree is reported. *Alternative: Claude only, as before.*
- [x] **Stopping rule.** One try, no extension, and the modelling ends either way.

## Result of step 1 (2027-01-01)

**Go on.** All three conditions hold, on the same 457 queries as before.

| Condition | Result |
| --- | --- |
| Gain over the free signals (87.6%) is at least 3 points | **+4.6** (1.5 to 7.2) |
| Larger than in each of 10 tries with right and wrong swapped | the best of them gained 0.4 |
| At least 3 points better than the free signals plus a layer 0 probe | **+5.0** (1.9 to 7.8) |

Layer 0 gained nothing (-0.4), so reading the name by itself doesn't explain the lead. The gain is the same number on the
same questions, so it is **repeated, not confirmed**. Five of the 93 databases help the most; without them it is 3.0 points.

Log: `runs/20270101_lead_step1`. Frozen probe: `configs/lead_probe.npz`.

**Settled before step 3 runs:** a query is judged by the frozen weights only, and nothing is trained on tune. Labels get
the same three verdicts as in the re-check (a clear mistake, gold is wrong or allows both, another reason). To tell wrong
queries from correct ones, a query's score is that of its most suspicious column.

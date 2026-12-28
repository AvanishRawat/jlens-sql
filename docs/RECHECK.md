# Pilot re-check

*Drafted by Claude and approved by Avanish on 2026-12-27, before the new checks had been run on any lens score. The
numbers below come from the generated SQL, the labels and the audit only.*

## Why

The pilot passed its go/no-go rule, but [the audit](../runs/20261227_pilot_audit/run.json) showed that passing
means little: a random lens reaches the 0.60 AUC bar 71% of the time on the 2B, and matching words with the
question beats the lens on both the AUC and the table check. The official verdict stays GO, reported with the
audit. This re-check decides whether the full study goes ahead as planned.

## What changes

The old check compared **different queries**, so column count and database size leaked in. Both new checks compare
**columns inside the same query**, where those are identical by design.

**Column habit.** Some columns always score high, for example because their names are short. So a column's score
here is its lens score minus its average score when the model reads other questions about the same database.
Rephrasings of the same question are left out, and at least 5 other questions are needed.

## The two checks

Both read one position: the token just before the SQL starts, so nothing has been written yet.

| | Check 1: does the lens see the mistake coming? (H1) | Check 2: can it say which column is wrong? |
| --- | --- | --- |
| Compares | The wrong column vs. the gold column it left out | The wrong column vs. the right ones in the same query |
| Success | The wrong column scores **higher** | The wrong column scores **lower** |
| Needs gold to use? | Yes, so it's evidence, not a warning | No, so a demo could use it |
| Chance | 50% | 50% |
| Word matching gets (2B, first 2,400 questions) | 28%, so it points the other way | **81%**, so it is hard to beat |
| Queries (2B, first 2,400 questions) | 177 | 274 |

Columns used only to join tables, or that only swap one side of a key for the other, are left out. A query with
several pairs counts once, as the average of its pairs. Check 1 is H1 as written in the design doc.

The two checks pull in opposite directions: a lens that simply shows the model's plan does well on check 1 and
badly on check 2. That is why they are judged separately.

## Bars

- **Check 1 passes** if the wrong column wins in at least **60%** of queries, and the lower end of the 95%
  interval is above 50%.
- **Check 2 passes** if lens and word matching together beat word matching alone by at least **3 points**, and
  the lower end of that difference's 95% interval is above 0. How to combine them is fixed in step 1.

Intervals resample whole databases, because questions about one database aren't independent.

**Reported, but not part of the decision:** a random lens and the model's own output on both checks; table
separation only where the question doesn't name the right table.

## Steps

1. **Choose on the old questions.** Run both checks on the saved scores of the first 2,400. Choose one setup per
   check (lens, layer, method, spelling), write it down and commit it. These results are exploratory.
2. **Confirm once on fresh questions.** 1,501 build questions are both unused and not a rephrasing of a used one
   (2,594 are unused in all). That should give about 110 queries for check 1 and 170 for check 2 on the 2B. The
   databases are the same 103 as before, so this confirms new questions, not new databases.
3. **Check the labels blind.** Before any fresh score is computed, Claude judges every fresh check-1 case with
   scores hidden. The main result uses all cases; the confirmed ones are reported next to it.

## Decision

| Check 1 | Check 2 | Then |
| --- | --- | --- |
| pass | pass | Full study as planned, with the warning score rebuilt on check 2 |
| pass | fail | Narrower study: how early the mistake is visible and whether it is causal, with no warning demo |
| fail | pass | Study built around the warning; H1 is reported as failed |
| fail | fail | Pivot to the trained probe |

## Limits

- About 110 cases is small. If the lens is truly right 65% of the time, check 1 should usually pass. At a true
  60%, it fails about half the time.
- In the blind check, 13 of 19 swap labels were clear column mistakes. The rest weaken any real signal.
- The checks were designed after seeing the pilot's result, so only step 2 counts as evidence.

## Cost

- Step 1: no GPU. It needs the score files on Avanish's Drive (up to about 2 GB).
- Step 2, 2B only: about 1.25 hours on a free T4 (writing about 1 hour, reading about 10 minutes, plus setup).
  Adding the 4B roughly doubles that.

## Decided by Avanish on 2026-12-27

- [x] **Models:** 2B only, because it makes about three times as many of these mistakes.
- [x] **Bars:** 60% for check 1 and 3 points for check 2.
- [x] **Decision table:** as above; one check passing is enough for a narrower study.

## Result (2026-12-28)

Computed once, on 1,501 fresh questions. **Both checks failed**, so by the table above the study pivots to the trained probe.

| Check | Result | 95% interval | Bar |
| --- | --- | --- | --- |
| 1: wrong column above the gold one | 50.8% of 101 queries | 40.6% to 61.1% | 60%, interval above 50% |
| 2: gain over word matching (82.8%) | +1.6 points on 170 queries | -0.6 to +4.2 | +3 points, interval above 0 |

In the blind label check, Claude (not a human) confirmed 93 of the 110 check 1 cases. On the confirmed ones that could be scored, check 1 is 51.0%. Logs: `runs/20261228T221201Z_recheck_confirm` and, for exploratory numbers, `runs/20261228_recheck_after`.

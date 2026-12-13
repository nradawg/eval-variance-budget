# eval-variance-budget

Work out where an eval's noise actually comes from, size the next run against it, and say so when the eval cannot answer the question.

```ts
import { analyzeEval, planRuns, compareSystems } from 'eval-variance-budget';

const report = analyzeEval(observations);   // [{ item, run, judge, score }, ...]

report.components;          // { item: 4.31, run: 0.98, judge: 0.21, itemJudge: 0.26, residual: 0.17 }
report.icc;                 // 0.72
report.designEffect;        // 3.9
report.understatementFactor // 1.98  the naive interval is half the width it should be
report.interval;            // [7.12, 7.94]
report.floors.infiniteItems // 0.29  the width no number of items will ever beat

planRuns({
  components: report.components,
  current: report.design,
  targetHalfWidth: 0.2,
  cost: { perItem: 4, perRun: 1, perJudgement: 0.3 },
  limits: { maxItems: 5000, maxRepeats: 10, maxJudges: 5 },
}).verdict;
// "A half width of 0.2 is not reachable at 120 items no matter how many repeats
//  or judges are added, because repeats cannot shrink item variance. ..."

compareSystems(runA, runB, { equivalenceMargin: 0.5 }).outcome;
// 'a_better' | 'b_better' | 'equivalent' | 'unstable'
```

## sqrt(n times k) is the wrong denominator

An eval with 100 items run 5 times produces 500 numbers, and every stats library will happily give you `sd / sqrt(500)`. That formula is for 500 independent observations. You have 100, measured five times each.

Repeats of the same item share whatever makes that item easy or hard, so the correct variance of the mean is

```
Var(ybar) = sigma2_item / n + sigma2_within / (n * k)
```

and the ratio of that to the independent formula is the design effect:

```
deff = 1 + (k - 1) * rho,    rho = sigma2_item / (sigma2_item + sigma2_within)
```

At k = 5 and rho = 0.8 that is `1 + 4 * 0.8 = 4.2`, so the naive interval is `sqrt(4.2) = 2.05` times too narrow. Not 5 percent off. Half.

The direction is what makes this expensive. `k` appears in the design effect with a positive sign, so **running the eval more times makes the naive interval narrower and the naive confidence higher while the real uncertainty barely moves**. The team that reruns a flaky eval five times to "get a tighter number" gets a tighter number. It is a worse number.

`report.designEffect` is that quantity, and it is exact: on a single judge design it equals `1 + (k - 1) * icc` to twelve decimal places, and there is a test that pins it.

## Where the noise comes from

Three sources behave differently and need to be told apart, because the fix for each is different.

```
score(item, run, judge) = mu + item + run(within item) + judge + item*judge + residual
```

Runs are **nested** inside items: run 3 of item A and run 3 of item B are two unrelated samples. Judges are **crossed** with items: `gpt-4o-grader` is the same grader everywhere it appears, and its leniency shifts every score it touches. Modelling either one the other way moves the standard error, in opposite directions.

On a balanced design the model is saturated, so plain expected mean squares recover every component without an iterative fit, and the variance of the mean collapses to something worth staring at:

```
Var(ybar) = (MS_item + MS_judge - MS_itemJudge) / (n * k * m)
```

The run and residual mean squares cancel out completely. Repeats do not appear in the numerator at all. Diminishing returns is not a claim this library makes about your eval, it is what falls out of the algebra.

Write the variance in full and the three axes separate cleanly:

```
Var(ybar) = item/n + run/(n*k) + judge/m + itemJudge/(n*m) + resid/(n*k*m)
```

Repeats only ever appear multiplied by `n`, so `k` can shrink the run and residual terms and nothing else. Items never appear in the judge term at all, so `n` cannot touch judge disagreement. Two hard floors follow:

- **`floors.infiniteRepeats`**: run the same items forever and you still have `item/n + judge/m + itemJudge/(n*m)`.
- **`floors.infiniteItems`**: add items forever and you still have `judge/m`.

`planRuns` searches for the cheapest `(n, k, m)` that reaches a target half width, and returns `feasible: false` with a sentence naming the binding floor when none exists. It also returns `repeatCurve`, the half width at each repeat count, and `diminishingAt`, the repeat count where the marginal gain drops under one percent. On a high-correlation eval that is usually 3 or 4, and the honest recommendation is more items rather than more runs.

## A single judge does not make judge variance zero

With one grader, `components.judge` is `null`, not `0`. The difference matters more than it looks.

Judge variance is the one term that does not shrink with items or repeats. If it is reported as zero because it was never measured, the planner concludes that any target is reachable given enough items, and the eval spends its whole budget on the axis that cannot fix its actual problem. So `planRuns` refuses outright when it is allowed to vary the judge count on components that have no judge variance in them:

> The plan is allowed to raise judges to 5, but the components carry no judge variance because the source design used one judge. Unmeasured judge disagreement is indistinguishable from no judge disagreement in the arithmetic, so the plan would report that one judge suffices no matter how badly the judges actually disagree. Either grade a pilot with two judges, or set limits.maxJudges to 1.

The same refusal applies to repeats when each item was run once.

## UNSTABLE is an outcome

A comparison that does not reach significance gets written up as "no difference between A and B". That sentence covers two states that call for opposite decisions:

- **equivalent**: the interval is inside the margin. Any real difference is too small to act on, so ship the cheaper system. This is a finding.
- **unstable**: the interval is wider than the margin. A difference worth acting on is entirely consistent with the data, and so is a dead tie. This is a measurement failure wearing the costume of a finding.

`compareSystems` requires an `equivalenceMargin` rather than defaulting one, because without it there is no boundary between those two and every inconclusive result would be reported as agreement. An `unstable` result carries `requiredHalfWidth` and `itemsToResolve`, so it points somewhere instead of shrugging.

`requiredHalfWidth` is not the margin. Resolution needs the interval entirely inside `[-margin, margin]` or entirely outside it, and which of the two depends on where the point estimate sits, so the target is the distance from the estimate to the margin. When the estimate lands on the margin, `itemsToResolve` is `null` and the reason says why: shrinking the interval keeps it split across the boundary at every sample size.

The comparison unit is the item. Both systems are collapsed to one number per item before anything is compared, which fixes two errors at once:

- Pooling all `n*k*m` raw observations into a two sample t test is the same clustering mistake as above. `result.naiveRatio` above 1 is how much the naive test overstated its confidence.
- When both systems ran on the same items, item difficulty is common to both and cancels in the difference. An unpaired test leaves it in the standard error and throws away most of the power the eval already paid for. `naiveRatio` below 1 is that error.

On paired clustered data both are usually present at once, pulling in opposite directions, which is why "the errors cancel" is not a defence. There are tests for each direction: one where the naive test declares equivalence on data this library calls unstable, and one where it misses a real difference this library calls decisive.

## From a JSONL export to a CI gate

Eval harnesses write a row per graded sample, and the columns are never called `item`, `run`, and `score`. `readObservations` takes JSONL or a JSON array and matches the usual names (`id` or `sample_id`, `epoch` or `trial`, `grader` or `scorer`, `value`), accepts booleans and the `C` / `I` / `P` letter grades Inspect writes, and numbers the repeats itself when the export has no run column. Anything it would have to guess at is a refusal that names the line.

```ts
import { readObservations, balanceObservations, analyzeEval } from 'eval-variance-budget';

const rows = readObservations(fs.readFileSync('results.jsonl', 'utf8'), { dropNullScores: true });
const trimmed = balanceObservations(rows);

trimmed.note;     // "Trimmed to 12 items by 2 runs by removing 11 surplus runs beyond the
                  //  first 2 per item. 11 of 35 rows were dropped and none were imputed."
trimmed.dropped;  // { items: [], incompleteRuns: 0, surplusRuns: 11, observations: 11 }
analyzeEval(trimmed.observations);
```

Real runs are not balanced. One generation times out, one grader returns nothing, and the refusal above is all `analyzeEval` has to say about it. `balanceObservations` is the way forward that does not involve a filter in a notebook: a run counts only if every judge graded it, each item keeps its first `k` complete runs, items with fewer are dropped, and nothing is ever filled in. It is opt in and it returns what it removed, because one lost run can cost a third of the data (it did in the example above) and that should be a number someone sees. When it drops whole items the note says the other thing that needs saying, which is that the items a system fails on are the hard ones and the mean of what is left is flattering.

The same path is a command, for the place this actually gets run:

```bash
npx eval-variance-budget analyze results.jsonl --trim

npx eval-variance-budget compare candidate.jsonl baseline.jsonl \
  --margin 0.05 --trim --fail-on unstable,b_better
```

Output is one JSON document on stdout. Exit code 0 means it ran, 1 means the comparison landed on an outcome listed in `--fail-on`, and 2 means the input was refused, with the refusal on stderr as `{ "error": { "code", "message" } }`. Keeping 1 and 2 apart is the point: "the candidate regressed" and "the export is broken" go to different people. Putting `unstable` in `--fail-on` is what stops a CI job from going green on an eval that could not have caught the regression. `examples/` holds two small Inspect style exports to try it on, and that pair comes back `unstable` with `itemsToResolve: 398` from 12 items, which is the usual first result.

The column flags are `--item-field`, `--run-field`, `--judge-field`, and `--score-field`. Paired comparison still needs the same items on both sides after trimming, and still refuses rather than intersecting them for you.

## What it refuses

The variance components come from closed form expected mean squares, which are only valid on a balanced design. Rather than run them on unbalanced data and hand back a number that looks fine, `parseDesign` refuses and names the cells:

- **Unbalanced runs or judges.** A judge that graded only some runs is confounded with the items it happened to see.
- **A duplicated `(item, run, judge)` cell.** Usually a doubled export or a reused run id. It reads as perfect agreement and pulls the residual towards zero.
- **NaN or infinite scores.** One NaN turns the whole report into NaN, and a NaN interval reads as "no evidence" when it means "broken input".
- **Mixed judge labelling.** Some rows naming a grader and some omitting it cannot be resolved without inventing a grader or merging two.
- **Fewer than two items.** Repeating one item a hundred times measures that item.
- **Scores outside a declared `scoreRange`.** Optional, and it catches the most common eval pipeline bug, which is one stage emitting 0 to 1 and another emitting 0 to 100.

Method of moments can return a negative variance component. This truncates at zero like everyone else, but records it in `components.clamped` and adds a note, because silently clamping is how a design the data does not support gets reported as a design with a very small residual.

## Known limitations

**Balanced designs only.** Unbalanced data needs REML, which is a different and much larger piece of software. If items have different repeat counts, `balanceObservations` trims to a common count and reports what it cut. Accept that trimming is itself a choice with consequences, and that a clustered standard error over the untrimmed rows would use data this throws away.

**Run ids are treated as nested, always.** If your run ids are genuinely crossed with items, meaning run 3 is the same sampling seed on every item, that shared structure is invisible here and its variance lands in the run term.

**Satterthwaite degrees of freedom are approximate.** The variance of the mean is a linear combination of mean squares with negative coefficients, and Satterthwaite is known to be rough in that case. It is used because the alternative is to pretend the variance of the mean is a single mean square. Expect the reported `df` to be small when the judge count is small, because three judges carry two degrees of freedom no matter how many items they grade.

**Judge variance from a handful of judges is very noisy.** With three or four graders the judge component is a random draw from a tiny sample and can easily be off by a factor of several. The floors computed from it inherit that. This is a real property of the design, not an implementation shortcut, and it is the reason `df` comes back in the tens rather than the thousands.

**`planRuns` uses the normal quantile, not a t.** The multiplier for a design that has not been run depends on degrees of freedom that depend on the design. Solving that fixed point would imply a precision about the future the components do not support. Realised intervals will be slightly wider than planned.

**Everything assumes the components hold at the new size.** `itemsToResolve` and the planner both extrapolate from the observed variance. Adding items from a different distribution changes the item variance, and that is the usual reason a plan misses.

## Test

```bash
npm install
npm test   # 145 tests: exact hand computed components, the design effect identity,
           # clamping, degenerate designs, planner refusals, UNSTABLE classification,
           # JSONL ingestion, trimming, and the CLI exit codes
```

The design effect identity, the headline `k = 5, rho = 0.8` case, and the two directions in which a naive two sample test fails are all pinned directly, with the naive number computed inside the test from the raw rows rather than taken from the library.

## License

MIT

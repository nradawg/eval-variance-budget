/**
 * Sizing the next run.
 *
 * WHY THIS IS NOT A ONE LINE SAMPLE SIZE FORMULA
 *
 * The textbook formula solves n = (z * sd / halfWidth)^2 for one number,
 * because it assumes one axis to spend on. An eval has three, and they buy
 * different things at different prices:
 *
 *   Var(ybar) = item/n + run/(n*k) + judge/m + itemJudge/(n*m) + resid/(n*k*m)
 *
 * Read the denominators. Repeats only ever appear multiplied by n, so k can
 * shrink the run and residual terms and nothing else. Items never appear in
 * the judge term at all, so n cannot touch judge variance. Two hard floors
 * follow, and they are the reason this module exists:
 *
 *   k -> infinity  leaves  item/n + judge/m + itemJudge/(n*m)
 *   n -> infinity  leaves  judge/m
 *
 * Once item variance dominates, extra repeats are close to worthless. The
 * curve is not gentle either. Going from one repeat to two removes half of a
 * term that may already be a tenth of the total, and the third repeat removes
 * a sixth of that tenth. A planner that reports "you need 12000 samples" and
 * lets the caller reach that by multiplying repeats is recommending an eval
 * that will never converge, at full price.
 */

import { EvalVarianceError } from './dataset.js';
import { meanVariance, tCritical, type VarianceComponents } from './variance.js';

export interface CostModel {
  /** Cost of sourcing, writing, or labelling one new item. Defaults to 0. */
  perItem?: number;
  /** Cost of generating one run of one item. */
  perRun: number;
  /** Cost of one judge grading one run. */
  perJudgement: number;
}

export interface PlanLimits {
  /** Largest item count worth considering. Defaults to 10000. */
  maxItems?: number;
  /** Largest repeat count worth considering. Defaults to 20. */
  maxRepeats?: number;
  /** Largest judge count worth considering. Defaults to the current judge count. */
  maxJudges?: number;
  /** Smallest item count worth considering. Defaults to 2. */
  minItems?: number;
}

export interface PlanRequest {
  components: VarianceComponents;
  current: { n: number; k: number; m: number };
  /** The half width the next run needs to achieve, on the score scale. */
  targetHalfWidth: number;
  /** Two sided coverage. Defaults to 0.95. */
  confidence?: number;
  cost: CostModel;
  limits?: PlanLimits;
}

export interface PlanDesign {
  n: number;
  k: number;
  m: number;
  cost: number;
  halfWidth: number;
}

export interface RepeatCurveRow {
  k: number;
  halfWidth: number;
  /** Reduction in half width relative to k - 1. Zero at k = 1. */
  gain: number;
  /** That reduction as a fraction of the half width at k - 1. */
  gainFraction: number;
  /** Distance still left to the k -> infinity floor, as a fraction of the current half width. */
  remainingToFloor: number;
}

export interface PlanResult {
  feasible: boolean;
  /** Cheapest design meeting the target, or null when none exists inside the limits. */
  recommendation: PlanDesign | null;
  /** Cheapest design meeting the target without adding items. Null when repeats and judges alone cannot get there. */
  withoutMoreItems: PlanDesign | null;
  /** Cheapest design meeting the target without adding repeats. */
  withoutMoreRepeats: PlanDesign | null;
  floors: { infiniteRepeats: number; infiniteItems: number };
  repeatCurve: readonly RepeatCurveRow[];
  /** Smallest k whose marginal gain is under one percent of the half width at that point. */
  diminishingAt: number | null;
  /** One paragraph a human can act on. */
  verdict: string;
}

function halfWidthOf(c: VarianceComponents, n: number, k: number, m: number, z: number): number {
  return z * Math.sqrt(meanVariance(c, n, k, m));
}

function costOf(cost: CostModel, n: number, k: number, m: number): number {
  return n * (cost.perItem ?? 0) + n * k * cost.perRun + n * k * m * cost.perJudgement;
}

function requireFinite(name: string, value: number, why: string): void {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new EvalVarianceError(
      'bad_cost',
      `${name} is ${String(value)}, which is not a finite non negative number. ${why} Pass a relative cost if the absolute one is unknown, for example 1 for a run and 0.1 for a judgement.`,
    );
  }
}

/**
 * Find the cheapest design that reaches a target half width.
 *
 * Refuses rather than guesses when the components the plan depends on were
 * never identified. Asking for four judges on the strength of a dataset with
 * one judge is asking for an extrapolation from zero information, and the
 * answer it would produce is always "one judge is enough", because unmeasured
 * judge variance reads as zero judge variance.
 */
export function planRuns(request: PlanRequest): PlanResult {
  const { components, current, cost } = request;
  const confidence = request.confidence ?? 0.95;
  const target = request.targetHalfWidth;

  if (typeof target !== 'number' || !Number.isFinite(target) || target <= 0) {
    throw new EvalVarianceError(
      'bad_target',
      `targetHalfWidth is ${String(target)}, and a plan needs a strictly positive width to aim at. A target of zero or below asks for an interval of no width, which no finite design provides. Pick the smallest difference the eval is meant to detect.`,
    );
  }
  if (!Number.isInteger(current.n) || !Number.isInteger(current.k) || !Number.isInteger(current.m) || current.n < 2 || current.k < 1 || current.m < 1) {
    throw new EvalVarianceError(
      'bad_current_design',
      `The current design { n: ${String(current.n)}, k: ${String(current.k)}, m: ${String(current.m)} } is not a whole design with at least two items, one run, and one judge. Pass the design the components were estimated from, which analyzeEval returns as report.design.`,
    );
  }
  requireFinite('cost.perRun', cost.perRun, 'A plan compares designs by price, so the price of a run has to be a number.');
  requireFinite('cost.perJudgement', cost.perJudgement, 'A plan compares designs by price, so the price of a grading has to be a number.');
  if (cost.perItem !== undefined) {
    requireFinite('cost.perItem', cost.perItem, 'Items are usually the expensive axis, and leaving their price out makes adding items look free.');
  }

  const limits = request.limits ?? {};
  const maxItems = limits.maxItems ?? 10000;
  const maxRepeats = limits.maxRepeats ?? 20;
  const maxJudges = limits.maxJudges ?? current.m;
  const minItems = limits.minItems ?? 2;

  if (maxRepeats > current.k && components.run === null) {
    throw new EvalVarianceError(
      'run_variance_unidentified',
      `The plan is allowed to raise repeats to ${maxRepeats}, but the components carry no run variance because the source design ran each item once. There is no evidence in that data about how much a second run would move a score, and assuming it is zero would make every extra repeat look like a free win. Either run a pilot with two repeats per item, or set limits.maxRepeats to ${current.k}.`,
    );
  }
  if (maxJudges > current.m && components.judge === null) {
    throw new EvalVarianceError(
      'judge_variance_unidentified',
      `The plan is allowed to raise judges to ${maxJudges}, but the components carry no judge variance because the source design used one judge. Unmeasured judge disagreement is indistinguishable from no judge disagreement in the arithmetic, so the plan would report that one judge suffices no matter how badly the judges actually disagree. Either grade a pilot with two judges, or set limits.maxJudges to ${current.m}.`,
    );
  }
  if (maxItems < minItems || maxRepeats < 1 || maxJudges < 1) {
    throw new EvalVarianceError(
      'bad_limits',
      `The limits { maxItems: ${maxItems}, maxRepeats: ${maxRepeats}, maxJudges: ${maxJudges}, minItems: ${minItems} } describe an empty search space, so there is nothing to choose between. Widen them.`,
    );
  }

  // Planning uses the normal quantile deliberately. The t multiplier for a
  // design that has not been run yet depends on degrees of freedom that
  // depend on the design, and solving that fixed point would imply a
  // precision about the future that the components do not support. The
  // realised interval will be slightly wider than planned, which is the
  // direction an honest planner should err in.
  const z = tCritical(confidence, 1e7);
  const targetVariance = (target / z) * (target / z);

  const search = (nLo: number, nHi: number, kLo: number, kHi: number, mLo: number, mHi: number): PlanDesign | null => {
    let best: PlanDesign | null = null;
    for (let k = kLo; k <= kHi; k++) {
      for (let m = mLo; m <= mHi; m++) {
        // Every term except judge/m carries a 1/n, so for fixed k and m the
        // minimum item count has a closed form and the grid stays small.
        const headroom = targetVariance - (components.judge ?? 0) / m;
        if (headroom <= 0) continue;
        const perItem =
          components.item + (components.run ?? 0) / k + (components.itemJudge ?? 0) / m + (components.residual ?? 0) / (k * m);
        const needed = perItem === 0 ? nLo : Math.ceil(perItem / headroom);
        const n = Math.max(nLo, needed);
        if (n > nHi) continue;
        const candidate: PlanDesign = { n, k, m, cost: costOf(cost, n, k, m), halfWidth: halfWidthOf(components, n, k, m, z) };
        if (best === null || candidate.cost < best.cost) best = candidate;
      }
    }
    return best;
  };

  const recommendation = search(minItems, maxItems, 1, maxRepeats, 1, maxJudges);
  const withoutMoreItems = search(minItems, current.n, 1, maxRepeats, 1, maxJudges);
  const withoutMoreRepeats = search(minItems, maxItems, 1, current.k, 1, maxJudges);

  const repeatFloor = z * Math.sqrt(components.item / current.n + (components.judge ?? 0) / current.m + (components.itemJudge ?? 0) / (current.n * current.m));
  const itemFloor = z * Math.sqrt((components.judge ?? 0) / current.m);

  const repeatCurve: RepeatCurveRow[] = [];
  let diminishingAt: number | null = null;
  const curveMax = Math.max(maxRepeats, current.k, 8);
  let previous = 0;
  for (let k = 1; k <= curveMax; k++) {
    const halfWidth = halfWidthOf(components, current.n, k, current.m, z);
    const gain = k === 1 ? 0 : previous - halfWidth;
    const gainFraction = k === 1 || previous === 0 ? 0 : gain / previous;
    repeatCurve.push({
      k,
      halfWidth,
      gain,
      gainFraction,
      remainingToFloor: halfWidth === 0 ? 0 : (halfWidth - repeatFloor) / halfWidth,
    });
    if (k > 1 && diminishingAt === null && gainFraction < 0.01) diminishingAt = k;
    previous = halfWidth;
  }

  const feasible = recommendation !== null;
  let verdict: string;
  if (!feasible) {
    // The floor that blocks the search is the one at the most judges the
    // limits allow, not the one at the current judge count. Reporting the
    // current floor here would send the caller off to buy judges they were
    // already permitted to buy.
    const bestJudgeFloor = z * Math.sqrt((components.judge ?? 0) / maxJudges);
    verdict =
      bestJudgeFloor >= target
        ? `No design inside the limits reaches a half width of ${target}. Judge variance alone puts a floor of ${bestJudgeFloor.toFixed(4)} on the half width even at the ${maxJudges} judge${maxJudges === 1 ? '' : 's'} the limits allow, and that floor does not move when items or repeats are added. Raise limits.maxJudges, use graders that agree with each other more often, or accept a wider target.`
        : `No design inside the limits reaches a half width of ${target}. The binding constraint is the item budget: at most ${maxItems} items were allowed, and item variance is what a half width of this size is asking to average away. Raise limits.maxItems or accept a wider target.`;
  } else if (withoutMoreItems === null) {
    verdict = `A half width of ${target} is not reachable at ${current.n} items no matter how many repeats or judges are added, because repeats cannot shrink item variance. The floor at this item count is ${repeatFloor.toFixed(4)}. The cheapest design that does reach the target uses ${recommendation.n} items, ${recommendation.k} repeat${recommendation.k === 1 ? '' : 's'}, and ${recommendation.m} judge${recommendation.m === 1 ? '' : 's'}, at a cost of ${recommendation.cost}.`;
  } else if (withoutMoreItems.cost <= recommendation.cost * 1.0000001) {
    verdict = `A half width of ${target} is reachable without new items, using ${withoutMoreItems.k} repeat${withoutMoreItems.k === 1 ? '' : 's'} and ${withoutMoreItems.m} judge${withoutMoreItems.m === 1 ? '' : 's'} over ${withoutMoreItems.n} items at a cost of ${withoutMoreItems.cost}. That is the cheapest design available, so repeating the existing items is the right call here.`;
  } else {
    const saving = withoutMoreItems.cost - recommendation.cost;
    verdict = `A half width of ${target} is reachable both ways, but adding items is cheaper. Repeats alone cost ${withoutMoreItems.cost}, while ${recommendation.n} items with ${recommendation.k} repeat${recommendation.k === 1 ? '' : 's'} and ${recommendation.m} judge${recommendation.m === 1 ? '' : 's'} cost ${recommendation.cost}, a saving of ${saving}. Extra repeats are being spent on the run variance term, which is already small next to item variance.`;
  }

  return {
    feasible,
    recommendation,
    withoutMoreItems,
    withoutMoreRepeats,
    floors: { infiniteRepeats: repeatFloor, infiniteItems: itemFloor },
    repeatCurve,
    diminishingAt,
    verdict,
  };
}

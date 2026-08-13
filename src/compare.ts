/**
 * Comparing two systems, and reporting UNSTABLE when the eval cannot answer.
 *
 * THE THIRD OUTCOME
 *
 * A comparison that fails to reach significance is almost always written up
 * as "no difference between A and B". That sentence conflates two states
 * that call for opposite decisions:
 *
 *   equivalent  the interval is inside the margin, so any real difference is
 *               too small to act on and the cheaper system wins
 *   unstable    the interval is wider than the margin, so a difference worth
 *               acting on is entirely consistent with the data and so is no
 *               difference at all
 *
 * The first is a result. The second is a measurement failure wearing the
 * costume of a result, and the only honest response is to say the eval is not
 * precise enough yet and how many items it would take to fix that. This
 * module never returns "not significant" on its own, which is why an
 * equivalence margin is required rather than optional.
 *
 * THE UNIT OF COMPARISON IS THE ITEM
 *
 * Both systems are collapsed to one number per item before anything is
 * compared. Running a two sample t test over all n*k*m raw observations is
 * the same clustering mistake the variance decomposition exists to catch,
 * and it is made worse here by a second error pulling the other way: when
 * both systems ran on the same items, item difficulty is common to both and
 * cancels in the difference. An unpaired test on paired data leaves that
 * shared difficulty in the standard error and throws away most of the power
 * the eval already paid for.
 */

import { EvalVarianceError, itemMeans, parseDesign, type Observation, type ParseOptions } from './dataset.js';
import { tCritical } from './variance.js';

export type CompareOutcome = 'a_better' | 'b_better' | 'equivalent' | 'unstable';

export interface CompareOptions extends ParseOptions {
  /**
   * The smallest difference in mean score that would change a decision.
   * Required, because without it there is no way to tell a real answer from
   * an interval too wide to mean anything.
   */
  equivalenceMargin: number;
  /** Two sided coverage. Defaults to 0.95. */
  confidence?: number;
  /**
   * 'item' pairs the systems on shared item ids and requires the item sets to
   * match exactly. 'none' treats them as independent samples. Defaults to
   * 'item'.
   */
  pairing?: 'item' | 'none';
}

export interface CompareResult {
  outcome: CompareOutcome;
  /** Mean of A minus mean of B. */
  difference: number;
  interval: [number, number];
  halfWidth: number;
  standardError: number;
  df: number;
  confidence: number;
  equivalenceMargin: number;
  pairing: 'item' | 'none';
  /** Items behind the comparison. Pairs when paired, items in A and B when not. */
  units: number;
  /** The interval a two sample t test over every raw observation would have produced. */
  naiveInterval: [number, number];
  naiveHalfWidth: number;
  /**
   * halfWidth / naiveHalfWidth. Above one means the naive test was
   * overconfident because it ignored clustering. Below one means it was
   * underconfident because it ignored pairing and left shared item
   * difficulty in the standard error. Both are errors, and on paired
   * clustered data both are usually present at once.
   */
  naiveRatio: number;
  /** Half width that would move this comparison out of 'unstable'. Null when it is not unstable. */
  requiredHalfWidth: number | null;
  /** Items needed to reach that half width, per group when unpaired. Null when unreachable or not needed. */
  itemsToResolve: number | null;
  reason: string;
}

function mean(values: readonly number[]): number {
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
}

function sampleVariance(values: readonly number[]): number {
  if (values.length < 2) return 0;
  const mu = mean(values);
  let sum = 0;
  for (const v of values) sum += (v - mu) * (v - mu);
  return sum / (values.length - 1);
}

/**
 * Compare two systems and classify the result, including the case where the
 * eval is too imprecise to classify anything.
 */
export function compareSystems(
  a: readonly Observation[],
  b: readonly Observation[],
  options: CompareOptions,
): CompareResult {
  const margin = options?.equivalenceMargin;
  if (typeof margin !== 'number' || !Number.isFinite(margin) || margin <= 0) {
    throw new EvalVarianceError(
      'bad_equivalence_margin',
      `equivalenceMargin is ${String(margin)}, and it must be a positive number on the same scale as the scores. Without a margin there is no boundary between "the systems are close enough" and "this eval cannot tell", so every inconclusive comparison would be reported as agreement. Set it to the smallest score difference that would change what you ship.`,
    );
  }
  const confidence = options.confidence ?? 0.95;
  const pairing = options.pairing ?? 'item';
  if (pairing !== 'item' && pairing !== 'none') {
    throw new EvalVarianceError(
      'bad_pairing',
      `pairing is ${JSON.stringify(pairing)}, but the only supported values are 'item' and 'none'. Use 'item' when both systems ran the same eval set, which is the usual case and the more powerful one.`,
    );
  }

  const designA = parseDesign(a, options);
  const designB = parseDesign(b, options);
  const meansA = itemMeans(designA);
  const meansB = itemMeans(designB);

  let difference: number;
  let standardError: number;
  let df: number;
  let units: number;
  let spread: number;

  if (pairing === 'item') {
    const setB = new Map(designB.items.map((item, index) => [item, index]));
    const missingFromB = designA.items.filter((item) => !setB.has(item));
    const missingFromA = designB.items.filter((item) => !designA.items.includes(item));
    if (missingFromB.length > 0 || missingFromA.length > 0) {
      const parts: string[] = [];
      if (missingFromB.length > 0) parts.push(`${missingFromB.length} item(s) only in A (${missingFromB.slice(0, 5).map((s) => JSON.stringify(s)).join(', ')})`);
      if (missingFromA.length > 0) parts.push(`${missingFromA.length} item(s) only in B (${missingFromA.slice(0, 5).map((s) => JSON.stringify(s)).join(', ')})`);
      throw new EvalVarianceError(
        'item_sets_differ',
        `A paired comparison needs both systems scored on exactly the same items, but ${parts.join(' and ')}. Silently intersecting the sets would change the estimand without saying so, because the items that dropped out are usually the ones a system crashed on, and dropping those flatters whichever system crashed. Restrict both datasets to the shared items yourself, or pass pairing: 'none' to accept the loss of power.`,
      );
    }

    const differences = designA.items.map((item, index) => (meansA[index] as number) - (meansB[setB.get(item) as number] as number));
    units = differences.length;
    difference = mean(differences);
    // Item difficulty is common to both systems and cancels inside every
    // element of `differences`, so this variance is genuinely smaller than
    // either system's own item variance. That is the entire point of pairing
    // and it is why the paired interval is usually far tighter than a
    // correctly clustered unpaired one on the same data.
    spread = sampleVariance(differences);
    standardError = Math.sqrt(spread / units);
    df = units - 1;
  } else {
    const nA = meansA.length;
    const nB = meansB.length;
    difference = mean(meansA) - mean(meansB);
    const vA = sampleVariance(meansA) / nA;
    const vB = sampleVariance(meansB) / nB;
    standardError = Math.sqrt(vA + vB);
    // Welch, on item level means rather than on raw observations. The unit
    // is what makes this correct; the Welch correction only handles the two
    // systems having different item level spreads.
    const denominator = (vA * vA) / Math.max(1, nA - 1) + (vB * vB) / Math.max(1, nB - 1);
    df = denominator > 0 ? Math.max(1, ((vA + vB) * (vA + vB)) / denominator) : Math.max(1, nA + nB - 2);
    units = nA + nB;
    spread = (sampleVariance(meansA) + sampleVariance(meansB)) / 2;
  }

  const t = tCritical(confidence, df);
  const halfWidth = t * standardError;
  const interval: [number, number] = [difference - halfWidth, difference + halfWidth];

  // The comparison a person actually runs: pool every graded observation on
  // each side and hand them to a two sample t test. Welch is used rather than
  // the equal variance version so that the gap below cannot be blamed on
  // heteroscedasticity. What is left is entirely the clustering.
  const rawA = Array.from(designA.scores);
  const rawB = Array.from(designB.scores);
  const nvA = sampleVariance(rawA) / rawA.length;
  const nvB = sampleVariance(rawB) / rawB.length;
  const naiveSe = Math.sqrt(nvA + nvB);
  const naiveDenominator = (nvA * nvA) / Math.max(1, rawA.length - 1) + (nvB * nvB) / Math.max(1, rawB.length - 1);
  const naiveDf = naiveDenominator > 0 ? Math.max(1, ((nvA + nvB) * (nvA + nvB)) / naiveDenominator) : Math.max(1, rawA.length + rawB.length - 2);
  const naiveDifference = mean(rawA) - mean(rawB);
  const naiveHalfWidth = tCritical(confidence, naiveDf) * naiveSe;

  let outcome: CompareOutcome;
  let reason: string;
  if (interval[0] > margin) {
    outcome = 'a_better';
    reason = `The whole interval sits above the margin of ${margin}, so A beats B by more than the amount that was declared worth acting on.`;
  } else if (interval[1] < -margin) {
    outcome = 'b_better';
    reason = `The whole interval sits below minus the margin of ${margin}, so B beats A by more than the amount that was declared worth acting on.`;
  } else if (interval[0] >= -margin && interval[1] <= margin) {
    outcome = 'equivalent';
    reason = `The whole interval lies inside plus or minus ${margin}, so whatever difference exists is smaller than the amount that was declared worth acting on. This is a positive finding, not a failure to find one.`;
  } else {
    outcome = 'unstable';
    const straddlesZero = interval[0] <= 0 && interval[1] >= 0;
    reason = straddlesZero
      ? `The interval [${interval[0].toFixed(4)}, ${interval[1].toFixed(4)}] contains zero and also extends past the margin of ${margin}, so this eval is consistent with the two systems being identical and with one of them being better by an amount that matters. That is not a tie, it is an eval that cannot answer the question at this size.`
      : `The interval [${interval[0].toFixed(4)}, ${interval[1].toFixed(4)}] excludes zero, so the direction is established, but it crosses the margin of ${margin} and so leaves the size of the difference undetermined between "not worth acting on" and "worth acting on".`;
  }

  let requiredHalfWidth: number | null = null;
  let itemsToResolve: number | null = null;
  if (outcome === 'unstable') {
    // Resolution needs the interval to land entirely inside the margin or
    // entirely outside it. Which of the two depends on where the point
    // estimate is, and the naive answer of "shrink below the margin" is only
    // correct when the estimate is at zero.
    const distance = Math.abs(Math.abs(difference) - margin);
    // A comparison balanced on its own margin never resolves, and the test
    // for that has to be relative rather than an exact zero. Subtracting two
    // sums of floats leaves a residue near 1e-16, and taking that residue at
    // face value would answer "keep collecting, ten million items is not
    // enough" to a question that has no answer at any size.
    const balanced = distance <= 1e-12 * Math.max(1, Math.abs(margin), Math.abs(difference));
    if (!balanced) {
      requiredHalfWidth = distance;
      const perUnit = pairing === 'item' ? spread : spread * 2;
      const baseUnits = pairing === 'item' ? units : units / 2;
      // The half width falls monotonically in the item count, so this is a
      // bisection rather than a scan. A scan is the obvious implementation
      // and it is unusable: the answer is routinely in the tens of
      // thousands, and every step costs a t quantile.
      const width = (candidate: number): number =>
        tCritical(confidence, Math.max(1, candidate - 1)) * Math.sqrt(perUnit / candidate);
      const cap = 1e7;
      if (width(cap) > requiredHalfWidth) {
        itemsToResolve = null;
      } else {
        let lo = 2;
        let hi = cap;
        while (lo < hi) {
          const mid = Math.floor((lo + hi) / 2);
          if (width(mid) <= requiredHalfWidth) hi = mid;
          else lo = mid + 1;
        }
        itemsToResolve = lo;
      }
      if (itemsToResolve !== null && itemsToResolve <= baseUnits) itemsToResolve = Math.ceil(baseUnits) + 1;
      reason += ` Resolving it needs a half width of ${requiredHalfWidth.toFixed(4)}${itemsToResolve === null ? ', which ten million items would still not reach at the observed spread.' : `, which the observed spread reaches at about ${itemsToResolve} items.`}`;
    } else {
      requiredHalfWidth = 0;
      reason +=
        ' The point estimate sits on the margin, so no amount of data resolves it: shrink the interval and it stays split across the boundary. Choose a margin the eval is not balanced on.';
    }
  }

  return {
    outcome,
    difference,
    interval,
    halfWidth,
    standardError,
    df,
    confidence,
    equivalenceMargin: margin,
    pairing,
    units,
    naiveInterval: [naiveDifference - naiveHalfWidth, naiveDifference + naiveHalfWidth],
    naiveHalfWidth,
    naiveRatio: naiveHalfWidth === 0 ? 1 : halfWidth / naiveHalfWidth,
    requiredHalfWidth,
    itemsToResolve,
    reason,
  };
}

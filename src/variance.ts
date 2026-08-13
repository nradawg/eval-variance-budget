/**
 * Variance decomposition and the honest interval.
 *
 * THE BUG THIS FILE EXISTS TO PREVENT
 *
 * An eval with n items run k times produces n*k numbers, and the obvious
 * standard error is sd / sqrt(n*k). That formula assumes the n*k
 * observations are independent. They are not. Five repeats of the same item
 * are five measurements of one thing, and they share whatever makes that
 * item easy or hard. The correct variance of the mean is
 *
 *     Var(ybar) = sigma2_item / n + sigma2_within / (n*k)
 *
 * and the ratio of that to the independent formula is the design effect
 *
 *     deff = 1 + (k - 1) * rho,   rho = sigma2_item / (sigma2_item + sigma2_within)
 *
 * so the naive interval is too narrow by sqrt(deff). At k = 5 and rho = 0.8
 * that is sqrt(1 + 4 * 0.8) = 2.05, meaning the reported interval is under
 * half the width it should be. The cruel part is the direction: adding
 * repeats raises k, which raises the design effect, so running the eval more
 * times makes the naive interval narrower and the naive confidence higher
 * while the real uncertainty barely moves.
 *
 * THE MODEL
 *
 * score(i, r, j) = mu + item(i) + run(r within i) + judge(j)
 *                     + itemJudge(i, j) + residual
 *
 * with every effect random. On a balanced n by k by m design the model is
 * saturated, which is why plain expected mean squares recover every
 * component without an iterative fit:
 *
 *   E[MS_item]      = sigma2_e + k*sigma2_ij + m*sigma2_run + k*m*sigma2_item
 *   E[MS_run]       = sigma2_e + m*sigma2_run
 *   E[MS_judge]     = sigma2_e + k*sigma2_ij + n*k*sigma2_judge
 *   E[MS_itemJudge] = sigma2_e + k*sigma2_ij
 *   E[MS_residual]  = sigma2_e
 *
 * Var(ybar) then collapses to (MS_item + MS_judge - MS_itemJudge) / (n*k*m),
 * which is worth staring at: the run and residual mean squares cancel out
 * entirely. Repeats do not appear in the numerator at all. That is the
 * diminishing returns result falling out of the algebra rather than being
 * asserted.
 */

import { cell, EvalVarianceError, type Design, type Observation, type ParseOptions, parseDesign } from './dataset.js';

/**
 * Variance components on the squared units of the score.
 *
 * A null component is not zero. It means the design cannot identify it, and
 * the difference matters: a single judge makes judge variance invisible, not
 * absent, and reporting it as zero is exactly how an eval ends up claiming a
 * precision that only one particular grader would agree with.
 */
export interface VarianceComponents {
  /** Between item variance. Differences in task difficulty. Does not shrink with more repeats. */
  item: number;
  /** Within item, between run variance. System nondeterminism. Null when k is 1. */
  run: number | null;
  /** Between judge variance. One grader being systematically harsher than another. Null when m is 1. */
  judge: number | null;
  /** Item by judge interaction. Graders disagreeing about which items are good. Null when m is 1. */
  itemJudge: number | null;
  /** Everything left over. Null when k or m is 1, because there is then nothing left to separate. */
  residual: number | null;
  /** Sum of the identified components. The variance of a single observation. */
  total: number;
  /** Components whose method of moments estimate came out negative and were truncated at zero. */
  clamped: readonly string[];
  /** Plain sentences about what this design cannot see. */
  notes: readonly string[];
}

export interface AnalyzeOptions extends ParseOptions {
  /** Two sided coverage for the reported interval. Defaults to 0.95. */
  confidence?: number;
}

export interface StabilityReport {
  design: { n: number; k: number; m: number; observations: number };
  /** Mean score over every observation. */
  mean: number;
  components: VarianceComponents;
  /** Fraction of single observation variance that is shared by every observation of the same item. */
  icc: number;
  /** Var(ybar) under the clustered model. */
  variance: number;
  /** Var(ybar) under the assumption that all observations are independent. */
  naiveVariance: number;
  /** variance / naiveVariance. */
  designEffect: number;
  /** sqrt(designEffect). How many times too narrow the naive interval is. */
  understatementFactor: number;
  /** Independent observations the design is actually worth. */
  effectiveSampleSize: number;
  standardError: number;
  naiveStandardError: number;
  /** Satterthwaite degrees of freedom for the reported interval. */
  df: number;
  confidence: number;
  interval: [number, number];
  halfWidth: number;
  /** The half width the independence assumption would have produced. */
  naiveHalfWidth: number;
  floors: PrecisionFloors;
}

/**
 * The precision this design can never beat, no matter how much is spent on
 * the axis in question. These are the numbers that turn "run it again" into
 * a decision rather than a reflex.
 */
export interface PrecisionFloors {
  /** Half width as k goes to infinity with n and m held at their current values. */
  infiniteRepeats: number;
  /**
   * Half width as n goes to infinity with m held at its current value. Only
   * judge variance survives. Null when the design has one judge, because the
   * floor is then real but unmeasured rather than zero.
   */
  infiniteItems: number | null;
  /** Fraction of the current half width that infinitely many repeats would remove. */
  repeatsCanRemove: number;
  note: string;
}

const TERMS = ['item', 'run', 'judge', 'itemJudge', 'residual'] as const;
type Term = (typeof TERMS)[number];

interface Anova {
  ms: Partial<Record<Term, number>>;
  df: Partial<Record<Term, number>>;
}

/**
 * Sums of squares for the balanced crossed and nested design.
 *
 * The three degenerate designs (k = 1, m = 1, or both) are not special
 * cased here. Their terms simply carry zero degrees of freedom and drop out,
 * and the remaining formulas stay correct because the missing variation is
 * absorbed by the finest surviving term.
 */
function anova(design: Design): Anova {
  const { n, k, m, grandMean: g } = design;

  const itemMean = new Float64Array(n);
  const judgeMean = new Float64Array(m);
  const runMean = new Float64Array(n * k);
  const itemJudgeMean = new Float64Array(n * m);
  let ssTotal = 0;

  for (let i = 0; i < n; i++) {
    for (let r = 0; r < k; r++) {
      for (let j = 0; j < m; j++) {
        const y = cell(design, i, r, j);
        itemMean[i] = (itemMean[i] as number) + y;
        judgeMean[j] = (judgeMean[j] as number) + y;
        runMean[i * k + r] = (runMean[i * k + r] as number) + y;
        itemJudgeMean[i * m + j] = (itemJudgeMean[i * m + j] as number) + y;
        ssTotal += (y - g) * (y - g);
      }
    }
  }
  for (let i = 0; i < n; i++) itemMean[i] = (itemMean[i] as number) / (k * m);
  for (let j = 0; j < m; j++) judgeMean[j] = (judgeMean[j] as number) / (n * k);
  for (let x = 0; x < n * k; x++) runMean[x] = (runMean[x] as number) / m;
  for (let x = 0; x < n * m; x++) itemJudgeMean[x] = (itemJudgeMean[x] as number) / k;

  let ssItem = 0;
  for (let i = 0; i < n; i++) {
    const d = (itemMean[i] as number) - g;
    ssItem += d * d;
  }
  ssItem *= k * m;

  let ssRun = 0;
  for (let i = 0; i < n; i++) {
    for (let r = 0; r < k; r++) {
      const d = (runMean[i * k + r] as number) - (itemMean[i] as number);
      ssRun += d * d;
    }
  }
  ssRun *= m;

  let ssJudge = 0;
  for (let j = 0; j < m; j++) {
    const d = (judgeMean[j] as number) - g;
    ssJudge += d * d;
  }
  ssJudge *= n * k;

  let ssItemJudge = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      const d = (itemJudgeMean[i * m + j] as number) - (itemMean[i] as number) - (judgeMean[j] as number) + g;
      ssItemJudge += d * d;
    }
  }
  ssItemJudge *= k;

  // The residual is taken as the remainder rather than accumulated directly.
  // The five terms are orthogonal on a balanced design so the two agree in
  // exact arithmetic, and the remainder is the form that stays consistent
  // with ssTotal under floating point. The clamp only catches rounding dust.
  const ssResidual = Math.max(0, ssTotal - ssItem - ssRun - ssJudge - ssItemJudge);

  const dfAll: Record<Term, number> = {
    item: n - 1,
    run: n * (k - 1),
    judge: m - 1,
    itemJudge: (n - 1) * (m - 1),
    residual: n * (k - 1) * (m - 1),
  };
  const ssAll: Record<Term, number> = {
    item: ssItem,
    run: ssRun,
    judge: ssJudge,
    itemJudge: ssItemJudge,
    residual: ssResidual,
  };

  const ms: Partial<Record<Term, number>> = {};
  const df: Partial<Record<Term, number>> = {};
  for (const term of TERMS) {
    if (dfAll[term] > 0) {
      ms[term] = ssAll[term] / dfAll[term];
      df[term] = dfAll[term];
    }
  }
  return { ms, df };
}

/** Each identified component expressed as a linear combination of mean squares. */
type Combination = Partial<Record<Term, number>>;

interface Solved {
  components: VarianceComponents;
  /** Contribution of each component to Var(ybar), as mean square coefficients. */
  contributions: Partial<Record<keyof VarianceComponents, Combination>>;
}

function combine(ms: Partial<Record<Term, number>>, c: Combination): number {
  let sum = 0;
  for (const term of TERMS) {
    const coef = c[term];
    if (coef !== undefined) sum += coef * (ms[term] as number);
  }
  return sum;
}

/**
 * Solve the expected mean squares for the variance components.
 *
 * Method of moments can return a negative variance. The universal practice
 * is to truncate it at zero, and this does that, but it also records which
 * components were truncated. Silently clamping is how a design that the data
 * does not support gets reported as a design with a very small residual.
 */
function solve(design: Design, a: Anova): Solved {
  const { n, k, m } = design;
  const { ms } = a;
  const hasRun = k > 1;
  const hasJudge = m > 1;
  const hasResidual = k > 1 && m > 1;

  const raw: Record<'item' | 'run' | 'judge' | 'itemJudge' | 'residual', number | null> = {
    item: 0,
    run: null,
    judge: null,
    itemJudge: null,
    residual: null,
  };
  const contributions: Partial<Record<keyof VarianceComponents, Combination>> = {};

  if (hasRun && hasJudge) {
    raw.residual = combine(ms, { residual: 1 });
    raw.itemJudge = combine(ms, { itemJudge: 1 / k, residual: -1 / k });
    raw.run = combine(ms, { run: 1 / m, residual: -1 / m });
    raw.judge = combine(ms, { judge: 1 / (n * k), itemJudge: -1 / (n * k) });
    raw.item = combine(ms, { item: 1 / (k * m), itemJudge: -1 / (k * m), run: -1 / (k * m), residual: 1 / (k * m) });
    const d = n * k * m;
    contributions.item = { item: 1 / d, itemJudge: -1 / d, run: -1 / d, residual: 1 / d };
    contributions.run = { run: 1 / d, residual: -1 / d };
    contributions.judge = { judge: 1 / d, itemJudge: -1 / d };
    contributions.itemJudge = { itemJudge: 1 / d, residual: -1 / d };
    contributions.residual = { residual: 1 / d };
  } else if (hasRun) {
    // One judge. Run within item is the finest term, so it is simultaneously
    // the run variance and the residual, and they cannot be told apart.
    raw.run = combine(ms, { run: 1 });
    raw.item = combine(ms, { item: 1 / k, run: -1 / k });
    contributions.item = { item: 1 / (n * k), run: -1 / (n * k) };
    contributions.run = { run: 1 / (n * k) };
  } else if (hasJudge) {
    // One run. The item by judge term is the finest term available.
    raw.itemJudge = combine(ms, { itemJudge: 1 });
    raw.judge = combine(ms, { judge: 1 / n, itemJudge: -1 / n });
    raw.item = combine(ms, { item: 1 / m, itemJudge: -1 / m });
    contributions.item = { item: 1 / (n * m), itemJudge: -1 / (n * m) };
    contributions.judge = { judge: 1 / (n * m), itemJudge: -1 / (n * m) };
    contributions.itemJudge = { itemJudge: 1 / (n * m) };
  } else {
    raw.item = combine(ms, { item: 1 });
    contributions.item = { item: 1 / n };
  }

  const clamped: string[] = [];
  const clamp = (name: string, value: number | null): number | null => {
    if (value === null) return null;
    if (value < 0) {
      clamped.push(name);
      return 0;
    }
    return value;
  };

  const item = clamp('item', raw.item) as number;
  const run = clamp('run', raw.run);
  const judge = clamp('judge', raw.judge);
  const itemJudge = clamp('itemJudge', raw.itemJudge);
  const residual = clamp('residual', raw.residual);

  // A clamped component contributes nothing, so its mean square coefficients
  // are dropped rather than kept at their negative value. Keeping them would
  // let the Satterthwaite denominator count degrees of freedom for variation
  // the report has already decided to treat as absent.
  for (const key of ['item', 'run', 'judge', 'itemJudge', 'residual'] as const) {
    const value = { item, run, judge, itemJudge, residual }[key];
    if (value === null || value === 0) delete contributions[key];
  }

  const notes: string[] = [];
  if (!hasRun) {
    notes.push(
      'Each item was run once, so system nondeterminism cannot be separated from item difficulty and it is folded into the item variance. The reported interval is therefore an interval for this particular set of generations.',
    );
  }
  if (!hasJudge) {
    notes.push(
      design.judgesDeclared
        ? 'Only one judge id appears, so judge variance is unmeasured rather than zero. Every number here is conditional on that judge, and a second judge could move the mean by more than the whole interval.'
        : 'No judge ids were supplied, so a single grader was assumed and judge variance is unmeasured rather than zero. Label the grader and add a second one if the eval is meant to generalise past it.',
    );
  }
  if (hasRun && hasJudge && !design.judgesDeclared) {
    notes.push('Judge ids were inferred rather than supplied.');
  }
  if (clamped.length > 0) {
    notes.push(
      `The method of moments estimate for ${clamped.join(', ')} was negative and has been truncated at zero. That happens when the true component is near zero and the design is small, and it means the corresponding source of noise is indistinguishable from the finer ones at this sample size, not that it is absent.`,
    );
  }

  const total = item + (run ?? 0) + (judge ?? 0) + (itemJudge ?? 0) + (residual ?? 0);

  return {
    components: { item, run, judge, itemJudge, residual, total, clamped, notes },
    contributions,
  };
}

/** Var(ybar) implied by a set of components at an arbitrary design size. */
export function meanVariance(c: VarianceComponents, n: number, k: number, m: number): number {
  return (
    c.item / n +
    (c.run ?? 0) / (n * k) +
    (c.judge ?? 0) / m +
    (c.itemJudge ?? 0) / (n * m) +
    (c.residual ?? 0) / (n * k * m)
  );
}

/**
 * Satterthwaite degrees of freedom for a linear combination of mean squares.
 *
 * Negative coefficients survive in the numerator and are squared in the
 * denominator, which is the standard construction and is known to be
 * approximate when they are large. The alternative is to pretend the
 * variance of the mean is a single mean square, which is worse.
 */
function satterthwaite(a: Anova, coefficients: Combination, fallback: number): number {
  let numerator = 0;
  let denominator = 0;
  for (const term of TERMS) {
    const coef = coefficients[term];
    if (coef === undefined || coef === 0) continue;
    const value = coef * (a.ms[term] as number);
    numerator += value;
    denominator += (value * value) / (a.df[term] as number);
  }
  if (!(numerator > 0) || !(denominator > 0)) return fallback;
  return Math.max(1, (numerator * numerator) / denominator);
}

// ---------------------------------------------------------------------------
// Student t quantiles, computed rather than looked up.
// ---------------------------------------------------------------------------

function logGamma(x: number): number {
  const c = [
    76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2,
    -0.5395239384953e-5,
  ];
  let y = x;
  const tmp = x + 5.5 - (x + 0.5) * Math.log(x + 5.5);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) ser += (c[j] as number) / ++y;
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}

/** Continued fraction for the incomplete beta function (modified Lentz). */
function betacf(a: number, b: number, x: number): number {
  const tiny = 1e-30;
  let qab = a + b;
  let qap = a + 1;
  let qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < tiny) d = tiny;
  d = 1 / d;
  let h = d;
  for (let mIndex = 1; mIndex <= 300; mIndex++) {
    const m2 = 2 * mIndex;
    let aa = (mIndex * (b - mIndex) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < tiny) d = tiny;
    c = 1 + aa / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + mIndex) * (qab + mIndex) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < tiny) d = tiny;
    c = 1 + aa / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 3e-16) break;
  }
  return h;
}

/** Regularised incomplete beta I_x(a, b). */
function incompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? (front * betacf(a, b, x)) / a : 1 - (front * betacf(b, a, 1 - x)) / b;
}

/** P(T <= t) for Student t with df degrees of freedom. */
export function studentTCdf(t: number, df: number): number {
  const p = 0.5 * incompleteBeta(df / 2, 0.5, df / (df + t * t));
  return t >= 0 ? 1 - p : p;
}

/**
 * Two sided critical value: the t with P(|T| <= t) = confidence.
 *
 * Found by bisection on the CDF rather than from a table, so that
 * Satterthwaite's fractional degrees of freedom are used as given instead of
 * being rounded down to the nearest tabulated row.
 */
export function tCritical(confidence: number, df: number): number {
  if (!(confidence > 0 && confidence < 1)) {
    throw new EvalVarianceError(
      'bad_confidence',
      `Confidence must be strictly between 0 and 1, but it was ${String(confidence)}. Pass 0.95 for a conventional two sided interval.`,
    );
  }
  const target = 1 - (1 - confidence) / 2;
  const nu = Math.min(Math.max(df, 1), 1e7);
  let lo = 0;
  let hi = 1e4;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (studentTCdf(mid, nu) < target) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/**
 * Decompose an eval into its variance components and report the interval
 * that accounts for all of them.
 */
export function analyzeEval(observations: readonly Observation[], options: AnalyzeOptions = {}): StabilityReport {
  const confidence = options.confidence ?? 0.95;
  const design = parseDesign(observations, options);
  const a = anova(design);
  const { components, contributions } = solve(design, a);
  const { n, k, m } = design;

  const variance = meanVariance(components, n, k, m);
  const naiveVariance = components.total / design.size;

  // Every observed score identical. Both variances are zero, the design
  // effect is 0/0, and reporting NaN there would be worse than reporting the
  // truthful answer, which is that a constant dataset carries no information
  // about noise in either direction.
  const designEffect = components.total === 0 ? 1 : variance / naiveVariance;

  const combined: Combination = {};
  for (const key of ['item', 'run', 'judge', 'itemJudge', 'residual'] as const) {
    const contribution = contributions[key];
    if (contribution === undefined) continue;
    for (const term of TERMS) {
      const coef = contribution[term];
      if (coef !== undefined) combined[term] = (combined[term] ?? 0) + coef;
    }
  }
  const df = satterthwaite(a, combined, n - 1);
  const t = tCritical(confidence, df);

  const standardError = Math.sqrt(variance);
  const naiveStandardError = Math.sqrt(naiveVariance);
  const halfWidth = t * standardError;

  const repeatFloorVariance = components.item / n + (components.judge ?? 0) / m + (components.itemJudge ?? 0) / (n * m);
  const itemFloorVariance = components.judge === null ? null : components.judge / m;
  const z = tCritical(confidence, 1e7);

  const floors: PrecisionFloors = {
    infiniteRepeats: z * Math.sqrt(repeatFloorVariance),
    infiniteItems: itemFloorVariance === null ? null : z * Math.sqrt(itemFloorVariance),
    repeatsCanRemove: variance === 0 ? 0 : 1 - Math.sqrt(repeatFloorVariance / variance),
    note:
      itemFloorVariance === null
        ? 'The floors use the normal quantile because a limiting design has unbounded degrees of freedom. infiniteItems is null because this design has one judge, so the floor that judge imposes is real but unmeasured.'
        : 'The floors use the normal quantile because a limiting design has unbounded degrees of freedom. infiniteItems is the width that survives no matter how many items are added, because judge variance does not shrink with items.',
  };

  return {
    design: { n, k, m, observations: design.size },
    mean: design.grandMean,
    components,
    icc: components.total === 0 ? 0 : components.item / components.total,
    variance,
    naiveVariance,
    designEffect,
    understatementFactor: Math.sqrt(designEffect),
    effectiveSampleSize: design.size / designEffect,
    standardError,
    naiveStandardError,
    df,
    confidence,
    interval: [design.grandMean - halfWidth, design.grandMean + halfWidth],
    halfWidth,
    naiveHalfWidth: tCritical(confidence, Math.max(1, design.size - 1)) * naiveStandardError,
    floors,
  };
}

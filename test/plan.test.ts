import { describe, expect, it } from 'vitest';
import { analyzeEval, EvalVarianceError, meanVariance, planRuns, tCritical, type VarianceComponents } from '../src/index.js';
import { clustered, grid } from './helpers.js';

function components(over: Partial<VarianceComponents>): VarianceComponents {
  const base: VarianceComponents = {
    item: 1,
    run: 1,
    judge: 0,
    itemJudge: 0,
    residual: 0,
    total: 2,
    clamped: [],
    notes: [],
  };
  const merged = { ...base, ...over };
  merged.total = merged.item + (merged.run ?? 0) + (merged.judge ?? 0) + (merged.itemJudge ?? 0) + (merged.residual ?? 0);
  return merged;
}

const CHEAP = { perItem: 1, perRun: 1, perJudgement: 0.1 };

function expectRefusal(fn: () => unknown, code: string): EvalVarianceError {
  let caught: unknown;
  try {
    fn();
  } catch (error) {
    caught = error;
  }
  expect(caught, `expected a refusal with code ${code}`).toBeInstanceOf(EvalVarianceError);
  const error = caught as EvalVarianceError;
  expect(error.code).toBe(code);
  expect(error.message.length).toBeGreaterThan(80);
  return error;
}

describe('planRuns refusals', () => {
  it('refuses a target half width of zero', () => {
    expectRefusal(
      () => planRuns({ components: components({}), current: { n: 10, k: 2, m: 1 }, targetHalfWidth: 0, cost: CHEAP }),
      'bad_target',
    );
  });

  it('refuses a negative target half width', () => {
    expectRefusal(
      () => planRuns({ components: components({}), current: { n: 10, k: 2, m: 1 }, targetHalfWidth: -1, cost: CHEAP }),
      'bad_target',
    );
  });

  it('refuses a current design that is not a whole design', () => {
    expectRefusal(
      () => planRuns({ components: components({}), current: { n: 1, k: 2, m: 1 }, targetHalfWidth: 0.1, cost: CHEAP }),
      'bad_current_design',
    );
  });

  it('refuses a non numeric cost', () => {
    expectRefusal(
      () =>
        planRuns({
          components: components({}),
          current: { n: 10, k: 2, m: 1 },
          targetHalfWidth: 0.1,
          cost: { perRun: Number.NaN, perJudgement: 1 },
        }),
      'bad_cost',
    );
  });

  it('refuses to plan more judges when judge variance was never identified', () => {
    const error = expectRefusal(
      () =>
        planRuns({
          components: components({ judge: null, itemJudge: null, residual: null }),
          current: { n: 20, k: 3, m: 1 },
          targetHalfWidth: 0.2,
          cost: CHEAP,
          limits: { maxJudges: 5 },
        }),
      'judge_variance_unidentified',
    );
    expect(error.message).toContain('one judge suffices');
  });

  it('refuses to plan more repeats when run variance was never identified', () => {
    expectRefusal(
      () =>
        planRuns({
          components: components({ run: null }),
          current: { n: 20, k: 1, m: 1 },
          targetHalfWidth: 0.2,
          cost: CHEAP,
          limits: { maxRepeats: 6 },
        }),
      'run_variance_unidentified',
    );
  });

  it('allows a single judge design to plan as long as the judge count is held fixed', () => {
    const plan = planRuns({
      components: components({ judge: null, itemJudge: null, residual: null }),
      current: { n: 20, k: 3, m: 1 },
      targetHalfWidth: 0.3,
      cost: CHEAP,
      limits: { maxJudges: 1 },
    });
    expect(plan.feasible).toBe(true);
  });

  it('refuses an empty search space', () => {
    expectRefusal(
      () =>
        planRuns({
          components: components({}),
          current: { n: 10, k: 2, m: 1 },
          targetHalfWidth: 0.1,
          cost: CHEAP,
          limits: { maxItems: 1, minItems: 5 },
        }),
      'bad_limits',
    );
  });
});

describe('planRuns recommendations', () => {
  it('returns a design that actually meets the target', () => {
    const plan = planRuns({
      components: components({ item: 4, run: 1 }),
      current: { n: 20, k: 2, m: 1 },
      targetHalfWidth: 0.25,
      cost: CHEAP,
      limits: { maxRepeats: 10 },
    });
    expect(plan.feasible).toBe(true);
    const best = plan.recommendation as { n: number; k: number; m: number; halfWidth: number };
    expect(best.halfWidth).toBeLessThanOrEqual(0.25 + 1e-12);
  });

  it('finds the same design a brute force sweep finds', () => {
    const c = components({ item: 3, run: 2, judge: 0.05, itemJudge: 0.1, residual: 0.4 });
    const cost = { perItem: 4, perRun: 1, perJudgement: 0.3 };
    const target = 0.4;
    const z = tCritical(0.95, 1e7);
    const plan = planRuns({
      components: c,
      current: { n: 50, k: 3, m: 3 },
      targetHalfWidth: target,
      cost,
      limits: { maxItems: 400, maxRepeats: 6, maxJudges: 4 },
    });

    let bestCost = Number.POSITIVE_INFINITY;
    for (let n = 2; n <= 400; n++) {
      for (let k = 1; k <= 6; k++) {
        for (let m = 1; m <= 4; m++) {
          if (z * Math.sqrt(meanVariance(c, n, k, m)) > target) continue;
          const price = n * 4 + n * k * 1 + n * k * m * 0.3;
          if (price < bestCost) bestCost = price;
        }
      }
    }
    expect((plan.recommendation as { cost: number }).cost).toBeCloseTo(bestCost, 9);
  });

  it('says items are unreachable-by-repeats when item variance dominates', () => {
    const plan = planRuns({
      components: components({ item: 9, run: 0.2 }),
      current: { n: 20, k: 2, m: 1 },
      targetHalfWidth: 0.3,
      cost: CHEAP,
      limits: { maxRepeats: 20 },
    });
    expect(plan.withoutMoreItems).toBeNull();
    expect(plan.verdict).toContain('no matter how many repeats');
    expect((plan.recommendation as { n: number }).n).toBeGreaterThan(20);
  });

  it('prefers repeats when run variance dominates and items are expensive', () => {
    const plan = planRuns({
      components: components({ item: 0.05, run: 9 }),
      current: { n: 40, k: 1, m: 1 },
      targetHalfWidth: 0.25,
      cost: { perItem: 500, perRun: 1, perJudgement: 0 },
      limits: { maxRepeats: 40 },
    });
    expect(plan.feasible).toBe(true);
    expect((plan.recommendation as { k: number }).k).toBeGreaterThan(1);
    expect(plan.verdict).toContain('without new items');
  });

  it('reports infeasible and blames the judges when judge variance floors the target', () => {
    const plan = planRuns({
      components: components({ item: 1, run: 1, judge: 0.5 }),
      current: { n: 100, k: 3, m: 3 },
      targetHalfWidth: 0.05,
      cost: CHEAP,
      limits: { maxItems: 100000, maxRepeats: 20, maxJudges: 6 },
    });
    expect(plan.feasible).toBe(false);
    expect(plan.recommendation).toBeNull();
    expect(plan.verdict).toContain('Judge variance alone');
    expect(plan.verdict).toContain('6 judges');
  });

  it('reports infeasible and blames the item budget when judges are not the constraint', () => {
    const plan = planRuns({
      components: components({ item: 4, run: 1, judge: 0 }),
      current: { n: 20, k: 2, m: 1 },
      targetHalfWidth: 0.02,
      cost: CHEAP,
      limits: { maxItems: 50, maxRepeats: 20 },
    });
    expect(plan.feasible).toBe(false);
    expect(plan.verdict).toContain('item budget');
  });
});

describe('the diminishing returns curve', () => {
  const plan = planRuns({
    components: components({ item: 4, run: 1 }),
    current: { n: 50, k: 4, m: 1 },
    targetHalfWidth: 0.5,
    cost: CHEAP,
    limits: { maxRepeats: 16 },
  });

  it('is monotonically decreasing in k', () => {
    for (let i = 1; i < plan.repeatCurve.length; i++) {
      expect((plan.repeatCurve[i] as { halfWidth: number }).halfWidth).toBeLessThan(
        (plan.repeatCurve[i - 1] as { halfWidth: number }).halfWidth,
      );
    }
  });

  it('has strictly shrinking marginal gains', () => {
    const gains = plan.repeatCurve.slice(1).map((row) => row.gain);
    for (let i = 1; i < gains.length; i++) {
      expect(gains[i] as number).toBeLessThan(gains[i - 1] as number);
    }
  });

  it('converges to the infinite repeat floor without reaching it', () => {
    const last = plan.repeatCurve[plan.repeatCurve.length - 1] as { halfWidth: number };
    expect(last.halfWidth).toBeGreaterThan(plan.floors.infiniteRepeats);
    expect(last.halfWidth - plan.floors.infiniteRepeats).toBeLessThan(0.01 * plan.floors.infiniteRepeats);
  });

  it('flags the repeat count where the marginal gain drops under one percent', () => {
    expect(plan.diminishingAt).not.toBeNull();
    expect(plan.diminishingAt as number).toBeLessThanOrEqual(6);
  });

  it('does not flag diminishing returns at all when item variance is tiny', () => {
    // Repeats are still paying their way at sixteen when almost all of the
    // noise is inside the item rather than between items, which is exactly
    // the regime where "just run it again" is the right advice.
    const flat = planRuns({
      components: components({ item: 0.01, run: 9 }),
      current: { n: 50, k: 4, m: 1 },
      targetHalfWidth: 0.5,
      cost: CHEAP,
      limits: { maxRepeats: 16 },
    });
    expect(flat.diminishingAt).toBeNull();
    expect(plan.diminishingAt).not.toBeNull();
  });

  it('shows that repeats can remove almost nothing once the intra item correlation is high', () => {
    const report = analyzeEval(clustered({ n: 50, k: 4, icc: 0.9, within: 1 }));
    expect(report.floors.repeatsCanRemove).toBeLessThan(0.05);
  });
});

describe('planning from a real report', () => {
  it('accepts a report design and components straight through', () => {
    const report = analyzeEval(grid(40, 3, 3, (i, r, j) => i * 0.2 + r * 0.1 + j * 0.3));
    const plan = planRuns({
      components: report.components,
      current: report.design,
      targetHalfWidth: report.halfWidth / 2,
      cost: { perItem: 2, perRun: 1, perJudgement: 0.5 },
      limits: { maxItems: 5000, maxRepeats: 8, maxJudges: 6 },
    });
    expect(typeof plan.verdict).toBe('string');
    expect(plan.verdict.length).toBeGreaterThan(60);
    if (plan.recommendation !== null) {
      expect(plan.recommendation.halfWidth).toBeLessThanOrEqual(report.halfWidth / 2 + 1e-9);
    }
  });

  it('never recommends a design that costs more than one it rejected', () => {
    const plan = planRuns({
      components: components({ item: 2, run: 3, judge: 0.05, itemJudge: 0.2, residual: 0.5 }),
      current: { n: 30, k: 2, m: 2 },
      targetHalfWidth: 0.35,
      cost: { perItem: 3, perRun: 2, perJudgement: 1 },
      limits: { maxItems: 2000, maxRepeats: 8, maxJudges: 4 },
    });
    const best = plan.recommendation as { cost: number };
    for (const alternative of [plan.withoutMoreItems, plan.withoutMoreRepeats]) {
      if (alternative !== null) expect(best.cost).toBeLessThanOrEqual(alternative.cost + 1e-9);
    }
  });
});

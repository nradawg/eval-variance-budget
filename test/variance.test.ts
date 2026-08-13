import { describe, expect, it } from 'vitest';
import { analyzeEval, EvalVarianceError, meanVariance, studentTCdf, tCritical, type Observation } from '../src/index.js';
import { clustered, grid, naiveStandardError, normals, sampleVariance } from './helpers.js';

/**
 * A design small enough to do by hand.
 *
 * Four items with means 0, 2, 4, 6. Five runs each, with within item
 * deviations +1, -1, +1, -1, 0, so every item mean is exactly its offset.
 *
 *   MS_item = 5 * 20 / 3 = 100/3      MS_run = 16 / 16 = 1
 *   run variance  = 1
 *   item variance = (100/3 - 1) / 5 = 97/15
 *   Var(ybar)     = (97/15)/4 + 1/20 = 5/3
 *   design effect = (5/3) / ((112/15)/20) = 125/28
 */
const HAND: Observation[] = (() => {
  const offsets = [0, 2, 4, 6];
  const pattern = [1, -1, 1, -1, 0];
  const rows: Observation[] = [];
  for (let i = 0; i < offsets.length; i++) {
    for (let r = 0; r < pattern.length; r++) {
      rows.push({ item: `i${i}`, run: r, score: (offsets[i] as number) + (pattern[r] as number) });
    }
  }
  return rows;
})();

describe('variance components on a design computed by hand', () => {
  const report = analyzeEval(HAND);

  it('recovers the run variance exactly', () => {
    expect(report.components.run).toBeCloseTo(1, 12);
  });

  it('recovers the item variance exactly', () => {
    expect(report.components.item).toBeCloseTo(97 / 15, 12);
  });

  it('reports judge variance as null rather than zero with one grader', () => {
    expect(report.components.judge).toBeNull();
    expect(report.components.itemJudge).toBeNull();
  });

  it('computes the variance of the mean as the clustered formula, not the pooled one', () => {
    expect(report.variance).toBeCloseTo(5 / 3, 12);
    expect(report.naiveVariance).toBeCloseTo(112 / 15 / 20, 12);
  });

  it('computes the design effect exactly', () => {
    expect(report.designEffect).toBeCloseTo(125 / 28, 12);
  });

  it('reports the intra item correlation exactly', () => {
    expect(report.icc).toBeCloseTo(97 / 112, 12);
  });

  it('uses the cluster degrees of freedom, not the observation count', () => {
    expect(report.df).toBeCloseTo(3, 10);
    expect(report.design.observations).toBe(20);
  });

  it('centres the interval on the grand mean', () => {
    expect(report.mean).toBe(3);
    expect((report.interval[0] + report.interval[1]) / 2).toBeCloseTo(3, 12);
    expect(report.halfWidth).toBeCloseTo(tCritical(0.95, report.df) * report.standardError, 12);
  });
});

describe('the design effect identity', () => {
  it('equals 1 + (k - 1) * icc for every single judge design', () => {
    for (const k of [2, 3, 4, 5, 8, 12]) {
      for (const icc of [0.1, 0.35, 0.6, 0.8, 0.95]) {
        const report = analyzeEval(clustered({ n: 25, k, icc, within: 1.3 }));
        expect(report.icc).toBeCloseTo(icc, 10);
        expect(report.designEffect).toBeCloseTo(1 + (k - 1) * icc, 10);
      }
    }
  });

  it('pins the headline case: k = 5 and rho = 0.8 make the naive interval 2.05 times too narrow', () => {
    const report = analyzeEval(clustered({ n: 40, k: 5, icc: 0.8, within: 1 }));
    expect(report.designEffect).toBeCloseTo(4.2, 10);
    expect(report.understatementFactor).toBeCloseTo(Math.sqrt(4.2), 10);
    expect(report.understatementFactor).toBeCloseTo(2.0493901531919, 9);
  });

  it('beats the standard error a naive implementation would actually compute', () => {
    const rows = clustered({ n: 40, k: 5, icc: 0.8, within: 1 });
    const naive = naiveStandardError(rows);
    // The naive number is not a strawman: it is sd of every score over
    // sqrt(n * k), computed here from the raw rows without touching src.
    expect(report(rows).standardError / naive).toBeGreaterThan(2);
    expect(report(rows).standardError / naive).toBeLessThan(2.2);
  });

  function report(rows: Observation[]) {
    return analyzeEval(rows);
  }

  it('is never below one, because clustering can only widen', () => {
    const random = normals(11);
    for (let trial = 0; trial < 12; trial++) {
      const rows = grid(6, 3, 2, () => random());
      expect(analyzeEval(rows).designEffect).toBeGreaterThanOrEqual(1 - 1e-12);
    }
  });
});

describe('the perverse direction: more repeats make the naive answer worse', () => {
  const at = (k: number) => analyzeEval(clustered({ n: 20, k, icc: 0.8, within: 1 }));

  it('shrinks the naive interval fast while the honest one barely moves', () => {
    const low = at(2);
    const high = at(10);
    expect(high.naiveHalfWidth / low.naiveHalfWidth).toBeLessThan(0.5);
    expect(high.halfWidth / low.halfWidth).toBeGreaterThan(0.9);
  });

  it('raises the understatement factor as repeats are added', () => {
    const factors = [2, 4, 6, 10].map((k) => at(k).understatementFactor);
    for (let i = 1; i < factors.length; i++) {
      expect(factors[i] as number).toBeGreaterThan(factors[i - 1] as number);
    }
    expect(factors[factors.length - 1] as number).toBeCloseTo(Math.sqrt(1 + 9 * 0.8), 10);
  });

  it('leaves the effective sample size roughly flat while the raw count grows fivefold', () => {
    const low = at(2);
    const high = at(10);
    expect(high.design.observations / low.design.observations).toBe(5);
    expect(high.effectiveSampleSize / low.effectiveSampleSize).toBeLessThan(1.15);
  });
});

describe('degenerate designs', () => {
  it('handles one run per item, with a note that nondeterminism is invisible', () => {
    const report = analyzeEval([
      { item: 'a', run: 1, score: 1 },
      { item: 'b', run: 1, score: 5 },
      { item: 'c', run: 1, score: 9 },
    ]);
    expect(report.components.run).toBeNull();
    expect(report.designEffect).toBe(1);
    expect(report.icc).toBe(1);
    expect(report.components.notes.join(' ')).toContain('run once');
  });

  it('handles one run with several judges', () => {
    const report = analyzeEval(grid(8, 1, 3, (i, _r, j) => i + j * 0.5));
    expect(report.components.run).toBeNull();
    expect(report.components.judge).not.toBeNull();
    expect(report.components.itemJudge).not.toBeNull();
  });

  it('identifies all five components on a full crossed design', () => {
    const random = normals(3);
    const rows = grid(30, 3, 3, () => random());
    const c = analyzeEval(rows).components;
    for (const key of ['run', 'judge', 'itemJudge', 'residual'] as const) {
      expect(c[key], key).not.toBeNull();
    }
  });

  it('returns a finite report when every score is identical', () => {
    const report = analyzeEval(grid(5, 2, 2, () => 7));
    expect(report.variance).toBe(0);
    expect(report.designEffect).toBe(1);
    expect(report.icc).toBe(0);
    expect(Number.isNaN(report.halfWidth)).toBe(false);
    expect(report.interval).toEqual([7, 7]);
  });

  it('warns that judge variance is unmeasured rather than zero', () => {
    const report = analyzeEval(clustered({ n: 10, k: 3, icc: 0.5, within: 1 }));
    expect(report.components.judge).toBeNull();
    expect(report.components.notes.join(' ')).toContain('unmeasured rather than zero');
    expect(report.floors.infiniteItems).toBeNull();
  });
});

describe('clamping a negative variance component', () => {
  // Item means are all identical while the runs inside each item swing
  // wildly, so the method of moments estimate for item variance is negative.
  const rows: Observation[] = [
    { item: 'a', run: 1, score: 1 },
    { item: 'a', run: 2, score: -1 },
    { item: 'b', run: 1, score: 2 },
    { item: 'b', run: 2, score: -2 },
    { item: 'c', run: 1, score: 3 },
    { item: 'c', run: 2, score: -3 },
  ];
  const report = analyzeEval(rows);

  it('truncates at zero', () => {
    expect(report.components.item).toBe(0);
  });

  it('records that it truncated', () => {
    expect(report.components.clamped).toContain('item');
  });

  it('explains that truncation is not the same as absence', () => {
    expect(report.components.notes.join(' ')).toContain('not that it is absent');
  });

  it('still produces a design effect of one rather than something under one', () => {
    expect(report.designEffect).toBeCloseTo(1, 12);
  });
});

describe('component recovery from a simulated design', () => {
  const random = normals(20260813);
  const n = 300;
  const k = 4;
  const m = 4;
  const itemEffects = Array.from({ length: n }, () => 2 * random());
  const judgeEffects = Array.from({ length: m }, () => 0.9 * random());
  const rows: Observation[] = [];
  for (let i = 0; i < n; i++) {
    const interaction = Array.from({ length: m }, () => 0.5 * random());
    for (let r = 0; r < k; r++) {
      const runEffect = 1 * random();
      for (let j = 0; j < m; j++) {
        rows.push({
          item: `i${i}`,
          run: r,
          judge: `j${j}`,
          score: 10 + (itemEffects[i] as number) + runEffect + (judgeEffects[j] as number) + (interaction[j] as number) + 0.4 * random(),
        });
      }
    }
  }
  const report = analyzeEval(rows);

  it('recovers item variance near 4', () => {
    expect(report.components.item).toBeGreaterThan(3.2);
    expect(report.components.item).toBeLessThan(4.8);
  });

  it('recovers run variance near 1', () => {
    expect(report.components.run).toBeGreaterThan(0.85);
    expect(report.components.run).toBeLessThan(1.15);
  });

  it('recovers the item by judge interaction near 0.25', () => {
    expect(report.components.itemJudge).toBeGreaterThan(0.15);
    expect(report.components.itemJudge).toBeLessThan(0.4);
  });

  it('recovers residual variance near 0.16', () => {
    expect(report.components.residual).toBeGreaterThan(0.12);
    expect(report.components.residual).toBeLessThan(0.2);
  });

  it('gives the mean interval far fewer degrees of freedom than the observation count', () => {
    expect(report.design.observations).toBe(4800);
    // Four judges carry three degrees of freedom, and judge variance is a
    // large share of the variance of the mean, so Satterthwaite lands near
    // the judge term rather than near the item term.
    expect(report.df).toBeLessThan(60);
  });
});

describe('precision floors', () => {
  const report = analyzeEval(grid(50, 4, 3, (i, r, j) => i * 0.3 + r * 0.05 + j * 0.4 + ((i * r * j) % 5) * 0.02));

  it('puts the infinite repeat floor below the current half width', () => {
    expect(report.floors.infiniteRepeats).toBeGreaterThan(0);
    expect(report.floors.infiniteRepeats).toBeLessThan(report.halfWidth);
  });

  it('puts the infinite item floor at or below the infinite repeat floor', () => {
    expect(report.floors.infiniteItems).not.toBeNull();
    expect(report.floors.infiniteItems as number).toBeLessThanOrEqual(report.floors.infiniteRepeats + 1e-12);
  });

  it('reports what fraction of the half width repeats can remove', () => {
    expect(report.floors.repeatsCanRemove).toBeGreaterThanOrEqual(0);
    expect(report.floors.repeatsCanRemove).toBeLessThan(1);
  });

  it('says clearly that the floors use a normal quantile', () => {
    expect(report.floors.note).toContain('normal quantile');
  });
});

describe('meanVariance', () => {
  it('matches the report for the design it was estimated on', () => {
    const report = analyzeEval(clustered({ n: 12, k: 4, icc: 0.6, within: 2 }));
    expect(meanVariance(report.components, 12, 4, 1)).toBeCloseTo(report.variance, 12);
  });

  it('shows the judge term refusing to shrink with items', () => {
    const components = { item: 1, run: 1, judge: 0.5, itemJudge: 0, residual: 0, total: 2.5, clamped: [], notes: [] };
    const small = meanVariance(components, 10, 1, 2);
    const huge = meanVariance(components, 1e9, 1, 2);
    expect(huge).toBeCloseTo(0.25, 7);
    expect(small).toBeGreaterThan(huge);
  });
});

describe('student t', () => {
  it('matches published critical values', () => {
    expect(tCritical(0.95, 1)).toBeCloseTo(12.7062, 3);
    expect(tCritical(0.95, 10)).toBeCloseTo(2.2281, 4);
    expect(tCritical(0.99, 20)).toBeCloseTo(2.8453, 4);
    expect(tCritical(0.95, 1e7)).toBeCloseTo(1.959964, 5);
  });

  it('is symmetric about zero', () => {
    for (const t of [0.3, 1, 2.5, 7]) {
      expect(studentTCdf(t, 9) + studentTCdf(-t, 9)).toBeCloseTo(1, 12);
    }
  });

  it('refuses a confidence outside the open unit interval', () => {
    expect(() => tCritical(1, 10)).toThrowError(EvalVarianceError);
    expect(() => tCritical(0, 10)).toThrowError(EvalVarianceError);
    expect(() => analyzeEval(clustered({ n: 5, k: 2, icc: 0.5, within: 1 }), { confidence: 1.2 })).toThrowError(
      EvalVarianceError,
    );
  });

  it('widens the interval as confidence rises', () => {
    const rows = clustered({ n: 15, k: 3, icc: 0.5, within: 1 });
    expect(analyzeEval(rows, { confidence: 0.99 }).halfWidth).toBeGreaterThan(analyzeEval(rows, { confidence: 0.8 }).halfWidth);
  });
});

describe('naive comparators are computed the way a naive implementation would', () => {
  it('keeps the naive standard error within a few percent of sd over sqrt(N)', () => {
    const rows = clustered({ n: 60, k: 4, icc: 0.7, within: 1 });
    const report = analyzeEval(rows);
    const empirical = Math.sqrt(sampleVariance(rows.map((r) => r.score)) / rows.length);
    expect(report.naiveStandardError / empirical).toBeGreaterThan(0.97);
    expect(report.naiveStandardError / empirical).toBeLessThan(1.03);
  });

  it('reports a naive half width strictly narrower than the honest one when items differ', () => {
    const report = analyzeEval(clustered({ n: 30, k: 6, icc: 0.75, within: 1 }));
    expect(report.naiveHalfWidth).toBeLessThan(report.halfWidth);
  });
});

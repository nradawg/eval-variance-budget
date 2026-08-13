import { describe, expect, it } from 'vitest';
import { compareSystems, EvalVarianceError, type CompareResult, type Observation } from '../src/index.js';
import { normals } from './helpers.js';

/** n items with widely different difficulty, k near identical repeats each. */
function system(prefix: string, itemCount: number, repeats: number, score: (i: number, r: number) => number): Observation[] {
  const rows: Observation[] = [];
  for (let i = 0; i < itemCount; i++) {
    for (let r = 0; r < repeats; r++) rows.push({ item: `${prefix}${i}`, run: r, score: score(i, r) });
  }
  return rows;
}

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

describe('compareSystems refusals', () => {
  const a = system('i', 5, 2, (i) => i);
  const b = system('i', 5, 2, (i) => i + 1);

  it('refuses a missing equivalence margin', () => {
    const error = expectRefusal(() => compareSystems(a, b, {} as never), 'bad_equivalence_margin');
    expect(error.message).toContain('cannot tell');
  });

  it('refuses a zero margin', () => {
    expectRefusal(() => compareSystems(a, b, { equivalenceMargin: 0 }), 'bad_equivalence_margin');
  });

  it('refuses a negative margin', () => {
    expectRefusal(() => compareSystems(a, b, { equivalenceMargin: -1 }), 'bad_equivalence_margin');
  });

  it('refuses an unknown pairing mode', () => {
    expectRefusal(
      () => compareSystems(a, b, { equivalenceMargin: 1, pairing: 'judge' as never }),
      'bad_pairing',
    );
  });

  it('refuses to pair systems scored on different item sets', () => {
    const other = system('other-', 5, 2, (i) => i + 1);
    const error = expectRefusal(() => compareSystems(a, other, { equivalenceMargin: 1 }), 'item_sets_differ');
    expect(error.message).toContain('only in A');
    expect(error.message).toContain("pairing: 'none'");
  });

  it('names the items that are missing from each side', () => {
    const partial = system('i', 4, 2, (i) => i + 1);
    const error = expectRefusal(() => compareSystems(a, partial, { equivalenceMargin: 1 }), 'item_sets_differ');
    expect(error.message).toContain('"i4"');
  });

  it('accepts disjoint item sets when pairing is explicitly turned off', () => {
    const other = system('other-', 5, 2, (i) => i + 1);
    const result = compareSystems(a, other, { equivalenceMargin: 1, pairing: 'none' });
    expect(result.pairing).toBe('none');
    expect(Number.isFinite(result.difference)).toBe(true);
  });

  it('propagates dataset level refusals from either side', () => {
    expectRefusal(() => compareSystems([{ item: 'a', run: 1, score: Number.NaN }], b, { equivalenceMargin: 1 }), 'bad_score');
  });
});

describe('outcome classification', () => {
  it('reports a_better when the whole interval clears the margin', () => {
    const a = system('i', 30, 3, (i, r) => i * 3 + 1 + r * 0.01);
    const b = system('i', 30, 3, (i, r) => i * 3 + r * 0.01);
    const result = compareSystems(a, b, { equivalenceMargin: 0.3 });
    expect(result.outcome).toBe('a_better');
    expect(result.interval[0]).toBeGreaterThan(0.3);
  });

  it('reports b_better symmetrically', () => {
    const a = system('i', 30, 3, (i, r) => i * 3 + r * 0.01);
    const b = system('i', 30, 3, (i, r) => i * 3 + 1 + r * 0.01);
    const result = compareSystems(a, b, { equivalenceMargin: 0.3 });
    expect(result.outcome).toBe('b_better');
    expect(result.interval[1]).toBeLessThan(-0.3);
  });

  it('reports equivalent as a positive finding, not a failure to find one', () => {
    const a = system('i', 40, 3, (i, r) => i * 2 + (r % 3) * 0.01);
    const b = system('i', 40, 3, (i, r) => i * 2 + 0.02 + (r % 3) * 0.01);
    const result = compareSystems(a, b, { equivalenceMargin: 0.5 });
    expect(result.outcome).toBe('equivalent');
    expect(result.interval[0]).toBeGreaterThanOrEqual(-0.5);
    expect(result.interval[1]).toBeLessThanOrEqual(0.5);
    expect(result.reason).toContain('positive finding');
  });

  it('reports unstable when the interval contains zero and also passes the margin', () => {
    // Per item differences swing from +2 to -2 around a mean near zero, so
    // the eval is consistent with a tie and with a difference worth acting on.
    const a = system('i', 20, 2, (i, r) => i + (i % 2 === 0 ? 2 : -2) + r * 0.001);
    const b = system('i', 20, 2, (i, r) => i + 0.1 + r * 0.001);
    const result = compareSystems(a, b, { equivalenceMargin: 0.3 });
    expect(result.outcome).toBe('unstable');
    expect(result.interval[0]).toBeLessThan(0);
    expect(result.interval[1]).toBeGreaterThan(0);
    expect(result.reason).toContain('cannot answer the question');
  });

  it('reports unstable when the direction is clear but the magnitude is not', () => {
    // Per item differences of 1.1 and -0.1 average to 0.5, which is above
    // zero but spread across the margin of 0.4.
    const offsets = Array.from({ length: 30 }, (_, i) => 0.5 + (i % 2 === 0 ? 0.6 : -0.6));
    const a = system('i', 30, 2, (i, r) => i + (offsets[i] as number) + r * 0.001);
    const b = system('i', 30, 2, (i, r) => i + r * 0.001);
    const result = compareSystems(a, b, { equivalenceMargin: 0.4 });
    expect(result.outcome).toBe('unstable');
    expect(result.interval[0]).toBeGreaterThan(0);
    expect(result.reason).toContain('direction is established');
  });

  it('never labels a wide interval containing zero as equivalent', () => {
    const random = normals(77);
    for (let trial = 0; trial < 40; trial++) {
      const spread = 0.05 + trial * 0.15;
      const offsets = Array.from({ length: 15 }, () => spread * random());
      const a = system('i', 15, 2, (i, r) => i + (offsets[i] as number) + r * 0.001);
      const b = system('i', 15, 2, (i, r) => i + r * 0.001);
      const result = compareSystems(a, b, { equivalenceMargin: 0.25 });
      if (result.outcome === 'equivalent') {
        expect(result.interval[0]).toBeGreaterThanOrEqual(-0.25);
        expect(result.interval[1]).toBeLessThanOrEqual(0.25);
      }
      if (result.outcome === 'a_better') expect(result.interval[0]).toBeGreaterThan(0.25);
      if (result.outcome === 'b_better') expect(result.interval[1]).toBeLessThan(-0.25);
      if (result.outcome === 'unstable') {
        const inside = result.interval[0] >= -0.25 && result.interval[1] <= 0.25;
        const outside = result.interval[0] > 0.25 || result.interval[1] < -0.25;
        expect(inside || outside).toBe(false);
      }
    }
  });
});

describe('resolving an unstable comparison', () => {
  const a = system('i', 20, 2, (i, r) => i + (i % 2 === 0 ? 2 : -2) + r * 0.001);
  const b = system('i', 20, 2, (i, r) => i + 0.1 + r * 0.001);
  const result = compareSystems(a, b, { equivalenceMargin: 0.3 });

  it('states the half width that would resolve it', () => {
    expect(result.requiredHalfWidth).not.toBeNull();
    // Resolution needs the interval on one side of the margin, and the point
    // estimate is inside it, so the target is the gap to the margin rather
    // than the margin itself.
    expect(result.requiredHalfWidth as number).toBeCloseTo(Math.abs(Math.abs(result.difference) - 0.3), 12);
  });

  it('states how many items it would take', () => {
    expect(result.itemsToResolve).not.toBeNull();
    expect(result.itemsToResolve as number).toBeGreaterThan(result.units);
  });

  it('mentions the item count in the reason', () => {
    expect(result.reason).toContain(String(result.itemsToResolve));
  });

  it('leaves the fields null when the comparison is not unstable', () => {
    const clear = compareSystems(
      system('i', 30, 2, (i, r) => i + 1 + r * 0.001),
      system('i', 30, 2, (i, r) => i + r * 0.001),
      { equivalenceMargin: 0.2 },
    );
    expect(clear.outcome).toBe('a_better');
    expect(clear.requiredHalfWidth).toBeNull();
    expect(clear.itemsToResolve).toBeNull();
  });

  it('refuses to promise resolution when the estimate sits exactly on the margin', () => {
    // Every per item difference is 0.5 or 0.7, so the mean is exactly 0.6.
    const a = system('i', 20, 1, (i) => i + (i % 2 === 0 ? 0.5 : 0.7));
    const b = system('i', 20, 1, (i) => i);
    const result = compareSystems(a, b, { equivalenceMargin: 0.6 });
    expect(result.difference).toBeCloseTo(0.6, 12);
    expect(result.outcome).toBe('unstable');
    expect(result.itemsToResolve).toBeNull();
    expect(result.reason).toContain('no amount of data resolves it');
  });
});

describe('the naive two sample test gets it wrong in both directions', () => {
  it('is overconfident on clustered data and returns the wrong verdict', () => {
    // Twenty items per system, ten near identical repeats each. Pooling all
    // two hundred observations pretends there are two hundred independent
    // measurements when there are twenty.
    const a = system('a', 20, 10, (i, r) => i + r * 0.001);
    const b = system('b', 20, 10, (i, r) => i + 0.3 + r * 0.001);
    const result = compareSystems(a, b, { equivalenceMargin: 1.5, pairing: 'none' });

    expect(result.naiveRatio).toBeGreaterThan(2.5);
    // The naive interval fits entirely inside the margin, so a naive report
    // would announce equivalence.
    expect(result.naiveInterval[0]).toBeGreaterThan(-1.5);
    expect(result.naiveInterval[1]).toBeLessThan(1.5);
    // The honest one does not, and says so.
    expect(result.outcome).toBe('unstable');
  });

  it('is underconfident on paired data and misses a real difference', () => {
    // Item difficulty spans 0 to 87 and is common to both systems, so it
    // cancels in the paired difference and belongs nowhere near the standard
    // error. The naive test leaves it in.
    const a = system('i', 30, 3, (i, r) => i * 3 + 0.5 + r * 0.01);
    const b = system('i', 30, 3, (i, r) => i * 3 + r * 0.01);
    const result = compareSystems(a, b, { equivalenceMargin: 0.2 });

    expect(result.outcome).toBe('a_better');
    expect(result.naiveRatio).toBeLessThan(0.2);
    expect(result.naiveInterval[0]).toBeLessThan(0);
    expect(result.naiveInterval[1]).toBeGreaterThan(0);
  });

  it('beats an unpaired analysis of the same paired data', () => {
    const a = system('i', 25, 2, (i, r) => i * 4 + 0.6 + r * 0.01);
    const b = system('i', 25, 2, (i, r) => i * 4 + r * 0.01);
    const paired = compareSystems(a, b, { equivalenceMargin: 0.25 });
    const unpaired = compareSystems(a, b, { equivalenceMargin: 0.25, pairing: 'none' });
    expect(paired.halfWidth).toBeLessThan(unpaired.halfWidth / 10);
    expect(paired.outcome).toBe('a_better');
    expect(unpaired.outcome).toBe('unstable');
  });
});

describe('comparison bookkeeping', () => {
  const a = system('i', 12, 3, (i, r) => i + r * 0.1);
  const b = system('i', 12, 3, (i, r) => i + 0.4 + r * 0.1);

  it('uses items as the unit and reports the count', () => {
    const result = compareSystems(a, b, { equivalenceMargin: 0.5 });
    expect(result.units).toBe(12);
    expect(result.df).toBe(11);
  });

  it('counts both groups when unpaired', () => {
    const other = system('z', 8, 3, (i, r) => i + 0.4 + r * 0.1);
    const result = compareSystems(a, other, { equivalenceMargin: 0.5, pairing: 'none' });
    expect(result.units).toBe(20);
  });

  it('reports A minus B, not the other way round', () => {
    const result = compareSystems(a, b, { equivalenceMargin: 0.5 });
    expect(result.difference).toBeCloseTo(-0.4, 12);
    expect(compareSystems(b, a, { equivalenceMargin: 0.5 }).difference).toBeCloseTo(0.4, 12);
  });

  it('widens the interval as confidence rises', () => {
    const narrow = compareSystems(a, b, { equivalenceMargin: 0.5, confidence: 0.8 });
    const wide = compareSystems(a, b, { equivalenceMargin: 0.5, confidence: 0.999 });
    expect(wide.halfWidth).toBeGreaterThan(narrow.halfWidth);
  });

  it('can flip a verdict from equivalent to unstable purely by raising confidence', () => {
    const offsets = Array.from({ length: 20 }, (_, i) => (i % 2 === 0 ? 0.25 : -0.25));
    const left = system('i', 20, 2, (i, r) => i + (offsets[i] as number) + r * 0.001);
    const right = system('i', 20, 2, (i, r) => i + r * 0.001);
    const outcomes = [0.5, 0.8, 0.95, 0.999].map(
      (confidence) => compareSystems(left, right, { equivalenceMargin: 0.15, confidence }).outcome,
    );
    expect(outcomes[0]).toBe('equivalent');
    expect(outcomes[outcomes.length - 1]).toBe('unstable');
  });

  it('carries the margin and pairing back out for the report', () => {
    const result: CompareResult = compareSystems(a, b, { equivalenceMargin: 0.5 });
    expect(result.equivalenceMargin).toBe(0.5);
    expect(result.pairing).toBe('item');
    expect(result.confidence).toBe(0.95);
  });

  it('applies scoreRange validation to both systems', () => {
    expectRefusal(() => compareSystems(a, b, { equivalenceMargin: 0.5, scoreRange: [0, 5] }), 'score_out_of_range');
  });
});

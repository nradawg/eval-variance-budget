import { describe, expect, it } from 'vitest';
import { EvalVarianceError, IMPLICIT_JUDGE, itemMeans, parseDesign, type Observation } from '../src/index.js';
import { grid } from './helpers.js';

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
  // Every message is meant to be readable by whoever is holding the broken
  // export, so it has to say more than the code does.
  expect(error.message.length).toBeGreaterThan(80);
  expect(error.message).toMatch(/\.$/);
  return error;
}

describe('parseDesign refusals', () => {
  it('refuses a non array', () => {
    expectRefusal(() => parseDesign(undefined as unknown as Observation[]), 'not_an_array');
  });

  it('refuses an empty dataset', () => {
    expectRefusal(() => parseDesign([]), 'empty');
  });

  it('refuses a dataset with one item, because item variance needs at least two', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 1 },
      { item: 'a', run: 2, score: 2 },
      { item: 'a', run: 3, score: 3 },
    ];
    const error = expectRefusal(() => parseDesign(rows), 'too_few_items');
    expect(error.message).toContain('1 item');
  });

  it('refuses a NaN score and explains why NaN is worse than an error', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 1 },
      { item: 'b', run: 1, score: Number.NaN },
    ];
    const error = expectRefusal(() => parseDesign(rows), 'bad_score');
    expect(error.message).toContain('NaN');
  });

  it('refuses an infinite score', () => {
    expectRefusal(
      () =>
        parseDesign([
          { item: 'a', run: 1, score: 1 },
          { item: 'b', run: 1, score: Number.POSITIVE_INFINITY },
        ]),
      'bad_score',
    );
  });

  it('refuses a score that is not a number at all', () => {
    expectRefusal(
      () =>
        parseDesign([
          { item: 'a', run: 1, score: 1 },
          { item: 'b', run: 1, score: '2' as unknown as number },
        ]),
      'bad_score',
    );
  });

  it('refuses a row that is not an object', () => {
    expectRefusal(() => parseDesign([null as unknown as Observation]), 'bad_row');
  });

  it('refuses an empty item id', () => {
    expectRefusal(
      () =>
        parseDesign([
          { item: '', run: 1, score: 1 },
          { item: 'b', run: 1, score: 2 },
        ]),
      'bad_item',
    );
  });

  it('refuses a run id that is neither string nor number', () => {
    expectRefusal(
      () =>
        parseDesign([
          { item: 'a', run: { id: 1 } as unknown as string, score: 1 },
          { item: 'b', run: 1, score: 2 },
        ]),
      'bad_run',
    );
  });

  it('refuses a NaN run id', () => {
    expectRefusal(
      () =>
        parseDesign([
          { item: 'a', run: Number.NaN, score: 1 },
          { item: 'b', run: 1, score: 2 },
        ]),
      'bad_run',
    );
  });

  it('refuses a duplicated cell rather than averaging it away', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 1 },
      { item: 'a', run: 1, score: 3 },
      { item: 'b', run: 1, score: 2 },
      { item: 'b', run: 2, score: 2 },
    ];
    const error = expectRefusal(() => parseDesign(rows), 'duplicate_cell');
    expect(error.message).toContain('narrows the interval');
  });

  it('treats a numeric run id and its string form as the same cell', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 1 },
      { item: 'a', run: '1', score: 5 },
      { item: 'b', run: 1, score: 2 },
    ];
    expectRefusal(() => parseDesign(rows), 'duplicate_cell');
  });

  it('refuses an unbalanced number of runs and names the offender', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 1 },
      { item: 'a', run: 2, score: 1 },
      { item: 'b', run: 1, score: 2 },
    ];
    const error = expectRefusal(() => parseDesign(rows), 'unbalanced_runs');
    expect(error.message).toContain('"b has 1"');
  });

  it('refuses a judge that graded only some of the runs', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, judge: 'x', score: 1 },
      { item: 'a', run: 1, judge: 'y', score: 1 },
      { item: 'b', run: 1, judge: 'x', score: 2 },
    ];
    const error = expectRefusal(() => parseDesign(rows), 'unbalanced_judges');
    expect(error.message).toContain('confounded');
  });

  it('refuses a dataset that mixes named and unnamed judges', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, judge: 'x', score: 1 },
      { item: 'b', run: 1, score: 2 },
    ];
    expectRefusal(() => parseDesign(rows), 'mixed_judge_labelling');
  });

  it('refuses an empty judge id', () => {
    expectRefusal(
      () =>
        parseDesign([
          { item: 'a', run: 1, judge: '', score: 1 },
          { item: 'b', run: 1, judge: 'x', score: 2 },
        ]),
      'bad_judge',
    );
  });

  it('refuses scores outside a declared range', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 0.4 },
      { item: 'b', run: 1, score: 87 },
    ];
    const error = expectRefusal(() => parseDesign(rows, { scoreRange: [0, 1] }), 'score_out_of_range');
    expect(error.message).toContain('two different scales');
  });

  it('refuses an inverted score range', () => {
    expectRefusal(
      () =>
        parseDesign(
          [
            { item: 'a', run: 1, score: 0.4 },
            { item: 'b', run: 1, score: 0.5 },
          ],
          { scoreRange: [1, 0] },
        ),
      'bad_score_range',
    );
  });
});

describe('parseDesign acceptance', () => {
  it('folds a full grid into the right shape', () => {
    const design = parseDesign(grid(4, 3, 2, (i, r, j) => i + r / 10 + j / 100));
    expect(design.n).toBe(4);
    expect(design.k).toBe(3);
    expect(design.m).toBe(2);
    expect(design.size).toBe(24);
    expect(design.judgesDeclared).toBe(true);
  });

  it('assumes a single unnamed judge when no judge field is present', () => {
    const design = parseDesign([
      { item: 'a', run: 1, score: 1 },
      { item: 'b', run: 1, score: 2 },
    ]);
    expect(design.m).toBe(1);
    expect(design.judges).toEqual([IMPLICIT_JUDGE]);
    expect(design.judgesDeclared).toBe(false);
  });

  it('lets the same run label appear under different items, because runs are nested', () => {
    const design = parseDesign([
      { item: 'a', run: 'seed-0', score: 1 },
      { item: 'a', run: 'seed-1', score: 3 },
      { item: 'b', run: 'seed-0', score: 5 },
      { item: 'b', run: 'seed-1', score: 7 },
    ]);
    expect(design.n).toBe(2);
    expect(design.k).toBe(2);
    expect(design.grandMean).toBe(4);
  });

  it('computes item means over runs and judges', () => {
    const design = parseDesign(grid(2, 2, 2, (i) => (i === 0 ? 1 : 5)));
    expect(itemMeans(design)).toEqual([1, 5]);
  });

  it('preserves first appearance order for items and judges', () => {
    const design = parseDesign([
      { item: 'zebra', run: 1, judge: 'later', score: 1 },
      { item: 'zebra', run: 1, judge: 'earlier', score: 1 },
      { item: 'apple', run: 1, judge: 'later', score: 1 },
      { item: 'apple', run: 1, judge: 'earlier', score: 1 },
    ]);
    expect(design.items).toEqual(['zebra', 'apple']);
    expect(design.judges).toEqual(['later', 'earlier']);
  });
});

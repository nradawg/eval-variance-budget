import { describe, expect, it } from 'vitest';
import {
  EvalVarianceError,
  analyzeEval,
  balanceObservations,
  parseDesign,
  readObservations,
  type Observation,
} from '../src/index.js';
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
  expect(error.message.length).toBeGreaterThan(80);
  expect(error.message).toMatch(/\.$/);
  return error;
}

describe('readObservations', () => {
  it('reads JSONL in the native column names and skips blank lines', () => {
    const text = '{"item":"a","run":1,"judge":"g","score":0.5}\n\n{"item":"b","run":1,"judge":"g","score":1}\r\n';
    expect(readObservations(text)).toEqual([
      { item: 'a', run: 1, judge: 'g', score: 0.5 },
      { item: 'b', run: 1, judge: 'g', score: 1 },
    ]);
  });

  it('reads a JSON array and gives the same rows as the JSONL form', () => {
    const rows = [
      { item: 'a', run: 1, score: 2 },
      { item: 'b', run: 1, score: 3 },
    ];
    const jsonl = rows.map((r) => JSON.stringify(r)).join('\n');
    expect(readObservations(JSON.stringify(rows, null, 2))).toEqual(readObservations(jsonl));
  });

  it('maps Inspect style columns and letter grades, and stringifies numeric ids', () => {
    const text = [
      '{"id":7,"epoch":1,"scorer":"model_graded","value":"C"}',
      '{"id":7,"epoch":2,"scorer":"model_graded","value":"I"}',
      '{"id":8,"epoch":1,"scorer":"model_graded","value":"P"}',
      '{"id":8,"epoch":2,"scorer":"model_graded","value":true}',
    ].join('\n');
    expect(readObservations(text)).toEqual([
      { item: '7', run: 1, judge: 'model_graded', score: 1 },
      { item: '7', run: 2, judge: 'model_graded', score: 0 },
      { item: '8', run: 1, judge: 'model_graded', score: 0.5 },
      { item: '8', run: 2, judge: 'model_graded', score: 1 },
    ]);
  });

  it('prefers an explicit field over the aliases', () => {
    const text = '{"id":"wrong","task":"right","attempt":3,"score":1,"rubric_score":4}';
    expect(readObservations(text, { fields: { item: 'task', run: 'attempt', score: 'rubric_score' } })).toEqual([
      { item: 'right', run: 3, score: 4 },
    ]);
  });

  it('numbers repeats per item and judge when no row has a run id', () => {
    const text = [
      '{"item":"a","judge":"x","score":1}',
      '{"item":"a","judge":"y","score":2}',
      '{"item":"a","judge":"x","score":3}',
      '{"item":"a","judge":"y","score":4}',
      '{"item":"b","judge":"x","score":5}',
      '{"item":"b","judge":"y","score":6}',
      '{"item":"b","judge":"x","score":7}',
      '{"item":"b","judge":"y","score":8}',
    ].join('\n');
    const rows = readObservations(text);
    expect(rows.map((r) => r.run)).toEqual([1, 1, 2, 2, 1, 1, 2, 2]);
    const design = parseDesign(rows);
    expect([design.n, design.k, design.m]).toEqual([2, 2, 2]);
  });

  it('refuses a file where only some rows carry a run id, and names the line', () => {
    const text = '{"item":"a","run":1,"score":1}\n{"item":"a","score":2}';
    const error = expectRefusal(() => readObservations(text), 'mixed_run_labelling');
    expect(error.message).toContain('Line 2');
  });

  it('refuses broken JSON with the physical line number, counting blank lines', () => {
    const error = expectRefusal(() => readObservations('{"item":"a","run":1,"score":1}\n\n{"item":'), 'bad_json');
    expect(error.message).toContain('Line 3');
  });

  it('refuses a null score rather than reading it as zero', () => {
    const text = '{"item":"a","run":1,"score":1}\n{"item":"b","run":1,"score":null}';
    const error = expectRefusal(() => readObservations(text), 'missing_score');
    expect(error.message).toContain('Line 2');
  });

  it('drops null scores only when asked to', () => {
    const text = '{"item":"a","run":1,"score":1}\n{"item":"b","run":1,"score":null}\n{"item":"c","run":1}';
    expect(readObservations(text, { dropNullScores: true })).toEqual([{ item: 'a', run: 1, score: 1 }]);
  });

  it('refuses a score it cannot turn into a number without guessing', () => {
    expectRefusal(() => readObservations('{"item":"a","run":1,"score":"good"}'), 'bad_score');
    expectRefusal(() => readObservations('{"item":"a","run":1,"score":""}'), 'bad_score');
  });

  it('refuses rows that are not objects and rows without an item id', () => {
    expectRefusal(() => readObservations('[1, 2]'), 'bad_row');
    expectRefusal(() => readObservations('{"run":1,"score":1}'), 'bad_item');
    expectRefusal(() => readObservations(undefined as unknown as string), 'not_text');
  });
});

describe('balanceObservations', () => {
  const balanced = grid(4, 3, 2, (i, r, j) => i + r * 0.1 + j * 0.01);

  it('leaves a balanced design untouched', () => {
    const result = balanceObservations(balanced);
    expect(result.observations).toEqual(balanced);
    expect(result.runsPerItem).toBe(3);
    expect(result.retained).toBe(1);
    expect(result.dropped).toEqual({ items: [], incompleteRuns: 0, surplusRuns: 0, observations: 0 });
  });

  it('removes a run one judge never graded, then trims every item to the same count', () => {
    // Remove one judge's grade from a single run. parseDesign refuses this.
    const holed = balanced.filter((_, index) => index !== 0);
    expect(() => parseDesign(holed)).toThrow(EvalVarianceError);

    const result = balanceObservations(holed);
    const design = parseDesign(result.observations);
    expect([design.n, design.k, design.m]).toEqual([4, 2, 2]);
    expect(result.runsPerItem).toBe(2);
    expect(result.dropped.incompleteRuns).toBe(1);
    // Three other items each give up one complete run to match.
    expect(result.dropped.surplusRuns).toBe(3);
    expect(result.dropped.items).toEqual([]);
    // 1 orphaned grade + 3 surplus runs of 2 grades each.
    expect(result.dropped.observations).toBe(7);
    expect(result.observations.length + result.dropped.observations).toBe(holed.length);
    expect(result.retained).toBeCloseTo(16 / 23, 12);
    expect(result.note).toContain('none were imputed');
  });

  it('keeps the first complete runs in order of appearance and never invents a row', () => {
    const holed = balanced.filter((_, index) => index !== 0);
    const result = balanceObservations(holed);
    for (const row of result.observations) expect(holed).toContain(row);
    const firstItem = holed[0]?.item as string;
    const keptRuns = new Set(result.observations.filter((r) => r.item === firstItem).map((r) => String(r.run)));
    const allRuns = [...new Set(holed.filter((r) => r.item === firstItem).map((r) => String(r.run)))];
    // The first run of the first item lost a grade, so runs two and three survive.
    expect([...keptRuns]).toEqual(allRuns.slice(1));
  });

  it('drops items that cannot supply the requested runs and warns that this biases the mean', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 1 },
      { item: 'a', run: 2, score: 2 },
      { item: 'b', run: 1, score: 3 },
      { item: 'b', run: 2, score: 4 },
      { item: 'c', run: 1, score: 5 },
    ];
    const kept = balanceObservations(rows);
    expect(kept.runsPerItem).toBe(1);
    expect(kept.dropped.items).toEqual([]);
    expect(parseDesign(kept.observations).n).toBe(3);

    const strict = balanceObservations(rows, { runs: 2 });
    expect(strict.dropped.items).toEqual(['c']);
    expect(parseDesign(strict.observations).k).toBe(2);
    expect(strict.note).toContain('biased towards the easy items');
  });

  it('passes duplicated cells through so that parseDesign still refuses them', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, score: 1 },
      { item: 'a', run: 1, score: 1 },
      { item: 'b', run: 1, score: 2 },
    ];
    const result = balanceObservations(rows);
    expect(() => parseDesign(result.observations)).toThrow(/more than once/);
  });

  it('gives the same report as the hand trimmed data', () => {
    const holed = balanced.filter((_, index) => index !== 0);
    const byHand = balanced.filter((row) => {
      const runs = [...new Set(balanced.filter((r) => r.item === row.item).map((r) => String(r.run)))];
      const first = row.item === balanced[0]?.item ? runs.slice(1) : runs.slice(0, 2);
      return first.includes(String(row.run));
    });
    expect(analyzeEval(balanceObservations(holed).observations)).toEqual(analyzeEval(byHand));
  });

  it('refuses a bad runs option and a non array', () => {
    expectRefusal(() => balanceObservations(balanced, { runs: 0 }), 'bad_runs');
    expectRefusal(() => balanceObservations(balanced, { runs: 1.5 }), 'bad_runs');
    expectRefusal(() => balanceObservations('x' as unknown as Observation[]), 'not_an_array');
  });

  it('returns nothing, without throwing, when no run is complete', () => {
    const rows: Observation[] = [
      { item: 'a', run: 1, judge: 'x', score: 1 },
      { item: 'b', run: 1, judge: 'y', score: 2 },
    ];
    const result = balanceObservations(rows);
    expect(result.observations).toEqual([]);
    expect(result.dropped.items).toEqual(['a', 'b']);
    expect(result.retained).toBe(0);
  });
});

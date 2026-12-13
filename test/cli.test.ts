import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { analyzeEval, compareSystems, readObservations, runCli, type Observation } from '../src/index.js';
import { clustered } from './helpers.js';

function run(argv: string[], files: Record<string, string> = {}) {
  let out = '';
  let err = '';
  const code = runCli(argv, {
    read: (path) => {
      const text = files[path];
      if (text === undefined) throw new Error(`test asked for unknown file ${path}`);
      return text;
    },
    stdout: (text) => {
      out += text;
    },
    stderr: (text) => {
      err += text;
    },
  });
  return { code, out, err };
}

const jsonl = (rows: readonly Observation[]) => rows.map((r) => JSON.stringify(r)).join('\n');
const example = (name: string) => readFileSync(new URL(`../examples/${name}`, import.meta.url), 'utf8');

describe('analyze', () => {
  const rows = clustered({ n: 20, k: 3, icc: 0.8, within: 1, base: 5 });

  it('prints the same report analyzeEval returns, as JSON', () => {
    const { code, out, err } = run(['analyze', 'r.jsonl'], { 'r.jsonl': jsonl(rows) });
    expect(code).toBe(0);
    expect(err).toBe('');
    const parsed = JSON.parse(out);
    expect(parsed.command).toBe('analyze');
    expect(parsed.trimmed).toBeUndefined();
    expect(parsed.report).toEqual(JSON.parse(JSON.stringify(analyzeEval(rows))));
  });

  it('passes confidence and score range through', () => {
    const files = { 'r.jsonl': jsonl(rows) };
    const wide = JSON.parse(run(['analyze', 'r.jsonl', '--confidence', '0.99'], files).out).report;
    expect(wide.confidence).toBe(0.99);
    expect(wide.halfWidth).toBeCloseTo(analyzeEval(rows, { confidence: 0.99 }).halfWidth, 12);
    const refused = run(['analyze', 'r.jsonl', '--score-range=0,0.001'], files);
    expect(refused.code).toBe(2);
    expect(JSON.parse(refused.err).error.code).toBe('score_out_of_range');
  });

  it('exits 2 with the library refusal on unbalanced data, and runs it with --trim', () => {
    const files = { 'r.jsonl': jsonl(rows.slice(1)) };
    const refused = run(['analyze', 'r.jsonl'], files);
    expect(refused.code).toBe(2);
    expect(refused.out).toBe('');
    expect(JSON.parse(refused.err).error.code).toBe('unbalanced_runs');

    const trimmed = run(['analyze', 'r.jsonl', '--trim'], files);
    expect(trimmed.code).toBe(0);
    const parsed = JSON.parse(trimmed.out);
    expect(parsed.report.design).toMatchObject({ n: 20, k: 2, m: 1 });
    expect(parsed.trimmed.runsPerItem).toBe(2);
    expect(parsed.trimmed.dropped.observations).toBe(19);
    expect(parsed.trimmed.observations).toBeUndefined();
  });

  it('reads the shipped Inspect style example', () => {
    const { code, out } = run(['analyze', 'baseline.jsonl'], { 'baseline.jsonl': example('baseline.jsonl') });
    expect(code).toBe(0);
    expect(JSON.parse(out).report.design).toMatchObject({ n: 12, k: 3, m: 1, observations: 36 });
  });
});

describe('compare', () => {
  const a = clustered({ n: 40, k: 2, icc: 0.7, within: 0.3 });
  const better = a.map((row, index) => ({ ...row, score: row.score + 2 + (index % 5) * 0.1 }));
  const files = { 'a.jsonl': jsonl(a), 'b.jsonl': jsonl(better) };

  it('prints the same result compareSystems returns', () => {
    const { code, out } = run(['compare', 'a.jsonl', 'b.jsonl', '--margin', '0.5'], files);
    expect(code).toBe(0);
    const parsed = JSON.parse(out);
    expect(parsed.result).toEqual(JSON.parse(JSON.stringify(compareSystems(a, better, { equivalenceMargin: 0.5 }))));
    expect(parsed.result.outcome).toBe('b_better');
    expect(parsed.failed).toBe(false);
  });

  it('exits 1 only when the outcome is listed in --fail-on', () => {
    expect(run(['compare', 'a.jsonl', 'b.jsonl', '--margin', '0.5', '--fail-on', 'unstable,b_better'], files).code).toBe(1);
    expect(run(['compare', 'a.jsonl', 'b.jsonl', '--margin', '0.5', '--fail-on', 'unstable,a_better'], files).code).toBe(0);
    const failed = run(['compare', 'b.jsonl', 'a.jsonl', '--margin=0.5', '--fail-on=a_better'], files);
    expect(failed.code).toBe(1);
    expect(JSON.parse(failed.out).failed).toBe(true);
  });

  it('honours --unpaired', () => {
    const { out } = run(['compare', 'a.jsonl', 'b.jsonl', '--margin', '0.5', '--unpaired'], files);
    expect(JSON.parse(out).result.pairing).toBe('none');
  });

  it('gates the shipped example as unstable instead of calling it a tie', () => {
    const shipped = { 'baseline.jsonl': example('baseline.jsonl'), 'candidate.jsonl': example('candidate.jsonl') };
    const argv = ['compare', 'candidate.jsonl', 'baseline.jsonl', '--margin', '0.05', '--fail-on', 'unstable,b_better'];
    // The candidate lost one epoch, so the untrimmed run is a refusal, not a verdict.
    expect(run(argv, shipped).code).toBe(2);
    const trimmed = run([...argv, '--trim'], shipped);
    const parsed = JSON.parse(trimmed.out);
    expect(parsed.trimmed.a.dropped.incompleteRuns + parsed.trimmed.a.dropped.surplusRuns).toBeGreaterThan(0);
    const direct = compareSystems(
      readObservations(shipped['candidate.jsonl']).filter((r) => Number(r.run) <= 2),
      readObservations(shipped['baseline.jsonl']).filter((r) => Number(r.run) <= 2),
      { equivalenceMargin: 0.05 },
    );
    expect(parsed.result.outcome).toBe(direct.outcome);
    expect(parsed.result.outcome).toBe('unstable');
    expect(trimmed.code).toBe(1);
  });
});

describe('usage errors', () => {
  it('exits 2 and says why', () => {
    const cases: string[][] = [
      ['compare', 'a', 'b'],
      ['compare', 'a', 'b', '--margin', 'wide'],
      ['compare', 'a', 'b', '--margin', '1', '--fail-on', 'worse'],
      ['analyze'],
      ['analyze', 'a', '--runs', '2'],
      ['analyze', 'a', '--nope'],
      ['frobnicate', 'a'],
      ['analyze', 'a', '--confidence'],
    ];
    for (const argv of cases) {
      const { code, out, err } = run(argv, { a: '[]', b: '[]' });
      expect(code, argv.join(' ')).toBe(2);
      expect(out).toBe('');
      expect(JSON.parse(err).error.code).toBe('usage');
    }
  });

  it('prints usage for --help with exit 0 and for no arguments with exit 2', () => {
    expect(run(['--help']).code).toBe(0);
    expect(run(['--help']).out).toContain('--fail-on');
    expect(run([]).code).toBe(2);
  });

  it('reports a library refusal for an empty file rather than a stack trace', () => {
    const { code, err } = run(['analyze', 'a'], { a: '' });
    expect(code).toBe(2);
    expect(JSON.parse(err).error.code).toBe('empty');
  });
});

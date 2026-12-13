/**
 * The command line entry point, kept free of process and fs so that it can
 * be tested as a plain function. bin.ts supplies the real ones.
 *
 * Output is one JSON document on stdout, because the consumer is a CI step
 * or an agent, and both would rather parse than scrape. Refusals go to
 * stderr as JSON with the same code the library throws.
 *
 * EXIT CODES
 *
 *   0  the analysis ran and no --fail-on outcome was hit
 *   1  the comparison landed on an outcome listed in --fail-on
 *   2  the input was refused, or the command line was wrong
 *
 * Keeping 1 and 2 apart matters in CI. "B regressed" and "the export was
 * broken" need different people.
 */

import { compareSystems, type CompareOutcome } from './compare.js';
import { EvalVarianceError, type Observation } from './dataset.js';
import { balanceObservations, readObservations, type BalanceResult, type FieldMap } from './ingest.js';
import { analyzeEval } from './variance.js';

export interface CliIo {
  /** Return the text of a file. The path "-" means standard input. */
  read: (path: string) => string;
  stdout: (text: string) => void;
  stderr: (text: string) => void;
}

export const USAGE = `eval-variance-budget analyze <results.jsonl> [options]
eval-variance-budget compare <a.jsonl> <b.jsonl> --margin <number> [options]

Rows are JSONL or one JSON array, one row per graded observation. Use "-" to
read standard input.

Options
  --trim                 trim unbalanced data to a balanced design and report what was removed
  --runs <n>             with --trim, runs to keep per item
  --drop-null-scores     remove rows with a null or absent score instead of refusing them
  --confidence <p>       two sided coverage, default 0.95
  --score-range <lo,hi>  refuse scores outside these bounds
  --item-field <name>    column holding the item id   (also --run-field, --judge-field, --score-field)
  --margin <number>      compare: smallest difference that would change a decision
  --unpaired             compare: treat the systems as independent samples
  --fail-on <outcomes>   compare: exit 1 on any of these, comma separated
                         (a_better, b_better, equivalent, unstable)

Exit codes: 0 ok, 1 a --fail-on outcome, 2 refused input or bad usage.
`;

const OUTCOMES: readonly CompareOutcome[] = ['a_better', 'b_better', 'equivalent', 'unstable'];
const FLAGS = new Set(['trim', 'drop-null-scores', 'unpaired', 'help']);
const VALUES = new Set(['runs', 'confidence', 'score-range', 'item-field', 'run-field', 'judge-field', 'score-field', 'margin', 'fail-on']);

function usage(message: string): EvalVarianceError {
  return new EvalVarianceError('usage', `${message} Run with --help to see the commands and options.`);
}

function number(name: string, raw: string): number {
  const value = Number(raw);
  if (raw.trim() === '' || !Number.isFinite(value)) throw usage(`--${name} needs a number but was given ${JSON.stringify(raw)}.`);
  return value;
}

function load(io: CliIo, path: string, opts: Map<string, string>, flags: Set<string>): { observations: Observation[]; balance?: BalanceResult } {
  const fields: FieldMap = {};
  for (const key of ['item', 'run', 'judge', 'score'] as const) {
    const value = opts.get(`${key}-field`);
    if (value !== undefined) fields[key] = value;
  }
  const observations = readObservations(io.read(path), { fields, dropNullScores: flags.has('drop-null-scores') });
  if (!flags.has('trim')) return { observations };
  const runs = opts.get('runs');
  const balance = balanceObservations(observations, runs === undefined ? {} : { runs: number('runs', runs) });
  return { observations: balance.observations, balance };
}

function summary(balance: BalanceResult): Omit<BalanceResult, 'observations'> {
  const { observations: _rows, ...rest } = balance;
  return rest;
}

/** Run the CLI against argv (without node and the script path) and return the exit code. */
export function runCli(argv: readonly string[], io: CliIo): number {
  try {
    const positional: string[] = [];
    const opts = new Map<string, string>();
    const flags = new Set<string>();
    for (let i = 0; i < argv.length; i++) {
      const arg = argv[i] as string;
      if (arg === '-h') {
        flags.add('help');
      } else if (arg.startsWith('--')) {
        const eq = arg.indexOf('=');
        const name = eq < 0 ? arg.slice(2) : arg.slice(2, eq);
        if (FLAGS.has(name) && eq < 0) {
          flags.add(name);
        } else if (VALUES.has(name)) {
          const value = eq < 0 ? argv[++i] : arg.slice(eq + 1);
          if (value === undefined) throw usage(`--${name} needs a value.`);
          opts.set(name, value);
        } else {
          throw usage(`Unknown option ${arg}.`);
        }
      } else {
        positional.push(arg);
      }
    }

    const command = positional[0];
    if (flags.has('help') || command === undefined) {
      io.stdout(USAGE);
      return command === undefined && !flags.has('help') ? 2 : 0;
    }

    const parse: { confidence?: number; scoreRange?: readonly [number, number] } = {};
    const confidence = opts.get('confidence');
    if (confidence !== undefined) parse.confidence = number('confidence', confidence);
    const range = opts.get('score-range');
    if (range !== undefined) {
      const parts = range.split(',');
      if (parts.length !== 2) throw usage(`--score-range needs two numbers separated by a comma but was given ${JSON.stringify(range)}.`);
      parse.scoreRange = [number('score-range', parts[0] as string), number('score-range', parts[1] as string)];
    }
    if (opts.has('runs') && !flags.has('trim')) throw usage('--runs only means something together with --trim.');

    if (command === 'analyze') {
      if (positional.length !== 2) throw usage('analyze takes exactly one results file.');
      const input = load(io, positional[1] as string, opts, flags);
      const report = analyzeEval(input.observations, parse);
      io.stdout(`${JSON.stringify({ command, ...(input.balance ? { trimmed: summary(input.balance) } : {}), report }, null, 2)}\n`);
      return 0;
    }

    if (command === 'compare') {
      if (positional.length !== 3) throw usage('compare takes exactly two results files, A then B.');
      const margin = opts.get('margin');
      if (margin === undefined) throw usage('compare needs --margin, the smallest score difference that would change what you ship. Without it an imprecise result cannot be told apart from a tie.');
      const failOn = (opts.get('fail-on') ?? '').split(',').map((s) => s.trim()).filter((s) => s !== '');
      for (const name of failOn) {
        if (!OUTCOMES.includes(name as CompareOutcome)) throw usage(`--fail-on lists ${JSON.stringify(name)}, which is not one of ${OUTCOMES.join(', ')}.`);
      }
      const a = load(io, positional[1] as string, opts, flags);
      const b = load(io, positional[2] as string, opts, flags);
      const result = compareSystems(a.observations, b.observations, {
        ...parse,
        equivalenceMargin: number('margin', margin),
        pairing: flags.has('unpaired') ? 'none' : 'item',
      });
      const trimmed = a.balance && b.balance ? { trimmed: { a: summary(a.balance), b: summary(b.balance) } } : {};
      const failed = failOn.includes(result.outcome);
      io.stdout(`${JSON.stringify({ command, ...trimmed, result, failed }, null, 2)}\n`);
      return failed ? 1 : 0;
    }

    throw usage(`Unknown command ${JSON.stringify(command)}.`);
  } catch (error) {
    if (error instanceof EvalVarianceError) {
      io.stderr(`${JSON.stringify({ error: { code: error.code, message: error.message } }, null, 2)}\n`);
      return 2;
    }
    throw error;
  }
}

/**
 * Getting real eval output into the shape the rest of the library needs.
 *
 * Two things stand between an eval harness and analyzeEval. The export is a
 * JSONL file whose columns are called something else (Inspect logs say `id`
 * and `epoch`, promptfoo says `testIdx`, a home grown harness says whatever
 * its author typed that day), and the data is not balanced, because some
 * generation timed out or some grader returned nothing.
 *
 * WHY TRIMMING IS A SEPARATE, LOUD STEP
 *
 * parseDesign refuses unbalanced data, and that refusal is correct. But a
 * refusal with no way forward gets worked around by hand, in a notebook,
 * with a filter nobody records. balanceObservations does the trim in one
 * documented way and returns exactly what it removed, so the choice is
 * visible in the output instead of buried upstream.
 *
 * It never fills a hole. A missing observation is removed together with the
 * rest of its run, never imputed, because an imputed score lands in a
 * variance component and narrows the interval.
 */

import { EvalVarianceError, IMPLICIT_JUDGE, type Observation } from './dataset.js';

/** Names of the columns to read, for exports that use none of the known aliases. */
export interface FieldMap {
  item?: string;
  run?: string;
  judge?: string;
  score?: string;
}

export interface ReadOptions {
  /** Explicit column names. Each one given replaces the alias search for that field. */
  fields?: FieldMap;
  /**
   * Drop rows whose score is null or absent instead of refusing them. The
   * result is usually unbalanced and needs balanceObservations afterwards.
   * Defaults to false, because a failed grading that vanishes quietly is how
   * an eval ends up reporting on the items its grader found easy.
   */
  dropNullScores?: boolean;
}

const ALIASES = {
  item: ['item', 'item_id', 'sample_id', 'id', 'test_id', 'testIdx'],
  run: ['run', 'run_id', 'epoch', 'repeat', 'trial', 'seed'],
  judge: ['judge', 'judge_id', 'grader', 'scorer'],
  score: ['score', 'value', 'pass', 'success'],
} as const;

/** Letter grades as Inspect writes them: correct, incorrect, partial, no answer. */
const LETTER_SCORES: Readonly<Record<string, number>> = { C: 1, I: 0, P: 0.5, N: 0 };

type Row = Record<string, unknown>;

function pick(row: Row, explicit: string | undefined, aliases: readonly string[]): unknown {
  if (explicit !== undefined) return row[explicit];
  for (const name of aliases) {
    if (row[name] !== undefined) return row[name];
  }
  return undefined;
}

function toScore(raw: unknown, where: string): number {
  if (typeof raw === 'number') return raw;
  if (typeof raw === 'boolean') return raw ? 1 : 0;
  if (typeof raw === 'string') {
    const letter = LETTER_SCORES[raw];
    if (letter !== undefined) return letter;
    const parsed = raw.trim() === '' ? Number.NaN : Number(raw);
    if (Number.isFinite(parsed)) return parsed;
  }
  throw new EvalVarianceError(
    'bad_score',
    `${where} has score ${JSON.stringify(raw)}, which is not a number, a boolean, a numeric string, or one of the letter grades C, I, P, N. Guessing a number for it would put an invented observation into the variance components. Map the grade to a number upstream, or name the right column with fields.score.`,
  );
}

function parseRows(text: string): { rows: unknown[]; where: (index: number) => string } {
  const trimmed = text.trim();
  if (trimmed.startsWith('[')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (error) {
      throw new EvalVarianceError(
        'bad_json',
        `The input starts with "[" but is not valid JSON (${(error as Error).message}). Pass either one JSON array of rows or JSONL with one row object per line.`,
      );
    }
    return { rows: parsed as unknown[], where: (index) => `Row ${index}` };
  }
  const rows: unknown[] = [];
  const lineOf: number[] = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = (lines[i] as string).trim();
    if (line === '') continue;
    try {
      rows.push(JSON.parse(line));
    } catch (error) {
      throw new EvalVarianceError(
        'bad_json',
        `Line ${i + 1} is not valid JSON (${(error as Error).message}). JSONL needs one complete row object per line, so a pretty printed export has to be passed as a single JSON array instead.`,
      );
    }
    lineOf.push(i + 1);
  }
  return { rows, where: (index) => `Line ${lineOf[index] as number}` };
}

/**
 * Read per observation eval results from JSONL or a JSON array.
 *
 * Column names are matched against common aliases (`id`, `sample_id`,
 * `epoch`, `grader`, `value`, and so on) unless `fields` names them. Scores
 * may be numbers, booleans, numeric strings, or Inspect letter grades.
 *
 * When no row carries a run id at all, repeats are numbered in order of
 * appearance within each (item, judge). When only some rows carry one, that
 * is refused, because the unnumbered rows cannot be matched to a repeat.
 */
export function readObservations(text: string, options: ReadOptions = {}): Observation[] {
  if (typeof text !== 'string') {
    throw new EvalVarianceError(
      'not_text',
      'readObservations takes the text of a JSONL file or a JSON array, but it was given something that is not a string. Read the file first and pass its contents, or pass rows straight to analyzeEval if they are already objects.',
    );
  }
  const fields = options.fields ?? {};
  const { rows, where } = parseRows(text);

  interface Pending {
    item: string;
    run: string | number | undefined;
    judge: string | undefined;
    score: number;
  }
  const pending: Pending[] = [];
  let withRun = 0;
  let firstWithoutRun = -1;

  for (let index = 0; index < rows.length; index++) {
    const row = rows[index];
    if (row === null || typeof row !== 'object' || Array.isArray(row)) {
      throw new EvalVarianceError(
        'bad_row',
        `${where(index)} is ${JSON.stringify(row)}, which is not a row object. Every row must be one graded observation with an item id and a score, because a bare number has no item to be clustered under.`,
      );
    }
    const record = row as Row;

    const rawItem = pick(record, fields.item, ALIASES.item);
    if ((typeof rawItem !== 'string' || rawItem.length === 0) && (typeof rawItem !== 'number' || !Number.isFinite(rawItem))) {
      throw new EvalVarianceError(
        'bad_item',
        `${where(index)} has no usable item id (found ${JSON.stringify(rawItem)}). Looked for ${fields.item !== undefined ? JSON.stringify(fields.item) : ALIASES.item.join(', ')}. Item ids define the clusters the standard error is computed over, so name the column with fields.item rather than letting rows fall into one cluster.`,
      );
    }

    const rawRun = pick(record, fields.run, ALIASES.run);
    if (rawRun !== undefined && rawRun !== null && typeof rawRun !== 'string' && typeof rawRun !== 'number') {
      throw new EvalVarianceError(
        'bad_run',
        `${where(index)} has run ${JSON.stringify(rawRun)}, which is neither a string nor a number. Run ids separate repeats of the same item, so use the repeat index or the generation id.`,
      );
    }
    const run = rawRun === null ? undefined : rawRun;

    const rawJudge = pick(record, fields.judge, ALIASES.judge);
    if (rawJudge !== undefined && rawJudge !== null && (typeof rawJudge !== 'string' || rawJudge.length === 0)) {
      throw new EvalVarianceError(
        'bad_judge',
        `${where(index)} has judge ${JSON.stringify(rawJudge)}, which is neither absent nor a non empty string. Omit the column for a single grader, or give every grader a stable id.`,
      );
    }

    const rawScore = pick(record, fields.score, ALIASES.score);
    if (rawScore === undefined || rawScore === null) {
      if (options.dropNullScores === true) continue;
      throw new EvalVarianceError(
        'missing_score',
        `${where(index)} (item ${JSON.stringify(rawItem)}) has no score. Looked for ${fields.score !== undefined ? JSON.stringify(fields.score) : ALIASES.score.join(', ')}. A failed grading is not a zero, and counting it as one moves the mean and the item variance together. Set dropNullScores to remove such rows and then balance what is left, or name the column with fields.score.`,
      );
    }

    if (run === undefined) {
      if (firstWithoutRun < 0) firstWithoutRun = index;
    } else {
      withRun++;
    }
    pending.push({
      item: String(rawItem),
      run,
      judge: rawJudge === undefined || rawJudge === null ? undefined : (rawJudge as string),
      score: toScore(rawScore, where(index)),
    });
  }

  if (withRun > 0 && firstWithoutRun >= 0) {
    throw new EvalVarianceError(
      'mixed_run_labelling',
      `${where(firstWithoutRun)} has no run id but other rows do. Numbering the unlabelled rows by position could attach them to a repeat they did not come from, which would misplace run variance. Label every row or none of them.`,
    );
  }

  const counters = new Map<string, number>();
  return pending.map((p) => {
    let run = p.run;
    if (run === undefined) {
      const key = JSON.stringify([p.item, p.judge ?? null]);
      run = (counters.get(key) ?? 0) + 1;
      counters.set(key, run);
    }
    const out: Observation = { item: p.item, run, score: p.score };
    if (p.judge !== undefined) out.judge = p.judge;
    return out;
  });
}

export interface BalanceOptions {
  /**
   * Runs to keep per item. Items with fewer complete runs are dropped.
   * Defaults to the smallest number of complete runs any surviving item has,
   * which keeps every item that has at least one.
   */
  runs?: number;
}

export interface BalanceResult {
  /** The balanced subset, in the original row order. */
  observations: Observation[];
  /** Runs kept per item. */
  runsPerItem: number;
  dropped: {
    /** Items removed entirely because they had too few complete runs. */
    items: string[];
    /** Runs removed because at least one judge never graded them. */
    incompleteRuns: number;
    /** Complete runs removed from items that had more than runsPerItem. */
    surplusRuns: number;
    /** Rows removed in total. */
    observations: number;
  };
  /** Fraction of the input rows that survived. */
  retained: number;
  /** What was done, in a sentence that can go straight into a report. */
  note: string;
}

/**
 * Trim an unbalanced dataset to the largest balanced design it contains
 * under one fixed rule, and report everything that was removed.
 *
 * A run counts only if every judge in the dataset graded it. Each item keeps
 * its first `runs` complete runs in order of appearance, and items with
 * fewer are dropped. Nothing is imputed.
 */
export function balanceObservations(observations: readonly Observation[], options: BalanceOptions = {}): BalanceResult {
  if (!Array.isArray(observations)) {
    throw new EvalVarianceError(
      'not_an_array',
      'Observations must be an array of rows. Balancing works by removing whole runs and whole items, which needs the individual observations rather than a summary. Pass one row per (item, run, judge).',
    );
  }
  const target = options.runs;
  if (target !== undefined && (!Number.isInteger(target) || target < 1)) {
    throw new EvalVarianceError(
      'bad_runs',
      `runs is ${String(target)}, and it must be a positive whole number of repeats to keep per item. Omit it to keep the largest count every item can supply.`,
    );
  }

  const judges = new Set<string>();
  const byItem = new Map<string, Map<string, Set<string>>>();
  for (let index = 0; index < observations.length; index++) {
    const row = observations[index];
    if (row === null || typeof row !== 'object') {
      throw new EvalVarianceError(
        'bad_row',
        `Row ${index} is not an object. Every row must be a { item, run, score } record, because the item and run ids decide which rows are removed together. Drop or repair the row.`,
      );
    }
    const judge = row.judge ?? IMPLICIT_JUDGE;
    judges.add(judge);
    const item = String(row.item);
    let runs = byItem.get(item);
    if (runs === undefined) {
      runs = new Map();
      byItem.set(item, runs);
    }
    const runKey = String(row.run);
    let seen = runs.get(runKey);
    if (seen === undefined) {
      seen = new Set();
      runs.set(runKey, seen);
    }
    seen.add(judge);
  }

  const complete = new Map<string, string[]>();
  let incompleteRuns = 0;
  let smallest = Infinity;
  for (const [item, runs] of byItem) {
    const kept: string[] = [];
    for (const [runKey, seen] of runs) {
      if (seen.size === judges.size) kept.push(runKey);
      else incompleteRuns++;
    }
    complete.set(item, kept);
    if (kept.length > 0 && kept.length < smallest) smallest = kept.length;
  }

  const runsPerItem = target ?? (Number.isFinite(smallest) ? smallest : 0);
  const keep = new Map<string, Set<string>>();
  const droppedItems: string[] = [];
  let surplusRuns = 0;
  for (const [item, kept] of complete) {
    if (runsPerItem === 0 || kept.length < runsPerItem) {
      droppedItems.push(item);
      continue;
    }
    surplusRuns += kept.length - runsPerItem;
    keep.set(item, new Set(kept.slice(0, runsPerItem)));
  }

  const out: Observation[] = [];
  for (const row of observations) {
    if (keep.get(String(row.item))?.has(String(row.run)) === true) out.push(row);
  }

  const removed = observations.length - out.length;
  const retained = observations.length === 0 ? 1 : out.length / observations.length;
  let note: string;
  if (removed === 0) {
    note = `The data was already balanced at ${runsPerItem} run${runsPerItem === 1 ? '' : 's'} per item, so nothing was removed.`;
  } else {
    const parts: string[] = [];
    if (incompleteRuns > 0) parts.push(`${incompleteRuns} run${incompleteRuns === 1 ? '' : 's'} that not every judge graded`);
    if (surplusRuns > 0) parts.push(`${surplusRuns} surplus run${surplusRuns === 1 ? '' : 's'} beyond the first ${runsPerItem} per item`);
    if (droppedItems.length > 0) parts.push(`${droppedItems.length} item${droppedItems.length === 1 ? '' : 's'} with fewer than ${Math.max(runsPerItem, 1)} complete run${runsPerItem > 1 ? 's' : ''}`);
    note = `Trimmed to ${keep.size} items by ${runsPerItem} run${runsPerItem === 1 ? '' : 's'} by removing ${parts.join(', ')}. ${removed} of ${observations.length} rows were dropped and none were imputed.`;
    if (droppedItems.length > 0) {
      note += ' Dropped items are rarely a random sample: the ones a system or grader fails on tend to be the hard ones, so the mean of what is left is biased towards the easy items and the interval does not cover that.';
    }
  }

  return {
    observations: out,
    runsPerItem,
    dropped: { items: droppedItems, incompleteRuns, surplusRuns, observations: removed },
    retained,
    note,
  };
}

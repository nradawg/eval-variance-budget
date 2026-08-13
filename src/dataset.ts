/**
 * The data model and the validator.
 *
 * Observations arrive in long form, one row per (item, run, judge). That
 * shape is load bearing. A wide table of items by runs forces a number into
 * every cell, so the moment a run fails or a judge times out somebody fills
 * the hole with a zero, a mean, or a repeat of the neighbouring cell. Every
 * one of those fillers lands in a variance component and changes the answer,
 * usually by shrinking the interval. Long form lets a missing observation
 * simply not exist, which means this module can see that it is missing and
 * say so.
 *
 * WHY RUNS ARE NESTED INSIDE ITEMS AND JUDGES ARE CROSSED WITH THEM
 *
 * "Run 3" of item A and "run 3" of item B are not the same thing. They are
 * two independent samples from the system, and nothing links them. Judges
 * are the opposite: judge "gpt-4o-grader" is the same grader everywhere it
 * appears, and its leniency shifts every score it touches. Those two facts
 * imply different variance structures, and getting them backwards moves the
 * standard error in opposite directions. Runs are therefore modelled as
 * nested within item, judges as crossed with item.
 *
 * WHY THE DESIGN MUST BE BALANCED
 *
 * The variance components here are recovered from expected mean squares,
 * which have closed forms only when every item has the same number of runs
 * and every run is seen by the same judges. Unbalanced data needs REML,
 * which is a different and much larger piece of software. Rather than run
 * the balanced formulas on unbalanced data and return a number that looks
 * fine, this module refuses and names the offending cells.
 */

/** One graded observation. */
export interface Observation {
  /** Stable id of the eval item, task, or prompt. */
  item: string;
  /** Id of this repeat of the system on this item. Unique within the item, and not meaningful across items. */
  run: string | number;
  /** Id of the grader. Omit it only if there is exactly one grader for the whole dataset. */
  judge?: string;
  /** The graded score. Any finite scale works, but it must be the same scale for every row. */
  score: number;
}

export interface ParseOptions {
  /**
   * Inclusive bounds the scores are expected to fall inside. Supplying this
   * catches the single most common data bug in eval pipelines, which is one
   * stage emitting 0 to 1 and another emitting 0 to 100.
   */
  scoreRange?: readonly [number, number];
}

/** Label used for the judge dimension when the caller never supplied one. */
export const IMPLICIT_JUDGE = '(unnamed judge)';

/** A validated, balanced n by k by m cube of scores. */
export interface Design {
  /** Item ids, in first appearance order. */
  items: readonly string[];
  /** runLabels[i] holds the k run ids of item i, in first appearance order. */
  runLabels: readonly (readonly string[])[];
  /** Judge ids, in first appearance order. */
  judges: readonly string[];
  /** Number of items. */
  n: number;
  /** Repeats per item. */
  k: number;
  /** Judges per run. */
  m: number;
  /** False when the caller omitted the judge field and a single judge was assumed. */
  judgesDeclared: boolean;
  /** n * k * m scores, laid out so that index (i, r, j) is i*k*m + r*m + j. */
  scores: Float64Array;
  /** n * k * m. */
  size: number;
  /** Unweighted mean of every score. Every cell carries equal weight because the design is balanced. */
  grandMean: number;
}

export class EvalVarianceError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(message);
    this.name = 'EvalVarianceError';
    this.code = code;
  }
}

function quote(values: readonly string[], limit = 5): string {
  const shown = values.slice(0, limit).map((v) => JSON.stringify(v)).join(', ');
  return values.length > limit ? `${shown}, and ${values.length - limit} more` : shown;
}

/**
 * Validate a long form dataset and fold it into a balanced cube.
 *
 * Throws EvalVarianceError on anything that would make the variance
 * decomposition quietly wrong.
 */
export function parseDesign(observations: readonly Observation[], options: ParseOptions = {}): Design {
  if (!Array.isArray(observations)) {
    throw new EvalVarianceError(
      'not_an_array',
      'Observations must be an array of rows. A variance decomposition has no meaning without the individual observations, because the whole point is to separate variation between items from variation within them. Pass one row per (item, run, judge) instead of a summary.',
    );
  }
  if (observations.length === 0) {
    throw new EvalVarianceError(
      'empty',
      'Observations is empty, so there is nothing to decompose. This usually means an upstream filter removed every row rather than that the eval produced no data. Check the filter, then pass at least two items.',
    );
  }

  const range = options.scoreRange;
  if (range !== undefined) {
    const [lo, hi] = range;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(lo < hi)) {
      throw new EvalVarianceError(
        'bad_score_range',
        `scoreRange must be two finite numbers with the low bound below the high bound, but it was [${String(lo)}, ${String(hi)}]. Fix the bounds or omit the option.`,
      );
    }
  }

  // Insertion ordered so that the cube layout is reproducible and diffable.
  const table = new Map<string, Map<string, Map<string, number>>>();
  const judgeOrder: string[] = [];
  const judgeSeen = new Set<string>();
  let sawNamedJudge = false;
  let sawUnnamedJudge = false;

  for (let index = 0; index < observations.length; index++) {
    const row = observations[index];
    if (row === null || typeof row !== 'object') {
      throw new EvalVarianceError(
        'bad_row',
        `Row ${index} is not an object. Every row must be a { item, run, score } record, because the item and run ids are what tell this module which observations are repeated measurements of the same thing. Drop or repair the row.`,
      );
    }
    if (typeof row.item !== 'string' || row.item.length === 0) {
      throw new EvalVarianceError(
        'bad_item',
        `Row ${index} has item ${JSON.stringify(row.item)}, which is not a non empty string. Item ids define the clusters that the standard error is computed over, so a blank id would silently merge unrelated tasks into one cluster and shrink the interval. Give every item a stable id.`,
      );
    }
    if (typeof row.run !== 'string' && typeof row.run !== 'number') {
      throw new EvalVarianceError(
        'bad_run',
        `Row ${index} has run ${JSON.stringify(row.run)}, which is neither a string nor a number. Run ids separate repeats of the same item, and without them repeats cannot be told apart from duplicates. Use the repeat index or the generation id.`,
      );
    }
    if (typeof row.run === 'number' && !Number.isFinite(row.run)) {
      throw new EvalVarianceError(
        'bad_run',
        `Row ${index} has run ${String(row.run)}, which is not a finite number. Use a finite index or a string id.`,
      );
    }
    if (typeof row.score !== 'number' || !Number.isFinite(row.score)) {
      throw new EvalVarianceError(
        'bad_score',
        `Row ${index} (item ${JSON.stringify(row.item)}) has score ${String(row.score)}, which is not a finite number. A single NaN propagates through every sum of squares and turns the whole report into NaN, and a NaN interval reads as "no evidence" when it actually means "broken input". Drop failed gradings explicitly or repair them.`,
      );
    }
    if (range !== undefined && (row.score < range[0] || row.score > range[1])) {
      throw new EvalVarianceError(
        'score_out_of_range',
        `Row ${index} (item ${JSON.stringify(row.item)}) has score ${row.score}, which is outside the declared range [${range[0]}, ${range[1]}]. Scores on two different scales in one dataset inflate item variance enormously and make the eval look far noisier than it is. Normalise the scores upstream or widen scoreRange deliberately.`,
      );
    }

    if (row.judge === undefined) {
      sawUnnamedJudge = true;
    } else if (typeof row.judge === 'string' && row.judge.length > 0) {
      sawNamedJudge = true;
    } else {
      throw new EvalVarianceError(
        'bad_judge',
        `Row ${index} has judge ${JSON.stringify(row.judge)}, which is neither omitted nor a non empty string. Omit the field entirely for a single grader, or give every grader a stable id.`,
      );
    }
    if (sawNamedJudge && sawUnnamedJudge) {
      throw new EvalVarianceError(
        'mixed_judge_labelling',
        `Row ${index} mixes rows that name a judge with rows that omit one. Treating the unnamed rows as a separate grader would invent a judge that does not exist, and folding them into a named grader would attribute one grader's scores to another. Label every row or none of them.`,
      );
    }

    const judge = row.judge ?? IMPLICIT_JUDGE;
    const runKey = String(row.run);

    if (!judgeSeen.has(judge)) {
      judgeSeen.add(judge);
      judgeOrder.push(judge);
    }

    let runs = table.get(row.item);
    if (runs === undefined) {
      runs = new Map();
      table.set(row.item, runs);
    }
    let cell = runs.get(runKey);
    if (cell === undefined) {
      cell = new Map();
      runs.set(runKey, cell);
    }
    if (cell.has(judge)) {
      throw new EvalVarianceError(
        'duplicate_cell',
        `Item ${JSON.stringify(row.item)}, run ${JSON.stringify(runKey)}, judge ${JSON.stringify(judge)} appears more than once (row ${index}). Either an export was concatenated twice or a run id was reused for two different generations. A duplicated cell reads as perfect agreement and pulls the residual variance towards zero, which narrows the interval. Deduplicate the export, or give the second generation its own run id.`,
      );
    }
    cell.set(judge, row.score);
  }

  const items = [...table.keys()];
  const n = items.length;
  if (n < 2) {
    throw new EvalVarianceError(
      'too_few_items',
      `The dataset contains ${n} item${n === 1 ? '' : 's'}, and item variance cannot be estimated from fewer than two. Repeating one item a hundred times measures how noisy the system is on that item and says nothing about the eval as a whole. Add items.`,
    );
  }

  const firstItem = items[0] as string;
  const firstRuns = table.get(firstItem) as Map<string, Map<string, number>>;
  const k = firstRuns.size;

  const wrongRunCount: string[] = [];
  for (const [item, runs] of table) {
    if (runs.size !== k) wrongRunCount.push(`${item} has ${runs.size}`);
  }
  if (wrongRunCount.length > 0) {
    throw new EvalVarianceError(
      'unbalanced_runs',
      `The design is unbalanced: item ${JSON.stringify(firstItem)} has ${k} run${k === 1 ? '' : 's'} but ${quote(wrongRunCount)}. The closed form expected mean squares this module uses are only valid on a balanced design, and applying them to unbalanced data biases the item variance towards whichever items were run most. Drop items down to a common number of runs, or fit a mixed model instead.`,
    );
  }

  const judges = judgeOrder;
  const m = judges.length;
  const missing: string[] = [];
  for (const [item, runs] of table) {
    for (const [runKey, cell] of runs) {
      if (cell.size !== m) {
        for (const judge of judges) {
          if (!cell.has(judge)) missing.push(`${item}/${runKey} is missing ${judge}`);
        }
      }
    }
  }
  if (missing.length > 0) {
    throw new EvalVarianceError(
      'unbalanced_judges',
      `Every run must be graded by every judge, but ${quote(missing)}. A judge that grades only some of the runs is confounded with whichever items it happened to see, so its estimated severity absorbs their difficulty and the judge variance comes out wrong in an unpredictable direction. Complete the grid, or restrict the dataset to the judges that graded everything.`,
    );
  }

  const size = n * k * m;
  const scores = new Float64Array(size);
  const runLabels: string[][] = [];
  let sum = 0;

  for (let i = 0; i < n; i++) {
    const item = items[i] as string;
    const runs = table.get(item) as Map<string, Map<string, number>>;
    const labels = [...runs.keys()];
    runLabels.push(labels);
    for (let r = 0; r < k; r++) {
      const cell = runs.get(labels[r] as string) as Map<string, number>;
      for (let j = 0; j < m; j++) {
        const score = cell.get(judges[j] as string) as number;
        scores[i * k * m + r * m + j] = score;
        sum += score;
      }
    }
  }

  return {
    items,
    runLabels,
    judges,
    n,
    k,
    m,
    judgesDeclared: sawNamedJudge,
    scores,
    size,
    grandMean: sum / size,
  };
}

/**
 * Read cell (i, r, j).
 *
 * The cast is safe by construction: parseDesign allocates exactly n*k*m
 * slots and writes every one of them before returning, and nothing mutates
 * the array afterwards. It exists only because noUncheckedIndexedAccess
 * widens typed array reads to include undefined.
 */
export function cell(design: Design, i: number, r: number, j: number): number {
  return design.scores[i * design.k * design.m + r * design.m + j] as number;
}

/** Mean score of item i across all of its runs and judges. */
export function itemMeans(design: Design): number[] {
  const { n, k, m } = design;
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let r = 0; r < k; r++) for (let j = 0; j < m; j++) sum += cell(design, i, r, j);
    out.push(sum / (k * m));
  }
  return out;
}

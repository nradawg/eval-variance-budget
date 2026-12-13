/**
 * eval-variance-budget
 *
 * Decompose eval noise into judge, system, and item variance, size the next
 * run against those components, and report UNSTABLE as an outcome instead of
 * calling an imprecise result a tie.
 */

export {
  EvalVarianceError,
  IMPLICIT_JUDGE,
  cell,
  itemMeans,
  parseDesign,
  type Design,
  type Observation,
  type ParseOptions,
} from './dataset.js';

export {
  analyzeEval,
  meanVariance,
  studentTCdf,
  tCritical,
  type AnalyzeOptions,
  type PrecisionFloors,
  type StabilityReport,
  type VarianceComponents,
} from './variance.js';

export {
  planRuns,
  type CostModel,
  type PlanDesign,
  type PlanLimits,
  type PlanRequest,
  type PlanResult,
  type RepeatCurveRow,
} from './plan.js';

export {
  compareSystems,
  type CompareOptions,
  type CompareOutcome,
  type CompareResult,
} from './compare.js';

export {
  balanceObservations,
  readObservations,
  type BalanceOptions,
  type BalanceResult,
  type FieldMap,
  type ReadOptions,
} from './ingest.js';

export { runCli, USAGE, type CliIo } from './cli.js';

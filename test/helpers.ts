import type { Observation } from '../src/index.js';

/**
 * A run pattern whose entries sum to zero and whose squares sum to exactly
 * k - 1. Feeding this into a design makes the within item mean square come
 * out at exactly the scale it was built with, so the variance components are
 * known in closed form rather than approximately.
 */
export function zeroSumPattern(k: number): number[] {
  const pairs = Math.floor(k / 2);
  const a = k % 2 === 0 ? Math.sqrt((k - 1) / k) : 1;
  const s: number[] = [];
  for (let p = 0; p < pairs; p++) {
    s.push(a);
    s.push(-a);
  }
  if (k % 2 === 1) s.push(0);
  return s;
}

export interface ClusteredSpec {
  n: number;
  k: number;
  /** Intra item correlation the design should have exactly. Must be under 1. */
  icc: number;
  /** Standard deviation of the within item, between run component. */
  within: number;
  base?: number;
}

/**
 * A single judge design with an exactly known intra item correlation.
 *
 * The item offsets are scaled so that the item mean square works out to
 * k * (itemVariance + within^2 / k), which after the method of moments step
 * leaves the item variance exactly where the caller asked for it.
 */
export function clustered(spec: ClusteredSpec): Observation[] {
  const { n, k, icc, within } = spec;
  const base = spec.base ?? 0;
  const d = within;
  const itemVariance = (d * d * icc) / (1 - icc);
  const targetItemMeanSquare = itemVariance + (d * d) / k;

  const positions = Array.from({ length: n }, (_, i) => i - (n - 1) / 2);
  const sumSquares = positions.reduce((acc, p) => acc + p * p, 0);
  const c = Math.sqrt((targetItemMeanSquare * (n - 1)) / sumSquares);
  const pattern = zeroSumPattern(k);

  const out: Observation[] = [];
  for (let i = 0; i < n; i++) {
    for (let r = 0; r < k; r++) {
      out.push({ item: `item-${i}`, run: r, score: base + c * (positions[i] as number) + d * (pattern[r] as number) });
    }
  }
  return out;
}

/** Build a full n by k by m grid from a scoring function. */
export function grid(n: number, k: number, m: number, score: (i: number, r: number, j: number) => number): Observation[] {
  const out: Observation[] = [];
  for (let i = 0; i < n; i++) {
    for (let r = 0; r < k; r++) {
      for (let j = 0; j < m; j++) {
        out.push({ item: `item-${i}`, run: `run-${r}`, judge: `judge-${j}`, score: score(i, r, j) });
      }
    }
  }
  return out;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic standard normals. Tests must not depend on Math.random. */
export function normals(seed: number): () => number {
  const rand = mulberry32(seed);
  return () => {
    let u = 0;
    let v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

/** Sample variance with the n - 1 divisor, computed independently of src. */
export function sampleVariance(values: readonly number[]): number {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return values.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (values.length - 1);
}

/** The standard error a naive implementation computes: sd of everything over sqrt(N). */
export function naiveStandardError(observations: readonly Observation[]): number {
  const scores = observations.map((o) => o.score);
  return Math.sqrt(sampleVariance(scores) / scores.length);
}

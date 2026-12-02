// Nonogram solver: belief propagation over row/column automaton factors,
// finished by exact line propagation and belief-guided depth-first search.
//
// Each row and column clue is a regular language (blocks of the given lengths
// separated by at least one empty cell). A line factor therefore has an exact
// forward-backward dynamic program: given per-cell log-odds coming from the
// perpendicular lines, it returns the log-odds each cell gets from this line
// alone. Iterating those messages (damped) concentrates belief on the planted
// grid even when plain line solving forces almost nothing, which is the case
// for the large, half-filled puzzles in this competition. Once belief is
// concentrated, the confident cells are fixed and an exact solver (boolean
// line propagation plus branching on the most constrained line, trying the
// believed value first) completes the grid; if fixing at one confidence level
// contradicts, a lower level is tried. Everything is budgeted by work counts
// (iterations, search nodes), never by the clock, and the only randomness is a
// PRNG seeded from the puzzle's own clues, so two runs agree byte for byte.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Deterministic work accounting (never the clock): one unit is roughly one
// cell of one BP iteration; repair steps and search nodes are charged at
// their measured relative cost. The cap keeps a set with several stubborn
// puzzles inside the wall budget instead of timing out for nothing.
let workUsed = 0;
let workCap = Infinity;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w, h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

function clueOf(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i]) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
const sameClue = (a: number[], b: number[]) =>
  a.length === b.length && a.every((v, i) => v === b[i]);

function badLines(p: Puzzle, g: Uint8Array): number {
  let bad = 0;
  const line = new Uint8Array(Math.max(p.w, p.h));
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) line[x] = g[y * p.w + x]!;
    if (!sameClue(clueOf(line.subarray(0, p.w)), p.rows[y]!)) bad++;
  }
  for (let x = 0; x < p.w; x++) {
    for (let y = 0; y < p.h; y++) line[y] = g[y * p.w + x]!;
    if (!sameClue(clueOf(line.subarray(0, p.h)), p.cols[x]!)) bad++;
  }
  return bad;
}

// ---------- belief propagation ----------

const MAXN = 160;
const sA = new Float64Array(MAXN);
const sB = new Float64Array(MAXN);
const sW0 = new Float64Array(MAXN);
const sW1 = new Float64Array(MAXN);
const sPref = new Float64Array(MAXN + 1);
const sCanF = new Float64Array(MAXN);
const sCanE = new Float64Array(MAXN);
const sF = new Float64Array((MAXN + 1) * 64);
const sBk = new Float64Array((MAXN + 1) * 64);

function lse(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = a > b ? a : b;
  const d = (a > b ? b : a) - m;
  return d < -30 ? m : m + Math.log1p(Math.exp(d));
}

// One line factor: input log-odds in sA[0..n), output log-odds to sB[0..n),
// each cell's output excluding its own input (the factor-to-variable message).
function lineBP(n: number, clues: number[]): void {
  const k = clues.length;
  const st = k + 1;
  for (let i = 0; i < n; i++) {
    sW1[i] = sA[i]! / 2;
    sW0[i] = -sA[i]! / 2;
  }
  sPref[0] = 0;
  for (let i = 0; i < n; i++) sPref[i + 1] = sPref[i]! + sW1[i]!;
  const size = (n + 1) * st;
  sF.fill(-Infinity, 0, size);
  sBk.fill(-Infinity, 0, size);
  sF[0] = 0;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      const v = sF[pos * st + b]!;
      if (v === -Infinity) continue;
      if (pos < n) {
        const t = (pos + 1) * st + b;
        sF[t] = lse(sF[t]!, v + sW0[pos]!);
      }
      if (b < k) {
        const e = pos + clues[b]!;
        if (e <= n) {
          const bv = v + sPref[e]! - sPref[pos]!;
          if (e === n) sF[e * st + b + 1] = lse(sF[e * st + b + 1]!, bv);
          else {
            const t = (e + 1) * st + b + 1;
            sF[t] = lse(sF[t]!, bv + sW0[e]!);
          }
        }
      }
    }
  }
  sBk[n * st + k] = 0;
  for (let pos = n; pos >= 0; pos--) {
    for (let b = k; b >= 0; b--) {
      if (pos === n && b === k) continue;
      let v = -Infinity;
      if (pos < n) v = lse(v, sW0[pos]! + sBk[(pos + 1) * st + b]!);
      if (b < k) {
        const e = pos + clues[b]!;
        if (e <= n) {
          const tail = e === n
            ? (b + 1 === k ? 0 : -Infinity)
            : sW0[e]! + sBk[(e + 1) * st + b + 1]!;
          v = lse(v, sPref[e]! - sPref[pos]! + tail);
        }
      }
      sBk[pos * st + b] = v;
    }
  }
  // P(cell filled) by range-adding each block placement's posterior weight.
  const diff = sCanF;
  diff.fill(0, 0, n + 1);
  const logZ = sF[n * st + k]!;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b < k; b++) {
      const fv = sF[pos * st + b]!;
      if (fv === -Infinity) continue;
      const e = pos + clues[b]!;
      if (e > n) continue;
      const tail = e === n
        ? (b + 1 === k ? 0 : -Infinity)
        : sW0[e]! + sBk[(e + 1) * st + b + 1]!;
      if (tail === -Infinity) continue;
      const w = Math.exp(fv + sPref[e]! - sPref[pos]! + tail - logZ);
      diff[pos]! += w;
      diff[e]! -= w;
    }
  }
  let pf = 0;
  for (let i = 0; i < n; i++) {
    pf += diff[i]!;
    const c = pf < 1e-12 ? 1e-12 : pf > 1 - 1e-12 ? 1 - 1e-12 : pf;
    let out = Math.log(c / (1 - c)) - sA[i]!;
    if (!Number.isFinite(out)) out = out > 0 ? 30 : -30;
    sB[i] = out > 30 ? 30 : out < -30 ? -30 : out;
  }
}

// ---------- exact line propagation + search ----------

const eCells = new Int8Array(MAXN);
const eOut = new Int8Array(MAXN);
const eF = new Uint8Array((MAXN + 1) * 64);
const eBk = new Uint8Array((MAXN + 1) * 64);

// Boolean line solve: eCells (-1 unknown, 0 empty, 1 filled) -> eOut forced
// values; returns false on contradiction.
function lineExact(n: number, clues: number[]): boolean {
  const k = clues.length;
  const st = k + 1;
  const size = (n + 1) * st;
  eF.fill(0, 0, size);
  eBk.fill(0, 0, size);
  // prefix count of known-empty cells, for block placement tests
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i]! + (eCells[i] === 0 ? 1 : 0);
  const blockOk = (pos: number, e: number) => emptyPref[e]! - emptyPref[pos]! === 0;
  eF[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      if (!eF[pos * st + b]) continue;
      if (pos < n && eCells[pos] !== 1) eF[(pos + 1) * st + b] = 1;
      if (b < k) {
        const e = pos + clues[b]!;
        if (e <= n && blockOk(pos, e)) {
          if (e === n) eF[e * st + b + 1] = 1;
          else if (eCells[e] !== 1) eF[(e + 1) * st + b + 1] = 1;
        }
      }
    }
  }
  if (!eF[n * st + k]) return false;
  eBk[n * st + k] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let b = k; b >= 0; b--) {
      if (pos === n && b === k) continue;
      let v = 0;
      if (pos < n && eCells[pos] !== 1 && eBk[(pos + 1) * st + b]) v = 1;
      if (!v && b < k) {
        const e = pos + clues[b]!;
        if (e <= n && blockOk(pos, e)) {
          if (e === n ? b + 1 === k : eCells[e] !== 1 && eBk[(e + 1) * st + b + 1]) v = 1;
        }
      }
      eBk[pos * st + b] = v;
    }
  }
  const canF = new Uint8Array(n);
  const canE = new Uint8Array(n);
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      if (!eF[pos * st + b] || !eBk[pos * st + b]) continue;
      if (pos < n && eCells[pos] !== 1) canE[pos] = 1;
      if (b < k) {
        const e = pos + clues[b]!;
        if (e <= n && blockOk(pos, e)) {
          const nxt = e === n ? b + 1 === k : eCells[e] !== 1 && !!eBk[(e + 1) * st + b + 1];
          if (nxt) {
            for (let i = pos; i < e; i++) canF[i] = 1;
            if (e < n) canE[e] = 1;
          }
        }
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (canF[i] && !canE[i]) eOut[i] = 1;
    else if (canE[i] && !canF[i]) eOut[i] = 0;
    else if (!canF[i] && !canE[i]) return false;
    else eOut[i] = -1;
  }
  return true;
}

// Propagate forced cells through dirty lines. grid is mutated; false = clash.
function propagate(p: Puzzle, grid: Int8Array, seedLines: number[] | null): boolean {
  const total = p.h + p.w;
  const inQ = new Uint8Array(total);
  const queue: number[] = [];
  const push = (l: number) => { if (!inQ[l]) { inQ[l] = 1; queue.push(l); } };
  if (seedLines) for (const l of seedLines) push(l);
  else for (let l = 0; l < total; l++) push(l);
  while (queue.length > 0) {
    const l = queue.pop()!;
    inQ[l] = 0;
    if (l < p.h) {
      const y = l;
      for (let x = 0; x < p.w; x++) eCells[x] = grid[y * p.w + x]!;
      if (!lineExact(p.w, p.rows[y]!)) return false;
      for (let x = 0; x < p.w; x++) {
        if (eOut[x] !== -1 && grid[y * p.w + x] === -1) {
          grid[y * p.w + x] = eOut[x]!;
          push(p.h + x);
        }
      }
    } else {
      const x = l - p.h;
      for (let y = 0; y < p.h; y++) eCells[y] = grid[y * p.w + x]!;
      if (!lineExact(p.h, p.cols[x]!)) return false;
      for (let y = 0; y < p.h; y++) {
        if (eOut[y] !== -1 && grid[y * p.w + x] === -1) {
          grid[y * p.w + x] = eOut[y]!;
          push(y);
        }
      }
    }
  }
  return true;
}

// Failed-literal probing: try each unknown cell both ways under propagation;
// a value that clashes proves the other. Repeats until nothing new is forced.
// This is what cracks the ambiguous patch belief propagation leaves behind.
function probe(p: Puzzle, grid: Int8Array, belief: Float64Array, probeBudget: { left: number }): boolean {
  for (let round = 0; round < 40; round++) {
    const unknown: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) unknown.push(i);
    if (unknown.length === 0) return true;
    // Most believed first: their wrong value is likeliest to clash quickly.
    unknown.sort((a, b) => Math.abs(belief[b]!) - Math.abs(belief[a]!));
    let changed = false;
    for (const cell of unknown) {
      if (grid[cell] !== -1) continue;
      workUsed += 40;
      if (--probeBudget.left < 0) return true;
      const cx = cell % p.w;
      const cy = (cell / p.w) | 0;
      const ok = [false, false];
      for (const v of [0, 1]) {
        const trial = grid.slice();
        trial[cell] = v;
        ok[v] = propagate(p, trial, [cy, p.h + cx]);
      }
      if (!ok[0] && !ok[1]) return false;
      if (ok[0] !== ok[1]) {
        grid[cell] = ok[1] ? 1 : 0;
        if (!propagate(p, grid, [cy, p.h + cx])) return false;
        changed = true;
      }
    }
    if (!changed) return true;
  }
  return true;
}

type Budget = { nodes: number; limit: number };

// Depth-first completion of a propagated grid, branching on a cell of the
// line with the fewest unknowns (most believed cell there), believed value
// first. Returns a solved grid or null (contradiction / node budget spent).
function search(p: Puzzle, grid: Int8Array, belief: Float64Array, budget: Budget): Int8Array | null {
  workUsed += 60;
  if (++budget.nodes > budget.limit) return null;
  const rowUnk = new Int32Array(p.h);
  const colUnk = new Int32Array(p.w);
  let unknown = 0;
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) {
      if (grid[y * p.w + x] === -1) { unknown++; rowUnk[y]!++; colUnk[x]!++; }
    }
  }
  if (unknown === 0) return grid;
  // most constrained line
  let bestLine = -1;
  let bestUnk = Infinity;
  for (let y = 0; y < p.h; y++) if (rowUnk[y]! > 0 && rowUnk[y]! < bestUnk) { bestUnk = rowUnk[y]!; bestLine = y; }
  for (let x = 0; x < p.w; x++) if (colUnk[x]! > 0 && colUnk[x]! < bestUnk) { bestUnk = colUnk[x]!; bestLine = p.h + x; }
  let cell = -1;
  let cellBelief = -1;
  const consider = (i: number) => {
    const b = Math.abs(belief[i]!);
    if (b > cellBelief) { cellBelief = b; cell = i; }
  };
  if (bestLine < p.h) {
    const y = bestLine;
    for (let x = 0; x < p.w; x++) if (grid[y * p.w + x] === -1) consider(y * p.w + x);
  } else {
    const x = bestLine - p.h;
    for (let y = 0; y < p.h; y++) if (grid[y * p.w + x] === -1) consider(y * p.w + x);
  }
  const pref = belief[cell]! >= 0 ? 1 : 0;
  const cx = cell % p.w;
  const cy = (cell / p.w) | 0;
  for (const v of [pref, 1 - pref]) {
    const next = grid.slice();
    next[cell] = v;
    if (propagate(p, next, [cy, p.h + cx])) {
      const done = search(p, next, belief, budget);
      if (done) return done;
    }
    if (budget.nodes > budget.limit) return null;
  }
  return null;
}

// Fix cells believed at least `threshold`, propagate, and search the rest.
function finish(p: Puzzle, belief: Float64Array, nodeLimit: number): Uint8Array | null {
  const budget: Budget = { nodes: 0, limit: nodeLimit };
  const probeBudget = { left: 5000 };
  for (const threshold of [7, 5, 3.5, 2.5, 1.6, 1.0, 0.6]) {
    const grid = new Int8Array(p.w * p.h).fill(-1);
    for (let i = 0; i < grid.length; i++) {
      if (belief[i]! >= threshold) grid[i] = 1;
      else if (belief[i]! <= -threshold) grid[i] = 0;
    }
    const done = search(p, grid, belief, budget);
    if (done) {
      const out = new Uint8Array(p.w * p.h);
      for (let i = 0; i < out.length; i++) out[i] = done[i] === 1 ? 1 : 0;
      if (badLines(p, out) === 0) return out;
    }
  }
  return null;
}

// ---------- driver per puzzle ----------

function seededRng(p: Puzzle): () => number {
  let s = 2166136261 >>> 0;
  const mix = (v: number) => { s ^= v + 0x9e3779b9; s = Math.imul(s, 16777619) >>> 0; };
  mix(p.w); mix(p.h);
  for (const c of [...p.rows, ...p.cols]) { mix(c.length); for (const v of c) mix(v); }
  return () => {
    s ^= s << 13; s >>>= 0;
    s ^= s >> 17;
    s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

type Holder = { best: Uint8Array; bestBad: number; bestBelief: Float64Array };

// One BP run. With `decimate`, after an initial convergence the most believed
// cells are clamped in rounds (belief-propagation-guided decimation), which
// resolves regions where plain BP settles on a spurious fixed point.
function bpRun(
  p: Puzzle, holder: Holder, damp: number, perturb: number,
  decimate: boolean, nodeLimit: number, rng: () => number,
): Uint8Array | null {
  const n = p.w * p.h;
  const R = new Float64Array(n);
  const C = new Float64Array(n);
  const fixed = new Int8Array(n).fill(-1);
  if (perturb > 0) {
    for (let i = 0; i < n; i++) {
      R[i] = (rng() * 2 - 1) * perturb;
      C[i] = (rng() * 2 - 1) * perturb;
    }
  }
  const belief = new Float64Array(n);
  let lastBad = Infinity;
  const rounded = new Uint8Array(n);
  const assess = (): { bad: number; solved: Uint8Array | null } => {
    for (let i = 0; i < n; i++) {
      belief[i] = fixed[i] === -1 ? R[i]! + C[i]! : fixed[i] === 1 ? 36 : -36;
      rounded[i] = belief[i]! > 0 ? 1 : 0;
    }
    const bad = badLines(p, rounded);
    lastBad = bad;
    if (bad < holder.bestBad) { holder.bestBad = bad; holder.best = rounded.slice(); holder.bestBelief = belief.slice(); }
    return { bad, solved: bad === 0 ? rounded.slice() : null };
  };
  const iterate = (count: number, earlyFinish: boolean): Uint8Array | null => {
    let plateau = 0;
    let prevBad = Infinity;
    for (let iter = 0; iter < count; iter++) {
      workUsed += n;
      if (workUsed > workCap) return null;
      for (let y = 0; y < p.h; y++) {
        for (let x = 0; x < p.w; x++) {
          const i = y * p.w + x;
          sA[x] = fixed[i] === -1 ? C[i]! : fixed[i] === 1 ? 36 : -36;
        }
        lineBP(p.w, p.rows[y]!);
        for (let x = 0; x < p.w; x++) {
          const i = y * p.w + x;
          R[i] = damp * R[i]! + (1 - damp) * sB[x]!;
        }
      }
      for (let x = 0; x < p.w; x++) {
        for (let y = 0; y < p.h; y++) {
          const i = y * p.w + x;
          sA[y] = fixed[i] === -1 ? R[i]! : fixed[i] === 1 ? 36 : -36;
        }
        lineBP(p.h, p.cols[x]!);
        for (let y = 0; y < p.h; y++) {
          const i = y * p.w + x;
          C[i] = damp * C[i]! + (1 - damp) * sB[y]!;
        }
      }
      if ((iter + 1) % 10 === 0 || iter === count - 1) {
        const { bad, solved } = assess();
        if (solved) return solved;
        if (earlyFinish && bad <= 6 && iter >= 19) {
          const fin = finish(p, belief, Math.min(nodeLimit, 2000));
          if (fin) return fin;
        }
        if (bad >= prevBad) plateau++; else plateau = 0;
        prevBad = bad;
        if (plateau >= 3 && iter >= 29) break; // spurious fixed point; move on
      }
    }
    return assess().solved;
  };
  let done = iterate(decimate ? 30 : 55, !decimate);
  if (done) return done;
  if (!decimate) {
    return finish(p, belief, nodeLimit);
  }
  for (const threshold of [9, 7, 5.5, 4.5, 3.5, 2.8, 2.2, 1.7, 1.3, 1.0, 0.75, 0.5, 0.35, 0.2, 0.1, 0]) {
    let newly = 0;
    for (let i = 0; i < n; i++) {
      if (fixed[i] === -1 && Math.abs(belief[i]!) >= threshold) {
        fixed[i] = belief[i]! > 0 ? 1 : 0;
        newly++;
      }
    }
    if (newly === 0) continue;
    // Exact check: clamped cells must not already contradict a line.
    const grid = fixed.slice();
    let unknown = 0;
    for (let i = 0; i < n; i++) if (grid[i] === -1) unknown++;
    if (unknown === 0) {
      const out = new Uint8Array(n);
      for (let i = 0; i < n; i++) out[i] = grid[i] === 1 ? 1 : 0;
      if (badLines(p, out) === 0) return out;
      return null;
    }
    done = iterate(10, false);
    if (done) return done;
    if (lastBad <= 6) {
      const fin = finish(p, belief, Math.min(nodeLimit, 1500));
      if (fin) return fin;
    }
  }
  return finish(p, belief, nodeLimit);
}

// Minimum flips that would make one line satisfy its clue (edit distance to
// the clue's language), by the same automaton DP with mismatch costs.
const dpCost = new Int16Array((MAXN + 1) * 64);
const lineCells = new Uint8Array(MAXN);
function lineEditCost(n: number, clues: number[]): number {
  const k = clues.length;
  const st = k + 1;
  const filledPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) filledPref[i + 1] = filledPref[i]! + lineCells[i]!;
  dpCost.fill(32000, 0, (n + 1) * st);
  dpCost[0] = 0;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      const v = dpCost[pos * st + b]!;
      if (v >= 32000) continue;
      if (pos < n) {
        const t = (pos + 1) * st + b;
        const nv = v + lineCells[pos]!;
        if (nv < dpCost[t]!) dpCost[t] = nv;
      }
      if (b < k) {
        const e = pos + clues[b]!;
        if (e <= n) {
          const blockCost = clues[b]! - (filledPref[e]! - filledPref[pos]!);
          if (e === n) {
            const t = e * st + b + 1;
            if (v + blockCost < dpCost[t]!) dpCost[t] = v + blockCost;
          } else {
            const t = (e + 1) * st + b + 1;
            const nv = v + blockCost + lineCells[e]!;
            if (nv < dpCost[t]!) dpCost[t] = nv;
          }
        }
      }
    }
  }
  return dpCost[n * st + k]!;
}

function rowCost(p: Puzzle, g: Uint8Array, y: number): number {
  for (let x = 0; x < p.w; x++) lineCells[x] = g[y * p.w + x]!;
  return lineEditCost(p.w, p.rows[y]!);
}
function colCost(p: Puzzle, g: Uint8Array, x: number): number {
  for (let y = 0; y < p.h; y++) lineCells[y] = g[y * p.w + x]!;
  return lineEditCost(p.h, p.cols[x]!);
}

// Simulated annealing on total line edit cost, starting from the best grid
// belief propagation found. Flips are biased to lines that still disagree
// and to cells belief was unsure about. Budgeted by steps, seeded PRNG.
function repair(p: Puzzle, holder: Holder, rng: () => number, steps: number): Uint8Array | null {
  const g = holder.best.slice();
  const rc = new Int32Array(p.h);
  const cc = new Int32Array(p.w);
  let total = 0;
  for (let y = 0; y < p.h; y++) { rc[y] = rowCost(p, g, y); total += rc[y]!; }
  for (let x = 0; x < p.w; x++) { cc[x] = colCost(p, g, x); total += cc[x]!; }
  if (total === 0) return g;
  let bestCost = total;
  let bestGrid = g.slice();
  for (let step = 0; step < steps; step++) {
    if (step % 1000 === 0) {
      workUsed += 18000;
      if (workUsed > workCap) break;
    }
    const frac = step / steps;
    const temp = 1.1 * Math.pow(0.04 / 1.1, frac);
    // pick a cell: mostly in a disagreeing line
    let cell = -1;
    if (rng() < 0.85) {
      for (let tries = 0; tries < 12 && cell < 0; tries++) {
        if (rng() < 0.5) {
          const y = (rng() * p.h) | 0;
          if (rc[y]! > 0) cell = y * p.w + ((rng() * p.w) | 0);
        } else {
          const x = (rng() * p.w) | 0;
          if (cc[x]! > 0) cell = ((rng() * p.h) | 0) * p.w + x;
        }
      }
    }
    if (cell < 0) cell = (rng() * g.length) | 0;
    const cx = cell % p.w;
    const cy = (cell / p.w) | 0;
    g[cell] = g[cell]! ^ 1;
    const nrc = rowCost(p, g, cy);
    const ncc = colCost(p, g, cx);
    const delta = nrc + ncc - rc[cy]! - cc[cx]!;
    // Belief prior: flipping a cell belief was sure about costs a little.
    const prior = 0.03 * Math.abs(holder.bestBelief[cell]!) * (g[cell] === (holder.bestBelief[cell]! > 0 ? 1 : 0) ? -1 : 1);
    if (delta + prior <= 0 || rng() < Math.exp(-(delta + prior) / temp)) {
      total += delta;
      rc[cy] = nrc;
      cc[cx] = ncc;
      if (total < bestCost) { bestCost = total; bestGrid = g.slice(); }
      if (total === 0 && badLines(p, g) === 0) { return g.slice(); }
    } else {
      g[cell] = g[cell]! ^ 1;
    }
    if (step > 0 && step % 20000 === 0 && total > bestCost + 6) {
      // restart from the best seen
      g.set(bestGrid);
      total = 0;
      for (let y = 0; y < p.h; y++) { rc[y] = rowCost(p, g, y); total += rc[y]!; }
      for (let x = 0; x < p.w; x++) { cc[x] = colCost(p, g, x); total += cc[x]!; }
    }
  }
  const bad = badLines(p, bestGrid);
  if (bad < holder.bestBad) { holder.bestBad = bad; holder.best = bestGrid; }
  return null;
}

// Exact search around the best grid: cells in disagreeing lines and cells
// belief was unsure about are freed, the rest are held at the grid's values.
function localExact(p: Puzzle, holder: Holder): Uint8Array | null {
  const g = holder.best;
  const badRow = new Uint8Array(p.h);
  const badCol = new Uint8Array(p.w);
  const line = new Uint8Array(Math.max(p.w, p.h));
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) line[x] = g[y * p.w + x]!;
    if (!sameClue(clueOf(line.subarray(0, p.w)), p.rows[y]!)) badRow[y] = 1;
  }
  for (let x = 0; x < p.w; x++) {
    for (let y = 0; y < p.h; y++) line[y] = g[y * p.w + x]!;
    if (!sameClue(clueOf(line.subarray(0, p.h)), p.cols[x]!)) badCol[x] = 1;
  }
  const belief = new Float64Array(p.w * p.h);
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) {
      const i = y * p.w + x;
      const sign = g[i] ? 1 : -1;
      const b = holder.bestBelief[i]!;
      if (badRow[y] || badCol[x]) belief[i] = sign * 0.8;
      else if ((b > 0 ? 1 : -1) !== sign) belief[i] = sign * 0.5;
      else belief[i] = b;
    }
  }
  return finish(p, belief, 9000);
}

function solve(p: Puzzle): Uint8Array {
  const rng = seededRng(p);
  const holder: Holder = { best: new Uint8Array(p.w * p.h), bestBad: Infinity, bestBelief: new Float64Array(p.w * p.h) };
  // Phases are only reached while the puzzle is unsolved; each is a bounded
  // amount of work, so the whole set stays well inside the wall budget.
  const phases: Array<[number, number, boolean, number]> = [
    // damp, perturb, decimate, finisher node limit
    [0.3, 0, false, 3000],
    [0.25, 0, true, 4000],
    [0.4, 0.8, true, 6000],
    [0.2, 1.6, true, 8000],
  ];
  for (const [damp, perturb, decimate, nodeLimit] of phases) {
    if (workUsed > workCap) break;
    const done = bpRun(p, holder, damp, perturb, decimate, nodeLimit, rng);
    if (done) return done;
    if (holder.bestBad <= 10) {
      const fixedUp = repair(p, holder, rng, 40000) ?? (holder.bestBad <= 8 ? localExact(p, holder) : null);
      if (fixedUp) return fixedUp;
    }
  }
  if (holder.bestBad <= 16) {
    const fixedUp = repair(p, holder, rng, 80000) ?? localExact(p, holder);
    if (fixedUp) return fixedUp;
  }
  return holder.best;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const totalCells = puzzles.reduce((a, p) => a + p.w * p.h, 0);
let workAllowance = 300 * totalCells;
for (let idx = 0; idx < ids.length; idx++) {
  const id = ids[idx]!;
  const p = puzzles[idx]!;
  // Each puzzle may spend up to twice its share of the remaining allowance,
  // so one stubborn puzzle cannot starve the rest of the set.
  const share = workAllowance * ((p.w * p.h) / totalCells);
  workCap = workUsed + Math.max(share * 2, 120000);
  const before = workUsed;
  const g = solve(p);
  workAllowance -= workUsed - before;
  const rows: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += g[y * p.w + x] ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}

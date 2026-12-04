// Nonogram solver: one program answers 10 puzzles in a single run.
//
// Strategy (deterministic, work-budgeted, no wall clock anywhere):
//   Small/medium puzzles (area <= 2,500):
//     1. Exact line solving by forward/backward DP over block placements.
//     2. Fixed-point propagation over dirty rows/columns.
//     3. Probing: every unknown cell tried both ways; a value that
//        contradicts is ruled out, cells both trials agree on are set.
//     4. Depth-first search with probing at every node; branch on the
//        first unknown cell of the row/column with the fewest unknowns,
//        FILLED first, then EMPTY.
//   Big puzzles (area > 2,500, the 60-70 tier): line solving, then
//     belief propagation on the row/column factor graph for cell
//     marginals, threshold to a full grid, greedy descent on the
//     line-distance energy, a plateau DFS over improving/neutral
//     flips (small uphill allowance) to escape local minima, and —
//     if the plateau fails — a beam search over improving/neutral
//     flips that explores many flat paths in parallel (this cracks
//     puzzles the plateau DFS cannot, e.g. practice i010).
//   Round-3 fixes (4 Dec 2026, after the submitted entry TIMED OUT
//   on the server at 60.012 s): BP damping 0.3 -> 0.15 (same beliefs,
//   ~30% less BP time); a BP filter (0.95) in plateau + beam skips
//   flips BP is near-certain against — this prunes pure-noise
//   candidates, so the plateau solves i007 in 626 nodes instead of
//   1065 and the beam needs 65 expansions for i010 instead of 8325;
//   plateau stops after 1200 nodes without improvement (i007 solves
//   at node 1065, so the limit stays above that); the beam starts
//   from the plateau's best grid (not the greedy grid) and its
//   expansion cap is 8000; beam candidates are lightweight records
//   (grids materialized only for survivors). Total wall on this VM:
//   ~13 s (was 34.6 s) for grade-local 900,000 on practice.
// Work is counted in line solves (small puzzles) and plateau nodes
// (big puzzles) and capped per puzzle; if the budget runs out the best
// partial grid is written out (unknown -> '.'), so the answer is
// always format-valid.
//
// Grid cells: 0 unknown, 1 filled, 2 empty. Row-major Int8Array.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solver: exact DP over the placements of `clue` in `line`.
// Writes into `out` every cell all consistent placements agree on
// (FILLED / EMPTY / UNKNOWN) and returns false iff no placement fits.
// `s` is scratch space, allocated once per puzzle and reused.
// ---------------------------------------------------------------------------
function solveLine(line, clue, out, s) {
  const L = line.length;
  const k = clue.length;
  const eb = s.emptyBefore; // eb[i] = #EMPTY in line[0..i)
  const fb = s.filledBefore; // fb[i] = #FILLED in line[0..i)
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => eb[b] - eb[a] === 0;
  const noFilled = (a, b) => fb[b] - fb[a] === 0;

  // fwd[j][i]: blocks 0..j-1 fit inside line[0..i).
  const W1 = L + 1;
  const fwd = s.fwd;
  // Boundary cells fwd[j][0] (j >= 1 blocks cannot fit in an empty
  // prefix) are never written by the loop below, so zero them here:
  // the scratch arrays are reused across calls.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      // Cell i-1 left empty: first j blocks fit in [0, i-1).
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      // Block j-1 ends exactly at i.
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) {
          if (fwd[st] === 1) ok = 1;
        } else if (st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1) {
          ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit inside line[i..L).
  const W2 = L + 2;
  const bwd = s.bwd;
  // Same boundary issue: bwd[j][L] (j < k blocks cannot fit in an
  // empty suffix) is never written by the loop below.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      // Cell i left empty: blocks j.. fit in [i+1, L).
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      // Block j starts exactly at i.
      const en = i + len;
      if (!ok && en <= L && noEmpty(i, en)) {
        if (j === k - 1) {
          if (bwd[k * W2 + en] === 1) ok = 1;
        } else if (en < L && line[en] !== FILLED && bwd[next + en + 1] === 1) {
          ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // A cell can be empty iff some split (j blocks before, rest after) allows it.
  const canEmpty = s.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Mark every cell covered by at least one feasible placement of a block.
  const fillMark = s.fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0
        ? fwd[st] === 1
        : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const en = st + len;
      const right = j === k - 1
        ? bwd[k * W2 + en] === 1
        : en < L && line[en] !== FILLED && bwd[(j + 1) * W2 + en + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[en]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const mayFill = run > 0;
    const mayEmpty = canEmpty[c] === 1;
    if (!mayFill && !mayEmpty) return false;
    out[c] = mayFill && mayEmpty ? UNKNOWN : mayFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle solver state.
// ---------------------------------------------------------------------------
class Solver {
  constructor(width, height, rows, cols, budget) {
    this.W = width;
    this.H = height;
    this.rows = rows;
    this.cols = cols;
    this.budget = budget;
    this.work = 0; // line solves spent
    this.out = false; // budget exhausted
    const maxL = Math.max(width, height);
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.scratch = {
      emptyBefore: new Int32Array(maxL + 1),
      filledBefore: new Int32Array(maxL + 1),
      fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
      canEmpty: new Uint8Array(maxL),
      fillMark: new Int32Array(maxL + 1),
    };
    this.rowBuf = new Int8Array(width);
    this.rowOut = new Int8Array(width);
    this.colBuf = new Int8Array(height);
    this.colOut = new Int8Array(height);
  }

  // Line solving to a fixed point on `grid` (in place). Only lines
  // flagged in rowDirty/colDirty are processed (all of them when null).
  // Returns 'solved' | 'stuck' | 'contradiction'.
  lineSolve(grid, rowDirty, colDirty) {
    const { W, H, rows, cols } = this;
    const rd = rowDirty ?? new Uint8Array(H).fill(1);
    const cd = colDirty ?? new Uint8Array(W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) { this.out = true; return 'stuck'; }
        if (!solveLine(this.rowBuf, rows[y], this.rowOut, this.scratch)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            cd[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) { this.out = true; return 'stuck'; }
        if (!solveLine(this.colBuf, cols[x], this.colOut, this.scratch)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rd[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 'stuck';
    }
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const { W, H, rows, cols } = this;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClue(grid, y * W, W, 1), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!sameClue(lineClue(grid, x, H, W), cols[x])) return false;
    }
    return true;
  }

  // One trial: set `cell` to `value` on a copy, propagate from the
  // cell's row and column only. Returns {grid, status}.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const rd = new Uint8Array(this.H);
    const cd = new Uint8Array(this.W);
    rd[(cell / this.W) | 0] = 1;
    cd[cell % this.W] = 1;
    const status = this.lineSolve(g, rd, cd);
    return { grid: g, status };
  }

  // Probing on `grid` (in place): line-solve, then try every unknown
  // cell both ways until a full pass moves nothing.
  // Returns 'solved' | 'stuck' | 'contradiction'.
  probe(grid) {
    let status = this.lineSolve(grid, null, null);
    if (status !== 'stuck' || this.out) return status;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(grid, cell, EMPTY);
        if (this.out) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            status = this.lineSolve(grid, null, null);
            if (status !== 'stuck') return status;
            if (this.out) return 'stuck';
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // Branch cell: first unknown cell of the row/column with the
  // fewest unknown cells (most constrained line first).
  branchCell(grid) {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  // DFS with probing at every node (when `useProbing`), else line
  // solving only. Returns a solved grid, or null.
  // `best` tracks the most-filled partial grid seen (fallback output).
  search(useProbing = true) {
    const start = new Int8Array(this.W * this.H);
    let best = start;
    let bestKnown = 0;
    const settle = (grid) => {
      if (useProbing) return this.probe(grid);
      return this.lineSolve(grid, null, null);
    };
    const visit = (grid) => {
      if (this.out) return null;
      const status = settle(grid);
      if (this.out || status === 'contradiction') return null;
      if (status === 'solved') return grid;
      let known = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) known++;
      if (known > bestKnown) { bestKnown = known; best = grid.slice(); }
      const cell = this.branchCell(grid);
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const sol = visit(g);
        if (sol) return sol;
        if (this.out) return null;
      }
      return null;
    };
    const sol = visit(start);
    this.fallback = sol ?? best;
    return sol;
  }
}

// Clues of one line: cells from `grid` starting at `off`, stepping `step`.
function lineClue(grid, off, n, step) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[off + i * step] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Belief propagation (BP) for the 60-70 tier.
//
// The line solver + probing + DFS cannot crack the big puzzles: their
// solutions are practically unique and the first ~100 guesses form a
// "blind zone" where probing refutes nothing. BP computes approximate
// cell marginals by message passing on the row/column factor graph,
// which is ~99% accurate on these puzzles; the thresholded grid is
// then repaired by greedy descent + a plateau search (below).
// Deterministic: fixed iteration cap, fixed damping, no wall clock,
// no randomness. Work is counted in weighted-line evaluations.
// ---------------------------------------------------------------------------
const NEG_INF = -Infinity;
function logAdd(a, b) {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  if (a < b) { const t = a; a = b; b = t; }
  return a + Math.log1p(Math.exp(b - a));
}

// Weighted line DP: given per-cell log weights (logw0 = log P(empty),
// logw1 = log P(filled)) from the OTHER factor, return NORMALIZED
// log marginals {logM0, logM1} per cell (log P, so logM0/logM1 sum
// to 0 in probability space), or null on contradiction.
// The factor-to-variable message sums over placements using the OTHER
// cells' incoming weights only (the target cell's own incoming weight
// must NOT be included, or the two factors feed each other back and
// the beliefs run away into overconfident garbage).
// `s` is scratch space, reused across calls (fwd stride L+1, bwd
// stride L+2, exactly as in the validated experiment harness).
function weightedLine(clue, logw0, logw1, s) {
  const L = logw0.length;
  const k = clue.length;
  // Prefix sums of logw1, split into finite part + count of -inf cells:
  // plain differences of a prefix sum break (NaN) once -inf appears,
  // because -inf - -inf is NaN. Block weights below are built from these.
  const prefFin = s.prefFin;
  const prefInf = s.prefInf;
  prefFin[0] = 0;
  prefInf[0] = 0;
  for (let i = 0; i < L; i++) {
    const v = logw1[i];
    prefFin[i + 1] = prefFin[i] + (v === NEG_INF ? 0 : v);
    prefInf[i + 1] = prefInf[i] + (v === NEG_INF ? 1 : 0);
  }
  const blockW = (st, en) => {
    if (prefInf[en] - prefInf[st] > 0) return NEG_INF;
    return prefFin[en] - prefFin[st];
  };
  // Block weight over [st,en) EXCLUDING cell c's own weight.
  const blockWExcl = (st, en, c) => {
    let inf = prefInf[en] - prefInf[st];
    if (logw1[c] === NEG_INF) inf -= 1;
    if (inf > 0) return NEG_INF;
    let sum = prefFin[en] - prefFin[st];
    if (logw1[c] !== NEG_INF) sum -= logw1[c];
    return sum;
  };
  // fwd[j][i] = log-weight of placing blocks 0..j-1 inside [0,i).
  const fwd = s.fwd;
  const stride = L + 1;
  for (let j = 0; j <= k; j++) fwd[j * stride] = NEG_INF;
  fwd[0] = 0;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] + logw0[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * stride + i - 1] + logw0[i - 1];
      const st = i - len;
      if (st >= 0) {
        const sep = j === 1 ? fwd[st] : (st >= 1 ? fwd[(j - 1) * stride + st - 1] + logw0[st - 1] : NEG_INF);
        if (sep !== NEG_INF) v = logAdd(v, sep + blockW(st, i));
      }
      fwd[j * stride + i] = v;
    }
  }
  if (fwd[k * stride + L] === NEG_INF) return null;
  // bwd[j][i] = log-weight of placing blocks j..k-1 inside [i,L).
  const bwd = s.bwd;
  const stride2 = L + 2;
  for (let j = 0; j < k; j++) bwd[j * stride2 + L] = NEG_INF;
  for (let i = L; i >= 0; i--) bwd[k * stride2 + i] = i === L ? 0 : bwd[k * stride2 + i + 1] + logw0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * stride2 + i + 1] + logw0[i];
      const en = i + len;
      if (en <= L) {
        const right = j === k - 1 ? bwd[k * stride2 + en] : (en < L ? bwd[(j + 1) * stride2 + en + 1] + logw0[en] : NEG_INF);
        if (right !== NEG_INF) v = logAdd(v, blockW(i, en) + right);
      }
      bwd[j * stride2 + i] = v;
    }
  }
  // Per-cell normalized log marginals (excluding own incoming weight).
  const logM0 = new Float64Array(L);
  const logM1 = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let m0 = NEG_INF;
    for (let j = 0; j <= k; j++) {
      const a = fwd[j * stride + c];
      const b = bwd[j * stride2 + c + 1];
      if (a !== NEG_INF && b !== NEG_INF) m0 = logAdd(m0, a + b);
    }
    let m1 = NEG_INF;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let st = 0; st + len <= L; st++) {
        if (c < st || c >= st + len) continue;
        const en = st + len;
        const left = j === 0 ? fwd[st] : (st >= 1 ? fwd[j * stride + st - 1] + logw0[st - 1] : NEG_INF);
        if (left === NEG_INF) continue;
        const right = j === k - 1 ? bwd[k * stride2 + en] : (en < L ? bwd[(j + 1) * stride2 + en + 1] + logw0[en] : NEG_INF);
        if (right === NEG_INF) continue;
        m1 = logAdd(m1, left + blockWExcl(st, en, c) + right);
      }
    }
    const tot = logAdd(m0, m1);
    logM0[c] = tot === NEG_INF ? NEG_INF : m0 - tot;
    logM1[c] = tot === NEG_INF ? NEG_INF : m1 - tot;
  }
  return { logM0, logM1 };
}

// Run BP on the factor graph. `grid` carries the cells already fixed
// by line solving (UNKNOWN elsewhere). Messages are LOG-PROBABILITIES
// (log P(filled) per cell, init log 0.5); damping is applied in
// probability space. Returns {beliefs, contradiction}.
// beliefs[c] = P(cell c is FILLED), in [0,1].
function bpBeliefs(W, H, rows, cols, grid, maxIters = 60, damping = 0.3, tol = 1e-3) {
  const N = W * H;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of rows) maxK = Math.max(maxK, c.length);
  for (const c of cols) maxK = Math.max(maxK, c.length);
  const ws = {
    prefFin: new Float64Array(maxL + 1),
    prefInf: new Int32Array(maxL + 1),
    fwd: new Float64Array((maxK + 1) * (maxL + 1)),
    bwd: new Float64Array((maxK + 1) * (maxL + 2)),
  };
  let rowMsg = new Float64Array(N).fill(Math.log(0.5));
  let colMsg = new Float64Array(N).fill(Math.log(0.5));
  const logw0 = new Float64Array(maxL);
  const logw1 = new Float64Array(maxL);
  let beliefs = new Float64Array(N).fill(0.5);
  let maxDelta = Infinity;
  let contradiction = false;
  for (let it = 0; it < maxIters && !contradiction; it++) {
    // Row factors: incoming weights come from the column messages.
    const newRow = new Float64Array(N);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        const g = grid[c];
        if (g === FILLED) { logw0[x] = NEG_INF; logw1[x] = 0; }
        else if (g === EMPTY) { logw0[x] = 0; logw1[x] = NEG_INF; }
        else { logw1[x] = colMsg[c]; logw0[x] = Math.log1p(-Math.exp(colMsg[c])); }
      }
      const m = weightedLine(rows[y], logw0.subarray(0, W), logw1.subarray(0, W), ws);
      if (!m) { contradiction = true; break; }
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        const pNew = Math.exp(m.logM1[x]);
        const pOld = Math.exp(rowMsg[c]);
        newRow[c] = Math.log(damping * pOld + (1 - damping) * pNew);
      }
    }
    if (contradiction) break;
    rowMsg = newRow;
    // Column factors: incoming weights come from the row messages.
    const newCol = new Float64Array(N);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        const g = grid[c];
        if (g === FILLED) { logw0[y] = NEG_INF; logw1[y] = 0; }
        else if (g === EMPTY) { logw0[y] = 0; logw1[y] = NEG_INF; }
        else { logw1[y] = rowMsg[c]; logw0[y] = Math.log1p(-Math.exp(rowMsg[c])); }
      }
      const m = weightedLine(cols[x], logw0.subarray(0, H), logw1.subarray(0, H), ws);
      if (!m) { contradiction = true; break; }
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        const pNew = Math.exp(m.logM1[y]);
        const pOld = Math.exp(colMsg[c]);
        newCol[c] = Math.log(damping * pOld + (1 - damping) * pNew);
      }
    }
    if (contradiction) break;
    colMsg = newCol;
    // Beliefs + convergence.
    maxDelta = 0;
    for (let c = 0; c < N; c++) {
      const g = grid[c];
      let b;
      if (g === FILLED) b = 1;
      else if (g === EMPTY) b = 0;
      else {
        const lp = rowMsg[c] + colMsg[c];
        const lq = Math.log1p(-Math.exp(rowMsg[c])) + Math.log1p(-Math.exp(colMsg[c]));
        b = (lp === NEG_INF && lq === NEG_INF) ? 0.5 : 1 / (1 + Math.exp(lq - lp));
      }
      maxDelta = Math.max(maxDelta, Math.abs(b - beliefs[c]));
      beliefs[c] = b;
    }
    if (maxDelta < tol) break;
  }
  return { beliefs, contradiction };
}

// ---------------------------------------------------------------------------
// Line-distance objective + greedy descent + plateau search (repair stage).
// Energy = sum over rows and columns of the minimum flips needed to
// satisfy that line's clue (0 iff the grid is a solution).
// ---------------------------------------------------------------------------
function makeDistScratch(maxL, maxK) {
  return {
    f: new Int32Array((maxK + 1) * (maxL + 1)),
    prefF: new Int32Array(maxL + 1),
    prefE: new Int32Array(maxL + 1),
    rowBuf: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
  };
}

// Min flips to satisfy `clue` for `values` (FILLED/EMPTY). No allocation.
function lineDistFast(values, clue, sc) {
  const L = values.length;
  const k = clue.length;
  const { f, prefF, prefE } = sc;
  const stride = L + 1;
  for (let j = 0; j < L; j++) {
    prefF[j + 1] = prefF[j] + (values[j] === FILLED ? 0 : 1);
    prefE[j + 1] = prefE[j] + (values[j] === EMPTY ? 0 : 1);
  }
  const INF = 1e9;
  f[0] = 0;
  for (let i = 1; i <= L; i++) f[i] = f[i - 1] + prefE[i] - prefE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    f[base] = INF;
    for (let i = 1; i <= L; i++) {
      let v = f[base + i - 1] + (prefE[i] - prefE[i - 1]);
      const st = i - len;
      if (st >= 0) {
        let sep;
        if (j === 1) sep = f[st];
        else if (st >= 1) sep = f[prev + st - 1] + (prefE[st] - prefE[st - 1]);
        else sep = INF;
        if (sep < INF) {
          const cand = sep + (prefF[i] - prefF[st]);
          if (cand < v) v = cand;
        }
      }
      f[base + i] = v;
    }
  }
  return f[k * stride + L];
}

function distancesFast(W, H, rows, cols, grid, sc) {
  const rowDist = new Int32Array(H);
  const colDist = new Int32Array(W);
  let e = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) sc.rowBuf[x] = grid[y * W + x];
    rowDist[y] = lineDistFast(sc.rowBuf.subarray(0, W), rows[y], sc);
    e += rowDist[y];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) sc.colBuf[y] = grid[y * W + x];
    colDist[x] = lineDistFast(sc.colBuf.subarray(0, H), cols[x], sc);
    e += colDist[x];
  }
  return { e, rowDist, colDist };
}

// Greedy descent on the energy: repeatedly apply the single flip that
// most reduces energy. Returns the (possibly still positive) energy.
function greedyFast(W, H, rows, cols, grid, sc, maxRounds = 500) {
  const { e: e0, rowDist, colDist } = distancesFast(W, H, rows, cols, grid, sc);
  let e = e0;
  let rounds = 0;
  for (rounds = 0; rounds < maxRounds && e > 0; rounds++) {
    let bestDelta = 0;
    let bestCell = -1;
    let bestRd = 0;
    let bestCd = 0;
    for (let c = 0; c < grid.length; c++) {
      const y = (c / W) | 0;
      const x = c % W;
      if (rowDist[y] === 0 && colDist[x] === 0) continue;
      const nw = grid[c] === FILLED ? EMPTY : FILLED;
      for (let i = 0; i < W; i++) sc.rowBuf[i] = grid[y * W + i];
      sc.rowBuf[x] = nw;
      const rd = lineDistFast(sc.rowBuf.subarray(0, W), rows[y], sc);
      // Early skip (exact): cd >= 0, so if the row alone already worsens
      // by more than the column's whole current distance, delta > 0
      // whatever the column does — skip the column evaluation.
      if (rd - rowDist[y] > colDist[x]) continue;
      for (let i = 0; i < H; i++) sc.colBuf[i] = grid[i * W + x];
      sc.colBuf[y] = nw;
      const cd = lineDistFast(sc.colBuf.subarray(0, H), cols[x], sc);
      const delta = (rd + cd) - (rowDist[y] + colDist[x]);
      if (delta < bestDelta) { bestDelta = delta; bestCell = c; bestRd = rd; bestCd = cd; }
    }
    if (bestCell < 0) break;
    const y = (bestCell / W) | 0;
    const x = bestCell % W;
    grid[bestCell] = grid[bestCell] === FILLED ? EMPTY : FILLED;
    e += bestDelta;
    rowDist[y] = bestRd;
    colDist[x] = bestCd;
  }
  return { grid, energy: e, rounds };
}

// Plateau DFS: from a greedy local minimum, search sequences of flips
// with delta <= 0 (improving or neutral) in violated lines, plus a
// small uphill allowance, until energy 0. Deterministic: node-count
// budget only, fixed move order (delta, then BP endorsement of the
// new value), visited-set on the flipped-cell set.
function plateauFast(W, H, rows, cols, startGrid, beliefs, opts = {}) {
  const maxNodes = opts.maxNodes ?? 2500;
  const maxDepth = opts.maxDepth ?? 14;
  const uphillBudget = opts.uphillBudget ?? 1;
  const PL_FILTER = 0.95; // BP filter: skip flips BP is near-certain against
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of rows) maxK = Math.max(maxK, c.length);
  for (const c of cols) maxK = Math.max(maxK, c.length);
  const sc = makeDistScratch(maxL, maxK);
  const grid = new Int8Array(startGrid);
  const { e: startE, rowDist, colDist } = distancesFast(W, H, rows, cols, grid, sc);
  let nodes = 0;
  let bestEnergy = startE;
  let bestGrid = grid.slice();
  let lastImproveNode = 0;
  const visited = new Set();
  const STAG_LIMIT = 1200; // stop if no improvement for this many nodes:
  // plateau energy is flat for long stretches then drops to 0 (i007
  // solved at node 1065 with no prior improvement), so the limit must
  // stay above that; 1200 keeps i007 and cuts the hopeless thrash.
  const trail = [];
  const key = () => [...trail].sort((a, b) => a - b).join(',');
  const endorsed = (c, nw) => {
    if (!beliefs) return 0.5;
    const b = beliefs[c];
    return nw === FILLED ? b : 1 - b;
  };
  const dfs = (energy, depth, uphillUsed) => {
    if (energy === 0) return true;
    if (depth >= maxDepth || nodes >= maxNodes) return false;
    if (nodes - lastImproveNode > STAG_LIMIT) return false;
    nodes++;
    const k = key();
    if (visited.has(k)) return false;
    visited.add(k);
    const cands = [];
    for (let c = 0; c < grid.length; c++) {
      const y = (c / W) | 0;
      const x = c % W;
      if (rowDist[y] === 0 && colDist[x] === 0) continue;
      const nw = grid[c] === FILLED ? EMPTY : FILLED;
      // Optional BP filter (see beam): skip flips BP is near-certain
      // against (belief for the new value < 1 - PL_FILTER).
      if (PL_FILTER < 1) {
        const b = beliefs[c];
        const pNew = nw === FILLED ? b : 1 - b;
        if (pNew < 1 - PL_FILTER) continue;
      }
      for (let i = 0; i < W; i++) sc.rowBuf[i] = grid[y * W + i];
      sc.rowBuf[x] = nw;
      const rd = lineDistFast(sc.rowBuf.subarray(0, W), rows[y], sc);
      // Early skip (exact): cd >= 0, so a row worsening bigger than the
      // column's whole current distance already proves delta > 0.
      if (rd - rowDist[y] > colDist[x]) continue;
      for (let i = 0; i < H; i++) sc.colBuf[i] = grid[i * W + x];
      sc.colBuf[y] = nw;
      const cd = lineDistFast(sc.colBuf.subarray(0, H), cols[x], sc);
      const delta = (rd + cd) - (rowDist[y] + colDist[x]);
      cands.push({ c, x, y, delta, rd, cd, end: endorsed(c, nw) });
    }
    cands.sort((a, b) => (a.delta - b.delta) || (b.end - a.end));
    for (const f of cands) {
      if (f.delta > 1) continue;
      if (f.delta > 0 && uphillUsed + f.delta > uphillBudget) continue;
      const y = f.y;
      const x = f.x;
      const oldRd = rowDist[y];
      const oldCd = colDist[x];
      grid[f.c] = grid[f.c] === FILLED ? EMPTY : FILLED;
      rowDist[y] = f.rd;
      colDist[x] = f.cd;
      trail.push(f.c);
      const ne = energy + f.delta;
      if (ne < bestEnergy) { bestEnergy = ne; bestGrid = grid.slice(); lastImproveNode = nodes; }
      if (dfs(ne, depth + 1, uphillUsed + Math.max(0, f.delta))) return true;
      trail.pop();
      grid[f.c] = grid[f.c] === FILLED ? EMPTY : FILLED;
      rowDist[y] = oldRd;
      colDist[x] = oldCd;
      if (nodes >= maxNodes) return false;
    }
    return false;
  };
  const solved = dfs(startE, 0, 0);
  return { solved, grid: solved ? grid : bestGrid, nodes, bestEnergy };
}

// Beam search over improving/neutral flips (repair stage 2, added in
// the round-2 improvement, 2 Dec 2026; rewritten round 3 to use
// lightweight candidates). From the greedy grid, keep a beam of the
// most promising states (scored by energy, then by how much the grid
// disagrees with the BP beliefs) and expand every improving or neutral
// single flip in a violated line. Unlike the plateau DFS (depth-first,
// one path at a time), the beam explores many plateaus in parallel, so
// it can follow a path that keeps the energy flat for several flips
// before it drops — that is how it cracks puzzles the plateau search
// cannot (practice i010: solved at depth 6, ~11k expansions).
// Deterministic: fixed width/depth/expansion cap, stable sort, no wall
// clock, no randomness. The expansion cap (a node count) bounds the
// cost; states are deduped by a two-part XOR hash of the whole grid (a
// single 32-bit hash collides too easily at this volume).
// Round-3 rewrite: candidates are lightweight records (parent + flipped
// cell + new distances + score) — the full grid is materialized only
// for the survivors of each depth, not for every candidate generated.
// Returns {solved, grid, expansions, bestEnergy}.
function beamSearch(W, H, rows, cols, startGrid, beliefs, sc, opts = {}) {
  const beamWidth = opts.beamWidth ?? 250;
  const maxDepth = opts.maxDepth ?? 30;
  const maxExpansions = opts.maxExpansions ?? 8000;
  const ch1 = (c, v) => Math.imul(c * 2 + v + 1, 2654435761) >>> 0;
  const ch2 = (c, v) => Math.imul(c * 2 + v + 1, 2246822519) >>> 0;
  const disagree = (gr) => {
    let d = 0;
    for (let c = 0; c < gr.length; c++) {
      d += Math.abs(beliefs[c] - (gr[c] === FILLED ? 1 : 0));
    }
    return d;
  };
  const start = distancesFast(W, H, rows, cols, startGrid, sc);
  const hashParts = (gr) => {
    let h1 = 0;
    let h2 = 0;
    for (let i = 0; i < gr.length; i++) {
      const v = gr[i] === FILLED ? 1 : 0;
      h1 ^= ch1(i, v);
      h2 ^= ch2(i, v);
    }
    return [h1 >>> 0, h2 >>> 0];
  };
  const [sh1, sh2] = hashParts(startGrid);
  let beam = [{
    grid: startGrid,
    e: start.e,
    rowDist: start.rowDist,
    colDist: start.colDist,
    dis: disagree(startGrid),
    h1: sh1,
    h2: sh2,
  }];
  const seen = new Set([sh1 + ':' + sh2]);
  const BP_FILTER = 0.95;
  const beamSeenCell = new Uint16Array(W * H);
  let beamStamp = 0;
  let expansions = 0;
  let bestEnergy = start.e;
  for (let depth = 0; depth < maxDepth; depth++) {
    const next = [];
    for (const st of beam) {
      if (expansions >= maxExpansions) break;
      if (st.e === 0) return { solved: true, grid: st.grid, expansions, bestEnergy: 0 };
      // Candidate cells = cells in violated rows or columns only
      // (same set as the full-grid scan, but without scanning 4000
      // cells per state). Dedupe with a stamp array.
      const seenCell = beamSeenCell;
      const stamp = ++beamStamp;
      const evalCell = (c) => {
        if (seenCell[c] === stamp) return;
        seenCell[c] = stamp;
        const y = (c / W) | 0;
        const x = c % W;
        const nw = st.grid[c] === FILLED ? EMPTY : FILLED;
        // Optional BP filter (env BEAM_BP_FILTER, e.g. 0.95): skip flips
        // BP is near-certain AGAINST (belief for the new value < 1-f).
        // A flip BP strongly opposes is almost never part of the fix.
        if (BP_FILTER < 1) {
          const b = beliefs[c];
          const pNew = nw === FILLED ? b : 1 - b;
          if (pNew < 1 - BP_FILTER) return;
        }
        for (let i = 0; i < W; i++) sc.rowBuf[i] = st.grid[y * W + i];
        sc.rowBuf[x] = nw;
        const rd = lineDistFast(sc.rowBuf.subarray(0, W), rows[y], sc);
        // Early skip (exact): cd >= 0, so a row worsening bigger than
        // the column's whole current distance already proves delta > 0.
        if (rd - st.rowDist[y] > st.colDist[x]) return;
        for (let i = 0; i < H; i++) sc.colBuf[i] = st.grid[i * W + x];
        sc.colBuf[y] = nw;
        const cd = lineDistFast(sc.colBuf.subarray(0, H), cols[x], sc);
        const delta = (rd + cd) - (st.rowDist[y] + st.colDist[x]);
        if (delta > 0) return;
        const oldV = st.grid[c] === FILLED ? 1 : 0;
        const newV = 1 - oldV;
        const h1 = (st.h1 ^ ch1(c, oldV) ^ ch1(c, newV)) >>> 0;
        const h2 = (st.h2 ^ ch2(c, oldV) ^ ch2(c, newV)) >>> 0;
        const h = h1 + ':' + h2;
        if (seen.has(h)) return;
        seen.add(h);
        const dScore = Math.abs(beliefs[c] - newV) - Math.abs(beliefs[c] - oldV);
        const ne = st.e + delta;
        if (ne < bestEnergy) bestEnergy = ne;
        next.push({
          parent: st, cell: c, x, y,
          rd, cd, ne, dis: st.dis + dScore,
          score: ne * 10000 + st.dis + dScore,
          h1, h2, newV,
        });
        expansions++;
        if (ne === 0) {
          const gr = st.grid.slice();
          gr[c] = newV === 1 ? FILLED : EMPTY;
          return { solved: true, grid: gr, expansions, bestEnergy: 0 };
        }
      };
      for (let y = 0; y < H; y++) {
        if (st.rowDist[y] === 0) continue;
        for (let x = 0; x < W; x++) evalCell(y * W + x);
      }
      for (let x = 0; x < W; x++) {
        if (st.colDist[x] === 0) continue;
        for (let y = 0; y < H; y++) evalCell(y * W + x);
      }
      if (expansions >= maxExpansions) break;
    }
    if (next.length === 0) break;
    next.sort((a, b) => a.score - b.score);
    beam = next.slice(0, beamWidth).map((cand) => {
      const gr = cand.parent.grid.slice();
      gr[cand.cell] = cand.newV === 1 ? FILLED : EMPTY;
      const rd2 = cand.parent.rowDist.slice();
      rd2[cand.y] = cand.rd;
      const cd2 = cand.parent.colDist.slice();
      cd2[cand.x] = cand.cd;
      return { grid: gr, e: cand.ne, rowDist: rd2, colDist: cd2, dis: cand.dis, h1: cand.h1, h2: cand.h2 };
    });
  }
  return { solved: false, grid: beam.length ? beam[0].grid : startGrid, expansions, bestEnergy };
}

// Big-puzzle pipeline: line solving -> BP -> threshold -> greedy ->
// plateau search. Returns {solved, grid}. The returned grid is always
// a complete FILLED/EMPTY assignment (unknowns filled by BP belief),
// so it is a valid output even when unsolved.
function solveBig(W, H, rows, cols) {
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of rows) maxK = Math.max(maxK, c.length);
  for (const c of cols) maxK = Math.max(maxK, c.length);
  const sc = makeDistScratch(maxL, maxK);
  const g0 = new Int8Array(W * H);
  const solver = new Solver(W, H, rows, cols, 60000 + 150 * W * H);
  const status = solver.lineSolve(g0, null, null);
  if (status === 'solved') return { solved: true, grid: g0 };
  if (status === 'contradiction') return { solved: false, grid: g0 };
  const bp = bpBeliefs(W, H, rows, cols, g0, 60, 0.15, 1e-3);
  if (bp.contradiction) return { solved: false, grid: g0 };
  const gFull = new Int8Array(W * H);
  for (let c = 0; c < g0.length; c++) {
    gFull[c] = g0[c] !== UNKNOWN ? g0[c] : (bp.beliefs[c] >= 0.5 ? FILLED : EMPTY);
  }
  const g = greedyFast(W, H, rows, cols, gFull, sc);
  if (g.energy === 0) return { solved: true, grid: g.grid };
  const ps = plateauFast(W, H, rows, cols, g.grid, bp.beliefs, { maxNodes: 2000, maxDepth: 14, uphillBudget: 1 });
  if (ps.solved) return { solved: true, grid: ps.grid };
  // Beam search over the plateau (round-2 improvement): explores many
  // flat paths in parallel instead of one depth-first path, which
  // cracks puzzles the plateau DFS cannot (practice i010).
  const bs = beamSearch(W, H, rows, cols, ps.grid, bp.beliefs, sc, { beamWidth: 250, maxDepth: 30, maxExpansions: 8000 });
  if (bs.solved) return { solved: true, grid: bs.grid };
  return { solved: false, grid: bs.bestEnergy < ps.bestEnergy ? bs.grid : ps.grid };
}


// ---------------------------------------------------------------------------
// Driver: read every instance, solve it, write its solution.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget, counted in line solves (never wall clock, so two
// executions stay byte-identical). Measured on this VM: a line solve
// costs roughly 140-270 microseconds, so the whole set is capped at
// 200,000 line solves to stay far inside the 60 s wall budget.
// Small/medium puzzles (area <= 2,500) get probing + DFS and a
// generous per-puzzle budget; the 60-70 tier uses the BP pipeline
// (belief propagation + greedy + plateau search, node-count budgeted)
// instead of the probing/DFS machinery, which never cracked it.
const GLOBAL_WORK_CAP = 200000;
let totalWork = 0;

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y] ?? '0'));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x] ?? '0'));

  const area = width * height;
  const big = area > 2500;
  let grid;
  if (big) {
    // 60-70 tier: belief propagation + greedy + plateau search.
    const r = solveBig(width, height, rows, cols);
    grid = r.grid;
    totalWork += 8000;
  } else {
    let budget = 60000 + 150 * area;
    budget = Math.min(budget, Math.max(2000, GLOBAL_WORK_CAP - totalWork));
    const solver = new Solver(width, height, rows, cols, budget);
    const solved = solver.search(true);
    totalWork += solver.work;
    grid = solved ?? solver.fallback;
  }

  const outLines = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) {
      row += grid[y * width + x] === FILLED ? '#' : '.';
    }
    outLines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), outLines.join('\n') + '\n');
}

// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
// One program answers all 10 instances of a set in a single run.
//
// Method, per puzzle:
//   1. Exact line solving by dynamic programming (every placement of a
//      line's blocks consistent with the known cells is weighed; cells
//      every placement agrees on are forced), propagated to a fixed point.
//   2. Full probing at the root (each unknown cell tried both ways with
//      incremental propagation; a value that contradicts is ruled out,
//      cells both trials agree on are fixed) for the smaller puzzles,
//      where it nearly finishes the job.
//   3. Depth-first search, branching on the placements of the line with
//      the fewest remaining placements (a single cell when no line has
//      few placements).
//   4. For puzzles the search cannot crack, simulated annealing over row
//      placements: each row always satisfies its clue, and the energy is
//      the columns' block-length mismatch, driven to zero.
// Everything is budgeted by work only (line solves, search steps), never
// by the clock, and every choice is driven by a seed hashed from the
// puzzle itself, so two runs write the same bytes. Node 22, standard
// library only, no network, no files outside /input, /output and /tmp.
//
// Usage (local): MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets in line solves (the whole set shares one budget).
const TOTAL_NODE_BUDGET = 1200000;
const PER_PUZZLE_NODE_BUDGET = 250000;
const BIG_PUZZLE_NODE_BUDGET = 100000;
const PROBE_WORK_CAP = 120000;
// A line with more placements than this is not branched on by placement.
const PLACEMENT_CAP = 512;
// Puzzles larger than this skip root probing and get annealing instead.
const BIG_CELLS = 2500;
// Annealing steps for a big puzzle.
const ANNEAL_STEPS = 300000;

let nodesSpent = 0;
let nodeBudget = TOTAL_NODE_BUDGET;
let outOfBudget = false;
let lastAnnealEnergy = -1;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols, text };
}

// Deterministic hashing / PRNG (seeded from the puzzle text only).
function fnv1a(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Scratch buffers for solveLine, reused across calls (calls are sequential).
let scratch = null;
function getScratch(L, k) {
  if (!scratch || scratch.L < L || scratch.k < k) {
    const W1 = L + 1;
    scratch = {
      L, k,
      fwd: new Uint8Array((k + 1) * W1),
      bwd: new Uint8Array((k + 1) * W1),
      emptyBefore: new Int32Array(L + 1),
      filledBefore: new Int32Array(L + 1),
      canEmpty: new Uint8Array(L),
      fillDiff: new Int32Array(L + 1),
    };
  }
  return scratch;
}

// Solve one line exactly: `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` its
// block lengths. Writes every forced cell into `out` (same length as line)
// and returns true, or returns false when no placement fits (contradiction).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const s = getScratch(L, k);
  const W1 = L + 1;
  const fwd = s.fwd;
  const bwd = s.bwd;
  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // j blocks cannot fit in zero cells
    for (let i = 1; i <= L; i++) {
      let ok = line[i - 1] !== FILLED && fwd[base + i - 1] === 1;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W1 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = (j + 1) * W1;
    bwd[base + L] = 0; // remaining blocks cannot fit in zero cells
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W1 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // canEmpty[c]: some placement leaves cell c empty.
  const canEmpty = s.canEmpty;
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  // fillDiff: range-add over cells some placement fills.
  const fillDiff = s.fillDiff;
  for (let i = 0; i <= L; i++) fillDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      let left;
      if (j === 0) left = fwd[st] === 1;
      else left = st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      let right;
      if (j === k - 1) right = bwd[k * W1 + e] === 1;
      else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W1 + e + 1] === 1;
      if (!right) continue;
      fillDiff[st]++;
      fillDiff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      if (!f) return false;
      out[c] = FILLED;
      continue;
    }
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). When dirty
// row/column sets are given, only those lines are solved first; solving
// spreads through the lines a change touches. Returns 'solved', 'stuck',
// 'contradiction' or 'budget'.
function propagate(puzzle, grid, dirtyRows, dirtyCols) {
  const W = puzzle.width;
  const H = puzzle.height;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (nodesSpent >= nodeBudget) { outOfBudget = true; return 'budget'; }
      nodesSpent++;
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (nodesSpent >= nodeBudget) { outOfBudget = true; return 'budget'; }
      nodesSpent++;
      if (!solveLine(colBuf, puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function gridSolved(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells) => {
    const out = [];
    let r = 0;
    for (const c of cells) {
      if (c === FILLED) r++;
      else if (r > 0) { out.push(r); r = 0; }
    }
    if (r > 0) out.push(r);
    return out;
  };
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), puzzle.cols[x])) return false;
  }
  return true;
}

// Trial: copy `grid`, set one cell, propagate only from that cell's lines.
// Returns {status, grid} with the trial grid.
function trial(puzzle, grid, cell, value) {
  const W = puzzle.width;
  const H = puzzle.height;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(puzzle, g, dr, dc);
  return { status, grid: g };
}

// Full probing on `grid` (changed in place): every unknown cell tried both
// ways; a value that contradicts is ruled out, cells both trials agree on
// are fixed; repeats until a round moves nothing. Stops at `workCap` line
// solves. Returns 'solved', 'stuck', 'contradiction' or 'budget'.
function probeAll(puzzle, grid, workCap) {
  const startSpent = nodesSpent;
  for (let round = 0; round < 10; round++) {
    let changed = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (nodesSpent - startSpent >= workCap || outOfBudget) return 'budget';
      const a = trial(puzzle, grid, cell, FILLED);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') {
        if (gridSolved(puzzle, a.grid)) { grid.set(a.grid); return 'solved'; }
        return 'contradiction';
      }
      const b = trial(puzzle, grid, cell, EMPTY);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved') {
        if (a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (gridSolved(puzzle, b.grid)) { grid.set(b.grid); return 'solved'; }
        return 'contradiction';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        for (let j = 0; j < grid.length; j++) if (grid[j] === UNKNOWN && b.grid[j] !== UNKNOWN) grid[j] = b.grid[j];
        changed = true;
      } else if (b.status === 'contradiction') {
        for (let j = 0; j < grid.length; j++) if (grid[j] === UNKNOWN && a.grid[j] !== UNKNOWN) grid[j] = a.grid[j];
        changed = true;
      } else {
        for (let j = 0; j < grid.length; j++) {
          if (grid[j] === UNKNOWN && a.grid[j] !== UNKNOWN && a.grid[j] === b.grid[j]) {
            grid[j] = a.grid[j];
            changed = true;
          }
        }
      }
    }
    if (!changed) break;
    const st = propagate(puzzle, grid);
    if (st === 'solved') return gridSolved(puzzle, grid) ? 'solved' : 'contradiction';
    if (st === 'contradiction' || st === 'budget') return st;
  }
  return 'stuck';
}

// How many placements of a line's blocks fit its known cells, capped at
// `cap + 1` (counts are monotone, so capping partial sums is safe).
// Counting dynamic programming: O(k * L), no enumeration.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const LIM = cap + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let c = line[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        if (j === 1) c += fwd[st];
        else if (st >= 1 && line[st - 1] !== FILLED) c += fwd[prev + st - 1];
      }
      fwd[base + i] = c > LIM ? LIM : c;
    }
  }
  return fwd[k * W1 + L];
}

// All placements of a line's blocks consistent with its known cells, up to
// `cap` placements; returns null when there are more than `cap`.
// A placement is a Uint8Array of FILLED/EMPTY over the line.
function placements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Uint8Array(L).fill(EMPTY);
  const suffixMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  let over = false;
  const rec = (j, pos) => {
    if (over) return;
    if (out.length > cap) { over = true; return; }
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const last = L - suffixMin[j];
    for (let st = pos; st <= last; st++) {
      if (st > pos && line[st - 1] === FILLED) break;
      let ok = true;
      for (let i = pos; i < st; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = st; i < st + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (st + len < L && line[st + len] === FILLED) continue;
      for (let i = st; i < st + len; i++) cur[i] = FILLED;
      rec(j + 1, st + len + 1);
      for (let i = st; i < st + len; i++) cur[i] = EMPTY;
      if (over) return;
    }
  };
  rec(0, 0);
  return over ? null : out;
}

// Depth-first search for one solution. `grid` is changed in place; on
// success it holds the solved grid. Returns true when solved.
function search(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const status = propagate(puzzle, grid);
  if (status === 'contradiction' || status === 'budget') return false;
  if (status === 'solved') return gridSolved(puzzle, grid);
  if (outOfBudget) return false;

  // Pick the branch line: fewest placements (>= 2, at most the cap).
  // When no line qualifies, the line with the fewest unknown cells.
  const lineBuf = new Int8Array(Math.max(W, H));
  let best = null;
  let fallback = null;
  const consider = (isRow, idx, len, clue) => {
    let unknown = 0;
    for (let i = 0; i < len; i++) {
      const v = isRow ? grid[idx * W + i] : grid[i * W + idx];
      lineBuf[i] = v;
      if (v === UNKNOWN) unknown++;
    }
    if (unknown === 0) return;
    if (!fallback || unknown < fallback.unknown) fallback = { isRow, idx, unknown };
    // Count first (cheap); enumerate only when the line has few placements.
    const n = countPlacements(lineBuf.subarray(0, len), clue, PLACEMENT_CAP);
    if (n < 2 || n > PLACEMENT_CAP) return;
    const pls = placements(lineBuf.subarray(0, len), clue, PLACEMENT_CAP);
    if (pls && pls.length >= 2 && (!best || pls.length < best.pls.length)) {
      best = { isRow, idx, pls };
    }
  };
  for (let y = 0; y < H; y++) consider(true, y, W, puzzle.rows[y]);
  for (let x = 0; x < W; x++) consider(false, x, H, puzzle.cols[x]);
  const branch = best || fallback;
  if (!branch) return gridSolved(puzzle, grid);

  if (branch.pls) {
    for (const p of branch.pls) {
      if (outOfBudget) return false;
      const g = grid.slice();
      if (branch.isRow) {
        for (let x = 0; x < W; x++) g[branch.idx * W + x] = p[x];
      } else {
        for (let y = 0; y < H; y++) g[y * W + branch.idx] = p[y];
      }
      if (search(puzzle, g)) {
        grid.set(g);
        return true;
      }
    }
    return false;
  }

  // No line has few placements: branch on one cell of the most constrained
  // line, filled first.
  let cell = -1;
  if (branch.isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[branch.idx * W + x] === UNKNOWN) { cell = branch.idx * W + x; break; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + branch.idx] === UNKNOWN) { cell = y * W + branch.idx; break; }
    }
  }
  if (cell < 0) return gridSolved(puzzle, grid);
  for (const v of [FILLED, EMPTY]) {
    if (outOfBudget) return false;
    const g = grid.slice();
    g[cell] = v;
    if (search(puzzle, g)) {
      grid.set(g);
      return true;
    }
  }
  return false;
}

// ---- Simulated annealing over row placements ----

// A column's energy: the block lengths it actually holds against its clue,
// padded with zeros to equal length and summed in absolute difference.
// Zero exactly when the column satisfies its clue.
function columnEnergy(grid, puzzle, x) {
  const H = puzzle.height;
  const W = puzzle.width;
  const target = puzzle.cols[x];
  let e = 0;
  let ti = 0;
  let run = 0;
  const flush = () => {
    const t = ti < target.length ? target[ti] : 0;
    e += Math.abs(run - t);
    ti++;
    run = 0;
  };
  for (let y = 0; y < H; y++) {
    if (grid[y * W + x] === FILLED) run++;
    else if (run > 0) flush();
  }
  if (run > 0) flush();
  while (ti < target.length) {
    e += target[ti];
    ti++;
  }
  return e;
}

// A uniform random placement of a line's blocks (no known cells), sampled
// with counting dynamic programming over doubles.
function randomPlacement(clue, L, rand) {
  const k = clue.length;
  const W1 = L + 1;
  const cnt = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) cnt[i] = 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let c = cnt[base + i - 1];
      const st = i - len;
      if (st >= 0) {
        if (j === 1) c += cnt[st];
        else if (st >= 1) c += cnt[prev + st - 1];
      }
      cnt[base + i] = c;
    }
  }
  const out = new Uint8Array(L).fill(EMPTY);
  let j = k;
  let i = L;
  while (j > 0) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    // Candidate starts: block j-1 ends at i (empty cell i-1) or starts at st.
    const options = [];
    if (cnt[base + i - 1] > 0) options.push({ kind: 'skip', w: cnt[base + i - 1] });
    const st = i - len;
    if (st >= 0) {
      const w = j === 1 ? cnt[st] : st >= 1 ? cnt[prev + st - 1] : 0;
      if (w > 0) options.push({ kind: 'place', st, w });
    }
    let total = 0;
    for (const o of options) total += o.w;
    let r = rand() * total;
    let pick = options[0];
    for (const o of options) {
      r -= o.w;
      if (r <= 0) { pick = o; break; }
    }
    if (pick.kind === 'skip') {
      i--;
    } else {
      for (let c = pick.st; c < pick.st + len; c++) out[c] = FILLED;
      i = pick.st - 1;
      j--;
    }
  }
  return out;
}

// Anneal one puzzle. `grid` starts empty; on success it holds a solution
// and true is returned. Otherwise the best grid found is left in `grid`
// and false is returned. Deterministic: seeded from the puzzle text.
function anneal(puzzle, grid, steps) {
  const W = puzzle.width;
  const H = puzzle.height;
  const rand = mulberry32(fnv1a(puzzle.text));
  // Start: a random valid placement per row.
  for (let y = 0; y < H; y++) {
    const p = randomPlacement(puzzle.rows[y], W, rand);
    for (let x = 0; x < W; x++) grid[y * W + x] = p[x];
  }
  const colE = new Int32Array(W);
  let energy = 0;
  for (let x = 0; x < W; x++) {
    colE[x] = columnEnergy(grid, puzzle, x);
    energy += colE[x];
  }
  if (energy === 0) return gridSolved(puzzle, grid);
  let bestEnergy = energy;
  const bestGrid = grid.slice();
  const T0 = 3.0;
  const T1 = 0.02;
  const rowBuf = new Int8Array(W);
  for (let step = 0; step < steps; step++) {
    const T = T0 * Math.pow(T1 / T0, step / steps);
    const y = (rand() * H) | 0;
    const oldRow = grid.subarray(y * W, (y + 1) * W);
    for (let x = 0; x < W; x++) rowBuf[x] = oldRow[x];
    let changed = false;
    if (rand() < 0.2) {
      // Big move: a fresh random placement for the row.
      const p = randomPlacement(puzzle.rows[y], W, rand);
      for (let x = 0; x < W; x++) {
        if (p[x] !== oldRow[x]) changed = true;
        oldRow[x] = p[x];
      }
    } else {
      // Small move: shift one block of the row by one cell.
      const blocks = [];
      let x = 0;
      while (x < W) {
        if (oldRow[x] === FILLED) {
          let e = x;
          while (e < W && oldRow[e] === FILLED) e++;
          blocks.push([x, e - 1]);
          x = e;
        } else x++;
      }
      if (blocks.length === 0) continue;
      const b = blocks[(rand() * blocks.length) | 0];
      const d = rand() < 0.5 ? -1 : 1;
      const ns = b[0] + d;
      const ne = b[1] + d;
      if (ns < 0 || ne >= W) continue;
      if (d < 0 && oldRow[ns] === FILLED) continue;
      if (d > 0 && oldRow[ne] === FILLED) continue;
      // The shift is valid only when the row still matches its clue.
      const trialRow = rowBuf.slice();
      if (d > 0) { trialRow[b[0]] = EMPTY; trialRow[b[1] + 1] = FILLED; }
      else { trialRow[b[1]] = EMPTY; trialRow[b[0] - 1] = FILLED; }
      const clue = puzzle.rows[y];
      let ok = true;
      {
        let run = 0;
        let bi = 0;
        for (let i = 0; i <= W; i++) {
          const filled = i < W && trialRow[i] === FILLED;
          if (filled) run++;
          else if (run > 0) {
            if (bi >= clue.length || clue[bi] !== run) { ok = false; break; }
            bi++;
            run = 0;
          }
        }
        if (ok && bi !== clue.length) ok = false;
      }
      if (!ok) continue;
      if (d > 0) { oldRow[b[0]] = EMPTY; oldRow[b[1] + 1] = FILLED; }
      else { oldRow[b[1]] = EMPTY; oldRow[b[0] - 1] = FILLED; }
      changed = true;
    }
    if (!changed) continue;
    // Energy delta over the columns this row touches.
    let delta = 0;
    const touched = [];
    for (let x = 0; x < W; x++) {
      if (oldRow[x] !== rowBuf[x]) {
        const ne2 = columnEnergy(grid, puzzle, x);
        delta += ne2 - colE[x];
        touched.push([x, ne2]);
      }
    }
    if (delta <= 0 || rand() < Math.exp(-delta / T)) {
      for (const [x, ne2] of touched) colE[x] = ne2;
      energy += delta;
      if (energy < bestEnergy) {
        bestEnergy = energy;
        bestGrid.set(grid);
      }
      if (energy === 0) return gridSolved(puzzle, grid);
    } else {
      // Revert the row.
      for (let x = 0; x < W; x++) oldRow[x] = rowBuf[x];
    }
  }
  grid.set(bestGrid);
  lastAnnealEnergy = bestEnergy;
  return false;
}

function gridText(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
// Smallest puzzles first: bank the easy points before spending work on the big ones.
const jobs = ids.map((id) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, puzzle };
});
jobs.sort((a, b) => (a.puzzle.width * a.puzzle.height) - (b.puzzle.width * b.puzzle.height));

for (const { id, puzzle } of jobs) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const big = puzzle.width * puzzle.height > BIG_CELLS;
  const savedBudget = nodeBudget;
  nodeBudget = Math.min(savedBudget, nodesSpent + (big ? BIG_PUZZLE_NODE_BUDGET : PER_PUZZLE_NODE_BUDGET));
  let solved = false;
  if (!big) {
    const pst = probeAll(puzzle, grid, PROBE_WORK_CAP);
    if (pst === 'solved') solved = true;
    else if (pst !== 'budget' && !outOfBudget) solved = search(puzzle, grid);
  } else {
    const st = propagate(puzzle, grid);
    if (st === 'solved') solved = gridSolved(puzzle, grid);
    else if (st !== 'budget' && !outOfBudget) solved = search(puzzle, grid);
  }
  nodeBudget = savedBudget;
  if (!solved && big) {
    solved = anneal(puzzle, grid, ANNEAL_STEPS);
  }
  if (process.env.NG_DEBUG) {
    console.error(id, puzzle.width + 'x' + puzzle.height, 'solved=' + solved, 'nodesSpent=' + nodesSpent, 'annealEnergy=' + lastAnnealEnergy);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}

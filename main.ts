// Fresh nonogram solver, written from first principles for
// nonogram-solver-01-run-20261202. No code copied from any existing solver.
//
// Method:
//  * Exact line solving by dynamic programming: for a line with clues
//    c[0..k-1] and current known cells, two boolean tables are built.
//    B[i][j] = the first j blocks can be placed in cells [0, i) with cell
//    i-1 empty (i.e. a clean boundary after the prefix). A[i][j] = the
//    first j blocks can be placed in cells [0, i) with no boundary
//    condition. D[i][j] = blocks j..k-1 can be placed in cells [i, n).
//    A cell is possibly filled iff some block can cover it with a valid
//    prefix before (clean boundary) and suffix after; possibly empty iff
//    a split exists with the cell empty. Cells that are only possibly one
//    value are forced to it. This is exact: it finds every cell forced
//    by the line alone.
//  * Propagation: work-queue line solving to a fixpoint (only lines
//    crossed by a newly determined cell are re-solved).
//  * Probing: at a fixpoint, every unknown cell is tried both ways with
//    propagation; a contradiction forces the other value, and cells forced
//    identically by both trials are forced too. Probing repeats until it
//    stalls, and only then does the search branch.
//  * Search: deterministic backtracking (iterative, explicit stack) on the
//    most-constrained line's first unknown cell, filled first, with full
//    propagation + probing after each guess. Deterministic tie-breaking
//    everywhere.
//  * Work budget: search is cut off by a counter of line-solve calls, never
//    by the wall clock, so two runs produce identical output. If the budget
//    is exhausted the best partial grid seen is emitted (unknowns as '.').
//
// Cell states: 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Work budget (counts line-solve calls; deterministic across runs).
// ---------------------------------------------------------------------------
let work = 0;
const WORK_BUDGET = 550000; // line solves for the whole set
const PUZZLE_BUDGET = 120000; // line solves per puzzle

// Scratch tables reused by lineSolve (single-threaded, sequential use).
// Max line length here is 70 and max clue count is 70.
const MAXN = 128;
const B = new Uint8Array((MAXN + 1) * (MAXN + 1));
const A = new Uint8Array((MAXN + 1) * (MAXN + 1));
const D = new Uint8Array((MAXN + 1) * (MAXN + 1));
const canFill = new Uint8Array(MAXN);
const canEmpty = new Uint8Array(MAXN);
const fillPref = new Int32Array(MAXN + 1);
const emptyPref = new Int32Array(MAXN + 1);
const pfDiff = new Int32Array(MAXN + 2);
const cntF = new Int32Array((MAXN + 1) * (MAXN + 1));
const cntG = new Int32Array((MAXN + 1) * (MAXN + 1));

// ---------------------------------------------------------------------------
// Exact line solver.
// clues: number[] (block lengths), st: Int8Array of length n (0/1/2).
// Writes forced values into out (Int8Array n): 1 filled, 2 empty, 0 free.
// Returns 1 if the line is fully determined, 0 if still ambiguous,
// -1 if no placement is consistent with the known cells.
// ---------------------------------------------------------------------------
function lineSolve(clues, st, out) {
  work++;
  const n = st.length;
  const k = clues.length;
  const stride = MAXN + 1;
  for (let i = 0; i < n; i++) {
    canFill[i] = st[i] !== 2 ? 1 : 0;
    canEmpty[i] = st[i] !== 1 ? 1 : 0;
  }
  fillPref[0] = 0;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    fillPref[i + 1] = fillPref[i] + canFill[i];
    emptyPref[i + 1] = emptyPref[i] + canEmpty[i];
  }
  // Range checks are inlined prefix-sum comparisons (no closures in the
  // hot loops): fillable(a,b) is fillPref[b]-fillPref[a] === b-a, and
  // emptyable(a,b) is emptyPref[b]-emptyPref[a] === b-a.

  // A[i][j]: first j blocks in cells [0, i) (no condition on cell i-1).
  // B[i][j]: first j blocks in cells [0, i), cell i-1 empty (i == 0: vacuous).
  // B[0][0] = 1; B[0][j>0] = 0; A likewise.
  // B[i][j] = cell i-1 empty and the first j blocks in [0, i-1).
  // A[i][j] = cell i-1 empty and the first j blocks in [0, i-1), or block
  // j-1 ends at i-1 (occupying [i-L, i-1]) with a clean boundary before it.
  A[0] = 1;
  B[0] = 1;
  for (let j = 1; j <= k; j++) { A[j] = 0; B[j] = 0; }
  for (let i = 1; i <= n; i++) {
    A[i * stride] = emptyPref[i] === i ? 1 : 0;
    B[i * stride] = emptyPref[i] === i ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const L = clues[j - 1];
      const skip = canEmpty[i - 1] && A[(i - 1) * stride + j] ? 1 : 0;
      A[i * stride + j] = (skip || (i >= L && fillPref[i] - fillPref[i - L] === L && B[(i - L) * stride + j - 1])) ? 1 : 0;
      B[i * stride + j] = skip;
    }
  }

  // D[i][j]: blocks j..k-1 in cells [i, n).
  // D[n][k] = 1; D[n][j<k] = 0.
  D[n * stride + k] = 1;
  for (let j = 0; j < k; j++) D[n * stride + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    D[i * stride + k] = emptyPref[n] - emptyPref[i] === n - i ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const L = clues[j];
      let v = 0;
      if (canEmpty[i] && D[(i + 1) * stride + j]) {
        v = 1;
      } else if (i + L <= n && fillPref[i + L] - fillPref[i] === L && (i + L === n || canEmpty[i + L]) &&
        (i + L === n ? j + 1 === k : D[(i + L + 1) * stride + j + 1])) {
        v = 1;
      }
      D[i * stride + j] = v;
    }
  }
  // D[n][k] handled above; D[i][k] for i<n filled in the loop. Also the
  // D row for i=n, j<k is 0 (a block cannot fit in zero cells).
  if (!D[0]) return -1; // no placement at all

  let allKnown = true;
  // Possibly-filled via interval union: for each block, every valid start
  // covers [s, s+L); a cell is possibly filled iff some valid interval
  // covers it. (A start s for block j is valid iff the prefix before it
  // ends cleanly, the block fits the known cells, the separator after it
  // can be empty, and the suffix after it is placeable.)
  for (let i = 0; i <= n; i++) pfDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (!B[s * stride + j]) continue;
      if (fillPref[s + L] - fillPref[s] !== L) continue;
      if (s + L < n && !canEmpty[s + L]) continue;
      if (s + L === n ? j + 1 !== k : !D[(s + L + 1) * stride + j + 1]) continue;
      pfDiff[s]++;
      pfDiff[s + L]--;
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += pfDiff[p];
    const pf = canFill[p] && cover > 0 ? 1 : 0;
    let pe = 0; // possibly empty
    if (canEmpty[p]) {
      for (let j = 0; j <= k; j++) {
        if (A[p * stride + j] && D[(p + 1) * stride + j]) { pe = 1; break; }
      }
    }
    if (!pf && !pe) return -1;
    if (pf && !pe) out[p] = 1;
    else if (pe && !pf) out[p] = 2;
    else { out[p] = 0; allKnown = false; }
  }
  return allKnown ? 1 : 0;
}

// Number of placements of a line's clues consistent with its known cells,
// capped at CAP (counts above the cap are reported as CAP). Uses counting
// versions of the A/B tables: cntG[i][j] counts ways to place the first j
// blocks in [0, i) with cell i-1 empty; cntF[i][j] counts ways to place the
// first j blocks in [0, i) with no boundary condition.
const COUNT_CAP = 10000;
function countPlacements(clues, st) {
  const n = st.length;
  const k = clues.length;
  const stride = MAXN + 1;
  for (let i = 0; i < n; i++) {
    canFill[i] = st[i] !== 2 ? 1 : 0;
    canEmpty[i] = st[i] !== 1 ? 1 : 0;
  }
  fillPref[0] = 0;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    fillPref[i + 1] = fillPref[i] + canFill[i];
    emptyPref[i + 1] = emptyPref[i] + canEmpty[i];
  }
  // Range checks are inlined prefix-sum comparisons (no closures in the
  // hot loops), mirroring lineSolve: fillable(a,b) is
  // fillPref[b]-fillPref[a] === b-a, emptyable(a,b) is
  // emptyPref[b]-emptyPref[a] === b-a.
  const cap = (v) => (v > COUNT_CAP ? COUNT_CAP : v);
  cntG[0] = 1;
  cntF[0] = 1;
  for (let j = 1; j <= k; j++) { cntG[j] = 0; cntF[j] = 0; }
  for (let i = 1; i <= n; i++) {
    const e = emptyPref[i] === i ? 1 : 0;
    cntG[i * stride] = e;
    cntF[i * stride] = e;
    for (let j = 1; j <= k; j++) {
      const L = clues[j - 1];
      let g = 0;
      if (canEmpty[i - 1]) {
        g = cntG[(i - 1) * stride + j];
        const s = i - 1 - L;
        if (s >= 0 && fillPref[i - 1] - fillPref[s] === i - 1 - s && (s === 0 || canEmpty[s - 1])) g += cntG[s * stride + j - 1];
      }
      cntG[i * stride + j] = cap(g);
      let f = 0;
      if (canEmpty[i - 1]) f = cntF[(i - 1) * stride + j];
      if (i >= L && fillPref[i] - fillPref[i - L] === L) f += cntG[(i - L) * stride + j - 1];
      cntF[i * stride + j] = cap(f);
    }
  }
  return cntF[n * stride + k];
}

// Enumerate a line's placements (consistent with its known cells) in
// deterministic leftmost-first order, at most `limit` of them. Returns an
// array of Int8Array(n) (1 filled, 2 empty) or null when there are more
// than `limit` placements.
function enumeratePlacements(clues, st, limit) {
  const n = st.length;
  const k = clues.length;
  const out = [];
  const grid = new Int8Array(n);
  let over = false;
  const rec = (pos, bi) => {
    if (over) return;
    if (out.length >= limit) { over = true; return; }
    if (bi === k) {
      for (let i = pos; i < n; i++) {
        if (st[i] === 1) return;
        grid[i] = 2;
      }
      out.push(grid.slice());
      return;
    }
    const L = clues[bi];
    for (let s = pos; s + L <= n; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (st[i] === 1) { ok = false; break; }
      if (ok) for (let i = s; i < s + L; i++) if (st[i] === 2) { ok = false; break; }
      if (!ok) continue;
      if (s + L < n && st[s + L] === 1) continue;
      for (let i = pos; i < s; i++) grid[i] = 2;
      for (let i = s; i < s + L; i++) grid[i] = 1;
      if (s + L < n) grid[s + L] = 2;
      rec(s + L + 1, bi + 1);
      if (over) return;
    }
  };
  rec(0, 0);
  return over ? null : out;
}

// ---------------------------------------------------------------------------
// Puzzle solver. ctx: { lineBuf, q, inQ } scratch, reused across calls.
// propagate: queue-based line solving to a fixpoint. seed < 0 seeds all
// lines; seed >= 0 seeds only the row and column of that cell (used after a
// single-cell guess on a grid already at a fixpoint).
// Returns 1 solved, 0 stuck (fixpoint with unknowns), -1 contradiction.
// ---------------------------------------------------------------------------
function propagate(grid, W, H, rowClues, colClues, ctx, seed) {
  const q = ctx.q;
  const inQ = ctx.inQ;
  q.length = 0;
  inQ.fill(0); // a previous early -1 return may have left stale marks
  let qh = 0;
  const push = (id) => { if (!inQ[id]) { inQ[id] = 1; q.push(id); } };
  if (seed < 0) {
    for (let y = 0; y < H; y++) push(y);
    for (let x = 0; x < W; x++) push(H + x);
  } else {
    push(Math.floor(seed / W));
    push(H + (seed % W));
  }
  while (qh < q.length) {
    const id = q[qh++];
    inQ[id] = 0;
    if (id < H) {
      const y = id, off = y * W;
      const lineBuf = ctx.rowBuf; // exactly W long
      for (let x = 0; x < W; x++) lineBuf[x] = grid[off + x];
      const r = lineSolve(rowClues[y], lineBuf, lineBuf);
      if (r < 0) return -1;
      for (let x = 0; x < W; x++) {
        if (lineBuf[x] !== 0 && grid[off + x] === 0) {
          grid[off + x] = lineBuf[x];
          push(H + x);
        }
      }
    } else {
      const x = id - H;
      const lineBuf = ctx.colBuf; // exactly H long
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
      const r = lineSolve(colClues[x], lineBuf, lineBuf);
      if (r < 0) return -1;
      for (let y = 0; y < H; y++) {
        if (lineBuf[y] !== 0 && grid[y * W + x] === 0) {
          grid[y * W + x] = lineBuf[y];
          push(y);
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (grid[i] === 0) return 0;
  return 1;
}

// One probing pass over unknown cells, resuming from ctx.probeFrom. For
// each cell both values are tried with propagation: a contradiction forces
// the other value; cells on the probed cell's row or column forced
// identically by both trials are forced too. The grid is modified in place.
// Stops at the first forcing (so the caller can re-propagate and resume
// from there instead of probing on with stale information).
// Returns 1 solved, -1 contradiction, 0 no progress (whole grid scanned),
// 2 progress (probeFrom points past the forcing cell), 3 budget exhausted.
function probePass(grid, W, H, rowClues, colClues, ctx) {
  const N = W * H;
  for (let cell = ctx.probeFrom; cell < N; cell++) {
    if (grid[cell] !== 0) continue;
    if (work > WORK_BUDGET || work - ctx.puzzleWorkStart > PUZZLE_BUDGET) return 3;
    const g1 = grid.slice();
    g1[cell] = 1;
    const r1 = propagate(g1, W, H, rowClues, colClues, ctx, cell);
    if (r1 === 1) { grid.set(g1); return 1; }
    const g2 = grid.slice();
    g2[cell] = 2;
    const r2 = propagate(g2, W, H, rowClues, colClues, ctx, cell);
    if (r2 === 1) { grid.set(g2); return 1; }
    if (r1 === -1 && r2 === -1) return -1;
    let progress = false;
    if (r1 === -1) { grid[cell] = 2; progress = true; }
    else if (r2 === -1) { grid[cell] = 1; progress = true; }
    else {
      // Cells forced identically by both trials are forced here. The scan
      // is O(W*H) per probe, negligible next to the two propagations.
      for (let i = 0; i < N; i++) {
        if (grid[i] === 0 && g1[i] !== 0 && g1[i] === g2[i]) { grid[i] = g1[i]; progress = true; }
      }
    }
    if (progress) { ctx.probeFrom = cell + 1; return 2; }
  }
  ctx.probeFrom = 0;
  return 0;
}

// Propagate + probe to a fixpoint. Returns 1 solved, 0 stalled,
// -1 contradiction, 3 budget exhausted.
function strengthen(grid, W, H, rowClues, colClues, ctx) {
  for (;;) {
    const r = propagate(grid, W, H, rowClues, colClues, ctx, -1);
    if (r !== 0) return r;
    const p = probePass(grid, W, H, rowClues, colClues, ctx);
    if (p !== 2) return p; // 1 solved, -1 contradiction, 0 stalled, 3 budget
    // p === 2: a cell was forced; re-propagate, then resume probing from
    // probeFrom (which points just past the forcing cell).
  }
}

function countUnknown(grid, W, H, isRow, idx) {
  let c = 0;
  if (isRow) {
    const off = idx * W;
    for (let x = 0; x < W; x++) if (grid[off + x] === 0) c++;
  } else {
    for (let y = 0; y < H; y++) if (grid[y * W + idx] === 0) c++;
  }
  return c;
}

// Pick the unknown cell on the most-constrained line (fewest unknowns;
// rows before columns, lowest index first), first unknown cell on it.
function chooseCell(grid, W, H) {
  let bestLine = -1; // >=0 row, <0 column (~idx)
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    const c = countUnknown(grid, W, H, true, y);
    if (c > 0 && c < bestCount) { bestCount = c; bestLine = y; }
  }
  for (let x = 0; x < W; x++) {
    const c = countUnknown(grid, W, H, false, x);
    if (c > 0 && c < bestCount) { bestCount = c; bestLine = ~x; }
  }
  if (bestLine < 0) {
    const x = ~bestLine;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) return y * W + x;
  } else {
    const off = bestLine * W;
    for (let x = 0; x < W; x++) if (grid[off + x] === 0) return off + x;
  }
  return -1;
}

function countUnknowns(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) c++;
  return c;
}

function applyPlacement(grid, W, isRow, idx, placement) {
  if (isRow) {
    const off = idx * W;
    for (let x = 0; x < placement.length; x++) grid[off + x] = placement[x];
  } else {
    for (let y = 0; y < placement.length; y++) grid[y * W + idx] = placement[y];
  }
}

// Pick the branching move at a fixpoint: the line (row or column) with the
// fewest placements (> 1), rows first on a tie. Returns null when no line
// has unknowns, else { isRow, idx, count, placements } where placements is
// the enumerated list when count <= 64, else null (fall back to a cell).
function pickBranch(grid, W, H, rowClues, colClues, ctx) {
  let best = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    const lineBuf = ctx.rowBuf; // exactly W long
    let unk = 0;
    const off = y * W;
    for (let x = 0; x < W; x++) { lineBuf[x] = grid[off + x]; if (lineBuf[x] === 0) unk++; }
    if (unk === 0) continue;
    const c = countPlacements(rowClues[y], lineBuf);
    if (c > 1 && c < bestCount) { bestCount = c; best = { isRow: true, idx: y, count: c }; }
  }
  for (let x = 0; x < W; x++) {
    const lineBuf = ctx.colBuf; // exactly H long
    let unk = 0;
    for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === 0) unk++; }
    if (unk === 0) continue;
    const c = countPlacements(colClues[x], lineBuf);
    if (c > 1 && c < bestCount) { bestCount = c; best = { isRow: false, idx: x, count: c }; }
  }
  if (!best) return null;
  if (best.count <= 64) {
    const line = new Int8Array(best.isRow ? W : H);
    if (best.isRow) {
      const off = best.idx * W;
      for (let x = 0; x < W; x++) line[x] = grid[off + x];
      best.placements = enumeratePlacements(rowClues[best.idx], line, 64);
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + best.idx];
      best.placements = enumeratePlacements(colClues[best.idx], line, 64);
    }
  } else {
    best.placements = null;
  }
  return best;
}

function solvePuzzle(W, H, rowClues, colClues) {
  const grid = new Int8Array(W * H);
  const ctx = {
    rowBuf: new Int8Array(W),
    colBuf: new Int8Array(H),
    q: [],
    inQ: new Uint8Array(W + H),
    probeFrom: 0,
    puzzleWorkStart: work,
  };
  let best = grid.slice();
  let bestUnknown = W * H;

  // Iterative DFS with an explicit stack. Frames:
  //   { kind: 0, grid, cell, stage } — single-cell branch, stage 0 filled
  //     tried, 1 empty to try next.
  //   { kind: 1, grid, isRow, idx, placements, pi } — whole-line branch,
  //     pi is the next placement index to try.
  const stack = [];
  let cur = grid;
  while (true) {
    if (work > WORK_BUDGET || work - ctx.puzzleWorkStart > PUZZLE_BUDGET) return { grid: best, solved: false };
    ctx.probeFrom = 0;
    const r = strengthen(cur, W, H, rowClues, colClues, ctx);
    if (r === 1) return { grid: cur, solved: true };
    if (r === 3) return { grid: best, solved: false };
    if (r === 0) {
      const u = countUnknowns(cur);
      if (u < bestUnknown) { bestUnknown = u; best = cur.slice(); }
      const branch = pickBranch(cur, W, H, rowClues, colClues, ctx);
      if (!branch) return { grid: cur, solved: true };
      if (branch.placements) {
        stack.push({ kind: 1, grid: cur.slice(), isRow: branch.isRow, idx: branch.idx, placements: branch.placements, pi: 0 });
        cur = cur.slice();
        applyPlacement(cur, W, branch.isRow, branch.idx, branch.placements[0]);
      } else {
        const cell = chooseCell(cur, W, H);
        if (cell < 0) return { grid: cur, solved: true };
        stack.push({ kind: 0, grid: cur.slice(), cell, stage: 0 });
        cur = cur.slice();
        cur[cell] = 1; // try filled first (planted density is >= ~50%)
      }
      continue;
    }
    // Contradiction: backtrack to the nearest frame with an untried option.
    let advanced = false;
    while (stack.length > 0) {
      const f = stack[stack.length - 1];
      if (f.kind === 0) {
        if (f.stage === 0) {
          f.stage = 1;
          cur = f.grid.slice();
          cur[f.cell] = 2; // now try empty
          advanced = true;
          break;
        }
      } else if (f.pi + 1 < f.placements.length) {
        f.pi++;
        cur = f.grid.slice();
        applyPlacement(cur, W, f.isRow, f.idx, f.placements[f.pi]);
        advanced = true;
        break;
      }
      stack.pop();
    }
    if (!advanced) return { grid: best, solved: false };
  }
}

// ---------------------------------------------------------------------------
// Driver: read every instance, solve, write solutions.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

for (const id of readdirSync(INPUT).sort()) {
  const { W, H, rows, cols } = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(W, H, rows, cols);
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === 1 ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), out.join('\n') + '\n');
}

// The sums behind the team page. No screen code. Throwaway.
globalThis.Team = (() => {
  const PIECES = ['us', 'small', 'world', 'emerging', 'bonds', 'gold', 'goods', 'cash'], TURNS = 10, STEP = 6, MONEY = 50000, GOAL = 70000, LIMIT = 0.25, SWAPS = 3, FEE = 0.001, YEARS = 10.95;
  let D;
  const load = d => { D = d; };
  const starts = () => Array.from({ length: D.months.length - TURNS * STEP }, (_, i) => i);
  // One turn: money split equally over six slots at its start, then left alone for six months.
  const play = (slots, at, money) => Array.from({ length: STEP }, (_, i) => money * slots.reduce((a, k) => a + D.level[k][at + i + 1] / D.level[k][at], 0) / 6);
  const moves = (slots, at) => slots.map(k => D.level[k][at + STEP] / D.level[k][at] - 1);
  const begin = (start, team, active) => ({ start, team, first: active, active, turn: 0, left: SWAPS, path: [MONEY], swaps: [] });
  function next(r, to = r.active) {                   // hold, or swap to another character, then six months pass. With no swaps left it holds
    let money = r.path.at(-1);
    if (to !== r.active && (r.left || !r.turn)) { if (r.turn) { r.left--; money *= 1 - FEE; r.swaps.push({ turn: r.turn, from: r.active, to }); } else r.first = to; r.active = to; }
    r.path.push(...play(r.team[r.active], r.start + r.turn * STEP, money)); r.turn++;
  }
  const worst = path => { let p = 0, w = 0; for (const v of path) { p = Math.max(p, v); w = Math.min(w, v / p - 1); } return w; };
  const replay = (r, swaps, first = r.first) => { const q = begin(r.start, r.team, first); for (let t = 0; t < TURNS; t++) next(q, swaps.find(s => s.turn === t)?.to ?? q.active); return q.path; };
  // What each swap added, judged as if no more came after it, and how often that swap paid off over every stretch as long.
  const judge = r => r.swaps.map((s, i) => {
    const money = replay(r, r.swaps.slice(0, i + 1)).at(-1) - replay(r, r.swaps.slice(0, i)).at(-1), n = TURNS - s.turn;
    const run = (c, a) => { let m = 1; for (let t = 0; t < n; t++) m = play(r.team[c], a + t * STEP, m).at(-1); return m; };
    const all = Array.from({ length: D.months.length - n * STEP }, (_, a) => run(s.to, a) > run(s.from, a));
    return { ...s, money, often: all.filter(Boolean).length / all.length };
  });
  // Five scores from 0 to 100: 0 is the worst single piece in that test, 100 the best.
  const mixed = slots => [0, 1, 2, 3, 4].map(i => { const v = slots.reduce((a, k) => a + D.tests[k][i], 0) / 6; return i === 4 ? v ** (1 / YEARS) - 1 : v - 1; });
  function shape(slots) {
    const alone = PIECES.map(k => mixed(Array(6).fill(k)));
    return mixed(slots).map((v, i) => { const xs = alone.map(a => a[i]), lo = Math.min(...xs), hi = Math.max(...xs); return { real: v, score: Math.round((v - lo) / (hi - lo) * 100) }; });
  }
  return { PIECES, TURNS, STEP, MONEY, GOAL, LIMIT, SWAPS, load, data: () => D, starts, begin, next, moves, worst, replay, judge, shape };
})();

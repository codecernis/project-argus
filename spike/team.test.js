// Plain node. Throwaway.
const assert = require('node:assert'); require('./team-engine.js');
const T = globalThis.Team, d = require('./team.json'); T.load(d);
const test = (n, f) => { try { f(); console.log('ok   ', n); } catch (e) { process.exitCode = 1; console.log('FAIL ', n, e.message.split('\n')[0]); } };
const TEAM = [['us', 'us', 'us', 'small', 'world', 'emerging'], ['us', 'us', 'world', 'bonds', 'bonds', 'gold'], ['us', 'bonds', 'gold', 'goods', 'cash', 'cash']];
const run = (s, f) => { const r = T.begin(s, TEAM, 1); while (r.turn < 10) T.next(r, f(r) ?? r.active); return r; };
test('one piece in every slot is that piece', () => { const r = T.begin(20, [Array(6).fill('gold')], 0); while (r.turn < 10) T.next(r); assert.ok(Math.abs(r.path.at(-1) / 50000 - d.level.gold[80] / d.level.gold[20]) < 1e-9); assert.strictEqual(r.path.length, 61); });
test('three swaps, no more', () => { const r = run(5, q => q.turn ? (q.active + 1) % 3 : 1); assert.strictEqual(r.swaps.length, 3); assert.strictEqual(r.path.length <= 61, true); });
test('swap effects add up', () => { const r = run(40, q => ({ 3: 2, 5: 0, 8: 1 })[q.turn]); const sum = T.judge(r).reduce((a, s) => a + s.money, 0); assert.ok(Math.abs(sum - (r.path.at(-1) - T.replay(r, []).at(-1))) < 1e-6); });
test('no look-ahead', () => { const a = run(30, q => q.turn === 2 ? 2 : null), o = structuredClone(d); for (const k in o.level) for (let i = 61; i < o.level[k].length; i++) o.level[k][i] *= 2; T.load(o); const b = run(30, q => q.turn === 2 ? 2 : null); T.load(d); assert.deepStrictEqual(a.path.slice(0, 31), b.path.slice(0, 31)); assert.notStrictEqual(a.path[31], b.path[31]); });
test('shape', () => { for (const t of TEAM) for (const x of T.shape(t)) assert.ok(x.score >= 0 && x.score <= 100); assert.ok(Math.abs(T.shape(Array(6).fill('us'))[0].real + 0.55) < 0.01); });
if (process.argv[2] === 'habits') {
  const best = (r) => { let b = 0, m = -9; r.team.forEach((t, i) => { const v = T.moves(t, r.start + (r.turn - 1) * 6).reduce((a, x) => a + x, 0); if (v > m) { m = v; b = i; } }); return b; };
  let seed = 9; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, top = r => Math.max(...r.path), now = r => r.path.at(-1);
  const H = { 'never, Striker': r => r.turn ? null : 0, 'never, Allround': () => null, 'never, Guard': r => r.turn ? null : 2, random: r => Math.floor(rnd() * 3), 'last turn best': r => r.turn ? best(r) : 1, 'down 10%, Guard': r => now(r) / top(r) < .9 ? 2 : null, 'goal, Guard': r => now(r) >= 70000 ? 2 : null, 'goal Guard, behind Striker': r => now(r) >= 70000 ? 2 : r.turn === 5 ? 0 : null };
  const pc = x => (100 * x).toFixed(0).padStart(4) + '%';
  console.log(''.padEnd(28), 'goal  kept  both  avg short  worst   | goal by start: 2006-10, 2011-15, 2016-21');
  for (const [n, f] of Object.entries(H)) { const all = T.starts().map(s => { const r = run(s, f), v = now(r), g = v >= 70000, k = T.worst(r.path) >= -.25; return { s: d.months[s], v, g, k }; }), avg = (xs, q) => xs.filter(q).length / xs.length, miss = all.filter(x => !x.g); console.log(n.padEnd(28), pc(avg(all, x => x.g)), pc(avg(all, x => x.k)), pc(avg(all, x => x.g && x.k)), Math.round(miss.reduce((a, x) => a + 70000 - x.v, 0) / (miss.length || 1)).toString().padStart(8), Math.round(Math.min(...all.map(x => x.v))).toString().padStart(8), '  |', [['2006', '2011'], ['2011', '2016'], ['2016', '2027']].map(([a, b]) => pc(avg(all.filter(x => x.s >= a && x.s < b), x => x.g))).join(' ')); }
}

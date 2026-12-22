// Plain node. Reference figures were worked out separately in Python. Throwaway.
const assert = require('node:assert');
require('./engine.js');
const E = globalThis.Engine, data = require('./data.json');
E.load(data);
const test = (name, fn) => { try { fn(); console.log(`ok    ${name}`); } catch (e) { process.exitCode = 1; console.log(`FAIL  ${name}: ${e.message.split('\n').slice(0, 3).join(' ')}`); } };
const near = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what}: got ${got}, want ${want}`);
const ALL = [...E.RULES, 'cash'], [home, cafe, uni] = E.NEEDS || [], SPLIT = { cautious: 0.35, trend: 0.30, double: 0.35 };
const ask = n => ({ amount: n.amount, money: 50000, years: n.years });
const spread = (n, count = 40) => { const s = E.starts(n.years); return Array.from({ length: count }, (_, i) => s[Math.round(i * (s.length - 1) / (count - 1))]); };
const changed = () => {                               // a run with three changes on different days
  const r = E.begin(E.starts(5)[200], { hold: 0.5, trend: 0.5 }, 0.2, cafe);
  for (const [days, plan, why] of [[100, { cash: 1 }, 'a'], [200, { mix: 0.4, double: 0.6 }, 'b'], [300, { trend: 1 }, 'c']]) { const to = r.day + days; while (r.day < to) E.advance(r, to - r.day); E.change(r, plan, why); }
  while (E.advance(r) !== 'end');
  return r;
};

const REACH = { bonds: [.4720, .2277, .2226], cautious: [.5458, .3479, .3338], mix: [.6895, .5007, .4359], trend: [.7332, .6054, .5085], dip: [.3995, .1980, .1314], steady: [.7606, .6209, .5070], hold: [.7579, .6393, .5595], double: [.7100, .6322, .5827], cash: [.2585, .1018, 0] };
test('start counts', () => assert.deepStrictEqual(E.NEEDS.map(n => E.starts(n.years).length), [731, 707, 647]));
for (const k of ALL) test(`reach: ${k}`, () => E.NEEDS.forEach((n, i) => near(E.outlook({ [k]: 1 }, ask(n)).reach, REACH[k][i], 0.002, n.id)));
test('the split: reach, short, least', () => E.NEEDS.forEach((n, i) => {
  const o = E.outlook(SPLIT, ask(n));
  near(o.reach, [.7059, .5898, .5688][i], 0.002, `${n.id} reach`); near(o.short, [6314, 13727, 33920][i], 5, `${n.id} short`); near(o.least, [38543, 45955, 58386][i], 5, `${n.id} least`);
}));
test('starts where no split got there', () => E.NEEDS.forEach((n, i) => {
  // Ending money is linear in the split, so if no single strategy got there, no split did.
  const grown = ALL.map(k => { let g = 1; return (k === 'cash' ? data.cash : data.ret[k]).map(x => g *= 1 + x); });
  const starts = E.starts(n.years), end = a => E.begin(a, {}, 1, n).end;
  const none = starts.filter(a => grown.every(g => 50000 * g[end(a)] / g[a] < n.amount));
  near(none.length / starts.length, [.03, .18, .30][i], 0.005, n.id);
  if (none.length) assert.strictEqual(E.anyMix(none[0], 0.2, n).met, 0);
}));
test('risk labels', () => assert.deepStrictEqual(E.RULES.map(k => E.outlook({ [k]: 1 }).risk), ['safe', 'safe', 'medium', 'medium', 'medium', 'high', 'high', 'high']));
test('pauses: end date, half once, there once, none on the last day', () => {
  for (const n of E.NEEDS) for (const s of spread(n)) {
    const r = E.begin(s, SPLIT, 0.2, n), seen = { pause: 0, there: 0, half: 0 };
    assert.strictEqual(r.years, n.years);
    let what, first = -1;
    while ((what = E.advance(r)) !== 'end') if (what !== 'quarter') { seen[what]++; assert.ok(r.day < r.end, 'paused on the last day'); if (what === 'there') assert.ok(r.path.at(-1) >= n.amount); }
    first = r.path.findIndex((v, i) => i > 0 && i < r.path.length - 1 && v >= n.amount);
    assert.ok(seen.half <= 1 && seen.there <= 1 && r.halfDone && r.thereDone === first > 0);
    assert.strictEqual(r.day, r.end);
    const date = `${+data.dates[s].slice(0, 4) + n.years}${data.dates[s].slice(4)}`;
    assert.ok(data.dates[r.end] <= date && !(data.dates[r.end + 1] <= date));
  }
});
test('advance matches untouched', () => {
  for (const n of E.NEEDS) for (const s of spread(n)) {
    const r = E.begin(s, SPLIT, 0.2, n), u = E.untouched(s, SPLIT, n);
    while (E.advance(r) !== 'end');
    assert.deepStrictEqual([r.path, r.worst, r.peak], [u.path, u.worst, u.peak]);
  }
});
test('choices add up and replay the run', () => {
  const r = changed(), c = E.choices(r), same = E.untouched(r.start, r.plan, r.need);
  assert.strictEqual(c.length, 3);
  near(c.reduce((a, x) => a + x.money, 0), r.path.at(-1) - same.path.at(-1), 0.01, 'money');
  near(c.reduce((a, x) => a + x.fall, 0), r.worst - same.worst, 1e-9, 'fall');
  assert.deepStrictEqual(c.map(x => [x.day, x.plan, x.why]), r.changes.map(x => [x.day, x.plan, x.why]));
  assert.deepStrictEqual(E.choices(same), []);
});
test('lanes cover the run and stop when dropped', () => {
  const r = E.begin(E.starts(5)[100], { double: 0.5, mix: 0.5 }, 0.2, cafe);
  E.advance(r, 100);
  const whole = k => { const l = E.lane(r, k); assert.strictEqual(l[0].from, 0); l.slice(1).forEach((s, i) => assert.strictEqual(s.from, l[i].to)); assert.strictEqual(l.at(-1).to, r.day - r.start); return l; };
  assert.deepStrictEqual(whole('double'), [{ from: 0, to: r.day - r.start, shares: 2, bonds: 0 }]);
  for (const s of whole('mix')) near(s.shares + s.bonds, 1, 1e-9, 'mix');
  assert.deepStrictEqual(E.lane(r, 'trend'), []);
  const d = r.day; E.change(r, { mix: 1 }, 'x'); E.advance(r, 50);
  assert.strictEqual(E.lane(r, 'double').at(-1).to, d + 1 - r.start);
  const e = r.day; E.change(r, { double: 1 }, 'y'); E.advance(r, 50);
  assert.deepStrictEqual(E.lane(r, 'double').map(s => [s.from, s.to]), [[0, d + 1 - r.start], [e + 1 - r.start, r.day - r.start]]);
});
test('deal', () => {
  assert.deepStrictEqual([0, 0.5, 0.99].map(x => E.deal([], () => x).id), ['home', 'cafe', 'university']);
  for (const x of [0, 0.5, 0.99]) assert.notStrictEqual(E.deal([{ need: 'home' }], () => x).id, 'home');
  assert.strictEqual(E.deal([{ when: 'old' }, { need: 'home' }, { need: 'cafe' }, {}], () => 0).id, 'university');
});
test('outlook over days left', () => {
  const o = E.outlook({ cash: 1 }, { amount: 60000, money: 60000, days: 500 });
  assert.deepStrictEqual([o.reach, o.short], [1, null]);
  assert.deepStrictEqual(Object.keys(E.outlook({ hold: 1 })), ['typical', 'deepest', 'risk']);
});
test('judge and anyMix', () => {
  assert.deepStrictEqual(E.judge([100, 80, 120], 0.25, 120), { worst: 80 / 100 - 1, money: 120, kept: true, met: true, pass: true });
  assert.deepStrictEqual(E.judge([100, 70, 90], 0.2, 100), { worst: 70 / 100 - 1, money: 90, kept: false, met: false, pass: false });
  const a = E.anyMix(E.starts(3)[300], 0.2, home);
  assert.deepStrictEqual(Object.keys(a), ['tried', 'met', 'passed']);
  assert.ok(a.tried === 425 && a.passed <= a.met && a.met <= a.tried);
});
test('stretches never overlap', () => {
  for (const n of E.NEEDS) {
    const s = E.stretches(SPLIT, 0.2, n);
    assert.ok(s.length > 4 && s[0].from === data.dates[0]);
    s.slice(1).forEach((x, i) => assert.ok(x.from >= s[i].to));
    for (const x of s) assert.ok(x.from < x.to && x.pass === (x.kept && x.met) && x.met === x.money >= n.amount);
  }
});
test('no look-ahead', () => {
  const play = () => {
    const r = E.begin(E.starts(10)[120], SPLIT, 0.2, uni), stops = [];
    while (r.day < r.start + 1500) stops.push([E.advance(r), r.day]);
    return { r, stops };
  };
  const a = play(), X = a.r.start + 700, other = structuredClone(data);
  for (const v of [other.cash, ...Object.values(other.ret), ...Object.values(other.held)]) for (let i = X + 1; i < v.length; i++) v[i] = -v[i] / 2;
  E.load(other); const b = play(); E.load(data);
  const upto = p => [p.r.path.slice(0, 701), p.r.shares.slice(0, 700), p.stops.filter(([, d]) => d <= X), E.RULES.map(k => E.lane(p.r, k).filter(s => s.to < 700))];
  assert.ok(a.stops.some(([w, d]) => w !== 'quarter' && d <= X));
  assert.deepStrictEqual(upto(b), upto(a));
  assert.notStrictEqual(b.r.path.at(-1), a.r.path.at(-1));
});
test('extremes: best, best within the limit and worst of every 5% split', () => {
  const s = data.dates.indexOf('1977-04-01'), x = E.extremes(s, 0.3, uni);
  assert.strictEqual(x.tried, 69321);
  assert.strictEqual(x.best.plan.double, 1); near(x.best.money, 294290, 1, 'best'); near(x.best.worst, -0.54, 0.001, 'best fall');
  for (const n of E.NEEDS) for (const a of spread(n, 8)) {
    const { best, within, worst } = E.extremes(a, 0.2, n), mine = E.untouched(a, SPLIT, n).path.at(-1);
    assert.ok(worst.money <= mine && mine <= best.money && worst.money <= within.money && within.money <= best.money && within.worst >= -0.2);
    for (const c of [best, within, worst]) {
      const again = E.untouched(a, c.plan, n); near(c.money, again.path.at(-1), 0.01, 'replayed'); near(c.worst, E.worst(again.path), 1e-9, 'fall');
      near(again.path[c.low - a] / again.path[c.from - a] - 1, c.worst, 1e-9, 'fall dates');
    }
  }
});
test('a strategy is only judged while it was held', () => {
  const r = changed();                                // hold+trend, cash, mix+double, trend
  for (const [k, n] of [['trend', 2], ['double', 1], ['bonds', 0]]) assert.strictEqual(E.spells(r, k).length, n, k);
  const [a, b] = E.spells(r, 'double')[0];
  assert.deepStrictEqual([a, b], [r.changes[1].day + 1, r.changes[2].day + 1]);
  const f = E.hurt(r, 'double'); assert.ok(f.from >= a && f.low <= b);
  const h = E.begin(r.start, { hold: 1 }, 0.2, cafe); while (E.advance(h) !== 'end');
  near(E.hurt(h, 'hold').fall, E.worst(h.path), 1e-9, 'whole run');
});
test('stat sheet', () => {
  const s = E.sheet({ hold: 1 }), row = id => s.find(x => x.id === id);
  assert.deepStrictEqual(s.map(x => [x.id, x.each.length]), [['slide', 3], ['crash', 3], ['rates', 3], ['choppy', 3], ['rise', 3]]);
  near(row('slide').each[0].v, -0.44, 0.01, '1973-74'); near(row('crash').each[0].v, -0.33, 0.01, '1987'); near(row('rise').each[1].v, 0.227, 0.002, '1990-98 a year');
  near(row('slide').now, row('slide').each.reduce((a, x) => a + x.v, 0) / 3, 1e-9, 'average');
  const cash = E.sheet({ cash: 1 }); assert.ok(cash.every(x => x.now > 0));
  const half = E.sheet({ hold: 0.5, cash: 0.5 })[0].each[0].v; near(half, (row('slide').each[0].v + cash[0].each[0].v) / 2, 1e-9, 'half and half');
  for (const [id, k] of [['slide', 'hold'], ['crash', 'hold'], ['rates', 'bonds']]) assert.ok(E.sheet({ [k]: 1 }).find(x => x.id === id).each.every(x => x.v < -0.15), id);
  assert.ok(row('choppy').each.every(x => Math.abs(x.v) < 0.03));
});
test('who caused the worst fall', () => {
  for (const r of [changed(), E.untouched(E.starts(10)[170], { trend: .3, steady: .35, double: .35 }, uni)]) {
    const b = E.blame(r); near(b.fall, E.worst(r.path), 1e-9, 'fall'); near(Object.values(b.parts).reduce((a, x) => a + x, 0), b.fall, 0.002, 'parts add up');
  }
});

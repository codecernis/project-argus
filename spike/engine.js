// The sums behind a run. No screen code. Throwaway.
globalThis.Engine = (() => {
  const RULES = ['bonds', 'cautious', 'mix', 'trend', 'dip', 'steady', 'hold', 'double'], COST = 0.0005, YEARS = 10, QUARTER = 63;
  const NEEDS = [{ id: 'home', years: 3, amount: 60000 }, { id: 'cafe', years: 5, amount: 75000 }, { id: 'university', years: 10, amount: 125000 }];
  let D;
  let grown, months, spans;
  const load = d => {
    D = d; grown = {};
    for (const k of [...RULES, 'cash']) { let g = 1; grown[k] = Float64Array.from(k === 'cash' ? d.cash : d.ret[k], r => g *= 1 + r); }
    months = d.dates.flatMap((x, i) => i === 0 || x.slice(0, 7) !== d.dates[i - 1].slice(0, 7) ? [i] : []);
    spans = {};
  };
  const mid = xs => { const s = [...xs].sort((p, q) => p - q), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  // How a split did left alone: its falls over every 10-year stretch and, with an `ask`, how often it got there.
  function outlook(plan, ask = null) {
    const ks = [...RULES, 'cash'].filter(k => plan[k] > 0), g = ks.map(k => grown[k]), falls = [];
    for (const [a, b] of pairs(YEARS)) {
      const w = ks.map((k, j) => plan[k] / g[j][a]);
      let peak = 0, low = 0;
      for (let i = a; i <= b; i++) { let v = 0; for (let j = 0; j < w.length; j++) v += w[j] * g[j][i]; if (v > peak) peak = v; else if (v / peak - 1 < low) low = v / peak - 1; }
      falls.push(low);
    }
    const typical = mid(falls), out = { typical, deepest: Math.min(...falls), risk: typical > -0.0001 ? 'none' : typical > -0.15 ? 'safe' : typical > -0.30 ? 'medium' : 'high' };
    if (!ask) return out;
    const { amount, money, years, days } = ask, over = years ? pairs(years) : months.filter(i => i + days < D.dates.length).map(i => [i, i + days]);
    const ends = over.map(([a, b]) => money * ks.reduce((v, k, j) => v + plan[k] * (g[j][b] / g[j][a]), 0)), missed = ends.filter(v => v < amount);
    return { ...out, reach: 1 - missed.length / ends.length, short: missed.length ? mid(missed.map(v => amount - v)) : null, least: Math.min(...ends) };
  }
  const after = (i, years) => {                       // the last trading day on or before the same date, years later
    const day = `${+D.dates[i].slice(0, 4) + years}${D.dates[i].slice(4)}`;
    if (day > D.dates.at(-1)) return -1;
    let lo = i, hi = D.dates.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; D.dates[m] <= day ? lo = m : hi = m - 1; }
    return lo;
  };
  const starts = (years = YEARS) => months.filter(i => after(i, years) > 0);
  const pairs = years => spans[years] ||= starts(years).map(i => [i, after(i, years)]);
  function deal(runs, random = Math.random) {         // one of the needs played least often
    const n = NEEDS.map(x => runs.filter(r => r.need === x.id).length), few = NEEDS.filter((x, i) => n[i] === Math.min(...n));
    return few[Math.floor(random() * few.length)];
  }
  const total = s => Object.values(s).reduce((a, b) => a + b, 0);
  const split = (money, plan) => Object.fromEntries([...RULES, 'cash'].map(k => [k, money * (plan[k] || 0)]));

  // A run keeps one pot per strategy. Pots drift apart until the split is changed.
  function begin(start, plan, limit, need, money = 50000) {
    return { start, end: after(start, need.years), need, years: need.years, halfDone: false, thereDone: false, day: start, plan, limit, money, pots: split(money, plan), peak: money, next: 10,
      path: [money], shares: [], pending: null, changes: [], pauses: 0, worst: 0 };
  }
  function oneDay(r) {
    const i = ++r.day, before = total(r.pots);
    r.shares.push(RULES.reduce((a, k) => a + r.pots[k] * D.held[k][i], 0) / before);
    for (const k of RULES) r.pots[k] *= 1 + D.ret[k][i];
    r.pots.cash *= 1 + D.cash[i];
    if (r.pending) {                                  // decided at one close, traded at the next
      const now = total(r.pots), want = split(now, r.pending);
      const moved = Object.keys(want).reduce((a, k) => a + Math.abs(want[k] - r.pots[k]), 0) / 2;
      r.pots = split(now - moved * COST, r.pending); r.pending = null;
    }
    const v = total(r.pots);
    r.path.push(v);
    if (v > r.peak) { r.peak = v; r.next = 10; }
    r.worst = Math.min(r.worst, v / r.peak - 1);
  }
  function advance(r, days = QUARTER) {               // up to a quarter, stopping at a further 10% fall, the amount or halfway
    const stop = Math.min(r.end, r.day + days);
    while (r.day < stop) {
      oneDay(r);
      if (r.day >= r.end) break;
      const v = r.path.at(-1), fall = (1 - v / r.peak) * 100, fell = fall >= r.next;
      const there = !r.thereDone && v >= r.need.amount, half = !r.halfDone && r.day - r.start >= (r.end - r.start) / 2;
      while (fall >= r.next) r.next += 10;
      r.thereDone ||= there; r.halfDone ||= half;
      if (fell) r.pauses++;
      if (fell || there || half) return fell ? 'pause' : there ? 'there' : 'half';
    }
    return r.day >= r.end ? 'end' : 'quarter';
  }
  function change(r, plan, why) { r.pending = plan; r.changes.push({ day: r.day, plan, why }); }

  const worst = path => { let p = -Infinity, w = 0; for (const v of path) { p = Math.max(p, v); w = Math.min(w, v / p - 1); } return w; };
  function untouched(start, plan, need, money = 50000) {
    const r = begin(start, plan, 1, need, money); while (r.day < r.end) oneDay(r); return r;
  }
  function choices(r) {                               // what each change added, judged as if no more came after it
    const replay = n => {
      const q = begin(r.start, r.plan, r.limit, r.need, r.money);
      while (q.day < q.end) { for (const c of r.changes.slice(0, n)) if (c.day === q.day) q.pending = c.plan; oneDay(q); }
      return q;
    };
    let last = replay(0);
    return r.changes.map(({ day, plan, why }, i) => {
      const now = replay(i + 1), out = { day, plan, why, money: now.path.at(-1) - last.path.at(-1), fall: now.worst - last.worst };
      last = now; return out;
    });
  }
  function lane(r, k) {                               // when strategy k was held, and what it was in
    const out = [];
    for (let i = r.start + 1; i <= r.day; i++) {
      const plan = r.changes.findLast(c => c.day + 2 <= i)?.plan ?? r.plan;
      if (!(plan[k] > 0)) continue;
      const shares = Math.round((D.held[k]?.[i] ?? 0) * 20) / 20, bonds = k === 'bonds' ? 1 : k === 'mix' || k === 'cautious' ? 1 - shares : 0;
      const to = i - r.start, last = out.at(-1);
      if (last?.to === to - 1 && last.shares === shares && last.bonds === bonds) last.to = to; else out.push({ from: to - 1, to, shares, bonds });
    }
    return out;
  }
  function plainMix(r) {                              // the same average amount in shares, the rest in cash
    const w = r.shares.reduce((a, b) => a + b, 0) / r.shares.length, path = [r.money];
    for (let i = r.start + 1; i <= r.end; i++) path.push(path.at(-1) * (1 + w * D.ret.hold[i] + (1 - w) * D.cash[i]));
    return { w, path };
  }
  function judge(path, limit, amount) {
    const w = worst(path), money = path.at(-1), kept = w >= -limit, met = money >= amount;
    return { worst: w, money, kept, met, pass: kept && met };
  }
  function stretches(plan, limit, need) {             // separate stretches only, never overlapping
    const out = [];
    for (let i = 0; i >= 0 && after(i, need.years) > 0; i = after(i, need.years)) {
      const r = untouched(i, plan, need); out.push({ from: D.dates[i], to: D.dates[r.end], ...judge(r.path, limit, need.amount) });
    }
    return out;
  }
  function anyMix(start, limit, need) {               // every split in quarters, up to three strategies; counts only
    const end = after(start, need.years), alone = [...RULES, 'cash'].map(k => { const p = [1]; for (let i = start + 1; i <= end; i++) p.push(p.at(-1) * (1 + (k === 'cash' ? D.cash[i] : D.ret[k][i]))); return p; });
    let tried = 0, met = 0, passed = 0;
    const go = (k, left, w) => {
      if (k === RULES.length) {
        w = [...w, left]; if (w.slice(0, RULES.length).filter(Boolean).length > 3) return; tried++;
        const path = alone[0].map((_, i) => w.reduce((a, x, j) => a + x / 4 * alone[j][i], 0)), j = judge(path, limit, need.amount / 50000);
        met += j.met; passed += j.pass;
        return;
      }
      for (let x = 0; x <= left; x++) go(k + 1, left - x, [...w, x]);
    };
    go(0, 4, []);
    return { tried, met, passed };
  }
  function failure(k, start, end) {                   // the worst fall of one strategy, and what its rule was doing
    let v = 1, peak = 1, at = start, w = 0, from = start, low = start;
    for (let i = start + 1; i <= end; i++) { v *= 1 + D.ret[k][i]; if (v > peak) { peak = v; at = i; } if (v / peak - 1 < w) { w = v / peak - 1; from = at; low = i; } }
    const grow = (a, b) => { let g = 1; for (let i = a + 1; i <= b; i++) g *= 1 + D.ret.hold[i]; return g - 1; };
    const held = (a, b) => { let s = 0; for (let i = a + 1; i <= b; i++) s += D.held[k][i]; return b > a ? s / (b - a) : 0; };
    const later = Math.min(D.dates.length - 1, low + 126);
    return { fall: w, from, low, shares: grow(from, low), heldStart: held(from, Math.min(low, from + 5)), heldFall: held(from, low), rebound: grow(low, later), heldRebound: held(low, later) };
  }
  function spells(r, k) {                             // [from, to] for each time strategy k was held
    const out = [], cuts = [{ day: r.start - 1, plan: r.plan }, ...r.changes];
    cuts.forEach((c, i) => {
      const from = c.day + 1, to = Math.min(r.end, i + 1 < cuts.length ? cuts[i + 1].day + 1 : r.end);
      if (!(c.plan[k] > 0) || from >= to) return;
      if (out.at(-1)?.[1] === from) out.at(-1)[1] = to; else out.push([from, to]);
    });
    return out;
  }
  const hurt = (r, k) => spells(r, k).map(([a, b]) => failure(k, a, b)).reduce((p, f) => !p || f.fall < p.fall ? f : p, null);
  function extremes(start, limit, need) {             // the best and worst of every split in steps of 5%, up to three strategies, left alone
    const end = after(start, need.years), ks = [...RULES, 'cash'], g = ks.map(k => grown[k].subarray(start, end + 1).map(v => v / grown[k][start])), all = [];
    const go = (k, left, held, w) => {
      if (k === RULES.length) { const all20 = left ? [...w, [k, left]] : w; all.push({ w: all20, money: all20.reduce((a, [j, x]) => a + x / 20 * g[j].at(-1), 0) }); return; }
      go(k + 1, left, held, w);
      if (held < 3) for (let x = 1; x <= left; x++) go(k + 1, left - x, held + 1, [...w, [k, x]]);
    };
    go(0, 20, 0, []);
    all.sort((a, b) => b.money - a.money);
    const keeps = ({ w }) => { let peak = 0; for (let i = 0; i <= end - start; i++) { let v = 0; for (const [j, x] of w) v += x / 20 * g[j][i]; if (v > peak) peak = v; else if (v / peak - 1 < -limit) return false; } return true; };
    const grow = (path, a, b) => path[b] / path[a] - 1, hold = g[RULES.indexOf('hold')];
    const tell = ({ w }) => {
      const plan = Object.fromEntries(w.map(([j, x]) => [ks[j], x / 20])), r = untouched(start, plan, need), p = r.path;
      let top = 0, from = 0, low = 0, fall = 0;
      p.forEach((v, i) => { if (v > p[top]) top = i; if (v / p[top] - 1 < fall) { fall = v / p[top] - 1; from = top; low = i; } });
      const later = Math.min(p.length - 1, low + 252);
      return { plan, path: p, money: p.at(-1), worst: fall, from: start + from, low: start + low, later: start + later, sharesFell: grow(hold, from, low), rose: grow(p, low, later), sharesRose: grow(hold, low, later), inShares: r.shares.reduce((a, b) => a + b, 0) / r.shares.length };
    };
    return { tried: all.length, best: tell(all[0]), within: tell(all.find(keeps)), worst: tell(all.at(-1)), shares: 50000 * hold.at(-1), cash: 50000 * g.at(-1).at(-1) };
  }
  // Past trouble, picked by what shares and bonds did: the 3 deepest slow falls (over 6 months) and fast ones (under 3),
  // the 3 deepest bond falls, the 3 choppiest flat spells of 18 months, and the 3 longest rises without a 15% fall.
  const TROUBLE = {
    slide: [['1973-01-11', '1974-10-03'], ['2000-09-01', '2002-10-09'], ['2007-10-09', '2009-03-09']],
    crash: [['1987-08-25', '1987-10-19'], ['1998-07-17', '1998-08-31'], ['2020-02-19', '2020-03-23']],
    rates: [['1979-07-02', '1980-02-26'], ['1980-06-20', '1981-05-05'], ['2020-08-04', '2023-10-19']],
    choppy: [['1976-03-16', '1977-09-14'], ['1989-07-17', '1991-01-14'], ['2015-05-08', '2016-11-04']],
    rise: [['1982-08-12', '1987-08-25'], ['1990-10-11', '1998-07-17'], ['2009-03-09', '2018-09-20']],
  };
  const sheet = plan => Object.entries(TROUBLE).map(([id, spans]) => {   // what a split did in each, left alone; a rise is per year
    const each = spans.map(([from, to]) => {
      const a = D.dates.indexOf(from), b = D.dates.indexOf(to), end = [...RULES, 'cash'].reduce((v, k) => plan[k] > 0 ? v + plan[k] * grown[k][b] / grown[k][a] : v, 0);
      return { from, to, v: id === 'rise' ? end ** (252 / (b - a)) - 1 : end - 1 };
    });
    return { id, each, now: each.reduce((a, x) => a + x.v, 0) / each.length };
  });
  function blame(r) {                                 // how much of a run's worst fall came from each strategy
    let top = 0, from = 0, low = 0, fall = 0;
    r.path.forEach((v, i) => { if (v > r.path[top]) top = i; if (v / r.path[top] - 1 < fall) { fall = v / r.path[top] - 1; from = top; low = i; } });
    const q = begin(r.start, r.plan0 || r.plan, r.limit, r.need, r.money), parts = {};
    while (q.day < r.start + low) {
      for (const c of r.changes) if (c.day === q.day) q.pending = c.plan;
      const before = { ...q.pots }; oneDay(q);
      if (q.day > r.start + from) for (const k in before) if (before[k]) parts[k] = (parts[k] || 0) + before[k] * (k === 'cash' ? D.cash : D.ret[k])[q.day] / r.path[from];
    }
    return { fall, from: r.start + from, low: r.start + low, parts };
  }
  return { RULES, NEEDS, load, outlook, data: () => D, deal, starts, begin, advance, change, untouched, choices, lane, plainMix, judge, stretches, anyMix, failure, spells, hurt, extremes, sheet, blame, total, worst };
})();

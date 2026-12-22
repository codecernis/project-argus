// The sums behind a run. No screen code. Throwaway.
globalThis.Engine = (() => {
  const RULES = ['bonds', 'cautious', 'mix', 'trend', 'dip', 'steady', 'hold', 'double'], COST = 0.0005, YEARS = 10, QUARTER = 63, GOAL = 0.02;
  let D;
  let grown, begins;
  const load = d => {
    D = d; grown = {};
    for (const k of [...RULES, 'cash']) { let g = 1; grown[k] = Float64Array.from(k === 'cash' ? d.cash : d.ret[k], r => g *= 1 + r); }
    begins = starts().map(i => [i, after(i, YEARS)]);
  };
  // How a split did over every 10-year stretch, left alone.
  function outlook(plan, money = 50000) {
    const ks = [...RULES, 'cash'].filter(k => plan[k] > 0), falls = [], ends = [];
    for (const [a, b] of begins) {
      const w = ks.map(k => plan[k] / grown[k][a]), g = ks.map(k => grown[k]);
      let peak = 0, low = 0, v = 0;
      for (let i = a; i <= b; i++) { v = 0; for (let j = 0; j < w.length; j++) v += w[j] * g[j][i]; if (v > peak) peak = v; else if (v / peak - 1 < low) low = v / peak - 1; }
      falls.push(low); ends.push(v * money);
    }
    const mid = xs => { const s = [...xs].sort((p, q) => p - q), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; }, typical = mid(falls);
    return { typical, deepest: Math.min(...falls), money: mid(ends), least: Math.min(...ends), risk: typical > -0.0001 ? 'none' : typical > -0.15 ? 'safe' : typical > -0.30 ? 'medium' : 'high' };
  }
  const after = (i, years) => {                       // the last trading day on or before the same date, years later
    const day = `${+D.dates[i].slice(0, 4) + years}${D.dates[i].slice(4)}`;
    if (day > D.dates.at(-1)) return -1;
    let lo = i, hi = D.dates.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; D.dates[m] <= day ? lo = m : hi = m - 1; }
    return lo;
  };
  const starts = () => D.dates.flatMap((d, i) => (i === 0 || d.slice(0, 7) !== D.dates[i - 1].slice(0, 7)) && after(i, YEARS) > 0 ? [i] : []);
  const total = s => Object.values(s).reduce((a, b) => a + b, 0);
  const split = (money, plan) => Object.fromEntries([...RULES, 'cash'].map(k => [k, money * (plan[k] || 0)]));

  // A run keeps one pot per strategy. Pots drift apart until the split is changed.
  function begin(start, plan, limit, money = 50000) {
    return { start, end: after(start, YEARS), day: start, plan, limit, money, pots: split(money, plan), peak: money, next: 10,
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
  function advance(r, days = QUARTER) {               // up to a quarter, stopping at each further 10% fall
    const stop = Math.min(r.end, r.day + days);
    while (r.day < stop) {
      oneDay(r);
      const fall = (1 - r.path.at(-1) / r.peak) * 100;
      if (fall >= r.next && r.day < r.end) { while (fall >= r.next) r.next += 10; r.pauses++; return 'pause'; }
    }
    return r.day >= r.end ? 'end' : 'quarter';
  }
  function change(r, plan, why) { r.pending = plan; r.changes.push({ day: r.day, plan, why }); }

  const worst = path => { let p = -Infinity, w = 0; for (const v of path) { p = Math.max(p, v); w = Math.min(w, v / p - 1); } return w; };
  function untouched(start, plan, money = 50000) {
    const r = begin(start, plan, 1, money); while (r.day < r.end) oneDay(r); return r;
  }
  function plainMix(r) {                              // the same average amount in shares, the rest in cash
    const w = r.shares.reduce((a, b) => a + b, 0) / r.shares.length, path = [r.money];
    for (let i = r.start + 1; i <= r.end; i++) path.push(path.at(-1) * (1 + w * D.ret.hold[i] + (1 - w) * D.cash[i]));
    return { w, path };
  }
  function goal(start, end, money) { let c = money; for (let i = start + 1; i <= end; i++) c *= 1 + D.cash[i]; return c * (1 + GOAL) ** YEARS; }
  function judge(path, start, end, limit) {
    const w = worst(path), money = path.at(-1);
    return { worst: w, money, kept: w >= -limit, grew: money >= goal(start, end, path[0]), pass: w >= -limit && money >= goal(start, end, path[0]) };
  }
  function decades(plan, limit) {                     // separate stretches only, never overlapping
    const out = [];
    for (let i = 0; i >= 0 && after(i, YEARS) > 0; i = after(i, YEARS)) {
      const r = untouched(i, plan); out.push({ from: D.dates[i], to: D.dates[r.end], ...judge(r.path, i, r.end, limit) });
    }
    return out;
  }
  function anyMix(start, limit) {                     // every split in quarters, up to three strategies
    const end = after(start, YEARS), alone = [...RULES, 'cash'].map(k => { const p = [1]; for (let i = start + 1; i <= end; i++) p.push(p.at(-1) * (1 + (k === 'cash' ? D.cash[i] : D.ret[k][i]))); return p; });
    let tried = 0; const passed = [];
    const go = (k, left, w) => {
      if (k === RULES.length) {
        w = [...w, left]; if (w.slice(0, RULES.length).filter(Boolean).length > 3) return; tried++;
        const path = alone[0].map((_, i) => w.reduce((a, x, j) => a + x / 4 * alone[j][i], 0)), j = judge(path, start, end, limit);
        if (j.pass) passed.push({ plan: Object.fromEntries([...RULES, 'cash'].map((n, q) => [n, w[q] / 4])), ...j });
        return;
      }
      for (let x = 0; x <= left; x++) go(k + 1, left - x, [...w, x]);
    };
    go(0, 4, []);
    return { tried, passed: passed.sort((a, b) => b.money - a.money) };
  }
  function failure(k, start, end) {                   // the worst fall of one strategy, and what its rule was doing
    let v = 1, peak = 1, at = start, w = 0, from = start, low = start;
    for (let i = start + 1; i <= end; i++) { v *= 1 + D.ret[k][i]; if (v > peak) { peak = v; at = i; } if (v / peak - 1 < w) { w = v / peak - 1; from = at; low = i; } }
    const grow = (a, b) => { let g = 1; for (let i = a + 1; i <= b; i++) g *= 1 + D.ret.hold[i]; return g - 1; };
    const held = (a, b) => { let s = 0; for (let i = a + 1; i <= b; i++) s += D.held[k][i]; return b > a ? s / (b - a) : 0; };
    const later = Math.min(D.dates.length - 1, low + 126);
    return { fall: w, from, low, shares: grow(from, low), heldStart: held(from, Math.min(low, from + 5)), heldFall: held(from, low), rebound: grow(low, later), heldRebound: held(low, later) };
  }
  return { RULES, YEARS, load, outlook, data: () => D, starts, begin, advance, change, untouched, plainMix, judge, decades, anyMix, failure, total, goal, worst };
})();

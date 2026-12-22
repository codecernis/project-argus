// Screens. Throwaway.
const E = Engine, $ = (t, props = {}, ...kids) => { const e = Object.assign(document.createElement(t), props); e.append(...kids.flat().filter(k => k != null && k !== false)); return e; };
const app = document.getElementById('app'), show = (...k) => { app.replaceChildren(...k.flat().filter(Boolean)); scrollTo(0, 0); };
const pct = (v, d = 0) => `${v < 0 ? '−' : ''}${Math.abs(v * 100).toFixed(d)}%`, usd = v => `$${Math.round(v).toLocaleString('en-US')}`;
const INFO = {
  bonds: ['Government bonds', 'Lends to the US government and collects interest.', 'Falls when interest rates jump.'],
  cautious: ['30/70', '30% shares, 70% bonds, reset every January.', 'Grows slowly, and hurts when interest rates jump.'],
  mix: ['60/40', '60% shares, 40% bonds, reset every January.', 'Hurts when shares and bonds fall together.'],
  trend: ['10-month average', 'Owns shares while they end the month above their 10-month average. Otherwise cash.', 'Sells late in fast crashes, and flip-flops in choppy markets.'],
  dip: ['Buy the dip', 'Waits in cash, buys after a sharp fall, sells on the recovery.', 'Buys too early when the fall keeps going, and misses long rises.'],
  steady: ['Step back', 'Owns fewer shares when prices swing wildly, more when they’re calm.', 'Caught out when a crash starts from calm.'],
  hold: ['Buy and hold', 'Buys shares and never sells.', 'Takes every crash in full.'],
  double: ['Double shares', 'Borrows to own twice as many shares as it can afford.', 'Loses about twice as much each bad day. Can lose nearly everything.'],
};
const RISK = { none: 'No risk of a fall', safe: 'Safe', medium: 'Medium risk', high: 'High risk' };
const tag = risk => $('span', { className: `tag ${risk}`, textContent: RISK[risk] });
let ALONE = {};
const PLANS = { keep: 'Keep my plan', less: 'Move some to cash', more: 'Buy more shares' };
const stored = () => { try { const x = JSON.parse(localStorage.argusRuns || '[]'); return Array.isArray(x) ? x : null; } catch { return null; } };
const past = () => stored() || [];
const keepRun = run => { const old = stored(); if (old) localStorage.argusRuns = JSON.stringify([...old, run]); };   // only ever adds; leaves unreadable history alone
const months = n => { const m = Math.max(1, Math.round(n / 21)); return m >= 24 ? `${(m / 12).toFixed(1)} years` : `${m} month${m === 1 ? '' : 's'}`; };
const often = v => { const n = Math.round(v * 10); return v === 1 ? 'Every start' : v === 0 ? 'No start' : n === 0 ? 'Fewer than 1 in 10' : n === 10 ? 'Nearly every start' : `About ${n} in 10`; };
const NEED = {
  home: { head: 'Buying a home', text: 'You have $50,000. In 3 years you need $60,000 for a deposit.', luck: 'fewer than 1 in 10', for: 'for a home' },
  cafe: { head: 'Opening a café', text: 'You have $50,000. In 5 years you need $75,000 to open it.', luck: 'about 2 in 10', for: 'for the café' },
  university: { head: 'Your child’s university', text: 'You have $50,000. In 10 years you need $125,000 to pay for it.', luck: 'about 3 in 10', for: 'for university' },
};
const NS = 'http://www.w3.org/2000/svg', el = (t, a, text) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; return e; };
const words = plan => [...E.RULES, 'cash'].filter(k => plan[k] > 0).map(k => `${k === 'cash' ? 'Cash' : INFO[k][0]} ${pct(plan[k])}`).join(', ');

// Choose a split in steps of 5%, up to three strategies. Whatever is left is cash.
function splitter(first, changed, ask) {
  const w = Object.fromEntries(E.RULES.map(k => [k, Math.round((first[k] || 0) * 20) * 5])), rows = {}, box = $('div', { className: 'pick' });
  const used = () => E.RULES.reduce((a, k) => a + w[k], 0), plan = () => ({ ...Object.fromEntries(E.RULES.map(k => [k, w[k] / 100])), cash: (100 - used()) / 100 });
  const cash = $('output'), sum = $('div', { className: 'outlook', ariaLive: 'polite' });
  const paint = () => {
    const many = E.RULES.filter(k => w[k]).length, left = 100 - used();
    for (const k of E.RULES) { const { row, slide, out } = rows[k]; slide.value = w[k]; out.textContent = `${w[k]}%`; slide.disabled = !w[k] && (many === 3 || !left); row.className = `rule ${w[k] ? 'on' : slide.disabled ? 'off' : ''}`; }
    cash.textContent = `${left}%`;
    const p = plan(), o = E.outlook(p, ask);
    const facts = [[`Reached ${usd(ask.amount)}`, often(o.reach)], o.short != null && ['When it didn’t, typically', `${usd(o.short)} short`], ['Least it ended with', usd(o.least)], ['Typical worst fall', pct(-o.typical)]].filter(Boolean);
    const from = ask.days == null ? 'From every month since 1963, left alone. Rough, because the starts share many of the same years. Risk and worst fall are over 10 years.' : `From the ${usd(ask.money)} you have now, over the ${months(ask.days)} left, tried from every month since 1963. Rough. Risk and worst fall are over 10 years.`;
    sum.replaceChildren($('div', { className: 'facts' }, $('div', {}, $('div', { className: 'dim', textContent: 'This split' }), tag(o.risk)), facts.map(([n, v]) => $('div', {}, $('div', { className: 'dim', textContent: n }), $('b', { textContent: v })))), $('div', { className: 'dim small', textContent: from + (many === 3 ? ' That’s three strategies, the most you can hold.' : '') }));
    changed?.(p);
  };
  for (const k of E.RULES) {
    const out = $('output'), slide = $('input', { type: 'range', min: 0, max: 100, step: 5, ariaLabel: `${INFO[k][0]}, share of your money`, oninput: () => { w[k] = 0; w[k] = Math.min(+slide.value, 100 - used()); paint(); } });
    const a = ALONE[k];
    rows[k] = { out, slide, row: $('div', {}, $('div', { className: 'about' }, $('b', { textContent: INFO[k][0] }), $('div', { textContent: INFO[k][1] }), $('div', { className: 'dim', textContent: INFO[k][2] }), k === 'trend' && $('div', { className: 'dim', textContent: 'From 1963 to 1986 it grew faster than Buy and hold. Since 1987 it has grown more slowly, with smaller falls.' })), $('div', { className: 'alone' }, $('b', { textContent: pct(-a.typical) }), $('div', { className: 'dim small', textContent: 'typical worst fall' })), $('div', { className: 'slide' }, slide, out)) };
  }
  for (const risk of ['safe', 'medium', 'high']) box.append($('div', { className: 'band' }, tag(risk), $('span', { className: 'dim small', textContent: { safe: 'Usually falls less than 15% at worst over 10 years. Safer, not risk free.', medium: 'Usually falls 15% to 30% at worst over 10 years.', high: 'Usually falls more than 30% at worst over 10 years.' }[risk] })), ...E.RULES.filter(k => ALONE[k].risk === risk).map(k => rows[k].row));
  box.append($('div', { className: 'rule cash' }, $('div', { className: 'about' }, $('b', { textContent: 'Cash' }), $('div', { className: 'dim', textContent: 'Whatever is left. Earns interest and never falls, but grows slowly.' })), cash), sum);
  paint();
  return { box, plan };
}

const TROUBLES = { slide: ['Slow slide', 'A year or more'], crash: ['Sudden crash', 'Within weeks'], rates: ['Rates jump', 'Bonds fall'], choppy: ['Choppy years', 'Going nowhere'], rise: ['Long rise', 'Growth per year'] };
const signed = v => `${Math.round(v * 100) > 0 ? '+' : ''}${pct(Math.round(v * 100) === 0 ? 0 : v)}`;

// The portfolio: every saved version, newest last. Only ever adds.
const versions = () => { try { const x = JSON.parse(localStorage.argusBuild || '[]'); return Array.isArray(x) ? x : []; } catch { return []; } };
const keepVersion = (plan, note) => { localStorage.argusBuild = JSON.stringify([...versions(), { plan, note, when: new Date().toISOString().slice(0, 10) }]); };
const readWords = t => { const plan = {}; for (const [, name, n] of (t || '').matchAll(/([^,]+?) (\d+)%/g)) { const k = E.RULES.find(k => INFO[k][0] === name.trim()) || (name.trim() === 'Steady risk' ? 'steady' : ''); if (k) plan[k] = n / 100; } return plan; };
const samePlan = (a, b) => words(a) === words(b);

// Build the portfolio, see how it copes, change a piece. The need stays put until a run starts.
let need = null;
function workshop() {
  const runs = past(), last = runs.at(-1), list = versions(), saved = list.at(-1)?.plan || null;
  need ||= E.deal(runs);
  const N = NEED[need.id], ask = { amount: need.amount, money: 50000, years: need.years };
  const slots = [0, 1, 2].map(() => ({ k: '', n: 0 }));
  const fill = plan => { slots.forEach(s => { s.k = ''; s.n = 0; }); Object.keys(plan).filter(k => k !== 'cash' && plan[k] > 0).forEach((k, i) => { slots[i].k = k; slots[i].n = Math.round(plan[k] * 20) * 5; }); };
  fill(saved || readWords(last?.plan));
  const used = () => slots.reduce((a, s) => a + (s.k ? s.n : 0), 0);
  const plan = () => { const p = {}; for (const s of slots) if (s.k && s.n) p[s.k] = s.n / 100; if (used() < 100) p.cash = (100 - used()) / 100; return p; };
  const open = new Set(), sheet = $('div'), rows = [], cash = $('output'), hint = $('span', { className: 'dim' });
  const note = $('input', { type: 'text', placeholder: 'What are you fixing? (optional)', ariaLabel: 'What are you fixing?' });
  const keep = $('button', { textContent: 'Save this version', onclick: () => { keepVersion(plan(), note.value.trim()); workshop(); } });
  const undo = $('button', { textContent: 'Undo changes', onclick: () => { fill(saved); paint(); } });
  const go = $('button', { className: 'main', onclick: () => { if (!saved || !samePlan(plan(), saved)) keepVersion(plan(), note.value.trim()); prepare(plan()); } });

  function table() {
    const p = plan(), held = slots.filter(s => s.k && s.n).map(s => s.k), changed = saved && !samePlan(p, saved);
    const cols = [...held.map(k => ({ name: INFO[k][0], plan: { [k]: 1 }, cls: 'part' })), changed && { name: 'Saved', plan: saved, cls: 'part' }, { name: changed ? 'New' : 'Whole portfolio', plan: p, cls: 'whole' }].filter(Boolean);
    for (const c of cols) { c.sheet = E.sheet(c.plan); c.out = E.outlook(c.plan, ask); }
    const now = cols.at(-1), was = changed ? cols.at(-2) : null;
    // Green or red only for a change of at least a whole point.
    const cell = (c, v, before, text, up = 1) => { const d = c === now && was ? (Math.round(v * 100) - Math.round(before * 100)) * up : 0; return $('td', { className: `${c.cls} ${d > 0 ? 'good' : d < 0 ? 'bad' : ''}` }, text, d ? $('span', { className: 'small', textContent: d > 0 ? ' better' : ' worse' }) : null); };
    const body = Object.entries(TROUBLES).flatMap(([id, [name, what]]) => {
      const at = c => c.sheet.find(x => x.id === id), shown = open.has(id);
      const more = $('button', { className: 'more', textContent: name, ariaExpanded: shown, onclick: () => { shown ? open.delete(id) : open.add(id); paint(); sheet.querySelector(`[data-id=${id}]`).focus(); } }); more.dataset.id = id;
      const examples = at(now).each.flatMap((x, i) => {
        const ev = EVENTS.filter(([d]) => d >= x.from.slice(0, 7) && d <= x.to.slice(0, 7));
        return [$('tr', { className: 'eg' }, $('td', { textContent: `${month(x.from)} to ${month(x.to)}` }), cols.map(c => $('td', { className: c.cls, textContent: signed(at(c).each[i].v) }))), ...(id !== 'rise' && ev.length ? [$('tr', { className: 'eg news' }, $('td', { colSpan: cols.length + 1, className: 'dim small', textContent: `In the news: ${ev.map(e => e[1]).join('; ')}.` }))] : [])];
      });
      return [$('tr', {}, $('td', {}, more, $('div', { className: 'dim small', textContent: what })), cols.map(c => cell(c, at(c).now, was && at(was).now, signed(at(c).now)))), ...(shown ? examples : [])];
    });
    const reach = $('tr', { className: 'top' }, $('td', {}, $('b', { textContent: `Reached ${usd(need.amount)}` }), $('div', { className: 'dim small', textContent: `In ${need.years} years, every start` })), cols.map(c => cell(c, Math.round(c.out.reach * 10) / 10, was && Math.round(was.out.reach * 10) / 10, often(c.out.reach))));
    const fall = $('tr', {}, $('td', {}, $('b', { textContent: 'Typical worst fall' }), $('div', { className: 'dim small', textContent: 'Over 10 years' })), cols.map(c => cell(c, c.out.typical, was && was.out.typical, pct(c.out.typical))));
    // The weak spot, and the piece doing most of the damage there.
    const worst = now.sheet.filter(x => x.id !== 'rise').reduce((a, x) => x.now < a.now ? x : a), hit = held.map(k => ({ k, v: p[k] * E.sheet({ [k]: 1 }).find(x => x.id === worst.id).now })).sort((a, b) => a.v - b.v)[0];
    const weak = !held.length ? 'Pick a strategy to see how it copes.' : worst.now < -0.03 ? `Weak spot: ${TROUBLES[worst.id][0].toLowerCase()}, ${signed(worst.now)}.${held.length > 1 ? ` Most of that comes from ${INFO[hit.k][0]}.` : ''}` : 'No big weak spot in these examples. Check what it costs you in a long rise.';
    sheet.replaceChildren($('p', { className: 'weak', textContent: weak }), $('div', { className: 'scroll' }, $('table', { className: 'sheet' }, $('tr', {}, $('th', { textContent: 'Trouble' }), cols.map(c => $('th', { className: c.cls, textContent: c.name }))), body, reach, fall)));
  }
  function paint() {
    const left = 100 - used(), changed = saved && !samePlan(plan(), saved), any = slots.some(s => s.k && s.n);
    rows.forEach((r, i) => {
      const s = slots[i], taken = slots.filter((x, j) => j !== i).map(x => x.k);
      for (const o of r.pick.querySelectorAll('option')) o.disabled = !!o.value && taken.includes(o.value);
      r.pick.value = s.k; r.slide.value = s.n; r.slide.disabled = !s.k; r.out.textContent = s.k ? `${s.n}%` : ''; r.about.textContent = s.k ? `${INFO[s.k][1]} ` : 'Empty slot.'; r.weak.textContent = s.k ? INFO[s.k][2] : ''; r.tag.replaceChildren(...(s.k ? [tag(ALONE[s.k].risk)] : [])); r.row.className = `piece ${s.k ? 'on' : ''}`;
    });
    cash.textContent = `${left}%`;
    keep.hidden = !any || (saved && !changed); undo.hidden = !changed; note.hidden = keep.hidden;
    go.textContent = keep.hidden ? 'Take it into a hidden run' : 'Save it and take it into a hidden run'; go.disabled = !any; hint.textContent = !any ? 'Fill at least one slot.' : left === 0 && slots.some(s => s.k && !s.n) ? 'Lower another piece to make room.' : '';
    table();
  }
  for (let i = 0; i < 3; i++) {
    const s = slots[i], group = r => $('optgroup', { label: RISK[r] }, E.RULES.filter(k => ALONE[k].risk === r).map(k => $('option', { value: k, textContent: INFO[k][0] })));
    const pick = $('select', { ariaLabel: `Slot ${i + 1}`, onchange: () => { const had = s.k; s.k = pick.value; if (!s.k) s.n = 0; else if (!had) { s.n = 0; s.n = Math.min(30, 100 - used()); } paint(); } }, $('option', { value: '', textContent: 'Empty' }), ['safe', 'medium', 'high'].map(group));
    const slide = $('input', { type: 'range', min: 0, max: 100, step: 5, ariaLabel: `Slot ${i + 1}, share of your money`, oninput: () => { const v = +slide.value; s.n = 0; s.n = Math.min(v, 100 - used()); paint(); } });
    const out = $('output'), about = $('span'), weak = $('span', { className: 'dim' }), t = $('span', { className: 'risk' });
    rows.push({ pick, slide, out, about, weak, tag: t, row: $('div', {}, $('div', { className: 'slot' }, pick, t, $('div', { className: 'slide' }, slide, out)), $('div', { className: 'small' }, about, weak)) });
  }
  const count = (v, i) => { const mine = runs.filter(r => r.version === i + 1), got = mine.filter(r => r.met).length; return mine.length ? `${mine.length} run${mine.length === 1 ? '' : 's'}, reached the goal in ${got}` : 'No runs yet'; };
  show($('h1', { textContent: 'Your portfolio' }),
    last?.lesson && $('div', { className: 'need' }, $('b', { textContent: 'From your last run' }), $('div', { textContent: last.lesson })),
    $('div', { className: 'need gap' }, $('b', { textContent: `Next goal: ${N.head.toLowerCase()}` }), $('div', { textContent: N.text }), $('div', { className: 'dim', textContent: `Luck matters: in ${N.luck} starts since 1963, no split I tried got there.` })),
    $('h2', { textContent: 'Three slots' }), !saved && last && $('p', { className: 'dim', textContent: 'Started from your last run’s split. Save it to make it yours.' }),
    $('div', { className: 'pick' }, rows.map(r => r.row), $('div', { className: 'piece left' }, $('div', { className: 'small' }, $('b', { textContent: 'Cash ' }), $('span', { className: 'dim', textContent: 'Whatever is left. Never falls, but grows slowly.' })), cash)),
    $('h2', { textContent: 'How it copes' }), sheet,
    $('p', { className: 'dim small gap', textContent: 'Each figure is the average of three real past examples. Press a trouble to see them. If you tune only for these, you’ll be ready for the past. The hidden run is the real test.' }),
    $('div', { className: 'gap' }, note), $('div', { className: 'go' }, go, keep, undo, hint),
    list.length > 0 && $('section', {}, $('h2', { textContent: 'Versions' }), $('div', { className: 'rules' }, list.map((v, i) => $('div', { className: 'fail' }, $('b', { textContent: `Version ${i + 1}` }), $('span', { className: 'dim', textContent: `  ${v.when}. ${count(v, i)}.` }), $('div', { textContent: words(v.plan) }), v.note && $('div', { className: 'dim', textContent: `“${v.note}”` }), i < list.length - 1 && $('button', { className: 'more', textContent: 'Load this one', onclick: () => { fill(v.plan); paint(); scrollTo(0, 0); } }))).reverse().slice(0, 6))),
    runs.length > 0 && $('section', {}, $('h2', { textContent: 'Your past runs' }), $('div', { className: 'scroll' }, $('table', {}, $('tr', {}, ['When', 'Need', 'Starting plan', 'Worst fall', 'Your limit', 'Ended with'].map(t => $('th', { textContent: t }))), runs.slice(-8).reverse().map(r => $('tr', {}, $('td', { textContent: r.when }), $('td', { textContent: r.need ? `${usd(r.needed)} in ${r.years} years: ${r.met ? 'got there' : 'fell short'}` : 'None set' }), $('td', { textContent: r.plan }), $('td', { className: r.worst < -r.limit ? 'bad' : '', textContent: pct(r.worst) }), $('td', { textContent: pct(r.limit) }), $('td', { textContent: usd(r.money) })))))));
  paint();
}

// The last step before a run: a limit and a promise.
function prepare(plan) {
  let limit = 0.2, then = null;
  const mine = need, N = NEED[mine.id], version = versions().length;
  const go = $('button', { className: 'main', textContent: `Start the ${mine.years} years`, disabled: true }), hint = $('span', { className: 'dim', textContent: 'Say what you’ll do when it falls.' });
  const said = $('output', { textContent: `20%, or ${usd(10000)} of your first ${usd(50000)}` }), why = $('input', { type: 'text', placeholder: 'Because…', ariaLabel: 'Why' });
  go.onclick = () => { const all = E.starts(mine.years), r = E.begin(all[Math.floor(Math.random() * all.length)], plan, limit, mine); r.version = version; need = null; play(r, { then, why: why.value.trim() }); };
  show($('h1', { textContent: 'Before you go in' }), $('p', { className: 'dim', textContent: 'New York. The year is hidden. It could be any time since 1963.' }),
    $('div', { className: 'need' }, $('b', { textContent: N.head }), $('div', { textContent: N.text }), $('div', { textContent: `You’re taking: ${words(plan)}.` })),
    $('h2', { textContent: '1. The biggest fall you think you could live with' }), $('p', { className: 'dim', textContent: 'Only a line on the chart. The run carries on if you pass it. It’s measured from your highest point, so it climbs as you do.' }),
    $('label', { className: 'limit' }, $('input', { type: 'range', min: 10, max: 60, step: 5, value: 20, ariaLabel: 'Biggest fall', oninput: e => { limit = e.target.value / 100; said.textContent = `${pct(limit)}, or ${usd(50000 * limit)} of your first ${usd(50000)}`; } }), said),
    $('h2', { textContent: '2. When I’m down 10%, I will…' }),
    $('div', { className: 'choices' }, Object.entries(PLANS).map(([k, t]) => $('label', {}, $('input', { type: 'radio', name: 'then', onchange: () => { then = k; go.disabled = false; hint.textContent = ''; } }), ` ${t}`))), why,
    $('div', { className: 'go' }, go, $('button', { textContent: 'Back to the workshop', onclick: workshop }), hint));
}

// Lines over time. Each line: {path, name, cls}. `marks` are day numbers of the fall pauses.
function chart(lines, { span, years, need, limit, marks = [], label }) {
  const W = 900, H = 280, L = 62, R = 10, T = 12, B = 24, all = lines.flatMap(l => l.path);
  const lo = Math.min(...all, need, ...(limit ? [lines[0].path[0] * (1 - limit)] : [])) * 0.96, hi = Math.max(...all, need) * 1.04, x = i => L + i / span * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': label });
  const raw = (hi - lo) / 4, unit = 10 ** Math.floor(Math.log10(raw)), tick = [1, 2, 5, 10].map(m => m * unit).find(t => t >= raw);
  for (let v = Math.ceil(lo / tick) * tick; v <= hi; v += tick) svg.append(el('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: 'grid' }), el('text', { x: L - 8, y: y(v) + 4, class: 'tick', 'text-anchor': 'end' }, usd(v)));
  for (let n = 1; n <= years; n++) if (years <= 5 || n % 2 === 0) svg.append(el('text', { x: x(span * n / years), y: H - 6, class: 'tick', 'text-anchor': n === years ? 'end' : 'middle' }, `Year ${n}`));
  svg.append(el('line', { x1: L, x2: W - R, y1: y(need), y2: y(need), class: 'line needline' }));
  const draw = (path, cls) => { const step = Math.max(1, Math.floor(span / 900)), pts = []; for (let i = 0; i < path.length; i++) if (i % step === 0 || i === path.length - 1) pts.push(`${x(i).toFixed(1)},${y(path[i]).toFixed(1)}`); svg.append(el('polyline', { points: pts.join(' '), class: cls })); };
  if (limit) { let p = 0; draw(lines[0].path.map(v => { p = Math.max(p, v); return p * (1 - limit); }), 'line limitline'); }
  for (const l of [...lines].reverse()) draw(l.path, `line ${l.cls}`);
  for (const m of marks) svg.append(el('circle', { cx: x(m), cy: y(lines[0].path[m]), r: 5, class: 'mark' }));
  const key = $('div', { className: 'key' }, [...lines.map(l => [l.cls, l.name]), ['needline', 'What you need'], limit && ['limitline', 'Your limit'], marks.length && ['mark', 'Down another 10%']].filter(Boolean).map(([c, n]) => $('span', { className: `k ${c}` }, n)));
  return $('div', {}, svg, key);
}

// Round to steps of 5% that still add up to 100%.
function steps(pots, v) {
  const parts = [...E.RULES, 'cash'].map(k => { const x = pots[k] / v * 20, n = Math.floor(x + 1e-9); return { k, n, rest: x - n }; });
  let left = 20 - parts.reduce((a, p) => a + p.n, 0);
  for (const p of [...parts].sort((a, b) => b.rest - a.rest)) if (left > 0) { p.n++; left--; }
  return Object.fromEntries(parts.map(p => [p.k, p.n / 20]));
}

let timer;
const still = matchMedia('(prefers-reduced-motion: reduce)');
function play(r, plan0) {
  r.plan0 = r.plan; r.said = plan0; r.marks = [];
  const span = r.end - r.start, D = E.data(), amount = r.need.amount, pace = Math.max(1, Math.round(span / 500));
  let what = 'start', fast = false, editing = false;
  const paused = () => what === 'pause' || what === 'there' || what === 'half';
  const h1 = $('h1', { tabIndex: -1 }), body = $('div'), head = $('div', {}, h1, body), big = $('div', { className: 'big' }), under = $('div'), pic = $('div'), edit = $('div'), lanes = $('div', { className: 'lanes' });
  const halt = () => { clearInterval(timer); timer = null; };
  const move = days => { what = E.advance(r, days); if (what === 'pause') r.marks.push(r.day - r.start); };
  const settle = () => { paint(); if (what !== 'quarter') h1.focus(); };            // a pause or the end is read out
  const quarter = () => { halt(); move(63); settle(); };
  const run = () => { if (still.matches) return quarter(); halt(); what = 'quarter'; timer = setInterval(() => { if (!head.isConnected) return halt(); move(pace * (fast ? 3 : 1)); if (what === 'quarter') return paint(); halt(); settle(); }, 40); paint(); };
  const toggle = () => { if (still.matches || !timer) return run(); halt(); paint(); };
  // Built once, then only relabelled and hidden, so keyboard focus stays put.
  const button = (textContent, onclick, className = '') => $('button', { textContent, onclick, className });
  const main = button('Play', toggle, 'main'), keep = button('Keep my split', () => { run(); if (!paused() && what !== 'end') main.focus(); }), one = button('One quarter', quarter), other = button('Change the split', () => change());
  const reveal = button('Reveal the years', () => review(r), 'main'), speed = $('label', {}, $('input', { type: 'checkbox', onchange: e => { fast = e.target.checked; } }), ' Faster'), space = $('span', { className: 'dim small', textContent: 'Space plays and stops' });
  const buttons = $('div', { className: 'go' }, main, keep, one, other, reveal, speed, space);
  const doing = k => { const h = D.held[k]?.[r.day]; return k === 'cash' ? 'Earning interest' : k === 'bonds' ? 'All in bonds' : k === 'mix' || k === 'cautious' ? `${pct(h)} shares, the rest bonds` : k === 'double' ? 'Twice the shares' : h < 0.02 ? 'Waiting in cash' : h > 0.98 ? 'All in shares' : `${pct(h)} in shares`; };
  // When each strategy was in shares (dark), bonds (light) or cash (empty), on the chart's time scale.
  function bar(k) {
    const x = i => 62 + i / span * 828, box = (a, b, y, h) => `M${x(a)} ${y}H${x(b)}v${h}H${x(a)}z`;
    let shares = '', bonds = '';
    for (const g of E.lane(r, k)) { const h = Math.min(g.shares, 1) * 16; if (h) shares += box(g.from, g.to, 16 - h, h); if (g.bonds) bonds += box(g.from, g.to, 16 - h - g.bonds * 16, g.bonds * 16); }
    const svg = el('svg', { viewBox: '0 0 900 16', preserveAspectRatio: 'none', 'aria-hidden': 'true' });
    svg.append(el('path', { d: shares, class: 'shares' }), el('path', { d: bonds, class: 'bonds' }), el('rect', { x: 62, y: 0, width: x(r.day - r.start) - 62, height: 16, class: 'span' }));
    return svg;
  }
  function change() {
    halt(); editing = true;
    let p; const v = E.total(r.pots), save = $('button', { className: 'main', textContent: 'Change to this', disabled: true }), why = $('input', { type: 'text', placeholder: 'Why are you changing it?', ariaLabel: 'Why are you changing it?', oninput: () => { save.disabled = !why.value.trim(); } });
    const s = splitter(steps(r.pots, v), q => { p = q; }, { amount, money: v, days: r.end - r.day }), title = $('h2', { textContent: 'New split', tabIndex: -1 });
    const close = () => { editing = false; edit.replaceChildren(); buttons.hidden = lanes.hidden = false; };
    save.onclick = () => { close(); E.change(r, p, why.value.trim()); move(1); if (what === 'quarter') what = 'changed'; settle(); if (what === 'changed') main.focus(); };
    edit.replaceChildren(title, s.box, $('div', { className: 'gap' }, why), $('div', { className: 'go' }, save, button('Never mind', () => { close(); paint(); (paused() ? h1 : other).focus(); })));
    buttons.hidden = lanes.hidden = true; title.focus({ preventScroll: true }); title.scrollIntoView({ block: 'center' });
  }
  function paint() {
    const v = E.total(r.pots), fall = v / r.peak - 1, year = Math.min(r.years, Math.floor((r.day - r.start) / span * r.years) + 1), time = months(r.end - r.day), over = fall < -r.limit, end = what === 'end';
    const p = (textContent, className = '') => $('p', { textContent, className });
    const needLine = () => p(v >= amount ? `You need ${usd(amount)} at the end. You’re ${usd(v - amount)} above it now, with ${time} left.` : `You need ${usd(amount)}. ${usd(amount - v)} to go, ${time} left.`);
    const limitLine = () => over ? p(`${pct(-fall)} below your high, past the ${pct(r.limit)} you said you could live with. The run carries on.`, 'bad') : p(`${usd(v - r.peak * (1 - r.limit))} more to fall before you pass your limit.`);
    head.className = what === 'pause' ? 'pause' : paused() ? 'pause calm' : '';
    h1.textContent = what === 'pause' ? `Year ${year} of ${r.years}: you’re down ${pct(-fall)}` : what === 'there' ? `Year ${year} of ${r.years}: you have what you need` : what === 'half' ? `Halfway: ${time} left` : end ? `Your ${r.years} years are up` : `Year ${year} of ${r.years}`;
    body.replaceChildren(...(what === 'pause' ? [p(`That’s ${usd(r.peak - v)} below your high of ${usd(r.peak)}.`), p(v >= r.money ? `You’re still ${usd(v - r.money)} above the ${usd(r.money)} you started with.` : `You’re now ${usd(r.money - v)} below the ${usd(r.money)} you started with.`), needLine(), limitLine(), $('p', {}, 'Before this started you said: ', $('b', { textContent: PLANS[r.said.then].toLowerCase() }), r.said.why ? `. Your reason: “${r.said.why}”` : '.')]
      : what === 'there' ? [p(`You have ${usd(v)} and you need ${usd(amount)} at the end, ${time} from now. It could grow, or fall back below.`)]
      : what === 'half' ? [needLine(), limitLine()]
      : end ? [p(`You needed ${usd(amount)}. You have ${usd(v)}.`)] : []));
    big.textContent = usd(v);
    under.replaceChildren(...(paused() || end ? [] : [r.day === r.start ? p('Your strategies trade by themselves. You decide the split.', 'dim') : what === 'changed' && p('Your new split is in place.', 'dim'), needLine(), limitLine()].filter(Boolean)));
    pic.replaceChildren(chart([{ path: r.path, name: 'You', cls: 'you' }], { span, years: r.years, need: amount, limit: r.limit, marks: r.marks, label: `Your money so far, now ${usd(v)}` }));
    main.textContent = still.matches ? 'Next 3 months' : timer ? 'Stop' : 'Play';
    main.hidden = paused() || end; keep.hidden = !paused(); reveal.hidden = !end;
    one.hidden = paused() || end || still.matches || !!timer;
    other.textContent = paused() ? 'Change my split' : 'Change the split';
    other.hidden = end || (!paused() && (!!timer || r.day === r.start));
    speed.hidden = space.hidden = paused() || end || still.matches;
    const held = E.RULES.filter(k => r.plan0[k] > 0 || r.changes.some(c => c.plan[k] > 0));
    lanes.replaceChildren(...[...held, r.pots.cash > 1 && 'cash'].filter(Boolean).map(k => $('div', { className: 'lane' }, $('div', {}, $('b', { textContent: k === 'cash' ? 'Cash' : INFO[k][0] }), (r.pots[k] > 1 ? [usd(r.pots[k]), pct(r.pots[k] / v), doing(k)] : ['Not held now']).map(t => $('span', { textContent: t }))), k !== 'cash' && bar(k))), $('div', { className: 'key' }, [['inshares', 'In shares'], ['inbonds', 'In bonds'], ['incash', 'Waiting in cash']].map(([c, n]) => $('span', { className: `k ${c}` }, n))));
  }
  // Space is Play and Stop only. It never answers a pause.
  document.onkeydown = e => {
    if (e.key !== ' ' || !head.isConnected || editing || still.matches || ['BUTTON', 'INPUT', 'LABEL'].includes(e.target.tagName)) return;
    e.preventDefault();
    if (!e.repeat && !paused() && what !== 'end') toggle();
  };
  show(head, big, under, pic, buttons, edit, lanes); paint();
}

const EVENTS = [['1963-11', 'President Kennedy is killed'], ['1966-08', 'Credit squeeze'], ['1969-12', 'Recession begins'], ['1971-08', 'The dollar is cut loose from gold'], ['1973-10', 'Oil embargo'], ['1974-08', 'President Nixon resigns'], ['1979-10', 'The Fed fights inflation with much higher rates'], ['1980-01', 'Recession begins'], ['1981-07', 'Recession begins'], ['1987-10', 'Black Monday'], ['1990-08', 'Iraq invades Kuwait'], ['1994-02', 'The Fed starts raising rates'], ['1997-07', 'Asian financial crisis begins'], ['1998-08', 'Russia defaults'], ['2000-03', 'Dot-com bubble peaks'], ['2001-09', 'September 11 attacks'], ['2002-07', 'WorldCom goes bankrupt'], ['2007-08', 'Credit markets seize up'], ['2007-12', 'Recession begins'], ['2008-09', 'Lehman Brothers fails'], ['2010-05', 'Greek debt crisis'], ['2011-08', 'The US loses its top credit rating'], ['2015-08', 'China devalues its currency'], ['2020-03', 'Covid is declared a pandemic'], ['2022-02', 'Russia invades Ukraine'], ['2022-03', 'The Fed starts raising rates'], ['2023-03', 'Silicon Valley Bank fails'], ['2025-04', 'US announces broad tariffs']];
// What was in the news as shares turned up.
const TURNS = [['1982-07', 'The Fed starts cutting rates'], ['1991-01', 'The US-led air war against Iraq begins'], ['2008-11', 'The Fed starts buying mortgage bonds to steady the markets'], ['2020-12', 'The UK approves the first Pfizer Covid vaccine'], ['2022-11', 'ChatGPT is released'], ['2025-04', 'Most of the new tariffs are paused']];
const month = d => new Date(`${d.slice(0, 7)}-15T12:00:00`).toLocaleDateString('en-GB', { month: 'short', year: 'numeric' });

function why(k, f) {
  const inShares = v => v < 0.02 ? 'out of shares' : v > 0.98 ? 'fully in shares' : `${pct(v)} in shares`, up = f.rebound > 0.02;
  const after = up ? ` In the next six months shares rose ${pct(f.rebound)}` : '';
  if (k === 'hold') return `It never sells, so it took all of it.${up ? `${after}, and it got all of that too.` : ''}`;
  if (k === 'bonds') return `Interest rates rose, and that makes older bonds worth less. Shares ${f.shares < 0 ? 'fell' : 'rose'} ${pct(Math.abs(f.shares))} over the same months.`;
  if (k === 'double') return `Shares ${f.shares < 0 ? 'fell' : 'rose'} ${pct(Math.abs(f.shares))}, and it doubled each day’s move and paid interest on what it borrowed.${up ? `${after}, but making back a fall of ${pct(-f.fall)} takes a rise of ${pct(-f.fall / (1 + f.fall))}.` : ''}`;
  if (k === 'mix' || k === 'cautious') { const part = k === 'mix' ? 0.6 : 0.3, bonds = (f.fall - part * f.shares) / (1 - part); return `Shares ${f.shares < 0 ? 'fell' : 'rose'} ${pct(Math.abs(f.shares))}. Its bonds ${bonds > 0.02 ? 'softened that' : bonds < -0.02 ? 'fell as well, so they didn’t help' : 'made little difference'}.`; }
  return `It was ${inShares(f.heldStart)} as this began and averaged ${pct(f.heldFall)} on the way down, while shares ${f.shares < 0 ? 'fell' : 'rose'} ${pct(Math.abs(f.shares))}.${up ? `${after}. It averaged ${pct(f.heldRebound)} in shares for that.` : ''}`;
}

// What happened once the limit was passed, or how close it came.
function story(r) {
  let peak = 0, first = -1, days = 0, low = 0, lowAt = 0, top = 0;
  r.path.forEach((v, i) => { if (v > peak) peak = v; const d = v / peak - 1; if (d < low) { low = d; lowAt = i; top = peak; } if (d < -r.limit) { days++; if (first < 0) first = i; } });
  const back = r.path.findIndex((v, i) => i > lowAt && v >= top), yr = i => Math.min(r.years, Math.floor(i / (r.end - r.start) * r.years) + 1);
  return `${first < 0 ? 'You never passed your limit.' : `You passed your limit in year ${yr(first)} and spent ${months(days)} beyond it.`} ${low < -0.005 ? `From the lowest point, in year ${yr(lowAt)}, ${back < 0 ? 'you hadn’t got back to your old high by the end.' : `it took ${months(back - lowAt)} to get back to your old high.`}` : ''}`;
}

// One of the best or worst cases: what it held, its worst fall and what came next, with the news of the time.
function fate(name, c, ask) {
  const D = E.data(), at = i => D.dates[i].slice(0, 7), news = (list, a, b) => list.filter(([d]) => d >= a && d <= b);
  const moved = v => `${v < 0 ? 'fell' : 'rose'} ${pct(Math.abs(v))}`, tell = ev => ev.length > 0 && $('div', { className: 'dim', textContent: `In the news: ${ev.map(([d, t]) => `${t} (${month(d)})`).join('; ')}.` });
  const s = c.inShares, o = E.outlook(c.plan, ask), flat = c.worst > -0.02, room = c.later - c.low >= 21;
  const back = new Date(`${at(c.low)}-15T12:00:00Z`); back.setUTCMonth(back.getUTCMonth() - 4);
  return $('div', { className: 'fail' }, $('b', { textContent: `${name}: ${usd(c.money)}` }), $('div', { textContent: words(c.plan) }),
    $('div', { textContent: s < 0.005 ? 'It held no shares.' : s > 1.05 ? `It borrowed to own more, and averaged ${s.toFixed(1)} times its own money in shares.` : `It averaged ${pct(s)} of its money in shares.` }),
    flat ? $('div', { textContent: 'It never fell more than 2%.' }) : [
      $('div', {}, 'Worst fall: ', $('span', { className: 'bad', textContent: pct(c.worst) }), `, ${month(D.dates[c.from])} to ${month(D.dates[c.low])}. Shares ${moved(c.sharesFell)} over the same time.`), tell(news(EVENTS, at(c.from), at(c.low))),
      room && $('div', { textContent: `In the next ${months(c.later - c.low)} it ${moved(c.rose)}. Shares ${moved(c.sharesRose)}.` }), room && tell(news(TURNS, back.toISOString().slice(0, 7), at(c.later)))],
    $('div', { className: 'dim', textContent: `From every start since 1963, this split reached ${usd(ask.amount)}: ${often(o.reach).toLowerCase()}. Typical worst fall over 10 years: ${pct(-o.typical)}.` }));
}

function extremes(r, mine) {
  const x = E.extremes(r.start, r.limit, r.need), ask = { amount: r.need.amount, money: r.money, years: r.years }, same = words(x.best.plan) === words(x.within.plan);
  const paid = x.shares > x.cash;
  return [$('h2', { textContent: 'The best and worst these years could do' }),
    $('p', { textContent: `Left in shares, your ${usd(r.money)} became ${usd(x.shares)}. In cash it became ${usd(x.cash)}. ${paid ? 'So these years paid you for taking risk.' : 'So these years punished you for taking risk.'}${mine.money > x.best.money + 1 ? ' You beat every split left alone, by changing yours.' : mine.money < x.worst.money - 1 ? ' With your changes, you ended below every split left alone.' : ''}` }),
    chart([{ path: r.path, name: 'You', cls: 'you' }, { path: x.best.path, name: 'Best case', cls: 'best' }, !same && { path: x.within.path, name: 'Best within your limit', cls: 'same' }, { path: x.worst.path, name: 'Worst case', cls: 'worst' }].filter(Boolean), { span: r.end - r.start, years: r.years, need: r.need.amount, label: `Your money against the best case, ${usd(x.best.money)}, and the worst, ${usd(x.worst.money)}` }),
    $('div', { className: 'rules' }, fate(same ? 'Best case, and within your limit' : 'Best case', x.best, ask), !same && fate('Best within your limit', x.within, ask), fate('Worst case', x.worst, ask)),
    $('p', { className: 'dim small gap', textContent: `From ${x.tried.toLocaleString('en-US')} splits in steps of 5%, each left alone. You can only pick the best one afterwards. The news is what was happening at the time, not proof of what moved prices.` })];
}

function review(r) {
  const D = E.data(), span = r.end - r.start, from = D.dates[r.start], to = D.dates[r.end], amount = r.need.amount;
  const hurt = E.blame(r), [bad] = Object.entries(hurt.parts).filter(([k]) => k !== 'cash').sort((a, b) => a[1] - b[1]), did = E.RULES.filter(k => hurt.parts[k] !== undefined).length;
  const lesson = `${month(from)} to ${month(to)}: ${E.total(r.pots) >= amount ? 'you reached' : 'you missed'} ${usd(amount)}. Your worst fall was ${pct(-hurt.fall)}, from ${month(D.dates[hurt.from])} to ${month(D.dates[hurt.low])}.${bad && bad[1] < 0 ? did === 1 ? ` You held ${INFO[bad[0]][0]}.` : ` ${INFO[bad[0]][0]} caused ${Math.max(1, Math.round(-bad[1] * 100))} of those ${Math.round(-hurt.fall * 100)} points.` : ''}`;
  const mine = E.judge(r.path, r.limit, amount), same = E.untouched(r.start, r.plan0, r.need), sj = E.judge(same.path, r.limit, amount), plain = E.plainMix(r), pj = E.judge(plain.path, r.limit, amount);
  if (!r.saved) keepRun({ when: `${from.slice(0, 4)}–${to.slice(0, 4)}`, plan: words(r.plan0), limit: r.limit, worst: mine.worst, money: mine.money, pass: mine.pass, need: r.need.id, needed: amount, years: r.years, met: mine.met, version: r.version, lesson });
  r.saved = true;
  const dec = E.stretches(r.plan0, r.limit, r.need), any = E.anyMix(r.start, r.limit, r.need), choices = E.choices(r), changed = r.changes.length > 0;
  const row = (name, j, note) => $('tr', {}, $('td', {}, $('b', { textContent: name }), $('div', { className: 'dim', textContent: note })), $('td', { className: j.kept ? 'good' : 'bad', textContent: pct(j.worst) }), $('td', { className: j.met ? 'good' : 'bad', textContent: usd(j.money) }));
  const used = E.RULES.filter(k => r.plan0[k] > 0 || r.changes.some(c => c.plan[k] > 0));
  const within = (a, b) => EVENTS.filter(([d]) => d >= a.slice(0, 7) && d <= b.slice(0, 7)), wins = dec.filter(d => d.pass).length;
  const diff = mine.money - same.path.at(-1), gap = mine.money - amount;
  const help = !changed ? 'You never changed your split.' : Math.abs(diff) < 1 ? 'Your changes made no difference to your money.' : `Your changes left you ${usd(Math.abs(diff))} ${diff > 0 ? 'better' : 'worse'} off than leaving it alone.`;
  const effect = c => {
    const n = Math.max(1, Math.round(Math.abs(c.fall) * 100));
    return `${Math.abs(c.money) <= 1 ? 'It made no difference to your money' : `It left you ${usd(Math.abs(c.money))} ${c.money > 0 ? 'better' : 'worse'} off than carrying on without it`}, and ${Math.abs(c.fall) < 0.005 ? 'barely changed your worst fall' : `made your worst fall ${n} point${n === 1 ? '' : 's'} ${c.fall < 0 ? 'deeper' : 'smaller'}`}.`;
  };
  const title = $('h1', { className: 'reveal', tabIndex: -1, textContent: `${month(from)} to ${month(to)}` });
  show($('p', { className: 'dim', textContent: `Your ${r.years} years were really` }), title,
    $('div', { className: 'verdicts' }, $('div', {}, $('div', { className: 'dim', textContent: `Needed ${usd(amount)} ${NEED[r.need.id].for}` }), $('b', { className: mine.met ? 'good' : 'bad', textContent: !mine.met ? `${usd(Math.max(1, -gap))} short` : gap < 0.5 ? 'Got there exactly' : `Got there, with ${usd(gap)} over` })), $('div', {}, $('div', { className: 'dim', textContent: `Worst fall (your limit was ${pct(r.limit)})` }), $('b', { className: mine.kept ? 'good' : 'bad', textContent: pct(-mine.worst, 1) }))),
    chart([{ path: r.path, name: 'You', cls: 'you' }, changed && { path: same.path, name: 'If you’d changed nothing', cls: 'same' }, { path: plain.path, name: 'Plain mix', cls: 'plain' }].filter(Boolean), { span, years: r.years, need: amount, limit: r.limit, marks: r.marks, label: `Your money from ${from} to ${to}` }),
    $('p', { textContent: story(r) }),
    $('div', { className: 'need' }, $('b', { textContent: 'What to look at in the workshop' }), $('div', { textContent: lesson.slice(lesson.indexOf('Your worst fall')) }), $('div', { className: 'go tight' }, $('button', { textContent: 'Back to the workshop', onclick: workshop }))),
    $('h2', { textContent: 'Did your changes help?' }), $('p', { textContent: help }),
    changed && $('ul', {}, choices.map(c => $('li', {}, `${month(D.dates[c.day])}: changed to ${words(c.plan)}. “${c.why}”`, $('div', { textContent: effect(c) })))),
    changed && $('p', { className: 'dim', textContent: 'Each change is judged as if you’d made no more after it. One run is mostly luck: the same change could do the opposite in other years.' }),
    $('div', { className: 'scroll' }, $('table', {}, $('tr', {}, ['', 'Worst fall', 'Ended with'].map(t => $('th', { textContent: t }))), row('You', mine, words(r.plan0)), changed && row('Changed nothing', sj, 'Your starting plan, left alone'), row('Plain mix', pj, `${plain.w > 1 ? `${pct(plain.w)} shares, partly bought with borrowed money` : `${pct(plain.w)} shares, ${pct(1 - plain.w)} cash`}. The same average amount in shares as you, with no rules.`))),
    ...extremes(r, mine),
    $('h2', { textContent: 'Where each strategy hurt most while you held it, and why' }),
    $('div', { className: 'rules' }, used.map(k => { const f = E.hurt(r, k); if (!f || f.fall > -0.01) return $('div', { className: 'fail' }, $('b', { textContent: INFO[k][0] }), $('div', { textContent: 'It barely fell while you held it.' })); const a = D.dates[f.from], b = D.dates[f.low], ev = within(a, b); return $('div', { className: 'fail' }, $('b', { textContent: INFO[k][0] }), $('span', { className: 'bad', textContent: ` ${pct(f.fall)}` }), $('span', { className: 'dim', textContent: `  ${month(a) === month(b) ? month(a) : `${month(a)} to ${month(b)}`}` }), $('div', { textContent: why(k, f) }), ev.length > 0 && $('div', { className: 'dim', textContent: `Going on at the time: ${ev.map(([d, t]) => `${t} (${month(d)})`).join('; ')}.` })); })),
    $('h2', { textContent: 'Was it you, or the times?' }),
    $('p', { textContent: any.met ? `Of ${any.tried} splits I tried over these same years, ${any.met} got to ${usd(amount)} and ${any.passed} of those stayed within your limit too.` : `None of the ${any.tried} splits I tried got to ${usd(amount)} over these years. These were hard years for everyone.` }),
    $('p', { textContent: `Your starting split, left alone, did both in ${wins} of ${dec.length} separate ${r.years}-year stretches:` }),
    $('div', { className: 'decades' }, dec.map(d => $('div', { className: d.pass ? 'good' : 'bad' }, $('b', { textContent: d.pass ? 'Did both' : !d.kept && !d.met ? 'Fell too far and short' : !d.kept ? 'Fell too far' : 'Fell short' }), $('div', { textContent: `${d.from.slice(0, 4)}–${d.to.slice(0, 4)}` }), $('div', { className: 'dim', textContent: `${pct(d.worst)}, ${usd(d.money)}` })))),
    $('div', { className: 'go' }, $('button', { className: 'main', textContent: 'Back to the workshop', onclick: workshop })),
    $('p', { className: 'dim small', textContent: 'Rough numbers: dividends before 1988 are a guess, bond returns are worked out from yields, and there’s no tax. This shows how the rules behaved, not what to do with real money.' }));
  title.focus({ preventScroll: true });
}

fetch('data.json', { cache: 'no-cache' }).then(r => r.json()).then(d => { E.load(d); ALONE = Object.fromEntries(E.RULES.map(k => [k, E.outlook({ [k]: 1 })])); workshop(); }).catch(e => { console.error(e); show($('h1', { textContent: 'No history yet' }), $('p', { textContent: 'Run make_data.py first.' })); });

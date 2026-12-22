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
const past = () => { try { return JSON.parse(localStorage.argusRuns || '[]'); } catch { return []; } };
const words = plan => [...E.RULES, 'cash'].filter(k => plan[k] > 0).map(k => `${k === 'cash' ? 'Cash' : INFO[k][0]} ${pct(plan[k])}`).join(', ');

// Choose a split in steps of 5%, up to three strategies. Whatever is left is cash.
function splitter(first, changed) {
  const w = Object.fromEntries(E.RULES.map(k => [k, Math.round((first[k] || 0) * 20) * 5])), rows = {}, box = $('div', { className: 'pick' });
  const used = () => E.RULES.reduce((a, k) => a + w[k], 0), plan = () => ({ ...Object.fromEntries(E.RULES.map(k => [k, w[k] / 100])), cash: (100 - used()) / 100 });
  const cash = $('output'), sum = $('div', { className: 'outlook', ariaLive: 'polite' });
  const paint = () => {
    const many = E.RULES.filter(k => w[k]).length, left = 100 - used();
    for (const k of E.RULES) { const { row, slide, out } = rows[k]; slide.value = w[k]; out.textContent = `${w[k]}%`; slide.disabled = !w[k] && (many === 3 || !left); row.className = `rule ${w[k] ? 'on' : slide.disabled ? 'off' : ''}`; }
    cash.textContent = `${left}%`;
    const p = plan(), o = E.outlook(p);
    sum.replaceChildren($('div', {}, $('b', { textContent: 'This split: ' }), tag(o.risk)), $('div', { className: 'facts' }, [['Typical worst fall', pct(-o.typical)], ['Deepest fall', pct(-o.deepest)], ['$50,000 typically became', usd(o.money)], ['At worst', usd(o.least)]].map(([n, v]) => $('div', {}, $('div', { className: 'dim', textContent: n }), $('b', { textContent: v })))), $('div', { className: 'dim small', textContent: 'Over every 10-year stretch since 1963, left alone.' + (many === 3 ? ' That’s three strategies, the most you can hold.' : '') }));
    changed?.(p);
  };
  for (const k of E.RULES) {
    const out = $('output'), slide = $('input', { type: 'range', min: 0, max: 100, step: 5, ariaLabel: `${INFO[k][0]}, share of your money`, oninput: () => { w[k] = 0; w[k] = Math.min(+slide.value, 100 - used()); paint(); } });
    const a = ALONE[k];
    rows[k] = { out, slide, row: $('div', {}, $('div', { className: 'about' }, $('b', { textContent: INFO[k][0] }), $('div', { textContent: INFO[k][1] }), $('div', { className: 'dim', textContent: INFO[k][2] })), $('div', { className: 'alone' }, $('b', { textContent: pct(-a.typical) }), $('div', { className: 'dim small', textContent: 'typical worst fall' })), $('div', { className: 'slide' }, slide, out)) };
  }
  for (const risk of ['safe', 'medium', 'high']) box.append($('div', { className: 'band' }, tag(risk), $('span', { className: 'dim small', textContent: { safe: 'Usually falls less than 15% at worst. Safer, not risk free.', medium: 'Usually falls 15% to 30% at worst.', high: 'Usually falls more than 30% at worst.' }[risk] })), ...E.RULES.filter(k => ALONE[k].risk === risk).map(k => rows[k].row));
  box.append($('div', { className: 'rule cash' }, $('div', { className: 'about' }, $('b', { textContent: 'Cash' }), $('div', { className: 'dim', textContent: 'Whatever is left. Earns interest and never falls, but grows slowly.' })), cash), sum);
  paint();
  return { box, plan };
}

function setup() {
  let limit = 0.2, then = null, plan;
  const go = $('button', { className: 'main', textContent: 'Start the 10 years' }), hint = $('span', { className: 'dim' });
  const ready = () => { const some = plan.cash < 1; go.disabled = !some || !then; hint.textContent = !some ? 'Pick at least one strategy.' : !then ? 'Say what you’ll do when it falls.' : ''; };
  const s = splitter({}, p => { plan = p; ready(); });
  const said = $('output', { textContent: `20%, or ${usd(10000)} of your first ${usd(50000)}` });
  const why = $('input', { type: 'text', placeholder: 'Because…', ariaLabel: 'Why' });
  go.onclick = () => { const all = E.starts(); play(E.begin(all[Math.floor(Math.random() * all.length)], plan, limit), { then, why: why.value.trim() }); };
  ready();
  const runs = past();
  show($('h1', { textContent: 'New run' }), $('p', { className: 'dim', textContent: 'New York, with $50,000 of pretend money. The year is hidden. It could be any time since 1963.' }),
    $('h2', { textContent: '1. Pick up to three strategies' }), s.box,
    $('h2', { textContent: '2. The biggest fall you think you could live with' }), $('p', { className: 'dim', textContent: 'Only a line on the chart. The run carries on if you pass it.' }),
    $('label', { className: 'limit' }, $('input', { type: 'range', min: 10, max: 60, step: 5, value: 20, ariaLabel: 'Biggest fall', oninput: e => { limit = e.target.value / 100; said.textContent = `${pct(limit)}, or ${usd(50000 * limit)} of your first ${usd(50000)}`; } }), said),
    $('h2', { textContent: '3. When I’m down 10%, I will…' }),
    $('div', { className: 'choices' }, Object.entries(PLANS).map(([k, t]) => $('label', {}, $('input', { type: 'radio', name: 'then', onchange: () => { then = k; ready(); } }), ` ${t}`))), why,
    $('div', { className: 'go' }, go, hint),
    runs.length > 0 && $('section', {}, $('h2', { textContent: 'Your past runs' }), $('div', { className: 'scroll' }, $('table', {}, $('tr', {}, ['When', 'Starting plan', 'Worst fall', 'Your limit', 'Ended with'].map(t => $('th', { textContent: t }))), runs.slice(-8).reverse().map(r => $('tr', {}, $('td', { textContent: r.when }), $('td', { textContent: r.plan }), $('td', { className: r.worst < -r.limit ? 'bad' : '', textContent: pct(r.worst) }), $('td', { textContent: pct(r.limit) }), $('td', { textContent: usd(r.money) })))))));
}

// Lines over time. Each line: {path, name, cls}. `marks` are day numbers where the run paused.
function chart(lines, { span, limit, marks = [], label }) {
  const W = 900, H = 280, L = 62, R = 10, T = 12, B = 24, all = lines.flatMap(l => l.path);
  const lo = Math.min(...all, ...(limit ? [lines[0].path[0] * (1 - limit)] : [])) * 0.96, hi = Math.max(...all) * 1.04, x = i => L + i / span * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const NS = 'http://www.w3.org/2000/svg', el = (t, a, text) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; return e; };
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': label });
  const raw = (hi - lo) / 4, unit = 10 ** Math.floor(Math.log10(raw)), tick = [1, 2, 5, 10].map(m => m * unit).find(t => t >= raw);
  for (let v = Math.ceil(lo / tick) * tick; v <= hi; v += tick) svg.append(el('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: 'grid' }), el('text', { x: L - 8, y: y(v) + 4, class: 'tick', 'text-anchor': 'end' }, usd(v)));
  for (let n = 1; n <= E.YEARS; n++) if (n % 2 === 0) svg.append(el('text', { x: x(span * n / E.YEARS), y: H - 6, class: 'tick', 'text-anchor': n === E.YEARS ? 'end' : 'middle' }, `Year ${n}`));
  const draw = (path, cls) => { const step = Math.max(1, Math.floor(span / 900)), pts = []; for (let i = 0; i < path.length; i++) if (i % step === 0 || i === path.length - 1) pts.push(`${x(i).toFixed(1)},${y(path[i]).toFixed(1)}`); svg.append(el('polyline', { points: pts.join(' '), class: cls })); };
  if (limit) { let p = 0; draw(lines[0].path.map(v => { p = Math.max(p, v); return p * (1 - limit); }), 'line limitline'); }
  for (const l of [...lines].reverse()) draw(l.path, `line ${l.cls}`);
  for (const m of marks) svg.append(el('circle', { cx: x(m), cy: y(lines[0].path[m]), r: 5, class: 'mark' }));
  const key = $('div', { className: 'key' }, [...lines.map(l => [l.cls, l.name]), limit && ['limitline', 'Your limit'], marks.length && ['mark', 'Paused']].filter(Boolean).map(([c, n]) => $('span', { className: `k ${c}` }, n)));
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
function play(r, plan0) {
  r.plan0 = r.plan; r.said = plan0; r.marks = []; r.last = { ...r.pots }; r.lastDay = r.day;
  const span = r.end - r.start, D = E.data();
  let what = 'start', fast = false;
  const head = $('div'), big = $('div', { className: 'big' }), pic = $('div'), buttons = $('div', { className: 'go' }), edit = $('div'), table = $('div', { className: 'scroll' });
  const mark = () => { r.last = { ...r.pots }; r.lastDay = r.day; }, halt = () => { clearInterval(timer); timer = null; };
  const move = days => { what = E.advance(r, days); if (what === 'pause') r.marks.push(r.day - r.start); };
  const quarter = () => { halt(); mark(); move(63); paint(); };
  const run = () => { mark(); clearInterval(timer); timer = setInterval(() => { if (!head.isConnected) return halt(); move(fast ? 15 : 5); if (what !== 'quarter') halt(); paint(); }, 40); paint(); };
  const doing = k => { const h = D.held[k]?.[r.day]; return k === 'cash' ? 'Earning interest' : k === 'bonds' ? 'All in bonds' : k === 'mix' || k === 'cautious' ? `${pct(h)} shares, the rest bonds` : k === 'double' ? 'Twice the shares' : h < 0.02 ? 'Waiting in cash' : h > 0.98 ? 'All in shares' : `${pct(h)} in shares`; };
  function change() {
    halt();
    let p; const v = E.total(r.pots), save = $('button', { className: 'main', textContent: 'Change to this', disabled: true }), why = $('input', { type: 'text', placeholder: 'Why are you changing it?', ariaLabel: 'Why are you changing it?', oninput: () => { save.disabled = !why.value.trim(); } });
    const s = splitter(steps(r.pots, v), q => { p = q; });
    save.onclick = () => { E.change(r, p, why.value.trim()); mark(); move(1); if (what === 'quarter') what = 'changed'; paint(); };
    edit.replaceChildren($('h2', { textContent: 'New split' }), s.box, $('div', { className: 'gap' }, why), $('div', { className: 'go' }, save, $('button', { textContent: 'Never mind', onclick: paint })));
    buttons.hidden = true; edit.scrollIntoView({ block: 'start' });
  }
  function paint() {
    const v = E.total(r.pots), fall = v / r.peak - 1, gone = (r.day - r.start) / span * E.YEARS, year = Math.min(E.YEARS, Math.floor(gone) + 1), over = fall < -r.limit;
    const line = over ? `That’s past the ${pct(r.limit)} you said you could live with. The run carries on.` : `${usd(v - r.peak * (1 - r.limit))} more and you pass your limit.`;
    if (what === 'pause') head.replaceChildren($('div', { className: 'pause' }, $('h1', { textContent: `Year ${year}: you’re down ${pct(-fall)}` }), $('p', { textContent: line }), $('p', {}, 'Before this started you said: ', $('b', { textContent: PLANS[r.said.then].toLowerCase() }), r.said.why ? `. Your reason: “${r.said.why}”` : '.')));
    else head.replaceChildren($('h1', { textContent: what === 'end' ? 'Your ten years are up' : `Year ${year}` }), $('p', { className: over ? 'bad' : 'dim', textContent: what === 'end' ? 'Now find out when this really was.' : what === 'start' ? 'Your strategies trade by themselves. You decide the split.' : what === 'changed' ? 'Your new split is in place.' : over ? `${pct(-fall)} down, past your limit. The run carries on.` : fall > -0.005 ? 'At or near your highest point.' : `${pct(-fall)} below your highest point.` }));
    big.textContent = usd(v);
    pic.replaceChildren(chart([{ path: r.path, name: 'You', cls: 'you' }], { span, limit: r.limit, marks: r.marks, label: `Your money so far, now ${usd(v)}` }));
    edit.replaceChildren(); buttons.hidden = false;
    const state = what === 'end' ? 'end' : timer ? 'on' : what === 'start' ? 'start' : 'off';
    if (buttons.dataset.state !== state + what) {
      buttons.dataset.state = state + what;
      const speed = $('label', {}, $('input', { type: 'checkbox', checked: fast, onchange: e => { fast = e.target.checked; } }), ' Faster');
      buttons.replaceChildren(...(state === 'end' ? [$('button', { className: 'main', textContent: 'Reveal the years', onclick: () => review(r) })]
        : state === 'on' ? [$('button', { className: 'main', textContent: 'Stop here', onclick: () => { halt(); paint(); } }), speed]
        : [$('button', { className: 'main', textContent: what === 'pause' ? 'Keep my plan and play on' : 'Play', onclick: run }), $('button', { textContent: 'One quarter', onclick: quarter }), state === 'off' && $('button', { textContent: 'Change the split', onclick: change }), speed].filter(Boolean)));
    }
    table.replaceChildren($('table', {}, $('tr', {}, ['', 'Worth', 'Of your money', 'Since last stop', 'Now'].map(t => $('th', { textContent: t }))),
      [...E.RULES, 'cash'].filter(k => r.pots[k] > 1).map(k => { const c = r.day === r.lastDay || !r.last[k] || r.changes.at(-1)?.day === r.lastDay ? null : r.pots[k] / r.last[k] - 1; return $('tr', {}, $('td', {}, $('b', { textContent: k === 'cash' ? 'Cash' : INFO[k][0] })), $('td', { textContent: usd(r.pots[k]) }), $('td', { textContent: pct(r.pots[k] / v) }), $('td', { className: c == null ? 'dim' : c < 0 ? 'bad' : 'good', textContent: c == null ? 'n/a' : `${c > 0 ? '+' : ''}${pct(c, 1)}` }), $('td', { textContent: doing(k) })); })));
  }
  show(head, big, pic, buttons, edit, table); paint();
}

const EVENTS = [['1963-11', 'President Kennedy is killed'], ['1966-08', 'Credit squeeze'], ['1969-12', 'Recession begins'], ['1971-08', 'The dollar is cut loose from gold'], ['1973-10', 'Oil embargo'], ['1974-08', 'President Nixon resigns'], ['1979-10', 'The Fed fights inflation with much higher rates'], ['1981-07', 'Recession begins'], ['1987-10', 'Black Monday'], ['1990-08', 'Iraq invades Kuwait'], ['1994-02', 'The Fed starts raising rates'], ['1997-07', 'Asian financial crisis begins'], ['1998-08', 'Russia defaults'], ['2000-03', 'Dot-com bubble peaks'], ['2001-09', 'September 11 attacks'], ['2002-07', 'WorldCom goes bankrupt'], ['2007-08', 'Credit markets seize up'], ['2008-09', 'Lehman Brothers fails'], ['2010-05', 'Greek debt crisis'], ['2011-08', 'The US loses its top credit rating'], ['2015-08', 'China devalues its currency'], ['2020-03', 'Covid is declared a pandemic'], ['2022-02', 'Russia invades Ukraine'], ['2022-03', 'The Fed starts raising rates'], ['2023-03', 'Silicon Valley Bank fails'], ['2025-04', 'US announces broad tariffs']];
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
  const back = r.path.findIndex((v, i) => i > lowAt && v >= top), yr = i => Math.min(E.YEARS, Math.floor(i / (r.end - r.start) * E.YEARS) + 1), months = n => { const m = Math.max(1, Math.round(n / 21)); return m >= 24 ? `${(m / 12).toFixed(1)} years` : `${m} month${m === 1 ? '' : 's'}`; };
  return `${first < 0 ? 'You never passed your limit.' : `You passed your limit in year ${yr(first)} and spent ${months(days)} beyond it.`} ${low < -0.005 ? `From the lowest point, in year ${yr(lowAt)}, ${back < 0 ? 'you hadn’t got back to your old high by the end.' : `it took ${months(back - lowAt)} to get back to your old high.`}` : ''}`;
}

function review(r) {
  const D = E.data(), span = r.end - r.start, from = D.dates[r.start], to = D.dates[r.end];
  const mine = E.judge(r.path, r.start, r.end, r.limit), same = E.untouched(r.start, r.plan0), sj = E.judge(same.path, r.start, r.end, r.limit), plain = E.plainMix(r), pj = E.judge(plain.path, r.start, r.end, r.limit);
  const target = E.goal(r.start, r.end, r.money), dec = E.decades(r.plan0, r.limit), any = E.anyMix(r.start, r.limit), changed = r.changes.length > 0;
  localStorage.argusRuns = JSON.stringify([...past(), { when: `${from.slice(0, 4)}–${to.slice(0, 4)}`, plan: words(r.plan0), limit: r.limit, worst: mine.worst, money: mine.money, pass: mine.pass }]);
  const row = (name, j, note) => $('tr', {}, $('td', {}, $('b', { textContent: name }), $('div', { className: 'dim', textContent: note })), $('td', { className: j.kept ? 'good' : 'bad', textContent: pct(j.worst) }), $('td', { className: j.grew ? 'good' : 'bad', textContent: usd(j.money) }));
  const used = E.RULES.filter(k => r.plan0[k] > 0 || r.changes.some(c => c.plan[k] > 0));
  const within = (a, b) => EVENTS.filter(([d]) => d >= a.slice(0, 7) && d <= b.slice(0, 7)), wins = dec.filter(d => d.pass).length;
  const help = !changed ? 'You never changed your plan.' : mine.money > same.path.at(-1) ? `Your changes made you ${usd(mine.money - same.path.at(-1))} better off than leaving it alone.` : `Your changes cost you ${usd(same.path.at(-1) - mine.money)} compared with leaving it alone.`;
  show($('p', { className: 'dim', textContent: 'Your ten years were really' }), $('h1', { className: 'reveal', textContent: `${month(from)} to ${month(to)}` }),
    $('div', { className: 'verdicts' }, $('div', {}, $('div', { className: 'dim', textContent: `Worst fall (your limit was ${pct(r.limit)})` }), $('b', { className: mine.kept ? 'good' : 'bad', textContent: pct(-mine.worst, 1) })), $('div', {}, $('div', { className: 'dim', textContent: `Beat cash by 2% a year (${usd(target)})` }), $('b', { className: mine.grew ? 'good' : 'bad', textContent: `${mine.grew ? 'Yes' : 'No'}: you got ${usd(mine.money)}` }))),
    chart([{ path: r.path, name: 'You', cls: 'you' }, changed && { path: same.path, name: 'If you’d changed nothing', cls: 'same' }, { path: plain.path, name: 'Plain mix', cls: 'plain' }].filter(Boolean), { span, limit: r.limit, marks: r.marks, label: `Your money from ${from} to ${to}` }),
    $('p', { textContent: story(r) }),
    $('h2', { textContent: 'Did your choices help?' }), $('p', { textContent: help }),
    $('div', { className: 'scroll' }, $('table', {}, $('tr', {}, ['', 'Worst fall', 'Ended with'].map(t => $('th', { textContent: t }))), row('You', mine, words(r.plan0)), changed && row('Changed nothing', sj, 'Your starting plan, left alone'), row('Plain mix', pj, `${plain.w > 1 ? `${pct(plain.w)} shares, partly bought with borrowed money` : `${pct(plain.w)} shares, ${pct(1 - plain.w)} cash`}. The same average amount in shares as you, with no rules.`))),
    changed && $('ul', {}, r.changes.map(c => $('li', {}, `${month(D.dates[c.day])}: changed to ${words(c.plan)}. “${c.why}”`))),
    $('h2', { textContent: 'Where each strategy hurt most, and why' }),
    $('div', { className: 'rules' }, used.map(k => { const f = E.failure(k, r.start, r.end), a = D.dates[f.from], b = D.dates[f.low], ev = within(a, b); return $('div', { className: 'fail' }, $('b', { textContent: INFO[k][0] }), $('span', { className: 'bad', textContent: ` ${pct(f.fall)}` }), $('span', { className: 'dim', textContent: `  ${month(a) === month(b) ? month(a) : `${month(a)} to ${month(b)}`}` }), $('div', { textContent: why(k, f) }), ev.length > 0 && $('div', { className: 'dim', textContent: `Going on at the time: ${ev.map(([d, t]) => `${t} (${month(d)})`).join('; ')}.` })); })),
    $('h2', { textContent: 'Was it you, or the times?' }),
    $('p', { textContent: any.passed.length ? `${any.passed.length} of the ${any.tried} mixes I tried would have stayed within your limit and beaten cash by 2% a year. The best: ${words(any.passed[0].plan)}, ending with ${usd(any.passed[0].money * r.money)}.` : `None of the ${any.tried} mixes I tried would have stayed within your limit and beaten cash by 2% a year. These were hard years for everyone.` }),
    $('p', { textContent: `Your starting plan, left alone, managed both in ${wins} of ${dec.length} separate decades:` }),
    $('div', { className: 'decades' }, dec.map(d => $('div', { className: d.pass ? 'good' : 'bad' }, $('b', { textContent: d.pass ? 'Managed both' : !d.kept && !d.grew ? 'Fell too far, grew too little' : !d.kept ? 'Fell too far' : 'Grew too little' }), $('div', { textContent: `${d.from.slice(0, 4)}–${d.to.slice(0, 4)}` }), $('div', { className: 'dim', textContent: `${pct(d.worst)}, ${usd(d.money)}` })))),
    $('div', { className: 'go' }, $('button', { className: 'main', textContent: 'New run', onclick: setup })),
    $('p', { className: 'dim small', textContent: 'Rough numbers: dividends before 1988 are a guess, bond returns are worked out from yields, and there’s no tax. This shows how the rules behaved, not what to do with real money.' }));
}

fetch('data.json', { cache: 'no-cache' }).then(r => r.json()).then(d => { E.load(d); ALONE = Object.fromEntries(E.RULES.map(k => [k, E.outlook({ [k]: 1 })])); setup(); }).catch(() => show($('h1', { textContent: 'No history yet' }), $('p', { textContent: 'Run make_data.py first.' })));

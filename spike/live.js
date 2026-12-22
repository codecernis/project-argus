// Shows what is being built, and reloads when a file changes. Throwaway.
(() => {
  const bar = document.getElementById('build'), seen = {};
  const files = ['index.html', 'app.js', 'engine.js', 'style.css', 'data.json'];
  async function tick() {
    try {
      const p = await (await fetch('progress.json', { cache: 'no-store' })).json();
      bar.hidden = !p.building;
      bar.replaceChildren(...p.steps.map((s, i) => {
        const e = document.createElement('span');
        e.className = i < p.at ? 'done' : i === p.at ? 'now' : '';
        e.textContent = i === p.at ? `${s}: ${p.now}` : s;
        return e;
      }));
      if (p.building) for (const f of files) {
        const r = await fetch(f, { method: 'HEAD', cache: 'no-store' });
        const m = r.ok ? r.headers.get('last-modified') : null;
        if (f in seen && seen[f] !== m) return location.reload();
        seen[f] = m;
      }
    } catch { /* server restarting */ }
    setTimeout(tick, 1000);
  }
  tick();
})();

// A graph or tree while it grows, drawn from its first minute. The question is in the middle, and
// each iteration has its own direction, clockwise. A dot is a rule or question the run tried. It is
// faint when dropped and solid, with a line to the question, when kept. Selecting a dot says why.
// Nothing here is learned unless the record says so. Used by lab-experiments.js.
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const make = (name, attrs = {}, parent = null) => {
    const el = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    parent?.append(el);
    return el;
  };
  const esc = (value) => String(value ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const words = (text) => { const said = window.rushAudit?.ruleWords?.(text) || text || ''; return /[.!?]$/.test(said) || !said ? said : `${said}.`; };

  // What a graph's run tried in each iteration, from its record.
  function graphSteps(run) {
    return (run?.cycles || []).filter((c) => c.k > 0).map((c) => {
      const kept = c.status === 'accepted', screens = c.draft_screen?.screens || [];
      const drafts = screens.map((s, i) => {
        const [rule = {}] = s.learned || [], last = s.pass && i === screens.length - 1;
        return { title: rule.title, text: rule.rule, kept: kept && last, passed: Boolean(s.pass),
          why: kept && last ? '' : s.pass ? words(c.gate?.rule?.reason || c.error) || 'It did not pass the check on validation images.' : words(s.reason) };
      });
      if (!drafts.length && c.learned?.length) drafts.push({ title: c.learned[0].title, text: c.learned[0].rule, kept, passed: true, why: kept ? '' : words(c.gate?.rule?.reason || c.error) });
      return { k: c.k, drafts, note: drafts.length ? '' : c.status === 'running' ? 'Drafting now.' : 'No usable draft was written.' };
    });
  }
  // The same for a tree. A question can be tried at several branches of one iteration.
  function treeSteps(run) {
    return (run?.cycles || []).filter((c) => c.k > 0).map((c) => {
      const drafts = (c.splits || []).flatMap((s) => (s.candidates || []).map((q) => {
        const chosen = s.chosen?.question === q.question, kept = chosen && ['accepted', 'stacked'].includes(s.status);
        return { title: '', text: q.question, kept, passed: chosen,
          why: kept ? '' : words((chosen && (c.gate?.rule?.reason || s.reason)) || q.extra?.training_check?.reason || q.reject_reason || s.reason) };
      }));
      return { k: c.k, drafts, note: drafts.length ? '' : words(c.note) || 'No usable question was written.' };
    });
  }

  // Where each dot goes. Every iteration has a slice, and its dots fill the slice from the inside out.
  function layout(steps, of, width, height) {
    const cx = width / 2, cy = height / 2, far = Math.min(width, height) / 2 - 26, near = Math.min(74, far * 0.44);
    const slice = (2 * Math.PI) / Math.max(of, steps.length, 1);
    const most = Math.max(3, ...steps.map((s) => s.drafts.length));
    const across = Math.max(1, Math.ceil(most / Math.max(3, Math.floor((far - near) / 13))));
    const rows = Math.ceil(most / across), gap = Math.min(44, (far - near) / Math.max(1, rows - 0.5));
    const at = (k, r, shift = 0) => { const a = -Math.PI / 2 + (k - 0.5 + shift) * slice; return [cx + r * Math.cos(a), cy + r * Math.sin(a)]; };
    const dots = steps.flatMap((step, i) => step.drafts.map((draft, j) => {
      const row = Math.floor(j / across), col = j % across;
      const [x, y] = at(step.k, near + gap * (row + 0.35), across > 1 ? ((col + 0.5) / across - 0.5) * 0.78 : 0);
      return { ...draft, x, y, i, j, k: step.k };
    }));
    return { cx, cy, far, near, slice, dots, at, size: Math.max(3, Math.min(6.5, gap * 0.3, far * slice / across * 0.3)) };
  }

  // `state` is 'running', 'waiting' before the first iteration of a later step, or 'over'.
  function mount(host, { kind, question, steps, done, of, state }) {
    const running = state === 'running';
    const word = kind === 'tree' ? 'question' : 'rule';
    const tried = steps.reduce((n, s) => n + s.drafts.length, 0), kept = steps.flatMap((s) => s.drafts).filter((d) => d.kept);
    const key = JSON.stringify([kind, question, done, of, state, tried, kept.length]);
    if (host.dataset.grown === key) return;
    host.dataset.grown = key;
    host.innerHTML = `<div class="gm-stage"><svg role="group" aria-label="${esc(`${plural(tried, word)} tried in ${done} of ${of} iterations, ${kept.length} kept`)}"></svg></div>
      <ul class="gm-key"><li><i class="is-kept"></i>kept</li><li><i class="is-passed"></i>helped on training, not confirmed</li><li><i></i>dropped</li></ul>
      <div class="gm-said" aria-live="polite"></div>`;
    const svg = host.querySelector('svg'), stage = host.querySelector('.gm-stage'), said = host.querySelector('.gm-said');
    let placed = null, picked = null;

    const nothing = running ? `The first ${word}s appear here when the first iteration is done.`
      : state === 'waiting' ? `It starts from this question when the step before it is done.` : `It wrote no ${word} that could be tried in ${plural(done, 'iteration')}.`;
    // `dot` is one draft, `bare` an iteration that wrote none.
    function say(dot, bare = -1) {
      picked = dot;
      const step = dot && steps[dot.i];
      svg.querySelectorAll('.gm-dot').forEach((el) => el.classList.toggle('is-picked', Boolean(dot) && +el.dataset.i === dot.i && +el.dataset.j === dot.j));
      svg.querySelectorAll('.gm-slice').forEach((el) => el.classList.toggle('is-picked', +el.dataset.i === (dot ? dot.i : bare)));
      if (bare >= 0) {
        said.innerHTML = `<p class="ui-kicker">Iteration ${steps[bare].k} · no ${word} tried</p><p>${esc(steps[bare].note)}</p>`;
        return;
      }
      if (!dot) {
        said.innerHTML = `<p><b>${tried ? `${plural(tried, word)} tried, ${kept.length || 'none'} kept` : running ? 'Nothing tried yet' : state === 'waiting' ? 'Not started' : 'Nothing tried'}.</b> ${tried ? 'Select a dot to see what it said and why it was kept or dropped.' : nothing}</p>`;
        return;
      }
      const fate = dot.kept ? 'Kept' : dot.passed ? 'Not confirmed' : 'Dropped';
      said.innerHTML = `<p class="ui-kicker">Iteration ${step.k} · ${word} ${dot.j + 1} of ${step.drafts.length} · ${fate}</p>
        ${dot.title ? `<h4>${esc(dot.title)}</h4>` : ''}<p class="gm-rule">${esc(dot.text || 'Its text was not recorded.')}</p>${dot.why ? `<p class="gm-why"><b>Why:</b> ${esc(dot.why)}</p>` : ''}`;
    }

    function draw() {
      const { width, height } = stage.getBoundingClientRect();
      if (!width || !height) return;
      placed = layout(steps, of, width, height);
      const { cx, cy, far, near, slice, dots, at, size } = placed;
      svg.replaceChildren();
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      make('circle', { class: 'gm-ring', cx, cy, r: near }, svg);
      make('circle', { class: 'gm-ring', cx, cy, r: far }, svg);
      // One mark per iteration: how far the run has come, like a clock.
      for (let k = 1; k <= of; k += 1) {
        const [x1, y1] = at(k, far + 5), [x2, y2] = at(k, far + 11);
        make('line', { class: `gm-tick${k <= done ? ' is-done' : k === done + 1 && running ? ' is-now' : ''}`, x1, y1, x2, y2 }, svg);
        if (k === 1 || k % 5 === 0) {
          const [x, y] = at(k, far + 19);
          make('text', { class: 'gm-count', x, y, 'text-anchor': 'middle', dy: '.35em' }, svg).textContent = k;
        }
      }
      steps.forEach((step, i) => {
        const a = -Math.PI / 2 + (step.k - 1) * slice, b = a + slice, [r, R] = [near - 6, far + 3];
        const p = (radius, angle) => `${cx + radius * Math.cos(angle)} ${cy + radius * Math.sin(angle)}`;
        make('path', { class: 'gm-slice', 'data-i': i, d: `M${p(r, a)}L${p(R, a)}A${R} ${R} 0 0 1 ${p(R, b)}L${p(r, b)}A${r} ${r} 0 0 0 ${p(r, a)}Z` }, svg);
      });
      dots.filter((d) => d.passed).forEach((d) => make('line', { class: `gm-link${d.kept ? ' is-kept' : ''}`, x1: cx, y1: cy, x2: d.x, y2: d.y }, svg));
      make('circle', { class: 'gm-root-glow', cx, cy, r: near * 0.62 }, svg);
      make('circle', { class: 'gm-root', cx, cy, r: Math.min(25, near * 0.42) }, svg);
      make('text', { class: 'gm-root-id', x: cx, y: cy, 'text-anchor': 'middle', dy: '.36em' }, svg).textContent = 'Q';
      dots.forEach((d, n) => {
        const el = make('circle', { class: `gm-dot${d.kept ? ' is-kept' : d.passed ? ' is-passed' : ''}`, 'data-i': d.i, 'data-j': d.j, cx: d.x, cy: d.y,
          r: d.kept ? Math.max(10, size * 1.6) : size, tabindex: n ? -1 : 0, role: 'button',
          'aria-label': `Iteration ${d.k}, ${word} ${d.j + 1}, ${d.kept ? 'kept' : 'dropped'}: ${d.title || d.text || ''}` }, svg);
        el.style.setProperty('--gm-delay', `${Math.min(n * 18, 900)}ms`);
      });
      if (picked) say(dots.find((d) => d.i === picked.i && d.j === picked.j) || null);
    }
    // The dots can be small, so a tap takes the nearest one.
    svg.addEventListener('click', (event) => {
      if (!placed) return;
      const box = svg.getBoundingClientRect(), [x, y] = [event.clientX - box.left, event.clientY - box.top];
      const near = placed.dots.map((d) => [Math.hypot(d.x - x, d.y - y), d]).sort((a, b) => a[0] - b[0])[0];
      if (near && near[0] < 30) { say(near[1]); return; }
      const [dx, dy] = [x - placed.cx, y - placed.cy], turn = (Math.atan2(dy, dx) + 2.5 * Math.PI) % (2 * Math.PI);
      const k = Math.floor(turn / placed.slice) + 1, bare = Math.hypot(dx, dy) < placed.near * 0.6 ? -1 : steps.findIndex((s) => s.k === k && !s.drafts.length);
      say(null, bare);
    });
    svg.addEventListener('keydown', (event) => {
      const now = placed?.dots.findIndex((d) => +event.target.dataset.i === d.i && +event.target.dataset.j === d.j) ?? -1;
      if (now < 0) return;
      const next = { ArrowRight: now + 1, ArrowDown: now + 1, ArrowLeft: now - 1, ArrowUp: now - 1, Home: 0, End: placed.dots.length - 1 }[event.key];
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); say(placed.dots[now]); return; }
      const el = svg.querySelectorAll('.gm-dot')[next];
      if (!el) return;
      event.preventDefault();
      event.target.setAttribute('tabindex', -1);
      el.setAttribute('tabindex', 0);
      el.focus();
      say(placed.dots[next]);
    });
    host.growthWatch?.disconnect();
    if (typeof ResizeObserver === 'function') { host.growthWatch = new ResizeObserver(draw); host.growthWatch.observe(stage); }
    draw();
    // A kept rule is the news, so the newest one is open at first.
    say(placed?.dots.filter((d) => d.kept).pop() || null);
  }

  window.rushGrowthMap = { mount, graphSteps, treeSteps, layout };
})();

// Independent single-rule proposals. Use aggregate development scores only.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai' || document.getElementById('rule-study')) return;
  // Mount after the static baseline. A slower report above this section would
  // move a deep link off screen when its data arrived on a small device.
  const anchor = document.querySelector('#findingsContent > .fx-direct');
  if (!anchor) return;
  const script = new URL(document.currentScript.src);
  const report = new URL('rule-study.json', script);
  const build = script.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const host = document.createElement('section');
  host.id = 'rule-study';
  host.setAttribute('aria-labelledby', 'rule-study-title');
  anchor.after(host);

  const jump = () => {
    if (window.location.hash !== '#rule-study') return;
    window.rushShowView?.('benchmarks');
    host.scrollIntoView({block: 'start'});
  };
  const link = document.createElement('a');
  link.className = 'rs-jump';
  link.href = '#rule-study';
  link.textContent = 'Explore six rule proposals';
  document.querySelector('#findingsContent .section-head')?.append(link);
  window.addEventListener('hashchange', jump);

  const esc = s => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const names = {text: 'Text only', focused: 'Four images', all: 'All selected images'};
  const ordered = arms => Object.keys(names).map(key => arms.find(a => a.key === key));
  const count = (n, cap = Infinity) => Number.isSafeInteger(n) && n >= 0 && n <= cap;
  const money = n => Number.isFinite(n) && n >= 0;
  const usd = n => '$' + n.toFixed(4);
  const mean = n => Number(n.toFixed(2));
  const score = a => count(a?.caught, 100) && count(a?.false_alarms, 100);
  const flips = a => score(a) && count(a.fixed, 200) && count(a.newly_wrong, 200 - a.fixed);
  const triple = (arms, check) => Array.isArray(arms) && arms.length === 3 && ordered(arms).every(a => a && check(a));
  const validDraft = a => a.valid === true && flips(a) && count(a.images) && count(a.correct, a.images)
    && count(a.majority_errors, a.images - a.correct) && money(a.cost_usd) && count(a.attempts) && a.attempts > 0
    && typeof a.summary === 'string' && a.summary.trim() && (a.key !== 'focused' || (a.images === 4 && flips(a.repeat)));
  function validate(d) {
    const validMean = a => a.total === 6 && a.valid === 6 && money(a.recorded_mean) && money(a.images_mean)
      && count(a.attempts) && a.attempts >= 6 && [a.caught, a.false_alarms].every(v => money(v) && v <= 100);
    if (d.schema !== 'rush.rule-study/1' || d.area !== 'Generative_AI' || d.matched !== 6
        || !Array.isArray(d.rows) || d.rows.length !== d.matched || !triple(d.arms, validMean)
        || !d.rows.every(r => count(r.run) && count(r.step) && triple(r.arms, validDraft))
        || new Set(d.rows.map(r => r.run + '-' + r.step)).size !== d.matched
        || !Array.isArray(d.controls) || d.controls.length !== 3 || !d.controls.every(score)
        || typeof d.summary !== 'string' || typeof d.detail !== 'string' || !money(d.cost_usd)
        || !Array.isArray(d.passes) || !d.passes.every(p => typeof p.id === 'string'
          && typeof p.role === 'string' && count(p.completed) && money(p.cost_usd))) throw new Error('Incomplete study');
  }

  // Each class contains 100 images. One catch or false alarm is one percentage point.
  function leaders(points, base) {
    const eligible = points.filter(p => p.caught >= base.caught && p.false_alarms <= base.false_alarms);
    const gains = new Map();
    for (const [name, delta] of [
      ['Recall gain', p => p.caught - base.caught],
      ['FPR drop', p => base.false_alarms - p.false_alarms]
    ]) {
      const high = Math.max(0, ...eligible.map(delta));
      if (!high) continue;
      for (const p of eligible.filter(p => delta(p) === high)) {
        if (!gains.has(p.id)) gains.set(p.id, []);
        gains.get(p.id).push(`${name} of ${high} ${high === 1 ? 'point' : 'points'}`);
      }
    }
    return gains;
  }

  // The dot stays at the measurement even when equal or nearby readings need
  // separate labels. Only the numbered tags move. No arrows link independent drafts.
  function plot(chart, points, limits, selected, gains) {
    const width = Math.max(260, chart.clientWidth || 410), height = Math.min(410, Math.max(310, width * .74));
    const x = RushRateAxes.scale(points.map(p => p.false_alarms / 100), limits.x, width < 420 ? 3 : 5);
    const y = RushRateAxes.scale(points.map(p => p.caught / 100), limits.y, 5);
    const left = 34 + Math.max(...y.labels.map(s => s.length)) * 7, right = width - 27, top = 22, bottom = height - 58;
    const X = n => left + x.fraction(n) * (right - left);
    const Y = n => bottom - y.fraction(n) * (bottom - top);
    const grid = x.ticks.map((n, i) => `<path d="M${X(n)} ${top}V${bottom}"/><text x="${X(n)}" y="${bottom + 22}">${x.labels[i]}</text>`)
      .concat(y.ticks.map((n, i) => `<path d="M${left} ${Y(n)}H${right}"/><text x="${left - 9}" y="${Y(n) + 4}" text-anchor="end">${y.labels[i]}</text>`)).join('');
    const visible = points.filter(p => x.contains(p.false_alarms / 100) && y.contains(p.caught / 100))
      .map(p => ({p, cx: X(p.false_alarms / 100), cy: Y(p.caught / 100)}));
    // Connect measurements in display order, before moving labels apart.
    // Clip the original line when zoomed so off-screen points are never skipped.
    const trail = points.map(p => X(p.false_alarms / 100) + ',' + Y(p.caught / 100)).join(' ');
    const placed = [], lines = [], tags = [];
    for (const {p, cx, cy} of visible) {
      let tx = cx, ty = cy;
      // Search outward in rings for a free place within the plot.
      search: for (let r = 0; r <= 150; r += 18) {
        for (let i = 0; i < 16; i++) {
          const a = i * Math.PI / 8, u = cx + r * Math.cos(a), v = cy + r * Math.sin(a);
          if (u < left + 12 || u > right - 6 || v < top - 4 || v > bottom - 11) continue;
          if (placed.some(t => Math.hypot(t.tx - u, t.ty - v) < 34)) continue;
          if (visible.some(q => q.p !== p && Math.hypot(q.cx - u, q.cy - v) < 19)) continue;
          tx = u; ty = v;
          break search;
        }
      }
      placed.push({tx, ty});
      if (tx !== cx || ty !== cy) lines.push(`<path d="M${cx} ${cy}L${tx} ${ty}"/><circle cx="${cx}" cy="${cy}" r="3"/>`);
      const label = `${p.id ? 'Proposal ' + p.id : 'Starting policy'}, ${p.caught}% recall, ${p.false_alarms}% false positives`;
      const action = p.id ? `role="button" tabindex="0" data-proposal="${p.id}" aria-pressed="${selected === p.id}"` : 'role="img"';
      tags.push(`<g class="rs-mark${!p.id ? ' rs-start' : gains.has(p.id) ? ' rs-best' : ''}" transform="translate(${tx} ${ty})" ${action} aria-label="${label}">
        <title>${label}</title><circle class="rs-halo" r="16"/><circle r="12"/><text y="4.5">${p.id || 'B'}</text></g>`);
    }
    // "Better" points to the top left from the first corner without a mark.
    const corner = [[left + 6, top + 15, 1], [right - 4, bottom - 9, -1], [left + 6, bottom - 9, 1], [right - 4, top + 15, -1]]
      .find(([u, v, side]) => placed.every(t => Math.abs(t.ty - v + 4) > 26 || Math.abs(t.tx - u - side * 28) > 48));
    const better = corner ? `<text class="rs-better" x="${corner[0]}" y="${corner[1]}" text-anchor="${corner[2] > 0 ? 'start' : 'end'}">↖ better</text>` : '';
    const roomy = width >= 380;
    chart.setAttribute('viewBox', `0 0 ${width} ${height}`);
    chart.innerHTML = `<g class="rs-grid" text-anchor="middle">${grid}
      <text x="${(left + right) / 2}" y="${height - 9}">False positive rate (FPR)${roomy ? ' · lower is better' : ''}</text>
      <text transform="translate(15 ${(top + bottom) / 2}) rotate(-90)">Recall · higher is better</text></g>
      <defs><clipPath id="rs-plot-clip"><rect x="${left}" y="${top}" width="${right-left}" height="${bottom-top}"/></clipPath></defs>
      <polyline class="rs-order" clip-path="url(#rs-plot-clip)" aria-hidden="true" points="${trail}"/>
      <g class="rs-lines">${lines.join('')}</g>${better}${tags.join('')}`;
    return points.length - visible.length;
  }

  function imageMix(p) {
    if (!p.images) return 'No images';
    const split = p.images - p.correct - p.majority_errors;
    const errors = `${p.majority_errors} majority ${p.majority_errors === 1 ? 'error' : 'errors'}`;
    const mixed = split ? ` · ${split} split ${split === 1 ? 'vote' : 'votes'} with a correct majority` : '';
    return `${p.images} images · ${errors}${mixed} · ${p.correct} marked correct`;
  }

  function detail(p, controls) {
    const pair = (key, a, i) => `${controls[i][key]} → ${a[key]}`;
    const rows = [
      ['AI caught / 100', pair('caught', p, 0), pair('caught', p.repeat, 1)],
      ['False alarms / 100', pair('false_alarms', p, 0), pair('false_alarms', p.repeat, 1)],
      ['Errors fixed', p.fixed, p.repeat.fixed],
      ['New errors', p.newly_wrong, p.repeat.newly_wrong]
    ];
    return `<h4>Proposal ${p.id} · Run ${p.run}, step ${p.step}</h4>
      <p class="rs-rule">${esc(p.summary)}</p>
      <p>${imageMix(p)}</p>
      <table><caption>Starting policy → proposal</caption>
        <thead><tr><th scope="col">Panel votes</th><th scope="col">First</th><th scope="col">Repeat</th></tr></thead>
        <tbody>${rows.map(([title, a, b]) => `<tr><th scope="row">${title}</th><td>${a}</td><td>${b}</td></tr>`).join('')}</tbody>
      </table>
      <p>First uses unchanged reading 1. Repeat uses reading 2 and the same proposed text.</p>`;
  }

  function arm(a) {
    return `<article class="rs-arm"><h4>${names[a.key]}</h4>
      <dl><dt>AI caught / 100</dt><dd>${mean(a.caught)}</dd>
      <dt>False alarms / 100</dt><dd>${mean(a.false_alarms)}</dd>
      <dt>Writer cost</dt><dd>${usd(a.recorded_mean)}</dd></dl>
      <p>${mean(a.images_mean)} images per draft · ${a.attempts} attempts for 6 drafts</p></article>`;
  }

  function record(r) {
    return `<details><summary>Run ${r.run} · Step ${r.step}</summary>${ordered(r.arms).map(a =>
      `<p><b>${names[a.key]}</b> · ${imageMix(a)} · ${a.attempts} ${a.attempts === 1 ? 'attempt' : 'attempts'} · ${usd(a.cost_usd)}<br>
        ${esc(a.summary)}<br>${a.caught} caught · ${a.false_alarms} false alarms · ${a.fixed} fixed · ${a.newly_wrong} new errors</p>`).join('')}</details>`;
  }

  // Keep this follow-up outside all six-proposal calculations and selection controls.
  function scaledStudy(scaled, points) {
    if (scaled == null) return '';
    const pairs = [1, 2].map(step => [
      points.find(p => p.run === 13 && p.step === step),
      Array.isArray(scaled) && scaled.find(p => p?.run === 13 && p.step === step)
    ]);
    if (scaled.length !== 2 || !pairs.every(([a, b]) => a?.correct === 2 && b?.key === 'scaled'
        && b.images === 8 && b.correct === 2 && validDraft(b) && flips(b.repeat))) {
      return '<p>The eight-image follow-up is incomplete.</p>';
    }
    const card = ([a, b]) => {
      const extra = b.cost_usd - a.cost_usd;
      const charge = extra ? `${usd(Math.abs(extra))} ${extra > 0 ? 'more' : 'less'}` : 'the same amount';
      const rows = [
        ['Majority errors', a.majority_errors, b.majority_errors],
        ['Split, correct majority', 2 - a.majority_errors, 6 - b.majority_errors],
        ['First catches', a.caught, b.caught],
        ['First false alarms', a.false_alarms, b.false_alarms],
        ['Repeat catches', a.repeat.caught, b.repeat.caught],
        ['Repeat false alarms', a.repeat.false_alarms, b.repeat.false_alarms],
        ['Writer cost', usd(a.cost_usd), usd(b.cost_usd)]
      ];
      return `<article><h5>Run ${b.run} · Step ${b.step}</h5>
        <p><b>Four images</b> · ${esc(a.summary)}</p>
        <p><b>Eight images</b> · ${esc(b.summary)}</p>
        <table aria-label="Run ${b.run}, step ${b.step} · Four versus eight images">
          <thead><tr><th scope="col">Per draft</th><th scope="col">4 images</th><th scope="col">8 images</th></tr></thead>
          <tbody>${rows.map(([name, x, y]) => `<tr><th scope="row">${name}</th><td>${x}</td><td>${y}</td></tr>`).join('')}</tbody>
        </table><p>Writing with eight images cost ${charge}.</p></article>`;
    };
    return `<section class="rs-scaled" aria-labelledby="rs-scaled-title">
      <h4 id="rs-scaled-title">Exploratory follow-up · Four or eight images?</h4>
      <p>For two 40-image training batches, the writer drafted fresh rules with six difficult cases and two marked correct.
        This small follow-up is separate from the chart and three-group averages above.</p>
      <p>Each difficult case had either a wrong majority or a split vote with a correct majority.
        Each reading counts catches per 100 AI images and false alarms per 100 real photos.</p>
      <div>${pairs.map(card).join('')}</div></section>`;
  }

  const axes = `<details class="rs-scale">
    <summary>Axis limits · <span data-mode>Auto</span></summary>
    <form>
      ${[['x', 'FPR'], ['y', 'Recall']].map(([axis, name]) => `<div><b>${name} (%)</b>
        ${['min', 'max'].map(side => `<input inputmode="decimal" placeholder="${side}" name="${axis + side}"
          aria-label="${name} ${side} in percent">`).join('')}</div>`).join('')}
      <button type="submit">Apply</button><button type="reset">Reset both</button>
      <p role="alert"></p>
    </form></details>`;

  function render(d) {
    validate(d);
    const base = {...d.controls[0], id: 0};
    const points = d.rows.map((r, i) => ({...ordered(r.arms)[1], run: r.run, step: r.step, id: i + 1}));
    const gains = leaders(points, base);
    let selected = gains.keys().next().value || 1;
    const picks = points.map(p => `<button type="button" class="rs-pick" data-proposal="${p.id}"
      aria-label="Proposal ${p.id}, run ${p.run}, step ${p.step}">${p.id}</button>`).join('');
    const highlight = [...gains].map(([id, labels]) => `<button type="button" data-proposal="${id}">
      <b>${id} · ${labels.join(' · ')}</b> ${esc(points[id - 1].summary)}</button>`).join('');
    const checks = d.controls.map((p, i) => `<span>${i + 1} · ${p.caught} caught · ${p.false_alarms} false alarms</span>`).join('');
    const changes = d.control_changes;
    const noise = changes?.length === 3 && changes.every(n => count(n, 200))
      ? ` Pairwise comparisons of the unchanged readings differed on ${changes[0]}, ${changes[1]} and ${changes[2]} of 200 decisions.` : '';
    const arms = ordered(d.arms);
    host.innerHTML = `<div class="rs-meta">GenAI · Development validation
        <a href="${esc(report.href)}" download>Download results (JSON)</a></div>
      <h3 id="rule-study-title">What changed with one rule at a time?</h3>
      <p class="rs-lead">${esc(d.summary)}</p>
      <p>Each proposal changed one passage of the same starting policy. The three judges reviewed 100 AI images and 100 real photos. The panel used a majority vote.</p>
      <div class="rs-body">
        <div>
          <h4>Four images per draft · First reading</h4>
          <p>B marks the starting policy. The dashed line follows proposal order. Each edit started from B. Select a number to see the rule and its repeat. The top left is best.</p>
          ${axes}
          <svg class="rs-chart" role="group" aria-label="Six proposals against the starting policy, recall against false positive rate"></svg>
          <p class="rs-outside" role="status"></p>
          <div class="rs-picks" role="group" aria-label="Select a proposal">${picks}</div>
        </div>
        <div class="rs-detail" aria-live="polite"></div>
      </div>
      <div class="rs-highlights">${highlight ? `<p>Largest first-reading gains without worsening the other rate, in percentage points</p>${highlight}`
        : '<p>No proposal improved one rate without worsening the other on the first reading.</p>'}</div>
      <h4>How much did the unchanged policy vary?</h4>
      <div class="rs-checks">${checks}</div>
      <p>The same judges read the same images three times.${noise} A small change can occur even when the rule stays the same.</p>
      <h4>What did the writer see?</h4>
      <p>These are first-reading averages across six matched training batches. Writer cost per draft includes retries and cache charges. Judging costs are separate.</p>
      <div class="rs-arms">${arms.map(arm).join('')}</div>
      <p>${esc(d.detail)}</p>
      ${scaledStudy(d.scaled, points)}
      <details><summary>Review the 18 drafts by training batch</summary>${d.rows.map(record).join('')}</details>
      <details><summary>Run IDs and total cost · ${usd(d.cost_usd)}</summary>
        ${money(d.writer_usd) && money(d.judges_usd) ? `<p>Writing · ${usd(d.writer_usd)}. Judging and controls · ${usd(d.judges_usd)}.</p>` : ''}
        <ul>${d.passes.map(p => `<li>${esc(p.role)} · ${usd(p.cost_usd)}<br>${p.completed} votes · <code>${esc(p.id)}</code></li>`).join('')}</ul>
      </details>`;
    const select = id => {
      selected = id;
      host.querySelectorAll('[data-proposal]').forEach(el => el.setAttribute('aria-pressed', String(+el.dataset.proposal === id)));
      host.querySelector('.rs-detail').innerHTML = detail(points[id - 1], d.controls);
    };
    const chart = host.querySelector('.rs-chart');
    let limits = {};
    const draw = () => {
      const outside = plot(chart, [base, ...points], limits, selected, gains);
      host.querySelector('.rs-outside').textContent = outside ? `${outside} outside the displayed range. Reset both axes to see every point.` : '';
    };
    host.addEventListener('click', e => {
      const pick = e.target.closest('[data-proposal]');
      if (pick) select(+pick.dataset.proposal);
    });
    chart.addEventListener('keydown', e => {
      if (e.target.dataset.proposal && ['Enter', ' '].includes(e.key)) {
        e.preventDefault();
        select(+e.target.dataset.proposal);
      }
    });
    const form = host.querySelector('.rs-scale form');
    const error = form.querySelector('[role="alert"]');
    const apply = next => {
      limits = next;
      error.textContent = '';
      host.querySelector('[data-mode]').textContent = limits.x || limits.y ? 'Manual' : 'Auto';
      draw();
    };
    form.addEventListener('submit', e => {
      e.preventDefault();
      try {
        const axis = id => RushRateAxes.parse(form.elements[id + 'min'].value, form.elements[id + 'max'].value);
        apply({x: axis('x'), y: axis('y')});
      } catch (err) { error.textContent = err.message; }
    });
    form.addEventListener('reset', () => apply({}));
    select(selected);
    draw();
    if ('ResizeObserver' in window) {
      let width = chart.clientWidth;
      new ResizeObserver(() => {
        if (chart.clientWidth && chart.clientWidth !== width) { width = chart.clientWidth; draw(); }
      }).observe(chart);
    }
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error('Missing report');
    return response.json();
  }).then(render).catch(() => {
    host.innerHTML = '<h3 id="rule-study-title">One rule at a time</h3><p>The GenAI results are unavailable.</p>';
  }).then(() => {
    host.dataset.ready = 'true';
    window.dispatchEvent(new Event('rush:rule-study-ready'));
    jump();
  });
})();

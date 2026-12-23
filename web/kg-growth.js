// GenAI development run. Only aggregate scores and reviewed rule summaries appear here.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai' || document.getElementById('kg-growth')) return;
  const above = document.getElementById('rule-study');
  if (!above) return;
  const script = new URL(document.currentScript.src);
  const report = new URL('kg-growth.json', script);
  const build = script.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const host = document.createElement('section');
  host.id = 'kg-growth';
  host.setAttribute('aria-labelledby', 'growth-title');
  above.after(host);
  const link = document.createElement('a');
  link.href = '#kg-growth';
  link.className = 'growth-jump';
  link.textContent = 'Follow five graph steps';
  document.querySelector('#findingsContent .section-head')?.append(link);

  // Either report can arrive first. Only scroll for a direct link, after the
  // chart above has its final width in the visible Findings view.
  let loaded = false;
  function jump() {
    if (!loaded || above.dataset.ready !== 'true') return;
    if (host.dataset.ready !== 'true') {
      host.dataset.ready = 'true';
      window.dispatchEvent(new Event('rush:kg-growth-ready'));
    }
    if (window.location.hash !== '#kg-growth') return;
    window.rushShowView?.('benchmarks');
    const align = () => {
      if (window.location.hash === '#kg-growth') host.scrollIntoView({block: 'start'});
    };
    if (window.requestAnimationFrame) window.requestAnimationFrame(() => window.requestAnimationFrame(align));
    else align();
  }
  window.addEventListener('hashchange', jump);
  window.addEventListener('rush:rule-study-ready', jump, {once: true});

  const esc = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const usd = n => '$' + n.toFixed(4);
  const readers = [
    ['openai/gpt-6-luna-low', 'GPT-6 Luna (low)'],
    ['google/gemini-3.1-flash-lite', 'Gemini 3.1 Flash-Lite'],
    ['anthropic/claude-haiku-5-5-low', 'Claude Haiku 5.5 (low)']
  ];
  const metrics = [
    ['caught', 'Recall', 'higher is better'],
    ['false_alarms', 'False positive rate', 'lower is better']
  ];
  const get = (rows, id = 'panel') => rows?.find(r => r.model === id);
  const first = s => s.first_reading?.length ? s.first_reading : s.rows;
  const integer = n => Number.isSafeInteger(n) && n >= 0;
  const cost = n => Number.isFinite(n) && n >= 0;
  const text = s => typeof s === 'string' && !!s.trim();
  const scores = rows => Array.isArray(rows) && get(rows) && rows.every(r =>
    (r.unanswered == null || integer(r.unanswered)) && metrics.every(([key]) => integer(r[key]) && r[key] <= 100));
  const same = (a, b) => metrics.every(([key]) => a[key] === b[key]);
  const passes = list => Array.isArray(list) && list.every(p => text(p.run_id)
    && text(p.role) && integer(p.iteration) && integer(p.images) && cost(p.cost_usd));
  const validStep = (s, i) => s.iteration === i + 1 && typeof s.kept === 'boolean' && text(s.version)
    && text(s.reason) && integer(s.attempts) && cost(s.cost_usd)
    && integer(s.anchors?.errors) && integer(s.anchors?.correct)
    && (s.feedback_steps == null || integer(s.feedback_steps))
    && (s.rechecked == null || integer(s.rechecked))
    && Array.isArray(s.rules) && s.rules.length <= 1 && s.rules.every(text)
    && (s.invalid_attempts == null || (integer(s.invalid_attempts) && s.invalid_attempts <= s.attempts))
    && (!s.screens || s.screens.every(a => text(a.rule) && typeof a.passed === 'boolean'
      && [a.attempt, a.fixed, a.newly_wrong, a.nodes, a.edges].every(integer)))
    && (!s.training || (integer(s.training.fixed) && integer(s.training.newly_wrong)))
    && ((!s.kept && !s.rows?.length && !s.first_reading?.length)
      || (scores(s.rows) && scores(first(s)) && scores(s.baseline) && scores(s.initial_baseline)
        && integer(s.fixed) && integer(s.newly_wrong) && integer(s.initial_fixed) && integer(s.initial_wrong)));

  // Carry the first full reading forward until an edit is kept. Paired gate
  // rechecks are shown separately and never replace an original measurement.
  function trajectory(d) {
    if (d.schema !== 'rush.kg-growth/1' || d.area !== 'Generative_AI'
        || !text(d.experiment_id) || !integer(d.run_number) || !text(d.summary)
        || ![d.start_nodes, d.start_edges, d.final_nodes, d.final_edges, d.train_batch].every(integer)
        || !cost(d.cost_usd) || !cost(d.drafter_cost_usd) || !scores(d.start) || !scores(d.final)
        || !Array.isArray(d.steps) || d.steps.length !== 5 || !d.steps.every(validStep)
        || !passes(d.passes) || !d.passes.length) {
      throw new Error('Incomplete comparison');
    }
    let prior = {nodes: d.start_nodes, edges: d.start_edges};
    let retained = get(d.start);
    const series = [{retained}];
    for (const step of d.steps) {
      const proposed = get(first(step));
      if (step.kept) retained = proposed;
      series.push({retained, proposed, prior});
      if (step.kept) prior = {nodes: step.candidate_nodes, edges: step.candidate_edges};
    }
    if (!same(retained, get(d.final)) || d.final_version !== d.steps.at(-1).version) {
      throw new Error('The final policy does not match the retained steps');
    }
    return series;
  }

  function judgeTable(before, after) {
    const rows = readers.map(([id, name]) => {
      const a = get(before, id), b = get(after, id);
      if (!a || !b) return '';
      const missing = a.unanswered || b.unanswered ? ` · Unanswered ${a.unanswered || 0} → ${b.unanswered || 0}` : '';
      return `<li><b>${name}</b><div><span>Recall ${a.caught}% → ${b.caught}%</span>
        <span>FPR ${a.false_alarms}% → ${b.false_alarms}%${missing}</span></div></li>`;
    }).join('');
    return `<ul class="growth-readers">${rows}</ul>`;
  }

  function validation(step) {
    if (!step.rows?.length) return '<p>This proposal has no validation score.</p>';
    const line = (name, before, after, fixed, wrong) => {
      const pair = key => `<td>${get(before)[key]}% → ${get(after)[key]}%</td>`;
      return `<tr><th scope="row">${name}</th>${pair('caught')}${pair('false_alarms')}<td>${fixed} / ${wrong}</td></tr>`;
    };
    const again = step.rechecked > 0;
    return `<table><caption>Validation · Current policy → proposal</caption>
      <thead><tr><th scope="col">Reading</th><th scope="col">Recall</th><th scope="col">FPR</th><th scope="col">Fixed / new</th></tr></thead>
      <tbody>${line('First', step.initial_baseline, first(step), step.initial_fixed, step.initial_wrong)}
        ${again ? line('Recheck', step.baseline, step.rows, step.fixed, step.newly_wrong) : ''}</tbody></table>
      ${again ? `<p>Judges rechecked ${step.rechecked} changed ${step.rechecked === 1 ? 'case' : 'cases'} under both policies twice in the original image groups.</p>` : ''}
      <details><summary>Each judge · Current → proposed</summary>
        ${again ? '<b>First reading</b>' : ''}${judgeTable(step.initial_baseline, first(step))}
        ${again ? `<b>After rechecks</b>${judgeTable(step.baseline, step.rows)}` : ''}
      </details>`;
  }

  function ruleLocation(s) {
    if (!s?.node) return '';
    return s.parent
      ? `<div class="growth-branch"><b>Added a rule under</b>
          <div>${esc(s.parent)}</div><div>${esc(s.node)}</div></div>`
      : `<p class="growth-edit"><b>Revised rule</b> · ${esc(s.node)}</p>`;
  }

  function screens(step, prior) {
    if (!step.screens?.length) return '';
    return `<details><summary>Training checks · ${step.screens.length}</summary>
      <ul>${step.screens.map(s => `<li><b>Attempt ${s.attempt} · ${s.passed ? 'Passed' : 'Stopped'}</b>
        ${ruleLocation(s)}<p>${esc(s.rule)}</p><p>${s.fixed} fixed · ${s.newly_wrong} new errors</p>
        <p>${prior.nodes} → ${s.nodes} nodes · ${prior.edges} → ${s.edges} links</p></li>`).join('')}</ul></details>`;
  }

  function detail(step, size, prior) {
    const t = step.training, retries = Math.max(0, step.attempts - 1);
    const status = step.kept ? 'Kept' : step.rows?.length ? 'Declined' : 'Stopped before validation';
    const exampleMix = integer(step.anchors.panel_errors)
      ? `${step.anchors.panel_errors} panel ${step.anchors.panel_errors === 1 ? 'mistake' : 'mistakes'} · ${step.anchors.minority_errors} with one judge wrong · ${step.anchors.correct} all correct`
      : `${step.anchors.errors} errors or splits · ${step.anchors.correct} correct`;
    const feedback = step.feedback_steps > 0 ? ` · Feedback from ${step.feedback_steps} earlier ${step.feedback_steps === 1 ? 'step' : 'steps'}` : '';
    return `<h4>Step ${step.iteration} · ${status}</h4>
      ${step.rules.length ? `<p class="growth-rule">${t && integer(t.attempt) && step.attempts > 1 ? `Draft ${t.attempt} · ` : ''}${esc(step.rules[0])}</p>` : ''}
      <p>${esc(step.reason)}</p>
      <dl>
        <dt>Images</dt><dd>${exampleMix}${feedback}</dd>
        <dt>Drafting</dt><dd>${step.attempts} ${step.attempts === 1 ? 'attempt' : 'attempts'} · ${retries} ${retries === 1 ? 'retry' : 'retries'}
          ${step.invalid_attempts ? ` · ${step.invalid_attempts} failed structural checks` : ''}</dd>
        <dt>Training</dt><dd>${t ? `${t.fixed} fixed · ${t.newly_wrong} new on ${size} images` : 'No training score'}</dd>
        ${integer(step.candidate_nodes) && integer(step.candidate_edges)
          ? `<dt>Proposed</dt><dd>${prior.nodes} → ${step.candidate_nodes} nodes · ${prior.edges} → ${step.candidate_edges} links</dd>` : ''}
        <dt>In use</dt><dd>${step.kept ? 'This edit too' : 'The rules from before'}</dd>
      </dl>${screens(step, prior)}${validation(step)}<p>Step cost · ${usd(step.cost_usd)} estimated</p>`;
  }

  function plot(svg, series, metric, limits, active, mode) {
    const width = Math.max(250, svg.clientWidth || 415), height = width < 420 ? 134 : 159;
    const values = series.flatMap(({retained, proposed}) => proposed
      ? [retained[metric] / 100, proposed[metric] / 100] : [retained[metric] / 100]);
    const scale = RushRateAxes.scale(values, limits, 3);
    const left = 14 + 8 * Math.max(...scale.labels.map(s => s.length));
    const top = 13, bottom = height - 29;
    const gap = (width - left - 20) / (series.length - 1);
    const x = i => left + i * gap;
    const y = rate => bottom - scale.fraction(rate) * (bottom - top);
    const pos = (score, i) => `${x(i)},${y(score[metric] / 100)}`;
    const grid = scale.ticks.map((rate, i) =>
      `<path d="M${left} ${y(rate)}H${width - 12}"/><text x="${left - 10}" y="${y(rate) + 4}" text-anchor="end">${scale.labels[i]}</text>`);
    const marks = series.map(({retained, proposed}, i) => {
      const candidate = proposed && scale.contains(proposed[metric] / 100);
      const visible = scale.contains(retained[metric] / 100);
      const label = mode === 'replay' ? `Replay ${i || 'start'} · ${retained[metric]}%`
        : i ? `Step ${i} · Retained ${retained[metric]}% · ${proposed ? `Proposed ${proposed[metric]}%` : 'No validation score for the proposal'}`
        : `Start · ${retained[metric]}%`;
      const action = i ? `role="button" data-step="${i}" aria-pressed="${i === active}" tabindex="0"` : 'role="img"';
      return `<g class="growth-column" ${action} aria-label="${label}">
        <rect x="${x(i) - gap / 2}" y="0" width="${gap}" height="${height}"/>
        ${candidate ? `<circle class="growth-proposal" r="8" transform="translate(${pos(proposed, i)})"/>` : ''}
        ${visible ? `<circle class="growth-dot" r="4" transform="translate(${pos(retained, i)})"/>` : ''}
        <text x="${x(i)}" y="${height - 6}">${i || 'Start'}</text>
      </g>`;
    });
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.innerHTML = `<defs><clipPath id="${mode}-${metric}-area"><rect x="${left}" y="${top - 1}" width="${x(series.length - 1) - left}" height="${bottom - top + 2}"/></clipPath></defs>
      <g class="growth-grid">${grid.join('')}</g>
      <polyline class="growth-retained" clip-path="url(#${mode}-${metric}-area)"
        points="${series.map((s, i) => pos(s.retained, i)).join(' ')}"/>
      ${marks.join('')}`;
    return values.some(n => !scale.contains(n));
  }

  const limitsForm = `<details class="growth-scale"><summary>Axis limits · <span data-mode>Auto</span></summary>
    <form>${metrics.map(([key, name]) => `<div><b>${key === 'caught' ? 'Recall' : 'FPR'} (%)</b>
      ${['min', 'max'].map(side => `<input name="${key}${side}" aria-label="${name} ${side} in percent" inputmode="decimal" placeholder="${side}">`).join('')}</div>`).join('')}
      <button type="submit">Apply</button><button type="reset">Reset both</button>
      <p role="alert"></p></form></details>`;

  function record(d, replay = false) {
    return `<details class="growth-record"><summary>${replay ? 'Replay record' : 'Run record'} · ${d.passes.length} judging passes · ${usd(d.cost_usd)} estimated</summary>
      ${replay ? '' : `<p>Run <code>${esc(d.experiment_id)}</code></p>
      <p>Drafting cost ${usd(d.drafter_cost_usd)}. Each judging pass below has its own ID and estimated cost.</p>`}
      <ul>${d.passes.map(p => `<li>${p.iteration ? `Step ${p.iteration} · ` : ''}${esc(p.role)} · ${p.images} images · ${usd(p.cost_usd)}
        <br><code>${esc(p.run_id)}</code></li>`).join('')}</ul></details>`;
  }

  function layout(mode, series, steps) {
    const replay = mode === 'replay';
    const missing = steps.filter(s => replay ? !s.applied : !get(first(s))).map(s => s.iteration);
    const explain = replay
      ? 'Each point adds one proposed change. See the repeated readings below.'
      : 'Circles show proposals before rechecks. The dashed line stays level when the panel declines an edit.';
    return `<div class="growth-layout" data-branch="${mode}">
      <div>
        <h4>${replay ? 'Replay' : 'Panel majority'} · First reading<br>Start → ${replay ? 'combined edits' : 'final policy'}</h4>
        <div class="growth-key"><span>${replay ? 'Combined policy' : 'Retained policy'}</span>
          ${series.some(s => s.proposed) ? '<span>Proposed edit</span>' : ''}</div>
        ${metrics.map(([key, name, direction]) => `<div class="growth-rate"><span>${name}<small>${direction}</small></span>
          <b>${series[0].retained[key]}% → ${series.at(-1).retained[key]}%</b></div>
          <svg class="${mode}-chart" data-rate="${key}" role="group" aria-label="${name} by step, ${direction}"></svg>`).join('')}
        ${limitsForm}<p class="growth-outside" role="status"></p><p>${explain}</p>
        ${missing.length ? `<p>${missing.length === 1 ? 'Step' : 'Steps'} ${missing.join(', ')} · ${replay ? 'Skipped in the replay.' : 'No proposal score to plot.'}</p>` : ''}
      </div>
      <div>
        <h4>${replay ? 'Inspect a replay step' : 'Inspect a step'}</h4>
        <div class="growth-picks" role="group" aria-label="${replay ? 'Replay step' : 'Iteration'}">
          ${steps.map(s => `<button type="button" class="${mode}-pick" data-step="${s.iteration}"
            aria-label="${replay ? 'Replay step' : 'Step'} ${s.iteration}">${s.iteration}</button>`).join('')}
        </div>
        <div class="${mode}-detail" aria-live="polite"></div>
      </div>
    </div>`;
  }

  function replayScores(d) {
    const r = d.replay;
    if (!r || !text(r.summary) || !cost(r.cost_usd) || !passes(r.passes) || r.steps?.length !== 5
        || !r.steps.every((s, i) => s.iteration === i + 1 && typeof s.applied === 'boolean'
          && typeof s.rule === 'string' && scores(s.rows) && integer(s.nodes) && integer(s.edges))
        || !r.checks?.length || !r.checks.every(c => scores(c.start) && scores(c.final)
          && integer(c.fixed) && integer(c.newly_wrong))) return null;
    const series = [{retained: get(d.start), nodes: d.start_nodes, edges: d.start_edges}];
    for (const step of r.steps) {
      const retained = get(step.rows);
      if (!step.applied && !same(retained, series.at(-1).retained)) return null;
      series.push({retained, nodes: step.nodes, edges: step.edges});
    }
    return series;
  }

  function replayStep(step, prior, source) {
    const current = get(step.rows);
    const skipped = step.skip_reason || (source.training
      ? 'The edit overlapped an earlier change or failed structural checks when combined.'
      : 'No draft passed structural checks.');
    const pair = key => `${prior.retained[key]}% → ${current[key]}%`;
    return `<h4>Step ${step.iteration} · ${step.applied ? 'Applied in replay' : 'Skipped in replay'}</h4>
      ${step.applied ? ruleLocation(source.screens?.find(s => s.attempt === step.source_attempt)) : ''}
      ${step.rule ? `<p class="growth-rule">${integer(step.source_attempt) ? 'Draft ' + step.source_attempt + ' · ' : ''}${esc(step.rule)}</p>` : ''}
      ${!step.applied ? `<p>${esc(skipped)} The previous policy and score carry forward.</p>` : ''}
      <dl><dt>Recall</dt><dd>${pair('caught')}</dd><dt>FPR</dt><dd>${pair('false_alarms')}</dd>
        <dt>Nodes</dt><dd>${prior.nodes} → ${step.nodes}</dd><dt>Links</dt><dd>${prior.edges} → ${step.edges}</dd></dl>`;
  }

  function replaySection(r, series) {
    return `<section class="growth-replay" aria-labelledby="growth-replay-title">
      <div class="growth-meta">Separate experiment · No policy changes adopted</div>
      <h3 id="growth-replay-title">What if we kept the proposed rules?</h3>
      <p class="growth-lead">${esc(r.summary)}</p>
      <p>We combined the first structurally valid proposal from each batch in order, including rejected edits.
        This replay started with the same policy and validation score. The writer did not see the combined policy.</p>
      ${layout('replay', series, r.steps)}
      <h4>Did the result hold up?</h4>
      <p>Each reading compares the starting policy with the combined edits on the same 200 validation images.
        Reading 1 reuses the original starting score. Readings 2 and 3 scored both policies again.</p>
      <table><caption>Starting policy → combined edits</caption>
        <thead><tr><th scope="col">Reading</th><th scope="col">Recall</th><th scope="col">FPR</th><th scope="col">Fixed / new</th></tr></thead>
        <tbody>${r.checks.map((c, i) => `<tr><th scope="row">${i + 1}</th>
          ${metrics.map(([key]) => `<td>${get(c.start)[key]}% → ${get(c.final)[key]}%</td>`).join('')}
          <td>${c.fixed} / ${c.newly_wrong}</td></tr>`).join('')}</tbody>
      </table>
      ${r.majority ? `<p><b>Majority across repeats</b> · Recall ${r.majority.before.caught}% → ${r.majority.after.caught}%.
        FPR ${r.majority.before.false_alarms}% → ${r.majority.after.false_alarms}%.
        Each judge votes across three readings per image, then the panel votes.</p>` : ''}
      <details><summary>Each judge · All paired readings</summary>
        ${r.checks.map((c, i) => `<b>Reading ${i + 1}</b>${judgeTable(c.start, c.final)}`).join('')}
      </details>${record(r, true)}
    </section>`;
  }

  function render(d) {
    const series = trajectory(d);
    const kept = d.steps.filter(s => s.kept);
    const selected = kept.at(-1) || d.steps.find(s => get(first(s))) || d.steps[0];
    const replay = replayScores(d);
    const mix = d.steps.every(s => integer(s.anchors.panel_errors) && integer(s.anchors.minority_errors));
    const total = key => d.steps.reduce((sum, s) => sum + s.anchors[key], 0);
    host.innerHTML = `<div class="growth-meta">GenAI · Run ${d.run_number} · Development validation
      <a href="${esc(report.href)}" download>Download results (JSON)</a></div>
      <h3 id="growth-title">Did five steps improve the knowledge graph?</h3>
      <p class="growth-lead">${esc(d.summary)}</p>
      <div class="growth-stats"><b>${kept.length} of 5 edits kept</b><span>on top of rules from an AI draft</span>
        <span>${d.start_nodes} → ${d.final_nodes} nodes</span><span>${d.start_edges} → ${d.final_edges} links</span></div>
      <p>Each step used ${d.train_batch} new training images. ${mix ? `Across all five steps the writer saw ${total('panel_errors')} panel mistakes,
        ${total('minority_errors')} cases with one judge wrong and ${total('correct')} examples all judges got right.` : ''} Only drafts that improved training decisions went to validation.</p>
      <p>Three judges reviewed 100 AI images and 100 real photos in batches of 10. The benchmark stayed closed.
        ${!kept.length ? 'The final policy is unchanged, so it uses the starting score without a second reading.' : ''}</p>
      ${replay ? '<p><button type="button" class="growth-go">See all five edits combined ↓</button></p>' : ''}
      ${layout('growth', series, d.steps)}
      <details><summary>Each judge · Start → final policy</summary>${judgeTable(d.start, d.final)}</details>
      ${record(d)}
      ${replay ? replaySection(d.replay, replay) : ''}`;
    connect('growth', series, selected.iteration, i => detail(d.steps[i - 1], d.train_batch, series[i].prior));
    host.querySelector('.growth-go')?.addEventListener('click', () => host.querySelector('.growth-replay').scrollIntoView({block:'start'}));
    if (replay) connect('replay', replay, 5, i => replayStep(d.replay.steps[i - 1], replay[i - 1], d.steps[i - 1]));
  }

  function connect(mode, series, active, describe) {
    const root = host.querySelector(`[data-branch="${mode}"]`);
    const charts = [...root.querySelectorAll('svg[data-rate]')];
    let limits = {};
    function draw() {
      let outside = false;
      for (const svg of charts) {
        const key = svg.dataset.rate;
        if (plot(svg, series, key, limits[key], active, mode)) outside = true;
      }
      root.querySelector('.growth-outside').textContent = outside ? 'Some scores are outside the displayed range. Reset both axes to see all scores.' : '';
    }
    function select(pick) {
      if (!pick) return;
      active = Number(pick.dataset.step);
      for (const button of root.querySelectorAll('[data-step]')) {
        button.setAttribute('aria-pressed', String(Number(button.dataset.step) === active));
      }
      root.querySelector(`.${mode}-detail`).innerHTML = describe(active);
    }
    draw();
    select(root.querySelector(`.${mode}-pick[data-step="${active}"]`));
    root.addEventListener('click', e => select(e.target.closest('[data-step]')));
    for (const svg of charts) {
      svg.addEventListener('keydown', e => {
        if (e.target.dataset.step && (e.key === 'Enter' || e.key === ' ')) {
          e.preventDefault();
          select(e.target);
        }
      });
    }
    const form = root.querySelector('.growth-scale form');
    const message = form.querySelector('[role="alert"]');
    function scale(next) {
      limits = next;
      root.querySelector('[data-mode]').textContent = Object.values(limits).some(Boolean) ? 'Manual' : 'Auto';
      message.textContent = '';
      draw();
    }
    form.addEventListener('submit', e => {
      e.preventDefault();
      try {
        const parse = key => RushRateAxes.parse(form.elements[key + 'min'].value, form.elements[key + 'max'].value);
        scale({caught: parse('caught'), false_alarms: parse('false_alarms')});
      } catch (err) {
        message.textContent = err.message;
      }
    });
    form.addEventListener('reset', () => scale({}));
    if ('ResizeObserver' in window) {
      let width = charts[0].clientWidth;
      new ResizeObserver(() => {
        const next = charts[0].clientWidth;
        if (next && next !== width) { width = next; draw(); }
      }).observe(charts[0]);
    }
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error('Missing comparison');
    return response.json();
  }).then(render).catch(() => {
    host.innerHTML = '<h3 id="growth-title">Knowledge graph training</h3><p>The five-step comparison is unavailable.</p>';
  }).then(() => { loaded = true; jump(); });
})();

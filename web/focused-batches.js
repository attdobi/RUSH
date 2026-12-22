// Read-only comparison of GenAI training batches, using public aggregates only.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai' || document.getElementById('focused-batches')) return;
  const above = document.getElementById('kg-growth');
  if (!above) return;
  const script = new URL(document.currentScript.src);
  const report = new URL('focused-batches.json', script);
  const build = script.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const host = document.createElement('section');
  host.id = 'focused-batches';
  host.setAttribute('aria-labelledby', 'fb-title');
  above.after(host);
  const link = document.createElement('a');
  link.className = 'fb-jump';
  link.href = '#focused-batches';
  link.textContent = 'Compare training batches';
  document.querySelector('#findingsContent .section-head')?.append(link);

  // The comparison and the previous report can load in either order.
  let ready = false;
  function jump() {
    if (!ready || above.dataset.ready !== 'true' || window.location.hash !== link.hash) return;
    window.rushShowView?.('findings');
    const align = () => {
      if (window.location.hash === link.hash) host.scrollIntoView({block: 'start'});
    };
    if (window.requestAnimationFrame) window.requestAnimationFrame(() => window.requestAnimationFrame(align));
    else align();
  }
  window.addEventListener('hashchange', jump);
  window.addEventListener('rush:kg-growth-ready', jump, {once: true});

  const esc = v => String(v).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const count = v => Number.isSafeInteger(v) && v >= 0;
  const cost = v => Number.isFinite(v) && v >= 0;
  const text = v => typeof v === 'string' && v.trim().length > 0;
  const usd = n => '$' + n.toFixed(4);
  const metrics = [
    ['caught', 'Recall', 'higher is better'],
    ['false_alarms', 'False positive rate', 'lower is better']
  ];
  const judges = [
    ['openai/gpt-6-luna-low', 'GPT-6 Luna (low)'],
    ['google/gemini-3.1-flash-lite', 'Gemini 3.1 Flash-Lite'],
    ['anthropic/claude-haiku-5-5-low', 'Claude Haiku 5.5 (low)']
  ];
  const get = (scores, id = 'panel') => scores?.find(r => r.model === id);
  const rates = (before, after) => metrics.map(([key], i) =>
    `<span>${i ? 'FPR' : 'Recall'} <b>${before[key]}% → ${after[key]}%</b></span>`).join('');
  const judgeList = (before, after) => `<ul class="fb-judges">${judges.map(([id, label]) =>
    `<li><b>${label}</b><div class="fb-rates">${rates(get(before, id), get(after, id))}</div></li>`
  ).join('')}</ul>`;

  // A smaller filled marker sits inside a larger hollow marker on tied scores.
  // Opposite dash phases keep both trajectories visible when lines coincide.
  function plot(svg, series, limits, active) {
    const key = svg.dataset.rate;
    const width = Math.max(svg.clientWidth || 390, 242), height = width < 390 ? 134 : 164;
    const scale = RushRateAxes.scale(series.flat(), limits, 3);
    const left = 14 + 8 * Math.max(...scale.labels.map(label => label.length));
    const top = 12, bottom = height - 28, gap = (width - left - 17) / 5;
    const x = i => left + i * gap;
    const y = value => bottom - scale.fraction(value) * (bottom - top);
    const clip = 'fb-area-' + key;
    const grid = scale.ticks.map((value, i) =>
      `<path d="M${left} ${y(value)}H${width - 10}"/><text text-anchor="end" x="${left - 8}" y="${y(value) + 4}">${scale.labels[i]}</text>`);
    const lines = series.map((points, j) => `<polyline class="fb-line fb-${j}" clip-path="url(#${clip})"
      points="${points.map((p, i) => x(i) + ',' + y(p)).join(' ')}"/>`);
    const columns = series[0].map((a, i) => {
      const b = series[1][i];
      const role = i ? `role="button" tabindex="0" data-step="${i}" aria-pressed="${active === i}"` : 'role="img"';
      const label = `${i ? 'Step ' + i : 'Start'} · Mixed ${RushRateAxes.percent(a)}% · Focused ${RushRateAxes.percent(b)}%`;
      return `<g class="fb-column" ${role} aria-label="${label}">
        <rect x="${x(i) - gap / 2}" width="${gap}" height="${height}"/>
        ${scale.contains(a) ? `<circle class="fb-0" cx="${x(i)}" cy="${y(a)}" r="7"/>` : ''}
        ${scale.contains(b) ? `<path class="fb-1" d="M${x(i)} ${y(b) - 4.5}l4.5 4.5 -4.5 4.5 -4.5 -4.5Z"/>` : ''}
        <text text-anchor="middle" x="${x(i)}" y="${height - 6}">${i || 'Start'}</text></g>`;
    });
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.innerHTML = `<defs><clipPath id="${clip}"><rect x="${left}" y="${top - 1}" width="${5 * gap}" height="${bottom - top + 2}"/></clipPath></defs>
      <g class="fb-grid">${grid.join('')}</g>${lines.join('')}${columns.join('')}`;
    return series.flat().some(value => !scale.contains(value));
  }

  const charts = `<div class="fb-plots">${metrics.map(([key, name, direction]) =>
    `<div><h4>${name} <small>${direction}</small></h4>
      <svg class="fb-chart" role="group" data-rate="${key}" aria-label="${name} by step, ${direction}"></svg>
    </div>`).join('')}</div>
    <details class="fb-scale"><summary>Axis limits · <span data-mode>Auto</span></summary>
      <form>${metrics.map(([key, name]) => `<div><b>${key === 'caught' ? 'Recall' : 'FPR'} (%)</b>
        ${['min', 'max'].map(side => `<input name="${key}${side}" inputmode="decimal" aria-label="${name} ${side} in percent" placeholder="${side}">`).join('')}</div>`).join('')}
        <button type="submit">Apply</button> <button type="reset">Reset both</button>
        <p role="alert"></p></form>
    </details><p class="fb-outside" role="status"></p>`;

  function connect(series, active, describe) {
    const svgs = [...host.querySelectorAll('svg[data-rate]')];
    const form = host.querySelector('.fb-scale form');
    const error = form.querySelector('[role="alert"]');
    let limits = {};
    function draw() {
      let outside = false;
      for (const svg of svgs) {
        const key = svg.dataset.rate;
        const points = series.map(run => run.map(score => score[key] / 100));
        if (plot(svg, points, limits[key], active)) outside = true;
      }
      host.querySelector('.fb-outside').textContent = outside
        ? 'Some scores fall outside these limits. Reset both axes to see every score.' : '';
    }
    function select(el) {
      if (!el) return;
      active = Number(el.dataset.step);
      for (const item of host.querySelectorAll('[data-step]')) {
        item.setAttribute('aria-pressed', String(Number(item.dataset.step) === active));
      }
      host.querySelector('.fb-detail').innerHTML = describe(active);
    }
    draw();
    select(host.querySelector(`.fb-pick[data-step="${active}"]`));
    host.addEventListener('click', e => select(e.target.closest('[data-step]')));
    for (const svg of svgs) {
      svg.addEventListener('keydown', e => {
        if (e.target.dataset.step && (e.key === 'Enter' || e.key === ' ')) {
          e.preventDefault();
          select(e.target);
        }
      });
    }
    function scale(next) {
      limits = next;
      host.querySelector('[data-mode]').textContent = Object.values(limits).some(Boolean) ? 'Manual' : 'Auto';
      error.textContent = '';
      draw();
    }
    form.addEventListener('submit', e => {
      e.preventDefault();
      try {
        const parse = key => RushRateAxes.parse(form.elements[key + 'min'].value, form.elements[key + 'max'].value);
        scale({caught: parse('caught'), false_alarms: parse('false_alarms')});
      } catch (err) {
        error.textContent = err.message;
      }
    });
    form.addEventListener('reset', () => scale({}));
    if ('ResizeObserver' in window) {
      let width = svgs[0].clientWidth;
      new ResizeObserver(() => {
        const next = svgs[0].clientWidth;
        if (next && next !== width) { width = next; draw(); }
      }).observe(svgs[0]);
    }
  }

  const scores = rows => Array.isArray(rows) && rows.length === judges.length + 1
    && ['panel', ...judges.map(([id]) => id)].every(id => {
      const row = get(rows, id);
      return metrics.every(([key]) => count(row?.[key]) && row[key] <= 100);
    });
  const same = (a, b) => metrics.every(([key]) => a[key] === b[key]);
  const screen = s => text(s.rule) && [s.attempt, s.fixed, s.newly_wrong, s.nodes, s.edges].every(count)
    && typeof s.passed === 'boolean';
  const total = (arm, field) => arm.steps.reduce((sum, s) => sum + s[field], 0);
  function validStep(s, i, focused) {
    const a = s.anchors;
    return s.iteration === i + 1 && typeof s.kept === 'boolean' && text(s.version)
      && text(s.reason) && count(s.attempts) && count(s.invalid_attempts) && cost(s.cost_usd)
      && (!focused || (text(s.topic) && count(s.matched_controls) && s.matched_controls <= a.correct))
      && [s.prior_misses, s.recurring, s.target_errors, a.panel_errors, a.minority_errors, a.correct].every(count)
      && s.recurring <= s.prior_misses && s.target_errors <= s.prior_misses
      && Array.isArray(s.screens) && s.screens.every(screen)
      && (s.training ? screen(s.training) && count(s.target_fixed) : s.target_fixed == null)
      && ((!s.kept && !s.rows?.length && !s.first_reading?.length)
        || ([s.rows, s.first_reading, s.baseline, s.initial_baseline].every(scores)
          && [s.fixed, s.newly_wrong, s.initial_fixed, s.initial_wrong, s.rechecked].every(count)));
  }

  // Anchor history helps choose the training batch. It never scores a policy.
  // The retained chart takes the original full reading only when the gate kept it.
  function trajectory(arm, j) {
    if (arm.kind !== (j ? 'focused' : 'mixed') || !text(arm.experiment_id) || !count(arm.run_number)
        || ![arm.start_nodes, arm.final_nodes, arm.start_edges, arm.final_edges].every(count)
        || !cost(arm.cost_usd) || !cost(arm.drafter_cost_usd) || arm.train_batch !== 16
        || !Array.isArray(arm.steps) || arm.steps.length !== 5 || !arm.steps.every((s, i) => validStep(s, i, j))
        || total(arm, 'prior_misses') !== 10 || total(arm, 'recurring') !== 9
        || !scores(arm.start) || !scores(arm.final) || !arm.passes?.length
        || !arm.passes.every(p => text(p.run_id) && text(p.role) && count(p.iteration)
          && count(p.images) && cost(p.cost_usd))) throw new Error('Incomplete run');
    let retained = arm.start;
    const series = [get(retained)];
    for (const step of arm.steps) {
      if (step.kept) retained = step.first_reading;
      series.push(get(retained));
    }
    if (arm.steps.at(-1).version !== arm.final_version || !arm.final.every(r => same(r, get(retained, r.model)))) {
      throw new Error('Inconsistent final policy');
    }
    return series;
  }

  const name = arm => arm.kind === 'mixed' ? 'Mixed' : 'Focused';
  function overview(arm, j) {
    const kept = arm.steps.filter(s => s.kept).length;
    const scored = arm.steps.filter(s => s.rows.length).length;
    return `<div class="fb-box">
      <h4><span class="fb-key fb-${j}">${name(arm)}</span> <small>Run ${arm.run_number}</small></h4>
      <div class="fb-rates">${rates(get(arm.start), get(arm.final))}</div>
      <p>${scored} of 5 reached validation · <b>${kept} kept</b></p>
      <p>v0.1 → ${esc(arm.final_version)} · ${arm.start_nodes} → ${arm.final_nodes} nodes · ${arm.start_edges} → ${arm.final_edges} links</p>
    </div>`;
  }

  function ledger(arm) {
    return `<details class="fb-ledger"><summary>${name(arm)} · Run ${arm.run_number} · ${arm.passes.length} judging passes · ${usd(arm.cost_usd)}</summary>
      <p>Run ID <code>${esc(arm.experiment_id)}</code></p>
      <p>Drafting cost ${usd(arm.drafter_cost_usd)}. All costs are estimates.</p>
      <ul>${arm.passes.map(p => `<li>${p.iteration ? 'Step ' + p.iteration + ' · ' : ''}${esc(p.role)}
        <br>${p.images} images · ${usd(p.cost_usd)}${p.majority_invariant ? ' · 8 unmatched replies, no change in majority' : ''}<br><code>${esc(p.run_id)}</code></li>`).join('')}</ul>
    </details>`;
  }

  function validation(s) {
    if (!s.rows.length) return '<p>This step did not reach validation.</p>';
    const pair = (label, before, after, fixed, wrong) =>
      `<p><b>${label}</b> · ${fixed} fixed · ${wrong} new errors</p>
        <div class="fb-rates">${rates(get(before), get(after))}</div>`;
    return `<div class="fb-gate"><b>Validation · Current policy → draft</b>
      ${pair('First reading', s.initial_baseline, s.first_reading, s.initial_fixed, s.initial_wrong)}
      ${s.rechecked ? pair('After rechecks', s.baseline, s.rows, s.fixed, s.newly_wrong) +
        `<p>Judges reread ${s.rechecked} changed ${s.rechecked === 1 ? 'case' : 'cases'} twice for both policies in the original image groups.</p>` : ''}
      <details><summary>Each judge · Current policy → draft</summary>
        <b>First reading</b>${judgeList(s.initial_baseline, s.first_reading)}
        ${s.rechecked ? `<b>After rechecks</b>${judgeList(s.baseline, s.rows)}` : ''}
      </details></div>`;
  }

  function evidence(s) {
    const a = s.anchors;
    return `<dl>
      <dt>Run 14</dt><dd>${s.prior_misses} training ${s.prior_misses === 1 ? 'miss' : 'misses'} in this batch · ${s.recurring} recurring</dd>
      <dt>This run</dt><dd>${s.prior_misses === 1 ? (s.target_errors ? 'Still wrong' : 'Now correct') : `${s.target_errors} of those ${s.prior_misses} still wrong`} before drafting${s.training ? ' · ' + s.target_fixed + ' fixed by the scored draft' : ''}</dd>
      ${count(s.target_shown) ? `<dt>Prior misses</dt><dd>${s.target_shown} shown as errors or disagreements · ${s.target_controls} as controls · ${s.target_absent} omitted</dd>` : ''}
      <dt>Writer saw</dt><dd>${a.panel_errors} panel ${a.panel_errors === 1 ? 'error' : 'errors'} · ${a.minority_errors} with one judge wrong · ${a.correct} correct controls${count(s.matched_controls) ? ' (' + s.matched_controls + ' matched)' : ''}</dd>
    </dl>${s.writer_excluded?.length ? `<p>${s.writer_excluded.map(id => judges.find(r => r[0] === id)?.[1] || 'One judge').join(', ')} was excluded from selecting examples after giving nearly identical answers in a training batch.
      ${s.unanimous_controls} of ${a.correct} controls were unanimous across all three. All three still scored the draft.</p>` : ''}
    ${s.match_note ? `<p>${esc(s.match_note)}</p>` : ''}`;
  }

  function detail(arm, j, i) {
    const s = arm.steps[i - 1], t = s.training;
    const outcome = s.kept ? 'Kept' : s.rows.length ? 'Declined at validation' : 'Stopped in training';
    return `<div class="fb-box">
      <h4><span class="fb-key fb-${j}">${name(arm)} · Step ${i}</span> <small>${outcome}</small></h4>
      ${s.topic ? `<p>Batch focus · ${esc(s.topic)}</p>` : ''}
      ${t ? `<p class="fb-rule">${esc(t.rule)}</p>` : ''}
      <p>${esc(s.reason)}</p>
      ${evidence(s)}
      ${t ? `<p><b>Training · Draft ${t.attempt}</b> · ${t.fixed} fixed · ${t.newly_wrong} new errors on 16 images</p>` : ''}
      ${s.rule_fit ? `<p><b>Did it address the pair?</b> Our assessment · ${esc(s.rule_fit)}</p>` : ''}
      ${validation(s)}
      ${arm.passes.some(p => p.iteration === i && p.majority_invariant) ? `<p>Eight Luna replies had mismatched image IDs. Seven were context images. For the one scored image, Luna’s two earlier votes agreed. Either possible third vote leaves the result unchanged.</p>` : ''}
      <details><summary>${s.attempts} ${s.attempts === 1 ? 'draft' : 'drafts'} · ${usd(s.cost_usd)} for this step</summary>
        <p>${s.invalid_attempts} failed structural checks.</p>
        <ul>${s.screens.map(r => `<li>
          <b>Draft ${r.attempt} · ${r.passed ? 'Passed' : 'Stopped at'} training</b>
          <p>${esc(r.rule)}</p>
          <p>${r.fixed} fixed · ${r.newly_wrong} new errors · ${r.nodes} nodes · ${r.edges} links</p>
          ${count(r.target_fixed) ? `<p>Among run 14 misses, ${r.target_fixed} fixed and ${r.target_lost} newly wrong. Controls newly wrong · ${r.control_errors}.</p>` : ''}
        </li>`).join('')}</ul>
        <p>Policy after step ${i} · ${esc(s.version)}</p>
      </details>
    </div>`;
  }

  function stepPicker(arms) {
    const net = s => {
      if (!s.training) return '–';
      const n = s.training.fixed - s.training.newly_wrong;
      return n > 0 ? '+' + n : String(n);
    };
    return `<h4>Training · Change in correct decisions</h4>
      <p>Each column shows fixes minus new errors on 16 training images for the last scored draft.
        Select a step to inspect the rule and see whether it reached validation.</p>
      <div class="fb-picks" role="group" aria-label="Training step">
        <div aria-hidden="true"><span>Step</span><span>Mixed</span><span>Focused</span></div>
        ${arms[0].steps.map((s, i) => {
          const other = arms[1].steps[i];
          const value = row => row.training ? net(row) : 'no score';
          const cell = row => `<span class="${row.training?.passed ? 'fb-pass' : ''}">${net(row)}</span>`;
          return `<button class="fb-pick" type="button" data-step="${s.iteration}"
            aria-label="Step ${s.iteration}, mixed ${value(s)}, focused ${value(other)}">
            <span>${s.iteration}</span>${cell(s)}${cell(other)}</button>`;
        }).join('')}
      </div>`;
  }

  function render(d) {
    if (d.schema !== 'rush.focused-batches/1' || d.area !== 'Generative_AI' || !text(d.summary)
        || !cost(d.cost_usd) || d.arms?.length !== 2) throw new Error('Incomplete comparison');
    const arms = d.arms, series = arms.map(trajectory);
    const picked = predicate => arms.flatMap(a => a.steps.filter(predicate).map(s => s.iteration));
    const initial = Math.max(...picked(s => s.kept)) > 0 ? Math.max(...picked(s => s.kept))
      : Math.min(...picked(s => s.rows.length), 5);
    host.innerHTML = `<div class="fb-meta">GenAI · Development validation · ${usd(d.cost_usd)} estimated
        <a href="${esc(report.href)}" download>Download results (JSON)</a></div>
      <h3 id="fb-title">Did focused training batches improve the rules?</h3>
      <p class="fb-lead">${esc(d.summary)}</p>
      <p>Each run used the same 80 training images in five batches of 16. The focused run grouped similar mistakes with matched examples. Both runs had the same number of AI images and real photos at each step.</p>
      <details><summary>How the batches were matched</summary>
        <p>Run 14 missed 10 training images. Nine were also missed in run 12 or 13. We used this history to form batches. Each run judged the images again before drafting.</p>
        <p>Regrouping changes which images share a request. We also prioritized related examples within each batch. One run per approach cannot separate these effects.</p>
        <p>The same writer saw up to 10 errors or disagreements and up to 5 controls judged correctly by all readers active in drafting. A judge repeatedly giving the same answer can be excluded from selecting examples. All three judges still scored both runs. Both runs used the same prompt, judges, recall and false positive rate (FPR) checks, and validation groups. The benchmark stayed closed.</p>
      </details>
      <h4>Validation · Starting policy → final policy</h4>
      <p>The same starting policy was scored separately for each run.${count(d.starting_disagreements) ? ` The panel gave different answers on ${d.starting_disagreements} images before any edits.` : ''} Compare changes within each run. Majority decisions cover 100 AI images and 100 real photos. A step without a kept edit carries the previous score forward.</p>
      <div class="fb-pair">${arms.map(overview).join('')}</div>
      ${charts}
      <p>Dashed lines track the first full validation score of each retained policy. A flat line means the retained score stayed the same.</p>
      ${stepPicker(arms)}
      <div class="fb-detail fb-pair" aria-live="polite"></div>
      <details><summary>Each judge · Starting policy → final policy</summary>
        <div class="fb-pair">${arms.map(a => `<div><b>${name(a)}</b>${judgeList(a.start, a.final)}</div>`).join('')}</div>
      </details>${arms.map(ledger).join('')}`;
    connect(series, initial, i => arms.map((a, j) => detail(a, j, i)).join(''));
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error('Missing report');
    return response.json();
  }).then(render).catch(() => {
    host.innerHTML = '<h3 id="fb-title">Training batches</h3><p>The comparison is unavailable.</p>';
  }).then(() => { ready = true; jump(); });
})();

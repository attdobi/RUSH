// Development aggregates only. Training batch size and images per API call are separate controls.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai' || document.getElementById('kg-schedules')) return;
  const anchor = document.getElementById('image-batching') || document.querySelector('#findingsContent > .fx-direct');
  if (!anchor) return;

  const script = new URL(document.currentScript.src);
  const report = new URL('kg-schedules.json', script);
  const build = script.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const host = document.createElement('section');
  host.id = 'kg-schedules';
  host.setAttribute('aria-labelledby', 'kg-schedules-title');
  anchor.after(host);

  const esc = value => typeof value === 'string' ? value.replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;') : '—';
  const valid = n => Number.isSafeInteger(n) && n >= 0;
  const count = n => valid(n) ? n.toLocaleString('en-US') : '—';
  const cost = n => Number.isFinite(n) && n >= 0 ? ' · $' + n.toFixed(4) + ' estimated' : '';
  const judges = [
    ['openai/gpt-6-luna-low', 'GPT-6 Luna (low)'],
    ['google/gemini-3.1-flash-lite', 'Gemini 3.1 Flash-Lite'],
    ['anthropic/claude-haiku-5-5-low', 'Claude Haiku 5.5 (low)']
  ];
  const row = (rows, model = 'panel') => rows?.find(r => r.model === model);
  const measures = [
    ['caught', 'AI caught', 100], ['false_alarms', 'False alarms', 100], ['unanswered', 'Unanswered', 200]
  ];
  const visible = (a, b) => measures.filter(([key]) =>
    key !== 'unanswered' || a?.unanswered !== 0 || b?.unanswered !== 0);
  const pair = (a, b, key) => count(a?.[key]) + ' → ' + count(b?.[key]);

  function change(a, b, key) {
    if (!valid(a) || !valid(b)) return '—';
    const diff = b - a;
    if (!diff) return '0';
    const better = key === 'caught' ? diff > 0 : diff < 0;
    return `<b class="${better ? 'kg-up' : 'kg-down'}">${diff > 0 ? '+' : '−'}${count(Math.abs(diff))}</b>`;
  }

  function totals(start, final) {
    return `<table><thead><tr><th scope="col">Majority</th><th scope="col">Start</th>
      <th scope="col">Final</th><th scope="col">Change</th></tr></thead><tbody>
      ${visible(start, final).map(([key, label, n]) => `<tr><th scope="row">${label} / ${n}</th>
        <td>${count(start?.[key])}</td><td>${count(final?.[key])}</td>
        <td>${change(start?.[key], final?.[key], key)}</td></tr>`).join('')}</tbody></table>`;
  }

  function readers(before, after) {
    return judges.map(([id, name]) => {
      const a = row(before, id), b = row(after, id);
      if (!a && !b) return '';
      const values = visible(a, b).map(([key, label]) =>
        `<span>${label} <b>${pair(a, b, key)}</b></span>`).join('');
      return `<div class="kg-reader"><b>${name}</b><div>${values}</div></div>`;
    }).join('');
  }

  function training(step) {
    const t = step.training;
    if (!valid(t?.fixed) || !valid(t?.newly_wrong)) return '';
    const marks = (n, tone) => n > 0 && n <= 40
      ? `<span class="kg-dots kg-${tone}" aria-hidden="true">${'<i></i>'.repeat(n)}</span>` : '';
    return `<span class="kg-training">Training · ${count(t.fixed)} fixed ${marks(t.fixed, 'fixed')}
      · ${count(t.newly_wrong)} newly wrong ${marks(t.newly_wrong, 'wrong')}</span>`;
  }

  function passDetails(run) {
    if (!run.passes?.length) return '';
    return `<details><summary>All ${count(run.passes.length)} judging passes</summary>
      ${run.passes.map(p => `<p class="kg-id">${p.iteration ? 'Step ' + count(p.iteration) + ' · ' : ''}${esc(p.role)}
        · ${count(p.images)} images${cost(p.cost_usd)}<br><code>${esc(p.run_id)}</code></p>`).join('')}
      <p>Writer${cost(run.drafter_cost_usd)}</p></details>`;
  }

  function rechecks(step) {
    if (!step.rechecked || !step.first_reading || !step.initial_baseline) return '';
    const first = row(step.initial_baseline), edit = row(step.first_reading);
    const line = (name, a, b, fixed, wrong) => `<tr><th scope="row">${name}</th>
      <td>${pair(a, b, 'caught')}</td><td>${pair(a, b, 'false_alarms')}</td>
      <td>${count(fixed)} / ${count(wrong)}</td></tr>`;
    return `<p><b>Validation · Current → proposed</b></p>
      <table class="kg-repeat"><thead><tr><th scope="col">Reading</th>
        <th scope="col">AI caught</th><th scope="col">False alarms</th>
        <th scope="col">Fixed / new errors</th></tr></thead><tbody>
        ${line('First', first, edit, step.initial_fixed, step.initial_wrong)}
        ${line('Rechecked', row(step.baseline), row(step.rows), step.fixed, step.newly_wrong)}
      </tbody></table>
      <p>Only changed cases were read twice more. They were regrouped for these calls, so the other images in each call could change too.</p>
      <details><summary>Each judge on the first reading</summary>${readers(step.initial_baseline, step.first_reading)}</details>
      <p><b>Each judge after rechecks</b></p>`;
  }

  function candidate(step, previous) {
    const before = row(previous), after = row(step.rows);
    const result = after ? visible(before, after).map(([key, label]) =>
      `<span>${label} <b>${pair(before, after, key)}</b></span>`).join('') : 'Stopped at the training check';
    const rules = (step.rules || []).filter(text => typeof text === 'string' && text.trim());
    return `<details class="kg-step">
      <summary>Step ${count(step.iteration)} · ${step.kept ? 'Kept' : 'Declined'}
        ${training(step)}
        <span class="kg-shift">${after ? 'Validation · ' : ''}${result}</span></summary>
      <p class="kg-reason">${esc(step.reason)}</p>
      ${after && valid(step.rechecked) && step.rechecked > 0
        ? `<p>Judges rechecked ${count(step.rechecked)} ${step.rechecked === 1 ? 'image' : 'images'} under both policies. This can change the current policy’s score from its first reading.</p>` : ''}
      <p>Training images shown to the writer · ${count(step.anchors?.errors)} challenging · ${count(step.anchors?.correct)} correct${cost(step.cost_usd)}</p>
      ${step.feedback_steps ? `<p>The writer also received feedback on ${count(step.feedback_steps)} earlier ${step.feedback_steps === 1 ? 'edit' : 'edits'}.</p>` : ''}
      ${rules.length ? `<p><b>Proposed rule changes</b></p><ul>${rules.map(rule => `<li>${esc(rule)}</li>`).join('')}</ul>` : ''}
      ${rechecks(step)}
      ${after ? readers(previous, step.rows) : ''}
    </details>`;
  }

  function schedule(run) {
    // A declined draft must never become the reference for the next step.
    let previous = run.start;
    const steps = run.steps.map(step => {
      const html = candidate(step, step.baseline?.length ? step.baseline : previous);
      if (step.kept) previous = step.rows;
      return html;
    });
    const kept = run.steps.filter(step => step.kept).length;
    return `<article class="kg-run">
      <h4>${80 / run.train_batch} batches of ${run.train_batch} training images</h4>
      <p>${kept} ${kept === 1 ? 'edit' : 'edits'} kept${cost(run.cost_usd)}</p>
      ${totals(row(run.start), row(run.final))}
      <details><summary>Each judge · Start → final</summary>${readers(run.start, run.final)}</details>
      ${steps.join('')}
      ${passDetails(run)}
      <p class="kg-id">Run${valid(run.run_number) ? ' #' + count(run.run_number) : ''} <code>${esc(run.experiment_id)}</code></p>
    </article>`;
  }

  function reliability(check) {
    const ids = check.run_ids || [check.run_id];
    return `<section class="kg-reliability"><h4>Separate check · Claude Haiku 5.5 (low)</h4>
      <p>In the earlier test with 10 images per request, three unreadable replies cost 30 of 200 votes.
      After we required a structured reply, the follow-up had <b>${count(check.unanswered)} missing ${check.unanswered === 1 ? 'vote' : 'votes'} out of ${count(check.n)}</b>.
      This checks whether a vote came back, regardless of whether it was correct.</p>
      <details><summary>Check details${cost(check.cost_usd)}</summary>
        ${ids.map(id => `<p class="kg-id">Run <code>${esc(id)}</code></p>`).join('')}
      </details></section>`;
  }

  function render(data) {
    if (data.schema !== 'rush.kg-schedules/1' || data.area !== 'Generative_AI') throw new Error();
    const runs = [20, 40].map(size => data.runs.find(r => r.train_batch === size));
    if (runs.some(r => !r || !row(r.start) || !row(r.final) ||
      r.steps.some(step => typeof step.kept !== 'boolean' || (step.kept && !row(step.rows))))) throw new Error();
    host.innerHTML = `<div class="kg-meta">GenAI · Development validation
      <a href="${esc(report.href)}" download>Download results (JSON)</a></div>
      <h3 id="kg-schedules-title">Did editing the knowledge graph help?</h3>
      ${data.takeaway ? `<p class="kg-takeaway">${esc(data.takeaway)}</p>` : ''}
      ${valid(data.between_starts?.changed) ? `<p>Before any edits, the judges’ majority decision differed on <b>${count(data.between_starts.changed)} of ${count(data.between_starts.n)} images</b> between runs.</p>` : ''}
      <details class="kg-method"><summary>How we compared the schedules</summary>
        <p>Both runs started with the same rules from an AI draft and used the same 80 training images in order. The writer saw selected examples from each group. Each judge received up to 10 images per API request.</p>
        <p>Validation used 100 AI images and 100 real photos. The benchmark stayed closed.</p>
        <p>Start and final show the first full validation pass for each policy. If no edit was kept, both columns use the same pass.</p>
        <p>Each dot is one training decision that changed. Open a step to see the proposed rule and why it passed or stopped.</p>
      </details>
      <div class="kg-runs">${runs.map(schedule).join('')}</div>
      ${reliability(data.haiku)}`;
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error();
    return response.json();
  }).then(render).catch(() => {
    host.innerHTML = '<h3 id="kg-schedules-title">Knowledge graph training</h3><p>The GenAI development results are unavailable.</p>';
  });
})();

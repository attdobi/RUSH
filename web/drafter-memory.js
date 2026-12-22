// Run 19 training replay. A new section per visit prevents a late response
// from appearing after the reader has switched to a legacy study.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai') return;
  const src = new URL(document.currentScript.src);
  const report = new URL('drafter-memory.json', src);
  report.search = src.search;
  const esc = v => String(v).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const count = n => Number.isSafeInteger(n) && n >= 0;
  const cost = n => Number.isFinite(n) && n >= 0;
  const usd = n => '$' + n.toFixed(4);
  const text = v => typeof v === 'string' && !!v.trim();
  const names = new Map([
    ['panel', 'Majority vote'], ['openai/gpt-6-luna-low', 'GPT-6 Luna (low)'],
    ['google/gemini-3.5-flash-lite', 'Gemini 3.5 Flash-Lite'],
    ['anthropic/claude-haiku-5-5-low', 'Claude Haiku 5.5 (low)']
  ]);
  const row = (rows, model) => rows?.find(r => r.model === model);
  const score = (rows, n) => Array.isArray(rows) && [...names.keys()].every(id => {
    const r = row(rows, id);
    return r && count(r.correct) && r.correct <= n &&
      [r.recall, r.fpr].every(v => v === null || (Number.isFinite(v) && v >= 0 && v <= 1));
  });
  const pair = (rows, n) => Array.isArray(rows) && [...names.keys()].every(id => {
    const r = row(rows, id);
    return r && r.common === n && count(r.fixed) && count(r.lost) && r.fixed + r.lost <= n;
  });
  const proposal = a => cost(a.cost_usd) && (a.valid === false ? a.rows == null :
    a.valid === true && text(a.node) && text(a.text) && text(a.run_id) && score(a.rows, 16));

  function valid(d, run) {
    if (d?.schema !== 'rush.drafter-memory/1' || d.area !== 'Generative_AI' || !text(d.experiment_id)
        || d.run_number !== 19 || d.base_version !== 'v0.0' || d.experiment_id !== run.experiment_id || !text(d.plan) || d.plan !== run.plan
        || d.training_only !== true || d.promoted !== false || d.n !== 64 || d.train_batch !== 16
        || !cost(d.cost_usd) || !cost(d.drafter_cost_usd) || d.steps?.length !== 4) return false;
    let n = 0;
    for (const [i, s] of d.steps.entries()) {
      if (s.iteration !== i + 2 || !text(s.reinforcement) || !score(s.before, 16)
          || s.writer_prompt_verified !== true || s.feedback_verified !== true
          || s.control.order !== 1 + i % 2 || s.memory.order !== 2 - i % 2
          || ![s.anchors?.panel_errors, s.anchors?.minority_errors, s.anchors?.correct].every(count)
          || !proposal(s.control) || !proposal(s.memory)) return false;
      if (s.control.valid && s.memory.valid) {
        if (!pair(s.comparison, 16)) return false;
        n += 16;
      } else if (s.comparison != null) return false;
    }
    const t = d.totals;
    return t?.n === n && (!n || (score(t.before, n) && score(t.control, n)
      && score(t.memory, n) && pair(t.comparison, n)));
  }

  const percent = v => v === null ? '—' : Number((v * 100).toFixed(1)) + '%';
  function results(data, model, step) {
    const n = step ? 16 : data.n;
    if (!n) return '<p>No batches had two scored drafts. Select a step to inspect the attempts.</p>';
    const line = (name, rows) => {
      const r = row(rows, model);
      return `<p><b>${name}</b> · ${r ? `${r.correct}/${n} correct · Recall ${percent(r.recall)} · FPR ${percent(r.fpr)}`
        : 'Failed format checks before scoring'}</p>`;
    };
    const change = row(data.comparison, model);
    return `<div class="draft-fit">
      ${line('No rule', data.before)}
      ${line('Original prompt', step ? data.control.rows : data.control)}
      ${line('Expanded feedback', step ? data.memory.rows : data.memory)}
      ${change ? `<p>Expanded feedback vs. original · <b>${change.fixed} fixed · ${change.lost} newly wrong</b></p>`
        : '<p>This batch is excluded from both sides of the paired totals.</p>'}
    </div>`;
  }

  function inspect(s) {
    const proposalText = (title, a) => `<p><b>${title} · ${usd(a.cost_usd)}</b><br>${a.valid
      ? `${esc(a.node)} · ${esc(a.text)}<br><small>Pass ${esc(a.run_id)}</small>` : 'No scored rule'}</p>`;
    return `<div class="draft-prompts">
      <details><summary>Step ${s.iteration} · Proposed rules and costs</summary>
        <p>Both drafts saw the same examples · ${s.anchors.panel_errors} majority errors · ${s.anchors.minority_errors} split votes with a correct majority · ${s.anchors.correct} unanimous correct examples.</p>
        ${proposalText('Original prompt', s.control)}${proposalText('Expanded feedback', s.memory)}
      </details>
      <details class="draft-memory-instructions"><summary>Step ${s.iteration} · Exact extra instructions</summary>
        <pre tabindex="0" aria-label="Extra drafter instructions"><code>${esc(s.reinforcement)}</code></pre>
      </details>
    </div>`;
  }

  function render(host, d) {
    host.innerHTML = `<p class="ui-kicker">Drafter–gate feedback loop · Training only</p>
      <h4 id="draftMemoryTitle">Did more feedback help the drafter?</h4>
      <p>Both prompts used the same images, votes and earlier results from run 19. The expanded prompt added guidance and the exact wording of prior rules that passed training.</p>
      <p>Each step started without rules. Each prompt produced one draft, in alternating order. Judges scored valid drafts on that training batch. No rule was adopted.</p>
      <div class="draft-intro">
        <label>Results <select id="draftMemoryStep" class="ui-field">
          <option value="0">Paired totals</option>${d.steps.map(s =>
            `<option value="${s.iteration}">Step ${s.iteration}</option>`).join('')}
        </select></label>
        <label>Judge <select id="draftMemoryJudge" class="ui-field">
          ${[...names].map(([id, name]) => `<option value="${id}">${name}</option>`).join('')}
        </select></label>
      </div>
      <div id="draftMemoryResult" aria-live="polite"></div>
      <small>Paired totals include ${d.totals.n} of ${d.n} training images with two scored drafts. Estimated cost ${usd(d.cost_usd)}, including ${usd(d.drafter_cost_usd)} for all draft attempts.</small>
      <a href="${esc(report.href)}" download>Download pilot results (JSON)</a>`;
    const step = host.querySelector('#draftMemoryStep');
    const judge = host.querySelector('#draftMemoryJudge');
    function draw() {
      const s = d.steps.find(item => item.iteration === Number(step.value));
      host.querySelector('#draftMemoryResult').innerHTML = results(s || d.totals, judge.value, s)
        + (s ? inspect(s) : '<p>Select a step to inspect both drafts and the extra instructions.</p>');
    }
    step.addEventListener('change', draw);
    judge.addEventListener('change', draw);
    draw();
    host.dataset.ready = 'true';
  }

  let request;
  window.rushDrafterMemory = async (slot, run) => {
    if (run?.run_number !== 19) return;
    const host = document.createElement('section');
    host.id = 'draftMemory';
    host.className = 'draft-change';
    host.setAttribute('aria-labelledby', 'draftMemoryTitle');
    host.textContent = 'Loading the feedback pilot…';
    slot.append(host);
    try {
      request ??= fetch(report.href, {mode: 'same-origin'}).then(r => {
        if (!r.ok) throw new Error('Missing report');
        return r.json();
      });
      const data = await request;
      if (!valid(data, run)) throw new Error('Inconsistent report');
      render(host, data);
    } catch {
      request = null;
      host.innerHTML = '<h4 id="draftMemoryTitle">Feedback pilot</h4><p>The paired results are unavailable.</p>';
    }
  };
})();

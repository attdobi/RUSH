// Run page: studies agreed in advance. The server owns every setting (scripts/studies.json), so the
// page only names a study, states its cap and shows what came back. GET /api/studies returns
// {running, studies, records}.
(() => {
  'use strict';
  const host = document.getElementById('agreedStudies');
  const demo = window.rushActiveDemo?.()?.id;
  if (!host || !['genai', 'mnist'].includes(demo)) return;
  const POLL_MS = 6000;
  const AREAS = { Generative_AI: 'GenAI images', MNIST_Digits: 'MNIST digits' };
  const here = demo === 'mnist' ? 'MNIST_Digits' : 'Generative_AI';
  const STOPPED = {
    canceled: 'Canceled', cost_cap: 'Stopped at its spending cap', step_failed: 'Stopped, a step failed',
    worker_ended: 'Ended early'
  };
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const dollars = (n) => `$${Number(n).toFixed(Number.isInteger(n) ? 0 : 2)}`;
  // A false alarm rate of 0.2% must not read as 0%.
  const pct = (n) => (Number.isFinite(n) ? `${Number((n * 100).toFixed(1))}%` : '—');
  const day = (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  let data = null, message = '', timer = 0, starting = false;
  const opened = new Map();

  function readerName(id) {
    if (id === 'panel') return 'All judges, by majority';
    const name = window.rushRunPicker?.modelName?.(id) || String(id).split('/').pop();
    return String(id).startsWith('decisions/') ? `${name} · Decisions API` : name;
  }

  function studyHtml(study) {
    const note = !study.ready ? 'The images for this study are not on this server yet.'
      : data.running ? 'A run is in progress. This can start when it ends.' : '';
    return `<article class="study-card">
      <div><h3>${esc(study.title)}</h3><p>${esc(study.asks)}</p>
        <ol>${study.steps.map((step) => `<li>${esc(step)}</li>`).join('')}</ol></div>
      <div class="study-start">
        <p>About ${dollars(study.estimate_usd)}. It stops at ${dollars(study.cap_usd)}.</p>
        ${note ? `<p>${note}</p>` : `<button type="button" class="ui-btn ui-btn--primary" data-start-study="${esc(study.id)}"${starting ? ' disabled' : ''}>Start, up to ${dollars(study.cap_usd)}</button>`}
      </div></article>`;
  }

  function resultsHtml(record) {
    const areas = [...new Set((record.results || []).map((r) => r.area))].sort((a, b) => (b === here) - (a === here));
    return areas.map((area) => {
      // A reader's second reading sits under its first.
      const found = record.results.filter((r) => r.area === area);
      const order = [...new Set(found.map((r) => `${r.policy}|${r.reader}`))];
      const rank = (r) => order.indexOf(`${r.policy}|${r.reader}`);
      const rows = [...found].sort((a, b) => rank(a) - rank(b) || a.reading - b.reading);
      const several = new Set(rows.map((r) => r.policy)).size > 1;
      const again = rows.some((r) => Number.isInteger(r.changed));
      return `<div class="study-table"><table><caption>${esc(AREAS[area] || area)} · ${rows[0].n.toLocaleString('en-US')} validation images</caption>
        <thead><tr><th scope="col">Reader</th>${several ? '<th scope="col">Policy</th>' : ''}
          <th scope="col">Right</th><th scope="col">Recall</th><th scope="col">FPR</th>${again ? '<th scope="col">Changed</th>' : ''}</tr></thead>
        <tbody>${rows.map((r) => `<tr${r.reading > 1 ? ' class="is-again"' : ''}><th scope="row">${r.reading > 1 ? `<span class="ui-sr">${esc(readerName(r.reader))}, </span>Reading ${esc(r.reading)}` : esc(readerName(r.reader))}</th>${several ? `<td>${esc(r.policy)}</td>` : ''}
          <td>${esc(r.right)}</td><td>${pct(r.recall)}</td><td>${pct(r.fpr)}</td>${
          again ? `<td>${Number.isInteger(r.changed) ? r.changed : '—'}</td>` : ''}</tr>`).join('')}</tbody></table>${
        again ? '<p>Changed counts the answers that differ from the first reading.</p>' : ''}</div>`;
    }).join('');
  }

  function recordHtml(record, at) {
    const running = record.status === 'running';
    const step = record.steps.findIndex((s) => s.status === 'running');
    const state = running ? `Running, step ${Math.max(0, step) + 1} of ${record.steps.length}`
      : record.status === 'completed' ? 'Finished' : STOPPED[record.stop_reason] || 'Stopped';
    const open = opened.get(record.study_id) ?? (running || at === 0);
    const word = { completed: 'done', running: 'running', waiting: running ? 'waiting' : 'not run', stopped: 'stopped' };
    return `<details class="study-record" data-study="${esc(record.study_id)}"${open ? ' open' : ''}>
      <summary><b>${esc(record.title)}</b><span>${esc(day(record.started_at))} · ${esc(state)}</span>
        <span class="study-cost">${window.rushSpend.money(record.cost_usd_total || 0, 1)} of ${dollars(record.cap_usd)}</span></summary>
      <div class="study-body">
        ${record.status === 'completed' ? '' : `<ol>${record.steps.map((s) => `<li>${esc(s.title)} · ${word[s.status] || esc(s.status)}</li>`).join('')}</ol>`}
        ${running ? '<button type="button" class="ui-btn" data-cancel-study>Cancel this study</button>' : ''}
        ${resultsHtml(record)}
        ${window.rushSpend.html(record.spend)}
      </div></details>`;
  }

  function render() {
    const { studies = [], records = [] } = data || {};
    host.hidden = !studies.length && !records.length;
    if (host.hidden) return;
    const markup = `<header><h2>Agreed studies</h2>
        <p>Each one runs a fixed plan under a spending cap. Nothing here can be changed from the page.</p></header>
      ${studies.map(studyHtml).join('')}
      <p class="study-status" role="status">${esc(message)}</p>
      ${records.map(recordHtml).join('')}`;
    if (host.dataset.shown === markup) return;
    const spending = [...host.querySelectorAll('.study-record')].filter((el) => el.querySelector('.spend-steps[open]')).map((el) => el.dataset.study);
    host.innerHTML = markup;
    host.dataset.shown = markup;
    for (const id of spending) host.querySelector(`[data-study="${CSS.escape(id)}"] .spend-steps`)?.setAttribute('open', '');
  }

  async function load() {
    window.clearTimeout(timer);
    try {
      data = await window.rushApiGetJson('/api/studies');
    } catch { /* An older server has no studies. Keep what is on screen. */ }
    render();
    if (data?.running) timer = window.setTimeout(load, POLL_MS);
    return data;
  }

  async function start(id) {
    const study = data.studies.find((s) => s.id === id);
    if (!study || starting) return;
    // Asked every time, so one tap never spends money.
    const code = await window.rushAskLaunchCode(`${study.title} can spend up to ${dollars(study.cap_usd)}. Enter the password to start it.`);
    if (!code) return;
    starting = true;
    message = 'Starting…';
    render();
    try {
      await window.rushApiPostJson('/api/studies/start', { study: id, allow_spend: true, launch_pin: code });
      message = `${study.title} started. This page follows it.`;
      data.running = true;
    } catch (error) {
      message = `It did not start. ${error?.message || error}`;
    }
    starting = false;
    render();
    timer = window.setTimeout(load, 1500);
  }

  async function cancel() {
    try {
      const { jobs = [] } = await window.rushApiGetJson('/api/jobs?running=1');
      const job = jobs.find((j) => j.kind === 'study');
      if (!job) throw new Error('It is no longer running.');
      await window.rushApiPostJson(`/api/runs/${encodeURIComponent(job.job_id)}/cancel`, {});
      message = 'Canceling. Finished steps keep their results.';
    } catch (error) {
      message = `It was not canceled. ${error?.message || error}`;
    }
    render();
    timer = window.setTimeout(load, 1500);
  }

  host.addEventListener('click', (event) => {
    const button = event.target.closest('[data-start-study]');
    if (button) start(button.dataset.startStudy);
    else if (event.target.closest('[data-cancel-study]')) cancel();
  });
  host.addEventListener('toggle', (event) => {
    if (event.target.matches?.('.study-record')) opened.set(event.target.dataset.study, event.target.open);
  }, true);

  // The list of every run reads the same answer.
  window.rushStudies = new Promise((resolve) => {
    if (window.rushApiOnReady) window.rushApiOnReady((api) => resolve(api?.available === false ? null : load()));
    else resolve(null);
  });
})();

// Run page: studies agreed in advance. The server owns every setting (scripts/studies.json), so the
// page only names a study, states its limit and shows what came back. GET /api/studies returns
// {running, day, studies, records}. Every step links to its record. Readings without a page of their
// own open here (study-readings.js). study-verdicts.js says what grew and which policy won.
(() => {
  'use strict';
  const host = document.getElementById('agreedStudies');
  const demo = window.rushActiveDemo?.()?.id;
  if (!host || !['genai', 'mnist'].includes(demo)) return;
  const POLL_MS = 6000;
  const { esc, count, plural, dollars, pct, day, clock, capital, area: areaName, readerName } = window.rushStudyFormat;
  const { PAGE } = window.rushStudyReadings;
  const here = window.rushActiveDemo().policyGraph.area;
  const STOPPED = {
    canceled: 'Canceled', cost_cap: 'Stopped at its spending limit', step_failed: 'Stopped, a step failed',
    worker_ended: 'Ended early'
  };
  let data = null, message = '', timer = 0, starting = false;
  // The reading on screen: {id, study, stopped, run, error, every, shown, reader}.
  let reading = null;

  // One limit covers every paid run on this server, the studies included.
  function dayHtml() {
    const { spent_usd: spent, limit_usd: limit } = data.day;
    return `<div class="study-day"><p><b>${window.rushSpend.money(spent, 1)}</b> spent today. All paid runs share a limit of ${dollars(limit)} a day.</p>
      <span class="spend-bar" aria-hidden="true"><i style="width:${Math.min(100, (spent / limit) * 100).toFixed(1)}%"></i></span></div>`;
  }

  // Parts that belong together share a heading, such as one hidden rule.
  const grouped = (steps, html) => [...new Set(steps.map((s) => s.group || ''))].map((group) => html(group, steps.filter((s) => (s.group || '') === group))).join('');

  function studyHtml(study) {
    const button = (word, resume) => `<button type="button" class="ui-btn${resume || !study.resume ? ' ui-btn--primary' : ''}" data-start-study="${esc(study.id)}"${
      resume ? ` data-resume="${esc(resume)}"` : ''}${starting ? ' disabled' : ''}>${word}</button>`;
    const start = `${study.resume ? 'Start again' : 'Start'}, about ${dollars(study.estimate_usd)}`;
    const note = !study.ready ? 'The images for this study are not on this server yet.'
      : data.running ? 'A run is in progress. This can start when it ends.'
        : data.day.reached ? 'Today’s limit is reached. This can start after midnight.' : '';
    return `<article class="study-card" data-study="${esc(study.id)}">
      <div><h3>${esc(study.title)}</h3><p>${esc(study.asks)}</p>
        <details><summary data-keep="steps">${plural(study.steps.length, 'step')}</summary>${grouped(study.steps, (group, steps) => `${
          group ? `<p>${esc(group)}</p>` : ''}<ol>${steps.map((step) => `<li>${esc(step.title)}</li>`).join('')}</ol>`)}</details></div>
      <div class="study-start">
        ${study.resume ? '<p>The last run stopped early. Its finished steps keep their results.</p>' : ''}
        ${note ? `<p>${note}</p>` : `${study.resume ? button('Continue', study.resume) : ''}${button(start)}`}
      </div></article>`;
  }

  // One table per dataset and image set. The final images, read once, come first.
  function resultsHtml(results) {
    const sets = [...new Set(results.map((r) => `${r.area}|${r.images || 'validation'}`))].map((key) => key.split('|'))
      .sort(([a, x], [b, y]) => (b === here) - (a === here) || (y === 'final') - (x === 'final'));
    return sets.map(([area, images]) => {
      const found = results.filter((r) => r.area === area && (r.images || 'validation') === images);
      const policies = [...new Set(found.map((r) => r.policy))];
      const several = policies.length > 1;
      // With several policies each reader heads its own rows. A second reading sits under its first.
      const name = (r) => esc(several ? capital(r.policy) : readerName(r.reader));
      const notes = (r) => [r.readings > 1 && `average of ${count(r.readings)} readings`, Number.isInteger(r.changed) && `${plural(r.changed, 'answer')} changed`,
        r.unanswered && (r.reader === 'panel' ? plural(r.unanswered, 'tie') : `${count(r.unanswered)} not answered`)].filter(Boolean).join(', ');
      const row = (r) => `<tr${r.reading > 1 ? ' class="is-again"' : ''}><th scope="row">${r.reading > 1 ? `<span class="ui-sr">${name(r)}, </span>Reading ${esc(r.reading)}` : name(r)}${
        notes(r) ? `<small>${notes(r)}</small>` : ''}</th><td>${esc(r.right)}</td><td>${pct(r.recall)}</td><td>${pct(r.fpr)}</td></tr>`;
      const body = [...new Set(found.map((r) => r.reader))].map((reader) => `<tbody>${several ? `<tr class="is-reader"><th scope="rowgroup" colspan="4">${esc(readerName(reader))}</th></tr>` : ''}${
        found.filter((r) => r.reader === reader).sort((x, y) => policies.indexOf(x.policy) - policies.indexOf(y.policy) || x.reading - y.reading).map(row).join('')}</tbody>`).join('');
      return `<div class="study-table"><table><caption>${esc(areaName(area))} · ${count(found[0].n)} ${esc(images)} images</caption>
        <thead><tr><th scope="col">${several ? 'Reader and policy' : 'Reader'}</th><th scope="col">Right</th><th scope="col">Recall</th><th scope="col">FPR</th></tr></thead>
        ${body}</table>${found.some((r) => r.unanswered) ? '<p>A tie or a missing answer is never counted as right.</p>' : ''}</div>`;
    }).join('');
  }

  // Where each kind of record opens. A stopped graph step has no results page, only its answers so far.
  function linkHtml({ kind, id, reader }, at, { area, study, stopped }) {
    const answers = (text) => `<button type="button" class="ui-btn ui-btn--sm" data-reading="${esc(id)}" data-study-id="${esc(study)}"${
      stopped ? ' data-stopped' : ''} aria-expanded="${reading?.id === id}">${esc(text)}</button>`;
    const to = (key) => `?${window.rushAreaQuery(area)}&${key}=${encodeURIComponent(id)}`;
    if (kind === 'direct') return answers(`Every answer: ${readerName(reader).split(' · ')[0]}`);
    if (kind === 'judges') return answers(at ? 'What was asked again' : 'Every answer');
    if (kind === 'final') return answers('Every image and reader');
    if (kind === 'tree') return `<a href="${to('tree')}#policy-tree">Tree and its questions</a>`;
    return `<a href="${to('run')}#run-history">Run record</a>${stopped ? answers('What the judges answered') : `<a href="${to('run')}#summary">Every image and judge</a>`}`;
  }

  function stepHtml(step, study, waiting) {
    const word = { completed: 'Done', running: 'Running', waiting, stopped: 'Stopped' }[step.status] || step.status;
    const linksOf = (part, stopped) => (part.records || []).map((record, at) => linkHtml(record, at, { area: step.area, study, stopped })).join('');
    const links = linksOf(step, step.status === 'stopped');
    const earlier = (step.earlier_tries || []).map((part) => `<div class="study-earlier"><span>An earlier try stopped · ${
      window.rushSpend.money(part.cost_usd || 0, 1)}</span>${linksOf(part, true)}</div>`).join('');
    // Together these two say exactly which images were read.
    const images = step.split_fingerprint && step.manifest_sha256
      ? `<small>Image split <code>${esc(step.split_fingerprint.slice(0, 12))}</code>, image list <code>${esc(step.manifest_sha256.slice(0, 12))}</code></small>` : '';
    return `<li><b>${esc(step.title)}</b><span>${esc(word)}${step.cost_usd ? ` · ${window.rushSpend.money(step.cost_usd, 1)}` : ''}</span>
      ${window.rushStudyVerdicts.growth(step)}${links ? `<div class="study-links">${links}</div>` : ''}${earlier}${images}</li>`;
  }

  function readingHtml(record) {
    if (reading?.study !== record.study_id) return '';
    const entry = record.steps.flatMap((s) => [s, ...(s.earlier_tries || [])].flatMap((part) => (part.records || []).map((r) => ({ ...r, area: s.area }))))
      .find((r) => r.id === reading.id);
    if (!entry) return '';
    const who = entry.reader ? readerName(entry.reader) : entry.kind === 'final' ? 'The final reading' : 'The judges';
    return `<section class="study-reading" aria-labelledby="studyReadingTitle">
      <header><h3 id="studyReadingTitle" tabindex="-1">${esc(who)} on ${esc(areaName(entry.area))}</h3>
        <button type="button" class="ui-btn ui-btn--sm" data-reading-close>Close</button></header>
      ${reading.error ? `<p>${esc(reading.error)}</p>` : reading.run ? window.rushStudyReadings.html(reading) : '<p>Loading…</p>'}</section>`;
  }

  const groupsHtml = (record, waiting) => grouped(record.steps, (group, steps) => {
    const results = (record.results || []).filter((r) => (r.group || '') === group);
    const inner = `${steps.map((s) => window.rushStudyVerdicts.final(s)).join('')}
      ${resultsHtml(results)}
      <div class="study-steps"><h4>What ran</h4><ol>${steps.map((s) => stepHtml(s, record.study_id, waiting)).join('')}</ol></div>`;
    return group ? `<section class="study-group"><h3>${esc(group)}</h3>${inner}</section>` : inner;
  });

  const version = (commit) => `<a href="https://github.com/attdobi/RUSH/commit/${encodeURIComponent(commit)}" target="_blank" rel="noopener">code version <code>${esc(commit.slice(0, 7))}</code></a>`;

  function recordHtml(record, at) {
    const running = record.status === 'running';
    const step = record.steps.findIndex((s) => s.status === 'running');
    const state = running ? `Running, step ${Math.max(0, step) + 1} of ${record.steps.length}`
      : record.status === 'completed' ? 'Finished' : STOPPED[record.stop_reason] || 'Stopped';
    return `<details class="study-record" data-study="${esc(record.study_id)}"${running || at === 0 ? ' open' : ''}>
      <summary data-keep="record"><b>${esc(record.title)}</b><span>${esc(day(record.started_at))} · ${esc(state)}</span>
        <span class="study-cost">${window.rushSpend.money(record.cost_usd_total || 0, 1)}</span></summary>
      <div class="study-body">
        ${running ? '<button type="button" class="ui-btn" data-cancel-study>Cancel this study</button>' : ''}
        ${groupsHtml(record, running ? 'Waiting' : 'Not run')}
        ${readingHtml(record)}
        ${window.rushSpend.html(record.spend)}
        <p class="study-id">Record <code>${esc(record.study_id)}</code>${record.git_commit ? `, run by ${version(record.git_commit)}` : ''}${
          (record.resumed || []).map((r) => (r.git_commit ? `, continued ${esc(clock(r.at))} by ${version(r.git_commit)}` : '')).join('')}</p>
      </div></details>`;
  }

  function render() {
    const { studies = [], records = [] } = data || {};
    host.hidden = !studies.length && !records.length;
    if (host.hidden) return;
    const markup = `<header><h2>Agreed studies</h2>
        <p>Each one runs a fixed plan. Nothing here can be changed from the page.</p></header>
      ${dayHtml()}
      ${studies.map(studyHtml).join('')}
      <p class="study-status" role="status">${esc(message)}</p>
      ${records.map(recordHtml).join('')}`;
    if (host.dataset.shown === markup) return;
    // The page is written anew, so what was open and the control in use are put back.
    const folds = () => [...host.querySelectorAll('summary[data-keep]')];
    const open = new Map(folds().map((el) => [nameOf(el), el.parentElement.open]));
    const used = host.contains(document.activeElement) ? nameOf(document.activeElement) : '';
    host.innerHTML = markup;
    host.dataset.shown = markup;
    for (const el of folds()) if (open.has(nameOf(el))) el.parentElement.open = open.get(nameOf(el));
    if (used) [...host.querySelectorAll('a, button, select, summary, [tabindex]')].find((el) => nameOf(el) === used)?.focus({ preventScroll: true });
  }
  const nameOf = (el) => [el.closest('[data-study]')?.dataset.study, el.tagName, el.getAttribute('href'), JSON.stringify({ ...el.dataset })].join(' ');

  async function load() {
    window.clearTimeout(timer);
    try {
      data = await window.rushApiGetJson('/api/studies');
    } catch { /* An older server has no studies. Keep what is on screen. */ }
    render();
    if (data?.running) timer = window.setTimeout(load, POLL_MS);
    return data;
  }

  async function start(id, resume) {
    const study = data.studies.find((s) => s.id === id);
    if (!study || starting) return;
    // Asked every time, so one tap never spends money.
    const name = `“${study.title}”`;
    const code = await window.rushAskLaunchCode(`${name} ${resume ? 'goes on with the step that stopped' : `costs about ${dollars(study.estimate_usd)}`}. It stops if today’s spending reaches ${
      dollars(data.day.limit_usd)}. Enter the password to ${resume ? 'continue' : 'start'} it.`);
    if (!code) return;
    starting = true;
    message = 'Starting…';
    render();
    try {
      await window.rushApiPostJson('/api/studies/start', { study: id, ...(resume ? { resume } : {}), allow_spend: true, launch_pin: code });
      message = `${name} ${resume ? 'goes on' : 'started'}. This page follows it.`;
      data.running = true;
    } catch (error) {
      message = `It did not start. ${error?.message || error}`;
    }
    starting = false;
    render();
    timer = window.setTimeout(load, 1500);
  }

  async function openReading({ reading: id, studyId: study, stopped }) {
    if (reading?.id === id) { reading = null; render(); return; }
    const mine = reading = { id, study, stopped: stopped !== undefined, run: null, error: '', every: false, shown: PAGE };
    render();
    try {
      mine.run = await window.rushApiGetJson(`/api/studies/readings/${encodeURIComponent(id)}`);
    } catch (error) {
      mine.error = `The answers could not be loaded. ${error?.message || error}`;
    }
    if (reading !== mine) return;
    render();
    host.querySelector('#studyReadingTitle')?.focus();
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
    const on = (name) => event.target.closest(`[data-${name}]`);
    const study = on('start-study'), answers = on('reading');
    if (study) start(study.dataset.startStudy, study.dataset.resume);
    else if (on('cancel-study')) cancel();
    else if (answers) openReading(answers.dataset);
    else if (on('reading-every')) { Object.assign(reading, { every: !reading.every, shown: PAGE }); render(); }
    else if (on('reading-more')) { reading.shown += PAGE; render(); }
    else if (on('reading-close')) {
      const { id } = reading;
      reading = null;
      render();
      host.querySelector(`[data-reading="${id}"]`)?.focus();
    }
  });
  host.addEventListener('change', (event) => {
    if (!event.target.closest('[data-reading-reader]')) return;
    Object.assign(reading, { reader: event.target.value, shown: PAGE });
    render();
  });

  // The list of every run reads the same answer.
  window.rushStudies = new Promise((resolve) => {
    if (window.rushApiOnReady) window.rushApiOnReady((api) => resolve(api?.available === false ? null : load()));
    else resolve(null);
  });
})();

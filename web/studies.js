// Run page: studies agreed in advance. The server owns every setting (scripts/studies.json), so the
// page only names a study, states its limit and shows what came back. GET /api/studies returns
// {running, day, studies, records}. Every step links to its record. A direct reading and a final
// reading have no page of their own, so their answers open here (study-readings.js).
(() => {
  'use strict';
  const host = document.getElementById('agreedStudies');
  const demo = window.rushActiveDemo?.()?.id;
  if (!host || !['genai', 'mnist'].includes(demo)) return;
  const POLL_MS = 6000, PAGE = 40;
  const AREAS = { Generative_AI: 'GenAI images', MNIST_Digits: 'MNIST digits', Flagged_Digits: 'Digits, hidden rule' };
  const here = window.rushActiveDemo().policyGraph.area;
  const STOPPED = {
    canceled: 'Canceled', cost_cap: 'Stopped at its spending limit', step_failed: 'Stopped, a step failed',
    worker_ended: 'Ended early'
  };
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const dollars = (n) => `$${Number(n).toFixed(Number.isInteger(n) ? 0 : 2)}`;
  // A false alarm rate of 0.2% must not read as 0%.
  const pct = (n) => (Number.isFinite(n) ? `${Number((n * 100).toFixed(1))}%` : '—');
  const day = (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  const clock = (iso) => new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  const label = (value) => ({ gen_ai: 'AI', not_gen_ai: 'Photo', flag: 'Flag', no_flag: 'No flag' }[value] || value);
  const count = (n) => Number(n).toLocaleString('en-US');
  let data = null, message = '', timer = 0, starting = false;
  // The direct reading on screen: {id, study, run, error, every, shown}.
  let reading = null;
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
        <p>${study.resume ? 'The last run stopped early. Its finished steps keep their results.'
          : `About ${dollars(study.estimate_usd)}. It stops ${limit(study.cap_usd)}.`}</p>
        ${note ? `<p>${note}</p>` : `${study.resume ? startButton(study, 'Continue', study.resume) : ''}${startButton(study, study.resume ? 'Start again' : 'Start')}`}
      </div></article>`;
  }

  // The day's limit covers every paid call on this server. A smaller cap belongs to the study itself.
  const daily = (cap) => Boolean(data.day) && cap >= data.day.limit_usd;
  const limit = (cap) => (daily(cap) ? `if the day’s spending reaches ${dollars(cap)}` : `at ${dollars(cap)}`);

  // Going on with a stopped run spends what is left of its cap.
  function startButton(study, word, resume = null) {
    const amount = daily(study.cap_usd) ? (resume ? '' : `, about ${dollars(study.estimate_usd)}`)
      : `, up to ${dollars(resume ? resume.left_usd : study.cap_usd)}`;
    return `<button type="button" class="ui-btn${resume || !study.resume ? ' ui-btn--primary' : ''}" data-start-study="${esc(study.id)}"${
      resume ? ` data-resume="${esc(resume.study_id)}"` : ''}${starting ? ' disabled' : ''}>${word}${amount}</button>`;
  }

  function dayHtml() {
    if (!data.day) return '';
    const { spent_usd: spent, limit_usd: most } = data.day;
    return `<div class="study-day"><p><b>${window.rushSpend.money(spent, 1)}</b> spent today of the ${dollars(most)} daily limit for all paid calls.</p>
      <span class="spend-bar" aria-hidden="true"><i style="width:${Math.min(100, (spent / most) * 100).toFixed(1)}%"></i></span></div>`;
  }

  // One table per dataset and image set. The final images, read once, come first.
  function resultsHtml(results) {
    const sets = [...new Set(results.map((r) => `${r.area}|${r.images || 'validation'}`))].map((key) => key.split('|'))
      .sort(([a, x], [b, y]) => (b === here) - (a === here) || (y === 'final') - (x === 'final'));
    return sets.map(([area, images]) => {
      // Policies of one reader sit together, and a second reading sits under its first.
      const found = results.filter((r) => r.area === area && (r.images || 'validation') === images);
      const readers = [...new Set(found.map((r) => r.reader))], policies = [...new Set(found.map((r) => r.policy))];
      const rank = (r) => readers.indexOf(r.reader) * policies.length + policies.indexOf(r.policy);
      const rows = [...found].sort((a, b) => rank(a) - rank(b) || a.reading - b.reading);
      const several = policies.length > 1;
      const again = rows.some((r) => Number.isInteger(r.changed));
      return `<div class="study-table"><table><caption>${esc(AREAS[area] || area)} · ${count(rows[0].n)} ${esc(images)} images</caption>
        <thead><tr><th scope="col">Reader</th>${several ? '<th scope="col">Policy</th>' : ''}
          <th scope="col">Right</th><th scope="col">Recall</th><th scope="col">FPR</th>${again ? '<th scope="col">Changed</th>' : ''}</tr></thead>
        <tbody>${rows.map((r) => `<tr${r.reading > 1 ? ' class="is-again"' : ''}><th scope="row">${r.reading > 1 ? `<span class="ui-sr">${esc(readerName(r.reader))}, </span>Reading ${esc(r.reading)}` : esc(readerName(r.reader))}</th>${several ? `<td>${esc(r.policy)}</td>` : ''}
          <td>${esc(r.right)}</td><td>${pct(r.recall)}</td><td>${pct(r.fpr)}</td>${
          again ? `<td>${Number.isInteger(r.changed) ? r.changed : '—'}</td>` : ''}</tr>`).join('')}</tbody></table>${
        again ? '<p>Changed counts the answers that differ from the first reading.</p>' : ''}</div>`;
    }).join('');
  }

  function stepHtml(step, study, waiting) {
    const word = { completed: 'Done', running: 'Running', waiting, stopped: 'Stopped' }[step.status] || step.status;
    const query = window.rushAreaQuery(step.area);
    const answers = (id, text) => `<button type="button" class="ui-btn ui-btn--sm" data-reading="${esc(id)}" data-study-id="${esc(study)}" aria-expanded="${reading?.id === id}">${esc(text)}</button>`;
    const linksOf = (part) => (part.records || []).map(({ kind, id, reader }) => {
      if (kind === 'direct') return answers(id, `Every answer: ${readerName(reader).split(' · ')[0]}`);
      if (kind === 'judges') return answers(id, 'Every answer');
      if (kind === 'final') return answers(id, 'Every image and reader');
      if (kind === 'tree') return `<a href="?${query}&tree=${encodeURIComponent(id)}#policy-tree">Tree and its questions</a>`;
      const to = `?${query}&run=${encodeURIComponent(id)}`;
      return `<a href="${to}#run-history">Run record</a><a href="${to}#summary">Every image and judge</a>`;
    }).join('');
    const links = linksOf(step);
    const earlier = (step.earlier_tries || []).map((part) => `<div class="study-earlier"><span>An earlier try stopped · ${
      window.rushSpend.money(part.cost_usd || 0, 1)}</span>${linksOf(part)}</div>`).join('');
    // Together these two say exactly which images were read.
    const images = step.split_fingerprint && step.manifest_sha256
      ? `<small>Image split <code>${esc(step.split_fingerprint.slice(0, 12))}</code>, image list <code>${esc(step.manifest_sha256.slice(0, 12))}</code></small>` : '';
    return `<li><b>${esc(step.title)}</b><span>${esc(word)}${step.cost_usd ? ` · ${window.rushSpend.money(step.cost_usd, 1)}` : ''}</span>
      ${window.rushStudyVerdicts.growth(step, readerName)}${links ? `<div>${links}</div>` : ''}${earlier}${images}</li>`;
  }

  function answersHtml() {
    const { run, id, every, shown } = reading;
    const wrong = run.answers.filter((a) => a.answer !== a.truth);
    const unanswered = wrong.filter((a) => a.answer === null).length;
    const list = every ? [...wrong, ...run.answers.filter((a) => a.answer === a.truth)] : wrong;
    const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;
    const facts = [
      ['Model', run.provider_model], ['Asked', run.started_at && `${clock(run.started_at)} to ${clock(run.finished_at)}`],
      ['Calls', Number.isInteger(run.calls) && `${count(run.calls)}, one image each`],
      ['Cost', Number.isFinite(run.known_cost_usd) && `${window.rushSpend.money(run.known_cost_usd)} at $${run.price_input_per_mtok_usd} per million input tokens`],
      ['Rule', run.plain_rule], ['Record', id]
    ].filter(([, value]) => value);
    return `<p>${count(run.answers.length - wrong.length)} right, ${count(wrong.length - unanswered)} wrong${unanswered ? `, ${count(unanswered)} without an answer` : ''}.</p>
      <dl>${facts.map(([name, value]) => `<div><dt>${name}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>
      ${run.question ? `<details><summary>The exact question</summary><p>${esc(run.question.instructions)}</p>
        <ul>${(run.question.choices || []).map((c) => `<li><b>${esc(c.value)}</b> ${esc(c.description)}</li>`).join('')}</ul></details>` : ''}
      <div class="reading-tools"><button type="button" class="ui-btn ui-btn--sm" data-reading-every aria-pressed="${every}">${every ? 'Show only wrong answers' : `Show all ${plural(run.answers.length, 'answer')}`}</button>
        <a href="/api/studies/readings/${esc(id)}" download="${esc(id)}.json">Download as JSON</a></div>
      ${list.length ? `<ul class="reading-answers">${list.slice(0, shown).map((a) => `<li${a.answer === a.truth ? '' : ' class="is-wrong"'}>
        ${a.repo_rel_path ? `<img src="/api/thumbnail?path=${encodeURIComponent(a.repo_rel_path)}" alt="" loading="lazy">` : ''}
        <span>${a.answer === null ? `No answer${a.error ? ` (${esc(String(a.error).replace(/_/g, ' '))})` : ''}` : `Said <b>${esc(label(a.answer))}</b>${Number.isFinite(a.confidence) ? `, ${pct(a.confidence)} sure` : ''}`}</span>
        <span>Label <b>${esc(label(a.truth))}</b></span><small>${esc(a.image_id)}</small></li>`).join('')}</ul>` : '<p>Every answer is right.</p>'}
      ${list.length > shown ? `<button type="button" class="ui-btn" data-reading-more>Show ${count(Math.min(PAGE, list.length - shown))} more of ${count(list.length)}</button>` : ''}`;
  }

  function readingHtml(record) {
    if (reading?.study !== record.study_id) return '';
    const entry = record.steps.flatMap((s) => [s, ...(s.earlier_tries || [])].flatMap((part) => (part.records || []).map((r) => ({ ...r, area: s.area }))))
      .find((r) => r.id === reading.id);
    if (!entry) return '';
    return `<section class="study-reading" aria-labelledby="studyReadingTitle">
      <header><h3 id="studyReadingTitle" tabindex="-1">${esc(readerName(entry.reader))} on ${esc(AREAS[entry.area] || entry.area)}</h3>
        <button type="button" class="ui-btn ui-btn--sm" data-reading-close>Close</button></header>
      ${reading.error ? `<p>${esc(reading.error)}</p>` : reading.run ? answersHtml() : '<p>Loading…</p>'}</section>`;
  }

  // Steps that answer one question together share a heading, such as one hidden rule.
  function groupsHtml(record, waiting) {
    const groups = [...new Set(record.steps.map((s) => s.group || ''))];
    return groups.map((group) => {
      const mine = (item) => (item.group || '') === group;
      const steps = record.steps.filter(mine);
      const inner = `${steps.map((s) => window.rushStudyVerdicts.final(s, readerName)).join('')}
        ${resultsHtml((record.results || []).filter(mine))}
        <div class="study-steps"><h4>What ran</h4><ol>${steps.map((s) => stepHtml(s, record.study_id, waiting)).join('')}</ol></div>`;
      return group ? `<section class="study-group"><h3>${esc(group)}</h3>${inner}</section>` : inner;
    }).join('');
  }

  function recordHtml(record, at) {
    const running = record.status === 'running';
    const step = record.steps.findIndex((s) => s.status === 'running');
    const state = running ? `Running, step ${Math.max(0, step) + 1} of ${record.steps.length}`
      : record.status === 'completed' ? 'Finished' : STOPPED[record.stop_reason] || 'Stopped';
    const open = opened.get(record.study_id) ?? (running || at === 0);
    return `<details class="study-record" data-study="${esc(record.study_id)}"${open ? ' open' : ''}>
      <summary><b>${esc(record.title)}</b><span>${esc(day(record.started_at))} · ${esc(state)}</span>
        <span class="study-cost">${window.rushSpend.money(record.cost_usd_total || 0, 1)}${daily(record.cap_usd) ? '' : ` of ${dollars(record.cap_usd)}`}</span></summary>
      <div class="study-body">
        ${running ? '<button type="button" class="ui-btn" data-cancel-study>Cancel this study</button>' : ''}
        ${groupsHtml(record, running ? 'Waiting' : 'Not run')}
        ${readingHtml(record)}
        ${window.rushSpend.html(record.spend)}
        <p class="study-id">Record <code>${esc(record.study_id)}</code>${record.git_commit ? `, run by <a href="https://github.com/attdobi/RUSH/commit/${encodeURIComponent(record.git_commit)}" target="_blank" rel="noopener">code version <code>${esc(record.git_commit.slice(0, 7))}</code></a>` : ''}</p>
      </div></details>`;
  }

  function render() {
    const { studies = [], records = [] } = data || {};
    host.hidden = !studies.length && !records.length;
    if (host.hidden) return;
    const markup = `<header><h2>Agreed studies</h2>
        <p>Each one runs a fixed plan under a spending limit. Nothing here can be changed from the page.</p></header>
      ${dayHtml()}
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

  async function start(id, resume) {
    const study = data.studies.find((s) => s.id === id);
    if (!study || starting) return;
    // Asked every time, so one tap never spends money.
    const code = await window.rushAskLaunchCode(resume
      ? `${study.title} goes on and stops ${daily(study.cap_usd) ? limit(study.cap_usd) : `after ${dollars(study.resume.left_usd)} more`}. Enter the password to continue it.`
      : `${study.title} costs about ${dollars(study.estimate_usd)} and stops ${limit(study.cap_usd)}. Enter the password to start it.`);
    if (!code) return;
    starting = true;
    message = 'Starting…';
    render();
    try {
      await window.rushApiPostJson('/api/studies/start', { study: id, ...(resume ? { resume } : {}), allow_spend: true, launch_pin: code });
      message = `${study.title} ${resume ? 'goes on' : 'started'}. This page follows it.`;
      data.running = true;
    } catch (error) {
      message = `It did not start. ${error?.message || error}`;
    }
    starting = false;
    render();
    timer = window.setTimeout(load, 1500);
  }

  async function openReading(id, study) {
    if (reading?.id === id) { reading = null; render(); return; }
    const mine = reading = { id, study, run: null, error: '', every: false, shown: PAGE };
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
    else if (answers) openReading(answers.dataset.reading, answers.dataset.studyId);
    else if (on('reading-every')) { Object.assign(reading, { every: !reading.every, shown: PAGE }); render(); }
    else if (on('reading-more')) { reading.shown += PAGE; render(); }
    else if (on('reading-close')) { reading = null; render(); }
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

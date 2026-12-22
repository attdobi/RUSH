// Run page: studies agreed in advance. The server owns every setting (scripts/studies.json), so the
// page only names a study, states its cap and shows what came back. GET /api/studies returns
// {running, studies, records}. Every step links to its record. Two kinds of reading have no page of
// their own: a direct reading, and what the judges had answered when a step stopped. For those
// GET /api/studies/readings/<id> lists the answers here, wrong ones first.
(() => {
  'use strict';
  const host = document.getElementById('agreedStudies');
  const demo = window.rushActiveDemo?.()?.id;
  if (!host || !['genai', 'mnist'].includes(demo)) return;
  const POLL_MS = 6000, PAGE = 40;
  const AREAS = { Generative_AI: 'GenAI images', MNIST_Digits: 'MNIST digits' };
  const here = demo === 'mnist' ? 'MNIST_Digits' : 'Generative_AI';
  const STOPPED = {
    canceled: 'Canceled', cost_cap: 'Stopped at its spending cap', step_failed: 'Stopped, a step failed',
    worker_ended: 'Ended early'
  };
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const dollars = (n) => `$${Number(n).toFixed(Number.isInteger(n) ? 0 : 2)}`;
  // A false alarm rate of 0.02% must not read as 0%.
  const pct = (n) => (Number.isFinite(n) ? `${Number((n * 100).toFixed(n < 0.01 ? 2 : 1))}%` : '—');
  const day = (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  const clock = (iso) => new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  const label = (value) => ({ gen_ai: 'AI', not_gen_ai: 'Photo' }[value] || value);
  const count = (n) => Number(n).toLocaleString('en-US');
  const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;
  let data = null, message = '', timer = 0, starting = false;
  // The reading on screen: {id, study, run, error, every, shown}.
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
          : `About ${dollars(study.estimate_usd)}. It stops at ${dollars(study.cap_usd)}.`}</p>
        ${note ? `<p>${note}</p>` : `${study.resume ? startButton(study, 'Continue', study.resume) : ''}${startButton(study, study.resume ? 'Start again' : 'Start')}`}
      </div></article>`;
  }

  // Going on with a stopped run spends what is left of its cap.
  function startButton(study, word, resume = null) {
    return `<button type="button" class="ui-btn${resume || !study.resume ? ' ui-btn--primary' : ''}" data-start-study="${esc(study.id)}"${
      resume ? ` data-resume="${esc(resume.study_id)}"` : ''}${starting ? ' disabled' : ''}>${word}, up to ${dollars(resume ? resume.left_usd : study.cap_usd)}</button>`;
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
      const open = (r) => (!r.unanswered ? '' : `<small>${r.reader === 'panel' ? plural(r.unanswered, 'tie') : `${count(r.unanswered)} not answered`}</small>`);
      return `<div class="study-table"><table><caption>${esc(AREAS[area] || area)} · ${rows[0].n.toLocaleString('en-US')} validation images</caption>
        <thead><tr><th scope="col">Reader</th>${several ? '<th scope="col">Policy</th>' : ''}
          <th scope="col">Right</th><th scope="col">Recall</th><th scope="col">FPR</th>${again ? '<th scope="col">Changed</th>' : ''}</tr></thead>
        <tbody>${rows.map((r) => `<tr${r.reading > 1 ? ' class="is-again"' : ''}><th scope="row">${r.reading > 1 ? `<span class="ui-sr">${esc(readerName(r.reader))}, </span>Reading ${esc(r.reading)}` : esc(readerName(r.reader))}${open(r)}</th>${several ? `<td>${esc(r.policy)}</td>` : ''}
          <td>${esc(r.right)}</td><td>${pct(r.recall)}</td><td>${pct(r.fpr)}</td>${
          again ? `<td>${Number.isInteger(r.changed) ? r.changed : '—'}</td>` : ''}</tr>`).join('')}</tbody></table>${
        again ? '<p>Changed counts the answers that differ from the first reading.</p>' : ''}${
        rows.some((r) => r.unanswered) ? '<p>A tie or a missing answer is never counted as right.</p>' : ''}</div>`;
    }).join('');
  }

  function stepHtml(step, study, waiting) {
    const word = { completed: 'Done', running: 'Running', waiting, stopped: 'Stopped' }[step.status] || step.status;
    const area = step.area === 'MNIST_Digits' ? 'mnist' : 'genai';
    const answers = (id, words) => `<button type="button" class="ui-btn ui-btn--sm" data-reading="${esc(id)}" data-study-id="${esc(study)}" aria-expanded="${reading?.id === id}">${words}</button>`;
    const linksOf = (part, stopped) => (part.records || []).map(({ kind, id, reader }) => {
      if (kind === 'direct') return answers(id, `Every answer: ${esc(readerName(reader).split(' · ')[0])}`);
      const to = `?demo=${area}&run=${encodeURIComponent(id)}`;
      // The results page needs a scored run. A stopped one has only its answers so far.
      return `<a href="${to}#run-history">Run record</a>${stopped ? answers(id, 'What the judges answered') : `<a href="${to}#summary">Every image and judge</a>`}`;
    }).join('');
    const links = linksOf(step, step.status === 'stopped');
    const earlier = (step.earlier_tries || []).map((part) => `<div class="study-earlier"><span>An earlier try stopped · ${
      window.rushSpend.money(part.cost_usd || 0, 1)}</span>${linksOf(part, true)}</div>`).join('');
    // Together these two say exactly which images were read.
    const images = step.split_fingerprint && step.manifest_sha256
      ? `<small>Image split <code>${esc(step.split_fingerprint.slice(0, 12))}</code>, image list <code>${esc(step.manifest_sha256.slice(0, 12))}</code></small>` : '';
    return `<li><b>${esc(step.title)}</b><span>${esc(word)}${step.cost_usd ? ` · ${window.rushSpend.money(step.cost_usd, 1)}` : ''}</span>
      ${links ? `<div>${links}</div>` : ''}${earlier}${images}</li>`;
  }

  // The model's own probability for its answer. A service's separate confidence value can be on
  // another scale: OpenAI's says how far the probability is above a guess.
  const sure = (a) => a.probabilities?.[a.answer];

  const picture = (a) => (a.repo_rel_path ? `<img src="/api/thumbnail?path=${encodeURIComponent(a.repo_rel_path)}" alt="" loading="lazy">` : '');
  // The wrong answers, or all of them with the wrong ones first, a page at a time.
  function listHtml(isRight, card) {
    const { run, id, every, shown } = reading;
    const wrong = run.answers.filter((a) => !isRight(a));
    const list = every ? [...wrong, ...run.answers.filter(isRight)] : wrong;
    return `<div class="reading-tools"><button type="button" class="ui-btn ui-btn--sm" data-reading-every aria-pressed="${every}">${every ? 'Show only wrong answers' : `Show all ${plural(run.answers.length, run.judges ? 'image' : 'answer')}`}</button>
        <a href="/api/studies/readings/${esc(id)}" download="${esc(id)}.json">Download as JSON</a></div>
      ${list.length ? `<ul class="reading-answers${run.judges ? ' is-judged' : ''}">${list.slice(0, shown).map((a) => `<li${isRight(a) ? '' : ' class="is-wrong"'}>${picture(a)}
        ${card(a)}<small>${esc(a.image_id)}</small></li>`).join('')}</ul>` : '<p>Every answer is right.</p>'}
      ${list.length > shown ? `<button type="button" class="ui-btn" data-reading-more>Show ${count(Math.min(PAGE, list.length - shown))} more of ${count(list.length)}</button>` : ''}`;
  }

  // A step that stopped: how far each judge got, then every image with each judge's words.
  function judgedHtml() {
    const { run } = reading;
    const { answers, judges } = run;
    const right = (a, judge) => a.judges[judge]?.label === a.truth;
    const missing = judges.map((judge) => [judge, answers.filter((a) => !a.judges[judge]).length]).filter(([, n]) => n);
    return `<p>${missing.length ? `${missing.map(([judge, n]) => `${esc(readerName(judge))} left ${plural(n, 'image')} without an answer.`).join(' ')} ` : ''}The step stopped before it scored this reading, so it has no result for the panel.</p>
      <div class="study-table"><table><thead><tr><th scope="col">Judge</th><th scope="col">Answered</th><th scope="col">Right</th></tr></thead>
        <tbody>${judges.map((judge) => `<tr><th scope="row">${esc(readerName(judge))}</th><td>${count(answers.filter((a) => a.judges[judge]).length)} of ${count(answers.length)}</td><td>${
          count(answers.filter((a) => right(a, judge)).length)}</td></tr>`).join('')}</tbody></table></div>
      ${listHtml((a) => judges.every((judge) => right(a, judge)), (a) => `<span>Label <b>${esc(label(a.truth))}</b></span>
        ${judges.map((judge) => {
          const vote = a.judges[judge];
          return `<p${right(a, judge) ? '' : ' class="is-off"'}>${esc(readerName(judge))}: <b>${vote ? esc(label(vote.label)) : 'No answer'}</b>${vote?.justification ? ` <i>${esc(vote.justification)}</i>` : ''}</p>`;
        }).join('')}`)}`;
  }

  function answersHtml() {
    const { run, id } = reading;
    if (run.judges) return judgedHtml();
    const isRight = (a) => a.answer === a.truth;
    const wrong = run.answers.filter((a) => !isRight(a));
    const unanswered = wrong.filter((a) => a.answer === null).length;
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
      ${listHtml(isRight, (a) => `<span>${a.answer === null ? `No answer${a.error ? ` (${esc(String(a.error).replace(/_/g, ' '))})` : ''}` : `Said <b>${esc(label(a.answer))}</b>${Number.isFinite(sure(a)) ? `, probability ${pct(sure(a))}` : ''}`}</span>
        <span>Label <b>${esc(label(a.truth))}</b></span>`)}`;
  }

  function readingHtml(record) {
    if (reading?.study !== record.study_id) return '';
    const entry = record.steps.flatMap((s) => [s, ...(s.earlier_tries || [])].flatMap((part) => (part.records || []).map((r) => ({ ...r, area: s.area }))))
      .find((r) => r.id === reading.id);
    if (!entry) return '';
    return `<section class="study-reading" aria-labelledby="studyReadingTitle">
      <header><h3 id="studyReadingTitle" tabindex="-1">${entry.reader ? esc(readerName(entry.reader)) : 'The judges'} on ${esc(AREAS[entry.area] || entry.area)}</h3>
        <button type="button" class="ui-btn ui-btn--sm" data-reading-close>Close</button></header>
      ${reading.error ? `<p>${esc(reading.error)}</p>` : reading.run ? answersHtml() : '<p>Loading…</p>'}</section>`;
  }

  function recordHtml(record, at) {
    const running = record.status === 'running';
    const step = record.steps.findIndex((s) => s.status === 'running');
    const state = running ? `Running, step ${Math.max(0, step) + 1} of ${record.steps.length}`
      : record.status === 'completed' ? 'Finished' : STOPPED[record.stop_reason] || 'Stopped';
    const open = opened.get(record.study_id) ?? (running || at === 0);
    return `<details class="study-record" data-study="${esc(record.study_id)}"${open ? ' open' : ''}>
      <summary><b>${esc(record.title)}</b><span>${esc(day(record.started_at))} · ${esc(state)}</span>
        <span class="study-cost">${window.rushSpend.money(record.cost_usd_total || 0, 1)} of ${dollars(record.cap_usd)}</span></summary>
      <div class="study-body">
        ${running ? '<button type="button" class="ui-btn" data-cancel-study>Cancel this study</button>' : ''}
        ${resultsHtml(record)}
        <div class="study-steps"><h3>What ran</h3><ol>${record.steps.map((s) => stepHtml(s, record.study_id, running ? 'Waiting' : 'Not run')).join('')}</ol></div>
        ${readingHtml(record)}
        ${window.rushSpend.html(record.spend)}
        <p class="study-id">Record <code>${esc(record.study_id)}</code>${record.git_commit ? `, run by ${version(record.git_commit)}` : ''}${
          (record.resumed || []).map((r) => (r.git_commit ? `, continued ${esc(clock(r.at))} by ${version(r.git_commit)}` : '')).join('')}</p>
      </div></details>`;
  }

  const version = (commit) => `<a href="https://github.com/attdobi/RUSH/commit/${encodeURIComponent(commit)}" target="_blank" rel="noopener">code version <code>${esc(commit.slice(0, 7))}</code></a>`;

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

  async function start(id, resume) {
    const study = data.studies.find((s) => s.id === id);
    if (!study || starting) return;
    // Asked every time, so one tap never spends money.
    const code = await window.rushAskLaunchCode(resume
      ? `${study.title} can spend up to ${dollars(study.resume.left_usd)} more. Enter the password to continue it.`
      : `${study.title} can spend up to ${dollars(study.cap_usd)}. Enter the password to start it.`);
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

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
  const { esc, count, plural, dollars, pct, day, clock, capital, area: areaName, readerName, soFar, refill, agreed, oneMethod, aside, METHOD, labelers } = window.rushStudyFormat;
  const { PAGE } = window.rushStudyReadings;
  const here = window.rushActiveDemo().policyGraph.area;
  const STOPPED = {
    canceled: 'Canceled', cost_cap: 'Stopped at its spending limit', step_failed: 'Stopped, a step failed',
    worker_ended: 'Ended early'
  };
  // begun: the study that was just started, until its record is there.
  let data = null, message = '', timer = 0, starting = false, begun = '';
  // The reading on screen: {id, study, stopped, run, error, every, shown, reader}.
  let reading = null;
  // Everything on record, added up when the reader asks: {spend} or {error}.
  let allTime = null;
  // Small paid tests that prepared a study and ran outside the site: side-tests.json, or null.
  let side = null;
  const src = document.currentScript?.src;
  if (src) fetch(new URL('side-tests.json' + new URL(src).search, src), { mode: 'same-origin' }).then((r) => (r.ok ? r.json() : null))
    .then((found) => { side = found; if (data) render(); }).catch(() => {});

  const AGENTS = { judge: 'judge', drafter: 'drafter', decider: 'decider' };
  function sideHtml() {
    const cost = (c) => `${c.model ? readerName(c.model) : `${{ google: 'Google', openai: 'OpenAI' }[c.provider] || c.provider} models`} as ${AGENTS[c.agent] || esc(c.agent)} ${window.rushSpend.money(c.usd, 1)}`;
    const of = (area) => ({ Generative_AI: 'Photos', MNIST_Digits: 'Digits' }[area] || 'Photos and digits, separately');
    return `<p class="spend-note">These tests prepared the growth rounds. They ran outside the site, so the day’s count above leaves them out.</p>
      <ul class="study-side">${side.tests.map((t) => `<li><b>${esc(t.purpose)}</b> <span>${window.rushSpend.money(t.costs.reduce((sum, c) => sum + c.usd, 0), 1)}</span>
        <small>${esc(of(t.area))} · ${esc(clock(t.from_utc))} · ${t.costs.map((c) => esc(cost(c))).join(', ')}</small></li>`).join('')}</ul>`;
  }

  // The one place for spending in total. One limit covers every paid run on this server, the
  // studies included.
  function dayHtml(records) {
    const { spent_usd: spent, limit_usd: limit, spend } = data.day;
    const fold = (key, title, inner) => `<details><summary data-keep="${key}">${title}</summary>${inner}</details>`;
    const split = (block, title) => window.rushSpend.html([block], { title });
    return `<div class="study-day" role="group" aria-label="Spending in total">
      <p><b>${window.rushSpend.money(spent, 1)}</b> spent today. All paid runs share a limit of ${dollars(limit)} a day.</p>
      <span class="spend-bar" aria-hidden="true"><i style="width:${Math.min(100, (spent / limit) * 100).toFixed(1)}%"></i></span>
      ${spent ? fold('today', 'Today, by agent and model', split(spend, 'Today')) : ''}
      ${records.length && !window.rushSideTest ? fold('parts', 'Growing or labeling: what the studies here cost', partsHtml(records)) : ''}
      ${side ? fold('side', `Preparation tests, ${window.rushSpend.money(side.total_usd, 1)}`, sideHtml()) : ''}
      ${fold('all-time', 'All time, both datasets', allTime?.spend ? split(allTime.spend, 'Every run on record')
    : `<p class="spend-note" role="status">${esc(allTime?.error || 'Adding up every run…')}</p>`)}</div>`;
  }

  // What growing cost against labeling, for this dataset's studies. A growth step checks every draft on
  // images, so part of its cost is labeling too. The rest wrote the drafts.
  const EARLIER = 'The earlier experiment';
  const PARTS = { graph: 'Growing graphs', tree: 'Growing trees', label: 'Labeling with the simple question', final: 'Final tests', again: 'Tries that broke off' };
  function partsHtml(records) {
    const partOf = (s) => (s.kind === 'final' || s.kind === 'tree' ? s.kind : s.kind === 'graph' && (s.growth || s.progress) ? 'graph' : 'label');
    const steps = records.flatMap((r) => r.steps.flatMap((s) => [s, ...(s.earlier_tries || [])].map((run) => ({ part: run === s ? partOf(s) : 'again', of: [oneMethod, agreed, aside].findIndex((one) => one(r)), usd: run.cost_usd || 0,
      wrote: (run.spend?.rows || []).filter((row) => row.role === 'drafter').reduce((sum, row) => sum + row.cost_usd, 0) }))));
    // Reading is the total less the drafts. Such a difference can miss zero by a hair, so it is cut to a millionth of a dollar.
    const sum = (list, of) => window.rushSpend.money(Math.max(0, Number(list.reduce((all, one) => all + of(one), 0).toFixed(6))), 1);
    const row = (name, list, head = false) => `<tr${head ? ' class="is-sum"' : ''}><th scope="row">${name}</th><td>${sum(list, (s) => s.usd - s.wrote)}</td><td>${sum(list, (s) => s.wrote)}</td><td>${sum(list, (s) => s.usd)}</td></tr>`;
    const block = (title, list) => (list.length ? `<tbody><tr class="is-reader"><th scope="rowgroup" colspan="4">${title}</th></tr>${
      Object.entries(PARTS).map(([part, name]) => [name, list.filter((s) => s.part === part)]).filter(([, own]) => own.some((s) => s.usd)).map(([name, own]) => row(name, own)).join('')}${row('Together', list, true)}</tbody>` : '');
    const outside = records.filter(aside), blockOf = (at, title) => block(title, steps.filter((s) => s.of === at));
    return `<div class="study-table is-costs"><table><caption>All studies on ${esc(areaName(here))}</caption><thead><tr><th scope="col">What was paid for</th><th scope="col">Reading images</th><th scope="col">Writing drafts</th><th scope="col">Total</th></tr></thead>
      ${blockOf(0, METHOD)}${blockOf(1, records.some(oneMethod) ? EARLIER : 'The agreed experiment')}${blockOf(2, `Side tests, labeled by ${esc(labelers(outside))}`)}</table>
      <p>Every draft is checked on images before it is kept. That reading stands under growing. A step that broke off was run again, and both tries were paid. Preparation tests are not in this table.</p></div>`;
  }

  async function addUp() {
    if (allTime && !allTime.error) return;
    allTime = {};
    render();
    try {
      allTime = await window.rushApiGetJson('/api/spending');
    } catch {
      allTime = { error: 'The runs could not be added up. Close this and open it again to retry.' };
    }
    render();
  }

  // Parts that belong together share a heading, such as one hidden rule.
  const grouped = (steps, html) => [...new Set(steps.map((s) => s.group || ''))].map((group) => html(group, steps.filter((s) => (s.group || '') === group))).join('');

  function studyHtml(study) {
    const button = (word, from) => `<button type="button" class="ui-btn${from || !(resume || done) ? ' ui-btn--primary' : ''}" data-start-study="${esc(study.id)}"${
      from ? ` data-resume="${esc(from)}"` : ''}${starting ? ' disabled' : ''}>${word}</button>`;
    const [newest] = (data.records || []).filter((r) => r.study === study.id);
    const { tested, nothingToTest } = window.rushStudyVerdicts, nothing = Boolean(newest) && nothingToTest(newest), part = Boolean(newest) && tested(newest);
    const done = newest?.status === 'completed' || nothing || part, now = newest?.status === 'running';
    const resume = nothing ? null : study.resume;
    const start = `${done ? 'Run again' : resume ? 'Start again' : 'Start'}, about ${dollars(study.estimate_usd)}`;
    const wait = study.waits_for ? `This waits for ${esc(study.waits_for)}.`
      : !study.ready ? 'The images for this study are not on this server yet.'
      : study.id === begun ? 'This study is starting.'
      : study.blocked ? 'Another run on this dataset is in progress. This can start when it ends.'
        : data.day.reached ? 'Today’s limit is reached. This can start after midnight.' : '';
    // What happened to the study comes before what keeps it from starting again.
    const see = now || done ? `<button type="button" class="ui-btn" data-see-record="${esc(newest.study_id)}">${now ? 'Follow it' : 'See the results'}</button>` : '';
    const note = now ? 'This study is running.' : done ? `Finished${nothing ? ', nothing grew' : ''}, started ${esc(day(newest.started_at))}.${part ? ' Not every model read the final images.' : ''}` : wait;
    const again = now || wait ? '' : button(start);
    return `<article class="study-card" data-study="${esc(study.id)}">
      <div><h3>${esc(study.title)}</h3><p>${esc(study.asks)}</p>
        <details><summary data-keep="steps">${plural(study.steps.length, 'step')}${study.others ? ` here, ${study.others} on the other dataset` : ''}</summary>${grouped(study.steps, (group, steps) => `${
          group ? `<p>${esc(group)}</p>` : ''}<ol>${steps.map((step) => `<li>${esc(step.title)}</li>`).join('')}</ol>`)}</details></div>
      <div class="study-start">
        ${resume && !part ? '<p>The last run stopped early. Its finished steps keep their results.</p>' : ''}
        ${note ? `<p>${note}</p>` : ''}${see}${again && resume ? button('Continue', resume) : ''}${again}
      </div></article>`;
  }

  // Judges read two sets of images, each in a record of its own.
  const SETS = { training: 'training images', validation: 'validation images' };
  const HALVES = { training: 'first half', validation: 'second half' };

  // Where each kind of record opens. A stopped graph step has no results page, only its answers so far.
  // Judges that left images out were asked again in one more record, `again`.
  function linkHtml({ kind, id, reader, reading: turn }, { again, set }, { area, study, stopped, done }) {
    const answers = (text) => `<button type="button" class="ui-btn ui-btn--sm" data-reading="${esc(id)}" data-study-id="${esc(study)}"${
      stopped ? ' data-stopped' : ''} aria-expanded="${reading?.id === id}">${esc(text)}</button>`;
    const to = (key) => `?${window.rushAreaQuery(area)}&${key}=${encodeURIComponent(id)}`;
    if (kind === 'direct') return answers(`Every answer: ${readerName(reader).split(' · ')[0]}`);
    if (kind === 'judges') return answers([again ? 'What was asked again' : 'Every answer', set, turn && `reading ${turn}`].filter(Boolean).join(', '));
    // The server opens final images only once their reading is complete.
    if (kind === 'final') return done ? answers('Every image and reader') : '';
    if (kind === 'tree') return `<a href="${to('tree')}#policy-tree">Tree and its questions</a>`;
    return `<a href="${to('run')}#run-history">Run record</a>${stopped ? answers('What the judges answered') : `<a href="${to('run')}#summary">Every image and judge</a>`}`;
  }

  function stepHtml(step, study, waiting, told, nothing) {
    const word = nothing && step.kind === 'final' ? 'Not needed, nothing grew' : { completed: 'Done', running: 'Running', waiting, stopped: 'Stopped' }[step.status] || step.status;
    const linksOf = (part, stopped) => (part.records || []).map((record, at, all) => linkHtml(record, {
      again: all.slice(0, at).some((r) => r.reading === record.reading && r.images === record.images),
      set: all.some((r) => r.images !== record.images) && (step.halves ? HALVES : SETS)[record.images]
    }, { area: step.area, study, stopped, done: !stopped && part.status !== 'running' })).join('');
    const links = linksOf(step, step.status === 'stopped');
    const earlier = (step.earlier_tries || []).map((part) => `<div class="study-earlier"><span>An earlier try stopped · ${
      window.rushSpend.money(part.cost_usd || 0, 1)}</span>${linksOf(part, true)}</div>`).join('');
    // Together these two say exactly which images were read.
    const images = step.split_fingerprint && step.manifest_sha256
      ? `<small>Image split <code>${esc(step.split_fingerprint.slice(0, 12))}</code>, image list <code>${esc(step.manifest_sha256.slice(0, 12))}</code></small>` : '';
    // A long growth run can be followed while it grows.
    const { id, of, depth } = step.progress || {};
    const far = of ? ` · ${soFar(step)}${depth ? `, ${depth} deep` : ''}` : '';
    const watch = id ? `<div class="study-links"><a href="?${window.rushAreaQuery(step.area)}&${step.kind === 'tree' ? 'tree' : 'run'}=${encodeURIComponent(id)}#${
      step.kind === 'tree' ? 'policy-tree' : 'run-history'}">Follow this run</a></div>` : '';
    return `<li><b>${esc(step.title)}</b><span>${esc(word)}${far}${step.cost_usd ? ` · ${window.rushSpend.money(step.cost_usd, 1)}` : ''}</span>
      ${window.rushStudyVerdicts.growth(step, told)}${watch}${links ? `<div class="study-links">${links}</div>` : ''}${earlier}${images}</li>`;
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
    const tests = window.rushStudyVerdicts.joined(steps), beside = window.rushStudyVerdicts.beside(tests);
    const inner = `${tests.map((s) => window.rushStudyVerdicts[beside.includes(s) ? 'besideHtml' : 'final'](s, record.results)).join('')}
      ${steps.map((s) => window.rushStudyVerdicts.carried(s, record.results)).join('')}
      ${window.rushStudyVerdicts.tables(results, here, record.steps)}${group ? '' : window.rushStudyVerdicts.looks(record)}
      <div class="study-steps"><h4>What ran</h4><ol>${steps.map((s) => stepHtml(s, record.study_id, waiting, steps.some((one) => one.final), window.rushStudyVerdicts.nothingToTest(record))).join('')}</ol></div>`;
    return group ? `<section class="study-group"><h3>${esc(group)}</h3>${inner}</section>` : inner;
  });

  // A release can write a mark of its own behind the number of the commit. GitHub knows the number alone.
  const version = (commit) => {
    const number = /^[\da-f]{7,40}/.exec(commit)?.[0], name = `code version <code>${esc(commit.slice(0, 7))}</code>`;
    return number ? `<a href="https://github.com/attdobi/RUSH/commit/${number}" target="_blank" rel="noopener">${name}</a>` : name;
  };

  function recordHtml(record, at) {
    const running = record.status === 'running';
    // Steps that don't need each other can run at once.
    const now = record.steps.flatMap((s, i) => (s.status === 'running' ? [i + 1] : []));
    const state = running ? `Running, ${now.length > 1 ? `steps ${now.slice(0, -1).join(', ')} and ${now.at(-1)}` : `step ${now[0] || 1}`} of ${record.steps.length}`
      : record.status === 'completed' ? 'Finished' : window.rushStudyVerdicts.nothingToTest(record) ? 'Finished, nothing grew'
        : window.rushStudyVerdicts.tested(record) ? 'Finished, not read by every model' : STOPPED[record.stop_reason] || 'Stopped';
    return `<details class="study-record" data-study="${esc(record.study_id)}"${running || at === 0 ? ' open' : ''}>
      <summary data-keep="record"><b>${esc(record.title)}</b><span>${esc(day(record.started_at))} · ${esc(state)}</span>
        <span class="study-cost">${window.rushSpend.money(record.cost_usd_total || 0, 1)}</span></summary>
      <div class="study-body">
        ${running ? `<button type="button" class="ui-btn" data-cancel-study="${esc(record.study)}">Cancel this study</button>` : ''}
        ${groupsHtml(record, running ? 'Waiting' : 'Not run')}
        ${readingHtml(record)}
        ${window.rushSpend.html(record.spend)}
        ${record.whole_usd ? `<p class="study-id">This study also read the other dataset. In total it cost ${window.rushSpend.money(record.whole_usd, 1)}.</p>` : ''}
        <p class="study-id">Record <code>${esc(record.study_id)}</code>${record.git_commit ? `, run by ${version(record.git_commit)}` : ''}${
          (record.resumed || []).map((r) => (r.git_commit ? `, continued ${esc(clock(r.at))} by ${version(r.git_commit)}` : '')).join('')}</p>
      </div></details>`;
  }

  // Each dataset is an experiment of its own, so the page holds only its studies, steps, answers and
  // spending. The day's total still counts every run.
  const mine = (part) => !part.area || part.area === here;
  function onShow({ studies = [], records = [] }) {
    return {
      studies: window.rushSideTest ? [] : studies.filter((s) => s.steps.some(mine)).map((s) => ({ ...s, steps: s.steps.filter(mine), others: s.steps.filter((step) => !mine(step)).length })),
      records: records.filter((r) => r.steps.some(mine)).map((r) => {
        const steps = r.steps.filter(mine);
        if (steps.length === r.steps.length) return r;
        const ran = steps.flatMap((s) => [s, ...(s.earlier_tries || [])]);
        return { ...r, steps, results: (r.results || []).filter(mine), whole_usd: r.cost_usd_total, spend: ran.map((s) => s.spend),
          cost_usd_total: ran.reduce((sum, s) => sum + (s.cost_usd || 0), 0) };
      })
    };
  }

  function render() {
    const { studies, records } = onShow(data || {});
    host.hidden = !studies.length && !records.length;
    if (host.hidden) return;
    // The study that ran last comes first, a running one before all others.
    const last = ({ id }) => records.find((r) => r.study === id)?.started_at || '';
    studies.sort((a, b) => last(b).localeCompare(last(a)));
    const ours = records.filter(agreed), outside = records.filter(aside), method = records.filter(oneMethod);
    // A plan that grows nothing names no learner. Then its record says which model labeled.
    const isAside = (plan) => aside(plan) || outside.some((r) => r.study === plan.id);
    const planned = studies.filter((s) => !isAside(s) && !oneMethod(s)), next = studies.filter(oneMethod);
    const markup = `<header><h2>${window.rushSideTest ? 'What the side test ran' : `Agreed studies on ${esc(areaName(here))}`}</h2>
        ${window.rushSideTest ? '' : '<p>Each one runs a fixed plan. Nothing here can be changed from the page.</p>'}</header>
      ${dayHtml(records)}
      ${method.length || next.length ? `<h2 class="study-results">${METHOD}</h2>
        <p>Each model gets the same simple question, the same digits and the same steps. What a graph or a tree learned counts only for what it adds to similar labeled digits alone.</p>
        ${method.map(recordHtml).join('')}${next.map(studyHtml).join('')}
        ${ours.length || planned.length ? `<h2 class="study-results">${EARLIER}</h2>
        <p>These studies began before December 27. Their graphs and trees grew in other ways, so their numbers do not compare with the ones above.</p>` : ''}` : ''}
      ${planned.map(studyHtml).join('')}
      <p class="study-status" role="status">${esc(message)}</p>
      ${ours.length ? `<h${method.length || next.length ? 3 : 2} class="study-results">Results</h${method.length || next.length ? 3 : 2}>${ours.map((r, at) => recordHtml(r, method.length ? 1 : at)).join('')}` : ''}
      ${outside.length || studies.some(isAside) ? `<h2 class="study-results">Side tests, outside the agreed experiment</h2>
        <p>Here ${esc(labelers([...outside, ...studies.filter(aside)]))} labels in place of the cheap models. These studies do not count for the question whether a learned graph or tree beats the simple question.</p>
        ${studies.filter(isAside).map(studyHtml).join('')}${outside.map((r) => recordHtml(r)).join('')}` : ''}`;
    refill(host, markup);
  }

  async function load() {
    window.clearTimeout(timer);
    try {
      data = await window.rushApiGetJson('/api/studies');
      if (!data.running || data.records.some((r) => r.study === begun && r.status === 'running')) begun = '';
    } catch { /* An older server has no studies. Keep what is on screen. */ }
    render();
    window.dispatchEvent(new CustomEvent('rush-studies-changed', { detail: data }));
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
      begun = id;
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

  async function cancel(id) {
    try {
      const { jobs = [] } = await window.rushApiGetJson('/api/jobs?running=1');
      const job = jobs.find((j) => j.kind === 'study' && j.study === id);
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
    else if (on('see-record')) {
      const record = [...host.querySelectorAll('.study-record')].find((el) => el.dataset.study === on('see-record').dataset.seeRecord);
      record.open = true;
      record.scrollIntoView({ block: 'start' });
      record.querySelector('summary').focus({ preventScroll: true });
    }
    else if (on('cancel-study')) cancel(on('cancel-study').dataset.cancelStudy);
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
  host.addEventListener('toggle', ({ target }) => {
    if (target.open && target.firstElementChild?.dataset.keep === 'all-time') addUp();
  }, true);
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

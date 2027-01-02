// Run history: every run of this dataset in one list, newest first. The studies after run 6 ran
// from the command line, so their totals come from study-runs.json (scripts/build_study_runs.py).
// Older graph runs, tree runs and forests come from the site's own run records.
(() => {
  'use strict';
  const host = document.getElementById('allRuns');
  const demo = window.rushActiveDemo?.()?.id;
  if (!host || !['genai', 'mnist'].includes(demo)) return;
  const area = window.rushActiveDemo().policyGraph.area;
  const src = new URL(document.currentScript.src);
  const published = fetch(new URL('study-runs.json' + src.search, src), { mode: 'same-origin' })
    .then((r) => (r.ok ? r.json() : null)).catch(() => null);
  // The tree view reads the spending of its published trees from the same file.
  window.rushStudyRuns = published;
  const SHORT = 6;
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const pct = (n) => `${Number((n * 100).toFixed(1))}%`;
  const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const day = (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  const picker = () => window.rushRunPicker;
  const from = (version) => `starting from ${window.rushStartName(version)}`;
  let studies = [], treeStudies = [], archived = [], archivedTrees = [], agreedStudies = [], baselines = [], rehearsals = [], all = false, ready = false;

  function studyRow(run) {
    const stopped = run.status === 'stopped';
    const steps = stopped ? `Stopped after ${run.steps} of ${plural(run.planned_steps, 'step')}` : plural(run.steps, 'step');
    const setup = run.steps ? `${steps}, ${run.train_batch} training images each, ${from(run.start)}`
      : `Stopped before training, ${from(run.start)}`;
    return {
      id: run.experiment_id, name: `Run #${run.run_number}`, started: run.started_at, cost: run.spend.total_usd,
      setup,
      result: run.panel ? `<b>${run.panel.correct} of ${run.validation_images}</b> right at the start · <span>recall ${pct(run.panel.recall)}</span> · <span>FPR ${pct(run.panel.fpr)}</span>`
        : run.steps ? `Checked on ${run.validation_images} validation images` : '',
      kept: run.kept, trained: run.steps > 0, spend: run.spend,
      link: run.section ? `<a href="${esc(run.section)}">See this study →</a>` : ''
    };
  }
  // How far a run got. A tree run's status also says what stopped it, such as "stopped_budget".
  const running = (e) => ['running', 'open'].includes(e.status);
  const progress = (e, done) => (running(e) ? `Still running, ${done} so far` : /^(stopped|failed)/.test(e.status) ? `Stopped after ${done}` : done);
  function archivedRow(e) {
    const steps = e.cycles_done ?? 0;
    return {
      id: e.experiment_id, name: picker()?.runName?.(e) || `Run #${e.run_number}`, started: e.started_at, cost: e.cost_usd_total,
      setup: e.k_max === 0 ? `Read ${window.rushStartName(e.base_version)}, tried to learn nothing`
        : `${progress(e, plural(steps, 'step'))}, ${e.batch_n ?? '—'} training images each, ${from(e.base_version)}`,
      result: '', kept: e.accepted ?? 0, trained: e.k_max !== 0 && !running(e), spend: null, record: '/api/experiments/',
      link: `<button type="button" class="ui-btn" data-open-run="${esc(e.experiment_id)}">Open the full record</button>`
    };
  }
  function treeStudyRow(study) {
    const cost = study.runs.reduce((sum, r) => sum + r.spend.total_usd, 0);
    return {
      id: study.runs[0].experiment_id, name: study.runs.length > 1 ? 'Tree study' : 'Tree check', started: study.started_at,
      cost, setup: study.label, result: study.runs.length > 1 ? plural(study.runs.length, 'run') : '', trained: false,
      spend: study.runs.map((r) => r.spend), link: `<a href="${esc(study.section)}">See this study →</a>`
    };
  }
  function archivedTreeRow(e) {
    const forest = Boolean(e.forest_id);
    const id = e.forest_id || e.experiment_id;
    const rounds = e.cycles_done ?? e.k_max;
    return {
      id, name: forest ? 'Tree forest' : 'Tree run', started: e.started_at, cost: e.cost_usd_total,
      setup: forest ? `${running(e) ? 'Still running, ' : ''}${plural(e.n_trees, 'tree')} grown apart, then merged`
        : `${progress(e, plural(rounds ?? 0, 'round'))}${e.batch_n ? `, ${e.batch_n} training images each` : ''}`,
      result: '', kept: e.n_accepted ?? 0, trained: !forest && !running(e), keptWord: 'split', spend: null,
      record: `/api/tree-${forest ? 'forests' : 'experiments'}/`,
      link: `<a href="?${esc(window.rushAreaQuery(area))}&amp;tree=${encodeURIComponent(id)}#policy-tree">Open in the tree view →</a>`
    };
  }
  // A study reads both datasets. Each list shows the part that belongs to it.
  function agreedStudyRow(record) {
    const steps = record.steps.filter((s) => s.area === area).flatMap((s) => [s, ...(s.earlier_tries || [])]).filter((s) => s.records.length);
    if (!steps.length) return null;
    const how = window.rushStudyVerdicts, last = { running: 'Still running', stopped: how?.nothingToTest(record) ? 'Nothing grew' : how?.tested(record) ? 'Not read by every model' : 'Stopped early' }[record.status] || '';
    return {
      id: record.study_id, name: window.rushStudyFormat?.aside(record) ? 'Side test' : 'Study', started: record.started_at, setup: record.title, result: last, trained: false,
      cost: steps.reduce((sum, s) => sum + (s.cost_usd || 0), 0), spend: steps.map((s) => s.spend),
      link: '<a href="#agreedStudies">See its results →</a>', ids: steps.flatMap((s) => [...s.records.map((r) => r.id), ...(s.reads || [])])
    };
  }
  const rowHtml = (r) => `<details class="run-row" data-run="${esc(r.id)}"${r.record ? ` data-record="${r.record}"` : ''}>
    <summary>
      <span class="run-row-name"><b>${esc(r.name)}</b><small>${esc(day(r.started))}</small></span>
      <span class="run-row-what"><span>${esc(r.setup)}</span>${r.result ? `<small>${r.result}</small>` : ''}</span>
      <span class="run-row-kept">${r.kept ? `Kept ${plural(r.kept, r.keptWord || 'edit')}` : r.trained ? `Kept no ${r.keptWord || 'edit'}` : ''}</span>
      <span class="run-row-cost">${window.rushSpend.money(r.cost || 0, 1)}</span>
    </summary>
    <div class="run-row-body"><div class="run-row-spend">${r.spend ? window.rushSpend.html(r.spend) : ''}</div>${r.link}</div>
  </details>`;

  function render() {
    if (!ready) return;
    const agreed = agreedStudies.map(agreedStudyRow).filter(Boolean);
    const known = new Set([...[...studies, ...treeStudies.flatMap((s) => s.runs)].map((r) => r.experiment_id),
      ...agreed.flatMap((r) => r.ids)]);
    const fresh = (e) => !known.has(e.experiment_id || e.forest_id);
    const rows = [...baselines, ...agreed, ...studies.map(studyRow), ...treeStudies.map(treeStudyRow),
      ...archived.filter(fresh).map(archivedRow), ...archivedTrees.filter(fresh).map(archivedTreeRow)]
      .filter((r) => window.rushIsArchived(r.id) === window.rushArchive)
      .sort((a, b) => Date.parse(b.started) - Date.parse(a.started));
    const older = window.rushArchive ? '' : ` Runs from before December 22 are in the <a href="${esc(window.rushScopeUrl(true, '#archive'))}">Archive</a>.`;
    if (!rows.length && window.rushArchive) { host.hidden = true; return; }
    const open = new Set([...host.querySelectorAll('.run-row[open]')].map((el) => el.dataset.run));
    const shown = all ? rows : rows.slice(0, SHORT);
    const spent = rows.reduce((sum, r) => sum + (r.cost || 0), 0);
    const dry = rehearsals.length
      ? ` Runs ${rehearsals.slice(0, -1).join(', ')} and ${rehearsals.at(-1)} were rehearsals with simulated answers and cost nothing.` : '';
    host.innerHTML = `<header><h3>Every run</h3>
        <p>${rows.length ? `${plural(rows.length, 'run')}, ${window.rushSpend.money(spent)} in total. Open a run to see what each model and agent cost.` : 'No run on this dataset yet.'}${all ? dry : ''}${older}</p></header>
      <div class="run-rows">${shown.map(rowHtml).join('')}</div>
      ${rows.length > SHORT ? `<button type="button" class="ui-btn run-rows-more" aria-expanded="${all}">${all ? 'Show the newest runs only' : `Show all ${rows.length} runs`}</button>` : ''}`;
    host.hidden = false;
    for (const el of host.querySelectorAll('.run-row')) if (open.has(el.dataset.run)) el.open = true;
  }

  // The run pickers list full records. This says where to find the runs that published totals only.
  function sayElsewhere(numbers) {
    const parts = [];
    for (const n of numbers.sort((a, b) => a - b)) {
      if (parts.at(-1)?.at(-1) === n - 1) parts.at(-1).push(n);
      else parts.push([n]);
    }
    const words = parts.flatMap((run) => (run.length > 2 ? [`${run[0]} to ${run.at(-1)}`] : run));
    for (const el of document.querySelectorAll('[data-runs-elsewhere]')) {
      el.hidden = !words.length;
      if (words.length) el.innerHTML = `${numbers.length > 1 ? 'Runs' : 'Run'} ${[words.slice(0, -1).join(', '), words.at(-1)].filter(Boolean).join(' and ')} published totals only. <a href="#allRuns">See every run →</a>`;
    }
  }

  // The archived runs hold their spending in the run record, so it is read when a row opens.
  host.addEventListener('toggle', async (event) => {
    const row = event.target;
    if (!row.matches?.('.run-row[data-record]') || !row.open) return;
    const slot = row.querySelector('.run-row-spend');
    if (slot.dataset.asked) return;
    slot.dataset.asked = '1';
    slot.innerHTML = '<p class="spend-note" role="status">Reading the run record…</p>';
    try {
      const answer = await window.rushApiGetJson(row.dataset.record + encodeURIComponent(row.dataset.run));
      const run = answer.experiment || answer.forest || answer;
      slot.innerHTML = window.rushSpend.html(run.spend) || '<p class="spend-note">This run has no split by model.</p>';
    } catch {
      slot.innerHTML = '<p class="spend-note">The run record could not be read.</p>';
      delete slot.dataset.asked;
    }
  }, true);
  host.addEventListener('click', (event) => {
    if (event.target.closest('.run-rows-more')) {
      all = !all;
      render();
      host.querySelector('.run-rows-more')?.focus();
      return;
    }
    const button = event.target.closest('[data-open-run]');
    if (!button) return;
    const select = document.getElementById('experimentSelect');
    const records = document.getElementById('previousRunRecords');
    if (!select || !records) return;
    records.open = true;
    select.value = button.dataset.openRun;
    select.dispatchEvent(new Event('change', { bubbles: true }));
    records.scrollIntoView({ block: 'start' });
  });

  // The published studies stand on their own when the server is away.
  const recorded = (path) => window.rushApiGetJson(path).catch(() => null);
  async function records() {
    const [graphs, trees, forests, planned] = await Promise.all([recorded('/api/experiments'),
      recorded(`/api/tree-experiments?area=${area}`), recorded(`/api/tree-forests?area=${area}`), window.rushStudies]);
    agreedStudies = planned?.records || [];
    const rp = picker();
    rp?.nameRuns?.(graphs?.experiments || []);
    archived = (graphs?.experiments || []).filter((e) => e.area === area && !e.dry_run)
      .map(rp?.settle || ((e) => e)).filter(rp?.shown || (() => true));
    const full = new Set((graphs?.experiments || []).map((e) => e.experiment_id));
    if (graphs && window.rushArchive) sayElsewhere(studies.filter((r) => !full.has(r.experiment_id)).map((r) => r.run_number));
    archivedTrees = [...(trees?.experiments || []).filter((e) => !e.dry_run && !e.simulated),
      ...(forests?.forests || []).filter((e) => e.live)];
    render();
  }
  published.then((data) => {
    studies = (data?.runs || []).filter((r) => r.area === area);
    treeStudies = (data?.trees || []).filter((r) => r.area === area);
    rehearsals = data?.rehearsals?.[area] || [];
    ready = true;
    render();
  });
  // Every model out of the box has its own part above this list (baseline-runs.js).
  window.rushBaselineRuns?.then((runs) => { baselines = runs; render(); });
  if (window.rushApiOnReady) window.rushApiOnReady(records);
})();

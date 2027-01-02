// The RUSH loop — the main view. One experiment = a numbered, seeded PPO
// iteration run: k cycles of train mini-batch -> misalignment anchors ->
// one clipped policy edit -> candidate eval on a fixed test partition ->
// gate (recall and false positive rate by default, optional critic veto).
// This module owns: the view switcher (loop | inspect), the start panel
// (judge picker lives here), the learning curve (auto-scaled y), the per-run
// judge table, the gate ledger with expandable proposal diffs + anchor
// images, SME reviews (critic-of-the-critic), and KG auto-follow as the
// policy evolves.
(() => {
  const POLL_MS = 2500;
  const $ = (sel) => document.querySelector(sel);
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[ch]);
  const thousands = (n) => Number(n).toLocaleString('en-US');
  // A run that grows from a pool of drafts reads its training images in rounds of its own size, not in batches of `batch_n`.
  function trainedOn(exp) {
    const read = [...new Set((exp.cycles || []).map((c) => c.train_ids?.length).filter(Boolean))].sort((a, b) => a - b);
    return read.length ? [...new Set([read[0], read.at(-1)])].map(thousands).join(' to ') : esc(exp.batch_n);
  }

  const METRICS = [
    ['macro_f1', 'Macro F1'],
    ['macro_recall', 'Recall (macro)'],
    ['macro_fpr', 'False positives (macro)'],
    ['accuracy', 'Accuracy'],
    ['macro_precision', 'Precision (macro)'],
    ['macro_fnr', 'False negatives (macro)']
  ];
  // Chart colours are tokens in history.css: a series is a class (lc-sys for the
  // system majority, lc-s0 to lc-s5 for judges) and a marker shape, so the chart
  // follows the theme without a re-render and never relies on colour alone.
  const SERIES_SHAPES = ['square', 'diamond', 'wedge', 'plus', 'hexagon', 'bar'];
  const SERIES_SLOTS = SERIES_SHAPES.length;
  const MINUS = '\u2212';

  const state = {
    list: [],
    current: null,
    pollTimer: null,
    expandedCycles: new Set(),
    detailCache: {},       // proposal_id -> diffs payload
    anchorCache: {},       // train_run_id -> misalignment records
    // Loading the ledger is not a request to display its older graph.
    followRun: false,
    followedVersion: null, // KG auto-follow bookkeeping
    kgCycleK: null,        // KG cycle stepper: which k the graph is showing
    kgManual: false,       // true once the SME steps the graph by hand
    pendingRunNumber: null, // run just started — auto-select it when it appears
    mintPollTimer: null,    // GenAI split mint in flight — poll until it lands
    splitSeedTouched: false, // user edited the split seed; stop auto-filling it
    bundleCache: {},       // `${area}/${version}` -> { ids, texts } node markdown
    runSummaryCache: {},   // child run_id -> web/summary.json payload (successes only)
    policyChangesToken: 0, // guards overlapping async node-diff renders
    confusionToken: 0,     // guards overlapping async confusion-grid renders
    renderSigs: {},        // panel -> JSON signature of its inputs (skip
                           // unchanged re-renders so polling never yanks the
                           // scroll out from under an expanded evidence row)
    jobToken: null,        // registry job id of the in-flight run (live card)
    chartHidden: new Set(), // scorers switched off in the chart legend
    chartRunId: null,       // run the legend toggles belong to
    chartAnimKey: null,     // last chart that played its draw-in
    chartAwait: false,      // draw-in waits until the chart scrolls into view
    chartInView: false,
    chartDrawnAt: 0,        // when the draw-in last started
    chartSlot: null,        // index of the step under the crosshair
    ledgerPanes: new Set(), // open "reason" and "files" panes, as `${k}:${pane}`
    liveTimer: null,
    announcedRun: null,    // last run summary sent to the Prompt lab
    listRetryTimer: null   // keeps polling the list while pendingRunNumber set
  };

  // Re-render a panel only when its input signature changed.
  function sigChanged(key, value) {
    const sig = JSON.stringify(value);
    if (state.renderSigs[key] === sig) return false;
    state.renderSigs[key] = sig;
    return true;
  }

  // ---- view switcher (loop | lab | summary | adjudicate | benchmarks | about)

  // The Prompt lab ('lab') has no section of its own. It shows the policy block
  // of the Run section, which the Run view hides (lab.css), so the block keeps
  // every style and script hook it has as a child of #experiment.
  const VIEWS = ['loop', 'lab', 'findings', 'summary', 'adjudicate', 'benchmarks', 'about'];

  // Anchors that belong to the Prompt lab. lab.js picks the part to show.
  function isLabAnchor(anchor) {
    if (!anchor) return false;
    if (anchor.startsWith('lab-') || ['policy-tree', 'policy-graph', 'prompt-lab'].includes(anchor)) return true;
    return !!document.getElementById(anchor)?.closest('#policyEvolution, #provenance');
  }

  function applyView(view) {
    VIEWS.forEach((v) => document.body.classList.toggle(`view-${v}`, view === v));
    // "Results" stands for three views; the row under the bar picks one of them.
    document.querySelectorAll('#viewSwitcher .view-switcher-option').forEach((button) => {
      const views = (button.dataset.views || button.dataset.view).split(' ');
      button.setAttribute('aria-pressed', String(views.includes(view)));
    });
    document.querySelectorAll('#resultsNav [data-view-link]').forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset.viewLink === view));
    });
    if (view === 'loop' && state.current) renderChart();
    window.dispatchEvent(new CustomEvent('rush-view-changed', { detail: { view } }));
  }

  // For scripts that jump into another view (a "View v7.1" button, a guideline
  // cited in a justification). The caller sets the address itself.
  window.rushShowView = (view) => { if (VIEWS.includes(view)) applyView(view); };

  function initViewSwitcher() {
    const switcher = $('#viewSwitcher');
    if (!switcher) return;
    // A change of address moves keyboard focus to the page. The button that was pressed gets it
    // back, so Tab carries on from there (from Results to the row of its three pages).
    let refocus = null;
    function keepFocus() {
      const button = refocus;
      refocus = null;
      if (button && button.isConnected && document.activeElement !== button) button.focus({ preventScroll: true });
    }
    function route() {
      // The archive took the place of the benchmark page, whose address still works.
      const anchor = location.hash === '#archive' ? 'benchmarks' : location.hash.slice(1);
      const archive = window.rushArchive;
      const inOldest = ['rule-study','kg-growth','focused-batches','findings-versus'].includes(anchor) ||
        Boolean(anchor && document.getElementById(anchor)?.closest('#historicalFindings'));
      const inStudies = ['studyNotes','treeReportMount','treeStudy','briefStudy','coldGraph','studyResults','evidenceReview'].includes(anchor);
      if (inOldest) $('#historicalFindings').open=true;
      if (inStudies && !['studyResults','evidenceReview'].includes(anchor)) $('#studyNotes').open=true;
      const view = !anchor || anchor === 'home' || anchor.startsWith('about-') ? 'about' :
        inStudies || inOldest ? 'benchmarks' :
        anchor === 'escalation' ? 'findings' :
        (VIEWS.includes(anchor) ? anchor : (isLabAnchor(anchor) ? 'lab' : 'loop'));
      // The current experiments are never on one page with the archive or the side test.
      // Prompt lab opens on its example, and a current run in it only by an address that asks for one.
      const asked = new URLSearchParams(location.search);
      const current = ['now', 'run', 'tree'].some((name) => asked.get(name));
      const elsewhere = window.rushLabExample ? VIEWS.filter((name) => name !== 'lab') : archive ? ['about', 'findings']
        : window.rushSideTest ? ['about', 'benchmarks'] : current ? ['benchmarks'] : ['benchmarks', 'lab'];
      if (elsewhere.includes(view)) {
        location.replace(window.rushScopeUrl(view === 'benchmarks', location.hash));
        return;
      }
      applyView(view);
      if (!anchor || VIEWS.includes(anchor)) window.scrollTo({ top: 0, behavior: 'instant' });
      else if (view === 'loop') document.getElementById(anchor)?.scrollIntoView();
      else if (inStudies || inOldest) requestAnimationFrame(() => {
        if (location.hash === '#' + anchor) document.getElementById(anchor)?.scrollIntoView({block:'start'});
      });
      keepFocus();
    }
    const go = (view, button) => {
      const address = view === 'benchmarks' ? 'archive' : view;
      // The menu always leads to the current experiments. The archive has links of its own.
      const stays = view === 'lab' ? window.rushLabExample || (!window.rushArchive && document.body.classList.contains('view-lab')) : window.rushArchive === (view === 'benchmarks') && !window.rushLabExample;
      if (window.rushSideTest || !stays) {
        location.assign(window.rushScopeUrl(view === 'benchmarks', address));
        return;
      }
      refocus = button && document.activeElement === button ? button : null;
      if (location.hash === '#' + address) route();
      else {
        location.hash = address;
        if (refocus) refocus.focus({ preventScroll: true });
      }
    };
    switcher.querySelectorAll('.view-switcher-option').forEach((button) => {
      button.addEventListener('click', () => go(button.dataset.view, button));
    });
    document.querySelectorAll('#resultsNav [data-view-link]').forEach((button) => {
      button.addEventListener('click', () => go(button.dataset.viewLink, button));
    });
    route();
    window.addEventListener('hashchange', route);
    // A fragment matching the section's ID can otherwise hide the navigation. A reader who comes back to Findings
    // stays at the place that the browser found again (standing.js).
    window.addEventListener('load', () => {
      if (location.hash === '#findings' && window.rushFindingsReturn) return;
      if ([...VIEWS, 'archive'].includes(location.hash.slice(1))) window.scrollTo({ top: 0, behavior: 'instant' });
    });
  }

  // ---- helpers --------------------------------------------------------------

  function activeArea() {
    const demo = typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
    return demo?.policyGraph?.area || 'Generative_AI';
  }

  function activeDemoId() {
    const demo = typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
    return demo?.id || 'genai';
  }

  function selectedPanelModels() {
    return Array.from(
      document.querySelectorAll('#runTriggerModels input.model-select-input[type="checkbox"]:checked')
    ).map((input) => input.value).filter(Boolean);
  }

  function selectedCompressedModels(models) {
    // Per-judge policy render from the shared picker (run-trigger.js owns
    // the toggles + session overrides).
    return typeof window.rushCompressedModelsForSelected === 'function'
      ? window.rushCompressedModelsForSelected(models)
      : [];
  }

  function fmtPct(value, digits = 1) {
    return (value === null || value === undefined) ? '—' : `${(value * 100).toFixed(digits)}%`;
  }

  function fmtUsd(value) {
    return (typeof value === 'number') ? `$${value.toFixed(value >= 1 ? 2 : 4)}` : '—';
  }

  const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const EFFORT = /-(none|minimal|low|medium|high|xhigh)$/;
  function modelName(id) {
    const text = String(id ?? '');
    if (!text.includes('/')) return text;
    const shown = window.RushCatalog?.displayName ? window.RushCatalog.displayName(text) : text.split('/').pop();
    const effort = text.match(EFFORT)?.[1];
    const extra = [effort && !shown.toLowerCase().endsWith(effort) ? (effort === 'none' ? 'no thinking' : effort) : '', text.startsWith('local/') ? 'local GPU' : '']
      .filter(Boolean).join(', ');
    return extra ? `${shown} (${extra})` : shown;
  }
  // An id ends in the effort it sends by default. A run can ask its drafter for another one.
  const withEffort = (id, effort) => (effort ? String(id).replace(EFFORT, `-${effort}`) : id);
  function modelHtml(id) {
    const text = String(id ?? '');
    const name = modelName(text);
    const cut = name.indexOf(' (');
    const body = cut < 0 ? esc(name) : `${esc(name.slice(0, cut))}<i>${esc(name.slice(cut))}</i>`;
    return `<b class="hx-model" title="${esc(text)}">${body}</b>`;
  }

  // Signed change in percentage points, as a chip. Colour says better or worse,
  // the sign says up or down, and the title says both in words.
  function deltaChip(before, after, { lowerBetter = false, digits = 1 } = {}) {
    if (before === null || before === undefined || after === null || after === undefined) return '';
    const diff = after - before;
    if (Math.abs(diff) < 0.5 * 10 ** (-digits - 2)) {
      return '<b class="experiment-delta experiment-delta--flat" title="No change">0.0</b>';
    }
    const good = lowerBetter ? diff < 0 : diff > 0;
    const points = Math.abs(diff * 100).toFixed(digits);
    return `<b class="experiment-delta ${good ? 'experiment-delta--up' : 'experiment-delta--down'}" `
      + `title="${good ? 'Better' : 'Worse'} by ${points} percentage points">${diff > 0 ? '+' : MINUS}${points}</b>`;
  }

  // "before -> after" with a quiet arrow. Both sides are already safe HTML.
  function flowHtml(fromHtml, toHtml) {
    return `<b class="hx-flow"><b class="hx-flow-from">${fromHtml}</b>`
      + `<i class="hx-flow-arrow" aria-hidden="true">\u2192</i><i class="hx-sr"> to </i>`
      + `<b class="hx-flow-to">${toHtml}</b></b>`;
  }

  const ICONS = {
    chevron: '<path d="m4 6 4 4 4-4"/>',
    check: '<path d="m3.5 8.5 3 3 6-7"/>',
    cross: '<path d="m4 4 8 8m0-8-8 8"/>',
    question: '<path d="M5.8 6a2.3 2.3 0 1 1 3.4 2c-.8.5-1.2 1-1.2 1.9"/><path d="M8 12.6v.1"/>',
    refresh: '<path d="M13 3.5v3.2H9.8"/><path d="M12.6 6.7A5 5 0 1 0 13 9.6"/>',
    up: '<path d="M8 13V3.5m-4 4 4-4 4 4"/>',
    down: '<path d="M8 3v9.5m-4-4 4 4 4-4"/>',
    right: '<path d="M3 8h9.5m-4-4 4 4-4 4"/>',
    out: '<path d="M6 4h6v6M12 4l-7.5 7.5"/>',
    image: '<rect x="2" y="3" width="12" height="10" rx="2"/><path d="m2.5 11 3.2-3.2 2.6 2.6 1.8-1.8 3.4 3.4"/><path d="M2 2l12 12"/>',
    inbox: '<path d="M2.5 9.5 4.4 3.6h7.2l1.9 5.9v3h-11z"/><path d="M2.5 9.5h3.2l.8 1.5h3l.8-1.5h3.2"/>'
  };
  const icon = (name, cls = '') => `<svg class="hx-icon${cls ? ` ${cls}` : ''}" viewBox="0 0 16 16" width="16" height="16" `
    + `fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" `
    + `aria-hidden="true" focusable="false">${ICONS[name] || ''}</svg>`;

  // ---- series identity shared by the chart, its legend and the judge table ----

  function runScorers(cycles) {
    const scorers = new Set();
    (cycles || []).forEach((c) => {
      Object.keys(c.metrics?.test || {}).forEach((s) => scorers.add(s));
      Object.keys(c.metrics?.train || {}).forEach((s) => scorers.add(s));
    });
    return Array.from(scorers).sort((a, b) => (
      (a === 'system') - (b === 'system') || a.localeCompare(b)
    ));
  }

  // The colour and marker follow the judge's position in the sorted panel, so a
  // judge keeps its look when another series is hidden.
  function seriesLook(scorer, ordered) {
    if (scorer === 'system') return { cls: 'lc-sys', shape: 'circle' };
    const idx = Math.max(0, ordered.indexOf(scorer));
    const slot = idx % SERIES_SLOTS;
    return { cls: `lc-s${slot}`, shape: SERIES_SHAPES[slot] };
  }

  function markerPath(shape, cx, cy, r) {
    const f = (n) => Number(n.toFixed(1));
    const pts = (list) => `M${list.map(([px, py]) => `${f(cx + px * r)},${f(cy + py * r)}`).join('L')}Z`;
    switch (shape) {
      case 'square': return pts([[-0.88, -0.88], [0.88, -0.88], [0.88, 0.88], [-0.88, 0.88]]);
      case 'diamond': return pts([[0, -1.25], [1.25, 0], [0, 1.25], [-1.25, 0]]);
      // Points down. The upward triangle is reserved for accepted steps.
      case 'wedge': return pts([[-1.15, -0.95], [1.15, -0.95], [0, 1.1]]);
      case 'plus': {
        const a = 0.42; const e = 1.2;
        return pts([[-a, -e], [a, -e], [a, -a], [e, -a], [e, a], [a, a], [a, e], [-a, e], [-a, a], [-e, a], [-e, -a], [-a, -a]]);
      }
      case 'hexagon': return pts([[0, -1.15], [1, -0.58], [1, 0.58], [0, 1.15], [-1, 0.58], [-1, -0.58]]);
      case 'bar': return pts([[-1.3, -0.55], [1.3, -0.55], [1.3, 0.55], [-1.3, 0.55]]);
      case 'up': return pts([[0, -1.1], [1.15, 0.95], [-1.15, 0.95]]);
      default: // circle
        return `M${f(cx - r)},${f(cy)}a${f(r)},${f(r)} 0 1,0 ${f(2 * r)},0a${f(r)},${f(r)} 0 1,0 ${f(-2 * r)},0Z`;
    }
  }

  function seriesKey(look, extra = '') {
    return `<svg class="lc-key ${look.cls}${extra ? ` ${extra}` : ''}" viewBox="0 0 26 12" width="26" height="12" aria-hidden="true" focusable="false">`
      + '<line class="lc-key-line" x1="1" y1="6" x2="25" y2="6"/>'
      + `<path class="lc-key-mark" d="${markerPath(look.shape, 13, 6, 3.6)}"/></svg>`;
  }

  function seriesName(scorer) {
    return scorer === 'system' ? 'Panel (majority vote)' : modelName(scorer);
  }

  const numberByArea = new Map();
  function nextRunNumber() {
    const nums = state.list.map((e) => e.run_number).filter((n) => Number.isInteger(n));
    return Math.max(numberByArea.get(activeArea()) || 1, nums.length ? Math.max(...nums) + 1 : 1);
  }

  function statusChip(status) {
    const cls = {
      accepted: 'experiment-chip experiment-chip--accepted',
      skipped: 'experiment-chip experiment-chip--skipped',
      no_misalignments: 'experiment-chip experiment-chip--neutral',
      failed: 'experiment-chip experiment-chip--failed',
      stopped: 'experiment-chip experiment-chip--neutral',
      open: 'experiment-chip experiment-chip--neutral',
      stacked: 'experiment-chip experiment-chip--neutral'
    }[status] || 'experiment-chip experiment-chip--neutral';
    const label = {
      accepted: 'kept',
      skipped: 'not kept',
      no_misalignments: 'nothing to fix',
      failed: 'failed',
      stopped: 'stopped',
      open: state.current?.status === 'unfinished' ? 'did not finish' : 'running',
      // PR 7 2c9949c (--stack-size): the draft passed its screen and waits for the gate with others.
      stacked: 'stacked'
    }[status] || status;
    return `<span class="${cls}">${esc(label)}</span>`;
  }

  // ---- start ----------------------------------------------------------------

  const { panels } = window.RushCatalog;
  const panelHints = {
    default: 'Reviewing each image · ' + panels.default.map(modelName).join(' · '),
    extended: 'Adds Terra and Sonnet for five independent judgments.',
    frontier: 'Astra, Opus and Carbon for difficult cases. Check the higher cost before starting.'
  };

  function setPanel(key) {
    for (const input of document.querySelectorAll('#runTriggerModels .model-select-input')) {
      input.checked = panels[key].includes(input.value);
    }
    $('#judgeFilter').value = 'selected';
    $('#experimentAllowSpend').checked = false;
    renderPanelSummary();
  }

  function describeRoles() {
    const draft = $('#experimentDrafterModel');
    const label = $('#drafterLabel');
    if (label) {
      const sees = $('#experimentDrafterContext')?.value === 'text_and_images' && !draft.value.startsWith('google/') ? ' · sees images' : ' · text only';
      label.textContent = draft.selectedOptions[0].textContent.replace(' (default)', '').replace(' (text only)', '') + sees;
    }
    const roles = [...selectedPanelModels(), draft.value, $('#experimentGateModel').value];
    $('#fableNote').hidden = $('#experimentStudyBatch').value!=='custom' || !roles.some(id => id.includes('claude-fable-5-2'));
  }

  // Keep an explicit user choice when temporarily viewing an unsupported panel.
  function judgeTemplate() {
    $('#judgePromptVersion').value='kg-brief-v1';
    $('#judgePromptVersion').disabled=true;
    $('#experimentLabelCache').checked=false;
    $('#experimentLabelCache').disabled=true;
    $('#judgePromptHint').textContent='Each vote includes a label, confidence and a visual clue of up to 25 tokens. All votes are fresh.';
    return 'kg-brief-v1';
  }

  function filterPanel(models) {
    judgeTemplate(models);
    const filter = $('#judgeFilter')?.value || 'all';
    const picker = $('#runTriggerModels');
    const status = $('#panelEstimate');
    if (!picker || !status) return;
    for (const group of picker.querySelectorAll('.model-picker-group')) {
      let visible = 0;
      for (const row of group.querySelectorAll('.model-pick')) {
        const input = row.querySelector('.model-select-input');
        row.hidden = input.value.startsWith('local/') || (filter !== 'all' && (filter === 'selected' ? !input.checked : !input.value.startsWith(filter + '/')));
        if (!row.hidden) visible++;
      }
      group.hidden = !visible;
    }
    picker.classList.toggle('show-panel', filter === 'selected');
    const available = new Set([...picker.querySelectorAll('.model-select-input')].map(el => el.value));
    let activePanel;
    for (const button of document.querySelectorAll('[data-panel]')) {
      const id = button.dataset.panel;
      const preset = panels[id];
      button.disabled = !preset.every(model => available.has(model));
      const active = models.length === preset.length && preset.every(model => models.includes(model));
      button.setAttribute('aria-pressed', String(active));
      if (active) activePanel = id;
    }
    $('#panelAdvice').textContent = panelHints[activePanel] || 'Custom panel. Select a preset to replace the current judges.';
    describeRoles();
    const hidden = picker.querySelectorAll('.model-pick[hidden] .model-select-input:checked').length;
    const localCount = models.filter(id => id.startsWith('local/')).length;
    const scope = $('#panelScope');
    scope.textContent = [
      (models.length - localCount) + ' hosted', localCount + ' local',
      hidden ? hidden + ' selected outside this filter will still run' : ''
    ].filter(Boolean).join(' · ');
    scope.classList.toggle('has-hidden', hidden > 0);
    const edit = $('#editJudges');
    if (edit) edit.textContent = filter === 'selected' ? 'Edit panel' : 'View selected';
    const catalog = window.RushCatalog;
    const costs = models.map(id => catalog.estimate(id));
    const outputs = [...new Set(models.filter(id => !id.startsWith('local/')).map(id => catalog.outputTokens(id)))];
    const budgets = outputs.sort((a,b) => a-b).map(n => n.toLocaleString('en-US')).join(' / ');
    $('#panelBudget').textContent = budgets
      ? catalog.inputTokens.toLocaleString('en-US') + ' input · ' + budgets + ' output tokens per hosted call'
      : '';
    const total = costs.reduce((sum, val) => sum + val, 0);
    status.textContent = models.length + ' selected · ' + (
      models.length < 2 || models.length > 5 ? 'Choose 2 to 5 judges' :
      costs.includes(null) ? 'Price unavailable' :
      '$' + total.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 4 }) + ' per 1,000 items'
    );
  }

  function imagesPerCall() {
    return Object.fromEntries(Array.from(document.querySelectorAll('[data-request-size]'),
      field => [field.dataset.requestSize, Number(field.value)]));
  }

  function syncGroupRecheck(models, sizes) {
    const input = $('#gateReaskOriginalGroups');
    const eligible = !studyBatch() && gateSelection().objective === 'recall_fpr'
      && !$('#experimentTestResample').checked && models.length >= 2 && models.length <= 5
      && new Set(models).size === models.length && models.every(id => sizes[id.split('/')[0]] === 10);
    input.disabled = !eligible;
    if (!eligible) input.checked = false;
    $('#gateReaskHint').textContent = eligible
      ? 'Only images where the panel went from right to wrong or wrong to right are scored again. The other images give the judges context. Two rechecks per policy can add up to 4× the hosted requests of one validation pass before retries.' + (gateSelection().gateMode === 'off' ? ' With the gate off, this cost is for reporting only.' : '')
      : 'Choose fixed recall and FPR validation and 2–5 hosted judges, each set to 10 images per request.';
    return input.checked;
  }

  function renderRequestCounts() {
    const models = selectedPanelModels();
    const sizes = imagesPerCall();
    const recheck = syncGroupRecheck(models, sizes);
    const total = Number($('#experimentTestN').value);
    const pool = Number($('#experimentTestN').dataset.developmentPool);
    const warning = $('#requestPoolWarning');
    warning.hidden = !(pool && total >= pool);
    warning.textContent = warning.hidden ? '' : 'Estimate only. This dataset has ' +
      pool.toLocaleString('en-US') + ' development images. Leave room for training. The benchmark stays closed.';
    const valid = Number.isInteger(total) && total >= 10 && total <= 1000;
    const limits = new Set();
    let requests = 0;
    for (const [provider, size] of Object.entries(sizes)) {
      const count = models.filter(id => id.startsWith(provider + '/')).length;
      const calls = Math.ceil(total / size);
      const hint = $('[data-request-count="' + provider + '"]');
      hint.textContent = !count ? 'No judge selected' : valid
        ? calls + ' requests per judge' : 'Check validation size';
      if (!count) continue;
      requests += count * calls;
      limits.add(size);
    }
    $('#requestPreview').textContent = !limits.size ? 'No hosted judges' :
      limits.size === 1 ? 'Up to ' + [...limits][0] + ' per judge' : 'Varies by provider';
    $('#requestTotals').textContent = valid
      ? total.toLocaleString('en-US') + ' validation images · ' + requests.toLocaleString('en-US') +
        ' hosted requests per pass before retries.' + (recheck
          ? ' Rechecks can add up to ' + (4 * requests).toLocaleString('en-US') + ' hosted requests per iteration before retries.' : '')
      : 'Set the validation size to 10–1,000 images.';
  }

  function renderPanelSummary() {
    const models = selectedPanelModels();
    filterPanel(models);
    renderRequestCounts();
    const summaryEl = $('#experimentPanelSummary');
    if (summaryEl) {
      const active = studyBatch() && $('#experimentStudyBatch').value!=='custom' ? panels.default : models;
      summaryEl.textContent = active.length
        ? `${active.length} judges: ${judgeNames(active)}`
        : 'Pick 2–5 judge models above.';
    }
    const button = $('#experimentStart');
    if (button) button.textContent = `Start run #${nextRunNumber()}`;
  }

  function studyBatch() {
    const select = $('#experimentStudyBatch');
    if (!select.dataset.loaded || $('#studySchedule').hidden) return null;
    const value = select.value === 'custom' ? $('#customStudyBatch').value : select.value;
    const option = Array.from(select.options).find(o=>o.value===value && !o.disabled);
    return option && ['16','20','40'].includes(value) ? Number(value) : null;
  }

  function setStudySchedules(schedules) {
    const digits = activeDemoId()==='mnist';
    const select = $('#experimentStudyBatch');
    const custom = $('#customStudyBatch');
    const enabled = (digits ? [40,20] : [16,20,40]).filter(n=>Array.isArray(schedules) && schedules.includes(n));
    const previous = select.value;
    for (const option of [...select.options,...custom.options]) {
      if (option.value==='custom') continue;
      const n=Number(option.value);
      option.hidden = option.disabled = !enabled.includes(n);
      if (!option.disabled) option.textContent = ((digits?200:80)/n)+' batches of '+n;
    }
    if (!select.dataset.loaded || !enabled.includes(Number(custom.value))) custom.value=String(enabled[0] || '');
    if (!select.dataset.loaded) select.value=String(enabled[0] || '');
    else if (previous!=='custom' && !enabled.includes(Number(previous))) select.value='';
    if (previous!==select.value || !enabled.length) $('#experimentAllowSpend').checked=false;
    select.dataset.loaded='true';
    $('#studySchedule').hidden=!enabled.length;
    select.disabled=!enabled.length;
    $('#studyQuestion').textContent=digits ? 'Review the image and return the digit in the image (0–9).'
      : 'Is this image AI-generated (made by a generative image model) rather than a real photograph?';
    syncStudyControls();
  }

  function syncStudyControls() {
    const batch=studyBatch();
    const custom=$('#experimentStudyBatch').value==='custom' && !!batch;
    const count=activeDemoId()==='mnist' ? 200 : 80;
    document.querySelectorAll('[data-study-custom]').forEach(el=>{el.hidden=!custom;});
    document.querySelectorAll('[data-study-fixed]').forEach(el=>{el.hidden=custom || !batch;});
    $('#studyScheduleHint').textContent=batch
      ? 'The judges first answer it on 200 validation images. Then the run looks for rules that make them better.'
      : $('#experimentStudyBatch').disabled ? 'This server has no verified data split for this dataset, so it cannot start a run.'
        : 'Choose a schedule to run.';
    $('#studyLoopSummary').textContent=batch ? (count/batch)+' batches of '+batch+' training images · '+count+' total.' : '';
    $('#studyJudgeOutput').textContent='Judges return a label, confidence and one visual clue of up to 25 tokens.';
    $('#studyDraftSummary').textContent='The drafter gets prior feedback and proposes one rule per step, with up to two attempts.';
    $('#studyRecheckSummary').textContent='Judges recheck changes twice in the original groups.';
    $('#studyPassCost').textContent='Grouped rechecks can add up to 240 requests per step.';
    $('#run-launch').hidden=!batch;
    renderPanelSummary();
  }

  function experimentSettings() {
    const batch=studyBatch();
    if (!batch) return null;
    const settings={study_batch_n:batch, policy_version:'v0.0', judge_prompt:'kg-brief-v1',
      validation_final:false, holdout_final:false};
    if ($('#experimentStudyBatch').value!=='custom') return settings;
    const gate=gatePayload();
    if (!gate) return null;
    return {...settings, study_custom:true, models:selectedPanelModels(),
      gate_recall_tol:gate.gate_recall_tol,gate_fpr_tol:gate.gate_fpr_tol,
      drafter_model:$('#experimentDrafterModel').value,
      strategy:$('#experimentStrategy').value,
      max_anchors:Number($('#experimentMaxAnchors').value),
      max_aligned_anchors:Number($('#experimentMaxAlignedAnchors').value)};
  }

  // These controls describe a new run. Never copy their defaults onto a saved run.
  const gateDefaults = { objective: 'recall_fpr', recall: '3', fpr: '3' };
  let gateEdited = false;

  function fillGateMetrics() {
    $('#experimentGateObjective').value = gateDefaults.objective;
    $('#experimentGateRecallTol').value = gateDefaults.recall;
    $('#experimentGateFprTol').value = gateDefaults.fpr;
    $('#experimentEpsilon').value = '0';
    syncGateControls();
  }

  function gateSelection() {
    const gateChoice = $('#experimentGateModel')?.value || 'metric_only';
    // Select values: 'metric_only' | 'off' | '<model>' (metric rule + agent
    // veto) | 'agent_only:<model>' (the critic's verdict alone decides —
    // metric is advisory unless the critic gives no verdict).
    const agentOnly = gateChoice.startsWith('agent_only:');
    const gateMode = gateChoice === 'metric_only' ? 'metric_only'
      : (gateChoice === 'off' ? 'off' : (agentOnly ? 'agent_only' : 'agent'));
    const gateModel = agentOnly ? gateChoice.slice('agent_only:'.length) : gateChoice;
    // With the gate off the worker still records a comparison using the default rule.
    const objective = gateMode === 'off' ? gateDefaults.objective : $('#experimentGateObjective').value;
    return { gateMode, gateModel, objective };
  }

  function syncGateControls() {
    const { gateMode, objective } = gateSelection();
    const off = gateMode === 'off';
    const rates = objective === 'recall_fpr';
    const advisory = gateMode === 'agent_only';
    const critic = advisory || gateMode === 'agent';
    $('#experimentGatePersona').disabled = !critic;
    $('#experimentGateObjective').disabled = true;
    $('#gateMetrics').hidden = $('#gateNotes').hidden = off;
    for (const input of [$('#experimentGateRecallTol'), $('#experimentGateFprTol'), $('#experimentEpsilon')]) {
      input.disabled = off || (input.id === 'experimentEpsilon' ? rates : !rates);
      input.closest('label').hidden = input.disabled;
    }
    const resample = $('#experimentTestResample');
    resample.disabled = rates || off;
    if (resample.disabled) resample.checked = false;
    $('#experimentBenchmarkNote').textContent = (rates ? 'Recall and FPR use the same validation images throughout a run. ' : '')
      + 'The benchmark is reserved for a separate final evaluation.';
    const name = rates ? 'Recall and FPR' : 'Macro F1 (legacy)';
    const modeHint = {
      metric_only: '',
      agent: 'The critic can veto an edit only after it passes the metric rule.',
      agent_only: 'The critic decides. The metric rule is advisory unless the critic gives no verdict.',
      off: 'The gate keeps every measurable edit. Scores are recorded for comparison only.'
    }[gateMode];
    const rule = rates
      ? 'Recall must rise or the false positive rate (FPR) must fall. The other rate must stay within its tolerance.'
      : 'The increase in macro F1 must be greater than this margin. Zero requires a strict improvement.';
    $('#gateModeHint').textContent = modeHint;
    $('#gateRateHint').hidden = !rates;
    const measure = activeDemoId() === 'mnist'
      ? 'Both rates are averages across the ten digits.'
      : 'Recall is the share of AI images caught. FPR is the share of real images wrongly flagged.';
    $('#gateRuleHint').textContent = rates ? rule + ' ' + measure : rule;
    $('#gateDefaultSummary').textContent = off ? 'Gate off' : name + (advisory ? ' · critic decides' : critic ? ' · critic veto' : '');
    $('#gateDefaultHelp').textContent = off || advisory ? modeHint : rule + (critic ? ' The critic can veto a passing edit.' : '');
    renderRequestCounts();
  }

  function gatePayload() {
    const { gateMode, gateModel, objective } = gateSelection();
    const rates = objective === 'recall_fpr';
    const settings = {
      gate_mode: gateMode,
      gate_model: (gateMode === 'agent' || gateMode === 'agent_only')
        ? gateModel : 'anthropic/claude-sonnet-5-5-medium',
      gate_persona: $('#experimentGatePersona')?.value || 'lenient',
      gate_objective: objective,
      test_mode: !rates && gateMode !== 'off' && $('#experimentTestResample').checked ? 'resample' : 'fixed',
      validation_final: false, holdout_final: false
    };
    if (gateMode === 'off') return settings;
    // The form uses percentage points. The API and saved run use fractions.
    const fields = rates
      ? { gate_recall_tol: $('#experimentGateRecallTol'), gate_fpr_tol: $('#experimentGateFprTol') }
      : { epsilon: $('#experimentEpsilon') };
    for (const [key, input] of Object.entries(fields)) {
      if (!input.checkValidity()) {
        $('#gateSettings').open = true;
        input.reportValidity();
        return null;
      }
      settings[key] = input.valueAsNumber / 100;
    }
    return settings;
  }

  function draftingScope() {
    const single = $('#experimentEditMode')?.value === 'one';
    const visual = $('#experimentDrafterContext')?.value === 'text_and_images';
    const genai = activeDemoId() === 'genai';
    const mode = visual && genai ? $('#experimentDrafterImages')?.value : 'all';
    return {single_rule: single, drafter_images: ['focused', 'scaled'].includes(mode) ? mode : 'all',
      max_changes: single ? 1 : Number($('#experimentMaxChanges')?.value || 3)};
  }

  function syncDraftingScope() {
    const scope = draftingScope();
    const visual = $('#experimentDrafterContext').value === 'text_and_images';
    $('#drafterImageChoice').hidden = !visual || activeDemoId() !== 'genai';
    $('#draftFileLimit').hidden = scope.single_rule;
    const limits = scope.single_rule
      ? 'Each batch can refine one passage or add one rule. Its summary appears on the chart.'
      : 'Changes evaluated together share a single score.';
    const attachments = !visual ? 'No images are attached.' : scope.drafter_images === 'focused'
      ? 'The drafter sees up to two difficult images, prioritizing majority mistakes, plus two marked correct examples, one per class when available.'
      : scope.drafter_images === 'scaled'
        ? 'At 20 training images the drafter gets up to two difficult examples and two correct. Each extra five adds one difficult example, up to six difficult and two correct at 40 or more. Majority mistakes come first.'
        : 'The drafter sees images for every selected example, up to the limits for errors or splits and correct examples.';
    $('#drafterScopeHint').textContent = limits + ' ' + attachments + ' Each selected example includes a reference label and the judges’ votes.';
  }

  async function startExperiment() {
    const statusEl = $('#experimentStartStatus');
    const button = $('#experimentStart');
    if ($('#experimentStudyBatch')?.value === 'custom') {
      for (const field of [$('#experimentMaxAnchors'), $('#experimentMaxAlignedAnchors')]) {
        if (field && !field.checkValidity()) {
          $('#draftSettings').open = true;
          field.reportValidity();
          statusEl.textContent = 'Use the training example limits shown in Drafting and examples.';
          return;
        }
      }
    }
    const settings = experimentSettings();
    if (!studyBatch()) { statusEl.textContent='Choose a verified schedule.'; return; }
    if (!settings) {
      statusEl.textContent = 'Enter a number from 0 to 100 for each gate setting.';
      return;
    }
    const { models } = settings;
    if (settings.study_custom && (models.length < 2 || models.length > 5 || models.some(m=>m.startsWith('local/')))) {
      statusEl.textContent = 'Select two to five hosted judges.';
      return;
    }
    if ($('#experimentAllowSpend')?.checked !== true) {
      statusEl.textContent = 'Select “Allow paid calls” to confirm that a live run can incur charges.';
      return;
    }
    const payload = {
      demo: activeDemoId(),
      area: activeArea(),
      ...settings,
      live: true,
      allow_spend: true
    };
    const pinInput = $('#experimentLaunchPin');
    const launchPin = String(pinInput?.value || '').trim();
    if (!launchPin) {
      statusEl.textContent = 'Enter the launch password.';
      pinInput?.focus();
      return;
    }
    payload.launch_pin = launchPin;
    button.disabled = true;
    const runNumber = nextRunNumber();
    statusEl.textContent = `Starting run #${runNumber}…`;
    try {
      const started = await window.rushApiPostJson('/api/experiments/start', payload);
      state.pendingRunNumber = runNumber;
      state.jobToken = started?.job_id || started?.run_id || null;
      statusEl.textContent = `Run #${runNumber} starting — it is auto-selected below as soon as the driver checks in.`;
      // Keep polling the list until the driver's state file shows up (a slow
      // first cycle used to strand the panel on the PREVIOUS run forever).
      if (state.listRetryTimer) window.clearInterval(state.listRetryTimer);
      let attempts = 0;
      state.listRetryTimer = window.setInterval(() => {
        attempts += 1;
        if (state.pendingRunNumber === null || attempts > 40) {
          window.clearInterval(state.listRetryTimer);
          state.listRetryTimer = null;
          return;
        }
        loadList(false);
      }, 3000);
      window.setTimeout(() => loadList(false), 1500);
    } catch (err) {
      statusEl.textContent = `Start failed: ${err?.message || err}`;
    } finally {
      if (pinInput) pinInput.value = '';
      button.disabled = false;
    }
  }

  // ---- list + detail --------------------------------------------------------

  // On a two-class set (generated vs real) the rates that matter are the positive class's:
  // macro recall and macro FPR of two classes hide a rising false positive rate.
  const NEGATIVE_CLASS = /^(?:not|non|no)[_-]|^(?:real|human|authentic|benign|safe|negative|clean)$/i;
  function positiveClassOf(scores) {
    const keys = Object.keys(scores?.per_class || {});
    if (keys.length !== 2) return null;
    const neg = keys.filter((key) => NEGATIVE_CLASS.test(key));
    return neg.length === 1 ? keys.find((key) => key !== neg[0]) : null;
  }

  const OLD_RUN_DAYS = 30;
  const runDate = (e) => { const t = Date.parse(e?.started_at || ''); return Number.isFinite(t) ? new Date(t) : null; };
  const isOldRun = (e) => { const d = runDate(e); return !!d && Date.now() - d.getTime() > OLD_RUN_DAYS * 864e5; };
  const STATUS_WORD = { completed: 'finished', running: 'running', stopped: 'stopped', failed: 'failed', open: 'running', unfinished: 'unfinished' };
  const shownRun = (e) => e?.status !== 'unfinished';
  function settleRun(e) {
    if (e && e.stalled && (e.status === 'running' || e.status === 'open')) {
      e.recorded_status = e.status;
      e.status = 'unfinished';
    }
    countTies(e);
    return e;
  }
  // The panel's metrics leave out the images its judges tied on, so a panel with ties could look
  // better than its best judge. Runs that store its score on every image show that one instead: a
  // tie is a miss for its class and flags no other. The class sizes come from a judge that
  // answered every image.
  function countTies(exp) {
    let inForce = null;
    for (const c of exp?.cycles || []) {
      const all = c.validation_panel;
      const tried = c.k === 0 ? c.metrics?.test : c.metrics?.test_candidate;
      const full = all && tried?.system ? onEveryImage(tried.system, all, Object.values(tried).find((m) => m.n === all.n)) : null;
      if (full) tried.system = full;
      if (c.k === 0 || c.status === 'accepted') inForce = full;
      if (inForce && c.metrics?.test?.system) c.metrics.test.system = inForce;
    }
  }
  function onEveryImage(panel, all, whole) {
    if (panel.n === all.n || !whole || !panel.per_class) return panel;
    const per = Object.entries(panel.per_class).map(([name, m]) => {
      const size = whole.per_class[name].support;
      const hit = Math.round(m.recall * m.support), extra = Math.round(m.fpr * (panel.n - m.support));
      return [name, { ...m, support: size, recall: hit / size, fnr: 1 - hit / size, fpr: extra / (all.n - size), f1: 2 * hit / (hit + extra + size) }];
    });
    const mean = (key) => per.reduce((sum, [, m]) => sum + m[key], 0) / per.length;
    return { ...panel, n: all.n, n_decided: panel.n, n_abstained: 0, accuracy: all.correct / all.n, per_class: Object.fromEntries(per),
      macro_recall: mean('recall'), macro_fnr: mean('fnr'), macro_fpr: mean('fpr'), macro_f1: mean('f1') };
  }
  const lastUpdate = (e) => { const t = Date.parse(e?.last_activity_at || e?.finished_at || e?.started_at || ''); return Number.isFinite(t) ? new Date(t) : null; };
  const longDate = (d) => d.toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' });
  // Run numbers restarted in December, so a number can belong to two runs. The one from the
  // earlier count carries its month: "July run #3" beside "Run #3".
  const earlierCount = new Map();
  function nameRuns(list) {
    for (const e of list) {
      const n = Number(e.run_number), t = Date.parse(e.started_at || '');
      const restarted = Number.isFinite(t) && list.some((o) => o.area === e.area
        && Number(o.run_number) <= n && Date.parse(o.started_at || '') > t);
      earlierCount.set(e.experiment_id, restarted ? new Date(t).toLocaleDateString('en-US', { month: 'long' }) : '');
    }
    return list;
  }
  function runName(e) {
    const plain = window.rushLabNames?.(e?.experiment_id);
    if (plain) return plain.name;
    const month = earlierCount.get(e?.experiment_id);
    return `${month ? `${month} run` : 'Run'} #${e?.run_number ?? '?'}`;
  }
  // The same name in the middle of a sentence.
  const runNameInline = (e) => runName(e).replace(/^Run/, 'run');
  function runOptionLabel(e, list) {
    const plain = window.rushLabNames?.(e.experiment_id);
    if (plain) return plain.label;
    const d = runDate(e);
    const day = d ? d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }) : 'no date';
    const sameDay = d && list.some((o) => o !== e && runDate(o)?.toDateString() === d.toDateString());
    const time = sameDay ? `, ${d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })}` : '';
    return `${runName(e)} · ${day}${time} · ${STATUS_WORD[e.status] || e.status || '—'}${e.dry_run ? ' · dry run' : ''}`;
  }
  // Runs of a side test come last, as in Prompt lab's picker.
  function runOptionsHtml(list, escape = esc) {
    const side = (e) => Number(Boolean(window.rushLabNames?.(e.experiment_id)?.side));
    return [...list].sort((a, b) => side(a) - side(b)).map((e) => `<option value="${escape(e.experiment_id)}">${escape(runOptionLabel(e, list))}</option>`).join('');
  }
  // Every page lists the current runs, or the archived ones when the archive is open (demos.js).
  const inScope = (e) => window.rushIsArchived(e.experiment_id || e.forest_id) === window.rushArchive;
  const cycleName = (k) => (Number(k) === 0 ? 'Start' : `Iteration ${k}`);

  // What the run's gate weighed. Runs before PR 7's f6c3076 record no objective: the F1 rule.
  const runObjective = (exp) => exp?.gate_objective
    || (exp?.cycles || []).map((c) => c?.gate?.objective).find(Boolean) || 'macro_f1';

  function recordedGateLabel(exp) {
    const gate = exp.cycles?.find(c => c.gate?.objective || c.gate?.epsilon != null)?.gate;
    const points = value => (value * 100).toLocaleString('en-US', { maximumFractionDigits: 10 }) + ' pts';
    if (runObjective(exp) === 'recall_fpr') {
      const recall = exp.gate_recall_tol ?? gate?.recall_tol;
      const fpr = exp.gate_fpr_tol ?? gate?.fpr_tol;
      return Number.isFinite(recall) && Number.isFinite(fpr)
        ? 'Base tolerances · recall ' + points(recall) + ' · FPR ' + points(fpr)
        : 'Recall and FPR';
    }
    const epsilon = exp.epsilon ?? gate?.epsilon;
    return 'Macro F1 (legacy)' + (Number.isFinite(epsilon) ? ' · required gain above ' + points(epsilon) : '');
  }

  function studyRecordHtml(exp) {
    const plan = exp.split_plan;
    const grouped = exp.gate_reask_original_groups;
    const prompt = exp.judge_prompt === 'kg-label-v1' ? 'a label'
      : exp.judge_prompt === 'kg-brief-v1' ? 'a label, how sure they are, and a reason of up to 25 tokens'
      : exp.judge_prompt === 'v0.1' && exp.area === 'Generative_AI' ? 'a label and detailed reasons' : '';
    if (!prompt && !plan?.development_only && !exp.anthropic_prompt_cache && typeof grouped !== 'boolean' && !exp.single_rule && !exp.drafter_images) return '';
    const perCall = (exp.judge_models || []).map(model => {
      const width = model.startsWith('local/') ? 1 : exp.batch_size_for?.[model] ?? exp.batch_size;
      return Number.isInteger(width) ? esc(modelName(model)) + ' × ' + width : '';
    }).filter(Boolean);
    // A run without steps never drafts or rechecks an edit, so these settings say nothing about it.
    const learning = exp.k_max === 0 ? [] : [
      exp.single_rule ? 'One rule per training batch' : '',
      exp.strategy === 'majority_first' ? 'Majority mistakes first' : '',
      Number.isInteger(exp.max_anchors) && Number.isInteger(exp.max_aligned_anchors)
        ? `Training limits · ${exp.max_anchors} errors or splits · ${exp.max_aligned_anchors} correct` : '',
      exp.drafter_images && exp.drafter_context === 'text_and_images' ?
        (exp.drafter_images === 'focused' ? 'Drafter · up to four focused images'
          : exp.drafter_images === 'scaled' ? 'Drafter · images scale with batch size, up to eight'
            : 'Drafter · all selected images') : '',
      typeof grouped === 'boolean' ? 'Recheck in original image groups · ' + (grouped ? 'on' : 'off') : '',
      Number.isInteger(exp.draft_attempts) ? 'Draft attempts per iteration (maximum) · ' + exp.draft_attempts : ''
    ];
    const lines = [
      'Started from · ' + startName(exp),
      prompt ? 'Judges are asked for · ' + prompt : '',
      perCall.length ? 'Images per call (maximum) · ' + perCall.join(' · ') : '',
      ...learning,
      exp.anthropic_prompt_cache && (exp.judge_models || []).some(name => name.startsWith('anthropic/')) ?
        'Anthropic prompt caching · ' + esc(exp.anthropic_prompt_cache) : '',
      plan?.fingerprint ? 'Split fingerprint · <code>' + esc(plan.fingerprint) + '</code>' : ''
    ].filter(Boolean);
    const scope = plan?.development_only ? 'Development images only. The benchmark stays closed.<br>' : '';
    return '<details class="request-ledger"><summary>Settings of this run</summary><p class="gate-note study-record">' + scope + lines.join('<br>') + '</p></details>';
  }

  function requestLedgerHtml(exp) {
    if (!exp.judge_requests?.length) return '';
    const num = n => Number.isFinite(n) ? n.toLocaleString('en-US') : 'unknown';
    const passes = exp.judge_requests.map(pass => {
      const rows = Object.entries(pass.models).map(([model, row]) => {
        const sizes = Object.entries(row.request_size_histogram || {}).map(([n, count]) =>
          num(count) + ' × ' + esc(n) + (n === '1' ? ' image' : ' images'));
        const cost = Number.isFinite(row.total_cost_usd) && row.priced_images
          ? '$' + row.total_cost_usd.toFixed(4) + ' recorded' : 'No recorded charge';
        const requests = row.physical_requests == null ? 'Request count incomplete'
          : num(row.physical_requests) + ' requests';
        return '<p><b>' + esc(modelName(model)) + '</b> · ' + requests +
          (sizes.length ? ' (' + sizes.join(', ') + ')' : '') + '<br>' +
          num(row.total_cached_input_tokens) + ' cached tokens read · ' +
          num(row.total_cache_write_tokens) + ' written · ' + cost + '</p>';
      }).join('');
      return '<article><b>' + esc(pass.label) + '</b>' + rows + '<small>' + esc(pass.run_id) + '</small></article>';
    });
    return '<details class="request-ledger"><summary>Judge requests, prompt caching and cost</summary>' +
      '<p>Recorded passes. Counts include reported retries. Token totals reflect reported usage. Drafting and review are separate.</p>' +
      passes.join('') + '</details>';
  }

  // Who the panel's vote counted, cycle by cycle (an earlier preview, 2026-12-20: a judge that left
  // the vote mid-run read as a recall gain). A judge that answers nearly every training image the
  // same way is flagged in that cycle's judge_health and stays flagged (exp.noncompliant_judges).
  // Gate records since PR 7's 54a525d name the judges the gate left out (gate.system_exclude, fixed
  // at the start). Older records do not: there a flagged judge left the vote from the cycle that
  // flagged it to the end of the run, when deweighting was on.
  function panelLeftOut(exp) {
    const cycles = (exp?.cycles || []).filter((c) => typeof c?.k === 'number').slice().sort((x, y) => x.k - y.k);
    const deweight = exp?.compliance_deweight !== false;
    const recorded = cycles.some((c) => Array.isArray(c.gate?.system_exclude));
    const judges = new Map();
    cycles.forEach((c) => (c.judge_health || []).forEach((h) => {
      if (h?.model && (h.compliant === false || h.degenerate === true) && !judges.has(h.model)) {
        judges.set(h.model, { model: h.model, k: c.k, share: h.top_share, label: h.top_label });
      }
    }));
    (Array.isArray(exp?.noncompliant_judges) ? exp.noncompliant_judges : [])
      .forEach((m) => { if (!judges.has(m)) judges.set(m, { model: m, k: null }); });
    const at = (k) => {
      const c = cycles.find((x) => x.k === k);
      if (Array.isArray(c?.gate?.system_exclude)) return c.gate.system_exclude.slice().sort();
      if (!deweight) return [];
      return [...judges.values()].filter((j) => j.k !== null && (recorded ? j.k === 0 : j.k <= k)).map((j) => j.model).sort();
    };
    judges.forEach((j) => {
      const first = cycles.find((c) => at(c.k).includes(j.model));
      j.voteFrom = first ? first.k : null;
    });
    const same = (k1, k2) => at(k1).join('|') === at(k2).join('|');
    // With deweighting off every vote counts everywhere, so a flag changed nothing.
    return { judges: [...judges.values()].filter((j) => deweight || j.voteFrom !== null), at, same, deweight };
  }
  // One sentence per flagged judge, for the Run page and the Audit.
  function leftOutWords(exp, judgeIds = exp?.judge_models || []) {
    const info = panelLeftOut(exp);
    return info.judges.map((j) => {
      const share = typeof j.share === 'number' ? `${Math.round(j.share * 100)}% of its answers on ${j.k === 0 ? 'the first' : `iteration ${j.k}’s`} training batch were “${String(j.label || '').replace(/_/g, ' ')}”` : 'it answered nearly every training image the same way';
      if (j.voteFrom !== null) {
        const rest = judgeIds.filter((m) => m !== j.model && !info.at(j.voteFrom).includes(m));
        const alone = rest.length === 1 ? ` From then on the panel is ${modelName(rest[0])} alone.` : '';
        return `${j.voteFrom === 0 ? 'From the start' : `From iteration ${j.voteFrom}`}, ${modelName(j.model)} was left out of the panel’s vote: ${share}, a sign it was not following the policy.${alone}`;
      }
      return `${modelName(j.model)} was flagged${j.k !== null ? ` in ${cycleName(j.k).toLowerCase()}` : ''}: ${share}. Its votes stopped shaping the examples sent to the drafter; the panel’s vote still counted it.`;
    });
  }
  // Since PR 7's 54a525d the gate counts every validation image (basis "all"), an undecided one as
  // not flagged; older gates compared only the images both versions decided ("common").
  const gateBasisOf = (g) => (g?.basis || g?.comparison?.basis || 'common');
  // The start and the policy in force at the end, scored side by side. The last kept cycle's gate
  // re-measures the starting policy against the edit it kept (rule.anchor), with the same judges and
  // images; stored per-cycle scores can come from different panels.
  function likeForLike(exp) {
    const cycles = exp?.cycles || [];
    const kept = [...cycles].reverse().find((c) => c.status === 'accepted');
    const an = kept?.gate?.rule?.anchor;
    const num = (v) => typeof v === 'number' && Number.isFinite(v);
    if (!an || ![an.recall_start, an.recall_candidate, an.fpr_start, an.fpr_candidate].every(num)) return null;
    return { k: kept.k, n: an.n_common ?? kept.gate?.comparison?.n_common ?? null, basis: gateBasisOf(kept.gate),
      start: { recall: an.recall_start, fpr: an.fpr_start }, end: { recall: an.recall_candidate, fpr: an.fpr_candidate } };
  }
  const judgeNames = (ids) => {
    const names = (ids || []).map(modelName);
    return names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names.join('');
  };
  window.rushRunPicker = { inScope, nameRuns, runName, runNameInline, optionsHtml: runOptionsHtml, label: runOptionLabel, isOld: isOldRun, settle: settleRun, shown: shownRun, lastUpdate, longDate, judgeNames, modelName, withEffort, panelLeftOut, leftOutWords, likeForLike, runObjective };

  let askedRun = (() => {
    try { return new URLSearchParams(window.location.search).get('run'); } catch (err) { return null; }
  })();
  let firstList = true;
  async function loadList(preserveSelection = true) {
    let payload;
    const chosen = await window.rushLabExperiment; // It names the runs, and one of them opens first.
    // In the archive's Prompt lab it is the run of the fullest graph (demos.js).
    if (firstList && askedRun === null) askedRun = (!window.rushArchive ? chosen?.graph : (location.hash === '#lab' || isLabAnchor(location.hash.slice(1))) && (window.rushLabExample || window.rushFullest)?.run) || null;
    try {
      payload = await window.rushApiGetJson('/api/experiments');
    } catch (err) {
      $('#experimentStatusLine').textContent = 'Experiments API unavailable.';
      if (!state.current) {
        setRunState('offline');
        $('#experimentSummary').innerHTML = emptyStateHtml('offline');
      }
      return;
    }
    const area = activeArea();
    state.list = nameRuns(payload?.experiments || []).filter((e) => e.area === area && inScope(e)).map(settleRun).filter(shownRun);
    const select = $('#experimentSelect');
    const previous = preserveSelection ? select.value : '';
    select.innerHTML = state.list.length
      ? runOptionsHtml(state.list)
      : '<option value="">No runs yet. Start run #1 above</option>';
    if (previous && state.list.some((e) => e.experiment_id === previous)) {
      select.value = previous;
    }
    // A link with ?run=<id> (from the Findings section) opens that run once, on the first load.
    if (askedRun !== null) {
      if (state.list.some((e) => e.experiment_id === askedRun)) {
        // Nothing opened or stepped to in the run before it carries over.
        if (select.value !== askedRun) {
          Object.assign(state, { kgManual: false, kgCycleK: null, followedVersion: null, renderSigs: {} });
          state.expandedCycles.clear();
          state.ledgerPanes.clear();
        }
        select.value = askedRun;
        state.followRun = true;
      }
      askedRun = null;
    }
    // The archive opens on its newest run, and its graph on the rules that run ended with.
    if (firstList && window.rushArchive) state.followRun = true;
    // A page opened at #run-history (a Findings link, a bookmark) lands on the run once it is drawn.
    const landOnRun = firstList && location.hash === '#run-history';
    firstList = false;
    // A run the SME just started wins the selection the moment it appears.
    if (state.pendingRunNumber !== null) {
      const started = state.list.find((e) => e.run_number === state.pendingRunNumber);
      if (started) {
        select.value = started.experiment_id;
        state.followRun = true;
        state.pendingRunNumber = null;
        state.kgManual = false;
        state.kgCycleK = null;
        state.followedVersion = null;
        state.expandedCycles.clear();
        state.ledgerPanes.clear();
        state.renderSigs = {};
        const startStatus = $('#experimentStartStatus');
        if (startStatus) startStatus.textContent = `Run #${started.run_number} is live below.`;
      }
    }
    renderPanelSummary();
    if (select.value) {
      await loadDetail(select.value);
      // The blocks above the run history fill in after the page has scrolled to it, which pushes
      // the picked run down the screen (on a phone, off it). Land on it again once it is drawn.
      if (landOnRun) document.getElementById('run-history')?.scrollIntoView({ block: 'start' });
    } else {
      state.current = null;
      renderDetail();
    }
  }

  // The run of a study's graph begins after the page has opened. The lab names it, and every page moves
  // to it. The answer says whether the run is listed yet.
  window.rushFollowRun = async (id) => {
    askedRun = id;
    await loadList();
    return state.list.some((e) => e.experiment_id === id);
  };

  // While another run loads, the panels keep the previous render, dimmed.
  function setRunBusy(busy) {
    $('#experiment')?.toggleAttribute('data-run-busy', busy);
    $('#experimentSummary')?.setAttribute('aria-busy', String(busy));
  }

  // Only the newest request may paint: on a fast switch from run A to run B, A's late answer
  // (or a poll timer still set for A) must not replace B.
  let detailSeq = 0;
  async function loadDetail(experimentId) {
    if (!experimentId) return;
    const seq = ++detailSeq;
    if (state.pollTimer) window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
    let detail;
    try {
      detail = await window.rushApiGetJson(`/api/experiments/${encodeURIComponent(experimentId)}`);
    } catch (err) {
      if (seq !== detailSeq) return;
      setRunBusy(false);
      $('#experimentStatusLine').textContent = `Failed to load ${experimentId} — retrying.`;
      schedulePoll();
      return;
    }
    if (seq !== detailSeq) return;
    state.current = settleRun(detail);
    setRunBusy(false);
    renderDetail();
    schedulePoll();
  }

  function schedulePoll() {
    if (state.pollTimer) window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
    if (state.current?.status === 'running') {
      state.pollTimer = window.setTimeout(() => {
        loadDetail(state.current.experiment_id);
      }, POLL_MS);
    }
  }

  // ---- KG auto-follow -------------------------------------------------------

  function kgShowVersion(version, scroll = false) {
    const versionSelect = document.querySelector('#policyGraphVersion');
    if (versionSelect && version) {
      if (!Array.from(versionSelect.options).some((o) => o.value === version)) {
        const option = document.createElement('option');
        option.value = version;
        option.textContent = window.rushPolicyGraph?.versionName(version) || '';
        versionSelect.appendChild(option);
      }
      versionSelect.value = version;
      versionSelect.dispatchEvent(new Event('change'));
    }
    // The graph lives in the Prompt lab, so a jump from the Run page opens it there.
    if (scroll) {
      if (window.rushLab) window.rushLab.open('graph');
      else document.querySelector('#policyEvolution')?.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth' });
    }
  }

  function syncPolicyGraphVersion() {
    // Keep the KG panel on the version the SELECTED run implies: the version
    // in force at the stepper's k, the base version for a fresh run with no
    // closed cycles yet (a restarted run must snap back to k=0), the newest
    // accepted version while a run is live. Manual chip-stepping pauses this
    // for the run.
    const exp = state.current;
    if (!exp || state.kgManual || !state.followRun) return;
    const cycles = (exp.cycles || []).filter((c) => typeof c.k === 'number' && c.status !== 'open');
    const version = cycles.length
      ? versionInForceAfter(cycles, state.kgCycleK ?? cycles[cycles.length - 1].k)
      : (exp.base_version || 'v0.1');
    if (version && version !== state.followedVersion) {
      state.followedVersion = version;
      kgShowVersion(version, false);
    }
  }

  // ---- policy evolution ↔ cycles: step the graph through k ------------------

  function versionInForceAfter(cycles, k) {
    let version = state.current?.base_version || 'v0.1';
    cycles.forEach((c) => {
      if (c.k <= k && c.status === 'accepted' && c.new_version) version = c.new_version;
    });
    return version;
  }

  const counted = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  // A graph of pairs begins with a step that adds no rule (pipeline/experiment/pair_growth.py): the program puts
  // labeled images beside an image in doubt between two labels. No model writes a word of it, so it never counts as
  // rules. How many pairs such a step adds, in words, or nothing for any other step.
  function pairsAdded(c, area) {
    const n = c?.in_doubt && !c.learned?.length ? (c.edit_summary || []).length : 0;
    return n ? `${n} pair${n === 1 ? '' : 's'} of ${area === 'MNIST_Digits' ? 'digits' : 'labels'}` : '';
  }

  // What the policy holds at a version, in words: what the run began with, then what it had kept. `pairs` and `rules`
  // are its two parts. Version numbers stay in the addresses and records, never on the page.
  function policyParts(version, exp = state.current) {
    const cold = exp?.base_version === 'v0.0';
    let rules = 0, changes = 0, pairs = '', onlyRules = cold;
    for (const c of (exp?.cycles || []).filter((x) => x.k > 0 && x.status === 'accepted' && x.new_version)) {
      const more = pairsAdded(c, exp.area);
      if (more) pairs = more;
      else {
        const rows = learnedOf(c);
        const added = rows.filter((row) => row.change === 'added').length;
        onlyRules = onlyRules && added > 0 && added === rows.length;
        rules += added;
        changes += 1;
      }
      if (c.new_version === version) return { pairs, rules: !changes ? '' : onlyRules ? counted(rules, 'rule') : counted(changes, 'change') };
    }
    return { pairs: '', rules: cold ? 'no rules' : 'starting rules' };
  }
  function policyName(version, exp = state.current) {
    const { pairs, rules } = policyParts(version, exp);
    return [pairs, rules].filter(Boolean).join(', ');
  }

  const startName = (exp = state.current) => window.rushStartName(exp?.base_version || 'v0.1');

  // The numbers a growth card shows: the gate's own after a recall and FPR gate (the candidate's,
  // kept or not), else the panel's stored scores.
  function learnedOf(c) {
    if (Array.isArray(c.learned) && c.learned.length) return c.learned.filter((row) => row && (row.kind === 'node' || row.node_id));
    return c.edit_summary || [];
  }
  function growthRates(c, cycles) {
    const pick = (recall, fpr) => (typeof recall === 'number' && typeof fpr === 'number'
      ? { recall, fpr, digits: RushRateAxes.digits(recall), fpd: Math.abs(fpr) < 0.01 && fpr !== 0 ? 2 : 1 } : null);
    const g = c.gate;
    if (g?.objective === 'recall_fpr') return pick(g.recall_after, g.fpr_after);
    if (c.k === 0) {
      const first = cycles.find((x) => x.gate?.objective === 'recall_fpr' && typeof x.gate.recall_before === 'number');
      if (first) return pick(first.gate.recall_before, first.gate.fpr_before);
    }
    const scores = c.k === 0 || c.status === 'accepted' ? c.metrics?.test?.system : c.metrics?.test_candidate?.system;
    if (!scores) return null;
    const pos = positiveClassOf(scores);
    const pc = pos ? scores.per_class?.[pos] : null;
    return pick(pc ? pc.recall : scores.macro_recall, pc ? pc.fpr : scores.macro_fpr);
  }
  // A small drawing of a graph version: the root in the middle, each branch on a ring around it,
  // nodes new in this version filled, nodes the cycle's edit touched ringed (red when dropped).
  const kgGraphCache = new Map();
  function kgGraph(area, version) {
    const key = `${area}|${version}`;
    if (!kgGraphCache.has(key)) {
      kgGraphCache.set(key, window.rushApiGetJson(`/api/policy/graph?area=${encodeURIComponent(area)}&version=${encodeURIComponent(version)}`)
        .then((g) => ({ nodes: Array.isArray(g?.nodes) ? g.nodes : [] }))
        .catch(() => null));
    }
    return kgGraphCache.get(key);
  }
  function growthGlyph(nodes, { added = new Set(), touched = new Set(), dropped = false } = {}) {
    if (!nodes.length) return '';
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const depth = (n) => { let d = 0; let cur = n; const seen = new Set(); while (cur?.parent && byId.has(cur.parent) && !seen.has(cur.parent)) { seen.add(cur.parent); d += 1; cur = byId.get(cur.parent); } return d; };
    const roots = nodes.filter((n) => !n.parent || !byId.has(n.parent));
    const firsts = nodes.filter((n) => depth(n) === 1).sort((a2, b2) => String(a2.id).localeCompare(String(b2.id)));
    const angle = new Map();
    firsts.forEach((n, i) => angle.set(n.id, -Math.PI / 2 + (2 * Math.PI * i) / Math.max(1, firsts.length)));
    const pos = new Map();
    const cx = 66, cy = 29;
    roots.forEach((n, i) => pos.set(n.id, [cx + (i - (roots.length - 1) / 2) * 10, cy]));
    const branchOf = (n) => { let cur = n; while (cur && depth(cur) > 1) cur = byId.get(cur.parent); return cur; };
    const deeper = nodes.filter((n) => depth(n) >= 1).sort((a2, b2) => depth(a2) - depth(b2) || String(a2.id).localeCompare(String(b2.id)));
    const spread = Math.PI / Math.max(2, firsts.length);
    const siblings = new Map();
    deeper.forEach((n) => {
      const d = depth(n);
      const base = angle.get(branchOf(n)?.id) ?? 0;
      let a2 = base;
      if (d > 1) {
        const key = `${branchOf(n)?.id}|${d}`;
        const i = siblings.get(key) || 0;
        siblings.set(key, i + 1);
        a2 = base + (i % 2 ? 1 : -1) * Math.ceil(i / 2) * spread * 0.45;
      }
      const rx = 18 + 17 * Math.min(d, 3), ry = 8 + 7 * Math.min(d, 3);
      pos.set(n.id, [cx + Math.cos(a2) * rx, cy + Math.sin(a2) * ry]);
    });
    const r1 = (v) => Math.round(v * 10) / 10;
    const links = nodes.filter((n) => n.parent && pos.has(n.parent) && pos.has(n.id))
      .map((n) => { const [x1, y1] = pos.get(n.parent); const [x2, y2] = pos.get(n.id); return `<line x1="${r1(x1)}" y1="${r1(y1)}" x2="${r1(x2)}" y2="${r1(y2)}"/>`; }).join('');
    const dots = nodes.filter((n) => pos.has(n.id)).map((n) => {
      const [x0, y0] = pos.get(n.id);
      const cls = added.has(n.id) ? 'is-new' : touched.has(n.id) ? (dropped ? 'is-tried' : 'is-touched') : (!n.parent ? 'is-root' : '');
      return `<circle class="${cls}" cx="${r1(x0)}" cy="${r1(y0)}" r="${!n.parent ? 3.6 : added.has(n.id) || touched.has(n.id) ? 3.4 : 2.4}"/>`;
    }).join('');
    return `<g class="kgg-links">${links}</g><g class="kgg-dots${dropped ? ' is-dropped' : ''}">${dots}</g>`;
  }
  async function fillGrowthGlyphs(host, exp, cycles) {
    const area = exp.area || activeArea();
    const idOf = (row) => String(row.node_id || row.path || '').replace(/\.md$/, '').split('/').pop();
    await Promise.all([...host.querySelectorAll('.kgg-glyph')].map(async (svg) => {
      const k = Number(svg.dataset.kggK);
      const c = cycles.find((x) => x.k === k);
      const now = await kgGraph(area, svg.dataset.kggVersion);
      if (!svg.isConnected) return;
      if (!now) {
        // The version's files are not on this site (a run saved elsewhere): say so instead of a blank.
        svg.classList.add('is-missing');
        svg.innerHTML = '<text x="66" y="33" text-anchor="middle">graph not saved here</text>';
        return;
      }
      const prev = svg.dataset.kggBefore ? await kgGraph(area, svg.dataset.kggBefore) : null;
      const accepted = c?.status === 'accepted';
      const ids = new Set(now.nodes.map((n) => n.id));
      const added = accepted && prev ? new Set(now.nodes.map((n) => n.id).filter((id) => !prev.nodes.some((n) => n.id === id))) : new Set();
      const touched = new Set(c && c.k > 0 ? learnedOf(c).map(idOf).filter((id) => ids.has(id)) : []);
      svg.innerHTML = growthGlyph(now.nodes, { added, touched, dropped: c && c.k > 0 && !accepted });
    }));
  }

  function keptPolicyNote(exp, version) {
    const edits = (exp.cycles || []).filter(c => c.k > 0 && c.status === 'accepted');
    const source = edits.find(c => c.new_version === version);
    if (pairsAdded(source, exp.area)) return `They came in iteration ${source.k}, with their hard cases. ${exp.status === 'running' ? 'No rule kept yet.' : 'No rule was kept.'}`;
    if (source) return `The last one was kept in iteration ${source.k}.`;
    return exp.status === 'running' ? 'No change kept yet.' : 'No change was kept.';
  }

  function droppedProposal(c) {
    return c?.k > 0 && c.status === 'skipped'
      && Boolean(c.proposal_id || c.gate?.decision === 'skip' || c.edit_summary?.length || c.draft_screen?.screens?.length);
  }

  function renderKgCycles() {
    const host = $('#experimentKgCycles');
    if (!host) return;
    const exp = state.current;
    const cycles = (exp?.cycles || []).filter((c) => typeof c.k === 'number' && c.status !== 'open');
    if (!exp || !cycles.length) { host.innerHTML = ''; return; }
    const ks = cycles.map((c) => c.k);
    if (!state.kgManual || state.kgCycleK === null || !ks.includes(state.kgCycleK)) {
      // A finished run opens on the last change that it kept, not on a later try that it dropped.
      const kept = exp.status === 'running' ? null : cycles.findLast((c) => c.status === 'accepted');
      state.kgCycleK = (kept || cycles.at(-1)).k;
    }
    const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
    const chips = cycles.map((c, i) => {
      const accepted = c.status === 'accepted';
      const active = c.k === state.kgCycleK;
      const inForce = versionInForceAfter(cycles, c.k);
      const before = i > 0 ? versionInForceAfter(cycles, cycles[i - 1].k) : null;
      const r = growthRates(c, cycles);
      const stage = c.k > 0 && !accepted ? funnelStage(c) : null;
      const stageWord = stage ? (STAGES.find(([key]) => key === stage) || [])[1] || stage : '';
      const tag = c.k === 0 ? 'starting policy'
        : accepted ? `kept · ${pairsAdded(c, exp.area) || plural(learnedOf(c).length || 1, 'rule')} ${learnedOf(c).every((row) => row.change === 'added') ? 'added' : 'edited'}` : stageWord || c.status;
      const name = c.k === 0 ? 'Start' : `Iteration ${c.k}`;
      const title = c.k === 0 ? `What the run started from: ${startName(exp)}`
        : accepted ? `Iteration ${c.k} kept its edit: ${policyName(inForce, exp)} so far` : `Iteration ${c.k} did not keep its edit (${stageWord || c.status}); ${policyName(inForce, exp)} stayed in force`;
      return `<button type="button" class="experiment-kg-chip kgg-card${active ? ' experiment-kg-chip--active' : ''}${accepted ? ' experiment-kg-chip--accepted' : ''}${c.k === 0 ? ' experiment-kg-chip--base' : ''}${c.k > 0 && !accepted ? ' is-dropped' : ''}" data-kg-k="${c.k}" title="${esc(title)}" aria-pressed="${active}">`
        + `<svg class="kgg-glyph" viewBox="0 0 132 58" aria-hidden="true" data-kgg-version="${esc(inForce)}" data-kgg-before="${esc(before || '')}" data-kgg-k="${c.k}"></svg>`
        + `<span class="kgg-name"><b>${esc(name)}</b>${c.k === 0 || accepted ? `<em>${esc(policyName(inForce, exp))}</em>` : ''}</span>`
        + `<small class="kgg-rates">${r ? `<span><i>Recall</i> <b>${esc(fmtPct(r.recall, r.digits))}</b></span><span><i>False alarms</i> <b>${esc(fmtPct(r.fpr, r.fpd))}</b></span>` : '&nbsp;'}</small>`
        + `<small class="kgg-tag">${droppedProposal(c) && r && stage !== 'other' ? 'Rejected · ' : ''}${esc(tag)}</small></button>`;
    }).join('');
    const version = versionInForceAfter(cycles, state.kgCycleK);
    // The final accepted policy is the run's PRODUCT for downstream
    // consumers — a directory of .md node files (policy-graph/<area>/<v>/)
    // served whole by /api/policy/render. Offer it right where the version
    // in force is announced: view, download, and the compressed digest.
    const finalVersion = versionInForceAfter(cycles, cycles[cycles.length - 1].k);
    const artifactBase = `/api/policy/render?area=${encodeURIComponent(exp.area || '')}&version=${encodeURIComponent(finalVersion)}`;
    const policyLabel = exp.status === 'running' ? 'The policy so far' : 'The policy at the end';
    const selected = cycles.find(c => c.k === state.kgCycleK);
    const artifactLinks = `
      <span class="experiment-kg-note experiment-kg-artifact">
        <span><strong>${policyLabel}: ${esc(policyName(finalVersion, exp))}</strong><br>${esc(keptPolicyNote(exp, finalVersion))}</span>
        <span class="kg-policy-links">
          <a href="${artifactBase}&render=full" target="_blank" rel="noopener"
             title="The question and ${policyParts(finalVersion, exp).pairs ? 'all that was added to it, in one text. No model gets all of it at once' : 'every rule, as the judges are given them'}">Read it${icon('out')}</a>
          <a href="${artifactBase}&render=full" download="${esc(exp.area || 'policy')}-${esc(finalVersion)}-policy.md"
             title="Download this policy as one Markdown file">Download${icon('down')}</a>
          <a href="${artifactBase}&render=compressed" target="_blank" rel="noopener"
             title="The shorter text for judges with a small context">Short version${icon('out')}</a>
        </span>
      </span>`;
    const at = ks.indexOf(state.kgCycleK);
    const focused = document.activeElement && host.contains(document.activeElement) ? document.activeElement : null;
    const refocus = focused ? (focused.dataset.kgStep ? `[data-kg-step="${focused.dataset.kgStep}"]` : (focused.dataset.kgK ? 'chip' : '')) : '';
    host.innerHTML = `
      <div class="hx-stepper">
        <span class="experiment-kg-strip-label">Edits tested</span>
        <button type="button" class="experiment-kg-step" data-kg-step="-1" aria-label="Previous iteration"${at <= 0 ? ' disabled' : ''}>${icon('chevron')}</button>
        <div class="experiment-kg-chip-row" role="group" aria-label="Iterations">${chips}</div>
        <button type="button" class="experiment-kg-step" data-kg-step="1" aria-label="Next iteration"${at >= ks.length - 1 ? ' disabled' : ''}>${icon('chevron')}</button>
      </div>
      <div class="hx-stepper-meta">
        ${droppedProposal(selected) && version !== finalVersion ? `<span>After iteration ${esc(selected.k)} the policy held <strong>${esc(policyName(version, exp))}</strong>.</span>` : ''}
        ${artifactLinks}
      </div>`;
    // Keep the selected node in view inside its own scroller (never the page).
    const row = host.querySelector('.experiment-kg-chip-row');
    const current = host.querySelector('.experiment-kg-chip--active');
    if (row && current && row.scrollWidth > row.clientWidth) {
      row.scrollLeft += current.getBoundingClientRect().left - row.getBoundingClientRect().left
        - (row.clientWidth - current.offsetWidth) / 2;
    }
    // Rebuilding the strip must not drop keyboard focus.
    if (refocus) {
      const target = refocus === 'chip' ? current : host.querySelector(refocus);
      (target && !target.disabled ? target : current)?.focus({ preventScroll: true });
    }
    host.querySelectorAll('.experiment-kg-chip').forEach((chip) => {
      chip.addEventListener('click', () => selectPolicyCycle(Number(chip.dataset.kgK)));
    });
    fillGrowthGlyphs(host, exp, cycles);
    host.querySelectorAll('.experiment-kg-step').forEach((button) => {
      button.addEventListener('click', () => {
        const idx = ks.indexOf(state.kgCycleK);
        const next = ks[Math.min(ks.length - 1, Math.max(0, idx + Number(button.dataset.kgStep)))];
        selectPolicyCycle(next);
      });
    });
  }

  // One cycle chosen by hand: the strip, the graph and the list of changes all move
  // to it, and the automatic follow pauses for this run. Used by the strip and by the
  // ledger's "View vX" buttons, so the graph never opens beside another cycle's changes.
  function selectPolicyCycle(k) {
    const cycles = (state.current?.cycles || []).filter((c) => typeof c.k === 'number' && c.status !== 'open');
    if (!cycles.some((c) => c.k === k)) return false;
    state.kgCycleK = k;
    state.kgManual = true;
    kgShowVersion(versionInForceAfter(cycles, k), false);
    renderKgCycles();
    renderPolicyChanges();
    window.dispatchEvent(new CustomEvent('rush-audit-refresh'));
    return true;
  }

  // ---- rendering ------------------------------------------------------------

  // Which state the lower page is in: 'ready' shows the run panels, anything
  // else ('loading' until the first list arrives, 'empty', 'offline') hides them
  // and leaves one designed placeholder in the summary host (history.css).
  function setRunState(value) {
    const root = $('#experiment');
    if (root) root.dataset.runState = value;
    announceRun(value);
  }

  // Tells the Prompt lab which run its policy views follow. Sent when it changes.
  function announceRun(runState) {
    const exp = runState === 'ready' ? state.current : null;
    const cycles = exp?.cycles || [];
    const detail = {
      state: runState,
      run: exp ? {
        id: exp.experiment_id, number: exp.run_number, status: exp.status, dryRun: !!exp.dry_run,
        baseVersion: exp.base_version, currentVersion: exp.current_version,
        accepted: cycles.filter((c) => c.status === 'accepted').length,
        cycles: Math.max(0, cycles.length - 1)
      } : null
    };
    const sig = JSON.stringify(detail);
    if (sig === state.announcedRun) return;
    state.announcedRun = sig;
    window.rushRunContext = detail;
    window.dispatchEvent(new CustomEvent('rush-run-changed', { detail }));
  }

  function emptyStateHtml(kind) {
    if (kind === 'offline') {
      return `<div class="ui-empty hx-empty">${icon('inbox', 'glyph')}
        <strong>Run history is unavailable</strong>
        <p>The experiments API did not answer. Check that the RUSH web server is running, then refresh.</p>
      </div>`;
    }
    return `<div class="ui-empty hx-empty">${icon('inbox', 'glyph')}
      <strong>No runs yet</strong>
      <p>Configure the judge panel above and start run #${esc(nextRunNumber())}. The seed fixes the sample order. Model answers can vary.</p>
      <button type="button" class="ui-btn ui-btn--primary primary-action" data-hx-configure>${icon('up')} Go to the configuration</button>
    </div>`;
  }

  const RUN_STATUS_CHIP = {
    completed: 'ui-chip--good', running: 'ui-chip--cool', failed: 'ui-chip--risk', stopped: 'ui-chip--warm', unfinished: 'ui-chip--warm'
  };

  // Status as a chip, then the rest of the phase line. Live runs stream their
  // phase (incl. "137/500 calls · $0.42" while a child labels); the spinner
  // marks the run as in flight at a glance.
  function renderStatusLine(exp) {
    const statusLine = $('#experimentStatusLine');
    const status = String(exp.status || '');
    const running = status === 'running';
    let detail = String(exp.phase || (running ? 'running…' : ''));
    if (detail.toLowerCase().startsWith(`${status.toLowerCase()}:`)) detail = detail.slice(status.length + 1);
    else if (detail === status) detail = '';
    if (status === 'completed') detail = '';
    // A growth that was ended by hand, so that its study could go on, is a full run and no broken one.
    const ended = status === 'stopped' && exp.growth_stopped;
    if (ended) detail = String(ended);
    if (status === 'unfinished') {
      const last = lastUpdate(exp);
      detail = last ? `stopped without finishing; last update ${longDate(last)}, ${last.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })}` : 'stopped without finishing';
    }
    detail = detail.trim().replace(/\s*->\s*/g, ' \u2192 ');
    statusLine.innerHTML = `<span class="ui-chip ${running ? '' : 'ui-chip--dot '}${RUN_STATUS_CHIP[ended ? 'completed' : status] || ''}">`
      + `${running ? '<span class="spinner" aria-hidden="true"></span>' : ''}${esc(ended ? 'finished' : STATUS_WORD[status] || status || 'unknown')}</span>`
      + (detail ? ` <span class="hx-status-detail">${esc(detail)}</span>` : '');
  }

  const PIP_KIND = { accepted: 'accepted', skipped: 'skipped', no_misalignments: 'flat', failed: 'failed', stopped: 'stopped', open: 'open', stacked: 'flat' };

  function renderDetail() {
    const summary = $('#experimentSummary');
    const statusLine = $('#experimentStatusLine');
    const exp = state.current;
    if (!exp) {
      setRunState('empty');
      summary.innerHTML = emptyStateHtml('empty');
      $('#experimentChart').innerHTML = '';
      $('#experimentJudgeTable').innerHTML = '';
      $('#experimentLedger').innerHTML = '';
      $('#experimentHoldout').innerHTML = '';
      ['#experimentKgCycles', '#experimentPolicyChanges', '#experimentConfusion', '#experimentChartLegend', '#experimentWhy'].forEach((sel) => {
        const el = $(sel);
        if (el) el.innerHTML = '';
      });
      // Invalidate any in-flight async renders so they can't repaint the
      // hosts we just cleared.
      state.policyChangesToken += 1;
      state.confusionToken += 1;
      state.renderSigs = {};
      state.jobToken = null;
      const liveCard = $('#experimentLiveCard');
      if (liveCard) { liveCard.hidden = true; liveCard.innerHTML = ''; }
      statusLine.textContent = '';
      return;
    }
    setRunState('ready');
    renderStatusLine(exp);

    const cycles = exp.cycles || [];
    const accepted = cycles.filter((c) => c.status === 'accepted');
    const baseline = cycles.find((c) => c.k === 0);
    // The policy in force at the end is the last cycle that stored scores (a skipped or open
    // cycle stores none, which used to blank the numbers).
    const inForce = [...cycles].reverse().find((c) => c?.metrics?.test?.system) || null;
    // A cycle cut short (open, or stopped with the run) tried no edit.
    const tried = cycles.filter((c) => typeof c.k === 'number' && c.k >= 1 && c.status !== 'open' && c.status !== 'stopped');
    // Where the judges made no mistake there was nothing to edit.
    const idle = tried.filter((c) => c.status === 'no_misalignments').length;
    const policyMoved = exp.base_version !== exp.current_version;
    const drafterSpend = cycles.reduce((sum, c) => sum + (c.drafter?.cost_usd || 0), 0);
    const gateMode = exp.gate_mode === 'agent_only' ? 'critic decides · scores advisory' : 'critic veto';
    const gateLabel = recordedGateLabel(exp);
    const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
    // What happened, in one or two sentences.
    const ran = {
      completed: 'finished',
      running: `is running, ${plural(tried.length, 'iteration')} of ${exp.k_max ?? '?'} done`,
      stopped: `${exp.growth_stopped ? 'finished: growth was ended by hand' : 'stopped'} after ${plural(tried.length, 'iteration')}`,
      failed: cycles.length ? `failed after ${plural(tried.length, 'iteration')}` : 'stopped before it had a score',
      unfinished: `stopped without finishing${lastUpdate(exp) ? ` on ${longDate(lastUpdate(exp))}` : ''}, ${cycles.some((c) => c.k >= 1 && c.status === 'open')
        ? `during iteration ${cycles.filter((c) => c.k >= 1 && c.status === 'open').pop().k}` : `after ${plural(tried.length, 'iteration')}`} of ${exp.k_max ?? '?'}`
    }[exp.status] || String(exp.status || '');
    // Stacked drafts (PR 7 --stack-size): the gate judged stacks, not single edits.
    const stackGates = tried.filter((c) => Array.isArray(c.stack_gate?.cycles) && c.stack_gate.cycles.length);
    const stackDrafts = tried.filter((c) => c.stack).length;
    const keptStacks = stackGates.filter((c) => c.status === 'accepted').length;
    const kept = stackGates.length
      ? `It took ${plural(stackDrafts, 'draft')} to the gate in ${plural(stackGates.length, 'stack')} and kept ${keptStacks ? plural(keptStacks, 'stack') : 'none'}${policyMoved ? `, from ${esc(startName(exp))} to ${esc(policyName(exp.current_version, exp))}` : `, so the judges still get ${esc(startName(exp))}`}.`
      : tried.length
      ? `It kept ${accepted.length} of ${plural(tried.length - idle, 'edit')}${policyMoved ? `, from ${esc(startName(exp))} to ${esc(policyName(exp.current_version, exp))}` : `, so the judges still get ${esc(startName(exp))}`}.${idle ? ` ${plural(idle, 'iteration')} had nothing to fix.` : ''}`
      : exp.status === 'failed' && /judge votes/.test(exp.error || '') ? 'A judge left too many images without a usable answer.'
      : exp.k_max === 0 ? `It only read ${esc(startName(exp))} and tried to learn nothing.`
      : `No edit has been tried yet. The judges get ${esc(startName(exp))}.`;
    const startScores = baseline?.metrics?.test?.system;
    const endScores = inForce?.metrics?.test?.system;
    // Use the recorded objective, including the legacy option on new runs.
    const byRates = runObjective(exp) === 'recall_fpr';
    const pos = positiveClassOf(startScores);
    const panel = panelLeftOut(exp);
    const digitsFor = (...v) => (v.some((x) => typeof x === 'number' && x !== 0) && v.every((x) => typeof x !== 'number' || Math.abs(x) < 0.01) ? 2 : 1);
    const rateOf = (m, key) => (pos ? m?.per_class?.[pos]?.[key] : m?.[key === 'recall' ? 'macro_recall' : 'macro_fpr']);
    const ratesSentence = (lead, a, b) => {
      const fd = digitsFor(a.fpr, b?.fpr);
      return b
        ? `${lead} the panel’s recall went from ${fmtPct(a.recall)} to ${fmtPct(b.recall)} and its false positives from ${fmtPct(a.fpr, fd)} to ${fmtPct(b.fpr, fd)}.`
        : `${lead} the panel’s recall was ${fmtPct(a.recall)} and its false positives ${fmtPct(a.fpr, fd)}.`;
    };
    const firstGate = cycles.find((c) => c.k >= 1 && c.gate && typeof c.gate.recall_before === 'number' && typeof c.gate.fpr_before === 'number')?.gate;
    const same = likeForLike(exp);
    let scored = '';
    // The gate's numbers name their base: every image (an undecided one counts as not flagged) or
    // the images both versions decided. The stored panel scores count only decided images.
    const onImages = (n, basis) => (basis === 'all'
      ? `on all ${n ? `${esc(n)} ` : ''}validation images (an undecided image counts as not flagged)`
      : `on the same ${n ? `${esc(n)} ` : ''}validation images`);
    if (byRates && accepted.length && same) {
      scored = ratesSentence(`Scored side by side ${onImages(same.n, same.basis)},`, same.start, same.end);
    } else if (byRates && !accepted.length && firstGate) {
      scored = ratesSentence(`At the start, ${onImages(firstGate.comparison?.n_common, gateBasisOf(firstGate)).replace('the same ', 'the ')},`, { recall: firstGate.recall_before, fpr: firstGate.fpr_before });
    } else if (byRates && startScores && typeof rateOf(startScores, 'recall') === 'number') {
      const a = { recall: rateOf(startScores, 'recall'), fpr: rateOf(startScores, 'fpr') };
      const moved = accepted.length && endScores && inForce !== baseline && panel.same(0, inForce.k);
      const decided = startScores.n_decided ? `on all ${thousands(startScores.n)} validation images (a tie counts as a miss)`
        : startScores.n ? `on the ${thousands(startScores.n)} validation images the panel decided` : 'on the validation images';
      scored = moved
        ? ratesSentence(`${decided[0].toUpperCase()}${decided.slice(1)},`, a, { recall: rateOf(endScores, 'recall'), fpr: rateOf(endScores, 'fpr') })
        : ratesSentence(`At the start, ${decided},`, a);
    } else if (startScores) {
      const moved = accepted.length && endScores && inForce !== baseline && panel.same(0, inForce.k);
      scored = moved
        ? `On the validation images the panel’s macro F1 went from ${fmtPct(startScores.macro_f1)} to ${fmtPct(endScores.macro_f1)}.`
        : `At the start the panel’s macro F1 was ${fmtPct(startScores.macro_f1)} on the validation images.`;
    }
    const leftOut = leftOutWords(exp);
    const cost = typeof exp.cost_usd_total === 'number' ? ` It cost ${fmtUsd(exp.cost_usd_total)}${exp.status === 'running' ? ' so far' : ''}.` : '';
    const started = runDate(exp);
    const oldNote = isOldRun(exp)
      ? `<p class="hx-old-note"><b>An older run.</b> It ran on ${esc(started.toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' }))} with ${esc(judgeNames(exp.judge_models))} as judges. The models on offer have changed since; start a run above for results with today’s judges.</p>`
      : '';
    // A run without steps has no drafter and no gate to describe.
    const onlyStart = exp.k_max === 0;
    const sees = exp.drafter_context === 'text_and_images' ? 'images requested' : exp.drafter_context === 'text_only' ? 'text only' : '';
    window.rushSpend?.render($('#experimentSpend'), exp.spend, { title: 'Spending in this run' });
    summary.innerHTML = `${oldNote}
      <p class="hx-headline"><b>${esc(runName(exp))} ${esc(ran)}.</b> ${kept} ${exp.cold_start ? '' : scored}${cost}${exp.dry_run ? ' <em class="ui-chip">dry run</em>' : ''}</p>
      ${leftOut.length ? `<p class="hx-panel-note"><b>The panel changed.</b> ${leftOut.map(esc).join(' ')}</p>` : ''}
      ${studyRecordHtml(exp)}
      ${requestLedgerHtml(exp)}
      <div class="experiment-summary-grid hx-tiles">
        <div><span>Judges</span><strong class="hx-judges">${(exp.judge_models || []).map((m) => modelHtml(m)).join('<br>') || '—'}</strong></div>
        ${onlyStart ? '' : `<div title="The drafter that proposes each policy edit, what it sees per example, and its spend across all iterations"><span>Drafter</span><strong>${exp.writers === 0 && exp.pool ? 'None <small>the program made every draft</small>' : modelHtml(withEffort(exp.drafter_model || 'openai/gpt-5.5', exp.drafter_effort)) + (sees ? ` <small>${sees}</small>` : '')}${drafterSpend > 0 ? ` <small>${fmtUsd(drafterSpend)}</small>` : ''}</strong></div>
        <div><span>Gate</span><strong>${exp.gate_mode === 'off'
          ? 'Off <small>keeps every measurable edit</small>'
          : exp.gate_mode === 'metric_only' || !exp.gate_model
            ? `Metric rule <small>${esc(gateLabel)}</small>`
            : `${modelHtml(exp.gate_model)} <small>${esc(gateMode)}${exp.gate_persona ? ` · ${esc(exp.gate_persona)}` : ''} · ${esc(gateLabel)}</small>`}</strong></div>`}
        <div><span>Images</span><strong class="hx-kv"><b><i>validation</i> ${thousands(exp.test_n)}</b>${onlyStart ? '' : `<b><i>training</i> ${trainedOn(exp)} per iteration</b>`}<b><i>benchmark (test)</i> locked</b><b><i>seed</i> ${esc(exp.seed)}</b></strong></div>
      </div>`;

    // Heavy panels re-render ONLY when their inputs changed — the 2.5s poll
    // must never rebuild the DOM under an expanded evidence row (scroll
    // jumps). Control listeners call the renderers directly, bypassing sigs.
    // status is part of every signature: when a run flips running→completed
    // the cycle array may be unchanged, but the empty-state text and the
    // "in progress" chart hint must repaint once (and only once).
    const id = exp.experiment_id;
    const st = exp.status;
    if (sigChanged('chart', [id, st, cycles])) renderChart();
    if (sigChanged('judges', [id, st, cycles])) renderJudgeTable();
    if (sigChanged('ledger', [id, st, cycles])) renderLedger();
    if (sigChanged('why', [id, st, cycles])) renderWhy();
    if (sigChanged('holdout', [id, st, exp.holdout, exp.benchmark])) renderHoldout();
    if (sigChanged('kg', [id, st, cycles])) renderKgCycles();
    syncPolicyGraphVersion();
    if (sigChanged('confusion', [id, st, cycles])) renderConfusion();      // async; caches per child run
    if (sigChanged('policyChanges', [id, st, cycles, state.kgCycleK])) renderPolicyChanges(); // async; token-guarded
    if (sigChanged('audit', [id, st, cycles, state.kgCycleK])) window.dispatchEvent(new CustomEvent('rush-audit-refresh'));
    renderLiveCard();       // async; own host, cheap
  }

  // ---- live labeling card (per-model progress + cancel) ---------------------

  async function discoverJobToken() {
    // Page reloaded while a run is in flight: find the running experiment job
    // in the registry so the live card + cancel button work again.
    try {
      const payload = await window.rushApiGetJson('/api/jobs?running=1');
      const jobs = payload?.jobs || [];
      const experimentId = state.current?.experiment_id;
      const running = jobs.find((j) => j?.kind === 'experiment'
        && (!j.experiment_id || !experimentId || j.experiment_id === experimentId));
      if (running) state.jobToken = running.job_id || null;
    } catch (err) { /* registry unavailable — the card stays hidden */ }
  }

  async function renderLiveCard() {
    const host = $('#experimentLiveCard');
    if (!host) return;
    const exp = state.current;
    if (!exp || exp.status !== 'running') {
      host.hidden = true;
      if (host.innerHTML) host.innerHTML = '';
      return;
    }
    if (!state.jobToken) await discoverJobToken();
    if (!state.jobToken) { host.hidden = true; return; }
    let payload;
    try {
      payload = await window.rushApiGetJson(`/api/runs/${encodeURIComponent(state.jobToken)}/status`);
    } catch (err) { host.hidden = true; return; }
    if (state.current?.status !== 'running') { host.hidden = true; return; }
    const completed = payload?.completed_calls ?? 0;
    const expected = payload?.expected_calls ?? 0;
    const cost = payload?.recorded_cost_usd ?? payload?.running_cost_usd_estimate;
    const pct = expected ? Math.min(100, Math.round((completed / expected) * 100)) : 0;
    // The registry tracks the CURRENT labeling child; when that child has
    // finalized but the job is still alive, the driver is between passes
    // (drafting / gating / scoring) — say so instead of showing a stuck bar.
    const betweenPasses = Boolean(payload?.finished_at);
    const fmtNum = (v, d = 1) => (typeof v === 'number' && Number.isFinite(v)) ? v.toFixed(d) : '—';
    const rows = (payload?.per_model || []).map((m) => {
      const name = String(m.model || m.model_id || '');
      const done = m.calls_done ?? m.n_calls ?? 0;
      const total = m.calls_total ?? '—';
      // Provider-consistent processed-token total from the backend (Anthropic
      // cache reads/writes added back in); fall back to in+out for old runs.
      const toks = m.total_tokens
        || ((m.total_input_tokens || 0) + (m.total_output_tokens || 0));
      const cached = m.total_cached_input_tokens || 0;
      const cachedPct = (toks > 0 && cached > 0) ? Math.round((cached / toks) * 100) : 0;
      const cachedNote = cachedPct > 0
        ? `<span class="hint" title="${cached.toLocaleString()} input tokens served from the provider's prompt cache at a discounted rate"> · ${cachedPct}% cached</span>`
        : '';
      const modelCost = m.total_cost_usd ?? m.total_cost;
      return `<tr class="${m.done ? 'experiment-live-row--done' : ''}">
        <td>${esc(name)}<span class="hint"> ${esc(done)}/${esc(total)} judgments${m.done ? ' · done' : ''}</span></td>
        <td>${fmtNum(m.avg_s_per_call, 2)}</td>
        <td>${fmtNum(m.tokens_per_sec)}</td>
        <td>${fmtNum(m.images_per_min ?? m.throughput_imgs_per_min)}</td>
        <td>${toks ? toks.toLocaleString() : '—'}${cachedNote}</td>
        <td>${typeof modelCost === 'number' ? `$${modelCost.toFixed(4)}` : '—'}</td>
      </tr>`;
    }).join('');
    host.hidden = false;
    host.innerHTML = `
      <div class="experiment-live-head">
        <strong>${betweenPasses ? 'Optimizing (between labeling passes)' : 'Labeling now'}</strong>
        <span class="hint experiment-live-phase">${esc(exp.phase || payload?.run_id || '')}</span>
        <span class="experiment-live-progress">${esc(completed)} / ${esc(expected)} judgments${typeof cost === 'number' ? ` · $${cost.toFixed(4)}` : ''}${betweenPasses ? ' · last pass' : ''}</span>
        <button type="button" class="experiment-live-cancel" data-cancel-run>Cancel run</button>
      </div>
      <div class="experiment-live-bar${betweenPasses ? ' experiment-live-bar--idle' : ''}"><div style="width:${pct}%"></div></div>
      ${rows ? `<table class="experiment-live-table">
        <thead><tr><th>Model</th><th>Avg s/judgment</th><th>Tokens/sec</th><th>Images/min</th><th>Total tokens</th><th>Cost</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>` : ''}`;
  }

  async function cancelCurrentRun() {
    if (!state.jobToken) return;
    if (!window.confirm('Cancel the in-flight run? The driver finalizes what it already paid for.')) return;
    try {
      await window.rushApiPostJson(`/api/runs/${encodeURIComponent(state.jobToken)}/cancel`, {});
      const statusLine = $('#experimentStatusLine');
      if (statusLine) statusLine.textContent = 'Cancel requested — the run finalizes as stopped.';
    } catch (err) {
      const statusLine = $('#experimentStatusLine');
      if (statusLine) statusLine.textContent = `Cancel failed: ${err?.message || err}`;
    }
  }

  // ---- learning curve ---------------------------------------------------------

  // What the line styles and marks mean. Only the marks the chart is showing.
  function renderChartLegend(parts) {
    const el = $('#experimentChartLegend');
    if (!el) return;
    if (!parts) { el.innerHTML = ''; return; }
    const line = (cls) => `<svg class="lc-key lc-sys ${cls}" viewBox="0 0 26 12" width="26" height="12" aria-hidden="true" focusable="false"><line class="lc-key-line" x1="1" y1="6" x2="25" y2="6"/></svg>`;
    const mark = (inner) => `<svg class="lc-key lc-sys" viewBox="0 0 14 12" width="14" height="12" aria-hidden="true" focusable="false">${inner}</svg>`;
    const bits = [`${line('')}Validation set`];
    if (parts.train) bits.push(`${line('lc-key--train')}Training sample`);
    if (parts.accepted) bits.push(`${mark(`<path class="lc-xmark lc-xmark--accepted" d="${markerPath('up', 7, 6.4, 4.4)}"/>`)}Kept edit`);
    if (parts.ghost) bits.push(`${mark('<circle class="lc-ghost" cx="7" cy="6" r="4"/>')}Edit not kept (panel score)`);
    if (parts.hollow) bits.push(`${mark(`<path class="lc-mark lc-mark--hollow" d="${markerPath('circle', 7, 6, 3.6)}"/>`)}Iteration that kept no edit`);
    el.innerHTML = bits.map((bit) => `<span class="lc-keyitem">${bit}</span>`).join('');
  }

  function niceDomain(values) {
    // Auto-scale so near-zero metrics (FPR/FNR) and near-one metrics (F1 on a
    // strong panel) are both readable; always pad, never invert.
    const defined = values.filter((v) => v !== null && v !== undefined);
    if (!defined.length) return [0, 1];
    let lo = Math.min(...defined);
    let hi = Math.max(...defined);
    const pad = Math.max((hi - lo) * 0.25, 0.01);
    lo = Math.max(0, lo - pad);
    hi = Math.min(1, hi + pad);
    if (hi - lo < 0.02) { // dead-flat series: open a readable window around it
      lo = Math.max(0, lo - 0.02);
      hi = Math.min(1, hi + 0.02);
    }
    return [lo, hi];
  }

  // Round gridlines (1, 2, 2.5 or 5 times a power of ten) that cover [lo, hi].
  function niceTicks(lo, hi, target = 4) {
    const raw = Math.max(hi - lo, 1e-6) / target;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const norm = raw / mag;
    const step = (norm <= 1 ? 1 : (norm <= 2 ? 2 : (norm <= 2.5 ? 2.5 : (norm <= 5 ? 5 : 10)))) * mag;
    const ticks = [];
    for (let i = Math.floor(lo / step + 1e-9); i <= Math.ceil(hi / step - 1e-9); i += 1) {
      const value = i * step;
      if (value > -1e-9 && value < 1 + 1e-9) ticks.push(Math.min(1, Math.max(0, value)));
    }
    if (ticks.length < 2) return { ticks: [lo, hi], digits: 1 };
    let digits = 0;
    const points = step * 100;
    while (digits < 3 && Math.abs(points * 10 ** digits - Math.round(points * 10 ** digits)) > 1e-6) digits += 1;
    return { ticks, digits };
  }

  let measureContext = null;
  function textWidth(text, font) {
    if (measureContext === null) measureContext = document.createElement('canvas').getContext('2d') || false;
    if (!measureContext) return String(text).length * 7;
    measureContext.font = font;
    return measureContext.measureText(String(text)).width;
  }

  function clipText(text, font, maxWidth) {
    let out = String(text);
    if (textWidth(out, font) <= maxWidth) return out;
    while (out.length > 4 && textWidth(`${out}…`, font) > maxWidth) out = out.slice(0, -1);
    return `${out}…`;
  }

  // Keep end labels apart: overlapping neighbours merge into a group centred on
  // their line ends, and groups are kept inside the plot.
  function spreadLabels(items, gap, top, bottom) {
    const sorted = [...items].sort((a, b) => a.anchor - b.anchor);
    if (!sorted.length) return;
    const step = sorted.length > 1 ? Math.min(gap, (bottom - top) / (sorted.length - 1)) : gap;
    let groups = sorted.map((item) => ({ items: [item], center: item.anchor }));
    const clamp = (group) => {
      const half = ((group.items.length - 1) * step) / 2;
      group.center = Math.min(bottom - half, Math.max(top + half, group.center));
    };
    for (let pass = 0; pass < 40; pass += 1) {
      groups.forEach(clamp);
      let merged = false;
      for (let i = 0; i < groups.length - 1; i += 1) {
        const a = groups[i]; const b = groups[i + 1];
        const aEnd = a.center + ((a.items.length - 1) * step) / 2;
        const bStart = b.center - ((b.items.length - 1) * step) / 2;
        if (bStart - aEnd < step - 0.01) {
          const all = a.items.concat(b.items);
          groups.splice(i, 2, { items: all, center: all.reduce((sum, item) => sum + item.anchor, 0) / all.length });
          merged = true;
          break;
        }
      }
      if (!merged) break;
    }
    groups.forEach((group) => {
      clamp(group);
      const first = group.center - ((group.items.length - 1) * step) / 2;
      group.items.forEach((item, i) => { item.y = first + i * step; });
    });
  }

  // The chart's live handles (steps under the pointer, show and hide), swapped
  // on every render. The listeners are attached once per scaffold and read it.
  let chartView = null;

  function chartScaffold(host) {
    let plot = host.querySelector(':scope > .lc-plot');
    if (plot) return plot;
    host.innerHTML = '<div class="lc-legend" role="group" aria-label="Series. Select one to hide or show it"></div>'
      + '<div class="lc-plot" tabindex="0" role="group" aria-roledescription="chart"></div>';
    plot = host.querySelector(':scope > .lc-plot');
    const legend = host.querySelector(':scope > .lc-legend');

    legend.addEventListener('click', (event) => {
      const chip = event.target.closest('.lc-chip');
      if (!chip) return;
      const scorer = chip.dataset.series;
      if (state.chartHidden.has(scorer)) state.chartHidden.delete(scorer);
      else state.chartHidden.add(scorer);
      renderChart();
      host.querySelectorAll('.lc-chip').forEach((next) => {
        if (next.dataset.series === scorer) next.focus({ preventScroll: true });
      });
    });
    const emphasise = (scorer) => {
      plot.querySelectorAll('[data-series]').forEach((node) => {
        node.classList.toggle('is-dim', scorer !== null && node.dataset.series !== scorer);
      });
    };
    const overChip = (event) => {
      const chip = event.target.closest('.lc-chip');
      emphasise(chip && chip.getAttribute('aria-pressed') === 'true' ? chip.dataset.series : null);
    };
    legend.addEventListener('mouseover', overChip);
    legend.addEventListener('focusin', overChip);
    legend.addEventListener('mouseleave', () => emphasise(null));
    legend.addEventListener('focusout', () => emphasise(null));

    const pick = (event) => {
      if (!chartView || !chartView.slots.length) return;
      const box = plot.getBoundingClientRect();
      const px = event.clientX - box.left;
      let best = 0;
      chartView.slots.forEach((slot, index) => {
        if (Math.abs(slot.x - px) < Math.abs(chartView.slots[best].x - px)) best = index;
      });
      chartView.show(best, { pointerY: event.clientY - box.top });
    };
    plot.addEventListener('pointermove', pick);
    plot.addEventListener('pointerdown', pick);
    plot.addEventListener('pointerleave', (event) => {
      if (event.pointerType === 'mouse' && document.activeElement !== plot) chartView?.hide();
    });
    plot.addEventListener('focus', () => {
      if (!chartView || !chartView.slots.length || !plot.matches(':focus-visible')) return;
      chartView.show(Math.min(state.chartSlot ?? chartView.slots.length - 1, chartView.slots.length - 1), { announce: true });
    });
    plot.addEventListener('blur', () => chartView?.hide());
    plot.addEventListener('keydown', (event) => {
      if (!chartView || !chartView.slots.length) return;
      const last = chartView.slots.length - 1;
      const at = state.chartSlot === null ? last : Math.min(state.chartSlot, last);
      let next = null;
      if (event.key === 'ArrowLeft') next = Math.max(0, at - 1);
      else if (event.key === 'ArrowRight') next = Math.min(last, at + 1);
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = last;
      else if (event.key === 'Escape') { chartView.hide(); return; }
      if (next === null) return;
      event.preventDefault();
      chartView.show(next, { announce: true });
    });
    return plot;
  }

  function renderChart() {
    const host = $('#experimentChart');
    const exp = state.current;
    const metricKey = $('#experimentMetric')?.value || 'macro_f1';
    const metricLabel = (METRICS.find(([key]) => key === metricKey) || [])[1] || metricKey;
    const xMode = $('#experimentXAxis')?.value || 'steps';
    const showTrain = $('#experimentShowTrain')?.checked === true;
    const cycles = (exp?.cycles || []).filter((c) => typeof c.k === 'number');
    if (!exp || cycles.length === 0) {
      host.innerHTML = '';
      chartView = null;
      renderChartLegend(null);
      const emptyData = $('#experimentChartData .lc-data-scroll');
      if (emptyData) emptyData.innerHTML = '';
      const tradeHost = $('#experimentTrade');
      if (tradeHost) { tradeHost.hidden = true; tradeHost.innerHTML = ''; }
      return;
    }
    if (state.chartRunId !== exp.experiment_id) {
      state.chartRunId = exp.experiment_id;
      state.chartHidden.clear();
      state.chartSlot = null;
    }
    // Recall against false positives is the default view of a run's progress; one
    // metric (macro F1 first) when the reader picks it.
    if (renderTradeView()) return;

    // -- x layout ------------------------------------------------------------
    // steps mode (default): a tick exists ONLY for k=0 and accepted cycles.
    // If nothing was accepted, nothing was learned — the axis says so instead
    // of stretching flat inherited values across k. Skipped candidates render
    // as hollow ghosts parked after the step they failed to beat.
    const steps = [];
    const baselineCycle = cycles.find((c) => c.k === 0);
    if (baselineCycle) {
      steps.push({ x: 0, k: 0, label: 'Start', cycle: baselineCycle });
    }
    cycles.filter((c) => c.k >= 1 && c.status === 'accepted').forEach((c) => {
      steps.push({ x: steps.length, k: c.k, label: policyName(c.new_version, exp), cycle: c });
    });
    const ghostCycles = cycles.filter((c) => c.k >= 1 && c.status !== 'accepted' && c.status !== 'open');
    const ghostX = new Map();
    let trailingGhosts = false;
    if (xMode === 'steps' && steps.length) {
      steps.forEach((left, i) => {
        const right = steps[i + 1] || null;
        const inGap = ghostCycles.filter((c) => c.k > left.k && (!right || c.k < right.k));
        inGap.forEach((c, idx) => {
          ghostX.set(c.k, left.x + (idx + 1) / (inGap.length + 1));
        });
        if (!right && inGap.length) trailingGhosts = true;
      });
    }
    const kMax = Math.max(1, ...cycles.map((c) => c.k));
    const xMax = xMode === 'steps'
      ? Math.max(1, (steps.length - 1) + (trailingGhosts ? 1 : 0))
      : kMax;
    const xOf = (k) => {
      if (xMode !== 'steps') return k;
      const step = steps.find((s) => s.k === k);
      if (step) return step.x;
      if (ghostX.has(k)) return ghostX.get(k);
      return steps.length ? steps[steps.length - 1].x : 0;
    };

    // -- series ---------------------------------------------------------------
    const ordered = runScorers(cycles);
    const lineCycles = xMode === 'steps' ? steps.map((s) => s.cycle) : cycles;
    const series = ordered.map((scorer) => ({
      scorer,
      system: scorer === 'system',
      name: seriesName(scorer),
      look: seriesLook(scorer, ordered),
      hidden: state.chartHidden.has(scorer),
      test: lineCycles.map((c) => ({
        k: c.k, v: c.metrics?.test?.[scorer]?.[metricKey] ?? null, status: c.status
      })),
      train: cycles.filter((c) => c.k >= 1).map((c) => ({
        k: c.k, v: c.metrics?.train?.[scorer]?.[metricKey] ?? null
      }))
    }));
    const shown = series.filter((s) => !s.hidden);
    const systemShown = shown.some((s) => s.system);
    // Rejected candidates' SYSTEM score — the noise the trust region filtered.
    const ghostPoints = !systemShown ? [] : ghostCycles.map((c) => ({
      k: c.k,
      status: c.status,
      v: c.metrics?.test_candidate?.system?.[metricKey] ?? null
    })).filter((p) => p.v !== null && p.v !== undefined);

    const allValues = shown.flatMap((s) => [
      ...s.test.map((p) => p.v),
      ...(showTrain ? s.train.map((p) => p.v) : [])
    ]).concat(ghostPoints.map((p) => p.v));
    const scale = niceTicks(...niceDomain(allValues));
    const lo = scale.ticks[0];
    const hi = scale.ticks[scale.ticks.length - 1];
    const valueDigits = (metricKey === 'macro_fpr' || metricKey === 'macro_fnr') ? 2 : 1;
    const fmt = (v) => fmtPct(v, valueDigits);
    const defined = (v) => v !== null && v !== undefined;

    // -- geometry ---------------------------------------------------------------
    const hostWidth = host.clientWidth;
    const W = Math.max(280, Math.round(hostWidth || 760));
    const narrow = hostWidth > 0 && hostWidth < 620;
    const H = narrow ? 268 : 344;
    const family = getComputedStyle(host).fontFamily || 'sans-serif';
    const fontTick = `500 11px ${family}`;
    const fontValue = `620 12.5px ${family}`;
    const fontName = `500 12.5px ${family}`;
    const yLabels = scale.ticks.map((value) => `${(value * 100).toFixed(scale.digits)}%`);
    const padL = Math.ceil(Math.max(...yLabels.map((text) => textWidth(text, fontTick)))) + 14;
    const padT = 14;
    const padB = 44;

    const ends = shown.map((s) => {
      const last = [...s.test].reverse().find((p) => defined(p.v));
      return last ? { s, k: last.k, v: last.v, text: fmt(last.v) } : null;
    }).filter(Boolean);
    const valueW = Math.ceil(Math.max(0, ...ends.map((e) => textWidth(e.text, fontValue))));
    let nameW = Math.ceil(Math.max(0, ...ends.map((e) => textWidth(e.s.name, fontName))));
    const labelGap = 16;
    if (!narrow) nameW = Math.max(40, Math.min(nameW, Math.floor(W * 0.34) - valueW - labelGap - 10));
    const padR = narrow || !ends.length ? 12 : labelGap + valueW + 8 + nameW + 4;
    const plotL = padL;
    const plotR = W - padR;
    const inset = narrow ? 9 : 16;
    const axisY = H - padB;
    const x = (k) => plotL + inset + (xOf(k) / xMax) * (plotR - plotL - 2 * inset);
    const y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (axisY - padT);
    const n1 = (value) => Number(value.toFixed(1));

    const path = (points) => {
      let d = ''; let pen = false;
      points.forEach((p) => {
        if (!defined(p.v)) { pen = false; return; }
        d += `${pen ? 'L' : 'M'}${n1(x(p.k))},${n1(y(p.v))}`;
        pen = true;
      });
      return d;
    };
    // The same line, closed down to the axis, for the wash under the system line.
    const area = (points) => {
      let d = ''; let run = [];
      const close = () => {
        if (run.length > 1) {
          d += `M${run.map((p) => `${n1(x(p.k))},${n1(y(p.v))}`).join('L')}`
            + `L${n1(x(run[run.length - 1].k))},${axisY}L${n1(x(run[0].k))},${axisY}Z`;
        }
        run = [];
      };
      points.forEach((p) => { if (defined(p.v)) run.push(p); else close(); });
      close();
      return d;
    };

    const svg = [];
    svg.push('<defs><linearGradient id="lcAreaFill" x1="0" y1="0" x2="0" y2="1">'
      + '<stop class="lc-area-top" offset="0"/><stop class="lc-area-bottom" offset="1"/></linearGradient></defs>');

    // -- grid and y axis -----------------------------------------------------
    scale.ticks.forEach((value, i) => {
      const gy = n1(y(value));
      svg.push(`<line class="${i === 0 ? 'lc-axis' : 'lc-grid'}" x1="${plotL}" y1="${gy}" x2="${plotR}" y2="${gy}"/>`
        + `<text class="lc-ytick" x="${plotL - 10}" y="${gy}" dy="0.33em" text-anchor="end">${yLabels[i]}</text>`);
    });

    // -- x axis: the label, and a mark for what the gate decided there ---------
    const xTicks = [];
    let anyAccepted = false;
    let anyHollow = false;
    if (xMode === 'steps') {
      steps.forEach((s) => xTicks.push({ px: x(s.k), main: s.label, sub: `k=${s.k}`, kind: s.k === 0 ? 'base' : 'accepted' }));
      ghostCycles.forEach((c) => { if (ghostX.has(c.k)) xTicks.push({ px: x(c.k), main: '', sub: `k=${c.k}`, kind: 'ghost' }); });
      xTicks.sort((a, b) => a.px - b.px);
    } else {
      const byK = new Map(cycles.map((c) => [c.k, c]));
      for (let k = 0; k <= kMax; k += 1) {
        const c = byK.get(k);
        const accepted = c?.status === 'accepted';
        const closedFlat = c && k >= 1 && (c.status === 'skipped' || c.status === 'no_misalignments' || c.status === 'failed');
        xTicks.push({
          px: x(k), main: k === 0 ? 'Start' : String(k), sub: accepted && c.new_version ? policyName(c.new_version, exp) : '',
          kind: k === 0 ? 'base' : (accepted ? 'accepted' : (closedFlat ? 'flat' : 'none'))
        });
      }
    }
    const mainTicks = xTicks.filter((t) => t.kind !== 'ghost');
    const tickRoom = mainTicks.length > 1 ? (mainTicks[mainTicks.length - 1].px - mainTicks[0].px) / (mainTicks.length - 1) : plotR - plotL;
    const tickNeed = Math.max(...mainTicks.map((t) => Math.max(textWidth(t.main, fontTick), textWidth(t.sub, fontTick))), 12) + 12;
    const every = Math.max(1, Math.ceil(tickNeed / Math.max(1, tickRoom)));
    const lastIndex = mainTicks.length - 1;
    mainTicks.forEach((t, i) => {
      t.labelled = i % every === 0 || i === lastIndex;
      // The last tick always gets its label; drop a neighbour that would touch it.
      if (i !== lastIndex && i % every === 0 && (lastIndex - i) * tickRoom < tickNeed) t.labelled = false;
    });
    const ghostRoom = xTicks.length > 1
      ? Math.min(...xTicks.slice(1).map((t, i) => t.px - xTicks[i].px)) : plotR - plotL;
    xTicks.forEach((t) => {
      const px = n1(t.px);
      if (t.kind === 'accepted') {
        anyAccepted = true;
        svg.push(`<path class="lc-xmark lc-xmark--accepted" d="${markerPath('up', px, axisY + 0.5, 4.4)}"/>`);
      } else if (t.kind === 'base') {
        svg.push(`<circle class="lc-xmark lc-xmark--base" cx="${px}" cy="${axisY}" r="3"/>`);
      } else if (t.kind === 'flat' || t.kind === 'ghost') {
        svg.push(`<circle class="lc-xmark lc-xmark--flat" cx="${px}" cy="${axisY}" r="3"/>`);
      }
      if (t.kind === 'ghost') {
        if (ghostRoom >= 34) svg.push(`<text class="lc-xsub" x="${px}" y="${axisY + 19}" text-anchor="middle">${esc(t.sub)}</text>`);
        return;
      }
      if (!t.labelled) return;
      const accepted = t.kind === 'accepted';
      svg.push(`<text class="lc-xmain${accepted && xMode === 'steps' ? ' lc-xmain--accepted' : ''}" x="${px}" y="${axisY + 19}" text-anchor="middle">${esc(t.main)}</text>`);
      if (t.sub) svg.push(`<text class="lc-xsub${accepted && xMode !== 'steps' ? ' lc-xsub--accepted' : ''}" x="${px}" y="${axisY + 33}" text-anchor="middle">${esc(t.sub)}</text>`);
    });
    if (steps.length === 1 && !ghostPoints.length && exp.status === 'running' && xMode === 'steps') {
      svg.push(`<text class="lc-note" x="${(plotL + plotR) / 2}" y="${padT + 20}" text-anchor="middle">Waiting for the first gate decision. A new tick appears only when an edit is accepted.</text>`);
    }
    if (!shown.length) {
      svg.push(`<text class="lc-note" x="${(plotL + plotR) / 2}" y="${(padT + axisY) / 2}" text-anchor="middle">Every series is hidden. Select one above to show it.</text>`);
    }

    // -- lines, markers and the system wash --------------------------------------
    const pointRoom = lineCycles.length > 1 ? (plotR - plotL - 2 * inset) / (xMode === 'steps' ? xMax : kMax) : 99;
    const markSize = pointRoom >= 18 ? 4 : (pointRoom >= 9 ? 2.6 : 0);
    shown.forEach((s) => {
      svg.push(`<g class="lc-series ${s.look.cls}${s.system ? ' lc-series--sys' : ''}" data-series="${esc(s.scorer)}">`);
      if (s.system && area(s.test)) svg.push(`<path class="lc-area lc-fade" fill="url(#lcAreaFill)" d="${area(s.test)}"/>`);
      if (showTrain && path(s.train)) svg.push(`<path class="lc-line lc-line--train lc-fade" d="${path(s.train)}"/>`);
      if (path(s.test)) svg.push(`<path class="lc-line lc-line--test" pathLength="1" d="${path(s.test)}"/>`);
      const points = s.test.filter((p) => defined(p.v));
      points.forEach((p, i) => {
        const edge = i === 0 || i === points.length - 1;
        const size = markSize || (edge ? 2.6 : 0);
        if (!size) return;
        const hollow = p.status === 'skipped' || p.status === 'no_misalignments' || p.status === 'failed';
        if (hollow) anyHollow = true;
        svg.push(`<path class="lc-mark lc-pop${hollow ? ' lc-mark--hollow' : ''}" style="--i:${Math.round((xOf(p.k) / xMax) * 10)}" `
          + `d="${markerPath(s.look.shape, x(p.k), y(p.v), s.system ? size * 1.12 : size)}"/>`);
      });
      svg.push('</g>');
    });

    // Rejected-candidate ghosts (dashed hollow circles, system score).
    if (ghostPoints.length) {
      svg.push('<g class="lc-series lc-sys lc-fade" data-series="system">');
      ghostPoints.forEach((p) => {
        svg.push(`<circle class="lc-ghost" cx="${n1(x(p.k))}" cy="${n1(y(p.v))}" r="4.6"/>`);
      });
      svg.push('</g>');
    }

    // -- direct labels at the line ends ---------------------------------------
    // Value then name, in text colour. A leader joins a label to its line end
    // when the label had to move.
    if (!narrow && ends.length) {
      const labelX = plotR + labelGap;
      ends.forEach((e) => { e.anchor = y(e.v); });
      spreadLabels(ends, 17, padT + 2, axisY - 2);
      ends.forEach((e) => {
        const endX = x(e.k);
        const ly = n1(e.y);
        svg.push(`<g class="lc-end ${e.s.look.cls}${e.s.system ? ' lc-end--sys' : ''}" data-series="${esc(e.s.scorer)}">`);
        if (Math.abs(e.y - e.anchor) > 2.5 || endX < plotR - inset - 2) {
          // Run level from the line end, then bend to the label over the last stretch.
          const from = endX + 8;
          const to = labelX - 5;
          const bend = Math.max(from, to - 46);
          const mid = n1(bend + (to - bend) * 0.55);
          svg.push(`<path class="lc-leader lc-fade" d="M${n1(from)},${n1(e.anchor)}${bend > from ? `L${n1(bend)},${n1(e.anchor)}` : ''}`
            + `C${mid},${n1(e.anchor)} ${mid},${ly} ${n1(to)},${ly}"/>`);
        }
        svg.push(`<text class="lc-end-val lc-fade" x="${labelX + valueW}" y="${ly}" dy="0.34em" text-anchor="end">${esc(e.text)}</text>`
          + `<text class="lc-end-name lc-fade" x="${labelX + valueW + 8}" y="${ly}" dy="0.34em">${esc(clipText(e.s.name, fontName, nameW))}</text></g>`);
      });
    }

    // -- crosshair ----------------------------------------------------------------
    svg.push(`<g class="lc-cursor"><line class="lc-cursor-line" x1="0" x2="0" y1="${padT}" y2="${axisY}"/>`
      + shown.map((s) => `<circle class="lc-cursor-dot ${s.look.cls}" data-dot="${esc(s.scorer)}" r="5.5"/>`).join('')
      + '<circle class="lc-cursor-dot lc-cursor-dot--ghost lc-sys" data-dot="candidate" r="6.2"/></g>');

    // -- steps the crosshair can land on ---------------------------------------
    const ghostByK = new Map(ghostPoints.map((p) => [p.k, p.v]));
    const slotCycles = xMode === 'steps'
      ? [...steps.map((s) => ({ c: s.cycle, onLine: true })),
        ...ghostCycles.filter((c) => ghostX.has(c.k)).map((c) => ({ c, onLine: false }))]
      : cycles.map((c) => ({ c, onLine: true }));
    const slots = slotCycles.map(({ c, onLine }) => {
      const rows = shown.map((s) => ({
        s,
        test: onLine ? (c.metrics?.test?.[s.scorer]?.[metricKey] ?? null) : null,
        train: showTrain && c.k >= 1 ? (c.metrics?.train?.[s.scorer]?.[metricKey] ?? null) : null
      })).filter((row) => defined(row.test) || defined(row.train));
      const candidate = ghostByK.has(c.k) ? ghostByK.get(c.k) : null;
      return { k: c.k, x: x(c.k), cycle: c, rows, candidate };
    }).filter((slot) => slot.rows.length || defined(slot.candidate)).sort((a, b) => a.x - b.x);

    const versionAt = (c) => (c.k > 0 && c.status === 'accepted' && c.new_version ? policyName(c.new_version, exp) : '');
    const tipHtml = (slot) => {
      const version = versionAt(slot.cycle);
      const anyTrain = slot.rows.some((row) => defined(row.train));
      const head = `<div class="lc-tip-head"><b>${esc(cycleName(slot.k))}</b>${version ? `<span>${esc(version)}</span>` : ''}${statusChip(slot.cycle.status)}</div>`;
      const cols = anyTrain ? '<div class="lc-tip-cols"><span></span><span></span><span>Validation</span><span>Training</span></div>' : '';
      const rows = [...slot.rows].sort((a, b) => b.s.system - a.s.system).map((row) => (
        `<div class="lc-tip-row${row.s.system ? ' lc-tip-row--sys' : ''}">${seriesKey(row.s.look)}<span class="lc-tip-name">${esc(row.s.name)}</span>`
        + `<b>${defined(row.test) ? fmt(row.test) : '—'}</b>${anyTrain ? `<b class="lc-tip-train">${defined(row.train) ? fmt(row.train) : '—'}</b>` : ''}</div>`
      )).join('');
      const ghost = defined(slot.candidate)
        ? `<div class="lc-tip-row lc-tip-row--ghost"><svg class="lc-key lc-sys" viewBox="0 0 26 12" width="26" height="12" aria-hidden="true"><circle class="lc-ghost" cx="13" cy="6" r="4"/></svg>`
          + `<span class="lc-tip-name">The edit, not kept (panel)</span><b>${fmt(slot.candidate)}</b>${anyTrain ? '<b></b>' : ''}</div>`
        : '';
      return `${head}<div class="lc-tip-rows${anyTrain ? ' lc-tip-rows--train' : ''}">${cols}${rows}${ghost}</div>`;
    };
    const slotText = (slot) => {
      const version = versionAt(slot.cycle);
      const bits = [...slot.rows].sort((a, b) => b.s.system - a.s.system)
        .filter((row) => defined(row.test)).map((row) => `${row.s.name} ${fmt(row.test)}`);
      if (defined(slot.candidate)) bits.push(`edit not kept, panel ${fmt(slot.candidate)}`);
      return `${cycleName(slot.k)}${version ? `, ${version}` : ''}, ${STATUS_WORD[slot.cycle.status] || slot.cycle.status}. ${bits.join(', ')}.`;
    };

    // -- accessible name: what is plotted, and where the system line starts and ends
    const systemSeries = series.find((s) => s.system);
    const sysPoints = (systemSeries?.test || []).filter((p) => defined(p.v));
    const summaryText = sysPoints.length
      ? ` System majority ${fmt(sysPoints[0].v)} at iteration ${sysPoints[0].k}, ${fmt(sysPoints[sysPoints.length - 1].v)} at iteration ${sysPoints[sysPoints.length - 1].k}.`
      : '';
    const chartName = `${metricLabel} on the validation set per ${xMode === 'steps' ? 'accepted policy step' : 'iteration'}, `
      + `${series.length} series.${summaryText}`;

    // -- paint -------------------------------------------------------------------
    const plot = chartScaffold(host);
    host.classList.toggle('is-narrow', narrow);
    const legend = host.querySelector(':scope > .lc-legend');
    // On a narrow screen the legend sits under the plot and doubles as the
    // readout: touching a step puts that step's values in the list.
    if (narrow && legend.nextElementSibling === plot) host.append(legend);
    else if (!narrow && legend.previousElementSibling === plot) host.prepend(legend);
    const legendSeries = [...series].sort((a, b) => b.system - a.system);
    const latest = new Map(legendSeries.map((s) => {
      const end = [...s.test].reverse().find((p) => defined(p.v));
      return [s.scorer, end ? fmt(end.v) : ''];
    }));
    const readoutIdle = '<b>Latest</b><span>Touch the chart to read a step</span>';
    legend.innerHTML = `<div class="lc-readout" aria-hidden="true">${readoutIdle}</div>` + legendSeries.map((s) => (
      `<button type="button" class="lc-chip${s.system ? ' lc-chip--sys' : ''}" data-series="${esc(s.scorer)}" aria-pressed="${!s.hidden}" `
        + `title="${esc(s.scorer === 'system' ? 'System majority vote' : s.scorer)}${s.hidden ? ' (hidden)' : ''}">`
        + `${seriesKey(s.look)}<span class="lc-chip-name">${esc(s.name)}</span>`
        + `<b class="lc-chip-val">${latest.get(s.scorer)}</b></button>`
    )).join('');

    // Draw-in, once per run, metric and axis. It waits for the chart to scroll
    // into view and is skipped when reduced motion is requested.
    const animKey = JSON.stringify([exp.experiment_id, metricKey, xMode, showTrain, cycles.length]);
    let drawNow = false;
    if (!reducedMotion() && hostWidth > 0 && 'IntersectionObserver' in window) {
      const now = performance.now();
      if (animKey !== state.chartAnimKey) {
        state.chartAnimKey = animKey;
        state.chartAwait = !state.chartInView;
        state.chartDrawnAt = state.chartInView ? now : 0;
      }
      // A resize right after the first paint must not cut the draw-in short.
      drawNow = !state.chartAwait && now - (state.chartDrawnAt || 0) < 300;
    }
    plot.setAttribute('aria-label', `Learning curve. ${chartName} Use the left and right arrow keys to read each step. The data table below lists every value.`);
    plot.innerHTML = `<svg class="lc-svg${drawNow ? ' lc-draw' : ''}" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(chartName)}">${svg.join('')}</svg>`
      + '<div class="lc-tip" aria-hidden="true"></div><div class="lc-live hx-sr" aria-live="polite"></div>';

    const svgEl = plot.querySelector('svg');
    const tip = plot.querySelector('.lc-tip');
    const live = plot.querySelector('.lc-live');
    const cursor = svgEl.querySelector('.lc-cursor');
    const readout = legend.querySelector('.lc-readout');
    const chipValues = (valueOf) => legend.querySelectorAll('.lc-chip').forEach((chip) => {
      const value = chip.querySelector('.lc-chip-val');
      if (value) value.innerHTML = valueOf(chip.dataset.series);
    });
    const hide = () => {
      cursor.classList.remove('is-on');
      tip.classList.remove('is-on');
      if (legend.classList.contains('is-reading')) {
        legend.classList.remove('is-reading');
        readout.innerHTML = readoutIdle;
        chipValues((scorer) => latest.get(scorer) || '');
      }
    };
    const show = (index, { pointerY = null, announce = false } = {}) => {
      const slot = slots[index];
      if (!slot) return;
      state.chartSlot = index;
      cursor.classList.add('is-on');
      cursor.querySelector('.lc-cursor-line').setAttribute('transform', `translate(${n1(slot.x)},0)`);
      cursor.querySelectorAll('.lc-cursor-dot').forEach((dot) => {
        const row = slot.rows.find((r) => r.s.scorer === dot.dataset.dot);
        const value = dot.dataset.dot === 'candidate' ? slot.candidate : (row ? row.test : null);
        dot.style.display = defined(value) ? '' : 'none';
        if (defined(value)) { dot.setAttribute('cx', n1(slot.x)); dot.setAttribute('cy', n1(y(value))); }
      });
      if (narrow) {
        const version = versionAt(slot.cycle);
        legend.classList.add('is-reading');
        // A dropped candidate has no judge scores of its own: show the policy that stayed in force.
        const held = slot.rows.length ? null : [...slots].filter((o) => o.rows.length && o.x < slot.x).pop();
        const heldVersion = held ? versionAt(held.cycle) : '';
        readout.innerHTML = `<b>${esc(cycleName(slot.k))}</b>${version ? `<span>${esc(version)}</span>` : ''}`
          + `${defined(slot.candidate) ? `<span>edit scored ${fmt(slot.candidate)}</span>` : ''}${statusChip(slot.cycle.status)}`
          + `${held ? `<span class="lc-readout-held">below: ${heldVersion ? esc(heldVersion) : 'the policy'} stayed in force</span>` : ''}`;
        chipValues((scorer) => {
          const row = (held || slot).rows.find((r) => r.s.scorer === scorer);
          if (!row) return '';
          return `${defined(row.test) ? fmt(row.test) : '—'}${defined(row.train) ? `<i>training ${fmt(row.train)}</i>` : ''}`;
        });
        if (announce) live.textContent = slotText(slot);
        return;
      }
      tip.innerHTML = tipHtml(slot);
      tip.classList.add('is-on');
      const tipW = tip.offsetWidth;
      const tipH = tip.offsetHeight;
      let left = slot.x + 16;
      if (left + tipW > W - 2) left = slot.x - 16 - tipW;
      left = Math.max(2, Math.min(left, W - tipW - 2));
      const top = pointerY === null ? padT : Math.max(2, Math.min(pointerY - tipH / 2, H - tipH - 2));
      tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
      if (announce) live.textContent = slotText(slot);
    };
    chartView = { slots, show, hide };
    if (state.chartSlot !== null && state.chartSlot >= slots.length) state.chartSlot = null;

    // -- the same numbers as a table ------------------------------------------------
    const anyGhost = cycles.some((c) => defined(c.metrics?.test_candidate?.system?.[metricKey]) && c.status !== 'accepted');
    const tableSeries = legendSeries;
    const dataHost = $('#experimentChartData .lc-data-scroll');
    if (dataHost) dataHost.innerHTML = `<table class="lc-data-table">
      <caption class="hx-sr">${esc(metricLabel)} on the validation set, by iteration</caption>
      <thead><tr><th scope="col">Iteration</th><th scope="col">Gate</th><th scope="col">Policy after</th>
        ${tableSeries.map((s) => `<th scope="col">${seriesKey(s.look)}${esc(s.name)}</th>`).join('')}
        ${anyGhost ? '<th scope="col">Candidate, system</th>' : ''}
        ${showTrain ? tableSeries.map((s) => `<th scope="col">${esc(s.name)}, training</th>`).join('') : ''}
      </tr></thead>
      <tbody>${cycles.map((c) => `<tr>
        <th scope="row">${esc(cycleName(c.k))}</th><td>${statusChip(c.status)}</td>
        <td>${esc(policyName(versionInForceAfter(cycles, c.k)))}</td>
        ${tableSeries.map((s) => `<td>${fmt(c.metrics?.test?.[s.scorer]?.[metricKey])}</td>`).join('')}
        ${anyGhost ? `<td>${c.status !== 'accepted' ? fmt(c.metrics?.test_candidate?.system?.[metricKey]) : '—'}</td>` : ''}
        ${showTrain ? tableSeries.map((s) => `<td>${fmt(c.metrics?.train?.[s.scorer]?.[metricKey])}</td>`).join('') : ''}
      </tr>`).join('')}</tbody></table>`;

    renderChartLegend({
      train: showTrain && shown.some((s) => path(s.train)),
      accepted: anyAccepted,
      ghost: ghostPoints.length > 0,
      hollow: anyHollow
    });
  }

  function renderTradeView() {
    const tradeHost = $('#experimentTrade');
    const chartHost = $('#experimentChart');
    const note = $('#experimentChartViewNote');
    const wantTrade = state.lcView !== 'line';
    document.querySelectorAll('#experiment [data-lc-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.lcView === (wantTrade ? 'trade' : 'line'))));
    let shown = false;
    if (wantTrade && tradeHost && window.rushAudit?.mountTrade) {
      if (!state.trade) state.trade = window.rushAudit.mountTrade(tradeHost, { onPick: pickCycleRow, onSeriesChange: renderTradeTable, opens: 'the iteration row' });
      tradeHost.hidden = false; // the plot measures its width while drawing
      shown = state.trade.render();
    }
    if (tradeHost) tradeHost.hidden = !shown;
    if (chartHost) chartHost.hidden = shown;
    const legend = $('#experimentChartLegend');
    if (legend) legend.hidden = shown;
    document.querySelectorAll('#experiment [data-lc-line]').forEach((el) => { el.hidden = shown; });
    if (note) {
      const fallback = wantTrade && !shown;
      note.hidden = !fallback;
      note.textContent = fallback ? 'This run stored no recall and false positive scores, so the chart shows one metric over the iterations.' : '';
    }
    if (shown) renderTradeTable();
    return shown;
  }

  // The plotted points as a table, under the chart.
  function renderTradeTable() {
    const dataHost = $('#experimentChartData .lc-data-scroll');
    const rows = state.trade?.rows();
    if (!dataHost || !rows) return;
    const all = [...rows.steps.map((p) => ({ p, kept: true })), ...rows.tries.map((p) => ({ p, kept: false }))]
      .sort((x, y) => x.p.c.k - y.p.c.k || (x.kept ? -1 : 1));
    const fprs = all.map(({ p }) => p.fpr).filter((v) => typeof v === 'number');
    const fd = RushRateAxes.digits(...fprs);
    const rd = RushRateAxes.digits(...all.map(({ p }) => p.recall));
    const who = rows.who === 'system' ? 'the panel' : modelName(rows.who);
    const cell = (v, d = 1) => (typeof v === 'number' ? fmtPct(v, d) : '—');
    dataHost.innerHTML = `<table class="lc-data-table">
      <caption class="hx-sr">Recall and false positive rate of ${esc(who)} on the validation set, by iteration</caption>
      <thead><tr><th scope="col">Iteration</th><th scope="col">Gate</th><th scope="col">Policy</th><th scope="col">Recall</th><th scope="col">False positives</th><th scope="col">Missed</th></tr></thead>
      <tbody>${all.map(({ p, kept }) => `<tr>
        <th scope="row">${esc(cycleName(p.c.k))}</th><td>${p.c.k === 0 ? '<span class="hint">start</span>' : statusChip(p.c.status)}</td>
        <td>${kept ? esc(p.version ? policyName(p.version) : '') : '<span class="hint">not kept</span>'}</td>
        <td>${cell(p.recall, rd)}</td><td>${cell(p.fpr, fd)}</td><td>${cell(typeof p.recall === 'number' ? 1 - p.recall : null, rd)}</td>
      </tr>`).join('')}</tbody></table>
      <p class="hint">${rows.who === 'system' ? 'The panel’s numbers are the gate’s own, before and after each step.' : 'A judge’s numbers are its own scores on the validation images it decided.'}</p>`;
  }

  // ---- why edits were kept or dropped --------------------------------------------
  // Two charts from the learnings write-up (2026-12-20), drawn from the run record so they follow
  // every run: where each cycle's edit stopped (the drafter funnel, the same stages as PR 7's
  // summary.drafter_funnel), and the gate's flip check per cycle (images the edit turned right
  // against images it turned wrong, first reading and after asking again).
  const STAGES = [
    ['kept', 'Kept', 'good'],
    ['stacked', 'In a stack', 'cool'],
    ['chance', 'Gain may be due to chance', 'flat'],
    ['no_gain', 'No gain', 'flat'],
    ['rate_limit', 'Outside tolerance', 'risk'],
    ['moved_nothing', 'Changed no validation image', 'flat'],
    ['failed_screen', 'Failed the training check', 'warm'],
    ['no_edit', 'No edit drafted', 'flat'],
    ['no_errors', 'Nothing to fix', 'flat'],
    ['drafter_error', 'Drafter answer unusable', 'warm'],
    ['stopped', 'Stopped before the gate', 'flat'],
    ['other', 'Edit rejected', 'risk']
  ];
  const STAGE_HINT = {
    kept: 'The gate kept this edit.',
    stacked: 'The draft passed its training check and waited for the next drafts; the gate judges them together.',
    chance: 'Images moved, but no more turned right than turned wrong beyond chance.',
    no_gain: 'Neither recall nor the false positive rate improved on the validation images.',
    rate_limit: 'Recall or the false positive rate moved past its tolerance, or both ended worse than at the start.',
    moved_nothing: 'The edit changed no answer on the validation images.',
    failed_screen: 'No draft passed the check on the training images, so nothing went to the gate.',
    no_edit: 'The drafter proposed no change.',
    no_errors: 'The judges got every training image of this iteration right.',
    drafter_error: 'No answer of the drafter could be used, so the iteration was skipped.',
    stopped: 'The run was stopped after this iteration drafted its edit, before the gate judged it.',
    other: 'Rejected by another rule, such as an F1 gate or the gate agent.'
  };
  // PR 7's funnel_stage(), for any record (older runs carry no summary).
  function funnelStage(c) {
    if (!c || typeof c.k !== 'number' || c.k <= 0 || c.status === 'open') return null;
    if (c.status === 'accepted') return 'kept';
    if (c.status === 'stacked') return 'stacked';
    if (c.status === 'no_misalignments') return 'no_errors';
    const gate = c.gate || {};
    if (!Object.keys(gate).length) {
      // No gate ran. A run stopped by hand can leave a drafted edit behind (status "stopped"),
      // and a drafter error leaves its reason in c.error: neither is "no edit drafted".
      if (c.status === 'stopped') return 'stopped';
      if (/^drafter_error:/.test(String(c.error || ''))) return 'drafter_error';
      const screen = c.draft_screen || {};
      if (screen.screens?.length && !screen.passed) return 'failed_screen';
      // Many writers' drafts are tried out first. Here none did well enough to be checked further.
      if (c.pool?.n_rules) return 'failed_screen';
      // Every draft broke a rule of the format or the wording, so none was tried on an image.
      return c.draft_validation?.length ? 'drafter_error' : 'no_edit';
    }
    const flips = gateFlips(c) || {};
    if (Object.keys(flips).length && (Number(flips.good) || 0) + (Number(flips.bad) || 0) === 0) return 'moved_nothing';
    const rule = gate.rule || {};
    if (Object.keys(rule).length) {
      if (rule.recall_ok === false || rule.fpr_ok === false || rule.anchor?.ok === false) return 'rate_limit';
      // PR 7's funnel_stage calls both of these "chance". When the rule says nothing improved
      // (the runner's reason reads "neither recall nor FPR improved; could be chance"), "No gain"
      // is what the record shows; "Gain within chance" is kept for a gain the flip check found
      // too small (the mini's preview of 1b5796 and 9bb68d, 2026-12-20).
      if (rule.improved === false) return 'no_gain';
      if (rule.flip_ok === false) return 'chance';
    }
    return 'other';
  }
  // The gate's flips; a record that kept only the re-ask block has them as its after_reask.
  const gateFlips = (c) => c?.gate?.flips || c?.gate_reask?.after_reask || null;
  // A run that adds up the right answers of all readings counts images right more often or less often.
  const turned = (flips) => (typeof flips?.gain === 'number' ? ['right more often', 'less often'] : ['turned right', 'turned wrong']);
  const flipAlpha = (c) => {
    const g = c?.gate || {};
    const v = g.flip_alpha ?? g.rule?.flip_alpha;
    return typeof v === 'number' ? v : 0.10;
  };
  const fmtP = (p) => (typeof p !== 'number' ? '—' : p < 0.001 ? '< 0.001' : p.toFixed(p < 0.01 ? 3 : 2));

  function renderWhy() {
    const host = $('#experimentWhy');
    const block = $('#experimentWhyBlock');
    if (!host) return;
    const exp = state.current;
    const cycles = (exp?.cycles || []).filter((c) => typeof c.k === 'number' && c.k >= 1)
      .slice().sort((x, y) => x.k - y.k);
    const staged = cycles.map((c) => ({ c, stage: funnelStage(c) })).filter((r) => r.stage);
    if (!staged.length) { host.innerHTML = ''; if (block) block.hidden = true; return; }
    if (block) block.hidden = false;
    const count = Object.fromEntries(STAGES.map(([key]) => [key, staged.filter((r) => r.stage === key).length]));
    const word = Object.fromEntries(STAGES.map(([key, label]) => [key, label]));
    const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
    // Stacked drafts (PR 7 --stack-size): several screened drafts go to the gate together in a
    // later cycle, which carries the gate's verdict; the earlier ones read "In a stack". A draft
    // counts as kept when its stack was kept.
    const stackOf = (c) => (Array.isArray(c.stack_gate?.cycles) ? c.stack_gate.cycles.map(Number).filter(Number.isFinite) : null);
    const gates = staged.filter((r) => stackOf(r.c)?.length);
    const inStack = new Set(gates.flatMap((r) => stackOf(r.c)));
    const isKept = (r) => (r.c.stack_outcome ? r.c.stack_outcome === 'kept' : r.stage === 'kept');
    const keptN = staged.filter(isKept).length;
    const listK = (ks) => (ks.length < 2 ? String(ks[0] ?? '') : `${ks.slice(0, -1).join(', ')} and ${ks[ks.length - 1]}`);
    const lower = (t) => `${t.charAt(0).toLowerCase()}${t.slice(1)}`;
    const stackLines = gates.map(({ c, stage }) => {
      const ks = stackOf(c);
      // A stack that was better but not proven stays, and the next drafts join it.
      const verdict = stage === 'kept' ? 'kept' : (c.stack_outcome || c.stack_gate.outcome) === 'on trial' ? 'not confirmed, so it stays on trial'
        : lower(word[stage] || stage);
      return ks.length > 1
        ? `Iterations ${listK(ks)} went to the gate together in iteration ${c.k}: ${verdict}.`
        : `Iteration ${ks[0]}’s draft went to the gate alone in iteration ${c.k}: ${verdict}.`;
    });
    const waiting = staged.filter((r) => r.stage === 'stacked' && !r.c.stack_outcome && !inStack.has(r.c.k)).length;
    if (waiting) stackLines.push(`${plural(waiting, 'draft')} ${waiting === 1 ? 'waits' : 'wait'} in a stack for the gate.`);
    const idle = staged.filter((r) => r.stage === 'no_errors').length;
    const rest = staged.filter((r) => !inStack.has(r.c.k) && !stackOf(r.c) && !['stacked', 'no_errors'].includes(r.stage) && !isKept(r));
    const reasons = STAGES.filter(([key]) => key !== 'kept')
      .map(([key, label]) => [label, rest.filter((r) => r.stage === key).length]).filter(([, n]) => n)
      .map(([label, n]) => `${n} ${lower(label)}`);
    const restLead = gates.length ? (reasons.length ? ` Of the others, ${reasons.join(', ')}.` : '') : (reasons.length ? ` The rest: ${reasons.join(', ')}.` : '');
    const draftsN = staged.filter((r) => r.c.stack || r.stage === 'stacked').length;
    const keptHead = gates.length
      ? (keptN ? `${keptN} of ${plural(draftsN, 'stacked draft')} kept.` : 'No draft kept.')
      : `${keptN} of ${plural(staged.length - idle, 'edit')} kept.`;
    const lead = `<p class="hx-why-lead"><b>${keptHead}</b>${stackLines.length ? ` ${esc(stackLines.join(' '))}` : ''}${esc(restLead)}${idle ? ` ${plural(idle, 'iteration')} had nothing to fix.` : ''}</p>`;
    const tiles = staged.map(({ c, stage }) => {
      const tone = (STAGES.find(([key]) => key === stage) || [])[2] || 'flat';
      const flips = gateFlips(c);
      const [right, wrong] = turned(flips);
      const moved = flips && (typeof flips.good === 'number' || typeof flips.bad === 'number')
        ? `<small>${esc(flips.good ?? 0)} ${right}, ${esc(flips.bad ?? 0)} ${wrong}</small>` : '';
      const ks = stackOf(c);
      const stackNote = ks && ks.length > 1 ? `<small>Iterations ${esc(listK(ks))} together</small>`
        : stage === 'stacked' && c.stack_outcome
          ? `<small>${typeof c.stack_gated_at === 'number' ? `Judged in iteration ${esc(c.stack_gated_at)}: ` : ''}${esc(c.stack_outcome)}</small>`
          : '';
      const hint = stage === 'stacked' && typeof c.stack_gated_at === 'number'
        ? `The draft passed its training check and waited for the next drafts; the gate judged the stack in iteration ${c.stack_gated_at}.`
        : STAGE_HINT[stage] || '';
      return `<button type="button" class="hx-why-tile is-${tone}" data-why-k="${c.k}" title="${esc(hint)} Jumps to the iteration's row.">
          <span class="hx-why-k">${esc(cycleName(c.k))}</span><b>${esc(word[stage] || stage)}</b>${stackNote}${moved}</button>`;
    }).join('');

    // The flip check: one row per cycle that reached the gate with flips recorded.
    const rows = staged.map(({ c, stage }) => {
      const flips = gateFlips(c);
      if (!flips || (typeof flips.good !== 'number' && typeof flips.bad !== 'number')) return null;
      const first = c.gate_reask?.first_reading;
      return { c, stage, good: Number(flips.good) || 0, bad: Number(flips.bad) || 0, p: flips.sign_p ?? flips.p_value ?? null,
        first: first ? { good: Number(first.good) || 0, bad: Number(first.bad) || 0, p: first.sign_p ?? null } : null,
        asked: Array.isArray(c.gate_reask?.ids) ? c.gate_reask.ids.length : null, repeats: c.gate_reask?.repeats ?? null,
        alpha: flipAlpha(c), ok: c.gate?.rule?.flip_ok, words: turned(flips), gain: flips.gain, partly: flips.about && flips.about.good + flips.about.bad < flips.good + flips.bad, readings: flips.readings };
    }).filter(Boolean);
    let flipsHtml = '';
    if (rows.length) {
      const max = Math.max(1, ...rows.flatMap((r) => [r.good, r.bad, r.first?.good || 0, r.first?.bad || 0]));
      // Bars use at most 72% of each side, leaving room for a two-digit count at the end even on a
      // phone (at 84% the count touched the row label and the p column at 402 px).
      const pct = (n) => `${Math.round((n / max) * 720) / 10}%`;
      // The first reading's count at the end of its dashed outline, where it has room.
      const firstLabel = (first, now, side) => (typeof first === 'number' && (first - now) / max > 0.18
        ? `<em class="is-first" style="${side}:${pct(first)}">${esc(first)}</em>` : '');
      const firstTotal = rows.reduce((sum, r) => sum + (r.first ? r.first.good + r.first.bad : 0), 0);
      const afterTotal = rows.reduce((sum, r) => sum + (r.first ? r.good + r.bad : 0), 0);
      const reasked = rows.some((r) => r.first);
      // A rule for one kind of answer has a p value for that answer alone. Over all images it can still lose.
      const verdict = (r) => (typeof r.p !== 'number' ? null : r.gain <= 0 ? 'no gain' : r.p <= r.alpha ? 'passes' : 'chance');
      const passed = rows.filter((r) => verdict(r) === 'passes').length;
      const summed = typeof rows[0].gain === 'number';
      const insight = reasked && firstTotal > afterTotal
        ? ` Asking the judges again about the images an edit changed removed ${firstTotal - afterTotal} of ${firstTotal} first-reading changes: that part was reading noise, not the edit.`
        : '';
      const rowHtml = rows.map((r) => {
        const said = verdict(r), pass = said && said === 'passes';
        const ks = stackOf(r.c);
        const others = ks && ks.length > 1 ? ks.filter((k) => k !== r.c.k) : [];
        const label = `${cycleName(r.c.k)}${others.length ? ` (the stack of iterations ${listK(ks)})` : ''}: ${r.good} validation ${r.good === 1 ? 'image' : 'images'} ${r.words[0]} and ${r.bad} ${r.words[1]}`
          + `${r.first ? ` after asking again (first reading ${r.first.good} and ${r.first.bad})` : ''}, ${summed ? '' : 'sign test '}p ${fmtP(r.p)}, ${pass === null ? 'no test recorded' : said === 'no gain' ? 'but no gain over all images' : pass ? `passes at ${Number(r.alpha).toFixed(2)}` : `within chance at ${Number(r.alpha).toFixed(2)}`}.`;
        return `<button type="button" class="hx-flip-row" data-why-k="${r.c.k}" aria-label="${esc(label)}" title="${esc(label)}">
            <span class="hx-flip-k">${esc(cycleName(r.c.k))}${others.length ? `<small>with ${esc(others.join(', '))}</small>` : ''}</span>
            <span class="hx-flip-bars" aria-hidden="true">
              <span class="hx-flip-side is-bad">${r.first ? `<i class="is-first" style="width:${pct(r.first.bad)}"></i>` : ''}<i class="is-now" style="width:${pct(r.bad)}"></i><em style="right:${pct(r.bad)}">${esc(r.bad)}</em>${firstLabel(r.first?.bad, r.bad, 'right')}</span>
              <span class="hx-flip-side is-good">${r.first ? `<i class="is-first" style="width:${pct(r.first.good)}"></i>` : ''}<i class="is-now" style="width:${pct(r.good)}"></i><em style="left:${pct(r.good)}">${esc(r.good)}</em>${firstLabel(r.first?.good, r.good, 'left')}</span>
            </span>
            <span class="hx-flip-p ${pass ? 'is-pass' : pass === false ? 'is-fail' : ''}">p ${esc(fmtP(r.p))}<small>${said || ''}</small></span>
          </button>`;
      }).join('');
      flipsHtml = `<div class="hx-flips">
          <h4>The flip check</h4>
          <p class="hx-why-sub">For each edit${gates.length ? ' or stack of edits' : ''} the gate saw: ${summed
            ? `validation images right less often (left) and more often (right) over ${esc(rows[0].readings)} readings. An edit passes when it gains more right answers than chance would give (p ${esc(Number(rows[0].alpha).toFixed(2))} or less).${rows.some((r) => r.partly) ? ' The p value of a rule for one kind of answer covers only the images that changed to or from that answer.' : ''}`
            : `validation images it turned wrong (left) and turned right (right). An edit passes when more turn right than wrong beyond chance (one-sided sign test at p ${esc(Number(rows[0].alpha).toFixed(2))}).`} ${passed} of ${rows.length} passed.${esc(insight)}</p>
          <div class="hx-flip-axis" aria-hidden="true"><span>${summed ? 'right less often' : 'turned wrong'}</span><span>${summed ? 'right more often' : 'turned right'}</span></div>
          <div class="hx-flip-rows">${rowHtml}</div>
          ${reasked ? '<p class="hx-why-key"><i class="is-first"></i>first reading <i class="is-now"></i>' + (summed ? 'over all readings' : 'after asking again') + '</p>' : ''}
        </div>`;
    }
    host.innerHTML = `${lead}<div class="hx-why-tiles" role="list">${tiles}</div>${flipsHtml}`;
  }

  // A point picked on the 2D plot opens that cycle's row in the cycle table.
  function pickCycleRow(k) {
    const row = document.querySelector(`#experimentLedger tr[data-detail-k="${Number(k)}"]`)?.previousElementSibling;
    if (!row) return;
    row.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'center' });
    row.classList.add('is-picked');
    window.setTimeout(() => row.classList.remove('is-picked'), 2200);
  }

  function renderJudgeTable() {
    const host = $('#experimentJudgeTable');
    const section = host?.closest('.hx-block');
    const show = (yes) => { if (section) section.hidden = !yes; };
    const exp = state.current;
    const cycles = exp?.cycles || [];
    if (!exp || !cycles.length) { host.innerHTML = ''; show(false); return; }
    const start = cycles.find((c) => c.k === 0)?.metrics?.test || {};
    const endCycle = [...cycles].reverse().find((c) => c?.metrics?.test && Object.keys(c.metrics.test).length);
    const end = endCycle?.metrics?.test || {};
    const pos = positiveClassOf(start.system || end.system);
    const rate = (m, key) => {
      const v = pos ? m?.per_class?.[pos]?.[key] : m?.[key === 'recall' ? 'macro_recall' : 'macro_fpr'];
      return typeof v === 'number' ? v : null;
    };
    const f1 = (m) => (typeof m?.macro_f1 === 'number' ? m.macro_f1 : null);
    const hasAny = (scorer) => [start[scorer], end[scorer]].some((m) => rate(m, 'recall') !== null || rate(m, 'fpr') !== null || f1(m) !== null);
    const scorers = Array.from(new Set([...Object.keys(start), ...Object.keys(end)])).filter(hasAny)
      .sort((a, b) => ((a === 'system') - (b === 'system')) || a.localeCompare(b));
    if (!scorers.length) { host.innerHTML = ''; show(false); return; }
    show(true);
    // The gate may count every image (an undecided one as not flagged) where this table counts the
    // images each judge, or most judges, decided: say so, or the headline and the Panel row disagree.
    const allGate = cycles.find((c) => c.gate && gateBasisOf(c.gate) === 'all')?.gate;
    const panelN = (end.system || start.system)?.n;
    const countNote = allGate && typeof panelN === 'number' && allGate.comparison?.n_common > panelN
      ? ` The Panel row counts the ${esc(panelN)} images most judges agreed on; the gate counts all ${esc(allGate.comparison.n_common)}, an undecided one as not flagged, so the headline’s numbers differ.` : '';
    const ordered = runScorers(cycles.filter((c) => typeof c.k === 'number'));
    const healthByJudge = {};
    cycles.forEach((c) => (c.judge_health || []).forEach((h) => { if (h?.model) healthByJudge[h.model] = h; }));
    const deweighted = exp.compliance_deweight !== false;
    const panel = panelLeftOut(exp);
    const outFrom = new Map(panel.judges.map((j) => [j.model, j]));
    // With no kept edit the policy at the end is the start: no change to show.
    const keptAny = cycles.some((c) => c.status === 'accepted');
    const moved = keptAny && endCycle && endCycle.k !== 0;
    // A panel that left a judge out mid-run is not the same panel at the end: no change chips.
    const panelSame = !moved || panel.same(0, endCycle.k);
    const fprs = scorers.flatMap((sc) => [rate(start[sc], 'fpr'), rate(end[sc], 'fpr')]);
    const fd = fprs.some((v) => typeof v === 'number' && v !== 0) && fprs.every((v) => v === null || v < 0.01) ? 2 : 1;
    const cell = (before, after, opts = {}) => {
      const value = moved ? after : before;
      const chip = moved && !opts.noChip ? deltaChip(before, after, opts) : '';
      return `<td><span class="hx-jt-val">${fmtPct(value, opts.digits || 1)}</span>${chip ? `<span class="hx-jt-chip">${chip}</span>` : ''}</td>`;
    };
    const rows = scorers.map((scorer) => {
      const isSystem = scorer === 'system';
      const a = start[scorer];
      const b = end[scorer];
      const flagged = outFrom.get(scorer);
      const health = flagged && typeof flagged.share === 'number' ? flagged : null;
      const why = health ? `${Math.round(health.share * 100)}% of its answers on ${health.k === 0 ? 'the first' : `iteration ${health.k}’s`} training batch were '${String(health.label || '').replace(/_/g, ' ')}': it is not following the policy text, so no policy edit can move it.` : 'It answered nearly every training image the same way.';
      const flag = flagged
        ? (flagged.voteFrom !== null
          ? `<span class="experiment-chip experiment-chip--failed" title="${esc(`${why} It was left out of the panel’s vote from ${cycleName(flagged.voteFrom).toLowerCase()}.`)}">left out of the vote</span>`
          : `<span class="experiment-chip experiment-chip--failed" title="${esc(`${why}${deweighted ? ' Its votes stopped shaping the examples sent to the drafter; the panel’s vote still counted it.' : ''}`)}">ignores the policy</span>`)
        : '';
      const name = isSystem ? '<b class="hx-model">Panel <i>majority vote</i></b>' : modelHtml(scorer);
      const { n, n_decided: decided } = b || a || {};
      const open = !isSystem && n && Number.isInteger(exp.test_n) ? exp.test_n - n : 0;
      const noChip = isSystem && !panelSame;
      return `<tr class="${isSystem ? 'hx-jt-system' : ''}">
        <th scope="row"><span class="hx-judge">${seriesKey(seriesLook(scorer, ordered))}${name}</span>${flag}${n ? `<small class="hx-jt-n">${thousands(n)} images${decided ? `, ${thousands(n - decided)} tied, counted as missed` : open > 0 ? `, ${thousands(open)} unanswered` : ''}</small>` : ''}</th>
        ${cell(rate(a, 'recall'), rate(b, 'recall'), { noChip })}
        ${cell(rate(a, 'fpr'), rate(b, 'fpr'), { lowerBetter: true, digits: fd, noChip })}
        ${cell(f1(a), f1(b), { noChip })}
      </tr>`;
    }).join('');
    const items = pos && ({ gen_ai: 'AI', not_gen_ai: 'real' }[pos] || String(pos).replace(/_/g, ' '));
    const which = pos ? ` <small>${esc(items)} images</small>` : ' <small>average</small>';
    host.innerHTML = `
      <div class="hx-tablecard hx-jt-wrap"><table class="hx-jt">
        <thead><tr>
          <th scope="col">Judge</th>
          <th scope="col" title="${pos ? `Share of the ${esc(items)} images the judge flagged` : 'Average share of each class found'}: higher is better">Recall${which}</th>
          <th scope="col" title="${pos ? `Share of the other images wrongly flagged as ${esc(items)}` : 'Average share wrongly given each class'}: lower is better">False positives${which}</th>
          <th scope="col">Macro F1</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
      <p class="legend-note">${moved
        ? `On the validation images, with the policy at the end (${esc(policyName(versionInForceAfter(cycles, endCycle.k), exp))}). The chips are the change from the start, in points; green is better.`
        + (panelSame ? '' : ` The panel’s row has no chips: its vote left out ${esc(judgeNames(panel.at(endCycle.k)))} partway through, so its start and end are not like for like.`)
        : `On the validation images, with the starting policy${keptAny || !endCycle || endCycle.k === 0 ? '. No later scores were stored.' : ', which no edit replaced.'}`}${countNote}</p>`;
  }

  // ---- gate ledger with expandable evidence ---------------------------------

  function thumbnailUrl(repoRelPath) {
    return window.rushStudyFormat.pictureUrl(repoRelPath);
  }

  // image_id -> the last-rendered anchor record; the click handler below
  // hands it to the full-evidence drawer (justifications.js).
  const evidenceIndex = {};

  // Thumbnails that failed to load (per-run images are not in every clone):
  // the card shows a designed placeholder instead of a broken image.
  const missingThumbs = new Set();

  function renderAnchorCards(anchors, positions) {
    if (!anchors || !anchors.length) {
      return '<p class="hint">No anchor records stored for this iteration.</p>';
    }
    const trace = window.rushTrace;
    const said = window.rushStudyFormat?.label || String;
    // The record can name an image without its picture, label or votes. Such a card would be empty.
    const known = (a) => Boolean(a.repo_rel_path || a.sme_truth || a.votes?.length), shown = anchors.filter(known).length;
    const cards = anchors.map((a, i) => {
      if (!known(a)) return '';
      const info = trace?.stats(a.votes || [], a.sme_truth);
      evidenceIndex[String(a.image_id)] = a;
      const votes = (a.votes || []).map((v) => {
        const wrong = v.label !== a.sme_truth;
        return `<span class="experiment-vote ${wrong ? 'experiment-vote--wrong' : 'experiment-vote--right'}"
          title="${esc(v.model)} · confidence ${v.confidence ?? '—'} · ${wrong ? 'differs from the SME label' : 'matches the SME label'}">${icon(wrong ? 'cross' : 'check')}<i>${esc(modelName(v.model || ''))} said</i><b>${esc(said(v.label))}</b>${typeof v.confidence === 'number' ? `<small>${Math.round(100 * v.confidence)}% sure</small>` : ''}</span>`;
      }).join('');
      const src = a.repo_rel_path ? thumbnailUrl(a.repo_rel_path) : '';
      const thumb = `<button type="button" class="hx-thumb${!src || missingThumbs.has(src) ? ' is-missing' : ''}" data-evidence-image="${esc(a.image_id)}"
          aria-label="Open the full evidence for ${esc(a.image_id)}" title="Inspect the recorded judge votes and any supporting evidence">
          ${src ? `<img src="${esc(src)}" alt="" loading="lazy" class="experiment-anchor-thumb" />` : ''}
          <span class="hx-thumb-fallback" aria-hidden="true">${icon('image')}<small>No image</small></span>
        </button>`;
      return `<figure class="experiment-anchor-card" data-position="${i}"
        data-difficulty="${info?.difficulty ?? ''}" data-confidence="${info?.confidence ?? ''}" data-consensus="${info?.consensus ?? ''}">
        ${info?.n > 1 ? `<small class="hx-difficulty">Difficulty ${info.difficulty==null?'—':Math.round(info.difficulty)} of 100 · ${info.top} of ${info.n} judges agree</small>` : ''}
        ${thumb}
        <figcaption>
          <span class="hx-anchor-truth"><i>right answer</i><strong>${esc(said(a.sme_truth))}</strong></span>
          ${Array.isArray(positions) ? `<span class="hint">${positions.includes(i) ? 'Image and text' : 'Text only'}</span>` : ''}
          <code class="hx-anchor-id">${esc(a.image_id)}</code>
        </figcaption>
        <div class="experiment-anchor-votes">${votes}</div>
      </figure>`;
    }).join('');
    const sort = trace && shown>1 ? `<label class="hx-sort">Sort images
        <select data-sort-images>${['id','difficulty','consensus','confidence'].map(k=>`<option value="${k}">${trace.keys[k]}</option>`).join('')}</select></label>
        <details class="hx-sort-help"><summary>How is difficulty measured?</summary><p>${trace.explanation} A dash means a score is missing.</p></details>` : '';
    // A phone shows the first four. The rest open with one tap.
    const more = shown > 4 ? `<button type="button" class="ui-btn hx-more-images" data-more-images>Show all ${shown} images</button>` : '';
    return `<div data-image-list>${sort}<div class="experiment-anchor-grid${more ? ' is-short' : ''}">${cards}</div>${more}${shown < anchors.length ? `<p class="hint">The record names ${anchors.length - shown} more without a picture or an answer.</p>` : ''}</div>`;
  }

  document.addEventListener('change', (event) => {
    const select = event.target;
    if (!select.matches?.('[data-sort-images]')) return;
    const grid = select.closest('[data-image-list]').querySelector('.experiment-anchor-grid');
    const rows = Array.from(grid.children, card => {
      const read = key => card.dataset[key] === '' ? null : Number(card.dataset[key]);
      return {card, id:read('position'), difficulty:read('difficulty'), confidence:read('confidence'), consensus:read('consensus')};
    });
    grid.append(...window.rushTrace.order(rows, select.value).map(row=>row.card));
  });

  document.addEventListener('click', (event) => {
    const more = event.target instanceof Element && event.target.closest('[data-more-images]');
    if (!more) return;
    more.previousElementSibling.classList.remove('is-short');
    more.remove();
  });

  document.addEventListener('error', (event) => {
    const img = event.target;
    if (!(img instanceof HTMLImageElement) || !img.classList.contains('experiment-anchor-thumb')) return;
    missingThumbs.add(img.getAttribute('src'));
    img.closest('.hx-thumb')?.classList.add('is-missing');
  }, true);

  document.addEventListener('click', (event) => {
    const el = event.target instanceof Element
      ? event.target.closest('[data-evidence-image]') : null;
    if (!el) return;
    const record = evidenceIndex[el.dataset.evidenceImage];
    if (record) window.rushChangeImages.open(el, state.current?.experiment_id, record.k, record);
  });

  // One diff line: a sign gutter and the text. tag is '+', '-', ' ',
  // '@' (hunk header), '~' (collapsed unchanged lines) or 'f' (file header).
  function diffLine(tag, text) {
    const cls = { '+': ' diff-add', '-': ' diff-del', '@': ' diff-hunk', '~': ' diff-hunk diff-skip', f: ' diff-file' }[tag] || '';
    const sign = tag === '+' || tag === '-' ? tag : '';
    return `<span class="diff-line${cls}"><i class="diff-sign">${sign}</i><span class="diff-text">${esc(text)}</span></span>`;
  }

  function diffStat(added, removed) {
    return `<span class="hx-diffstat" title="${added} line${added === 1 ? '' : 's'} added, ${removed} removed">`
      + `<b class="hx-diffstat-add">+${added}</b><b class="hx-diffstat-del">${MINUS}${removed}</b></span>`;
  }

  const CHANGE_CHIP = { added: 'ui-chip--good', modified: 'ui-chip--cool', removed: 'ui-chip--risk' };
  const changeChip = (change) => `<span class="ui-chip ${CHANGE_CHIP[change] || ''}">${esc(change)}</span>`;

  function diffBlock(headHtml, linesHtml, label) {
    return `<div class="experiment-diff-block">
        <div class="experiment-diff-head">${headHtml}</div>
        <pre class="experiment-diff-pre" tabindex="0" role="region" aria-label="${esc(label)}">${linesHtml}</pre>
      </div>`;
  }

  function renderDiffBlocks(diffs) {
    if (!diffs || !diffs.length) return '<p class="hint">No diff available.</p>';
    return diffs.map((d) => {
      let added = 0; let removed = 0; let inHunk = false;
      const lines = String(d.unified_diff || '').split('\n').map((line) => {
        if (line.startsWith('@@')) { inHunk = true; return diffLine('@', line); }
        if (!inHunk && (line.startsWith('+++') || line.startsWith('---'))) return diffLine('f', line);
        if (line.startsWith('+')) { added += 1; return diffLine('+', line.slice(1)); }
        if (line.startsWith('-')) { removed += 1; return diffLine('-', line.slice(1)); }
        return diffLine(' ', line.startsWith(' ') ? line.slice(1) : line);
      }).join('');
      return diffBlock(`${changeChip(d.change)}<code>${esc(d.path)}</code>${diffStat(added, removed)}`, lines, `Diff of ${d.path}`);
    }).join('');
  }

  async function loadMisalignmentRecords(runId) {
    if (!runId) return [];
    if (!state.anchorCache[runId]) {
      try {
        const response = await fetch(window.cacheBust
          ? window.cacheBust(`/data/runs/${encodeURIComponent(runId)}/scoring/misalignment.json`)
          : `/data/runs/${encodeURIComponent(runId)}/scoring/misalignment.json`);
        const payload = await response.json();
        state.anchorCache[runId] = payload?.records || [];
      } catch (err) {
        state.anchorCache[runId] = [];
      }
    }
    return state.anchorCache[runId];
  }

  // The iteration of an image leads to the full record of its answers.
  const ofIteration = (cycle, images) => (images || []).map((image) => ({ ...image, k: cycle.k }));
  const fetchAnchors = async (cycle) => ofIteration(cycle, await anchorsOf(cycle));
  async function anchorsOf(cycle) {
    // New runs persist anchor blocks on the cycle; the train run's
    // misalignment artifact carries the FULL per-judge responses
    // (justification, l2_label, citations, quotes) — merge them in so the
    // evidence drawer has everything, falling back to the lean block votes.
    const runId = cycle.train_run_id;
    // The pass of a large study is too much to load for a few images. A tap asks for one (change-images.js).
    if (cycle.anchors?.length && cycle.anchors.every((a) => a.repo_rel_path && a.votes?.length)) return cycle.anchors;
    if (!cycle.anchors?.length && !cycle.anchor_ids?.length) return []; // It names no image to look up there.
    const records = await loadMisalignmentRecords(runId);
    const fullByImage = new Map(records.map((r) => [String(r.image_id), r]));
    const fromRecord = (r) => ({
      image_id: r.image_id,
      repo_rel_path: r.repo_rel_path,
      sme_truth: r.sme_truth,
      misalignment_type: r.misalignment_type,
      severity: r.severity,
      run_id: runId,
      votes: (r.votes || []).map((v) => ({
        ...v, model: v.labeler_id || v.model_id || v.model
      }))
    });
    if (cycle.anchors && cycle.anchors.length) {
      return cycle.anchors.map((a) => {
        const full = fullByImage.get(String(a.image_id));
        if (!full) return a;
        const detail = fromRecord(full);
        // Enrich just the selected votes. Excluded judges must stay excluded.
        const votes = (a.votes || detail.votes).map(v => ({
          ...detail.votes.find(row => row.model === v.model), ...v
        }));
        return { ...detail, ...a, votes };
      });
    }
    const wanted = new Set(cycle.anchor_ids || []);
    return records
      .filter((r) => wanted.has(String(r.image_id)))
      .map(fromRecord);
  }

  async function fetchProposalDiffs(proposalId) {
    if (!proposalId) return null;
    if (!state.detailCache[proposalId]) {
      try {
        state.detailCache[proposalId] = await window.rushApiGetJson(
          `/api/policy/proposals/${encodeURIComponent(proposalId)}`
        );
      } catch (err) {
        state.detailCache[proposalId] = { diffs: [] };
      }
    }
    return state.detailCache[proposalId];
  }

  function mobileLabels(host) {
    const headings = Array.from(host.querySelectorAll('thead th'), th => th.textContent);
    host.querySelectorAll('tbody tr:not(.experiment-detail-row)').forEach(row => {
      Array.from(row.cells).forEach((td, i) => { td.dataset.heading = headings[i]; });
    });
  }

  const DECIDED_BY = {
    gate_off: 'gate off', metric_rule: 'by metric rule', gate_agent: 'by gate agent', gate_agent_veto: 'by agent veto'
  };
  const VERDICTS = [
    ['correct', 'Correct', 'check', 'The gate decided correctly', 'Correct gate decision'],
    ['incorrect', 'Incorrect', 'cross', 'The gate decided incorrectly', 'Incorrect gate decision'],
    ['unsure', 'Unsure', 'question', 'Unsure', 'Unsure about the gate decision']
  ];

  // SME review of one gate decision. Open: three labelled buttons that record a
  // verdict. Recorded: the same three, read-only, with the verdict pressed.
  function reviewHtml(c) {
    if (c.review) {
      const verdict = String(c.review.verdict || '');
      const note = [c.review.reviewer, c.review.comment].filter(Boolean).map(esc).join(' · ');
      if (!VERDICTS.some(([key]) => key === verdict)) {
        return `<span class="experiment-chip experiment-chip--neutral" title="${esc([c.review.comment, c.review.reviewer].filter(Boolean).join(' · '))}">SME: ${esc(verdict)}</span>`;
      }
      return `<span class="hx-review hx-review--recorded" role="group" aria-label="SME review of the gate decision for iteration ${esc(c.k)}, recorded as ${esc(verdict)}">
          ${VERDICTS.map(([key, label, glyph]) => `<button type="button" disabled data-verdict="${key}" aria-pressed="${key === verdict}">${icon(glyph)}${label}</button>`).join('')}
        </span>${note ? `<small class="hx-review-note">${note}</small>` : ''}`;
    }
    if (!c.gate) return '<span class="hint">—</span>';
    return `<span class="experiment-review-buttons hx-review" data-k="${c.k}" role="group" aria-label="Was the gate decision for iteration ${esc(c.k)} correct?">
        ${VERDICTS.map(([key, label, glyph, tip, name]) => `<button type="button" data-verdict="${key}" aria-label="${name}, iteration ${esc(c.k)}" title="${tip}">${icon(glyph)}${label}</button>`).join('')}
      </span>`;
  }

  function renderLedger() {
    const host = $('#experimentLedger');
    const exp = state.current;
    const cycles = (exp?.cycles || []).filter((c) => c.k >= 1);
    if (!cycles.length) {
      host.innerHTML = exp?.status === 'running'
        ? '<p class="hint">Iteration 1 in progress…</p>'
        : '<p class="hint">No iterations yet.</p>';
      return;
    }
    const isOpen = (k, pane) => (pane === 'evidence' ? state.expandedCycles.has(k) : state.ledgerPanes.has(`${k}:${pane}`));
    const rows = cycles.map((c) => {
      const gate = c.gate || {};
      const files = c.edit_summary || [];
      const flags = gate.risk_flags || [];
      const hasEvidence = Boolean(c.proposal_id || (c.anchor_ids || []).length);
      const hasReason = Boolean(gate.rationale || flags.length || gate.comparison);
      // Evidence, Files and Reason are the same control: a toggle for one pane of
      // the record's detail row.
      const toggle = (pane, label, count = '') => `<button type="button" class="hx-disc${pane === 'evidence' ? ' experiment-detail-toggle' : ''}" data-k="${c.k}" data-pane="${pane}" aria-expanded="${isOpen(c.k, pane)}" aria-controls="hxPane-${c.k}-${pane}">${icon('chevron')}${label}${count ? `<i>${count}</i>` : ''}</button>`;
      const toggles = [
        hasEvidence ? toggle('evidence', 'Evidence') : '',
        files.length ? toggle('files', 'Files', files.length) : '',
        hasReason ? toggle('reason', 'Reason') : ''
      ].join('');
      const anyOpen = (hasEvidence && isOpen(c.k, 'evidence')) || (files.length && isOpen(c.k, 'files')) || (hasReason && isOpen(c.k, 'reason'));
      const stackKs = Array.isArray(c.stack_gate?.cycles) ? c.stack_gate.cycles : [];
      const stackBy = stackKs.length > 1 ? ` · drafts of iterations ${stackKs.join(', ')} together` : '';
      const decided = gate.decided_by
        ? `<small class="hx-rec-by" title="${esc(gate.decided_by)}">${esc(DECIDED_BY[gate.decided_by] || String(gate.decided_by).replace(/_/g, ' '))}${esc(stackBy)}</small>`
        : c.status === 'stacked'
          ? `<small class="hx-rec-by">${c.stack_outcome ? `${esc(c.stack_outcome)}${typeof c.stack_gated_at === 'number' ? ` with the stack in iteration ${esc(c.stack_gated_at)}` : ''}` : 'waiting for the gate with the next drafts'}</small>`
          : '';
      const clipNote = c.edit_clipped
        ? ` <span class="experiment-chip experiment-chip--neutral" title="Drafter proposed ${c.n_changes_proposed}; clipped to ${c.n_changes_applied} for reviewability">clipped ${c.n_changes_proposed}→${c.n_changes_applied}</span>`
        : '';
      const measured = gate.value_before !== null && gate.value_before !== undefined
        || gate.value_after !== null && gate.value_after !== undefined;
      const rated = gate.objective === 'recall_fpr' && typeof gate.recall_before === 'number' && typeof gate.recall_after === 'number'
        && typeof gate.fpr_before === 'number' && typeof gate.fpr_after === 'number';
      const fdg = [gate.fpr_before, gate.fpr_after].some((v) => typeof v === 'number' && v !== 0) && [gate.fpr_before, gate.fpr_after].every((v) => typeof v !== 'number' || Math.abs(v) < 0.01) ? 2 : 1;
      const f1 = rated
        ? `<span class="hx-rec-rate"><span class="hx-rec-rate-k">Recall</span><span class="hx-rec-rate-v">${flowHtml(fmtPct(gate.recall_before), fmtPct(gate.recall_after))} ${deltaChip(gate.recall_before, gate.recall_after)}</span></span>`
          + `<span class="hx-rec-rate"><span class="hx-rec-rate-k">False positives</span><span class="hx-rec-rate-v">${flowHtml(fmtPct(gate.fpr_before, fdg), fmtPct(gate.fpr_after, fdg))} ${deltaChip(gate.fpr_before, gate.fpr_after, { lowerBetter: true, digits: fdg })}</span></span>`
        : measured
          ? `${flowHtml(fmtPct(gate.value_before), fmtPct(gate.value_after))} ${deltaChip(gate.value_before, gate.value_after)}`
          : '<span class="hint">—</span>';
      const kgLink = (c.status === 'accepted' && c.new_version)
        ? `<button type="button" class="experiment-kg-link" data-version="${esc(c.new_version)}" data-cycle="${c.k}" title="Open ${esc(c.new_version)} in the Prompt lab">View ${esc(c.new_version)} ${icon('right')}</button>`
        : '<span class="hint">—</span>';
      const coverage = gate.comparison
        ? (gateBasisOf(gate) === 'all'
          ? `<p class="hint">The gate counted all ${esc(gate.comparison.n_common)} validation images, an undecided one as not flagged
           (the panel decided ${esc(gate.comparison.n_before)} with the policy in force and ${esc(gate.comparison.n_after)} with the edit).</p>`
          : `<p class="hint">The gate compared the ${esc(gate.comparison.n_common)} validation images both versions decided
           (the policy in force decided ${esc(gate.comparison.n_before)}, the edit ${esc(gate.comparison.n_after)}, of ${esc(gate.comparison.n_expected)}).</p>`)
        : '';
      const risks = flags.length
        ? `<p class="experiment-risk-flags"><span>Gate agent flags</span>${flags.map((flag) => `<em class="ui-chip ui-chip--warm">${esc(String(flag).replace(/_/g, ' '))}</em>`).join('')}</p>`
        : '';
      const filesList = files.map((e) => `<li>${changeChip(e.change)}<code>${esc(e.path)}</code></li>`).join('');
      return `<tr class="hx-rec hx-rec--${esc(PIP_KIND[c.status] || 'open')}${anyOpen ? ' is-open' : ''}">
        <td class="hx-rec-k"><b>${esc(cycleName(c.k))}</b></td>
        <td class="hx-rec-gate">${statusChip(c.status)}${decided}</td>
        <td class="hx-rec-mis" title="Training images the panel got wrong this iteration, and how many of them were used as examples for the drafts">${c.n_misaligned ?? '—'}${typeof c.n_misaligned === 'number' && c.n_misaligned > 0 && Array.isArray(c.anchor_ids) ? ` <small class="hint">${c.pool?.sheets?.length ? `${new Set(c.pool.sheets.flatMap((s) => s.wrong_ids || [])).size} shown to the ${c.pool.sheets.length} writers` : exp.pool?.length ? 'no writer was asked' : `${c.anchor_ids.length} sent to the drafter`}</small>` : ''}</td>
        <td class="hx-rec-edit">${files.length ? `${files.length} file${files.length === 1 ? '' : 's'}` : '<span class="hint">—</span>'}${clipNote}</td>
        <td class="hx-rec-f1">${f1}</td>
        <td class="hx-rec-cost" title="training batch + candidate eval on the validation set + optimizer (drafter) + gate agent for this iteration">${fmtUsd(c.cost_usd)}${c.drafter && typeof c.drafter.cost_usd === 'number' && c.drafter.cost_usd > 0
          ? `<div class="hint" title="The drafter call(s) that proposed this iteration's edit${c.drafter.cached_input_tokens ? ` — ${Number(c.drafter.cached_input_tokens).toLocaleString()} prompt tokens served from cache` : ''}">opt ${fmtUsd(c.drafter.cost_usd)}</div>`
          : ''}</td>
        <td class="hx-rec-policy${c.status === 'accepted' && c.new_version ? '' : ' hx-rec-policy--none'}">${kgLink}</td>
        <td class="hx-rec-sme">${reviewHtml(c)}</td>
        <td class="hx-rec-more">${c.error && !gate.rationale ? `<div class="experiment-rationale hx-rec-error">${esc(c.error)}</div>` : ''}<span class="hx-discs">${toggles}</span></td>
      </tr>
      <tr class="experiment-detail-row hx-det--${esc(PIP_KIND[c.status] || 'open')}" data-detail-k="${c.k}" ${anyOpen ? '' : 'hidden'}>
        <td colspan="9"><div class="hx-panes">
          ${hasReason ? `<section class="hx-pane" id="hxPane-${c.k}-reason" data-pane="reason" ${isOpen(c.k, 'reason') ? '' : 'hidden'}>
            <h4>Reason${decided ? ` <span class="hint">decided ${esc(DECIDED_BY[gate.decided_by] || String(gate.decided_by).replace(/_/g, ' '))}</span>` : ''}</h4>
            ${gate.rationale ? `<p class="experiment-rationale">${esc(gate.rationale)}</p>` : ''}${risks}${coverage}
          </section>` : ''}
          ${files.length ? `<section class="hx-pane" id="hxPane-${c.k}-files" data-pane="files" ${isOpen(c.k, 'files') ? '' : 'hidden'}>
            <h4>Files in this edit <span class="hint">${esc(c.n_changes_applied ?? files.length)} change(s)${c.edit_clipped ? `, clipped from ${esc(c.n_changes_proposed)}` : ''}</span></h4>
            <ul class="hx-files">${filesList}</ul>
          </section>` : ''}
          ${hasEvidence ? `<section class="hx-pane" id="hxPane-${c.k}-evidence" data-pane="evidence" ${isOpen(c.k, 'evidence') ? '' : 'hidden'}>
            <div class="experiment-detail-host" data-detail-host="${c.k}"></div>
          </section>` : ''}
        </div></td>
      </tr>`;
    }).join('');
    host.innerHTML = `
      <table class="experiment-ledger-table hx-ledger">
        <thead><tr>
          <th scope="col">Iteration</th><th scope="col">Decision</th><th scope="col" title="Training cases with an error or disagreement, and how many were selected">Errors or splits</th>
          <th scope="col" title="At most ${esc(exp.max_changes)} changes per edit">Edit</th>
          <th scope="col" title="What the gate measured on the validation images: the policy in force, then the edit">${runObjective(exp) === 'recall_fpr' ? 'On validation' : 'Validation F1'}</th>
          <th scope="col" title="What this iteration spent: training batch + candidate eval on the validation set + optimizer (drafter) + gate agent">Cost</th>
          <th scope="col">Policy</th>
          <th scope="col" title="Was the gate's decision right? Your answers are kept as training data for the critic agent.">Your review</th>
          <th scope="col">Details</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>`;

    mobileLabels(host);
    host.querySelectorAll('.hx-disc').forEach((button) => {
      button.addEventListener('click', () => {
        const k = Number(button.dataset.k);
        const pane = button.dataset.pane;
        const row = host.querySelector(`[data-detail-k="${k}"]`);
        const section = row.querySelector(`[data-pane="${pane}"]`);
        const open = button.getAttribute('aria-expanded') !== 'true';
        button.setAttribute('aria-expanded', String(open));
        section.hidden = !open;
        if (pane === 'evidence') {
          if (open) toggleCycleDetailInline(k, section.querySelector('[data-detail-host]'));
          else state.expandedCycles.delete(k);
        } else if (open) {
          state.ledgerPanes.add(`${k}:${pane}`);
        } else {
          state.ledgerPanes.delete(`${k}:${pane}`);
        }
        row.hidden = !row.querySelector('.hx-pane:not([hidden])');
        button.closest('tr').classList.toggle('is-open', !row.hidden);
      });
    });
    // Re-render already-expanded rows (poll refresh keeps them open).
    state.expandedCycles.forEach((k) => {
      const detailHost = host.querySelector(`[data-detail-host="${k}"]`);
      if (detailHost) toggleCycleDetailInline(k, detailHost);
    });

    host.querySelectorAll('.experiment-kg-link').forEach((button) => {
      button.addEventListener('click', () => {
        // The cycle's own version opens with its cycle selected. Without a cycle, only the version moves.
        const picked = button.dataset.cycle !== undefined && selectPolicyCycle(Number(button.dataset.cycle));
        kgShowVersion(picked ? '' : button.dataset.version, true);
      });
    });
    host.querySelectorAll('.experiment-review-buttons button').forEach((button) => {
      button.addEventListener('click', async () => {
        const k = Number(button.parentElement.dataset.k);
        const verdict = button.dataset.verdict;
        let comment = '';
        if (verdict !== 'correct') {
          comment = window.prompt('Optional note for the record (why?)', '') || '';
        }
        try {
          await window.rushApiPostJson(
            `/api/experiments/${encodeURIComponent(state.current.experiment_id)}/review`,
            { k, verdict, reviewer: 'sme', comment }
          );
          await loadDetail(state.current.experiment_id);
        } catch (err) {
          $('#experimentStatusLine').textContent = `Review failed: ${err?.message || err}`;
        }
      });
    });
  }

  async function toggleCycleDetailInline(k, detailHost) {
    // Fill (or refresh) an expanded row's evidence without collapsing it.
    state.expandedCycles.add(k);
    const cycle = (state.current?.cycles || []).find((c) => c.k === k);
    if (!cycle || !detailHost) return;
    if (!detailHost.dataset.loaded) {
      detailHost.innerHTML = '<p class="hint hx-loading"><i class="ui-skeleton"></i>Loading evidence…</p>';
    }
    const [anchors, proposal] = await Promise.all([
      fetchAnchors(cycle),
      fetchProposalDiffs(cycle.proposal_id)
    ]);
    const controls = cycle.aligned_anchors?.length || cycle.aligned_anchor_ids?.length
      ? await fetchAnchors({ ...cycle, anchors: cycle.aligned_anchors, anchor_ids: cycle.aligned_anchor_ids })
      : [];
    const evidence = cycle.drafter_evidence;
    const checked = evidence ? (evidence.mode === 'text_only' ? 'Text only' :
      `Images checked before sending · ${Number(evidence.misaligned_images)} errors or splits · ${Number(evidence.aligned_images)} correct`) : '';
    detailHost.dataset.loaded = '1';
    detailHost.innerHTML = `
      <div class="experiment-cycle-detail">
        <div>
          <h4>Errors and split votes <span class="hint">selected for the draft</span></h4>
          ${checked ? `<p class="hint">${esc(checked)}</p>` : ''}
          ${renderAnchorCards(anchors, evidence?.misaligned_image_positions)}
          ${controls.length ? `<details><summary>Correct examples to protect (${controls.length})</summary>
            ${renderAnchorCards(controls, evidence?.aligned_image_positions)}</details>` : ''}
        </div>
        <div>
          <h4>Proposed edit <span class="hint">${esc(cycle.n_changes_applied ?? 0)} change(s)${cycle.edit_clipped ? `, clipped from ${esc(cycle.n_changes_proposed)}` : ''}</span></h4>
          ${cycle.rule_focus?.summary ? `<p>${esc(cycle.rule_focus.summary)}</p>` : ''}
          ${renderDiffBlocks(proposal?.diffs)}
        </div>
      </div>`;
  }

  function renderHoldout() {
    const host = $('#experimentHoldout');
    const blocks = [];
    const readout = (block, title, note) => {
      if (!block || !block.start) return '';
      const start = block.start.metrics?.system || {};
      const final = block.final?.metrics?.system || {};
      return `
      <div class="experiment-holdout">
        <p class="hx-holdout-head"><strong>${title}</strong><span class="hint">${note} · ${esc(block.n)} images</span></p>
        <dl class="hx-holdout-grid">
          <div><dt>System macro F1</dt><dd>${flowHtml(fmtPct(start.macro_f1), fmtPct(final.macro_f1))} ${deltaChip(start.macro_f1, final.macro_f1)}</dd></div>
          <div><dt>Accuracy</dt><dd>${flowHtml(fmtPct(start.accuracy), fmtPct(final.accuracy))} ${deltaChip(start.accuracy, final.accuracy)}</dd></div>
          <div><dt>Policy</dt><dd>${flowHtml(esc(block.start.version), esc(block.final?.version))}</dd></div>
        </dl>
      </div>`;
    };
    blocks.push(readout(state.current?.holdout, 'Locked benchmark (test)', 'untouched by the loop'));
    blocks.push(readout(state.current?.benchmark,
      'Cross-run benchmark (test)', 'scored at the start and the end of the run'));
    host.innerHTML = blocks.filter(Boolean).join('');
  }

  // ---- confusion grid: final policy on this run's test partition ------------

  const pendingSummaries = new Map();
  function fetchRunWebSummary(runId) {
    if (!pendingSummaries.has(runId)) {
      pendingSummaries.set(runId, readSummary(runId).finally(() => pendingSummaries.delete(runId)));
    }
    return pendingSummaries.get(runId);
  }

  async function readSummary(runId) {
    if (!runId) return null;
    if (runId in state.runSummaryCache) return state.runSummaryCache[runId];
    try {
      const url = `/data/runs/${encodeURIComponent(runId)}/web/summary.json`;
      const response = await fetch(window.cacheBust ? window.cacheBust(url) : url);
      if (!response.ok) return null; // transient/absent: retry next poll, never cache
      const payload = await response.json();
      state.runSummaryCache[runId] = payload; // cache successes only
      return payload;
    } catch (err) {
      return null;
    }
  }

  function isEnsembleLabeler(labeler) {
    if (typeof window.rushIsEnsembleRow === 'function' && window.rushIsEnsembleRow(labeler)) return true;
    return String(labeler?.labeler_id || '').toLowerCase() === 'majority_vote';
  }

  async function renderConfusion() {
    const host = $('#experimentConfusion');
    if (!host) return;
    // An empty section hides, rather than say there is nothing to show (2026-12-20).
    const section = host.closest('.hx-block');
    const show = (yes) => { if (section) section.hidden = !yes; };
    // Token first: every invocation (including early-return clears)
    // invalidates in-flight renders so a slow fetch can't repaint the host.
    const token = ++state.confusionToken;
    const exp = state.current;
    const cycles = (exp?.cycles || []);
    if (!exp || !cycles.length) { host.innerHTML = ''; show(false); return; }
    // The final measured test eval: the last accepted candidate's run (its
    // metrics ARE the final policy's), else the k=0 baseline eval.
    const lastAccepted = [...cycles].reverse().find((c) => c.status === 'accepted' && c.candidate_run_id);
    const runId = lastAccepted?.candidate_run_id || cycles.find((c) => c.k === 0)?.test_run_id;
    if (!runId) { host.innerHTML = ''; show(false); return; }
    const summary = await fetchRunWebSummary(runId);
    if (token !== state.confusionToken) return; // superseded by a newer render
    const labelers = Array.isArray(summary?.labelers) ? summary.labelers : [];
    const withCM = labelers.filter((l) => l?.metrics?.confusion_matrix);
    const labeler = withCM.find(isEnsembleLabeler) || withCM[0];
    if (!labeler) {
      host.innerHTML = '';
      show(false);
      return;
    }
    show(true);
    const m = labeler.metrics;
    const cm = m.confusion_matrix;
    const perClass = m.per_class || {};
    const classes = Object.keys(cm).sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true }));
    let maxOff = 0; let totalOff = 0; let total = 0;
    const pairs = [];
    classes.forEach((t) => classes.forEach((p) => {
      const v = cm[t]?.[p] || 0;
      total += v;
      if (t !== p) {
        maxOff = Math.max(maxOff, v); totalOff += v;
        if (v > 0) pairs.push([t, p, v]);
      }
    }));
    pairs.sort((a, b) => b[2] - a[2]);
    // One hue for the confusions, deeper where there are more of them. The
    // colour is a token mix set in history.css from --cm; correct counts on the
    // diagonal get the quiet "good" fill.
    const cellHtml = (t, p) => {
      const v = cm[t]?.[p] || 0;
      let cls = 'cm-cell';
      let style = '';
      if (v > 0 && t === p) cls += ' cm-correct';
      else if (v > 0) {
        // Two bands so the count keeps AA contrast in both themes: text colour
        // on the pale band, panel colour on the deep band.
        const share = maxOff ? v / maxOff : 0.5;
        const strong = share > 0.5;
        const mix = strong ? 0.78 + 0.22 * ((share - 0.5) / 0.5) : 0.2 + 0.3 * (share / 0.5);
        cls += ` cm-confusion${strong ? ' cm-strong' : ''}`;
        style = ` style="--cm:${mix.toFixed(2)}"`;
      } else if (t === p) cls += ' cm-diagonal';
      return `<td class="${cls}"${style} title="${esc(`truth ${t} → predicted ${p}: ${v}`)}">${v || '<span class="hx-sr">0</span>'}</td>`;
    };
    const perClassCell = (c, field, digits = 2) => {
      const v = perClass[c]?.[field];
      return `<td class="cm-f1" title="${esc(`class ${c} ${field}`)}">${(v === null || v === undefined) ? '—' : Number(v).toFixed(digits)}</td>`;
    };
    const headCols = classes.map((c) => `<th class="cm-head" scope="col">${esc(c)}</th>`).join('');
    const rows = classes.map((t) => `
      <tr>
        <th class="cm-head cm-row-head" scope="row">${esc(t)}</th>
        ${classes.map((p) => cellHtml(t, p)).join('')}
        ${perClassCell(t, 'f1')}${perClassCell(t, 'recall')}${perClassCell(t, 'fpr', 3)}
      </tr>`).join('');
    const overall = [
      ['Accuracy', m.accuracy], ['Macro F1', m.macro_f1],
      ['Precision', m.macro_precision], ['Recall', m.macro_recall],
      ['FPR', m.macro_fpr], ['FNR', m.macro_fnr]
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${fmtPct(v, k === 'FPR' || k === 'FNR' ? 2 : 1)}</dd></div>`).join('');
    const worst = pairs.slice(0, 5).map(([t, p, v]) => `<li style="--cm-share:${(v / maxOff).toFixed(2)}">
        <span><b>${esc(t)}</b> read as <b>${esc(p)}</b></span><strong>${v}</strong><i aria-hidden="true"></i></li>`).join('');
    const card = `
      <div class="cm-card ui-card">
        <div class="cm-header">
          <h3>${esc(isEnsembleLabeler(labeler) ? 'System (majority vote)' : labeler.labeler_id)} under ${esc(exp.current_version)}
            <span class="ui-chip ${totalOff ? 'ui-chip--risk' : 'ui-chip--good'}">${esc(String(totalOff))} / ${esc(String(total))} confusions</span></h3>
          <p class="cm-sub">From ${lastAccepted ? `the accepted k=${lastAccepted.k} candidate eval` : 'the k=0 baseline eval'}
          <code>${esc(runId)}</code>. Rows are the SME truth, columns the predicted label.</p>
          <dl class="cm-overall">${overall}</dl>
        </div>
        <div class="cm-body">
          <div class="cm-scroll" tabindex="0" role="region" aria-label="Confusion matrix">
            <table class="cm-table">
              <thead><tr><th class="cm-corner"><span class="cm-corner-pred">predicted</span><span class="cm-corner-truth">truth</span></th>${headCols}<th class="cm-head cm-f1-head" scope="col">F1</th><th class="cm-head cm-f1-head" scope="col">Recall</th><th class="cm-head cm-f1-head" scope="col">FPR</th></tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
          <div class="cm-side">
            ${worst ? `<p class="ui-kicker">Most frequent confusions</p><ol class="cm-worst">${worst}</ol>` : '<p class="hint">No confusions on this evaluation.</p>'}
            <p class="cm-legend"><span class="cm-legend-item"><i class="cm-swatch cm-swatch--correct"></i>correct</span>
              ${maxOff ? `<span class="cm-legend-item"><i class="cm-swatch cm-swatch--ramp"></i>1 to ${esc(String(maxOff))} confusions</span>` : ''}</p>
          </div>
        </div>
      </div>`;
    host.innerHTML = exp.area === 'MNIST_Digits'
      ? `<details><summary>Final policy · detailed scores by digit</summary>${card}</details>`
      : card;
  }

  // ---- node changes vs k=0: per-node diff + image evidence ------------------

  function lineDiff(beforeText, afterText) {
    // LCS line diff — policy nodes are ~60 lines, O(n·m) is nothing.
    const a = String(beforeText ?? '').split('\n');
    const b = String(afterText ?? '').split('\n');
    const n = a.length; const m = b.length;
    const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
    for (let i = n - 1; i >= 0; i -= 1) {
      for (let j = m - 1; j >= 0; j -= 1) {
        dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    const ops = [];
    let i = 0; let j = 0;
    while (i < n && j < m) {
      if (a[i] === b[j]) { ops.push([' ', a[i]]); i += 1; j += 1; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) { ops.push(['-', a[i]]); i += 1; }
      else { ops.push(['+', b[j]]); j += 1; }
    }
    while (i < n) { ops.push(['-', a[i]]); i += 1; }
    while (j < m) { ops.push(['+', b[j]]); j += 1; }
    return ops;
  }

  function renderCompactDiff(ops, context = 2) {
    const keep = new Array(ops.length).fill(false);
    ops.forEach((op, idx) => {
      if (op[0] === ' ') return;
      for (let d = -context; d <= context; d += 1) {
        const t = idx + d;
        if (t >= 0 && t < ops.length) keep[t] = true;
      }
    });
    const out = [];
    let skipping = false;
    ops.forEach((op, idx) => {
      if (!keep[idx]) {
        if (!skipping) { out.push(['~', '⋯ unchanged ⋯']); skipping = true; }
        return;
      }
      skipping = false;
      out.push(op);
    });
    return out.map(([tag, line]) => diffLine(tag, line)).join('');
  }

  async function fetchVersionBundle(version) {
    const area = activeArea();
    const key = `${area}/${version}`;
    if (state.bundleCache[key]) return state.bundleCache[key];
    // Cache SUCCESSES only: a transient failure must not pin an empty/bogus
    // bundle (and thus a wrong diff) for the rest of the session.
    try {
      const graph = await window.rushApiGetJson(
        `/api/policy/graph?area=${encodeURIComponent(area)}&version=${encodeURIComponent(version)}`
      );
      const ids = (graph?.nodes || []).map((node) => node.id).filter(Boolean);
      const texts = {};
      let failed = false;
      await Promise.all(ids.map(async (id) => {
        try {
          const url = `/policy-graph/${encodeURIComponent(area)}/${encodeURIComponent(version)}/${encodeURIComponent(id)}.md`;
          const response = await fetch(window.cacheBust ? window.cacheBust(url) : url);
          if (response.ok) texts[id] = await response.text();
          else if (response.status === 404) texts[id] = null; // genuinely absent
          else failed = true;
        } catch (err) {
          failed = true;
        }
      }));
      const bundle = { ids, texts };
      if (!failed) state.bundleCache[key] = bundle;
      return bundle;
    } catch (err) {
      return { ids: [], texts: {} };
    }
  }

  function anchorStatsByTruth(cycles) {
    // Evidence pressure per class node across this run's anchors: how many
    // anchors carried each SME truth, and what it was most misread as.
    const stats = {};
    cycles.forEach((c) => (c.anchors || []).forEach((anchor) => {
      const truth = String(anchor.sme_truth ?? '');
      if (!truth) return;
      const entry = stats[truth] = stats[truth] || { count: 0, confusion: {} };
      entry.count += 1;
      (anchor.votes || []).forEach((vote) => {
        const label = String(vote.label ?? '');
        if (label && label !== truth && label !== 'abstain') {
          entry.confusion[label] = (entry.confusion[label] || 0) + 1;
        }
      });
    }));
    return stats;
  }

  function topConfusion(confusion) {
    const entries = Object.entries(confusion || {}).sort((a, b) => b[1] - a[1]);
    return entries.length ? entries[0] : null;
  }

  // Node health: the per-cycle policy_blame tables (wrong/right citation
  // counts per node) aggregated across the run — decision quality AT THE
  // NODE level, guiding when to split, remove, or just clarify a node.
  const HINT_CHIP = {
    remove_or_narrow: 'experiment-chip--failed',
    split_or_tighten: 'experiment-chip--neutral',
    clarify: 'experiment-chip--accepted',
  };
  const HINT_TIP = {
    remove_or_narrow: 'cited mostly in error — the clause misleads: narrow or remove it',
    split_or_tighten: 'mixed at volume — the node conflates two patterns: split it into sub-nodes',
    clarify: 'mostly right, occasional misleads — clarify wording or examples',
  };

  function nodeBlameStats(cycles) {
    const agg = {};
    cycles.forEach((c) => (c.policy_blame || []).forEach((row) => {
      if (!row?.node) return;
      const entry = agg[row.node] = agg[row.node] || { wrong: 0, right: 0, models: new Set() };
      entry.wrong += row.n_wrong_votes || 0;
      entry.right += row.n_right_votes || 0;
      (row.models_wrong || []).forEach((m) => entry.models.add(m));
    }));
    const out = {};
    Object.entries(agg).forEach(([node, entry]) => {
      const total = entry.wrong + entry.right;
      const share = total ? entry.wrong / total : 0;
      const hint = share >= 0.6 ? 'remove_or_narrow'
        : (share >= 0.3 && entry.wrong >= 3 ? 'split_or_tighten' : 'clarify');
      out[node] = { wrong: entry.wrong, right: entry.right, share, hint,
                    models: entry.models.size };
    });
    return out;
  }

  function nodeHealthChip(id, health) {
    if (!health) return '';
    const pct = `${Math.round(health.share * 100)}%`;
    return `<span class="experiment-chip ${HINT_CHIP[health.hint] || 'experiment-chip--neutral'}"
      title="Node health across this run's training batches: cited by WRONG votes ${health.wrong}× vs right ${health.right}× (${pct} wrong · ${health.models} judge${health.models === 1 ? '' : 's'} misled). ${esc(HINT_TIP[health.hint] || '')}">${esc(health.hint)} · ${health.wrong}✗/${health.right}✓</span>`;
  }

  function publishNodeHealth(healthByNode) {
    const out = {};
    Object.entries(healthByNode).forEach(([id, h]) => {
      if (!h.wrong) return;
      out[id] = {
        ...h,
        label: `${h.wrong}✗/${h.right}✓ citations (${Math.round(h.share * 100)}% wrong) · ${h.hint}`,
        tip: `Across this run's training batches: cited by WRONG votes ${h.wrong}× vs right ${h.right}× — ${h.models} judge${h.models === 1 ? '' : 's'} misled. ${HINT_TIP[h.hint] || ''}`,
      };
    });
    window.rushNodeHealth = out;
  }

  async function renderPolicyChanges() {
    const host = $('#experimentPolicyChanges');
    if (!host) return;
    // Token first: even early-return clears must invalidate an in-flight
    // render, or a slow diff for the previous run repaints the cleared host.
    const token = ++state.policyChangesToken;
    const exp = state.current;
    const cycles = (exp?.cycles || []).filter((c) => typeof c.k === 'number');
    if (!exp || !cycles.length) {
      window.rushNodeHealth = {};
      host.innerHTML = '';
      return;
    }
    const shownVersion = versionInForceAfter(cycles, state.kgCycleK ?? cycles[cycles.length - 1].k);
    const baseVersion = exp.base_version || 'v0.1';

    const stats = anchorStatsByTruth(cycles);
    const said = window.rushStudyFormat?.label || String;
    const statChips = Object.entries(stats)
      .sort((a, b) => b[1].count - a[1].count)
      .map(([truth, s]) => {
        const top = topConfusion(s.confusion);
        return `<span class="experiment-node-stat" title="${esc(`Images whose right answer is ${said(truth)}, chosen for the drafts because a judge misread them`)}">
          <i>right answer</i><strong>${esc(said(truth))}</strong><span>${s.count} image${s.count === 1 ? '' : 's'} misread</span>${top ? `<span>mostly as <strong>${esc(said(top[0]))}</strong> (${top[1]})</span>` : ''}</span>`;
      }).join('');
    const healthByNode = nodeBlameStats(cycles);
    publishNodeHealth(healthByNode);
    // A run can keep pairs of labels and no rule. Then the mistakes belong to drafts that it dropped. The end of the
    // run decides, so the heading stays the same at every iteration.
    const end = policyParts(versionInForceAfter(cycles, cycles[cycles.length - 1].k), exp), noRule = Boolean(end.pairs && !end.rules);
    const title = $('#labHistoryTitle');
    if (title) title.textContent = end.pairs ? 'What it kept' : 'The rules it kept';
    const statsBlock = statChips
      ? `<div class="experiment-node-stats" role="group" aria-label="Mistakes by label"><span class="ui-kicker">${noRule ? 'The mistakes behind the rules it dropped' : 'The mistakes it learned from'}</span>${statChips}</div>`
      : '';

    if (shownVersion === baseVersion) {
      const later = cycles.find(c => c.k > 0 && c.status === 'accepted' && c.new_version);
      host.innerHTML = `${statsBlock}<div class="ui-empty hx-empty hx-empty--inline">
        <strong>${exp.base_version === 'v0.0' ? 'Only the simple question' : 'Only the rules it started with'}</strong>
        <p>${later ? `The first change was kept in iteration ${esc(later.k)}.` : 'No change was kept. Each attempt is shown above.'}</p></div>`;
      return;
    }
    host.innerHTML = `${statsBlock}<p class="hint hx-loading"><i class="ui-skeleton"></i>Reading the rules…</p>`;
    const [baseBundle, currentBundle] = await Promise.all([
      fetchVersionBundle(baseVersion), fetchVersionBundle(shownVersion)
    ]);
    if (token !== state.policyChangesToken) return; // superseded by a newer render

    const allIds = Array.from(new Set([...(baseBundle.ids || []), ...(currentBundle.ids || [])])).sort();
    const versionK = new Map();
    cycles.forEach((c) => { if (c.status === 'accepted' && c.new_version) versionK.set(c.new_version, c.k); });
    const shownK = versionK.get(shownVersion) ?? Infinity;

    const cards = [];
    allIds.forEach((id) => {
      const before = baseBundle.texts?.[id];
      const after = currentBundle.texts?.[id];
      if (before === after) return;
      const change = before === null || before === undefined
        ? 'added' : (after === null || after === undefined ? 'removed' : 'modified');
      // Which cycles touched this node file, up to the shown version.
      const touched = cycles.filter((c) => c.k >= 1 && c.k <= shownK
        && (c.edit_summary || []).some((e) => e.path === `${id}.md`));
      const acceptedTouches = touched.filter((c) => c.status === 'accepted');
      const cycleChips = touched.map((c) => {
        const accepted = c.status === 'accepted';
        return `<span class="experiment-chip ${accepted ? 'experiment-chip--accepted' : 'experiment-chip--neutral'}"
          >Iteration ${esc(c.k)} · ${accepted ? 'kept' : droppedProposal(c) ? 'not kept' : esc(String(c.status).replace(/_/g, ' '))}</span>`;
      }).join(' ');
      const evidence = acceptedTouches.flatMap((c) => ofIteration(c, c.anchors)).slice(0, 6);
      const ops = change === 'modified'
        ? lineDiff(before, after)
        : lineDiff(change === 'added' ? '' : before, change === 'added' ? after : '');
      // A brand-new (or removed) file diffs against one empty line: leave it out.
      const lines = change === 'modified' ? ops : ops.filter(([tag, line]) => !(tag === (change === 'added' ? '-' : '+') && line === ''));
      const added = lines.filter(([tag]) => tag === '+').length;
      const removed = lines.filter(([tag]) => tag === '-').length;
      // The rule in its own words comes first. How its file changed and the images behind it are a click away.
      const { title, words } = ruleText(after ?? before, change === 'modified' ? before : null);
      cards.push(`
        <div class="experiment-node-card">
          <div class="experiment-node-card-head">
            <strong>${esc(window.rushStudyFormat?.titled(title) || title || id)}</strong>
            ${changeChip(change)}
            ${nodeHealthChip(id, healthByNode[id])}
            ${cycleChips ? `<span class="experiment-node-cycle-chips">${cycleChips}</span>` : ''}
          </div>
          ${words ? `<p class="experiment-node-rule">${esc(words)}</p>` : ''}
          <details class="experiment-node-more">
            <summary>${evidence.length ? 'The images behind it, and its file' : 'How its file changed'}</summary>
            <div class="experiment-node-card-body">
              ${diffBlock(`<span>${change === 'added' ? 'New file' : change === 'removed' ? 'Removed file' : 'Changed since the start'}</span><code>${esc(id)}.md</code>${diffStat(added, removed)}`,
                renderCompactDiff(lines), `How ${id}.md changed`)}
              ${evidence.length ? `<div class="hx-node-evidence">
                <h4>Images a judge got wrong before this rule</h4>
                ${renderAnchorCards(evidence)}
              </div>` : ''}
            </div>
          </details>
        </div>`);
    });
    host.innerHTML = statsBlock + (cards.length
      ? cards.join('')
      : '<p class="hint">No rule changed.</p>');
    host.querySelectorAll('.experiment-node-more').forEach((more) => more.addEventListener('toggle', fitDiffHeights));
  }

  // A rule file's title and its sentences, or only the new ones where an earlier text is given.
  function ruleText(text, before) {
    const lines = (t) => String(t || '').replace(/^---\n[\s\S]*?\n---\n/, '').split('\n').map((l) => l.replace(/^[-*]\s+/, '').trim()).filter((l) => l && !l.startsWith('#'));
    const old = new Set(lines(before));
    const words = lines(text).filter((l) => !old.has(l)).slice(0, 4).join(' ');
    return { title: /^title:\s*["']?(.+?)["']?\s*$/m.exec(text || '')?.[1] || '', words };
  }

  // A node's diff scrolls inside a capped box. When it sits beside a taller
  // column of image evidence, let it use that height instead of leaving a gap.
  function fitDiffHeights() {
    document.querySelectorAll('#experimentPolicyChanges .experiment-node-card-body').forEach((body) => {
      const pre = body.querySelector('.experiment-diff-pre');
      const block = body.querySelector('.experiment-diff-block');
      const evidence = body.querySelector('.hx-node-evidence');
      if (!pre || !block || !evidence) return;
      pre.style.maxHeight = '';
      const sideBySide = Math.abs(block.getBoundingClientRect().top - evidence.getBoundingClientRect().top) < 4;
      if (!sideBySide || pre.scrollHeight <= pre.clientHeight + 1) return;
      const room = evidence.offsetHeight - (block.offsetHeight - pre.offsetHeight);
      if (room > pre.offsetHeight + 8) pre.style.maxHeight = `${Math.min(Math.round(room), 760)}px`;
    });
  }

  // ---- init -----------------------------------------------------------------

  // Demo-aware form defaults, sized from the area's REAL manifest via
  // /api/area-stats. The static HTML defaults fit MNIST (dev_golden ~2k);
  // the GenAI pool is far smaller (40 on portable clones, 100+ where the
  // source tree exists), so validation and training scale to the development pool.
  // The benchmark stays closed regardless of the available splits.
  async function applyDemoFormDefaults() {
    const genai = activeDemoId() === 'genai';
    const testN = $('#experimentTestN');
    const batchN = $('#experimentBatchN');
    // Static fallback (portable GenAI pool = 40) so the form is sane even if
    // the stats endpoint is unreachable.
    if (genai) {
      if (testN) testN.value = '20';
      if (batchN) batchN.value = '10';
    }
    let stats = null;
    try {
      stats = await window.rushApiGetJson(`/api/area-stats?demo=${encodeURIComponent(activeDemoId())}`);
    } catch (err) { /* fall back to the static defaults above */ }
    if (!stats || activeDemoId() !== (genai ? 'genai' : 'mnist')) return;
    if (Number.isInteger(stats.next_run_number)) {
      numberByArea.set(activeArea(), stats.next_run_number);
      renderPanelSummary();
    }
    setStudySchedules(stats.study_schedules);
    // A slow stats response or a split refresh must leave manual choices intact.
    if (['recall_fpr', 'macro_f1'].includes(stats.default_gate_objective)) {
      gateDefaults.objective = stats.default_gate_objective;
    }
    for (const rate of ['recall', 'fpr']) {
      const value = stats['default_gate_' + rate + '_tol'];
      if (Number.isFinite(value) && value >= 0 && value <= 1) gateDefaults[rate] = String(+(value * 100).toFixed(10));
    }
    if (!gateEdited) fillGateMetrics();
    const pool = Number(stats?.splits?.dev_golden) || 0;
    if (testN) testN.dataset.developmentPool = String(pool);
    if (genai && pool > 0) {
      // Half the pool tests, the rest is the train pool; clamp to the
      // MNIST-sized defaults so a big future pool converges to parity.
      if (testN) testN.value = String(Math.max(10, Math.min(200, Math.floor(pool / 2))));
      if (batchN) batchN.value = String(Math.max(2, Math.min(20, Math.floor(pool / 4))));
    }
    renderRequestCounts();
    renderSplitsRow(stats, genai);
  }

  // ---- GenAI split minting (the seed IS the cross-machine contract) ----------

  function renderSplitsRow(stats, genai) {
    const row = $('#genaiSplitsRow');
    if (!row) return;
    row.hidden = !genai;
    if (!genai || !stats) return;
    const s = stats.splits || {};
    const statusEl = $('#genaiSplitsStatus');
    const usingPortable = String(stats.manifest || '').endsWith('portable.jsonl');
    if (statusEl && !state.mintPollTimer) {
      statusEl.textContent = usingPortable
        ? `portable fixture in use (development ${s.dev_golden ?? 0} · locked benchmark ${s.holdout ?? 0}) — mint to switch to the full source tree`
        : `current: development ${s.dev_golden ?? 0} · locked benchmark ${s.holdout ?? 0} · cross-run benchmark ${s.validation ?? 0}${stats.sampling_seed != null ? ` · seed ${stats.sampling_seed}` : ''}`;
    }
    const seedInput = $('#genaiSplitSeed');
    if (seedInput && stats.sampling_seed != null && !state.splitSeedTouched) {
      seedInput.value = String(stats.sampling_seed);
    }
    if (stats.mint_running) beginMintPoll();
  }

  function beginMintPoll() {
    if (state.mintPollTimer) return;
    const statusEl = $('#genaiSplitsStatus');
    const button = $('#genaiSplitsMint');
    if (button) button.disabled = true;
    let ticks = 0;
    state.mintPollTimer = window.setInterval(async () => {
      ticks += 1;
      if (statusEl) statusEl.textContent = `minting splits — hashing the source tree… (${ticks * 4}s)`;
      let stats = null;
      try {
        stats = await window.rushApiGetJson(`/api/area-stats?demo=${encodeURIComponent(activeDemoId())}`);
      } catch (err) { return; }
      if (!stats.mint_running || ticks > 150) {
        window.clearInterval(state.mintPollTimer);
        state.mintPollTimer = null;
        if (button) button.disabled = false;
        if (statusEl) statusEl.textContent = 'splits minted ✓ — form defaults refreshed';
        // Refresh the sample sizes and split description.
        applyDemoFormDefaults();
      }
    }, 4000);
  }

  async function mintSplits() {
    const statusEl = $('#genaiSplitsStatus');
    const payload = {
      seed: Number($('#genaiSplitSeed')?.value || 20260510),
      n_dev: Number($('#genaiSplitDev')?.value || 2000),
      n_holdout: Number($('#genaiSplitHoldout')?.value || 1000),
      n_validation: Number($('#genaiSplitValidation')?.value ?? 200),
    };
    const warning = 'Re-mint the GenAI split manifests?\n\n'
      + `seed ${payload.seed} · development ${payload.n_dev} · locked benchmark ${payload.n_holdout} · cross-run benchmark ${payload.n_validation}\n\n`
      + 'Changing the seed or sizes re-deals which images belong to which split: '
      + 'prior runs’ benchmark numbers stop being same-images-comparable with new runs, '
      + 'and other machines must mint with the SAME seed + sizes to stay aligned.';
    if (!window.confirm(warning)) return;
    try {
      await window.rushApiPostJson('/api/genai/splits/mint', payload);
      if (statusEl) statusEl.textContent = 'minting splits — hashing the source tree…';
      beginMintPoll();
    } catch (err) {
      if (statusEl) statusEl.textContent = `Mint failed: ${err?.message || err}`;
    }
  }

  function init() {
    if (!$('#experiment')) return;
    syncGateControls();
    $('#judgePromptVersion').addEventListener('change', () => {
      $('#experimentAllowSpend').checked = false;
      judgeTemplate(selectedPanelModels());
    });
    $('#experiment .experiment-config').addEventListener('input', event => {
      if (!event.target.closest('#run-launch')) $('#experimentAllowSpend').checked=false;
    });
    $('#experimentStudyBatch').addEventListener('change', () => {
      $('#experimentAllowSpend').checked = false;
      syncStudyControls();
    });
    $('#customStudyBatch').addEventListener('change', () => {
      $('#experimentAllowSpend').checked=false;
      syncStudyControls();
    });
    $('#experimentTestN').addEventListener('input', renderRequestCounts);
    $('#judgeBatches').addEventListener('change', () => {
      $('#experimentAllowSpend').checked = false;
      renderRequestCounts();
    });
    $('#gateControls').addEventListener('input', () => { gateEdited = true; });
    $('#gateControls').addEventListener('change', () => {
      gateEdited = true;
      syncGateControls();
    });
    $('#resetGate').addEventListener('click', () => {
      gateEdited = false;
      $('#experimentGateModel').value = 'metric_only';
      $('#experimentGatePersona').value = 'lenient';
      $('#experimentTestResample').checked = false;
      $('#gateReaskOriginalGroups').checked = false;
      fillGateMetrics();
      $('#experimentAllowSpend').checked = false;
      describeRoles();
    });
    applyDemoFormDefaults();
    const sampleDetails = $('#sampleSettings');
    const sampleRow = $('#genaiSplitsRow');
    const showSplits = () => { sampleDetails.hidden = sampleRow.hidden; };
    new MutationObserver(showSplits).observe(sampleRow, {attributes:true, attributeFilter:['hidden']});
    showSplits();
    for (const button of document.querySelectorAll('[data-panel]')) {
      button.addEventListener('click', () => setPanel(button.dataset.panel));
    }
    for (const selector of ['#experimentDrafterModel', '#experimentGateModel']) {
      $(selector).addEventListener('change', describeRoles);
    }
    $('#judgeFilter')?.addEventListener('change',renderPanelSummary);
    $('#editJudges')?.addEventListener('click', () => {
      const filter = $('#judgeFilter');
      filter.value = filter.value === 'selected' ? 'all' : 'selected';
      renderPanelSummary();
    });
    if ('ResizeObserver' in window) {
      let lastWidth = 0;
      new ResizeObserver(([entry]) => {
        const width = entry.contentRect.width;
        if (width > 0 && width !== lastWidth) {
          lastWidth = width;
          renderChart();
          fitDiffHeights();
        }
      }).observe($('#experimentChart'));
    }
    // The curve draws in when it first scrolls into view (see renderChart).
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(([entry]) => {
        state.chartInView = entry.isIntersecting;
        if (!entry.isIntersecting || !state.chartAwait) return;
        state.chartAwait = false;
        state.chartDrawnAt = performance.now();
        if (!reducedMotion()) $('#experimentChart .lc-svg')?.classList.add('lc-draw');
      }, { threshold: 0.3 }).observe($('#experimentChart'));
    }
    $('#experimentSummary').addEventListener('click', (event) => {
      if (!event.target.closest?.('[data-hx-configure]')) return;
      const card = $('#experiment .experiment-config');
      card?.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'start' });
      const first = $('#studySchedule').hidden ? card?.querySelector('[data-panel]:enabled') : $('#experimentStudyBatch');
      first?.focus({ preventScroll: true });
    });
    const picker = $('#runTriggerModels');
    if (picker) new MutationObserver(renderPanelSummary).observe(picker, {childList:true});
    const metricSelect = $('#experimentMetric');
    metricSelect.innerHTML = METRICS.map(([key, label]) => `<option value="${key}">${esc(label)}</option>`).join('');
    metricSelect.addEventListener('change', renderChart);
    $('#experimentWhy')?.addEventListener('click', (event) => {
      const hit = event.target instanceof Element ? event.target.closest('[data-why-k]') : null;
      if (!hit) return;
      const k = Number(hit.dataset.whyK);
      selectPolicyCycle(k);
      pickCycleRow(k);
    });
    document.querySelectorAll('#experiment [data-lc-view]').forEach((button) => button.addEventListener('click', () => {
      state.lcView = button.dataset.lcView;
      renderChart();
    }));
    // The Audit's picks (a cycle chosen in the Prompt lab) redraw the ring on this plot too.
    const tradeVisible = () => state.trade && !$('#experimentTrade')?.hidden;
    window.addEventListener('rush-audit-refresh', () => { if (tradeVisible()) state.trade.draw(); });
    window.addEventListener('rush-audit-ready', () => { if (state.current) renderChart(); });
    if ('ResizeObserver' in window && $('#experimentTrade')) {
      new ResizeObserver(() => { if (tradeVisible()) state.trade.draw(); }).observe($('#experimentTrade'));
    }
    $('#experimentXAxis')?.addEventListener('change', renderChart);
    $('#experimentShowTrain')?.addEventListener('change', renderChart);
    $('#experimentSelect').addEventListener('change', (event) => {
      state.followRun = true;
      state.expandedCycles.clear();
      state.ledgerPanes.clear();
      setRunBusy(true);
      state.kgManual = false;
      state.kgCycleK = null;
      state.followedVersion = null;
      state.renderSigs = {};
      state.jobToken = null;  // the live card re-discovers the job for the newly selected run
      loadDetail(event.target.value);
    });
    $('#policyGraphVersion')?.addEventListener('change', event => {
      if (event.bubbles) state.followRun = false;
    });
    $('#experimentRefresh').addEventListener('click', () => {
      state.renderSigs = {};
      loadList();
    });
    $('#experimentStart').addEventListener('click', startExperiment);
    // Gemini drafters are text-only: their transport would silently drop
    // anchor images, so the server rejects the combination — lock the Input
    // select client-side instead of letting the launch 400.
    {
      $('#experimentStrategy').value = 'majority_first';
      $('#experimentMaxAnchors').max = '10';
      $('#experimentMaxAlignedAnchors').max = '5';
      $('#experimentMaxAlignedAnchors').min = '1';
    }
    const syncDrafterInputForModel = () => {
      const drafter = $('#experimentDrafterModel')?.value || '';
      const contextSelect = $('#experimentDrafterContext');
      const imagesOpt = contextSelect?.querySelector('option[value="text_and_images"]');
      const isGemini = drafter.startsWith('google/');
      if (imagesOpt) {
        imagesOpt.disabled = isGemini;
        imagesOpt.title = isGemini
          ? 'Not available for gemini drafters (anchor images are not wired for the gemini transport)'
          : '';
      }
      if (isGemini && contextSelect && contextSelect.value === 'text_and_images') {
        contextSelect.value = 'text_only';
      } else if (!isGemini && contextSelect && state.drafterInputChoice) {
        // Back from a Gemini drafter: restore what the SME last picked (images by default).
        contextSelect.value = state.drafterInputChoice;
      }
      syncDraftingScope();
      describeRoles();
    };
    $('#experimentEditMode').addEventListener('change', syncDraftingScope);
    $('#experimentDrafterImages').addEventListener('change', syncDraftingScope);
    state.drafterInputChoice = $('#experimentDrafterContext')?.value || 'text_and_images';
    $('#experimentDrafterContext')?.addEventListener('change', (event) => { state.drafterInputChoice = event.target.value; syncDraftingScope(); describeRoles(); });
    $('#experimentDrafterModel')?.addEventListener('change', syncDrafterInputForModel);
    syncDrafterInputForModel();
    $('#genaiSplitsMint')?.addEventListener('click', mintSplits);
    // A user-edited seed must survive the row's poll refreshes.
    $('#genaiSplitSeed')?.addEventListener('input', () => { state.splitSeedTouched = true; });
    // Delegated: the live card rebuilds every poll, the listener must not.
    $('#experimentLiveCard')?.addEventListener('click', (event) => {
      if (event.target?.closest?.('[data-cancel-run]')) cancelCurrentRun();
    });
    document.addEventListener('change', (event) => {
      if (event.target?.matches('.model-select-input, #experimentDrafterModel, #gateControls :is(select, input), #experimentTestResample, #experimentStudyBatch')) {
        $('#experimentAllowSpend').checked = false;
        renderPanelSummary();
      }
    });
    window.addEventListener('rush-api-catalog', () => { renderPanelSummary(); loadList(); });
    renderPanelSummary();
    loadList();
  }

  const originCache = new Map();
  async function versionOrigin(version) {
    // Runs with zero accepted edits never created a version, even if
    // their final version matches. Avoid loading their full audit records.
    const runs = state.list.filter(e => e.accepted > 0 || (e.accepted == null && e.current_version === version));
    const madeBy = (exp) => (exp?.cycles || []).find((c) => c.status === 'accepted' && c.new_version === version);
    const cur = state.current && state.current.area === activeArea() ? state.current : null;
    if (madeBy(cur)) return { exp: cur, cycle: madeBy(cur) };
    for (const e of runs) {
      const id = e.experiment_id;
      if (cur?.experiment_id === id) continue;
      const key = `${id}/${e.accepted}/${e.current_version}`;
      if (!originCache.has(key)) {
        originCache.set(key, window.rushApiGetJson(`/api/experiments/${encodeURIComponent(id)}`));
      }
      try {
        const exp = await originCache.get(key);
        const cycle = madeBy(exp);
        if (cycle && exp.area === activeArea()) return { exp, cycle };
      } catch { originCache.delete(key); }
    }
    return null;
  }
  let originToken = 0;
  async function renderGraphOrigin() {
    const host = $('#policyGraphOrigin');
    const version = $('#policyGraphVersion')?.value;
    if (!host) return;
    const token = ++originToken;
    if (!version || !state.list.length) { host.hidden = true; return; }
    // This picker spans every recorded version. The selected run and the
    // run that created the displayed graph can be different.
    host.hidden = true;
    const found = await versionOrigin(version);
    if (token !== originToken || version !== $('#policyGraphVersion')?.value) return;
    const start = found?.exp.base_version || version;
    const from = start === 'v0.0' ? 'the simple question alone' : 'rules from an AI draft';
    const day = found && runDate(found.exp);
    const name = window.rushPolicyGraph?.versionName(version) || '';
    const html = found
      ? `<span><b>${esc(name)}</b>, kept in iteration ${esc(found.cycle.k)}${found.exp.gate_mode === 'off' ? ' without a check' : ''}. The run began with ${from}${day ? ` on ${esc(longDate(day))}` : ''}.</span>`
      : `<span>${version === 'v0.0' ? 'The question alone, with no rules yet.' : `<b>${esc(name)}</b>.`}</span>`;
    host.innerHTML = html;
    host.hidden = false;
  }
  window.addEventListener('rush-policy-graph-changed', () => { renderGraphOrigin(); });
  window.addEventListener('rush-run-changed', () => { renderGraphOrigin(); });

  window.rushRunAudit = {
    run: () => state.current,
    selectedK: () => state.kgCycleK,
    select: (k) => selectPolicyCycle(k),
    showVersion: (version) => kgShowVersion(version, true),
    policyName,
    policyParts,
    pairsAdded: (c) => pairsAdded(c, state.current?.area),
    startName,
    area: activeArea,
    panelLeftOut,
    leftOutWords,
    likeForLike,
    modelName,
    withEffort,
    versionInForceAfter: (k) => versionInForceAfter(
      (state.current?.cycles || []).filter((c) => typeof c.k === 'number' && c.status !== 'open'), k),
    fetchAnchors,
    fetchRunWebSummary,
    fetchProposalDiffs,
    fetchVersionBundle,
    lineDiff,
    renderCompactDiff,
    renderDiffBlocks,
    renderAnchorCards,
    diffBlock,
    diffStat,
    changeChip,
    statusChip,
    deltaChip,
    flowHtml,
    modelHtml,
    fmtPct,
    fmtUsd,
    icon,
    esc,
    runScorers,
    seriesLook,
    seriesKey,
    seriesName,
    DECIDED_BY
  };

  initViewSwitcher();
  if (typeof window.rushApiOnReady === 'function') {
    window.rushApiOnReady(() => init());
  } else {
    document.addEventListener('DOMContentLoaded', init);
  }
})();

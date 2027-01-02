// Prompt lab: the view that holds the policy the judges read.
//
// Three tabs (#policyMode): the graph, the tree, and Details. The first two are what a visitor comes for,
// so everything else stands behind Details, in a second row of buttons (#labParts):
//   graph    the knowledge graph (policy-graph.js) with the selected run's cycle stepper
//   tree     the decision tree view (tree-view.js): the tree that a run recorded
//   history  the audit trail (audit.js): how each cycle of the selected run changed the policy and
//            why, then what each accepted edit changed (experiment.js). Labelled "Traces".
//   rules    every rule of the graph as a table, with the search (graph-explorer.js)
//   drafter  GenAI writer instructions and aggregate proposal outcomes (drafter.js)
//   prompt   the compiled policy text of one version, and where the policy came from
//   sandbox  the learning sandbox (prompt-lab.js): a tree fitted in the page from synthetic examples
//   runs     beside the example that the lab opens on: the trees and graphs of other runs
//
// The lab has no section of its own. It is the policy block of the Run section, shown when the
// body carries view-lab (lab.css, and the router in experiment.js). That keeps every style and
// script hook the block has as a child of #experiment.
//
// Everything here reads. Nothing starts a run or posts to the API.
(function () {
  'use strict';

  const host = document.getElementById('policyEvolution');
  const modeBar = document.getElementById('policyMode');
  if (!host || !modeBar) return;

  const byId = id => document.getElementById(id);
  const esc = value => String(value ?? '').replace(/[&<>'"]/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[char]));
  const count = value => Number(value).toLocaleString('en-US');
  const glyph = path => `<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`;
  const ICONS = {
    copy: glyph('<rect x="9" y="9" width="10" height="10" rx="2"/><path d="M15 9V7a2 2 0 0 0-2-2H7a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2"/>'),
    down: glyph('<path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19h14"/>'),
    out: glyph('<path d="M8 16 16 8M9.5 8H16v6.5"/>'),
    doc: glyph('<path d="M7 3h7l4 4v14H7z"/><path d="M14 3v4h4M10 12h5M10 16h5"/>')
  };

  const partBar = byId('labParts');
  const details = byId('labDetails');
  if (window.rushLabExample) partBar.querySelector('[data-policy-mode="runs"]').hidden = false;
  const enabledButtons = (bar) => [...bar.querySelectorAll('button:not([hidden])')];
  const MODES = [modeBar, partBar].flatMap(enabledButtons).map(button => button.dataset.policyMode).filter(Boolean);
  const MODE_HASH = { graph: '#lab', rules: '#lab-records', drafter: '#lab-drafter', tree: '#policy-tree', runs: '#lab-runs', sandbox: '#lab-sandbox', history: '#lab-traces', prompt: '#lab-prompt' };
  // #prompt-lab is the address the sandbox had in the prototype it came from. The address of the retired
  // Explore view opens the graph.
  const HASH_MODE = { '#lab-drafter': 'drafter', '#lab-graph': 'graph', '#policy-graph': 'graph', '#lab-explore': 'graph', '#lab-records': 'rules', '#policy-tree': 'tree', '#lab-runs': 'runs', '#lab-sandbox': 'sandbox', '#prompt-lab': 'sandbox', '#lab-traces': 'history', '#lab-history': 'history', '#lab-audit': 'history', '#lab-prompt': 'prompt' };
  // These two show another side of the graph and of the tree, so they are drawn by the same view.
  const VIEW = { rules: 'graph', runs: 'tree' };
  const panes = { drafter: byId('lab-drafter'), tree: byId('policy-tree'), sandbox: byId('lab-sandbox'), history: byId('lab-history'), prompt: byId('lab-prompt') };
  const provenance = byId('provenance');

  // How a model uses what these two tabs draw, in one line beside them. The Overview shows the same thing
  // on one real digit (graph-or-tree.js).
  const way = byId('labWay');
  const WAYS = {
    graph: () => `<b>A cheat sheet.</b> The model gets all of this at once<span class="is-extra">, with every ${area() === 'Generative_AI' ? 'image' : 'digit'},</span> and answers once. <span class="is-extra">The lines show what belongs together. They are not steps.</span>`,
    // A graph of pairs is opened only in doubt, so it says another sentence (policy-graph.js names the drawing).
    pairs: () => '<b>A cheat sheet for doubts.</b> The model answers the simple question first. Only where a digit is in doubt between two answers is it asked again, next to the labeled digits of both answers that look most like it, and with any rule kept for that pair.',
    tree: () => '<b>20 questions.</b> <span data-asks="path">The model gets one at a time.</span> Each answer picks the next<span class="is-extra"> question, until a branch ends at an answer</span>.'
  };

  const state = {
    mode: 'graph',
    // The part that Details opens: the one that was open last.
    part: 'history',
    prompt: { built: false, render: '', token: 0, shown: '', cache: new Map(), provenanceOpened: false }
  };

  const inLab = () => document.body.classList.contains('view-lab');

  // ---- the parts -------------------------------------------------------

  function sayWay() {
    if (!['graph', 'tree'].includes(state.mode)) return;
    const words = `${WAYS[state.mode === 'graph' && host.dataset.graph === 'pairs' ? 'pairs' : state.mode]()} <a href="#about-graph-tree">Graph or tree? <i aria-hidden="true">→</i></a>`;
    if (state.way !== words) { state.way = words; way.innerHTML = words; }
  }

  function setMode(mode, { hash = true } = {}) {
    if (!MODES.includes(mode)) mode = 'graph';
    const view = VIEW[mode] || mode, inDetails = !['graph', 'tree'].includes(mode);
    state.mode = mode;
    if (inDetails) state.part = mode;
    host.dataset.labPart = mode;
    host.dataset.labMode = view;
    document.body.dataset.labMode = view;
    [modeBar, partBar].forEach(bar => bar.querySelectorAll('[data-policy-mode]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.policyMode === mode));
    }));
    details.setAttribute('aria-pressed', String(inDetails));
    partBar.hidden = !inDetails;
    way.hidden = inDetails;
    sayWay();
    Object.entries(panes).forEach(([name, pane]) => { if (pane) pane.hidden = name !== view; });
    if (view === 'graph') window.rushGraphExplorer?.setMode(mode === 'rules' ? 'records' : 'map', { hash: false });
    window.rushTreeView?.setActive(view === 'tree');
    if (mode === 'prompt') showPrompt();
    // The hidden-rule test has no gallery of training images, so this part opens on its iterations.
    // The archive opens on the recorded training traces, everything else on the run's iterations.
    if (mode === 'history' && (!window.rushArchive || window.rushActiveDemo?.()?.task)) byId('runTimeline').open = true;
    if (mode === 'drafter') window.rushDrafter?.show();
    if (hash && inLab() && location.hash !== MODE_HASH[mode]) history.replaceState(null, '', MODE_HASH[mode]);
  }

  // Which part holds the element an address points at. A dataset without a Drafter part has the
  // drafter's instructions beside the judge's.
  function modeForHash(hash) {
    if (HASH_MODE[hash] === 'drafter' && !MODES.includes('drafter')) return 'prompt';
    if (HASH_MODE[hash] === 'runs' && !MODES.includes('runs')) return 'tree';
    if (HASH_MODE[hash]) return HASH_MODE[hash];
    const target = hash.length > 1 ? byId(hash.slice(1)) : null;
    if (!target) return null;
    if (target.closest('#policy-tree')) return 'tree';
    if (target.closest('#lab-sandbox')) return 'sandbox';
    if (target.closest('#lab-history')) return 'history';
    if (target.closest('#lab-drafter')) return 'drafter';
    if (target.closest('#lab-prompt, #provenance')) return 'prompt';
    return target.closest('#policyEvolution') ? 'graph' : null;
  }

  function fromHash() {
    if (!inLab()) return;
    const hash = location.hash;
    // The tab in the top bar returns to the part that was last open.
    if (hash === '#lab') { setMode(state.mode); return; }
    const mode = modeForHash(hash);
    if (!mode) return;
    setMode(mode, { hash: false });
    if (hash === '#lab-audit' && byId('runTimeline')) byId('runTimeline').open = true;
    if (hash === '#provenance' && provenance) provenance.open = true;
    const part = Boolean(HASH_MODE[hash]);
    window.requestAnimationFrame(() => {
      if (part) window.scrollTo({ top: 0, behavior: 'instant' });
      else byId(hash.slice(1))?.scrollIntoView({ block: 'start' });
    });
  }

  // For other scripts: show a part of the lab from any page. Going there adds a history
  // entry, so Back returns to the page the reader came from.
  function open(mode, { scroll = true } = {}) {
    const target = MODES.includes(mode) ? mode : 'graph';
    if (!inLab()) {
      // From another page a script opens the run that page shows, not the example.
      const url = new URL(location.href);
      if (!window.rushArchive && !window.rushSideTest) url.searchParams.set('now', '1');
      url.hash = MODE_HASH[target];
      history.pushState(null, '', url);
      window.rushShowView?.('lab');
    } else if (state.mode !== target) {
      // A jump from one part to another (a related guideline in the sandbox) is a step that Back
      // undoes. Choosing a part on the switch is not, and replaces the address.
      history.pushState(null, '', MODE_HASH[target]);
    }
    setMode(target);
    if (scroll) window.requestAnimationFrame(() => host.scrollIntoView({ block: 'start' }));
  }

  const partOf = (button) => (button === details ? state.part : button.dataset.policyMode);
  [modeBar, partBar].forEach(bar => bar.addEventListener('click', event => {
    const button = event.target instanceof Element ? event.target.closest('button') : null;
    if (button) setMode(partOf(button));
  }));
  // Arrow keys move along a row of buttons, as in a tab list.
  [modeBar, partBar].forEach(bar => bar.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    const buttons = enabledButtons(bar);
    const at = buttons.indexOf(document.activeElement);
    if (at < 0) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1
      : (at + (event.key === 'ArrowRight' ? 1 : -1) + buttons.length) % buttons.length;
    buttons[next].focus();
    setMode(partOf(buttons[next]));
  }));

  // ---- which run the graph and the history follow ---------------------------

  const runSelect = byId('experimentSelect');
  const runMirror = byId('labRunSelect');
  const runNote = byId('labRunNote');
  const RUN_CHIP = { completed: 'ui-chip--good', running: 'ui-chip--cool', failed: 'ui-chip--risk', stopped: 'ui-chip--warm' };

  // The lab's run picker mirrors the one on the Run page, so there is one selected run.
  function mirrorRuns() {
    if (!runSelect || !runMirror) return;
    const hasRuns = [...runSelect.options].some(option => option.value);
    runMirror.innerHTML = hasRuns ? runSelect.innerHTML : '<option value="">No runs yet</option>';
    // The full timestamp and status live in Run. Keep the identifying
    // number and day legible on a phone even when several runs share a day.
    for (const option of runMirror.options) {
      const [name, date] = option.textContent.split(' · ');
      if (!option.value || !date) continue;
      option.title = option.textContent;
      option.textContent = name + ' · ' + date.split(',')[0] +
        (option.title.endsWith(' · dry run') ? ' · dry run' : '');
    }
    runMirror.value = runSelect.value;
    runMirror.disabled = !hasRuns;
  }
  if (runSelect && runMirror) {
    new MutationObserver(mirrorRuns).observe(runSelect, { childList: true });
    runSelect.addEventListener('change', () => { runMirror.value = runSelect.value; });
    runMirror.addEventListener('change', () => {
      if (runSelect.value === runMirror.value) return;
      runSelect.value = runMirror.value;
      runSelect.dispatchEvent(new Event('change', { bubbles: true }));
    });
    mirrorRuns();
  }

  function renderRun(context) {
    if (!runNote) return;
    const run = context?.run;
    host.dataset.labRun = run ? 'ready' : (context?.state || 'loading');
    if (!run) {
      runNote.textContent = context?.state === 'offline'
        ? 'Run history is unavailable.'
        : context?.state === 'empty'
          ? 'No run yet.'
          : 'Loading runs.';
      return;
    }
    mirrorRuns();
    const edits = `${count(run.accepted)} kept change${run.accepted === 1 ? '' : 's'}`;
    const cycles = `${count(run.cycles)} iteration${run.cycles === 1 ? '' : 's'}`;
    runNote.innerHTML = `<span class="ui-chip ui-chip--dot ${RUN_CHIP[run.status] || ''}">${esc(run.status || 'unknown')}</span>`
      + (run.dryRun ? '<span class="ui-chip">dry run</span>' : '')
      + `<span class="lab-run-fact">${edits} in ${cycles}</span>`;
  }
  window.addEventListener('rush-run-changed', event => renderRun(event.detail));
  renderRun(window.rushRunContext || null);

  // ---- compiled policy text --------------------------------------------------

  const graphVersion = byId('policyGraphVersion');
  const area = () => (typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null)?.policyGraph?.area || 'Generative_AI';
  const renderUrl = (version, render) => `/api/policy/render?area=${encodeURIComponent(area())}&version=${encodeURIComponent(version)}&render=${render}`;

  // The server puts one size line above the text. It is read for the counts and left out of
  // the text shown, so the page shows the policy and nothing else.
  function parseRender(raw) {
    const text = String(raw || '');
    const end = text.indexOf('\n');
    const header = end < 0 ? '' : text.slice(0, end);
    const sized = /render · (\d+) chars \(~(\d+) tokens\)/.exec(header);
    const body = sized ? text.slice(end + 1).replace(/^\n+/, '') : text;
    return {
      body,
      chars: sized ? Number(sized[1]) : body.length,
      tokens: sized ? Number(sized[2]) : Math.floor(body.length / 4),
      files: (body.match(/^<!-- .+\.md -->$/gm) || []).length
    };
  }

  async function fetchRender(version, render) {
    const key = `${area()}/${version}/${render}`;
    if (state.prompt.cache.has(key)) return state.prompt.cache.get(key);
    const response = await fetch(renderUrl(version, render), { cache: 'no-store' });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    const parsed = parseRender(await response.text());
    state.prompt.cache.set(key, parsed);
    return parsed;
  }

  function buildPrompt() {
    const pane = panes.prompt;
    if (!pane || state.prompt.built) return;
    state.prompt.built = true;
    pane.innerHTML = `
      <div class="lab-prompt-card">
        <div class="lab-prompt-head">
          <div class="lab-prompt-heading">
            <h3 id="labPromptTitle">What the judges are asked</h3>
            <p id="labPromptHow"></p>
          </div>
          <div class="lab-prompt-controls">
            <label class="lab-prompt-pick" data-only="archive"><span class="ui-kicker">Graph</span>
              <select id="labPromptVersion"></select>
            </label>
            <div class="lab-seg" id="labPromptRender" role="group" aria-label="Form of the text"></div>
          </div>
        </div>
        <div class="lab-prompt-ask" id="labPromptAsk" hidden></div>
        <div class="lab-prompt-bar">
          <p class="lab-prompt-note" id="labPromptNote" role="status"></p>
          <div class="lab-prompt-actions">
            <button type="button" class="ui-btn ui-btn--sm" id="labPromptCopy" disabled>${ICONS.copy}<span>Copy text</span></button>
            <a class="ui-btn ui-btn--sm" id="labPromptDownload" hidden>${ICONS.down}<span>Download</span></a>
            <a class="ui-btn ui-btn--sm" id="labPromptRaw" target="_blank" rel="noopener" hidden><span>Open as plain text</span>${ICONS.out}</a>
          </div>
        </div>
        <pre id="labPromptText" tabindex="0" aria-label="Compiled policy text" hidden><code></code></pre>
        <div id="labPromptPictures"></div>
        <dl class="lab-prompt-stats" id="labPromptStats" aria-live="polite"></dl>
        <div class="ui-empty lab-prompt-empty" id="labPromptEmpty" hidden></div>
      </div>`;

    const versionMirror = byId('labPromptVersion');
    // One version across the lab: this picker and the graph's picker move together.
    const mirrorVersions = () => {
      if (!graphVersion) return;
      versionMirror.innerHTML = graphVersion.innerHTML;
      versionMirror.value = graphVersion.value;
      versionMirror.disabled = !graphVersion.value;
    };
    if (graphVersion) {
      new MutationObserver(() => { mirrorVersions(); if (state.mode === 'prompt') loadPrompt(); }).observe(graphVersion, { childList: true });
      graphVersion.addEventListener('change', () => { versionMirror.value = graphVersion.value; if (state.mode === 'prompt') loadPrompt(); });
      versionMirror.addEventListener('change', () => {
        if (graphVersion.value === versionMirror.value) return;
        graphVersion.value = versionMirror.value;
        graphVersion.dispatchEvent(new Event('change', { bubbles: true }));
      });
      mirrorVersions();
    }

    byId('labPromptRender').addEventListener('click', event => {
      const button = event.target instanceof Element ? event.target.closest('[data-render]') : null;
      if (!button || button.dataset.render === state.prompt.render) return;
      state.prompt.render = button.dataset.render;
      loadPrompt();
    });

    // Copies the text shown on the page. Nothing leaves the browser.
    byId('labPromptCopy').addEventListener('click', async event => {
      const button = event.currentTarget;
      const label = button.querySelector('span');
      let done = false;
      try { await navigator.clipboard.writeText(state.prompt.shown); done = true; } catch (error) { done = false; }
      label.textContent = done ? 'Copied' : 'Copy failed';
      button.toggleAttribute('data-copied', done);
      window.setTimeout(() => { label.textContent = 'Copy text'; button.removeAttribute('data-copied'); }, 1800);
    });
    window.dispatchEvent(new Event('rush:judge-ready'));
  }

  function promptEmpty(title, body) {
    const empty = byId('labPromptEmpty');
    empty.innerHTML = `${ICONS.doc}<strong>${esc(title)}</strong><p>${esc(body)}</p>`;
    empty.hidden = false;
    byId('labPromptText').hidden = true;
    byId('labPromptStats').innerHTML = byId('labPromptPictures').innerHTML = '';
    byId('labPromptAsk').hidden = true;
    byId('labPromptNote').textContent = '';
    byId('labPromptCopy').disabled = true;
    byId('labPromptDownload').hidden = true;
    byId('labPromptRaw').hidden = true;
    state.prompt.shown = '';
  }

  // Judges of a run that grew its graph from the question alone read the question and the rules.
  // Judges of an older run read the whole guideline files, or their compressed form.
  // A graph that grew for pairs of labels is never read as a whole. In its files each digit has a page of its own.
  const FORMS = {
    judge: { button: 'Prompt', name: 'Prompt with the rules', note: 'everything a judge reads beside the images' },
    full: { button: 'Files', name: 'Guideline files', note: 'the guideline files' },
    compressed: { button: 'Compressed', name: 'Compressed files', note: 'the guideline files in their compressed form' }
  };
  const grownFromQuestion = files => /^version: \w+\.v0\.0$/m.test(files.body);
  const grownForPairs = files => grownFromQuestion(files) && /^<!-- MD\.digit\.\d\.md -->$/m.test(files.body);
  const keptLine = files => /^<!-- MD\.boundary\.\d_vs_\d\.line_\d+\.md -->$/m.test(files.body);

  window.addEventListener('rush-lab-experiment', () => { if (state.mode === 'prompt' && state.prompt.built) loadPrompt(); });

  async function loadPrompt() {
    // The graph on show can be another experiment's when this one grew only a tree.
    const treeOnly = window.rushLabAlone === 'tree', below = window.rushLabAlone === 'below';
    const sayHow = (pairs, lines = true) => {
      byId('labPromptHow').textContent = below ? 'This run starts from the question and the rules of a graph that an earlier run grew. Each question that passes the checks is asked after them, about the images it is meant for.'
        : treeOnly ? 'The tree starts from this question. Each answer picks the next question, until a branch ends at an answer.'
        : pairs ? 'The model gets the question alone first. Only where a digit is in doubt between two answers is it asked again, next to the labeled digits of both answers that look most like it. '
            + (lines ? 'Of the files below, only the question and the rules kept for that pair go along.' : 'Of the files below only the question goes along, because no rule was kept.')
        : 'Every run starts from the question alone, and each rule that passes the checks is added to it. For a new image the judges get all of it at once, in one prompt, and answer once.';
    };
    sayHow(host.dataset.graph === 'pairs');
    const version = treeOnly ? 'v0.0' : graphVersion?.value || '';
    const token = ++state.prompt.token;
    const note = byId('labPromptNote');
    if (!window.RUSH_API?.available) {
      promptEmpty('The compiled text is not available here', 'It is put together by the RUSH web server, which did not answer. The guidelines can still be read one by one in the knowledge graph.');
      return;
    }
    // The picker is empty until the graph has loaded, and that loads the text again.
    if (!version && !graphVersion?.options.length) { note.textContent = 'Loading.'; return; }
    if (!version) {
      promptEmpty('No prompt yet', 'It appears here once this dataset has a question for its judges.');
      return;
    }
    byId('labPromptEmpty').hidden = true;
    note.textContent = 'Loading.';
    const texts = {};
    let forms, pairs;
    try {
      texts.full = await fetchRender(version, 'full');
      pairs = grownForPairs(texts.full);
      forms = pairs ? ['full'] : grownFromQuestion(texts.full) ? ['judge', 'full'] : ['full', 'compressed'];
      const other = forms.find(form => form !== 'full');
      if (other) texts[other] = await fetchRender(version, other);
    } catch (error) {
      if (token !== state.prompt.token) return;
      promptEmpty('This prompt could not be loaded', `The server answered: ${error.message}`);
      return;
    }
    if (token !== state.prompt.token) return;
    sayHow(pairs, keptLine(texts.full));
    const render = forms.includes(state.prompt.render) ? state.prompt.render : forms[0];
    const { full, compressed } = texts;
    const shown = texts[render];
    const saved = compressed && full.chars > 0 ? Math.round((1 - compressed.chars / full.chars) * 100) : 0;
    const buttons = byId('labPromptRender');
    if (buttons.dataset.forms !== forms.join()) {
      buttons.dataset.forms = forms.join();
      buttons.innerHTML = forms.length > 1 ? forms.map(form => `<button type="button" data-render="${form}">${FORMS[form].button}</button>`).join('') : '';
    }
    buttons.querySelectorAll('[data-render]').forEach(item => item.setAttribute('aria-pressed', String(item.dataset.render === render)));
    const row = (name, data, extra, active) => `
      <div class="lab-prompt-stat${active ? ' is-shown' : ''}">
        <dt>${name}</dt>
        <dd><strong>${count(data.chars)}</strong> characters<span>about ${count(data.tokens)} tokens, at four characters each${extra}</span></dd>
      </div>`;
    byId('labPromptStats').innerHTML = forms.map(form => row(FORMS[form].name, texts[form],
      form === 'compressed' && saved > 0 ? `, ${saved}% shorter` : '', form === render)).join('')
      + `<div class="lab-prompt-stat"><dt>Files</dt><dd><strong>${count(full.files)}</strong><span>the question and ${count(full.files - 1)} ${pairs ? 'more' : full.files === 2 ? 'rule' : 'rules'}</span></dd></div>`;
    // The judges also see the pictures of its rules, in this order, right before the image to judge.
    // Those of a pair never go along. They are the digits that were in doubt, and the graph shows them.
    const { pictures, summary } = window.rushStudyFormat.promptGuidance(full);
    byId('labPromptPictures').innerHTML = pairs ? '' : window.rushStudyFormat.picturesHtml(pictures).replace('with this rule', 'before the image to judge');
    // The question comes first. The instructions around it are the same for every run.
    const asks = render === 'judge' ? window.rushStudyFormat.questionIn(shown.body) : '';
    byId('labPromptAsk').hidden = !asks;
    byId('labPromptAsk').innerHTML = asks ? `<blockquote>${esc(asks)}</blockquote>${summary ? `<p>With it the judges get ${summary}.</p>` : ''}` : '';
    const pre = byId('labPromptText');
    pre.querySelector('code').textContent = shown.body;
    pre.hidden = false;
    pre.scrollTop = 0;
    byId('labPromptEmpty').hidden = true;
    state.prompt.shown = shown.body;
    note.textContent = render === 'judge' ? `The whole text a judge gets with the images${treeOnly || below ? ' first. The questions of the tree come after it, one at a time' : ''}:` : `Showing ${FORMS[render].note}.`;
    byId('labPromptCopy').disabled = false;
    const download = byId('labPromptDownload');
    download.href = renderUrl(version, render);
    download.setAttribute('download', `${area()}-${version}-${{ judge: 'prompt', full: 'policy', compressed: 'policy-compressed' }[render]}.md`);
    download.hidden = false;
    const raw = byId('labPromptRaw');
    raw.href = renderUrl(version, render);
    raw.hidden = false;
  }

  function showPrompt() {
    buildPrompt();
    // The origin fold sits under the compiled text. It starts open the first time.
    if (provenance && !state.prompt.provenanceOpened) { provenance.open = true; state.prompt.provenanceOpened = true; }
    if (typeof window.rushApiOnReady === 'function') window.rushApiOnReady(() => { if (state.mode === 'prompt') loadPrompt(); });
    else loadPrompt();
  }

  // ---- start -----------------------------------------------------------------

  window.addEventListener('hashchange', fromHash);
  setMode('graph', { hash: false });
  fromHash();
  // After load the browser scrolls to the element an address names. For a part of the lab that
  // would push the switch and the page title out of sight, so the page goes back to the top.
  window.addEventListener('load', () => {
    if (inLab() && HASH_MODE[location.hash]) window.scrollTo({ top: 0, behavior: 'instant' });
  });

  window.rushLab = { open, setMode, mode: () => state.mode, graphIs: (kind) => { host.dataset.graph = kind || ''; sayWay(); } };
})();

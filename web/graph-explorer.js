/* Explorer layer for the policy graph.

   policy-graph.js draws the fixed map. This file adds what an investigation tool has on top of
   a picture: a card with a guideline's metadata on hover, a record with every recorded field
   in the details panel, the history of a guideline across policy versions, the shortest path
   between two guidelines, an Explore view that starts from one guideline and opens its
   connections step by step with physics, and a Records table of everything in the graph.

   It reads the graph's state through window.rushPolicyGraph and is called through the hooks in
   window.rushGraphExplorer. Every request it makes is a GET of an existing route. */
(() => {
  const G = window.rushPolicyGraph;
  if (!G || !window.d3) return;
  const { esc } = G;
  const SVG_NS = 'http://www.w3.org/2000/svg';
  // The page offers two views: the graph and the records. The Explore view (start from one
  // guideline and open its connections) was retired from the page on 2026-12-19 because it
  // looked too much like the graph. Its renderer below is no longer reachable.
  const MODES = ['map', 'records'];
  // The history reads one compiled policy per version. This many of the newest versions are read.
  const HISTORY_CAP = 60;
  const EDGE_LABELS = {
    subtype_of: 'child of',
    // Added by policy-graph.js when a file names a parent and records no edge to it.
    subtype_of_inferred: 'child of, inferred',
    confused_with: 'confused with',
    boundary_with: 'boundary with',
    related_to: 'related to',
    exception_to: 'exception to',
    clarifies: 'clarifies'
  };
  // How a card counts a guideline's links, by the same kinds as the legend.
  const LINK_COUNT_LABELS = { 'root-link': 'to the root', 'same-family': 'in its family', 'cross-family': 'across families', 'confused-with': 'often confused' };
  const SIZE_MODES = [
    ['links', 'Connections', 'A bigger node has more connections.'],
    ['text', 'Text length', 'A bigger node has a longer guideline text.'],
    ['edits', 'Edits', 'A bigger node was edited in more policy versions.'],
    ['same', 'Same size', '']
  ];
  const COLUMNS = [
    ['key', 'Key'],
    ['title', 'Guideline'],
    ['kind', 'Type'],
    ['links', 'Links'],
    ['since', 'Since'],
    ['edits', 'Edits'],
    ['chars', 'Characters']
  ];
  // One mark per kind of guideline, drawn inside the node in the Explore view.
  const GLYPHS = {
    root: '<circle cx="12" cy="12" r="2.4"/><path d="M12 4.5v4.6M12 14.9v4.6M4.5 12h4.6M14.9 12h4.6"/>',
    positive: '<path d="m7 12.4 3.4 3.4L17 8.6"/>',
    boundary: '<path d="M12 6v12"/><circle cx="8" cy="12" r="1.1"/><circle cx="16" cy="12" r="1.1"/>',
    exception: '<path d="M12 7v6.4"/><circle cx="12" cy="16.8" r=".7"/>',
    negative: '<path d="m8.2 8.2 7.6 7.6M15.8 8.2l-7.6 7.6"/>',
    provenance: '<path d="M7 8h7l3.5 4-3.5 4H7z"/>',
    other: '<circle cx="12" cy="12" r="2"/>'
  };

  const state = {
    mode: 'map',
    shell: null,
    area: '',
    paint: null,
    // Explore view
    seed: null,
    shown: new Set(),
    revealedBy: new Map(),
    data: new Map(),
    sim: null,
    nodes: [],
    links: [],
    signature: '',
    sizeBy: 'links',
    zoomed: false,
    dragging: false,
    hoverLink: null,
    // Path between two guidelines
    path: null,
    // Records table
    sort: { key: 'key', dir: 1 },
    // Folds of the record that the reader opened. They stay open from one guideline to the next.
    folds: new Set(['trail']), // open folds of the details panel; the run trail starts open
    // The guidelines looked at before the one in the record, newest last.
    trail: [],
    trailAt: '',
    trailBack: false
  };
  const history = { key: '', status: 'idle', error: '', versions: [], run: null, byNode: new Map() };
  let memo = { model: null, payload: null, value: null };

  const count = value => Number(value).toLocaleString('en-US');
  const plural = (value, one, many = `${one}s`) => `${count(value)} ${value === 1 ? one : many}`;
  const edgeLabel = type => EDGE_LABELS[type] || String(type || 'linked').replace(/_/g, ' ');
  const kindOfLink = kind => (G.LINK_KINDS.find(([name]) => name === kind) || ['', 'linked'])[1];
  const shortVersion = value => String(value || '').replace(/^[^.]*\.(?=v)/, '');
  const finePointer = () => window.matchMedia('(hover: hover) and (pointer: fine)').matches;
  const pairOf = (a, b) => (G.naturalCompare(a, b) <= 0 ? `${a}\u2194${b}` : `${b}\u2194${a}`);

  // ---- the graph as the explorer reads it -------------------------------------

  function graph() {
    const v = G.view;
    const model = v?.model;
    const payload = G.payload;
    if (!model || !payload || !v.layout) return null;
    if (memo.model === model && memo.payload === payload) return memo.value;
    const byId = new Map(model.nodes.map(node => [node.id, node]));
    const raw = new Map((payload.nodes || []).map(node => [node.id, node]));
    const rootId = v.layout.rootId;
    const parentOf = v.layout.parentOf;
    const edgesByPair = new Map();
    (payload.edges || []).forEach(edge => {
      const from = G.edgeSource(edge);
      const to = G.edgeTarget(edge);
      if (from === to || !byId.has(from) || !byId.has(to)) return;
      const pair = pairOf(from, to);
      if (!edgesByPair.has(pair)) edgesByPair.set(pair, []);
      edgesByPair.get(pair).push({ ...edge, from, to, kind: G.linkClass({ ...edge, sourceId: from, targetId: to }) });
    });
    const links = model.links.map(link => {
      const records = (edgesByPair.get(link.pair) || []).filter(edge => edge.kind === link.kind);
      const scores = records.map(edge => Number(edge.confidence)).filter(value => Number.isFinite(value) && records.length);
      return { ...link, records, confidence: scores.length ? Math.max(...scores) : null };
    });
    // A child whose file names a parent but records no edge to it still hangs from that parent here.
    const pairs = new Set(links.map(link => link.pair));
    parentOf.forEach((parent, child) => {
      if (!byId.has(parent) || !byId.has(child)) return;
      const pair = pairOf(child, parent);
      if (pairs.has(pair)) return;
      pairs.add(pair);
      links.push({
        key: `${pair}\u2194parent`, pair, sourceId: child, targetId: parent, kind: parent === rootId ? 'root-link' : 'same-family',
        lane: 0, lanes: 1, isNew: false, synthetic: true, records: [], confidence: null
      });
    });
    // What opening a node reveals. The root links to almost every guideline, so from the root
    // only its own children open; the deeper ones open from their parents.
    const adjacency = new Map(model.nodes.map(node => [node.id, new Set()]));
    links.forEach(link => {
      const far = link.kind === 'root-link' && !link.synthetic && (
        (link.sourceId === rootId && parentOf.get(link.targetId) !== rootId) ||
        (link.targetId === rootId && parentOf.get(link.sourceId) !== rootId));
      if (far) return;
      adjacency.get(link.sourceId).add(link.targetId);
      adjacency.get(link.targetId).add(link.sourceId);
    });
    // Only links between rules count, not those of a digit web to its digits and answers.
    const extra = new Set(model.nodes.filter(node => node.extra).map(node => node.id));
    const degree = new Map(model.nodes.map(node => [node.id, [...model.neighbors.get(node.id) || []].filter(id => id !== node.id && !extra.has(id)).length]));
    memo = { model, payload, value: { model, payload, byId, raw, rootId, parentOf, links, adjacency, degree } };
    return memo.value;
  }

  function linksOf(id, { recorded = false } = {}) {
    const g = graph();
    if (!g) return [];
    return g.links.filter(link => (link.sourceId === id || link.targetId === id) && !(recorded && link.synthetic));
  }

  // ---- history: one guideline across the policy versions ----------------------

  // Along the picked run's own versions when the version on show is one of them, so "Last edited"
  // never names a version from another run. Otherwise the newest versions of the area, in order.
  function historyPath() {
    const run = G.lineageFor?.(G.version) || null;
    return run ? { run: run.run, versions: run.versions } : { run: null, versions: G.versions.slice(-HISTORY_CAP) };
  }

  function historyKey() {
    return `${G.area()}\n${historyPath().versions.join(',')}`;
  }

  function historyPossible() {
    return !!window.RUSH_API?.available && !G.offline() && G.versions.length > 0;
  }

  // The compiled policy is every guideline file in order, each after a <!-- ID.md --> line.
  function splitRender(text) {
    const files = new Map();
    const parts = String(text || '').split(/^<!--\s*(\S+?)\.md\s*-->[ \t]*$/m);
    for (let index = 1; index < parts.length; index += 2) {
      const id = parts[index].trim();
      const file = parts[index + 1].trim();
      if (files.has(id)) continue;
      const front = /^---\s*\n([\s\S]*?)\n---\s*\n?/.exec(file);
      files.set(id, { front: front ? front[1] : '', body: front ? file.slice(front[0].length).trim() : file, chars: file.length });
    }
    return files;
  }

  async function loadHistory() {
    const key = historyKey();
    if (history.key === key && history.status !== 'idle') return;
    history.key = key;
    history.byNode = new Map();
    history.error = '';
    const path = historyPath();
    history.versions = path.versions;
    history.run = path.run;
    if (!historyPossible()) {
      history.status = 'unavailable';
      return;
    }
    history.status = 'loading';
    const area = G.area();
    const versions = history.versions;
    try {
      const bundles = [];
      for (let index = 0; index < versions.length; index += 4) {
        const batch = await Promise.all(versions.slice(index, index + 4).map(async version => {
          const response = await fetch(`/api/policy/render?area=${encodeURIComponent(area)}&version=${encodeURIComponent(version)}&render=full`, { cache: 'no-store' });
          if (!response.ok) throw new Error(`${response.status} ${response.statusText}`.trim());
          return splitRender(await response.text());
        }));
        if (history.key !== key) return;
        bundles.push(...batch);
      }
      const ids = new Set();
      bundles.forEach(files => files.forEach((file, id) => ids.add(id)));
      ids.forEach(id => {
        const events = [];
        const sizes = [];
        let previous = null;
        let first = '';
        versions.forEach((version, index) => {
          const file = bundles[index].get(id) || null;
          if (file && !previous) events.push({ version, type: first ? 'returned' : 'added', chars: file.chars, delta: file.chars });
          else if (!file && previous) events.push({ version, type: 'removed', chars: 0, delta: -previous.chars });
          else if (file && previous && (file.body !== previous.body || file.front !== previous.front)) {
            events.push({ version, type: 'edited', chars: file.chars, delta: file.chars - previous.chars, text: file.body !== previous.body, fields: file.front !== previous.front });
          }
          if (file && !first) first = version;
          sizes.push(file ? file.chars : null);
          previous = file;
        });
        const edits = events.filter(event => event.type === 'edited');
        history.byNode.set(id, { first, events, edits: edits.length, lastEdit: edits.length ? edits[edits.length - 1].version : '', sizes });
      });
      history.status = 'ready';
    } catch (error) {
      if (history.key !== key) return;
      history.status = 'error';
      history.error = error.message || 'request failed';
    }
    refreshAfterHistory();
  }

  // The versions can change while the page is open, and do so right after it has opened.
  function wantHistory() {
    if (history.key !== historyKey() || history.status === 'idle') loadHistory();
  }

  function historyFor(id) {
    wantHistory();
    return history.status === 'ready' ? history.byNode.get(id) || null : null;
  }

  function historyNote() {
    if (history.status === 'loading' || history.status === 'idle') return 'Loading…';
    if (history.status === 'unavailable') return 'Needs the local API';
    if (history.status === 'error') return 'Could not be loaded';
    return '';
  }

  function charsNow(id) {
    const record = historyFor(id);
    if (!record) return null;
    const index = history.versions.indexOf(G.version);
    return index < 0 ? null : record.sizes[index];
  }

  function refreshAfterHistory() {
    if (state.mode === 'explore' && (state.sizeBy === 'text' || state.sizeBy === 'edits')) renderExplore({ force: true });
    if (state.mode === 'records') renderRecords();
    const panel = document.getElementById('policyGraphPanel');
    const node = panel?.dataset.nodeId ? (G.payload?.nodes || []).find(item => item.id === panel.dataset.nodeId) : null;
    if (node) fillRecord(node);
    updateCard();
  }

  // ---- guideline file fields ----------------------------------------------------

  function scalar(value) {
    const text = String(value == null ? '' : value).trim();
    if (text === '' || text === 'null' || text === '~') return null;
    if (text === '[]') return [];
    return text.replace(/^['"]|['"]$/g, '');
  }

  // The front matter of a guideline file: plain values, one level of nesting and lists.
  function parseFront(markdown) {
    const match = /^---\s*\n([\s\S]*?)\n---/.exec(G.stripLeadingMarkers(markdown || ''));
    if (!match) return null;
    const fields = {};
    let key = null;
    match[1].split(/\r?\n/).forEach(line => {
      const top = /^([A-Za-z0-9_-]+):\s*(.*)$/.exec(line);
      if (top) {
        key = top[1];
        fields[key] = scalar(top[2]);
        return;
      }
      if (!key) return;
      const item = /^\s+-\s+(.*)$/.exec(line);
      if (item) {
        if (!Array.isArray(fields[key])) fields[key] = [];
        fields[key].push(scalar(item[1]));
        return;
      }
      const nested = /^\s+([A-Za-z0-9_-]+):\s*(.*)$/.exec(line);
      if (nested) {
        if (!fields[key] || typeof fields[key] !== 'object' || Array.isArray(fields[key])) fields[key] = {};
        fields[key][nested[1]] = scalar(nested[2]);
      }
    });
    return fields;
  }

  // ---- shortest path between two guidelines -----------------------------------

  // The search itself is graph-path.js, which has its own unit tests (tests/graph-path.test.cjs).
  // It breaks ties between paths of one length by the order of the links it is given.
  function searchPath(from, to, avoidRoot) {
    const g = graph();
    const v = G.view;
    if (!g || !g.byId.has(from) || !g.byId.has(to) || typeof RushGraphPath === 'undefined') return null;
    const blocked = id => avoidRoot && id === g.rootId && id !== from && id !== to;
    const usable = link => !link.synthetic && !v.hiddenLinks.has(link.kind) &&
      !v.hiddenKinds.has(g.byId.get(link.sourceId).kind) && !v.hiddenKinds.has(g.byId.get(link.targetId).kind) &&
      !blocked(link.sourceId) && !blocked(link.targetId);
    // Links that are not to the root go first, so that a path of the same length
    // goes through related guidelines before it goes through the root.
    const links = g.links.filter(usable).sort((a, b) => (a.kind === 'root-link') - (b.kind === 'root-link'));
    const steps = RushGraphPath.shortest(links, from, to);
    if (!steps) return null;
    const ids = [from];
    steps.forEach(link => ids.push(link.sourceId === ids[ids.length - 1] ? link.targetId : link.sourceId));
    return { ids, steps, keys: new Set(steps.map(link => link.key)) };
  }

  function computePath() {
    const path = state.path;
    if (!path) return;
    const g = graph();
    if (!g || !g.byId.has(path.from) || !g.byId.has(path.to)) {
      state.path = null;
      return;
    }
    const direct = searchPath(path.from, path.to, false);
    const viaRoot = !!direct && direct.ids.slice(1, -1).includes(g.rootId);
    const around = viaRoot ? searchPath(path.from, path.to, true) : null;
    path.direct = direct;
    path.around = around;
    path.viaRoot = viaRoot;
    if (!around) path.avoidRoot = false;
    path.active = path.avoidRoot && around ? around : direct;
  }

  function tracePath(from, to) {
    const g = graph();
    if (!g || !from || !to || from === to || !g.byId.has(from) || !g.byId.has(to)) return false;
    state.path = { from, to, avoidRoot: false };
    computePath();
    if (state.mode === 'explore' && state.path?.active) {
      state.path.active.ids.forEach((id, index) => reveal(id, index ? state.path.active.ids[index - 1] : null));
      renderExplore({ force: true });
    }
    renderPathBar();
    G.repaint();
    return true;
  }

  function clearPath() {
    if (!state.path) return;
    state.path = null;
    renderPathBar();
    G.repaint();
  }

  function renderPathBar() {
    const x = state.shell;
    if (!x) return;
    const path = state.path;
    const g = graph();
    if (!path || !g) {
      x.pathBar.hidden = true;
      x.pathBar.innerHTML = '';
      return;
    }
    const title = id => g.byId.get(id)?.title || id;
    const chip = id => `<button type="button" class="pgx-path-node kind-${g.byId.get(id)?.kind || 'other'}" data-node-id="${esc(id)}" title="${esc(id)}"><i aria-hidden="true"></i><span>${esc(G.truncate(title(id), 30))}</span></button>`;
    const active = path.active;
    // Each step names the recorded relationship and which of its two guidelines records it.
    const step = (link, before) => {
      const records = link.records || [];
      const types = [...new Set(records.map(edge => edgeLabel(edge.edge_type || edge.type)))].join(', ');
      const forward = records.some(edge => edge.from === before);
      const back = records.some(edge => edge.from !== before);
      const arrow = forward && back ? '\u2194' : forward ? '\u2192' : back ? '\u2190' : '';
      const way = !records.length ? '' : forward && back ? 'Recorded in both files' : `Recorded in ${title(records[0].from)}`;
      const sources = [...new Set(records.map(edge => edge.provenance).filter(Boolean))].join(', ');
      const tip = [kindOfLink(link.kind), way, sources ? `Source: ${sources}` : ''].filter(Boolean).join('. ');
      return `<li class="pgx-path-link ${link.kind}" title="${esc(tip)}"><i aria-hidden="true"></i><span>${esc(types || kindOfLink(link.kind))}</span>${arrow ? `<b aria-hidden="true">${arrow}</b>` : ''}<span class="ui-sr">${esc(way)}</span></li>`;
    };
    const body = active
      ? `<ol class="pgx-path-steps">${active.ids.map((id, index) => `${index ? step(active.steps[index - 1], active.ids[index - 1]) : ''}<li>${chip(id)}</li>`).join('')}</ol>`
      : `<p class="pgx-path-none">No path joins ${esc(title(path.from))} and ${esc(title(path.to))} through the links that are switched on.</p>`;
    const around = path.around
      ? `<button type="button" id="pgxPathAround" aria-pressed="${path.avoidRoot}" title="Find a path that does not pass through the root guideline">Avoid the root</button>`
      : '';
    x.pathBar.hidden = false;
    x.pathBar.innerHTML = `<span class="ui-kicker">Path${active ? ` · ${plural(active.steps.length, 'link')}` : ''}</span>${body}
      <span class="pgx-path-tools">${around}<button type="button" id="pgxPathClear">Clear path</button></span>`;
  }

  // ---- shell: the view switch, the Explore canvas, the card and the table -------

  function buildShell(v) {
    const stage = v.wrap.querySelector('.policy-graph-stage');
    const tools = v.wrap.querySelector('.policy-graph-tools');
    const key = v.wrap.querySelector('.policy-graph-key');
    if (!stage || !tools || !key) return;
    state.sim?.stop();

    const bar = document.createElement('div');
    bar.className = 'pgx-bar';
    bar.innerHTML = `<div class="pgx-modes" role="group" aria-label="Graph view">
        <button type="button" data-graph-mode="map" aria-pressed="true" title="Every guideline and how they connect">Map</button>
        <button type="button" data-graph-mode="records" aria-pressed="false" title="Every guideline as a table with its metadata">Records</button>
      </div>
      <div class="pgx-explore-tools">
        <label class="pgx-size" for="pgxSizeBy"><span>Size by</span>
          <select id="pgxSizeBy" aria-label="What the size of a node shows">${SIZE_MODES.map(([value, label]) => `<option value="${value}">${label}</option>`).join('')}</select>
        </label>
        <button type="button" id="pgxExpandAll" title="Show every guideline">Open all</button>
        <button type="button" id="pgxRestart" title="Go back to one guideline and its connections">Start over</button>
      </div>`;
    // The switch sits in the card's header, between the title and the version stepper, so the
    // row above the canvas holds only the search, the picker and the zoom buttons.
    const head = v.wrap.closest('.policy-graph-block')?.querySelector('.policy-graph-copy');
    if (head) {
      head.querySelectorAll('.pgx-bar').forEach(old => old.remove());
      head.insertBefore(bar, head.querySelector('.policy-graph-version-controls'));
    } else {
      stage.insertBefore(bar, tools);
    }

    const pathBar = document.createElement('div');
    pathBar.className = 'pgx-path';
    pathBar.hidden = true;
    pathBar.setAttribute('role', 'status');
    stage.insertBefore(pathBar, v.canvas);

    const svgNode = document.createElementNS(SVG_NS, 'svg');
    svgNode.setAttribute('id', 'policyExploreSvg');
    svgNode.setAttribute('role', 'group');
    svgNode.setAttribute('aria-describedby', 'pgxKeys');
    v.canvas.appendChild(svgNode);
    const keys = document.createElement('p');
    keys.className = 'policy-graph-keys';
    keys.id = 'pgxKeys';
    keys.textContent = 'Arrow keys move between guidelines. Enter opens one. E opens or folds away its connections. Escape clears the selection. Plus, minus and zero change the zoom.';
    v.canvas.appendChild(keys);
    const live = document.createElement('p');
    live.className = 'policy-graph-keys';
    live.setAttribute('role', 'status');
    v.canvas.appendChild(live);
    const card = document.createElement('div');
    card.className = 'pgx-card';
    card.hidden = true;
    card.setAttribute('aria-hidden', 'true');
    v.canvas.appendChild(card);

    const records = document.createElement('div');
    records.className = 'pgx-records';
    records.hidden = true;
    v.canvas.insertAdjacentElement('afterend', records);

    const hint = document.createElement('p');
    hint.className = 'pgx-hint';
    key.appendChild(hint);

    const svg = d3.select(svgNode);
    const viewport = svg.append('g').attr('class', 'pgx-viewport');
    const x = {
      view: v, wrap: v.wrap, canvas: v.canvas, bar, pathBar, svgNode, svg, viewport, card, records, hint, live,
      links: viewport.append('g').attr('class', 'pgx-links'),
      flows: viewport.append('g').attr('class', 'pgx-flows').attr('aria-hidden', 'true'),
      nodes: viewport.append('g').attr('class', 'pgx-nodes'),
      sizeBy: bar.querySelector('#pgxSizeBy')
    };
    state.shell = x;
    state.nodes = [];
    state.links = [];
    state.signature = '';
    x.sizeBy.value = state.sizeBy;

    x.zoom = d3.zoom()
      .scaleExtent([0.3, 4])
      // The same rule as the map: the page keeps the plain wheel and the one-finger swipe.
      .filter(event => {
        if (event.type === 'wheel') return event.ctrlKey || event.metaKey;
        if (event.type === 'dblclick') return false;
        if (event.type.startsWith('touch')) return event.touches.length > 1 || state.zoomed;
        return !event.button && !event.ctrlKey;
      })
      .on('zoom', event => {
        viewport.attr('transform', event.transform);
        if (event.sourceEvent) {
          state.zoomed = true;
          svg.classed('is-zoomed', true);
        }
        if (!x.card.hidden) updateCard();
      });
    svg.call(x.zoom);
    svgNode.addEventListener('keydown', onExploreKey);
    svgNode.addEventListener('click', () => { if (state.hoverLink) { state.hoverLink = null; updateCard(); } });

    bar.addEventListener('click', event => {
      const button = event.target instanceof Element ? event.target.closest('button') : null;
      if (!button) return;
      if (button.dataset.graphMode) setMode(button.dataset.graphMode);
      else if (button.id === 'pgxExpandAll') openAll();
      else if (button.id === 'pgxRestart') restart();
    });
    x.sizeBy.addEventListener('change', () => {
      state.sizeBy = x.sizeBy.value;
      if (state.sizeBy === 'text' || state.sizeBy === 'edits') wantHistory();
      updateHint();
      renderExplore({ force: true });
    });
    pathBar.addEventListener('click', event => {
      const button = event.target instanceof Element ? event.target.closest('button') : null;
      if (!button) return;
      if (button.id === 'pgxPathClear') clearPath();
      else if (button.id === 'pgxPathAround' && state.path) {
        state.path.avoidRoot = !state.path.avoidRoot;
        computePath();
        if (state.mode === 'explore' && state.path?.active) {
          state.path.active.ids.forEach((id, index) => reveal(id, index ? state.path.active.ids[index - 1] : null));
          renderExplore({ force: true });
        }
        renderPathBar();
        G.repaint();
        pathBar.querySelector('#pgxPathAround')?.focus({ preventScroll: true });
      } else if (button.dataset.nodeId) G.select(button.dataset.nodeId);
    });
    records.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target : null;
      const sort = target?.closest('[data-sort]');
      if (sort) {
        const key = sort.dataset.sort;
        state.sort = { key, dir: state.sort.key === key ? -state.sort.dir : 1 };
        renderRecords();
        records.querySelector(`[data-sort="${key}"]`)?.focus({ preventScroll: true });
        return;
      }
      const row = target?.closest('tr[data-node-id]');
      if (!row) return;
      G.select(row.dataset.nodeId);
      // On a narrow screen the details open under the table.
      const panel = document.getElementById('policyGraphPanel');
      if (panel && panel.getBoundingClientRect().top >= records.getBoundingClientRect().bottom - 4) {
        panel.scrollIntoView({ behavior: G.motionOk() ? 'smooth' : 'auto', block: 'start' });
      }
    });
    setMode(state.mode, { quiet: true });
  }

  function updateHint() {
    const x = state.shell;
    if (!x) return;
    const note = (SIZE_MODES.find(([value]) => value === state.sizeBy) || [])[2] || '';
    const waiting = (state.sizeBy === 'text' || state.sizeBy === 'edits') && history.status !== 'ready';
    const size = waiting ? (history.status === 'loading' || history.status === 'idle' ? 'Loading the sizes…' : 'This size needs the local API, so every node has the same size.') : note;
    if (state.mode === 'explore') {
      x.hint.innerHTML = `<span class="for-mouse">Double-click a node to open its connections. Drag to rearrange. Shift-click a second node to trace a path.</span><span class="for-touch">Tap a node to read it. Tap its + badge to open its connections.</span>${size ? ` <span class="pgx-size-note">${esc(size)}</span>` : ''}`;
    } else if (state.mode === 'records') {
      x.hint.textContent = 'Select a column to sort by it. Select a row to read the guideline.';
    } else {
      x.hint.textContent = '';
    }
  }

  function setMode(mode, { seed = null, quiet = false, hash = true } = {}) {
    if (!MODES.includes(mode)) return;
    state.mode = mode;
    const x = state.shell;
    if (!x) return;
    // In the Prompt lab each view of the graph has its own address, so a link can open it.
    const inGraphPart = document.body.classList.contains('view-lab') && document.body.dataset.labMode === 'graph';
    const address = mode === 'map' ? '#lab' : `#lab-${mode}`;
    // history in this file is the policy history, so the browser's own is named in full.
    if (hash && !quiet && inGraphPart && location.hash !== address) window.history.replaceState(null, '', address);
    x.wrap.dataset.graphMode = mode;
    x.bar.querySelectorAll('[data-graph-mode]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.graphMode === mode)));
    x.records.hidden = mode !== 'records';
    x.view.wrap.querySelectorAll('.policy-graph-zoom [data-scale]').forEach(button => {
      if (button.dataset.scale !== 'focus') button.disabled = mode === 'records';
    });
    state.hoverLink = null;
    if (mode !== 'explore') state.sim?.stop();
    updateHint();
    if (mode === 'explore') {
      if (seed || !state.shown.size) seedFrom(seed || G.focus);
      renderExplore({ force: true });
      wantHistory();
    } else if (mode === 'records') {
      renderRecords();
      wantHistory();
    }
    if (!quiet && G.view?.model) G.repaint();
  }

  // ---- Explore view: what is shown ---------------------------------------------

  function datumFor(id, fromId) {
    if (state.data.has(id)) return state.data.get(id);
    const v = G.view;
    const from = fromId ? state.data.get(fromId) : null;
    const turn = state.data.size * 2.399963;
    const datum = from
      ? { id, x: from.x + Math.cos(turn) * 26, y: from.y + Math.sin(turn) * 26 }
      : { id, x: v.width / 2 + Math.cos(turn) * (state.data.size ? 60 : 0), y: v.height / 2 + Math.sin(turn) * (state.data.size ? 60 : 0) };
    state.data.set(id, datum);
    return datum;
  }

  function reveal(id, fromId) {
    const g = graph();
    if (!g || !g.byId.has(id) || state.shown.has(id)) return false;
    state.shown.add(id);
    if (fromId && state.shown.has(fromId)) state.revealedBy.set(id, fromId);
    datumFor(id, fromId);
    return true;
  }

  function hiddenAround(id) {
    const g = graph();
    return g ? [...(g.adjacency.get(id) || [])].filter(other => !state.shown.has(other)) : [];
  }

  function openedFrom(id) {
    const out = new Set();
    const walk = from => state.revealedBy.forEach((by, child) => {
      if (by !== from || out.has(child)) return;
      out.add(child);
      walk(child);
    });
    walk(id);
    return out;
  }

  function seedFrom(id) {
    const g = graph();
    if (!g) return;
    const seed = id && g.byId.has(id) ? id : g.rootId;
    state.seed = g.byId.has(seed) ? seed : g.model.nodes[0]?.id || null;
    state.shown = new Set();
    state.revealedBy = new Map();
    state.data = new Map();
    state.zoomed = false;
    state.shell?.svg.classed('is-zoomed', false);
    if (!state.seed) return;
    reveal(state.seed, null);
    hiddenAround(state.seed).forEach(other => reveal(other, state.seed));
    const parent = g.parentOf.get(state.seed);
    if (parent) reveal(parent, state.seed);
  }

  function say(text) {
    if (state.shell) state.shell.live.textContent = text;
  }

  function toggleOpen(id) {
    const g = graph();
    if (!g || !state.shown.has(id)) return;
    const title = g.byId.get(id)?.title || id;
    const hidden = hiddenAround(id);
    if (hidden.length) {
      hidden.forEach(other => reveal(other, id));
      say(`Opened ${plural(hidden.length, 'connection')} of ${title}.`);
    } else {
      const keep = new Set([state.seed, G.focus, ...(state.path?.active?.ids || [])]);
      const drop = [...openedFrom(id)].filter(child => !keep.has(child));
      if (!drop.length) return;
      drop.forEach(child => {
        state.shown.delete(child);
        state.revealedBy.delete(child);
        state.data.delete(child);
      });
      say(`Folded away ${plural(drop.length, 'guideline')} opened from ${title}.`);
    }
    renderExplore({ force: true });
    G.repaint();
  }

  function openAll() {
    const g = graph();
    if (!g) return;
    // Open ring by ring, so that every node flies out of the one it hangs from.
    let grew = true;
    while (grew) {
      grew = false;
      [...state.shown].forEach(id => hiddenAround(id).forEach(other => { grew = reveal(other, id) || grew; }));
    }
    g.model.nodes.forEach(node => reveal(node.id, g.parentOf.get(node.id) || null));
    say(`All ${count(g.model.nodes.length)} guidelines are shown.`);
    renderExplore({ force: true });
    G.repaint();
  }

  function restart() {
    seedFrom(G.focus);
    say('Back to one guideline and its connections.');
    renderExplore({ force: true });
    G.repaint();
  }

  // ---- Explore view: drawing ----------------------------------------------------

  function sizeScale(g) {
    const compact = g.model.compact;
    const [low, high] = compact ? [13, 21] : [13, 27];
    const fixed = compact ? 15 : 16;
    const metric = {
      links: node => g.degree.get(node.id) || 0,
      text: node => charsNow(node.id),
      edits: node => { const record = historyFor(node.id); return record ? record.edits : null; }
    }[state.sizeBy];
    if (!metric) return () => fixed;
    const values = g.model.nodes.map(metric).filter(value => value != null);
    const top = values.length ? Math.max(...values) : 0;
    if (!top) return () => fixed;
    // Area, not radius, grows with the value. The floor keeps a small node easy to hit.
    const scale = d3.scaleSqrt().domain([0, top]).range([0, high]);
    return node => {
      const value = metric(node);
      return value == null ? low : Math.max(low, scale(value));
    };
  }

  // sideways above 1 makes two overlapping boxes part sideways more often than up and down.
  // Label boxes are wider than they are tall, so without it the picture grows into a column.
  function boxCollide(pad, sideways = 1) {
    let nodes = [];
    function force(alpha) {
      // The push does not fade with the layout's energy, so labels end up clear of each other.
      const push = Math.max(alpha, 0.45) * 0.9;
      for (let i = 0; i < nodes.length; i += 1) {
        const a = nodes[i];
        for (let j = i + 1; j < nodes.length; j += 1) {
          const b = nodes[j];
          const dx = (b.x + b.vx) - (a.x + a.vx);
          const dy = (b.y + b.vy + b.oy) - (a.y + a.vy + a.oy);
          const overlapX = (a.w + b.w) / 2 + pad - Math.abs(dx);
          const overlapY = (a.h + b.h) / 2 + pad - Math.abs(dy);
          if (overlapX <= 0 || overlapY <= 0) continue;
          if (overlapX < overlapY * sideways) {
            const shift = overlapX * push * (dx < 0 ? -1 : 1) / 2;
            a.vx -= shift;
            b.vx += shift;
          } else {
            const shift = overlapY * push * (dy < 0 ? -1 : 1) / 2;
            a.vy -= shift;
            b.vy += shift;
          }
        }
      }
    }
    force.initialize = list => { nodes = list; };
    return force;
  }

  function linkD(d) {
    const a = d.source;
    const b = d.target;
    if (d.lanes < 2) return `M${a.x.toFixed(1)},${a.y.toFixed(1)}L${b.x.toFixed(1)},${b.y.toFixed(1)}`;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const length = Math.hypot(dx, dy) || 1;
    const bend = (d.lane - (d.lanes - 1) / 2) * 30;
    const cx = (a.x + b.x) / 2 - (dy / length) * bend;
    const cy = (a.y + b.y) / 2 + (dx / length) * bend;
    return `M${a.x.toFixed(1)},${a.y.toFixed(1)}Q${cx.toFixed(1)},${cy.toFixed(1)} ${b.x.toFixed(1)},${b.y.toFixed(1)}`;
  }

  function fitTransform() {
    const v = G.view;
    const nodes = state.nodes;
    if (!nodes.length) return d3.zoomIdentity;
    let x0 = Infinity; let x1 = -Infinity; let y0 = Infinity; let y1 = -Infinity;
    nodes.forEach(d => {
      x0 = Math.min(x0, d.x - d.w / 2);
      x1 = Math.max(x1, d.x + d.w / 2);
      y0 = Math.min(y0, d.y + d.oy - d.h / 2);
      y1 = Math.max(y1, d.y + d.oy + d.h / 2);
    });
    const narrow = v.width < 560;
    const pad = narrow ? 16 : 30;
    // On a narrow canvas the name of the selected guideline sits on a strip at the foot.
    const foot = narrow ? 62 : 0;
    const k = Math.max(0.3, Math.min(1.15, (v.width - pad * 2) / Math.max(1, x1 - x0), (v.height - foot - pad * 2) / Math.max(1, y1 - y0)));
    return d3.zoomIdentity.translate(v.width / 2 - k * (x0 + x1) / 2, (v.height - foot) / 2 - k * (y0 + y1) / 2).scale(k);
  }

  function fit(animate) {
    const x = state.shell;
    if (!x || !state.nodes.length) return;
    const target = fitTransform();
    if (animate && G.motionOk()) x.svg.transition('fit').duration(380).call(x.zoom.transform, target);
    else x.svg.interrupt('fit').call(x.zoom.transform, target);
  }

  // While the layout settles, the camera follows it so that nothing drifts out of the frame.
  function follow() {
    const x = state.shell;
    if (!x || state.zoomed || state.dragging || !state.nodes.length) return;
    const now = d3.zoomTransform(x.svgNode);
    const target = fitTransform();
    const mix = 0.2;
    const k = now.k + (target.k - now.k) * mix;
    x.svg.interrupt('fit').call(x.zoom.transform, d3.zoomIdentity
      .translate(now.x + (target.x - now.x) * mix, now.y + (target.y - now.y) * mix).scale(k));
  }

  function tick() {
    const x = state.shell;
    if (!x) return;
    x.nodes.selectAll('g.pgx-node').attr('transform', d => `translate(${d.x.toFixed(1)},${d.y.toFixed(1)})`);
    x.links.selectAll('path.pgx-link, path.pgx-link-hit').attr('d', linkD);
    x.flows.selectAll('path.pgx-flow').attr('d', d => linkD(d.link));
    follow();
    if (!x.card.hidden) updateCard();
  }

  function renderExplore({ force = false } = {}) {
    const x = state.shell;
    const v = G.view;
    const g = graph();
    if (!x || !v || !g || state.mode !== 'explore') return;
    if (state.area !== G.area()) {
      state.area = G.area();
      state.path = null;
      renderPathBar();
      seedFrom(G.focus);
    }
    [...state.shown].forEach(id => {
      if (g.byId.has(id)) return;
      state.shown.delete(id);
      state.revealedBy.delete(id);
      state.data.delete(id);
    });
    if (!state.shown.size || !state.shown.has(state.seed)) seedFrom(G.focus && g.byId.has(G.focus) ? G.focus : null);
    // A guideline that is new in this version joins the picture when something shown links to it.
    g.model.nodes.forEach(node => {
      if (!node.isNew || state.shown.has(node.id)) return;
      const by = [...(g.adjacency.get(node.id) || [])].find(other => state.shown.has(other));
      if (by) reveal(node.id, by);
    });

    const compact = g.model.compact;
    const radius = sizeScale(g);
    const nodes = [...state.shown].map(id => {
      const node = g.byId.get(id);
      const d = datumFor(id, state.revealedBy.get(id));
      d.node = node;
      d.r = radius(node);
      d.reach = d.r * (node.kind === 'boundary' ? 1.3 : 1);
      d.hidden = hiddenAround(id).length;
      d.folds = !d.hidden && openedFrom(id).size > 0;
      // A digit node already shows its digit, as on the map.
      d.lines = compact || node.digit ? [] : G.wrapLabel(node.title, 18, 2);
      const labelWidth = d.lines.length ? Math.max(...d.lines.map(line => G.textWidth(line, G.LABEL_FONT))) + 8 : 0;
      const labelHeight = d.lines.length ? 8 + d.lines.length * 15 : 0;
      d.w = Math.max(d.reach * 2 + 8, labelWidth);
      d.h = d.reach * 2 + 8 + labelHeight;
      d.oy = labelHeight / 2;
      return d;
    });
    const links = g.links.filter(link => state.shown.has(link.sourceId) && state.shown.has(link.targetId))
      .map(link => ({ ...link, source: state.data.get(link.sourceId), target: state.data.get(link.targetId) }));
    const signature = `${v.width}x${v.height}|${compact}|${state.sizeBy}|${history.status}|${nodes.map(d => `${d.id}:${d.hidden}:${d.node.isNew ? 1 : 0}`).join(',')}|${links.map(link => link.key).join(',')}`;
    const changed = signature !== state.signature;
    state.signature = signature;
    state.nodes = nodes;
    state.links = links;
    if (!changed && !force) return;

    x.svg.attr('viewBox', `0 0 ${v.width} ${v.height}`).attr('aria-label', `Explore view of the policy graph ${G.version || ''}`.trim()).classed('is-compact', compact);
    x.zoom.extent([[0, 0], [v.width, v.height]]);

    const link = x.links.selectAll('g.pgx-link-group').data(links, d => d.key);
    link.exit().remove();
    const linkEnter = link.enter().append('g').attr('class', 'pgx-link-group');
    linkEnter.append('path').attr('class', 'pgx-link');
    linkEnter.append('path').attr('class', 'pgx-link-hit')
      .on('pointerenter', (event, d) => { if (event.pointerType !== 'touch') { state.hoverLink = d; updateCard(event); } })
      .on('pointermove', (event, d) => { if (state.hoverLink === d) updateCard(event); })
      .on('pointerleave', () => { state.hoverLink = null; updateCard(); });
    const allLinks = linkEnter.merge(link);
    allLinks.each(function(d) {
      const group = d3.select(this);
      group.select('.pgx-link').datum(d)
        .attr('class', `pgx-link ${d.kind}${d.isNew ? ' is-new' : ''}${d.synthetic ? ' is-inferred' : ''}`)
        .style('--pgx-w', d.confidence == null ? null : `${(1.1 + d.confidence * 0.9).toFixed(2)}px`);
      group.select('.pgx-link-hit').datum(d);
    });

    const node = x.nodes.selectAll('g.pgx-node').data(nodes, d => d.id);
    node.exit().remove();
    const nodeEnter = node.enter().append('g').attr('role', 'button').attr('aria-controls', 'policyGraphPanel');
    nodeEnter.append('circle').attr('class', 'pgx-hit');
    const body = nodeEnter.append('g').attr('class', 'pgx-body');
    body.append('circle').attr('class', 'pgx-halo');
    body.append('circle').attr('class', 'pgx-focus');
    body.append('path').attr('class', 'pgx-shape');
    body.append('g').attr('class', 'pgx-glyph');
    body.append('circle').attr('class', 'pgx-new');
    nodeEnter.append('text').attr('class', 'pgx-label').attr('text-anchor', 'middle');
    const badge = nodeEnter.append('g').attr('class', 'pgx-badge');
    badge.append('rect');
    badge.append('text').attr('text-anchor', 'middle').attr('dy', '.35em');
    badge
      .on('click', (event, d) => { event.stopPropagation(); toggleOpen(d.id); })
      .on('dblclick', event => event.stopPropagation());
    nodeEnter
      .on('pointerenter', (event, d) => { if (event.pointerType !== 'touch' && !state.dragging) G.setHover(d.id); })
      .on('pointerleave', () => G.setHover(null))
      .on('focus', function(event, d) { if (this.matches(':focus-visible')) G.setKeyFocus(d.id); })
      .on('blur', () => G.setKeyFocus(null))
      .on('click', (event, d) => {
        event.stopPropagation();
        if (event.shiftKey && G.focus && G.focus !== d.id && tracePath(G.focus, d.id)) return;
        G.select(d.id);
      })
      .on('dblclick', (event, d) => {
        event.stopPropagation();
        toggleOpen(d.id);
      });
    if (finePointer()) {
      nodeEnter.call(d3.drag()
        .filter(event => !event.button && !event.ctrlKey && event.type === 'mousedown')
        .on('start', (event, d) => { d.moved = false; })
        .on('drag', function(event, d) {
          if (!d.moved) {
            d.moved = true;
            state.dragging = true;
            state.sim?.alphaTarget(0.22).restart();
            d3.select(this).classed('is-dragging', true);
            G.setHover(null);
          }
          d.fx = event.x;
          d.fy = event.y;
        })
        .on('end', function(event, d) {
          state.dragging = false;
          d3.select(this).classed('is-dragging', false);
          state.sim?.alphaTarget(0);
          if (d.moved) d3.select(this).classed('is-pinned', true);
        }));
    }

    const allNodes = nodeEnter.merge(node)
      .attr('data-kind', d => d.node.kind)
      .attr('aria-label', d => `${d.node.title} (${d.id}), ${G.kindLabel(d.node.kind)}${d.hidden ? `, ${plural(d.hidden, 'more connection')} to open` : ''}`);
    allNodes.each(function(d) {
      const group = d3.select(this);
      group.attr('class', `pgx-node kind-${d.node.kind}${d.node.isNew ? ' is-new' : ''}${d.hidden ? ' has-more' : ''}${d.folds ? ' can-fold' : ''}${d.fx != null ? ' is-pinned' : ''}`);
      group.select('.pgx-hit').attr('r', Math.max(22, d.reach + 7));
      group.select('.pgx-halo').attr('r', d.reach + 10);
      group.select('.pgx-focus').attr('r', d.reach + 5);
      group.select('.pgx-shape').attr('d', G.shapePath(d.node.kind, d.r));
      group.select('.pgx-new').attr('r', d.node.isNew ? 4.5 : 0).attr('cx', -d.reach * 0.74).attr('cy', -d.reach * 0.74);
      const inside = compact ? String(d.node.key || '') : d.node.digit ? String(d.node.label) : '';
      const mark = inside ? `t${inside}|${Math.round(d.r)}` : `g${d.node.kind}|${Math.round(d.r)}`;
      const glyph = group.select('.pgx-glyph');
      if (glyph.attr('data-mark') !== mark) {
        glyph.attr('data-mark', mark).html(inside
          ? `<text text-anchor="middle" dy=".36em" style="font-size:${Math.round(Math.max(12, d.r * 0.92))}px">${esc(inside)}</text>`
          : `<g transform="scale(${(d.r / 12.5).toFixed(2)}) translate(-12,-12)">${GLYPHS[d.node.kind] || GLYPHS.other}</g>`);
      }
      const label = group.select('.pgx-label');
      const text = d.lines.join('\n');
      if (label.attr('data-text') !== text) {
        label.attr('data-text', text).selectAll('tspan').remove();
        d.lines.forEach((line, index) => label.append('tspan').attr('x', 0).attr('dy', index ? 15 : 0).text(line));
      }
      label.attr('y', d.reach + 17).style('display', d.lines.length ? null : 'none');
      const more = group.select('.pgx-badge');
      const words = d.hidden ? `+${d.hidden}` : '';
      const width = words.length > 2 ? 26 : 20;
      more.style('display', d.hidden ? null : 'none').attr('transform', `translate(${(d.reach * 0.8).toFixed(1)},${(-d.reach * 0.8).toFixed(1)})`);
      more.select('rect').attr('x', -width / 2).attr('y', -9).attr('width', width).attr('height', 18).attr('rx', 9);
      more.select('text').text(words);
    });

    state.sim?.stop();
    // The hierarchy holds the picture together. The other links only pull lightly, so that a
    // graph where everything is confused with everything does not collapse into a ball.
    const tree = d => d.kind === 'root-link' || d.kind === 'same-family';
    const wide = Math.max(0.5, Math.min(2, v.width / Math.max(1, v.height - (compact ? 62 : 0))));
    const sim = d3.forceSimulation(nodes)
      .force('link', d3.forceLink(links)
        .distance(d => (compact ? 40 : 66) + d.source.reach + d.target.reach + (tree(d) ? 0 : (compact ? 18 : 34)))
        .strength(d => (tree(d) ? 0.62 : 0.1)))
      .force('charge', d3.forceManyBody().strength(compact ? -260 : -540).distanceMax(compact ? 320 : 520))
      .force('box', boxCollide(compact ? 6 : 14, compact ? wide : wide * 1.9))
      // A wide canvas gets a wide picture: the pull towards the middle is stronger on the short side.
      .force('x', d3.forceX(v.width / 2).strength(0.05 / (wide * wide)))
      .force('y', d3.forceY(v.height / 2).strength(0.05 * wide * wide))
      .alphaDecay(0.042)
      .velocityDecay(0.36);
    state.sim = sim;
    if (G.motionOk() && G.isShown(x.canvas)) {
      sim.alpha(changed ? 0.85 : 0.3).on('tick', tick).on('end', () => { if (!state.zoomed) fit(true); });
    } else {
      sim.stop();
      for (let step = 0; step < 260; step += 1) sim.tick();
      tick();
      if (!state.zoomed) fit(false);
    }
    tick();
    paintExplore();
  }

  function paintExplore() {
    const x = state.shell;
    const info = state.paint;
    const g = graph();
    const v = G.view;
    if (!x || !info || !g || !v || state.mode !== 'explore') return;
    const id = info.id && state.shown.has(info.id) ? info.id : null;
    const near = id ? g.model.neighbors.get(id) || new Set() : new Set();
    const lit = info.lit && state.shown.has(info.lit) ? info.lit : null;
    const litSet = lit ? g.model.neighbors.get(lit) || new Set() : new Set();
    const path = state.path?.active || null;
    const onPath = new Set(path ? path.ids : []);
    const tabStop = (info.id && state.shown.has(info.id) && info.id) || (state.shown.has(g.rootId) ? g.rootId : state.seed);
    const linkGone = d => v.hiddenLinks.has(d.kind) || info.goneIds.has(d.sourceId) || info.goneIds.has(d.targetId);

    x.nodes.selectAll('g.pgx-node')
      .classed('selected', d => d.id === id)
      .classed('neighbor', d => d.id !== id && near.has(d.id))
      .classed('dimmed', d => (path ? !onPath.has(d.id) : !!id && !near.has(d.id)))
      .classed('hover-dim', d => !!lit && !litSet.has(d.id))
      .classed('is-lit', d => d.id === lit)
      .classed('is-filtered', d => info.goneIds.has(d.id))
      .classed('is-faded', d => info.fadedIds.has(d.id))
      .classed('search-hit', d => !!info.hits && info.hits.has(d.id))
      .classed('on-path', d => onPath.has(d.id))
      .attr('aria-hidden', d => (info.goneIds.has(d.id) ? 'true' : null))
      .attr('aria-pressed', d => String(d.id === id))
      .attr('tabindex', d => (d.id === tabStop ? 0 : -1));
    x.links.selectAll('path.pgx-link')
      .classed('trace', d => !path && !!id && (d.sourceId === id || d.targetId === id))
      .classed('dimmed', d => (path ? !path.keys.has(d.key) : !!id && d.sourceId !== id && d.targetId !== id))
      .classed('hover-trace', d => !!lit && (d.sourceId === lit || d.targetId === lit))
      .classed('hover-dim', d => !!lit && d.sourceId !== lit && d.targetId !== lit)
      .classed('is-filtered', linkGone)
      .classed('is-faded', d => info.fadedIds.has(d.sourceId) || info.fadedIds.has(d.targetId))
      .classed('on-path', d => !!path && path.keys.has(d.key));
    x.links.selectAll('path.pgx-link-hit').style('pointer-events', d => (linkGone(d) ? 'none' : null));
    x.svg.classed('has-selection', !!id).classed('has-hover', !!lit).classed('has-path', !!path).classed('has-search', !!info.hits);

    // Dots run along the links of the selection, away from it, or along the path in its order.
    const flows = [];
    state.links.forEach(link => {
      if (linkGone(link) || link.synthetic) return;
      if (path) {
        const index = path.steps.findIndex(step => step.key === link.key);
        if (index >= 0) flows.push({ key: link.key, link, reverse: link.sourceId !== path.ids[index] });
      } else if (id && (link.sourceId === id || link.targetId === id)) {
        flows.push({ key: link.key, link, reverse: link.targetId === id });
      }
    });
    const flow = x.flows.selectAll('path.pgx-flow').data(flows, d => d.key);
    flow.exit().remove();
    flow.enter().append('path').merge(flow)
      .attr('class', d => `pgx-flow ${d.link.kind}${d.reverse ? ' is-reverse' : ''}`)
      .attr('d', d => linkD(d.link));
  }

  // The same dots on the map, laid over its own links.
  function paintMap() {
    const v = G.view;
    const info = state.paint;
    if (!v?.model || !info) return;
    const path = state.path?.active || null;
    const onPath = new Set(path ? path.ids : []);
    v.nodes.selectAll('g.policy-node').classed('on-path', d => onPath.has(d.id)).classed('off-path', d => !!path && !onPath.has(d.id));
    v.links.selectAll('path.policy-link').classed('on-path', d => !!path && path.keys.has(d.key)).classed('off-path', d => !!path && !path.keys.has(d.key));
    v.svg.classed('has-path', !!path);
    let layer = v.viewport.select('g.pgx-flows');
    if (layer.empty()) layer = v.viewport.insert('g', 'g.policy-nodes').attr('class', 'pgx-flows').attr('aria-hidden', 'true');
    const flows = [];
    if (state.mode === 'map') {
      v.model.links.forEach(link => {
        if (v.hiddenLinks.has(link.kind) || info.goneIds.has(link.sourceId) || info.goneIds.has(link.targetId)) return;
        if (path) {
          const index = path.steps.findIndex(step => step.key === link.key);
          if (index >= 0) flows.push({ key: link.key, link, reverse: link.sourceId !== path.ids[index] });
        } else if (info.id && (link.sourceId === info.id || link.targetId === info.id)) {
          flows.push({ key: link.key, link, reverse: link.targetId === info.id });
        }
      });
    }
    const flow = layer.selectAll('path.pgx-flow').data(flows, d => d.key);
    flow.exit().remove();
    flow.enter().append('path').merge(flow)
      .attr('class', d => `pgx-flow ${d.link.kind}${d.reverse ? ' is-reverse' : ''}`)
      .attr('d', d => d.link.d);
  }

  function focusExplore(id) {
    const x = state.shell;
    if (!x) return;
    x.nodes.selectAll('g.pgx-node').attr('tabindex', d => (d.id === id ? 0 : -1))
      .filter(d => d.id === id).each(function() { this.focus({ preventScroll: true }); });
  }

  function onExploreKey(event) {
    const x = state.shell;
    if (!x || event.altKey || event.ctrlKey || event.metaKey) return;
    const from = event.target instanceof Element ? event.target.closest('g.pgx-node') : null;
    const datum = from ? d3.select(from).datum() : null;
    const steps = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    const hidden = G.view?.hiddenKinds || new Set();
    if (datum && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      G.select(datum.id);
    } else if (datum && (event.key === 'e' || event.key === 'E')) {
      event.preventDefault();
      toggleOpen(datum.id);
    } else if (datum && steps[event.key]) {
      event.preventDefault();
      const [sx, sy] = steps[event.key];
      let best = null;
      let bestScore = Infinity;
      state.nodes.forEach(other => {
        if (other.id === datum.id || hidden.has(other.node.kind)) return;
        const dx = other.x - datum.x;
        const dy = other.y - datum.y;
        const along = dx * sx + dy * sy;
        if (along < 6) return;
        const score = along + Math.abs(dx * sy - dy * sx) * 2.2;
        if (score < bestScore) { bestScore = score; best = other; }
      });
      if (best) focusExplore(best.id);
    } else if (event.key === 'Escape' && G.focus) {
      event.preventDefault();
      G.select(null);
    } else if (event.key === '+' || event.key === '=') {
      zoomBy(1.33);
    } else if (event.key === '-' || event.key === '_') {
      zoomBy(0.75);
    } else if (event.key === '0') {
      state.zoomed = false;
      x.svg.classed('is-zoomed', false);
      fit(true);
    }
  }

  function zoomBy(factor) {
    const x = state.shell;
    if (!x) return;
    state.zoomed = true;
    x.svg.classed('is-zoomed', true);
    (G.motionOk() ? x.svg.transition('fit').duration(220) : x.svg).call(x.zoom.scaleBy, factor);
  }

  function zoomHook(scale) {
    const x = state.shell;
    if (!x || state.mode === 'map') return false;
    if (state.mode === 'records') return true;
    if (scale === 'reset') {
      state.nodes.forEach(d => { d.fx = null; d.fy = null; });
      x.nodes.selectAll('g.pgx-node').classed('is-pinned', false);
      state.zoomed = false;
      x.svg.classed('is-zoomed', false);
      renderExplore({ force: true });
    } else if (scale === 'focus') {
      const d = G.focus ? state.data.get(G.focus) : null;
      if (!d || !state.shown.has(G.focus)) return true;
      const v = G.view;
      const k = 1.5;
      state.zoomed = true;
      x.svg.classed('is-zoomed', true);
      const target = d3.zoomIdentity.translate(v.width / 2 - k * d.x, v.height / 2 - k * d.y).scale(k);
      (G.motionOk() ? x.svg.transition('fit').duration(380) : x.svg).call(x.zoom.transform, target);
    } else {
      zoomBy(Number(scale));
    }
    return true;
  }

  // ---- the card: metadata on hover ----------------------------------------------

  function factRows(rows) {
    return `<dl class="pgx-card-facts">${rows.filter(Boolean).map(([name, value]) => `<div><dt>${esc(name)}</dt><dd>${value}</dd></div>`).join('')}</dl>`;
  }

  function nodeCard(id) {
    const g = graph();
    const node = g.byId.get(id);
    if (g.model.web && id !== g.rootId) return window.rushDigitWeb.tip(node);
    const raw = g.raw.get(id) || {};
    const links = linksOf(id, { recorded: true });
    const byKind = new Map();
    links.forEach(link => byKind.set(link.kind, (byKind.get(link.kind) || 0) + 1));
    const breakdown = G.LINK_KINDS.filter(([kind]) => byKind.has(kind)).map(([kind, label]) => `${byKind.get(kind)} ${LINK_COUNT_LABELS[kind] || label}`).join(' · ');
    wantHistory();
    const record = historyFor(id);
    const chars = charsNow(id);
    const health = window.rushNodeHealth?.[id];
    const hidden = state.mode === 'explore' ? hiddenAround(id).length : 0;
    const folds = state.mode === 'explore' && !hidden && openedFrom(id).size > 0;
    const since = record
      ? `since ${esc(record.first || '—')}${record.edits ? ` · edited in ${esc(record.lastEdit)}${record.edits > 1 ? ` and ${record.edits - 1} earlier` : ''}` : ' · never edited'}`
      : history.status === 'loading' || history.status === 'idle' ? esc(historyNote()) : '';
    const mouse = finePointer();
    const hint = hidden
      ? `${mouse ? 'Double-click' : 'Tap the + badge'} to open ${plural(hidden, 'more connection')}`
      : folds ? `${mouse ? 'Double-click' : 'Double-tap'} to fold its connections away` : '';
    const type = String(raw.node_type || G.kindLabel(node.kind)).replace(/_/g, ' ');
    return `<p class="pgx-card-kicker"><svg viewBox="-12 -12 24 24" aria-hidden="true"><path class="policy-node-shape" d="${G.shapePath(node.kind, 7)}"/></svg><span>${esc(type)}${raw.polarity ? ` · ${esc(raw.polarity)}` : ''}</span>${node.isNew && g.model.baseline ? '<b>Newest change</b>' : ''}</p>
      <p class="pgx-card-title">${esc(node.title)}</p>
      <p class="pgx-card-id">${esc(id)}</p>
      ${factRows([
        ['Links', `${count(links.length)}${breakdown ? `<span>${esc(breakdown)}</span>` : ''}`],
        since ? ['Policy', since] : null,
        chars != null ? ['Text', `${count(chars)} characters`] : null,
        raw.status ? ['Status', esc(raw.status)] : null,
        health?.label ? ['Run', esc(health.label)] : null
      ])}
      ${hint ? `<p class="pgx-card-hint">${esc(hint)}</p>` : ''}`;
  }

  function linkCard(link) {
    const g = graph();
    const a = g.byId.get(link.sourceId);
    const b = g.byId.get(link.targetId);
    const records = link.records || [];
    const types = [...new Set(records.map(edge => edgeLabel(edge.edge_type || edge.type)))];
    const bothWays = records.some(edge => edge.from === link.sourceId) && records.some(edge => edge.from === link.targetId);
    const one = records[0];
    const way = !records.length ? '' : bothWays ? 'recorded in both files' : `recorded in ${esc(g.byId.get(one.from)?.title || one.from)}`;
    const sources = [...new Set(records.map(edge => edge.provenance).filter(Boolean))];
    const versions = [...new Set(records.map(edge => shortVersion(edge.version)).filter(Boolean))];
    return `<p class="pgx-card-kicker"><i class="pgx-card-line ${link.kind}" aria-hidden="true"></i><span>${esc(kindOfLink(link.kind))}</span></p>
      <p class="pgx-card-title">${esc(G.truncate(a.title, 30))} and ${esc(G.truncate(b.title, 30))}</p>
      ${link.synthetic
        ? '<p class="pgx-card-hint">Taken from the parent named in the guideline file. No edge is recorded for it.</p>'
        : factRows([
          ['Type', `${esc(types.join(', ') || 'linked')}${way ? `<span>${way}</span>` : ''}`],
          ['Confidence', link.confidence == null ? 'not recorded' : esc(link.confidence.toFixed(2))],
          ['Source', sources.length ? esc(sources.join(', ')) : 'not recorded'],
          versions.length ? ['Since', esc(versions.join(', '))] : null
        ])}`;
  }

  function hideCard() {
    const x = state.shell;
    if (!x || x.card.hidden) return;
    x.card.hidden = true;
    x.card.dataset.for = '';
  }

  // Returns true when the card is taking the place of the map's small callout.
  function updateCard(pointer) {
    const x = state.shell;
    const v = G.view;
    const info = state.paint;
    const g = graph();
    if (!x || !v || !info || !g || state.mode === 'records') {
      hideCard();
      return false;
    }
    const compact = g.model.compact;
    const exploring = state.mode === 'explore';
    if (!exploring && compact) {
      hideCard();
      return false;
    }
    const width = x.canvas.clientWidth;
    const height = x.canvas.clientHeight;
    const svgNode = exploring ? x.svgNode : v.svgNode;
    const t = d3.zoomTransform(svgNode);
    const dots = exploring ? state.nodes.map(d => ({ id: d.id, x: d.x, y: d.y, r: d.reach })) : g.model.nodes.map(n => ({ id: n.id, x: n.x, y: n.y, r: n.halo }));
    let html = '';
    let kind = '';
    let anchor = null;
    let forKey = '';
    if (exploring && state.hoverLink && !info.lit) {
      const link = state.hoverLink;
      html = linkCard(link);
      kind = link.kind;
      forKey = `link:${link.key}`;
      const box = x.canvas.getBoundingClientRect();
      const a = state.data.get(link.sourceId);
      const b = state.data.get(link.targetId);
      anchor = pointer && pointer.clientX != null
        ? { x: pointer.clientX - box.left, y: pointer.clientY - box.top, reach: 14 }
        : x.card.dataset.for === forKey && x.card.dataset.at
          ? JSON.parse(x.card.dataset.at)
          : { x: t.applyX((a.x + b.x) / 2), y: t.applyY((a.y + b.y) / 2), reach: 14 };
    } else {
      const id = info.lit || (exploring && compact ? info.id : null);
      const dot = id ? dots.find(item => item.id === id) : null;
      if (!dot) {
        hideCard();
        return false;
      }
      html = nodeCard(id);
      kind = `kind-${g.byId.get(id).kind}`;
      forKey = `node:${id}`;
      anchor = { x: t.applyX(dot.x), y: t.applyY(dot.y), reach: dot.r * t.k + 12, id };
    }
    const card = x.card;
    const dock = (above = false) => {
      card.classList.add('is-docked');
      card.classList.toggle('is-above', above);
      card.style.left = '';
      card.style.top = '';
      return true;
    };
    const signature = `${forKey}|${history.status}|${G.version}|${state.shown.size}`;
    if (card.dataset.signature !== signature) {
      card.dataset.signature = signature;
      card.innerHTML = html;
    }
    card.dataset.for = forKey;
    card.dataset.at = JSON.stringify({ x: anchor.x, y: anchor.y, reach: anchor.reach });
    card.className = `pgx-card ${kind}`;
    card.hidden = false;
    if (width < 430) return dock();
    const w = card.offsetWidth;
    const h = card.offsetHeight;
    const linked = anchor.id ? g.model.neighbors.get(anchor.id) || new Set() : new Set();
    const spots = [
      { x: anchor.x + anchor.reach, y: anchor.y - h / 2 },
      { x: anchor.x - anchor.reach - w, y: anchor.y - h / 2 },
      { x: anchor.x - w / 2, y: anchor.y - anchor.reach - h },
      { x: anchor.x - w / 2, y: anchor.y + anchor.reach }
    ];
    // A rule's labeled images are what the reader points at. The card never hides one of them.
    const pictures = exploring ? [] : g.model.nodes.flatMap(node => G.pictureSpots(node).map(at => ({ x: t.applyX(at.x), y: t.applyY(at.y), half: at.half * t.k })));
    let best = null;
    let bestCost = Infinity;
    spots.forEach((raw, index) => {
      const x0 = Math.max(6, Math.min(width - w - 6, raw.x));
      const y0 = Math.max(6, Math.min(height - h - 6, raw.y));
      let cost = index * 0.6 + (Math.abs(x0 - raw.x) + Math.abs(y0 - raw.y)) * 0.03;
      if (pictures.some(at => at.x + at.half > x0 && at.x - at.half < x0 + w && at.y + at.half > y0 && at.y - at.half < y0 + h)) return;
      dots.forEach(dot => {
        const sx = t.applyX(dot.x);
        const sy = t.applyY(dot.y);
        const px = Math.max(x0, Math.min(sx, x0 + w));
        const py = Math.max(y0, Math.min(sy, y0 + h));
        if ((px - sx) ** 2 + (py - sy) ** 2 >= (dot.r * t.k + 3) ** 2) return;
        cost += dot.id === anchor.id ? 40 : linked.has(dot.id) ? 3 : 1;
      });
      if (cost < bestCost) {
        bestCost = cost;
        best = { x: x0, y: y0 };
      }
    });
    if (!best) {
      // The pictures leave no room for the card, so it becomes a strip at the foot, as on a phone, or at the top.
      dock();
      const strip = card.offsetHeight + 8;
      if (!pictures.some(at => at.y + at.half > height - strip)) return true;
      if (!pictures.some(at => at.y - at.half < strip)) return dock(true);
      hideCard();
      return false;
    }
    card.style.left = `${Math.round(best.x)}px`;
    card.style.top = `${Math.round(best.y)}px`;
    return true;
  }

  // ---- Records: every guideline as a table ---------------------------------------

  function renderRecords() {
    const x = state.shell;
    const g = graph();
    if (!x || !g || state.mode !== 'records') return;
    const info = state.paint || { goneIds: new Set(), hits: null, id: null };
    wantHistory();
    const ready = history.status === 'ready';
    const rules = g.model.nodes.filter(node => !node.extra);
    const rows = rules
      .filter(node => !info.goneIds.has(node.id) && (!info.hits || info.hits.has(node.id)))
      .map((node, index) => {
        const record = historyFor(node.id);
        return {
          node, index,
          key: index,
          title: node.title.toLowerCase(),
          kind: G.NODE_KINDS.indexOf(node.kind),
          links: g.degree.get(node.id) || 0,
          since: record ? history.versions.indexOf(record.first) : -1,
          sinceText: record ? record.first : '',
          edits: record ? record.edits : -1,
          chars: charsNow(node.id) ?? -1
        };
      });
    const { key, dir } = state.sort;
    rows.sort((a, b) => {
      const left = a[key];
      const right = b[key];
      const order = typeof left === 'string' ? G.naturalCompare(left, right) : left - right;
      return (order || a.index - b.index) * dir;
    });
    const pending = esc(historyNote());
    const head = COLUMNS.map(([name, label]) => {
      const sorted = state.sort.key === name;
      return `<th scope="col" class="pgx-col-${name}"${sorted ? ` aria-sort="${dir > 0 ? 'ascending' : 'descending'}"` : ''}><button type="button" data-sort="${name}">${esc(label)}<i aria-hidden="true"></i></button></th>`;
    }).join('');
    const body = rows.map(row => {
      const node = row.node;
      const selected = node.id === info.id;
      return `<tr data-node-id="${esc(node.id)}" class="kind-${node.kind}${selected ? ' is-selected' : ''}${node.isNew ? ' is-new' : ''}">
          <td class="pgx-col-key">${esc(node.key || '')}</td>
          <th scope="row" class="pgx-col-title"><button type="button" class="pgx-row-open" aria-pressed="${selected}">${esc(node.title)}</button><span>${breakable(node.id)}</span></th>
          <td class="pgx-col-kind"><span class="pgx-kind"><i aria-hidden="true"></i>${esc(G.kindLabel(node.kind))}</span></td>
          <td class="pgx-col-links">${count(row.links)}</td>
          <td class="pgx-col-since">${ready ? esc(row.sinceText || '—') : pending}</td>
          <td class="pgx-col-edits">${ready ? (row.edits >= 0 ? count(row.edits) : '—') : pending}</td>
          <td class="pgx-col-chars">${ready ? (row.chars >= 0 ? count(row.chars) : '—') : pending}</td>
        </tr>`;
    }).join('');
    const total = rules.length;
    const note = rows.length === total
      ? `${plural(total, 'guideline')} in ${esc(G.version || 'this version')}.`
      : `${count(rows.length)} of ${plural(total, 'guideline')} shown. The search and the legend switches filter this table too.`;
    x.records.innerHTML = `<div class="pgx-table-wrap" tabindex="0" role="region" aria-label="Guideline records">
        <table class="pgx-table"><caption class="ui-sr">Every guideline in ${esc(G.version || 'this version')} with its metadata</caption>
          <thead><tr>${head}</tr></thead><tbody>${body || `<tr><td colspan="${COLUMNS.length}" class="pgx-empty">No guideline matches.</td></tr>`}</tbody></table>
      </div>
      <p class="pgx-records-note">${note} Edits count the versions in which the file changed after it was added.</p>`;
  }

  // ---- the record in the details panel -------------------------------------------

  // A long id wraps after a dot or an underscore, not in the middle of a word.
  function breakable(id) {
    return esc(id).replace(/[._]/g, mark => `${mark}<wbr>`);
  }

  function fold(name, title, meta, body, open) {
    return `<details class="pgx-fold" data-fold="${name}"${open ? ' open' : ''}><summary><span>${esc(title)}</span>${meta ? `<em>${esc(meta)}</em>` : ''}</summary><div class="pgx-fold-body">${body}</div></details>`;
  }

  function connectionRows(id) {
    const g = graph();
    const rows = [];
    linksOf(id).forEach(link => {
      const otherId = link.sourceId === id ? link.targetId : link.sourceId;
      const other = g.raw.get(otherId);
      if (!other) return;
      if (link.synthetic) {
        rows.push({ other, out: link.sourceId === id, label: link.sourceId === id ? 'child of' : 'parent of', kind: link.kind, meta: 'from the parent field, no edge recorded' });
        return;
      }
      link.records.forEach(edge => {
        const out = edge.from === id;
        const inferred = (edge.edge_type || edge.type) === 'subtype_of_inferred';
        const type = inferred ? 'child of' : edgeLabel(edge.edge_type || edge.type);
        const score = Number(edge.confidence);
        if (inferred) {
          rows.push({ other, out, label: out ? type : 'parent of', kind: link.kind, meta: 'inferred from the parent field, no edge recorded', score: null });
          return;
        }
        const meta = [
          edge.confidence == null || !Number.isFinite(score) ? '' : `confidence ${score.toFixed(2)}`,
          edge.provenance ? `source ${edge.provenance}` : '',
          edge.version ? `since ${shortVersion(edge.version)}` : ''
        ].filter(Boolean).join(' · ');
        rows.push({ other, out, label: out ? type : `${type} (from there)`, kind: link.kind, meta: meta || 'no confidence or source recorded', score: Number.isFinite(score) && edge.confidence != null ? score : null });
      });
    });
    return rows;
  }

  // The cycles of the selected run that changed this guideline, each a link to its audit trail.
  function trailFold(id, open) {
    const list = window.rushAudit?.touches(id) || [];
    if (!list.length) return '';
    const run = list[0].run;
    const words = { added: 'added it', modified: 'edited it', removed: 'removed it' };
    const items = list.map(item => `<li class="${item.kept ? 'is-kept' : 'is-dropped'}"><button type="button" class="pgx-trail" data-trail-k="${esc(item.k)}">Iteration ${esc(item.k)}</button><span>${esc(words[item.change] || item.change)}, ${item.kept ? `kept as ${esc(item.version)}` : 'not kept'}</span></li>`).join('');
    const body = `<ol class="pgx-history pgx-trail-list">${items}</ol>
      <p class="pgx-quiet">Select an iteration to read its trail: the images, the votes, the edit and the gate's decision.</p>`;
    return fold('trail', run != null ? `In run #${run}` : 'In this run', plural(list.length, 'change'), body, open.has('trail'));
  }

  function historyBody(id) {
    const record = historyFor(id);
    if (!record) return `<p class="pgx-quiet">${esc(historyNote() || 'No history for this guideline.')}</p>`;
    const versions = history.versions;
    const top = Math.max(1, ...record.sizes.filter(value => value != null));
    const bars = versions.map((version, index) => {
      const size = record.sizes[index];
      const event = record.events.find(item => item.version === version);
      const height = size == null ? 0 : Math.max(8, Math.round((size / top) * 100));
      const what = size == null ? 'not in the policy' : `${count(size)} characters${event ? `, ${event.type}` : ''}`;
      return `<button type="button" class="pgx-spark-bar${event ? ` is-${event.type}` : ''}${version === G.version ? ' is-current' : ''}${size == null ? ' is-absent' : ''}" data-version="${esc(version)}" title="${esc(version)}: ${esc(what)}" aria-label="Show ${esc(version)}: ${esc(what)}"><i style="height:${height}%"></i></button>`;
    }).join('');
    const names = { added: 'Added', edited: 'Edited', removed: 'Removed', returned: 'Added again' };
    const events = record.events.map(event => {
      const changed = event.type === 'edited'
        ? `${event.text && event.fields ? 'text and fields' : event.text ? 'text' : 'fields'} · ${event.delta === 0 ? 'same length' : `${event.delta > 0 ? '+' : '−'}${plural(Math.abs(event.delta), 'character')}`}`
        : event.type === 'removed' ? 'no longer in the policy' : `${count(event.chars)} characters`;
      return `<li class="is-${event.type}"><button type="button" class="pgx-version" data-version="${esc(event.version)}"${event.version === G.version ? ' aria-current="true"' : ''}>${esc(event.version)}</button><span><b>${names[event.type]}</b> ${esc(changed)}</span></li>`;
    }).join('');
    const quiet = versions.length - record.events.length;
    const along = history.run != null ? `run #${history.run}` : '';
    return `${along ? `<p class="pgx-quiet pgx-along">Along ${esc(along)}: ${versions.map(esc).join(', ')}.</p>` : ''}
      <div class="pgx-spark" role="group" aria-label="Length of this guideline in each policy version${along ? ` of ${esc(along)}` : ''}">${bars}</div>
      <p class="pgx-quiet">Each bar is one policy version, by the length of this guideline. Select one to show that version.</p>
      <ol class="pgx-history">${events}</ol>
      ${quiet > 0 ? `<p class="pgx-quiet">Unchanged in ${plural(quiet, 'other version')}.</p>` : ''}`;
  }

  function fillRecord(node) {
    const slot = document.getElementById('policyNodeRecord');
    const g = graph();
    if (!slot) return;
    if (!node || !g || !g.byId.has(node.id)) {
      slot.innerHTML = '';
      return;
    }
    wantHistory();
    // The toggle event comes a moment after the fold moves, and the record can be filled again in
    // between (when the history or the file arrives), so the folds are read from the page first.
    slot.querySelectorAll('details[data-fold]').forEach(item => {
      if (item.open) state.folds.add(item.dataset.fold);
      else state.folds.delete(item.dataset.fold);
    });
    const open = state.folds;
    // Not data-node-id: the panel reads a click inside anything with that attribute as a jump to the node.
    slot.dataset.recordFor = node.id;
    if (state.trailAt !== node.id) {
      if (state.trailAt && !state.trailBack) {
        state.trail.push(state.trailAt);
        if (state.trail.length > 40) state.trail.shift();
      }
      state.trailAt = node.id;
      state.trailBack = false;
    }
    // Only a guideline of this graph can be gone back to (another demo or version may not have it).
    const backId = [...state.trail].reverse().find(id => id !== node.id && g.byId.has(id)) || '';
    const front = typeof node.markdown === 'string' ? parseFront(node.markdown) : null;
    const rawFront = typeof node.markdown === 'string' ? (/^\uFEFF?---\s*\n([\s\S]*?)\n---/.exec(node.markdown) || [])[1] || '' : '';
    const record = historyFor(node.id);
    const waiting = esc(historyNote());
    const chars = typeof node.markdown === 'string' && node.markdown ? G.stripLeadingMarkers(node.markdown).trim().length : charsNow(node.id);
    const connections = connectionRows(node.id);
    const facts = [
      ['Links', plural(g.degree.get(node.id) || 0, 'guideline')],
      // Along a run, the facts are the run's: it may have started from a version that had a history.
      history.run != null
        ? [`In run #${history.run}`, record ? (record.first === history.versions[0] ? `from its start, ${esc(record.first)}` : `added in ${esc(record.first || '—')}`) : waiting]
        : ['In the policy since', record ? esc(record.first || '—') : waiting],
      history.run != null
        ? ['Edited in the run', record ? (record.edits ? esc(record.lastEdit) : 'No') : waiting]
        : ['Last edited', record ? (record.edits ? esc(record.lastEdit) : 'Never') : waiting],
      ['Length', chars != null ? `${count(chars)} characters` : '…'],
      front?.status ? ['Status', esc(front.status)] : null,
      front?.coverage_weight != null ? ['Coverage weight', esc(front.coverage_weight)] : null
    ].filter(Boolean);

    const connectionList = connections.length
      ? `<ul class="pgx-conn">${connections.map(row => `<li>
            <span class="pgx-conn-type"><i class="policy-link-key ${row.kind}" aria-hidden="true"></i>${row.out ? '→' : '←'} ${esc(row.label)}</span>
            ${G.nodeChip(row.other)}
            <span class="pgx-conn-meta">${row.score != null ? `<i class="pgx-meter" aria-hidden="true"><i style="width:${Math.round(Math.max(0, Math.min(1, row.score)) * 100)}%"></i></i>` : ''}${esc(row.meta)}</span>
          </li>`).join('')}</ul>
          <p class="pgx-quiet">One row per recorded edge. An arrow to the right is written in this guideline's own file.</p>`
      : '<p class="pgx-quiet">No edge is recorded for this guideline.</p>';

    const targets = front?.coverage_target && typeof front.coverage_target === 'object' && !Array.isArray(front.coverage_target)
      ? Object.entries(front.coverage_target) : [];
    const anchors = Array.isArray(front?.source_anchors) ? front.source_anchors.filter(Boolean) : [];
    const examples = Array.isArray(front?.canonical_examples) ? front.canonical_examples.length : null;
    const fileBody = front
      ? `${targets.length ? `<p class="pgx-sub">Coverage targets</p><dl class="pgx-targets">${targets.map(([name, value]) => `<div><dt>${esc(name.replace(/_/g, ' '))}</dt><dd>${esc(value == null ? '—' : value)}</dd></div>`).join('')}</dl>` : ''}
          ${anchors.length ? `<p class="pgx-sub">Source anchors</p><ul class="pgx-anchors">${anchors.map(text => `<li>${esc(text)}</li>`).join('')}</ul>` : ''}
          <p class="pgx-quiet">${examples == null ? '' : `${plural(examples, 'canonical example')} listed. `}${front.version ? `The file is stamped ${esc(shortVersion(front.version))}.` : ''}</p>
          ${rawFront ? `<p class="pgx-sub">Front matter as written</p><pre class="pgx-raw" tabindex="0" aria-label="Front matter of the guideline file, as written">${esc(rawFront)}</pre>` : ''}`
      : '<p class="pgx-quiet">Loading the file…</p>';

    const others = g.model.nodes.filter(item => item.id !== node.id && !item.extra);
    const pathTo = state.path && state.path.from === node.id ? state.path.to : '';
    slot.innerHTML = `<dl class="pgx-facts">${facts.map(([name, value]) => `<div><dt>${esc(name)}</dt><dd>${value}</dd></div>`).join('')}</dl>
      <div class="pgx-actions">
        ${backId ? `<button type="button" id="pgxBack" data-back="${esc(backId)}" title="Back to ${esc(g.byId.get(backId).title)}">\u2190 Back</button>` : ''}

        <select id="pgxPathTo" aria-label="Trace the shortest path from this guideline to another">
          <option value="">Trace a path to…</option>
          ${others.map(item => `<option value="${esc(item.id)}"${item.id === pathTo ? ' selected' : ''}>${esc(item.key)} · ${esc(item.title)}</option>`).join('')}
        </select>
      </div>
      ${fold('links', 'Connection records', String(connections.length), connectionList, open.has('links'))}
      ${trailFold(node.id, open)}
      ${fold('history', 'History', record ? (record.edits ? plural(record.edits, 'edit') : 'no edits') : '', historyBody(node.id), open.has('history'))}
      ${fold('file', 'Coverage and sources', '', fileBody, open.has('file'))}`;
  }

  document.addEventListener('click', event => {
    const target = event.target instanceof Element ? event.target : null;
    const slot = target?.closest('#policyNodeRecord');
    if (!slot) return;
    const trail = target.closest('[data-trail-k]');
    if (trail) {
      event.stopPropagation();
      window.rushAudit?.open(Number(trail.dataset.trailK));
      return;
    }
    const version = target.closest('[data-version]');
    if (version) {
      event.stopPropagation();
      if (version.dataset.version !== G.version) G.pickVersion(version.dataset.version);
      return;
    }
    const back = target.closest('#pgxBack');
    if (back) {
      event.stopPropagation();
      // Everything after the guideline gone back to is dropped, so Back walks the trail one step at a time.
      const at = state.trail.lastIndexOf(back.dataset.back);
      state.trail.length = Math.max(0, at);
      state.trailBack = true;
      G.select(back.dataset.back);
      return;
    }
    if (target.closest('#pgxExploreHere')) {
      event.stopPropagation();
      setMode('explore', { seed: slot.dataset.recordFor });
      state.shell?.canvas.scrollIntoView({ behavior: G.motionOk() ? 'smooth' : 'auto', block: 'nearest' });
    }
  }, true);
  // toggle does not bubble, so it is caught on the way down.
  document.addEventListener('toggle', event => {
    const item = event.target instanceof Element ? event.target.closest('#policyNodeRecord details[data-fold]') : null;
    if (!item) return;
    if (item.open) state.folds.add(item.dataset.fold);
    else state.folds.delete(item.dataset.fold);
  }, true);
  document.addEventListener('change', event => {
    const select = event.target instanceof Element ? event.target.closest('#pgxPathTo') : null;
    if (!select) return;
    const from = select.closest('#policyNodeRecord')?.dataset.recordFor;
    if (select.value && from) tracePath(from, select.value);
    else clearPath();
  });

  // ---- hooks called by policy-graph.js --------------------------------------------

  window.rushGraphExplorer = {
    shell: buildShell,
    drawn() {
      if (state.path) {
        computePath();
        renderPathBar();
      }
      if (state.mode === 'explore') renderExplore();
      else if (state.mode === 'records') renderRecords();
      else if (state.area !== G.area()) {
        // Another demo: what was opened and traced belongs to the old graph.
        state.area = G.area();
        state.shown = new Set();
        state.data = new Map();
        state.revealedBy = new Map();
        state.path = null;
        renderPathBar();
      }
    },
    painted(info) {
      state.paint = info;
      const x = state.shell;
      if (!x) return false;
      if (state.path) {
        const before = state.path.active ? [...state.path.active.keys].join() : '';
        computePath();
        const after = state.path?.active ? [...state.path.active.keys].join() : '';
        if (before !== after) renderPathBar();
      }
      if (state.mode === 'explore') {
        // A guideline picked from the list, the search or a chip joins the picture.
        if (info.id && !state.shown.has(info.id)) {
          const g = graph();
          const by = g ? [...(g.adjacency.get(info.id) || [])].find(other => state.shown.has(other)) : null;
          if (reveal(info.id, by || state.seed)) renderExplore({ force: true });
        }
        paintExplore();
      } else if (state.mode === 'records') {
        renderRecords();
        x.view.wrap.querySelectorAll('.policy-graph-zoom [data-scale]').forEach(button => { button.disabled = true; });
      }
      paintMap();
      const carded = updateCard();
      return state.mode === 'map' ? carded : true;
    },
    linksMoved() {
      paintMap();
    },
    panel: fillRecord,
    zoom: zoomHook,
    pathTo(id) {
      return tracePath(G.focus, id);
    },
    setMode,
    get mode() { return state.mode; },
    tracePath,
    clearPath,
    openAll,
    state
  };

  // The graph may already be on the page when this file runs.
  if (G.view) {
    buildShell(G.view);
    if (G.view.model) G.repaint();
  }
})();

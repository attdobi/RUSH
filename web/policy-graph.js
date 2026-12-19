(() => {
  let selectGuideline;
  let currentPayload = null;
  let currentVersion = '';
  let currentFocus = null;
  let availableVersions = [];
  let graphRequest = 0;
  let followCatalog = true;
  const pendingPulseNodeIds = new Set();

  // The decision tree can link to loaded guidelines without sharing mutable
  // graph state. Offline placeholders lack source text and aren't link targets.
  function graphInfo() {
    if (!currentPayload) return null;
    return {
      version: currentPayload.version,
      ids: currentPayload.nodes.filter(node => node.markdown_loaded !== false).map(node => node.id)
    };
  }

  function notifyGraphChange() {
    window.dispatchEvent(new CustomEvent('rush-policy-graph-changed', { detail: graphInfo() }));
  }

  function activeDemo() {
    return typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
  }
  function isMnistDemo() {
    return activeDemo()?.id === 'mnist';
  }
  function policyGraphArea() {
    return activeDemo()?.policyGraph?.area || 'Generative_AI';
  }
  function policyGraphVersion() {
    return activeDemo()?.policyGraph?.version || currentVersion || 'v0.1';
  }
  function policyGraphRootId() {
    return activeDemo()?.policyGraph?.rootId || 'GA.root';
  }
  // Offline fallback for demos whose seed graph lives in the repo. When the
  // API is available, MNIST uses the same live /api/policy/* RL-loop path as
  // GenAI so proposals, accept/reject, and version stepping stay wired.
  function demoUsesLocalPolicyGraph() {
    return isMnistDemo() && !window.RUSH_API?.available;
  }
  function localPolicyBase() {
    const demo = activeDemo();
    if (!demo) return '';
    const path = demo.policyGraph?.path || 'policy-graph/MNIST_Digits/v0.1';
    return `../${path}`;
  }

  function qs(selector) {
    return document.querySelector(selector);
  }

  function esc(value) {
    return String(value ?? '').replace(/[&<>"']/g, char => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;'
    }[char]));
  }

  function status(message, isError = false) {
    rushApiStatus('#policyGraphStatus', message, isError);
  }

  function setUnavailable(message = 'Policy data is unavailable. The decision tree still works with synthetic examples.') {
    const wrap = qs('#policyGraphSvgWrap');
    if (wrap) wrap.innerHTML = `<div class="empty-state">${message}</div>`;
    status('Policy graph unavailable.', true);
  }

  function edgeSource(edge) {
    return String(edge.source || edge.source_node_id || '');
  }

  function edgeTarget(edge) {
    return String(edge.target || edge.target_node_id || edge.to || '');
  }

  function nodeIdFromPolicyFile(path) {
    return String(path || '').split('/').pop().replace(/\.md$/i, '');
  }

  // Ordered root-first parent chain (for the details-panel breadcrumb).
  function lineagePath(id, nodes) {
    const byId = new Map(nodes.map(n => [n.id, n]));
    const path = [];
    const seen = new Set();
    let cur = byId.get(id);
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      path.push(cur);
      cur = cur.parent && cur.parent !== cur.id ? byId.get(cur.parent) : null;
    }
    return path.reverse();
  }

  function promptVersionLabel(version = currentVersion) {
    return `Policy graph ${version || 'v_n'}`;
  }

  function truncate(text, max = 26) {
    const value = String(text || '');
    return value.length > max ? `${value.slice(0, max - 1)}…` : value;
  }

  function populateVersions(versions, selected) {
    const select = qs('#policyGraphVersion');
    if (!select) return;
    const list = (Array.isArray(versions) ? versions : [])
      .map(version => version?.version || version)
      .filter(Boolean);
    if (selected && !list.includes(selected)) list.push(selected);
    availableVersions = list;
    if (!list.length) {
      select.innerHTML = rushApiOptionHtml('', 'No policy versions yet', true);
      updateVersionStepper('');
      return;
    }
    select.innerHTML = list.map(version => rushApiOptionHtml(version, version, version === selected)).join('');
    select.value = selected || list[list.length - 1];
    updateVersionStepper(select.value);
  }

  function setupVersionStepper() {
    const prev = qs('#policyGraphPrevVersion');
    const next = qs('#policyGraphNextVersion');
    if (prev && prev.dataset.policyStepperReady !== 'true') {
      prev.dataset.policyStepperReady = 'true';
      prev.addEventListener('click', () => stepVersion(-1));
    }
    if (next && next.dataset.policyStepperReady !== 'true') {
      next.dataset.policyStepperReady = 'true';
      next.addEventListener('click', () => stepVersion(1));
    }
  }

  function stepVersion(delta) {
    const select = qs('#policyGraphVersion');
    if (!select || !availableVersions.length) return;
    const current = select.value || currentVersion || availableVersions[availableVersions.length - 1];
    const index = Math.max(0, availableVersions.indexOf(current));
    const nextIndex = index + delta;
    if (nextIndex < 0 || nextIndex >= availableVersions.length) return;
    select.value = availableVersions[nextIndex];
    select.dispatchEvent(new Event('change', { bubbles: true }));
    updateVersionStepper(select.value);
  }

  function updateVersionStepper(selected = currentVersion) {
    setupVersionStepper();
    const prev = qs('#policyGraphPrevVersion');
    const next = qs('#policyGraphNextVersion');
    const note = qs('#policyGraphNextNote');
    const list = availableVersions.filter(Boolean);
    const current = selected || qs('#policyGraphVersion')?.value || currentVersion || list[list.length - 1] || '';
    const index = list.indexOf(current);
    const hasPrevious = index > 0;
    const hasNext = index >= 0 && index < list.length - 1;
    if (prev) {
      prev.disabled = !hasPrevious;
      prev.textContent = hasPrevious ? `Previous: ${list[index - 1]}` : 'Previous';
    }
    if (next) {
      next.disabled = !hasNext;
      next.textContent = hasNext ? `Next: ${list[index + 1]}` : 'Next version';
      next.setAttribute('aria-label', hasNext ? `Load policy version ${list[index + 1]}` : 'Accept a proposal to create the next policy version');
    }
    if (note) {
      note.textContent = hasNext ? 'loaded version available' : 'accept a proposal to create the next version';
    }
  }

  async function loadPolicyVersionsForArea() {
    const fallbackVersion = policyGraphVersion();
    if (!window.RUSH_API?.available) {
      return { versions: [fallbackVersion], current: fallbackVersion };
    }
    try {
      const area = policyGraphArea();
      const payload = await rushApiGetJson(`/api/policy/versions?area=${encodeURIComponent(area)}`);
      const versions = Array.isArray(payload.versions) ? payload.versions : [];
      const current = payload.current || versions[versions.length - 1]?.version || versions[versions.length - 1] || fallbackVersion;
      return { versions: versions.length ? versions : [fallbackVersion], current };
    } catch (error) {
      return { versions: [fallbackVersion], current: fallbackVersion };
    }
  }

  // Drop any leading <!-- name.md --> markers a draft LLM echoed into a node so
  // the ---frontmatter--- block still starts at position 0 (mirrors the backend
  // strip_leading_markers in pipeline/policy_iterator.py).
  function stripLeadingMarkers(markdown) {
    return String(markdown || '').replace(/^(?:\s*<!--[\s\S]*?-->)+\s*/, '');
  }

  function stripFrontmatter(markdown) {
    return stripLeadingMarkers(markdown).replace(/^---\s*\n[\s\S]*?\n---\s*\n/, '').trim();
  }

  function parseFrontmatter(markdown) {
    const match = /^---\s*\n([\s\S]*?)\n---\s*\n?/.exec(stripLeadingMarkers(markdown));
    if (!match) return {};
    const fields = {};
    for (const line of match[1].split(/\r?\n/)) {
      const item = /^([A-Za-z0-9_-]+):\s*(.*)$/.exec(line);
      if (!item) continue;
      let value = item[2].trim();
      if (value === 'null') value = null;
      else value = value.replace(/^['"]|['"]$/g, '');
      fields[item[1]] = value;
    }
    return fields;
  }

  function markdownSection(markdown, heading) {
    const lines = stripFrontmatter(markdown).split(/\r?\n/);
    const start = lines.findIndex(line => line.trim().toLowerCase() === `## ${heading}`.toLowerCase());
    if (start < 0) return '';
    const end = lines.findIndex((line, index) => index > start && /^##\s+/.test(line.trim()));
    return lines.slice(start + 1, end < 0 ? undefined : end).join('\n').trim();
  }

  function cacheBustedUrl(url) {
    return typeof window.cacheBust === 'function' ? window.cacheBust(url) : url;
  }

  async function fetchNoStore(url) {
    return fetch(cacheBustedUrl(url), { cache: 'no-store' });
  }

  function inlineMarkdown(text) {
    return esc(text)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\[\[([^\]]+)\]\]/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em>$1</em>');
  }

  function renderMarkdown(markdown) {
    const lines = stripFrontmatter(markdown).split(/\r?\n/);
    const html = [];
    let listType = null;
    const closeList = () => {
      if (listType) html.push(`</${listType}>`);
      listType = null;
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeList();
        continue;
      }
      const heading = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (heading) {
        closeList();
        const level = Math.min(5, heading[1].length + 2);
        html.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
        continue;
      }
      const unordered = /^[-*]\s+(.+)$/.exec(trimmed);
      const ordered = /^\d+\.\s+(.+)$/.exec(trimmed);
      if (unordered || ordered) {
        const desired = ordered ? 'ol' : 'ul';
        if (listType !== desired) {
          closeList();
          listType = desired;
          html.push(`<${desired}>`);
        }
        html.push(`<li>${inlineMarkdown((unordered || ordered)[1])}</li>`);
        continue;
      }
      closeList();
      html.push(`<p>${inlineMarkdown(trimmed)}</p>`);
    }
    closeList();
    return html.join('') || '<p class="muted">No markdown body found.</p>';
  }

  function guidelineIndex(nodes) {
    if (!nodes.length) return '<h3>No matches</h3><p class="muted">Clear the search or change the relationship filter.</p>';
    const groups = new Map();
    for (const node of nodes) {
      const type = (node.node_type || 'Other').replaceAll('_', ' ');
      if (!groups.has(type)) groups.set(type, []);
      groups.get(type).push(node);
    }
    return `<div class="net-index"><h3>Guidelines <small>${nodes.length}</small><span>Links</span></h3>${Array.from(groups, ([type, items]) =>
      `<div class="lab-group"><h4>${esc(type)} · ${items.length}</h4>${items.map(item =>
        `<button type="button" data-node-id="${esc(item.id)}" data-kind="${item.kind}">
          <b>${esc(item.key)}</b><span>${esc(item.title || item.id)}</span><small title="Direct links">${item.degree}</small>
        </button>`
      ).join('')}</div>`).join('')}</div>`;
  }

  function connectionList(id, edges) {
    return edges.map(edge => {
      const outgoing = edge.sourceId === id;
      const other = outgoing ? edge.targetId : edge.sourceId;
      const item = currentPayload.nodes.find(n => n.id === other);
      const origin = edge.synthetic ? 'Inferred' : edge.provenance || 'Policy graph';
      return `<button type="button" data-node-id="${esc(other)}">
        <span>${outgoing ? '→' : '←'} ${esc(edge.kind.replaceAll('_', ' '))}</span>${esc(item.title || other)}
        <small>${esc(origin)} · ${esc(edge.version || currentVersion)}</small></button>`;
    }).join('');
  }

  function panelShell(node, markdownHtml, edges, canGoBack) {
    const clearButton = `<div class="net-actions">
      ${canGoBack ? '<button type="button" id="netBack">← Back</button>' : ''}
      <button id="policyGraphClear" type="button">All guidelines</button>
    </div>`;
    const lineage = lineagePath(node.id, currentPayload?.nodes || []);
    const crumbs = lineage.length > 1
      ? `<nav class="policy-crumbs" aria-label="Lineage to policy root">${lineage.map((n, i) =>
          i === lineage.length - 1
            ? `<span class="policy-crumb-current">${esc(truncate(n.title || n.id, 24))}</span>`
            : `<button type="button" class="policy-crumb" data-node-id="${esc(n.id)}">${esc(truncate(n.title || n.id, 24))}</button>`
        ).join('<span class="policy-crumb-sep" aria-hidden="true">›</span>')}</nav>`
      : '';
    // Node health for the selected run — published by experiment.js from the
    // per-cycle policy_blame tables (wrong✗/right✓ citations per node). Shown
    // only on click, only when the node was actually cited by wrong votes.
    const cycleVersion = qs('#experimentKgCycles')?.dataset.version;
    const health = cycleVersion === currentVersion && window.rushNodeHealth?.[node.id];
    const healthRow = health
      ? `<div><dt>Training citations · whole run</dt><dd title="${esc(health.tip || '')}">${esc(health.label || '')}</dd></div>`
      : '';
    const linked = `<details class="lab-group">
      <summary>Direct links (${edges.length})</summary>
      ${connectionList(node.id, edges) || '<p class="muted">No direct links in this filter.</p>'}
    </details>`;
    return `${clearButton}
      <div class="policy-node-kicker" data-kind="${RushPolicyNetwork.category(node)}">${esc(currentVersion)} · ${esc(node.id)}</div>
      <h3>${esc(node.title || node.id)}</h3>
      ${crumbs}
      <dl class="policy-node-meta">
        <div><dt>Type</dt><dd>${esc(node.node_type || 'unknown')}</dd></div>
        <div><dt>Polarity</dt><dd>${esc(node.polarity || 'mixed')}</dd></div>
        <div><dt>Status</dt><dd>${esc(node.status || 'Unknown')}</dd></div>
        ${healthRow}
      </dl>
      ${linked}
      <div id="policyNodeMarkdown" class="policy-node-markdown">${markdownHtml}</div>
      <p class="policy-node-file"><code>${esc(currentVersion)}/${esc(node.id)}.md</code></p>`;
  }

  function renderGuideline(node) {
    // Some files repeat the title already displayed above the metadata.
    const body = stripFrontmatter(node.markdown);
    const heading = /^#\s+(.+)$/m.exec(body);
    const header = /^---\s*\n([\s\S]*?)\n---\s*\n?/.exec(stripLeadingMarkers(node.markdown));
    const metadata = header ? `<details class="net-source"><summary>Source metadata</summary>
      <p>Policy bundle ${esc(currentVersion)}. The file retains its own version and coverage targets.</p>
      <pre>${esc(header[1])}</pre></details>` : '';
    return metadata + renderMarkdown(heading?.index === 0 && heading[1].trim() === node.title
      ? body.slice(heading[0].length) : body);
  }

  async function openPanel(node, edges, canGoBack) {
    const panel = qs('#policyGraphPanel');
    if (!panel || !node) return;
    const hasMarkdown = typeof node.markdown === 'string' && node.markdown.trim();
    const localMarkdownMissing = node.markdown_loaded === false;
    const initialMarkdown = hasMarkdown
      ? renderGuideline(node)
      : localMarkdownMissing
        ? '<p class="muted">No markdown body found.</p>'
        : '<p class="muted">Loading node markdown…</p>';
    panel.innerHTML = panelShell(node, initialMarkdown, edges, canGoBack);
    panel.scrollTop = 0;
    // Keep slow responses attached to their own selection, even after a second tap.
    const body = panel.querySelector('#policyNodeMarkdown');
    if (hasMarkdown || localMarkdownMissing) return;

    try {
      // Offline MNIST text is hydrated with the graph. API-backed guidelines
      // must come from the exact version displayed, even if connectivity changes.
      const version = currentPayload.version;
      const path = `/policy-graph/${encodeURIComponent(policyGraphArea())}/${encodeURIComponent(version)}/${encodeURIComponent(node.id)}.md`;
      const response = await fetchNoStore(path);
      if (!response.ok) throw new Error(`Markdown not found (${response.status})`);
      const markdown = await response.text();
      if (!body?.isConnected) return;
      node.markdown = markdown;
      body.innerHTML = renderGuideline(node);
    } catch (error) {
      if (body?.isConnected) body.innerHTML = `<p class="muted">${esc(error.message)}</p>`;
    }
  }

  function renderGraph(payload) {
    const wrap = qs('#policyGraphSvgWrap');
    if (!wrap) return;
    if (!window.d3) {
      setUnavailable('The graph library could not load. Reload the page to try again.');
      return;
    }
    currentVersion = payload.version;
    const ids = new Set(payload.nodes.map(node => node.id));
    const edges = payload.edges.map(e => ({
      ...e, sourceId: edgeSource(e), targetId: edgeTarget(e),
      kind: String(e.edge_type || e.type || 'related_to')
    })).filter(e => ids.has(e.sourceId) && ids.has(e.targetId) && e.sourceId !== e.targetId);
    qs('#policyGraphTitle').textContent = payload.title || promptVersionLabel();
    qs('#policyGraphBlurb').textContent = 'Select a guideline to explore its neighbors, sources and metadata.';
    selectGuideline = RushPolicyNetwork.mount({
      wrap, nodes: payload.nodes, edges, root: policyGraphRootId(), version: currentVersion, esc,
      index: guidelineIndex, inspect: openPanel, pulse: pendingPulseNodeIds,
      onFocus: id => { currentFocus = id; }
    });
    currentPayload = { ...payload, edges };
    notifyGraphChange();
  }

  function openPolicyNodeById(id) {
    const nodeId = String(id || '');
    if (!nodeId || !currentPayload) return false;
    const node = (currentPayload.nodes || []).find(item => item.id === nodeId);
    if (!node) return false;
    selectGuideline(nodeId);
    const panel = qs('#policyGraphPanel');
    // The hash router reveals the previously hidden graph before we scroll.
    const reveal = () => {
      if (location.hash !== '#policyEvolution' || !panel?.isConnected || currentFocus !== nodeId) return;
      panel.focus({ preventScroll: true });
      panel.scrollIntoView({ block: 'nearest' });
    };
    if (location.hash === '#policyEvolution') reveal();
    else {
      window.addEventListener('hashchange', reveal, { once: true });
      location.hash = 'policyEvolution';
    }
    return true;
  }

  window.rushOpenPolicyNode = openPolicyNodeById;
  window.rushPolicyGraphInfo = graphInfo;

  // Defensive backfill: ensure every node has a path to GA.root so the d3 view
  // never shows orphaned floats when a proposal-added node lands without an
  // explicit subtype_of edge in its frontmatter.
  function backfillParentEdges(payload) {
    const nodes = Array.isArray(payload?.nodes) ? payload.nodes : [];
    const edges = Array.isArray(payload?.edges) ? payload.edges : [];
    const nodeIds = new Set(nodes.map(n => n.id));
    const existing = new Set(edges.map(e => `${edgeSource(e)}\u2192${edgeTarget(e)}`));
    let addedExplicit = 0;
    let addedPrefix = 0;
    let addedRoot = 0;
    function add(from, to, kind) {
      const key = `${from}\u2192${to}`;
      if (from === to || !nodeIds.has(from) || !nodeIds.has(to) || existing.has(key)) return false;
      edges.push({ source: from, target: to, type: kind, synthetic: true });
      existing.add(key);
      return true;
    }
    function hasAnyEdge(id) {
      for (const edge of edges) {
        if (edgeSource(edge) === id || edgeTarget(edge) === id) return true;
      }
      return false;
    }
    nodes.forEach(node => {
      if (!node || node.id === 'GA.root') return;
      // 1. Honor explicit parent frontmatter when the target exists in this payload.
      if (node.parent && nodeIds.has(node.parent)) {
        if (add(node.id, node.parent, 'subtype_of_inferred')) addedExplicit += 1;
        return;
      }
      // 2. Fall back to id-prefix parent (drop dotted segments until something matches).
      const parts = String(node.id).split('.');
      let attached = false;
      for (let i = parts.length - 1; i > 0; i -= 1) {
        const candidate = parts.slice(0, i).join('.');
        if (nodeIds.has(candidate)) {
          if (add(node.id, candidate, 'subtype_of_inferred')) addedPrefix += 1;
          attached = true;
          break;
        }
      }
      if (attached) return;
      // 3. Last resort: attach to GA.root so no node ever floats on stage.
      if (!hasAnyEdge(node.id) && nodeIds.has('GA.root')) {
        if (add(node.id, 'GA.root', 'subtype_of_inferred')) addedRoot += 1;
      }
    });
    payload.edges = edges;
    if (addedExplicit || addedPrefix || addedRoot) {
      payload._backfilled_edges = { explicit: addedExplicit, prefix: addedPrefix, root: addedRoot };
    }
    return payload;
  }

  // Build a static payload for a demo that keeps its policy graph in the
  // repo. Reads edges.json for subtype_of edges, then adds virtual
  // confused_with edges from the active demo config so the boundary pairs
  // show up as dashed cross-links.
  async function loadStaticLocalGraph() {
    const demo = activeDemo();
    const base = localPolicyBase();
    const rootId = policyGraphRootId();
    const classes = Array.isArray(demo.classes) ? demo.classes : [];
    const nodeIdFor = typeof demo.classNodeId === 'function' ? demo.classNodeId : (c => `MD.digit.${c}`);
    const version = demo.policyGraph?.version || 'v0.1';
    const hydrateNodeFromMarkdown = async fallback => {
      const url = `${base}/${encodeURIComponent(fallback.id)}.md`;
      try {
        const response = await fetchNoStore(url);
        if (!response.ok) throw new Error(`Markdown not found (${response.status})`);
        const markdown = await response.text();
        const frontmatter = parseFrontmatter(markdown);
        return {
          ...fallback,
          ...frontmatter,
          id: frontmatter.id || fallback.id,
          title: frontmatter.title || fallback.title,
          node_type: frontmatter.node_type || fallback.node_type,
          polarity: frontmatter.polarity || fallback.polarity,
          parent: Object.prototype.hasOwnProperty.call(frontmatter, 'parent') ? frontmatter.parent : fallback.parent,
          version: frontmatter.version || fallback.version || version,
          markdown,
          markdown_body: stripFrontmatter(markdown),
          positive_criteria: markdownSection(markdown, 'Positive criteria'),
          distinguishing_features: markdownSection(markdown, 'Distinguishing features'),
          confused_with: markdownSection(markdown, 'Hard negatives / confusions'),
          markdown_loaded: true
        };
      } catch (error) {
        return {
          ...fallback,
          version: fallback.version || version,
          markdown: '',
          markdown_error: error.message,
          markdown_loaded: false
        };
      }
    };
    // 1) Fetch edges.json (subtype_of edges).
    let baseEdges = [];
    try {
      const url = `${base}/edges.json`;
      const response = await fetchNoStore(url);
      if (response.ok) baseEdges = await response.json();
    } catch (error) {
      baseEdges = [];
    }
    // 2) Build nodes from their live markdown files, falling back to stubs if missing.
    const nodeStubs = [
      { id: rootId, title: 'MNIST Digits — root', node_type: 'root', polarity: 'mixed', parent: null, version },
      ...classes.map(cls => ({
        id: nodeIdFor(cls),
        title: `Digit ${cls}`,
        node_type: 'digit_class',
        polarity: 'positive',
        parent: rootId,
        digit: cls,
        version
      }))
    ];
    const nodes = await Promise.all(nodeStubs.map(hydrateNodeFromMarkdown));
    // 3) Confused_with virtual edges from demos.js confusionPairs.
    const confusedEdges = (demo.confusionPairs || []).flatMap(entry => {
      const [a, b] = entry.pair || [];
      if (!a || !b) return [];
      return [{ source_node_id: nodeIdFor(a), target_node_id: nodeIdFor(b), edge_type: 'confused_with', provenance: 'demo config', synthetic: true }];
    });
    return {
      title: demo.sectionCopy?.policyGraphTitle || 'MNIST policy graph v0.1',
      version,
      available_versions: [version],
      nodes,
      edges: [...baseEdges, ...confusedEdges]
    };
  }

  async function loadGraph(version = '') {
    const request = ++graphRequest;
    const area = policyGraphArea();
    const local = demoUsesLocalPolicyGraph();
    // A version change immediately retires both the previous graph and its
    // citation targets, even if the new selection fails to load.
    currentPayload = null;
    currentFocus = null;
    currentVersion = version;
    const wrap = qs('#policyGraphSvgWrap');
    if (wrap) {
      wrap.replaceChildren();
      wrap.onkeydown = wrap.onfullscreenchange = null;
      wrap.classList.remove('net-large');
    }
    selectGuideline = null;
    const title = qs('#policyGraphTitle');
    if (title) title.textContent = version ? promptVersionLabel(version) : 'Policy graph';
    notifyGraphChange();
    if (!local && !window.RUSH_API?.available) {
      setUnavailable();
      return;
    }
    try {
      status('Loading policy graph…');
      const params = new URLSearchParams({ area });
      if (version) params.set('version', version);
      const payload = local
        ? await loadStaticLocalGraph()
        : await rushApiGetJson(`/api/policy/graph?${params}`);
      if (request !== graphRequest) return;
      if (!payload?.version || (version && payload.version !== version) ||
          (payload.area && payload.area !== area) || !Array.isArray(payload.nodes)) {
        throw new Error(`No matching graph for ${area} ${version}.`);
      }
      backfillParentEdges(payload);
      populateVersions(payload.available_versions || window.RUSH_API?.catalog?.policyVersions, payload.version);
      renderGraph(payload);
      if (!currentPayload) return;
      const backfilled = payload._backfilled_edges;
      const inferred = backfilled && backfilled.explicit + backfilled.prefix + backfilled.root;
      const backfillNote = inferred ? ` · ${inferred} inferred parent link${inferred === 1 ? '' : 's'}` : '';
      const source = local ? 'Loaded offline' : 'Loaded';
      status(`${source} ${payload.nodes.length} nodes, ${currentPayload.edges.length} links${backfillNote}.`);
    } catch (error) {
      if (request !== graphRequest) return;
      if (wrap) wrap.innerHTML = `<div class="empty-state">${esc(error.message)}</div>`;
      status(`Policy graph failed: ${error.message}`, true);
    }
  }

  async function initPolicyGraph(api) {
    // Subscribe before the first async call so a run or reviewer can pick a
    // version while the initial catalog is still in flight.
    qs('#policyGraphVersion')?.addEventListener('change', event => {
      followCatalog = false;
      loadGraph(event.target.value);
    });
    if (!api.available) {
      await loadGraph(policyGraphVersion());
      return;
    }
    const initialRequest = graphRequest;
    const versionPayload = await loadPolicyVersionsForArea();
    if (initialRequest !== graphRequest) return;
    populateVersions(versionPayload.versions, versionPayload.current);
    if (window.RUSH_API?.catalog) {
      window.RUSH_API.catalog.policyVersions = versionPayload.versions;
      window.RUSH_API.catalog.currentPolicyVersion = versionPayload.current;
    }
    const selected = qs('#policyGraphVersion')?.value || versionPayload.current || '';
    await loadGraph(selected);
  }

  rushApiOnReady(initPolicyGraph);
  window.addEventListener('rush-api-catalog', event => {
    if (!followCatalog) return;
    const versions = event.detail?.policyVersions || [];
    const latestItem = versions[versions.length - 1];
    const latest = event.detail?.currentPolicyVersion || latestItem?.version || latestItem || '';
    if (latest && latest !== currentVersion) loadGraph(latest);
  });
  window.addEventListener('rush-policy-accepted', event => {
    followCatalog = true;
    const files = [
      ...(Array.isArray(event.detail?.files_added) ? event.detail.files_added : []),
      ...(Array.isArray(event.detail?.files_changed) ? event.detail.files_changed : [])
    ];
    files.map(nodeIdFromPolicyFile).filter(Boolean).forEach(id => pendingPulseNodeIds.add(id));
  });
})();

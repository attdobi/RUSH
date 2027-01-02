(() => {
  // The graph is laid out for the canvas it is given, so one layout unit is one CSS pixel.
  // These sizes are used only while the Run view is hidden and the canvas has no size yet.
  const DEFAULT_WIDTH = 760;
  const DEFAULT_HEIGHT = 540;
  // Below this canvas width the nodes carry the picker's short keys instead of titles.
  const COMPACT_BELOW = 560;
  // How much of the ring around a rule its example pictures fill.
  const PICTURE_ARC = 0.88;
  // New nodes and links are marked against the nearest earlier version that this page has
  // already loaded. Set this to true to also request the preceding version's graph (one more
  // GET of /api/policy/graph) so that the marks are there on first load.
  const PREFETCH_BASELINE = false;
  const LABEL_FONT = '560 14px "Geist Variable", system-ui, sans-serif';
  const CALLOUT_FONT = '620 14.5px "Geist Variable", system-ui, sans-serif';
  const CALLOUT_ID_FONT = '500 12.5px "Geist Mono Variable", ui-monospace, monospace';
  const NODE_KINDS = ['root', 'theme', 'positive', 'boundary', 'exception', 'negative', 'provenance', 'other'];
  const LINK_KINDS = [
    ['root-link', 'belongs to the main question'],
    ['same-family', 'within one family'],
    ['cross-family', 'between families'],
    ['confused-with', 'often confused']
  ];
  const glyph = path => `<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`;
  const ICONS = {
    minus: glyph('<path d="M6 12h12"/>'),
    plus: glyph('<path d="M12 6v12M6 12h12"/>'),
    fit: glyph('<path d="M4 9V5h4M20 9V5h-4M4 15v4h4M20 15v4h-4"/>'),
    prev: glyph('<path d="m14 6-6 6 6 6"/>'),
    next: glyph('<path d="m10 6 6 6-6 6"/>'),
    close: glyph('<path d="m7 7 10 10M17 7 7 17"/>'),
    search: glyph('<circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5"/>'),
    target: glyph('<circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3"/>'),
    graph: glyph('<circle cx="12" cy="5.5" r="2.5"/><circle cx="5.5" cy="17.5" r="2.5"/><circle cx="18.5" cy="17.5" r="2.5"/><path d="m10.8 7.7-4 7.5m6.4-7.5 4 7.5M8 17.5h8"/>')
  };

  let currentPayload = null;
  let currentVersion = '';
  let currentFocus = null;
  let availableVersions = [];
  // Which run made each version, as the server read it from the runs: { run, from, change, of }.
  let made = {};
  let listed = new Set();
  let view = null;
  let loadToken = 0;
  let measureContext = null;
  const pendingPulseNodeIds = new Set();
  const versionMemo = new Map();
  // The replies of the server, by area and version. A version never changes.
  const payloads = new Map();
  // What the selected run changed to make each version (audit.js sets it): version -> { from, k,
  // run, added, edited, removed }. Where it is known, the graph marks the guidelines a cycle
  // added or edited, and "new" means new since the version that cycle started from.
  let growth = new Map();
  // The versions the picked run went through, base first: { area, run, versions }. Play follows
  // them while the version on show is one of them, so playback shows that run's growth.
  let lineage = null;
  // The newest version the catalog named last, so a catalog refresh can tell whether the graph was on it.
  // Playback steps the version picker forward on a timer. internal marks the picker changes it makes itself.
  const play = { on: false, timer: 0, internal: false };
  const PLAY_STEP_MS = 1900;

  // graph-explorer.js adds the metadata cards, the guideline record, path tracing and the
  // Explore and Records views. It is optional: without it every hook below returns undefined.
  function hook(name, ...args) {
    const target = window.rushGraphExplorer;
    if (!target || typeof target[name] !== 'function') return undefined;
    try {
      return target[name](...args);
    } catch (error) {
      console.error(`graph explorer ${name} failed`, error);
      return undefined;
    }
  }

  function activeDemo() {
    return typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
  }
  function isMnistDemo() {
    return policyGraphArea() === 'MNIST_Digits';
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

  // Other parts of the Prompt lab (the learning sandbox) follow the loaded graph through this event.
  function announce() {
    window.dispatchEvent(new CustomEvent('rush-policy-graph-changed'));
  }

  function setUnavailable(message = 'Local API not running — start <code>python scripts/rush_web_server.py</code> to load the policy graph.') {
    const wrap = qs('#policyGraphSvgWrap');
    if (wrap) wrap.innerHTML = `<div class="empty-state">${message}</div>`;
    status('Policy graph unavailable.', true);
    announce();
  }

  function motionOk() {
    return !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function isShown(element) {
    return !!(element && element.getClientRects().length);
  }

  function naturalCompare(a, b) {
    return String(a).localeCompare(String(b), 'en', { numeric: true, sensitivity: 'base' });
  }

  // The kind decides a node's colour and shape. The colours live in policy.css as tokens.
  function nodeKind(node) {
    const id = String(node.id || '');
    const type = String(node.node_type || '').toLowerCase();
    const polarity = String(node.polarity || '').toLowerCase();
    if (type === 'root' || id.endsWith('.root')) return 'root';
    if (/\.learned\.theme_\d+$/.test(id)) return 'theme';
    if (id.startsWith('MD.digit.') || type === 'digit_class') return 'positive';
    if (id.includes('.boundary.') || type === 'boundary') return 'boundary';
    if (id.includes('.exception.') || type === 'exception') return 'exception';
    if (id.includes('.negative.') || polarity === 'negative') return 'negative';
    if (id.includes('.provenance.') || type === 'provenance') return 'provenance';
    if (
      type === 'category' ||
      polarity === 'positive' ||
      id.includes('.scene_geometry.') ||
      id === 'GA.surface_texture' ||
      id.includes('.surface_texture.') ||
      id === 'GA.visual_artifacts' ||
      id.includes('.visual_artifacts.')
    ) return 'positive';
    return 'other';
  }

  function kindLabel(kind) {
    if (kind === 'root') return 'main question';
    if (kind === 'change') return 'rule';
    if (kind === 'positive') return isMnistDemo() ? 'digit' : 'rule';
    return kind;
  }

  function edgeSource(edge) {
    return String(edge.source || edge.source_node_id || '');
  }

  function edgeTarget(edge) {
    return String(edge.target || edge.target_node_id || edge.to || '');
  }

  function familyOf(id) {
    const parts = String(id || '').split('.');
    if (parts.length <= 2) return id;
    return `${parts[0]}.${parts[1]}`;
  }

  function linkClass(edge) {
    const type = String(edge.type || edge.edge_type || '').toLowerCase();
    if (type === 'confused_with') return 'confused-with';
    if ([edge.sourceId, edge.targetId].some(id => String(id).endsWith('.root'))) return 'root-link';
    return familyOf(edge.sourceId) === familyOf(edge.targetId) ? 'same-family' : 'cross-family';
  }

  function nodeIdFromPolicyFile(path) {
    return String(path || '').split('/').pop().replace(/\.md$/i, '');
  }

  function isDigitNode(node) {
    return isMnistDemo() && /^MD\.digit\.\d$/.test(String(node.id || ''));
  }

  function nodeLabel(node) {
    if (isMnistDemo()) {
      if (node.id === 'MD.root') return isLearned(currentPayload) ? node.title : 'Prompt root';
      if (node.digit) return String(node.digit);
      const digit = /^MD\.digit\.(\d)$/.exec(String(node.id || ''));
      if (digit) return digit[1];
    }
    // Human titles first: policy/SME partners read guideline names, not ids.
    // The id stays visible in the details panel kicker.
    return node.title || node.id || '?';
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

  function truncate(text, max = 26) {
    const value = String(text || '');
    return value.length > max ? `${value.slice(0, max - 1)}…` : value;
  }

  function textWidth(text, font) {
    if (!measureContext) measureContext = document.createElement('canvas').getContext('2d');
    if (!measureContext) return String(text).length * 7;
    measureContext.font = font;
    return measureContext.measureText(String(text)).width;
  }

  // Break a title into at most maxLines lines of about maxChars characters.
  function wrapLabel(text, maxChars = 18, maxLines = 2) {
    const words = String(text || '').trim().split(/\s+/).filter(Boolean);
    const lines = [];
    let line = '';
    let cut = false;
    for (const word of words) {
      const next = line ? `${line} ${word}` : word;
      // A stranded short word ("or", "and") stays with the word after it.
      if (!line || next.length <= maxChars || (line.length <= 3 && next.length <= maxChars + 4)) {
        line = next;
        continue;
      }
      if (lines.length === maxLines - 1) {
        line = next;
        cut = true;
        break;
      }
      lines.push(line);
      line = word;
    }
    if (line) lines.push(line);
    return lines.map((value, index) => {
      const last = index === lines.length - 1;
      if (value.length <= maxChars + 4 && !(last && cut)) return value;
      return `${value.slice(0, maxChars).replace(/[\s,;:(–—-]+$/, '')}…`;
    });
  }

  function populateVersions(versions, selected) {
    const select = qs('#policyGraphVersion');
    if (!select) return;
    const list = (Array.isArray(versions) ? versions : [])
      .map(version => version?.version || version)
      .filter(Boolean);
    // A loaded version that the list leaves out still gets an entry, so the field never shows another one.
    if (selected && list.length && !list.includes(selected)) list.push(selected);
    availableVersions = list;
    if (!list.length) {
      select.innerHTML = rushApiOptionHtml('', 'No policy versions yet', true);
      stopPlay();
      renderBar();
      return;
    }
    // The archive has a picker of its own graphs. Elsewhere the experiment sets the graph.
    select.innerHTML = list.filter(version => version === selected || (example ? exampleList().includes(version) : version === 'v0.0' ? !window.rushArchive : isOld(version) === window.rushArchive))
      .map(version => rushApiOptionHtml(version, versionName(version).replace(/^Version (\d+) of /, '$1/'), version === selected)).join('');
    select.value = selected || list[list.length - 1];
    renderBar();
  }

  // The versions on show are the run's own: what it began with, then each change it kept. The
  // policy it began with is in the path of every run, so it keeps the path it was reached from.
  let path = [];
  // An example from the archive goes through every graph up to the one it opens on, as one growth.
  const example = window.rushArchive ? window.rushLabExample : null;
  const exampleList = () => {
    const old = availableVersions.filter(other => other !== 'v0.0' && isOld(other));
    return old.slice(0, old.indexOf(example.graph) + 1);
  };
  function versionsWith(version) {
    if (example && exampleList().includes(version)) return exampleList();
    const run = made[version]?.run;
    if (run) {
      const kept = Object.keys(made).filter(other => made[other].run === run).sort((a, b) => made[a].change - made[b].change);
      path = [made[version].from, ...kept].filter(other => availableVersions.includes(other));
    } else if (!path.includes(version)) {
      path = lineageFor(version)?.versions || [version];
    }
    return path;
  }

  const isOld = version => (made[version] ? window.rushIsArchived(made[version].run) : version !== 'v0.0');
  // A graph is named by how far its run had come, and in the archive also by the run's date.
  function versionName(version) {
    if (example && exampleList().includes(version)) return `Version ${exampleList().indexOf(version) + 1} of ${exampleList().length}`;
    const { run, change, of } = made[version] || {};
    if (!change) {
      const [, draft] = /^v0\.(\d+)$/.exec(version || '') || [];
      return draft === '0' ? 'The simple question' : draft ? `Rules from an AI draft${draft === '1' ? '' : `, version ${draft}`}` : 'A graph without a run record';
    }
    if (!isOld(version)) return `${view?.model?.web || window.rushRunAudit?.policyParts?.(version).pairs ? 'Step' : 'Rule'} ${change} of ${of}`;
    const [, y, mo, d, h, mi] = /(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)/.exec(run).map(Number);
    return `${new Date(Date.UTC(y, mo - 1, d, h, mi)).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })} · change ${change} of ${of}`;
  }

  // ---- playback through the policy versions -------------------------------------

  // The bar under the drawing (grow-bar.js) and the line below it follow the version on show.
  function renderBar() {
    if (!view) return;
    const list = playList(), version = qs('#policyGraphVersion')?.value || currentVersion;
    const index = Math.max(0, list.indexOf(version));
    view.bar?.show({ steps: list.length, index, playing: play.on, name: version ? versionName(version) : '' });
    const note = growNote();
    if (view.note.innerHTML !== note) view.note.innerHTML = note;
  }

  // One line about the version on show: what it changed, and at the end of a run what the run changed
  // in all. The link opens the images, votes and checks behind the change.
  function growNote() {
    const model = view?.model;
    if (!model || !currentVersion) return '';
    const list = playList(), at = list.indexOf(currentVersion), last = at === list.length - 1;
    const trace = model.growth ? ` <button type="button" class="grow-trace" data-trace="${esc(model.growth.k)}" title="Open the images, votes, edit and checks behind this change">Trace this change <span aria-hidden="true">→</span></button>` : '';
    if (model.web) return model.web.view.note(model, list, at) + model.web.view.exampleLink(model) + trace;
    const name = `<b>${esc(versionName(currentVersion))}.</b>`;
    const count = (n, words) => `${n} ${words}${n === 1 ? '' : 's'}`;
    const rules = model.nodes.filter(node => node.kind !== 'theme');
    const titles = kind => rules.filter(node => node.grown === kind).map(node => `“${esc(node.title)}”`);
    const [added, edited] = [titles('added'), titles('edited')], removed = model.growth?.removed.length || 0;
    const few = (what, all) => (all.length > 2 ? `${what} ${count(all.length, 'rule')}` : all.length ? `${what} ${all.join(' and ')}` : '');
    const run = [few('added', added), few('reworded', edited), removed && `removed ${count(removed, 'rule')}`].filter(Boolean);
    const step = [run.join(', '), sinceTheStepBefore(model, versionMemo.get(memoKey(list[at - 1])), few)].filter(Boolean).join(' and ');
    const total = kind => rules.filter(node => node.learned === kind).length;
    const whole = [total('added') && `added ${count(total('added'), 'rule')}`, total('edited') && `reworded ${total('edited')}`].filter(Boolean).join(' and ');
    const said = last && list.length > 1 && whole ? `The run ${whole}.` : step ? `This step ${step}.` : !at && list.length > 1 ? 'Where the growth begins.' : '';
    return `${name} ${said}${trace}`;
  }

  // No run is known for the older steps. There the graph is compared with the one before it. A run names
  // its own changes, but it can have started from another graph than the step before. Then the rules that
  // are gone are named too.
  function sinceTheStepBefore(model, before, few) {
    if (!before) return '';
    const here = new Set(model.nodes.map(node => node.id)), name = title => `“${esc(title)}”`;
    const gone = [...before.names].filter(([id]) => !here.has(id)).map(([, title]) => name(title));
    if (model.growth) return model.growth.removed.length ? '' : few('took out', gone);
    const added = model.nodes.filter(node => !before.nodes.has(node.id) && node.kind !== 'theme').map(node => name(node.title));
    const renamed = model.nodes.filter(node => before.nodes.has(node.id) && before.names.get(node.id) !== node.title);
    const names = renamed.length > 1 ? `renamed ${renamed.length} rules` : renamed.map(node => `renamed ${name(before.names.get(node.id))} to ${name(node.title)}`).join('');
    return [[few('added', added), few('took out', gone)].filter(Boolean).join(names ? ', ' : ' and '), names].filter(Boolean).join(' and ') || 'kept the same rules, though their wording can have changed';
  }

  // The first use of the bar fetches the other steps, so that the drawing keeps up with it.
  let ahead = false;
  async function fetchAhead() {
    if (ahead || !window.RUSH_API?.available) return;
    ahead = true;
    const waiting = playList().filter(version => !payloads.has(memoKey(version)));
    const next = async () => {
      while (waiting.length) {
        const version = waiting.shift();
        try {
          const payload = backfillParentEdges(await graphPayload(version));
          payload.nodes?.forEach(node => { if (node.title) node.title = titled(node.title); });
          if (!versionMemo.has(memoKey(version))) buildModel(payload, DEFAULT_WIDTH);
          const list = playList();
          // Only now is it known what is new in the step on show.
          if (view?.model && !view.model.growth && list[list.indexOf(currentVersion) - 1] === version) draw({ animate: false });
          renderBar();
        } catch (error) { /* The step is fetched again when it is shown. */ }
      }
    };
    await Promise.all([next(), next(), next()]);
  }

  function pickVersion(version) {
    const select = qs('#policyGraphVersion');
    if (!select) return;
    play.internal = true;
    select.value = version;
    select.dispatchEvent(new Event('change', { bubbles: true }));
    play.internal = false;
    renderBar();
  }

  function startPlay() {
    const list = playList();
    const select = qs('#policyGraphVersion');
    if (!select || list.length < 2) return;
    play.on = true;
    // The film of the digits shows each step whole, not dimmed around a chosen one.
    if (view?.model?.web) applySelection(null);
    renderBar();
    // From the last version the playback starts over. From anywhere else it carries on.
    if (list.indexOf(select.value) >= list.length - 1) pickVersion(list[0]);
    else queuePlayStep(500);
  }

  function stopPlay() {
    window.clearTimeout(play.timer);
    if (!play.on) return;
    play.on = false;
    renderBar();
  }

  function queuePlayStep(delay = PLAY_STEP_MS) {
    window.clearTimeout(play.timer);
    if (!play.on) return;
    play.timer = window.setTimeout(() => {
      const list = playList();
      const index = list.indexOf(qs('#policyGraphVersion')?.value);
      if (!play.on || index < 0 || index >= list.length - 1 || !isShown(view?.canvas)) { stopPlay(); return; }
      pickVersion(list[index + 1]);
      // If the next version never arrives, give the button back.
      play.timer = window.setTimeout(stopPlay, 9000);
    }, delay);
  }

  function playAfterRender() {
    if (!play.on) return;
    const list = playList();
    if (list.indexOf(currentVersion) >= list.length - 1) stopPlay();
    else queuePlayStep();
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
      made = payload.made_by || {};
      listed = new Set(versions.map(version => version?.version || version));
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

  // [[node.id|label]] links to another guideline when that guideline is in this version.
  function wikiLink(body) {
    const cut = body.indexOf('|');
    const id = (cut < 0 ? body : body.slice(0, cut)).trim();
    const label = cut < 0 ? body : body.slice(cut + 1).trim();
    const known = (currentPayload?.nodes || []).some(node => esc(node.id) === id);
    return known
      ? `<button type="button" class="policy-inline-link" data-node-id="${id}" title="${id}">${label}</button>`
      : `<code>${body}</code>`;
  }

  function inlineMarkdown(text) {
    return esc(text)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\[\[([^\]]+)\]\]/g, (match, body) => wikiLink(body))
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em>$1</em>');
  }

  // The policy files hard-wrap their prose, so wrapped lines are joined into one paragraph
  // or one list item before they are shown.
  function renderMarkdown(markdown) {
    const lines = stripFrontmatter(markdown).split(/\r?\n/);
    const html = [];
    let listType = null;
    let items = [];
    let paragraph = [];
    const closeParagraph = () => {
      if (paragraph.length) html.push(`<p>${inlineMarkdown(paragraph.join(' '))}</p>`);
      paragraph = [];
    };
    const closeList = () => {
      if (listType) {
        html.push(`<${listType}>${items.map(item =>
          `<li${item.sub ? ' class="policy-md-sub"' : ''}>${inlineMarkdown(item.text)}</li>`).join('')}</${listType}>`);
      }
      listType = null;
      items = [];
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const indent = line.length - line.trimStart().length;
      if (!trimmed) {
        closeParagraph();
        closeList();
        continue;
      }
      const heading = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (heading) {
        closeParagraph();
        closeList();
        const level = Math.min(5, heading[1].length + 2);
        html.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
        continue;
      }
      const unordered = /^[-*]\s+(.+)$/.exec(trimmed);
      const ordered = /^\d+\.\s+(.+)$/.exec(trimmed);
      if (unordered || ordered) {
        closeParagraph();
        const desired = ordered ? 'ol' : 'ul';
        if (listType !== desired && !(listType && indent >= 2)) {
          closeList();
          listType = desired;
        }
        items.push({ text: (unordered || ordered)[1], sub: indent >= 2 });
        continue;
      }
      if (listType && indent >= 2 && items.length) {
        items[items.length - 1].text += ` ${trimmed}`;
        continue;
      }
      closeList();
      paragraph.push(trimmed);
    }
    closeParagraph();
    closeList();
    return html.join('') || '<p class="muted">No markdown body found.</p>';
  }

  function nodeChip(node) {
    return `<button type="button" class="policy-node-chip kind-${nodeKind(node)}" data-node-id="${esc(node.id)}" title="${esc(node.id)}"><i aria-hidden="true"></i><span>${esc(truncate(node.title || node.id, 38))}</span></button>`;
  }

  function sourceHref(node) {
    if (demoUsesLocalPolicyGraph()) return `${localPolicyBase()}/${encodeURIComponent(node.id)}.md`;
    const version = currentVersion || currentPayload?.version || policyGraphVersion();
    return `/policy-graph/${encodeURIComponent(policyGraphArea())}/${encodeURIComponent(version)}/${encodeURIComponent(node.id)}.md`;
  }

  // A learned graph holds a question and a few rules. It shows the words themselves, with no node to
  // look up first. The large graphs of earlier runs keep the search, the legend and the panel's details.
  const NAMED = 3;
  const isLearned = payload => {
    const nodes = payload?.nodes || [];
    return nodes.length > 0 && nodes.every(node => nodeKind(node) === 'root' || /\.learned\./.test(node.id));
  };
  // A graph with themes (pipeline/experiment/graph_themes.py) is read theme by theme, with an exception right below
  // the rule that it limits. A theme without a rule of its own is not in the text of the judges.
  const hasThemes = payload => (payload?.nodes || []).some(node => nodeKind(node) === 'theme');
  const linkedTo = (payload, id, type) => (payload.edges || []).filter(edge => edgeSource(edge) === id && edge.edge_type === type).map(edgeTarget);
  function readingOrder(payload) {
    const themes = payload.nodes.filter(node => nodeKind(node) === 'theme'), ids = new Set(themes.map(node => node.id));
    const rules = payload.nodes.filter(node => !ids.has(node.id) && nodeKind(node) !== 'root')
      .map(node => ({ node, limits: linkedTo(payload, node.id, 'exception_to')[0] }));
    return [null, ...themes].map(theme => ({
      theme,
      rules: rules.filter(({ node, limits }) => !limits && (theme ? node.parent === theme.id : !ids.has(node.parent)))
        .map(({ node }) => ({ node, exceptions: rules.filter(({ limits }) => limits === node.id) }))
    })).filter(group => group.rules.length);
  }
  // Digits: which two a rule tells apart, in the words that the judges get ("9 or 4: ").
  function leadOf(payload, node) {
    const digit = id => payload.nodes.find(item => item.id === id && nodeKind(item) === 'theme')?.title.split(' ').at(-1);
    const [own, other] = [node.parent, linkedTo(payload, node.id, 'confused_with')[0]].map(digit);
    return own && other ? `${own} or ${other}: ` : '';
  }
  const markdownPath = (id, version = currentVersion || currentPayload?.version || policyGraphVersion()) => (demoUsesLocalPolicyGraph()
    ? `${localPolicyBase()}/${encodeURIComponent(id)}.md`
    : `/policy-graph/${encodeURIComponent(policyGraphArea())}/${encodeURIComponent(version)}/${encodeURIComponent(id)}.md`);
  function rulesUnder(rules, fresh = new Set()) {
    const keys = nodeKeys(currentPayload.nodes, currentPayload);
    return `<ol>${rules.map(({ node, exceptions }) => `<li value="${esc(keys.get(node.id))}"><button type="button" data-node-id="${esc(node.id)}">${esc(node.title || node.id)}</button>${
      exceptions ? '' : '<span class="ui-chip">exception</span>'}${fresh.has(node.id) ? '<span class="ui-chip ui-chip--good">newest</span>' : ''}<p data-rule-words="${esc(node.id)}" data-rule-lead="${esc(leadOf(currentPayload, node))}"></p>${
      exceptions?.length ? rulesUnder(exceptions.map(({ node: limit }) => ({ node: limit })), fresh) : ''}</li>`).join('')}</ol>`;
  }
  // A theme has no text of its own. Its card lists its rules.
  function themeHtml(node) {
    const own = readingOrder(currentPayload).find(({ theme }) => theme?.id === node.id);
    return `<div class="policy-rules">${own ? rulesUnder(own.rules) : '<p class="muted">No rule of its own yet, so the judges do not read this heading.</p>'}</div>`;
  }
  function rulesHtml() {
    const nodes = currentPayload.nodes;
    const root = nodes.find(node => node.id === policyGraphRootId());
    if (view?.model?.web) return view.model.web.view.panel(view.model, root?.title);
    const rules = nodes.filter(node => node !== root);
    const fresh = growth.get(currentPayload.version)?.added || new Set();
    if (hasThemes(currentPayload)) return `<div class="policy-rules">
        <h3>What the judges read</h3>
        ${root ? `<p class="policy-rules-question">${esc(root.title)}</p>` : ''}
        ${readingOrder(currentPayload).map(({ theme, rules: own }) => `${theme ? `<h4><button type="button" data-node-id="${esc(theme.id)}">${esc(theme.title)}</button></h4>` : ''}${rulesUnder(own, fresh)}`).join('')}
      </div>`;
    return `<div class="policy-rules">
        <h3>What the judges read</h3>
        ${root ? `<p class="policy-rules-question">${esc(root.title)}</p>` : ''}
        ${rules.length ? `<ol>${rules.map(node => `<li><button type="button" data-node-id="${esc(node.id)}">${esc(node.title || node.id)}</button>${
          rules.length > 1 && fresh.has(node.id) ? '<span class="ui-chip ui-chip--good">newest</span>' : ''}<p data-rule-words="${esc(node.id)}"></p></li>`).join('')}</ol>` : '<p class="muted">No rules yet. The judges get only this question.</p>'}
      </div>`;
  }
  async function fillRules(panel) {
    const payload = currentPayload;
    await Promise.all([...panel.querySelectorAll('[data-rule-words]')].map(async (slot) => {
      const node = payload.nodes.find(item => item.id === slot.dataset.ruleWords);
      try {
        if (typeof node.markdown !== 'string') {
          const response = await fetchNoStore(markdownPath(node.id, payload.version));
          if (!response.ok) throw new Error('No file');
          node.markdown = await response.text();
        }
        slot.textContent = (slot.dataset.ruleLead || '') + inWords(stripFrontmatter(node.markdown).split('\n').filter(line => line.trim() && !line.startsWith('#')).join(' '));
        if (!slot.closest?.('.web-card')) slot.insertAdjacentHTML?.('afterend', picturesOf(node.markdown));
      } catch (error) { slot.remove(); }
    }));
  }

  // The images of a rule, where its run left them on record (change-images.js): all in its card, and a few
  // in the list of the rules that a run changed.
  function fillImages(panel) {
    if (demoUsesLocalPolicyGraph() || !window.rushChangeImages) return;
    const area = policyGraphArea(), version = currentPayload.version, again = () => { if (currentPayload?.version === version) fillImages(panel); };
    panel.querySelectorAll('[data-rule-images],[data-rule-few]').forEach((slot) => {
      const { ruleImages, ruleFew } = slot.dataset;
      slot.innerHTML = ruleFew ? window.rushChangeImages.few(area, version, ruleFew, again) : window.rushChangeImages.rule(area, version, ruleImages, again);
      // Keep the examples in view when a phone opens the card. The lineage
      // and source ID remain available below the examples.
      if (ruleImages && slot.querySelector('.rule-reference')) {
        const crumbs = panel.querySelector('.policy-panel-head .policy-crumbs');
        if (crumbs) slot.after(crumbs);
        const kicker = panel.querySelector('.policy-node-kicker');
        if (kicker) { kicker.title = ruleImages; kicker.textContent = 'Exception'; }
      }
    });
    const note = panel.querySelector('[data-rule-few-note]');
    if (note) note.hidden = !panel.querySelector('[data-rule-few] .photo');
  }

  function panelHint() {
    if (isLearned(currentPayload) || view?.model?.web) return rulesHtml();
    const rootId = policyGraphRootId();
    const hasRoot = (currentPayload?.nodes || []).some(node => node.id === rootId);
    // Where a run is on record, the rules that it added and reworded so far come first.
    const learned = kind => (view?.model?.nodes || []).filter(node => node.learned === kind);
    const list = (words, nodes) => (nodes.length ? `<h4>${words}</h4><ul>${nodes.map(node => `<li><button type="button" class="kind-${node.kind}" data-node-id="${esc(node.id)}"><i aria-hidden="true"></i><span>${esc(node.title)}</span></button><div data-rule-few="${esc(node.id)}"></div></li>`).join('')}</ul>` : '');
    const run = list('Added by the run', learned('added')) + list('Reworded by the run', learned('edited'));
    return `<div class="policy-panel-empty${run ? ' has-learned' : ''}">
        ${run ? `<div class="policy-panel-learned">${run}<p data-rule-few-note hidden>The images are some for which a judge named the rule as its reason. Green edge: every such answer was right. Red: none was.</p></div>` : ''}
        <span class="policy-panel-empty-mark">${ICONS.graph}</span>
        <h3>Read a rule</h3>
        <p class="muted">Select one in the graph to read it in full.</p>
        ${hasRoot ? `<button type="button" class="policy-panel-start" data-node-id="${esc(rootId)}">Open the main question</button>` : ''}
      </div>`;
  }

  // Other guidelines this one is linked to, grouped by the same link kinds as the legend.
  function linkedGroups(node) {
    const byId = new Map((currentPayload?.nodes || []).map(item => [item.id, item]));
    const groups = new Map();
    (view?.model?.links || []).forEach(link => {
      const other = link.sourceId === node.id ? link.targetId : link.targetId === node.id ? link.sourceId : '';
      if (!other || other === node.parent || !byId.has(other)) return;
      if (!groups.has(link.kind)) groups.set(link.kind, []);
      groups.get(link.kind).push(byId.get(other));
    });
    return LINK_KINDS.filter(([kind]) => groups.has(kind)).map(([kind, label]) => {
      const title = label.charAt(0).toUpperCase() + label.slice(1);
      return `<div class="wide"><dt><i class="policy-link-key ${kind}" aria-hidden="true"></i>${esc(title)}</dt><dd class="policy-chip-row">${groups.get(kind).map(nodeChip).join('')}</dd></div>`;
    }).join('');
  }

  function polarityChip(polarity) {
    const value = String(polarity || 'mixed');
    const tone = /negative/i.test(value) ? ' ui-chip--risk' : /positive/i.test(value) ? ' ui-chip--good' : '';
    return `<span class="ui-chip${tone}">${esc(value)}</span>`;
  }

  const CLEAR = `<button id="policyGraphClear" type="button" aria-label="Clear selection and return to full graph">${ICONS.close}<span>Clear selection</span></button>`;
  function panelShell(node, markdownHtml = '<p class="muted">Loading the guideline text…</p>') {
    const nodes = currentPayload?.nodes || [];
    const kind = nodeKind(node);
    const small = isLearned(currentPayload);
    const lineage = lineagePath(node.id, nodes);
    const crumbs = lineage.length > 1
      ? `<nav class="policy-crumbs" aria-label="Lineage to policy root">${lineage.map((n, i) =>
          i === lineage.length - 1
            ? `<span class="policy-crumb-current">${esc(truncate(n.title || n.id, 28))}</span>`
            : `<button type="button" class="policy-crumb" data-node-id="${esc(n.id)}">${esc(truncate(n.title || n.id, 28))}</button>`
        ).join('<span class="policy-crumb-sep" aria-hidden="true">›</span>')}</nav>`
      : '';
    const parent = node.parent ? nodes.find(item => item.id === node.parent) : null;
    // Node health for the selected run — published by experiment.js from the
    // per-cycle policy_blame tables (wrong✗/right✓ citations per node). Shown
    // only on click, only when the node was actually cited by wrong votes.
    const health = window.rushNodeHealth?.[node.id];
    const healthRow = health
      ? `<div class="wide"><dt>Run health</dt><dd title="${esc(health.tip || '')}">${esc(health.label || '')}</dd></div>`
      : '';
    const drawn = view?.model?.nodes.find(item => item.id === node.id);
    const newChip = drawn?.isNew && view?.model?.baseline
      ? '<span class="ui-chip ui-chip--good ui-chip--dot">Newest change</span>'
      : '';
    return `<header class="policy-panel-head">
        <div class="policy-panel-topline">
          <span class="policy-node-kicker kind-${kind}">${small ? (kind === 'root' ? 'The question' : kind === 'theme' ? 'Theme' : `Rule ${esc(drawn?.key || '')}`) : esc(node.id)}</span>
          ${CLEAR}
        </div>
        <h3>${esc(node.title || node.id)}</h3>
        ${small ? '' : crumbs}
      </header>
      <div data-rule-images="${esc(node.id)}"></div>
      <dl class="policy-node-meta">
        ${small ? newChip && `<div>${newChip}</div>` : `<div><dt>Type</dt><dd><span class="policy-kind-chip kind-${kind}"><svg viewBox="-12 -12 24 24" aria-hidden="true"><path class="policy-node-shape" d="${shapePath(kind, 7)}"/></svg>${esc(node.node_type || 'unknown')}</span>${newChip}</dd></div>
        <div><dt>Polarity</dt><dd>${polarityChip(node.polarity)}</dd></div>
        <div class="wide"><dt>Parent</dt><dd class="policy-chip-row">${parent ? nodeChip(parent) : esc(node.parent || '—')}</dd></div>
        ${linkedGroups(node)}`}
        ${healthRow}
      </dl>
      <div id="policyNodeRecord" class="policy-node-record"></div>
      <div id="policyNodeMarkdown" class="policy-node-markdown">${markdownHtml}</div>
      <p class="policy-node-file">Source: <a href="${esc(sourceHref(node))}" target="_blank" rel="noopener"><code>${esc(node.id)}.md</code></a></p>`;
  }

  // The labeled example pictures that a rule can come with.
  const inWords = text => window.rushStudyFormat?.inWords(text) ?? text;
  const titled = title => window.rushStudyFormat?.titled(title) ?? title;
  const picturesOf = markdown => window.rushStudyFormat?.picturesHtml(window.rushStudyFormat.picturesIn(markdown)) || '';

  function renderGuideline(node) {
    // Some files repeat the title already displayed above the metadata.
    const body = inWords(stripFrontmatter(node.markdown));
    const heading = /^#\s+(.+)$/m.exec(body);
    return renderMarkdown(heading?.index === 0 && titled(heading[1].trim()) === node.title
      ? body.slice(heading[0].length) : body) + picturesOf(node.markdown);
  }

  // A web of digits or of pairs has cards of its own. The list of records shows a rule's whole record, and its card leads there.
  async function openPanel(node, { whole = window.rushGraphExplorer?.mode === 'records' } = {}) {
    const panel = qs('#policyGraphPanel');
    if (!panel || !node) return;
    const own = whole && !node.extra ? null : view?.model?.web?.view.card(view.model, node.id);
    if (own) {
      panel.innerHTML = `<header class="policy-panel-head"><div class="policy-panel-topline"><span class="policy-node-kicker web-kind ${own.tone}">${own.name}</span>${CLEAR}</div></header>${own.html}`;
      panel.scrollTop = 0;
      panel.dataset.nodeId = node.id;
      fillRules(panel);
      return;
    }
    const hasMarkdown = typeof node.markdown === 'string' && node.markdown.trim();
    const localMarkdownMissing = demoUsesLocalPolicyGraph() && node.markdown_loaded === false;
    const isTheme = nodeKind(node) === 'theme';
    const initialMarkdown = isTheme ? themeHtml(node) : hasMarkdown
      ? renderGuideline(node)
      : localMarkdownMissing
        ? '<p class="muted">No markdown body found.</p>'
        : '<p class="muted">Loading node markdown…</p>';
    panel.innerHTML = panelShell(node, initialMarkdown);
    fillImages(panel);
    panel.scrollTop = 0;
    panel.dataset.nodeId = node.id;
    hook('panel', node);
    // Keep slow responses attached to their own selection, even after a second tap.
    const body = panel.querySelector('#policyNodeMarkdown');
    if (isTheme) fillRules(panel);
    if (isTheme || hasMarkdown || localMarkdownMissing) return;

    try {
      // Local-file demos (mnist) load static Markdown from the repo; GenAI keeps
      // the /policy-graph/... HTTP path served by the local API server.
      const response = await fetchNoStore(markdownPath(node.id));
      if (!response.ok) throw new Error(`Markdown not found (${response.status})`);
      const markdown = await response.text();
      node.markdown = markdown;
      if (body) body.innerHTML = renderGuideline(node);
      if (panel.dataset.nodeId === node.id) hook('panel', node);
    } catch (error) {
      if (body) body.innerHTML = `<p class="muted">${esc(error.message)}</p>`;
    }
  }

  function ancestorChain(id, nodes) {
    const byId = new Map(nodes.map(n => [n.id, n]));
    const chain = new Set();
    let cur = byId.get(id);
    while (cur && cur.parent && cur.parent !== cur.id) {
      if (chain.has(cur.parent)) break; // safety: avoid cycles
      chain.add(cur.parent);
      cur = byId.get(cur.parent);
    }
    return chain;
  }

  function descendantSet(id, nodes) {
    const byParent = new Map();
    nodes.forEach(n => {
      if (!n.parent) return;
      if (!byParent.has(n.parent)) byParent.set(n.parent, []);
      byParent.get(n.parent).push(n.id);
    });
    const out = new Set();
    const stack = [id];
    while (stack.length) {
      const cur = stack.pop();
      (byParent.get(cur) || []).forEach(child => {
        if (!out.has(child)) { out.add(child); stack.push(child); }
      });
    }
    // Fallback: also walk id-prefix descendants in case `parent` field is missing
    nodes.forEach(n => { if (n.id !== id && String(n.id).startsWith(`${id}.`)) out.add(n.id); });
    return out;
  }

  // ---- model: what is drawn -------------------------------------------------

  // Preserve actual MNIST digits and distinguish added boundary rules.
  function nodeKeys(nodes, payload) {
    const keys = new Map();
    let nextKey = 1;
    // With themes the numbers follow the text of the judges, and a theme goes by its name.
    if (hasThemes(payload)) readingOrder(payload).forEach(({ rules }) => rules.forEach(({ node, exceptions }) =>
      [node, ...exceptions.map(limit => limit.node)].forEach(({ id }) => keys.set(id, nextKey++))));
    nodes.forEach(d => {
      if (keys.has(d.id)) return;
      if (d.id === policyGraphRootId()) keys.set(d.id, isLearned({ nodes }) ? 'Q' : 'R');
      else if (nodeKind(d) === 'theme') keys.set(d.id, 'Theme');
      else if (isDigitNode(d)) keys.set(d.id, nodeLabel(d));
      else keys.set(d.id, (/^MD\.(?!learned\.)/.test(d.id) ? 'B' : '') + nextKey++);
    });
    return keys;
  }

  function memoKey(version) {
    return `${policyGraphArea()}\n${version}`;
  }

  async function graphPayload(version) {
    const key = memoKey(version), known = payloads.has(key);
    if (!known) {
      const params = new URLSearchParams();
      if (version) params.set('version', version);
      params.set('area', policyGraphArea());
      const reply = rushApiGetJson(`/api/policy/graph?${params.toString()}`);
      if (!version) return reply;
      payloads.set(key, reply);
      reply.catch(() => payloads.delete(key));
    }
    const payload = structuredClone(await payloads.get(key));
    // The list of versions can have grown since.
    if (known && availableVersions.length) payload.available_versions = availableVersions;
    return payload;
  }

  function baselineFor(version) {
    // A version that a run made is compared with the one before it in that run. The number before it
    // can belong to another run.
    if (made[version]) {
      const list = versionsWith(version), before = list[list.indexOf(version) - 1];
      const memo = versionMemo.get(memoKey(before));
      return memo ? { version: before, ...memo } : null;
    }
    const index = availableVersions.indexOf(version);
    for (let i = index - 1; i >= 0; i -= 1) {
      const memo = versionMemo.get(memoKey(availableVersions[i]));
      if (memo) return { version: availableVersions[i], ...memo };
    }
    return null;
  }

  // A digit graph that learned from labeled digits is drawn by a file of its own: with what it learned between
  // two digits (pair-web.js), or with every labeled digit as a node (digit-web.js).
  function webOf(payload) {
    for (const own of [window.rushPairWeb, window.rushDigitWeb]) {
      const woven = own?.weave(payload, playList());
      if (woven) return { ...woven, view: own };
    }
    return null;
  }

  function buildModel(payload, width) {
    // A phone has room for the names of two learned rules. More get the numbers of the list below.
    const compact = width < COMPACT_BELOW && !(isLearned(payload) && payload.nodes.length <= NAMED);
    const source = Array.isArray(payload.nodes) ? payload.nodes : [];
    const keys = nodeKeys(source, payload);
    // In a graph with themes an exception hangs from the rule that it limits, and that rule from its theme.
    const limits = new Map(hasThemes(payload) ? source.map(item => [item?.id, linkedTo(payload, item?.id, 'exception_to')[0]]).filter(([, rule]) => rule) : []);
    const seen = new Set();
    const nodes = [];
    source.forEach(item => {
      if (!item || seen.has(item.id)) return;
      seen.add(item.id);
      nodes.push({
        id: item.id,
        title: item.title || item.id,
        label: nodeLabel(item),
        parent: limits.get(item.id) || item.parent || null,
        kind: nodeKind(item),
        key: keys.get(item.id),
        digit: isDigitNode(item),
        // The labeled training images that the judges see with this rule stand around it.
        pictures: (Array.isArray(item.examples) ? item.examples : []).filter(picture => picture?.src)
      });
    });

    // Edges that join the same two nodes in the same way are drawn once.
    const linkMap = new Map();
    const web = webOf(payload);
    (Array.isArray(payload.edges) ? payload.edges : []).forEach(edge => {
      const from = edgeSource(edge);
      const to = edgeTarget(edge);
      if (from === to || !seen.has(from) || !seen.has(to) || (limits.has(from) && to !== limits.get(from))) return;
      const kind = linkClass({ ...edge, sourceId: from, targetId: to });
      const [a, b] = naturalCompare(from, to) <= 0 ? [from, to] : [to, from];
      const key = `${a}\u2194${b}\u2194${kind}`;
      if (!linkMap.has(key)) linkMap.set(key, { key, pair: `${a}\u2194${b}`, sourceId: a, targetId: b, kind });
    });
    if (web) web.view.extend({ nodes, links: linkMap }, web, policyGraphRootId(), (from, to, kind, tone) => {
      const pair = [from, to].sort(naturalCompare).join('\u2194'), key = `${pair}\u2194${kind}`;
      if (!linkMap.has(key)) linkMap.set(key, { key, pair, sourceId: from, targetId: to, kind, tone });
    });
    const order = new Map([...(web ? web.view.LINKS : []), ...LINK_KINDS.map(([kind]) => kind)].map((kind, index) => [kind, index]));
    const links = [...linkMap.values()].sort((a, b) => order.get(a.kind) - order.get(b.kind));
    const pairCount = new Map();
    links.forEach(link => {
      link.lane = pairCount.get(link.pair) || 0;
      pairCount.set(link.pair, link.lane + 1);
    });
    links.forEach(link => { link.lanes = pairCount.get(link.pair); });

    const neighbors = new Map(nodes.map(node => [node.id, new Set([node.id])]));
    links.forEach(link => {
      neighbors.get(link.sourceId).add(link.targetId);
      neighbors.get(link.targetId).add(link.sourceId);
    });

    const rules = nodes.filter(node => !node.extra), nodeIds = new Set(rules.map(node => node.id));
    const linkKeys = new Set(links.map(link => link.key));
    if (payload.version) versionMemo.set(memoKey(payload.version), { nodes: nodeIds, links: linkKeys, names: new Map(rules.map(node => [node.id, node.title])) });
    let grown = payload.version ? growth.get(payload.version) || null : null;
    if (grown && grown.area && grown.area !== policyGraphArea()) grown = null;
    const learned = learnedSoFar(payload.version);
    nodes.forEach(node => { node.learned = learned.added.has(node.id) ? 'added' : learned.edited.has(node.id) ? 'edited' : ''; });
    nodes.forEach(node => {
      node.grown = grown ? (grown.added.has(node.id) ? 'added' : grown.edited.has(node.id) ? 'edited' : '') : '';
    });
    if (grown) {
      // A labeled digit is as new as the rule that shows it.
      nodes.forEach(node => { node.isNew = node.extra ? Boolean(node.rules?.every(id => grown.added.has(id))) : node.grown === 'added'; });
      const added = new Set(nodes.filter(node => node.isNew).map(node => node.id));
      links.forEach(link => { link.isNew = added.has(link.sourceId) || added.has(link.targetId); });
      return { nodes, links, neighbors, compact, web, baseline: added.size ? grown.from : '', growth: grown };
    }
    const baseline = payload.version ? baselineFor(payload.version) : null;
    let marked = 0;
    if (baseline) {
      nodes.forEach(node => { node.isNew = node.extra ? Boolean(node.rules?.every(id => !baseline.nodes.has(id))) : !baseline.nodes.has(node.id); marked += node.isNew ? 1 : 0; });
      links.forEach(link => { link.isNew = !baseline.links.has(link.key); marked += link.isNew ? 1 : 0; });
    }
    return { nodes, links, neighbors, compact, web, baseline: baseline && marked ? baseline.version : '', growth: null };
  }

  // ---- layout ---------------------------------------------------------------

  function shapePath(kind, r) {
    const f = value => Math.round(value * 100) / 100;
    if (kind === 'boundary') {
      const s = f(r * 1.3);
      return `M0,${-s}L${s},0L0,${s}L${-s},0Z`;
    }
    if (kind === 'exception') {
      const s = f(r * 0.94);
      const c = f(s * 0.36);
      return `M${-s + c},${-s}H${s - c}Q${s},${-s} ${s},${-s + c}V${s - c}Q${s},${s} ${s - c},${s}H${-s + c}Q${-s},${s} ${-s},${s - c}V${-s + c}Q${-s},${-s} ${-s + c},${-s}Z`;
    }
    if (kind === 'negative' || kind === 'provenance') {
      const sides = kind === 'negative' ? 6 : 5;
      const s = r * (kind === 'negative' ? 1.12 : 1.18);
      const turn = kind === 'negative' ? 0 : -Math.PI / 2;
      const points = d3.range(sides).map(i => {
        const angle = turn + (i / sides) * Math.PI * 2;
        return `${f(Math.cos(angle) * s)},${f(Math.sin(angle) * s)}`;
      });
      return `M${points.join('L')}Z`;
    }
    return `M${-r},0A${r},${r} 0 1,0 ${r},0A${r},${r} 0 1,0 ${-r},0Z`;
  }

  // Tree links and links to the root are straight. The rest bow towards the centre and
  // swing around the root, so a pair on opposite sides of the ring does not run through it.
  function linkCurve(link, a, b, layout) {
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    const length = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const lane = (link.lane - (link.lanes - 1) / 2) * 18;
    const tree = layout.parentOf.get(link.sourceId) === link.targetId || layout.parentOf.get(link.targetId) === link.sourceId;
    if (tree || link.sourceId === layout.rootId || link.targetId === layout.rootId) {
      return { x: mx - ((b.y - a.y) / length) * lane, y: my + ((b.x - a.x) / length) * lane };
    }
    let nx = mx - layout.cx;
    let ny = my - layout.cy;
    const distance = Math.hypot(nx, ny);
    if (distance < 1) {
      nx = -(b.y - a.y) / length;
      ny = (b.x - a.x) / length;
    } else {
      nx /= distance;
      ny /= distance;
    }
    const bow = Math.max(-Math.min(distance * 0.42, length * 0.22), 2 * (layout.clearance - distance)) + lane;
    return { x: mx + nx * bow, y: my + ny * bow };
  }

  function linkPath(link, a, b, layout) {
    if (layout.path) return layout.path(link, a, b, layout);
    const f = value => Math.round(value * 10) / 10;
    const c = linkCurve(link, a, b, layout);
    return `M${f(a.x)},${f(a.y)}Q${f(c.x)},${f(c.y)} ${f(b.x)},${f(b.y)}`;
  }

  // A radial tree. Every guideline without children sits on the outer ring, families sit
  // inside it, and the root is in the middle. A boundary or exception that belongs to one
  // guideline sits just outside that guideline, so the ring keeps its shape when a version
  // adds one. The layout is a pure function of the node ids and the canvas size: the same
  // version always lands in the same place.
  function computeLayout(model, width, height) {
    if (model.web) return model.web.view.layout(model, width, height, policyGraphRootId());
    const { nodes, links, compact } = model;
    const byId = new Map(nodes.map(node => [node.id, node]));
    const root = byId.get(policyGraphRootId()) || nodes.find(node => node.kind === 'root') || null;
    const rootId = root ? root.id : '\u0000root';

    const parentOf = new Map();
    nodes.forEach(node => {
      if (node.id === rootId) return;
      let parent = node.parent && node.parent !== node.id && node.parent !== rootId && byId.has(node.parent) ? node.parent : null;
      if (!parent) {
        const parts = String(node.id).split('.');
        for (let i = parts.length - 1; i > 0 && !parent; i -= 1) {
          const candidate = parts.slice(0, i).join('.');
          if (candidate !== rootId && candidate !== node.id && byId.has(candidate)) parent = candidate;
        }
      }
      parentOf.set(node.id, parent || rootId);
    });
    // A parent chain that loops back on itself hangs from the root instead.
    nodes.forEach(node => {
      const seen = new Set([node.id]);
      let cur = parentOf.get(node.id);
      while (cur && cur !== rootId) {
        if (seen.has(cur)) { parentOf.set(node.id, rootId); break; }
        seen.add(cur);
        cur = parentOf.get(cur);
      }
    });
    const hasChildren = new Set(parentOf.values());
    const satellites = new Map();
    nodes.forEach(node => {
      const parent = parentOf.get(node.id);
      if (!parent || parent === rootId || hasChildren.has(node.id)) return;
      if (node.kind !== 'boundary' && node.kind !== 'exception') return;
      if (!satellites.has(parent)) satellites.set(parent, []);
      satellites.get(parent).push(node.id);
    });
    const isSatellite = new Set([...satellites.values()].flat());

    const rows = [{ id: rootId, parentId: '' }];
    nodes.forEach(node => {
      if (node.id !== rootId && !isSatellite.has(node.id)) rows.push({ id: node.id, parentId: parentOf.get(node.id) });
    });
    const tree = d3.stratify().id(d => d.id).parentId(d => d.parentId)(rows)
      .sort((a, b) => naturalCompare(a.id, b.id));
    d3.cluster().size([Math.PI * 2, 1]).separation((a, b) => (a.parent === b.parent ? 1 : 1.3))(tree);
    const leaves = tree.leaves();
    const turn = -Math.PI / 2 - (leaves.length && leaves[0] !== tree ? leaves[0].x : 0);
    const polar = new Map();
    // Themes stand a little further out than halfway, clear of the words of the question.
    const reachOf = item => (item === tree ? 0 : byId.get(item.id)?.kind === 'theme' && item.children ? 0.6 : item.y);
    tree.each(item => { polar.set(item.id, { angle: item.x + turn, reach: reachOf(item), depth: item.depth }); });
    const inner = new Set();
    tree.each(item => { if (item.children && item !== tree) inner.add(item.id); });
    const reaches = [...new Set([...polar.values()].map(p => p.reach).filter(reach => reach > 0))].sort((a, b) => a - b);

    nodes.forEach(node => {
      const inside = (compact && node.kind !== 'theme') || node.digit;
      node.inside = inside ? String(node.key) : '';
      node.lines = inside ? [] : wrapLabel(node.label, 21, node.id === rootId ? 6 : 4);
      // Labels inside the rings sit on a plate, because links run behind them.
      node.plate = !inside && (node.id === rootId || inner.has(node.id));
      if (node.id === rootId) node.r = compact ? 19 : 18;
      else if (compact && node.kind !== 'theme') node.r = 16;
      else if (node.digit) node.r = 17;
      else node.r = hasChildren.has(node.id) ? 11 : 9;
      node.halo = node.r;
      node.pictureSize = 0;
      if (node.pictures.length) {
        const small = width < COMPACT_BELOW, [least, slot, apart] = small ? [20, 24, 14] : [30, 42, 26];
        // A photo needs more room than a digit, as long as the ring stays small enough for the drawing.
        const photos = node.pictures.some(picture => answerOf(picture).length > 2), arc = Math.PI * 2 * PICTURE_ARC, large = photos && !small, gap = slot - least;
        // Two photos side by side on a slant need 1.42 times their width to keep their corners apart.
        const size = !photos ? least : Math.max(least, large ? Math.min(50, 130 * arc / node.pictures.length / 1.42)
          : Math.min(34, 66 * arc / node.pictures.length - gap));
        node.pictureSize = Math.round(size);
        node.pictureRing = Math.max(node.r + size / 2 + apart, node.pictures.length * (large ? size * 1.42 : size + gap) / arc);
        node.halo = node.pictureRing + size / 2 + (photos ? 26 : 18);
      }
      node.labelWidth = node.lines.length ? Math.max(...node.lines.map(line => textWidth(line, LABEL_FONT))) * 1.05 + 2 : 0;
      node.labelHeight = node.lines.length * 15;
    });

    const gap = compact ? 46 : 60;
    const rootRadius = root ? root.r : 0;
    const layout = { rootId, parentOf, cx: width / 2, cy: height / 2, clearance: rootRadius + 16 };

    const margin = compact ? 8 : 12;
    const place = (rx, ry, cx, cy) => {
      const pos = new Map();
      nodes.forEach(node => {
        const p = polar.get(node.id);
        if (!p) return;
        pos.set(node.id, {
          x: cx + Math.cos(p.angle) * p.reach * rx,
          y: cy + Math.sin(p.angle) * p.reach * ry,
          angle: p.angle,
          r: node.halo
        });
      });
      satellites.forEach((ids, parent) => {
        const at = pos.get(parent);
        if (!at) return;
        const base = Math.hypot(at.x - cx, at.y - cy) < 1 ? -Math.PI / 2 : Math.atan2(at.y - cy, at.x - cx);
        ids.slice().sort(naturalCompare).forEach((id, index) => {
          const angle = base + (index - (ids.length - 1) / 2) * 0.62;
          pos.set(id, { x: at.x + Math.cos(angle) * gap, y: at.y + Math.sin(angle) * gap, angle, r: byId.get(id).r });
        });
      });

      const frame = { ...layout, cx, cy };
      const samples = [];
      links.forEach(link => {
        const a = pos.get(link.sourceId);
        const b = pos.get(link.targetId);
        if (!a || !b) return;
        const c = linkCurve(link, a, b, frame);
        // One sample about every 9px, so a label pays for the length of link it would cover.
        const steps = Math.max(6, Math.round((Math.hypot(c.x - a.x, c.y - a.y) + Math.hypot(b.x - c.x, b.y - c.y)) / 9));
        for (let i = 1; i < steps; i += 1) {
          const t = i / steps;
          const u = 1 - t;
          samples.push({ x: u * u * a.x + 2 * u * t * c.x + t * t * b.x, y: u * u * a.y + 2 * u * t * c.y + t * t * b.y });
        }
      });

      // Labels go on the outward side of a node first. Each candidate is scored against
      // the nodes, the links and the other labels. After a first pass in order, two more
      // passes let every label move once it knows where its neighbours ended up.
      const chosen = new Map();
      const labelOrder = nodes.filter(node => node.lines.length && pos.has(node.id))
        .sort((a, b) => Number(b.plate) - Number(a.plate) || pos.get(a.id).angle - pos.get(b.id).angle);
      const choose = node => {
        const at = pos.get(node.id);
        const cos = node.id === rootId ? 0 : Math.cos(at.angle);
        const sin = node.id === rootId ? 1 : Math.sin(at.angle);
        const w = node.labelWidth + (node.plate ? 14 : 0);
        const h = node.labelHeight + (node.plate ? 8 : 0);
        // A node with a ring around it keeps its label outside the ring.
        const reach = node.halo * (node.kind === 'boundary' ? 1.3 : 1) + (node.plate ? 8 : 6) + (node.grown || node.learned === 'edited' ? 4 : 0);
        // Beside the node: level with it, or raised or lowered so only one corner meets it.
        const side = (dir, drop = 0) => ({
          anchor: dir > 0 ? 'start' : 'end',
          x0: dir > 0 ? at.x + reach : at.x - reach - w,
          y0: drop > 0 ? at.y - 9 : drop < 0 ? at.y + 9 - h : at.y - h / 2
        });
        // Above or below the node: centred, or shifted to start or end at the node.
        const stack = (dir, lean = 0) => ({
          anchor: lean > 0 ? 'start' : lean < 0 ? 'end' : 'middle',
          x0: lean > 0 ? at.x - 5 : lean < 0 ? at.x + 5 - w : at.x - w / 2,
          y0: dir > 0 ? at.y + reach : at.y - reach - h
        });
        const sideFirst = Math.abs(cos) >= 0.42;
        const horizontal = cos >= 0 ? 1 : -1;
        const vertical = sin >= 0 ? 1 : -1;
        const options = node.id === rootId ? [stack(1), stack(-1)] : sideFirst
          ? [side(horizontal), side(horizontal, vertical), side(horizontal, -vertical), stack(vertical, horizontal), stack(vertical), stack(-vertical, horizontal), stack(-vertical), stack(vertical, -horizontal), side(-horizontal)]
          : [stack(vertical), stack(vertical, horizontal), stack(vertical, -horizontal), side(horizontal), side(-horizontal), stack(-vertical)];
        let best = null;
        let bestCost = Infinity;
        options.forEach((option, index) => {
          const box = { x0: option.x0, y0: option.y0, x1: option.x0 + w, y1: option.y0 + h };
          // A label that would leave the canvas costs more, so the rings can stay large.
          const outside = Math.max(0, margin - box.x0) + Math.max(0, box.x1 - (width - margin))
            + Math.max(0, margin - box.y0) + Math.max(0, box.y1 - (height - margin));
          let cost = index * 1.6 + outside * 0.12;
          pos.forEach((other, id) => {
            if (id === node.id) return;
            const px = Math.max(box.x0, Math.min(other.x, box.x1));
            const py = Math.max(box.y0, Math.min(other.y, box.y1));
            const gap2 = (px - other.x) ** 2 + (py - other.y) ** 2;
            if (gap2 < other.r ** 2) cost += 75;
            else if (gap2 < (other.r + 5) ** 2) cost += 30;
            else if (gap2 < (other.r + 14) ** 2) cost += 4;
          });
          chosen.forEach((pick, id) => {
            const other = pick.box;
            if (id !== node.id && box.x0 < other.x1 + 4 && box.x1 > other.x0 - 4 && box.y0 < other.y1 + 2 && box.y1 > other.y0 - 2) cost += 60;
          });
          samples.forEach(point => {
            if (point.x > box.x0 && point.x < box.x1 && point.y > box.y0 && point.y < box.y1) cost += node.plate ? 0.1 : 0.55;
          });
          if (cost < bestCost) {
            bestCost = cost;
            best = { ...option, box };
          }
        });
        chosen.set(node.id, { ...best, w, h });
      };
      for (let round = 0; round < 3; round += 1) labelOrder.forEach(choose);
      const placed = [];
      labelOrder.forEach(node => {
        const at = pos.get(node.id);
        const best = chosen.get(node.id);
        const pad = node.plate ? 7 : 0;
        placed.push(best.box);
        at.label = {
          anchor: best.anchor,
          x: (best.anchor === 'start' ? best.box.x0 + pad : best.anchor === 'end' ? best.box.x1 - pad : (best.box.x0 + best.box.x1) / 2) - at.x,
          y: best.box.y0 + (node.plate ? 4 : 0) + 11 - at.y,
          box: { x: best.box.x0 - at.x, y: best.box.y0 - at.y, w: best.w, h: best.h }
        };
      });

      const box = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
      const grow = (x0, y0, x1, y1) => {
        box.x0 = Math.min(box.x0, x0); box.y0 = Math.min(box.y0, y0);
        box.x1 = Math.max(box.x1, x1); box.y1 = Math.max(box.y1, y1);
      };
      pos.forEach(at => grow(at.x - at.r - 7, at.y - at.r - 7, at.x + at.r + 7, at.y + at.r + 7));
      placed.forEach(label => grow(label.x0, label.y0, label.x1, label.y1));
      return { pos, box };
    };

    // Shrink the rings until the nodes and their labels fit, then centre what was drawn.
    let rx = Math.max(70, width / 2 - 26);
    let ry = Math.max(70, height / 2 - 26);
    let cx = width / 2;
    let cy = height / 2;
    let fitted = null;
    for (let i = 0; i < 12; i += 1) {
      rx = Math.min(rx, ry * 1.42);
      ry = Math.min(ry, rx * 1.28);
      fitted = place(rx, ry, cx, cy);
      if (!Number.isFinite(fitted.box.x0)) break;
      const overX = (fitted.box.x1 - fitted.box.x0 - (width - margin * 2)) / 2;
      const overY = (fitted.box.y1 - fitted.box.y0 - (height - margin * 2)) / 2;
      const shiftX = width / 2 - (fitted.box.x0 + fitted.box.x1) / 2;
      const shiftY = height / 2 - (fitted.box.y0 + fitted.box.y1) / 2;
      if (overX < 0.5 && overY < 0.5 && Math.abs(shiftX) < 0.5 && Math.abs(shiftY) < 0.5) break;
      if (overX > 0) rx = Math.max(64, rx - overX);
      if (overY > 0) ry = Math.max(64, ry - overY);
      cx += shiftX;
      cy += shiftY;
    }
    // If the canvas is too small even for the smallest rings, the home view scales down.
    const box = fitted.box;
    const k = Number.isFinite(box.x0)
      ? Math.min(1, (width - margin * 2) / (box.x1 - box.x0), (height - margin * 2) / (box.y1 - box.y0))
      : 1;
    const home = k < 0.999
      ? { k, x: width / 2 - k * (box.x0 + box.x1) / 2, y: height / 2 - k * (box.y0 + box.y1) / 2 }
      : { k: 1, x: 0, y: 0 };
    return {
      ...layout,
      cx,
      cy,
      pos: fitted.pos,
      home,
      rings: reaches.map(reach => ({ reach, rx: rx * reach, ry: ry * reach })),
      far: Math.max(rx, ry) + gap
    };
  }

  // ---- drawing --------------------------------------------------------------

  function smooth(selection, duration) {
    return motionOk() && isShown(view?.canvas) ? selection.transition().duration(duration).ease(d3.easeCubicOut) : selection;
  }

  function homeTransform() {
    const home = view?.layout?.home || { k: 1, x: 0, y: 0 };
    return d3.zoomIdentity.translate(home.x, home.y).scale(home.k);
  }

  function goHome(animate) {
    if (!view) return;
    view.userZoomed = false;
    view.svg.interrupt('zoom');
    (animate ? smooth(view.svg, 320) : view.svg).call(view.zoom.transform, homeTransform());
  }

  function ensureShell(wrap) {
    if (view && view.wrap === wrap && wrap.contains(view.svgNode)) return view;
    view?.observer?.disconnect();
    view?.seen?.disconnect();
    wrap.innerHTML = `<div class="policy-graph-layout">
        <div class="policy-graph-stage">
          <div class="policy-graph-tools">
            <div class="policy-graph-find">
              <label class="policy-graph-search" for="policyGraphSearch">${ICONS.search}<span class="ui-sr">Search the rules</span>
                <input type="search" id="policyGraphSearch" placeholder="Search the rules" autocomplete="off" spellcheck="false" enterkeyhint="search" aria-describedby="policyGraphSearchCount">
              </label>
              <select id="policyNodePicker" aria-label="Choose a rule" aria-controls="policyGraphPanel"></select>
            </div>
            <div class="policy-graph-zoom" role="group" aria-label="Zoom of the graph">
              <button type="button" data-scale="0.75" aria-label="Zoom out" title="Zoom out">${ICONS.minus}</button>
              <button type="button" data-scale="1.33" aria-label="Zoom in" title="Zoom in">${ICONS.plus}</button>
              <button type="button" data-scale="focus" aria-label="Zoom to the selected guideline and its links" title="Zoom to the selection (F)" disabled>${ICONS.target}</button>
              <button type="button" data-scale="reset" aria-label="Fit the graph to the screen">${ICONS.fit}<span>Fit</span></button>
            </div>
          </div>
          <p class="policy-graph-search-count" id="policyGraphSearchCount" role="status" hidden></p>
          <div class="policy-graph-canvas" aria-label="Interactive policy graph">
            <svg id="policyGraphSvg" role="group" aria-describedby="policyGraphKeys"></svg>
            <p class="policy-graph-keys" id="policyGraphKeys">Arrow keys move between guidelines. Enter opens one. Escape clears the selection. Plus, minus and zero change the zoom. F zooms to the selection.</p>
            <button type="button" class="policy-graph-fit" data-scale="reset">${ICONS.fit}<span>Fit</span></button>
          </div>
          <div id="policyGraphGrow"></div>
          <p class="grow-note" id="policyGraphNote" role="status"></p>
          <p class="web-keys" hidden></p>
          <details class="policy-graph-key">
            <summary>What the shapes mean</summary>
            <div class="policy-graph-legend" role="group" aria-label="Graph legend"></div>
            <p class="policy-graph-hint"><span class="for-mouse">Drag to pan. Ctrl or ⌘ + scroll to zoom. Double-click a node to zoom to it.</span><span class="for-touch">Pinch to zoom. Tap a node to read it.</span></p>
          </details>
        </div>
        <div class="policy-graph-side">
          <aside id="policyGraphPanel" class="policy-graph-panel" aria-live="polite"></aside>
        </div>
      </div>`;
    const svgNode = wrap.querySelector('#policyGraphSvg');
    const svg = d3.select(svgNode);
    const viewport = svg.append('g').attr('class', 'policy-graph-viewport');
    const canvas = wrap.querySelector('.policy-graph-canvas');
    const size = canvas.getBoundingClientRect();
    const fresh = {
      wrap,
      svgNode,
      svg,
      viewport,
      canvas,
      rings: viewport.append('g').attr('class', 'policy-rings'),
      links: viewport.append('g').attr('class', 'policy-links'),
      nodes: viewport.append('g').attr('class', 'policy-nodes'),
      callout: viewport.append('g').attr('class', 'policy-callout').attr('aria-hidden', 'true').style('display', 'none'),
      panel: wrap.querySelector('#policyGraphPanel'),
      picker: wrap.querySelector('#policyNodePicker'),
      legend: wrap.querySelector('.policy-graph-legend'),
      search: wrap.querySelector('#policyGraphSearch'),
      searchCount: wrap.querySelector('#policyGraphSearchCount'),
      focusButton: wrap.querySelector('[data-scale=focus]'),
      bar: window.rushGrowBar?.mount(wrap.querySelector('#policyGraphGrow'), {
        what: 'graph', id: 'policyGraph', onPlay: () => { fetchAhead(); if (play.on) stopPlay(); else startPlay(); },
        onPick: index => { fetchAhead(); stopPlay(); pickVersion(playList()[index]); }, onFull: () => setExpanded(!isExpanded())
      }),
      note: wrap.querySelector('#policyGraphNote'),
      keys: wrap.querySelector('.web-keys'),
      query: '',
      hits: null,
      hitIndex: -1,
      hiddenKinds: new Set(),
      hiddenLinks: new Set(),
      newOnly: false,
      width: size.width >= 40 ? Math.round(size.width) : DEFAULT_WIDTH,
      height: size.height >= 40 ? Math.round(size.height) : DEFAULT_HEIGHT,
      pinned: new Map(),
      last: new Map(),
      area: policyGraphArea(),
      hoverId: null,
      keyId: null,
      userZoomed: false,
      woke: false,
      model: null,
      layout: null
    };
    fresh.callout.append('rect').attr('rx', 9);
    fresh.callout.append('text').attr('class', 'policy-callout-title');
    fresh.callout.append('text').attr('class', 'policy-callout-id');
    view = fresh;

    fresh.zoom = d3.zoom()
      .scaleExtent([0.6, 4])
      // The page keeps the plain wheel and the one-finger swipe, so the graph never traps
      // scrolling. Zoom takes Ctrl or ⌘ with the wheel, a trackpad pinch or two fingers.
      .filter(event => {
        if (event.type === 'wheel') return event.ctrlKey || event.metaKey;
        if (event.type === 'dblclick') return false;
        if (event.type.startsWith('touch')) return event.touches.length > 1 || fresh.userZoomed;
        return !event.button && !event.ctrlKey;
      })
      .on('zoom', event => {
        viewport.attr('transform', event.transform);
        if (event.sourceEvent) fresh.userZoomed = true;
        svg.classed('is-zoomed', fresh.userZoomed);
      });
    svg.call(fresh.zoom);

    wrap.querySelectorAll('[data-scale]').forEach(button => button.addEventListener('click', () => {
      if (view !== fresh) return;
      if (hook('zoom', button.dataset.scale)) return;
      if (button.dataset.scale === 'reset') {
        fresh.pinned.clear();
        draw({ animate: true });
        goHome(true);
        return;
      }
      if (button.dataset.scale === 'focus') {
        zoomToSelection();
        return;
      }
      fresh.userZoomed = true;
      svg.classed('is-zoomed', true);
      smooth(svg, 220).call(fresh.zoom.scaleBy, Number(button.dataset.scale));
    }));
    fresh.picker.addEventListener('change', event => applySelection(event.target.value));
    fresh.panel.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest('#policyGraphClear')) {
        applySelection(null);
        fresh.nodes.selectAll('g.policy-node').filter(d => d.id === fresh.layout?.rootId).each(function() { this.focus({ preventScroll: true }); });
        return;
      }
      // The panel carries the id of its own node, so a click that lands on nothing else is not a jump.
      // Without this every click filled the panel again and closed a fold that had just been opened.
      const whole = target?.closest('[data-whole-record]');
      if (whole) { openPanel((currentPayload?.nodes || []).find(item => item.id === whole.dataset.wholeRecord), { whole: true }); return; }
      const jump = target?.closest('[data-node-id]');
      if (jump && jump !== event.currentTarget) applySelection(jump.dataset.nodeId);
    });
    svgNode.addEventListener('keydown', onGraphKey);

    fresh.search.addEventListener('input', () => {
      fresh.query = fresh.search.value.trim();
      fresh.hitIndex = -1;
      paintState();
    });
    fresh.search.addEventListener('keydown', event => {
      if (event.key === 'Enter') {
        event.preventDefault();
        stepSearchHit(event.shiftKey ? -1 : 1);
      } else if (event.key === 'Escape' && fresh.search.value) {
        // The first Escape empties the field. It must not also close the full screen.
        event.preventDefault();
        event.stopPropagation();
        clearSearch();
      }
    });
    fresh.legend.addEventListener('click', event => {
      const button = event.target instanceof Element ? event.target.closest('button') : null;
      if (!button || view !== fresh) return;
      const toggle = (set, value) => (set.has(value) ? set.delete(value) : set.add(value));
      if (button.dataset.legendNode) toggle(fresh.hiddenKinds, button.dataset.legendNode);
      else if (button.dataset.legendLink) toggle(fresh.hiddenLinks, button.dataset.legendLink);
      else if (button.dataset.legendNew != null) fresh.newOnly = !fresh.newOnly;
      else if (button.dataset.legendReset != null) {
        fresh.hiddenKinds.clear();
        fresh.hiddenLinks.clear();
        fresh.newOnly = false;
      } else return;
      const key = ['legendNode', 'legendLink', 'legendNew', 'legendReset'].find(name => button.dataset[name] != null);
      const value = button.dataset[key];
      // A hidden guideline cannot stay selected.
      const selected = fresh.model?.nodes.find(node => node.id === currentFocus);
      if (selected && fresh.hiddenKinds.has(selected.kind)) applySelection(null);
      updateChrome(currentPayload, fresh.model);
      paintState();
      // The legend is rebuilt. After a keyboard press, put the focus back on the control that was used.
      if (event.detail !== 0) return;
      const again = [...fresh.legend.querySelectorAll('button')].find(item => item.dataset[key] === value) || fresh.legend.querySelector('button');
      again?.focus({ preventScroll: true });
    });
    fresh.bar?.full(false);
    fresh.note.addEventListener('click', event => {
      if (!(event.target instanceof Element)) return;
      const digit = event.target.closest('[data-example-digit]');
      if (digit) { stopPlay(); applySelection(digit.dataset.exampleDigit); return; }
      const trace = event.target.closest('[data-trace]');
      if (trace) { setExpanded(false); window.rushAudit?.open(Number(trace.dataset.trace)); }
    });

    const resized = (width, height) => {
      if (view !== fresh || width < 40 || height < 40) return;
      const w = Math.round(width);
      const h = Math.round(height);
      if (w === fresh.width && h === fresh.height) return;
      fresh.width = w;
      fresh.height = h;
      draw({ animate: false });
      goHome(false);
      wake();
    };
    if ('ResizeObserver' in window) {
      fresh.observer = new ResizeObserver(entries => {
        const rect = entries[entries.length - 1].contentRect;
        resized(rect.width, rect.height);
      });
      fresh.observer.observe(canvas);
    } else {
      window.addEventListener('resize', () => {
        const rect = canvas.getBoundingClientRect();
        resized(rect.width, rect.height);
      });
    }
    // The first time the graph scrolls into view, a ripple runs outwards from the root.
    if ('IntersectionObserver' in window) {
      const seen = new IntersectionObserver(entries => {
        if (!entries.some(entry => entry.isIntersecting)) return;
        seen.disconnect();
        wake();
      }, { threshold: 0.35 });
      seen.observe(canvas);
      fresh.seen = seen;
    }
    // Label widths are measured before the web font arrives. Lay out once more when it has.
    document.fonts?.ready?.then(() => { if (view === fresh && currentPayload) draw({ animate: false }); });
    hook('shell', fresh);
    return fresh;
  }

  function wake() {
    const v = view;
    if (!v || v.woke || !motionOk() || !isShown(v.canvas)) return;
    const rect = v.canvas.getBoundingClientRect();
    if (rect.bottom < 80 || rect.top > window.innerHeight - 80) return;
    v.woke = true;
    v.svg.classed('is-waking', true);
    window.setTimeout(() => v.svg.classed('is-waking', false), 1700);
  }

  function updateChrome(payload, model) {
    const v = view;
    renderBar();
    v.keys.hidden = !model.web;
    if (model.web && v.keysOf !== model.web.view) {
      v.keysOf = model.web.view;
      v.keys.innerHTML = model.web.view.KEYS;
    }
    // A guideline title can still contain its seed version after several edits.
    qs('#policyGraphTitle').textContent = { MNIST_Digits: 'MNIST digit rules', Flagged_Digits: 'Rules for flagging digits' }[policyGraphArea()] || 'GenAI image rules';
    // The hint about node keys only applies where the nodes show keys instead of titles.
    qs('#policyGraphBlurb').textContent = model.compact
      ? (isMnistDemo() ? 'Tap a digit to read its rule. R opens the main rule.'
         : 'Tap a node to read its rule. R opens the main rule.')
      : 'Select a node to trace its connections and read the guideline.';
    v.svg.attr('aria-label', `Policy graph: ${versionName(payload.version)}`);

    const options = `<option value="">Choose a rule</option>${model.nodes.filter(node => !node.extra).map(node =>
      `<option value="${esc(node.id)}">${esc(node.key)} · ${esc(node.title)}</option>`).join('')}`;
    if (v.pickerHtml !== options) {
      v.picker.innerHTML = options;
      v.pickerHtml = options;
    }
    v.picker.value = currentFocus || '';

    const kinds = new Set(model.nodes.map(node => node.kind));
    const lineKinds = new Set(model.links.map(link => link.kind));
    // Every node shape and line style present in THIS graph gets a legend entry — partners
    // shouldn't have to guess what a dashed vs solid connection means.
    // Each entry is also a switch: it shows or hides that kind of node or link in the picture.
    // The root stays, because every other node hangs from it.
    [...v.hiddenKinds].forEach(kind => { if (!kinds.has(kind)) v.hiddenKinds.delete(kind); });
    [...v.hiddenLinks].forEach(kind => { if (!lineKinds.has(kind)) v.hiddenLinks.delete(kind); });
    if (!model.baseline) v.newOnly = false;
    const nodeItems = NODE_KINDS.filter(kind => kinds.has(kind)).map(kind => {
      const body = `<svg viewBox="-12 -12 24 24" aria-hidden="true"><path class="policy-node-shape" d="${shapePath(kind, 7)}"/></svg>${esc(kindLabel(kind))}`;
      return kind === 'root'
        ? `<span class="policy-legend-item kind-${kind}">${body}</span>`
        : `<button type="button" class="policy-legend-item kind-${kind}" data-legend-node="${kind}" aria-pressed="${!v.hiddenKinds.has(kind)}" title="Show or hide ${esc(kindLabel(kind))} guidelines">${body}</button>`;
    }).join('');
    const lineItems = LINK_KINDS.filter(([kind]) => lineKinds.has(kind)).map(([kind, label]) =>
      `<button type="button" class="policy-legend-item" data-legend-link="${kind}" aria-pressed="${!v.hiddenLinks.has(kind)}" title="Show or hide links ${esc(label)}"><svg class="policy-legend-stroke" viewBox="0 0 30 8" aria-hidden="true"><path class="policy-link ${kind}" d="M1,4H29"/></svg>${esc(label)}</button>`).join('');
    const newItem = model.baseline
      ? `<button type="button" class="policy-legend-item is-new is-solo" data-legend-new aria-pressed="${v.newOnly}" title="Dim everything that was there before"><i aria-hidden="true"></i>new here</button>`
      : '';
    const filtered = v.hiddenKinds.size || v.hiddenLinks.size || v.newOnly;
    const small = isLearned(payload) || Boolean(model.web);
    v.wrap.classList.toggle('is-small', small);
    const legend = small ? '' : `${learnedLegend(model)}<div class="policy-legend-group"><span class="ui-kicker">Nodes</span>${nodeItems}${newItem}</div>
      ${lineItems ? `<div class="policy-legend-group"><span class="ui-kicker">Links</span>${lineItems}</div>` : ''}
      ${filtered ? '<button type="button" class="policy-legend-reset" data-legend-reset>Show everything</button>' : ''}`;
    v.legend.closest('details').hidden = !legend;
    if (v.legendHtml !== legend) {
      v.legend.innerHTML = legend;
      v.legendHtml = legend;
    }
  }

  function learnedLegend(model) {
    const count = kind => model.nodes.filter(node => node.learned === kind).length;
    const item = (kind, text) => (count(kind) ? `<span class="policy-legend-item is-learned is-learned-${kind}"><i aria-hidden="true"></i>${count(kind)} ${text}</span>` : '');
    const step = (kind, text) => (model.nodes.some(node => node.grown === kind) ? `<span class="policy-legend-item is-grown is-grown-${kind}"><i aria-hidden="true"></i>${text}</span>` : '');
    const parts = item('added', 'learned by the run') + item('edited', 'reworded by the run') + step('added', 'added in this step') + step('edited', 'reworded in this step');
    return parts && `<div class="policy-legend-group">${parts}</div>`;
  }

  function setGrowth(map, path = null) {
    growth = map instanceof Map ? map : new Map();
    lineage = path && Array.isArray(path.versions) && path.versions.length ? path : null;
    renderBar();
    if (!view || !currentPayload || !view.model) return;
    draw();
    if (!currentFocus && !isLearned(currentPayload)) view.panel.innerHTML = panelHint();
  }

  // The run's own versions when the version on show is one of them. A run that kept no edit has one.
  function lineageFor(version = currentVersion) {
    if (!lineage || lineage.area !== policyGraphArea()) return null;
    const list = lineage.versions.filter(v => availableVersions.includes(v));
    return list.length && list.includes(version) ? { ...lineage, versions: list } : null;
  }

  // Every rule that the run added or reworded on its way to a version. Empty when no run made it.
  function learnedSoFar(version) {
    const added = new Set(), edited = new Set(), path = lineageFor(version)?.versions || [];
    path.slice(0, path.indexOf(version) + 1).forEach(step => {
      const change = growth.get(step);
      if (!change || (change.area && change.area !== policyGraphArea())) return;
      change.added.forEach(id => added.add(id));
      change.edited.forEach(id => { if (!added.has(id)) edited.add(id); });
    });
    return { added, edited };
  }

  function playList() {
    const select = qs('#policyGraphVersion');
    return (!example && lineageFor(select?.value || currentVersion)?.versions) || versionsWith(select?.value || currentVersion);
  }

  function nodeAria(node, model) {
    const fresh = node.grown === 'edited' ? `, edited in iteration ${model.growth?.k}`
      : node.isNew && model.baseline ? `, new since ${model.baseline}` : '';
    if (node.extra || node.spoken) return node.spoken || node.title;
    const shows = node.pictures.length ? `, with ${node.pictures.length} labeled pictures` : '';
    return `${node.title} (${node.id}), ${kindLabel(node.kind)}${shows}${fresh}`;
  }

  // The pictures of a rule stand around it, open towards the middle where its link comes in. Each has
  // its right answer outside.
  const answerOf = picture => window.rushStudyFormat?.label?.(picture.label) || picture.label;
  const pictureAngle = ({ at, pictures }, index) => (at.angle ?? -Math.PI / 2)
    + (index - (pictures.length - 1) / 2) * Math.min(0.85, Math.PI * 2 * PICTURE_ARC / Math.max(1, pictures.length));
  const pictureSpots = node => node.pictures.map((_, index) => {
    const angle = pictureAngle(node, index), half = node.pictureSize / 2;
    return { x: node.x + Math.cos(angle) * node.pictureRing, y: node.y + Math.sin(angle) * node.pictureRing, half };
  });
  function drawPictures(group, node) {
    const { pictures, pictureSize: size, pictureRing: ring } = node;
    const word = pictures.some(one => answerOf(one).length > 2);
    const picture = group.selectAll('g.policy-picture').data(pictures, d => d.src);
    picture.exit().remove();
    const enter = picture.enter().append('g').attr('class', 'policy-picture').style('--pg-picture', (d, index) => `${index * 45}ms`);
    enter.append('line');
    enter.append('image').attr('href', d => window.rushStudyFormat.pictureUrl(d.src));
    enter.append('rect').attr('rx', 4);
    enter.append('text').attr('dy', '.36em').text(answerOf);
    enter.merge(picture).each(function(d, index) {
      const angle = pictureAngle(node, index);
      const at = far => [Math.cos(angle) * far, Math.sin(angle) * far].map(value => Math.round(value * 10) / 10);
      const [x, y] = at(ring), from = at(node.r + 2), to = at(ring - size / 2);
      // The answer stands outside the ring. One of several letters goes beside, above or below its picture.
      const beside = Math.abs(Math.cos(angle)) > 0.5, side = Math.sign(beside ? Math.cos(angle) : Math.sin(angle));
      const out = word ? beside ? [x + side * (size / 2 + 5), y] : [x, y + side * (size / 2 + 10)]
        : at(ring + size / 2 / Math.max(Math.abs(Math.cos(angle)), Math.abs(Math.sin(angle))) + 9);
      const item = d3.select(this);
      item.select('line').attr('x1', from[0]).attr('y1', from[1]).attr('x2', to[0]).attr('y2', to[1]);
      item.selectAll('image,rect').attr('x', x - size / 2).attr('y', y - size / 2).attr('width', size).attr('height', size);
      item.select('text').attr('x', out[0]).attr('y', out[1]).attr('text-anchor', word && beside ? side > 0 ? 'start' : 'end' : 'middle');
    });
  }

  function draw({ animate = false } = {}) {
    const v = view;
    const payload = currentPayload;
    if (!v || !payload) return;
    const model = buildModel(payload, v.width);
    const layout = computeLayout(model, v.width, v.height);
    v.model = model;
    v.layout = layout;
    updateChrome(payload, model);

    const moving = animate && motionOk() && isShown(v.canvas);
    const byId = new Map(model.nodes.map(node => [node.id, node]));
    model.nodes.forEach(node => {
      const at = layout.pos.get(node.id) || { x: layout.cx, y: layout.cy, r: node.r };
      const pin = v.pinned.get(node.id);
      node.x = pin ? pin.fx * v.width : at.x;
      node.y = pin ? pin.fy * v.height : at.y;
      node.at = at;
    });
    model.links.forEach(link => {
      link.d = linkPath(link, byId.get(link.sourceId), byId.get(link.targetId), layout);
    });

    v.svg.attr('viewBox', `0 0 ${v.width} ${v.height}`).classed('is-compact', model.compact).classed('is-web', Boolean(model.web)).attr('data-web', model.web?.view.name || null);
    window.rushLab?.graphIs?.(model.web?.view.name);
    v.zoom.extent([[0, 0], [v.width, v.height]])
      .translateExtent([[-v.width * 0.6, -v.height * 0.6], [v.width * 1.6, v.height * 1.6]]);
    if (!v.userZoomed) {
      v.svg.interrupt('zoom');
      v.svg.call(v.zoom.transform, homeTransform());
    }
    const shift = selection => (moving ? selection.transition('layout').duration(560).ease(d3.easeCubicInOut) : selection.interrupt('layout'));

    const ring = v.rings.selectAll('ellipse').data(layout.rings, (d, i) => i);
    ring.exit().remove();
    shift(ring.enter().append('ellipse').attr('class', 'policy-ring')
      .attr('cx', layout.cx).attr('cy', layout.cy).attr('rx', d => d.rx).attr('ry', d => d.ry)
      .merge(ring))
      .attr('cx', layout.cx).attr('cy', layout.cy).attr('rx', d => d.rx).attr('ry', d => d.ry);

    const link = v.links.selectAll('path.policy-link').data(model.links, d => d.key);
    if (moving) link.exit().interrupt('layout').transition('layout').duration(240).attr('opacity', 0).remove();
    else link.exit().interrupt('layout').remove();
    const linkEnter = link.enter().append('path').attr('d', d => d.d);
    if (moving) linkEnter.attr('opacity', 0);
    const allLinks = linkEnter.merge(link)
      .attr('class', d => `policy-link ${d.kind}${d.tone ? ` ${d.tone}` : ''}${d.isNew ? ' is-new' : ''}`);
    if (moving) allLinks.transition('layout').duration(560).ease(d3.easeCubicInOut).attr('d', d => d.d).attr('opacity', 1).on('end', function() { this.removeAttribute('opacity'); });
    else allLinks.interrupt('layout').attr('d', d => d.d).attr('opacity', null);

    const node = v.nodes.selectAll('g.policy-node').data(model.nodes, d => d.id);
    if (moving) node.exit().interrupt('layout').transition('layout').duration(240).attr('opacity', 0).remove();
    else node.exit().interrupt('layout').remove();
    const nodeEnter = node.enter().append('g')
      .attr('role', 'button')
      .attr('aria-controls', 'policyGraphPanel')
      .attr('transform', d => {
        // A node new to the picture grows out of its parent.
        const from = moving ? v.last.get(layout.parentOf.get(d.id)) : null;
        return `translate(${from ? from.x : d.x},${from ? from.y : d.y})`;
      });
    if (moving) nodeEnter.attr('opacity', 0);
    nodeEnter.append('circle').attr('class', 'policy-node-hit');
    const bodyEnter = nodeEnter.append('g').attr('class', 'policy-node-body');
    bodyEnter.append('circle').attr('class', 'policy-node-glow');
    bodyEnter.append('circle').attr('class', 'policy-node-learned');
    bodyEnter.append('circle').attr('class', 'policy-node-grow');
    bodyEnter.append('circle').attr('class', 'policy-node-halo');
    bodyEnter.append('circle').attr('class', 'policy-node-focus');
    bodyEnter.append('path').attr('class', 'policy-node-shape');
    bodyEnter.append('circle').attr('class', 'policy-node-core');
    bodyEnter.append('text').attr('class', 'policy-map-id').attr('text-anchor', 'middle').attr('dy', '.36em');
    bodyEnter.append('circle').attr('class', 'policy-node-new');
    nodeEnter.append('g').attr('class', 'policy-node-pictures');
    const labelEnter = nodeEnter.append('g').attr('class', 'policy-node-label');
    labelEnter.append('rect').attr('class', 'policy-label-plate').attr('rx', 7);
    labelEnter.append('text').attr('class', 'policy-map-title');
    nodeEnter
      // Picking out an example can scroll the drawing under a resting pointer. The chosen digit stays lit
      // until the pointer really moves.
      .on('pointerenter', (event, d) => { if (event.pointerType !== 'touch' && !(currentFocus && v.model?.web)) setHover(d.id); })
      .on('pointermove', (event, d) => { if (event.pointerType !== 'touch' && !event.buttons && currentFocus && v.model?.web) setHover(d.id); })
      .on('pointerleave', () => setHover(null))
      .on('focus', function(event, d) { if (this.matches(':focus-visible')) setKeyFocus(d.id); })
      .on('blur', () => setKeyFocus(null))
      .on('click', (event, d) => {
        event.stopPropagation();
        // Shift and a click on a second guideline traces the shortest path between the two.
        if (event.shiftKey && currentFocus && currentFocus !== d.id && hook('pathTo', d.id)) return;
        applySelection(d.id);
      })
      .on('dblclick', (event, d) => {
        event.stopPropagation();
        applySelection(d.id);
        zoomToSelection();
      });
    // Nodes can be dragged with a mouse. Touch keeps its taps and the page scroll.
    if (window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
      nodeEnter.call(d3.drag()
        .filter(event => !event.button && !event.ctrlKey && event.type === 'mousedown')
        .on('start', function() { d3.select(this).interrupt('layout'); })
        .on('drag', function(event, d) {
          d.x = event.x;
          d.y = event.y;
          d.dragged = true;
          d3.select(this).attr('transform', `translate(${d.x},${d.y})`).classed('is-dragging', true);
          redrawLinksOf(d.id);
          setHover(null);
        })
        .on('end', function(event, d) {
          d3.select(this).classed('is-dragging', false);
          if (!d.dragged) return;
          v.pinned.set(d.id, { fx: d.x / v.width, fy: d.y / v.height });
          v.last.set(d.id, { x: d.x, y: d.y });
        }));
    }

    const allNodes = nodeEnter.merge(node)
      .attr('class', d => `policy-node kind-${d.kind}${d.tone ? ` ${d.tone}` : ''}${d.isNew ? ' is-new' : ''}${d.grown ? ` is-grown-${d.grown}` : ''}${d.learned ? ` is-learned-${d.learned}` : ''}${d.inside ? ' has-key' : ''}${d.plate ? ' has-plate' : ''}`)
      .attr('aria-label', d => nodeAria(d, model))
      .style('--pg-delay', d => `${Math.round(Math.min(1, Math.hypot(d.x - layout.cx, d.y - layout.cy) / layout.far) * 520)}ms`);
    allNodes.each(function(d) {
      const group = d3.select(this);
      const reach = d.r * (d.kind === 'boundary' ? 1.3 : 1);
      group.select('.policy-node-hit').attr('r', Math.max(22, reach + 6));
      group.select('.policy-node-halo').attr('r', reach + 9);
      group.select('.policy-node-glow').attr('r', reach * (d.learned === 'added' ? 2.7 : 2.1));
      group.select('.policy-node-learned').attr('r', d.learned === 'edited' && !d.grown ? reach + 6 : 0);
      group.select('.policy-node-grow').attr('r', d.grown ? reach + 6 : 0);
      group.select('.policy-node-focus').attr('r', reach + 5);
      group.select('.policy-node-shape').attr('d', shapePath(d.kind, d.r));
      group.select('.policy-node-core').attr('r', d.kind === 'root' && !d.inside ? 5 : 0);
      group.select('.policy-map-id').text(d.inside);
      group.select('.policy-node-new').attr('r', d.isNew ? 4.5 : 0).attr('cx', reach * 0.74).attr('cy', -reach * 0.74);
      drawPictures(group.select('.policy-node-pictures'), d);
      if (model.web) model.web.view.paint(group, d);
      const label = group.select('.policy-node-label');
      const text = label.select('text');
      const place = d.at.label;
      label.style('display', place ? null : 'none');
      if (!place) return;
      const signature = `${place.anchor}|${d.lines.join('\n')}`;
      if (text.attr('data-signature') !== signature) {
        text.attr('data-signature', signature).attr('text-anchor', place.anchor).selectAll('tspan').remove();
        d.lines.forEach((line, index) => text.append('tspan').attr('x', 0).attr('dy', index ? 15 : 0).text(line));
      }
      label.select('rect')
        .attr('x', place.box.x - place.x).attr('y', place.box.y - place.y)
        .attr('width', d.plate ? place.box.w : 0).attr('height', d.plate ? place.box.h : 0);
      const to = `translate(${Math.round(place.x * 10) / 10},${Math.round(place.y * 10) / 10})`;
      if (moving && label.attr('transform')) label.transition('layout').duration(560).ease(d3.easeCubicInOut).attr('transform', to);
      else label.interrupt('layout').attr('transform', to);
    });
    if (moving) allNodes.transition('layout').duration(560).ease(d3.easeCubicInOut).attr('transform', d => `translate(${d.x},${d.y})`).attr('opacity', 1).on('end', function() { this.removeAttribute('opacity'); });
    else allNodes.interrupt('layout').attr('transform', d => `translate(${d.x},${d.y})`).attr('opacity', null);

    v.last = new Map(model.nodes.map(d => [d.id, { x: d.x, y: d.y }]));
    hook('drawn', v);
    paintState();
    window.rushGraphGlow?.drawn(v, { moving });

    const pulse = model.nodes.map(d => d.id).filter(id => pendingPulseNodeIds.has(id));
    if (pulse.length) {
      const hit = allNodes.filter(d => pulse.includes(d.id)).classed('pulse-new', true);
      pulse.forEach(id => pendingPulseNodeIds.delete(id));
      window.setTimeout(() => hit.classed('pulse-new', false), 2400);
    }
  }

  function redrawLinksOf(id) {
    const v = view;
    if (!v?.model) return;
    const byId = new Map(v.model.nodes.map(node => [node.id, node]));
    v.links.selectAll('path.policy-link')
      .filter(d => d.sourceId === id || d.targetId === id)
      .interrupt('layout')
      .attr('d', d => { d.d = linkPath(d, byId.get(d.sourceId), byId.get(d.targetId), v.layout); return d.d; });
    hook('linksMoved');
    window.rushGraphGlow?.moved();
  }

  // ---- selection, hover and keyboard ----------------------------------------

  function paintState() {
    const v = view;
    if (!v?.model) return;
    const model = v.model;
    const id = currentFocus && model.neighbors.has(currentFocus) ? currentFocus : null;
    const nodes = model.web ? model.nodes : currentPayload?.nodes || [];
    const ancestors = id ? ancestorChain(id, nodes) : new Set();
    const descendants = id ? descendantSet(id, nodes) : new Set();
    const near = id ? model.neighbors.get(id) : new Set();
    // With the change of a digit graph, the answers of its digits stay lit too.
    const [along, there] = model.web ? model.web.view.reach(model, id) : [new Set(), []];
    const related = new Set([...(id ? [id] : []), ...ancestors, ...descendants, ...near, ...there]);
    const lit = v.hoverId && model.neighbors.has(v.hoverId) ? v.hoverId : (v.keyId && model.neighbors.has(v.keyId) ? v.keyId : null);
    const [litLinks, litThere] = model.web ? model.web.view.reach(model, lit) : [new Set(), []];
    const litSet = lit ? new Set([...model.neighbors.get(lit), ...litThere]) : new Set();
    // Search and the legend switches only change what is lit. The layout stays put.
    const hits = searchHits(model, v.query);
    v.hits = hits;
    const filteredOut = node => v.hiddenKinds.has(node.kind);
    const goneIds = new Set(model.nodes.filter(filteredOut).map(node => node.id));
    const linkGone = d => v.hiddenLinks.has(d.kind) || goneIds.has(d.sourceId) || goneIds.has(d.targetId);
    const faded = d => (!!hits && !hits.has(d.id)) || (v.newOnly && !d.isNew);
    const wanted = v.keyId || id || v.layout.rootId;
    const tabStop = goneIds.has(wanted) ? v.layout.rootId : wanted;
    const hasTabStop = model.nodes.some(node => node.id === tabStop);

    v.nodes.selectAll('g.policy-node')
      .classed('is-filtered', filteredOut)
      .classed('search-hit', d => !!hits && hits.has(d.id))
      .classed('is-faded', faded)
      .attr('aria-hidden', d => (filteredOut(d) ? 'true' : null))
      .classed('selected', d => d.id === id)
      .classed('ancestor', d => ancestors.has(d.id))
      .classed('descendant', d => descendants.has(d.id))
      .classed('neighbor', d => d.id !== id && near.has(d.id))
      .classed('dimmed', d => !!id && !related.has(d.id))
      .classed('hover-trace', d => !!lit && litSet.has(d.id))
      .classed('hover-dim', d => !!lit && !litSet.has(d.id))
      .classed('is-lit', d => d.id === lit)
      .attr('aria-pressed', d => String(d.id === id))
      .attr('tabindex', (d, index) => ((hasTabStop ? d.id === tabStop : index === 0) ? 0 : -1));
    const inChain = (d, set) => (set.has(d.sourceId) || d.sourceId === id) && (set.has(d.targetId) || d.targetId === id);
    const fadedIds = new Set(model.nodes.filter(faded).map(node => node.id));
    v.links.selectAll('path.policy-link')
      .classed('is-filtered', linkGone)
      .classed('is-faded', d => (v.newOnly ? !d.isNew : (fadedIds.has(d.sourceId) || fadedIds.has(d.targetId))))
      .classed('trace', d => !!id && (d.sourceId === id || d.targetId === id || along.has(d.key)))
      .classed('ancestor-edge', d => !!id && ancestors.size > 0 && inChain(d, ancestors))
      .classed('descendant-edge', d => !!id && descendants.size > 0 && inChain(d, descendants))
      .classed('dimmed', d => !!id && !(d.sourceId === id || d.targetId === id || along.has(d.key) || inChain(d, ancestors) || inChain(d, descendants)))
      .classed('hover-trace', d => !!lit && (d.sourceId === lit || d.targetId === lit || litLinks.has(d.key)))
      .classed('hover-dim', d => !!lit && d.sourceId !== lit && d.targetId !== lit && !litLinks.has(d.key));
    v.svg.classed('has-selection', !!id).classed('has-hover', !!lit).classed('has-search', !!hits).classed('is-new-only', v.newOnly);
    if (v.focusButton) v.focusButton.disabled = !id;
    updateSearchCount();
    // The explorer shows its own card with the node's metadata. Without it the small callout stays.
    const carded = hook('painted', { id, lit, hits, goneIds, fadedIds, near, related });
    showCallout(carded || model.web ? null : (lit || (model.compact ? id : null)));
  }

  // ---- search, zoom to the selection and the full screen -----------------------

  // Every word typed has to appear in the guideline's id, its short key, its title or its kind.
  function searchHits(model, query) {
    const terms = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length) return null;
    const hits = new Set();
    model.nodes.forEach(node => {
      if (view.hiddenKinds.has(node.kind)) return;
      const text = `${node.id} ${node.key || ''} ${node.title} ${kindLabel(node.kind)}`.toLowerCase();
      if (terms.every(term => text.includes(term))) hits.add(node.id);
    });
    return hits;
  }

  function updateSearchCount() {
    const v = view;
    if (!v?.searchCount) return;
    const hits = v.hits;
    v.searchCount.hidden = !hits;
    if (!hits) { v.searchCount.textContent = ''; return; }
    const total = v.model.nodes.length;
    const text = !hits.size
      ? `No guideline matches “${v.query}”.`
      : `${hits.size} of ${total} guidelines match. ${hits.size > 1 ? 'Enter steps through them.' : 'Enter opens it.'}`;
    if (v.searchCount.textContent !== text) v.searchCount.textContent = text;
  }

  function stepSearchHit(delta) {
    const v = view;
    if (!v?.hits?.size) return;
    const order = v.model.nodes.filter(node => v.hits.has(node.id)).map(node => node.id);
    const at = order.indexOf(currentFocus);
    v.hitIndex = ((at >= 0 ? at : (delta > 0 ? -1 : 0)) + delta + order.length) % order.length;
    applySelection(order[v.hitIndex]);
  }

  function clearSearch() {
    const v = view;
    if (!v) return;
    v.search.value = '';
    v.query = '';
    v.hitIndex = -1;
    paintState();
  }

  // Frame the selected guideline together with the ones it links to.
  function zoomToSelection() {
    const v = view;
    if (!v?.model || !currentFocus) return;
    const ids = v.model.neighbors.get(currentFocus);
    if (!ids) return;
    const points = v.model.nodes.filter(node => ids.has(node.id) && !v.hiddenKinds.has(node.kind));
    if (!points.length) return;
    // The frame holds each node and the title drawn beside it.
    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    points.forEach(node => {
      const reach = Math.max(node.r * 1.3, node.halo) + 8;
      const box = node.at?.label?.box;
      x0 = Math.min(x0, node.x - reach, box ? node.x + box.x : Infinity);
      x1 = Math.max(x1, node.x + reach, box ? node.x + box.x + box.w : -Infinity);
      y0 = Math.min(y0, node.y - reach, box ? node.y + box.y : Infinity);
      y1 = Math.max(y1, node.y + reach, box ? node.y + box.y + box.h : -Infinity);
    });
    const pad = 28;
    x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
    const [low, high] = v.zoom.scaleExtent();
    const k = Math.max(low, Math.min(high, 2.6, Math.min(v.width / (x1 - x0), v.height / (y1 - y0))));
    const to = d3.zoomIdentity.translate(v.width / 2 - k * (x0 + x1) / 2, v.height / 2 - k * (y0 + y1) / 2).scale(k);
    v.userZoomed = true;
    v.svg.classed('is-zoomed', true).interrupt('zoom');
    smooth(v.svg, 420).call(v.zoom.transform, to);
  }

  function graphBlock() {
    return view?.wrap.closest('.policy-graph-block') || null;
  }

  function isExpanded() {
    return !!graphBlock()?.classList.contains('is-expanded');
  }

  // The full screen is the same block laid over the page, so nothing is reloaded and the
  // selection, zoom and version are kept. Escape or the same button puts it back.
  function setExpanded(on) {
    const v = view;
    const block = graphBlock();
    if (!v || !block || on === isExpanded()) return;
    // The page goes back to where it was, so the top bar stays whole.
    if (on) v.restAt = window.scrollY;
    block.classList.toggle('is-expanded', on);
    document.documentElement.classList.toggle('policy-graph-expanded', on);
    v.bar?.full(on);
    if (on) {
      block.setAttribute('role', 'dialog');
      block.setAttribute('aria-modal', 'true');
      block.setAttribute('aria-labelledby', 'policyGraphTitle');
      block.scrollTop = 0;
    } else {
      ['role', 'aria-modal', 'aria-labelledby'].forEach(name => block.removeAttribute(name));
      // The list of rules has a place of its own under Details, so the page goes back to the drawing.
      if (block.closest('[data-lab-part="graph"]')) window.rushGraphExplorer?.setMode('map');
    }
    v.bar?.focusFull();
    if (!on) window.scrollTo({ top: v.restAt || 0, behavior: 'instant' });
  }

  document.addEventListener('keydown', event => {
    if (!isExpanded()) return;
    const block = graphBlock();
    window.rushGrowBar.hold(event, block, () => setExpanded(false));
  });

  function showCallout(id) {
    const v = view;
    const node = id ? v.model.nodes.find(item => item.id === id) : null;
    if (!node) {
      v.callout.style('display', 'none');
      return;
    }
    // A node that already shows its whole title beside it needs no callout.
    const squash = text => String(text || '').replace(/\s+/g, ' ').trim();
    if (!v.model.compact && node.lines.length && squash(node.lines.join(' ')) === squash(node.title)) {
      v.callout.style('display', 'none');
      return;
    }
    const lines = wrapLabel(node.title, 30, 3);
    const titleWidth = Math.max(...lines.map(line => textWidth(line, CALLOUT_FONT))) * 1.05;
    const idWidth = textWidth(node.id, CALLOUT_ID_FONT) * 1.05;
    const w = Math.max(titleWidth, idWidth) + 22;
    const h = lines.length * 17 + 32;
    const reach = Math.max(node.r * (node.kind === 'boundary' ? 1.3 : 1), node.halo) + 10;
    // Try above, below and both sides; take the spot that hides the fewest nodes,
    // counting the linked ones (the ones the reader is looking for) three times.
    const linked = v.model.neighbors.get(node.id) || new Set();
    const label = node.at.label;
    const spots = [
      { x: node.x - w / 2, y: node.y - reach - h },
      { x: node.x - w / 2, y: node.y + reach },
      { x: node.x + reach, y: node.y - h / 2 },
      { x: node.x - reach - w, y: node.y - h / 2 },
      // A few images stand on one side of their rule only, so the other side is free close to it.
      ...(node.pictures.length ? [{ x: node.x - w / 2, y: node.y + node.r + 14 }, { x: node.x - w / 2, y: node.y - node.r - 14 - h }] : [])
    ];
    let spot = null;
    let spotCost = Infinity;
    spots.forEach((raw, index) => {
      const x0 = Math.max(6, Math.min(v.width - w - 6, raw.x));
      const y0 = Math.max(6, Math.min(v.height - h - 6, raw.y));
      let cost = index * 0.6 + (Math.abs(x0 - raw.x) + Math.abs(y0 - raw.y)) * 0.02;
      v.model.nodes.forEach(other => {
        const px = Math.max(x0, Math.min(other.x, x0 + w));
        const py = Math.max(y0, Math.min(other.y, y0 + h));
        // The labeled images around a rule should stay in view as well.
        pictureSpots(other).forEach(at => {
          if (at.x + at.half > x0 && at.x - at.half < x0 + w && at.y + at.half > y0 && at.y - at.half < y0 + h) cost += 5;
        });
        if ((px - other.x) ** 2 + (py - other.y) ** 2 >= (other.r + 3) ** 2) return;
        cost += other.id === node.id ? 40 : linked.has(other.id) ? 3 : 1;
      });
      if (label) {
        const lx = node.x + label.box.x;
        const ly = node.y + label.box.y;
        if (x0 < lx + label.box.w && x0 + w > lx && y0 < ly + label.box.h && y0 + h > ly) cost += 2;
      }
      if (cost < spotCost) {
        spotCost = cost;
        spot = { x: x0, y: y0 };
      }
    });
    const { x, y } = spot;
    v.callout.style('display', null).attr('transform', `translate(${Math.round(x)},${Math.round(y)})`).attr('class', `policy-callout kind-${node.kind}`).raise();
    v.callout.select('rect').attr('width', w).attr('height', h);
    const title = v.callout.select('.policy-callout-title');
    title.selectAll('tspan').remove();
    lines.forEach((line, index) => title.append('tspan').attr('x', 11).attr('y', 21 + index * 17).text(line));
    v.callout.select('.policy-callout-id').attr('x', 11).attr('y', lines.length * 17 + 21).text(node.id);
  }

  function setHover(id) {
    if (!view || view.hoverId === id) return;
    view.hoverId = id;
    paintState();
  }

  function setKeyFocus(id) {
    if (!view || view.keyId === id) return;
    view.keyId = id;
    paintState();
  }

  function focusNode(id) {
    const v = view;
    if (!v) return;
    v.nodes.selectAll('g.policy-node').attr('tabindex', d => (d.id === id ? 0 : -1))
      .filter(d => d.id === id).each(function() { this.focus({ preventScroll: true }); });
  }

  function onGraphKey(event) {
    const v = view;
    if (!v?.model || event.altKey || event.ctrlKey || event.metaKey) return;
    const from = event.target instanceof Element ? event.target.closest('g.policy-node') : null;
    const datum = from ? d3.select(from).datum() : null;
    const steps = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (datum && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      applySelection(datum.id);
    } else if (datum && steps[event.key]) {
      event.preventDefault();
      const [sx, sy] = steps[event.key];
      let best = null;
      let bestScore = Infinity;
      v.model.nodes.forEach(node => {
        if (node.id === datum.id || v.hiddenKinds.has(node.kind)) return;
        const dx = node.x - datum.x;
        const dy = node.y - datum.y;
        const along = dx * sx + dy * sy;
        if (along < 6) return;
        const score = along + Math.abs(dx * sy - dy * sx) * 2.2;
        if (score < bestScore) { bestScore = score; best = node; }
      });
      if (best) focusNode(best.id);
    } else if (datum && event.key === 'Home') {
      event.preventDefault();
      focusNode(v.layout.rootId);
    } else if (event.key === 'Escape' && currentFocus) {
      event.preventDefault();
      applySelection(null);
    } else if (event.key === '+' || event.key === '=') {
      v.userZoomed = true;
      v.svg.classed('is-zoomed', true);
      smooth(v.svg, 220).call(v.zoom.scaleBy, 1.33);
    } else if (event.key === '-' || event.key === '_') {
      v.userZoomed = true;
      v.svg.classed('is-zoomed', true);
      smooth(v.svg, 220).call(v.zoom.scaleBy, 0.75);
    } else if (event.key === '0') {
      goHome(true);
    } else if ((event.key === 'f' || event.key === 'F') && currentFocus) {
      zoomToSelection();
    }
  }

  // When the reader has zoomed in, bring a newly selected node back into the frame.
  // Says whether the drawing moves for it.
  function revealNode(id) {
    const v = view;
    if (!v?.userZoomed) return false;
    const node = v.model?.nodes.find(item => item.id === id);
    if (!node) return false;
    const t = d3.zoomTransform(v.svgNode);
    const x = t.applyX(node.x);
    const y = t.applyY(node.y);
    if (x > 40 && x < v.width - 40 && y > 40 && y < v.height - 40) return false;
    smooth(v.svg, 320).call(v.zoom.translateTo, node.x, node.y);
    return true;
  }

  // On a phone the card of a rule lies over the lower end of the screen, so the drawing moves up to the
  // bar at the top. In the full screen or on a short screen it is taller than the room above the card.
  // Then it moves on until the rule itself stands clear.
  function clearTheCard(id, moving) {
    const layout = view?.wrap.querySelector('.policy-graph-layout');
    if (!layout || !isShown(view.canvas) || getComputedStyle(layout).flexDirection !== 'column') return;
    const canvas = view.canvas.getBoundingClientRect(), card = layout.querySelector('.policy-graph-side').getBoundingClientRect(), behavior = motionOk() ? 'smooth' : 'auto';
    const rule = view.nodes.selectAll('g.policy-node').filter(d => d.id === id).node();
    const end = 10 + (moving || !rule ? canvas.top + canvas.height / 2 + 40 : rule.getBoundingClientRect().bottom);
    if (isExpanded()) {
      if (end > card.top) graphBlock().scrollBy({ top: end - card.top, behavior });
      return;
    }
    // The card sticks to the lower end of the screen while the drawing is in view.
    const top = Math.max(canvas.top - window.rushGrowBar.barEnd() - 8, end - (window.innerHeight - 10 - card.height));
    if (Math.abs(top) > 4) window.scrollBy({ top, behavior });
  }

  // `still`: the page stays where it is, because the reader chose nothing just now.
  function applySelection(id, { keepPanel = false, still = keepPanel } = {}) {
    const nodes = [...(currentPayload?.nodes || []), ...(view?.model?.nodes || []).filter(one => one.extra)];
    const node = id ? nodes.find(n => n.id === id) : null;
    currentFocus = node ? node.id : null;
    const panel = qs('#policyGraphPanel');
    const picker = qs('#policyNodePicker');
    if (picker) picker.value = currentFocus || '';
    paintState();
    if (!node) {
      if (panel) {
        panel.innerHTML = panelHint();
        fillRules(panel);
        fillImages(panel);
        delete panel.dataset.nodeId;
      }
      return;
    }
    const moving = revealNode(node.id);
    if (keepPanel && panel?.dataset.nodeId === node.id) return;
    openPanel(node);
    if (!still) clearTheCard(node.id, moving);
  }

  function renderGraph(payload, focusId = null) {
    const sameVersion = !!currentPayload && currentPayload.version === payload.version && view?.area === policyGraphArea();
    currentPayload = payload;
    currentVersion = payload.version || currentVersion;
    // focusId is selection state only, not a filter: the full graph is always drawn. A labeled digit or an answer
    // is drawn from the rules, so only the finished drawing tells whether the choice still exists (applySelection).
    currentFocus = focusId || null;

    const wrap = qs('#policyGraphSvgWrap');
    if (!wrap) return;
    if (!window.d3) {
      setUnavailable('The graph library could not load. Reload the page to try again.');
      return;
    }
    const existing = view && view.wrap === wrap && wrap.contains(view.svgNode);
    const v = ensureShell(wrap);
    if (v.area !== policyGraphArea()) {
      v.area = policyGraphArea();
      v.pinned.clear();
      v.last.clear();
      v.userZoomed = false;
    }
    draw({ animate: existing });
    applySelection(currentFocus, { keepPanel: existing && sameVersion, still: existing });
    wake();
    playAfterRender();
    renderBar();
    announce();
  }

  function openPolicyNodeById(id) {
    const nodeId = String(id || '');
    if (!nodeId || !currentPayload) return false;
    const node = (currentPayload.nodes || []).find(item => item.id === nodeId);
    if (!node) return false;
    // The graph lives in the Prompt lab. A guideline cited on another page opens it there.
    window.rushLab?.open('graph', { scroll: false });
    applySelection(nodeId);
    const target = qs('#grow') || (isShown(view?.canvas) ? qs('.policy-graph-block') : null);
    target?.scrollIntoView({ behavior: motionOk() ? 'smooth' : 'auto', block: 'start' });
    return true;
  }

  window.rushOpenPolicyNode = openPolicyNodeById;

  // What graph-explorer.js reads and calls. Everything here is the graph's own state and helpers.
  window.rushPolicyGraph = {
    get payload() { return currentPayload; },
    get version() { return currentVersion; },
    get focus() { return currentFocus; },
    get versions() { return availableVersions.slice(); },
    versionName,
    get view() { return view; },
    area: policyGraphArea,
    offline: demoUsesLocalPolicyGraph,
    select: applySelection,
    pickVersion,
    setGrowth,
    lineageFor,
    setHover,
    setKeyFocus,
    repaint: paintState,
    stepSearchHit,
    goHome,
    zoomToSelection,
    nodeKind,
    readingOrder,
    leadOf,
    kindLabel,
    shapePath,
    pictureSpots,
    linkClass,
    edgeSource,
    edgeTarget,
    nodeChip,
    wrapLabel,
    textWidth,
    truncate,
    esc,
    motionOk,
    isShown,
    naturalCompare,
    stripLeadingMarkers,
    LINK_KINDS,
    NODE_KINDS,
    ICONS,
    LABEL_FONT
  };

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

  // Off by default: see PREFETCH_BASELINE at the top of this file.
  async function prefetchBaseline(version) {
    const list = versionsWith(version);
    const previous = list[list.indexOf(version) - 1] || '';
    if (!previous || versionMemo.has(memoKey(previous)) || !window.RUSH_API?.available) return;
    try {
      const params = new URLSearchParams({ version: previous, area: policyGraphArea() });
      const payload = backfillParentEdges(await rushApiGetJson(`/api/policy/graph?${params.toString()}`));
      buildModel(payload, DEFAULT_WIDTH);
      if (currentVersion === version && view) {
        draw({ animate: false });
        applySelection(currentFocus, { keepPanel: true });
      }
    } catch (error) {
      // The marks are an extra. The graph is already drawn without them.
    }
  }

  async function loadGraph(version = '') {
    // A selection carries over to the next version when that guideline is still in it.
    const keepFocus = currentFocus;
    const token = ++loadToken;
    // Static-local demos (mnist) can render straight from repo files when the
    // API is unavailable. When the API is present, still prefer the area-scoped
    // /api/policy/* endpoints so selectors never mix versions across demos.
    if (demoUsesLocalPolicyGraph() && !window.RUSH_API?.available) {
      try {
        status('Loading policy graph…');
        const payload = await loadStaticLocalGraph();
        if (token !== loadToken) return;
        backfillParentEdges(payload);
        currentVersion = payload.version || version;
        populateVersions(payload.available_versions, payload.version);
        renderGraph(payload, keepFocus);
        const confusedCount = payload.edges.filter(e => (e.edge_type || e.type) === 'confused_with').length;
        status(`Loaded ${payload.nodes?.length || 0} nodes, ${payload.edges?.length || 0} edges (${confusedCount} confused_with).`);
      } catch (error) {
        if (token !== loadToken) return;
        const wrap = qs('#policyGraphSvgWrap');
        if (wrap) wrap.innerHTML = `<div class="empty-state">${esc(error.message)}</div>`;
        status(`Policy graph failed: ${error.message}`, true);
      }
      return;
    }
    if (!window.RUSH_API?.available) {
      setUnavailable();
      return;
    }
    try {
      status('Loading policy graph…');
      const payload = await graphPayload(version);
      // Only the newest request is drawn, so quick stepping cannot land on a stale version.
      if (token !== loadToken) return;
      // A reply for another area or version is refused, so the map never shows one policy under another's name.
      const area = policyGraphArea();
      if (payload.area && payload.area !== area) throw new Error(`The server answered with the ${payload.area} policy, not ${area}.`);
      if (version && payload.version && payload.version !== version) throw new Error('The server answered with another graph.');
      // A run that is still learning can keep a rule after the list was read. The example grows no more.
      if (!made[payload.version] && !(example && listed.has(payload.version)) && !/^v0\./.test(payload.version || 'v0.')) await loadPolicyVersionsForArea();
      // The file of the main question has a short title. A learned graph shows what judges are asked.
      payload.nodes?.forEach(node => { if (node.title) node.title = titled(node.title); });
      const root = isLearned(payload) && payload.nodes.find(node => node.id === policyGraphRootId());
      if (root) root.title = await window.rushStudyFormat.simpleQuestion(area) || root.title;
      if (token !== loadToken) return;
      backfillParentEdges(payload);
      currentVersion = payload.version || version;
      populateVersions(payload.available_versions || window.RUSH_API?.catalog?.policyVersions || [currentVersion], payload.version || currentVersion);
      renderGraph(payload, keepFocus);
      const backfilled = payload._backfilled_edges;
      const backfillNote = backfilled ? ` · inferred parent links · ${backfilled.explicit + backfilled.prefix + backfilled.root}` : '';
      status(`Loaded ${payload.nodes?.length || 0} nodes, ${payload.edges?.length || 0} edges${backfillNote}.`);
      if (PREFETCH_BASELINE) prefetchBaseline(currentVersion);
    } catch (error) {
      if (token !== loadToken) return;
      if (demoUsesLocalPolicyGraph()) {
        try {
          const payload = await loadStaticLocalGraph();
          backfillParentEdges(payload);
          currentVersion = payload.version || version;
          populateVersions(payload.available_versions, payload.version);
          renderGraph(payload, keepFocus);
          status(`Loaded local fallback ${payload.nodes?.length || 0} nodes, ${payload.edges?.length || 0} edges.`);
          return;
        } catch (fallbackError) {
          // Surface the original API error below; fallback only improves offline/old-backend demos.
        }
      }
      const wrap = qs('#policyGraphSvgWrap');
      if (wrap) wrap.innerHTML = `<div class="empty-state">${esc(error.message)}</div>`;
      status(`Policy graph failed: ${error.message}`, true);
    }
  }

  async function initPolicyGraph(api) {
    // Static-local demos (mnist) render from repo files if the API is offline.
    if (demoUsesLocalPolicyGraph() && !api.available) {
      qs('#policyGraphVersion')?.addEventListener('change', event => loadGraph(event.target.value));
      await loadGraph(policyGraphVersion());
      return;
    }
    if (!api.available) {
      setUnavailable();
      return;
    }
    const versionPayload = await loadPolicyVersionsForArea();
    // It opens on the last graph of the experiment on show (lab-experiments.js), and in the archive on the fullest one.
    const chosen = await window.rushLabExperiment;
    const lastOf = run => Object.keys(made).filter(version => made[version].run === run).sort((a, b) => made[a].change - made[b].change).at(-1);
    const opensOn = window.rushArchive ? (example || window.rushFullest)?.graph || 'v0.1' : lastOf(chosen?.graph) || window.rushLabExample?.graph || 'v0.0';
    // The field starts empty, so a value here was set while the list loaded: the picked run's
    // version (the Run page follows it). Keep it, or the graph opens on another version than the
    // run's ledger names.
    const early = qs('#policyGraphVersion')?.value || '';
    availableVersions = versionPayload.versions.map(version => version?.version || version);
    populateVersions(versionPayload.versions, early || (availableVersions.includes(opensOn) ? opensOn : versionPayload.current));
    if (window.RUSH_API?.catalog) {
      window.RUSH_API.catalog.policyVersions = versionPayload.versions;
      window.RUSH_API.catalog.currentPolicyVersion = versionPayload.current;
    }
    const selected = qs('#policyGraphVersion')?.value || '';
    qs('#policyGraphVersion')?.addEventListener('change', event => loadGraph(event.target.value));
    await loadGraph(selected);
  }

  // Any change of version that the playback did not make ends it.
  qs('#policyGraphVersion')?.addEventListener('change', () => { if (!play.internal) stopPlay(); renderBar(); });
  rushApiOnReady(initPolicyGraph);
  window.addEventListener('rush-policy-accepted', event => {
    const files = [
      ...(Array.isArray(event.detail?.files_added) ? event.detail.files_added : []),
      ...(Array.isArray(event.detail?.files_changed) ? event.detail.files_changed : [])
    ];
    files.map(nodeIdFromPolicyFile).filter(Boolean).forEach(id => pendingPulseNodeIds.add(id));
  });
})();

// Decision tree view in the Prompt lab.
//
// A tree policy can ask for the digit first, then refine a branch with yes/no questions.
// This view draws the tree for each accepted version, traces the path behind a
// decision, plots the score after each accepted split, and sets the tree run beside a
// knowledge-graph run that used the same items.
//
// Runs come from GET /api/tree-experiments (read-only). When no run is recorded, a hand-written
// example tree stands in so the view can be tried. The example has no scores and says so.
(function () {
  'use strict';

  const section = document.getElementById('policy-tree');
  if (!section) return;

  const glyph = path => `<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`;
  const ICONS = {
    reload: glyph('<path d="M20 12a8 8 0 1 1-2.6-5.9"/><path d="M20 4v5h-5"/>'),
    close: glyph('<path d="m7 7 10 10M17 7 7 17"/>'),
    back: glyph('<path d="M9 7 4 12l5 5"/><path d="M4 12h10a6 6 0 0 1 6 6"/>')
  };

  const TREE_SCHEMA = 'rush-policy-tree/1';
  const DIGITS = [...'0123456789'];
  const MIN_DX = 50;
  const MAX_DX = 84;
  const LEVEL = 86;
  const ROW = 56;
  const PAD = 30;
  const NODE_FONT = '650 14px "Geist Variable", system-ui, sans-serif';

  // Hand-written examples, in the nested form the tree tools accept ({question, yes, no} or
  // {label}). They show the view. Nothing grew or scored them.
  const Q = (question, yes, no) => ({ question, yes, no });
  const L = label => ({ label });
  const EXAMPLES = {
    MNIST_Digits: Q('Does the digit contain a closed loop?',
      Q('Are there two closed loops, one above the other?',
        L('8'),
        Q('Is the loop in the lower half, with a stroke rising above it?',
          L('6'),
          Q('Is the loop in the upper half, with a stroke falling below it?',
            Q('Is the top of the loop a pointed corner, with a crossbar through the stem?', L('4'), L('9')),
            L('0')))),
      Q('Is the digit a single, mostly vertical stroke?',
        L('1'),
        Q('Is there a horizontal bar across the top?',
          Q('Does a long diagonal fall from the right end of that bar?', L('7'), L('5')),
          Q('Does the digit end in a flat base line?', L('2'), L('3'))))),
    Flagged_Digits: Q('Does the digit contain a closed loop?', L('flag'), L('no_flag')),
    Generative_AI: Q('Is any text in the image garbled or built from letter-like shapes?',
      L('gen_ai'),
      Q('Do hands, teeth or eyes show errors, such as extra fingers or mismatched pupils?',
        L('gen_ai'),
        Q('Is sensor noise or film grain even across the whole frame?',
          Q('Do shadows and reflections agree with a single light source?', L('not_gen_ai'), L('gen_ai')),
          Q('Are skin and surfaces unnaturally smooth, with no pores or fine texture?', L('gen_ai'), L('not_gen_ai')))))
  };
  const LABEL_NAMES = {
    gen_ai: ['AI-generated', 'AI'],
    not_gen_ai: ['Not AI-generated', 'Not AI'],
    flag: ['Flag', 'Flag'],
    no_flag: ['Do not flag', 'No flag']
  };

  const state = {
    askedTree: (() => { try { return new URLSearchParams(window.location.search).get('tree'); } catch (err) { return null; } })(),
    mode: 'graph',
    started: false,
    api: null,
    runs: [],
    published: [],
    study: null,
    runId: null,
    detail: null,
    example: false,
    versions: [],
    index: 0,
    qNumber: new Map(),
    selected: null,
    hover: null,
    trace: null,
    full: false,
    stage: null,
    zoom: 1,
    playing: false,
    timer: null,
    token: 0,
    graphPick: 0,
    lastPos: new Map(),
    geometry: null,
    chartIndex: null,
    // Questions whose branches are folded away in the diagram.
    folded: new Set(),
    // Many trees, merged (PR 10's forest.json): the forests of this dataset, the one shown, and
    // each question's rule (questions whose answers agree are one rule).
    forests: [],
    forest: null,
    forestId: null,
    ruleOf: new Map(),
    ruleTone: new Map(),
    ruleUse: new Map()
  };
  let els = null;
  let measureContext = null;
  // The validation images on their way through the tree (tree-images.js).
  const images = window.rushTreeImages({
    esc, icons: ICONS,
    label: value => fullLabel(value),
    answer: value => answerName(value),
    judge: id => modelLabel(id),
    version: () => current(),
    playing: () => state.playing,
    number: id => state.qNumber.get(id),
    question: id => current().tree.nodes.get(id)?.question || '',
    changed: focus => {
      const leaf = images.leaf();
      if (leaf && unfoldTo(leaf)) renderTree(true);
      renderPanel();
      paint();
      if (leaf) { els.panel.scrollTop = 0; scrollToNode(leaf); liftNode(leaf); }
      if (focus) els.panel.querySelector(focus)?.focus({ preventScroll: true });
    },
    closed: from => select(current().tree.nodes.has(from) && from !== 'r' ? from : state.selected)
  });

  // ---- helpers --------------------------------------------------------------

  function esc(value) {
    return String(value ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  }
  function activeDemo() {
    return typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
  }
  function area() {
    return activeDemo()?.policyGraph?.area || 'Generative_AI';
  }
  function positiveClass() {
    return activeDemo()?.positiveClass || null;
  }
  function motionOk() {
    return !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }
  function isNum(value) {
    return typeof value === 'number' && Number.isFinite(value);
  }
  function pct(value, digits = 1) {
    return isNum(value) ? `${(value * 100).toFixed(digits)}%` : 'Not recorded';
  }
  function points(value) {
    if (!isNum(value)) return '';
    const v = value * 100;
    return `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(1)} pts`;
  }
  function money(value) {
    if (!isNum(value)) return 'Not recorded';
    return `$${value.toFixed(value >= 100 ? 0 : value >= 1 ? 2 : 4)}`;
  }
  function plural(n, one, many) {
    return `${n} ${n === 1 ? one : (many || `${one}s`)}`;
  }
  function fullLabel(label) {
    return LABEL_NAMES[label]?.[0] || String(label).replace(/_/g, ' ');
  }
  function shortLabel(label) {
    const text = String(label);
    if (LABEL_NAMES[text]) return LABEL_NAMES[text][1];
    return text.length <= 8 ? text.replace(/_/g, ' ') : `${text.slice(0, 7)}…`;
  }
  function textWidth(text) {
    if (!measureContext) measureContext = document.createElement('canvas').getContext('2d');
    if (!measureContext) return String(text).length * 7.4;
    measureContext.font = NODE_FONT;
    return measureContext.measureText(String(text)).width;
  }
  function parentId(id) {
    const cut = id.lastIndexOf('.');
    return cut < 0 ? null : id.slice(0, cut);
  }
  function branchOf(id) {
    return id.endsWith('.y') ? 'yes' : id.endsWith('.n') ? 'no' : /^r\.\d$/.test(id) ? id.slice(-1) : null;
  }
  function answerName(branch) {
    return branch === 'yes' ? 'Yes' : branch === 'no' ? 'No' : branch;
  }
  function pathTo(id) {
    const out = [];
    for (let at = id; at; at = parentId(at)) out.unshift(at);
    return out;
  }
  function current() {
    return state.versions[state.index] || null;
  }
  function setStatus(message) {
    if (els?.status) els.status.textContent = message || '';
  }

  // ---- model ----------------------------------------------------------------

  function nestedToNodes(nested, id = 'r', out = []) {
    if (nested.question) {
      out.push({ kind: 'question', node_id: id, question: nested.question, label: '' });
      nestedToNodes(nested.yes, `${id}.y`, out);
      nestedToNodes(nested.no, `${id}.n`, out);
    } else {
      out.push({ kind: 'leaf', node_id: id, label: nested.label });
    }
    return out;
  }

  // Some questions the model is never asked. In a tree that grew on a second look (pair_growth.py), the
  // labeled image that looks most like the new one settles whether the model's answer is in doubt.
  const isSettled = node => node?.kind === 'question' && Boolean(node.provenance?.settled_by);
  const isAsked = node => node?.kind === 'question' && !isSettled(node);
  // How the drawing, the lists and the cards call a question: by its number, or by the other answer in doubt.
  function nameOf(node) {
    if (!isSettled(node)) return `Q${state.qNumber.get(node.id) || ''}`;
    const [, a, b] = /between (.+) and (.+)\?$/.exec(node.question) || [];
    return a ? `or ${shortLabel(a === node.label ? b : a)}?` : 'in doubt?';
  }

  function normalizeTree(raw) {
    const nodes = new Map();
    (Array.isArray(raw?.nodes) ? raw.nodes : []).forEach(item => {
      if (!item || typeof item.node_id !== 'string') return;
      if (item.options != null && (item.node_id !== 'r' || item.kind !== 'question'
        || !Array.isArray(item.options) || item.options.length !== DIGITS.length
        || !DIGITS.every((digit, i) => digit === item.options[i]))) {
        throw new Error('Invalid digit options');
      }
      nodes.set(item.node_id, {
        id: item.node_id,
        kind: item.kind === 'question' ? 'question' : 'leaf',
        label: String(item.label ?? ''),
        question: String(item.question || ''),
        questionId: item.question_id ? String(item.question_id) : null,
        defaultBranch: item.default_branch || null,
        provenance: item.provenance && typeof item.provenance === 'object' ? item.provenance : null,
        stats: item.stats && typeof item.stats === 'object' ? item.stats : null,
        depth: item.node_id.split('.').length - 1,
        options: item.options || null,
        children: [],
        yes: null,
        no: null
      });
    });
    nodes.forEach(node => {
      if (node.kind !== 'question') return;
      if (node.options) {
        node.children = node.options.map(digit => nodes.get('r.' + digit));
        if (node.children.some(child => !child) || node.defaultBranch) throw new Error('Incomplete digit tree');
        return;
      }
      node.yes = nodes.get(`${node.id}.y`) || null;
      node.no = nodes.get(`${node.id}.n`) || null;
      // A question that lost a child cannot route, so it is drawn as the leaf it falls back to.
      if (!node.yes || !node.no) node.kind = 'leaf';
      else node.children = [node.yes, node.no];
    });
    const root = nodes.get('r') || null;
    const reachable = new Map();
    (function walk(node) {
      if (!node) return;
      reachable.set(node.id, node);
      node.children.forEach(walk);
    })(root);
    const list = [...reachable.values()];
    // What lies under each node, and how many fit answers reached it. A run records the
    // counts on its leaves, so a question's count is the sum over the leaves under it.
    (function measure(node) {
      if (!node) return null;
      if (node.kind !== 'question') {
        const counts = node.stats?.class_counts && typeof node.stats.class_counts === 'object' ? node.stats.class_counts : null;
        const total = counts ? Object.values(counts).reduce((sum, value) => sum + (Number(value) || 0), 0) : 0;
        const n = isNum(node.stats?.n_samples) ? node.stats.n_samples : total;
        node.below = { leaves: 1, questions: 0, height: 0, labels: new Set([node.label]) };
        node.flow = n > 0 ? { n, counts: counts || {} } : null;
        return node;
      }
      const sides = node.children.map(measure);
      node.below = {
        leaves: sides.reduce((n, side) => n + side.below.leaves, 0),
        questions: sides.reduce((n, side) => n + side.below.questions, 1),
        height: 1 + Math.max(...sides.map(side => side.below.height)),
        labels: new Set(sides.flatMap(side => [...side.below.labels]))
      };
      if (sides.every(side => side.flow)) {
        const counts = {};
        sides.forEach(side => Object.entries(side.flow.counts).forEach(([label, value]) => { counts[label] = (counts[label] || 0) + (Number(value) || 0); }));
        node.flow = { n: sides.reduce((n, side) => n + side.flow.n, 0), counts };
      } else {
        node.flow = null;
      }
      return node;
    })(root);
    return {
      version: String(raw?.version || ''),
      root,
      nodes: reachable,
      // True when every leaf carries its count, so branch widths can show where the answers went.
      hasFlow: !!root?.flow && root.kind === 'question',
      leaves: list.filter(node => node.kind === 'leaf').length,
      questions: list.filter(node => node.kind === 'question').length,
      // One question can be asked in several branches, and some the model is never asked.
      different: new Set(list.filter(isAsked).map(node => node.question)).size,
      places: list.filter(isAsked).length,
      depth: list.reduce((max, node) => Math.max(max, node.depth), 0)
    };
  }

  // A question keeps its number wherever a tree asks it, in the order the run added them. Kept
  // versions count without gaps, and dropped questions follow. The first question stays the first one, also
  // where the run changed its wording.
  function numberQuestions(versions) {
    const numbers = new Map(versions.filter(version => version.tree.root?.options).map(version => [version.tree.root.question, 1]));
    const when = node => node.provenance?.cycle ?? 0;
    const at = node => node.id.replace(/y/g, 'a');      // Yes comes before no, and digits count up.
    const asked = version => [...version.tree.nodes.values()].filter(isAsked)
      .sort((a, b) => when(a) - when(b) || a.depth - b.depth || (at(a) < at(b) ? -1 : 1));
    [...versions.filter(v => !v.working), ...versions.filter(v => v.working)].forEach(version =>
      asked(version).forEach(({ question }) => { if (!numbers.has(question)) numbers.set(question, Math.max(0, ...numbers.values()) + 1); }));
    versions.forEach(version => { version.numbers = new Map(asked(version).map(node => [node.id, numbers.get(node.question)])); });
    state.numberOf = numbers;
    state.qNumber = current().numbers;
  }

  // In how many branches a tree asks this question.
  const branchesOf = (tree, { question }) => [...tree.nodes.values()].filter(node => node.kind === 'question' && node.question === question).length;

  function leaveForest() {
    state.forest = null;
    state.forestId = null;
    state.ruleOf = new Map();
    state.ruleTone = new Map();
    state.ruleUse = new Map();
  }

  function useExample() {
    const nested = EXAMPLES[area()] || EXAMPLES.Generative_AI;
    const tree = normalizeTree({ version: 'example', nodes: nestedToNodes(nested) });
    leaveForest();
    state.example = true;
    state.detail = null;
    state.runId = null;
    state.versions = [{ name: 'example', tree, cycle: null, added: new Set(), split: null, gate: null, validation: null }];
    state.index = 0;
    numberQuestions(state.versions);
  }

  function useDetail(detail) {
    const experiment = detail?.experiment || {};
    const trees = detail?.trees || {};
    const names = Object.keys(trees)
      .filter(name => /^t\d+$/.test(name) && trees[name]?.schema === TREE_SCHEMA)
      .sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
    if (!names.length) return false;
    const cycles = Array.isArray(experiment.cycles) ? experiment.cycles : [];
    const accepted = new Map();
    cycles.forEach(cycle => (cycle.splits || []).forEach(split => {
      if (split.status === 'accepted' && split.new_version) accepted.set(split.new_version, { cycle: cycle.k, split });
    }));
    const baseline = cycles.find(cycle => cycle.k === 0);
    const trajectory = new Map((experiment.benchmark?.trajectory || []).map(row => [row.version, row]));
    let before = null;
    state.versions = names.map((name, position) => {
      const tree = normalizeTree(trees[name]);
      const hit = accepted.get(name);
      const added = new Set();
      if (before) tree.nodes.forEach((node, id) => { if (!before.nodes.has(id)) added.add(id); });
      const gate = position === 0
        ? baseline?.metrics?.test?.system?.macro_f1
        : hit?.split?.gate?.value_after;
      const entry = {
        name,
        tree,
        cycle: hit?.cycle ?? trajectory.get(name)?.accepted_at_cycle ?? null,
        added,
        split: hit?.split?.leaf_id || null,
        gate: isNum(gate) ? gate : null,
        validation: isNum(trajectory.get(name)?.system_macro_f1) ? trajectory.get(name).system_macro_f1 : null
      };
      before = tree;
      return entry;
    });
    leaveForest();
    state.example = false;
    state.detail = detail;
    state.versions = growthFrames(cycles, trees, state.versions) || state.versions;
    state.index = state.versions.length - 1;
    numberQuestions(state.versions);
    return true;
  }

  // Since 2026-12-22 a run can stack several questions between two validation checks. It saves the
  // working tree of every iteration that added one (k3.json) beside the kept versions (t1.json).
  // One frame for each addition and for each check, and the kept tree last.
  function growthFrames(cycles, trees, kept) {
    const saved = c => c.k && trees[`k${c.k}`]?.schema === TREE_SCHEMA;
    if (!cycles.some(saved)) return null;
    let base = { ...kept[0], traces: [kept[0].name] };
    const frames = [];
    const same = (tree, node) => tree.nodes.get(node.id)?.question === node.question;
    // The questions of a tree that another one does not ask at the same place.
    const beyond = (tree, other) => [...tree.nodes.values()].filter(n => n.question && !same(other, n)).map(n => n.question);
    const add = frame => {
      const before = frames.at(-1)?.tree;
      const nodes = [...frame.tree.nodes.values()];
      frames.push({ ...frame,
        added: new Set(before ? nodes.filter(n => !before.nodes.has(n.id) || (n.question && !same(before, n))).map(n => n.id) : []),
        waiting: new Set(nodes.filter(n => n.question && !same(base.tree, n)).map(n => n.id)) });
    };
    add(base);
    cycles.filter(c => c.k).forEach(c => {
      if (saved(c)) {
        const picked = (c.splits || []).filter(s => s.chosen), split = picked.find(s => s.status !== 'skipped') || picked[0];
        add({ name: `k${c.k}`, traces: [`k${c.k}`], tree: normalizeTree(trees[`k${c.k}`]), working: true, cycle: c.k, split: split?.leaf_id || null });
      }
      const made = kept.find(v => v.name === (c.new_version || (c.splits || []).find(s => s.new_version)?.new_version));
      const outcome = made ? 'kept' : c.stack_gate?.outcome;
      if (!outcome || outcome === 'not gated') return;
      const check = { outcome, cycles: c.stack_gate?.cycles || [c.k], gate: c.gate || null }, working = frames.at(-1).tree;
      Object.assign(check, made ? { kept: beyond(made.tree, base.tree), out: beyond(working, made.tree) }
        : outcome === 'on trial' ? { kept: beyond(working, base.tree), out: [] } : { kept: [], out: beyond(working, base.tree) });
      if (made) { base = { ...made, traces: [made.name, `k${c.k}`] }; add({ ...base, cycle: c.k, split: null, check }); return; }
      // A stack on trial stays, and the next additions join it. A dropped one leaves the last kept tree.
      const [tree, traces] = outcome === 'on trial' ? [working, [`k${c.k}`]] : [base.tree, base.traces];
      add({ name: `check${c.k}`, traces, tree, working: true, cycle: c.k, split: null, check });
    });
    if (frames.at(-1).name !== base.name) add({ ...base, working: true, split: null });
    frames.at(-1).final = true;
    return frames;
  }

  // The versions that validation kept, without the working trees between them.
  const keptVersions = () => state.versions.filter(v => !v.working);
  // How many different questions the run added. Validation can keep several of them in one check.
  const learnedCount = () => { const [first, last] = [keptVersions()[0], keptVersions().at(-1)]; return first ? Math.max(0, last.tree.different - first.tree.different) : 0; };
  const isStacked = () => state.versions.some(v => v.working);

  // ---- many trees, merged ------------------------------------------------------
  // Grow trees from several seeds and compare decision paths after merging. The
  // forest record (data/tree-forests/<id>/forest.json, schema rush.tree_forest.v1) holds the trees,
  // the merges, every question's rule and the convergence numbers. The tree shown first is the
  // merge that passed the gate against the best single tree (the higher validation accuracy, the
  // model-written one on a tie), else the best single tree; never picked by the benchmark.
  const RULE_TONES = 5;
  function forestShownIndex(versions, forest) {
    const passing = versions.filter(v => v.kind !== 'single' && v.gateVsBest?.pass === true);
    if (passing.length) {
      const acc = v => (isNum(v.scores?.validation?.accuracy) ? v.scores.validation.accuracy : -1);
      passing.sort((a, b) => acc(b) - acc(a) || (a.kind === 'merge-llm' ? -1 : b.kind === 'merge-llm' ? 1 : 0));
      return versions.indexOf(passing[0]);
    }
    const best = versions.findIndex(v => v.key === forest.best_single_by_validation_accuracy);
    return best >= 0 ? best : 0;
  }

  function useForest(forest) {
    const trees = forest?.trees || {};
    const names = Object.keys(trees).filter(name => trees[name]?.tree?.schema === TREE_SCHEMA)
      .sort((a, b) => (Number(a.replace(/\D/g, '')) || 0) - (Number(b.replace(/\D/g, '')) || 0));
    if (!names.length) return false;
    const runs = new Map((forest.runs || []).map(run => [run.tree, run]));
    const versions = names.map((name, i) => ({
      name: `Tree ${i + 1}`, key: name, kind: 'single', run: runs.get(name),
      tree: normalizeTree(trees[name].tree), scores: trees[name].scores || {},
      cycle: null, added: new Set(), split: null, gate: null, validation: null
    }));
    const merges = forest.merges || {};
    [['fit', 'Merged', 'merge-fit'], ['llm', 'Merged by model', 'merge-llm']].forEach(([key, name, kind]) => {
      const merge = merges[key];
      if (!merge?.tree || merge.tree.schema !== TREE_SCHEMA) return;
      versions.push({
        name, key, kind, tree: normalizeTree(merge.tree), scores: merge.scores || {}, gateVsBest: merge.gate_vs_best || null,
        rationale: merge.rationale || null, cycle: null, added: new Set(), split: null, gate: null, validation: null
      });
    });
    state.ruleOf = new Map((forest.questions || []).filter(q => q.question_id && q.rule)
      .map(q => [q.question_id, { rule: q.rule, sign: Number(q.sign) === -1 ? -1 : 1, question: q.question }]));
    // Which trees use each rule (singles only), and a tone for every rule two or more trees share.
    const use = new Map();
    versions.filter(v => v.kind === 'single').forEach(v => {
      rulesOfTree(v.tree).forEach(rule => { if (!use.has(rule)) use.set(rule, new Set()); use.get(rule).add(v.key); });
    });
    state.ruleUse = use;
    const shared = [...use.entries()].filter(([, set]) => set.size >= 2)
      .sort((a, b) => b[1].size - a[1].size || ruleNumber(a[0]) - ruleNumber(b[0]));
    state.ruleTone = new Map(shared.map(([rule], i) => [rule, i < RULE_TONES ? i : 'more']));
    state.versions = versions;
    state.example = false;
    state.detail = null;
    state.forest = forest;
    state.forestId = forest.forest_id;
    state.index = forestShownIndex(versions, forest);
    numberQuestions([versions[state.index]]);
    return true;
  }
  function ruleNumber(rule) { return Number(String(rule).replace(/\D/g, '')) || 0; }
  function ruleOfNode(node) { return node?.questionId ? state.ruleOf.get(node.questionId) || null : null; }
  function rulesOfTree(tree) {
    const out = new Set();
    tree.nodes.forEach(node => { if (node.kind === 'question') { const r = ruleOfNode(node); if (r) out.add(r.rule); } });
    return out;
  }
  function ruleText(rule) {
    const hit = [...state.ruleOf.values()].find(r => r.rule === rule && r.sign === 1) || [...state.ruleOf.values()].find(r => r.rule === rule);
    return hit?.question || rule;
  }
  function toneClass(rule) {
    const tone = state.ruleTone.get(rule);
    return tone === undefined ? 'tone-solo' : tone === 'more' ? 'tone-more' : `tone-${tone}`;
  }
  const singleCount = () => state.versions.filter(v => v.kind === 'single').length;
  const bestSingle = () => state.versions.find(v => v.key === state.forest?.best_single_by_validation_accuracy) || null;

  // A tree's shape, small: questions as dots in their rule's colour, leaves as rings.
  function miniTreeSvg(tree, width = 112, height = 56) {
    const leaves = [];
    const walk = (node, depth) => {
      if (!node) return null;
      if (node.kind !== 'question') { const at = { node, depth, x: leaves.length }; leaves.push(at); return at; }
      const kids = node.children.map(child => walk(child, depth + 1));
      return { node, depth, x: (kids[0].x + kids[kids.length - 1].x) / 2, kids };
    };
    const root = walk(tree.root, 0);
    if (!root) return '';
    const depth = Math.max(1, tree.depth);
    const span = Math.max(1, leaves.length - 1);
    const X = x => 8 + (x / span) * (width - 16);
    const Y = d => 7 + (d / depth) * (height - 14);
    const links = [];
    const dots = [];
    const draw = item => {
      (item.kids || []).forEach(kid => { links.push(`<path d="M${X(item.x).toFixed(1)},${Y(item.depth).toFixed(1)}L${X(kid.x).toFixed(1)},${Y(kid.depth).toFixed(1)}"/>`); draw(kid); });
      if (item.node.kind === 'question') {
        const r = ruleOfNode(item.node);
        dots.push(`<circle class="tvf-q ${r ? toneClass(r.rule) : 'tone-solo'}" cx="${X(item.x).toFixed(1)}" cy="${Y(item.depth).toFixed(1)}" r="4"/>`);
      } else {
        dots.push(`<circle class="tvf-leaf" cx="${X(item.x).toFixed(1)}" cy="${Y(item.depth).toFixed(1)}" r="2.4"/>`);
      }
    };
    draw(root);
    return `<svg class="tvf-mini" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" aria-hidden="true"><g class="tvf-links">${links.join('')}</g>${dots.join('')}</svg>`;
  }


  // ---- shell ----------------------------------------------------------------

  function ensureShell() {
    if (els) return;
    section.innerHTML = `
      <h3 id="treeViewTitle" class="ui-sr">Decision tree</h3>
      <div class="tv-head" data-only="archive">
        <label for="tvRun">Tree of another run</label>
        <div class="tv-run-row">
          <select id="tvRun"></select>
          <button type="button" id="tvReload" aria-label="Reload the tree runs" title="Reload the tree runs">${ICONS.reload}</button>
        </div>
        <p class="tv-elsewhere"><a href="${esc(window.rushScopeUrl?.(true, '#lab') || '#lab')}">Graphs of all earlier runs <span aria-hidden="true">→</span></a><a href="#findings">Results of every run <span aria-hidden="true">→</span></a></p>
      </div>
      <div class="tv-body">
        <div class="tv-layout">
          <div class="tv-stage">
            <div class="tv-canvas" id="tvCanvas">
              <svg id="tvSvg" role="group" aria-label="Decision tree" aria-describedby="tvKeys"></svg>
              <div class="tv-tip" id="tvTip" hidden></div>
              <p class="ui-sr" id="tvKeys">Arrow keys move between questions and leaves. Number keys follow digit answers. Y and N follow the yes and no branches. Enter opens one. F folds or opens the branch under a question. Escape clears the selection.</p>
            </div>
            <p class="tv-pan-note" id="tvPan"></p>
            <div id="tvGrow"></div>
            <div class="tv-versions" id="tvVersions"></div>
            <button type="button" class="tv-walk" id="tvWalk">Walk one image through it <span aria-hidden="true">→</span></button>
            <p class="tv-run-note" id="tvStart" hidden></p>
            <details id="tvShapes">
              <summary>What the shapes mean</summary>
              <div class="tv-key" id="tvKey"></div>
            </details>
          </div>
          <aside class="tv-panel" id="tvPanel" aria-live="polite"></aside>
        </div>
        <div class="tv-banner" id="tvBanner" role="note" hidden></div>
        <a id="tvReport" href="#treeReportMount" hidden>See results and split decisions →</a>
      </div>
      <details id="tvPath" open hidden>
        <summary>How it learned, step by step</summary>
        <div id="treeSteps"></div>
      </details>
      <details id="tvList">
        <summary>All its questions as a list</summary>
        <div class="tv-list">
          <p class="tv-run-note" id="tvDepth"></p>
          <div class="tv-outline" id="tvOutline"></div>
          <div id="tvRoutes" class="tv-routes"></div>
        </div>
      </details>
      <details id="tvArchive">
        <summary>Every question it tried</summary>
        <div id="tvDigitPanel"></div>
        <p class="tv-run-note" id="tvRunNote"></p>
        <section class="tv-trail" id="tvTrail" aria-labelledby="tvTrailTitle"></section>
        <div class="tv-readouts">
          <section class="tv-card" id="tvConvergence" aria-label="Convergence"></section>
          <section class="tv-card" id="tvValue" aria-label="Tree versus knowledge graph"></section>
        </div>
      </details>
      <details id="tvCost" hidden>
        <summary>Spending by agent and model</summary>
        <div class="tv-spend" id="tvSpend"></div>
      </details>
      <span id="tvStatus" class="ui-sr" role="status"></span>`;
    const pick = selector => section.querySelector(selector);
    els = {
      run: pick('#tvRun'), runNote: pick('#tvRunNote'), reload: pick('#tvReload'), banner: pick('#tvBanner'),
      versions: pick('#tvVersions'), digitPanel: pick('#tvDigitPanel'), routes: pick('#tvRoutes'), canvas: pick('#tvCanvas'), svg: pick('#tvSvg'), tip: pick('#tvTip'),
      outline: pick('#tvOutline'), key: pick('#tvKey'), panel: pick('#tvPanel'), walk: pick('#tvWalk'),
      convergence: pick('#tvConvergence'), value: pick('#tvValue'), status: pick('#tvStatus'),
      title: pick('#treeViewTitle'), depth: pick('#tvDepth'), list: pick('#tvList'), shapes: pick('#tvShapes'), grow: pick('#tvGrow'), pan: pick('#tvPan'), archive:pick('#tvArchive'), cost:pick('#tvCost'), spend:pick('#tvSpend'), report:pick('#tvReport')
    };

    els.archive.addEventListener('toggle', () => {
      if (els.archive.open && current() && !state.study) renderConvergence();
    });
    els.bar = window.rushGrowBar?.mount(els.grow, {
      what: 'tree', id: 'tv', onPlay: togglePlay, onPick: (index) => { stopPlay(); showVersion(index); }, onFull: () => setFull(!state.full)
    });
    els.bar?.full(false);
    els.list.addEventListener('toggle', () => renderOutline());
    els.run.addEventListener('change', async () => {
      await selectRun(els.run.value);
      // From the other runs under Details, the tree that was chosen is the next thing to see.
      if (section.closest?.('[data-lab-part="runs"]')) window.rushLab?.open('tree');
    });
    els.reload.addEventListener('click', () => loadRuns({ keep: true }));
    els.walk.addEventListener('click', () => startTrace());
    els.versions.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target.closest('button') : null;
      if (target?.dataset.tvVersion) { stopPlay(); showVersion(Number(target.dataset.tvVersion)); }
    });
    els.panel.addEventListener('click', onPanelClick);
    els.routes.addEventListener('click', event => {
      const target = event.target.closest('[data-tv-node]');
      if (target) showNode(target.dataset.tvNode);
    });
    els.pan.addEventListener('click', event => {
      const button = event.target instanceof Element ? event.target.closest('[data-tv-action="unfold"]') : null;
      if (!button) return;
      state.folded.clear();
      renderTree(true);
      renderPanel();
    });
    els.outline.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target.closest('[data-tv-node]') : null;
      if (target) showNode(target.dataset.tvNode);
    });
    document.addEventListener?.('keydown', event => { if (state.full) window.rushGrowBar.hold(event, section, () => setFull(false)); });
    els.svg.addEventListener('keydown', onTreeKey);
    els.svg.addEventListener('click', event => {
      if (event.target === els.svg && !state.trace) select(null);
    });
    els.value.addEventListener('click', event => {
      const target = event.target instanceof Element ? event.target.closest('[data-tvf-show]') : null;
      if (!target) return;
      stopPlay();
      showVersion(Number(target.dataset.tvfShow));
      els.canvas.scrollIntoView({ behavior: motionOk() ? 'smooth' : 'auto', block: 'nearest' });
    });
    els.value.addEventListener('change', event => {
      if (event.target instanceof HTMLSelectElement && event.target.id === 'tvGraphRun') {
        state.graphPick = Number(event.target.value) || 0;
        renderValue();
      }
    });
    if ('ResizeObserver' in window) {
      let lastWidth = 0;
      new ResizeObserver(() => {
        const width = Math.round(els.canvas.clientWidth);
        if (!width || width === lastWidth) return;
        lastWidth = width;
        if (state.mode === 'tree' && state.versions.length) { renderTree(false); renderConvergence(); }
      }).observe(els.canvas);
    }
    document.fonts?.ready?.then(() => { if (state.mode === 'tree' && state.versions.length) renderTree(false); });
  }

  // ---- data -----------------------------------------------------------------

  // A fresh growth experiment and its independent sampling trials each have
  // their own final topology. Never infer the leaf labels from the wording.
  function studyTrees(study) {
    if (!study || study.area !== area()) return [];
    const names = {'decisions/gpt-6-luna':'Luna','decisions/gemini-decision-2':'Gemini'};
    const choices = [];
    for (const run of study.runs) {
      const model = names[run.model] || run.model;
      for (const record of [run, ...(run.sampling?.arms || [])]) {
        if (!record.nodes?.length) continue;
        const steps = record.steps || [record.step];
        const accepted = steps.filter(s=>s.status==='accepted');
        const tree = normalizeTree({nodes:record.nodes.map(n=>{
          const step = n.question && accepted.find(s=>s.chosen===n.question);
          const question = step && step.candidates.find(q=>q.question===n.question);
          return {node_id:n.id, kind:n.question?'question':'leaf', question:n.question, label:n.label,
            provenance:step ? {cycle:step.k, criterion:'Gini', gain:question?.gini, p_value:question?.training_p,
              yes:question?.yes, no:question?.no} : null};
        })});
        if (!tree.root || tree.nodes.size!==record.nodes.length || tree.questions!==accepted.length) continue;
        const source = record.method==='uncertain' ? 'Low confidence' : record.method==='random' ? 'Random sample'
          : plural(steps.length, 'round');
        const title = model+' · '+source+(tree.questions?'':' · No split');
        choices.push({id:record.experiment_id, title, tree, method:record.method});
      }
    }
    return choices;
  }

  function useStudy(item) {
    leaveForest();
    state.example = false;
    state.study = item;
    state.detail = null;
    state.runId = item.id;
    state.versions = [{name:item.title, tree:item.tree, added:new Set()}];
    state.index = 0;
    numberQuestions(state.versions);
  }

  async function loadRuns({ keep = false } = {}) {
    const token = ++state.token;
    let runs = [];
    let failed = false;
    let forests = [];
    if (state.api?.available && typeof window.rushApiGetJson === 'function') {
      setStatus('Loading tree runs…');
      const [runList, forestList] = await Promise.allSettled([
        window.rushApiGetJson(`/api/tree-experiments?area=${encodeURIComponent(area())}`),
        window.rushApiGetJson(`/api/tree-forests?area=${encodeURIComponent(area())}`)
      ]);
      if (runList.status === 'fulfilled') runs = Array.isArray(runList.value?.experiments) ? runList.value.experiments : [];
      else failed = true;
      if (forestList.status === 'fulfilled') forests = Array.isArray(forestList.value?.forests) ? forestList.value.forests : [];
    }
    if (token !== state.token) return;
    const study = window.rushArchive ? await window.rushTreeStudy : null;
    // Outside the archive the lab's experiment says which tree to open (lab-experiments.js).
    const chosen = await window.rushLabExperiment;
    if (token !== state.token) return;
    state.published = studyTrees(study);
    const exposed = id => state.published.some(item => item.id === id);
    // The example that the lab opens with can come from either side.
    const scoped = id => window.rushLabExample?.tree === id || window.rushIsArchived(id) === window.rushArchive;
    runs = runs.filter(run => !exposed(run.experiment_id) && scoped(run.experiment_id));
    forests = forests.filter(forest => scoped(forest.forest_id));
    state.runs = runs;
    state.forests = forests;
    state.listFailed = failed;
    const keepForest = keep && state.forestId && forests.some(f => f.forest_id === state.forestId);
    // A real set of trees opens first. "readout_incomplete" has every tree and its merges (only the
    // benchmark readout stopped), and the publish step copies it, so it counts as finished here too.
    const realForest = forests.find(f => f.live && (f.status === 'completed' || f.status === 'readout_incomplete') && f.n_trees >= 2);
    // A link with ?tree=<run or forest id> (from the Findings section) opens that one, on the first load.
    const asked = state.askedTree || (window.rushArchive ? window.rushFullest?.tree : chosen?.tree);
    state.askedTree = null;
    const listed = id => exposed(id) || runs.some(run => run.experiment_id === id);
    const askedPick = !asked ? null
      : listed(asked) ? asked
        : forests.some(f => f.forest_id === asked) ? `forest:${asked}` : null;
    const previous = keepForest ? `forest:${state.forestId}` :
      keep && listed(state.runId) ? state.runId : null;
    const deep = runs.find(run => !run.dry_run && !run.simulated && run.status === 'completed' && run.grown_tree);
    const earlier = realForest ? `forest:${realForest.forest_id}` :
      (runs.find(run => !run.dry_run && !run.simulated && run.status === 'completed') || runs[0])?.experiment_id;
    // A tree of one question or none never opens by itself. Its record links to it.
    const wanted = previous || askedPick || deep?.experiment_id || earlier;
    await selectRun(wanted || '');
  }

  async function selectRun(runId) {
    const token = ++state.token;
    stopPlay();
    state.selected = null;
    state.hover = null;
    state.trace = null;
    state.graphPick = 0;
    state.folded.clear();
    state.lastPos = new Map();
    els.versions.style.minHeight = '';
    images.reset(null);
    let ok = false;
    const item = state.published.find(r=>r.id===runId);
    // A growing tree is read again after each question it keeps. What the visitor has open stays open.
    if (!runId || runId !== state.runId) els.archive.open=false;
    if (item) {
      useStudy(item);
      renderAll();
      setStatus(item.title);
      return;
    }
    if (String(runId).startsWith('forest:')) {
      const forestId = runId.slice('forest:'.length);
      setStatus('Loading the trees…');
      try {
        const payload = await window.rushApiGetJson(`/api/tree-forests/${encodeURIComponent(forestId)}`);
        if (token !== state.token) return;
        ok = useForest(payload?.forest);
        if (ok) state.runId = null;
      } catch (error) {
        if (token !== state.token) return;
      }
      if (ok) {
        state.study = null;
        renderAll();
        setStatus(`Loaded ${plural(singleCount(), 'tree')}${state.versions.length > singleCount() ? ' and their merges' : ''}.`);
        return;
      }
    } else if (runId) {
      setStatus('Loading the tree…');
      try {
        const detail = await window.rushApiGetJson(`/api/tree-experiments/${encodeURIComponent(runId)}`);
        if (token !== state.token) return;
        ok = useDetail(detail);
        if (ok) { state.runId = runId; images.reset(runId, detail.traced); }
      } catch (error) {
        if (token !== state.token) return;
      }
    }
    state.study = null;
    if (!ok) useExample();
    renderAll();
    if (state.example) setStatus(state.listFailed ? 'Tree runs could not be loaded. Showing the example.' : 'Showing the example tree.');
    else setStatus('Loaded the tree.');
  }

  // ---- render: header, banner, versions --------------------------------------

  function runDate(id, started) {
    // A run id can have a descriptive tag before its UTC timestamp.
    const stamp = /(?:^|-)(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})/.exec(id || '')
      || /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(started || '');
    if (!stamp) return '';
    const [, year, month, day, hour, minute] = stamp.map(Number);
    return new Date(Date.UTC(year, month - 1, day, hour, minute)).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  }

  function runOption(run) {
    const bits = [];
    if (run.simulated) bits.push('simulated');
    else if (run.dry_run) bits.push('dry run');
    else if (run.status && run.status !== 'completed') bits.push(String(run.status).replace(/_/g, ' '));
    const date = runDate(run.experiment_id, run.started_at);
    const type = run.k_max===0 ? 'Reading of a tree' : run.n_accepted===0 ? 'Starting tree' : run.n_accepted>0 ? 'Grown tree' : 'Tree';
    // Trees grown with one reader each differ by that reader.
    const [reader, ...others] = run.judge_models || [];
    const name = date ? `${type} · ${date}${reader && !others.length ? ` · ${modelLabel(reader)}` : ''}` : run.experiment_id.replace(/^texp-/, '');
    const details = [run.experiment_id, `seed ${run.seed ?? 'not set'}`, plural(run.n_accepted || 0, 'split')];
    return `<option value="${esc(run.experiment_id)}" title="${esc(details.join(' · '))}">${esc([name, ...bits].join(' · '))}</option>`;
  }

  function forestOption(forest) {
    const date = runDate(forest.forest_id, forest.started_at);
    const count = Number(forest.n_trees);
    const name = `${count ? plural(count, 'tree') : 'Several trees'} · ${date || forest.forest_id.replace(/^fexp-/, '')}`;
    const bits = [];
    if (!forest.live) bits.push('simulated');
    else if (forest.status && !['completed', 'readout_incomplete'].includes(forest.status)) bits.push(String(forest.status).replace(/_/g, ' '));
    return `<option value="forest:${esc(forest.forest_id)}" title="${esc(forest.forest_id)}">${esc(name)}${bits.length ? ` · ${esc(bits.join(' · '))}` : ''}</option>`;
  }

  function datasetName() {
    return { MNIST_Digits: 'MNIST', Flagged_Digits: 'Digits with made-up labels' }[area()] || 'GenAI images';
  }

  function isStartingTree(version) {
    return version.name === (state.detail?.experiment?.base_tree?.version || 't0');
  }

  function renderHead() {
    const single = state.runs.map(runOption).join('');
    const group = (label,choices)=>choices ? `<optgroup label="${label}">${choices}</optgroup>` : '';
    // The trees of the first growth study have at most one question, so only the one on show is listed.
    const study = state.study ? `<option value="${esc(state.study.id)}">${esc(state.study.title)}</option>` : '';
    const options = study + group('Many trees, merged',state.forests.map(forestOption).join('')) +
      group('Recorded runs',single) +
      '<option value="">Handwritten example</option>';
    const shown = current().tree;
    els.depth.textContent = `${treeSize(shown)}. Depth counts the questions${[...shown.nodes.values()].some(isSettled) ? ' and checks' : ''} on the longest path.`;
    els.archive.hidden = Boolean(state.study || state.example);
    els.report.hidden = !state.study;
    const seedNote = section.querySelector('#tvStart');
    seedNote.hidden = !state.study;
    if (state.study) seedNote.textContent = 'Initially predicted AI for every image · '+plural(shown.questions,'split')+' kept';
    if (els.runHtml !== options) { els.run.innerHTML = options; els.runHtml = options; }
    els.run.value = state.forest ? `forest:${state.forestId}` : (state.runId || '');
    els.run.title = state.example ? 'Example tree' : (state.forestId || state.runId || '');
    if (state.study) {
      els.title.textContent=datasetName()+' · '+state.study.title;
      els.banner.hidden=true;
      return;
    }
    if (state.forest) { renderForestHead(); return; }
    const experiment = state.detail?.experiment;
    // Count split attempts, not iterations. An iteration can try several
    // splits, or none. Keep the same definition as the split trail.
    const splits = (experiment?.cycles || []).filter(c => c?.k).flatMap(c => c.splits || []);
    const kept = splits.filter(s => s.status === 'accepted').length;
    els.runNote.textContent = state.example
      ? (state.runs.length ? 'Choose a recorded run to see its tree.' : 'No tree run is recorded for this dataset yet.')
      : [
        experiment?.pool?.length ? `${plural(experiment.pool.length, 'question')} written, checked ${plural(splits.length, 'time')}`
          : splits.length ? `${kept} of ${plural(splits.length, 'question')} kept` : '',
        (experiment?.judge_models || []).length ? plural(experiment.judge_models.length, 'judge') : '',
        experiment?.splits?.gate_n ? `${experiment.splits.gate_n} validation images` : '',
        experiment?.benchmark?.n ? `${experiment.benchmark.n} benchmark (test) images` : '',
        experiment?.seed != null ? `seed ${experiment.seed}` : ''
      ].filter(Boolean).join(' · ') + (experiment?.growth_stopped ? `. ${experiment.growth_stopped}` : '');

    const version = current();
    const stage = state.example ? 'Example tree'
      : version.working && !version.final ? `Working tree, iteration ${version.cycle}`
      : isStartingTree(version) ? 'Starting tree' : 'Grown tree';
    els.title.textContent = `${datasetName()} · ${stage}`;

    const experimentState = state.detail?.experiment;
    let banner = '';
    if (state.example) {
      banner = `<span class="ui-chip ui-chip--warm">Example</span><span>This tree was written by hand to show the view. No model grew it and it has no scores. Recorded tree runs replace it here.</span>`;
    } else if (experimentState?.simulated) {
      banner = `<span class="ui-chip ui-chip--risk">Simulated</span><span>This is a dry run with answers synthesised from the reference labels. Every number below describes the simulator. None of it is a measurement.</span>`;
    } else if (experimentState?.dry_run) {
      banner = `<span class="ui-chip ui-chip--risk">Dry run</span><span>No model was called in this run. Its numbers come from offline placeholders and are not measurements.</span>`;
    } else if (experimentState?.status === 'running') {
      banner = '<span class="ui-chip ui-chip--cool">Growing</span><span>This run is still growing. A question appears here once it is kept.</span>';
    } else if (experimentState && experimentState.status !== 'completed') {
      banner = `<span class="ui-chip ui-chip--warm">${esc(String(experimentState.status || 'unfinished').replace(/_/g, ' '))}</span><span>This run did not complete, so its tree and scores are partial.</span>`;
    }
    els.banner.hidden = !banner;
    els.banner.innerHTML = banner;
  }

  // Validation can keep a smaller tree than the run grew. Both stay one tap away.
  function otherSize() {
    if (!isStacked()) return '';
    const last = state.versions.length - 1;
    const most = state.versions.reduce((best, v, i) => {
      const [a, b] = [v.tree, state.versions[best].tree];
      return a.depth > b.depth || (a.depth === b.depth && a.questions > b.questions) ? i : best;
    }, last);
    if (most === last || ![most, last].includes(state.index)) return '';
    const [at, words] = state.index === last ? [most, 'The largest tree it grew'] : [last, 'The tree that was kept'], tree = state.versions[at].tree;
    return ` <button type="button" class="tv-other" data-tv-version="${at}">${words}: ${plural(tree.different, 'question')}, depth ${tree.depth} <span aria-hidden="true">→</span></button>`;
  }

  function renderForestHead() {
    const forest = state.forest;
    const version = current();
    els.runNote.textContent = [
      plural(singleCount(), 'tree'),
      (forest.models || []).length ? plural(forest.models.length, 'router') : '',
      isNum(forest.max_depth) ? `depth up to ${forest.max_depth}` : '',
      isNum(forest.cost_usd_total) && forest.live ? `${money(forest.cost_usd_total)} in all` : ''
    ].filter(Boolean).join(' · ');
    els.title.textContent = `${datasetName()} · ${version.name}`;
    let banner = '';
    if (!forest.live) {
      banner = `<span class="ui-chip ui-chip--risk">Simulated</span><span>No model was called for these trees: the answers come from a simulator, and the questions are placeholders. Every number describes the simulator, not a measurement.</span>`;
    } else if (forest.status === 'readout_incomplete') {
      banner = '<span>Scoring is incomplete. You can still compare the saved trees and merges.</span>';
    } else if (forest.status !== 'completed') {
      banner = `<span class="ui-chip ui-chip--warm">${esc(String(forest.status || 'unfinished').replace(/_/g, ' '))}</span><span>This set of trees did not finish, so some trees, merges or numbers are missing.</span>`;
    }
    els.banner.hidden = !banner;
    els.banner.innerHTML = banner;
  }

  function forestBudgetNote(version) {
    if (version.run?.status !== 'stopped_budget') return '';
    const cap = state.forest.per_tree_max_cost_usd;
    const cost = version.run.cost_usd;
    return `${version.name} stopped at its ${isNum(cap) ? `${money(cap)} ` : ''}budget limit.${isNum(cost) ? ` Recorded cost was ${money(cost)}.` : ''}`;
  }

  function forestMergeModel() {
    const { model, effort } = state.forest.merges?.llm || {};
    const id = model || state.forest.merge_model;
    if (!id) return 'a model';
    // The merge can override the reasoning effort in the model preset.
    const base = String(id).replace(/-(none|minimal|low|medium|high|xhigh)$/, '');
    return effort ? `${modelLabel(base)} (${effort} effort)` : modelLabel(id);
  }

  function forestVersionNote(version) {
    const tree = version.tree;
    const size = treeSize(tree);
    const best = bestSingle();
    if (version.kind === 'single') {
      const seed = version.run?.seed;
      const kept = version.run?.n_accepted;
      const growth = isNum(kept) ? ` ${plural(kept, 'split')} kept.` : '';
      const note = `${version.name} of ${singleCount()}${seed != null ? `, seed ${seed}` : ''}.${growth} ${size}.`;
      return [note, version === best ? 'Highest validation accuracy among single trees.' : '', forestBudgetNote(version)].filter(Boolean).join(' ');
    }
    const how = version.kind === 'merge-fit'
      ? `The fitted merge uses training answers from the shared readout of all ${singleCount()} trees.`
      : `${forestMergeModel()} combined questions from the ${singleCount()} trees.`;
    const gate = version.gateVsBest
      ? ` It ${version.gateVsBest.pass ? 'passed' : 'did not pass'} the gate against ${best ? best.name : 'the best single tree'}.`
      : '';
    return `${how}${gate} Tree size · ${size}.`;
  }
  function modelLabel(id) {
    return window.rushRunPicker?.modelName ? window.rushRunPicker.modelName(String(id)) : String(id).split('/').pop();
  }

  function treeSize(tree) {
    return `${plural(tree.different, 'question')}${tree.places > tree.different ? ` in ${tree.places} places` : ''} · ${plural(tree.leaves, 'path')} · depth ${tree.depth}`;
  }

  // Only the saved all-image panel includes ties. Older system scores
  // exclude those items and cannot stand in for a missing panel.
  function digitComparison(run) {
    if (run?.area !== 'MNIST_Digits' || run.status !== 'completed' || run.dry_run !== false || run.simulated) return '';
    const n = run.splits?.gate_n;
    const first = run.cycles?.[0], last = run.cycles?.at(-1);
    if (!Number.isInteger(n) || n < 1 || first?.k !== 0 || first.tree_after !== run.base_tree?.version
      || !last?.tree_after || last.tree_after !== run.current_tree?.version) return '';
    const a = first.validation_panel, b = last.validation_panel;
    const valid = s => s?.n === n && [s.correct, s.undecided].every(v => Number.isInteger(v) && v >= 0)
      && s.correct + s.undecided <= n && [s.recall,s.fpr].every(v => isNum(v) && v >= 0 && v <= 1);
    if (!valid(a) || !valid(b)) return '';
    const row = (name, left, right) => `<tr><th scope="row">${name}</th><td>${left}</td><td>${right}</td></tr>`;
    // One reader cannot tie with itself.
    const readers = run.judge_models || [], alone = readers.length === 1;
    return `<table><caption>${alone ? esc(modelLabel(readers[0])) : 'Panel'} on ${n.toLocaleString('en-US')} validation images</caption>
      <thead><tr><th scope="col">Metric</th><th scope="col">Step 0</th><th scope="col">Retained</th></tr></thead>
      <tbody>${row('Correct', a.correct, b.correct)}${row('Recall', pct(a.recall), pct(b.recall))}
      ${row('<abbr title="False positive rate">FPR</abbr>', pct(a.fpr,3), pct(b.fpr,3))}
      ${alone ? '' : row('Ties', a.undecided, b.undecided)}</tbody></table>
      <p class="tv-fine">${first.tree_after === last.tree_after ? 'No splits kept. The starting score carries forward. ' : ''}Rates average all ten digits.${alone ? '' : ' Ties count as misses and flag no digit.'}</p>`;
  }

  // "iterations 1 to 4", "iterations 5, 6 and 9"
  function iterations(list) {
    const ks = [...list].sort((a, b) => a - b);
    const row = ks.length > 2 && ks.at(-1) - ks[0] === ks.length - 1;
    const words = row ? `${ks[0]} to ${ks.at(-1)}` : ks.length > 1 ? `${ks.slice(0, -1).join(', ')} and ${ks.at(-1)}` : ks[0];
    return `iteration${ks.length > 1 ? 's' : ''} ${words}`;
  }

  function rateMoves(gate) {
    return isNum(gate?.recall_after) && isNum(gate.fpr_after)
      ? `Recall ${pct(gate.recall_before)} → ${pct(gate.recall_after)}, FPR ${pct(gate.fpr_before)} → ${pct(gate.fpr_after)}.` : '';
  }

  // What a step added: a question by its number, the way the drawing names it, or how many at once.
  const added = (version, places) => {
    const step = `Step ${state.versions.indexOf(version)} of ${state.versions.length - 1}.`;
    // A question stands where the tree before it had an answer.
    const before = state.versions[state.versions.indexOf(version) - 1]?.tree.nodes;
    const fresh = [...version.tree.nodes.values()].filter(node => node.kind === 'question' && before?.get(node.id)?.kind !== 'question'), asked = fresh.filter(isAsked);
    const all = [...new Map(asked.map(node => [node.question, node])).values()].sort((a, b) => state.qNumber.get(a.id) - state.qNumber.get(b.id));
    if (all.length > 1) {
      const known = new Set([...before?.values() || []].map(node => node.question)), first = all.find(node => !known.has(node.question)) || all[0];
      return [step, `Added ${plural(all.length, 'question')}${asked.length > all.length ? ` in ${asked.length} branches` : ''}. ${nameOf(first)} asks: “${first.question}”`];
    }
    if (!all.length && fresh.some(isSettled)) return [step, `An answer in doubt gets a branch of its own, for ${plural(fresh.filter(isSettled).length, 'doubt')}. There the model is asked again, behind labeled images that look like the new one.`];
    const node = version.tree.nodes.get(version.split), number = state.qNumber.get(version.split);
    return node?.question && number ? [step, `Added Q${number}${places > 1 ? ` in ${places} branches` : ''}: “${node.question}”`] : null;
  };
  const startNote = (version) => [`The start: ${plural(version.tree.different, 'question')}.`, version.tree.different === 1 ? `“${version.tree.root.question}”` : ''];

  function frameNote(version) {
    const { check, final, tree } = version;
    if (final) {
      return isStartingTree(version) ? ['Validation kept no question, so the starting tree is the result.']
        : ['The tree that was kept:', `${plural(tree.different, 'question')}, at most ${tree.depth} for one image.`];
    }
    if (!version.working && !check) return startNote(version);
    const step = `Step ${state.versions.indexOf(version)} of ${state.versions.filter(v => !v.final).length - 1}.`;
    const names = list => { const all = [...new Set(list)].map(q => state.numberOf.get(q)).sort((a, b) => a - b).map(n => `Q${n}`); return all.length > 1 ? `${all.slice(0, -1).join(', ')} and ${all.at(-1)}` : all[0] || 'nothing new'; };
    if (check) {
      const { outcome, kept, out } = check;
      return [step, outcome === 'kept' ? `Validation kept ${names(kept)}${out.length ? ` and left out ${plural(out.length, 'other addition')}` : ''}.`
        : outcome === 'rejected' ? `Validation dropped ${names(out)}.`
        : `Validation could not confirm ${names(kept)} yet. ${kept.length > 1 ? 'They stay' : 'It stays'} on trial, and the next questions join.`, rateMoves(check.gate)];
    }
    const node = tree.nodes.get(version.split), places = node?.question ? branchesOf(tree, node) : 0;
    if (!node?.question) return [step, 'A question was added.'];
    const before = state.versions[state.versions.indexOf(version) - 1], known = before && branchesOf(before.tree, node) > 0;
    const name = names([node.question]), others = [...version.added].map(id => tree.nodes.get(id).question).filter(q => q && q !== node.question);
    return [step, `${known ? `${name} is now asked in ${places} branches` : `Added ${name}${places > 1 ? ` in ${places} branches` : ''}`}${others.length ? `, together with ${names(others)}` : ''}: “${node.question}”`];
  }

  // Which iteration added a question, and what validation said about it.
  function questionStory(node) {
    const run = state.detail?.experiment;
    if (!run || !isStacked() || !node.provenance) return null;
    const c = run.cycles.find(x => x.k === node.provenance.cycle);
    const split = c?.splits?.find(x => x.chosen?.question === node.question);
    if (!split) return null;
    const at = isNum(c.stack?.gated_at) ? ` in iteration ${c.stack.gated_at}` : '';
    const end = split.status === 'cut' ? `Taken out before validation: ${split.cut_reason || 'it changed nothing'}`
      : { kept: `Kept by validation${at}.`, rejected: `Dropped by validation${at}.`, 'on trial': 'Still on trial when growth ended.', 'not gated': 'Growth ended before validation checked it.' }[c.stack?.outcome]
        || (split.status === 'accepted' ? `Kept by validation${at}.` : 'Waits for validation.');
    return [c.k, end];
  }

  // A kept step that added no question says itself what it did, like the second look of a tree that grew on pairs
  // of labels (pair_growth.py). Without a version: the first such step of the run.
  const ownStep = (version) => (state.detail?.experiment?.cycles || []).find((c) => c.note && !c.splits?.length && !c.stack_gate
    && c.tree_after !== c.tree_before && (!version || c.tree_after === version.name));
  // A tree is named by how far it had grown: by its questions, or by its steps when one of them added none.
  const growthOf = (version) => state.versions.filter(v => !v.working && !v.check).indexOf(version);
  const stepName = (version) => (state.forest || state.study ? version.name : isStartingTree(version) ? 'Start' : growthOf(version) > 0 ? `${ownStep() ? 'Step' : 'Question'} ${growthOf(version)}` : version.name);

  // What the version on show changed: a few words that stand out, then the rest.
  function versionNote(version) {
    if (state.forest) return ['', forestVersionNote(version)];
    if (isStacked()) return frameNote(version);
    const size = treeSize(version.tree);
    if (state.example) return ['', size];
    const run = state.detail.experiment;
    if (run.k_max === 0) return ['This run read the tree and grew nothing.', size];
    if (isStartingTree(version)) {
      const kept = run.n_accepted;
      return [...startNote(version), kept === 0 ? (run.status === 'completed' ? 'No new question was kept.' : 'No new question kept so far.')
        : isNum(kept) ? `The run went on to add ${learnedCount() || kept}.` : ''];
    }
    return added(version, branchesOf(version.tree, version.tree.nodes.get(version.split) || {}))
      || (ownStep(version) ? [`Step ${state.versions.indexOf(version)} of ${state.versions.length - 1}.`, ownStep(version).note] : ['Split kept.', size]);
  }

  // Different leaves can predict the same digit. Keep each path and expose
  // its final question, even when both answers end in the same prediction.
  function renderRoutes(tree) {
    if (area() !== 'MNIST_Digits') { els.routes.innerHTML = ''; return; }
    const groups = new Map();
    tree.nodes.forEach(node => {
      if (node.kind !== 'leaf') return;
      if (!groups.has(node.label)) groups.set(node.label, []);
      groups.get(node.label).push(node);
    });
    els.routes.innerHTML = [...groups].filter(([, leaves]) => leaves.length > 1).map(([label, leaves]) =>
      `<details><summary>${leaves.length} paths predict ${esc(fullLabel(label))}</summary>
        ${leaves.map((leaf, i) => {
          const parent = tree.nodes.get(parentId(leaf.id));
          const answer = answerName(branchOf(leaf.id));
          return `<button type="button" class="tv-route" data-tv-node="${esc(leaf.id)}" aria-controls="tvPanel">
            <b>Path ${i + 1} · ${nameOf(parent)} · ${answer}</b>
            <span>${esc(parent.question)}</span><small>Show full path →</small></button>`;
        }).join('')}</details>`
    ).join('');
  }

  function renderVersions() {
    const version = current();
    if (!version) { els.versions.innerHTML = ''; return; }
    // Many trees are no growth of one tree, so they are cards. One tree is stepped through by the bar.
    const steps = state.forest || state.example ? 1 : state.versions.length;
    els.bar?.show({ steps, index: steps > 1 ? state.index : 0, playing: state.playing, name: steps > 1 ? versionNote(version)[0] : '' });
    renderRoutes(version.tree);
    if (state.study) { els.versions.innerHTML=''; return; }
    if (state.forest) {
      const shown = forestShownIndex(state.versions, state.forest);
      const cards = state.versions.map((item, position) => {
        const acc = item.scores?.validation?.accuracy;
        const tag = position === shown ? (item.kind === 'single' ? 'best single, shown first' : 'shown first')
          : item.kind !== 'single' ? (item.gateVsBest?.pass ? 'passed the gate' : 'did not pass the gate')
            : item.key === state.forest.best_single_by_validation_accuracy ? 'best single tree' : '';
        return `<button type="button" class="tvf-card${item.kind !== 'single' ? ' is-merge' : ''}" data-tv-version="${position}" aria-pressed="${position === state.index}" title="${esc(forestVersionNote(item))}">
            ${miniTreeSvg(item.tree)}<b>${esc(item.name)}</b><small>${isNum(acc) ? `${pct(acc)} on validation` : `${plural(item.tree.leaves, 'leaf', 'leaves')}`}</small>${tag ? `<i>${esc(tag)}</i>` : ''}${item.run?.status === 'stopped_budget' ? '<small>Stopped at budget limit</small>' : ''}</button>`;
      }).join('');
      els.versions.innerHTML = `<div class="tvf-strip" role="group" aria-label="Trees and their merges">${cards}</div>
        <p class="tv-version-note">${esc(forestVersionNote(version))}</p>`;
      // On a phone the strip scrolls sideways and the tree shown first (a merge) sits at its far
      // end: bring it into view inside the strip, now and when the strip first comes on screen.
      const strip = els.versions.querySelector('.tvf-strip');
      const centre = () => {
        const card = strip?.querySelector('.tvf-card[aria-pressed="true"]');
        if (!card || strip.scrollWidth <= strip.clientWidth) return;
        strip.scrollLeft = card.offsetLeft - strip.offsetLeft - (strip.clientWidth - card.offsetWidth) / 2;
      };
      centre();
      if (strip && 'IntersectionObserver' in window) {
        const seen = new IntersectionObserver((entries) => {
          if (entries.some(entry => entry.isIntersecting)) { centre(); seen.disconnect(); }
        });
        seen.observe(strip);
      }
      return;
    }
    const [lead, ...rest] = versionNote(version);
    els.versions.innerHTML = `<p class="grow-note">${lead ? `<b>${esc(lead)}</b> ` : ''}${esc(rest.filter(Boolean).join(' '))}${otherSize()}</p>`;
    // One step has more to say than the next. The room below the tree does not shrink while it plays.
    if (state.playing) els.versions.style.minHeight = `${els.versions.offsetHeight}px`;
  }

  function showVersion(index, { animate = true } = {}) {
    const next = Math.max(0, Math.min(state.versions.length - 1, index));
    if (next === state.index) return;
    state.index = next;
    if (!state.playing) els.versions.style.minHeight = '';
    const tree = current().tree;
    if (state.forest) {
      // A node at the same position in another tree can ask a different question.
      state.selected = null;
      state.trace = null;
      state.folded.clear();
    }
    if (state.selected && !tree.nodes.has(state.selected)) state.selected = null;
    if (state.trace && !state.trace.path.every(id => tree.nodes.has(id))) state.trace = null;
    els.walk.disabled = tree.root.kind !== 'question';
    els.walk.setAttribute('aria-pressed', String(!!state.trace));
    state.hover = null;
    if (state.forest) numberQuestions([current()]);
    state.qNumber = current().numbers;
    renderHead();
    renderVersions();
    renderTree(animate);
    renderPanel();
    if (state.forest) renderForestValue();
    else markChartVersion();
    followSplit();
    window.dispatchEvent(new CustomEvent('rush-tree-rendered'));
  }

  // A deep tree is wider than a phone. Keep the question that was just added in view.
  function followSplit() {
    if (isStacked()) scrollToNode(current().split);
  }

  function scrollToNode(id) {
    const at = state.lastPos.get(id);
    const { canvas } = els;
    if (!at || canvas.hidden || canvas.scrollWidth <= canvas.clientWidth) return;
    canvas.scrollTo({ left: at.x * state.zoom - canvas.clientWidth / 2, behavior: motionOk() ? 'smooth' : 'auto' });
  }

  // On a phone the card lies over the lower part of the screen. Move the page so that the end of
  // an image's path stands between the top bar and the card.
  function liftNode(id) {
    const at = state.lastPos.get(id);
    const { canvas } = els;
    if (!at || canvas.hidden || state.full) return;
    const card = els.panel.getBoundingClientRect();
    if (card.left > canvas.getBoundingClientRect().left + 40) return;
    const y = els.svg.getBoundingClientRect().top + at.y * state.zoom;
    const top = window.rushGrowBar.barEnd();
    // The card sticks to the lower end of the screen while the tree is in view.
    const end = Math.min(card.top, window.innerHeight - 10 - card.height);
    if (y < top + 40 || y > end - 40) window.scrollBy({ top: y - (top + end) / 2, behavior: motionOk() ? 'smooth' : 'auto' });
  }

  // However many steps there are, it takes about twenty seconds at most.
  const pace = () => Math.max(450, Math.min(1150, 20000 / state.versions.length));

  function togglePlay() {
    if (state.playing) { stopPlay(); return; }
    if (state.versions.length < 2) return;
    state.playing = true;
    if (state.index === state.versions.length - 1) showVersion(0);
    renderVersions();
    const step = () => {
      if (!state.playing) return;
      if (state.index >= state.versions.length - 1) { stopPlay(); return; }
      showVersion(state.index + 1);
      state.timer = window.setTimeout(step, pace());
    };
    state.timer = window.setTimeout(step, 700);
  }

  function stopPlay() {
    if (!state.playing && !state.timer) return;
    state.playing = false;
    window.clearTimeout(state.timer);
    state.timer = null;
    if (els) { renderVersions(); renderPanel(); }
  }

  // ---- render: the tree ------------------------------------------------------

  // The share of a leaf's fit answers that carry the leaf's own label. Null without counts.
  function leafPurity(node) {
    if (!node.flow || !node.flow.n || !Object.keys(node.flow.counts).length) return null;
    return Math.max(0, Math.min(1, (Number(node.flow.counts[node.label]) || 0) / node.flow.n));
  }

  function labelList(labels, most = 3) {
    const names = [...labels].map(fullLabel);
    return names.length > most ? `${names.slice(0, most).join(', ')} and ${names.length - most} more` : names.join(', ');
  }

  // Opens every folded question above a node. Returns true when the picture has to be drawn again.
  function unfoldTo(id) {
    let changed = false;
    pathTo(id).slice(0, -1).forEach(at => { changed = state.folded.delete(at) || changed; });
    return changed;
  }

  function toggleFold(id) {
    const node = current()?.tree.nodes.get(id);
    if (!node || node.kind !== 'question') return;
    if (state.folded.has(id)) {
      state.folded.delete(id);
    } else {
      state.folded.add(id);
      // A selection or a walk inside the branch moves up to the question that now hides it.
      if (state.selected && state.selected.startsWith(`${id}.`)) state.selected = id;
      if (state.trace && state.trace.path.some(at => at.startsWith(`${id}.`))) state.trace.path = pathTo(id);
    }
    state.hover = null;
    renderTree(true);
    renderPanel();
  }

  function nodeText(node) {
    return node.kind === 'question' ? nameOf(node) : shortLabel(node.label);
  }

  // At depth one the entire rule fits in its own node. A question number
  // alone would make readers leave the diagram to understand the split.
  function questionLines(question, w) {
    const lines = [];
    for (const word of question.split(/\s+/)) {
      const line = lines.length && lines[lines.length-1]+' '+word;
      if (!line || textWidth(line)>w-32) lines.push(word);
      else lines[lines.length-1]=line;
    }
    return lines;
  }

  // Keep every answer in view. On a phone, two banks of five share one
  // question in the middle. On a wide screen the ten fit in one row.
  function digitGeometry(tree, width) {
    const columns = width < 520 ? 5 : 10;
    const step = Math.min(width / columns, 76);
    const w = Math.min(width - 32, 400);
    const lines = questionLines(tree.root.question, w);
    const h = lines.length * 20 + 28;
    const folded = state.folded.has('r');
    const height = columns === 5 ? h + 230 : 260;
    const y = folded || columns === 5 ? height / 2 : 30 + h / 2;
    const root = {id:'r', node:tree.root, x:width/2, y, w, h, lines, folded, parent:null};
    const nodes = [root], links = [];
    if (!folded) tree.root.children.forEach((node, i) => {
      const x = width / 2 + step * (i % columns - (columns - 1) / 2);
      const leaf = {id:node.id, node, x, y:columns === 5 && i < 5 ? 34 : height - 34,
        w:38, h:38, text:nodeText(node), parent:'r', folded:false};
      nodes.push(leaf);
      links.push({id:node.id, from:root, to:leaf, branch:branchOf(node.id),
        share:tree.hasFlow ? node.flow.n / tree.root.flow.n : null});
    });
    return {vertical:true, nodes, links, at:new Map(nodes.map(n=>[n.id,n])), width, height};
  }

  function firstSplitGeometry(tree, width) {
    const centre = width / 2;
    const w = Math.min(width - 32, 458);
    const lines = questionLines(tree.root.question, w);
    const h = lines.length * 20 + 28;
    const folded = state.folded.has('r');
    const root = {id:'r',node:tree.root,x:centre,y:22+h/2,w,h,lines,folded,parent:null};
    const nodes = [root], links = [];
    const offset = Math.min(w/4, 113);
    if (!folded) for (const [branch, sign] of [['yes', -1], ['no', 1]]) {
      const node = tree.root[branch];
      const label = fullLabel(node.label);
      const text = textWidth(label) + 26 < offset*2 ? label : shortLabel(node.label);
      const leaf = {id:node.id,node,x:centre+sign*offset,y:h+124,w:Math.max(72,textWidth(text)+26),
        h:42,text,parent:'r',folded:false};
      nodes.push(leaf);
      links.push({id:node.id,from:root,to:leaf,branch,share:null});
    }
    return {vertical:true, nodes, links, at:new Map(nodes.map(n=>[n.id,n])), width,height:h+168};
  }

  function computeGeometry(tree, width) {
    if (tree.root.options && tree.questions === 1) return digitGeometry(tree, width);
    if (state.study && tree.questions===1) return firstSplitGeometry(tree,width);
    const d3 = window.d3;
    const root = d3.hierarchy(tree.root, node => (state.folded.has(node.id) ? null : node.children));
    // With folded branches the picture has fewer ends and may be shallower than the tree.
    const ends = root.leaves().length;
    const deep = root.height;
    // Allocate space for the widest actual question number or label. The
    // 44px touch targets must stay separate, even on a narrow display.
    const widths = new Map(root.descendants().map(({ data }) => {
      const text = textWidth(nodeText(data));
      return [data.id, data.kind === 'question' ? Math.max(38, text + 18) : Math.max(34, text + 20)];
    }));
    const widest = Math.max(...widths.values());
    const minGap = Math.max(MIN_DX, widest + 14);
    let pad = Math.max(PAD, widest / 2 + 8);
    // A tree that leans to one side is far narrower than all its ends side by side, so ask its real
    // width. Growth keeps one direction from the first frame to the last, also where a frame is drawn
    // smaller to fit the height: the screen decides, not the size of the frame.
    const spread = (top) => {
      let min = Infinity;
      let max = -Infinity;
      d3.tree().nodeSize([minGap, 1]).separation(() => 1)(top).each(d => { min = Math.min(min, d.x); max = Math.max(max, d.x); });
      return max - min;
    };
    const frames = isStacked() ? state.versions.map(v => d3.hierarchy(v.tree.root, node => node.children)) : [];
    const vertical = Math.max(spread(root.copy()), ...frames.map(spread)) + pad * 2 <= (frames.length ? state.across : width);
    const DY = width < 480 ? 66 : LEVEL;
    let size;
    if (vertical) {
      const dx = Math.max(minGap, Math.min(MAX_DX, (width - pad * 2) / Math.max(1, spread(root.copy()) / minGap)));
      d3.tree().nodeSize([dx, DY]).separation(() => 1)(root);
      let min = Infinity;
      let max = -Infinity;
      root.each(d => { min = Math.min(min, d.x); max = Math.max(max, d.x); });
      const offset = (width - (max - min)) / 2 - min;
      root.each(d => { d.px = d.x + offset; d.py = 40 + d.y; });
      size = { width, height: 40 + deep * DY + 44 };
    } else {
      // The digit tree has short Q1–Q10 labels. Keep the terminal digits in
      // view on phones while leaving a gap around each 44px touch target.
      const spacing = area() === 'MNIST_Digits' && !state.folded.size ? 10 : deep > 6 ? 26 : 30;
      let step = Math.max(widest + spacing, Math.min(132, (width - pad * 2) / Math.max(1, deep)));
      // Six levels of short labels fit on a phone when the nodes are a little narrower. Their touch
      // targets still stand side by side. What is left goes to the first level, which writes the
      // answer beside each branch.
      const room = width - 48;
      let lead = 0;
      if (pad + deep * step + pad > width && room >= deep * 44 && widest <= 48 && !state.folded.size) {
        lead = Math.min(12, room - deep * 44);
        step = (room - lead) / deep;
        pad = 24;
        widths.forEach((w, id) => widths.set(id, Math.min(w, step - 8)));
      }
      d3.tree().nodeSize([ROW, step]).separation(() => 1)(root);
      let min = Infinity;
      let max = -Infinity;
      root.each(d => { min = Math.min(min, d.x); max = Math.max(max, d.x); });
      root.each(d => { d.px = pad + d.y + (d.depth ? lead : 0); d.py = 30 + d.x - min; });
      const right = state.folded.size ? pad + 44 : pad;
      size = { width: Math.max(width, pad + lead + deep * step + right), height: 30 + (max - min) + 30 };
    }
    const nodes = root.descendants().map(d => {
      const node = d.data;
      const text = nodeText(node);
      const w = widths.get(node.id);
      const folded = node.kind === 'question' && state.folded.has(node.id);
      return { id: node.id, node, x: d.px, y: d.py, w, h: 32, text, folded, parent: d.parent ? d.parent.data.id : null };
    });
    const total = tree.hasFlow ? tree.root.flow.n : 0;
    const at = new Map(nodes.map(item => [item.id, item]));
    const links = nodes.filter(item => item.parent).map(item => ({
      id: item.id, from: at.get(item.parent), to: item, branch: branchOf(item.id),
      // The share of all fit answers that took this branch, where the run recorded the counts.
      share: total && item.node.flow ? item.node.flow.n / total : null
    }));
    return { vertical, nodes, links, at, ...size };
  }

  function linkPath(from, to, vertical) {
    if (vertical) {
      const direction = Math.sign(to.y - from.y);
      const y0 = from.y + direction * from.h / 2;
      const y1 = to.y - direction * to.h / 2;
      const mid = (y0 + y1) / 2;
      return `M${from.x},${y0}C${from.x},${mid} ${to.x},${mid} ${to.x},${y1}`;
    }
    const x0 = from.x + from.w / 2;
    const x1 = to.x - to.w / 2;
    const mid = (x0 + x1) / 2;
    return `M${x0},${from.y}C${mid},${from.y} ${mid},${to.y} ${x1},${to.y}`;
  }

  // A branch with no length, at the question that it grows out of or goes back into.
  const pointPath = ({ x, y }) => `M${x},${y}C${x},${y} ${x},${y} ${x},${y}`;

  function linkLabelAt(link, vertical) {
    if (link.from.node.options) {
      // Only label a digit edge if the child no longer displays that digit.
      const label = link.to.text === link.branch ? '' : link.branch;
      return vertical ? {x:link.to.x, y:link.to.y-link.to.h/2-14, label}
        : {x:link.to.x-link.to.w/2-12, y:link.to.y, label};
    }
    if (link.from.lines) return {x:link.to.x, y:link.from.y+link.from.h/2+55};
    if (vertical) return { x: link.to.x + (link.from.x - link.to.x) * 0.12, y: Math.min((link.from.y + link.to.y) / 2 + 12, link.to.y - link.to.h / 2 - 10) };
    const gap = link.to.x - link.to.w / 2 - (link.from.x + link.from.w / 2);
    // On a phone the columns sit close together, so the branch is a single letter tucked beside the child.
    if (gap < 34) return { compact: true, x: link.to.x - link.to.w / 2 - 8, y: link.to.y + (link.branch === 'yes' ? -12 : 12) };
    return { x: (link.from.x + link.from.w / 2 + link.to.x - link.to.w / 2) / 2 + 6, y: link.to.y + (link.from.y - link.to.y) * 0.1 };
  }

  function renderTree(animate) {
    const version = current();
    if (!version?.tree.root) return;
    // Without the drawing library the questions are read as a list.
    const flat = !window.d3;
    els.canvas.hidden = flat;
    if (flat) els.list.open = true;
    const simpleDigit = version.tree.root.options && version.tree.questions === 1 && !version.tree.hasFlow;
    els.shapes.hidden = flat || Boolean(state.study || simpleDigit);
    renderOutline();
    if (flat) return;
    drawDiagram(animate);
    renderKey();
  }

  // The stage keeps the size of the last version, so that the bar below it stays where it is while the
  // tree grows, and every version is drawn small enough to stand in it whole. The full screen holds all
  // of it, and a tree that is taller than the screen gets a little smaller on the page too.
  function fitStage() {
    const { canvas } = els, width = Math.max(260, Math.round(canvas.clientWidth || 640)), full = state.full;
    state.across = width;
    const room = full ? canvas.clientHeight - 2 : window.innerHeight - 200;
    const height = (tree, zoom = 1) => computeGeometry(tree, width / zoom).height * zoom;
    // While the growth plays, a tree that has become smaller to fit stays so until the last step. Else it
    // would get larger and smaller with every question that is tried and left out.
    const held = state.playing && state.index && state.index < state.versions.length - 1 ? state.zoom : Infinity;
    const fit = (tree, space, least, most) => {
      let zoom = Math.max(least, Math.min(most, held, space / height(tree)));
      // Drawn larger, a tree can get wider than the screen, or turn on its side. Then a little less.
      while (full && zoom > least && computeGeometry(tree, width / zoom).width * zoom > width + 1) zoom = Math.max(least, zoom * 0.94);
      return zoom;
    };
    const tree = current().tree;
    if (full) return { width, zoom: fit(tree, room, 0.3, 1.5), height: room };
    const key = [state.runId, state.forest && state.index, state.versions.length, width, room, ...state.folded].join('|');
    if (state.stage?.key !== key) {
      const last = state.forest || state.example ? tree : state.versions.at(-1).tree, zoom = Math.max(width < 480 ? 0.8 : 0.86, Math.min(1, room / height(last)));
      state.stage = { key, most: zoom, height: Math.max(240, Math.ceil(height(last, zoom))) };
    }
    return { width, zoom: fit(tree, state.stage.height, 0.3, state.stage.most), height: state.stage.height };
  }

  // The drawing alone, over the whole page. Escape or the same button leads back.
  function setFull(on) {
    if (on === Boolean(state.full)) return;
    state.full = on;
    // The page goes back to where it was, so the top bar stays whole.
    if (on) state.restAt = window.scrollY;
    section.classList.toggle('is-expanded', on);
    document.documentElement.classList.toggle('policy-graph-expanded', on);
    if (on) { section.setAttribute('role', 'dialog'); section.setAttribute('aria-modal', 'true'); }
    else { section.removeAttribute('role'); section.removeAttribute('aria-modal'); }
    els.bar?.full(on);
    renderTree(false);
    els.bar?.focusFull();
    if (!on) window.scrollTo({ top: state.restAt || 0, behavior: 'instant' });
  }

  function drawDiagram(animate) {
    const d3 = window.d3;
    const version = current();
    // A deep tree gets the wider column, so that all its levels fit on a desktop.
    els.canvas.closest('.tv-layout').classList.toggle('is-deep', Math.max(...state.versions.map(v => v.tree.depth)) > 6);
    const { zoom, width, height } = fitStage();
    const geometry = computeGeometry(version.tree, width / zoom);
    const before = state.geometry;
    state.geometry = geometry;
    state.zoom = zoom;
    els.canvas.style.minHeight = state.full ? '' : `${height + 2}px`;
    // A tree that grows down stands at the top of the stage, one that grows to the right in its middle.
    const turned = els.canvas.classList.contains('is-down') !== geometry.vertical, above = turned && els.svg.getBoundingClientRect().top;
    els.canvas.classList.toggle('is-down', geometry.vertical);
    const turn = turned ? above - els.svg.getBoundingClientRect().top : 0;
    const svg = d3.select(els.svg);
    svg.classed('is-horizontal', !geometry.vertical);
    let linkLayer = svg.select('g.tv-links');
    if (linkLayer.empty()) {
      linkLayer = svg.append('g').attr('class', 'tv-links');
      svg.append('g').attr('class', 'tv-nodes');
    }
    const nodeLayer = svg.select('g.tv-nodes');
    const moving = animate && motionOk();
    // On a busy phone a frame can come late, and the step before is not over yet. It stops where it is, and
    // this step goes on from there. Its end would else take away the light of what has only just appeared.
    svg.interrupt('grow').selectAll('*').interrupt('grow').interrupt('fade');
    // The closest question above that had a place before, or has one now.
    const nearest = (item, from, places) => {
      for (let id = item.parent; id; id = from?.at.get(id)?.parent) if (places.has(id)) return places.get(id);
      return null;
    };
    const startOf = item => (moving ? nearest(item, geometry, state.lastPos) : null);
    const backTo = item => nearest(item, before, geometry.at);
    // One step ends before the next one of "Watch it grow" begins.
    const time = Math.min(520, pace() - 40);
    // The picture changes its size while its parts change their places. With this ease both together
    // move every part straight across the screen, and the whole never gets larger than its two ends.
    const was = moving && state.frame || { width: geometry.width, height: geometry.height, zoom, shift: 0 }, ratio = was.zoom / zoom;
    const ease = u => { const t = d3.easeCubicInOut(u); return t / (t + (1 - t) * ratio); };
    const glide = selection => (moving ? selection.transition('grow').duration(time).ease(ease) : selection);
    const frame = s => {
      const mix = (from, to) => from + (to - from) * s, z = 1 / mix(1 / was.zoom, 1 / zoom), w = mix(was.width, geometry.width), h = mix(was.height, geometry.height);
      const shift = (was.shift + turn) * (1 - s * z / zoom);
      state.frame = { width: w, height: h, zoom: z, shift };
      svg.attr('width', w * z).attr('height', h * z).attr('viewBox', `0 0 ${w} ${h}`).style('transform', Math.abs(shift) > 0.1 ? `translateY(${shift}px)` : null);
    };
    if (moving) { frame(0); glide(svg).tween('frame', () => frame); }
    else frame(1);
    // Only what is new fades in. What stood there before keeps its light from step to step.
    const appear = selection => {
      if (moving) selection.filter(function() { return this.hasAttribute('opacity'); }).style('transition', 'none')
        .transition('fade').duration(time).attr('opacity', 1).on('end', function() { this.removeAttribute('opacity'); this.style.transition = ''; });
      else selection.attr('opacity', null).style('transition', null);
    };
    // What the check left out goes back into the question it came from.
    const leave = selection => {
      if (!moving) return selection.remove();
      return selection.classed('is-leaving', true).style('transition', 'none').attr('opacity', function() { return this.getAttribute('opacity') ?? 1; })
        .transition('fade').duration(time * 0.6).attr('opacity', 0).on('end', function() { this.remove(); });
    };

    const link = linkLayer.selectAll('g.tv-link').data(geometry.links, d => d.id);
    glide(link.exit()).select('path').attr('d', function(d) {
      const to = backTo(d.to);
      return to ? pointPath(to) : this.getAttribute('d');
    });
    leave(link.exit());
    const linkEnter = link.enter().append('g');
    linkEnter.append('path').attr('d', d => {
      // A new branch grows out of the place its parent stood in the previous version.
      const from = startOf(d.to);
      return from ? pointPath(from) : linkPath(d.from, d.to, geometry.vertical);
    });
    linkEnter.append('text').attr('class', 'tv-branch').attr('text-anchor', 'middle').attr('dy', '.35em')
      .each(function(d) { const at = startOf(d.to) || linkLabelAt(d, geometry.vertical); d3.select(this).attr('x', at.x).attr('y', at.y); });
    if (moving) linkEnter.attr('opacity', 0);
    const allLinks = linkEnter.merge(link).attr('class', d => `tv-link is-${d.branch}`)
      .style('--tv-w', d => (d.share == null ? null : `${(1.4 + d.share * 9).toFixed(2)}px`));
    svg.classed('has-flow', version.tree.hasFlow);
    glide(allLinks.select('path')).attr('d', d => linkPath(d.from, d.to, geometry.vertical));
    allLinks.select('text')
      .each(function(d) {
        const at = linkLabelAt(d, geometry.vertical);
        glide(d3.select(this).text(at.label ?? (at.compact ? d.branch[0].toUpperCase() : d.branch))).attr('x', at.x).attr('y', at.y);
      });
    appear(allLinks);

    const node = nodeLayer.selectAll('g.tv-node').data(geometry.nodes, d => d.id);
    glide(node.exit()).attr('transform', function(d) {
      const to = backTo(d);
      return to ? `translate(${to.x},${to.y})` : this.getAttribute('transform');
    });
    leave(node.exit());
    const nodeEnter = node.enter().append('g').attr('role', 'button').attr('aria-controls', 'tvPanel')
      .attr('transform', d => {
        const from = startOf(d);
        return `translate(${from ? from.x : d.x},${from ? from.y : d.y})`;
      });
    if (moving) nodeEnter.attr('opacity', 0);
    nodeEnter.append('rect').attr('class', 'tv-node-hit');
    nodeEnter.append('rect').attr('class', 'tv-node-focus');
    nodeEnter.append('rect').attr('class', 'tv-node-shape');
    nodeEnter.append('text').attr('class', 'tv-node-text').attr('text-anchor', 'middle').attr('dy', '.36em');
    nodeEnter.append('circle').attr('class', 'tv-node-new').attr('r', 4.5);
    nodeEnter.append('rect').attr('class', 'tv-node-track').attr('height', 3).attr('rx', 1.5);
    nodeEnter.append('rect').attr('class', 'tv-node-meter').attr('height', 3).attr('rx', 1.5);
    const foldEnter = nodeEnter.append('g').attr('class', 'tv-fold');
    foldEnter.append('rect').attr('height', 16).attr('rx', 8).attr('y', -8);
    foldEnter.append('text').attr('text-anchor', 'middle').attr('dy', '.35em');
    nodeEnter
      .on('pointerenter', (event, d) => {
        if (current().tree.root.options && current().tree.questions === 1) return;
        if (event.pointerType !== 'touch' && window.matchMedia('(hover: hover) and (pointer: fine)').matches) setHover(d.id);
      })
      .on('pointerleave', () => setHover(null))
      .on('focus', function(event, d) { if (this.matches(':focus-visible')) setHover(d.id); })
      .on('blur', () => setHover(null))
      .on('click', (event, d) => { event.stopPropagation(); select(d.id); })
      .on('dblclick', (event, d) => { event.stopPropagation(); toggleFold(d.id); });
    const allNodes = nodeEnter.merge(node)
      .attr('class', d => {
        const rule = state.forest && d.node.kind === 'question' ? ruleOfNode(d.node) : null;
        return `tv-node kind-${d.node.kind}${version.added.has(d.id) || version.split === d.id ? ' is-new' : ''}${version.waiting?.has(d.id) ? ' is-waiting' : ''}${d.folded ? ' is-folded' : ''}${rule ? ` has-rule ${toneClass(rule.rule)}` : ''}`;
      })
      .attr('aria-label', d => nodeAria(d.node));
    allNodes.each(function(d) {
      const group = d3.select(this);
      const round = d.node.kind === 'question' ? 9 : d.h / 2;
      group.select('.tv-node-hit').attr('x', -Math.max(22, d.w / 2 + 5)).attr('y', -22).attr('width', Math.max(44, d.w + 10)).attr('height', 44);
      group.select('.tv-node-focus').attr('x', -d.w / 2 - 4).attr('y', -d.h / 2 - 4).attr('width', d.w + 8).attr('height', d.h + 8).attr('rx', round + 4);
      // An answer that becomes a question turns into its card.
      const shape = group.select('.tv-node-shape'), other = moving && ![null, String(d.w)].includes(shape.attr('width'));
      (other ? glide(shape) : shape).attr('x', -d.w / 2).attr('y', -d.h / 2).attr('width', d.w).attr('height', d.h).attr('rx', round);
      const caption = group.select('.tv-node-text').text(d.text || '').attr('opacity', null);
      if (d.lines) caption.selectAll('tspan').data(d.lines).join('tspan')
        .attr('x',0).attr('y',(_,i)=>(i-(d.lines.length-1)/2)*20+5).text(line=>line);
      // Words wait until their card is wide enough for them.
      if (d.lines && other) caption.attr('opacity', 0).transition('grow').delay(time * 0.6).duration(time * 0.4).attr('opacity', 1).on('end', function() { this.removeAttribute('opacity'); });
      group.select('.tv-node-new').attr('cx', d.w / 2 - 2).attr('cy', -d.h / 2 + 2);
      // Under a leaf: the share of its fit answers that carry the leaf's own label.
      const purity = d.node.kind === 'leaf' ? leafPurity(d.node) : null;
      group.select('.tv-node-track').attr('x', -d.w / 2 + 4).attr('y', d.h / 2 + 4).attr('width', purity == null ? 0 : d.w - 8);
      group.select('.tv-node-meter').attr('x', -d.w / 2 + 4).attr('y', d.h / 2 + 4).attr('width', purity == null ? 0 : Math.max(2, (d.w - 8) * purity));
      const fold = group.select('.tv-fold').style('display', d.folded ? null : 'none');
      if (d.folded) {
        const words = `+${d.node.below.leaves}`;
        const width = 12 + words.length * 6.4;
        fold.attr('transform', geometry.vertical ? `translate(0,${d.h / 2 + 12})` : `translate(${d.w / 2 + width / 2 + 4},0)`);
        fold.select('rect').attr('x', -width / 2).attr('width', width);
        fold.select('text').text(words);
      }
    });
    glide(allNodes).attr('transform', d => `translate(${d.x},${d.y})`);
    appear(allNodes);

    state.lastPos = new Map(geometry.nodes.map(item => [item.id, { x: item.x, y: item.y }]));
    paint();
    window.rushGraphGlow?.grown(els.canvas, els.svg, geometry, { moving, zoom });
  }

  function nodeAria(node) {
    if (node.kind === 'question' && state.folded.has(node.id)) return `Question ${state.qNumber.get(node.id) || ''}: ${node.question}. Folded, ${plural(node.below.leaves, 'leaf', 'leaves')} hidden.`;
    if (isSettled(node)) return `Check by the program: ${node.question}`;
    if (node.kind === 'question') return `Question ${state.qNumber.get(node.id) || ''}: ${node.question}`;
    return `Leaf, decides ${fullLabel(node.label)}`;
  }

  function focusId() {
    return state.hover || picked();
  }

  // The end of the walk, of the open image's path, or the chosen question or prediction.
  function picked() {
    return state.trace ? state.trace.path[state.trace.path.length - 1] : images.leaf() || state.selected;
  }

  function paint() {
    if (!els || !window.d3 || els.canvas.hidden) { renderOutlineState(); return; }
    const d3 = window.d3;
    const lit = focusId();
    const tree = current().tree;
    const onPath = new Set(lit && tree.nodes.has(lit) ? pathTo(lit) : []);
    const chosen = picked();
    const tabStop = chosen && tree.nodes.has(chosen) ? chosen : 'r';
    const svg = d3.select(els.svg);
    // The other branches that ask the same question.
    const same = lit && tree.nodes.get(lit)?.kind === 'question' ? tree.nodes.get(lit).question : null;
    svg.classed('has-path', onPath.size > 0);
    svg.selectAll('g.tv-node')
      .classed('is-path', d => onPath.has(d.id))
      .classed('is-same', d => Boolean(same) && d.id !== lit && d.node.question === same)
      .classed('is-selected', d => d.id === chosen)
      .attr('aria-pressed', d => String(d.id === chosen))
      .attr('tabindex', d => (d.id === tabStop ? 0 : -1));
    svg.selectAll('g.tv-link').classed('is-path', d => onPath.has(d.id));
    showTip(state.hover);
  }

  function showTip(id) {
    const item = id ? state.geometry?.at.get(id) : null;
    if (state.study || !item || els.canvas.hidden || !window.matchMedia('(hover: hover) and (pointer: fine)').matches
      || (current().tree.root.options && current().tree.questions === 1)) { els.tip.hidden = true; return; }
    const node = item.node;
    const tree = current().tree;
    const question = node.kind === 'question';
    const where = node.depth ? `${plural(node.depth, 'answer')} in` : 'the start';
    const rows = [];
    if (node.options) rows.push(['Digit choices', '0–9']);
    else if (question) rows.push(['Leads to', `${plural(node.below.leaves, 'leaf', 'leaves')}: ${labelList(node.below.labels)}`]);
    if (node.flow && tree.root.flow) rows.push(['Training answers', `${node.flow.n} of ${tree.root.flow.n} (${pct(node.flow.n / tree.root.flow.n, 0)})`]);
    const purity = question ? null : leafPurity(node);
    if (purity != null) rows.push(['Own label', `${pct(purity, 0)} of them`]);
    const p = node.provenance;
    if (question && p) {
      if (p.cycle != null) rows.push(['Accepted in', `iteration ${p.cycle}`]);
      if (isNum(p.gain)) rows.push(['Impurity drop', p.gain.toFixed(3)]);
      if (isNum(p.router_agreement)) rows.push(['Routers agree', pct(p.router_agreement, 0)]);
    }
    const fine = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
    const hint = !question ? '' : state.folded.has(node.id)
      ? `Folded. ${fine ? 'Double-click' : 'Use the panel'} to open the branch.`
      : fine ? 'Double-click to fold this branch.' : '';
    els.tip.innerHTML = `<b>${isSettled(node) ? 'Check by the program' : question ? `Question ${state.qNumber.get(node.id) || ''}` : 'Leaf'} · ${esc(where)}</b>
      <span>${esc(question ? node.question : `Decides ${fullLabel(node.label)}`)}</span>
      ${rows.length ? `<dl>${rows.map(([term, value]) => `<div><dt>${esc(term)}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>` : ''}
      ${hint ? `<em>${esc(hint)}</em>` : ''}`;
    els.tip.hidden = false;
    const box = els.canvas;
    const tipWidth = Math.min(300, box.clientWidth - 16);
    els.tip.style.width = `${tipWidth}px`;
    // The drawing can be scaled, and a small one stands in the middle of its stage.
    const { zoom } = state, [stage, drawing] = [box, els.svg].map(e => e.getBoundingClientRect()), half = item.h / 2 * zoom;
    const x = drawing.left - stage.left + box.scrollLeft + item.x * zoom, y = drawing.top - stage.top + box.scrollTop + item.y * zoom;
    const left = Math.max(8, Math.min(box.clientWidth - tipWidth - 8, x - box.scrollLeft - tipWidth / 2));
    const height = els.tip.offsetHeight;
    const above = y - half - 10 - height;
    const top = above >= 6 ? above : y + half + 10;
    els.tip.style.left = `${left + box.scrollLeft}px`;
    els.tip.style.top = `${top}px`;
  }

  function setHover(id) {
    if (state.hover === id) return;
    state.hover = id;
    paint();
  }

  function focusNode(id) {
    const d3 = window.d3;
    if (!d3) return;
    d3.select(els.svg).selectAll('g.tv-node').attr('tabindex', d => (d.id === id ? 0 : -1))
      .filter(d => d.id === id).each(function() { this.focus({ preventScroll: true }); });
  }

  function onTreeKey(event) {
    if (event.altKey || event.ctrlKey || event.metaKey || !state.geometry) return;
    const from = event.target instanceof Element ? event.target.closest('g.tv-node') : null;
    const datum = from ? window.d3.select(from).datum() : null;
    if (!datum) return;
    const geometry = state.geometry;
    const node = datum.node;
    const sameDepth = geometry.nodes.filter(item => item.node.depth === node.depth)
      .sort((a, b) => (geometry.vertical ? a.x - b.x : a.y - b.y));
    const position = sameDepth.findIndex(item => item.id === datum.id);
    const keys = geometry.vertical
      ? { up: 'ArrowUp', down: 'ArrowDown', before: 'ArrowLeft', after: 'ArrowRight' }
      : { up: 'ArrowLeft', down: 'ArrowRight', before: 'ArrowUp', after: 'ArrowDown' };
    let go = null;
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); select(datum.id); return; }
    if (event.key === 'Escape') { event.preventDefault(); if (state.trace) endTrace(); else select(null); return; }
    if ((event.key === 'f' || event.key === 'F') && node.kind === 'question') {
      event.preventDefault();
      toggleFold(datum.id);
      focusNode(datum.id);
      return;
    }
    if (node.options && !datum.folded && node.options.includes(event.key)) go = 'r.' + event.key;
    else if (event.key === keys.up) go = parentId(datum.id);
    else if (event.key === keys.down && !datum.folded) go = node.children[0]?.id;
    else if ((event.key === 'y' || event.key === 'Y') && !datum.folded) go = node.yes?.id;
    else if ((event.key === 'n' || event.key === 'N') && !datum.folded) go = node.no?.id;
    else if (event.key === keys.before) go = sameDepth[position - 1]?.id;
    else if (event.key === keys.after) go = sameDepth[position + 1]?.id;
    else if (event.key === 'Home') go = 'r';
    else return;
    event.preventDefault();
    if (go) focusNode(go);
  }

  function renderKey() {
    const version = current();
    const fresh = !state.example && state.index > 0 && version.added.size
      ? `<span class="tv-key-item"><i class="tv-key-new" aria-hidden="true"></i>new here</span>` : '';
    const waiting = version.waiting?.size
      ? '<span class="tv-key-item"><svg viewBox="0 0 30 18" aria-hidden="true"><rect class="tv-node-shape tv-key-q is-waiting" x="3" y="2" width="24" height="14" rx="5"/></svg>Not confirmed by validation</span>' : '';
    const folded = [...state.folded].some(id => version.tree.nodes.get(id)?.kind === 'question');
    els.pan.innerHTML = (state.geometry.width * state.zoom > els.canvas.clientWidth + 1 ? '<span>Scroll sideways to see the full tree.</span>' : '')
      + (folded ? '<button type="button" class="tv-unfold" data-tv-action="unfold">Open all branches</button>' : '');
    els.key.innerHTML = `
      <span class="tv-key-item"><svg viewBox="0 0 30 18" aria-hidden="true"><rect class="tv-node-shape tv-key-q" x="3" y="2" width="24" height="14" rx="5"/></svg>Question</span>
      <span class="tv-key-item"><svg viewBox="0 0 30 18" aria-hidden="true"><rect class="tv-node-shape tv-key-leaf" x="3" y="2" width="24" height="14" rx="7"/></svg>Prediction</span>
      ${version.tree.root.options && version.tree.questions === 1 ? '' : `
      <span class="tv-key-item"><svg class="tv-key-line" viewBox="0 0 30 8" aria-hidden="true"><path class="tv-key-yes" d="M1,4H29"/></svg>Yes</span>
      <span class="tv-key-item"><svg class="tv-key-line" viewBox="0 0 30 8" aria-hidden="true"><path class="tv-key-no" d="M1,4H29"/></svg>No</span>`}
      ${version.tree.hasFlow ? `<span class="tv-key-item"><svg class="tv-key-line tv-key-flow" viewBox="0 0 30 8" aria-hidden="true"><path d="M3,4H27"/></svg>Thicker lines mean more training answers</span>
      <span class="tv-key-item"><i class="tv-key-meter" aria-hidden="true"><i></i></i>Share matching the predicted label</span>` : ''}
      ${waiting}${fresh}
      <span class="tv-key-how"><span class="for-mouse">Click a question or a prediction to read it. Double-click a question to fold its branch.</span><span class="for-touch">Tap a question or a prediction to read it.</span></span>`;
  }

  // ---- render: outline -------------------------------------------------------

  function outlineNode(node, version, branch = '') {
    const fresh = (version.added.has(node.id) || version.split === node.id ? ' is-new' : '') + (version.waiting?.has(node.id) ? ' is-waiting' : '');
    // Keep the branch label inside this row so children inherit only the list indent.
    const badge = branch ? `<span class="tv-ol-branch is-${branch}">${answerName(branch)}</span>` : '';
    if (node.kind === 'leaf') {
      return `<button type="button" class="tv-ol-leaf${fresh}" data-tv-node="${esc(node.id)}">${badge}<span class="tv-ol-arrow" aria-hidden="true">→</span><b>${esc(fullLabel(node.label))}</b></button>`;
    }
    return `<button type="button" class="tv-ol-q${fresh}" data-tv-node="${esc(node.id)}">${badge}<b>${nameOf(node)}</b><span class="tv-ol-question">${esc(node.question)}</span></button>
      <ul>
        ${node.children.map(child => `<li>${outlineNode(child, version, branchOf(child.id))}</li>`).join('')}
      </ul>`;
  }

  function renderOutline() {
    const version = current();
    if (!els.list.open || !version) return;
    els.outline.innerHTML = `<div class="tv-ol">${outlineNode(version.tree.root, version)}</div>`;
    renderOutlineState();
  }

  function renderOutlineState() {
    if (!els || !els.list.open) return;
    const lit = focusId();
    const tree = current().tree;
    const onPath = new Set(lit && tree.nodes.has(lit) ? pathTo(lit) : []);
    const picked = state.trace ? state.trace.path[state.trace.path.length - 1] : state.selected;
    els.outline.querySelectorAll('[data-tv-node]').forEach(button => {
      button.classList.toggle('is-path', onPath.has(button.dataset.tvNode));
      button.setAttribute('aria-pressed', String(button.dataset.tvNode === picked));
    });
  }

  // ---- render: details panel and the walk ------------------------------------

  function classMix(node) {
    // A question's own stats describe the leaf it replaced. Use the same leaf
    // totals as the branch widths and the panel's fraction for this version.
    const counts = Object.entries(node.flow?.counts || {});
    const rows = counts.map(([label, count]) => [label, Number(count) || 0]).filter(([, count]) => count > 0).sort((a, b) => b[1] - a[1]);
    if (!rows.length) return '';
    const total = rows.reduce((sum, [, count]) => sum + count, 0);
    if (total !== node.flow.n) return '';
    const shown = rows.slice(0, 6);
    const rest = rows.slice(6).reduce((sum, [, count]) => sum + count, 0);
    const bar = ([label, count]) => `<li><span class="tv-mix-label">${esc(fullLabel(label))}</span><span class="tv-mix-track"><i style="width:${Math.max(2, (count / rows[0][1]) * 100).toFixed(1)}%"></i></span><span class="tv-mix-n">${count}</span></li>`;
    return `<div class="tv-block">
        <h5>Recorded training answers by label</h5>
        <ul class="tv-mix" aria-label="Reference labels of the training answers at this node">${shown.map(bar).join('')}${rest ? `<li><span class="tv-mix-label">Other labels</span><span class="tv-mix-track"></span><span class="tv-mix-n">${rest}</span></li>` : ''}</ul>
        <p class="tv-fine">${total} in total${node.kind === 'question' ? ', summed across the leaves below' : ' at this leaf'}. Each router counts separately.</p>
      </div>`;
  }

  // What is recorded about a node: where it sits, what lies under it, how many fit answers
  // reached it, and for a question the numbers of the split that was accepted.
  function provenance(node) {
    const tree = current().tree;
    const cells = [['Depth', node.depth ? `${plural(node.depth, 'answer')} from the first question` : 'The first node']];
    if (node.kind === 'question') {
      cells.push(['Leaves under it', String(node.below.leaves)]);
      cells.push(['Longest path below', plural(node.below.height, 'question')]);
      cells.push(['Can end in', esc(labelList(node.below.labels, 4))]);
    }
    if (node.flow && tree.root.flow) cells.push(['Training answers here', `${node.flow.n} of ${tree.root.flow.n} (${pct(node.flow.n / tree.root.flow.n, 0)})`]);
    const purity = node.kind === 'leaf' ? leafPurity(node) : null;
    if (purity != null) cells.push(['Answers with this label', pct(purity, 0)]);
    const p = node.provenance;
    if (p) {
      if (p.cycle != null) cells.push([isStacked() ? 'Added in' : 'Accepted in', `iteration ${esc(p.cycle)}`]);
      if (isNum(p.gain)) cells.push([`Impurity drop${p.criterion ? ` (${esc(p.criterion)})` : ''}`, p.gain.toFixed(3)]);
      if (isNum(p.p_value)) cells.push(['Permutation p-value', p.p_value < 0.001 ? 'below 0.001' : p.p_value.toFixed(3)]);
      if (isNum(p.router_agreement)) cells.push(['Routers giving the same answer', pct(p.router_agreement, 0)]);
    }
    return `<dl class="tv-meta">${cells.map(([term, value]) => `<div><dt>${term}</dt><dd>${value}</dd></div>`).join('')}</dl>`;
  }

  function childChip(node, branch) {
    const what = node.kind === 'question' ? nameOf(node) : fullLabel(node.label);
    const kind = isSettled(node) ? 'check' : node.kind === 'question' ? 'question' : 'prediction';
    const via = branch === what ? '' : `<span class="tv-next-branch">${answerName(branch)} →</span>`;
    return `<button type="button" class="tv-next is-${branch}" data-tv-node="${esc(node.id)}">${via}<span class="ui-sr">${kind}</span><b>${esc(what)}</b></button>`;
  }

  function nextChoices(node) {
    return `<div class="tv-nexts${node.options ? ' tv-digits' : ''}">
      ${node.children.map(child => childChip(child, branchOf(child.id))).join('')}
    </div>`;
  }

  function pathList(id) {
    const tree = current().tree;
    const steps = pathTo(id).slice(0, -1).map((at, position, all) => {
      const node = tree.nodes.get(at);
      const next = pathTo(id)[position + 1];
      const answer = answerName(branchOf(next));
      return `<li><button type="button" class="tv-step" data-tv-node="${esc(at)}"><b>${node ? nameOf(node) : 'Q'}</b><span>${esc(node?.question || '')}</span></button><span class="tv-answer is-${answer.toLowerCase()}">${answer}</span></li>`;
    });
    return steps.length ? `<ol class="tv-path">${steps.join('')}</ol>` : '';
  }

  function placesNote(tree, node) {
    const places = branchesOf(tree, node);
    return places > 1 ? `<p class="tv-places">Asked in ${places} branches${node.id === state.selected && !els.canvas.hidden ? ', all marked in the diagram' : ''}.</p>` : '';
  }

  // While a stack grows, the card shows the question that was just added, or what a check decided.
  function framePanel(version) {
    const { check, tree } = version;
    const node = tree.nodes.get(version.split);
    if (node?.question) {
      return `<span class="tv-kicker kind-question">Q${state.qNumber.get(node.id)} · Added in iteration ${version.cycle}</span>
        <h4>${esc(node.question)}</h4>
        ${placesNote(tree, node)}
        ${nextChoices(node)}
        <p class="tv-fine">${esc(questionStory(node)?.[1])}</p>`;
    }
    if (!check || version.final) return '';
    const [word, cls] = { kept: ['Kept', 'good'], rejected: ['Dropped', 'risk'] }[check.outcome] || ['On trial', 'warm'];
    const g = check.gate || {};
    const row = (name, a, b) => (isNum(a) && isNum(b) ? `<div><dt>${name}</dt><dd>${pct(a)} → ${pct(b)}</dd></div>` : '');
    return `<span class="tv-kicker">Validation check · Iteration ${version.cycle}</span>
      <h4>${esc(iterations(check.cycles).replace(/^i/, 'I'))}</h4>
      <span class="ui-chip ui-chip--${cls}">${word}</span>
      <dl class="tv-meta">${row('Recall', g.recall_before, g.recall_after)}${row('<abbr title="False positive rate">FPR</abbr>', g.fpr_before, g.fpr_after)}</dl>`;
  }

  function panelHint() {
    const root = current().tree.root;
    const frame = isStacked() && framePanel(current());
    if (frame) return frame;
    if (root.kind === 'leaf') {
      return `<h4>Every image gets the same prediction</h4><p class="tv-fine">This tree has no questions. Its only label is <b>${esc(fullLabel(root.label))}</b>.</p>`;
    }
    if (root.options && current().tree.questions === 1 && !els.canvas.hidden) {
      return '<p class="tv-hint">Choose a digit to see its path. A learned split can add a yes or no question to that path.</p>';
    }
    // A tree can start from the answers that the judges gave with the rules of a grown graph.
    const rules = state.detail?.experiment?.start_policy?.rules || [];
    return `<span class="tv-kicker">Q${state.qNumber.get(root.id)} · ${rules.length ? `The graph’s answer, with ${plural(rules.length, 'rule')}` : 'First question'}</span>
      <h4>${esc(root.question)}</h4>${rules.length ? `<ul class="tv-start-rules">${rules.map(rule => `<li>${esc(rule)}</li>`).join('')}</ul>` : ''}
      ${nextChoices(root)}`;
  }

  // In a forest: which rule this question is, and how many of the trees ask it.
  function forestRuleNote(node) {
    const rule = state.forest ? ruleOfNode(node) : null;
    if (!rule) return '';
    const users = state.ruleUse.get(rule.rule);
    const n = users ? users.size : 0;
    const others = [...state.ruleOf.entries()].filter(([id, r]) => r.rule === rule.rule && id !== node.questionId).map(([, r]) => r);
    return `<div class="tv-block tvf-rule-note"><h5><span class="tvf-swatch ${toneClass(rule.rule)}"></span>Rule ${esc(rule.rule)}${rule.sign === -1 ? ', asked the other way round' : ''}</h5>
      <p class="tv-fine">${n ? `${n} of ${singleCount()} trees ask this rule` : 'No single tree asks this rule'}${others.length ? `, also worded as: ${others.slice(0, 2).map(r => `“${esc(r.question)}”${r.sign === -1 ? ' (inverted)' : ''}`).join('; ')}` : ''}. Questions count as one rule when the judges' answers to them agree on at least ${Math.round((state.forest.equivalence?.min_agreement ?? 0.9) * 100)}% of the training images.</p></div>`;
  }

  function renderPanel() {
    if (!els) return;
    const tree = current().tree;
    const image = state.trace ? null : images.card();
    // On a phone the card lies over the tree only for what the visitor chose.
    const chosen = !!(state.trace || image || state.selected);
    els.panel.classList.toggle('is-chosen', chosen);
    els.panel.classList.toggle('is-idle', !chosen && tree.root.kind === 'question');
    if (state.trace) { els.panel.innerHTML = tracePanel(); return; }
    if (image) { els.panel.innerHTML = image; return; }
    const node = state.selected ? tree.nodes.get(state.selected) : null;
    if (!node) {
      if (state.study && tree.questions && !els.canvas.hidden) {
        const p = tree.root.provenance;
        const sides = isNum(p?.yes) && isNum(p?.no) ? `
          <div class="tv-breakdown">
            <span class="tv-kicker">Kept in step ${esc(p.cycle)}</span>
            <h4>Training answers at this split</h4>
            <div class="tv-nexts">${childChip(tree.root.yes,'yes')}${childChip(tree.root.no,'no')}</div>
            <div class="tv-branch-counts"><span>${p.yes} yes</span><span>${p.no} no</span></div>
          </div>` : '';
        els.panel.innerHTML = sides+'<p class="tv-hint">Select a question or prediction to see its path.</p>';
      } else els.panel.innerHTML = panelHint() + images.block('r');
      return;
    }
    const parent = parentId(node.id);
    const via = parent ? `${nameOf(tree.nodes.get(parent))} · ${answerName(branchOf(node.id))} → ` : '';
    const top = `<div class="tv-panel-top"><span class="tv-kicker kind-${node.kind}">${via}${node.kind === 'question' ? nameOf(node) : 'Prediction'}</span>
      <button type="button" class="tv-clear" data-tv-action="clear">${ICONS.close}<span>Clear</span></button></div>`;
    const evidence = `<details class="tv-evidence"><summary>Node details${node.flow ? ' and training answers' : ''}</summary>
        ${provenance(node)}${classMix(node)}</details>`;
    if (node.kind === 'question') {
      const story = questionStory(node);
      els.panel.innerHTML = `${top}
        <h4>${esc(node.question)}</h4>
        ${placesNote(tree, node)}
        ${nextChoices(node)}
        ${images.block(node.id)}
        ${!els.canvas.hidden ? `<div class="tv-fold-row"><button type="button" class="tv-quiet" data-tv-action="fold" aria-pressed="${state.folded.has(node.id)}">${state.folded.has(node.id) ? `Open this branch (${plural(node.below.leaves, 'leaf', 'leaves')})` : 'Fold this branch'}</button></div>` : ''}
        ${isSettled(node) ? '<p class="tv-fine">The model is not asked this. The labeled image that looks most like the new one settles it: if that has another label than the model’s answer, the answer is in doubt.</p>'
          : node.defaultBranch ? `<p class="tv-fine">When a router gives no usable answer, the tree follows the <b>${esc(node.defaultBranch)}</b> branch.</p>` : ''}
        ${story ? `<p class="tv-fine">Added in iteration ${esc(story[0])}. ${esc(story[1])}</p>` : ''}
        ${forestRuleNote(node)}
        ${node.depth ? `<details class="tv-evidence"><summary>How an image gets here</summary>${pathList(node.id)}</details>` : ''}
        ${evidence}`;
      return;
    }
    els.panel.innerHTML = `${top}
      <h4>${esc(fullLabel(node.label))}</h4>
      ${images.block(node.id, true)}
      ${node.depth
        ? `<div class="tv-block"><h5>The decision path</h5>${pathList(node.id)}</div>`
        : '<p class="tv-fine">The tree has no question yet, so every image gets this label.</p>'}
      ${evidence}`;
  }

  function tracePanel() {
    const tree = current().tree;
    const at = tree.nodes.get(state.trace.path[state.trace.path.length - 1]);
    const step = state.trace.path.length;
    const controls = `<div class="tv-trace-controls">
        <button type="button" class="tv-quiet" data-tv-action="trace-back" ${step > 1 ? '' : 'disabled'}>${ICONS.back}<span>Back</span></button>
        <button type="button" class="tv-quiet" data-tv-action="trace-restart" ${step > 1 ? '' : 'disabled'}>Start over</button>
        <button type="button" class="tv-quiet" data-tv-action="trace-end">Done</button>
      </div>`;
    const top = `<div class="tv-panel-top"><span class="tv-kicker kind-walk">Walk a decision · ${at.kind === 'question' ? `question ${step}` : `decided after ${plural(step - 1, 'answer')}`}</span></div>`;
    if (at.kind === 'question') {
      return `${top}
        <p class="tv-fine">Picture one image and answer for it.</p>
        <h4>${esc(at.question)}</h4>
        <div class="tv-answers${at.options ? ' tv-digits' : ''}">
          ${at.children.map(child => {
            const branch = branchOf(child.id);
            return `<button type="button" class="tv-answer-btn is-${branch}" data-tv-action="trace-${branch}">${answerName(branch)}</button>`;
          }).join('')}
        </div>
        ${step > 1 ? `<div class="tv-block"><h5>Answers so far</h5>${pathList(at.id)}</div>` : ''}
        ${controls}`;
    }
    return `${top}
      <p class="tv-fine">The answers end at a leaf.</p>
      <h4 class="tv-verdict">Decision: ${esc(fullLabel(at.label))}</h4>
      <div class="tv-block"><h5>The path that decided it</h5>${pathList(at.id)}<p class="tv-fine">Any image with these ${plural(at.depth, 'answer')} gets the same label, every time.</p></div>
      ${controls}`;
  }

  function onPanelClick(event) {
    const target = event.target instanceof Element ? event.target.closest('button') : null;
    if (!target) return;
    const action = target.dataset.tvAction;
    if (images.click(target)) return;
    if (target.dataset.tvNode) {
      select(target.dataset.tvNode);
      return;
    }
    if (action === 'clear') select(null);
    else if (action === 'fold') {
      if (state.selected) toggleFold(state.selected);
      els.panel.querySelector('[data-tv-action="fold"]')?.focus({ preventScroll: true });
    }
    else if (action === 'walk') startTrace();
    else if (action === 'trace-end') endTrace();
    else if (action === 'trace-restart') { state.trace.path = ['r']; afterTrace(); }
    else if (action === 'trace-back') { state.trace.path.pop(); afterTrace(); }
    else if (action?.startsWith('trace-')) {
      const at = current().tree.nodes.get(state.trace.path[state.trace.path.length - 1]);
      const next = at?.children.find(child => action === 'trace-' + branchOf(child.id));
      if (!next) return;
      state.trace.path.push(next.id);
      afterTrace();
    }
  }

  function afterTrace() {
    state.hover = null;
    if (unfoldTo(state.trace.path[state.trace.path.length - 1])) renderTree(true);
    renderPanel();
    paint();
    const focusTarget = els.panel.querySelector('.tv-answer-btn, [data-tv-action="trace-restart"]:not(:disabled), [data-tv-action="trace-end"]');
    focusTarget?.focus({ preventScroll: true });
    // On a phone the card covers the lower end of the screen, so the question it asks moves above it.
    liftNode(state.trace.path.at(-1));
  }

  function startTrace() {
    if (current().tree.root.kind !== 'question') return;
    stopPlay();
    state.selected = null;
    images.leave();
    state.trace = { path: ['r'] };
    els.walk.setAttribute('aria-pressed', 'true');
    afterTrace();
  }

  function endTrace() {
    state.trace = null;
    els.walk.setAttribute('aria-pressed', 'false');
    renderPanel();
    paint();
    els.walk.focus({ preventScroll: true });
  }

  function select(id) {
    stopPlay();
    const tree = current().tree;
    images.leave();
    if (state.trace) { state.trace = null; els.walk.setAttribute('aria-pressed', 'false'); }
    state.selected = id && tree.nodes.has(id) ? id : null;
    if (state.selected && unfoldTo(state.selected)) renderTree(true);
    renderPanel();
    paint();
    if (state.selected) liftNode(state.selected);
  }

  // From the list of questions, the drawing comes into view with the chosen one lit.
  function showNode(id) {
    select(id);
    if (!els.canvas.hidden) els.canvas.scrollIntoView({ behavior: motionOk() ? 'smooth' : 'auto', block: 'nearest' });
  }

  // ---- render: convergence ----------------------------------------------------

  function trailingQuietCycles(experiment) {
    const cycles = (experiment.cycles || []).filter(cycle => cycle.k);
    let quiet = 0;
    for (let i = cycles.length - 1; i >= 0; i -= 1) {
      if ((cycles[i].splits || []).some(split => split.status === 'accepted')) break;
      quiet += 1;
    }
    return { quiet, total: cycles.length };
  }

  function convergenceSentence(experiment) {
    const { quiet, total } = trailingQuietCycles(experiment);
    if (!total) return 'No learning iteration has finished yet.';
    if (experiment.status === 'running') return 'The tree is still growing.';
    if (experiment.status !== 'completed') return 'The run did not complete, so this record stops early.';
    if (experiment.growth_stopped) return String(experiment.growth_stopped);
    if (quiet === total) return `No split passed the gate in any of the ${plural(total, 'iteration')}.`;
    if (quiet >= 2) return `No split passed the gate in the last ${quiet} iterations, so the tree had stopped growing before the run ended.`;
    if (quiet === 1) return 'The final iteration accepted no split. One quiet iteration is not enough to call the tree settled.';
    return 'A split was still accepted in the final iteration, so the tree was still growing when the run ended. More iterations are needed to see where it levels off.';
  }

  function chartSvg(width) {
    const versions = keptVersions();
    const series = [
      { key: 'gate', name: 'Validation items', values: versions.map(v => v.gate) },
      { key: 'validation', name: 'Benchmark (test)', values: versions.map(v => v.validation) }
    ].filter(s => s.values.some(isNum));
    if (!series.length || versions.length < 2) return null;
    const all = series.flatMap(s => s.values.filter(isNum));
    const low = Math.max(0, Math.floor((Math.min(...all) - 0.03) * 10) / 10);
    const high = 1;
    const height = 230;
    const m = { top: 14, right: width < 520 ? 14 : 132, bottom: 34, left: 44 };
    const plotW = Math.max(60, width - m.left - m.right);
    const plotH = height - m.top - m.bottom;
    const x = position => m.left + (versions.length === 1 ? plotW / 2 : (position / (versions.length - 1)) * plotW);
    const y = value => m.top + (1 - (value - low) / (high - low)) * plotH;
    const ticks = [];
    const stepSize = (high - low) > 0.5 ? 0.2 : 0.1;
    for (let t = low; t <= high + 1e-9; t += stepSize) ticks.push(Math.round(t * 100) / 100);
    const every = Math.max(1, Math.ceil(versions.length / Math.max(2, Math.floor(plotW / 44))));
    const grid = ticks.map(t => `<line class="tvc-grid" x1="${m.left}" x2="${m.left + plotW}" y1="${y(t)}" y2="${y(t)}"/><text class="tvc-tick" x="${m.left - 8}" y="${y(t)}" text-anchor="end" dy=".32em">${Math.round(t * 100)}%</text>`).join('');
    const xTicks = versions.map((v, position) => (position % every === 0 || position === versions.length - 1)
      ? `<text class="tvc-tick" x="${x(position)}" y="${m.top + plotH + 20}" text-anchor="middle">${esc(stepName(v))}</text>` : '').join('');
    const marker = (key, cx, cy) => (key === 'gate'
      ? `<circle class="tvc-mark" cx="${cx}" cy="${cy}" r="4"/>`
      : `<path class="tvc-mark" d="M${cx},${cy - 5}L${cx + 5},${cy}L${cx},${cy + 5}L${cx - 5},${cy}Z"/>`);
    const ends = [];
    const lines = series.map(s => {
      const pts = s.values.map((value, position) => (isNum(value) ? [x(position), y(value)] : null));
      let d = '';
      let pen = false;
      pts.forEach(pt => { if (!pt) { pen = false; return; } d += `${pen ? 'L' : 'M'}${pt[0].toFixed(1)},${pt[1].toFixed(1)}`; pen = true; });
      const lastIndex = s.values.reduce((keep, value, position) => (isNum(value) ? position : keep), -1);
      if (lastIndex >= 0) ends.push({ key: s.key, name: s.name, value: s.values[lastIndex], x: x(lastIndex), y: y(s.values[lastIndex]) });
      return `<g class="tvc-series tvc-${s.key}"><path class="tvc-line" d="${d}"/>${pts.map(pt => (pt ? marker(s.key, pt[0].toFixed(1), pt[1].toFixed(1)) : '')).join('')}</g>`;
    }).join('');
    // End labels name each line. When two ends sit close, they are spread and joined by a leader.
    let labels = '';
    if (m.right > 100) {
      // Each label is two lines tall, so neighbours keep 36px between their first baselines.
      const gap = 36;
      const top = m.top + 8;
      const bottom = m.top + plotH - 18;
      ends.sort((a, b) => a.y - b.y);
      ends.forEach((end, position) => { end.ly = Math.max(end.y, position ? ends[position - 1].ly + gap : top); });
      const overshoot = ends.length ? ends[ends.length - 1].ly - bottom : 0;
      if (overshoot > 0) ends.forEach(end => { end.ly -= overshoot; });
      for (let position = ends.length - 2; position >= 0; position -= 1) ends[position].ly = Math.min(ends[position].ly, ends[position + 1].ly - gap);
      labels = ends.map(end => `<path class="tvc-leader" d="M${end.x + 7},${end.y}L${end.x + 14},${end.ly}"/><text class="tvc-end" x="${end.x + 18}" y="${end.ly}" dy="-.1em"><tspan class="tvc-end-value">${pct(end.value)}</tspan><tspan class="tvc-end-name" x="${end.x + 18}" dy="1.15em">${esc(end.name)}</tspan></text>`).join('');
    }
    return {
      geometry: { x, m, plotW, plotH, height, series },
      svg: `<svg class="tvc-svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="System macro F1 after each accepted split">
        ${grid}<line class="tvc-axis" x1="${m.left}" x2="${m.left + plotW}" y1="${m.top + plotH}" y2="${m.top + plotH}"/>${xTicks}
        <line class="tvc-now" y1="${m.top}" y2="${m.top + plotH}"/><line class="tvc-cross" y1="${m.top}" y2="${m.top + plotH}" style="display:none"/>
        ${lines}${labels}
      </svg>`
    };
  }

  function tile(label, value, note) {
    return `<div class="tv-tile"><span class="tv-tile-label">${label}</span><strong>${value}</strong>${note ? `<small>${note}</small>` : ''}</div>`;
  }

  // Do the trees settle on the same rules? Single trees against the two merged halves (merges of
  // disjoint sets of trees): if the method converges, the halves agree more than single trees do.
  function renderForestConvergence() {
    const forest = state.forest;
    const conv = forest.convergence || {};
    const halves = forest.merges?.split_halves?.convergence || null;
    const head = `<header class="tv-card-head"><div><span class="ui-kicker">Convergence</span><h4>Do the trees find the same rules?</h4></div>${forest.live ? '' : '<span class="ui-chip ui-chip--risk">Simulated</span>'}</header>`;
    const sample = forest.development_only ? 'validation' : 'benchmark (test)';
    const measures = [
      ['mean_rule_jaccard', 'Same rules', 'Share of rules two trees have in common (Jaccard)'],
      ['mean_decision_agreement', 'Same decision', `Share of ${sample} images two trees label the same`],
      ['mean_path_agreement', 'Same path', `Share of ${sample} images that take the same rules and answers to the leaf`],
      ['same_root_share', 'Same first question', 'Share of tree pairs whose first question is the same rule']
    ].filter(([key]) => isNum(conv[key]) || isNum(halves?.[key]));
    const better = halves ? measures.filter(([key]) => isNum(halves[key]) && isNum(conv[key]) && halves[key] > conv[key] + 1e-9).length : 0;
    const use = conv.rules_by_trees_using || {};
    const n = singleCount();
    const recurring = Object.entries(use).filter(([k]) => Number(k) >= 2).reduce((sum, [, v]) => sum + Number(v || 0), 0);
    const total = Object.values(use).reduce((sum, v) => sum + Number(v || 0), 0) || conv.n_rules || 0;
    const lede = [
      total ? `The ${plural(n, 'tree')} asked ${plural(total, 'distinct rule')}; ${recurring ? `${recurring} of them ${recurring === 1 ? 'appears' : 'appear'} in two or more trees` : 'no rule appears in more than one tree'}${(conv.rules_in_every_tree || []).length ? `, ${plural(conv.rules_in_every_tree.length, 'rule')} in every tree` : ''}.` : '',
      halves ? `The two merged halves agree more than two single trees on ${better} of ${plural(measures.length, 'measure')}${better === measures.length ? ', the sign of convergence' : ''}.` : ''
    ].filter(Boolean).join(' ');
    const bar = (value, cls) => `<span class="tvf-bar ${cls}"><i style="width:${isNum(value) ? Math.max(0.5, value * 100).toFixed(1) : 0}%"></i><em>${isNum(value) ? pct(value, 0) : '—'}</em></span>`;
    const pairs = measures.map(([key, label, title]) => `<div class="tvf-measure" title="${esc(title)}">
        <span class="tvf-measure-name">${esc(label)}</span>
        <span class="tvf-measure-bars">${bar(conv[key], 'is-single')}${halves ? bar(halves[key], 'is-halves') : ''}</span>
      </div>`).join('');
    const halfNames = forest.merges?.split_halves?.trees || {};
    const halfWords = Object.values(halfNames).map(list => list.map(k => state.versions.find(v => v.key === k)?.name.replace('Tree ', '') || k).join(', '));
    const legend = `<p class="tvf-legend"><span><i class="is-single"></i>two single trees, average of ${plural((conv.pairs || []).length || (n * (n - 1)) / 2, 'pair')}</span>${halves ? `<span><i class="is-halves"></i>two merges of different trees${halfWords.length === 2 ? ` (trees ${esc(halfWords[0])} against ${esc(halfWords[1])})` : ''}</span>` : ''}</p>`;
    els.convergence.innerHTML = `${head}<p class="tv-card-lede">${esc(lede)}</p>
      <div class="tvf-measures" role="list">${pairs}</div>${legend}${ruleMatrix()}`;
  }

  // Rules down, trees across: a dot where a tree asks the rule, a ring on its first question.
  function ruleMatrix() {
    const cols = state.versions;
    const singles = cols.filter(v => v.kind === 'single');
    const uses = new Map(cols.map(v => [v.key, rulesOfTree(v.tree)]));
    const roots = new Map(cols.map(v => [v.key, ruleOfNode(v.tree.root)?.rule || null]));
    const inverted = new Map(cols.map(v => {
      const set = new Set();
      v.tree.nodes.forEach(node => { const r = node.kind === 'question' ? ruleOfNode(node) : null; if (r && r.sign === -1) set.add(r.rule); });
      return [v.key, set];
    }));
    const rules = [...new Set([...uses.values()].flatMap(set => [...set]))]
      .map(rule => ({ rule, n: singles.filter(v => uses.get(v.key).has(rule)).length }))
      .sort((a, b) => b.n - a.n || ruleNumber(a.rule) - ruleNumber(b.rule));
    if (!rules.length) return '';
    const row = ({ rule, n }) => `<tr>
        <th scope="row"><span class="tvf-rule"><span class="tvf-swatch ${toneClass(rule)}"></span><span class="tvf-rule-text">${esc(ruleText(rule))}</span></span></th>
        <td class="tvf-count">${n}/${singles.length}</td>
        ${cols.map(v => {
          const has = uses.get(v.key).has(rule);
          const root = roots.get(v.key) === rule;
          const inv = inverted.get(v.key).has(rule);
          return `<td class="${v.kind !== 'single' ? 'is-merge' : ''}">${has ? `<span class="tvf-dot ${toneClass(rule)}${root ? ' is-root' : ''}${inv ? ' is-inverted' : ''}" title="${esc(`${v.name} asks rule ${rule}${root ? ' first' : ''}${inv ? ', the other way round' : ''}`)}"></span>` : ''}</td>`;
        }).join('')}
      </tr>`;
    const shared = rules.filter(r => r.n >= 2);
    const solo = rules.filter(r => r.n < 2);
    const headRow = `<thead><tr><th scope="col">Rule</th><th scope="col" title="Single trees that ask it">Trees</th>${cols.map(v => `<th scope="col" class="${v.kind !== 'single' ? 'is-merge' : ''}" title="${esc(v.name)}">${esc(v.kind === 'single' ? v.name.replace('Tree ', 'T') : v.kind === 'merge-fit' ? 'M' : 'M·AI')}</th>`).join('')}</tr></thead>`;
    return `<div class="tvf-matrix-wrap">
        <h5>Which tree asks which rule</h5>
        <div class="tvf-matrix-scroll" tabindex="0" role="region" aria-label="Rules by tree">
          <table class="tvf-matrix">${headRow}<tbody>${shared.map(row).join('')}</tbody></table>
        </div>
        ${solo.length ? `<details class="tvf-solo"><summary>${plural(solo.length, 'rule')} asked by ${solo.every(r => r.n === 1) ? 'one tree only' : 'no single tree'}</summary>
          <div class="tvf-matrix-scroll" tabindex="0" role="region" aria-label="Rules asked by one tree"><table class="tvf-matrix">${headRow}<tbody>${solo.map(row).join('')}</tbody></table></div></details>` : ''}
        <p class="tv-fine">A ring marks the tree's first question; a hollow dot, a question asked the other way round. T1 to T${singles.length} are the single trees, M the fitted merge${cols.some(v => v.kind === 'merge-llm') ? ', M·AI the merge a model wrote' : ''}.</p>
      </div>`;
  }

  // How each tree and merge scored, with the gate's verdict on the merges.
  function forestSampleNote() {
    const forest = state.forest;
    const n = current().scores?.benchmark?.n_samples;
    const routers = forest.models?.length;
    if (!Number.isInteger(n) || n <= 0) return '';
    const same = state.versions.every(v => v.scores?.benchmark?.n_samples === n);
    const scope = same ? 'per tree' : `for ${current().name}`;
    const full = forest.status === 'completed' && !forest.readout?.errors && !forest.readout?.stopped;
    const detail = full && routers && n % routers === 0
      ? ` (${plural(n / routers, 'image')} × ${plural(routers, 'router')})` : '';
    return `Benchmark accuracy counts ${plural(n, 'answer')} ${scope}${detail}.`;
  }

  function renderForestValue() {
    const forest = state.forest;
    const head = `<header class="tv-card-head"><div><span class="ui-kicker">Value</span><h4>How each tree scored</h4></div></header>`;
    const best = bestSingle();
    const rates = forest.positive_class ? 'for the positive class' : 'averaged across classes';
    const readout = forest.readout;
    const shared = forest.live && readout?.calls > 0
      ? `The shared readout used ${readout.calls.toLocaleString('en-US')} calls${isNum(readout.cost_usd) ? ` ($${readout.cost_usd.toFixed(2)})` : ''} across all sets.` : '';
    const notes = [shared, ...state.versions.map(forestBudgetNote)].filter(Boolean).join(' ');
    const rows = state.versions.map((v, position) => {
      const val = v.scores?.validation || {};
      const bench = v.scores?.benchmark || {};
      const gate = v.gateVsBest;
      const verdict = v.kind === 'single' ? (v === best ? '<span class="hint">best single</span>' : '')
        : gate ? `<span class="ui-chip ${gate.pass ? 'ui-chip--good' : ''}">${gate.pass ? 'passed' : 'not passed'}</span>` : '<span class="hint">not gated</span>';
      return `<tr class="${position === state.index ? 'is-shown' : ''}">
        <th scope="row"><button type="button" class="tv-quiet" data-tvf-show="${position}">${esc(v.name)}</button></th>
        <td>${pct(val.accuracy)}</td><td>${pct(val.recall)}</td><td>${pct(val.fpr)}</td>
        ${forest.development_only ? '' : `<td>${pct(bench.accuracy)}</td>`}<td>${v.tree.questions}</td><td>${verdict}</td></tr>`;
    }).join('');
    const reason = state.versions.filter(v => v.kind !== 'single' && v.gateVsBest?.reason).map(v => `<p class="tv-fine"><b>${esc(v.name)}:</b> ${esc(v.gateVsBest.reason)}</p>`).join('');
    els.value.innerHTML = `${head}
      <p class="tv-card-lede">${esc(forestSampleNote())} Validation accuracy also counts each router separately. Validation recall and false positives use the panel vote, ${rates}. The gate compares each merge with the best single tree on validation.</p>
      <div class="tvf-table-scroll" tabindex="0" role="region" aria-label="Scores of each tree">
        <table class="tvf-table"><thead><tr><th scope="col">Tree</th><th scope="col">Validation accuracy</th><th scope="col">Recall</th><th scope="col">False positives</th>${forest.development_only ? '' : '<th scope="col">Benchmark (test) accuracy</th>'}<th scope="col">Questions</th><th scope="col">Gate</th></tr></thead>
        <tbody>${rows}</tbody></table>
      </div>${notes ? `<p class="tv-fine">${esc(notes)}</p>` : ''}${reason}`;
  }

  function renderConvergence() {
    if (!els || state.study) return;
    if (state.forest) { renderForestConvergence(); return; }
    const head = (chip = '') => `<header class="tv-card-head"><div><span class="ui-kicker">Convergence</span><h4>Does the tree settle?</h4></div>${chip}</header>`;
    if (state.example) {
      els.convergence.innerHTML = `${head()}<div class="tv-card-empty"><p>After a tree run, this card plots the system macro F1 after each accepted split, on the validation items (the gate's) and on the benchmark (test) items, and says whether splits were still being accepted when the run ended.</p></div>`;
      return;
    }
    const experiment = state.detail.experiment;
    const summary = experiment.summary || {};
    const attempts = (experiment.cycles || []).reduce((sum, cycle) => sum + (cycle.splits || []).length, 0);
    const accepted = Number(experiment.n_accepted) || 0;
    const versions = keptVersions();
    const final = versions[versions.length - 1].tree;
    const lastCycle = versions.reduce((keep, version) => (version.cycle != null ? Math.max(keep, version.cycle) : keep), 0);
    const cyclesDone = (experiment.cycles || []).filter(cycle => cycle.k).length;
    const width = Math.max(260, Math.round(els.convergence.clientWidth - 2 * 20) || 520);
    const chart = chartSvg(width);
    state.chart = chart ? chart.geometry : null;
    const flagged = experiment.simulated ? '<span class="ui-chip ui-chip--risk">Simulated</span>' : (experiment.dry_run ? '<span class="ui-chip ui-chip--risk">Dry run</span>' : '');
    const legend = chart ? `<div class="tvc-legend">${chart.geometry.series.map(s =>
      `<span class="tvc-key tvc-${s.key}"><svg viewBox="0 0 28 12" aria-hidden="true"><path class="tvc-line" d="M1,6H27"/>${s.key === 'gate' ? '<circle class="tvc-mark" cx="14" cy="6" r="4"/>' : '<path class="tvc-mark" d="M14,1L19,6L14,11L9,6Z"/>'}</svg>${esc(s.name)}${s.key === 'gate' && experiment.splits?.gate_n ? ` (${experiment.splits.gate_n})` : ''}${s.key === 'validation' && experiment.benchmark?.n ? ` (${experiment.benchmark.n})` : ''}</span>`).join('')}</div>` : '';
    const rows = versions.map((version, position) => `<tr><th scope="row">${esc(stepName(version))}</th><td>${position === 0 ? 'start' : (version.cycle ?? '')}</td><td>${version.tree.leaves}</td><td>${isNum(version.gate) ? pct(version.gate) : ''}</td><td>${isNum(version.validation) ? pct(version.validation) : ''}</td></tr>`).join('');
    els.convergence.innerHTML = `${head(flagged)}
      <p class="tv-card-lede">${esc(convergenceSentence(experiment))}</p>
      <div class="tv-tiles">
        ${tile('Questions kept', experiment.pool?.length ? learnedCount() : accepted, experiment.pool?.length ? `of ${experiment.pool.length} written` : attempts ? `of ${attempts} tried` : '')}
        ${tile('Final tree', plural(final.leaves, 'leaf', 'leaves'), `depth ${final.depth}`)}
        ${tile('F1 on validation', isNum(summary.gate_macro_f1_final) ? pct(summary.gate_macro_f1_final) : 'Not recorded', isNum(summary.gate_macro_f1_start) ? `from ${pct(summary.gate_macro_f1_start)}` : '')}
        ${tile('Last question kept', lastCycle ? `Iteration ${lastCycle}` : 'None', cyclesDone ? `of ${plural(cyclesDone, 'iteration')}` : '')}
      </div>
      ${chart ? `<div class="tvc">
          <p class="tvc-title">System macro F1 after each accepted split</p>
          ${legend}
          <div class="tvc-plot" tabindex="0" role="group" aria-label="Score by tree version. Arrow keys move between versions, Enter shows that version of the tree.">${chart.svg}<div class="tvc-tip" hidden></div></div>
        </div>
        <details class="tv-table"><summary>Data table</summary><div class="tv-table-scroll"><table><thead><tr><th scope="col">Version</th><th scope="col">Iteration</th><th scope="col">Leaves</th><th scope="col">Validation macro F1</th><th scope="col">Benchmark (test) macro F1</th></tr></thead><tbody>${rows}</tbody></table></div></details>`
        : '<div class="tv-card-empty"><p>The chart appears once a split has been accepted.</p></div>'}`;
    bindChart();
    markChartVersion();
  }

  function markChartVersion() {
    const plot = els?.convergence.querySelector('.tvc-plot');
    if (!plot || !state.chart) return;
    const now = plot.querySelector('.tvc-now');
    // A working tree has no score of its own. The mark stays on the last kept version.
    const px = state.chart.x(state.versions.slice(0, state.index + 1).filter(v => !v.working).length - 1);
    now.setAttribute('x1', px);
    now.setAttribute('x2', px);
  }

  function bindChart() {
    const plot = els.convergence.querySelector('.tvc-plot');
    if (!plot || !state.chart) return;
    const cross = plot.querySelector('.tvc-cross');
    const tip = plot.querySelector('.tvc-tip');
    const geometry = state.chart;
    const versions = keptVersions();
    const open = position => { stopPlay(); showVersion(state.versions.indexOf(versions[position])); };
    const now = () => Math.max(0, versions.indexOf(current()));
    const show = position => {
      state.chartIndex = position;
      if (position == null) { cross.style.display = 'none'; tip.hidden = true; return; }
      const version = versions[position];
      const px = geometry.x(position);
      cross.setAttribute('x1', px);
      cross.setAttribute('x2', px);
      cross.style.display = '';
      tip.replaceChildren();
      const head = document.createElement('b');
      head.textContent = `${stepName(version)}${position === 0 ? '' : (version.cycle != null ? `, iteration ${version.cycle}` : '')}`;
      tip.append(head);
      geometry.series.forEach(s => {
        const row = document.createElement('span');
        row.className = `tvc-tip-row tvc-${s.key}`;
        const key = document.createElement('i');
        const value = document.createElement('strong');
        value.textContent = isNum(s.values[position]) ? pct(s.values[position]) : 'none';
        const name = document.createElement('em');
        name.textContent = s.name;
        row.append(key, value, name);
        tip.append(row);
      });
      const size = document.createElement('span');
      size.className = 'tvc-tip-note';
      size.textContent = `${plural(version.tree.leaves, 'leaf', 'leaves')} · select to show this tree`;
      tip.append(size);
      tip.hidden = false;
      const scale = plot.clientWidth / plot.querySelector('svg').viewBox.baseVal.width;
      const tipWidth = tip.offsetWidth;
      const at = px * scale;
      const left = at + 14 + tipWidth > plot.clientWidth ? at - 14 - tipWidth : at + 14;
      tip.style.left = `${Math.max(4, left)}px`;
    };
    const nearest = event => {
      const rect = plot.getBoundingClientRect();
      const scale = plot.querySelector('svg').viewBox.baseVal.width / rect.width;
      const px = (event.clientX - rect.left) * scale;
      let best = 0;
      let bestGap = Infinity;
      versions.forEach((version, position) => {
        const gap = Math.abs(geometry.x(position) - px);
        if (gap < bestGap) { bestGap = gap; best = position; }
      });
      return best;
    };
    plot.addEventListener('pointermove', event => show(nearest(event)));
    plot.addEventListener('pointerleave', () => show(null));
    plot.addEventListener('click', event => open(nearest(event)));
    plot.addEventListener('focus', () => { if (plot.matches(':focus-visible')) show(now()); });
    plot.addEventListener('blur', () => show(null));
    plot.addEventListener('keydown', event => {
      const at = state.chartIndex ?? now();
      if (event.key === 'ArrowRight') { event.preventDefault(); show(Math.min(versions.length - 1, at + 1)); }
      else if (event.key === 'ArrowLeft') { event.preventDefault(); show(Math.max(0, at - 1)); }
      else if (event.key === 'Home') { event.preventDefault(); show(0); }
      else if (event.key === 'End') { event.preventDefault(); show(versions.length - 1); }
      else if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(at); }
      else if (event.key === 'Escape') show(null);
    });
  }

  // ---- render: tree versus knowledge graph -----------------------------------

  function readLeg(system) {
    if (!system || typeof system !== 'object') return null;
    const positive = positiveClass();
    const own = positive && system.per_class && system.per_class[positive];
    return {
      macroF1: system.macro_f1,
      accuracy: system.accuracy,
      recall: own && isNum(own.recall) ? own.recall : system.macro_recall,
      fpr: own && isNum(own.fpr) ? own.fpr : system.macro_fpr,
      n: system.n
    };
  }

  function deltaChip(tree, graph, better, format) {
    if (!isNum(tree) || !isNum(graph)) return '<span class="tv-none">n/a</span>';
    const gap = tree - graph;
    if (Math.abs(gap) < 1e-9) return '<span class="ui-chip">same</span>';
    const good = better === 'higher' ? gap > 0 : gap < 0;
    return `<span class="ui-chip ${good ? 'ui-chip--good' : 'ui-chip--risk'}">${format(gap)}</span>`;
  }

  function renderValue() {
    if (!els || state.study) return;
    if (state.forest) { renderForestValue(); return; }
    const head = (chip = '') => `<header class="tv-card-head"><div><span class="ui-kicker">Value</span><h4>Tree versus knowledge graph</h4></div>${chip}</header>`;
    if (state.example) {
      els.value.innerHTML = `${head()}<div class="tv-card-empty"><p>When a tree run and a knowledge graph run share one split plan, this card sets them side by side on the benchmark (test) items: recall, false positive rate, macro F1, cost and model calls per decision.</p></div>`;
      return;
    }
    const experiment = state.detail.experiment;
    const benchmark = experiment.benchmark || {};
    const tree = readLeg(benchmark.final?.metrics?.system);
    const start = readLeg(benchmark.start?.metrics?.system);
    const cost = benchmark.final?.decision_cost || {};
    const flips = (experiment.flip_rate?.repeats || []).map(row => row.system_decision_flip_rate).filter(isNum);
    const flip = flips.length ? flips.reduce((sum, value) => sum + value, 0) / flips.length : null;
    const graphInfo = state.detail.graph_runs || { matched: [], other_runs_in_area: 0 };
    const matched = Array.isArray(graphInfo.matched) ? graphInfo.matched : [];
    const graph = matched[Math.min(state.graphPick, matched.length - 1)] || null;
    const graphLeg = graph?.validation?.final ? readLeg(graph.validation.final) : null;
    const positive = positiveClass();
    const scope = positive ? ` for ${esc(fullLabel(positive))}` : ', macro average';
    const flagged = experiment.simulated ? '<span class="ui-chip ui-chip--risk">Simulated</span>' : (experiment.dry_run ? '<span class="ui-chip ui-chip--risk">Dry run</span>' : '');
    const ptsFormat = gap => points(gap);
    const moneyFormat = gap => `${gap > 0 ? '+' : '−'}${money(Math.abs(gap))}`;

    if (!tree) {
      els.value.innerHTML = `${head(flagged)}<div class="tv-card-empty"><p>No benchmark comparison is available. The benchmark stays closed during development.</p></div>`;
      return;
    }
    // Rows are a grid with table roles, so a narrow card can stack the three values under the measure
    // instead of squeezing four columns.
    const treeName = `Tree ${esc(benchmark.final?.version || '')}`.trim();
    const graphName = graph ? `Graph ${esc(graph.current_version || '')}`.trim() : '';
    const cell = (name, html) => `<div class="tv-pair-cell" role="cell"><span class="tv-pair-label" aria-hidden="true">${name}</span><span class="tv-pair-value">${html}</span></div>`;
    const row = (label, note, treeCell, graphCell, delta) => `<div class="tv-pair" role="row"><div class="tv-pair-name" role="rowheader">${label}${note ? `<small>${note}</small>` : ''}</div>${cell(treeName, treeCell)}${graph ? cell(graphName, graphCell) + cell('Difference', delta) : ''}</div>`;
    const none = '<span class="tv-none">Not recorded</span>';
    // A dry run calls no model, so a zero there is not a price.
    const price = value => (experiment.dry_run ? '<span class="tv-none">No charge in a dry run</span>' : (isNum(value) ? money(value) : none));
    const rows = [
      row('Recall', `Benchmark (test)${scope}`, pct(tree.recall), graphLeg ? pct(graphLeg.recall) : none, deltaChip(tree.recall, graphLeg?.recall, 'higher', ptsFormat)),
      row('False positive rate', `Benchmark (test)${scope}`, pct(tree.fpr), graphLeg ? pct(graphLeg.fpr) : none, deltaChip(tree.fpr, graphLeg?.fpr, 'lower', ptsFormat)),
      row('Macro F1', `Benchmark (test), from ${start ? pct(start.macroF1) : 'the start'}`, pct(tree.macroF1), graphLeg ? pct(graphLeg.macroF1) : none, deltaChip(tree.macroF1, graphLeg?.macroF1, 'higher', ptsFormat)),
      row('Cost per 1,000 decisions', 'Final policy on the benchmark (test) items', price(cost.cost_per_1k_decisions_usd), none, '<span class="tv-none">n/a</span>'),
      row('Model answers per decision', 'Per router or judge', isNum(cost.answers_per_decision) ? cost.answers_per_decision.toFixed(2) : none, graph ? '1.00' : none, graph && isNum(cost.answers_per_decision) ? deltaChip(cost.answers_per_decision, 1, 'lower', gap => `${gap > 0 ? '+' : '−'}${Math.abs(gap).toFixed(2)}`) : '<span class="tv-none">n/a</span>'),
      row('Cost of the whole run', 'Learning and readouts', price(experiment.cost_usd_total), graph ? (isNum(graph.cost_usd_total) ? money(graph.cost_usd_total) : none) : none, experiment.dry_run ? '<span class="tv-none">n/a</span>' : deltaChip(experiment.cost_usd_total, graph?.cost_usd_total, 'lower', moneyFormat)),
      row('Iterations to the best gate score', '', experiment.summary?.iterations_to_best_gate ?? none, graph ? (graph.cycles_to_best_gate ?? 'none beat the start') : none, '<span class="tv-none">n/a</span>'),
      row('Decisions that flip on a rerun', flips.length ? `${plural(flips.length, 'rerun')} of ${experiment.flip_rate.n} items` : '', flip == null ? none : pct(flip), '<span class="tv-none">Not measured</span>', '<span class="tv-none">n/a</span>')
    ].join('');

    let pairing;
    if (graph) {
      const checks = graph.checks || {};
      const issues = [];
      if (!checks.both_live) issues.push('At least one arm is a dry run or simulated, so the difference is not a measurement.');
      if (!checks.same_models) issues.push('The two arms used different model panels.');
      if (!checks.same_seed) issues.push('The two arms used different seeds, so their training batches differ.');
      if (!checks.same_drafter) issues.push('The two arms used different drafter models.');
      if (!checks.both_completed) issues.push('At least one arm did not complete.');
      if (!graphLeg) issues.push('The knowledge graph run has no benchmark readout.');
      const picker = matched.length > 1
        ? `<label class="tv-pair-pick"><span>Knowledge graph run</span><select id="tvGraphRun">${matched.map((run, position) => `<option value="${position}" ${position === state.graphPick ? 'selected' : ''}>Run ${esc(run.run_number ?? '')} · seed ${esc(run.seed ?? '')}</option>`).join('')}</select></label>`
        : `<p class="tv-fine">Compared with knowledge graph run ${esc(graph.run_number ?? graph.experiment_id)}, ${esc(graph.base_version || '')} to ${esc(graph.current_version || '')}. Both arms used the same split plan.</p>`;
      pairing = `${picker}${issues.length ? `<ul class="tv-issues">${issues.map(issue => `<li>${esc(issue)}</li>`).join('')}</ul>` : ''}`;
    } else {
      const others = Number(graphInfo.other_runs_in_area) || 0;
      pairing = `<p class="tv-fine">No knowledge graph run has used this split plan yet, so there is nothing fair to compare with. ${others ? `${plural(others, 'knowledge graph run')} for this dataset used other items.` : ''} Run the graph arm on the same split plan to fill the second column.</p>`;
    }
    els.value.innerHTML = `${head(flagged)}
      <p class="tv-card-lede">The tree earns its place if it holds recall and the false positive rate while a decision costs less, or improves them at the same cost.</p>
      <div class="tv-pairs${graph ? ' is-paired' : ''}" role="table" aria-label="Tree and knowledge graph on the benchmark (test) items">
        <div class="tv-pairs-head" role="row"><span role="columnheader">Measure</span><span role="columnheader">${treeName}</span>${graph ? `<span role="columnheader">Knowledge graph ${esc(graph.current_version || '')}</span><span role="columnheader">Tree minus graph</span>` : ''}</div>
        ${rows}
      </div>
      ${pairing}`;
  }

  // ---- mode switch ------------------------------------------------------------

  // What the run on screen cost. Published trees keep their split in study-runs.json.
  async function renderSpend() {
    const { runId, forestId } = state;
    els.cost.hidden = true;
    let spend = (state.forest || state.detail?.experiment)?.spend;
    if (state.study) {
      const list = await window.rushStudyRuns;
      if (state.runId !== runId || state.forestId !== forestId) return;
      spend = (list?.trees || []).flatMap(s=>s.runs).find(r=>r.experiment_id===runId)?.spend;
    }
    window.rushSpend?.render(els.spend, spend);
    els.cost.hidden = els.spend.hidden;
  }

  function renderAll() {
    section.classList.toggle('is-forest', !!state.forest);
    section.classList.toggle('is-study', !!state.study);
    // One request for each question, or one for all of them as a Decisions API allows. The line beside the
    // tabs (lab.js) goes by this.
    section.dataset.asks = state.detail?.experiment?.config?.ask_scope || 'path';
    renderHead();
    els.digitPanel.innerHTML = current()?.tree.root.options ? digitComparison(state.detail?.experiment) : '';
    renderVersions();
    renderTree(false);
    renderPanel();
    renderConvergence();
    renderValue();
    renderSpend();
    els.walk.disabled = current()?.tree.root.kind !== 'question';
    els.walk.setAttribute('aria-pressed', 'false');
    // The split trail (tree-audit.js) redraws from the same run.
    window.dispatchEvent(new CustomEvent('rush-tree-rendered'));
  }

  // The Prompt lab (lab.js) owns the switch between the lab's parts. It calls this when the
  // tree is shown or hidden, so the tree loads its runs on first use and stops playing after.
  function setActive(active) {
    state.mode = active ? 'tree' : 'graph';
    if (!active) setFull(false);
    if (!active) { stopPlay(); return; }
    ensureShell();
    if (!state.started) {
      state.started = true;
      const begin = api => { state.api = api || window.RUSH_API || { available: false }; loadRuns(); };
      if (typeof window.rushApiOnReady === 'function') window.rushApiOnReady(begin);
      else begin(null);
    } else if (state.versions.length) {
      renderTree(false);
      renderConvergence();
    }
  }

  // The lab's experiment picker shows the tree of the experiment it is on, and reads it again when
  // it has grown.
  function open(runId, grown = false) {
    if (!runId || !state.started) return;
    if (grown || state.runId !== runId) selectRun(runId);
  }

  // The run on show and its name in the list of runs, for the line above the drawing.
  const shown = () => ({ id: state.forestId || state.runId, name: els?.run?.selectedOptions?.[0]?.textContent || '' });

  window.rushTreeView = { setActive, open, shown, state, iterations, learnedCount, showVersion: (index) => { stopPlay(); showVersion(index); } };
})();

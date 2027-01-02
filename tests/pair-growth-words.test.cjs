'use strict';
// What the pages say of a run that grew on pairs of labels (pipeline/experiment/pair_growth.py). Its first step is
// the program's own: it puts labeled images beside an image in doubt between two labels. No model writes a word of
// it, so no page may call it rules. Every other run keeps its words.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const scoped = require('./scope.cjs');
const RushRateAxes = require('../web/rate-axes.js');
const source = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');
const between = (text, from, to) => { const at = text.indexOf(from), end = text.indexOf(to, at); assert.ok(at >= 0 && end > at, `${from} … ${to}`); return text.slice(at, end); };
const plain = (html) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').replace(/ ([.,:])/g, '$1').trim();

const files = (...names) => names.map((name) => ({ change: 'added', path: `MD.boundary.${name}.md` }));
const line = (node_id, title) => ({ kind: 'node', node_id: `MD.boundary.${node_id}`, title, change: 'added' });
const gate = (recall_before, fpr_before, recall_after, fpr_after) => ({ decision: 'accept', objective: 'recall_fpr', recall_before, fpr_before, recall_after, fpr_after });
const LOOK = 'An image in doubt between two labels is read again, next to labeled pictures of both.';
const look = { k: 1, status: 'accepted', new_version: 'v9.1', note: LOOK, in_doubt: { images: 9 }, edit_summary: files('2_vs_7', '4_vs_9', '5_vs_6'), gate: gate(0.95, 0.006, 0.97, 0.004) };
const dropped = { k: 2, status: 'skipped', in_doubt: { images: 9 }, n_misaligned: 12, gate: { ...gate(0.97, 0.004, 0.971, 0.009), decision: 'reject' } };
const words = { k: 3, status: 'accepted', new_version: 'v9.2', in_doubt: { images: 8 }, learned: [line('4_vs_9.line_1', '4 or 9'), line('4_vs_9.line_2', '4 or 9')], edit_summary: files('4_vs_9.line_1', '4_vs_9.line_2'), gate: gate(0.97, 0.004, 0.98, 0.003) };
const run = (...cycles) => ({ experiment_id: 'exp-1', area: 'MNIST_Digits', status: 'completed', grows: 'pairs', base_version: 'v0.0', pool: [{ rule_id: 'k2-49-1', step: 2 }], cycles: [{ k: 0, status: 'baseline' }, ...cycles] });
const ordinary = { ...run({ k: 1, status: 'accepted', new_version: 'v8.1', learned: [line('4_vs_9', 'Open at the top')], edit_summary: files('4_vs_9'), gate: look.gate },
  { k: 2, status: 'accepted', new_version: 'v8.2', edit_summary: files('3_vs_5', '1_vs_7'), gate: words.gate }), grows: undefined, pool: undefined };

// The names, as experiment.js gives them to every page.
const js = source('experiment.js');
function names(exp) {
  const scope = { state: { current: exp }, window: scoped(), esc: String };
  runInNewContext(`${between(js, '  const counted = (n, word)', '  function growthRates(')}\n${between(js, '  function keptPolicyNote(', '\n  }\n')}\n  }
    Object.assign(window, { policyName, policyParts, pairsAdded, keptPolicyNote, startName });`, scope);
  return scope.window;
}
const api = (exp) => {
  const { policyName, policyParts, pairsAdded, startName } = names(exp);
  const known = {
    esc: (text) => String(text).replaceAll('<', '&lt;'), policyName, policyParts, startName, pairsAdded: (c) => pairsAdded(c, exp.area),
    versionInForceAfter: (k) => exp.cycles.filter((c) => c.k <= k && c.status === 'accepted').at(-1)?.new_version ?? exp.base_version,
    flowHtml: (a, b) => `${a} → ${b}`, fmtPct: (x) => `${(x * 100).toFixed(1)}%`, DECIDED_BY: {}
  };
  return new Proxy(known, { get: (has, name) => (name in has ? has[name] : () => '') });
};

test('pairs of digits are named as pairs, and lines kept later are counted beside them', () => {
  const both = names(run(look, dropped, words));
  assert.deepEqual(['v0.0', 'v9.1', 'v9.2'].map((v) => both.policyName(v)), ['no rules', '3 pairs of digits', '3 pairs of digits, 2 rules']);
  assert.deepEqual({ ...both.policyParts('v9.1') }, { pairs: '3 pairs of digits', rules: '' });
  assert.equal(names({ ...run(look), area: 'Generative_AI' }).policyName('v9.1'), '3 pairs of labels');
  assert.equal(names(run({ ...look, edit_summary: files('2_vs_7') })).policyName('v9.1'), '1 pair of digits');
  const other = names(ordinary);
  assert.deepEqual(['v0.0', 'v8.1', 'v8.2'].map((v) => other.policyName(v)), ['no rules', '1 rule', '3 rules']);
  assert.equal(names({ ...ordinary, base_version: 'v0.1' }).policyName('v8.2'), '2 changes');
});

test('the note under the policy says that no rule was kept', () => {
  const pairs = run(look, dropped);
  assert.equal(names(pairs).keptPolicyNote(pairs, 'v9.1'), 'They came in iteration 1, with their hard cases. No rule was kept.');
  assert.equal(names(pairs).keptPolicyNote({ ...pairs, status: 'running' }, 'v9.1'), 'They came in iteration 1, with their hard cases. No rule kept yet.');
  const both = run(look, dropped, words);
  assert.equal(names(both).keptPolicyNote(both, 'v9.2'), 'The last one was kept in iteration 3.');
  assert.equal(names(ordinary).keptPolicyNote(ordinary, 'v8.2'), 'The last one was kept in iteration 2.');
});

// The traces part (audit.js), with its own functions and no hook in the page.
const window = { addEventListener() {}, dispatchEvent() {} };
class Element { addEventListener() {} }
runInNewContext(source('audit.js').replace('window.rushAudit = {', 'window.rushAudit = { headHtml, storyHtml, caseHtml,'), {
  RushDigitMatrix: { render() {} }, window, Element, CustomEvent: class {}, document: { getElementById: () => new Element() }, RushRateAxes
});
const traces = window.rushAudit;
const head = (exp) => plain(traces.headHtml(api(exp), exp, exp.cycles));
const story = (exp, k) => plain(traces.storyHtml(api(exp), exp, { st: { tradeWho: 'system' }, opens: 'its trail' }, k));
const trail = (exp, k) => plain(traces.caseHtml(api(exp), exp, exp.cycles, exp.cycles.find((c) => c.k === k)));

test('the traces say what the program added and what the run kept in words', () => {
  assert.match(head(run(look, dropped)), /It kept no rule in 2 iterations In iteration 1 every image in doubt between two answers is read again, next to the labeled images of both answers that look most like it\. The graph notes these doubts as 3 pairs of digits, with their hard cases\. After that the drafter writes rules from the mistakes that are left\. Each change stays only if it also helps on validation images\./);
  assert.match(head(run(look, dropped, words)), /It learned 2 rules in 3 iterations In iteration 1 every image in doubt between two answers is read again/);
  assert.match(head(ordinary), /It learned 3 rules in 2 iterations Each iteration, the drafter writes a change from the judges’ mistakes on training images\. The change stays only if it also helps on validation images\./);
});

test('the story and the trail of that step name no writer, no mistakes and no rule', () => {
  const told = story(run(look, dropped), 1);
  assert.match(told, /Kept together \+ 3 pairs of digits The measured change comes from the second look: an image in doubt is read again, next to labeled images of both answers\. The pairs only note where the model was in doubt\./);
  assert.match(told, /What led to it No model wrote this change\. Each pair holds its hard cases: labeled training images on which the model was in doubt between the two\./);
  assert.doesNotMatch(told, /rule|Nobody wrote|All 3 changes|guideline/i);
  const steps = trail(run(look, dropped), 1);
  assert.match(steps, /Training batch No batch of its own\. The program went through the model’s first answers to the training images\./);
  assert.match(steps, /Evidence Each pair has its hard cases: labeled training images on which the model was in doubt between the two\. The graph shows them\./);
  assert.match(steps, /Edit The program itself, without a model, added 3 pairs of digits\./);
  assert.doesNotMatch(steps, /No draft did well enough|proposed/);
  assert.match(trail(ordinary, 1), /Edit The drafter proposed 1 change\./);
  assert.match(story(ordinary, 1), /Kept rule \+ Open at the top new rule/);
});

test('a later iteration says how many rules its writers drafted, each for one pair', () => {
  const drafts = (...steps) => steps.map((step, n) => ({ rule_id: `k${step}-${n}`, step, rule: `Look at part ${n}.` }));
  const wrote = (writers, pool, ...cycles) => story({ ...run(...cycles, { ...dropped, pool: { sheets: Array.from({ length: writers }, () => ({})) } }), pool }, 2);
  assert.match(wrote(2, drafts(2, 2, 2, 2, 2, 2, 3), look), /12 training images had an error or split vote\. 2 writers drafted 6 rules, each writer for one pair of digits, from mistakes that were left there and images that were read right\./);
  assert.match(wrote(1, drafts(2, 2, 2), look), /One writer drafted 3 rules for one pair of digits, from mistakes/);
  // In any other run a writer hands in one rule.
  assert.match(wrote(2, drafts(2, 2)), /2 writers drafted a rule each, from one kind of repeated mistake and similar images that were read right\./);
});

test('the heading over what a run kept is the same at every iteration', () => {
  const heading = (exp, k) => {
    const title = { textContent: 'The rules it kept' }, scope = {
      window: {}, esc: String, $: (id) => (id === '#labHistoryTitle' ? title : id === '#experimentPolicyChanges' ? {} : null), state: { current: exp, kgCycleK: k, policyChangesToken: 0 },
      versionInForceAfter: (cycles, at) => api({ ...exp, cycles }).versionInForceAfter(at), policyParts: api(exp).policyParts,
      anchorStatsByTruth: () => ({}), topConfusion: () => null, nodeBlameStats: () => ({}), publishNodeHealth() {}, fetchVersionBundle: () => new Promise(() => {})
    };
    runInNewContext(`${between(js, '  async function renderPolicyChanges() {', '    if (token !== state.policyChangesToken) return;')}\n  }\nrenderPolicyChanges();`, scope);
    return title.textContent;
  };
  const pairs = run(look, dropped), both = run(look, dropped, words);
  for (const exp of [pairs, both]) assert.deepEqual([0, 1, 2].map((k) => heading(exp, k)), Array(3).fill('What it kept'));
  assert.deepEqual([0, 1, 2].map((k) => heading(ordinary, k)), Array(3).fill('The rules it kept'));
  assert.match(js, /pairs \? 'all that was added to it, in one text\. No model gets all of it at once' : 'every rule, as the judges are given them'/);
});

test('the first lines of the summary name the policy that a dropped iteration met', () => {
  const card = (exp, k) => {
    const host = {}, code = between(source('summary.js'), '  function renderCycleCard() {', '  // A label in words');
    const scope = { $: () => host, state: { exp }, selectedCycle: () => exp.cycles.find((c) => c.k === k), esc: String, stackKs: () => [], listKs: String, runNote: () => '', runNameInline: () => 'this run',
      fmtPct: (x) => `${(x * 100).toFixed(1)}%`, window: { ...scoped(), rushRunAudit: api(exp) } };
    runInNewContext(`${code}\nrenderCycleCard();`, scope);
    return plain(host.innerHTML);
  };
  assert.match(card(run(look, dropped), 2), /^Iteration 2 did not keep its edit\. The policy still held 3 pairs of digits\./);
  assert.match(card(run(look, dropped), 1), /^Iteration 1 kept its edit\. The policy went from no rules to 3 pairs of digits\./);
  assert.match(card(run(dropped), 2), /The policy still held no rules\./);
  // A record that names the policy before the iteration is taken at its word.
  assert.match(card({ ...ordinary, cycles: [...ordinary.cycles, { ...dropped, k: 3, generator_before: 'MNIST_Digits.v8.1' }] }, 3), /The policy still held 1 rule\./);
});

test('the line beside a graph of pairs says that it is opened only in doubt', () => {
  const lab = source('lab.js'), host = { dataset: {} }, way = {};
  const scope = { host, way, area: () => 'MNIST_Digits', state: { mode: 'graph' } };
  runInNewContext(`${between(lab, '  const WAYS = {', '  const state = {')}\n${between(lab, '  function sayWay() {', '\n  }\n')}\n  }\nthis.sayWay = sayWay;`, scope);
  const says = (graph, mode = 'graph') => { host.dataset.graph = graph; scope.state.mode = mode; scope.sayWay(); return plain(way.innerHTML); };
  assert.match(says(''), /^A cheat sheet\. The model gets all of this at once/);
  assert.match(says('pairs'), /^A cheat sheet for doubts\. The model answers the simple question first\. Only where a digit is in doubt between two answers is it asked again, next to the labeled digits of both answers that look most like it, and with any rule kept for that pair\. Graph or tree\? →$/);
  assert.match(says('pairs', 'tree'), /^20 questions\./);
  assert.match(says(''), /^A cheat sheet\. The model gets/, 'another graph brings its own sentence back');
  assert.match(source('policy-graph.js'), /window\.rushLab\?\.graphIs\?\.\(model\.web\?\.view\.name\);/);
  assert.match(source('pair-web.js'), /name: 'pairs'/);
});

test('the part with the judges’ text shows the files of such a graph, and asks for no single prompt', async () => {
  const lab = source('lab.js');
  const shows = async (version, ...names) => {
    const parts = {}, asked = [];
    const part = (id) => (parts[id] ||= { dataset: {}, setAttribute() {}, querySelectorAll: () => [], querySelector: () => part(`${id} code`) });
    const body = names.map((name) => `<!-- ${name}.md -->\n---\nid: ${name}\nversion: MNIST_Digits.${version}\n---\n# ${name}\n`).join('\n');
    const scope = {
      byId: part, host: { dataset: {} }, state: { mode: 'prompt', prompt: { built: true, render: '', token: 0 } }, graphVersion: { value: 'v9.1', options: [1] },
      fetchRender: async (_, render) => { asked.push(render); return { body, chars: body.length, tokens: 9, files: names.length }; },
      renderUrl: (one, render) => `${one} ${render}`, area: () => 'MNIST_Digits', count: String, esc: String,
      promptEmpty: (...why) => assert.fail(why.join(' ')), window: { addEventListener() {}, RUSH_API: { available: true }, rushStudyFormat: {
        promptGuidance: () => ({ pictures: ['2.png'], summary: '' }), picturesHtml: () => 'pictures with this rule', questionIn: () => 'Which digit is this?' } }
    };
    runInNewContext(`${between(lab, '  const FORMS = {', '  function showPrompt() {')}\nthis.loadPrompt = loadPrompt;`, scope);
    await scope.loadPrompt();
    return { asked: asked.join(), how: parts.labPromptHow.textContent, buttons: plain(parts.labPromptRender.innerHTML), stats: plain(parts.labPromptStats.innerHTML),
      pictures: parts.labPromptPictures.innerHTML, note: parts.labPromptNote.textContent, text: parts['labPromptText code'].textContent === body };
  };
  const pairs = await shows('v0.0', 'MD.boundary.2_vs_7', 'MD.digit.2', 'MD.digit.7', 'MD.root');
  assert.equal(pairs.asked, 'full', 'the server has no prompt that holds all of it');
  assert.match(pairs.how, /^The model gets the question alone first\. Only where a digit is in doubt between two answers is it asked again, next to the labeled digits of both answers that look most like it\. Of the files below only the question goes along, because no rule was kept\.$/);
  // The digits of a pair's own file never go along (docs/GROWTH-ALGORITHM.md#nodes). Its kept lines do.
  const lines = await shows('v0.0', 'MD.boundary.2_vs_7', 'MD.boundary.2_vs_7.line_1', 'MD.digit.2', 'MD.digit.7', 'MD.root');
  assert.match(lines.how, /look most like it\. Of the files below, only the question and the rules kept for that pair go along\.$/);
  assert.deepEqual([pairs.buttons, pairs.pictures, pairs.note, pairs.text], ['', '', 'Showing the guideline files.', true]);
  assert.match(pairs.stats, /the question and 3 more$/);
  // A graph of rules is one prompt, and an older graph is its files or their compressed form.
  const rules = await shows('v0.0', 'MD.learned.rule_001', 'MD.root'), older = await shows('v0.3', 'MD.digit.2', 'MD.boundary.2_vs_7', 'MD.root');
  assert.deepEqual([rules.asked, rules.buttons, older.asked, older.buttons], ['full,judge', 'Prompt Files', 'full,compressed', 'Files Compressed']);
  for (const { how, pictures } of [rules, older]) assert.match(`${how} ${pictures}`, /the judges get all of it at once, in one prompt, and answer once\. pictures before the image to judge$/);
  assert.match(rules.stats, /the question and 1 rule$/);
});

test('a tree with such a step counts steps, and the program’s own checks are no questions', () => {
  const view = source('tree-view.js');
  const tree = (cycles) => {
    const scope = { esc: String, state: { detail: { experiment: { cycles } }, qNumber: new Map([['q', 2]]), versions: ['t0', 't1', 't2'].map((name) => ({ name })) },
      isStartingTree: (version) => version.name === 't0', answerName: String, branchOf: () => 'no', fullLabel: String, shortLabel: String };
    runInNewContext(`${between(view, '  const isSettled = node', '  function normalizeTree(')}\n${between(view, '  const ownStep = (version)', '  // What the version on show changed')}\n${between(view, '  function childChip(', '\n  }\n')}\n  }
      Object.assign(this, { ownStep, stepName, childChip });`, scope);
    return scope;
  };
  const second = { k: 1, status: 'accepted', note: LOOK, splits: [], tree_before: 't0', tree_after: 't1' };
  const split = { k: 2, status: 'accepted', splits: [{ status: 'accepted' }], tree_before: 't1', tree_after: 't2' };
  const pairs = tree([{ k: 0 }, second, split]), plainTree = tree([{ k: 0 }, { ...split, k: 1, tree_before: 't0', tree_after: 't1' }, split]);
  assert.deepEqual(pairs.state.versions.map(pairs.stepName), ['Start', 'Step 1', 'Step 2']);
  assert.equal(pairs.ownStep(pairs.state.versions[1]).note, LOOK);
  assert.equal(pairs.ownStep(pairs.state.versions[2]), undefined);
  assert.deepEqual(plainTree.state.versions.map(plainTree.stepName), ['Start', 'Question 1', 'Question 2']);
  // Neither an iteration that changed nothing nor a check of several questions together is such a step.
  const others = tree([{ k: 0 }, { ...second, tree_after: 't0' }, { ...second, k: 2, stack_gate: { cycles: [1, 2] } }]);
  assert.deepEqual(others.state.versions.map(others.stepName), ['Start', 'Question 1', 'Question 2']);
  const check = { kind: 'question', id: 'c', question: 'Is it in doubt between 4 and 9?', label: '9', provenance: { settled_by: 'the most similar labeled image' } };
  assert.match(pairs.childChip(check, 'no'), /<span class="ui-sr">check<\/span><b>or 4\?<\/b>/);
  assert.match(pairs.childChip({ kind: 'question', id: 'q', question: 'Is the top open?' }, 'no'), /<span class="ui-sr">question<\/span><b>Q2<\/b>/);
});

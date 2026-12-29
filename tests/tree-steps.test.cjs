// The plot of a tree's growth: missed images against false alarms, one point for each check.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const read = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');

const gate = (before, after) => ({ objective: 'recall_fpr', recall_before: before[0], fpr_before: before[1], recall_after: after[0], fpr_after: after[1] });
const split = (question, more = {}) => ({ leaf_id: 'r.7', leaf_label: '7', class_counts: { 7: 16, 1: 6, 9: 1 }, chosen: { question, question_id: question, yes_label: '1', no_label: '7' },
  candidates: [{ question, valid: true }, { question: 'Another?', valid: false }], ...more });
const cycles = [
  { k: 0, metrics: { test: { system: { macro_recall: 0.92, macro_fpr: 0.009 } } } },
  { k: 1, status: 'accepted', splits: [split('Is there a hook?', { status: 'accepted', new_version: 't1', gate: gate([0.92, 0.009], [0.94, 0.007]) })] },
  { k: 2, status: 'skipped', splits: [{ status: 'no_valid_split', leaf_id: 'r.7.n', chosen: null, candidates: [{ question: 'Is the ink even?', extra: { training_check: { flips_good: 1, flips_bad: 2 } } }] }] },
  { k: 3, status: 'skipped', splits: [split('Is it tall?', { status: 'skipped', leaf_id: 'r.7.n', gate: gate([0.94, 0.007], [0.941, 0.02]) })] }
];
const tree = (different) => ({ different, root: { question: 'Which digit is it?' } });

function page(list, { versions = [{ name: 't0', tree: tree(1) }, { name: 't1', tree: tree(2) }], index = 1, more = {} } = {}) {
  const listeners = {}, calls = [], root = { offsetWidth: 600 };
  const block = { hidden: true, querySelector: () => root };
  const scope = {
    CSS: { escape: String }, Element: Object,
    document: { getElementById: (id) => (id === 'tvPath' ? block : null), addEventListener: () => {} },
    window: {
      addEventListener: (name, fn) => { (listeners[name] ||= []).push(fn); },
      rushRunAudit: { esc: (text) => text.replace(/</g, '&lt;') },
      rushAudit: { mountTrade: (host, options) => { calls.push(['mount', options]); return { render: () => calls.push(['render']), draw: () => calls.push(['draw']) }; } },
      rushTreeView: { showVersion: (at) => { scope.window.rushTreeView.state.index = at; calls.push(['show', at]); redraw(); }, state: { versions, index, detail: { experiment: { experiment_id: 'texp-1', cycles: list } }, ...more } }
    }
  };
  const redraw = () => listeners['rush-tree-rendered'].forEach((fn) => fn());
  runInNewContext(read('tree-audit.js'), scope);
  runInNewContext(read('tree-steps.js'), scope);
  redraw();
  const options = calls.find(([what]) => what === 'mount')?.[1];
  return { block, calls, options, source: options?.source(), state: scope.window.rushTreeView.state, redraw };
}
const plain = (value) => JSON.parse(JSON.stringify(value));

test('each check is a step, and a question that never got one has no rates', () => {
  const { block, source, options } = page(cycles);
  assert.equal(block.hidden, false);
  assert.deepEqual(plain(source.run().cycles.map((c) => [c.k, c.status, c.made, c.gate?.recall_after ?? null])),
    [[0, 'baseline', '', null], [1, 'accepted', 't1', 0.94], [2, 'skipped', '', null], [3, 'rejected', '', 0.941]]);
  assert.deepEqual([source.versionInForceAfter(0), source.versionInForceAfter(1), source.versionInForceAfter(3)], ['t0', 't1', 't1']);
  assert.deepEqual([source.policyName('t0'), source.policyName('t1')], ['Start', '1 question']);
  assert.equal(source.startName(), '“Which digit is it?”');
  assert.deepEqual([options.thing, options.whole], ['question', 'tree']);
});

test('a step names its question, the place, the training mistakes and what the answers mean', () => {
  const { options, source } = page(cycles), [, first, none, third] = source.run().cycles;
  const kept = options.tell(first, true);
  assert.match(kept.learned, /<h5>Kept question<\/h5>.*<b>Is there a hook\?<\/b>.*Asked after the answer 7\. Yes means 1, no means 7\./s);
  assert.equal(kept.cause, 'Until then the tree answered 7 at this place. 7 of 23 training answers there were wrong. The drafter suggested 2 questions, and 1 passed the checks on the training images.');
  assert.match(options.tell(third, false).learned, /<h5>Question it tried<\/h5>.*Asked after the answer 7, no\./s);
  assert.deepEqual(plain(options.tell(none, false)), { why: 'No question was good enough. Closest: “Is the ink even?”, 1 fixed and 2 broken in training.' });
});

test('questions that were judged together share one step', () => {
  const together = [cycles[0], { k: 1, status: 'stacked', stack: { outcome: 'kept', gated_at: 2 }, splits: [split('Is there a hook?', { status: 'stacked' })] },
    { k: 2, status: 'stacked', stack: { outcome: 'kept', gated_at: 2 }, stack_gate: { cycles: [1, 2], outcome: 'kept' }, new_version: 't1', gate: gate([0.92, 0.009], [0.95, 0.006]), splits: [split('Is <it> tall?', { status: 'stacked' })] }];
  const { options, source } = page(together), [, first, second] = source.run().cycles;
  assert.deepEqual([first.status, second.status, second.made], ['stacked', 'accepted', 't1']);
  assert.match(options.tell(first, false).learned, /Question that waits for validation/);
  const { learned, cause } = options.tell(second, true);
  assert.match(learned, /<h5>Kept together<\/h5>.*Is there a hook\?.*Is &lt;it> tall\?/s);
  assert.match(cause, /judged these questions together/);
});

test('the drawing and the plot follow each other', () => {
  const { source, calls, state, redraw } = page(cycles);
  assert.equal(source.selectedK(), 1);
  source.select(0);
  assert.deepEqual([state.index, source.selectedK()], [0, 0]);
  // A refused question has no tree of its own: only the plot moves.
  source.select(3);
  assert.deepEqual([state.index, source.selectedK()], [0, 3]);
  state.index = 1;
  redraw();
  assert.equal(source.selectedK(), 1);
  assert.equal(calls.filter(([what]) => what === 'render').length, 1);
});

test('no plot without one check of both rates for each step', () => {
  const old = { ...gate([0.92, 0.009], [0.94, 0.007]), objective: 'macro_f1' };
  assert.equal(page([cycles[0], { k: 1, splits: [split('Q?', { status: 'accepted', new_version: 't1', gate: old })] }]).block.hidden, true);
  const [checked] = cycles[1].splits;
  assert.equal(page([cycles[0], { k: 1, splits: [checked, checked] }]).block.hidden, true);
  assert.equal(page([cycles[0]]).block.hidden, true);
  assert.equal(page(cycles, { more: { example: true } }).block.hidden, true);
});

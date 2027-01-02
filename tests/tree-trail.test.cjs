// The split trail of a tree run, drawn from the record that the tree view already holds.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const source = readFileSync(join(__dirname, '../web/tree-audit.js'), 'utf8');

function trail(cycles, versions = [{ name: 't0' }], index = 0, { pool, learnedCount } = {}) {
  const host = { dataset: {}, innerHTML: '', closest: () => host, querySelector: () => null };
  const listeners = {}, clicks = [];
  const scope = {
    CSS: { escape: String }, Element: Object,
    document: { getElementById: (id) => (id === 'tvTrail' ? host : null), addEventListener: (_, fn) => clicks.push(fn) },
    window: {
      addEventListener: (name, fn) => { listeners[name] = fn; },
      matchMedia: () => ({ matches: true }),
      rushRunPicker: { modelName: String, withEffort: String },
      rushAudit: { ruleWords: (text) => `<${text}>`, trainingWords: () => '', flipsKv: () => '', reaskKv: ({ gate_reask: again }) => (again ? 'asked again' : '') },
      rushTreeView: { learnedCount, iterations: (ks) => `iterations ${ks.join('+')}`, state: { index, versions, detail: { experiment: { experiment_id: 'texp-1', cycles, pool } } } }
    }
  };
  runInNewContext(source, scope);
  listeners['rush-tree-rendered']();
  const open = (row) => {
    const target = { dataset: { ttRow: row }, closest: (query) => (query === '#tvTrail' ? host : query === '[data-tt-row]' ? target : null) };
    clicks.forEach((fn) => fn({ target }));
    return host.innerHTML;
  };
  return { html: host.innerHTML, open };
}
const tried = (question, good, bad, reject_reason) => ({ question, question_id: question, valid: false, reject_reason, extra: { training_check: { flips_good: good, flips_bad: bad } } });

test('an iteration without a question names the closest one and says why each was refused', () => {
  const { html, open } = trail([{ k: 0 }, { k: 1, status: 'skipped', splits: [{ status: 'no_valid_split', leaf_id: 'r.n', chosen: null, candidates: [
    tried('Is it a 3?', 9, 7, 'chance guard: p=0.039801 above 0.0166667 (alpha 0.05 / 3 candidates)'),
    tried('Is it a 3, 5 or 8?', 14, 5, 'training check: FPR rose 0.1923, more than its tolerance 0.0385')
  ] }] }]);
  assert.match(html, /No question was good enough\. Closest: “Is it a 3, 5 or 8\?”, 14 fixed and 5 broken in training\./);
  const rows = open('1:0');
  assert.match(rows, /Could be chance\. p 0\.040, and one of 3 questions needs 0\.017 or less\./);
  assert.match(rows, /Failed on its training images\. &lt;FPR rose 0\.1923, more than its tolerance 0\.0385&gt;/);
});

test('a row without a split says that none was picked, unless the program itself made the step', () => {
  const ended = trail([{ k: 0 }, { k: 1, status: 'no_split_candidate', note: 'No leaf had enough mistakes left.', splits: [] }]).html;
  assert.match(ended, /<small>none picked<\/small>/);
  const second = trail([{ k: 0 }, { k: 1, status: 'accepted', note: 'An image in doubt is read again.', splits: [] }]).html;
  assert.doesNotMatch(second, /none picked/);
  for (const html of [ended, second]) assert.match(html, /<em>(No leaf had enough mistakes left|An image in doubt is read again)\.<\/em>/);
});

test('questions judged together share one validation row, after the last of them', () => {
  const split = (k, status, more = {}) => ({ k, splits: [{ status, leaf_id: 'r.n', chosen: { question: `Question ${k}?`, question_id: `q${k}` }, candidates: [], ...more }] });
  const gate = { objective: 'recall_fpr', recall_before: 0.75, recall_after: 0.79, fpr_before: 0.06, fpr_after: 0.07, decision: 'accept', rule: { reason: 'both fine' } };
  const { html, open } = trail([{ k: 0 },
    { ...split(1, 'accepted'), stack: { outcome: 'kept', gated_at: 2 } },
    { ...split(2, 'cut', { cut_reason: 'both answers predict AI' }), stack: { outcome: 'kept', gated_at: 2 }, gate, gate_reask: {}, stack_gate: { cycles: [1, 2], outcome: 'kept' }, new_version: 't1' },
    { ...split(3, 'stacked'), stack: { size: 4 } }
  ], [{ name: 't0' }, { name: 'k1' }, { name: 't1' }], 2);
  assert.match(html, /3 tries in 3 iterations, 1 kept\./);
  assert.match(html, /Iteration 1<.*Kept<\/b><small>in iteration 2<.*Iteration 2<.*Taken out<.*Validation<.*The questions of iterations 1\+2, judged together.*Kept<.*Iteration 3<.*Waits for validation</s);
  assert.match(html, /tt-check is-kept is-shown/);
  assert.match(open('2:check'), /75\.0% → 79\.0%.*asked again.*Show this check in the tree/s);
  const rows = open('2:0');
  assert.match(rows, /Taken out again before validation\. Both answers predict AI\./);
  assert.match(open('1:0'), /Judged together with other questions in iteration 2\..*Show this iteration in the tree/s);
  assert.match(open('3:0'), /Waits for the next validation check\./);
});

test('a run with a pool counts the questions that its tree gained, not its checks', () => {
  const split = (status) => ({ status, leaf_id: 'r.n', chosen: { question: 'Q?', question_id: 'q' }, candidates: [] });
  const { html } = trail([{ k: 0 }, { k: 1, splits: [split('stacked')] }, { k: 2, splits: [split('stacked'), split('accepted')] }], undefined, 0, { pool: [{}], learnedCount: () => 3 });
  assert.match(html, /3 checks in 2 iterations, 3 questions kept\./);
});

test('a pool whose questions never got the full check is not said to have tried nothing', () => {
  assert.match(trail([{ k: 0 }, { k: 1, status: 'skipped' }, { k: 2, status: 'skipped' }], undefined, 0, { pool: [{}, {}, {}] }).html, /3 questions written and tried out in 2 iterations, none good enough for the full check\./);
});

test('a question added to several branches is one try, with the counts of the other branches', () => {
  const also = [{ leaf_id: 'r.0', n_yes: 11, n_no: 176 }, { leaf_id: 'r.2', n_yes: 14, n_no: 164 }];
  const { html, open } = trail([{ k: 0 }, { k: 1, status: 'accepted', splits: [{ status: 'accepted', leaf_id: 'r.7.n', leaf_label: '7', n_samples: 193, class_counts: { 7: 161, 8: 12 }, new_version: 't1',
    chosen: { question: 'Is there a waist?', question_id: 'q', also_at: ['r.0', 'r.2'] }, candidates: [{ question: 'Is there a waist?', question_id: 'q', valid: true, n_yes: 10, n_no: 183, also }],
    repeated_mistakes: { wrong_once: 32, wrong_every_time: 30, readings: 3, in_requests: 15 } }] }]);
  assert.match(html, /1 try in 1 iteration, 1 kept\./);
  assert.match(html, /in 3 branches<\/b><small>written for one with 193 answers</);
  const row = open('1:0');
  assert.match(row, /Written for one branch and added to 2 more, where it helps too: after the answer 0; after the answer 2\. One check covered them all\./);
  assert.match(row, /This place in the tree \(after the answer 7, no, .*reference labels 7: 161 · 8: 12\..*30 in all 3, spread over 15 requests\./);
  assert.match(row, /10 \/ 183 <small>and 25 \/ 340 in 2 other branches<\/small>/);
});

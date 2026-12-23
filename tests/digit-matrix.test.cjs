'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { counts, render } = require('../web/digit-matrix.js');

const start = { k: 0, test_run_id: 'base', metrics: { test: { system: { n: 4 } } } };
const edit = { k: 3, test_run_id: 'base', candidate_run_id: 'candidate' };
const row = (labeler_id, n, confusion_matrix) => ({ labeler_id, metrics: { n, confusion_matrix } });
const payload = {
  run_id: 'base',
  labelers: [
    row('reader', 5, { 1: { 1: 2 }, 8: { 6: 2, 8: 1 } }),
    row('majority_vote', 4, { 1: { 1: 2, 7: 1 }, 8: { 6: 1 } })
  ]
};

test('rows are actual digits and undecided images stay outside the grid', () => {
  const panel = counts(payload, start, 'system', 5);
  assert.equal(panel.cells.length, 10);
  assert.ok(panel.cells.every(r => r.length === 10));
  assert.equal(panel.cells[1][7], 1);
  assert.equal(panel.cells[7][1], 0);
  assert.deepEqual([panel.correct, panel.wrong, panel.undecided], [2, 2, 1]);
  assert.equal(counts(payload, start, 'system', null).undecided, null);
  // The page's score counts the tie as a miss, so it names how many images were decided.
  const full = { ...start, metrics: { test: { system: { n: 5, n_decided: 4 } } } };
  assert.deepEqual(counts(payload, full, 'system', 5), panel);
  const judge = counts(payload, start, 'reader', 5);
  assert.deepEqual([judge.correct, judge.wrong, judge.undecided], [3, 2, 0]);
  assert.deepEqual(judge.mistakes, [{ actual: '8', pred: '6', n: 2 }]);
});

test('a proposal needs its own summary and an exact match for the reader', () => {
  assert.equal(counts(payload, edit, 'reader', 5), null);
  assert.equal(counts(payload, { k: 1, test_run_id: 'base' }, 'system', 5), null);
  assert.equal(counts(payload, start, 'another', 5), null);
  assert.equal(counts({ ...payload, labelers: payload.labelers.slice(0, 1) }, start, 'system', 5), null);
  assert.equal(counts({ ...payload, run_id: 'candidate' }, edit, 'reader', 5).correct, 3);
});

test('incomplete, invalid and inconsistent counts never become a grid of zeros', () => {
  assert.equal(counts(null, start, 'system', 5), null);
  assert.equal(counts(payload, start, 'system', 3), null);
  for (const cm of [{}, { 1: { 1: 3 } }, { 1: { unknown: 4 } }, { 1: { 1: 5, 7: -1 } },
    { 1: { 1: '4' } }, { 1: { 1: 3.5, 7: .5 } }, { 8: null }]) {
    const summary = { ...payload, labelers: [row('majority_vote', 4, cm)] };
    assert.equal(counts(summary, start, 'system', 5), null);
  }
});

test('display reads only validation summaries, never a benchmark or a recheck', async () => {
  const fetched = [];
  const api = { esc: String, modelName: String, fetchRunWebSummary: async id => {
    fetched.push(id);
    return null;
  }};
  const host = { dataset: {}, querySelector: () => ({ isConnected: true, setAttribute() {} }) };
  const exp = { area: 'MNIST_Digits', benchmark: { run_id: 'locked' }, test_n: 5 };
  const cycles = [start, { k: 1, status: 'stacked' }, { ...edit, gate_reask: { run_id: 'recheck' } }];
  for (const k of [0, 1, 3]) await render(host, api, exp, cycles, k, 'system');
  await render(host, api, { ...exp, area: 'Generative_AI' }, cycles, 0, 'system');
  assert.deepEqual(fetched, ['base', 'candidate']);
});

test('a delayed start summary cannot overwrite a later selection', async () => {
  let finish;
  const pending = new Promise(resolve => { finish = resolve; });
  const api = { esc: String, modelName: String, fetchRunWebSummary: id =>
    id === 'base' ? pending : Promise.resolve({ ...payload, run_id: 'candidate' }) };
  const result = { isConnected: true, setAttribute() {} };
  const host = { dataset: {}, querySelector: () => result };
  const exp = { area: 'MNIST_Digits', test_n: 5 };
  const first = render(host, api, exp, [start, edit], 0, 'system');
  await render(host, api, exp, [start, edit], 3, 'reader');
  assert.match(result.innerHTML, /data-dm-correct>3</);
  finish(payload);
  await first;
  assert.match(result.innerHTML, /data-dm-correct>3</);
});

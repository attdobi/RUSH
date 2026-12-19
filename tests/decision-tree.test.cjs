'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { fit, trace } = require('../web/decision-tree.js');

const rows = [
  { answers: [true, true], count: 2, positive: 0 },
  { answers: [true, false], count: 2, positive: 0 },
  { answers: [false, true], count: 2, positive: 2 },
  { answers: [false, false], count: 4, positive: 0 }
];

test('weighted Gini selects the second question, regardless of row order', () => {
  // Equal weighting of child impurities would incorrectly select the first.
  const tree = fit(rows);
  assert.equal(tree.feature, 1);
  assert.ok(Math.abs(tree.gain - 3 / 25) < 1e-12);
  assert.deepEqual(tree, fit([...rows].reverse()));
  assert.deepEqual(trace(tree, [false, true]), {
    steps: [{ feature: 1, answer: true }, { feature: 0, answer: false }],
    decision: true, leaf: tree.yes.no
  });
});

test('equal gains use feature order and zero gain stops splitting', () => {
  const opposite = [rows[1], rows[2]];
  assert.equal(fit(opposite).feature, 0);
  const balanced = fit(opposite.map(row => ({ ...row, positive: 1 })));
  assert.equal(balanced.decision, null);
});

test('depth limit and insufficient support leave ambiguous groups for review', () => {
  assert.equal(trace(fit(rows, 1), [false, true]).decision, null);
  const singleton = { answers: [true, false], count: 1, positive: 1 };
  assert.equal(fit([singleton]).decision, null);
  assert.equal(fit([singleton, rows[3]]).decision, null);
});

test('unknown stops at a required question only', () => {
  const tree = fit(rows);
  for (const answers of [[], [true, 'no'], [null, true]]) {
    const result = trace(tree, answers);
    assert.equal(result.decision, null);
    assert.equal(result.leaf, null);
  }
  assert.equal(trace(tree, [null, false]).decision, false);
});

test('changing one label forces review without changing the previous tree', () => {
  const before = fit(rows);
  const changed = structuredClone(rows);
  changed[2].positive = 1;
  const result = trace(fit(changed), [false, true]);
  assert.equal(result.decision, null);
  assert.equal(result.leaf.count, 2);
  assert.equal(trace(before, [false, true]).decision, true);
});

test('rejects missing training answers, invalid counts and unsupported depth', () => {
  assert.throws(() => fit([{ ...rows[0], answers: [true, null] }]));
  assert.throws(() => fit([{ ...rows[0], positive: 3 }]));
  assert.throws(() => fit(rows, 3));
});

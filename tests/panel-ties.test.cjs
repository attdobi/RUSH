'use strict';
// The Run page counts a tied image as a miss, so a panel with ties can't look better than it is.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const source = readFileSync(join(__dirname, '../web/experiment.js'), 'utf8');
const scope = {};
runInNewContext(source.slice(source.indexOf('  function countTies'), source.indexOf('  const lastUpdate')), scope);

const near = (value, wanted) => assert.ok(Math.abs(value - wanted) < 1e-9, `${value} is not ${wanted}`);
const judge = { n: 100, per_class: { gen_ai: { support: 40 }, not_gen_ai: { support: 60 } } };
// 90 of 100 images decided: 38 of the 40 AI images with 36 found, 52 of the 60 photos with 3 flagged.
const decided = () => ({ n: 90, accuracy: 85 / 90, macro_f1: 0.9, per_class: {
  gen_ai: { recall: 36 / 38, fpr: 3 / 52, support: 38 }, not_gen_ai: { recall: 49 / 52, fpr: 2 / 38, support: 52 } } });
const score = { n: 100, correct: 85, undecided: 10, recall: 0.9, fpr: 0.05 };

test('a tie is a miss for its class and flags no other', () => {
  const run = { cycles: [{ k: 0, status: 'baseline', validation_panel: score, metrics: { test: { judge, system: decided() } } }] };
  scope.countTies(run);
  const panel = run.cycles[0].metrics.test.system;
  assert.deepEqual([panel.n, panel.n_decided, panel.n_abstained], [100, 90, 0]);
  near(panel.accuracy, 0.85);
  near(panel.per_class.gen_ai.recall, score.recall);
  near(panel.per_class.gen_ai.fpr, score.fpr);
  near(panel.macro_recall, (36 / 40 + 49 / 60) / 2);
  near(panel.per_class.gen_ai.f1, 72 / (36 + 3 + 40));
  assert.equal(run.cycles[0].metrics.test.judge, judge);
});

test('later steps keep the score of the policy in force', () => {
  const step = (k, status, panel) => ({ k, status, validation_panel: panel,
    metrics: { test: { judge, system: decided() }, test_candidate: { judge, system: decided() } } });
  const run = { cycles: [{ k: 0, status: 'baseline', validation_panel: score, metrics: { test: { judge, system: decided() } } },
    step(1, 'skipped', { ...score, correct: 80 }), step(2, 'accepted', { ...score, correct: 88 }), step(3, 'skipped', score)] };
  scope.countTies(run);
  assert.deepEqual(run.cycles.map((c) => c.metrics.test.system.accuracy), [0.85, 0.85, 0.88, 0.88]);
  assert.equal(run.cycles[1].metrics.test_candidate.system.accuracy, 0.8);
});

test('records without that score, or without ties, stay as they are', () => {
  const old = { cycles: [{ k: 0, metrics: { test: { judge, system: decided() } } }] };
  const full = { cycles: [{ k: 0, validation_panel: { ...score, n: 90 }, metrics: { test: { judge, system: decided() } } }] };
  for (const run of [old, full]) {
    const before = JSON.stringify(run);
    scope.countTies(run);
    assert.equal(JSON.stringify(run), before);
  }
  scope.countTies({});
  scope.countTies(null);
});

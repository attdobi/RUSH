const {test} = require('node:test');
const assert = require('node:assert/strict');
const {bucket, summarize} = require('../scripts/build_training_impact.cjs');
const report = require('../web/training-impact.json');

test('use unrounded difficulty with left-inclusive boundaries', () => {
  assert.deepEqual([0, 24.9999, 25, 49.9999, 50, 100].map(bucket), [0, 0, 1, 1, 2, 2]);
  for (const score of [null, -1, 101, NaN]) assert.throws(() => bucket(score), /difficulty/);
});

function fixture() {
  const models = ['judge-a', 'judge-b', 'judge-c'];
  const study = {experiment_id: 'synthetic', run_number: 15, area: 'MNIST_Digits', status: 'completed',
    train_batch: 40, models, steps: [], passes: []};
  const trace = {schema: 1, demo: 'mnist', run: 15, experiment_id: 'synthetic', images: []};
  const votes = (labels, confidence = 1) => models.map((model, i) => ({model, label: labels[i], confidence}));
  for (let iteration = 1; iteration <= 5; iteration++) {
    const run_id = 'draft-' + iteration, text = 'example-rule-' + iteration;
    const first = {run_id, attempt: 1, text, fixed: 1, newly_wrong: 1, baseline: [{model: 'panel', correct: 39}],
      rows: [{model: 'panel', correct: 39, fixed: 1, lost: 1}]};
    study.steps.push({iteration, anchors: {images: 2}, screens: [first]});
    study.passes.push({run_id, iteration, role: 'Training with draft 1', images: 40, errors: 0});
    for (let i = 1; i <= 40; i++) {
      const confidence = {3: .5, 4: .50001, 5: .00001, 6: 0}[i];
      trace.images.push({id: trace.images.length + 1, iteration, gold: '1', shown: [1, 3].includes(i),
        thumb: 'private-data', before: votes(i === 1 ? '123' : '111', confidence),
        attempts: [{attempt: 2, rule: 'ignored', after: votes('222')},
          {attempt: 1, rule: text, after: votes(i === 2 ? '123' : '111')}]});
    }
  }
  return {study, trace};
}

test('count each image once and count panel ties as incorrect in both directions', () => {
  const {study, trace} = fixture();
  const d = summarize('mnist', trace, study);
  assert.equal(d.at25, 5);
  assert.equal(d.at50, 5);
  assert.deepEqual(d.steps[0].bins, [
    {n: 36, shown: 0, correct: 36, fixed: 0, lost: 1},
    {n: 2, shown: 1, correct: 2, fixed: 0, lost: 0},
    {n: 2, shown: 1, correct: 1, fixed: 1, lost: 0}
  ]);
  assert.deepEqual(d.all[2], {n: 10, shown: 5, correct: 5, fixed: 5, lost: 0});
  assert.doesNotMatch(JSON.stringify(d), /private|judge-|example-rule|synthetic|thumb/);
});

test('refuse mixed runs, broken pairs, missing confidence and divergent screen counts', () => {
  for (const change of [
    d => d.study.run_number++, d => d.trace.experiment_id = 'other',
    d => d.trace.images[0].id++, d => d.trace.images[2].iteration++,
    d => d.trace.images[0].before[0].confidence = null, d => d.trace.images[0].attempts.pop(),
    d => d.trace.images[1].attempts[1].rule = 'other',
    d => d.trace.images[0].attempts[1].after[0].model = 'judge-b',
    d => d.study.passes[0].images--, d => d.study.steps[1].screens[0].fixed++,
    d => d.study.steps[2].screens[0].newly_wrong--, d => d.study.steps[3].anchors.images++
  ]) {
    const data = fixture();
    change(data);
    assert.throws(() => summarize('mnist', data.trace, data.study));
  }
});

test('published aggregates reconcile with every public first screen without private inputs', () => {
  assert.equal(report.schema, 'rush.training-impact/1');
  assert.deepEqual(Object.keys(report).sort(), ['genai', 'mnist', 'schema']);
  for (const [demo, study] of [['genai', require('../web/cold-expanded.json')],
    ['mnist', require('../web/digit-expanded.json')]]) {
    const d = report[demo];
    assert.deepEqual(Object.keys(d).sort(), ['all', 'at25', 'at50', 'coverage', 'run', 'steps']);
    assert.equal(d.run, study.run_number);
    assert.equal(d.steps.length, 5);
    assert.equal(d.all.length, 3);
    const sum = (rows, key) => rows.reduce((total, row) => total + row[key], 0);
    for (const [idx, step] of d.steps.entries()) {
      assert.deepEqual(Object.keys(step).sort(), ['bins', 'iteration']);
      assert.equal(step.iteration, idx + 1);
      assert.equal(step.bins.length, 3);
      const recorded = study.steps[idx], first = recorded.screens[0];
      assert.equal(first.attempt, 1);
      assert.equal(sum(step.bins, 'n'), study.train_batch);
      assert.equal(sum(step.bins, 'shown'), recorded.anchors.images);
      assert.equal(sum(step.bins, 'correct'), first.baseline.find(r => r.model === 'panel').correct);
      assert.equal(sum(step.bins, 'fixed'), first.fixed);
      assert.equal(sum(step.bins, 'lost'), first.newly_wrong);
    }
    for (const group of [...d.all, ...d.steps.flatMap(step => step.bins)]) {
      assert.deepEqual(Object.keys(group).sort(), ['correct', 'fixed', 'lost', 'n', 'shown']);
      assert.ok(Object.values(group).every(v => Number.isSafeInteger(v) && v >= 0));
      assert.ok(group.shown <= group.n && group.fixed <= group.n - group.correct && group.lost <= group.correct);
    }
    for (const [index, group] of d.all.entries()) {
      for (const k of Object.keys(group)) assert.equal(group[k], sum(d.steps.map(s => s.bins[index]), k));
    }
  }
});

test('evidence counts match the training mistakes and attachments', () => {
  for (const d of [report.genai,report.mnist]) {
    const c=d.coverage;
    assert.equal(c.misses,d.all.reduce((n,b)=>n+b.n-b.correct,0));
    assert.ok(c.shownErrors<=c.misses && c.unanimous<=c.misses && c.lowest20<=c.misses);
  }
  assert.deepEqual(report.genai.coverage,{misses:7, unanimous:4, lowest20:3, shownErrors:7});
  assert.deepEqual(report.mnist.coverage,{misses:5, unanimous:1, lowest20:3, shownErrors:5});
});

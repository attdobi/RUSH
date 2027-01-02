'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const scoped = require('./scope.cjs');

const web = (name) => join(__dirname, '../web', name);
const study = (name) => require(web(`${name}.json`));
const list = study('study-runs');
const row = (area, number) => list.runs.find((r) => r.area === area && r.run_number === number);

function spend(shown = {}) {
  const window = { rushRunPicker: shown };
  for (const file of ['spend.js', 'study-format.js']) runInNewContext(readFileSync(web(file), 'utf8'), { window, Intl });
  return window.rushSpend;
}

test('every run after the archived ones is listed once', () => {
  const numbers = (area) => list.runs.filter((r) => r.area === area).map((r) => r.run_number);
  assert.deepEqual(numbers('Generative_AI'), [21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 8]);
  assert.deepEqual(list.rehearsals.Generative_AI, [7, 9, 10]);
  assert.deepEqual(numbers('MNIST_Digits'), [15, 14]);
});

test('the list repeats the published scores, sizes and costs', () => {
  const brief = study('brief-study');
  const published = [...study('kg-schedules').runs, study('kg-growth'), ...study('focused-batches').arms,
    brief.growth, brief.labels_growth, study('cold-start'), study('cold-wide'), study('cold-expanded'),
    study('digit-start'), study('digit-expanded')];
  for (const run of published) {
    const shown = row(run.area || 'Generative_AI', run.run_number);
    const panel = run.start.find((r) => r.model === 'panel');
    assert.equal(shown.experiment_id, run.experiment_id);
    assert.equal(shown.panel.correct, panel.correct);
    if (shown.area === 'Generative_AI') {
      assert.equal(shown.panel.recall, panel.caught / 100);
      assert.equal(shown.panel.fpr, panel.false_alarms / 100);
    }
    assert.equal(shown.steps, run.steps.length);
    assert.equal(shown.kept, run.steps.filter((s) => s.kept).length);
    assert.equal(shown.train_batch, run.train_batch);
    assert.ok(Math.abs(shown.spend.total_usd - run.cost_usd) < 1e-4, `run ${run.run_number} cost`);
    const drafter = shown.spend.rows.filter((r) => r.role === 'drafter').reduce((sum, r) => sum + r.cost_usd, 0);
    assert.ok(Math.abs(drafter - run.drafter_cost_usd) < 1e-4, `run ${run.run_number} drafter`);
  }
});

test('each run total is fully split by agent and model', () => {
  for (const run of [...list.runs, ...list.trees.flatMap((t) => t.runs)]) {
    const sum = run.spend.rows.reduce((total, r) => total + r.cost_usd, 0);
    assert.ok(Math.abs(sum + run.spend.unattributed_usd - run.spend.total_usd) < 1e-4, run.experiment_id);
    assert.ok(run.spend.rows.every((r) => r.role && r.model_id && Number.isInteger(r.step)));
  }
});

test('tree studies are listed once each, with the runs that spent', () => {
  const ids = list.trees.flatMap((t) => t.runs.map((r) => r.experiment_id));
  assert.equal(new Set(ids).size, ids.length);
  const [published] = study('tree-study').studies;
  for (const run of published.runs) assert.ok(ids.includes(run.experiment_id) && ids.includes(run.direct_id));
  const roles = new Set(list.trees.flatMap((t) => t.runs.flatMap((r) => r.spend.rows.map((row) => row.role))));
  assert.deepEqual([...roles].sort(), ['drafter', 'router']);
});

test('the list holds no image, folder or answer', () => {
  const text = JSON.stringify(list);
  assert.doesNotMatch(text, /golden|\/Users|\/home|\.png|\.jpg|rationale|reason/);
});

test('spending adds up by agent, then by model', () => {
  const block = { total_usd: 1, unattributed_usd: 0.1, rows: [
    { step: 1, role: 'drafter', model_id: 'a/writer', calls: 1, input_tokens: 10, output_tokens: 5, cost_usd: 0.4 },
    { step: 0, role: 'judge', model_id: 'b/small', calls: 2, input_tokens: 1000, output_tokens: 0, cost_usd: 0.1 },
    { step: 0, role: 'judge', model_id: 'b/large', calls: 2, input_tokens: 1000, output_tokens: 0, cost_usd: 0.2 },
    { step: 1, role: 'judge', model_id: 'b/large', calls: 1, input_tokens: 500, output_tokens: 0, cost_usd: 0.2 }] };
  const ui = spend();
  const sums = ui.summarize([block]);
  assert.deepEqual([...sums.roles].map((r) => r.role), ['judge', 'drafter']);
  assert.deepEqual([...sums.roles[0].models].map((m) => [m.id, Number(m.cost.toFixed(2)), m.calls]), [['b/large', 0.4, 3], ['b/small', 0.1, 2]]);
  const html = ui.html(block);
  assert.match(html, /Judges<\/b><span>\$0\.50 · 50%/);
  assert.match(html, /\$0\.10 has no record of which model spent it/);
  assert.match(html, /Spending by step/);
  assert.equal(ui.html({ total_usd: 0, unattributed_usd: 0, rows: [] }), '');
  assert.equal(ui.money(0.0001, 0.02), '<$0.001');
});

test('a Decisions model is told apart from the same model as a judge', () => {
  const html = spend({ modelName: () => 'Luna' }).html({ total_usd: 2, rows: [
    { step: 0, role: 'router', model_id: 'decisions/luna', calls: 1, cost_usd: 1 },
    { step: 0, role: 'router', model_id: 'openai/luna-low', calls: 1, cost_usd: 1 }] });
  assert.match(html, />Luna · Decisions API</);
  assert.match(html, />Luna</);
});

test('names and models are escaped', () => {
  const html = spend({ modelName: () => '<img src=x>' }).html({ total_usd: 1, rows: [
    { step: 0, role: '<b>', model_id: 'x', calls: 1, cost_usd: 1 }] });
  assert.doesNotMatch(html, /<img|<b><\/b>/);
});

test('a run in progress or cut short does not read as finished', async () => {
  const host = { hidden: true, innerHTML: '', querySelectorAll: () => [], addEventListener() {} };
  let ready;
  const run = (n, status) => ({ experiment_id: `exp-20261222T18000${n}-abcdef`, run_number: 90 + n, area: 'Generative_AI', started_at: '2026-12-22T00:00:00Z', status, cycles_done: 3, k_max: 5, batch_n: 40, base_version: 'v0.0' });
  const tree = (n, status) => ({ experiment_id: `texp-20261222T18000${n}-abcdef`, run_number: 90 + n, kind: 'decision_tree', area: 'Generative_AI', started_at: '2026-12-22T00:00:00Z', status, cycles_done: 3, k_max: 5, batch_n: 40 });
  const answers = { '/api/experiments': [run(1, 'running'), run(2, 'stopped'), run(3, 'completed')], '/api/tree-experiments': [tree(4, 'open'), tree(5, 'stopped_budget'), tree(6, 'completed')] };
  const window = { rushActiveDemo: () => ({ id: 'genai', policyGraph: { area: 'Generative_AI' } }), ...scoped(), rushAreaQuery: (area) => `area=${area}`,
    rushApiGetJson: async (path) => ({ experiments: Object.entries(answers).find(([at]) => path.startsWith(at))?.[1] || [] }),
    rushApiOnReady: (start) => { ready = start; }, rushSpend: spend(), rushStudies: Promise.resolve(null) };
  const document = { currentScript: { src: 'https://site.test/study-runs.js?v=1' }, getElementById: () => host, querySelectorAll: () => [] };
  runInNewContext(readFileSync(web('study-runs.js'), 'utf8'), { window, document, URL, fetch: async () => ({ ok: true, json: async () => ({ ...list, runs: [], trees: [] }) }) });
  await window.rushStudyRuns;
  await ready();
  const rows = host.innerHTML.split('<details').slice(1);
  assert.deepEqual(rows.map((html) => /Still running|Stopped after/.exec(html)?.[0] || ''), ['Still running', 'Stopped after', '', 'Still running', 'Stopped after', '']);
  rows.filter((html) => /Still running/.test(html)).forEach((html) => assert.doesNotMatch(html, /Kept no/));
});

test('the tree readings of a final test belong to their study', async () => {
  const host = { hidden: true, innerHTML: '', querySelectorAll: () => [], addEventListener() {} };
  let ready;
  const walk = 'texp-20261223T071500-abcdef', lone = 'texp-20261223T071600-abcdef';
  const study = { study_id: 'study-20261223T070000-abcdef', title: 'A study', status: 'completed', started_at: '2026-12-23T07:00:00Z', steps: [
    { area: 'Generative_AI', kind: 'final', status: 'completed', cost_usd: 2, records: [{ kind: 'final', id: 'final-1' }], reads: [walk] }] };
  const more = (study_id, about) => ({ ...study, study_id, ...about, steps: [{ ...study.steps[0], cost_usd: 0, records: [{ kind: 'final', id: `final-of-${study_id}` }], reads: [] }] });
  const format = {};
  runInNewContext(readFileSync(web('study-format.js'), 'utf8'), { window: format, Intl });
  const local = 'local/qwen4-35b-a3b', [ours, apart] = ['study-20261228T070000-abcdef', 'study-20261228T080000-abcdef'], others = [more(ours, { learner: local, experiment: 'one method' }), more(apart, { learner: local })];
  const window = { ...format, rushActiveDemo: () => ({ id: 'genai', policyGraph: { area: 'Generative_AI' } }), ...scoped(), rushAreaQuery: (area) => `area=${area}`,
    rushApiGetJson: async (path) => ({ experiments: path.startsWith('/api/tree-experiments') ? [walk, lone].map((id) => ({ experiment_id: id, area: 'Generative_AI', started_at: '2026-12-23T07:15:00Z', status: 'completed', k_max: 0, cost_usd_total: 0.5 })) : [] }),
    rushApiOnReady: (run) => { ready = run; }, rushSpend: spend(), rushStudies: Promise.resolve({ records: [study, ...others], studies: [] }) };
  const document = { currentScript: { src: 'https://site.test/study-runs.js?v=1' }, getElementById: () => host, querySelectorAll: () => [] };
  runInNewContext(readFileSync(web('study-runs.js'), 'utf8'), { window, document, URL, fetch: async () => ({ ok: true, json: async () => ({ ...list, runs: [], trees: [] }) }) });
  await window.rushStudyRuns;
  await ready();
  assert.match(host.innerHTML, /4 runs, \$2\.50 in total/);
  assert.doesNotMatch(host.innerHTML, new RegExp(walk));
  // A model of our own is a side test, unless its study belongs to the one method for every model.
  const nameOf = (id) => new RegExp(`data-run="${id}"[^]*?run-row-name"><b>([^<]+)<`).exec(host.innerHTML)[1];
  assert.deepEqual([study.study_id, ours, apart].map(nameOf), ['Study', 'Study', 'Side test']);
});

test('the run pickers say where runs without a full record are', async () => {
  const note = { hidden: true, innerHTML: '' };
  const host = { hidden: true, innerHTML: '', querySelectorAll: () => [], addEventListener() {} };
  let ready;
  const window = {
    ...scoped('?archive=1'), rushActiveDemo: () => ({ id: 'genai', policyGraph: { area: 'Generative_AI' } }),
    rushApiGetJson: async () => ({ experiments: [{ experiment_id: row('Generative_AI', 21).experiment_id, run_number: 21, area: 'Generative_AI', started_at: '2026-12-22T00:00:00Z' }] }),
    rushApiOnReady: (run) => { ready = run; }, rushSpend: spend(), rushStudies: Promise.resolve(null)
  };
  const document = { currentScript: { src: 'https://site.test/study-runs.js?v=1' }, getElementById: () => host, querySelectorAll: () => [note] };
  runInNewContext(readFileSync(web('study-runs.js'), 'utf8'), { window, document, URL, fetch: async () => ({ ok: true, json: async () => list }) });
  await window.rushStudyRuns;
  await ready();
  assert.equal(note.hidden, false);
  assert.match(note.innerHTML, /^Runs 8 and 11 to 20 published totals only\. <a href="#allRuns">/);
  assert.doesNotMatch(host.innerHTML, /Spending since/);
});

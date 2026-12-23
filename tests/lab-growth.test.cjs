const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const scoped = require('./scope.cjs');
const source = file => readFileSync(join(__dirname, '..', 'web', file), 'utf8');

function lab(lookup) {
  const js = source('experiment.js');
  const host = {};
  const picker = {value: 'v5.3', options: []};
  const current = {area: 'Generative_AI', experiment_id: 'selected', run_number: 6, accepted: 0,
    base_version: 'v0.1', current_version: 'v0.1', cycles: [{k: 1, status: 'skipped'}]};
  const state = {current, list: [current, {experiment_id: 'earlier', accepted: 1, current_version: 'v5.3'}]};
  const calls = [];
  const scope = {activeArea: () => 'Generative_AI', $: id => id === '#policyGraphVersion' ? picker : host,
    window: {...scoped('?archive=1'), rushApiGetJson(path) { calls.push(path); return lookup(); }}, esc: String, state,
    runDate: () => null, runName: e => 'Run #' + e.run_number, runNameInline: e => 'run #' + e.run_number};
  scope.window.rushPolicyGraph = {versionName: v => 'Name of ' + v};
  runInNewContext(js.slice(js.indexOf('  const originCache ='), js.indexOf("  window.addEventListener('rush-policy-graph-changed'")), scope);
  return {host, picker, calls, update: scope.renderGraphOrigin};
}

test('graph provenance uses the accepted edit, separate from the selected run and version digits', async () => {
  const {host, picker, update, calls} = lab(async () => ({
    experiment_id: 'earlier', area: 'Generative_AI', run_number: 4, gate_mode: 'off',
    cycles: [{k: 1, status: 'skipped', new_version: 'v5.3'}, {k: 7, status: 'accepted', new_version: 'v5.3'}]
  }));
  await update();
  assert.match(host.innerHTML, /<b>Name of v5\.3<\/b>, kept in iteration 7 without a check\. The run began with rules from an AI draft\./);
  picker.value = 'v0.1';
  await update();
  assert.match(host.innerHTML, /^<span><b>Name of v0\.1<\/b>\.<\/span>$/);
  picker.value = 'v7.1';
  await update();
  assert.match(host.innerHTML, /^<span><b>Name of v7\.1<\/b>\.<\/span>$/);
  assert.deepEqual(calls, ['/api/experiments/earlier']);
});

test('a slow version lookup never relabels a new selection', async () => {
  let resolve;
  const {host, picker, update, calls} = lab(() => new Promise(done => { resolve = done; }));
  const earlier = update();
  picker.value = 'v0.1';
  const latest = update();
  resolve({experiment_id: 'earlier', area: 'Generative_AI', run_number: 4,
    cycles: [{k: 7, status: 'accepted', new_version: 'v5.3'}]});
  await Promise.all([earlier, latest]);
  assert.equal(calls.length, 1);
  assert.match(host.innerHTML, /Name of v0\.1/);
});

test('the tree summary counts split attempts, skipping empty cycles and the baseline', () => {
  const js = source('tree-view.js');
  const experiment = {cycles: [{k: 0, splits: [{status: 'accepted'}]}, {k: 1, splits: []},
    {k: 2, splits: [{status: 'accepted'}, {status: 'skipped'}]}, {k: 3, splits: [{status: 'rejected'}]}]};
  const scope = {state: {detail: {experiment}}, els: {runNote: {}}, plural: (n, name) => `${n} ${name}s`};
  const start = js.indexOf('    // Count split attempts');
  runInNewContext(`const experiment = state.detail.experiment;\n` + js.slice(start, js.indexOf('    const version = current()', start)), scope);
  assert.match(scope.els.runNote.textContent, /1 of 3 questions kept/);
});

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const scoped = require('./scope.cjs');
const RushRateAxes = require('../web/rate-axes.js');
const source = readFileSync(join(__dirname, '..', 'web/kg-growth.js'), 'utf8');

const scores = (caught, false_alarms) => [
  'panel', 'openai/gpt-6-luna-low', 'google/gemini-3.1-flash-lite', 'anthropic/claude-haiku-5-5-low'
].map(model => ({model, caught, false_alarms, unanswered: 0}));

function fixture() {
  const start = scores(70, 3);
  const steps = Array.from({length: 5}, (_, i) => ({
    iteration: i + 1, attempts: 1, kept: false, rows: [], version: 'v0.1', cost_usd: .2,
    rules: ['Check <edge> ' + (i + 1)], anchors: {errors: 3, correct: 4}, feedback_steps: i,
    candidate_nodes: 18, candidate_edges: 31, reason: 'No gain in training.',
    training: {fixed: 1, newly_wrong: 1, passed: false}
  }));
  Object.assign(steps[1], {
    training: {attempt: 2, fixed: 2, newly_wrong: 0, passed: true},
    initial_baseline: start, first_reading: scores(74, 3), baseline: scores(71, 3), rows: scores(73, 3),
    initial_fixed: 7, initial_wrong: 3, fixed: 2, newly_wrong: 0, rechecked: 10, attempts: 2,
    screens: [{attempt: 1, rule: 'Bad <cue>', fixed: 1, newly_wrong: 2, passed: false, nodes: 17, edges: 30},
      {attempt: 2, rule: 'Check <edge> 2', fixed: 2, newly_wrong: 0, passed: true, nodes: 18, edges: 31}],
    reason: 'The gain failed the sign test.'
  });
  Object.assign(steps[3], {training: null, rules: [], candidate_nodes: null, candidate_edges: null,
    invalid_attempts: 1, reason: 'Draft failed structural checks.'});
  return {schema: 'rush.kg-growth/1', area: 'Generative_AI', summary: 'No edits <kept>.',
    run_number: 14, experiment_id: 'exp-local', train_batch: 16, cost_usd: 1.2, drafter_cost_usd: .5,
    start, final: start, steps, final_version: 'v0.1',
    start_nodes: 17, final_nodes: 17, start_edges: 30, final_edges: 30,
    passes: [{iteration: 0, role: 'Start', images: 200, cost_usd: .2, run_id: 'r-1<bad>', raw: 'private'}]};
}

function replay(d) {
  const end = scores(73, 2);
  d.replay = {summary: 'Two applied.', cost_usd: .8, passes: d.passes,
    steps: d.steps.map(s => ({iteration: s.iteration, applied: s.iteration <= 2,
      rule: 'Replay <' + s.iteration + '>', nodes: 18, edges: 31, rows: s.iteration === 1 ? scores(72, 2) : end})),
    checks: [0, 1, 2].map(i => ({start: scores(70 + i, 3), final: end, fixed: 5, newly_wrong: 1 + i}))};
  return d;
}

class Mock {
  events = {};
  dataset = {};
  addEventListener(type, cb) { this.events[type] = cb; }
  setAttribute(key, value) { this[key] = value; }
  scrollIntoView() { this.jumps = (this.jumps || 0) + 1; }
}

function branch(mode) {
  const root = new Mock(), form = new Mock(), detail = {}, error = {}, limits = {}, outside = {};
  const controls = Array.from({length: 5}, (_, i) => Object.assign(new Mock(), {dataset: {step: String(i + 1)}}));
  const charts = ['caught', 'false_alarms'].map(rate =>
    Object.assign(new Mock(), {clientWidth: 288, dataset: {rate}}));
  root.querySelectorAll = s => s === '[data-step]' ? controls : charts;
  root.querySelector = s => ({
    [`.${mode}-detail`]: detail, '.growth-scale form': form, '[data-mode]': limits, '.growth-outside': outside
  })[s] || controls.find(el => s === `.${mode}-pick[data-step="${el.dataset.step}"]`);
  form.elements = Object.fromEntries(['caughtmin', 'caughtmax', 'false_alarmsmin', 'false_alarmsmax'].map(k => [k, {value: ''}]));
  form.querySelector = () => error;
  return {root, controls, charts, detail, form, limits, error, outside};
}

async function show(data, opts = {}) {
  const host = new Mock(), window = new Mock(), above = new Mock(), growth = branch('growth'), alt = branch('replay');
  const views = [], requests = [], mounted = [], links = [];
  window.dispatchEvent = e => window.events[e.type]?.();
  window.location = {hash: opts.hash || '#findings'};
  Object.assign(window, scoped('?archive=1'));
  window.rushActiveDemo = () => ({id: opts.demo || 'genai'});
  window.rushShowView = name => views.push(name);
  above.dataset.ready = opts.delayed ? 'false' : 'true';
  above.after = el => mounted.push(el);
  host.querySelector = s => s === '[data-branch="growth"]' ? growth.root : alt.root;
  const document = {
    currentScript: {src: 'https://example.org/web/kg-growth.js?v=test'},
    getElementById: id => id === 'rule-study' ? !opts.missing && above : opts.existing,
    createElement: tag => tag === 'section' ? host : new Mock(),
    querySelector: s => s === '#findingsContent .section-head' ? {append: link => links.push(link)} : null
  };
  const fetch = async (url, init) => {
    requests.push([url, init.mode]);
    return {ok: !opts.offline, json: () => data};
  };
  runInNewContext(source, {window, document, URL, fetch, Event, RushRateAxes});
  await new Promise(done => setImmediate(done));
  return {host, window, above, views, requests, mounted, links, alt, ...growth};
}

function points(chart) {
  return chart.innerHTML.match(/<polyline class="growth-retained"[^>]+points="([^"]+)"/)[1]
    .split(' ').map(s => s.split(',').map(Number));
}

test('a declined proposal never moves the retained line or creates a new final score', async () => {
  const {host, detail, charts, requests, mounted, links} = await show(fixture());
  assert.deepEqual(requests, [['https://example.org/web/kg-growth.json?v=test', 'same-origin']]);
  assert.deepEqual(mounted.map(n => n.id), ['kg-growth']);
  assert.equal(links[0].href, '#kg-growth');
  assert.match(host.innerHTML, /kg-growth\.json\?v=test" download/);
  assert.match(host.innerHTML, /0 of 5 edits kept/);
  assert.match(host.innerHTML, /without a second reading/);
  assert.match(host.innerHTML, /Steps 1, 3, 4, 5 · No proposal score/);
  assert.match(host.innerHTML, /70% → 70%/);
  assert.match(host.innerHTML, /3% → 3%/);
  assert.match(host.innerHTML, /17 → 17 nodes/);
  assert.match(host.innerHTML, /r-1&lt;bad&gt;/);
  assert.match(host.innerHTML, /Claude Haiku 5\.5/);
  assert.doesNotMatch(host.innerHTML, /<bad>|private|undefined|NaN|growth-replay/);
  for (const chart of charts) {
    assert.equal(points(chart).length, 6);
    assert.equal(new Set(points(chart).map(([, y]) => y)).size, 1);
    assert.equal(chart.innerHTML.match(/class="growth-proposal"/g).length, 1);
  }
  assert.match(detail.innerHTML, /70% → 74%/);
  assert.match(detail.innerHTML, /71% → 73%/);
  assert.match(detail.innerHTML, /original image groups/);
  assert.match(detail.innerHTML, /2 attempts · 1 retry/);
  assert.match(detail.innerHTML, /17 → 18 nodes/);
  assert.match(detail.innerHTML, /Bad &lt;cue&gt;/);
});

test('a kept policy moves the line only once and only by the first full reading', async () => {
  const d = fixture();
  d.steps[1].kept = true;
  for (const s of d.steps.slice(1)) s.version = 'v14.2';
  Object.assign(d, {final: scores(74, 3), final_version: 'v14.2', final_nodes: 18, final_edges: 31});
  const {host, root, controls, charts, detail} = await show(d);
  assert.match(host.innerHTML, /1 of 5 edits kept/);
  assert.match(host.innerHTML, /70% → 74%/);
  const ys = points(charts[0]).map(([, y]) => y);
  assert.equal(ys[0], ys[1]);
  assert.ok(ys[1] > ys[2]);
  assert.equal(new Set(ys.slice(2)).size, 1);
  root.events.click({target: {closest: () => controls[2]}});
  assert.match(detail.innerHTML, /18 → 18 nodes/);
  assert.equal(controls[2]['aria-pressed'], 'true');
  charts[1].events.keydown({key: 'Enter', target: controls[3], preventDefault() {}});
  assert.match(detail.innerHTML, /No training score/);
  assert.match(detail.innerHTML, /1 failed structural checks/);
  assert.doesNotMatch(detail.innerHTML, /null|NaN|undefined/);
});

test('direct link waits for the previous report, even if this one loads first', async () => {
  const {window, host, above, views} = await show(fixture(), {hash: '#kg-growth', delayed: true});
  assert.deepEqual(views, []);
  above.dataset.ready = 'true';
  window.events['rush:rule-study-ready']();
  assert.deepEqual(views, ['benchmarks']);
  assert.equal(host.jumps, 1);
  window.location.hash = '#rule-study';
  window.events.hashchange();
  assert.equal(host.jumps, 1);
  window.location.hash = '#kg-growth';
  window.events.hashchange();
  assert.equal(host.jumps, 2);
  assert.equal((await show(fixture(), {hash: '#kg-growth'})).host.jumps, 1);
});

test('axis limits are independent and reset restores the original coordinates', async () => {
  const {charts, form, limits, error, outside} = await show(fixture());
  const [recall, fpr] = charts.map(c => c.innerHTML);
  const apply = () => form.events.submit({preventDefault() {}});
  form.elements.caughtmin.value = '71';
  apply();
  assert.match(error.textContent, /both limits/);
  form.elements.caughtmax.value = '80';
  apply();
  assert.notEqual(charts[0].innerHTML, recall);
  assert.equal(charts[1].innerHTML, fpr);
  assert.match(outside.textContent, /outside/);
  assert.equal(limits.textContent, 'Manual');
  form.events.reset();
  assert.equal(charts[0].innerHTML, recall);
  assert.equal(limits.textContent, 'Auto');
});

test('replay keeps separate charts, decisions, skips, repeated checks and costs', async () => {
  const {host, charts, detail, alt} = await show(replay(fixture()));
  assert.match(host.innerHTML, /What if we kept the proposed rules/);
  assert.match(host.innerHTML, /Steps 3, 4, 5 · Skipped in the replay/);
  assert.match(host.innerHTML, /\$0\.8000/);
  assert.match(host.innerHTML, /72% → 73%/);
  assert.equal(new Set(points(charts[0]).map(([, y]) => y)).size, 1);
  assert.equal(new Set(points(alt.charts[0]).map(([, y]) => y)).size, 3);
  assert.doesNotMatch(alt.charts[0].innerHTML, /growth-proposal/);
  assert.match(alt.detail.innerHTML, /Skipped in replay/);
  assert.match(alt.detail.innerHTML, /overlapped an earlier change/);
  alt.root.events.click({target: {closest: () => alt.controls[3]}});
  assert.match(alt.detail.innerHTML, /No draft passed structural checks/);
  assert.doesNotMatch(alt.detail.innerHTML, /overlapped/);
  alt.root.events.click({target: {closest: () => alt.controls[1]}});
  assert.match(alt.detail.innerHTML, /Applied in replay/);
  assert.match(alt.detail.innerHTML, /Replay &lt;2&gt;/);
  assert.match(detail.innerHTML, /Step 2 · Declined/);
});

test('skip other datasets and duplicate mounts, and do not invent missing scores', async () => {
  for (const opts of [{demo: 'mnist'}, {missing: true}, {existing: true}]) {
    assert.deepEqual((await show(fixture(), opts)).requests, []);
  }
  for (const invalidate of [
    d => { d.steps[0].kept = true; },
    d => { d.steps[1].initial_baseline = []; },
    d => { d.final = scores(74, 3); },
    d => { d.steps.splice(3, 1); }
  ]) {
    const data = fixture();
    invalidate(data);
    assert.match((await show(data)).host.innerHTML, /unavailable/);
  }
  assert.match((await show(fixture(), {offline: true})).host.innerHTML, /unavailable/);
});

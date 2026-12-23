const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const RushRateAxes = require('../web/rate-axes.js');
const source = readFileSync(join(__dirname, '..', 'web/focused-batches.js'), 'utf8');

const scores = (caught, false_alarms) => [
  'panel', 'openai/gpt-6-luna-low', 'google/gemini-3.1-flash-lite', 'anthropic/claude-haiku-5-5-low'
].map(model => ({model, caught, false_alarms}));

function fixture() {
  const arms = ['mixed', 'focused'].map((kind, j) => {
    const start = scores(70, 3);
    const steps = Array.from({length: 5}, (_, i) => {
      const training = {attempt: 1, rule: kind + ' rule <' + (i + 1) + '>', fixed: 2, newly_wrong: 0,
        passed: i === 1, nodes: 18, edges: 31};
      return {iteration: i + 1, attempts: 1, invalid_attempts: 0, version: 'v0.1', cost_usd: .1,
        prior_misses: 2, recurring: i === 0 ? 1 : 2, target_errors: 1, target_fixed: 1,
        topic: j ? 'Hair <test>' : null, match_note: j ? 'Controls <test>' : null, matched_controls: j ? 3 : null,
        anchors: {panel_errors: 3, minority_errors: 2, correct: 5}, training, screens: [training],
        kept: false, rows: [], reason: 'Training gate stopped the edit.'};
    });
    Object.assign(steps[1], {initial_baseline: start, first_reading: scores(74, 2), baseline: scores(71, 3),
      rows: scores(73, 3), initial_fixed: 8, initial_wrong: 3, fixed: 2, newly_wrong: 0,
      rechecked: 11, reason: 'The gain failed the sign test.'});
    Object.assign(steps[3], {screens: [], training: null, target_fixed: null, invalid_attempts: 1,
      reason: 'Draft failed structural checks.'});
    return {kind, start, steps, final: start, final_version: 'v0.1', train_batch: 16,
      start_nodes: 17, start_edges: 30, final_nodes: 17, final_edges: 30, cost_usd: .8, drafter_cost_usd: .3,
      experiment_id: 'run-' + j, run_number: 15 + j,
      passes: [{iteration: 0, run_id: 'pass-<' + j + '>', role: 'Starting policy', cost_usd: .3, images: 200, raw: 'private-sentinel'}]};
  });
  return {schema: 'rush.focused-batches/1', area: 'Generative_AI', summary: 'No gain <yet>.', cost_usd: 1.6, arms};
}

class Mock {
  events = {};
  dataset = {};
  get hash() { return this.href; }
  addEventListener(type, cb) { this.events[type] = cb; }
  setAttribute(key, value) { this[key] = value; }
  scrollIntoView() { this.jumps = (this.jumps || 0) + 1; }
}

async function show(data, opts = {}) {
  const host = new Mock(), window = new Mock(), above = new Mock(), form = new Mock(), detail = {};
  const views = [], requests = [], mounted = [], links = [], limits = {}, outside = {}, error = {};
  const controls = Array.from({length: 5}, (_, i) => Object.assign(new Mock(), {dataset: {step: String(i + 1)}}));
  const charts = ['caught', 'false_alarms'].map(rate => Object.assign(new Mock(), {clientWidth: 288, dataset: {rate}}));
  window.location = {hash: opts.hash || '#findings'};
  window.rushActiveDemo = () => ({id: opts.demo || 'genai'});
  window.rushShowView = view => views.push(view);
  above.dataset.ready = opts.delayed ? 'false' : 'true';
  above.after = el => mounted.push(el);
  host.querySelectorAll = s => s === '[data-step]' ? controls : charts;
  host.querySelector = s => ({
    '.fb-detail': detail, '.fb-scale form': form, '[data-mode]': limits, '.fb-outside': outside
  })[s] || controls.find(el => s === `.fb-pick[data-step="${el.dataset.step}"]`);
  form.elements = Object.fromEntries(['caughtmin', 'caughtmax', 'false_alarmsmin', 'false_alarmsmax'].map(k => [k, {value: ''}]));
  form.querySelector = () => error;
  const document = {
    currentScript: {src: 'https://example.org/web/focused-batches.js?v=test'},
    getElementById: id => id === 'kg-growth' ? !opts.missing && above : opts.existing,
    createElement: tag => tag === 'section' ? host : new Mock(),
    querySelector: s => s === '#findingsContent .section-head' ? {append: link => links.push(link)} : null
  };
  const fetch = async (url, init) => {
    requests.push([url, init.mode]);
    return {ok: !opts.offline, json: () => data};
  };
  runInNewContext(source, {window, document, URL, fetch, RushRateAxes});
  await new Promise(done => setImmediate(done));
  return {host, window, above, views, requests, mounted, links, controls, charts, detail, form, limits, outside, error};
}

function lines(svg) {
  return Array.from(svg.innerHTML.matchAll(/<polyline class="fb-line[^>]+points="([^"]+)"/g),
    ([, points]) => points.split(' ').map(point => Number(point.split(',')[1])));
}

test('both unchanged policies keep their own first score without plotting rejected drafts', async () => {
  const {host, detail, charts, requests, mounted, links} = await show(fixture());
  assert.deepEqual(requests, [['https://example.org/web/focused-batches.json?v=test', 'same-origin']]);
  assert.deepEqual(mounted.map(n => n.id), ['focused-batches']);
  assert.equal(links[0].href, '#focused-batches');
  assert.match(host.innerHTML, /focused-batches\.json\?v=test" download/);
  assert.match(host.innerHTML, /\$1\.6000 estimated/);
  assert.match(host.innerHTML, /Step 1, mixed \+2, focused \+2/);
  assert.match(host.innerHTML, /Step 4, mixed no score, focused no score/);
  assert.match(host.innerHTML, /pass-&lt;0&gt;/);
  assert.match(host.innerHTML, /pass-&lt;1&gt;/);
  assert.match(host.innerHTML, /Claude Haiku 5\.5/);
  assert.doesNotMatch(host.innerHTML, /<yet>|private-sentinel|undefined|NaN/);
  for (const chart of charts) {
    const ys = lines(chart);
    assert.equal(ys.length, 2);
    assert.equal(ys[0].length, 6);
    assert.equal(new Set(ys.flat()).size, 1);
    assert.equal(chart.innerHTML.match(/<circle class="fb-0"/g).length, 6);
    assert.equal(chart.innerHTML.match(/<path class="fb-1"/g).length, 6);
  }
  assert.match(detail.innerHTML, /70% → 74%/);
  assert.match(detail.innerHTML, /71% → 73%/);
  assert.match(detail.innerHTML, /original image groups/);
  assert.match(detail.innerHTML, /2 training misses/);
  assert.match(detail.innerHTML, /1 of those 2 still wrong/);
  assert.match(detail.innerHTML, /3 panel errors/);
  assert.match(detail.innerHTML, /3 matched/);
  assert.match(detail.innerHTML, /Controls &lt;test&gt;/);
});

test('a kept edit changes only its own chart line, using first scores and carrying forward', async () => {
  const d = fixture(), a = d.arms[1];
  a.steps[1].kept = true;
  for (const s of a.steps.slice(1)) s.version = 'v16.2';
  Object.assign(a, {final: scores(74, 2), final_version: 'v16.2', final_nodes: 18, final_edges: 31});
  const {host, detail, charts, controls} = await show(d);
  assert.match(host.innerHTML, /1 kept/);
  assert.match(detail.innerHTML, /Kept/);
  const [mixed, focused] = lines(charts[0]);
  assert.equal(new Set(mixed).size, 1);
  assert.equal(focused[1], focused[0]);
  assert.ok(focused[1] > focused[2]);
  assert.equal(new Set(focused.slice(2)).size, 1);
  host.events.click({target: {closest: () => controls[0]}});
  assert.match(detail.innerHTML, /mixed rule &lt;1&gt;/);
  assert.match(detail.innerHTML, /focused rule &lt;1&gt;/);
  assert.equal(controls[0]['aria-pressed'], 'true');
  charts[1].events.keydown({key: 'Enter', target: controls[3], preventDefault() {}});
  assert.match(detail.innerHTML, /failed structural checks/);
  assert.doesNotMatch(detail.innerHTML, /fixed by|null|NaN|undefined/);
});

test('wait for the preceding study on a direct visit, respect later navigation', async () => {
  const {window, host, above, views} = await show(fixture(), {hash: '#focused-batches', delayed: true});
  assert.deepEqual(views, []);
  above.dataset.ready = 'true';
  window.events['rush:kg-growth-ready']();
  assert.deepEqual(views, ['benchmarks']);
  assert.equal(host.jumps, 1);
  window.location.hash = '#kg-growth';
  window.events.hashchange();
  assert.equal(host.jumps, 1);
  assert.equal((await show(fixture(), {hash: '#focused-batches'})).host.jumps, 1);
});

test('axis limits are independent and reset restores both series', async () => {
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

test('skip other datasets and duplicate mounts, stop on mismatched histories or absent scores', async () => {
  for (const opts of [{demo: 'mnist'}, {missing: true}, {existing: true}]) {
    assert.deepEqual((await show(fixture(), opts)).requests, []);
  }
  for (const invalidate of [
    d => { d.arms.reverse(); },
    d => { d.arms[1].steps[0].kept = true; },
    d => { d.arms[0].steps[1].prior_misses = 0; },
    d => { d.arms[1].steps[1].initial_baseline = []; },
    d => { d.arms[1].final = scores(74, 3); },
    d => { d.arms[0].steps.pop(); }
  ]) {
    const data = fixture();
    invalidate(data);
    assert.match((await show(data)).host.innerHTML, /unavailable/);
  }
  assert.match((await show(fixture(), {offline: true})).host.innerHTML, /unavailable/);
});

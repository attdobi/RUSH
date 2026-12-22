const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const read = name => readFileSync(join(__dirname, '..', 'web', name), 'utf8');

class Element {
  events = {};
  dataset = {};
  hidden = true;
  addEventListener(name, listener) { this.events[name] = listener; }
  setAttribute(name, value) { this[name] = value; }
}

async function load({demo = 'genai', alter = () => {}} = {}) {
  const host = new Element(), button = new Element(), picker = new Element(), summary = new Element();
  const steps = new Element(), record = new Element();
  const items = Array.from({length: 5}, (_, i) => Object.assign(new Element(), {dataset: {iteration: String(i + 1)}}));
  steps.querySelectorAll = () => items;
  host.querySelector = selector => ({'#draftStudy': picker, '#draftSummary': summary,
    '#draftSteps': steps, '#draftRecord': record})[selector];
  const requests = [];
  const window = {rushActiveDemo: () => ({id: demo})};
  const document = {
    getElementById: id => id === 'lab-drafter' ? host : null,
    querySelector: selector => selector.includes('drafter') ? button : null,
    currentScript: {src: 'https://example.org/web/drafter.js?v=test'}
  };
  const fetch = async (url, opts) => {
    const filename = new URL(url).pathname.split('/').pop();
    requests.push([url, opts.mode]);
    const data = JSON.parse(read(filename));
    alter(data, filename);
    return {ok: true, json: async () => data};
  };
  runInNewContext(read('drafter.js'), {window, document, fetch, URL});
  assert.equal(requests.length, 0);
  await window.rushDrafter?.show();
  return {host, button, picker, items, summary, record, requests, window};
}

test('GenAI drafter distinguishes attempted rules, validation and the unchanged policy', async () => {
  const {host, button, picker, items, summary, record, requests, window} = await load();
  assert.equal(button.hidden, false);
  assert.equal(host.dataset.ready, 'true');
  assert.equal(picker.value, '16');
  assert.match(host.innerHTML, /Metrics alone/);
  assert.match(host.innerHTML, /training_role/);
  assert.match(summary.innerHTML, /Reached validation<\/dt><dd>3/);
  assert.match(summary.innerHTML, /Kept<\/dt><dd>0/);
  assert.match(record.innerHTML, /Waxy skin/);
  assert.match(record.innerHTML, /76% → 74%/);
  assert.match(record.innerHTML, /1% → 1%/);
  items[2].events.click();
  assert.equal(items[2]['aria-pressed'], 'true');
  assert.match(record.innerHTML, /Rigid edges and grids/);
  assert.match(record.innerHTML, /Stopped in training/);
  assert.match(record.innerHTML, /Draft 1 · New rule/);
  assert.match(record.innerHTML, /Draft 2 · Edit/);
  assert.doesNotMatch(record.innerHTML, /After rechecks|undefined|NaN/);
  picker.value = '14';
  picker.events.change();
  assert.match(record.innerHTML, /1 draft failed/);
  assert.match(record.innerHTML, /Waxy skin/);
  items[1].events.click();
  assert.match(record.innerHTML, /74% → 73%/);
  picker.value = '15';
  picker.events.change();
  items[2].events.click();
  assert.match(record.innerHTML, /Luna/);
  await window.rushDrafter.show();
  assert.deepEqual(requests, ['drafter', 'kg-growth', 'focused-batches'].map(name =>
    ['https://example.org/web/' + name + '.json?v=test', 'same-origin']));
});

test('MNIST does not request or advertise GenAI writer evidence', async () => {
  const {button, requests, window} = await load({demo: 'mnist'});
  assert.equal(button.hidden, true);
  assert.equal(window.rushDrafter, undefined);
  assert.equal(requests.length, 0);
});

test('the lab escapes all template and study text and ignores unreviewed fields', async () => {
  const {host, record} = await load({alter(d, file) {
    if (file === 'drafter.json') d.original = '<test>';
    if (file === 'focused-batches.json') {
      const step = d.arms.find(a => a.kind === 'focused').steps[0];
      step.screens[0].rule = '<rule>';
      step.anchors.raw = 'private-sentinel';
    }
  }});
  assert.match(host.innerHTML, /&lt;test&gt;/);
  assert.match(record.innerHTML, /&lt;rule&gt;/);
  assert.doesNotMatch(host.innerHTML + record.innerHTML, /private-sentinel|<test>|<rule>/);
});

test('reject mismatched datasets, incomplete panel rows or mismatched run numbers', async () => {
  for (const change of [d => {d.area = 'MNIST_Digits';}, d => {d.arms[0].run_number = 12;},
    d => {d.arms[1].steps[0].baseline[0].caught = null;}]) {
    const {host} = await load({alter: (d, file) => { if (file === 'focused-batches.json') change(d); }});
    assert.match(host.innerHTML, /unavailable/);
    assert.equal(host.dataset.ready, undefined);
  }
});

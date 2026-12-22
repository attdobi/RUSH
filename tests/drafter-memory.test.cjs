const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const read = name => readFileSync(join(__dirname, '..', 'web', name), 'utf8');
const run = JSON.parse(read('cold-start.json'));
const src = 'https://example.org/web/drafter-memory.js?v=unit';

function setup(demo = 'genai') {
  const data = JSON.parse(read('drafter-memory.json'));
  const select = value => ({value, addEventListener(name, fn) { this[name] = fn; }});
  const step = select('0'), judge = select('panel'), view = {};
  const host = {
    dataset: {}, setAttribute(name, value) { this[name] = value; },
    querySelector(id) {
      return {'#draftMemoryStep': step, '#draftMemoryJudge': judge, '#draftMemoryResult': view}[id];
    }
  };
  const window = {rushActiveDemo: () => ({id: demo})};
  const calls = [];
  runInNewContext(read('drafter-memory.js'), {
    window, URL, document: {currentScript: {src}, createElement: () => host},
    fetch: async (url, options) => {
      calls.push([url, options.mode]);
      return {ok: true, json: async () => data};
    }
  });
  const mount = (study = run) => window.rushDrafterMemory?.({append: el => assert.equal(el, host)}, study);
  return {data, mount, host, calls, step, judge, view};
}

test('only run 19 in GenAI loads the paired training replay', async () => {
  const digits = setup('mnist');
  await digits.mount();
  assert.deepEqual(digits.calls, []);
  const {mount, host, calls, view, data} = setup();
  await mount({run_number: 18});
  assert.deepEqual(calls, []);
  await mount();
  await mount();
  assert.deepEqual(calls, [[src.replace('.js?', '.json?'), 'same-origin']]);
  assert.equal(host.dataset.ready, 'true');
  assert.match(host.innerHTML, /Training only/);
  assert.match(host.innerHTML, /No rule was adopted/);
  assert.match(host.innerHTML, /download>Download pilot results/);
  assert.ok(host.innerHTML.includes('$' + data.cost_usd.toFixed(4)));
  assert.equal(view.innerHTML.match(/63\/64 correct/g)?.length, 3);
  assert.match(view.innerHTML, /1 fixed · 1 newly wrong/);
});

test('each judge and step exposes its paired counts, escaped wording and instructions', async () => {
  const {mount, step, judge, data, view} = setup();
  data.steps[0].reinforcement += ' <unsafe>';
  data.steps[0].control.text += ' <rule>';
  await mount();
  for (const r of data.totals.comparison) {
    judge.value = r.model;
    judge.change();
    assert.ok(view.innerHTML.includes(`${r.fixed} fixed · ${r.lost} newly wrong`));
  }
  for (const s of data.steps) {
    step.value = String(s.iteration);
    step.change();
    assert.match(view.innerHTML, /\/16 correct · Recall .* · FPR/);
    assert.match(view.innerHTML, /Exact extra instructions/);
    assert.ok(view.innerHTML.includes(s.control.run_id) && view.innerHTML.includes(s.memory.run_id));
    if (s.iteration === 2) {
      assert.match(view.innerHTML, /&lt;unsafe&gt;/);
      assert.match(view.innerHTML, /&lt;rule&gt;/);
    }
  }
});

test('unscored proposals still display their costs and never contribute to paired totals', async () => {
  const {mount, data, view, step} = setup();
  for (const s of data.steps) {
    s.memory = {order: s.memory.order, valid: false, rows: null, cost_usd: 0.08};
    s.comparison = null;
  }
  data.totals = {n: 0};
  await mount();
  assert.match(view.innerHTML, /No batches had two scored drafts/);
  step.value = '2';
  step.change();
  assert.match(view.innerHTML, /excluded from both sides/);
  assert.match(view.innerHTML, /Failed format checks/);
  assert.match(view.innerHTML, /Expanded feedback · \$0\.0800/);
  assert.doesNotMatch(view.innerHTML, /newly wrong/);
});

test('wrong sources, unverified prompts and mismatched sample counts cannot show results', async () => {
  for (const alter of [d => d.plan = 'unknown', d => d.promoted = true,
    d => d.steps[0].writer_prompt_verified = false, d => d.totals.n = 48,
    d => d.steps[1].comparison[0].common = 10]) {
    const {data, mount, host} = setup();
    alter(data);
    await mount();
    assert.match(host.innerHTML, /unavailable/);
    assert.equal(host.dataset.ready, undefined);
  }
});

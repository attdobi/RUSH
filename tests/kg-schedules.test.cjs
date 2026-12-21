const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');

const source = readFileSync(join(__dirname, '..', 'web/kg-schedules.js'), 'utf8');
const rows = (caught, false_alarms, unanswered = 0) => [
  {model: 'panel', caught, false_alarms, unanswered},
  {model: 'openai/gpt-6-luna-low', caught: 41, false_alarms: 3, unanswered: 0},
  {model: 'google/gemini-3.1-flash-lite', caught: 76, false_alarms: 11, unanswered: 0},
  {model: 'anthropic/claude-haiku-5-5-low', caught: 80, false_alarms: 7, unanswered},
  {model: 'private-reader', justification: 'private-response'}
];
const step = (iteration, kept, readings) => ({
  iteration, kept, rows: readings, anchors: {errors: 5, correct: 3}, reason: 'Gate <check> & "reason"',
  rules: ['Example <script>'], cost_usd: 0.12, image_id: 'private-image'
});
const fixture = {
  schema: 'rush.kg-schedules/1', area: 'Generative_AI', takeaway: 'Result <example>',
  haiku: {run_ids: ['check-a', 'check-b'], cost_usd: 0.08, n: 240, unanswered: 0},
  runs: [
    {train_batch: 40, experiment_id: 'second', cost_usd: 1.2, start: rows(79, 2), final: rows(79, 2),
      steps: [step(1, false, []), step(2, false, rows(66, 20))]},
    {train_batch: 20, experiment_id: 'first', cost_usd: 2.1, start: rows(72, 3), final: rows(78, 4, 1),
      steps: [step(1, false, rows(57, 1)), step(2, true, rows(78, 4, 1)),
        step(3, false, rows(71, 7)), step(4, false, [])]}
  ]
};

async function render(data = fixture, {demo = 'genai', fallback = false, mounted = false, offline = false} = {}) {
  const cards = [], requests = [];
  const target = {after: el => cards.push(el)};
  const document = {
    currentScript: {src: 'https://example.org/web/kg-schedules.js' + (fallback ? '' : '?v=test')},
    getElementById: id => id === 'image-batching' ? (!fallback && target) : mounted,
    querySelector: selector => selector.includes('build-id') ? {content: 'build'} : fallback && target,
    createElement: () => ({setAttribute() {}})
  };
  const fetch = async (url, options) => {
    requests.push([url, options.mode]);
    return {ok: !offline, json: () => data};
  };
  runInNewContext(source, {window: {rushActiveDemo: () => ({id: demo})}, document, fetch, URL});
  await new Promise(resolve => setImmediate(resolve));
  return {cards, requests, html: cards[0]?.innerHTML};
}

test('GenAI shows both training schedules and an independent reliability check', async () => {
  const {cards, requests, html} = await render();
  assert.deepEqual(requests, [['https://example.org/web/kg-schedules.json?v=test', 'same-origin']]);
  assert.deepEqual(cards.map(c => c.id), ['kg-schedules']);
  assert.match(html, /kg-schedules\.json\?v=test" download/);
  assert.match(html, /4 batches of 20 training images[\s\S]*2 batches of 40 training images/);
  assert.match(html, /10 images per API request/);
  assert.match(html, /AI caught \/ 100<\/th>\s*<td>72<\/td><td>78<\/td>\s*<td><b class="kg-up">\+6/);
  assert.match(html, /False alarms \/ 100<\/th>\s*<td>3<\/td><td>4<\/td>\s*<td><b class="kg-down">\+1/);
  assert.equal((html.match(/Unanswered \/ 200/g) || []).length, 1);
  assert.match(html, /1 edit kept · \$2\.1000/);
  assert.match(html, /0 edits kept · \$1\.2000/);
  assert.match(html, /Separate check · Claude Haiku 5\.5 \(low\)[\s\S]*30 of 200 votes[\s\S]*0 missing votes out of 240/);
  for (const id of ['first', 'second', 'check-a', 'check-b']) assert.ok(html.includes('<code>' + id + '</code>'));
});

test('each step uses the last kept policy and separates unscored edits from zero catches', async () => {
  const {html} = await render();
  const steps = html.split('<details class="kg-step">').slice(1).map(s => s.split('</details>')[0]);
  assert.equal(steps.length, 6);
  assert.match(steps[0], /Step 1 · Declined[\s\S]*AI caught <b>72 → 57/);
  assert.match(steps[1], /Step 2 · Kept[\s\S]*AI caught <b>72 → 78/);
  assert.match(steps[2], /Step 3 · Declined[\s\S]*AI caught <b>78 → 71/);
  assert.match(steps[2], /Unanswered <b>1 → 0/);
  assert.match(steps[2], /GPT-6 Luna \(low\)[\s\S]*Gemini 3\.1 Flash-Lite[\s\S]*Claude Haiku 5\.5 \(low\)/);
  assert.match(steps[3], /Stopped at the training check/);
  assert.doesNotMatch(steps[3], /AI caught|kg-reader/);
  assert.match(steps[3], /5 challenging · 3 correct · \$0\.1200/);
  assert.match(html, /Gate &lt;check&gt; &amp; &quot;reason&quot;/);
  assert.match(html, /Example &lt;script&gt;/);
  assert.doesNotMatch(html, /<script>|<example>|private-|image_id|NaN|undefined|null/);
});

test('paired rechecks update the step comparison without rewriting the original reading', async () => {
  const data = structuredClone(fixture);
  const steps = data.runs[1].steps;
  steps[0].baseline = rows(75, 5);
  steps[0].baseline[1].caught = 42;
  steps[0].rechecked = 8;
  steps[1].baseline = [];
  steps[1].rechecked = 0;
  const {html} = await render(data);
  assert.match(html, /first full validation pass for each policy.*both columns use the same pass/);
  assert.match(html, /AI caught \/ 100<\/th>\s*<td>72<\/td><td>78/);
  const [first, second] = html.split('<details class="kg-step">').slice(1, 3);
  assert.match(first, /AI caught <b>75 → 57.*False alarms <b>5 → 1/);
  assert.match(first, /GPT-6 Luna .*AI caught <b>42 → 41/);
  assert.match(first, /rechecked 8 images under both policies/);
  assert.match(second, /AI caught <b>72 → 78/);
  assert.doesNotMatch(second, /rechecked/);
});

test('supports a single check ID, script-independent placement and a build marker', async () => {
  const {html, requests} = await render({...fixture, haiku: {run_id: 'check', n: 200, unanswered: 1}}, {fallback: true});
  assert.match(requests[0][0], /kg-schedules\.json\?v=build$/);
  assert.match(html, /1 missing vote out of 200/);
  assert.match(html, /<code>check<\/code>/);
});

test('MNIST and an existing card do not fetch this report', async () => {
  for (const mode of [{demo: 'mnist'}, {mounted: true}]) {
    const {cards, requests} = await render(fixture, mode);
    assert.deepEqual([cards, requests], [[], []]);
  }
});

test('wrong area, incomplete comparison and fetch failures show no invented measurements', async () => {
  for (const {html} of [
    await render({...fixture, area: 'MNIST_Digits'}),
    await render({...fixture, runs: fixture.runs.slice(1)}),
    await render(fixture, {offline: true})
  ]) {
    assert.match(html, /unavailable/);
    assert.doesNotMatch(html, /AI caught|votes|training images/);
  }
});

test('a first reading and recheck can point in opposite directions', async () => {
  const data = structuredClone(fixture);
  const first = data.runs[1].steps[0];
  Object.assign(first, {
    initial_baseline: rows(70, 3), first_reading: rows(76, 2),
    initial_fixed: 11, initial_wrong: 4, rechecked: 15,
    baseline: rows(74, 1), rows: rows(73, 1), fixed: 0, newly_wrong: 1,
    training: {fixed: 1, newly_wrong: 0}, feedback_steps: 1
  });
  const {html} = await render(data);
  assert.match(html, /First<\/th>\s*<td>70 → 76.*3 → 2[\s\S]*11 \/ 4/);
  assert.match(html, /Rechecked<\/th>\s*<td>74 → 73.*1 → 1[\s\S]*0 \/ 1/);
  assert.match(html, /feedback on 1 earlier edit\./);
  assert.match(html, /Training · 1 fixed/);
  assert.match(html, /regrouped/);
});

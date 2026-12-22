const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');

const source = readFileSync(join(__dirname, '..', 'web/apo-comparison.js'), 'utf8');
const model = 'anthropic/claude-haiku-5-5-low';
const fixture = {
  schema: 'rush.image-batching/1', area: 'Generative_AI', policy: 'v0.1', takeaway: 'Example <test>',
  n: 200, positives: 120, negatives: 80,
  passes: [10, 20, 20, 10].map((size, i) => ({
    size, run_id: 'example-' + i, repeat: i < 2 ? 1 : 2, seconds: 5, cost_usd: 0.03,
    rows: [
      {model, correct: 140 + i, caught: 72 + i, false_alarms: 8, unanswered: 4,
        requests: 200 / size, seconds: 4, cost_usd: 0.025, cached_tokens: 3000, write_tokens: null},
      {model: 'panel', correct: 142, caught: 71, false_alarms: 9, unanswered: 0}
    ]
  })),
  paired: [{repeat: 1, rows: [{model, fixed: 6, broken: 5, both_answered: 195}]}]
};

async function render(demo, data = fixture) {
  const requests = [], cards = [], results = {};
  let select;
  const document = {
    currentScript: {src: 'https://example.org/web/apo-comparison.js?v=test'},
    getElementById() {},
    querySelector: () => ({after: el => cards.unshift(el)}),
    createElement: () => ({
      setAttribute() {},
      querySelector: selector => selector === 'select'
        ? {addEventListener(name, fn) { select = value => fn({target: {value}}); }}
        : results
    })
  };
  const fetch = async url => {
    requests.push(url);
    // The grouping comparison must also work with the historical report offline.
    return {ok: url.endsWith('/image-batching.json?v=test'), json: () => data};
  };
  runInNewContext(source, {document, fetch, URL, window: {rushActiveDemo: () => ({id: demo})}});
  await new Promise(resolve => setImmediate(resolve));
  return {requests, cards, results, select};
}

test('GenAI compares like request sizes across both orders and exposes only aggregate evidence', async () => {
  const {cards, select, results} = await render('genai');
  assert.deepEqual(cards.map(c => c.id), ['image-batching', 'apo-comparison']);
  const html = cards[0].innerHTML;
  assert.match(html, /image-batching\.json\?v=test" download/);
  assert.match(html, /Round 1 · 10 then 20/);
  assert.match(html, /Round 2 · 20 then 10/);
  assert.match(html, /Claude Haiku 5\.5 \(low\)/);
  assert.match(html, /Majority vote/);
  assert.match(html, /Correct \/ 200<\/th><td>140<\/td><td>141/);
  assert.match(html, /AI caught<\/th><td>60%/);
  assert.match(html, /False alarms<\/th><td>10%/);
  assert.match(html, /Unanswered<\/th><td>4/);
  assert.match(html, /Requests<\/th><td>20<\/td><td>10/);
  assert.match(html, /6 corrected.*5 newly wrong.*195 answered/);
  assert.match(html, /\$0\.0250/);
  assert.match(html, /3,000<\/td><td>—/);
  assert.equal((html.match(/Run <code>example-/g) || []).length, 4);
  assert.doesNotMatch(html, /<test>|NaN|undefined|null|sample_id|image_id/);
  select('2');
  assert.match(results.innerHTML, /Correct \/ 200<\/th><td>143<\/td><td>142/);
  assert.doesNotMatch(results.innerHTML, /6 corrected|5 newly wrong/);
});

test('MNIST never requests the GenAI batching report', async () => {
  const {cards, requests} = await render('mnist');
  assert.deepEqual(cards.map(c => c.id), ['apo-comparison']);
  assert.ok(requests.every(url => !url.includes('image-batching')));
});

test('mismatched datasets are rejected and missing passes stay unknown', async () => {
  const other = await render('genai', {...fixture, area: 'MNIST_Digits'});
  assert.match(other.cards[0].innerHTML, /unavailable/);
  const partial = await render('genai', {...fixture, passes: fixture.passes.slice(0, 1), paired: []});
  assert.match(partial.cards[0].innerHTML, /Correct \/ 200<\/th><td>140<\/td><td>—/);
});

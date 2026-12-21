const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');

const source = readFileSync(join(__dirname, '..', 'web/repeatability.js'), 'utf8');
const score = (caught, false_alarms) => ({caught, false_alarms});
const pair = (fixed, newly_wrong) => ({
  before: score(70, 5), after: score(70 + fixed, 5 + newly_wrong), fixed, newly_wrong
});
const step = k => ({
  step: k, initial: pair(k === 2 ? 8 : 4, 4), regrouped: pair(0, 1),
  preserved: pair(2, 1), full: pair(1, 3), groups: 10
});
const draft = (run, k) => ({
  run, step: k, images: 8, errors: 3, correct: 5, sample_id: 'private-sample',
  text: {...score(70, 4), input_tokens: 11000, output_tokens: 3500, cost_usd: .16, uncached_usd: .18, new_draft_usd: .21, cached_tokens: 1200, written_tokens: 4000},
  visual: {...score(72, 5), input_tokens: 13000, output_tokens: 3000, cost_usd: .12, uncached_usd: run === 12 ? .20 : .11, new_draft_usd: .24, cached_tokens: 8800, written_tokens: 900}
});
const fixture = {
  schema: 'rush.repeatability/1', area: 'Generative_AI',
  takeaway: 'Read <notes> & "limits"', draft_summary: 'Drafts <img src=x>', control: {changed: [12, 13, 10]},
  original: {n: 6, images: 48, cost_usd: 1.44},
  rechecks: [step(3), step(2)], drafts: [draft(13, 2), draft(13, 1), ...[1, 2, 3, 4].map(k => draft(12, k))],
  cost_usd: 1.23, passes: [{id: 'synthetic-1', role: 'Control', cost_usd: .15},
    {id: 'synthetic-2<script>', role: 'Replay <test>', cost_usd: .33, raw_response: 'private-response'}]
};

async function render(data = fixture, options = {}) {
  const cards = [], requests = [];
  const target = {after: node => cards.push(node)};
  const document = {
    currentScript: {src: 'https://example.org/web/repeatability.js' + (options.meta ? '' : '?v=demo')},
    createElement: () => ({setAttribute() {}}),
    getElementById: id => id === 'kg-schedules' ? !options.missing && target : options.mounted,
    querySelector: () => ({content: 'page-version'})
  };
  const fetch = async (url, init) => {
    requests.push([url, init.mode]);
    return {ok: !options.offline, json: () => data};
  };
  runInNewContext(source, {window: {rushActiveDemo: () => ({id: options.demo || 'genai'})}, document, URL, fetch});
  await new Promise(resolve => setImmediate(resolve));
  return {cards, requests, html: cards[0]?.innerHTML};
}

test('GenAI compares four readings per step on a shared chart scale and keeps the control separate', async () => {
  const {html, requests, cards} = await render();
  assert.deepEqual(requests, [['https://example.org/web/repeatability.json?v=demo', 'same-origin']]);
  assert.deepEqual(cards.map(c => c.id), ['repeatability']);
  assert.match(html, /10–13 of 200 images/);
  assert.match(html, /12, 13 and 10 disagreements/);
  const steps = html.split('<article class="rp-step">').slice(1).map(s => s.split('</article>')[0]);
  assert.equal(steps.length, 2);
  assert.match(steps[0], /Step 2 · Physical continuity/);
  assert.match(steps[1], /Step 3 · Stylized/);
  for (const card of steps) {
    assert.equal((card.match(/class="rp-bar rp-fixed"/g) || []).length, 4);
    assert.equal((card.match(/class="rp-bar rp-errors"/g) || []).length, 4);
    assert.match(card, /Regrouped<\/th>\s*<td>70 → 70<\/td><td>5 → 6/);
    assert.match(card, /Original groups<\/th>\s*<td>70 → 72<\/td><td>5 → 6/);
    assert.match(card, /All 200<\/th>\s*<td>70 → 71<\/td><td>5 → 8/);
  }
  assert.match(steps[0], /width:100%[^>]*><\/i><\/span>\s*<b>8/);
  assert.match(steps[1], /width:50%[^>]*><\/i><\/span>\s*<b>4/);
  assert.doesNotMatch(steps[1], /width:100%/);
});

test('writer means weight all six pairs equally and preserve per-draft costs and token counts', async () => {
  const {html} = await render();
  assert.equal((html.match(/class="rp-pair"/g) || []).length, 6);
  assert.match(html, /GPT-6\.3 Astra \(medium\)/);
  assert.match(html, /48 images across six drafts/);
  assert.match(html, /\$1\.4400 total[\s\S]*\$0\.2400 per draft/);
  assert.match(html, /New draft, shared text<\/th>\s*<td>\$0\.2100<\/td><td>\$0\.2400/);
  assert.match(html, /1,887 tokens of shared instructions/);
  assert.match(html, /cache write rate/);
  assert.match(html, /Replay, with caching<\/th>\s*<td>\$0\.1600<\/td><td>\$0\.1200/);
  assert.match(html, /Cached input tokens<\/th>\s*<td>1,200<\/td><td>8,800/);
  assert.match(html, /New inputs, no cache<\/th>\s*<td>\$0\.1800<\/td><td>\$0\.1700/);
  assert.match(html, /\$0\.0100 less per draft/);
  assert.match(html, /70\.0<\/td><td>72\.0/);
  assert.match(html, /4\.0<\/td><td>5\.0/);
  assert.match(html, /Run 12 · Step 1 · 8 images[\s\S]*3 challenging examples and 5 correct examples/);
  assert.match(html, /11,000<\/td><td>13,000/);
  assert.match(html, /3,500<\/td><td>3,000/);
  assert.match(html, /Run 12 · Step 4[\s\S]*Run 13 · Step 1/);
  assert.match(html, /Tokens written to cache<\/th>\s*<td>4,000<\/td><td>900/);
  assert.match(html, /200 validation images once per draft/);
});

test('all-zero changes and a cost tie do not invent a difference', async () => {
  const data = structuredClone(fixture);
  data.control.changed = [0, 0, 0];
  for (const r of data.rechecks) for (const key of ['initial', 'regrouped', 'preserved', 'full']) r[key] = pair(0, 0);
  for (const d of data.drafts) d.visual.uncached_usd = d.text.uncached_usd;
  const {html} = await render(data);
  assert.match(html, /<b>0 of 200 images/);
  assert.match(html, /width:0%/);
  assert.match(html, /within \$0\.0001/);
  assert.doesNotMatch(html, /NaN|Infinity|(?:more|less) per draft/);
});

test('download, costs and IDs use public fields and escape provider-independent text', async () => {
  const {html, requests} = await render(fixture, {meta: true});
  assert.match(requests[0][0], /repeatability\.json\?v=page-version$/);
  assert.match(html, /repeatability\.json\?v=page-version" download/);
  assert.match(html, /Read &lt;notes&gt; &amp; &quot;limits&quot;/);
  assert.match(html, /Drafts &lt;img src=x&gt;/);
  assert.match(html, /Run IDs and estimated cost · \$1\.2300/);
  assert.match(html, /<code>synthetic-1<\/code>/);
  assert.match(html, /Replay &lt;test&gt; · \$0\.3300/);
  assert.match(html, /synthetic-2&lt;script&gt;/);
  assert.doesNotMatch(html, /<script>|<img|undefined|NaN|private-|raw_response|sample_id/);
});

test('missing or invalid paired measurements are never displayed as zero', async () => {
  for (const change of [
    d => {d.schema = 'other';}, d => {d.area = 'MNIST_Digits';},
    d => {d.drafts[1] = d.drafts[0];}, d => {d.rechecks.pop();},
    d => {d.drafts[0].text.uncached_usd = null;}, d => {d.drafts[0].visual.cached_tokens = -1;},
    d => {d.original.n = 0;}, d => {d.drafts[0].visual.cost_usd = null;}, d => {d.control.changed = [];},
    d => {d.rechecks[0].full.after.caught = 101;},
    d => {d.rechecks[0].initial.newly_wrong = '0"><script>';},
  ]) {
    const data = structuredClone(fixture);
    change(data);
    const {html} = await render(data);
    assert.match(html, /unavailable/);
    assert.doesNotMatch(html, /<script>|<table|rp-step|\$0\.0000/);
  }
  assert.match((await render(fixture, {offline: true})).html, /unavailable/);
});

test('MNIST, missing placement and duplicate mounts skip the fetch', async () => {
  for (const opts of [{demo: 'mnist'}, {missing: true}, {mounted: true}]) {
    const {cards, requests} = await render(fixture, opts);
    assert.deepEqual([cards, requests], [[], []]);
  }
});

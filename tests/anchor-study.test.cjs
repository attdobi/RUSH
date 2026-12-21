const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const source = readFileSync(join(__dirname, '..', 'web/anchor-study.js'), 'utf8');

const labels = {text:'Text only', focused:'Focused images', all:'All selected images'};
const alternatives = Object.keys(labels);
const draft = (key, i) => ({
  key, label: labels[key], images:[0,4,12][i], correct:[0,2,5][i], majority_errors:[0,1,3][i],
  cost_usd:.02 + i/1000, valid:true, issues:[], caught:67 + i, false_alarms:i, sample_id:'private-sample'
});
const fixture = () => {
  const first = alternatives.map(draft);
  const second = alternatives.map(draft);
  Object.assign(second[1], {valid:false, issues:['Duplicate key <a>'], caught:null, false_alarms:null});
  const arms = alternatives.map((key, i) => ({
    key, label:labels[key], valid:i === 1 ? 1 : 2, total:2,
    images_mean:first[i].images, cost_mean:.1 + i/10, caught:first[i].caught, false_alarms:first[i].false_alarms
  }));
  return {
    schema:'rush.anchor-study/1', area:'Generative_AI',
    summary:'Three <alternatives> & a "comparison"', detail:'Details <test>', cost_usd:1.12,
    arms:arms.reverse(), matched:1,
    rows:[{run:12, step:1, arms:first.reverse()}, {run:13, step:2, arms:second}],
    passes:[{id:'synthetic-1', role:'Control', cost_usd:.10, completed:600},
      {id:'synthetic-2<script>', role:'Run <test>', cost_usd:.01, completed:590, raw_response:'private-response'}]
  };
};

async function render(data = fixture(), options = {}) {
  const cards = [], requests = [];
  const anchor = {after: node => cards.push(node)};
  const document = {
    currentScript:{src:'https://example.org/web/anchor-study.js' + (options.meta ? '' : '?v=demo')},
    createElement:() => ({setAttribute() {}}),
    getElementById:id => id === 'repeatability' ? !options.missing && anchor : options.mounted,
    querySelector:() => ({content:'page-version'})
  };
  const fetch = async (url, init) => {
    requests.push([url, init.mode]);
    return {ok:!options.offline, json:() => data};
  };
  runInNewContext(source, {window:{rushActiveDemo:() => ({id:options.demo || 'genai'})}, document, URL, fetch});
  await new Promise(resolve => setImmediate(resolve));
  return {cards, requests, html:cards[0]?.innerHTML};
}

test('the GenAI comparison uses the same explicitly labeled zero-based scale for each rate across groups', async () => {
  const {cards, requests, html} = await render();
  assert.deepEqual(requests, [['https://example.org/web/anchor-study.json?v=demo', 'same-origin']]);
  assert.deepEqual(cards.map(c => c.id), ['anchor-study']);
  assert.match(html, /1 of 2 steps/);
  assert.match(html, /0–100%.*0–2%/);
  const charts = html.split('<article class="as-arm">').slice(1).map(s => s.split('</article>')[0]);
  assert.equal(charts.length, 3);
  for (const [i, key] of alternatives.entries()) {
    assert.ok(charts[i].includes(labels[key]));
    assert.ok(charts[i].includes('class="as-recall" style="width:' + (67 + i) + '%"'));
    assert.ok(charts[i].includes('class="as-fpr" style="width:' + (i * 50) + '%"'));
  }
  assert.match(charts[1], /4 images · \$0\.2000/);
  assert.match(charts[1], /1 of 2 passed structure checks/);
  assert.doesNotMatch(html, /NaN|undefined|null|private-|<script>/);
});

test('partial steps keep structure issues and recorded costs separate from the uncached view', async () => {
  const {html, requests} = await render(undefined, {meta:true});
  assert.match(requests[0][0], /anchor-study\.json\?v=page-version$/);
  assert.match(html, /anchor-study\.json\?v=page-version" download/);
  assert.match(html, /Run 12 · Step 1 · Included in rate averages/);
  assert.match(html, /Run 13 · Step 2 · Excluded from rate averages/);
  assert.match(html, /Focused images · \$0\.0210/);
  assert.match(html, /Failed structure checks/);
  assert.match(html, /Duplicate key &lt;a&gt;/);
  assert.match(html, /Three &lt;alternatives&gt; &amp; a &quot;comparison&quot;/);
  assert.match(html, /Details &lt;test&gt;/);
  assert.match(html, /Run IDs and total cost · \$1\.1200/);
  assert.match(html, /Run &lt;test&gt; · \$0\.0100/);
  assert.match(html, /590 votes · <code>synthetic-2&lt;script&gt;<\/code>/);
});

test('missing scores and no matched steps never produce zero-valued averages', async () => {
  const data = fixture();
  data.matched = 0;
  Object.assign(data.rows[0].arms[1], {caught:null, false_alarms:null});
  data.arms.forEach(a => Object.assign(a, {caught:null, false_alarms:null}));
  const {html} = await render(data);
  assert.match(html, /No step has scores/);
  assert.match(html, /No score recorded/);
  assert.match(html, /1 of 2 passed structure checks/);
  assert.doesNotMatch(html, /class="as-rate"|NaN|undefined|null/);
});

test('zero and sub-percent false positive rates keep a visible scale and exact labels', async () => {
  const data = fixture();
  for (const a of data.arms) a.false_alarms = 0;
  const zero = await render(data);
  assert.match(zero.html, /0–1%/);
  assert.equal((zero.html.match(/class="as-fpr" style="width:0%"/g) || []).length, 3);
  data.arms[0].false_alarms = .25;
  const small = await render(data);
  assert.match(small.html, /<strong>0\.25%<\/strong>/);
  assert.match(small.html, /class="as-fpr" style="width:25%"/);
});

test('wrong dataset, inconsistent counts, invalid scores and missing data fail closed', async () => {
  for (const breakIt of [
    d => d.area = 'MNIST_Digits', d => d.matched = 2, d => d.arms[0].valid = 1,
    d => d.arms[0].false_alarms = 101, d => d.arms[1].caught = null, d => d.rows[0].arms.pop(),
    d => d.rows[0].arms[1].key = 'all', d => d.cost_usd = -1, d => d.passes[0].completed = '600',
    d => Object.assign(d.rows[1].arms[1], {caught:88, false_alarms:5})
  ]) {
    const data = fixture();
    breakIt(data);
    const {html} = await render(data);
    assert.match(html, /unavailable/);
    assert.doesNotMatch(html, /as-arm|as-step|NaN|private-/);
  }
  assert.match((await render(undefined, {offline:true})).html, /unavailable/);
});

test('MNIST, duplicate mounts and missing targets avoid loading GenAI', async () => {
  for (const options of [{demo:'mnist'}, {mounted:true}, {missing:true}]) {
    const {cards, requests} = await render(undefined, options);
    assert.equal(cards.length + requests.length, 0);
  }
});

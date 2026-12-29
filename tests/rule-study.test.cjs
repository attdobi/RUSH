const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const RushRateAxes = require('../web/rate-axes.js');
const source = readFileSync(join(__dirname, '../web/rule-study.js'), 'utf8');

const fixture = () => {
  const keys = ['text', 'focused', 'all'];
  const score = (caught, alarms) => ({ caught, false_alarms: alarms });
  const controls = [score(70, 2), score(75, 1), score(68, 3)];
  const proposals = [[73, 2], [73, 2], [74, 3], [69, 0], [70, 1], [66, 4]];
  const rows = proposals.map(([caught, alarms], i) => ({
    run: i < 4 ? 12 : 13, step: i % 4 + 1,
    arms: keys.map((key, k) => ({
      key, valid: true, images: [0, 4, 12][k], attempts: 1, correct: [0, 2, 4][k],
      majority_errors: [0, 2, 4][k], cost_usd: (k + 1) / 10, summary: 'Rule <' + (i + 1) + '>',
      ...score(caught, alarms), fixed: 8 + caught - 70 - alarms + 2, newly_wrong: 8,
      repeat: { ...score(77, 3), fixed: 4, newly_wrong: 4 }, sample_id: 'private-image'
    })).reverse()
  }));
  return {
    schema: 'rush.rule-study/1', area: 'Generative_AI', matched: 6, summary: 'A & B', detail: 'Test <details>',
    arms: keys.map((key, i) => ({
      key, attempts: 6, total: 6, valid: 6, images_mean: [0, 4, 12][i], recorded_mean: (i + 1) / 10,
      ...score(70.8333333, 2)
    })).reverse(),
    controls, rows, control_changes: [10, 7, 13], cost_usd: 3.6,
    passes: [{ id: 'run-1<script>', role: 'control', completed: 600, cost_usd: 0, raw: 'private-record' }]
  };
};

class Mock {
  events = {};
  dataset = {};
  addEventListener(type, fn) { this.events[type] = fn; }
  setAttribute(attr, value) { this[attr] = value; }
  scrollIntoView() { this.jumped = true; }
}
async function show(data, opts = {}) {
  const requests = [], views = [], inserted = [], links = [];
  const chart = new Mock(), form = new Mock(), detail = {}, mode = {}, message = {}, outside = {};
  const picks = Array.from({ length: 6 }, (_, i) => {
    const el = new Mock();
    el.dataset.proposal = String(i + 1);
    return el;
  });
  chart.clientWidth = opts.width || 300;
  form.elements = Object.fromEntries(['xmin', 'xmax', 'ymin', 'ymax'].map(k => [k, { value: '' }]));
  form.querySelector = () => message;
  const host = new Mock();
  host.querySelector = sel => ({
    '.rs-chart': chart, '.rs-detail': detail, '.rs-scale form': form, '[data-mode]': mode, '.rs-outside': outside
  })[sel];
  host.querySelectorAll = () => picks;
  const window = Object.assign(new Mock(), {
    dispatchEvent(event) { assert.equal(event.type, 'rush:rule-study-ready'); },
    location: { hash: opts.hash || '#findings' }, rushShowView: id => views.push(id),
    rushActiveDemo: () => ({ id: opts.demo || 'genai' })
  });
  const anchor = { after: el => inserted.push(el) };
  const document = {
    currentScript: { src: 'https://example.org/ui/rule-study.js?v=test' },
    getElementById: id => id === 'rule-study' ? opts.mounted : !opts.missing && anchor,
    createElement: tag => tag === 'section' ? host : new Mock(),
    querySelector: selector => selector === '#findingsContent > .fx-direct' ? !opts.missing && anchor
      : selector === '#findingsContent .section-head' ? { append: link => links.push(link) } : null
  };
  const fetch = async (url, init) => {
    requests.push([url, init.mode]);
    return { ok: !opts.offline, json: () => data };
  };
  runInNewContext(source, { window, document, URL, Event, fetch, RushRateAxes });
  await new Promise(resolve => setImmediate(resolve));
  return { requests, views, inserted, links, window, host, chart, picks, detail, form, message, mode, outside };
}

test('independent first readings, ties, unmatched tradeoffs and writer costs', async () => {
  const { host, chart, requests, inserted, detail } = await show(fixture());
  assert.deepEqual(requests, [['https://example.org/ui/rule-study.json?v=test', 'same-origin']]);
  assert.deepEqual(inserted.map(el => el.id), ['rule-study']);
  assert.match(host.innerHTML, /rule-study\.json\?v=test" download/);
  assert.equal(host.innerHTML.match(/class="rs-arm"/g).length, 3);
  assert.equal(host.innerHTML.match(/class="rs-pick"/g).length, 6);
  assert.match(host.innerHTML, /Text only[\s\S]*\$0\.1000[\s\S]*Four images[\s\S]*\$0\.2000[\s\S]*All selected images[\s\S]*\$0\.3000/);
  assert.match(host.innerHTML, /1 · Recall gain of 3 points/);
  assert.match(host.innerHTML, /2 · Recall gain of 3 points/);
  assert.match(host.innerHTML, /5 · FPR drop of 1 point/);
  assert.doesNotMatch(host.innerHTML, /Recall gain of 4|FPR drop of 2|<script>|private-|undefined|NaN/);
  assert.match(host.innerHTML, /10, 7 and 13 of 200/);
  assert.match(chart.innerHTML, /rotate\(-90\)">Recall · higher is better<\/text>/);
  assert.match(chart.innerHTML, /class="rs-better"[^>]*>↖ better<\/text>/);
  assert.equal(chart.innerHTML.match(/role="button"/g).length, 6);
  const path = chart.innerHTML.match(/<polyline class="rs-order"[^>]* points="([^"]+)"/)[1].split(' ');
  assert.equal(path.length, 7);
  assert.equal(path[1], path[2], 'ties share a measurement even with displaced labels');
  const [start, , , most, , , least] = path.map(pair => +pair.split(',')[1]);
  assert.ok(most < start && start < least, 'more recall stands higher');
  assert.match(host.innerHTML, /dashed line follows proposal order/);
  const tags = [...chart.innerHTML.matchAll(/transform="translate\(([^)]*)\)" role=/g)].map(m => m[1]);
  assert.equal(new Set(tags).size, 7);
  assert.match(detail.innerHTML, /Rule &lt;1&gt;/);
});

test('the selected rule compares the first and repeat readings to different controls', async () => {
  const { host, chart, picks, detail } = await show(fixture(), { width: 620 });
  host.events.click({ target: { closest: () => picks[5] } });
  assert.match(detail.innerHTML, /Proposal 6 · Run 13, step 2/);
  assert.match(detail.innerHTML, /70 → 66.*75 → 77/);
  assert.match(detail.innerHTML, /2 → 4.*1 → 3/);
  assert.match(detail.innerHTML, /Errors fixed.*<td>2<\/td>.*<td>4<\/td>/);
  assert.match(detail.innerHTML, /New errors.*<td>8<\/td>.*<td>4<\/td>/);
  assert.equal(picks[5]['aria-pressed'], 'true');
  chart.events.keydown({ key: 'Enter', target: picks[2], preventDefault() {} });
  assert.equal(picks[5]['aria-pressed'], 'false');
  assert.match(detail.innerHTML, /Proposal 3/);
});

test('manual limits are independent, validate inputs, and reset to auto on both axes', async () => {
  const { form, chart, outside, message, mode } = await show(fixture());
  const original = chart.innerHTML;
  const submit = () => form.events.submit({ preventDefault() {} });
  form.elements.xmin.value = '1';
  submit();
  assert.match(message.textContent, /both limits/);
  assert.equal(chart.innerHTML, original);
  form.elements.xmax.value = '2';
  submit();
  assert.equal(mode.textContent, 'Manual');
  assert.match(outside.textContent, /^3 outside/);
  assert.equal(chart.innerHTML.match(/<polyline class="rs-order"[^>]* points="([^"]+)"/)[1].split(' ').length, 7);
  assert.match(chart.innerHTML, /clip-path="url\(#rs-plot-clip\)"/);
  form.elements.ymin.value = '72';
  form.elements.ymax.value = '80';
  submit();
  assert.match(outside.textContent, /^5 outside/);
  form.events.reset();
  assert.equal(mode.textContent, 'Auto');
  assert.equal(chart.innerHTML, original);
});

test('only the direct link switches view, on load and subsequent hash navigation', async () => {
  const { host, links, window, views } = await show(fixture());
  assert.equal(host.dataset.ready, 'true');
  assert.equal(links[0].href, '#rule-study');
  assert.deepEqual(views, []);
  for (const hash of ['#loop', '#lab', '#rule-study', '#findings']) {
    window.location.hash = hash;
    window.events.hashchange();
  }
  assert.deepEqual(views, ['benchmarks']);
  assert.equal(host.jumped, true);
  assert.deepEqual((await show(fixture(), { hash: '#rule-study' })).views, ['benchmarks']);
});

test('skip MNIST and duplicate mounts, and never fabricate missing scores', async () => {
  for (const opts of [{ demo: 'mnist' }, { missing: true }, { mounted: true }]) {
    assert.deepEqual((await show(fixture(), opts)).requests, []);
  }
  for (const mutate of [
    d => { d.rows[0].arms[1].repeat.fixed = null; },
    d => { d.controls.pop(); },
    d => { d.rows.pop(); },
    d => { d.rows[3].arms[0].false_alarms = null; }
  ]) {
    const d = fixture();
    mutate(d);
    assert.match((await show(d)).host.innerHTML, /unavailable/);
  }
  assert.match((await show(fixture(), { offline: true })).host.innerHTML, /unavailable/);
});

test('all four attached images are accounted for, including split votes with a correct majority', async () => {
  const data = fixture();
  data.rows[0].arms[1].majority_errors = 1;
  data.rows[1].arms[1].majority_errors = 0;
  const { host, detail, picks } = await show(data);
  assert.match(detail.innerHTML, /4 images · 1 majority error · 1 split vote with a correct majority · 2 marked correct/);
  host.events.click({ target: { closest: () => picks[1] } });
  assert.match(detail.innerHTML, /4 images · 0 majority errors · 2 split votes with a correct majority · 2 marked correct/);
  host.events.click({ target: { closest: () => picks[2] } });
  assert.match(detail.innerHTML, /4 images · 2 majority errors · 2 marked correct/);
  data.rows[2].arms[1].majority_errors = 3;
  assert.match((await show(data)).host.innerHTML, /unavailable/);
});

test('the eight-image follow-up matches by batch and stays outside first-study rankings and means', async () => {
  const data = fixture();
  const original = await show(data);
  assert.doesNotMatch(original.host.innerHTML, /rs-scaled/);
  data.scaled = [5, 4].map(i => ({
    ...data.rows[i].arms[1], run: 13, step: data.rows[i].step, key: 'scaled',
    summary: 'Independent <draft> ' + i, images: 8, majority_errors: i,
    cost_usd: i === 4 ? .29 : .15, caught: 99, false_alarms: 0, fixed: 31, newly_wrong: 0,
    repeat: { caught: 97, false_alarms: 1, fixed: 24, newly_wrong: 2 }
  }));
  const result = await show(data);
  const before = html => html.split('<section class="rs-scaled"')[0].split('<details><summary>Review the 18 drafts')[0].trim();
  assert.equal(before(result.host.innerHTML), before(original.host.innerHTML));
  assert.equal(result.chart.innerHTML, original.chart.innerHTML);
  const followUp = result.host.innerHTML.split('<section class="rs-scaled"')[1].split('</section>')[0];
  assert.match(followUp, /Exploratory follow-up/);
  assert.match(followUp, /Run 13 · Step 1[\s\S]*Independent &lt;draft&gt; 4/);
  assert.match(followUp, /Majority errors.*<td>2<\/td><td>4<\/td>/);
  assert.match(followUp, /Split, correct majority.*<td>0<\/td><td>2<\/td>/);
  assert.match(followUp, /First catches.*<td>70<\/td><td>99<\/td>/);
  assert.match(followUp, /Repeat catches.*<td>77<\/td><td>97<\/td>/);
  assert.match(followUp, /Repeat false alarms.*<td>3<\/td><td>1<\/td>/);
  assert.match(followUp, /\$0\.0900 more[\s\S]*\$0\.0500 less/);
  delete data.scaled[1].repeat;
  const partial = await show(data);
  assert.match(partial.host.innerHTML, /eight-image follow-up is incomplete/);
  assert.equal(partial.chart.innerHTML, original.chart.innerHTML);
});

test('the cards for the table of runs leave the heads of the studies’ own tables alone', () => {
  const css = readFileSync(join(__dirname, '../web/results.css'), 'utf8');
  const hiding = [...css.matchAll(/([^{}]+)\{[^{}]*clip-path:inset\(50%\)[^{}]*\}/g)].map(m => m[1].trim()).filter(rule => /thead/.test(rule));
  assert.equal(hiding.length, 1);
  assert.match(hiding[0], /#benchmarks \.benchmarks-table/);
  assert.doesNotMatch(hiding[0], /#benchmarks\)|#benchmarks table/);
});

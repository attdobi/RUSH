// The baseline runs in the Run history: every model out of the box (web/baseline-runs.json) and how the page shows them.
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const web = (name) => readFileSync(join(__dirname, '..', 'web', name), 'utf8');
const { kindOf, nearestMarker } = require('../web/baseline-runs.js');
const data = JSON.parse(web('baseline-runs.json'));
const DEMOS = { MNIST_Digits: 'mnist', Generative_AI: 'genai' }, areas = Object.keys(DEMOS);

async function drawn(area, scope = {}, { answer = { ok: true, json: async () => data }, width = 340, parts: named = {} } = {}) {
  const plain = { addEventListener() {}, querySelectorAll: () => [], contains: () => false };
  const parts = { '.base-plot': { ...plain, clientWidth: width, innerHTML: '' }, '.base-picked': { ...plain, innerHTML: '' } };
  const host = { hidden: true, innerHTML: '', querySelector: (name) => parts[name] };
  const window = { rushActiveDemo: () => ({ id: DEMOS[area], policyGraph: { area } }), setTimeout: (run) => run(), addEventListener() {}, location: { hash: '' }, ...scope };
  const document = { getElementById: (id) => named[id] || host, currentScript: { src: 'http://localhost/web/baseline-runs.js?v=1' }, createElement: () => ({}), activeElement: null };
  const page = { window, document, URL, fetch: async (url) => { assert.equal(String(url), 'http://localhost/web/baseline-runs.json?v=1'); return answer; } };
  runInNewContext(web('study-format.js'), page);
  runInNewContext(web('baseline-runs.js'), page);
  await new Promise(setImmediate);
  return { host, chart: parts['.base-plot'].innerHTML, picked: parts['.base-picked'].innerHTML, rows: await window.rushBaselineRuns };
}
const text = (html) => html.replace(/<[^>]+>/g, '').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');

test('the page shows the baseline prompt word for word, and the label, the confidence score and the reason that come back', async () => {
  for (const area of areas) {
    const { host } = await drawn(area), page = text(host.innerHTML), { instruction, question, picture } = data.areas[area];
    assert.equal(host.hidden, false);
    for (const words of [instruction, question, `"label": "${picture.label}"`, `"conf_score": ${picture.conf_score}`, `"reasoning": "${picture.reasoning}"`, 'at most 25 tokens']) assert.ok(page.includes(words), words);
  }
});

test('the chart of the AI photos says why it is no ranking of companies, and every prompt says what comes first', async () => {
  for (const area of areas) {
    const { host } = await drawn(area), page = text(host.innerHTML), { caution } = data.areas[area];
    assert.equal(host.innerHTML.split('class="ui-caution"').length - 1, caution ? 1 : 0, area);
    // Where no fair ranking is possible, the page names no best model.
    assert.equal(page.includes('The best: '), !caution, area);
    if (caution) for (const words of ['They found between 18 and 190 of the 200 AI pictures and flagged between 1 and 128 of the 200 real photos.', `${caution.text} ${caution.act}`]) assert.ok(page.includes(words), words);
    assert.ok(page.includes('The image comes before the question. The order is the same for every model.'));
  }
});

test('every model has one point in the chart and one run in the list, in both datasets', async () => {
  for (const area of areas) {
    const { host, chart } = await drawn(area), { runs } = data.areas[area];
    const points = [...chart.matchAll(/class="base-point[^>]*data-run="([^"]+)"/g)].map((m) => m[1]);
    assert.deepEqual(points.sort(), Object.keys(data.models).sort());
    assert.equal(host.innerHTML.match(/<details class="base-run /g).length, runs.length);
  }
});

test('a missing answer counts as wrong, and the run says what the first answers alone give', async () => {
  for (const area of areas) {
    const { host } = await drawn(area), { runs } = data.areas[area], entry = (run) => text(host.innerHTML.split(`id="baseline-${run.model}${run.beside ? `-${run.thinking}` : ''}"`)[1].split('</details>')[0]);
    assert.ok(runs.some((r) => r.no_answer) && runs.some((r) => r.first_answers) && runs.some((r) => r.asked_again));
    for (const run of runs) {
      const page = entry(run), missing = Object.values(run.no_answer || {});
      assert.equal(page.split(', counted as wrong').length - 1, missing.length + (run.whole?.no_answer ? 1 : 0), `${area} ${run.model}`);
      assert.equal(/First answers alone|Without the refused picture/.test(page), Boolean(run.first_answers), run.model);
      assert.equal(page.includes('Asked once more'), Boolean(run.asked_again), run.model);
      assert.match(page, /95% range/);
    }
  }
});

test('the best run stands first, and a picture kind weighs as much as the other', () => {
  for (const { runs } of Object.values(data.areas)) {
    const worth = runs.map((r) => r.recall - r.fpr);
    assert.deepEqual(worth, [...worth].sort((a, b) => b - a));
  }
});

test('no name in the chart lies on another name, on a phone and on a wide screen', async () => {
  for (const area of areas) for (const width of [290, 310, 320, 330, 340, 350, 360, 380, 400, 560, 700, 900, 1000, 1160]) {
    const { chart } = await drawn(area, {}, { width }), names = [...chart.matchAll(/class="base-name" x="([-\d.]+)" y="([-\d.]+)">([^<]+)</g)].map(([, x, y, name]) => ({ name, x0: Number(x), x1: Number(x) + name.length * 6.9, y: Number(y) }));
    assert.equal(names.length, Object.keys(data.models).length);
    names.forEach((a, i) => {
      assert.ok(a.x0 >= 0 && a.x1 <= width + 1, `${area} ${width} ${a.name} runs out of the chart`);
      for (const b of names.slice(i + 1)) assert.ok(a.x1 <= b.x0 + 0.2 || b.x1 <= a.x0 + 0.2 || Math.abs(a.y - b.y) >= 14.9, `${area} ${width}: ${a.name} lies on ${b.name}`);
    });
  }
});

test('models with the same count share the place of the best, and their names stand in one row of the chart', async () => {
  const { host, chart } = await drawn('MNIST_Digits'), page = text(host.innerHTML);
  assert.ok(page.includes('The best: Claude Opus 5.6 and Claude Sonnet 5.6, each 495 of 500 right. The best on our own cards: Gemma 4 31B, 492 of 500 right.'));
  const [opus, sonnet] = ['Opus 5.6,', 'Sonnet 5.6'].map((name) => new RegExp(`x="([\\d.]+)" y="([\\d.]+)">${name}<`).exec(chart).slice(1).map(Number));
  assert.equal(opus[1], sonnet[1]);
  assert.ok(sonnet[0] > opus[0]);
});

test('the shape of a point says how the model answered', () => {
  assert.equal(kindOf({ thinking: 'off' }, { answers: 'text' }), 'off');
  assert.equal(kindOf({ thinking: 'default' }, { answers: 'text' }), 'low');
  assert.equal(kindOf({}, { answers: 'choice' }), 'choice');
});

test('a tap uses the closest SVG centre through overlapping targets, but labels and keyboard remain explicit', () => {
  const point = { dataset: { run: 'carbon' }, ownerSVGElement: {
    getScreenCTM: () => ({ inverse: () => ({ scale: 2 }) }),
    createSVGPoint: () => ({ matrixTransform(m) { return { x: (this.x - 20) / m.scale, y: (this.y - 50) / m.scale }; } })
  } };
  const markers = [{ key: 'astra', x: 90, y: 65 }, { key: 'carbon', x: 94, y: 72 }];
  const tap = { target: { closest: (selector) => selector === '.base-point' ? point : null }, type: 'click', detail: 1, clientX: 200, clientY: 180 };
  assert.equal(nearestMarker(tap, markers), 'astra');
  assert.equal(nearestMarker({ ...tap, clientY: 194 }, markers), 'carbon');
  assert.equal(nearestMarker({ ...tap, target: { closest: () => point } }, markers), 'carbon');
  assert.equal(nearestMarker({ ...tap, detail: 0 }, markers), 'carbon');
});

test('the selected point offers the other tied model and the list explains the additional Qwen run', async () => {
  const { picked, host } = await drawn('MNIST_Digits');
  assert.match(picked, /Tied with .*data-pick="sonnet">Claude Sonnet 5.6/);
  assert.match(text(host.innerHTML), /The chart shows 20 models. This list also includes Qwen 4 35B with thinking off/);
  const photos = await drawn('Generative_AI', {}, { width: 290 });
  assert.match(photos.chart, /stretched near 0/);
  assert.doesNotMatch(photos.picked, /data-pick=/);
});

test('the list of every run gets one line for our own cards and one for each paid run, with its models and its bill', async () => {
  for (const area of areas) {
    const { rows } = await drawn(area), [cards, ...paid] = rows, name = (key) => data.models[key].name;
    assert.deepEqual([cards.cost, cards.spend], [0, null]);
    assert.match(cards.setup, /^Ten open models on our own two cards/);
    assert.deepEqual(paid.map((r) => r.setup.split(',')[0]), data.areas[area].sets.slice(1).map((s) => (s.models.length === 2 ? s.models.map(name).join(' and ') : 'Six paid models')));
    assert.match(paid[0].result, /Claude Opus 5\.6/);
    for (const r of paid) assert.equal(r.cost, r.spend.total_usd);
  }
});

test('an address that names a run opens it and goes there, when the page loads and later on the same page', async () => {
  const went = [], run = (key) => ({ open: false, scrollIntoView() { went.push(key); }, querySelector: () => ({ focus() {} }) });
  const parts = { 'baseline-opus': run('opus'), 'baseline-luna': run('luna') }, location = { hash: '#baseline-opus' }, heard = {};
  await drawn('MNIST_Digits', { location, addEventListener: (name, does) => { heard[name] = does; } }, { parts });
  assert.deepEqual([went, parts['baseline-opus'].open, parts['baseline-luna'].open], [['opus'], true, false]);
  location.hash = '#baseline-luna';
  heard.hashchange();
  assert.deepEqual([went, parts['baseline-luna'].open], [['opus', 'luna'], true]);
  location.hash = '#about';
  heard.hashchange();
  assert.equal(went.length, 2);
  // A list that counts as a part that scrolls by itself would hide its first run behind the bar at the top.
  assert.match(web('baseline-runs.css'), /\.base-runs \{[^}]*overflow:clip\}/);
});

test('the part stays out of the archive, of side tests and of other datasets, and hides without its data', async () => {
  for (const scope of [{ rushArchive: true }, { rushSideTest: true }, { rushActiveDemo: () => ({ id: 'other', policyGraph: { area: 'Other' } }) }]) {
    const { host, rows } = await drawn('MNIST_Digits', scope);
    assert.deepEqual([host.hidden, rows], [true, undefined]);
  }
  const { host, rows } = await drawn('MNIST_Digits', {}, { answer: { ok: false } });
  assert.deepEqual([host.hidden, rows.length], [true, 0]);
});

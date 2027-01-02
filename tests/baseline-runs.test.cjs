// The baseline runs in the Run history: every model out of the box (web/baseline-runs.json) and how the page shows them.
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const web = (name) => readFileSync(join(__dirname, '..', 'web', name), 'utf8');
const { place, axes, kindOf } = require('../web/baseline-runs.js');
const data = JSON.parse(web('baseline-runs.json'));
const DEMOS = { MNIST_Digits: 'mnist', Generative_AI: 'genai' }, areas = Object.keys(DEMOS);

async function drawn(area, scope = {}, { answer = { ok: true, json: async () => data }, width = 340 } = {}) {
  const plain = { addEventListener() {}, querySelectorAll: () => [], contains: () => false };
  const parts = { '.base-plot': { ...plain, clientWidth: width, innerHTML: '' }, '.base-picked': { ...plain, innerHTML: '' } };
  const host = { hidden: true, innerHTML: '', querySelector: (name) => parts[name] };
  const window = { rushActiveDemo: () => ({ id: DEMOS[area], policyGraph: { area } }), setTimeout: (run) => run(), location: { hash: '' }, ...scope };
  const document = { getElementById: () => host, currentScript: { src: 'http://localhost/web/baseline-runs.js?v=1' }, createElement: () => ({}), activeElement: null };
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

test('no name in the chart lies on another name, on a phone and on a wide screen', () => {
  for (const area of areas) for (const width of [320, 1000]) {
    const rows = data.areas[area].runs.filter((r) => !r.beside), scale = axes(rows, area === 'Generative_AI'), box = { x0: 56, x1: width, y0: 24, y1: 380 };
    const names = place(rows.map((r) => ({ x: 54 + scale.x(r.fpr) * (width - 62), y: 380 - scale.y(r.recall) * 350,
      width: (data.models[r.model].short || data.models[r.model].name).length * 6.9 + 4 })), box);
    names.forEach((a, i) => {
      assert.ok(a, rows[i].model);
      for (const b of names.slice(i + 1)) assert.ok(a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0, `${area} ${width} ${rows[i].model}`);
    });
  }
});

test('the shape of a point says how the model answered', () => {
  assert.equal(kindOf({ thinking: 'off' }, { answers: 'text' }), 'off');
  assert.equal(kindOf({ thinking: 'default' }, { answers: 'text' }), 'low');
  assert.equal(kindOf({}, { answers: 'choice' }), 'choice');
});

test('the list of every run gets one line for our own cards and one for each paid run, with its bill', async () => {
  for (const area of areas) {
    const { rows } = await drawn(area), [cards, ...paid] = rows, words = { 2: 'Two', 6: 'Six' };
    assert.deepEqual([cards.cost, cards.spend], [0, null]);
    assert.match(cards.setup, /^Ten open models on our own two cards/);
    assert.deepEqual(paid.map((r) => r.setup.split(',')[0]), data.areas[area].sets.slice(1).map((s) => `${words[s.models.length]} paid models`));
    assert.match(paid[0].result, /Claude Opus 5\.6/);
    for (const r of paid) assert.equal(r.cost, r.spend.total_usd);
  }
});

test('the part stays out of the archive, of side tests and of other datasets, and hides without its data', async () => {
  for (const scope of [{ rushArchive: true }, { rushSideTest: true }, { rushActiveDemo: () => ({ id: 'other', policyGraph: { area: 'Other' } }) }]) {
    const { host, rows } = await drawn('MNIST_Digits', scope);
    assert.deepEqual([host.hidden, rows], [true, undefined]);
  }
  const { host, rows } = await drawn('MNIST_Digits', {}, { answer: { ok: false } });
  assert.deepEqual([host.hidden, rows.length], [true, 0]);
});

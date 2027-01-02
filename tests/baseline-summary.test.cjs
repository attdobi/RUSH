// The baseline comparison: the two cards on the Overview (web/baseline-summary.js) and the page with every model side by
// side (web/zero-shot.html). Both must show the numbers of the Run history (web/baseline-runs.json).
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const web = (name) => readFileSync(join(__dirname, '..', 'web', name), 'utf8');
const data = JSON.parse(web('baseline-runs.json'));
const runs = (area) => data.areas[area].runs.filter((run) => !run.beside), digits = runs('MNIST_Digits'), pictures = runs('Generative_AI');
const missed = (run) => run.by_class.map((right) => run.images / 10 - right);

async function drawn(answer = { ok: true, json: async () => data }) {
  const section = { hidden: true }, jump = { hidden: true }, host = { innerHTML: '', closest: () => section };
  const window = { setTimeout: (run) => run() }, document = { querySelector: () => host, querySelectorAll: () => [jump], currentScript: { src: 'http://localhost/web/baseline-summary.js?v=1' } };
  const page = { window, document, URL, fetch: async () => answer };
  runInNewContext(web('study-format.js'), page);
  runInNewContext(web('baseline-summary.js'), page);
  await new Promise(setImmediate);
  return { html: host.innerHTML, section, jump };
}

test('the Overview shows the best of all models and the best on our own cards, with their counts', async () => {
  const { html, section, jump } = await drawn(), cards = html.split('<article').slice(1);
  assert.deepEqual([section.hidden, jump.hidden, cards.length], [false, false, 2]);
  for (const [card, area, all] of [[cards[0], 'mnist', digits], [cards[1], 'genai', pictures]]) {
    const shown = [...card.matchAll(/#baseline-([\w-]+)"/g)].map((m) => m[1]);
    assert.deepEqual(shown, [all[0].model, all.find((run) => data.models[run.model].where === 'cards').model]);
    assert.ok(card.includes(`zero-shot.html?demo=${area}`) && card.includes(`All ${all.length} models`));
  }
  const numbers = [...cards[0].matchAll(/<i>(\d+)<\/i>/g)].map((m) => Number(m[1]));
  assert.deepEqual(numbers, missed(digits[0]).concat(missed(digits.find((run) => data.models[run.model].where === 'cards'))).filter(Boolean));
  assert.ok(cards[1].includes(`<b>${pictures[0].found}</b>`) && cards[1].includes(`<b>${pictures[0].flagged}</b>`));
});

test('without the data the part and its link stay hidden', async () => {
  const { html, section, jump } = await drawn({ ok: false });
  assert.deepEqual([html, section.hidden, jump.hidden], ['', true, true]);
});

test('the page with every model side by side shows each model once, with the numbers of the Run history', () => {
  const rows = runInNewContext(`(${/const groups = (\[[\s\S]*?\n {2}\]);/.exec(web('zero-shot.js'))[1]})`).flatMap(([, models]) => models);
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b), left = new Set(Object.keys(data.models));
  for (const [name, errors, found, flagged] of rows.filter((row) => row[1])) {
    const match = [...left].filter((key) => same(missed(digits.find((run) => run.model === key)), errors) && pictures.some((run) => run.model === key && run.found === found && run.flagged === flagged));
    assert.equal(match.length, 1, `${name} on zero-shot.html has other numbers than the Run history`);
    left.delete(match[0]);
  }
  assert.deepEqual([...left], []);
});

test('the 95% range of a share is the one of the experiments', () => {
  const window = {};
  runInNewContext(web('study-format.js'), { window, document: {} });
  const range = (k, n) => [...window.rushStudyFormat.range(k, n)].map((v) => Number(v.toFixed(4)));
  assert.deepEqual(range(495, 500), [0.9768, 0.9957]);
  assert.deepEqual(range(0, 200), [0, 0.0188]);
});

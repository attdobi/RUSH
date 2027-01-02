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
// Who stands on a card: everyone with the best count, then the best on our own cards.
const count = (run) => (run.right === undefined ? `${run.found} ${run.flagged}` : run.right), top = (list) => list.filter((run) => count(run) === count(list[0]));
const best = (list) => [...new Set([...top(list), ...top(list.filter((run) => data.models[run.model].where === 'cards'))])];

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
    assert.deepEqual(shown, best(all).map((run) => run.model));
    assert.ok(card.includes(`zero-shot.html?demo=${area}`) && card.includes(`All ${all.length} models`));
  }
  const numbers = [...cards[0].matchAll(/<i>(\d+)<\/i>/g)].map((m) => Number(m[1]));
  assert.deepEqual(numbers, best(digits).flatMap(missed).filter(Boolean));
  // Opus 5.6 and Sonnet 5.6 have the same count, so neither stands alone as the best.
  assert.equal(cards[0].split('<small>tied for best</small>').length, 3);
  assert.ok(cards[0].includes('<small>best free one</small>') && !cards[1].includes('tied'));
  assert.ok(cards[1].includes(`<b>${pictures[0].found}</b>`) && cards[1].includes(`<b>${pictures[0].flagged}</b>`));
});

test('without the data the part and its link stay hidden', async () => {
  const { html, section, jump } = await drawn({ ok: false });
  assert.deepEqual([html, section.hidden, jump.hidden], ['', true, true]);
});

test('the page with every model side by side shows each model once, with the numbers of the Run history', () => {
  const rows = runInNewContext(`(${/const groups = (\[[\s\S]*?\n {2}\]);/.exec(web('zero-shot.js'))[1]})`).flatMap(([, models]) => models);
  const runKeys = runInNewContext(`(${/const runKeys = (\{[\s\S]*?\n {2}\});/.exec(web('zero-shot.js'))[1]})`);
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b), left = new Set(Object.keys(data.models));
  for (const [name, errors, found, flagged] of rows.filter((row) => row[1])) {
    const match = [...left].filter((key) => same(missed(digits.find((run) => run.model === key)), errors) && pictures.some((run) => run.model === key && run.found === found && run.flagged === flagged));
    assert.equal(match.length, 1, `${name} on zero-shot.html has other numbers than the Run history`);
    assert.equal(runKeys[name], match[0], `${name} links to the wrong matched run`);
    left.delete(match[0]);
  }
  assert.deepEqual([...left], []);
});

// The page of its own, run with a stand-in for its elements.
function opened(address) {
  const made = () => ({ style: { setProperty() {} }, setAttribute(name, value) { this[name] = value; }, removeAttribute(name) { delete this[name]; }, append() {}, replaceChildren() {}, createTHead: made, createTBody: made, insertRow: made });
  const parts = {}, menu = [...web('zero-shot.html').matchAll(/data-view="(\w+)"/g)].map(([, view]) => ({ dataset: { view } }));
  const document = { getElementById: (id) => { parts[id] ||= made(); return parts[id]; }, createElement: made, querySelectorAll: () => menu };
  const { search, hash } = new URL(address, 'http://localhost');
  runInNewContext(web('zero-shot.js'), { document, window: { addEventListener() {} }, location: { search, hash }, URLSearchParams });
  return { parts, menu: menu.map((link) => link.href) };
}

test('the page with every model is an entry of the menu, and its own menu is the same and keeps the dataset', () => {
  const entries = (page, row) => [...web(page).split(row)[1].split('</div>')[0].matchAll(/<(?:a|button)\b([^>]*)>([^<]+)</g)].map(([, attributes, name]) => [name, /data-view="(\w+)"/.exec(attributes)?.[1]]);
  const site = entries('index.html', 'id="viewSwitcher"');
  assert.deepEqual(site.at(-1), ['Out of the box', undefined]);
  assert.deepEqual(entries('zero-shot.html', 'class="tabs"'), site);
  assert.ok(web('zero-shot.html').includes('<a aria-current="page">Out of the box</a>'));
  for (const set of ['mnist', 'genai']) assert.deepEqual(opened(`/zero-shot.html?demo=${set}`).menu, ['about', 'about', 'lab', 'loop', 'findings'].map((view) => `/?demo=${set}#${view}`));
});

test('wherever the models stand side by side on AI photos, the same caution stands with them', async () => {
  const { text, act, more } = data.areas.Generative_AI.caution, cards = (await drawn()).html.split('<article').slice(1);
  const cautions = (html) => [...html.matchAll(/<p (?:class="ui-caution|id="caution")[^>]*>([\s\S]*?)<\/p>/g)].map(([, one]) => one);
  for (const html of [cards[1], web('index.html'), web('zero-shot.html')]) {
    const [one, ...others] = cautions(html);
    assert.equal(others.length, 0);
    assert.ok(one.startsWith(`${text} <b>${act}</b> <a href="${more}"`), one);
  }
  // The sentences beside it name no winner, and their numbers are those of all runs.
  const runs = data.areas.Generative_AI.runs.filter((run) => !run.beside), between = (key) => ['min', 'max'].map((end) => Math[end](...runs.map((run) => run[key]))).join(' and ');
  const told = new RegExp(`The ${runs.length} models found between ${between('found')} of (the )?200 AI images and flagged between ${between('flagged')} of (the )?200 real photos\\.`);
  for (const page of ['index.html', 'zero-shot.js']) assert.match(web(page), told, page);
  assert.ok(cards[1].includes('best on these photos') && !/best of \d/.test(cards[1]));
  // On the digits no picture was left out, so they have none.
  assert.deepEqual([cautions(cards[0]).length, data.areas.MNIST_Digits.caution], [0, undefined]);
  assert.deepEqual(['mnist', 'genai'].map((set) => opened(`/zero-shot.html?demo=${set}`).parts.caution.hidden), [true, false]);
  // The link leads to the whole story, and there it stands word for word.
  const [file, anchor] = more.split('/blob/main/')[1].split('#'), story = readFileSync(join(__dirname, '..', file), 'utf8').replaceAll("'", '’');
  assert.ok(story.includes(`<a id="${anchor}"></a>`) && story.includes(`${text} ${act}`));
});

test('the 95% range of a share is the one of the experiments', () => {
  const window = {};
  runInNewContext(web('study-format.js'), { window, document: {} });
  const range = (k, n) => [...window.rushStudyFormat.range(k, n)].map((v) => Number(v.toFixed(4)));
  assert.deepEqual(range(495, 500), [0.9768, 0.9957]);
  assert.deepEqual(range(0, 200), [0, 0.0188]);
});

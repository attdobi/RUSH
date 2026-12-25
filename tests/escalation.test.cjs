// Graduation & Escalation: the figures of the test (web/escalation.json), the same in README and EXPERIMENTS, and how
// Findings draws them.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { existsSync, readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const read = (...path) => readFileSync(join(__dirname, '..', ...path), 'utf8');
const data = JSON.parse(read('web', 'escalation.json'));
const digits = data.areas.MNIST_Digits;
const [luna, random, unsure, gemini, vote] = digits.ways;
const less = (part, whole) => `${Math.round(100 * (1 - part / whole))}%`;

async function drawn(area, scope = {}, hash = '#findings', { answer = { ok: true, json: async () => data }, hidden = true } = {}) {
  const seen = { scrolled: 0, on: {}, resized: null }, rows = digits.ways.map(() => ({ classList: { add() {}, remove() {} } }));
  const parts = { hidden }, host = { hidden, innerHTML: '', parentElement: {}, querySelectorAll: () => rows, scrollIntoView: () => { seen.scrolled += 1; } };
  const window = { rushActiveDemo: () => ({ policyGraph: { area } }), location: { hash }, matchMedia: () => ({ matches: false }), setTimeout: (run) => run(), addEventListener: (name, run) => { (seen.on[name] ||= []).push(run); }, ...scope };
  const page = { window, URL, document: { getElementById: (id) => (id === 'findingsParts' ? parts : host), currentScript: { src: 'http://localhost/web/escalation.js?v=1' } },
    ResizeObserver: class { constructor(run) { seen.resized = run; } observe() {} }, IntersectionObserver: class { observe() {} },
    fetch: async (url) => { assert.equal(String(url), 'http://localhost/web/escalation.json?v=1'); return answer; } };
  runInNewContext(read('web', 'study-format.js'), page);
  runInNewContext(read('web', 'escalation.js'), page);
  await new Promise(setImmediate);
  return { host, parts, seen, send: (name) => (seen.on[name] || []).forEach((run) => run()) };
}

test('the figures follow from one another', () => {
  const { read: asked, corrected, broken } = digits.second;
  assert.equal(unsure.mistakes, luna.mistakes - corrected + broken);
  assert.ok(Math.abs(unsure.cost_usd - (luna.cost_usd + gemini.cost_usd * asked / digits.n)) < 1e-6);
  assert.equal(random.cost_usd, unsure.cost_usd);
  assert.ok(vote.cost_usd > gemini.cost_usd + luna.cost_usd);
  assert.deepEqual(digits.ways.filter((way) => way.tested), [unsure]);
  assert.match(digits.title, new RegExp(`for ${less(unsure.cost_usd, gemini.cost_usd)} less$`));
  const said = digits.points.flat().join(' ');
  assert.ok(said.includes(`${less(unsure.mistakes, random.mistakes)} fewer mistakes`) && said.includes(`corrected ${corrected} of`) && said.includes(`turned ${broken} right answers`));
});

// The site's own copy of this repository comes without the two documents.
const documents = ['README.md', 'EXPERIMENTS.md'], here = documents.every((name) => existsSync(join(__dirname, '..', name)));
test('README and EXPERIMENTS give the same figures, names and link', { skip: !here && 'the documents are not here' }, () => {
  for (const name of documents) {
    const [, section] = read(name).split(`\n## ${data.title}: ${data.lead[0].toLowerCase()}${data.lead.slice(1)}`);
    const text = section.split('\n## ')[0];
    for (const { mistakes, cost_usd: usd } of digits.ways) assert.match(text, new RegExp(`\\| \\**${Math.round(mistakes)}\\b.*\\| \\**\\$${usd.toFixed(2)}\\b`), `${name}: ${mistakes}`);
    for (const words of [digits.report.url, digits.report.title, `${digits.n.toLocaleString('en-US')} `, `${less(unsure.cost_usd, gemini.cost_usd)} less`]) assert.ok(text.includes(words), `${name}: ${words}`);
  }
});

test('Findings draws the way that was tested apart, only for its own dataset and never in the archive', async () => {
  const { host, parts } = await drawn('MNIST_Digits');
  assert.deepEqual([host.hidden, parts.hidden], [false, false]);
  assert.match(host.innerHTML, /<h2>Graduation &amp; Escalation<\/h2><p class="es-lead">Know when to pay for a second opinion<\/p>/);
  assert.equal(host.innerHTML.match(/class="is-tested"/g).length, 1);
  assert.match(host.innerHTML, /<tr class="is-tested"><th scope="row">Luna, and Gemini where Luna is unsure<\/th>.*?--share:0\.4819.*?<b>173<\/b>.*?--share:0\.3491.*?<b>\$3\.87<\/b>/s);
  assert.ok(host.innerHTML.includes(`href="${digits.report.url}" target="_blank" rel="noopener noreferrer">${digits.report.title}`));
  for (const [area, scope] of [['Generative_AI'], ['MNIST_Digits', { rushArchive: true }], ['MNIST_Digits', { rushSideTest: true }]]) {
    const other = await drawn(area, scope);
    assert.deepEqual([other.host.hidden, other.parts.hidden], [true, true]);
  }
});

test('without its figures the part takes back the room that was kept free for it, and the two lines at the top', async () => {
  const { host, parts } = await drawn('MNIST_Digits', {}, '#findings', { answer: { ok: false }, hidden: false });
  assert.deepEqual([host.hidden, parts.hidden, host.innerHTML], [true, true, '']);
});

test('under its own address the part keeps its place until the reader moves the page', async () => {
  const { seen, send } = await drawn('MNIST_Digits', {}, '#escalation');
  assert.equal(seen.scrolled, 1);
  seen.resized();
  assert.equal(seen.scrolled, 2);
  send('wheel');
  seen.resized();
  assert.equal(seen.scrolled, 2);
  send('hashchange');
  assert.equal(seen.scrolled, 3);
  const other = await drawn('MNIST_Digits');
  other.seen.resized();
  other.send('hashchange');
  assert.equal(other.seen.scrolled, 0);
});

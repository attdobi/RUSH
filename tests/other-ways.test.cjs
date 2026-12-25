// What was measured outside the studies (web/other-ways.json) and how Findings draws it.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const web = (name) => readFileSync(join(__dirname, '..', 'web', name), 'utf8');
const data = JSON.parse(web('other-ways.json'));

async function drawn(area, scope = {}, { answer = { ok: true, json: async () => data }, hidden = true } = {}) {
  const host = { hidden, innerHTML: '' };
  const window = { rushActiveDemo: () => ({ policyGraph: { area } }), setTimeout: (run) => run(), ...scope };
  const page = { window, URL, document: { getElementById: () => host, currentScript: { src: 'http://localhost/web/other-ways.js?v=1' } },
    fetch: async (url) => { assert.equal(String(url), 'http://localhost/web/other-ways.json?v=1'); return answer; } };
  runInNewContext(web('study-format.js'), page);
  runInNewContext(web('other-ways.js'), page);
  await new Promise(setImmediate);
  return host;
}

test('every line reads the same images and cannot have more right than there are', () => {
  for (const { n, lines } of Object.values(data.areas)) for (const { name, right } of lines) assert.ok(Number.isInteger(right) && right <= n, name);
});

test('Findings draws each line with its mistakes, only for its own dataset and never in the archive', async () => {
  const { hidden, innerHTML } = await drawn('MNIST_Digits');
  assert.equal(hidden, false);
  assert.match(innerHTML, /3,917 <small>97\.9%<\/small>.*?data-name="Mistakes">83</s);
  assert.equal((await drawn('Generative_AI')).hidden, true);
  assert.equal((await drawn('MNIST_Digits', { rushArchive: true })).hidden, true);
});

test('without its results the part takes back the room that was kept free for it', async () => {
  const { hidden, innerHTML } = await drawn('MNIST_Digits', {}, { answer: { ok: false }, hidden: false });
  assert.deepEqual([hidden, innerHTML], [true, '']);
});

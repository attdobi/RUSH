// A request that got lost on the way is asked again. What the server itself says stands.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const source = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');

class HTMLImageElement { src = 'https://site/a.png'; }
class SVGImageElement { href = { baseVal: '/a.png' }; setAttribute(name, value) { this[name] = value; this.loaded = true; } }

// `answers` are what the network gives, one after the other: a status, or an error.
function page(answers, statusOfPicture) {
  const asked = [], waits = [], heard = [];
  const window = { fetch: async (what, how) => {
    asked.push([what, how?.method || 'GET']);
    const answer = answers[Math.min(asked.length, answers.length) - 1];
    if (answer instanceof Error) throw answer;
    return { status: answer, ok: answer < 400 };
  } };
  runInNewContext(source('requests.js'), {
    window, URL, WeakMap, HTMLImageElement, SVGImageElement,
    setTimeout: (go, ms) => { waits.push(ms); setImmediate(go); },
    document: { baseURI: 'https://site/', addEventListener: (kind, run, early) => { assert.deepEqual([kind, early], ['error', true]); heard.push(run); } },
    performance: { setResourceTimingBufferSize: () => {}, getEntriesByName: () => (statusOfPicture === undefined ? [] : [{ responseStatus: statusOfPicture }]) }
  });
  // Says whether the page itself hears of the error, which is when it shows something in place of the picture.
  const fail = async (target) => {
    let stopped = false;
    await heard[0]({ target, stopImmediatePropagation: () => { stopped = true; } });
    return !stopped;
  };
  return { window, asked, waits, fail };
}
const lost = () => new TypeError('Failed to fetch');

test('a lost request is asked again, each time later, and three times at most', async () => {
  const { window, asked, waits } = page([502, lost(), 530, 200]);
  assert.equal((await window.fetch('/api/studies')).status, 200);
  assert.equal(asked.length, 4);
  waits.forEach((ms, turn) => assert.ok(ms >= 500 * 3 ** turn && ms <= 1000 * 3 ** turn, `${ms} ms before turn ${turn + 1}`));
  const gone = page([502]);
  assert.equal((await gone.window.fetch('/api/studies')).status, 502);
  assert.equal(gone.asked.length, 4);
  await assert.rejects(page([lost()]).window.fetch('/api/studies'), /Failed to fetch/);
});

test('what the server says stands, and what writes or was called off is never repeated', async () => {
  for (const status of [200, 304, 404, 500, 503]) {
    const { window, asked } = page([status]);
    assert.equal((await window.fetch('/api/studies', { cache: 'no-store' })).status, status);
    assert.equal(asked.length, 1);
  }
  for (const answer of [502, lost()]) {
    const { window, asked } = page([answer]);
    await window.fetch('/api/studies/start', { method: 'post' }).catch(() => {});
    assert.equal(asked.length, 1);
  }
  const { window, asked } = page([new Error('stop')]);
  await assert.rejects(window.fetch('/api/studies', { signal: { aborted: true } }), /stop/);
  assert.equal(asked.length, 1);
});

test('a lost picture is loaded again before the page shows something else in its place', async () => {
  for (const status of [undefined, 0, 502]) {
    const { fail } = page([200], status), picture = new HTMLImageElement(), drawn = new SVGImageElement();
    const heard = [];
    for (let turn = 0; turn < 4; turn += 1) heard.push(await fail(picture));
    assert.deepEqual(heard, [false, false, false, true]);
    picture.src = 'https://site/b.png';
    assert.equal(await fail(picture), false);
    assert.equal(await fail(drawn), false);
    assert.ok(drawn.loaded);
  }
  assert.equal(await page([200], 404).fail(new HTMLImageElement()), true);
  assert.equal(await page([200]).fail({ src: 'app.js' }), true);
});

test('the page asks for the small pictures of the studies themselves', () => {
  const window = { cacheBust: (url) => `${url}?v=1` };
  runInNewContext(source('study-format.js'), { window, Intl });
  const { pictureUrl } = window.rushStudyFormat;
  assert.equal(pictureUrl('data/images/mnist-classification/study-training/trn2k_0001.png'), '/data/images/mnist-classification/study-training/trn2k_0001.png?v=1');
  assert.equal(pictureUrl('data/images/genai-classification/study-1000/val1k_0001.jpg'), '/data/images/genai-classification/study-1000/val1k_0001.jpg?v=1');
  for (const path of ['data/images/genai-classification/source-datasets/wfir/ai_generated/1.jpeg', 'data/images/mnist-classification/study-training/../x.png'])
    assert.equal(pictureUrl(path), `/api/thumbnail?path=${encodeURIComponent(path)}`);
});

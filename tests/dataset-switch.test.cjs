// The site has two datasets. The switch in the bar and the cards of the Overview are the way between them.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const read = (name) => fs.readFileSync(path.join(__dirname, '..', 'web', name), 'utf8');
const app = read('app.js');

function click(at, id, pressed) {
  const saved = {}, handlers = {};
  class Element {
    constructor(dataset, on) { this.dataset = dataset; this.on = on; }
    closest(selector) { assert.equal(selector, '[data-demo-id]'); return this.dataset.demoId ? this : null; }
    getAttribute() { return String(this.on); }
  }
  const window = { RUSH_DEMOS: { genai: {}, mnist: {} }, location: { href: at }, localStorage: { setItem: (name, value) => { saved[name] = value; } } };
  const source = app.slice(app.indexOf('function bindDemoSelector()'), app.indexOf('function bindControls()'));
  new Function('window', 'document', 'Element', 'URL', `${source}; bindDemoSelector();`)(window, { addEventListener: (type, run) => { handlers[type] = run; } }, Element, URL);
  handlers.click({ target: new Element(id ? { demoId: id } : {}, pressed) });
  return { href: window.location.href, saved };
}

test('the bar shows both datasets by name, and none is hidden in a list', () => {
  const bar = read('index.html').match(/<div class="demo-menu"[\s\S]*?<\/div>/)[0];
  assert.deepEqual([...bar.matchAll(/data-demo-id="(\w+)"/g)].map((hit) => hit[1]), ['genai', 'mnist']);
  assert.match(bar, /GenAI<span class="demo-more"> images/);
  assert.match(bar, /MNIST<span class="demo-more"> digits/);
  assert.doesNotMatch(read('index.html'), /<select id="demoSelector"/);
});

test('the Overview names two datasets, each with its question', () => {
  const about = read('about.js');
  assert.match(about, /Two datasets to explore/);
  assert.match(about, /\['genai', 'GenAI images', 'Is this image AI-generated, or a real photo\?'/);
  assert.match(about, /\['mnist', 'MNIST digits', 'Which handwritten digit is this, 0 to 9\?'/);
});

test('a switch keeps the page and drops the run of the dataset being left', () => {
  const { href, saved } = click('https://example.test/web/?demo=genai&run=r1&tree=t1&now=1&archive=1&task=flag#lab', 'mnist', false);
  assert.equal(href, 'https://example.test/web/?demo=mnist#lab');
  assert.deepEqual(saved, { rush_active_demo: 'mnist' });
});

test('a tap on the dataset on show, or beside the buttons, changes nothing', () => {
  const at = 'https://example.test/web/?demo=genai&run=r1#lab';
  assert.deepEqual(click(at, 'genai', true), { href: at, saved: {} });
  assert.deepEqual(click(at, null, false), { href: at, saved: {} });
});

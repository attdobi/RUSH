// How the graph differs from the tree: one recorded digit on the Overview, and one line in Prompt lab.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const web = (file) => join(__dirname, '../web', file);
const read = (file) => readFileSync(web(file), 'utf8');

const section = (window = {}) => {
  runInNewContext(read('graph-or-tree.js'), { window });
  return window.rushGraphOrTree;
};
const plain = (html) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
const [graph, tree] = section().html.split('class="gt-side is-tree"');

test('the graph goes in whole: the question, the rule and every labeled digit, for one answer', () => {
  const words = plain(graph);
  assert.match(words, /One request:.*Review the image and return the digit in the image \(0–9\)\./);
  assert.match(words, /At the top of the lower loop, trace both strokes away from the junction\. Choose 8 if they outline opposite sides of an upper loop, even if their tips don’t meet\. Choose 2 if only one rises into an arch and the other trails rightward or downward as a free foot\./);
  const labeled = [...graph.matchAll(/<i style="--col:(\d);--row:(\d)">(\d)<\/i>/g)];
  assert.equal(labeled.map((m) => m[3]).join(''), '882286580446880554497754977');
  assert.deepEqual(labeled.map((m) => Number(m[2]) * 9 + Number(m[1])), [...Array(27).keys()], 'every picture stands over its own label');
  assert.match(words, /8 One answer, and it is done “Upper loop and lower loop both present, strokes outline opposite sides of the upper loop\.”/);
  assert.doesNotMatch(graph, /Request \d/);
});

test('the tree asks three questions, each in a request of its own, and an answer picks the next one', () => {
  const words = plain(tree), asked = tree.split('<li>').slice(1).map(plain);
  assert.deepEqual(asked.map((one) => /Request (\d)/.exec(one)[1]), ['1', '2', '3']);
  assert.match(asked[0], /Review the image and return the digit in the image \(0–9\)\./);
  assert.match(asked[1], /asked because Haiku said 2 Does the white shape widen out below a narrow waist and then narrow again toward the bottom, forming a rounded lower bulge\?.*A no would end at 2/);
  assert.match(asked[2], /asked because Haiku said yes Does the upper half of the digit contain a dark pocket completely enclosed by the white stroke\?.*A no would lead to another question/);
  assert.deepEqual([...tree.matchAll(/<b class="is-said"><span class="ov-sr">Haiku’s answer: <\/span>(\w+)<\/b>/g)].map((m) => m[1]), ['2', 'yes', 'yes']);
  assert.match(words, /8 This branch ends at 8/);
  assert.equal((tree.match(/class="gt-digit"/g) || []).length, 3, 'the digit goes along with every question');
});

test('the example is no score, and leads to both drawings and to the whole text', () => {
  const { html } = section();
  assert.doesNotMatch(plain(html), /%|\d,\d{3}|fewer|better|wins?\b|beats?\b|accura/i);
  assert.deepEqual([...html.matchAll(/<a href="([^"]+)">/g)].map((m) => m[1]), ['?demo=mnist#lab', '?demo=mnist#lab-prompt', '?demo=mnist#policy-tree']);
});

test('its pictures are there, and nothing in them points elsewhere', () => {
  const size = (file) => { const png = readFileSync(web(file)); return [png.readUInt32BE(16), png.readUInt32BE(20)]; };
  assert.deepEqual(size('graph-or-tree/digit.png'), [224, 224]);
  assert.deepEqual(size('graph-or-tree/sheet.png'), [9 * 56, 3 * 56], 'nine digits in a row, three rows');
  assert.match(read('graph-or-tree.css'), /url\(graph-or-tree\/sheet\.png\) calc\(var\(--col\) \* 12\.5%\) calc\(var\(--row\) \* 50%\)\/900% 300%/);
  for (const kind of ['graph', 'tree']) {
    const drawing = read(`graph-or-tree/${kind}.svg`);
    assert.match(drawing, /viewBox="0 0 681 578"/);
    assert.doesNotMatch(drawing, /<script|on\w+=|href="(?!data:image\/png|#)/);
  }
  assert.equal(read('graph-or-tree/graph.svg').match(/<image\b/g).length, 27);
});

test('each side plays once in view and again on its button, and stands still when motion is reduced', () => {
  const side = () => {
    const names = new Set();
    return { names, offsetWidth: 1, classList: { add: (...all) => all.forEach((n) => names.add(n)), remove: (...all) => all.forEach((n) => names.delete(n)) } };
  };
  const mounted = (still) => {
    const sides = [side(), side()], heard = {}, watched = [];
    let seen = null;
    class IntersectionObserver {
      constructor(act) { seen = act; }
      observe(one) { watched.push(one); }
      unobserve(one) { watched.splice(watched.indexOf(one), 1); }
    }
    const window = { rushShell: { still: () => still }, IntersectionObserver };
    runInNewContext(read('graph-or-tree.js'), { window, IntersectionObserver });
    window.rushGraphOrTree.mount({ querySelectorAll: () => sides, addEventListener: (type, act) => { heard[type] = act; } });
    const press = (one) => heard.click({ target: { closest: (what) => (what === '.gt-play' ? { closest: () => one } : null) } });
    return { sides, watched, press, see: (one, isIntersecting) => seen([{ isIntersecting, target: one }]) };
  };
  const { sides: [left, right], watched, see, press } = mounted(false);
  assert.deepEqual([[...left.names], [...right.names]], [['is-waiting'], ['is-waiting']]);
  see(left, false);
  assert.deepEqual([...left.names], ['is-waiting']);
  see(left, true);
  assert.deepEqual([[...left.names], [...right.names], watched], [['is-playing'], ['is-waiting'], [right]]);
  press(right);
  assert.deepEqual([...right.names], ['is-playing']);
  const calm = mounted(true);
  assert.deepEqual([calm.sides.map((one) => one.names.size), calm.watched], [[0, 0], []], 'nothing is hidden or watched');
  const css = read('graph-or-tree.css'), moving = css.slice(css.indexOf('@media (prefers-reduced-motion:no-preference)'));
  assert.doesNotMatch(css.slice(0, css.indexOf(moving)), /is-waiting|is-playing|animation/);
  assert.match(moving, /prefers-reduced-motion:reduce\) \{\s*\.gt-play \{display:none/);
});

test('the Overview holds the part, with a link to it at the top', () => {
  const page = read('index.html'), about = read('about.js');
  assert.ok(page.indexOf('src="graph-or-tree.js') > 0 && page.indexOf('src="graph-or-tree.js') < page.indexOf('src="about.js'));
  assert.ok(page.includes('href="graph-or-tree.css'));
  assert.match(about, /<a href="#about-graph-tree">.*Graph or tree/);
  const at = (what) => about.indexOf(what);
  assert.ok(at('id="about-rules"') < at('id="about-graph-tree"') && at('id="about-graph-tree"') < at('aria-labelledby="demos-title"'), 'after the core idea, before the demos');
  assert.match(about, /The graph is a <em>cheat sheet<\/em>\. The tree plays <em>20 questions<\/em>\./);
  assert.match(about, /rushGraphOrTree\.mount\(host\)/);
});

test('Prompt lab says beside its first two tabs how a model uses the drawing', () => {
  const source = read('lab.js');
  const words = (area) => {
    const part = source.slice(source.indexOf('  const WAYS = {'), source.indexOf('  const state = {'));
    return new Function('area', `${part}; return [WAYS.graph(), WAYS.tree()];`)(() => area).map(plain).map((one) => one.replace(/ ([.,])/g, '$1').trim());
  };
  const [sheet, questions] = words('MNIST_Digits');
  assert.equal(sheet, 'A cheat sheet. The model gets all of this at once, with every digit, and answers once. The lines show what belongs together. They are not steps.');
  assert.equal(questions, '20 questions. The model gets one at a time. Each answer picks the next question, until a branch ends at an answer.');
  assert.match(words('Generative_AI')[0], /with every image,/);
  assert.match(source, /way\.hidden = inDetails;/);
  assert.match(source, /<a href="#about-graph-tree">Graph or tree\?/);
  assert.match(read('index.html').split('class="policy-mode-head"')[1].split('id="labParts"')[0], /<p class="lab-way" id="labWay" hidden><\/p>/);
  // A run that asked all questions of its tree in one request does not claim one at a time.
  assert.match(read('tree-view.js'), /section\.dataset\.asks = state\.detail\?\.experiment\?\.config\?\.ask_scope \|\| 'path';/);
  assert.match(read('lab.css'), /#policy-tree\[data-asks="tree"\]\) \.lab-way \[data-asks="path"\] \{display:none\}/);
});

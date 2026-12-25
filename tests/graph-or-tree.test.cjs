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
const plain = (html) => html.replace(/<[^>]+>/g, ' ').replace(/&nbsp;/g, ' ').replace(/\s+/g, ' ');
const [shown, exact] = section().html.split('<details class="gt-words">');
const [graph, tree] = shown.split('class="gt-side is-tree"');
const DIGITS = '882286580446880554497754977';
const labeled = (html) => [...html.matchAll(/<i style="--col:(\d);--row:(\d)">(\d)<\/i>/g)];

test('with the graph, one message holds the question and the whole sheet, and one answer comes back', () => {
  const words = plain(graph);
  assert.match(words, /Knowledge graph 1 message .*Which digit is this\? Cheat sheet 1 rule 27 examples .*Haiku’s answer: 8 Haiku gets everything at once and answers once\./);
  assert.equal(labeled(graph).map((m) => m[3]).join(''), DIGITS);
  assert.deepEqual(labeled(graph).map((m) => Number(m[2]) * 9 + Number(m[1])), [...Array(27).keys()], 'every picture stands over its own label');
  assert.equal((graph.match(/class="gt-ask/g) || []).length, 1);
  assert.equal((graph.match(/class="gt-digit"/g) || []).length, 1);
});

test('with the tree, three questions follow one another, each with the picture and its answer', () => {
  const asked = tree.split(/<li\b[^>]*>/).slice(1).map(plain);
  assert.match(plain(tree), /Decision tree 3 messages /);
  assert.deepEqual(asked.map((one) => one.split('Haiku’s answer:')[0].trim()), ['Which digit is this?', 'A rounded bulge at the bottom?', 'A closed loop at the top?']);
  assert.deepEqual([...tree.matchAll(/<b class="gt-said"><span class="ov-sr">Haiku’s answer: <\/span>(\w+)<\/b>/g)].map((m) => m[1]), ['2', 'yes', 'yes']);
  assert.match(asked[2], /This branch ends at 8 Each answer picks the next question\./);
  assert.equal((tree.match(/class="gt-digit"/g) || []).length, 3, 'the digit goes along with every question');
});

test('the exact words of the rule and the questions stand behind one tap', () => {
  assert.match(exact, /^\s*<summary><span>The questions are shortened\.<\/span> Show the exact words<\/summary>/);
  const [one, three] = exact.split('<h4>The three messages with the tree</h4>');
  assert.match(plain(one), /Review the image and return the digit in the image \(0–9\)\./);
  assert.match(plain(one), /The rule\. At the top of the lower loop, trace both strokes away from the junction\. Choose 8 if they outline opposite sides of an upper loop, even if their tips don’t meet\. Choose 2 if only one rises into an arch and the other trails rightward or downward as a free foot\./);
  assert.equal(labeled(one).map((m) => m[3]).join(''), DIGITS);
  assert.match(plain(one), /Haiku said 8: “Upper loop and lower loop both present, strokes outline opposite sides of the upper loop\.”/);
  assert.match(plain(one), /The lines in the drawing help people see what belongs together\. Haiku does not get them\./);
  const asked = three.split('<li>').slice(1).map(plain);
  assert.match(asked[0], /Review the image and return the digit in the image \(0–9\)\. Haiku said 2\./);
  assert.match(asked[1], /Does the white shape widen out below a narrow waist and then narrow again toward the bottom, forming a rounded lower bulge\? Haiku said yes\. A no would end at 2\./);
  assert.match(asked[2], /Does the upper half of the digit contain a dark pocket completely enclosed by the white stroke\? Haiku said yes\. A no would lead to another question\./);
  assert.match(asked[2], /Haiku never sees the rest of the tree\. Depending on the digit it takes one to six messages\./);
});

test('without a tap there is little to read, no score, and one way to each drawing', () => {
  const words = plain(shown.replace(/<i style=[^>]+>\d<\/i>/g, ''));
  assert.ok(words.split(' ').filter(Boolean).length < 100, `${words.split(' ').length} words`);
  assert.doesNotMatch(plain(section().html), /%|\d,\d{3}|fewer|better|wins?\b|beats?\b|accura/i);
  const ways = (html) => [...html.matchAll(/<a\b[^>]*href="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual([ways(shown), ways(exact)], [['?demo=mnist#lab', '?demo=mnist#policy-tree'], ['?demo=mnist#lab-prompt']]);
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

test('both sides play once in view and again on the button, and stand still when motion is reduced', () => {
  const mounted = (still) => {
    const names = new Set(), heard = {}, watched = [];
    let plays = 0, seen = null;
    const add = (name) => { names.add(name); plays += name === 'is-playing'; };
    const pair = { offsetWidth: 1, querySelectorAll: () => [], classList: { add, remove: (...all) => all.forEach((n) => names.delete(n)) } };
    const button = { addEventListener: (type, act) => { heard[type] = act; } };
    class IntersectionObserver {
      constructor(act) { seen = act; }
      observe(one) { watched.push(one); }
    }
    class ResizeObserver { observe(one) { watched.push(one); } }
    const window = { rushShell: { still: () => still }, IntersectionObserver, ResizeObserver, requestAnimationFrame: () => 1 };
    runInNewContext(read('graph-or-tree.js'), { window, IntersectionObserver, ResizeObserver, performance });
    window.rushGraphOrTree.mount({ querySelector: (what) => ({ '.gt': pair, '.gt-play': button })[what] });
    return { names, watched, press: () => heard.click(), see: (isIntersecting) => seen([{ isIntersecting }]), get plays() { return plays; } };
  };
  const film = mounted(false);
  assert.deepEqual([[...film.names], film.plays], [['is-waiting'], 0]);
  film.see(false);
  assert.deepEqual([[...film.names], film.plays], [['is-waiting'], 0]);
  film.see(true);
  assert.deepEqual([[...film.names], film.plays], [['is-playing'], 1]);
  film.see(false);
  film.see(true);
  assert.equal(film.plays, 1, 'back in view, the finished pictures stay');
  film.press();
  assert.deepEqual([[...film.names], film.plays], [['is-playing'], 2]);
  const calm = mounted(true);
  assert.deepEqual([calm.names.size, calm.watched.length], [0, 0], 'nothing is hidden, watched or lit');
  const css = read('graph-or-tree.css'), moving = css.slice(css.indexOf('@media (prefers-reduced-motion:no-preference)'));
  assert.doesNotMatch(css.slice(0, css.indexOf(moving)), /is-waiting|is-playing|animation/);
  assert.match(moving, /prefers-reduced-motion:reduce\) \{\s*\.gt-play \{display:none/);
});

test('the parts and the lights keep the same time', () => {
  const [, first, read_, step] = /const FIRST = (\d+), READ = (\d+), STEP = (\d+),/.exec(read('graph-or-tree.js')).map(Number);
  assert.deepEqual([...tree.matchAll(/<li style="--at:([\d.]+)">/g)].map((m) => Math.round(m[1] * 1000)), [first, first + step, first + 2 * step]);
  assert.match(tree, new RegExp(`class="gt-end gt-part" style="--at:${(first + 3 * step) / 1000}"`));
  const css = read('graph-or-tree.css'), second = (ms) => String(ms / 1000).replace(/^0/, '').replace('.', '\\.');
  // An answer comes in just before its light arrives. Then the line goes along with the digit.
  assert.match(css, new RegExp(`\\.gt-said \\{animation:[^}]*\\+ ${second(read_ - 120)}s\\)`));
  assert.match(css, new RegExp(`li::after \\{animation:[^}]*\\+ ${second(read_ + 70)}s\\)`));
  // The number of messages counts along with the questions.
  assert.match(css, new RegExp(`gt-count ${second(first + 2 * step)}s step-end`));
  assert.match(css, new RegExp(`::before \\{animation:gt-number ${second(first + step)}s\\}`));
  assert.match(css, new RegExp(`::after \\{animation:gt-number ${second(step)}s ${second(first + step)}s\\}`));
  assert.match(tree, /data-first="1 message" data-then="2 messages">3 messages</);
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

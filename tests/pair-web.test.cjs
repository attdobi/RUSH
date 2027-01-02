'use strict';
// The digit graph that grew on a second look, drawn as pairs of digits (web/pair-web.js).
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const source = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');
const ROOT = 'MD.root', STEPS = ['v5.0', 'v5.1', 'v5.2'];
let made = 0;
const cases = (label, many) => Array.from({ length: many }, () => ({ src: `data/c${(made += 1)}.png`, label }));
const root = { id: ROOT, title: 'Read the digit', parent: null, examples: [] };
const digits = [...'0123456789'].map((label) => ({ id: `MD.digit.${label}`, title: `Digit ${label}`, parent: ROOT, examples: [] }));
const pair = (low, high, ...examples) => ({ id: `MD.boundary.${low}_vs_${high}`, title: `${low} or ${high}`, parent: ROOT, examples: examples.flat() });
const line = (low, high, n) => ({ id: `MD.boundary.${low}_vs_${high}.line_${n}`, title: `${low} or ${high}, line ${n}`, parent: `MD.boundary.${low}_vs_${high}`, examples: [] });
const PAIRS = [pair(4, 9, cases('9', 180), cases('4', 220)), pair(3, 5, cases('3', 100), cases('5', 46)), pair(3, 8, cases('8', 60)), pair(2, 7, cases('2', 100)), pair(1, 7, cases('1', 9), cases('7', 90)),
  pair(0, 6, cases('0', 3)), pair(0, 1, cases('0', 1)), pair(0, 9, cases('9', 2)), pair(8, 9, cases('8', 20)), pair(5, 6, cases('5', 20)), pair(0, 5, cases('0', 1)), pair(1, 6, cases('6', 4))];
// A line comes before its pair in the files, because they are read by name.
const GRAPHS = [[root, ...digits], [root, ...PAIRS, ...digits], [root, line(4, 9, 2), line(4, 9, 1), line(3, 5, 1), ...PAIRS, ...digits]];
const linksOf = (nodes) => nodes.flatMap((node) => {
  const [, low, high] = /^MD\.boundary\.(\d)_vs_(\d)$/.exec(node.id) || [];
  return low ? [[node.id, `MD.digit.${low}`], [node.id, `MD.digit.${high}`]] : node.parent ? [[node.id, node.parent]] : [];
});

function load() {
  const window = {};
  for (const name of ['study-format.js', 'pair-web.js']) runInNewContext(source(name), { window, Intl, encodeURIComponent });
  return window.rushPairWeb;
}
// What policy-graph.js does with a graph of the page.
function build(web, at, nodes = GRAPHS[at], area = 'MNIST_Digits') {
  const woven = web.weave({ area, version: STEPS[at], nodes }, STEPS);
  if (!woven) return null;
  const before = new Set(at ? GRAPHS[at - 1].map((node) => node.id) : []);
  const model = { web: woven, nodes: nodes.map((node) => ({ ...node, pictures: node.examples, isNew: !before.has(node.id) })) };
  const links = new Map(linksOf(nodes).map(([from, to]) => [`${from}>${to}`, { key: `${from}>${to}`, sourceId: from, targetId: to, kind: 'cross-family' }]));
  web.extend({ nodes: model.nodes, links }, woven, ROOT);
  model.links = [...links.values()];
  return model;
}
// The page reads every step before it draws them one after another.
const all = (web) => { GRAPHS.forEach((nodes, i) => web.weave({ area: 'MNIST_Digits', version: STEPS[i], nodes }, STEPS)); return STEPS.map((_, at) => build(web, at)); };
const one = (model, id) => model.nodes.find((node) => node.id === id);

test('only a digit graph of pairs is drawn this way, and its first step too once a later one is known', () => {
  const web = load();
  assert.equal(build(web, 0), null, 'ten digits alone, and no later step is known');
  assert.ok(build(web, 1));
  assert.ok(build(web, 0), 'now the step before the first pair is drawn the same way');
  assert.equal(load().weave({ area: 'Generative_AI', version: 'v5.1', nodes: GRAPHS[1] }, STEPS), null);
  const strict = (nodes) => load().weave({ area: 'MNIST_Digits', version: 'v5.1', nodes }, STEPS);
  assert.equal(strict([...GRAPHS[1], { id: 'MD.exception.seven', title: 'x', examples: [] }]), null, 'a graph with any other rule keeps its own drawing');
  assert.equal(strict([root, ...digits, pair(4, 9)]), null, 'pairs without labeled digits are an older graph');
  assert.equal(strict([root, ...PAIRS, ...digits.slice(1)]), null, 'every digit has its place in the ring');
  assert.equal(strict([root, ...digits, ...PAIRS, line(2, 3, 1)]), null, 'a line needs its pair');
});

test('each node says what it is, and a link is as wide as its digit has hard cases', () => {
  const web = load(), model = all(web)[2], kinds = (kind) => model.nodes.filter((node) => node.kind === kind);
  assert.equal(kinds('answer').length, 10);
  assert.equal(kinds('pair').length, 12);
  assert.equal(one(model, 'MD.boundary.4_vs_9').words.map((node) => node.number).join(), '1,2');
  assert.deepEqual(model.nodes.slice(-3).map((node) => node.kind), ['line', 'line', 'line'], 'a page lies above its pair, or nobody could choose it');
  assert.ok(model.nodes.every((node) => !node.pictures.length), 'policy-graph.js draws no picture beside them');
  const tone = (from, to) => model.links.find((link) => link.sourceId === from && link.targetId === to).tone;
  assert.equal(tone('MD.boundary.4_vs_9', 'MD.digit.4'), 'flow-5');
  assert.equal(tone('MD.boundary.3_vs_8', 'MD.digit.3'), 'flow-0', 'no 3 was in doubt with an 8');
  assert.equal(tone('MD.boundary.0_vs_1', 'MD.digit.0'), 'flow-1', 'one case still shows');
  assert.equal(tone('MD.digit.4', ROOT), 'is-bare');
  assert.equal(tone('MD.boundary.4_vs_9.line_1', 'MD.boundary.4_vs_9'), 'is-bare');
  assert.equal(one(model, 'MD.boundary.4_vs_9').spoken, '4 or 9: 400 hard cases, 2 lines in words');
});

test('nothing touches, on a phone or a computer, and everything keeps its place while the graph grows', () => {
  const web = load(), models = all(web);
  for (const [width, height] of [[350, 420], [362, 532], [683, 580], [820, 610], [1300, 760]]) {
    const layouts = models.map((model) => web.layout(model, width, height, ROOT)), { pos } = layouts.at(-1);
    const balls = models.at(-1).nodes.filter((node) => node.kind !== 'line').map((node) => ({ id: node.id, ...pos.get(node.id) }));
    balls.forEach((a, i) => {
      assert.ok(a.x - a.r >= 0 && a.x + a.r <= width && a.y - a.r >= 0 && a.y + a.r <= height, `${a.id} inside ${width}x${height}`);
      for (const b of balls.slice(i + 1)) assert.ok(Math.hypot(a.x - b.x, a.y - b.y) >= a.r + b.r, `${a.id} and ${b.id} touch at ${width}x${height}`);
    });
    for (const layout of layouts) for (const [id, { x, y }] of layout.pos) if (!/line_/.test(id)) assert.deepEqual([x, y], [pos.get(id).x, pos.get(id).y], `${id} moved`);
    const names = balls.filter((ball) => ball.label).map(({ x, y, label: { box } }) => ({ x: x + box.x, y: y + box.y, w: box.w, h: box.h }));
    names.forEach((a, i) => names.slice(i + 1).forEach((b) => assert.ok(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y, `two names touch at ${width}x${height}`)));
    assert.equal(names.length > 8, width >= 560, 'a phone has no room for names');
  }
});

test('each dot is one labeled digit, on the side of its right answer', () => {
  const web = load(), model = all(web)[1], { pos } = web.layout(model, 820, 610, ROOT);
  for (const node of model.nodes.filter((item) => item.kind === 'pair')) {
    const [low, high] = node.between.map((label) => pos.get(`MD.digit.${label}`)), many = node.between.map((label) => node.cases.filter((item) => item.label === label).length);
    assert.deepEqual(node.halves.map((half) => half.length), many, node.title);
    const side = ([x, y]) => x * (low.x - high.x) + y * (low.y - high.y), mean = (half) => half.reduce((sum, dot) => sum + side(dot), 0) / half.length;
    if (many[0] && many[1]) assert.ok(mean(node.halves[0]) > mean(node.halves[1]), node.title);
    assert.ok(node.halves.flat().every(([x, y]) => Math.hypot(x, y) <= pos.get(node.id).r + 4), `the dots of ${node.title} stay on their plate`);
  }
});

test('the two links of a pair meet at its edge and lead to its two digits', () => {
  const web = load(), model = all(web)[1], layout = web.layout(model, 820, 610, ROOT), at = (id) => { const node = one(model, id), { x, y } = layout.pos.get(id); return { ...node, x, y }; };
  const pairAt = at('MD.boundary.4_vs_9');
  for (const id of ['MD.digit.4', 'MD.digit.9']) {
    const digit = at(id), link = model.links.find((item) => item.sourceId === pairAt.id && item.targetId === id), way = web.layout(model, 820, 610, ROOT).path(link, pairAt, digit, layout);
    const [x0, y0, , , x1, y1] = way.match(/-?[\d.]+/g).map(Number);
    assert.ok(Math.hypot(x0 - digit.x, y0 - digit.y) < 1, way);
    assert.ok(Math.abs(Math.hypot(x1 - pairAt.x, y1 - pairAt.y) - pairAt.r - 5) < 1, way);
  }
});

test('the cards say what is on record and nothing more', () => {
  const web = load(), model = all(web)[2], html = (id) => web.card(model, id).html.replace(/\s+/g, ' ');
  assert.match(html('MD.boundary.4_vs_9'), /4 or 9<\/h3>.*On 400 training digits that are a 4 or a 9, the model was in doubt between the two\. When a new digit is in the same doubt, the model is asked again, next to the labeled digits of both answers that look most like it\. They are picked from all training digits, not only from the ones below\..*2 lines in words, read each time.*data-rule-words="MD\.boundary\.4_vs_9\.line_1".*line_2.*220 are a 4.*208 more.*180 are a 9.*168 more.*data-whole-record="MD\.boundary\.4_vs_9"/);
  assert.equal(html('MD.boundary.4_vs_9').match(/<img /g).length, 400, 'every hard case is there, most of them in a fold');
  assert.match(html('MD.boundary.3_vs_8'), /On 60 training digits that are a 3 or an 8, .*None of them is a 3\..*60 are an 8/);
  assert.doesNotMatch(html('MD.boundary.3_vs_8'), /in words/);
  assert.match(html('MD.boundary.0_vs_1'), /On 1 training digit that is a 0 or a 1, the model was in doubt .*1 is a 0/);
  assert.match(html('MD.boundary.4_vs_9.line_2'), /For 4 or 9.*data-rule-words="MD\.boundary\.4_vs_9\.line_2".*data-node-id="MD\.boundary\.4_vs_9".*400 hard cases/);
  assert.match(html('MD.digit.9'), /The answer 9.*The hard cases between a 9 and another digit, the pair with the most first:.*4 or 9.*400 hard cases, 2 lines in words.*8 or 9.*20 hard cases.*0 or 9.*2 hard cases/);
  assert.equal(web.card(model, ROOT), null);
  assert.equal(web.card(null, ROOT), null);
  assert.match(web.card(all(web)[0], 'MD.digit.9').html, /No doubt between a 9 and another digit is on record in this step\./);
  assert.match(web.tip(one(model, 'MD.boundary.3_vs_5')), />3 or 5: 146 hard cases, a line in words</);
  assert.match(web.tip(one(model, 'MD.boundary.4_vs_9.line_1')), />A line in words for 4 or 9</);
});

test('the line under the drawing says what the step added', () => {
  const web = load(), models = all(web), note = (at) => web.note(models[at], STEPS, at);
  assert.match(note(0), /The simple question\.<\/b> Ten answers are possible, and nothing is learned yet\./);
  assert.match(note(1), /Step 1 of 2\.<\/b> A digit in doubt between two answers is asked again\. The run added 856 hard cases for 12 pairs of digits\.$/);
  assert.match(note(2), /Step 2 of 2\.<\/b> The run added 3 lines in words, for 4 or 9 and 3 or 5\.$/);
  assert.match(web.note(models[2], ['v9.9'], -1), /^A digit in doubt .* Here are 856 hard cases for 12 pairs of digits and 3 lines in words\.$/, 'a version without its run');
  assert.match(web.exampleLink(models[2]), /data-example-digit="MD\.boundary\.4_vs_9">See the hard cases of 4 or 9 /);
  assert.equal(web.exampleLink(models[0]), '');
});

test('the side panel lists the pairs with the most hard cases first', () => {
  const web = load(), models = all(web), html = web.panel(models[2], 'Which digit?').replace(/\s+/g, ' ');
  assert.match(html, /Which digit\?.*4 or 9<\/button><span>400 hard cases, 2 lines in words.*3 or 5.*146 hard cases, a line in words.*2 or 7.*4 more pairs/);
  assert.match(html, /<h3>Where the model was in doubt<\/h3>.*Then the model is asked again, next to the labeled digits of both answers that look most like it, and with the lines in words for that pair\..*its digits and its lines\./);
  // Without a kept line nothing of the graph goes along, and nothing promises one.
  const bare = web.panel(models[1], 'Which digit?').replace(/\s+/g, ' ');
  assert.match(bare, /look most like it\.<\/p>.*Choose a pair to see its digits\.<\/p>/);
  assert.doesNotMatch(bare, /learned|in words|its lines/);
  assert.match(web.panel(models[0], 'Which digit?'), /<h3>What the model learned<\/h3>.*Nothing yet\. The model gets only this question\./s);
});

test('with a line, its pair and the two digits are lit', () => {
  const web = load(), model = all(web)[2], [keys, ids] = web.reach(model, 'MD.boundary.3_vs_5.line_1');
  assert.ok(keys.has('MD.boundary.3_vs_5>MD.digit.3') && keys.has('MD.boundary.3_vs_5>MD.digit.5') && !keys.has('MD.boundary.4_vs_9>MD.digit.4'));
  assert.ok(['MD.boundary.3_vs_5', 'MD.digit.3', 'MD.digit.5'].every((id) => ids.includes(id)));
  assert.deepEqual([...web.reach(model, 'MD.digit.3')[0]], []);
});

test('the graph view asks for the pairs before the single digits, which would take every pair for a step', () => {
  const view = source('policy-graph.js'), page = source('index.html');
  assert.match(view, /\[window\.rushPairWeb, window\.rushDigitWeb\]/);
  assert.ok(page.indexOf('pair-web.js') > 0 && page.indexOf('pair-web.js') < page.indexOf('policy-graph.js'), 'the page loads it before the graph view');
  assert.ok(page.includes('pair-web.css'));
});

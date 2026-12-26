'use strict';
// The digit graph with every labeled digit as a node (web/digit-web.js).
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const source = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');
const ROOT = 'MD.root', digit = (n, label, read = label, sure = 0.9) => ({ src: `data/d${n}.png`, label, read, sure });
const rule = (n, title, examples) => ({ id: `MD.learned.rule_00${n}`, title, examples });
const words = rule(1, 'A trailing foot', [digit(1, '8', '2'), digit(2, '2')]);
const first = rule(2, 'Misread: 8 as 2', ['8', '8', '8', '8', '5', '0', '6', '4', '4', '7'].map((label, i) => digit(10 + i, label, '2')));
const second = rule(3, 'Misread: 9 as 7', [...['9', '9', '7', '4', '5'].map((label, i) => digit(30 + i, label, '1')), digit(10, '8', '2')]);
const root = { id: ROOT, title: 'Read the digit', examples: [] };
const STEPS = ['v1.0', 'v1.1', 'v1.2', 'v1.3'], graphs = [[root], [root, words], [root, words, first], [root, words, first, second]];

function load() {
  const window = {};
  for (const name of ['study-format.js', 'digit-web.js']) runInNewContext(source(name), { window, Intl, encodeURIComponent });
  return window.rushDigitWeb;
}
function build(web, at, area = 'MNIST_Digits') {
  const woven = web.weave({ area, version: STEPS[at], nodes: graphs[at] }, STEPS);
  if (!woven) return null;
  const model = { web: woven, nodes: graphs[at].map((node) => ({ ...node })), links: [] };
  web.extend(model, woven, ROOT, (from, to, kind, tone) => model.links.push({ key: `${from}>${to}>${kind}`, sourceId: from, targetId: to, kind, tone }));
  return model;
}
// The page reads every step before it draws them one after another.
const all = (web) => { graphs.forEach((nodes, i) => web.weave({ area: 'MNIST_Digits', version: STEPS[i], nodes }, STEPS)); return STEPS.map((_, at) => build(web, at)); };

test('each labeled digit is one node, tied to its step, its right answer and what the model had read', () => {
  const web = load(), model = all(web).at(-1), digits = model.nodes.filter((node) => node.kind === 'labeled');
  assert.equal(digits.length, 17, '2 + 10 + 6, one of them shown by two steps');
  assert.equal(model.nodes.filter((node) => node.kind === 'answer').length, 10);
  assert.deepEqual(model.nodes.filter((node) => node.kind === 'change').map((node) => [node.order, node.inWords, node.digits.length]), [[1, true, 2], [2, false, 10], [3, false, 6]]);
  const from = (n) => model.links.filter((link) => link.sourceId === `digit:d${n}`).map((link) => `${link.kind} ${link.targetId}`);
  assert.deepEqual(from(1), ['teaches answer:8', 'misread answer:2']);
  assert.deepEqual(from(2), ['teaches answer:2'], 'a digit that was read right has no wrong answer');
  assert.equal(model.links.filter((link) => link.kind === 'shows' && link.targetId === 'digit:d10').length, 2);
});

test('a set of the surest mistakes is no rule in words', () => {
  // The title that pipeline/experiment/rule_pool.py gives it.
  const web = load(), sure = rule(1, 'Misread: the surest mistakes', Array.from({ length: 12 }, (_, i) => digit(50 + i, String(i % 10), '3')));
  const woven = web.weave({ area: 'MNIST_Digits', version: 'v2.0', nodes: [root, sure] }, ['v2.0']);
  assert.ok(woven);
  const model = { web: woven, nodes: [{ ...root }, { ...sure }], links: [] };
  web.extend(model, woven, ROOT, () => {});
  assert.deepEqual(model.nodes.filter((node) => node.kind === 'change').map((node) => [node.inWords, node.digits.length]), [[false, 12]]);
});

test('only a digit graph with enough labeled digits is drawn this way', () => {
  const web = load();
  assert.equal(build(web, 1), null, 'one rule with two digits, and no later step is known');
  assert.equal(web.weave({ area: 'Generative_AI', version: 'v1.3', nodes: graphs[3] }, STEPS), null);
  assert.equal(web.weave({ area: 'MNIST_Digits', version: 'v9.9', nodes: [rule(1, 'x', Array.from({ length: 20 }, (_, i) => digit(i, 'gen_ai')))] }, ['v9.9']), null);
  all(web);
  assert.ok(build(web, 0), 'once the last step is known, the first ones are drawn the same way');
});

test('no picture touches another, on a phone or a computer, and each keeps its place while the graph grows', () => {
  const web = load(), models = all(web);
  for (const [width, height] of [[350, 420], [362, 532], [700, 530], [820, 610]]) {
    const layouts = models.map((model) => web.layout(model, width, height, ROOT)), { pos } = layouts.at(-1), size = models.at(-1).nodes[1].size;
    const digits = models.at(-1).nodes.filter((node) => node.kind === 'labeled').map((node) => pos.get(node.id));
    digits.forEach((a, i) => {
      assert.ok(a.x - size / 2 >= 0 && a.x + size / 2 <= width && a.y - size / 2 >= 0 && a.y + size / 2 <= height, `inside ${width}x${height}`);
      for (const b of digits.slice(i + 1)) assert.ok(Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y)) >= size, `two pictures touch at ${width}x${height}`);
    });
    for (const layout of layouts) for (const [id, { x, y }] of layout.pos) if (/^(digit|answer):/.test(id)) assert.deepEqual([x, y], [pos.get(id).x, pos.get(id).y], `${id} moved`);
  }
});

test('the cards say what is on record and nothing more', () => {
  const web = load(), model = all(web).at(-1), html = (id) => web.card(model, id).html.replace(/\s+/g, ' ');
  assert.match(html('digit:d1'), /This is an 8.*The model once read it as <b class="web-wrong">2<\/b>, 90% sure \(dashed line\)\. Now it gets this picture, labeled 8, with every new digit\..*Step 1: a rule in words/);
  assert.doesNotMatch(html('digit:d2'), /dashed line/);
  assert.match(html('digit:d2'), /This is a 2.*The model had read it right, 90% sure\. Now it gets this picture, labeled 2, with every new digit\./);
  assert.match(html('digit:d10'), /Step 2: 10 labeled digits.*Step 3: 6 labeled digits/);
  assert.match(html('answer:2'), /1 labeled digit shows the model what a 2 can look like.*11 others were read as 2/);
  assert.match(html('answer:3'), /No labeled digit shows a 3\./);
  assert.match(html(words.id), /A rule in words.*data-rule-words="MD\.learned\.rule_001".*Its 2 labeled digits/);
  assert.match(html(first.id), /10 labeled digits.*This step has no words/);
  assert.equal(web.card(model, ROOT), null);
  assert.equal(web.card({ nodes: [] }, 'digit:d1'), null, 'every other graph keeps its own cards');
  // A run without a record of the answers still names the digit.
  Object.assign(model.nodes.find((node) => node.id === 'digit:d2'), { read: undefined, sure: undefined });
  assert.doesNotMatch(html('digit:d2'), /had read|sure/);
  assert.match(web.tip(model.nodes.find((node) => node.id === 'digit:d1')), />An 8, read as 2</);
  assert.match(web.tip(model.nodes.find((node) => node.id === first.id)), />Step 2: 10 labeled digits</);
});

test('the line under the drawing leads to a digit of this step that was once misread, an 8 taken for a 2 first', () => {
  const web = load(), models = all(web), graph = models[3], digits = graph.web.digits;
  assert.equal(web.exampleLink(models[0]), '', 'the question alone shows no digit');
  assert.match(web.exampleLink(models[1]), /data-example-digit="digit:d1">See an 8 once read as 2 /);
  digits.unshift(digits.pop());
  assert.notEqual(digits[0].label, '8');
  assert.match(web.exampleLink(graph), /See an 8 once read as 2 /);
  for (const one of digits) if (one.label === '8') one.read = '8';
  assert.match(web.exampleLink(graph), new RegExp(`data-example-digit="${digits[0].id}">See a ${digits[0].label} once read as ${digits[0].read} `));
  for (const one of digits) one.read = one.label;
  assert.equal(web.exampleLink(graph), '', 'nothing was misread');
});

test('the line under the drawing counts each digit once', () => {
  const web = load(), models = all(web), line = (at) => web.note(models[at], STEPS, at);
  assert.match(line(0), /The simple question\.<\/b> Ten answers are possible, and nothing is learned yet\./);
  assert.match(line(1), /Step 1 of 3\.<\/b> The run added a rule in words, with 2 labeled digits\.$/);
  assert.match(line(2), /Step 2 of 3\.<\/b> The run added 10 labeled digits\. Now 12 in all\.$/);
  assert.match(line(3), /Step 3 of 3\.<\/b> The run added 6 labeled digits, 1 of them already there\. Now 17 in all\.$/);
  assert.match(web.panel(models[3], 'Which digit?'), /Which digit\?.*A rule in words.*10 labeled digits.*6 labeled digits.*More, from what it still misread/s);
});

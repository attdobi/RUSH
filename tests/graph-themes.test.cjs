'use strict';
// A graph with themes (pipeline/experiment/graph_themes.py) on the page: the list "What the judges read" has to
// follow the text that kg_label.task_with_rules gives the judges. tests/test_graph_themes.py holds that text.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const read = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');

function page() {
  const window = { addEventListener() {} };
  runInNewContext(read('policy-graph.js'), { window, document: { querySelector: () => null, addEventListener() {} }, rushApiOnReady() {} });
  return window.rushPolicyGraph;
}

const node = (id, title, parent, more = {}) => ({ id, title, parent, node_type: 'category', polarity: 'mixed', ...more });
const link = (source, edge_type, target) => ({ source, edge_type, target });
const root = { id: 'MD.root', node_type: 'root', title: 'Which digit?', parent: null };
const rule = (n) => `MD.learned.rule_00${n}`, theme = (n) => `MD.learned.theme_00${n}`;
// As the server sends it: by ID, so the rules come before the themes.
const digits = {
  nodes: [root, node(rule(1), 'Closed top', theme(9)), node(rule(2), 'Bar at the top', theme(1)),
    node(rule(3), 'Pen that slips', theme(9), { node_type: 'exception' }), node(rule(4), 'Straight back', theme(9)),
    ...[1, 4, 7, 9].map((n) => node(theme(n), `Digit ${n}`, 'MD.root'))],
  edges: [link(rule(1), 'confused_with', theme(4)), link(rule(2), 'confused_with', theme(7)), link(rule(3), 'exception_to', rule(1)),
    link(rule(4), 'confused_with', theme(4)), link(rule(4), 'boundary_with', rule(1))]
};

test('themes come by number, and an exception right below the rule that it limits', () => {
  const G = page();
  const said = G.readingOrder(digits).map(({ theme: t, rules }) => [t.title, ...rules.flatMap((r) => [r.node.title, ...r.exceptions.map((e) => `  ${e.node.title}`)])]);
  assert.deepEqual(JSON.parse(JSON.stringify(said)), [['Digit 1', 'Bar at the top'], ['Digit 9', 'Closed top', '  Pen that slips', 'Straight back']],
    'a digit that is only named by a link has no heading of its own');
});

test('a digit rule opens with the two digits that it tells apart', () => {
  const G = page();
  assert.deepEqual([1, 2, 3].map((n) => G.leadOf(digits, digits.nodes[n])), ['9 or 4: ', '1 or 7: ', '']);
  const photos = { nodes: [node('GA.learned.rule_001', 'Merged fingers', 'GA.learned.theme_001'), node('GA.learned.theme_001', 'People', 'GA.root')], edges: [] };
  assert.equal(G.leadOf(photos, photos.nodes[0]), '');
});

test('a theme is a kind of its own, and every other node keeps the one it had', () => {
  const G = page();
  assert.deepEqual(['MD.learned.theme_004', 'GA.learned.theme_012'].map((id) => G.nodeKind({ id, node_type: 'category' })), ['theme', 'theme']);
  assert.deepEqual([{ id: 'GA.learned.rule_001', node_type: 'category', polarity: 'negative' }, { id: 'GA.learned.rule_002', node_type: 'exception' },
    { id: 'MD.digit.4', node_type: 'digit_class' }, { id: 'GA.learned.cluster_001', node_type: 'category' }, root].map(G.nodeKind),
  ['negative', 'exception', 'positive', 'positive', 'root']);
  assert.equal(G.kindLabel('theme'), 'theme');
  for (const file of ['policy.css', 'graph-glow.css']) assert.match(read(file), /\.kind-theme\b[^{]*\{--node-color:/);
});

test('without themes nothing is sorted again: the rules stay in the order of their files', () => {
  const G = page();
  const flat = { nodes: [root, ...[1, 2, 3].map((n) => node(rule(n), `Rule ${n}`, 'MD.root'))], edges: [link(rule(3), 'exception_to', rule(1))] };
  const source = read('policy-graph.js');
  assert.match(source, /if \(hasThemes\(payload\)\) readingOrder/);
  assert.match(source, /if \(hasThemes\(currentPayload\)\) return/);
  assert.equal(flat.nodes.some((n) => G.nodeKind(n) === 'theme'), false);
});

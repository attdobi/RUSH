'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { shortest } = require('../web/graph-path.js');

const link = (sourceId, targetId, type = 'related') => Object.freeze({ sourceId, targetId, type });

test('walks either way and preserves link identity and direction in traversal order', () => {
  const a = link('B', 'A', 'subtype_of'), b = link('B', 'C', 'confused_with');
  const edges = Object.freeze([b, a]);
  const path = shortest(edges, 'A', 'C');
  assert.equal(path[0], a);
  assert.equal(path[1], b);
  assert.deepEqual(shortest(edges, 'C', 'A'), [b, a]);
});

test('uses the fewest hops and breaks ties by input order, including parallel edges', () => {
  const first = link('A', 'C'), last = link('C', 'D');
  const edges = [first, link('C', 'A', 'related_to'), link('A', 'B'), link('B', 'D'), last];
  assert.deepEqual(shortest(edges, 'A', 'D'), [first, last]);
  const direct = link('D', 'A');
  assert.deepEqual(shortest([...edges, direct], 'A', 'D'), [direct]);
});

test('distinguishes a zero-length path from missing or disconnected nodes despite cycles', () => {
  const edges = [link('A', 'A'), link('A', 'B'), link('B', 'C'), link('C', 'A'), link('X', 'Y')];
  assert.deepEqual(shortest([], 'A', 'A'), []);
  assert.equal(shortest(edges, 'A', 'X'), null);
  assert.equal(shortest(edges, 'missing', 'A'), null);
});

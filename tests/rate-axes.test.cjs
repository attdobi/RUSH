'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { parse, percent, digits, scale } = require('../web/rate-axes.js');

function checkTicks(axis, intervals) {
  const { min, max, ticks, labels } = axis;
  assert.ok(0 <= min && min < max && max <= 1);
  assert.ok(ticks.length >= 2 && ticks.length <= intervals + 1);
  assert.equal(ticks[0], min);
  assert.equal(ticks.at(-1), max);
  assert.equal(axis.fraction(min), 0);
  assert.equal(axis.fraction(max), 1);
  assert.equal(labels.length, ticks.length);
  assert.equal(new Set(labels).size, labels.length, labels.join(', '));
  ticks.forEach((tick, i) => {
    assert.ok(axis.contains(tick));
    if (i) assert.ok(tick > ticks[i - 1]);
    assert.match(labels[i], /^\d+(?:\.\d+)?%$/);
    assert.ok(Math.abs(parseFloat(labels[i]) - 100 * tick) < 1e-8, labels[i]);
  });
}

test('GenAI run 6 separates 59–63% misses while every panel FPR stays zero', () => {
  // The two paired gate readings are the before/after values at iterations 4 and 6.
  const misses = [.40, .37, .41, .41].map(recall => 1 - recall);
  const x = scale([0, 0, 0, 0], null, 4);
  const y = scale(misses, null, 5);
  checkTicks(x, 4);
  checkTicks(y, 5);
  assert.equal(x.min, 0);
  assert.ok(misses.every(y.contains));
  assert.ok(y.fraction(.63) - y.fraction(.59) >= .5);
  assert.deepEqual(scale([...misses].reverse(), null, 5).ticks, y.ticks);
});

test('Auto resolves small changes around a nonzero false positive rate', () => {
  const rates = [.0003125, .0003126];
  for (const count of [3, 4, 6]) {
    const axis = scale(rates, null, count);
    checkTicks(axis, count);
    assert.ok(rates.every(axis.contains));
    assert.ok(axis.fraction(rates[1]) - axis.fraction(rates[0]) > .3);
  }
});

test('Auto stays bounded for constant, empty and boundary data', () => {
  for (const value of [0, .0000005, .59, .9999995, 1]) {
    const axis = scale([value, value], null, 4);
    checkTicks(axis, 4);
    assert.ok(axis.contains(value));
    assert.ok(axis.max - axis.min < .1);
  }
  for (const data of [[], [null, NaN, Infinity], [0, 1]]) {
    const axis = scale(data, null, 5);
    checkTicks(axis, 5);
    assert.deepEqual([axis.min, axis.max], [0, 1]);
  }
});

test('each manual range clips only its own axis and clearing restores Auto', () => {
  const rates = [[0, .0002, .0004], [.59, .60, .63]];
  const bounds = [parse('.01', '.03'), parse('59.5', '60.5')];
  const draw = limits => rates.map((values, i) => scale(values, limits[i], 4));
  const auto = draw([null, null]);
  for (const fixed of [0, 1]) {
    const limits = [null, null];
    limits[fixed] = bounds[fixed];
    const axes = draw(limits);
    const axis = axes[fixed];
    checkTicks(axis, 4);
    assert.deepEqual(axes[1 - fixed].ticks, auto[1 - fixed].ticks);
    assert.deepEqual([axis.min, axis.max], [bounds[fixed].min, bounds[fixed].max]);
    assert.deepEqual(rates[fixed].map(axis.contains), [false, true, false]);
    assert.ok(Math.abs(axis.fraction(rates[fixed][1]) - .5) < 1e-10);
    limits[fixed] = parse('', '  ');
    assert.equal(limits[fixed], null);
    assert.deepEqual(draw(limits)[fixed].ticks, auto[fixed].ticks);
  }
});

test('decimal percentages accept a comma or point and round-trip through the editor', () => {
  assert.deepEqual(parse(' 0,025 ', ' .15 '), { min: .00025, max: .0015 });
  assert.deepEqual(parse('0', '100'), { min: 0, max: 1 });
  for (const pair of [['0', '100'], ['.00000001', '.00000101'], ['58,025', '63.1']]) {
    const bounds = parse(...pair);
    assert.deepEqual(parse(percent(bounds.min), percent(bounds.max)), bounds);
  }
});

test('invalid, partial, reversed or too narrow limits fail before plotting', () => {
  for (const pair of [
    ['', '3'], ['0', ''], ['x', '3'], ['0', 'NaN'], ['0', 'Infinity'],
    ['1.2.3', '5'], ['0', '9%'], ['-1', '0'], ['0', '100.01'],
    ['8', '8'], ['5', '4'], ['0', '0.0000009']
  ]) assert.throws(() => parse(...pair), Error, pair.join(' to '));
});

test('the smallest allowed span has distinct percentage ticks at both boundaries', () => {
  for (const pair of [['0', '.000001'], ['99.999999', '100']]) {
    for (const count of [3, 4, 5, 6]) checkTicks(scale([], parse(...pair), count), count);
  }
});

test('precision preserves small changes and distinguishes them from zero', () => {
  for (const values of [[0, .000001, .0000011], [.0003125, .0003126], [.589999, .59]]) {
    const precision = digits(...values, null, NaN, values[0]);
    const labels = values.map(v => (100 * v).toFixed(precision));
    assert.equal(new Set(labels).size, values.length);
  }
  assert.equal(digits(0, .59, .6), 1);
});

test('table precision for recall preserves a tiny complementary missed rate', () => {
  const places = digits(.99999, .98);
  assert.equal(((1 - .99999) * 100).toFixed(places), '0.001');
});

// The bar under the graph and the tree of Prompt lab, and the three tabs above them.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const read = (file) => readFileSync(join(__dirname, '../web', file), 'utf8');

function element() {
  const heard = {}, classes = new Set();
  return {
    children: [], attributes: {}, style: { setProperty(name, value) { this[name] = value; } }, innerHTML: '', title: '',
    classList: { add: (name) => classes.add(name), toggle: (name, on) => (on ? classes.add(name) : classes.delete(name)), contains: (name) => classes.has(name) },
    setAttribute(name, value) { this.attributes[name] = value; },
    addEventListener(type, act) { heard[type] = act; },
    fire(type) { heard[type](); },
    focus() { this.focused = true; }
  };
}

function mounted() {
  const [play, track, full, input] = [element(), element(), element(), element()], calls = [];
  track.lastElementChild = input;
  const host = { ...element(), children: [play, track, full] };
  const window = {};
  runInNewContext(read('grow-bar.js'), { window, document: {} });
  const bar = window.rushGrowBar.mount(host, { what: 'tree', id: 'tv', onPlay: () => calls.push('play'), onPick: (at) => calls.push(at), onFull: () => calls.push('full') });
  return { bar, host, play, input, full, calls, hold: window.rushGrowBar.hold };
}

test('the bar steps through the growth, plays it and opens the full screen', () => {
  const { bar, host, play, input, full, calls } = mounted();
  bar.show({ steps: 6, index: 5, playing: false, name: 'Question 6' });
  assert.deepEqual([input.max, input.value, input.attributes['aria-valuetext']], ['5', '5', 'Question 6']);
  assert.match(play.innerHTML, /Watch it grow/);
  bar.show({ steps: 6, index: 2, playing: true });
  assert.match(play.innerHTML, /Pause/);
  assert.equal(play.attributes['aria-pressed'], 'true');
  assert.equal(input.attributes['aria-valuetext'], 'Step 3 of 6');
  input.value = '4'; input.fire('input'); play.fire('click'); full.fire('click');
  assert.deepEqual(calls, [4, 'play', 'full']);
  assert.equal(host.classList.contains('is-still'), false);
  bar.full(true);
  assert.equal(full.attributes['aria-label'], 'Leave the full screen');
});

test('one step has nothing to play, and a long growth gets a track without gaps', () => {
  const { bar, host } = mounted();
  bar.show({ steps: 1, index: 0, playing: false });
  assert.equal(host.classList.contains('is-still'), true);
  bar.show({ steps: 39, index: 38, playing: false });
  assert.deepEqual([host.classList.contains('is-still'), host.classList.contains('is-many')], [false, true]);
});

test('Escape leaves the full screen', () => {
  const { hold } = mounted();
  let left = 0;
  hold({ key: 'Escape', defaultPrevented: false, preventDefault() {} }, {}, () => { left += 1; });
  hold({ key: 'a' }, {}, () => { left += 1; });
  assert.equal(left, 1);
});

test('the opening view has three tabs, and every other part of the lab is one tap below Details', () => {
  const html = read('index.html');
  const row = (id) => [...html.split(`id="${id}"`)[1].split('</div>')[0].matchAll(/data-policy-mode="(\w+)"/g)].map((m) => m[1]);
  assert.deepEqual(row('policyMode'), ['graph', 'tree']);
  assert.match(html.split('id="policyMode"')[1].split('</div>')[0], /id="labDetails"/);
  assert.deepEqual(row('labParts'), ['history', 'rules', 'drafter', 'prompt', 'sandbox', 'runs']);
  assert.ok(html.indexOf('src="grow-bar.js') < html.indexOf('src="policy-graph.js') && html.includes('href="grow-bar.css'), 'the bar loads before the drawings that use it');
});

test('the part of the top bar that stays is measured, not its place before the scroll', () => {
  const window = {}, bar = { offsetHeight: 117 };
  runInNewContext(read('grow-bar.js'), { window, document: { querySelector: () => bar }, getComputedStyle: () => ({ top: '-58px' }) });
  assert.equal(window.rushGrowBar.barEnd(), 59);
});

test('a step of the graph without a known run is told by comparing it with the one before', () => {
  const source = read('policy-graph.js');
  const part = source.slice(source.indexOf('  function sinceTheStepBefore('), source.indexOf('  // The first use of the bar fetches'));
  const told = new Function('esc', `${part}; return sinceTheStepBefore;`)(String);
  const few = (what, all) => (all.length ? `${what} ${all.join(' and ')}` : '');
  const graph = (...names) => ({ nodes: names.map((name) => ({ id: name.toLowerCase(), title: name })) });
  const before = (...names) => ({ nodes: new Set(names.map((name) => name.toLowerCase())), names: new Map(names.map((name) => [name.toLowerCase(), name])) });
  assert.equal(told(graph('A', 'B'), before('A'), few), 'added “B”');
  assert.equal(told(graph('A', 'C'), before('A', 'B'), few), 'added “C” and took out “B”');
  assert.equal(told(graph('A'), before('A'), few), 'kept the same rules, though their wording can have changed');
  // A rule can keep its place in the graph and get a new name.
  const named = (...titles) => ({ nodes: titles.map((title, i) => ({ id: `r${i}`, title })) });
  const were = (...titles) => ({ nodes: new Set(titles.map((_, i) => `r${i}`)), names: new Map(titles.map((title, i) => [`r${i}`, title])) });
  assert.equal(told(named('A', 'New'), were('A', 'Old'), few), 'renamed “Old” to “New”');
  assert.equal(told(named('B', 'New', 'C'), were('A', 'Old'), few), 'added “C” and renamed 2 rules');
  // Not loaded yet, or told by the records of a run. A run that started elsewhere leaves out what went.
  assert.equal(told(graph('A'), undefined, few), '');
  assert.equal(told({ ...graph('A', 'B'), growth: { removed: [] } }, before('A'), few), '');
  assert.equal(told({ ...graph('A', 'B'), growth: { removed: [] } }, before('A', 'C'), few), 'took out “C”');
  assert.equal(told({ ...graph('A', 'B'), growth: { removed: ['c'] } }, before('A', 'C'), few), '');
});

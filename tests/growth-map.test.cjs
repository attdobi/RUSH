// The drawing of a run while it grows (web/growth-map.js): what it shows as kept, and where the dots go.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const window = { rushAudit: { ruleWords: (text) => `Said: ${text}` } };
runInNewContext(readFileSync(join(__dirname, '..', 'web', 'growth-map.js'), 'utf8'), { window });
const { graphSteps, treeSteps, draftList, layout, dial, SMALLEST } = window.rushGrowthMap;
const plain = (value) => JSON.parse(JSON.stringify(value));
const draft = (title, pass, reason) => ({ learned: [{ title, rule: `${title} rule` }], pass, reason });

test('a rule counts as kept only when its iteration was accepted', () => {
  const steps = plain(graphSteps({ cycles: [
    { k: 0, status: 'baseline' },
    { k: 1, status: 'accepted', draft_screen: { screens: [draft('A', false, 'worse'), draft('B', true, 'better')] } },
    { k: 2, status: 'skipped', draft_screen: { screens: [draft('C', true, 'better')] }, gate: { rule: { reason: 'no gain' } } },
    { k: 3, status: 'skipped', draft_screen: { screens: [] } },
    { k: 4, status: 'running' }] }));
  assert.deepEqual(steps.map((s) => s.k), [1, 2, 3, 4]);
  assert.deepEqual(steps[0].drafts.map((d) => [d.title, d.kept, d.passed, d.why]), [['A', false, false, 'Said: worse.'], ['B', true, true, '']]);
  assert.deepEqual(steps[1].drafts.map((d) => [d.kept, d.passed, d.why]), [[false, true, 'Said: no gain.']]);
  assert.equal(steps[2].note, 'No usable draft was written.');
  assert.equal(steps[3].note, 'This iteration is running now.');
});

test('a question counts as kept only when its split was accepted', () => {
  const candidates = [{ question: 'Q1', reject_reason: 'worse' }, { question: 'Q2' }];
  const steps = plain(treeSteps({ cycles: [
    { k: 1, splits: [{ status: 'accepted', chosen: { question: 'Q2' }, candidates }] },
    { k: 2, splits: [{ status: 'rejected', chosen: { question: 'Q2' }, candidates, reason: 'no gain' }] },
    { k: 3, note: 'no leaf left' }] }));
  assert.deepEqual(steps.map((s) => s.drafts.map((d) => [d.text, d.kept, d.passed])),
    [[['Q1', false, false], ['Q2', true, true]], [['Q1', false, false], ['Q2', false, true]], []]);
  assert.equal(steps[1].drafts[1].why, 'Said: no gain.');
  assert.equal(steps[2].note, 'Said: no leaf left.');
  assert.deepEqual(plain(treeSteps(null)), []);
});

// Twelve writers a step: a pool of drafts, of which a step checks the best, also from an earlier step.
const pooled = (id, step, status, tried, trial) => ({ rule_id: id, title: `Check ${id}`, rule: `${id} rule`, step, status, tried, trial: { fixed: 9, broke: 1, broke_in_all: 3.8, net: 5, n_images: 240, ...trial } });
test('a pooled draft stands where it was written, and a kept one where it was kept', () => {
  const steps = plain(graphSteps({ pool_min_net: 3,
    pool: [pooled('a', 1, 'ranked', []), pooled('b', 1, 'kept', [{ step: 2, outcome: 'kept' }]), pooled('c', 1, 'refused in training', [{ step: 1, outcome: 'refused in training' }]),
      pooled('d', 1, 'refused at validation', [{ step: 3, outcome: 'refused at validation' }], { broke: 0 }), pooled('e', 1, 'ranked', [], { net: -7 })],
    cycles: [{ k: 0 }, { k: 1, status: 'skipped', draft_screen: { screens: [{ rule_id: 'c', reason: 'could be chance' }] } }, { k: 2, status: 'accepted' },
      { k: 3, status: 'skipped', gate: { rule: { reason: 'no gain' } } }, { k: 4, status: 'running' }] }));
  assert.deepEqual(steps.map((s) => s.drafts.map((d) => [d.title, d.kept, d.passed, d.checked])), [
    [['Check a', false, false, false], ['Check c', false, false, true], ['Check d', false, true, true], ['Check e', false, false, false]], [['Check b', true, true, true]], [], []]);
  const [a, c, d, e] = steps[0].drafts;
  assert.equal(a.tryout, 'Tried out on 240 training images: 9 mistakes fixed and about 4 right answers lost.');
  assert.match(a.why, /Other drafts did better/);
  assert.match(e.why, /broke about as many/);
  assert.match(c.why, /could be chance\.$/);
  assert.match(d.why, /no gain\.$/);
  assert.equal(steps[1].drafts[0].why, 'Written in iteration 1.');
  assert.equal(steps[2].note, 'The run checked “Check d” from iteration 1: refused at validation.');
  assert.equal(steps[3].note, 'This iteration is running now.');
  assert.deepEqual(steps.map((s) => Boolean(s.open)), [false, false, false, true]);
});

test('a pooled question counts as kept when one branch kept it, whatever came later', () => {
  const [step] = plain(treeSteps({ pool: [{ question_id: 'q', question: 'Q?', step: 1, net: 15, gain: 20.4, status: 'refused in training', tried: [{ step: 1, outcome: 'kept' }, { step: 5, outcome: 'refused in training' }] }],
    cycles: [{ k: 1, status: 'accepted' }] }));
  assert.deepEqual([step.drafts[0].text, step.drafts[0].kept, step.drafts[0].tryout], ['Q?', true, 'Tried out on training images: 15 more answers right than before.']);
});

test('a question that waits counts once a question below it is accepted and the tree asks it', () => {
  const run = (status) => ({ pool: [{ question_id: 'q', question: 'Q?', step: 1, net: 0, gain: 9, status: 'waits', tried: [{ step: 2, outcome: 'waits' }] }],
    cycles: [{ k: 1, status: 'no_split_candidate' }, { k: 2, status: 'stacked' }, { k: 3, status }] });
  const kept = (steps) => plain(steps).map((s) => s.drafts.map((d) => [d.kept, d.passed]));
  assert.deepEqual(kept(treeSteps(run('open'))), [[[false, true]], [], []]);
  assert.deepEqual(kept(treeSteps(run('accepted'), [{ text: 'Q?' }])), [[], [[true, true]], []]);
  assert.deepEqual(kept(treeSteps(run('accepted'), [])), [[[false, true]], [], []]);
  // Without the list of what the tree asks, the record says whether a question went in below it.
  const below = (at, more = []) => ({ pool: [{ question_id: 'q', question: 'Q?', step: 1, net: 0, gain: 9, status: 'waits', tried: [{ step: 1, leaf_id: 'r.9', outcome: 'waits' }] }, ...more],
    cycles: [{ k: 1, status: 'stacked' }, { k: 2, status: 'stacked' }, { k: 3, status: 'accepted', splits: [{ leaf_id: at, status: 'accepted' }] }] });
  assert.equal(kept(treeSteps(below('r.9.y')))[0][0][0], true);
  assert.equal(kept(treeSteps(below('r.4')))[0][0][0], false);
  const later = { question_id: 'p', question: 'P?', step: 1, net: 0, gain: 9, status: 'waits', tried: [{ step: 2, leaf_id: 'r.9', outcome: 'waits' }] };
  assert.deepEqual(plain(treeSteps(below('r.9.y', [later]))).flatMap((s) => s.drafts).map((d) => [d.text, d.kept]), [['Q?', false], ['P?', true]]);
});

test('the drawing of an ended tree counts exactly what the tree asks', () => {
  const drafts = (run, learned) => plain(treeSteps(run, learned)).flatMap((s) => s.drafts).map((d) => [d.text, d.kept, d.passed]);
  // This one waited in the tree, was refused at another branch later, and a question went in below it.
  const refused = { question_id: 'q', question: 'Q?', step: 1, net: 0, gain: 9, status: 'refused in training',
    tried: [{ step: 1, leaf_id: 'r.3', outcome: 'refused in training' }, { step: 2, leaf_id: 'r.2', outcome: 'waits' }, { step: 4, leaf_id: 'r.3', outcome: 'refused in training' }] };
  const run = { status: 'completed', pool: [refused], cycles: [{ k: 1, status: 'skipped' }, { k: 2, status: 'stacked' }, { k: 3, status: 'accepted', splits: [{ leaf_id: 'r.2.y', status: 'accepted' }] }] };
  assert.deepEqual(drafts(run, [{ text: 'Q?' }]), [['Q?', true, true]]);
  assert.deepEqual(drafts(run, null), [['Q?', true, true]], 'the record alone says so, too');
  // The whole tree can fail its last check, with a pool or without one.
  assert.deepEqual(drafts(run, []), [['Q?', false, true]]);
  const old = { status: 'completed', cycles: [{ k: 1, status: 'stacked', splits: [{ status: 'stacked', chosen: { question: 'Q?' }, candidates: [{ question: 'Q?' }] }] }] };
  assert.deepEqual(drafts(old, null), [['Q?', true, true]]);
  assert.deepEqual(drafts(old, []), [['Q?', false, true]]);
  assert.match(plain(treeSteps(old, []))[0].drafts[0].why, /^It was in the tree while the tree grew, but validation did not confirm it/);
});

test('an ended run has no iteration that runs, and says what it left untried', () => {
  const run = (status) => ({ status, pool: [pooled('a', 1, 'ranked', [])], cycles: [{ k: 1, status: 'skipped' }, { k: 2, status: 'open', pool: { sheets: [{}, {}] } }] });
  assert.equal(plain(graphSteps(run('running')))[1].note, 'This iteration is running now.');
  assert.deepEqual(plain(graphSteps(run('stopped')))[1], { k: 2, drafts: [], note: 'The run ended before what was written here was tried out.' });
});

test('a rewrite names the draft it came from, and a question the one above it', () => {
  const rewrite = { ...pooled('b', 2, 'kept', [{ step: 2, outcome: 'kept' }]), improves: 'a' };
  const [, second] = plain(graphSteps({ pool: [pooled('a', 1, 'ranked', []), rewrite], cycles: [{ k: 1, status: 'skipped' }, { k: 2, status: 'accepted' }] }));
  assert.deepEqual([second.drafts[0].id, second.drafts[0].from, second.drafts[0].made], ['b', 'a', 'A rewrite of “Check a” from iteration 1.']);
  const [counted] = plain(graphSteps({ pool: [{ ...pooled('c', 1, 'ranked', []), by_count: true }], cycles: [{ k: 1 }] }));
  assert.match(counted.drafts[0].made, /^No model wrote it\./);

  const asked = (id, step, status, more) => ({ question_id: id, question: `${id}?`, step, net: 1, gain: 2, status, tried: status === 'kept' ? [{ step: 2, outcome: 'kept' }] : [], ...more });
  const pool = [asked('q', 1, 'kept'), asked('under', 2, 'ranked', { below: { question_id: 'q', answer: 'yes' } }), asked('pair', 1, 'kept'), asked('lost', 2, 'ranked', { below: { question_id: 'gone', answer: 'no' } })];
  const splits = [{ status: 'refused', from_pool: { question_id: 'pair', after: { question_id: 'under', leaf_id: 'r', question: 'under?', answer: 'yes' } } },
    { status: 'accepted', from_pool: { question_id: 'pair', after: { question_id: 'q', leaf_id: 'r', question: 'q?', answer: 'no' } } }];
  const drafts = plain(treeSteps({ pool, cycles: [{ k: 1, status: 'skipped' }, { k: 2, status: 'accepted', splits }] })).flatMap((s) => s.drafts);
  const made = (id) => drafts.find((d) => d.id === id).made;
  assert.equal(made('under'), 'Written to follow “q?” when the answer is yes.');
  assert.equal(made('pair'), 'Checked as one change with “q?”: it is asked when the answer is no.');
  const [sure] = plain(treeSteps({ pool: [{ ...asked('s', 1, 'ranked'), question: 'Was the judge at least 80% sure of its first answer?' }], cycles: [{ k: 1 }] }));
  assert.match(sure.drafts[0].made, /^Nobody has to be asked/);
  assert.equal(made('lost'), undefined, 'a question that the record does not have is not named');
  assert.match(draftList({ pool, cycles: [{ k: 1 }, { k: 2 }] }, 2, 'tree'), /Written to follow “q\?” when the answer is yes\./);
});

test('the circle has room for a long run, and an ended one fills it', () => {
  assert.deepEqual([0, 12, 20, 45, 59].map((done) => dial(done, 60, false)), [20, 20, 30, 60, 60]);
  for (let done = 0; done < 60; done += 1) assert.ok(dial(done, 60, false) > done, `iteration ${done + 1} has its place`);
  assert.equal(dial(3, 20, false), 20);
  assert.deepEqual([dial(17, 60, true), dial(2, 60, true)], [17, 3]);
});

test('the list of an iteration has every draft it wrote, best first, wherever it was kept', () => {
  const tried = (net) => ({ net, fixed: 9, broke: 0, n_images: 240 });
  const run = { pool: [
    { rule_id: 'k1-w1', title: 'Weak <b>', rule: 'x', step: 1, status: 'ranked', trial: tried(1) },
    { rule_id: 'k1-w2', title: 'Later', rule: 'y', step: 1, status: 'kept', tried: [{ step: 2, outcome: 'kept' }], trial: tried(7) }],
  cycles: [{ k: 1, status: 'skipped' }, { k: 2, status: 'accepted' }] };
  const list = draftList(run, 1, 'graph');
  assert.match(list, /All 2 drafts written here, best first/);
  assert.ok(list.indexOf('Later') < list.indexOf('Weak &lt;b&gt;'));
  assert.match(list, /class="is-kept"><small>Kept<.*Kept in iteration 2\./s);
  assert.match(draftList(run, 2, 'graph'), /checked “Later” from iteration 1: kept\./);
  assert.equal(draftList({ cycles: run.cycles }, 1, 'graph'), '');
});

test('the best drafts of a pool are placed next to the question', () => {
  const steps = [{ k: 1, drafts: Array.from({ length: 12 }, (_, j) => ({ text: 'x', merit: j, kept: j === 3, passed: j === 3 })) }];
  const { dots, cx, cy } = layout(steps, 30, 358, 358), away = dots.map((d) => Math.hypot(d.x - cx, d.y - cy));
  assert.equal(away.indexOf(Math.min(...away)), 3);
  assert.ok(away[11] < away[0]);
  assert.deepEqual(plain(dots.map((d) => d.j)), Array.from({ length: 12 }, (_, j) => j));
});

test('every dot stays on the stage and apart from the others, on a phone and with 24 drafts a step', () => {
  for (const [width, height, each, least, of = 20] of [[350, 358, 3, 9], [820, 520, 3, 9], [350, 358, 24, 3], [820, 520, 24, 3], [350, 358, 12, 3, 60], [820, 520, 12, 5, 60]]) {
    const steps = Array.from({ length: of }, (_, i) => ({ k: i + 1, drafts: Array.from({ length: each }, () => ({ text: 'x' })) }));
    const { dots, size, cx, cy, far, near } = layout(steps, of, width, height);
    assert.equal(dots.length, of * each);
    const away = dots.map((d) => Math.hypot(d.x - cx, d.y - cy));
    assert.ok(Math.max(...away) + size <= far + 6 && Math.min(...away) >= near, `${width} x ${height}, ${each} drafts`);
    let closest = Infinity;
    dots.forEach((a, i) => dots.slice(i + 1).forEach((b) => { closest = Math.min(closest, Math.hypot(a.x - b.x, a.y - b.y)); }));
    assert.ok(closest >= least && closest > size, `${width} x ${height}, ${each} drafts: ${closest.toFixed(1)} apart, radius ${size.toFixed(1)}`);
  }
});

test('even on the smallest stage that it draws on, every dot has a place', () => {
  const steps = Array.from({ length: 3 }, (_, i) => ({ k: i + 1, drafts: Array.from({ length: 24 }, () => ({ text: 'x' })) }));
  assert.equal(layout(steps, 20, SMALLEST, 400).dots.length, 72);
});

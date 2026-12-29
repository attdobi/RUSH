const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const scoped = require('./scope.cjs');
const RushRateAxes = require('../web/rate-axes.js');

// Exercise the chart's real pairing, ranking and HTML using only synthetic
// scores. Expose local helpers inside the test VM, with no hooks in the UI.
const source = readFileSync(join(__dirname, '../web/audit.js'), 'utf8');
class Element {
  listeners = {};
  addEventListener(name, fn) { this.listeners[name] = fn; }
}
const host = new Element();
const window = { addEventListener() {}, dispatchEvent() {} };
runInNewContext(source.replace('window.rushAudit = {', 'window.rushAudit = { tradeData, largestGains, gainsHtml,'), {
  RushDigitMatrix: { render() {} }, window, Element, CustomEvent: class {}, document: { getElementById: () => host }, RushRateAxes
});
const chart = window.rushAudit;

const base = { k: 0 };
const accepted = (k, r0, f0, r1, f1) => ({
  k, status: 'accepted', new_version: 'v1.' + k,
  gate: { objective: 'recall_fpr', recall_before: r0, fpr_before: f0,
    recall_after: r1, fpr_after: f1, comparison: { n_common: 200 } }
});
function trace(cycles, { who = 'system', selected = 1, ...opts } = {}) {
  const exp = { cycles, test_n: 200, ...opts };
  const api = {
    versionInForceAfter(k) {
      return cycles.filter(c => c.k <= k && c.status === 'accepted').at(-1)?.new_version ?? 'v0.1';
    },
    policyName: version => (version === 'v0.1' ? 'starting rules' : `after ${version}`),
    esc: s => String(s).replaceAll('<', '&lt;').replaceAll('>', '&gt;')
  };
  const { steps } = chart.tradeData(api, exp, cycles, who);
  const gains = chart.largestGains(exp, cycles, steps);
  return { keys: [...gains.keys()], html: chart.gainsHtml(api, cycles, gains, selected) };
}

test('rank the paired gate readings, skipping proposals and any regression on the other rate', () => {
  const cycles = [
    base,
    accepted(1, .65, .01, .69, .01),
    { ...accepted(2, .69, .01, 1, 0), status: 'rejected' },
    // The gate measured the incumbent again. Recall rose 1 point, not 12.
    accepted(3, .80, .01, .81, .009999),
    accepted(4, .81, .009999, .99, .01),
    accepted(5, .99, .01, .98, 0)
  ];
  const { keys, html } = trace(cycles);
  assert.deepEqual(keys, [1, 3]);
  assert.match(html, /Largest recall gain \+4 pp/);
  assert.match(html, /Largest FPR drop −0\.0001 pp/);
  assert.match(html, /Iteration 3 · after v1\.1 → after v1\.3/);
  assert.match(html, /data-story-step="1" aria-pressed="true"/);
  assert.match(html, /data-story-step="3" aria-pressed="false"/);
});

test('show all ties, group two wins for the same step and escape summaries', () => {
  const first = { ...accepted(1, .70, .02, .75, .01), rule_focus: { summary: 'Compare <shape>.' } };
  const second = { ...accepted(2, .75, .01, .80, .01), edit_summary: [{ path: 'MD.open_loop.md' }] };
  const { keys, html } = trace([base, first, second]);
  assert.deepEqual(keys, [1, 2]);
  assert.equal(html.match(/<button/g).length, 2);
  assert.equal(html.match(/Largest recall gain/g).length, 2);
  assert.equal(html.match(/Largest FPR drop/g).length, 1);
  assert.match(html, /Compare &lt;shape&gt;\./);
  assert.match(html, /open loop/);
});

test('shared outcomes for stacked drafts and multiple rules never single out a winning rule', () => {
  const c = { ...accepted(2, .7, .02, .8, .02), rule_focus: { summary: 'One member only' },
    learned: [{ node_id: 'MD.1', title: 'First' }, { node_id: 'MD.2', title: 'Second' }] };
  const bundle = trace([base, c]).html;
  assert.match(bundle, /Shared result for 2 guidelines/);
  assert.doesNotMatch(bundle, /One member only|First|Second/);
  const stack = trace([base, { k: 1, status: 'stacked' }, { ...c, stack_gate: { cycles: [1, 2] } }]).html;
  assert.match(stack, /Shared result for iterations 1, 2/);
  assert.doesNotMatch(stack, /One member only|First|Second/);
});

test('no winners for an empty run, flat rates, missing parents or unusable gate records', () => {
  const c = accepted(1, .7, .02, .8, .02);
  assert.equal(trace([base]).html, '');
  assert.match(trace([base, accepted(1, .7, .02, .7, .02)]).html, /No kept edit with comparable readings improved/);
  assert.deepEqual(trace([base, { ...c, generator_before: 'MD.v7.3' }]).keys, []);
  assert.deepEqual(trace([base, { ...c, gate: null }, accepted(2, .8, .02, .9, .02)]).keys, []);
  assert.deepEqual(trace([base, accepted(1, .7, .02, 1.1, .02)]).keys, []);
  assert.deepEqual(trace([base, { ...c, gate: { ...c.gate, comparison: { n_common: 0 } } }]).keys, []);
});

test('a kept edit that gave up a little of one rate shows its gain with that cost', () => {
  // The hidden-rule graph: recall from 1 to 100%, one more digit wrongly flagged.
  const { keys, html } = trace([base, accepted(1, .01, .02, 1, .03)]);
  assert.deepEqual(keys, [1]);
  assert.match(html, /Largest recall gain \+99 pp/);
  assert.match(html, /<span>FPR \+1 pp<\/span>/);
  assert.match(html, /at some cost to the other, as shown/);
  assert.doesNotMatch(html, /No kept edit/);
  // The other way round, and an edit without a cost stands before one with it.
  assert.match(trace([base, accepted(1, .80, .06, .79, .01)]).html, /Largest FPR drop −5 pp[\s\S]*Recall −1 pp/);
  assert.deepEqual(trace([base, accepted(1, .7, .02, .9, .03), accepted(2, .9, .03, .91, .03)]).keys, [2]);
});

test('judge view requires a common, complete fixed validation set and uses the positive class', () => {
  const score = (recall, n = 200) => ({
    test: { judge: { n, macro_recall: .3, macro_fpr: .3, per_class: { gen: { recall, fpr: .1 } } },
      system: { per_class: { real: {}, gen: {} } } }
  });
  const initial = { k: 0, metrics: score(.7) };
  const c = { ...accepted(1, .7, .1, .8, .1), metrics: score(.72) };
  const judge = { who: 'judge' };
  assert.match(trace([initial, c], judge).html, /Largest recall gain \+2 pp/);
  assert.match(trace([initial, c]).html, /Largest recall gain \+10 pp/);
  assert.deepEqual(trace([initial, c], { ...judge, test_mode: 'resample' }).keys, []);
  assert.deepEqual(trace([initial, { ...c, metrics: score(.8, 199) }], judge).keys, []);
  assert.deepEqual(trace([initial, c], { ...judge, test_n: 201 }).keys, []);
  assert.deepEqual(trace([initial, { ...c, metrics: {} }, { ...c, k: 2 }], judge).keys, []);
  delete c.metrics.test.judge.per_class;
  assert.deepEqual(trace([initial, c], judge).keys, []);
});

test('the annotation button selects its iteration in both the Audit and Run charts', () => {
  const run = new Element();
  const selected = [];
  window.rushRunAudit = { select: k => selected.push(k) };
  chart.mountTrade(run);
  const target = new Element();
  target.closest = s => s === '[data-story-step]' ? target : null;
  target.dataset = { storyStep: '4' };
  host.listeners.click({ target });
  run.listeners.click({ target });
  assert.deepEqual(selected, [4, 4]);
});

// The plot of a run on a screen as wide as a phone's, with its first iteration selected.
function drawn(cycles) {
  window.rushRunAudit = {
    run: () => ({ cycles }), selectedK: () => 1,
    versionInForceAfter: k => k >= 1 ? cycles[1].new_version : 'v0.1', policyName: String, esc: String, fmtPct: String, flowHtml: String, deltaChip: String
  };
  const root = new Element();
  const svg = { clientWidth: 310, setAttribute() {} };
  const fields = {};
  const scale = { dataset: {}, querySelector: s => fields[s] ??= {} };
  const group = { contains: () => false };
  const story = { classList: { toggle() {} }, querySelector: () => null };
  root.querySelector = s => ({
    '.audit-trade-svg': svg, '.audit-gains': group, '.audit-story': story, '.audit-scale': scale
  })[s];
  chart.mountTrade(root).draw();
  return { svg, fields, group, story };
}

test('a phone-sized chart draws the highlight and the selected rule beside the same axes', () => {
  const c = {
    ...accepted(1, .7, .02, .8, .02), rule_focus: { summary: 'Check the joint.' },
    edit_summary: [{ path: 'MD.joint.md', change: 'modified' }]
  };
  const { svg, fields, group, story } = drawn([base, c,
    { ...accepted(2, .8, .02, .7, .04), status: 'rejected' },
    { ...accepted(3, .8, .02, .75, .03), status: 'rejected' },
    { k: 4, status: 'skipped' },
    { ...accepted(5, .8, .02, .72, .04), status: 'rejected' }
  ]);
  const path = svg.innerHTML.match(/class="audit-order" d="([^"]+)"/)[1];
  const segments = path.split('M').slice(1).map(s => s.split('L'));
  assert.equal(segments.length, 3, '0 to 1 to 2 to 3, gap at 4');
  assert.equal(segments[0][1], segments[1][0]);
  assert.equal(segments[1][1], segments[2][0], 'dropped proposal is in the chronological path');
  assert.match(svg.innerHTML, /class="audit-gain-ring"/);
  assert.match(svg.innerHTML, /aria-label="Iteration 1, kept, [^,]+, Largest recall gain/);
  assert.equal(fields['[data-scale-mode]'].textContent, 'Auto');
  assert.match(group.innerHTML, /Check the joint/);
  assert.match(story.innerHTML, /Check the joint/);
  assert.doesNotMatch(story.innerHTML, /drove the change/);
});

test('recall goes up and false positives go right, so the top left is best', () => {
  const kept = accepted(1, .70, .04, .80, .02);
  kept.gate.rule = { recall_slack: .05, fpr_slack: .01 };
  const { svg, story } = drawn([base, kept, { ...accepted(2, .80, .02, .72, .05), status: 'rejected' }]);
  const at = name => svg.innerHTML.match(new RegExp('class="' + name + '" cx="([^"]+)" cy="([^"]+)"')).slice(1).map(Number);
  const start = at('audit-step-pt is-base'), step = at('audit-step-pt is-kept'), dropped = at('audit-try-pt');
  assert.ok(step[1] < start[1] && step[1] < dropped[1], 'more recall stands higher');
  assert.ok(step[0] < start[0] && step[0] < dropped[0], 'fewer false positives stand further left');
  assert.match(svg.innerHTML, /↖ better/);
  assert.match(svg.innerHTML, /Recall · higher is better/);
  assert.match(svg.innerHTML, /aria-label="Iteration 1, kept, [^"]*: recall 80%, false positive rate 2%/);
  assert.match(story.innerHTML, /<i>Recall<\/i>[\s\S]*<i>False positives<\/i>/);
  // The gate's room: one rate has to get better, so the corner where both are worse is left out.
  const room = svg.innerHTML.match(/class="audit-band is-recorded" d="M([\d.]+),([\d.]+)H([\d.]+)V([\d.]+)H([\d.]+)V([\d.]+)H([\d.]+)Z"/).slice(1).map(Number);
  const [left, top, farRight, fromY, fromX, low, back] = room;
  assert.deepEqual([fromX, fromY], start, 'the corner is the step the change was tried on');
  assert.ok(left < fromX && fromX < farRight && top < fromY && fromY < low && back === left);
});

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');

const read = file => readFileSync(join(__dirname, '..', file), 'utf8');
const index = JSON.parse(read('web/audit-coverage.json'));
const apo = JSON.parse(read('web/apo-comparison.json'));
const decisions = JSON.parse(read('web/decisions-audit.json'));
const batching = JSON.parse(read('web/image-batching.json'));
const focusedBatches = JSON.parse(read('web/focused-batches.json'));
const growth = JSON.parse(read('web/kg-growth.json'));
const rules = JSON.parse(read('web/rule-study.json'));
const anchors = JSON.parse(read('web/anchor-study.json'));
const repeatability = JSON.parse(read('web/repeatability.json'));
const schedules = JSON.parse(read('web/kg-schedules.json'));
const baseline = read('docs/zero-shot-baseline.md');
const log = read('EXPERIMENTS-AND-LEARNINGS.md');
const areas = {Generative_AI: 'genai', MNIST_Digits: 'mnist'};
const ids = section => [
  ...section.full.map(r => r.id),
  ...[...section.summaries, ...section.notes, ...section.stopped].flatMap(r => r.ids)
];

test('December inventory accounts for each documented run once', () => {
  const all = Object.keys(areas).flatMap(area => ids(index[area]));
  assert.equal(all.length, new Set(all).size);
  const logged = log.match(/\b(?:[a-z-]+(?:mnist5-)?-?)?2026122[012]T\d{6}(?:-[a-f0-9]{6,8})?\b/g);
  // The first graph run appears as an abbreviated ID in the original table.
  assert.ok(log.includes('bb5c9b'));
  assert.deepEqual(new Set(all), new Set([...logged, 'exp-20261220T034401-bb5c9b',
    ...decisions.runs.map(r => r.run_id)]));
});

for (const [area, demo] of Object.entries(areas)) {
  const section = index[area];
  test(demo + ' summaries have matching sources', () => {
    const bySource = key => section.summaries.filter(r => r.source === key).flatMap(r => r.ids);
    for (const [source, name] of [['wide', 'cold-wide'], ['digit', 'digit-start'], ['expanded','cold-expanded'], ['digitExpanded','digit-expanded']]) {
      const record = JSON.parse(read('web/' + name + '.json'));
      assert.deepEqual(bySource(source), record.area === area
        ? [record.experiment_id, ...record.passes.map(p => p.run_id)] : []);
    }
    const treeStudy = JSON.parse(read('web/tree-study.json')).studies.find(s => s.area===area);
    const treeIDs = treeStudy?.runs.flatMap(r=>[r.direct_id,r.experiment_id,r.final_id,
      ...r.sampling.arms.flatMap(a=>[a.experiment_id,a.final_id].filter(Boolean))]) || [];
    assert.deepEqual(new Set(bySource('treeStudy')),new Set(treeIDs));
    const check = JSON.parse(read('web/luna-audit.json'));
    assert.deepEqual(bySource('judges'), area === check.area ? [check.release.run_id, ...check.passes.map(r => r.run_id)] : []);
    const controls = apo.runs.filter(r => r.area === area).map(r => r.plain_run_id);
    const pilots = [...apo.development, apo.tree, apo.tree_with_feedback]
      .filter(r => r.area === area).map(r => r.experiment_id);
    assert.deepEqual(new Set(bySource('apo')), new Set([...controls, ...pilots]));
    assert.deepEqual(new Set(bySource('decisions')),
      new Set(decisions.runs.filter(r => r.area === area).map(r => r.run_id)));
    const focusIds = focusedBatches.arms.flatMap(a => [a.experiment_id, ...a.passes.map(p => p.run_id)]);
    assert.deepEqual(new Set(bySource('focused')), new Set(area === focusedBatches.area ? focusIds : []));
    const growthIds = [growth.experiment_id, ...[...growth.passes, ...(growth.replay?.passes || [])].map(p => p.run_id)];
    assert.deepEqual(new Set(bySource('growth')), new Set(growth.area === area ? growthIds : []));
    assert.deepEqual(new Set(bySource('rules')), new Set(rules.area === area ? rules.passes.map(p => p.id) : []));
    const focused = anchors.passes.map(p => p.id);
    assert.deepEqual(new Set(bySource('anchors')), new Set(anchors.area === area ? focused : []));
    const checked = [...repeatability.passes, ...repeatability.excluded].map(p => p.id);
    assert.deepEqual(new Set(bySource('repeatability')), new Set(repeatability.area === area ? checked : []));
    const study = [schedules.haiku.run_id, ...schedules.runs.map(r => r.experiment_id)];
    assert.deepEqual(new Set(bySource('schedules')), new Set(schedules.area === area ? study : []));
    const grouped = [...batching.passes, batching.cache_check].map(r => r.run_id);
    assert.deepEqual(new Set(bySource('batching')), new Set(batching.area === area ? grouped : []));
    for (const id of bySource('baseline')) assert.ok(baseline.includes(id));
  });

  test(demo + ' renders dataset-specific links and keeps historical gaps separate', async () => {
    let html;
    const card = {
      setAttribute() {}, querySelector() {}, insertAdjacentHTML(position, content) { html = content; }
    };
    const document = {
      currentScript: {src: 'https://example.org/web/apo-comparison.js?v=test'},
      getElementById() {}, querySelector: () => ({after() {}}), createElement: () => card
    };
    const fetch = async url => ({ok: true, json: () => JSON.parse(read(new URL(url).pathname.slice(1)))});
    await runInNewContext(read('web/apo-comparison.js'), {
      window: {rushActiveDemo: () => ({id: demo})}, document, URL, fetch
    });
    await new Promise(resolve => setImmediate(resolve));
    assert.match(html, /Checks with incomplete records/);
    assert.equal((html.match(/<code>/g) || []).length, ids(section).length);
    for (const id of ids(section)) assert.ok(html.includes('<code>' + id + '</code>'));
    for (const {id} of section.full) {
      const graph = id.startsWith('exp-');
      const query = graph ? 'run=' + id + '#run-history' : 'tree=' + id + '#policy-tree';
      assert.ok(html.includes('?demo=' + demo + '&amp;' + query));
    }
    assert.equal((html.match(/\?demo=/g) || []).length, section.full.length);
    assert.doesNotMatch(html, /undefined|NaN|data:image|sample_id|train_ids/);
  });
}

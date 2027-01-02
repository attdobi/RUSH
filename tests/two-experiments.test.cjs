'use strict';
// MNIST and GenAI are two experiments. Each has its own question, result and next step, and Prompt lab
// opens on the dataset's newest one. Old runs and the side test stay in the archive.
const test = require('node:test');
const assert = require('node:assert/strict');
const { existsSync, readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const scoped = require('./scope.cjs');

const source = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');
const row = (area, reader, right, extra = {}) => ({ area, policy: 'simple question', reader, reading: 1, n: 1000, right, ...extra });
const haiku = 'anthropic/haiku', learners = [{ id: 'digits-growth', learner: haiku, steps: [{ area: 'MNIST_Digits', kind: 'final' }] }];
const baseline = { study_id: 'study-1', study: 'baseline', status: 'completed', started_at: '2026-12-22T19:00:00Z', steps: [
  { title: 'Digits', area: 'MNIST_Digits', kind: 'graph', status: 'completed', records: [{ kind: 'graph', id: 'exp-digits' }] },
  { title: 'Photos', area: 'Generative_AI', kind: 'graph', status: 'completed', records: [{ kind: 'graph', id: 'exp-photos' }] }],
results: [row('MNIST_Digits', 'openai/luna', 965), row('MNIST_Digits', haiku, 863), row('MNIST_Digits', 'panel', 955), row('MNIST_Digits', 'decisions/luna', 866),
  row('MNIST_Digits', 'openai/luna', 111, { images: 'final' }), row('Generative_AI', 'panel', 947), row('Generative_AI', 'openai/luna', 886)] };
const grew = (area, id, kept, extra = {}) => ({ study_id: id, study: id, status: 'completed', started_at: '2026-12-23T19:00:00Z', results: [], steps: [
  { title: 'Grow', area, kind: 'graph', status: 'completed', records: [{ kind: 'graph', id: `exp-${id}` }],
    growth: { steps: 20, kept, before: { luna: { right: 965, n: 1000 } }, after: { luna: { right: 978, n: 1000 } } }, ...extra }] });

async function lab(records, { studies = [], area = 'MNIST_Digits', search = '', mode = 'graph', more = {} } = {}) {
  const element = () => ({ innerHTML: '', hidden: true, dataset: { labMode: mode }, flags: {}, options: [], value: '', dispatchEvent() {},
    toggleAttribute(name, on) { this.flags[name] = on; }, addEventListener(name, run) { this[name] = run; }, querySelectorAll: () => [], contains: () => false });
  const parts = { labExperiment: element(), labNothing: element(), policyEvolution: element(), experimentSelect: element(), tvArchive: {} };
  const opened = [], events = {};
  const window = { location: { search, href: '' }, rushArchive: false, rushStudies: Promise.resolve({ records, studies }), addEventListener: (name, run) => { events[name] = run; },
    rushActiveDemo: () => ({ policyGraph: { area } }), rushAreaQuery: (id) => `area=${id}`, rushTreeView: { open: (...asked) => opened.push(asked) }, ...more.window };
  Object.assign(parts.policyEvolution, more.lab);
  const scope = { window, Intl, URLSearchParams, Event: class {}, MutationObserver: class { observe() {} }, document: { getElementById: (id) => parts[id], ...more.document },
    fetch: async (url) => ({ ok: true, text: async () => `Instructions\n\nQuestion\n\nWhat is it, ${/area=(\w+)/.exec(url)[1]}?\n\nRules\n- One.` }) };
  for (const name of ['study-format.js', 'lab-experiments.js']) runInNewContext(source(name), scope);
  const first = await window.rushLabExperiment;
  for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve));
  return { first, host: parts.labExperiment, card: parts.labNothing, window, parts, opened, change: (detail) => events['rush-studies-changed']({ detail }), pick: (id) => events['rush-run-changed']({ detail: { run: { id } } }) };
}

test('a run that began better than the earlier test of all judges says so first', async () => {
  const run = { ...grew('MNIST_Digits', 'round', 0), learner: haiku, per_request: 1 };
  run.steps[0].growth.before = { [haiku]: { right: 1960, n: 2000 } };
  const { card } = await lab([run, { ...baseline, per_request: 10 }], { studies: learners });
  assert.match(card.innerHTML, /haiku got <b>1,960<\/b> of 2,000 validation digits right in this run, one at a time\. An earlier test asked every judge, on 1,000 digits and 10 at a time:.*<b>863<\/b> of 1,000/s);
});

test('example pictures are read from the header of a rule and shown with their labels', () => {
  const window = {};
  runInNewContext(source('study-format.js'), { window, Intl });
  const { picturesIn, picturesHtml, inWords, titled, wordless } = window.rushStudyFormat;
  const file = '---\ntitle: A\ncanonical_examples:\n  - 8 data/a.png\n  - gen_ai data/b c.jpg\n---\n# A\n  - 9 no/picture.png\n';
  const found = picturesIn(`${file}${file}---\ncanonical_examples: []\n---\n`);
  assert.equal(JSON.stringify(found), '[{"label":"8","src":"data/a.png"},{"label":"gen_ai","src":"data/b c.jpg"}]', 'an image of two rules is shown once');
  assert.match(picturesHtml(found), /2 example pictures.*path=data%2Fa\.png".*<b>8<\/b>.*path=data%2Fb%20c\.jpg".*<b>AI<\/b>/);
  assert.match(picturesHtml([{ label: '<3', src: null }]), /An example picture.*<li><i><\/i><b>&lt;3<\/b>/);
  assert.equal(picturesHtml(picturesIn('# no header')) + picturesHtml(undefined), '');
  // The judges do not get the sentence that stands for a rule without words.
  const root = existsSync(join(__dirname, '../runtime/pipeline')) ? '../runtime' : '..';
  const alone = /^BY_EXAMPLE = "(.+)"$/m.exec(source(`${root}/pipeline/providers/kg_label.py`))[1];
  assert.equal(inWords(`# A ${alone}`), '# A It has no words. The judges see only its pictures.');
  assert.equal(titled('Shows labeled images of not_gen_ai and gen_ai, which are easily confused'), 'Shows labeled AI images and real photos, which are easily confused');
  assert.deepEqual(['gen_ai or not_gen_ai by example', 'not_gen_ai unless at least 60% sure', '4 or 9 by example', undefined].map(titled), ['AI image or real photo by example', 'Real photo unless at least 60% sure', '4 or 9 by example', '']);
  assert.deepEqual([inWords('A bar is a 7.'), inWords(undefined), wordless(`${alone}\n${alone}`), wordless('A bar')], ['A bar is a 7.', undefined, 2, 0]);
});

test('a prompt counts distinct pictures and only the rules that have words', () => {
  const window = {};
  runInNewContext(source('study-format.js'), { window, Intl });
  const { promptGuidance } = window.rushStudyFormat;
  const shown = 'canonical_examples:\n  - 8 data/8.png\n  - 2 data/2.png\n---\nCompare the image with the labeled examples of this rule.\n';
  assert.equal(promptGuidance({ body: '', files: 1 }).summary, '');
  assert.equal(promptGuidance({ body: 'Rule', files: 2 }).summary, '1 written rule');
  assert.equal(promptGuidance({ body: shown, files: 2 }).summary, '2 labeled examples');
  const both = promptGuidance({ body: 'Rule\n' + shown + shown, files: 4 });
  assert.equal(both.summary, '1 written rule and 2 labeled examples');
  assert.equal(both.pictures.length, 2);
});

test('only the archive and the side test leave the current experiments', () => {
  const at = (search) => { const { rushArchive, rushSideTest } = scoped(search); return [!!rushArchive, !!rushSideTest]; };
  assert.deepEqual(at(''), [false, false]);
  assert.deepEqual(at('?demo=mnist'), [false, false]);
  assert.deepEqual(at('?archive=1'), [true, false]);
  assert.deepEqual(at('?run=exp-20260709T010203-aaaaaa'), [true, false], 'a link to a July run opens the archive');
  assert.deepEqual(at('?run=exp-20261222T184200-aaaaaa'), [false, false]);
  assert.deepEqual(at('?demo=mnist&task=flag'), [false, true]);
});

test('an address for another scope drops the run it was opened with', () => {
  const url = scoped('?demo=mnist&task=flag&run=exp-1&tree=texp-1').rushScopeUrl(false, '#lab');
  assert.doesNotMatch(url, /task=|run=|tree=|archive=/);
  assert.match(url, /demo=mnist.*#lab$/);
  assert.match(scoped('?demo=mnist').rushScopeUrl(true, '#benchmarks'), /archive=1.*#benchmarks$/);
});

test('Prompt lab opens on the graph and tree in front of its dataset, and the newest run when asked', () => {
  // The photos' graph is from the archive, the digits' graph and tree from the current experiments.
  for (const [demo, graph, tree, archive] of [['genai', 'v5.3', 'texp-20261220T043111-6391ea', true], ['mnist', 'v25.4', 'texp-20261223T095940-f4b462', false]]) {
    for (const hash of ['#lab', '#policy-tree', '#lab-traces', '#lab-drafter']) {
      const { rushLabExample: shown, rushArchive } = scoped(`?demo=${demo}`, hash);
      assert.deepEqual([shown.graph, shown.tree, rushArchive], [graph, tree, archive], `${demo} ${hash}`);
    }
    for (const asked of ['&now=1', '&run=exp-20261223T010000-abcdef', '&tree=texp-20261223T010000-abcdef']) {
      const { rushLabExample: shown, rushArchive } = scoped(`?demo=${demo}${asked}`, '#lab');
      assert.deepEqual([shown, rushArchive], [null, false], `${demo} ${asked}`);
    }
    assert.equal(scoped(`?demo=${demo}`, '#loop').rushLabExample, null, 'the other pages stay on the current experiments');
    assert.match(scoped(`?demo=${demo}`, '#loop').rushScopeUrl(false, '#lab'), /example=1.*#lab$/);
    assert.doesNotMatch(scoped(`?demo=${demo}&example=1`, '#lab').rushScopeUrl(false, '#loop'), /example/);
  }
});

test('the larger digit graph from July stays one tap away, and the archive opens on it', () => {
  const earlier = scoped('?demo=mnist&example=earlier', '#lab');
  assert.deepEqual([earlier.rushLabExample.graph, earlier.rushLabExample.run, earlier.rushArchive], ['v7.3', 'exp-20260707T232538-8b0f8f', true]);
  assert.match(earlier.rushScopeUrl(false, '#lab'), /example=1.*#lab$/, 'and leads back');
  assert.equal(scoped('?demo=mnist&archive=1', '#lab').rushFullest.graph, 'v7.3');
  assert.equal(scoped('?demo=genai', '#lab').rushEarlierExample, null, 'the photos have the one graph');
});

test('the line above the digits names the final test of the graph in front and leads to the earlier graph and back', async () => {
  const study = { ...grew('MNIST_Digits', 'round-4', 3), started_at: '2026-12-23T09:41:13Z' };
  study.steps[0].records[0].id = 'exp-20261223T095940-d490fb';
  study.steps.push({ area: 'MNIST_Digits', kind: 'final', status: 'completed', final: { verdicts: { 'graph against simple question': { verdict: 'better', right_before: 4673, right_after: 4866, n: 5000 } } } });
  const line = async (search, records = [study]) => {
    const host = { hidden: true, dataset: {}, querySelectorAll: () => [], contains: () => false, addEventListener() {} };
    const parts = { labExperiment: host, policyEvolution: { dataset: { labMode: 'graph' }, addEventListener() {} } };
    const window = { ...scoped(search, '#lab'), addEventListener() {}, rushStudies: Promise.resolve({ records }), rushActiveDemo: () => ({ policyGraph: { area: 'MNIST_Digits' } }) };
    const scope = { window, Intl, URLSearchParams, document: { getElementById: (id) => parts[id] } };
    for (const name of ['study-format.js', 'lab-experiments.js']) runInNewContext(source(name), scope);
    await new Promise((done) => setTimeout(done));
    return { html: host.innerHTML, first: await window.rushLabExperiment };
  };
  const now = await line('?demo=mnist'), then = await line('?demo=mnist&example=earlier');
  assert.match(now.html, /Grown on Dec 2[23]:<\/b> one rule in words and 27 labeled digits, all learned by the run\..*now=1#lab">Final test: 4,673 → 4,866 of 5,000 right <.*example=earlier#lab">The graph of Jul \d+: 13 rules </);
  assert.equal(JSON.stringify(now.first), '{"graph":"exp-20261223T095940-d490fb","tree":"texp-20261223T095940-f4b462"}', 'Run, Judge and the traces show the same run');
  assert.match(then.html, /Example from an earlier run, Jul \d+:<\/b> 10 rules from an AI draft; the run added 3 and reworded 2\..*Newest run: 4,673 → 4,866 of 5,000 right <.*example=1#lab">Back to the newest graph </);
  assert.equal(then.first, undefined);
  // A newer run takes the link. The result of the graph in front stays in front of it.
  const newer = { ...grew('MNIST_Digits', 'qwen', 2), experiment: 'one method', learner: 'local/qwen4-35b-a3b' };
  const { html } = await line('?demo=mnist', [newer, study]);
  assert.match(html, /all learned by the run\.<\/span> <span data-made="graph">Final test: 4,673 → 4,866 of 5,000 right<\/span> <a data-made="graph" [^>]*now=1#lab">Newest run, qwen4-35b-a3b <.*13 rules </);
  assert.equal(html.match(/Final test/g).length, 1, 'that study has no tree with a final test');
});

test('the example says in one line what the run learned and leads to the newest run', async () => {
  const host = { hidden: true, dataset: {}, querySelectorAll: () => [], contains: () => false, addEventListener() {} };
  const parts = { labExperiment: host, policyEvolution: { dataset: { labMode: 'graph' }, addEventListener() {} } };
  const running = (id, steps) => ({ ...grew('Generative_AI', id, 0), steps: steps.map((step) => ({ area: 'Generative_AI', status: 'waiting', ...step })), status: 'running' });
  const both = running('study-2', [{ kind: 'graph' }, { kind: 'tree' }]);
  const onlyTree = running('study-3', [{ kind: 'judges' }, { kind: 'tree', status: 'running', progress: { done: 3, of: 20, learned: [{}] } }]);
  const events = {}, window = { ...scoped('?demo=genai', '#lab'), addEventListener: (name, run) => { events[name] = run; }, rushStudies: Promise.resolve({ records: [both, baseline] }), rushActiveDemo: () => ({ policyGraph: { area: 'Generative_AI' } }) };
  const scope = { window, Intl, URLSearchParams, document: { getElementById: (id) => parts[id] } };
  for (const name of ['study-format.js', 'lab-experiments.js']) runInNewContext(source(name), scope);
  await new Promise((done) => setTimeout(done));
  assert.equal(host.hidden, false);
  assert.match(host.innerHTML, /Example from an earlier run, [A-Z][a-z]+ \d+:<\/b> 16 rules from an AI draft; the run added 1 and reworded 3\./);
  assert.match(host.innerHTML, /data-made="graph" href="\?[^"]*now=1#lab">Newest run, running now .*data-made="tree" href="\?[^"]*now=1#policy-tree">Newest run, running now/);
  // A newer study that grows only a tree is the newest one on the Tree tab alone.
  events['rush-studies-changed']({ detail: { records: [onlyTree, { ...both, status: 'completed' }] } });
  assert.match(host.innerHTML, /#lab">Newest run <.*#policy-tree">Newest run, growing now: iteration 3 of 20, 1 question kept so far </);
  // One that learned nothing has no drawing to open.
  const over = (id, kept) => ({ ...grew('Generative_AI', id, 0), steps: ['graph', 'tree'].map((kind) => ({ area: 'Generative_AI', kind, status: 'completed', growth: { steps: 5, kept } })) });
  const nothing = { ...over('study-5', 0), steps: over('study-5', 0).steps.slice(1), status: 'stopped' };
  const learned = over('study-4', 2);
  events['rush-studies-changed']({ detail: { records: [nothing, learned] } });
  assert.match(host.innerHTML, /#lab">Newest run <.*#policy-tree">Newest run that learned something </);
  // The link names a win that the final test proved.
  learned.steps.push({ area: 'Generative_AI', kind: 'final', status: 'completed', final: { verdicts: {
    'graph against simple question': { verdict: 'better', right_before: 4673, right_after: 4866, n: 5000 }, 'tree against simple question': { verdict: 'better, not proven', right_before: 4673, right_after: 4700, n: 5000 } } } });
  events['rush-studies-changed']({ detail: { records: [learned] } });
  assert.match(host.innerHTML, /#lab">Newest run: 4,673 → 4,866 of 5,000 right <.*#policy-tree">Newest run </);
  // A newer study that grows only a graph is the newest one on the Graph tab alone. One that only read the question is none.
  const onlyGraph = { ...over('study-6', 1), steps: over('study-6', 1).steps.slice(0, 1) }, reads = running('study-7', [{ kind: 'graph', status: 'completed' }]);
  onlyGraph.steps.push({ area: 'Generative_AI', kind: 'final', status: 'completed', final: { verdicts: { 'graph against simple question': { verdict: 'better', right_before: 2276, right_after: 2409, n: 2500 } } } });
  events['rush-studies-changed']({ detail: { records: [reads, onlyGraph, learned] } });
  assert.match(host.innerHTML, /#lab">Newest run: 2,276 → 2,409 of 2,500 right <.*#policy-tree">Newest run </);
});

test('with nothing learned yet, the lab shows the exact question and what the judges get right', async () => {
  const waiting = { id: 'digits', waits_for: 'a new plan', steps: [{ area: 'MNIST_Digits', kind: 'graph' }] };
  const { first, host, card } = await lab([baseline], { studies: [waiting, ...learners] });
  assert.equal(first.graph, null, 'the baseline grew no graph, so there is none to open');
  assert.doesNotMatch(host.innerHTML, /<select/, 'one experiment needs no picker');
  assert.match(host.innerHTML, /So far only the simple question was tested here, on Dec 22\./);
  assert.equal(card.hidden, false);
  assert.match(card.innerHTML, /No graph yet.*<blockquote>What is it, MNIST_Digits\?<\/blockquote>/s);
  assert.match(card.innerHTML, /haiku, the model that learns<.*<b>863<\/b> of 1,000.*luna, the best model<.*<b>965<\/b> of 1,000.*by majority<.*<b>955<\/b> of 1,000/s);
  assert.doesNotMatch(card.innerHTML, /866|111|947|Generative_AI|exp-|v0\.0/, 'no other dataset, final image, Decisions reading or run name');
  assert.match(card.innerHTML, /planned and waits for a new plan\. It has to beat the model that learns, and is only worth it if it also beats the best model\./);
});

test('the lab opens on the newest experiment that grew something, and lists only this dataset', async () => {
  const records = [grew('Generative_AI', 'photos', 3), grew('MNIST_Digits', 'digits', 2), baseline];
  const { first, host, card, opened } = await lab(records, { studies: learners });
  assert.equal(first.graph, 'exp-digits');
  assert.match(host.innerHTML, /<select.*Learned rules · Dec 23 · 965 → 978 of 1,000 right<.*The simple question alone · Dec 22 · 863 of 1,000 right</s);
  assert.doesNotMatch(host.innerHTML, /photos|exp-digits/);
  assert.match(host.innerHTML, /<a href="#loop">Steps and cost </, 'Findings shows a study from its final reading on');
  assert.equal(card.hidden, true);
  host.change({ target: { value: 'study-1|MNIST_Digits|' } });
  assert.equal(card.hidden, false);
  assert.deepEqual(opened, [[null]]);
});

test('the picker says whose number it shows when a graph and a tree were grown', async () => {
  const picked = async (right) => {
    const both = grew('MNIST_Digits', 'both', 1);
    both.steps.push({ title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'completed', records: [{ kind: 'tree', id: 'texp-both' }],
      growth: { steps: 9, kept: 1, before: { luna: { right: 965, n: 1000 } }, after: { luna: { right, n: 1000 } } } });
    return (await lab([both, baseline])).host.innerHTML;
  };
  assert.match(await picked(985), /965 → 985 of 1,000 right with the tree</);
  assert.match(await picked(970), /965 → 978 of 1,000 right with the graph</);
  assert.match(await picked(978), /965 → 978 of 1,000 right</);
});

test('a study that grows only a tree is told apart, and its Graph tab leads to a learned graph', async () => {
  const digits = grew('MNIST_Digits', 'digits', 2);
  digits.steps.push({ title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'completed', records: [{ kind: 'tree', id: 'texp-digits' }], growth: { steps: 9, kept: 0 } });
  const tree = { study_id: 'tree', study: 'tree', status: 'running', started_at: '2026-12-23T21:00:00Z', results: [], steps: [
    { title: 'Judges', area: 'MNIST_Digits', kind: 'judges', status: 'completed' },
    { title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'running', records: [], run_id: 'texp-tree', progress: { id: 'texp-tree', done: 2, of: 20, learned: [{ text: 'A loop?' }] } }] };
  const at = (hash, search = '?now=1') => lab([tree, digits, baseline], { search, more: { window: { location: { search, hash, href: '' } } } });
  assert.deepEqual({ ...(await at('#lab')).first }, { graph: 'exp-digits', tree: 'texp-digits' }, 'the Graph tab opens on the newest study with a graph');
  const { first, host, card } = await at('#policy-tree');
  assert.deepEqual({ ...first }, { graph: null, tree: 'texp-tree' });
  assert.match(host.innerHTML, /selected>Learned tree · Dec 23 · growing now<.*>Learned rules · Dec 23 · 965 → 978 of 1,000 right</s);
  assert.match(card.innerHTML, /<h3>This experiment grows only a tree<\/h3>.*href="#policy-tree">See its tree<.*data-lab-open="digits\|MNIST_Digits\|">See a learned graph, Dec 23</s);
  assert.doesNotMatch(card.innerHTML, /planned|blockquote/);
  assert.equal((await at('#lab', '?tree=texp-tree')).first.tree, 'texp-tree', 'an address with a run still opens the experiment of that run');
});

test('a tree that starts from the answers of an earlier graph is shown with that graph', async () => {
  const digits = grew('MNIST_Digits', 'digits', 2);
  digits.steps[0].growth.learned = [{ text: 'A.' }, { text: 'B.' }];
  digits.steps.push({ title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'completed', records: [{ kind: 'tree', id: 'texp-digits' }], growth: { steps: 9, kept: 0 } });
  const both = { study_id: 'both', study: 'both', status: 'running', started_at: '2026-12-23T21:00:00Z', results: [], steps: [
    { title: 'Judges', area: 'MNIST_Digits', kind: 'judges', status: 'completed', policy: 'exp-digits' },
    { title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'running', records: [], run_id: 'texp-both', progress: { id: 'texp-both', done: 0, of: 20, learned: [] } }] };
  const at = (hash, search, mode) => lab([both, digits, baseline], { search, mode, more: { window: { location: { search, hash, href: '' } } } });
  const { first, host, card, pick } = await at('#policy-tree', '?now=1', 'tree');
  assert.deepEqual({ ...first }, { graph: 'exp-digits', tree: 'texp-both' });
  assert.match(host.innerHTML, /selected>Learned graph and tree together · Dec 23 · growing now</);
  assert.match(host.innerHTML, /<b>Graph:<\/b> grown by an earlier experiment\. The tree starts from its answers\. <b>Tree:<\/b> growing now/);
  assert.match(card.innerHTML, /the judges get this question and the graph’s 2 rules:<\/p><blockquote>/);
  assert.doesNotMatch(card.innerHTML, /With this question alone|only this question/);
  // Another experiment's page leads to the graph itself, not to this pair.
  const only = { study_id: 'only', study: 'only', status: 'completed', started_at: '2026-12-23T20:00:00Z', results: [], steps: [
    { title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'completed', records: [{ kind: 'tree', id: 'texp-only' }], growth: { steps: 9, kept: 1 } }] };
  const other = await lab([both, only, digits, baseline], { search: '?tree=texp-only', mode: 'graph', more: { window: { location: { search: '?tree=texp-only', hash: '#lab-graph', href: '' } } } });
  assert.match(other.card.innerHTML, /href="[^"]*run=exp-digits#lab"[^>]*>See a learned graph/);
  pick('exp-digits');
  assert.match(host.innerHTML, /selected>Learned graph and tree together/, 'the graph on show is its own, so the page stays');
  for (const [hash, search] of [['#lab', '?now=1'], ['#lab', '?run=exp-digits']])
    assert.equal((await at(hash, search, 'graph')).first.tree, 'texp-digits', 'a graph is shown with the experiment that grew it');
});

test('numbers of a final test count only when the test is finished', async () => {
  const study = (status) => { const one = grew('MNIST_Digits', 'digits', 2);
    one.steps.push({ title: 'Final', area: 'MNIST_Digits', kind: 'final', status, final: { primary_reader: 'luna', verdicts: { 'graph against simple question': { right_before: 4703, right_after: 4755, n: 5000, verdict: 'better' } } } }); return one; };
  const shown = async (status) => (await lab([study(status), baseline], { more: { window: { rushStudyVerdicts: { joined: (steps) => steps, word: (verdict) => verdict, unfinished: ({ status }) => status === 'stopped' } } } })).host.innerHTML;
  const done = await shown('completed'), open = await shown('stopped');
  assert.match(done, /4,703 → 4,755 of 5,000 right.*from 4,703 to 4,755 of 5,000 new digits right \(better\)\./s);
  assert.match(open, /965 → 978 of 1,000 right.*from 965 to 978 of 1,000 validation digits right\. Its final test is not finished\./s);
  assert.doesNotMatch(open, /4,703|better/);
});

test('a tree that was stopped with questions in it does not claim that the judges get none', async () => {
  const stopped = { study_id: 'old', study: 'old', status: 'stopped', started_at: '2026-12-23T21:00:00Z', results: [], steps: [
    { title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'stopped', records: [{ kind: 'tree', id: 'texp-old' }], growth: { steps: 14, kept: 3 }, remarks: { tree: 'A better try followed.' } }] };
  const { card } = await lab([stopped, baseline], { mode: 'tree' });
  assert.equal(card.innerHTML, '<h3>This tree was stopped early</h3><p>A better try followed. What it had learned by then is below.</p>');
});

test('a study that has yet to begin its graph stays on show, and its graph is followed from its start', async () => {
  const older = grew('MNIST_Digits', 'digits', 2);
  const begun = (status, records) => ({ study_id: 'new', study: 'new', status: 'running', started_at: '2026-12-23T21:00:00Z', results: [], steps: [
    { title: 'Judges', area: 'MNIST_Digits', kind: 'judges', status: records.length ? 'completed' : 'running' }, { title: 'Grow', area: 'MNIST_Digits', kind: 'graph', status, records }, { title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'waiting' }] });
  const { first, host, window, change, pick } = await lab([begun('waiting', []), older, baseline]);
  const followed = [];
  let listed = true;
  window.rushFollowRun = async (id) => { followed.push(id); return listed; };
  const shown = () => /value="([^"|]+)[^"]*" selected/.exec(host.innerHTML)[1];
  assert.equal(first.graph, null);
  pick('exp-digits');
  assert.equal(shown(), 'new', 'the run that the page opens on is not a choice of the visitor');
  change({ records: [begun('running', [{ kind: 'graph', id: 'exp-new' }]), older, baseline] });
  change({ records: [begun('running', [{ kind: 'graph', id: 'exp-new' }]), older, baseline] });
  assert.deepEqual(followed, ['exp-new']);
  change({ records: [begun('running', [{ kind: 'graph', id: 'exp-again' }]), older, baseline] });
  assert.deepEqual(followed, ['exp-new', 'exp-again'], 'a study that goes on grows its graph anew');
  const running = (id) => change({ records: [begun('running', [{ kind: 'graph', id }]), older, baseline] });
  pick('exp-again');
  pick('exp-first-try');
  running('exp-third');
  assert.equal(followed.length, 2, 'a run that the visitor picked, and that no experiment shows, stays');
  pick('exp-third');
  listed = false;
  running('exp-again');
  await new Promise((done) => setImmediate(done));
  listed = true;
  running('exp-again');
  await new Promise((done) => setImmediate(done));
  running('exp-again');
  assert.deepEqual(followed.slice(2), ['exp-again', 'exp-again'], 'asked for again until it is listed');
  pick('exp-again');
  pick('exp-digits');
  assert.equal(shown(), 'digits', 'a run picked later moves the lab');
});

test('the map of all tries stays on the page below a graph that has been grown', async () => {
  const mounted = [], growth = {}, block = { after(el) { this.nextElementSibling = el; } };
  const map = { graphSteps: () => [{ k: 1, drafts: [] }, { k: 2, drafts: [] }], mount: (host, given) => mounted.push([host, given]) };
  const more = { document: { createElement: () => growth }, lab: { querySelector: (at) => (at === '.policy-graph-block' ? block : null) },
    window: { rushGrowthMap: map, rushApiGetJson: async () => ({ k_max: 60 }) } };
  await lab([grew('MNIST_Digits', 'digits', 2), baseline], { studies: learners, more });
  assert.equal(growth.hidden, false);
  assert.equal(block.nextElementSibling, growth);
  const [host, given] = mounted.at(-1);
  assert.deepEqual([host === growth, given.titled, given.state, given.steps.length], [true, true, 'over', 2]);
});

test('two studies of one dataset are told apart by the model that learns', async () => {
  // The record says who learned. Its study can have another learner by now.
  const studies = learners;
  const byHaiku = { ...grew('MNIST_Digits', 'digits', 2), study: 'digits-growth', learner: haiku }, byLuna = { ...grew('MNIST_Digits', 'other', 0), study: 'digits-growth', learner: 'openai/luna' };
  const { host, card } = await lab([byLuna, byHaiku, baseline], { studies, search: '?run=exp-other' });
  assert.equal((await lab([byLuna, byHaiku, baseline], { studies })).first.graph, 'exp-digits', 'the lab opens on the run that learned something');
  assert.match(host.innerHTML, /luna’s rules · Dec 23 · nothing learned<.*haiku’s rules · Dec 23 · 965 → 978 of 1,000 right</s);
  assert.match(card.innerHTML, /luna, the model that learns, and the best one<.*<b>965<\/b>.*haiku<.*<b>863<\/b>.*See a learned graph: haiku’s rules/s);
  assert.match((await lab([byHaiku, baseline], { studies })).host.innerHTML, /Learned rules · Dec 23/);
  // A study in which a larger model labels comes last and says what it is. The lab does not open on it.
  const bySonnet = { ...grew('MNIST_Digits', 'larger', 2), learner: 'anthropic/claude-sonnet-5-6-low' }, larger = [bySonnet, byHaiku, baseline];
  const { first, window } = await lab(larger, { studies });
  assert.equal(first.graph, 'exp-digits');
  // The Run page's own picker puts it last by the same mark.
  assert.deepEqual(['exp-larger', 'exp-digits'].map((id) => window.rushLabNames(id).side), [true, false]);
  assert.match((await lab(larger, { studies, search: '?run=exp-larger' })).host.innerHTML, /Learned rules · .*The simple question alone.*Side test: claude-sonnet-5-6-low’s rules.*<b>Side test, outside the agreed experiment:<\/b> claude-sonnet-5-6-low labels in place of the cheap models\./s);
});

test('the lab counts a run of the one method from what similar digits alone get, and does not call it a side test', async () => {
  const qwen = 'local/qwen4-35b-a3b', verdict = (right_before, right_after) => ({ right_before, right_after, n: 4000, verdict: 'better' });
  const one = { ...grew('MNIST_Digits', 'method', 2), learner: qwen, experiment: 'one method', started_at: '2026-12-28T19:00:00Z' };
  Object.assign(one.steps[0].growth, { second_look: 7947, before: { [qwen]: { right: 7792, n: 8210 } }, after: { [qwen]: { right: 8014, n: 8210 } } });
  const more = { window: { rushStudyVerdicts: { joined: (steps) => steps, word: (said) => said, unfinished: () => false } } };
  const growing = await lab([one, grew('MNIST_Digits', 'digits', 2), baseline], { studies: learners, more });
  assert.equal(growing.first.graph, 'exp-method', 'the newest agreed experiment opens first');
  assert.match(growing.host.innerHTML, /selected>qwen4-35b-a3b’s rules · Dec 28 · 7,947 → 8,014 of 8,210 right</);
  one.steps.push({ title: 'Final', area: 'MNIST_Digits', kind: 'final', status: 'completed', final: { primary_reader: qwen, verdicts: { 'graph against simple question': verdict(3814, 3940) }, against_level_0: { graph: verdict(3869, 3940) } } });
  const { host, window } = await lab([one, grew('MNIST_Digits', 'digits', 2), baseline], { studies: learners, more });
  assert.match(host.innerHTML, /3,869 → 3,940 of 4,000 right</);
  assert.match(host.innerHTML, /<b>One method for every model:<\/b> what was learned counts only for what it adds to similar labeled digits alone\. <b>Graph:<\/b> qwen4-35b-a3b went from 3,869 to 3,940 of 4,000 final digits right \(better\)\./);
  assert.doesNotMatch(host.innerHTML, /Side test|3,814/);
  assert.equal(window.rushLabNames('exp-method').side, false);
});

test('a graph that kept only the second look it grew on is not said to have learned anything', async () => {
  const qwen = 'local/qwen4-35b-a3b', beside = (right_after, verdict) => ({ right_before: 3869, right_after, n: 4000, verdict });
  const one = { ...grew('MNIST_Digits', 'method', 1), learner: qwen, experiment: 'one method', started_at: '2026-12-28T19:00:00Z' };
  const rates = { second_look: 7947, before: { [qwen]: { right: 7792, n: 8210 } }, after: { [qwen]: { right: 7947, n: 8210 } } };
  Object.assign(one.steps[0].growth, rates, { learned: [] });
  const more = { window: { rushStudyVerdicts: { joined: (steps) => steps, word: (said) => said, unfinished: () => false } } };
  const alone = await lab([one, baseline], { studies: learners, more });
  assert.match(alone.host.innerHTML, /<b>Graph:<\/b> kept no rule, so it answers like similar labeled digits alone\./);
  assert.match(alone.host.innerHTML, /selected>qwen4-35b-a3b’s rules · Dec 28 · nothing learned</);
  // Its tree did learn. The score in the list is the tree's, and never names the empty graph as the better one.
  one.steps.push({ title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'completed', records: [{ kind: 'tree', id: 'texp-method' }],
    growth: { steps: 4, kept: 4, ...rates, after: { [qwen]: { right: 7968, n: 8210 } }, learned: [{ k: 2, text: 'Is it round?' }] } });
  one.steps.push({ title: 'Final', area: 'MNIST_Digits', kind: 'final', status: 'completed', final: { primary_reader: qwen, against_level_0: { graph: beside(3869, 'no answer'), tree: beside(3880, 'better') } } });
  const both = (await lab([one, baseline], { studies: learners, more })).host.innerHTML;
  assert.match(both, /3,869 → 3,880 of 4,000 right with the tree</);
  assert.match(both, /<b>Graph:<\/b> kept no rule, so it answers like similar labeled digits alone\..*<b>Tree:<\/b> qwen4-35b-a3b went from 3,869 to 3,880 of 4,000 final digits right \(better\)\./s);
});

test('a graph that learned nothing says so in place of a diagram', async () => {
  const { card, parts } = await lab([grew('MNIST_Digits', 'digits', 0, { remarks: { graph: 'Each rule broke as much as it fixed.' } }), baseline]);
  assert.match(card.innerHTML, /This graph learned nothing.*Each rule broke as much as it fixed\. So the judges still get only this question:/s);
  assert.equal(parts.policyEvolution.flags['data-lab-nothing'], true);
});

test('a graph that was stopped is not said to have learned nothing', async () => {
  const run = grew('MNIST_Digits', 'digits', 0);
  const stopped = (remarks) => ({ ...run, status: 'stopped', stop_reason: 'canceled', steps: [{ ...run.steps[0], status: 'stopped', growth: undefined, remarks }, { title: 'Tree', area: 'MNIST_Digits', kind: 'tree', status: 'waiting', records: [] }] });
  const { host, card } = await lab([stopped(), baseline]);
  assert.match(host.innerHTML, /Learned rules · Dec 23 · stopped early<.*<b>Graph:<\/b> stopped early\./s);
  assert.match(card.innerHTML, /This graph was stopped early.*it has no result\. The judges still get only this question:/s);
  assert.doesNotMatch(host.innerHTML + card.innerHTML, /learned nothing|nothing learned|passed the checks/);
  const told = await lab([stopped({ graph: 'The digits were too small to read.' }), baseline]);
  assert.match(told.card.innerHTML, /The digits were too small to read\. The judges still/);
});

test('the traces lead to what each iteration tried, also when nothing was kept', async () => {
  const run = grew('Generative_AI', 'photos', 0);
  const at = (step) => lab([{ ...run, status: step.status, steps: [{ ...run.steps[0], growth: undefined, run_id: 'exp-photos', ...step },
    { title: 'Tree', area: 'Generative_AI', kind: 'tree', status: 'waiting', records: [] }] }, baseline], { area: 'Generative_AI', mode: 'history' });
  const growing = (done) => at({ status: 'running', progress: { id: 'exp-photos', done, of: 20, learned: [] } });
  const tried = await growing(8);
  assert.match(tried.card.innerHTML, /This graph is growing now.*It has kept no rule yet\. Below is what each iteration tried and why it was dropped\./s);
  assert.doesNotMatch(tried.card.innerHTML, /<blockquote>/, 'the scores do not push the iterations down the page');
  assert.equal(tried.parts.policyEvolution.flags['data-lab-nothing'], false);
  assert.doesNotMatch((await growing(0)).card.innerHTML, /Below is what/, 'the first iteration is still running');
  assert.match((await at({ status: 'stopped' })).card.innerHTML, /was stopped early.*it has no result\. Below is what/s);
  const { card } = await lab([run], { area: 'Generative_AI', mode: 'history' });
  assert.match(card.innerHTML, /learned nothing.*It kept no rule\. Below is what/s);
});

test('a tree is shown while it grows, and read again whenever it kept a question', async () => {
  const grown = grew('MNIST_Digits', 'digits', 2);
  const at = (tree) => [{ ...grown, status: 'running', steps: [...grown.steps, { title: 'Tree', area: 'MNIST_Digits', kind: 'tree', records: [], ...tree }] }, baseline];
  const { host, card, opened, change } = await lab(at({ status: 'waiting' }), { mode: 'tree' });
  assert.match(host.innerHTML, /<b>Graph:<\/b> luna went from 965 to 978.*<b>Tree:<\/b> waiting to start\./);
  assert.match(card.innerHTML, /This tree has not started.*<blockquote>What is it, MNIST_Digits\?/s);
  assert.match(host.innerHTML, /<a href="#loop">Steps and cost </, 'there is no result to open yet');
  const growing = (done, learned) => at({ status: 'running', run_id: 'texp-1', progress: { id: 'texp-1', done, of: 20, learned } });
  change({ records: growing(1, []) });
  assert.match(host.innerHTML, /· growing now<.*<b>Tree:<\/b> growing now, iteration 1 of 20, nothing kept yet\./s);
  assert.match(card.innerHTML, /This tree is growing now/);
  change({ records: growing(2, [{ text: 'Is it round?' }]) });
  assert.equal(card.hidden, true, 'the diagram takes the place of the note');
  const before = opened.length;
  change({ records: growing(3, [{ text: 'Is it round?' }]) });
  assert.equal(opened.length, before, 'an iteration that kept nothing leaves the diagram alone');
  assert.deepEqual(opened.at(-1), ['texp-1', true]);
});

test('an address with a run opens the experiment of that run', async () => {
  const { host } = await lab([grew('MNIST_Digits', 'digits', 2), baseline], { search: '?run=exp-digits' });
  assert.match(host.innerHTML, /So far only the simple question|selected>/);
});

test('without any study the lab says so', async () => {
  const { host, card } = await lab([]);
  assert.match(host.innerHTML, /No experiment has run on this dataset yet\./);
  assert.match(card.innerHTML, /No graph yet/);
});

const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { runInNewContext } = require('node:vm');

const source = (name) => readFileSync(`${__dirname}/../web/${name}`, 'utf8');
const luna = 'openai/gpt-6-luna-low';
const row = (reader, reading, right, changed = null) => ({ area: 'MNIST_Digits', policy: 'simple question', reader, reading, n: 1000, right, recall: 0.95, fpr: 0.005, changed });
const baseline = { study_id: 'study-1', title: 'Baseline', status: 'completed', started_at: '2026-12-22T20:00:00Z', steps: [],
  results: [row('panel', 1, 955), row('panel', 2, 959, 21), row(luna, 1, 965), row('anthropic/claude-haiku-5-5-low', 1, 863)] };
const grown = (comparisons, extra = {}) => ({ study_id: 'study-2', title: 'Hidden rule: can it be learned?', status: 'completed', started_at: '2026-12-23T20:00:00Z', results: [],
  steps: [{ title: 'Final', kind: 'final', area: 'MNIST_Digits', final: { primary_reader: luna, policies: [{ name: 'graph', learned: 1 }], ...comparisons }, ...extra }] });

const learning = [{ id: 'mnist-growth', learner: 'anthropic/claude-haiku-5-5-low', steps: [{ area: 'MNIST_Digits', kind: 'final' }] }, { id: 'baseline', learner: null, steps: [{ area: 'MNIST_Digits' }] }];

async function page(records, studies = learning) {
  const element = (hidden) => ({ innerHTML: '', hidden, dataset: {}, querySelectorAll: () => [], contains: () => false });
  const line = element(false), top = element(true), card = element(true), events = {}, soon = [];
  const window = { addEventListener: (name, run) => { events[name] = run; }, setTimeout: (run) => { soon.push(run); }, rushActiveDemo: () => ({ id: 'mnist', policyGraph: { area: 'MNIST_Digits' } }), rushAreaQuery: (area) => `area=${area}`,
    rushStudies: Promise.resolve(records && { records, studies }) };
  const scope = { window, Intl, document: { getElementById: (id) => ({ introStanding: line, studyStanding: top, introExperiments: card }[id]) },
    fetch: async (url) => ({ ok: true, text: async () => `Instructions\n\nReply in JSON.\n\nQuestion\n\nQuestion of ${/area=(\w+)/.exec(url)[1]} <?>\n\nRules\n- One.` }) };
  for (const name of ['study-format.js', 'study-verdicts.js', 'standing.js']) runInNewContext(source(name), scope);
  const settle = async () => { for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve)); };
  await settle();
  const change = async (later) => { events['rush-studies-changed']({ detail: { records: later, studies } }); await settle(); };
  const wait = async () => { soon.splice(0).forEach((run) => run()); await settle(); };
  return { line, top, card, change, wait };
}

test('the numbers to beat are those of the model that learns and of the best model, not the majority', async () => {
  const { line, top } = await page([baseline]);
  assert.match(line.innerHTML, /With the simple question alone, claude-haiku-5-5-low gets <b>863 of 1,000<\/b> new digits right and gpt-6-luna-low, the best model, <b>965<\/b>\. No graph or tree has been grown from this question yet\./);
  assert.match(top.innerHTML, /<h2>The numbers to beat are 863 and 965 of 1,000<\/h2>/);
  assert.match(top.innerHTML, /claude-haiku-5-5-low<\/b>, the model that learns, got 863\..*gpt-6-luna-low<\/b>, the best model, got 965\..*All judges together<\/b>, by majority, got 955 \(959 when asked again\)/s);
  assert.equal(top.hidden, false);
});

test('a finished growth study leads, and only a win beyond chance counts as one', async () => {
  const against = { n: 1000, right_before: 965, right_after: 978, readings: 1, fixed: 16, broken: 3, p: 0.0044 };
  const won = await page([grown({ verdicts: null, comparisons: { 'graph against simple question': against } }), baseline]);
  assert.match(won.line.innerHTML, /A learned graph beat the simple question in the newest test\./);
  assert.ok(won.top.innerHTML.indexOf('A learned graph beat the simple question') < won.top.innerHTML.indexOf('The numbers to beat'));
  // Two policies tried: each must clear half of the usual 5%.
  const close = { ...against, p: 0.03 };
  const lost = await page([grown({ verdicts: null, comparisons: { 'graph against simple question': close, 'tree against simple question': close } }), baseline]);
  assert.match(lost.line.innerHTML, /No learned rule has beaten the simple question yet\./);
  assert.match(lost.top.innerHTML, /<h2>No learned rule beat the simple question<\/h2>/);
  // A tree on ten digits has two readers. A gain for one of them alone is no win.
  const readers = (gemini) => ({ verdicts: null, comparisons: {}, other_comparisons: { 'decisions/gpt-6-luna': { 'tree against simple question': against }, 'decisions/gemini-decision-2': { 'tree against simple question': gemini } } });
  assert.match((await page([grown(readers(close)), baseline])).line.innerHTML, /No learned rule has beaten the simple question yet\./);
  assert.match((await page([grown(readers(against)), baseline])).line.innerHTML, /A learned tree beat the simple question in the newest test\./);
  // The simple question differed from itself: whole readings drift, and a win proves nothing.
  const drifted = await page([grown({ verdicts: null, comparisons: { 'graph against simple question': against }, same_question_twice: { right_before: 965, right_after: 940, p: 0.01 } }), baseline]);
  assert.match(drifted.line.innerHTML, /No learned rule has beaten the simple question yet\./);
  assert.match(drifted.top.innerHTML, /Whole readings drift, so none of these results is safe\./);
});

test('a tree that starts from a learned graph is not said to grow from the question', async () => {
  const running = { study_id: 'study-3', study: 'both', learner: luna, status: 'running', started_at: '2026-12-23T22:00:00Z', results: [], steps: [
    { title: 'Judges', kind: 'judges', area: 'MNIST_Digits', status: 'completed', policy: 'exp-3' },
    { title: 'Grow', kind: 'tree', area: 'MNIST_Digits', status: 'running', progress: { done: 1, of: 20, learned: [] } }] };
  const { line } = await page([running, baseline]);
  assert.match(line.innerHTML, /gpt-6-luna-low is growing a tree from the answers of a learned graph now: iteration 1 of 20/);
});

test('a final reading also names what an earlier study grew', async () => {
  const against = { n: 1000, right_before: 940, right_after: 978, verdict: 'better' };
  const grow = (kind, id, text) => ({ title: kind, kind, area: 'MNIST_Digits', status: 'completed', records: [{ kind, id }], growth: { steps: 9, kept: 1, learned: [{ k: 1, text }] } });
  const names = ['graph', 'tree', 'tree of the third round'];
  const now = grown({ policies: names.map((name) => ({ name, record: { graph: 'exp-3', tree: 'texp-4' }[name] || 'texp-3', learned: 1 })), verdicts: Object.fromEntries(names.map((name) => [`${name} against simple question`, against])) });
  now.steps.unshift(grow('tree', 'texp-4', 'New question?'));
  const third = { study_id: 'study-1', study: 'third', title: 'Third', status: 'running', started_at: '2026-12-23T10:00:00Z', results: [], steps: [grow('graph', 'exp-3', 'A rule.'), grow('tree', 'texp-3', 'Old question?')] };
  const { top } = await page([now, third, baseline]);
  assert.match(top.innerHTML, /<h2>A learned graph, a learned tree and a learned tree of the third round beat the simple question<\/h2>/);
  assert.match(top.innerHTML, /What the graph learned in an earlier experiment<\/b>.*A rule\..*What the tree learned<\/b>.*New question\?.*What the tree of the third round learned in an earlier experiment<\/b>.*Old question\?/s);
});

test('a second final test on other images stands beside the verdict and does not change it', async () => {
  const first = { n: 1000, right_before: 965, right_after: 966, readings: 5, fixed: 9, broken: 8, verdict: 'no answer', why: 'about the same' };
  const other = { title: 'Photos of two <new> generators', kind: 'final', area: 'MNIST_Digits', final: { primary_reader: luna, policies: [{ name: 'graph', learned: 1 }], verdicts: { 'graph against simple question': { ...first, n: 600, right_before: 500, right_after: 560, verdict: 'better' } } } };
  const study = grown({ verdicts: { 'graph against simple question': first } });
  study.steps.push(other);
  const { line, top, card } = await page([study, baseline]);
  assert.match(line.innerHTML, /No learned rule has beaten the simple question yet\.$/);
  assert.match(card.innerHTML, /<p>No learned graph or tree has beaten the simple question yet\.<\/p>/);
  assert.match(top.innerHTML, /<h2>No learned rule beat the simple question<\/h2>.*read 1,000 final images.*<h3>Photos of two &lt;new&gt; generators<\/h3><p>A second final test, on other images\. It stands beside the verdict and does not change it\.<\/p>.*read 600 final images.*Better</s);
});

test('two final steps on the same images are one test, and what the first compared keeps its verdict', async () => {
  const first = { verdict: 'better', n: 2500, readings: 1, right_before: 2280, right_after: 2410 }, later = { ...first, verdict: 'better, not proven' };
  const study = grown({ verdicts: { 'graph against simple question': first }, best_start: null, against_best_start: null }, { status: 'completed', split_fingerprint: 'photos' });
  const second = { ...study.steps[0], title: 'With <Opus>', status: 'running', final: undefined };
  const running = await page([{ ...study, status: 'running', steps: [study.steps[0], second] }, baseline]);
  assert.match(running.top.innerHTML, /<h2>A learned graph beat the simple question<\/h2>/);
  second.status = 'completed';
  second.final = { primary_reader: luna, policies: [{ name: 'graph', learned: 1 }, { name: 'tree with two readers', learned: 2 }], best_start: 'anthropic/opus', best_start_readings: 1,
    against_best_start: { graph: { ...first, right_before: 2400 } }, verdicts: { 'graph against simple question': later, 'tree with two readers against simple question': { ...first, right_after: 2420 } } };
  const { line, top } = await page([{ ...study, steps: [study.steps[0], second] }, baseline]);
  assert.match(line.innerHTML, /A learned graph and a learned tree with two readers beat the simple question in the newest test\.$/);
  assert.match(top.innerHTML, /<b>Graph against the simple question<\/b><span class="ui-chip ui-chip--good">Better<\/span>.*<b>Tree with two readers against the simple question<\/b>.*<p>opus did best with the simple question alone\./s);
  assert.equal(top.innerHTML.match(/read 2,500 final images/g).length, 1);
  assert.doesNotMatch(top.innerHTML, /not proven|other images|earlier final test/);
});

test('a graph that beat the tree of the same test is named for it, and a control counts against a gain only when it gets as far', async () => {
  const v = (verdict, right_before, right_after) => ({ verdict, n: 2500, readings: 1, right_before, right_after, p_adjusted: 0.03 });
  const TUNED = 'simple question, tuned cutoff', TWICE = 'simple question asked twice, one yes is enough';
  const final = { verdicts: { 'graph against simple question': v('better', 2276, 2409), 'graph against tree': v('better', 2387, 2409), 'tree against simple question': v('better, not proven', 2276, 2387) },
    controls_against_simple: { [TUNED]: v('better, not proven', 2276, 2381), [TWICE]: v('better', 2276, 2288) }, cutoff: { cutoff: 0.32 },
    against_tuned_cutoff: { graph: v('better', 2381, 2409), tree: v('no answer', 2381, 2387) }, against_asked_twice: { graph: v('better', 2288, 2409), tree: v('better, not proven', 2288, 2387) },
    best_start: 'anthropic/opus', best_start_readings: null, against_best_start: { graph: v('no answer', 2400, 2409) } };
  const { top, card } = await page([grown(final), baseline]);
  assert.match(top.innerHTML, /<h2>A learned graph beat the simple question, and the graph beat the tree<\/h2>/);
  assert.match(card.innerHTML, /from 2,276 to <b>2,409 of 2,500<\/b> right and beat the learned tree, which got 2,387\./);
  assert.match(top.innerHTML, /<p>A tuned cutoff gets this far too, so the gain is no sign of learning\.<\/p>/);
  assert.match(top.innerHTML, /On these images it got 2,400 of 2,500 right\.<\/p>/);
});

test('a model that got worse with a learned policy, and one that has yet to answer, are named in the open', async () => {
  const v = (right_before, right_after, p) => ({ n: 5000, readings: 1, right_before, right_after, fixed: 1, broken: 2, p, verdict: 'better' });
  const reader = 'anthropic/haiku', luna2 = { 'graph against simple question': v(4668, 4426, 1e-26), 'tree against simple question': v(4668, 4221, 1e-77), 'graph against tree': v(4221, 4426, 1e-11) };
  const study = grown({ primary_reader: reader, best_start: 'google/flash', verdicts: { 'graph against simple question': v(4673, 4866, 1e-30) }, other_comparisons: { [luna]: luna2, other: { 'graph against simple question': v(4000, 3990, 0.4) } } });
  const { top } = await page([study, baseline]);
  assert.match(top.innerHTML, /<\/ul><p><b>It did not help every model\.<\/b> gpt-6-luna-low got worse: 4,668 right with the simple question, 4,426 with the graph and 4,221 with the tree\.<\/p>/);
  assert.equal(top.innerHTML.match(/It did not help every model/g).length, 1);
  // Where nobody gained, the words are others. A tree that starts from the graph is no rival of it.
  const tie = { ...v(4673, 4680, 0.6), verdict: 'no answer' }, both = grown({ primary_reader: reader, policies: [{ name: 'graph' }, { name: 'tree', start_policy: {} }],
    verdicts: { 'graph against simple question': v(4693, 4748, 1e-9), 'tree against simple question': v(4693, 4755, 1e-9), 'graph against tree': { ...v(4755, 4748, 0.01), verdict: 'worse' } },
    other_comparisons: { [luna]: { ...luna2, 'tree without the graph against simple question': v(4755, 4714, 1e-9) } } });
  assert.match((await page([grown({ primary_reader: reader, verdicts: { 'graph against simple question': tie }, other_comparisons: { [luna]: luna2 } }), baseline])).top.innerHTML, /<b>Some models got worse\.<\/b> gpt-6-luna-low got worse/);
  const html = (await page([both, baseline])).top.innerHTML;
  assert.match(html, /4,426 with the graph, 4,221 with the graph and tree together and 4,714 with the tree without the graph\./);
  assert.doesNotMatch(html, /beat the (graph|tree)/);
});

test('a gain inside the tolerance is named, and named as not proven', async () => {
  const gain = { verdict: 'better, not proven', why: 'recall rose, and FPR slipped less than 0.03', right_before: 886, right_after: 899, n: 1000, readings: 5, fixed: 60, broken: 41 };
  const { line, top } = await page([grown({ verdicts: { 'graph against simple question': gain, 'tree against simple question': { ...gain, verdict: 'no answer' } } }), baseline]);
  assert.match(line.innerHTML, /<b>965<\/b>\. A learned graph did better than the simple question in the newest test, but that is not proven\.$/);
  assert.match(top.innerHTML, /<h2>A learned graph did better than the simple question, not proven<\/h2>/);
  assert.match(top.innerHTML, /<span class="ui-chip ui-chip--cool">Better, not proven<\/span>/);
});

test('a win that a control may explain is not called learning', async () => {
  const better = { verdict: 'better', why: 'more', right_before: 886, right_after: 910, n: 1000, readings: 5, fixed: 60, broken: 30 };
  const final = (tuned) => ({ verdicts: { 'graph against simple question': better }, against_tuned_cutoff: { graph: { ...better, p_adjusted: 0.3, verdict: tuned } } });
  const doubted = await page([grown(final('no answer')), baseline]);
  assert.match(doubted.line.innerHTML, /A learned graph beat the simple question in the newest test, but a simpler change may explain it\./);
  assert.match(doubted.top.innerHTML, /<h2>A learned graph beat the simple question, but a simpler change may explain it<\/h2>/);
  assert.match((await page([grown(final('better')), baseline])).line.innerHTML, /A learned graph beat the simple question in the newest test\.$/);
});

test('a win says when the best model is still ahead without any learning', async () => {
  const better = { verdict: 'better', why: 'more', right_before: 863, right_after: 910, n: 1000, readings: 5, fixed: 60, broken: 13 };
  const final = (right) => ({ verdicts: { 'graph against simple question': better }, best_start: 'openai/gpt-6-terra-low',
    against_best_start: { graph: { verdict: right > 910 ? 'worse' : 'better', right_before: right, right_after: 910, n: 1000, readings: 2 } } });
  const behind = await page([grown(final(966)), baseline]);
  assert.match(behind.line.innerHTML, /A learned graph beat the simple question in the newest test, but gpt-6-terra-low is still ahead without any learning\./);
  assert.match(behind.card.innerHTML, /from 863 to <b>910 of 1,000<\/b> right, but gpt-6-terra-low is still ahead without any learning\./);
  assert.match(behind.top.innerHTML, /<h4>Against the best model without any learning<\/h4>.*it got 966 of 1,000 right\. It read them 2 times.*The graph, read by gpt-6-luna-low<\/b><span class="ui-chip ui-chip--risk">Worse<.*910 right, against 966\./s);
  assert.match((await page([grown(final(880)), baseline])).line.innerHTML, /A learned graph beat the simple question in the newest test\.$/);
});

test('more right answers at the price of more false alarms are no win', async () => {
  const trade = { verdict: 'no answer', why: 'FPR rose', right_before: 865, right_after: 910, n: 1000, readings: 5, fixed: 80, broken: 35, p_adjusted: 0.001,
    recall: { change: 0.12, low: 0.09, high: 0.15 }, fpr: { change: 0.04, low: 0.02, high: 0.06 } };
  const { line, top, card } = await page([grown({ verdicts: { 'graph against simple question': trade } }), baseline]);
  assert.match(line.innerHTML, /A learned graph got more right in the newest test, but with more false alarms\.$/);
  assert.match(top.innerHTML, /<h2>A learned graph got more right, but with more false alarms<\/h2>/);
  assert.match(card.innerHTML, /<b>910 of 1,000<\/b> right, but with more false alarms\./);
  const chance = await page([grown({ verdicts: { 'graph against simple question': { ...trade, p_adjusted: 0.2 } } }), baseline]);
  assert.match(chance.line.innerHTML, /No learned rule has beaten the simple question yet\./);
});

test('a graph or tree is followed on both pages while it grows', async () => {
  const step = (kind, status, extra) => ({ title: `Grow a ${kind}`, kind, area: 'MNIST_Digits', status, records: [], ...extra });
  const at = (done, learned) => ({ study_id: 'study-3', title: 'Digits', status: 'running', started_at: '2026-12-24T20:00:00Z', results: [],
    steps: [step('graph', 'running', { progress: { id: 'exp-1', done, of: 20, learned } }), step('tree', 'waiting')] });
  const { line, top, card, change } = await page([at(1, []), baseline]);
  assert.match(line.innerHTML, /863 of 1,000<\/b> new digits right and .*<b>965<\/b>\. A graph is growing from this question now: iteration 1 of 20, nothing kept yet\.$/);
  assert.match(top.innerHTML, /<h2>A graph is growing now<\/h2>.*<h2>The numbers to beat are 863 and 965/s);
  assert.match(card.innerHTML, /A graph is growing from this question now: iteration 1 of 20, nothing kept yet\./);
  await change([at(2, [{ text: 'A closed <loop> is a 6.' }]), baseline]);
  assert.match(line.innerHTML, /iteration 2 of 20, 1 rule kept so far\.$/);
  assert.match(top.innerHTML, /<q>A closed &lt;loop&gt; is a 6\.<\/q>/);
});

test('a new baseline at the start of a growth study counts once its own steps are done', async () => {
  const group = 'The simple question again';
  const at = (status) => ({ study_id: 'study-4', title: 'Digits', status: 'running', started_at: '2026-12-24T20:00:00Z',
    results: [...[row('panel', 1, 973), row(luna, 1, 967), row('anthropic/claude-haiku-5-5-low', 1, 925)].map((r) => ({ ...r, group })), row(luna, 1, 999)],
    steps: [{ title: 'Judges', kind: 'graph', area: 'MNIST_Digits', status: 'completed', group }, { title: 'Decisions models', kind: 'direct', area: 'MNIST_Digits', status, group },
      { title: 'Tree', kind: 'tree', area: 'MNIST_Digits', status: 'waiting' }] });
  const { top, change } = await page([at('running'), baseline]);
  assert.match(top.innerHTML, /The numbers to beat are 863 and 965/);
  await change([at('completed'), baseline]);
  assert.match(top.innerHTML, /The numbers to beat are 925 and 967/, 'readings of other steps do not count');
});

test('two studies of one dataset with different learners stand side by side', async () => {
  const haiku = 'anthropic/claude-haiku-5-5-low', step = { area: 'MNIST_Digits', kind: 'final' };
  const studies = [{ id: 'by-haiku', learner: haiku, steps: [step] }, { id: 'by-luna', learner: luna, steps: [step] }];
  const gain = { verdict: 'better', n: 1000, readings: 5, right_before: 865, right_after: 905 };
  const byHaiku = { ...grown({ primary_reader: haiku, verdicts: { 'graph against simple question': gain }, best_start: luna, against_best_start: { graph: { right_before: 965, right_after: 905, n: 1000 } } }), study: 'by-haiku', learner: haiku };
  const byLuna = (extra) => ({ study_id: 'study-5', study: 'by-luna', learner: luna, title: 'Digits, Luna', started_at: '2026-12-24T20:00:00Z', results: [], ...extra });
  const running = byLuna({ status: 'running', steps: [{ title: 'Grow a graph', kind: 'graph', area: 'MNIST_Digits', status: 'running', records: [], progress: { id: 'exp-1', done: 3, of: 20, learned: [] } }, { title: 'Grow a tree', kind: 'tree', area: 'MNIST_Digits', status: 'waiting', records: [] }] });
  const { top, card, change } = await page([running, byHaiku, baseline], studies);
  assert.match(card.innerHTML, /claude-haiku-5-5-low, a model that learns<.*gpt-6-luna-low, the best model, which learns too</s);
  assert.match(card.innerHTML, /took claude-haiku-5-5-low from 865 to <b>905 of 1,000<\/b> right, but gpt-6-luna-low is still ahead without any learning\..*gpt-6-luna-low is growing a graph from this question now: iteration 3 of 20/s);
  assert.match(top.innerHTML, /The numbers to beat are 863 and 965 of 1,000/);
  const done = { ...byLuna({ status: 'completed', steps: grown({ verdicts: { 'graph against simple question': { ...gain, verdict: 'no answer', right_before: 965, right_after: 966 } } }).steps }) };
  await change([done, byHaiku, baseline], studies);
  assert.match(card.innerHTML, /has beaten the simple question yet with gpt-6-luna-low\..*<p>In “Hidden rule: can it be learned\?”, a learned graph took claude-haiku-5-5-low from 865/s);
  assert.doesNotMatch(top.innerHTML, /Earlier study/, 'neither result hides the other');
  // The best model alone learns: one number.
  assert.match((await page([baseline], studies.slice(1))).top.innerHTML, /The number to beat is 965 of 1,000.*the model that learns, and the best one, got 965\. Learning is only worth it/s);
});

test('several final tests are counted together, and the best one is named', async () => {
  const v = (verdict, right_after) => ({ verdict, n: 1000, readings: 5, right_before: 965, right_after, fixed: 16, broken: 3 });
  const test1 = (study, verdicts) => ({ ...grown({ verdicts }), study_id: study, study });
  const none = [test1('a', { 'graph against simple question': v('no answer', 966) }), test1('b', { 'tree against simple question': v('no answer', 964) })];
  const lost = await page([...none, baseline]);
  assert.match(lost.line.innerHTML, /No learned rule has beaten the simple question yet\.$/);
  assert.equal(lost.card.innerHTML.match(/No learned graph or tree has beaten the simple question yet, in 2 final tests\./g).length, 1);
  // An older win counts as much as a newer test without one.
  const won = await page([...none, test1('c', { 'tree against simple question': v('better', 978) }), baseline]);
  assert.match(won.line.innerHTML, /A learned tree beat the simple question in one of 3 final tests\.$/);
  assert.match(won.card.innerHTML, /A learned tree took gpt-6-luna-low from 965 to <b>978 of 1,000<\/b> right\. That is the best of 3 final tests\./);
  const both = await page([test1('d', { 'graph against simple question': v('better', 975) }), none[0], test1('c', { 'tree of the third round against simple question': v('better', 978) })]);
  assert.equal(both.line.innerHTML, 'Learned graphs and trees beat the simple question in 2 of 3 final tests.');
});

test('a tree that started from a graph shares its gain with that graph', async () => {
  const v = { verdict: 'better', n: 5000, readings: 5, right_before: 4703, right_after: 4765, fixed: 104, broken: 52 };
  const both = { ...grown({ policies: [{ name: 'graph', record: 'exp-1' }, { name: 'tree', record: 'texp-1', start_policy: 'exp-1' }], verdicts: { 'tree against simple question': v } }), study: 'both' };
  const { line, card, top } = await page([both, baseline]);
  assert.match(line.innerHTML, /A learned graph and tree together beat the simple question in the newest test/);
  assert.match(card.innerHTML, /A learned graph and tree together took gpt-6-luna-low from 4,703 to <b>4,765 of 5,000/);
  assert.match(top.innerHTML, /<b>Graph and tree together against the simple question<\/b>/);
  const alone = { ...grown({ verdicts: { 'tree against simple question': v } }), study: 'alone' };
  assert.match((await page([both, alone, baseline])).line.innerHTML, /Learned graphs with a tree below them and trees beat the simple question in 2 of 2 final tests/);
});

test('one image per request is held against several, for the same model and the question alone', async () => {
  const start = (id, per_request, right, learner = luna) => ({ study_id: id, study: id, title: id, learner, per_request, status: 'completed', started_at: '2026-12-23T20:00:00Z', results: [],
    steps: [{ area: 'MNIST_Digits', kind: 'graph', status: 'completed', growth: { steps: 1, kept: 0, before: { [luna]: { right, n: 1000 } } } }] });
  const said = async (...records) => (await page([...records, { ...baseline, per_request: 10 }])).card.innerHTML;
  const both = await said(start('new', 1, 983), start('old', 10, 964));
  assert.match(both, /one image at a time, gpt-6-luna-low gets <b>98\.3%<\/b> \(983 of 1,000\) .* With 10 at a time it was <b>96\.4%<\/b> \(964 of 1,000\)\./);
  assert.match(both, /With this question alone and 10 images per request, /);
  const below = start('below', 10, 990);
  below.steps.unshift({ area: 'MNIST_Digits', kind: 'judges', policy: 'exp-1', status: 'completed' });
  assert.match(await said(start('new', 1, 983), below, start('old', 10, 964)), /With 10 at a time it was <b>96\.4%/, 'a study that starts from a graph did not have the question alone');
  const third = start('third', 1, 850, 'another');
  third.steps[0].growth.before = { another: { right: 850, n: 1000 } };
  assert.match(await said(third, start('new', 1, 983), start('old', 10, 964)), /98\.3%.*at a time it was <b>96\.4%/, 'a newer study of another model does not hide it');
  assert.doesNotMatch(await said(start('new', 1, 983)) + await said(start('new', 1, 983), start('old', 10, 964, 'another')), /at a time/);
});

test('a final test on images that an earlier one read says so', async () => {
  const v = { verdict: 'no answer', n: 1000, readings: 5, right_before: 961, right_after: 963, fixed: 9, broken: 7 };
  const said = async (more) => (await page([grown({ verdicts: { 'tree against simple question': v } }, more), baseline])).top.innerHTML;
  assert.match(await said({}), /read 1,000 final images that no earlier step had used, 5 times with each policy\.</);
  assert.match(await said({ read_before: true }), /read 1,000 final images, 5 times with each policy\. An earlier final test had read the same images\.</);
  assert.match(await said({ used_before: 410 }), /read 1,000 final images, 590 of them never used before, 5 times with each policy\.</);
  assert.match(await said({ used_before: 1000 }), /read 1,000 final images, all of them known from earlier tests, 5 times with each policy\.</);
});

test('a graph that an earlier study tested on the same images counts once, and a proven gain comes before a larger one', async () => {
  const better = { verdict: 'better', n: 1500, readings: 2, right_before: 1359, right_after: 1412 };
  const trade = { ...better, verdict: 'no answer', right_after: 1444, p_adjusted: 0.001, recall: { change: 0.15, low: 0.12, high: 0.17 }, fpr: { change: 0.034, low: 0.02, high: 0.05 } };
  const best = { best_start: 'anthropic/opus', best_start_readings: 1, against_best_start: { graph: { ...better, verdict: 'worse', right_before: 1436 } } };
  const first = { ...grown({ verdicts: { 'graph against simple question': better }, ...best, best_start_later: true }), study: 'first', study_id: 'study-3' };
  const again = { ...grown({ verdicts: { 'graph against simple question': better, 'tree against simple question': trade }, ...best }, { read_before: true, tested_before: ['graph'] }), study: 'again', study_id: 'study-4' };
  const { line, top, card } = await page([again, first, baseline]);
  assert.match(line.innerHTML, /A learned graph beat the simple question in one of 2 final tests, but opus is still ahead without any learning\.$/);
  assert.match(card.innerHTML, /A learned graph took gpt-6-luna-low from 1,359 to <b>1,412 of 1,500<\/b> right, but opus is still ahead without any learning\. That is the best of 2 final tests\./);
  const [second, one] = top.innerHTML.split('<article>').slice(1);
  assert.match(second, /<h2>A learned tree got more right, but with more false alarms<\/h2>.*An earlier study tested this on the same images, and it counts there\..*<p>opus did best.*It read them once, which stands beside 2 readings of the graph and the tree\./s);
  assert.match(one, /<h2>A learned graph beat the simple question, but opus is still ahead without any learning<\/h2>.*<p>A later study asked this\. opus did best/s);
});

test('a final test that stopped part of the way proves nothing', async () => {
  const v = { verdict: 'better', n: 5000, readings: 1, right_before: 4703, right_after: 4755, fixed: 104, broken: 52 };
  const open = { ...grown({ verdicts: { 'graph against simple question': v } }, { status: 'stopped' }), study: 'a', title: 'A tree', status: 'stopped' };
  const { line, top, card } = await page([open, baseline]);
  assert.match(line.innerHTML, /No final test of a learned rule is finished yet\.$/);
  assert.match(card.innerHTML, /No final test of a learned graph or tree is finished yet\./);
  assert.match(top.innerHTML, /<h2>A tree, final test not finished<\/h2>.*This test is not finished\.<\/b> The numbers below come from the readings it has so far.*4,703 → 4,755 of 5,000/s);
  // It counts once the model that learns has done all its readings, also when other readers are missing.
  const due = (readings) => { const one = structuredClone(open); Object.assign(one.steps[0].final, { readings_due: 5 }).verdicts['graph against simple question'].readings = readings; return one; };
  assert.match((await page([due(4), baseline])).line.innerHTML, /No final test of a learned rule is finished yet/);
  const { line: counted, top: meta } = await page([due(5), baseline]);
  assert.match(counted.innerHTML, /A learned graph beat the simple question in the newest test/);
  assert.match(meta.innerHTML, /not read by every model<.*<h2>A learned graph beat the simple question/s);
  assert.match(top.innerHTML, /stopped early</);
  // Where nothing grew, the readings of the simple question say how far the test got.
  const flat = structuredClone(open); Object.assign(flat.steps[0].final, { readings_due: 5, verdicts: { 'graph against simple question': { verdict: 'did not grow' } }, same_question_twice: { readings: 5, p: 0.6 } });
  assert.match((await page([flat, baseline])).top.innerHTML, /not read by every model<.*<h2>No learned rule beat the simple question/s);
  // A finished test beside it counts, and counts alone.
  const done = { ...grown({ verdicts: { 'graph against simple question': { ...v, n: 1000, right_before: 865, right_after: 870 } } }), study: 'b' };
  assert.match((await page([open, done, baseline])).line.innerHTML, /A learned graph beat the simple question in the newest test/);
});

test('a policy that nobody has read yet has no score', async () => {
  const v = { verdict: 'better', n: 5000, readings: 1, right_before: 4703, right_after: 4755, fixed: 104, broken: 52, missing_before: 0, missing_after: 0 };
  const unread = { ...v, verdict: undefined, right_after: 0, fixed: 0, broken: 4703, missing_after: 5000, p: 1e-9 }, some = { ...v, right_after: 2800, missing_after: 2000, p: 1e-9 };
  const open = { ...grown({ verdicts: { 'graph against simple question': v }, comparisons: { 'old tree against simple question': unread },
    other_comparisons: { other: { 'old tree against simple question': unread, 'graph against simple question': some, 'tree against simple question': { ...v, p: 0.2 } } } }, { status: 'stopped' }), status: 'stopped' };
  const { top } = await page([open, baseline]);
  assert.match(top.innerHTML, /Other readers and policies.*<th scope="row">Tree<\/th><td>4,703 → 4,755</s);
  assert.doesNotMatch(top.innerHTML, /→ 0|Old tree|2,800/);
});

test('a score that the simple question reaches when it is asked again is no clear change', async () => {
  const flash = 'google/gemini-flash', v = (right_after, p) => ({ n: 1000, readings: 1, right_before: 846, right_after, fixed: 30, broken: 12, p, verdict: 'better' });
  const again = (reader, reading, right, unanswered = 0, step = 0) => ({ area: 'MNIST_Digits', images: 'final', step, policy: 'simple question', reader, reading, n: 1000, right, unanswered });
  const planned = { 'graph against simple question': { ...v(860, 0.4), verdict: 'no answer' } };
  const study = (results, extra = {}) => ({ ...grown({ verdicts: planned, other_comparisons: { [flash]: { 'graph against simple question': v(880, 0.001), 'tree against simple question': v(864, 0.026) } }, ...extra }), results });
  const html = (await page([study([again(flash, 1, 846), again(flash, 2, 864)]), baseline])).top.innerHTML;
  assert.match(html, /gemini-flash<small>The simple question got 846, and 864 when asked again<\/small>/);
  assert.equal(html.match(/No clear change/g).length, 1, 'only the tree lies between the two readings');
  assert.match(html, /<th scope="row">Tree<small>No clear change: the simple question asked again gets this far too<\/small><\/th><td>846 → 864</);
  // No second reading, one that lost answers, or one of another test says nothing.
  for (const results of [[again(flash, 1, 846)], [again(flash, 1, 846), again(flash, 2, 864, 300)], [again(flash, 1, 846), again(flash, 2, 864, 0, 1)], undefined])
    assert.doesNotMatch((await page([study(results), baseline])).top.innerHTML, /No clear change|asked again<\/small>/);
  // The same holds for a loss: it is not named as harm.
  const loss = { ...v(832, 0.001), right_before: 846 }, lost = (second) => study([again(flash, 1, 846), again(flash, 2, second)], { other_comparisons: { [flash]: { 'graph against simple question': loss } } });
  assert.match((await page([lost(845), baseline])).top.innerHTML, /gemini-flash got worse/);
  assert.doesNotMatch((await page([lost(830), baseline])).top.innerHTML, /got worse/);
});

test('models that took no part in the learning stand apart, below the newest test, and never lead or count', async () => {
  const v = (right_after, p) => ({ n: 5000, readings: 1, right_before: 4600, right_after, fixed: 1, broken: 2, p });
  const learnt = { verdicts: { 'graph against simple question': { ...v(4866, 1e-9), verdict: 'better' } } };
  const later = { study_id: 'study-9', study: 'decisions', title: 'Two <others> walk the tree', learner: null, status: 'completed', started_at: '2026-12-23T21:00:00Z', results: [], steps: [
    { title: 'Read', kind: 'final', area: 'MNIST_Digits', status: 'completed', records: [{ kind: 'final', id: 'final-1' }], read_before: true, readers_final: { primary_reader: null, verdicts: null, policies: [{ name: 'tree' }],
      other_comparisons: { 'decisions/a': { 'tree against simple question': v(4700, 1e-9) }, 'decisions/b': { 'tree against simple question': v(4500, 0.03) } } } }] };
  const alone = await page([grown(learnt), baseline]), both = await page([later, grown(learnt), baseline]);
  assert.equal(both.line.innerHTML, alone.line.innerHTML);
  assert.equal(both.card.innerHTML, alone.card.innerHTML);
  const [, first, second] = both.top.innerHTML.split('<article>');
  assert.match(first, /<h2>A learned graph beat the simple question<\/h2>/);
  assert.match(second, /<h2>Two &lt;others&gt; walk the tree<\/h2>.*took no part in the learning.*The readers answered 5,000 final images\. An earlier final test had read the same images\./s);
  assert.match(second, /read by a · Decisions API<\/b><span class="ui-chip ui-chip--good">Better<\/span>\s*<p>4,600 → 4,700 of 5,000 right/);
  assert.match(second, /read by b · Decisions API<\/b><span class="ui-chip">No clear answer<\/span>/, 'p is shared by both comparisons');
  // One that broke off before the policy was read has nothing to say here.
  const [step] = later.steps, broken = { ...later, status: 'stopped', steps: [{ ...step, status: 'stopped', readers_final: { ...step.readers_final, other_comparisons: {} } }] };
  assert.equal((await page([broken, grown(learnt), baseline])).top.innerHTML, alone.top.innerHTML);
});

test('the results report is linked on the Findings page and in the footer', () => {
  const html = source('index.html'), link = /<a [^>]*href="https:\/\/docs\.google\.com\/document\/d\/[\w-]+\/edit" target="_blank" rel="noopener noreferrer">Results report ↗<\/a>/;
  assert.match(html.slice(html.indexOf('id="findings"'), html.indexOf('id="studyStanding"')), link);
  assert.match(html.slice(html.indexOf('aria-label="Footer"')), link);
});

test('a study that was stopped before its final test still shows what it grew', async () => {
  const stopped = { study_id: 'study-9', study: 'old', title: 'A <first> round', status: 'stopped', started_at: '2026-12-23T01:00:00Z', results: [], steps: [
    { title: 'Graph', kind: 'graph', area: 'MNIST_Digits', status: 'completed', growth: { steps: 5, kept: 0 } }, { title: 'Final', kind: 'final', area: 'MNIST_Digits', status: 'waiting' }] };
  const { top } = await page([stopped, baseline]);
  assert.match(top.innerHTML, /<summary data-keep="study-9">Stopped before a final test, .*: A &lt;first&gt; round<\/summary>.*<h3>The graph<\/h3>.*Kept no rule in 5 iterations\./s);
  assert.match((await page([{ ...stopped, stop_reason: 'canceled' }, baseline])).top.innerHTML, /<summary data-keep="study-9">The graph did not grow, so there was no final test, .*Kept no rule in 5 iterations\./s);
  assert.doesNotMatch((await page([{ ...stopped, steps: stopped.steps.slice(1) }, baseline])).top.innerHTML, /Stopped before/, 'nothing grew, so nothing is listed');
});

test('a study with several rules is headed by its question and counts the rules each policy won', async () => {
  const { line, top } = await page([grown({ verdicts: { 'graph against simple question': { verdict: 'better', why: 'more', right_before: 1, right_after: 2, n: 3, fixed: 1, broken: 0 } } }, { group: 'Rule 1' })]);
  assert.match(top.innerHTML, /<h2>Hidden rule: can it be learned\?<\/h2>.*<h3>Rule 1<\/h3>/s);
  assert.equal(line.innerHTML, 'A learned graph beat the simple question in the newest test.', 'no baseline, no number to beat');
  const better = { verdict: 'better', why: 'more', right_before: 1, right_after: 2, n: 3, fixed: 1, broken: 0 };
  const two = grown({ verdicts: { 'graph against simple question': better, 'tree against simple question': better } }, { group: 'Rule 1' });
  two.steps.push(...grown({ verdicts: { 'graph against simple question': better, 'tree against simple question': { verdict: 'did not grow' } } }, { group: 'Rule 2' }).steps);
  assert.equal((await page([two])).line.innerHTML, 'A learned graph beat the simple question on 2 of 2 rules, a learned tree on 1 of 2 rules in the newest test.');
});

test('the Overview shows both experiments, each with its exact question and its own numbers', async () => {
  const photos = { ...baseline, results: baseline.results.map((r) => ({ ...r, area: 'Generative_AI', right: r.right - 8 })) };
  const { card, line, top } = await page([{ ...baseline, results: [...baseline.results, ...photos.results] }]);
  const [, digits, images] = card.innerHTML.split('<article');
  assert.match(digits, /<h3>MNIST digits<\/h3>.*<blockquote>Question of MNIST_Digits &lt;\?&gt;<\/blockquote>.*<b>863<\/b> of 1,000 right<small>claude-haiku-5-5-low, the model that learns<.*<b>965<\/b> of 1,000 right<small>gpt-6-luna-low, the best model</s);
  assert.match(images, /<h3>GenAI images<\/h3>.*<blockquote>Question of Generative_AI &lt;\?&gt;<\/blockquote>.*<b>957<\/b> of 1,000 right.*No graph or tree has been grown from this question yet\..*href="\?area=Generative_AI#lab"/s);
  assert.doesNotMatch(card.innerHTML, /One\.|Reply in JSON/, 'the question alone, without rules or instructions');
  assert.doesNotMatch(line.innerHTML + top.innerHTML, /957|855/);
});

test('a side test with made-up labels appears on neither page', async () => {
  const better = { verdict: 'better', n: 200, readings: 5, right_before: 99, right_after: 198 };
  const side = grown({ verdicts: { 'graph against simple question': better } }, { area: 'Flagged_Digits', group: 'Rule 1: flag 3, 5 and 8' });
  const { line, top, card } = await page([side, baseline]);
  assert.doesNotMatch(line.innerHTML + top.innerHTML + card.innerHTML, /198|Rule 1|Flagged/);
  assert.match(line.innerHTML, /863 of 1,000/);
});

test('a learned policy that gained shows in its experiment, in words that fit the verdict', async () => {
  const v = { verdict: 'better', n: 1000, readings: 5, right_before: 965, right_after: 978, fixed: 16, broken: 3 };
  const said = async (verdict) => (await page([grown({ verdicts: { 'graph against simple question': { ...v, verdict } } }), baseline])).card.innerHTML;
  assert.match(await said('better'), /A learned graph took gpt-6-luna-low from 965 to <b>978 of 1,000<\/b> right\./);
  assert.match(await said('better, not proven'), /<\/b> right, which is not proven\./);
  assert.match(await said('no answer'), /No learned graph or tree has beaten the simple question yet\./);
});

test('a study shows its finished readings while it runs, with remarks, and older studies are folded', async () => {
  const tree = { 'tree against simple question': { verdict: 'did not grow', why: 'the run kept no rule' } };
  const now = { ...grown({ verdicts: tree }, { group: 'Rule 1', remarks: { tree: 'A reading <problem>.' } }), status: 'running' };
  now.steps.push({ title: 'Final', kind: 'final', area: 'MNIST_Digits', group: 'Rule 2', status: 'waiting' });
  const { top, card } = await page([now, { ...grown({ verdicts: tree }), study_id: 'study-0', status: 'stopped', started_at: '2026-12-21T20:00:00Z' }]);
  assert.match(top.innerHTML, /Dec 23, 2026, still running<.*<h3>Rule 1<\/h3>.*A reading &lt;problem&gt;\./s);
  assert.doesNotMatch(top.innerHTML, /Rule 2/);
  assert.match(top.innerHTML, /<summary data-keep="study-0">Earlier study, Dec 21, 2026: Hidden rule.*stopped early/s);
  assert.match(card.innerHTML, /No learned graph or tree has beaten the simple question yet/);
});

test('unfinished studies and a missing server are said on Results, and leave the Overview line empty', async () => {
  for (const [records, words] of [[null, /could not be loaded/], [[], /No study has finished on MNIST digits yet\./], [[{ ...baseline, status: 'stopped' }], /No study has finished/]]) {
    const { line, top, wait } = await page(records);
    // The request also breaks off when the reader leaves the page. What is on it stays until a moment later.
    if (!records) assert.deepEqual([line.hidden, top.hidden, top.innerHTML], [false, true, '']);
    await wait();
    assert.equal(line.innerHTML, '');
    assert.equal(line.hidden, true);
    assert.equal(top.hidden, false);
    assert.match(top.innerHTML, words);
  }
});

test('a study in which a larger model labels stands below, by name, and no headline counts it', async () => {
  const v = (verdict, right_before, right_after) => ({ verdict, n: 2500, readings: 1, right_before, right_after, p_adjusted: 0.01 });
  const learner = 'anthropic/claude-sonnet-5-6-low', haiku = 'anthropic/claude-haiku-5-5-low';
  const aside = { ...grown({ primary_reader: learner, verdicts: { 'graph against simple question': v('better', 2276, 2409) } }), title: 'A larger model learns', learner };
  const agreed = { ...grown({ primary_reader: haiku, verdicts: { 'graph against simple question': v('no answer', 2200, 2201) } }), study_id: 'study-3', started_at: '2026-12-23T10:00:00Z', learner: haiku };
  const judged = { ...aside, study_id: 'study-opus', study: 'opus', title: 'What the largest model says', learner: 'anthropic/claude-opus-5-6-low', steps: [{ title: 'It answers once', area: 'MNIST_Digits', kind: 'judges', status: 'completed', records: [] }] };
  const { line, top, card } = await page([aside, judged, agreed, baseline]);
  assert.match(line.innerHTML, /No learned rule has beaten the simple question yet\./);
  assert.doesNotMatch(line.innerHTML + card.innerHTML, /sonnet|opus|2,409/);
  assert.match(top.innerHTML, /Side test, Dec 23, 2026: What the largest model says<\/summary><article><p>claude-opus-5-6-low answered the simple question\. No graph or tree was tested\.<\/p>/);
  assert.match(top.innerHTML, /<h2>No learned rule beat the simple question<\/h2>.*The numbers to beat.*<h2>Side tests, outside the agreed experiment<\/h2>\s*<p>In these studies claude-opus-5-6-low or claude-sonnet-5-6-low labels in place of the cheap models\..*Side test, Dec 23, 2026: A larger model learns.*labeled by claude-sonnet-5-6-low<\/div>.*2,276 → 2,409 of 2,500/s);
  assert.match((await page([aside, baseline])).line.innerHTML, /No graph or tree has been grown from this question yet\./);
});

// One method for every model: a graph and a tree are held against similar labeled digits alone.
const qwen = 'local/qwen4-35b-a3b', ALIKE = 'second look, six similar digits';
const held = (verdict, right_before, right_after, fixed, broken) => ({ verdict, n: 4000, readings: 1, right_before, right_after, fixed, broken, p_adjusted: verdict === 'no answer' ? 0.27 : 0.0004 });
const kept = (kind, ...texts) => ({ title: `The ${kind}`, kind, area: 'MNIST_Digits', status: 'completed', records: [], growth: { steps: 4, kept: texts.length + 1, learned: texts.map((text) => ({ k: 2, text, between: [['4', '9']] })) } });
function method({ graph = held('better', 3869, 3940, 71, 0), tree = held('better', 3869, 3951, 86, 4), vote = 'better', learned = [2, 3], ...more } = {}) {
  const both = Object.fromEntries(Object.entries({ graph, tree }).filter(([, v]) => v));
  const final = { primary_reader: qwen, policies: [{ name: 'graph', learned: learned[0] }, { name: 'tree', learned: learned[1] }],
    verdicts: Object.fromEntries(Object.entries(both).map(([arm, v]) => [`${arm} against simple question`, held('better', 3814, v.right_after, 140, 12)])),
    comparisons: { [`${ALIKE} against simple question`]: { ...held(undefined, 3814, 3869, 60, 5), p: 1e-9 } }, level_0_against: { 'most similar digit, without a model': held('better', 3844, 3869, 132, 107) },
    against_level_0: both, against_second_look: both, against_vote: Object.fromEntries(Object.keys(both).map((arm) => [arm, held(vote, 3936, both[arm].right_after, 41, 37)])) };
  return { study_id: 'study-grow', study: 'mnist-qwen4-growth', experiment: 'one method', title: 'A graph and a tree grow', learner: qwen, status: 'completed', started_at: '2026-12-28T12:00:00Z', results: [],
    steps: [kept('graph', 'A 4 can be open.', 'A 9 is round.'), kept('tree', 'Is it <open>?'), { title: 'Final', kind: 'final', area: 'MNIST_Digits', status: 'completed', used_before: 4000, final }], ...more };
}
const looked = (study_id, images, wrong, right_of_all) => ({ study_id, study: study_id, experiment: 'one method', title: `Looks ${study_id}`, learner: qwen, status: 'completed', started_at: '2026-12-28T11:00:00Z', results: [],
  steps: [{ title: 'Again', kind: 'judges', area: 'MNIST_Digits', status: 'completed', records: [] }], looks: { first: { images, wrong, in_doubt: 300, wrong_in_doubt: 150, in_reach: 140 }, against: {},
    ways: { nearest: { images: 300, wrong_before: 150, wrong_after: 60, repaired: 90, spoiled: 0, p: 0, right_of_all, in_reach: 40 } } } });

test('the one method for every model has a place of its own, and what was learned counts beyond similar digits alone', async () => {
  const { line, top, card } = await page([method(), looked('study-half', 26278, 1305, 25439), grown({ verdicts: {} }), baseline]);
  const [ours, earlier] = top.innerHTML.split('<h2>The earlier experiment</h2>');
  assert.match(ours, /^<section class="standing-method"><h2>One method for every model<\/h2>.*<h3>With qwen4-35b-a3b the graph and the tree beat similar digits alone<\/h3>/s);
  assert.match(ours, /read 4,000 final images, all of them known from earlier tests\..*Four ways to ask about the same 4,000 digits/s);
  assert.match(ours, /The simple question<small>the baseline<\/small><\/th><td>3,814<small>95\.3%<\/small><\/td><td><\/td><td><\/td>.*Six similar labeled digits alone<small>what a graph or a tree has to beat<\/small><\/th><td>3,869</s);
  assert.match(ours, /The graph on top <span class="ui-chip ui-chip--good">Better<\/span><small>2 rules kept<\/small><\/th><td>3,940<small>98\.5%<\/small><\/td><td>71 \/ 0<\/td><td>&lt; 0\.001<\/td>/);
  // A question that stands in several branches counts once, as in the list below.
  assert.match(ours, /The tree on top .*<small>1 question kept<\/small><\/th><td>3,951.*What the tree learned<\/b>.*Is it &lt;open&gt;\?/s);
  // Against the simple question both look better still. That stands behind a title.
  assert.ok(ours.indexOf('Against the simple question, and every other comparison</summary>') < ours.indexOf('3,814 → 3,940'));
  assert.match(ours, /Before that, Dec 28, 2026: Looks study-half<\/summary><article><h4>What a second look changes/);
  assert.match(earlier, /^\s*<p>These studies began before December 27\..*The numbers to beat/s);
  assert.doesNotMatch(top.innerHTML, /Side test|do not count|labeled by/);
  // The numbers of the earlier experiment stay as they were, and the Overview names both.
  assert.match(line.innerHTML, /No learned rule has beaten the simple question yet\.|No graph or tree has been grown/);
  assert.doesNotMatch(line.innerHTML, /qwen/);
  assert.match(card.innerHTML, /<b>One method for every model:<\/b> With qwen4-35b-a3b the graph and the tree beat similar digits alone\. <a href="\?area=MNIST_Digits#findings">See how/);
  // Without it nothing on the page changes.
  assert.doesNotMatch((await page([baseline])).top.innerHTML, /One method|The earlier experiment/);
});

test('the headline of the one method claims no more than the comparison with similar digits alone', async () => {
  const flat = (after) => held('no answer', 3869, after, 9, 4);
  for (const [study, said, more] of [
    [method({ graph: flat(3874) }), 'With qwen4-35b-a3b only the tree beat similar digits alone'],
    [method({ graph: flat(3874), tree: held('worse', 3869, 3800, 1, 70) }), 'With qwen4-35b-a3b neither the graph nor the tree surely beat similar digits alone'],
    [method({ graph: flat(3874), tree: null, learned: [2, 0] }), 'With qwen4-35b-a3b the graph did not surely beat similar digits alone, and the tree kept no question',
      /The tree on top<small>it kept no question, so it answers like similar digits alone<\/small><\/th><td>3,869<small>96\.7%<\/small><\/td><td><\/td><td><\/td>/],
    [method({ tree: null, learned: [2, 0] }), 'With qwen4-35b-a3b only the graph beat similar digits alone'],
    [method({ graph: null, tree: null, learned: [0, 0] }), 'With qwen4-35b-a3b the graph kept no rule and the tree kept no question'],
    [method({ vote: 'no answer' }), 'With qwen4-35b-a3b the graph and the tree beat similar digits alone, but a simpler change may explain it',
      /<p>The graph and the tree did not surely beat the vote of the seven most similar digits \(3,936 right\), so that may explain both gains\.<\/p>/]]) {
    const { top, card } = await page([study, baseline]);
    assert.ok(top.innerHTML.includes(`<h3>${said}</h3>`), said);
    assert.ok(card.innerHTML.includes(`</b> ${said}.`), said);
    if (more) assert.match(top.innerHTML, more);
  }
  const stopped = method({ status: 'stopped' });
  stopped.steps[2].status = 'stopped';
  Object.assign(stopped.steps[2].final, { readings_due: 1, verdicts: {} });
  assert.match((await page([stopped, baseline])).top.innerHTML, /<h3>With qwen4-35b-a3b the final test is not finished<\/h3>.*This test is not finished\./s);
});

test('a graph that kept nothing stands in the table as what it is: similar digits alone, without a verdict', async () => {
  // The server adds its comparison, because both were planned and the correction counts both.
  const empty = { ...held('no answer', 3869, 3869, 0, 0), p: 1, p_adjusted: 1 };
  const { top } = await page([method({ graph: empty, tree: held('better, not proven', 3869, 3880, 14, 3), learned: [0, 3] }), baseline]);
  assert.match(top.innerHTML, /The graph on top <span class="ui-chip">Did not grow<\/span><small>it kept no rule, so it answers like similar digits alone<\/small><\/th><td>3,869<small>96\.7%<\/small><\/td><td>0 \/ 0<\/td><td>1\.000<\/td>/);
  assert.match(top.innerHTML, /p: how likely chance alone is to do that, corrected for two comparisons, the graph’s and the tree’s\.<\/p>/);
  assert.match(top.innerHTML, /<h3>With qwen4-35b-a3b the tree did not surely beat similar digits alone, and the graph kept no rule<\/h3>/);
  // One comparison needs no correction, and the note claims none.
  assert.doesNotMatch((await page([method({ tree: null, learned: [2, 0] }), baseline])).top.innerHTML, /corrected for two comparisons/);
});

test('until its final test the one method shows what similar digits alone get, and what has grown so far', async () => {
  const [half, small] = [looked('study-half', 26278, 1305, 25439), looked('study-small', 4600, 168, 4546)];
  const { top, card, change } = await page([{ ...half, status: 'running', looks: null }, small, baseline]);
  assert.match(top.innerHTML, /<h3>With qwen4-35b-a3b no graph or tree has grown yet<\/h3>.*4,600 digits to learn from.*<td>4,432<small>96\.3%<.*<td>4,546<small>98\.8%<.*The graph on top<small>not grown yet<\/small><\/th><td>—<\/td><\/tr>/s);
  assert.match(top.innerHTML, /Running now, Dec 28, 2026: Looks study-half<.*Before that, Dec 28, 2026: Looks study-small</s);
  assert.match(card.innerHTML, /no graph or tree has grown yet\./);
  const [graph, tree, final] = method().steps, { growth, ...bare } = tree;
  const now = method({ status: 'running', steps: [graph, { ...bare, status: 'running', progress: { done: 2, of: 4, learned: [{ k: 1, text: 'Is it round?' }] } }, { ...final, status: 'waiting', final: undefined }] });
  await change([now, half, small, baseline]);
  assert.match(top.innerHTML, /<h3>qwen4-35b-a3b is growing a tree now<\/h3>.*26,278 digits to learn from.*The graph on top<small>2 rules kept, final test still to come<.*The tree on top<small>growing now, iteration 2 of 4, 1 question kept so far</s);
  assert.match(top.innerHTML, /What the graph learned<\/b>.*A 4 can be open\..*What the tree learned so far<\/b>.*Is it round\?/s);
  assert.doesNotMatch(top.innerHTML, /<h2>A tree is growing now/, 'it stands in one place');
  assert.match(card.innerHTML, /qwen4-35b-a3b is growing a tree now\./);
  await change([method({ status: 'running', steps: [graph, tree, { ...final, status: 'running', final: undefined }] }), half, baseline]);
  assert.match(top.innerHTML, /<h3>With qwen4-35b-a3b the final test is running now<\/h3>.*1 question kept, final test still to come</s);
  // A growth that broke off has no result. Once there is a final test, an earlier try waits behind its title.
  const broke = method({ study_id: 'study-broke', status: 'stopped', steps: [graph, { ...bare, status: 'stopped' }, { ...final, status: 'waiting', final: undefined }] });
  await change([broke, half, baseline]);
  assert.match(top.innerHTML, /<h3>With qwen4-35b-a3b the growth stopped before its final test<\/h3>.*2 rules kept, final test still to come<.*The tree on top<small>stopped early</s);
  await change([{ ...method(), study_id: 'study-again' }, broke, method({ study_id: 'study-old', tree: held('no answer', 3869, 3874, 9, 4) }), baseline]);
  assert.match(top.innerHTML, /<h3>With qwen4-35b-a3b the graph and the tree beat similar digits alone<\/h3>.*Stopped before a final test, .*Before that, .*<h2>With qwen4-35b-a3b only the graph beat similar digits alone<\/h2>/s);
});

test('a graph that could show labeled pictures is not said to beat a tree on equal terms', async () => {
  const v = (right_before, right_after) => ({ verdict: 'better', n: 5000, readings: 1, right_before, right_after, p_adjusted: 0.001 });
  const study = grown({ verdicts: { 'graph against simple question': v(4673, 4866), 'graph against tree': v(4804, 4866) } });
  const graph = (rule) => ({ title: 'Graph', kind: 'graph', area: 'MNIST_Digits', status: 'completed', records: [], growth: { steps: 3, kept: 1, learned: [rule] } });
  const shown = async (rule) => { const { top, card } = await page([{ ...study, steps: [graph(rule), ...study.steps] }, baseline]); return top.innerHTML + card.innerHTML; };
  const said = /beat the learned tree, which got 4,804\. The graph could also show the judges labeled pictures, which the tree could not\./;
  assert.match(await shown({ text: 'Compare.', examples: [{ label: '4', src: 'a.png' }] }), said);
  assert.match(await shown({ text: 'Compare.', examples: [{ label: '4', src: 'a.png' }] }), /which the tree could not\. So this compares more than their shape\./);
  assert.doesNotMatch(await shown({ text: 'A closed top is a 9.' }), /labeled pictures/);
});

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

async function page(records) {
  const line = { innerHTML: '', hidden: false }, top = { innerHTML: '', hidden: true }, card = { innerHTML: '', hidden: true };
  const window = { rushActiveDemo: () => ({ id: 'mnist', policyGraph: { area: 'MNIST_Digits' } }), rushAreaQuery: (area) => `area=${area}`,
    rushStudies: Promise.resolve(records && { records }) };
  const scope = { window, Intl, document: { getElementById: (id) => ({ introStanding: line, studyStanding: top, introExperiments: card }[id]) },
    fetch: async (url) => ({ ok: true, text: async () => `Instructions\n\nReply in JSON.\n\nQuestion\n\nQuestion of ${/area=(\w+)/.exec(url)[1]} <?>\n\nRules\n- One.` }) };
  for (const name of ['study-format.js', 'study-verdicts.js', 'standing.js']) runInNewContext(source(name), scope);
  for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve));
  return { line, top, card };
}

test('the number to beat comes from the finished baseline, best single reader included', async () => {
  const { line, top } = await page([baseline]);
  assert.match(line.innerHTML, /The simple question gets <b>955 of 1,000<\/b> new digits right\. No graph or tree has been grown from it yet\./);
  assert.match(top.innerHTML, /<h2>The number to beat is 955 of 1,000<\/h2>/);
  assert.match(top.innerHTML, /Asked again, they got 959, and 21 answers changed\. The best single reader was gpt-6-luna-low with 965\./);
  assert.equal(top.hidden, false);
});

test('a finished growth study leads, and only a win beyond chance counts as one', async () => {
  const against = { n: 1000, right_before: 965, right_after: 978, readings: 1, fixed: 16, broken: 3, p: 0.0044 };
  const won = await page([grown({ verdicts: null, comparisons: { 'graph against simple question': against } }), baseline]);
  assert.match(won.line.innerHTML, /A learned graph beat it in the newest test\./);
  assert.ok(won.top.innerHTML.indexOf('A learned graph beat the simple question') < won.top.innerHTML.indexOf('The number to beat'));
  // Two policies tried: each must clear half of the usual 5%.
  const close = { ...against, p: 0.03 };
  const lost = await page([grown({ verdicts: null, comparisons: { 'graph against simple question': close, 'tree against simple question': close } }), baseline]);
  assert.match(lost.line.innerHTML, /No learned rule has beaten it yet\./);
  assert.match(lost.top.innerHTML, /<h2>No learned rule beat the simple question<\/h2>/);
  // A tree on ten digits has two readers. A gain for one of them alone is no win.
  const readers = (gemini) => ({ verdicts: null, comparisons: {}, other_comparisons: { 'decisions/gpt-6-luna': { 'tree against simple question': against }, 'decisions/gemini-decision-2': { 'tree against simple question': gemini } } });
  assert.match((await page([grown(readers(close)), baseline])).line.innerHTML, /No learned rule has beaten it yet\./);
  assert.match((await page([grown(readers(against)), baseline])).line.innerHTML, /A learned tree beat it in the newest test\./);
  // The simple question differed from itself: whole readings drift, and a win proves nothing.
  const drifted = await page([grown({ verdicts: null, comparisons: { 'graph against simple question': against }, same_question_twice: { right_before: 965, right_after: 940, p: 0.01 } }), baseline]);
  assert.match(drifted.line.innerHTML, /No learned rule has beaten it yet\./);
  assert.match(drifted.top.innerHTML, /Whole readings drift, so none of these results is safe\./);
});

test('a gain inside the tolerance is named, and named as not proven', async () => {
  const gain = { verdict: 'better, not proven', why: 'recall rose, and FPR slipped less than 0.03', right_before: 886, right_after: 899, n: 1000, readings: 5, fixed: 60, broken: 41 };
  const { line, top } = await page([grown({ verdicts: { 'graph against simple question': gain, 'tree against simple question': { ...gain, verdict: 'no answer' } } }), baseline]);
  assert.match(line.innerHTML, /right\. A learned graph did better than it in the newest test, but that is not proven\.$/);
  assert.match(top.innerHTML, /<h2>A learned graph did better than the simple question, not proven<\/h2>/);
  assert.match(top.innerHTML, /<span class="ui-chip ui-chip--cool">Better, not proven<\/span>/);
});

test('a win that a control may explain is not called learning', async () => {
  const better = { verdict: 'better', why: 'more', right_before: 886, right_after: 910, n: 1000, readings: 5, fixed: 60, broken: 30 };
  const final = (tuned) => ({ verdicts: { 'graph against simple question': better }, against_tuned_cutoff: { graph: { ...better, p_adjusted: 0.3, verdict: tuned } } });
  const doubted = await page([grown(final('no answer')), baseline]);
  assert.match(doubted.line.innerHTML, /A learned graph beat it in the newest test, but a simpler change may explain it\./);
  assert.match(doubted.top.innerHTML, /<h2>A learned graph beat the simple question, but a simpler change may explain it<\/h2>/);
  assert.match((await page([grown(final('better')), baseline])).line.innerHTML, /A learned graph beat it in the newest test\.$/);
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
  assert.match(digits, /<h3>MNIST digits<\/h3>.*<blockquote>Question of MNIST_Digits &lt;\?&gt;<\/blockquote>.*<b>955<\/b> of 1,000 right<small>2 judges by majority/s);
  assert.match(images, /<h3>GenAI images<\/h3>.*<blockquote>Question of Generative_AI &lt;\?&gt;<\/blockquote>.*<b>947<\/b> of 1,000 right.*No graph or tree has been grown from it yet\..*href="\?area=Generative_AI#lab"/s);
  assert.doesNotMatch(card.innerHTML, /One\.|Reply in JSON/, 'the question alone, without rules or instructions');
  assert.doesNotMatch(line.innerHTML + top.innerHTML, /947/);
});

test('a side test with made-up labels appears on neither page', async () => {
  const better = { verdict: 'better', n: 200, readings: 5, right_before: 99, right_after: 198 };
  const side = grown({ verdicts: { 'graph against simple question': better } }, { area: 'Flagged_Digits', group: 'Rule 1: flag 3, 5 and 8' });
  const { line, top, card } = await page([side, baseline]);
  assert.doesNotMatch(line.innerHTML + top.innerHTML + card.innerHTML, /198|Rule 1|Flagged/);
  assert.match(line.innerHTML, /955 of 1,000/);
});

test('a learned policy that gained shows in its experiment, in words that fit the verdict', async () => {
  const v = { verdict: 'better', n: 1000, readings: 5, right_before: 965, right_after: 978, fixed: 16, broken: 3 };
  const said = async (verdict) => (await page([grown({ verdicts: { 'graph against simple question': { ...v, verdict } } }), baseline])).card.innerHTML;
  assert.match(await said('better'), /A learned graph took gpt-6-luna-low from 965 to <b>978 of 1,000<\/b> right\./);
  assert.match(await said('better, not proven'), /<\/b> right, which is not proven\./);
  assert.match(await said('no answer'), /No learned graph or tree has beaten it yet\./);
});

test('a study shows its finished readings while it runs, with remarks, and older studies are folded', async () => {
  const tree = { 'tree against simple question': { verdict: 'did not grow', why: 'the run kept no rule' } };
  const now = { ...grown({ verdicts: tree }, { group: 'Rule 1', remarks: { tree: 'A reading <problem>.' } }), status: 'running' };
  now.steps.push({ title: 'Final', kind: 'final', area: 'MNIST_Digits', group: 'Rule 2', status: 'waiting' });
  const { top, card } = await page([now, { ...grown({ verdicts: tree }), study_id: 'study-0', status: 'stopped', started_at: '2026-12-21T20:00:00Z' }]);
  assert.match(top.innerHTML, /Dec 23, 2026, still running<.*<h3>Rule 1<\/h3>.*A reading &lt;problem&gt;\./s);
  assert.doesNotMatch(top.innerHTML, /Rule 2/);
  assert.match(top.innerHTML, /<summary>Earlier study, Dec 21, 2026: Hidden rule.*stopped early/s);
  assert.match(card.innerHTML, /No learned graph or tree has beaten it yet/);
});

test('unfinished studies and a missing server are said on Results, and leave the Overview line empty', async () => {
  for (const [records, words] of [[null, /could not be loaded/], [[], /No study has finished on MNIST digits yet\./], [[{ ...baseline, status: 'stopped' }], /No study has finished/]]) {
    const { line, top } = await page(records);
    assert.equal(line.innerHTML, '');
    assert.equal(line.hidden, true);
    assert.equal(top.hidden, false);
    assert.match(top.innerHTML, words);
  }
});

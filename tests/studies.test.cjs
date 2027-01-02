'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const source = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');
const study = { id: 'one', title: 'First <b>study</b>', asks: 'What changes?', cap_usd: 60, estimate_usd: 2.5, steps: [{ title: 'Read twice' }], ready: true };
const spend = { schema: 1, total_usd: 1.5, unattributed_usd: 0, rows: [
  { step: 0, stage: 'start', role: 'judge', model_id: 'openai/gpt-6-luna-low', calls: 2, input_tokens: 9, output_tokens: 1, cost_usd: 1.5 }] };
const record = { study_id: 'study-1', study: 'one', title: 'First study', status: 'stopped', stop_reason: 'cost_cap', started_at: '2026-12-22T19:00:00Z',
  cap_usd: 60, cost_usd_total: 1.5, spend, steps: [{ title: 'Read twice', status: 'completed' }, { title: 'Read again', status: 'waiting' }], results: [
    { area: 'MNIST_Digits', policy: 'simple question', reader: 'panel', reading: 1, n: 1000, right: 970, recall: 0.97, fpr: 0.0033, changed: null },
    { area: 'MNIST_Digits', policy: 'simple question', reader: 'panel', reading: 2, n: 1000, right: 971, recall: 0.971, fpr: 0.0032, changed: 7 },
    { area: 'Generative_AI', policy: 'simple question', reader: 'decisions/gpt-6-luna', reading: 1, n: 1000, right: 900, recall: 0.9, fpr: 0, changed: null }] };

async function page(answer, { code = 'typed', demo = 'genai', readings = {} } = {}) {
  const posts = [], asked = [], events = {};
  const host = { dataset: {}, hidden: true, innerHTML: '', querySelectorAll: () => [], querySelector: () => null, contains: () => false,
    addEventListener: (name, run) => { events[name] = run; } };
  const window = {
    rushSideTest: demo === 'flag', rushActiveDemo: () => ({ id: demo === 'flag' ? 'mnist' : demo, policyGraph: { area: { genai: 'Generative_AI', mnist: 'MNIST_Digits', flag: 'Flagged_Digits' }[demo] } }),
    rushAreaQuery: (area) => `area=${area}`, setTimeout: () => 0, clearTimeout() {},
    rushApiGetJson: async (path) => (path === '/api/studies' ? { day: { spent_usd: 1.5, limit_usd: 60, reached: false }, ...answer }
      : readings[path] || { jobs: [{ kind: 'study', study: 'other', job_id: 'job-0' }, { kind: 'study', study: 'one', job_id: 'job-1' }] }),
    rushApiPostJson: async (...args) => { posts.push(args); return {}; },
    rushAskLaunchCode: async (message) => { asked.push(message); return code; },
    rushApiOnReady: (run) => run({ available: true })
  };
  const told = [];
  window.dispatchEvent = ({ detail }) => told.push(detail);
  const scope = { window, Intl, document: { getElementById: () => host }, CustomEvent: class { constructor(type, { detail }) { Object.assign(this, { type, detail }); } } };
  for (const name of ['spend.js', 'study-format.js', 'study-verdicts.js', 'study-readings.js', 'studies.js']) runInNewContext(source(name), scope);
  await window.rushStudies;
  const send = (type) => async (selector, dataset = {}, value) => {
    events[type]({ target: { value, closest: (wanted) => (wanted === selector ? { dataset } : null) } });
    await new Promise((resolve) => setImmediate(resolve));
  };
  const toggle = async (target) => { events.toggle({ target }); await new Promise((resolve) => setImmediate(resolve)); };
  return { host, posts, asked, told, click: send('click'), pick: send('change'), toggle };
}

test('a ready study states its cost and starts with the study name alone', async () => {
  const { host, posts, asked, click } = await page({ running: false, studies: [study], records: [] });
  assert.equal(host.hidden, false);
  assert.match(host.innerHTML, /<b>\$1\.50<\/b> spent today\. All paid runs share a limit of \$60 a day\./);
  assert.match(host.innerHTML, /data-start-study="one">Start, about \$2\.50</);
  assert.doesNotMatch(host.innerHTML, /<b>study/);
  for (let n = 1; n <= 2; n += 1) {
    await click('[data-start-study]', { startStudy: 'one' });
    assert.equal(asked.length, n, 'the password is asked every time');
  }
  assert.match(asked[0], /costs about \$2\.50\. It stops if today’s spending reaches \$60\. Enter the password to start it/);
  assert.deepEqual(JSON.parse(JSON.stringify(posts[0])), ['/api/studies/start', { study: 'one', allow_spend: true, launch_pin: 'typed' }]);
});

test('the study that ran last is listed first', async () => {
  const studies = ['never', 'one', 'two'].map((id) => ({ ...study, id }));
  const records = [{ ...record, study: 'two', study_id: 'study-2', started_at: '2026-12-23T01:00:00Z', status: 'running' }, record];
  const { host } = await page({ running: true, studies, records });
  assert.deepEqual([...host.innerHTML.matchAll(/study-card" data-study="(\w+)"/g)].map((m) => m[1]), ['two', 'one', 'never']);
});

test('a stopped study can go on where it stopped', async () => {
  const stopped = { ...study, resume: 'study-1' };
  const { host, posts, asked, click } = await page({ running: false, studies: [stopped], records: [record] });
  assert.match(host.innerHTML, /ui-btn--primary" data-start-study="one" data-resume="study-1">Continue</);
  assert.match(host.innerHTML, /ui-btn" data-start-study="one">Start again, about \$2\.50</);
  await click('[data-start-study]', { startStudy: 'one', resume: 'study-1' });
  assert.match(asked[0], /goes on with the step that stopped/);
  assert.deepEqual(JSON.parse(JSON.stringify(posts[0][1])), { study: 'one', resume: 'study-1', allow_spend: true, launch_pin: 'typed' });
});

test('a step that started again keeps its first try, with its cost and record', async () => {
  const steps = [{ title: 'Read twice', area: 'Generative_AI', status: 'completed', cost_usd: 1.2, records: [{ kind: 'graph', id: 'exp-2' }],
    earlier_tries: [{ cost_usd: 0.74, records: [{ kind: 'graph', id: 'exp-1' }] }] }];
  const resumed = [{ at: '2026-12-22T21:00:00Z', git_commit: 'b'.repeat(40) }];
  const { host } = await page({ running: false, studies: [], records: [{ ...record, git_commit: 'a'.repeat(40), resumed, steps }] });
  assert.match(host.innerHTML, /run by [^,]*code version <code>aaaaaaa<\/code><\/a>, continued Dec 22, [^<]* by [^,]*code version <code>bbbbbbb<\/code>/);
  // A release marks its own parts behind the number. The link leads to the commit all the same.
  const marked = (await page({ running: false, studies: [], records: [{ ...record, git_commit: `${'c'.repeat(40)}+site`, steps }] })).host.innerHTML;
  assert.ok(marked.includes(`/commit/${'c'.repeat(40)}"`) && !marked.includes('+site') && !marked.includes('%2Bsite'));
  assert.match(host.innerHTML, /Read twice<\/b><span>Done · \$1\.20<\/span>/);
  assert.match(host.innerHTML, /An earlier try stopped · \$0\.74<\/span><a href="\?area=Generative_AI&run=exp-1#run-history">/);
});

test('spending is split by agent and model for today, and for all time when asked', async () => {
  const day = { spent_usd: 1.5, limit_usd: 60, reached: false, spend };
  const readings = { '/api/spending': { spend: { ...spend, total_usd: 90.25 } } };
  const { host, toggle } = await page({ running: false, day, studies: [study], records: [] }, { readings });
  assert.match(host.innerHTML, /Today, by agent and model<\/summary><div class="spend"><h4>Today <span>\$1\.50<\/span>/);
  assert.match(host.innerHTML, /<b>Judges<\/b><span>\$1\.50 · 100%/);
  assert.match(host.innerHTML, /All time, both datasets<\/summary><p[^>]*>Adding up every run…/);
  await toggle({ open: true, firstElementChild: { dataset: { keep: 'today' } } });
  assert.doesNotMatch(host.innerHTML, /90\.25/);
  await toggle({ open: true, firstElementChild: { dataset: { keep: 'all-time' } } });
  assert.match(host.innerHTML, /<h4>Every run on record <span>\$90\.25<\/span>/);
});

test('calls whose cost was not recorded are named beside the total', () => {
  const window = {};
  runInNewContext(source('spend.js'), { window, Intl });
  const row = (model_id, more) => ({ step: 1, role: 'drafter', model_id, calls: 12, input_tokens: 0, output_tokens: 0, cached_input_tokens: 0, cost_usd: 0, ...more });
  const html = (...rows) => window.rushSpend.html({ total_usd: 2, unattributed_usd: 0, rows: [row('judge', { role: 'judge', cost_usd: 2, input_tokens: 9 }), ...rows] });
  assert.match(html(row('writer'), row('writer', { step: 2 })), /Not in this total: 24 calls to writer\. The run did not record what they cost\./);
  assert.doesNotMatch(html(row('own-machine', { input_tokens: 500 })), /Not in this total/, 'a model that is free of charge has tokens');
});

test('a final test has its own line in the spending by step', () => {
  const window = {};
  runInNewContext(source('spend.js'), { window, Intl });
  const row = (step, stage, cost_usd) => ({ step, stage, role: 'judge', model_id: 'one', calls: 1, input_tokens: 1, output_tokens: 1, cost_usd });
  const html = window.rushSpend.html({ total_usd: 20, unattributed_usd: 0, rows: [row(0, 'final', 15.66), row(0, 'start', 3.62), row(1, 'training', 0.72)] });
  assert.match(html, /Start<\/th><td>\$3\.62<.*Step 1<\/th><td>\$0\.72<.*Final test<\/th><td>\$15\.66</s);
});

test('closing the password dialog spends nothing', async () => {
  const { posts, click } = await page({ running: false, studies: [study], records: [] }, { code: '' });
  await click('[data-start-study]', { startStudy: 'one' });
  assert.equal(posts.length, 0);
});

test('a study that ran says so, and running it again comes second to its results', async () => {
  const finished = { ...record, status: 'completed', stop_reason: null };
  const running = { ...finished, status: 'running', steps: ['completed', 'running', 'running', 'waiting'].map((status) => ({ title: 'Read', status })) };
  const { host } = await page({ running: false, studies: [study], records: [finished] });
  assert.match(host.innerHTML, /Finished, started Dec 22, 2026\..*data-see-record="study-1">See the results<.*class="ui-btn" data-start-study="one">Run again, about \$2\.50</s);
  const { host: busy } = await page({ running: true, studies: [study, { ...study, id: 'two', blocked: true }], records: [running] });
  assert.match(busy.innerHTML, /This study is running\..*data-see-record="study-1">Follow it<.*Another run on this dataset is in progress\./s);
  assert.match(busy.innerHTML, /Running, steps 2 and 3 of 4/);
  assert.doesNotMatch(busy.innerHTML, /data-start-study/);
});

test('no start button while a run is in progress or before the images are there', async () => {
  for (const [answer, words] of [
    [{ running: false, studies: [{ ...study, waits_for: 'the review' }], records: [] }, /This waits for the review\./],
    [{ running: true, studies: [{ ...study, blocked: true }], records: [] }, /Another run on this dataset is in progress\. This can start when it ends\./],
    [{ running: false, day: { spent_usd: 59.98, limit_usd: 60, reached: true }, studies: [study], records: [] }, /Today’s limit is reached/],
    [{ running: false, studies: [{ ...study, ready: false }], records: [] }, /not on this server yet/]]) {
    const { host } = await page(answer);
    assert.doesNotMatch(host.innerHTML, /data-start-study/);
    assert.match(host.innerHTML, words);
  }
  assert.equal((await page({ running: false, studies: [], records: [] })).host.hidden, true);
  // The other dataset is an experiment of its own, so its run keeps nothing here from starting.
  assert.match((await page({ running: true, studies: [study], records: [] })).host.innerHTML, /data-start-study="one"/);
});

test('a study that was just started says so, and leaves the others alone', async () => {
  const { host, click } = await page({ running: false, studies: [study, { ...study, id: 'two' }], records: [] });
  await click('[data-start-study]', { startStudy: 'one' });
  const [, one, two] = host.innerHTML.split('<article');
  assert.match(one, /This study is starting\./);
  assert.doesNotMatch(one, /data-start-study/);
  assert.match(two, /data-start-study="two"/);
});

test('a study that ended because nothing grew is finished, and has nothing to go on with', async () => {
  const steps = [{ title: 'Grow', kind: 'tree', area: 'Generative_AI', status: 'completed', growth: { steps: 9, kept: 0 } }, { title: 'Final', kind: 'final', area: 'Generative_AI', status: 'stopped' }];
  const { host } = await page({ running: false, studies: [{ ...study, resume: 'study-1' }], records: [{ ...record, stop_reason: 'canceled', steps, results: [] }] });
  assert.match(host.innerHTML, /Finished, nothing grew, started Dec 22, 2026\..*See the results<.*Run again/s);
  assert.match(host.innerHTML, /<b>First study<\/b><span>Dec 22, 2026 · Finished, nothing grew<.*<b>Final<\/b><span>Not needed, nothing grew</s);
  assert.doesNotMatch(host.innerHTML, /data-resume|stopped early|Canceled/);
});

test('a final test that the learning model has finished can go on for the others', async () => {
  const final = { readings_due: 5, primary_reader: 'openai/gpt-6-luna-low', best_start: 'google/gemini-3.5-flash-lite', verdicts: { 'graph against simple question': { verdict: 'better', readings: 5, n: 1000, right_before: 900, right_after: 950, fixed: 60, broken: 10 } } };
  const row = (reader, right, unanswered) => ({ area: 'Generative_AI', images: 'final', step: 0, policy: 'simple question', reader, reading: 1, n: 1000, right, unanswered, recall: 0.9, fpr: 0.1 });
  const { host } = await page({ running: false, studies: [{ ...study, resume: 'study-1' }], records: [{ ...record, stop_reason: 'canceled', steps: [{ title: 'Final', kind: 'final', area: 'Generative_AI', status: 'stopped', records: [], final }],
    results: [row('openai/gpt-6-luna-low', 900, 0), row('decisions/gemini-decision-2', 0, 1000)] }] });
  assert.match(host.innerHTML, /Not every model read the final images\..*data-resume="study-1"[^>]*>Continue</s);
  assert.match(host.innerHTML, /Finished, not read by every model<.*<td>900<.*Has not read these images: gemini-decision-2 · Decisions API, gemini-3\.5-flash-lite\./s);
  assert.doesNotMatch(host.innerHTML, /<td>0<|not finished|stopped early/);
  // Opus read the images of this test in a later study.
  const later = await page({ running: false, studies: [], records: [{ ...record, steps: [{ title: 'Final', kind: 'final', area: 'Generative_AI', status: 'completed', records: [], final: { ...final, best_start_later: true } }], results: [row('openai/gpt-6-luna-low', 900, 0)] }] });
  assert.doesNotMatch(later.host.innerHTML, /Has not read/);
});

test('a record shows one table per dataset, this dataset first, with its spending', async () => {
  const { host } = await page({ running: false, studies: [], records: [record] });
  const html = host.innerHTML;
  assert.ok(html.indexOf('GenAI images · 1,000') < html.indexOf('MNIST digits · 1,000'));
  assert.match(html, /Stopped at its spending limit/);
  assert.match(html, /Read again<\/b><span>Not run/);
  assert.match(html, /study-cost">\$1\.50</);
  assert.match(html, /gpt-6-luna · Decisions API/);
  assert.match(html, /All judges, by majority, <\/span>Asked again<small>7 answers changed<\/small><\/th>/);
  assert.match(html, /<td>970<\/td><td>97%<\/td><td>0\.33%<\/td><\/tr>/);
  assert.match(html, /<td>971<\/td><td>97\.1%<\/td><td>0\.32%<\/td><\/tr>/);
  assert.match(html, /Judges<\/b><span>\$1\.50 · 100%/);
});

test('cancel stops the job that runs the study', async () => {
  const running = { ...record, status: 'running', stop_reason: null, steps: [{ title: 'Read twice', status: 'running' }, record.steps[1]] };
  const { host, posts, click } = await page({ running: true, studies: [study], records: [running] });
  assert.match(host.innerHTML, /Running, step 1 of 2/);
  assert.match(host.innerHTML, /data-cancel-study="one"/);
  await click('[data-cancel-study]', { cancelStudy: 'one' });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(posts[0][0], '/api/runs/job-1/cancel');
});

test('the page holds only its own dataset, and says what the whole study cost', async () => {
  const steps = [
    { title: 'Read the digits', area: 'MNIST_Digits', status: 'completed', cost_usd: 1, records: [] },
    { title: 'Read the photos', area: 'Generative_AI', status: 'completed', cost_usd: 0.5, split_fingerprint: 'f'.repeat(64), manifest_sha256: 'e'.repeat(64), records: [{ kind: 'graph', id: 'exp-1' }] }];
  const { host } = await page({ running: false, records: [{ ...record, steps }],
    studies: [{ ...study, steps }, { ...study, id: 'digits', title: 'Digits only', steps: [steps[0]] }] });
  const html = host.innerHTML;
  assert.match(html, /<caption>GenAI images · 1,000/);
  assert.doesNotMatch(html, /<caption>MNIST|Read the digits|Digits only/);
  assert.match(html, /1 step here, 1 on the other dataset/);
  assert.match(html, /study-cost">\$0\.50<.*In total it cost \$1\.50\./s);
  assert.match(html, /href="\?area=Generative_AI&run=exp-1#run-history"/);
  assert.match(html, /href="\?area=Generative_AI&run=exp-1#summary"/);
  assert.match(html, /<code>ffffffffffff<\/code>, image list <code>eeeeeeeeeeee<\/code>/);
});

test('every step links to its record, and a direct reading lists its wrong answers first', async () => {
  const steps = [
    { title: 'Judges', area: 'MNIST_Digits', status: 'completed', cost_usd: 1, split_fingerprint: 'f'.repeat(64), manifest_sha256: 'e'.repeat(64),
      records: [{ kind: 'graph', id: 'exp-1' }] },
    { title: 'Direct', area: 'Generative_AI', status: 'completed', cost_usd: 0.5, records: [{ kind: 'direct', id: 'zs-1', reader: 'decisions/gpt-6-luna' }] }];
  const row = (image_id, answer, extra = {}) => ({ image_id, truth: 'gen_ai', answer, confidence: 0.8, probabilities: { gen_ai: 0.1, not_gen_ai: 0.9 }, error: null, repo_rel_path: `data/${image_id}.jpg`, ...extra });
  const { host, click } = await page({ running: false, studies: [], records: [{ ...record, steps }] }, { readings: {
    '/api/studies/readings/zs-1': { provider_model: 'luna', calls: 3, known_cost_usd: 0.5, price_input_per_mtok_usd: 1, answers: [
      row('right', 'gen_ai'), row('wrong', 'not_gen_ai'), row('silent', null, { error: 'no_<answer>' })] } } });
  assert.doesNotMatch(host.innerHTML, /MNIST_Digits/);
  await click('[data-reading]', { reading: 'zs-1', studyId: 'study-1' });
  assert.match(host.innerHTML, /1 right, 1 wrong, 1 without an answer/);
  assert.match(host.innerHTML, /Said <b>Photo<\/b>, probability 90%/);
  assert.match(host.innerHTML, /No answer \(no &lt;answer&gt;\)/);
  assert.match(host.innerHTML, /href="\/api\/studies\/readings\/zs-1" download/);
  assert.doesNotMatch(host.innerHTML, /data%2Fright\.jpg/);
  await click('[data-reading-every]');
  assert.ok(host.innerHTML.indexOf('data%2Fwrong.jpg') < host.innerHTML.indexOf('data%2Fright.jpg'));
  await click('[data-reading-close]');
  assert.doesNotMatch(host.innerHTML, /study-reading"/);
});

test('a step that stopped shows how far each judge got and every answer it paid for', async () => {
  const luna = 'openai/gpt-6-luna-low', gemini = 'google/gemini-3.5-flash-lite';
  const steps = [{ title: 'Photos', area: 'Generative_AI', status: 'stopped', cost_usd: 0.74, records: [{ kind: 'graph', id: 'exp-1' }] }];
  const said = (value, justification = '') => ({ label: value, confidence: 0.9, justification });
  const { host, click } = await page({ running: false, studies: [], records: [{ ...record, steps }] }, { readings: {
    '/api/studies/readings/exp-1': { judges: [luna, gemini], last_pass: { step: 2, stage: 'draft_check' }, answers: [
      { image_id: 'agreed', truth: 'gen_ai', repo_rel_path: 'data/agreed.jpg', judges: { [luna]: said('gen_ai'), [gemini]: said('gen_ai') } },
      { image_id: 'split', truth: 'gen_ai', repo_rel_path: 'data/split.jpg', judges: { [luna]: said('not_gen_ai', 'Natural <light>'), [gemini]: said('gen_ai') } },
      { image_id: 'refused', truth: 'not_gen_ai', repo_rel_path: 'data/refused.jpg', judges: { [luna]: said('not_gen_ai') } }] } } });
  // Nothing was scored, so there is no results page to link to.
  assert.doesNotMatch(host.innerHTML, /#summary/);
  assert.match(host.innerHTML, /data-reading="exp-1"[^>]*data-stopped/);
  await click('[data-reading]', { reading: 'exp-1', studyId: 'study-1', stopped: '' });
  assert.match(host.innerHTML, /gemini-3\.5-flash-lite left 1 image without an answer\. In step 2 the judges were reading a draft on training images\. The run stopped before it scored/);
  assert.match(host.innerHTML, /gpt-6-luna-low<\/th><td>3 of 3<\/td><td>2<\/td>/);
  assert.match(host.innerHTML, /gemini-3\.5-flash-lite<\/th><td>2 of 3<\/td><td>2<\/td>/);
  assert.match(host.innerHTML, /class="is-off">gpt-6-luna-low: <b>Photo<\/b> <i>Natural &lt;light&gt;<\/i>/);
  assert.match(host.innerHTML, /class="is-off">gemini-3\.5-flash-lite: <b>No answer<\/b>/);
  assert.doesNotMatch(host.innerHTML, /data%2Fagreed\.jpg/);
  await click('[data-reading-every]');
  assert.match(host.innerHTML, /data%2Fagreed\.jpg/);
});

test('a Decisions model shows how likely each answer is where other judges give a reason', async () => {
  const jev = 'decisions/local/jev', luna = 'openai/gpt-6-luna-low';
  const steps = [{ title: 'Digits', area: 'MNIST_Digits', status: 'stopped', cost_usd: 0, records: [{ kind: 'graph', id: 'exp-1' }] }];
  const { host, click } = await page({ running: false, studies: [], records: [{ ...record, steps }] }, { readings: {
    '/api/studies/readings/exp-1': { judges: [jev, luna], answers: [{ image_id: 'one', truth: '3', repo_rel_path: 'data/one.png', judges: {
      [jev]: { label: '8', confidence: 0.62, justification: '', probabilities: { 3: 0.31, 5: 0.064, 7: 0.006, 8: 0.62 } },
      [luna]: { label: '3', confidence: 0.9, justification: 'Two open curves.' } } }] } }, demo: 'mnist' });
  await click('[data-reading]', { reading: 'exp-1', studyId: 'study-1', stopped: '' });
  // Under one in a hundred is left out.
  assert.match(host.innerHTML, /jev · own computer: <b>8<\/b> <i>8 62%, 3 31%, 5 6%<\/i>/);
  assert.match(host.innerHTML, /gpt-6-luna-low: <b>3<\/b> <i>Two open curves\.<\/i>/);
});

test('ties and unanswered images stay visible beside the count of right answers', async () => {
  const [first] = record.results;
  const { host } = await page({ running: false, studies: [], records: [{ ...record, results: [
    { ...first, unanswered: 14 }, { ...first, reader: 'google/gemini-3.5-flash-lite', right: 940, unanswered: 2 }, { ...first, reader: 'openai/gpt-6-luna-low', unanswered: 0 }] }] });
  assert.match(host.innerHTML, /<small>14 ties<\/small><\/th>\s*<td>970<\/td>/);
  assert.match(host.innerHTML, /<small>2 not answered<\/small><\/th>\s*<td>940<\/td>/);
  assert.equal(host.innerHTML.match(/<\/small><\/th>/g).length, 2);
  assert.match(host.innerHTML, /never counted as right/);
});

// A growth study as run_study.py records it: two groups, one of which kept nothing.
const luna = 'openai/gpt-6-luna-low', gemini = 'google/gemini-3.5-flash-lite';
const scores = (right, recall, fpr) => ({ [luna]: { n: 200, right, recall, fpr } });
const comparison = { n: 200, right_before: 102, right_after: 197, fixed: 97, broken: 2, p_adjusted: 1e-9, verdict: 'better', why: 'more images right',
  recall: { change: 0.95, low: 0.87868, high: 0.984065 }, fpr: { change: -0.01, low: -0.042967, high: 0.042967 } };
const growth = { ...record, status: 'completed', stop_reason: null, steps: [
  { title: 'Simple question', kind: 'judges', group: 'Rule 1', area: 'Flagged_Digits', status: 'completed', records: [{ kind: 'judges', id: 'run-1' }, { kind: 'judges', id: 'run-2' }] },
  { title: 'Grow a graph', kind: 'graph', group: 'Rule 1', area: 'Flagged_Digits', status: 'completed', records: [{ kind: 'graph', id: 'exp-1' }],
    growth: { steps: 5, kept: 2, before: scores(98, 0.05, 0.07), after: scores(195, 0.95, 0) } },
  { title: 'Final reading', kind: 'final', group: 'Rule 1', area: 'Flagged_Digits', status: 'completed', records: [{ kind: 'final', id: 'final-1' }],
    final: { primary_reader: luna, verdicts: { 'graph against simple question': comparison }, cutoff: { cutoff: 0.37999999999999995 },
      comparisons: { 'graph against simple question': comparison, 'the true rule, written by hand against simple question': { ...comparison, right_after: 199 } },
      same_question_twice: { n: 200, right_before: 102, right_after: 101, p: 0.75 },
      written: { 'the true rule, written by hand': 'Flag a 3, a <5> or an 8.' }, against_control: null,
      against_tuned_cutoff: { graph: { ...comparison, right_before: 121 } },
      controls_against_simple: { 'simple question, tuned cutoff': { ...comparison, right_after: 121, fixed: 25, broken: 6, p_adjusted: 0.4, verdict: 'no answer', why: 'the difference could be chance' } },
      other_comparisons: { [gemini]: { 'graph against simple question': { ...comparison, right_before: 104, p: 0.0004 }, 'graph against tree': { ...comparison, right_before: 199, fixed: 1, broken: 3, p: 0.625 } } } } },
  { title: 'Grow a tree', kind: 'tree', group: 'Rule 2', area: 'Flagged_Digits', status: 'completed', records: [{ kind: 'tree', id: 'texp-1' }],
    growth: { steps: 5, kept: 0, before: scores(99, 0.04, 0.05), after: scores(99, 0.04, 0.05) } },
  { title: 'Final reading', kind: 'final', group: 'Rule 2', area: 'Flagged_Digits', status: 'completed', records: [{ kind: 'final', id: 'final-2' }],
    final: { primary_reader: luna, verdicts: { 'tree against simple question': { verdict: 'did not grow', why: 'the run kept no rule' } }, cutoff: null, against_tuned_cutoff: null } }],
  results: [['Rule 1', 'simple question', 102], ['Rule 1', 'graph', 197], ['Rule 2', 'simple question', 99]].map(([group, policy, right]) => ({
    area: 'Flagged_Digits', policy, reader: luna, reading: 1, n: 200, right, recall: 0.04, fpr: 0.02, changed: null, unanswered: 0, images: 'final', group })) };

test('the answers to two sets of images are named after them, and only the same set was asked again', async () => {
  const run = (id, images, reading = 1) => ({ kind: 'judges', id, reading, images });
  const step = { kind: 'judges', area: 'MNIST_Digits', title: 'Read them', status: 'completed', records: [
    run('run-1', 'training'), run('run-2', 'validation'), run('run-3', 'training'), run('run-4', 'validation', 2)] };
  const names = async (change) => [...(await page({ running: false, studies: [], records: [{ ...growth, results: [], steps: [{ ...step, ...change }] }] }, { demo: 'mnist' }))
    .host.innerHTML.matchAll(/data-reading="run-\d"[^>]*>([^<]*)</g)].map(([, name]) => name);
  assert.deepEqual(await names({}), ['Every answer, training images, reading 1', 'Every answer, validation images, reading 1',
    'What was asked again, training images, reading 1', 'Every answer, validation images, reading 2']);
  // Both halves of a practice plan are training images.
  assert.deepEqual((await names({ halves: true })).slice(0, 2), ['Every answer, first half, reading 1', 'Every answer, second half, reading 1']);
  assert.deepEqual(await names({ records: [run('run-1', 'training')] }), ['Every answer, reading 1']);
});

test('a study that looks again says what each way changed where the first answer was in doubt', async () => {
  const look = (wrong_after, repaired, spoiled, p) => ({ images: 330, wrong_before: 173, wrong_after, repaired, spoiled, p });
  const found = { first: { images: 4600, wrong: 186, in_doubt: 330, wrong_in_doubt: 173, in_reach: 152 },
    ways: { lookup: { ...look(151, 160, 138, 0.2283), in_reach: 130 }, nearest: { ...look(70, 120, 17, 0), in_reach: 49 }, hard: { ...look(55, 130, 12, 0), in_reach: 34 } },
    against: { 'nearest in place of lookup': { images: 330, wrong_before: 151, wrong_after: 70, repaired: 100, spoiled: 19, p: 0 },
      'hard in place of lookup': { images: 330, wrong_before: 151, wrong_after: 55, repaired: 110, spoiled: 14, p: 0 }, 'hard in place of nearest': { images: 330, wrong_before: 70, wrong_after: 55, repaired: 28, spoiled: 13, p: 0.0275 } } };
  const html = async (looks) => (await page({ running: false, studies: [], records: [{ ...growth, results: [], looks, steps: [{ ...growth.steps[0], group: undefined, area: 'MNIST_Digits' }] }] }, { demo: 'mnist' })).host.innerHTML;
  const [first, second] = (await html(found)).split('What a second look changes')[1].split('The same digits, against the second look with six similar digits');
  assert.match(first, /330 of 4,600 digits were in doubt.* They hold 173 of the 186 mistakes\. For 152 of these the right answer is one of the two labels/s);
  const rows = (part) => [...part.matchAll(/<tr><th scope="row">(.*?)<\/tr>/gs)].map(([, row]) => row.replace(/<[^>]+>/g, ' ').replace(/ +/g, ' ').trim());
  assert.deepEqual(rows(first), ['The most similar labeled digit, without a model 130 left for words, 39.4% 157 → 179 160 / 138 0.23',
    'Six similar digits 49 left for words, 14.8% 157 → 260 120 / 17 &lt; 0.001', 'Six similar digits and hard cases 34 left for words, 10.3% 157 → 275 130 / 12 &lt; 0.001']);
  // The record holds the lookup the other way around: what the six repaired in its place, the lookup loses.
  assert.deepEqual(rows(second), ['The most similar labeled digit, without a model 260 → 179 19 / 100 &lt; 0.001', 'Six similar digits and hard cases 260 → 275 28 / 13 0.028']);
  assert.doesNotMatch(await html({ ...found, first: { ...found.first, in_doubt: 0 } }), /What a second look changes/);
  assert.doesNotMatch(await html(undefined), /What a second look changes/);
});

test('a growth step says how far it is while it runs, and how deep the tree got when it is done', async () => {
  const at = (step) => page({ running: false, studies: [], records: [{ ...growth, results: [], steps: [{ kind: 'tree', area: 'MNIST_Digits', title: 'Grow a tree', records: [], ...step }] }] }, { demo: 'mnist' });
  const running = (await at({ status: 'running', progress: { id: 'texp-1', done: 7, of: 20, depth: 5, learned: [{ text: 'Is it a <6>?' }, { text: 'Is it round?' }] } })).host.innerHTML;
  assert.match(running, /Running · iteration 7 of 20, 2 questions kept so far, 5 deep/);
  assert.match(running, /<q>Is it a &lt;6&gt;\?<\/q>.*<q>Is it round\?<\/q>/s);
  assert.match(running, /tree=texp-1#policy-tree">Follow this run</);
  const done = async (grown) => (await at({ status: 'completed', growth: { steps: 20, before: {}, after: {}, ...grown } })).host.innerHTML;
  assert.match(await done({ kept: 9, depth: 6, grown: { kept: 16, depth: 8 } }), /Kept 9 questions in 20 iterations\. The tree is 6 questions deep\. The largest tree on the way had 16 questions and was 8 deep\. The rest was not confirmed on validation images\./);
  assert.match(await done({ kept: 0, depth: 1, grown: { kept: 4, depth: 3 } }), /Kept no question in 20 iterations\. The largest tree on the way had 4 questions and was 3 deep\. None of it was confirmed on validation images\./);
  assert.match(await done({ kept: 9, depth: 6, grown: { kept: 9, depth: 6 } }), /The tree is 6 questions deep\.<\/p>/);
});

test('each rule of a growth study shows its verdicts, its results and what grew', async () => {
  const { host } = await page({ running: false, studies: [], records: [growth] }, { demo: 'flag' });
  const [, one, two] = host.innerHTML.split('<section class="study-group">');
  assert.match(one, /<h3>Rule 1<\/h3>/);
  assert.match(one, /gpt-6-luna-low read 200 final images that no earlier step had used/);
  assert.match(one, /<b>Graph against the simple question<\/b><span class="ui-chip ui-chip--good">Better<\/span>\s*<p>102 → 197 of 200 right\. 97 fixed, 2 newly wrong\./);
  assert.match(one, /More images right\. Recall \+95 points \(95% interval \+87\.9 to \+98\.4\), FPR −1 points \(95% interval −4\.3 to \+4\.3\), p &lt; 0\.001\./);
  assert.doesNotMatch(one, /did not surely beat/);
  assert.match(one, /Told the true rule, “Flag a 3, a &lt;5&gt; or an 8\.”: 199 right\./);
  assert.match(one, /<b>A cutoff of 0\.38 in place of 0\.5<\/b><span class="ui-chip">No clear answer<\/span>\s*<p>102 → 121 of 200 right\..*<p>Graph against it: better, p &lt; 0\.001\.<\/p>/s);
  assert.match(one, /The simple question against itself: 102 → 101 right, p = 0\.750\. No sign that whole readings drift\./);
  assert.match(one, /Other readers and policies<\/summary>.*gemini-3\.5-flash-lite<\/th><\/tr><tr><th scope="row">Graph<\/th><td>104 → 197<\/td><td>97 \/ 2<\/td><td>&lt; 0\.001<\/td><\/tr><tr><th scope="row">Graph against tree<\/th>/s);
  assert.doesNotMatch(two, /Controls and checks|Other readers/);
  assert.match(one, /Digits with made-up labels · 200 final images/);
  assert.match(one, /class="is-reader"><th scope="rowgroup" colspan="4">gpt-6-luna-low<\/th><\/tr><tr><th scope="row">Simple question<\/th><td>102<\/td>.*<th scope="row">Graph<\/th><td>197<\/td>/s);
  assert.match(two, /<th scope="row">gpt-6-luna-low<\/th><td>99<\/td>/);
  assert.match(one, /Kept 2 rules in 5 iterations\./);
  assert.match(one, /98 → 195 of 200 validation images right, recall 5% → 95%, FPR 7% → 0%/);
  assert.match(one, /data-reading="run-1"[^>]*>Every answer<.*data-reading="run-2"[^>]*>What was asked again</s);
  assert.match(two, /<span class="ui-chip">Did not grow<\/span>.*The run kept no rule\./s);
  assert.match(two, /Kept no question in 5 iterations\..*99 of 200 validation images right, recall 4%, FPR 5%/s);
  assert.match(two, /href="\?area=Flagged_Digits&tree=texp-1#policy-tree"/);
  assert.equal(host.innerHTML.match(/<caption>[^<]*final images/g).length, 2);
});

test('two final tests of one dataset have a table each, and the second says that it decides nothing', async () => {
  const study = { ...growth, steps: [growth.steps.find((s) => s.kind === 'final'), { title: 'Other <hands>', kind: 'final', group: 'Rule 1', area: 'Flagged_Digits', status: 'completed', records: [{ kind: 'final', id: 'final-3' }],
    final: { primary_reader: luna, verdicts: { 'graph against simple question': { verdict: 'better', n: 90, right_before: 40, right_after: 80 } } } }],
    results: [[0, 200, 102], [1, 90, 40]].map(([step, n, right]) => ({ ...growth.results[0], step, n, right })) };
  const { host } = await page({ running: false, studies: [], records: [study] }, { demo: 'flag' });
  assert.match(host.innerHTML, /<h3>Other &lt;hands&gt;<\/h3><p>A second final test, on other images\..*read 90 final images/s);
  assert.deepEqual(host.innerHTML.match(/<caption>[^<]*final images[^<]*/g).map((caption) => caption.split(' · ')[1]), ['200 final images: Final reading', '90 final images: Other &lt;hands&gt;']);
});

test('two final steps on the same images share a table, and each keeps its own record', async () => {
  const step = (title, id, policies) => ({ title, kind: 'final', group: 'Rule 1', area: 'Flagged_Digits', status: 'completed', split_fingerprint: 'same', records: [{ kind: 'final', id }],
    final: { primary_reader: luna, verdicts: Object.fromEntries(policies.map((name) => [`${name} against simple question`, { verdict: 'better', n: 200, right_before: 102, right_after: 180 }])) } });
  const row = (at, policy, right) => ({ ...growth.results[0], step: at, policy, n: 200, right });
  const study = { ...growth, steps: [step('First', 'final-1', ['graph']), step('Second', 'final-2', ['graph', 'tree'])],
    results: [row(0, 'simple question', 102), row(0, 'graph', 180), row(1, 'simple question', 102), row(1, 'graph', 180), row(1, 'tree', 190)] };
  const { host } = await page({ running: false, studies: [], records: [study] }, { demo: 'flag' });
  assert.deepEqual(host.innerHTML.match(/<caption>[^<]*final images[^<]*/g).map((caption) => caption.split(' · ')[1]), ['200 final images']);
  assert.deepEqual([102, 180, 190].map((right) => host.innerHTML.split(`<td>${right}</td>`).length - 1), [1, 1, 1]);
  assert.match(host.innerHTML, /data-reading="final-1".*data-reading="final-2"/s);
  assert.doesNotMatch(host.innerHTML, /on other images/);
});

test('ten digits get their comparisons without a verdict, and no comparison when nothing grew', async () => {
  const digits = (final) => ({ ...growth, results: [], steps: [{ title: 'Final reading', kind: 'final', area: 'MNIST_Digits', status: 'completed', records: [], final }] });
  const against = { n: 1000, right_before: 965, right_after: 978, readings: 1, fixed: 16, broken: 3, p: 0.0044 };
  const { host } = await page({ running: false, studies: [], records: [digits({ primary_reader: luna, policies: [{ name: 'graph', learned: 1 }], verdicts: null,
    comparisons: { 'graph against simple question': against } })] }, { demo: 'mnist' });
  assert.match(host.innerHTML, /<b>Graph against the simple question, read by gpt-6-luna-low<\/b>\s*<p>965 → 978 of 1,000 right\. 16 fixed, 3 newly wrong\.<\/p>\s*<small>p = 0\.004\.<\/small>/);
  assert.doesNotMatch(host.innerHTML, /study-verdicts[^]*ui-chip/);
  const none = await page({ running: false, studies: [], records: [digits({ primary_reader: luna, policies: [{ name: 'graph', learned: 0 }], verdicts: null, comparisons: {} })] }, { demo: 'mnist' });
  assert.match(none.host.innerHTML, /No run kept a rule, so the final images were read with the simple question alone/);
});

test('models that took no part in the learning have verdicts without any planned one', async () => {
  const v = (right_after, p) => ({ n: 1000, right_before: 866, right_after, readings: 1, fixed: 40, broken: 5, p });
  const read = { primary_reader: null, verdicts: null, policies: [{ name: 'tree' }], other_comparisons: { 'decisions/a': { 'tree against simple question': v(840, 0.001) }, 'decisions/b': { 'tree against simple question': v(880, 0.04) } } };
  const { host } = await page({ running: false, studies: [], records: [{ ...growth, results: [], steps: [{ title: 'Read', kind: 'final', area: 'MNIST_Digits', status: 'completed', records: [], readers_final: read }] }] }, { demo: 'mnist' });
  assert.match(host.innerHTML, /read by a · Decisions API<\/b><span class="ui-chip[^"]*">Worse<\/span>\s*<p>866 → 840 of 1,000 right/);
  assert.match(host.innerHTML, /read by b · Decisions API<\/b><span class="ui-chip">No clear answer<\/span>/);
});

test('a reading that broke off has no row in the table, because what it was never sent would count as wrong', async () => {
  const row = (reader, right, unanswered) => ({ area: 'MNIST_Digits', policy: 'simple question', reading: 1, reader, n: 5000, right, unanswered, recall: 0.9, fpr: 0.01, readings: 1, images: 'final', step: 0 });
  const shown = async (status, ...results) => (await page({ running: false, studies: [], records: [{ ...growth, results, steps: [{ title: 'Read', kind: 'final', area: 'MNIST_Digits', status, records: [] }] }] }, { demo: 'mnist' })).host.innerHTML;
  const part = row('decisions/b', 546, 4428), said = /No score, because the reading has not reached the end: b · Decisions API, simple question\. It answered 572 of 5,000 images, 546 of them right\./;
  const both = await shown('stopped', row('decisions/a', 4636, 0), part);
  assert.match(both, said);
  assert.match(both, /<td>4636<\/td>/);
  assert.doesNotMatch(both, /<td>546<\/td>|Has not read these images|Not read on these images/);
  const alone = await shown('stopped', part);
  assert.match(alone, said);
  assert.doesNotMatch(alone, /546<\/td>|Recall/);
  // A few refused images, or a reading that did reach the end, stay in the table.
  assert.match(await shown('stopped', row('decisions/b', 4600, 12)), /12 not answered/);
  assert.match(await shown('completed', part), /<td>546<\/td>/);
});

test('a tree on ten digits is shown for the readers that could read it', async () => {
  const against = { n: 1000, right_before: 866, right_after: 901, readings: 1, fixed: 40, broken: 5, p: 0.001 };
  const final = { primary_reader: luna, verdicts: null, comparisons: { 'graph against simple question': { ...against, right_before: 965 } },
    other_comparisons: { [gemini]: { 'graph against simple question': { ...against, right_before: 950 } }, 'decisions/gpt-6-luna': { 'tree against simple question': against } } };
  const { host } = await page({ running: false, studies: [], records: [{ ...growth, results: [], steps: [{ title: 'Final reading', kind: 'final', area: 'MNIST_Digits', status: 'completed', records: [], final }] }] }, { demo: 'mnist' });
  const [shown, folded] = host.innerHTML.split('Other readers and policies');
  assert.match(shown, /The readers answered 1,000 final images that no earlier step had used\./);
  assert.match(shown, /<b>Tree against the simple question, read by gpt-6-luna · Decisions API<\/b>\s*<p>866 → 901 of 1,000 right\./);
  assert.doesNotMatch(shown, /gemini/);
  assert.match(folded, /gemini-3\.5-flash-lite<\/th><\/tr><tr><th scope="row">Graph<\/th><td>950 → 901<\/td>/);
});

test('every control is named in plain words, a cutoff that stayed at 0.5 too', async () => {
  const [, , last] = growth.steps, twice = 'simple question asked twice, one yes is enough';
  const { host } = await page({ running: false, studies: [], records: [{ ...growth, results: [{ ...growth.results[0], policy: twice }, growth.results[1]], steps: [{ ...last, final: { ...last.final, cutoff: { cutoff: 0.5 },
    controls_against_simple: { ...last.final.controls_against_simple, [twice]: { ...comparison, right_after: 130 } }, against_asked_twice: { graph: { ...comparison, verdict: 'no answer' } } } }] }] }, { demo: 'flag' });
  assert.match(host.innerHTML, /<b>A tuned cutoff, which stayed at 0\.5<\/b>/);
  assert.match(host.innerHTML, /<b>Asking twice and counting either yes<\/b>.*102 → 130 of 200 right/s);
  assert.match(host.innerHTML, /It did not surely beat asking twice and counting either yes, so that may explain the gain\./);
  assert.match(host.innerHTML, /<th scope="row">Asking twice and counting either yes<\/th>/);
});

test('a gain that a control may explain says so', async () => {
  const [, , last] = growth.steps, gain = (verdict) => ({ ...comparison, verdict, p_adjusted: 0.02 });
  const shown = async (result, tuned, neutral, alone) => (await page({ running: false, studies: [], records: [{ ...growth, results: [], steps: [{ ...last, final: { ...last.final,
    verdicts: { 'graph against simple question': gain(result) }, against_tuned_cutoff: { graph: gain(tuned) }, against_control: { graph: gain(neutral), tree: gain('no answer') },
    controls_against_simple: { 'simple question, tuned cutoff': gain(alone), 'simple question with a neutral rule': gain('no answer') } } }] }] }, { demo: 'flag' })).host.innerHTML;
  assert.match(await shown('better', 'no answer', 'better, not proven', 'better'), /It did not surely beat a tuned cutoff or a neutral rule, so that may explain the gain\./);
  assert.doesNotMatch(await shown('better', 'better', 'better', 'better'), /did not surely beat/);
  const open = await shown('better, not proven', 'no answer', 'no answer', 'better, not proven');
  assert.match(open, /ui-chip--cool">Better, not proven<.*A tuned cutoff gets this far too, so the gain is no sign of learning\./s);
  assert.doesNotMatch(await shown('better, not proven', 'no answer', 'no answer', 'no answer'), /no sign of learning/);
});

test('a graph with pictures stands beside as many that were chosen more simply', async () => {
  const learner = 'decisions/gpt-6-luna', surest = 'as many pictures: its surest mistakes';
  const v = (before, after, verdict, more) => ({ n: 5000, right_before: before, right_after: after, fixed: 90, broken: 60, p_adjusted: 0.02, verdict, ...more });
  const range = { accuracy: { change: 0.02914, low: 0.022, high: 0.037 } }, set = (...labels) => labels.map((label) => ({ label, src: `data/${label}.png` }));
  const shown = async (final, area = 'MNIST_Digits') => (await page({ running: false, studies: [], records: [{ ...growth, results: [], steps: [{ title: 'Final reading', kind: 'final', area, status: 'completed', records: [], final: {
    primary_reader: learner, verdicts: { 'graph against simple question': v(4565, 4710, 'better', range) }, ...final } }] }] }, { demo: 'mnist' })).host.innerHTML;
  const html = await shown({ against_surest_pictures: { graph: v(4725, 4710, 'no answer') }, against_random_pictures: { graph: v(4677, 4710, 'better'), [surest]: v(4677, 4725, 'better') },
    picture_sets: { [surest]: [set('8', '2')], 'as many pictures: drawn by chance': [set('2', '8'), set('2', '8')] } });
  // Digits have no false alarms, so the share of right answers comes with its range.
  assert.match(html, /4,565 → 4,710 of 5,000 right\..*Right answers \+2\.9 points \(95% interval \+2\.2 to \+3\.7\), p = 0\.020\./s);
  assert.match(html, /It did not surely beat as many pictures of its surest mistakes, so that may explain the gain\./);
  assert.match(html, /<h4>Against as many labeled pictures, chosen more simply<\/h4>\s*<p>The graph shows 2 labeled training images\. gpt-6-luna · Decisions API also saw as many without any rule: once the images it got wrong while it was most sure, and 2 sets drawn by chance\./);
  assert.match(html, /The graph, against pictures of its surest mistakes<\/b><span class="ui-chip">No clear answer<.*4,725 → 4,710.*The graph, against pictures drawn by chance<.*4,677 → 4,710.*Its surest mistakes, against pictures drawn by chance<.*4,677 → 4,725/s);
  assert.match(html, /The pictures it saw instead<\/summary>.*<figcaption>Its surest mistakes, each with its right answer<.*data%2F8\.png.*data%2F2\.png.*<figcaption>Drawn by chance, set 1, .*<figcaption>Drawn by chance, set 2, /s);
  // A graph that beats both has nothing to answer for, and one without pictures has no such part.
  assert.doesNotMatch(await shown({ against_surest_pictures: { graph: v(4600, 4710, 'better') }, against_random_pictures: { graph: v(4600, 4710, 'better') } }), /did not surely beat/);
  assert.doesNotMatch(await shown({}), /chosen more simply/);
  // How sure it was can also be read off its thinking.
  const said = (by) => shown({ policies: [{ name: 'graph', sure_by: by }], against_surest_pictures: { graph: v(4600, 4710, 'better') } });
  assert.match(await said('thinking'), /once the images it got wrong while it was most sure, which here means after the shortest thought, and /);
  assert.match(await said('confidence'), /once the images it got wrong while it was most sure, and /);
});

test('a graph and a tree that grew on a second look answer for what their words add to it', async () => {
  const learner = 'local/qwen4-35b-a3b', p = { p_adjusted: 0.0004 };
  const v = (before, after, verdict) => ({ n: 4000, right_before: before, right_after: after, fixed: 90, broken: 60, verdict, ...p });
  const shown = async (final, learned) => (await page({ running: false, studies: [], records: [{ ...growth, results: [], steps: [{ title: 'Grow a graph', kind: 'graph', area: 'MNIST_Digits', status: 'completed', records: [], growth: { steps: 3, kept: 2, learned } },
    { title: 'Final reading', kind: 'final', area: 'MNIST_Digits', status: 'completed', records: [], final: { primary_reader: learner, verdicts: { 'graph against simple question': v(3814, 3943, 'better'), 'tree against simple question': v(3814, 3900, 'better') }, ...final } }] }] }, { demo: 'mnist' })).host.innerHTML;
  const html = await shown({ in_doubt: 278, out_of_reach: 22, against_second_look: { graph: v(3877, 3943, 'better'), tree: v(3877, 3900, 'no answer') }, against_overruled: { graph: v(3912, 3943, 'better'), tree: v(3912, 3900, 'no answer') },
    against_vote: { 'second look, six similar digits and hard cases': v(3861, 3877, 'no answer'), graph: v(3861, 3943, 'better'), tree: v(3861, 3900, 'better') },
    against_level_0: { 'second look, six similar digits and hard cases': v(3870, 3877, 'no answer'), graph: v(3870, 3943, 'better') }, level_0_against: { 'most similar digit, without a model': v(3850, 3870, 'no answer'), 'second look, six digits drawn by chance': v(3820, 3870, 'better') } },
  [{ k: 2, text: 'A 4 can be open.', title: '4 or 9', between: [['4', '9']] }, { k: 2, text: 'Is it round?', branches: 2, between: [['3', '5'], ['4', '9']] }, { k: 3, text: 'Look twice.' }]);
  assert.match(html, /What the words add to the second look<\/h4>.*asked again only about digits in doubt, 278 of 4,000: those where the most similar labeled digit has another label than its answer\./s);
  assert.match(html, /a line or a question counts only for what it adds\. For 22 of these digits the right answer is neither of the two labels in doubt, so no line or question about the two can repair them\.<\/p>/);
  assert.match(html, /The graph, against the same look without its lines<\/b><span class="ui-chip ui-chip--good">Better<.*3,877 → 3,943.*The tree, against the same look without its questions<\/b><span class="ui-chip">No clear answer</s);
  assert.match(html, /The graph, against its first answer, outvoted by the seven most similar digits<.*3,861 → 3,943.*The tree, against its first answer, outvoted by the seven most similar digits</s);
  assert.match(html, /What the second look does by itself<\/summary>.*Six similar digits, against the most similar labeled digit, without a model<.*3,850 → 3,870.*Six similar digits, against six labeled digits drawn by chance<.*Hard cases on top, against the six similar digits alone<.*3,870 → 3,877.*Hard cases on top, against its first answer, outvoted by the seven most similar digits<.*3,861 → 3,877/s);
  assert.doesNotMatch(html, /against a second question that only names/, 'a comparison that was not made is not named');
  // The tree beat the simple question, but not the look that it stands on.
  const [graph, tree] = html.split('Tree against the simple question');
  assert.doesNotMatch(graph, /did not surely beat/);
  assert.match(tree, /It did not surely beat the same second look without its words or overruling that look where it was mostly wrong, so that may explain the gain\./);
  assert.match(html, /<li><b>4 or 9:<\/b> <q>A 4 can be open\.<\/q>.*<li><b>3 or 5, 4 or 9:<\/b> <q>Is it round\?<\/q> Asked in 2 branches\..*<li><q>Look twice\.<\/q>/s);
  assert.doesNotMatch(await shown({}), /second look/);
  // A graph that kept nothing has no words to compare. What it kept is the second look, which is no rule.
  const none = await shown({ policies: [{ name: 'graph', learned: 0 }, { name: 'tree', learned: 1 }],
    against_second_look: { graph: v(3877, 3877, 'no answer'), tree: v(3877, 3900, 'better') } }, []);
  assert.doesNotMatch(none, /The graph, against the same look without its lines/);
  assert.match(none, /The tree, against the same look without its questions<\/b><span class="ui-chip ui-chip--good">Better</);
});

test('a model on a computer of our own is not called an API', async () => {
  const result = { ...record.results[2], reader: 'decisions/local/jev-2b' };
  const { host } = await page({ running: false, studies: [], records: [{ ...record, results: [result] }] });
  assert.match(host.innerHTML, /jev-2b · own computer/);
  assert.doesNotMatch(host.innerHTML, /Decisions API/);
});

test('each further reading by the judges has its own link', async () => {
  const records = [[2, 'run-1'], [2, 'run-2'], [3, 'run-3']].map(([reading, id]) => ({ kind: 'judges', id, reading }));
  const { host } = await page({ running: false, studies: [], records: [{ ...record, steps: [{ title: 'Twice more', area: 'Generative_AI', status: 'completed', records }] }] });
  assert.match(host.innerHTML, /data-reading="run-1"[^>]*>Every answer, reading 2<.*data-reading="run-2"[^>]*>What was asked again, reading 2<.*data-reading="run-3"[^>]*>Every answer, reading 3</s);
});

test('a final reading without a learner opens on its first reader, and one that broke off has no button', async () => {
  const columns = [['simple question', luna], ['tree', luna], ['simple question', gemini], ['tree', gemini]].map(([policy, reader]) => ({ policy, reader }));
  const step = { title: 'Read', kind: 'final', area: 'MNIST_Digits', status: 'completed', records: [{ kind: 'final', id: 'final-2' }], earlier_tries: [{ status: 'stopped', cost_usd: 0.7, records: [{ kind: 'final', id: 'final-1' }] }] };
  const { host, click } = await page({ running: false, studies: [], records: [{ ...record, status: 'completed', steps: [step] }] }, { demo: 'mnist', readings: {
    '/api/studies/readings/final-2': { primary_reader: null, columns, answers: [{ image_id: 'lost', truth: '4', repo_rel_path: 'a.png', said: ['4', '9', '4', '4'] }] } } });
  assert.match(host.innerHTML, /data-reading="final-2"/);
  assert.match(host.innerHTML, /An earlier try stopped · \$0\.70<\/span><\/div>/);
  await click('[data-reading]', { reading: 'final-2', studyId: 'study-1' });
  assert.match(host.innerHTML, /Tree<\/th><td>0<\/td><td>0<\/td><td>1<\/td>/);
  for (const status of ['stopped', 'running']) assert.doesNotMatch((await page({ running: false, studies: [], records: [{ ...record, status, steps: [{ ...step, status, earlier_tries: [] }] }] }, { demo: 'mnist' })).host.innerHTML, /data-reading=/);
});

test('a final reading shows what each policy changed, for any reader', async () => {
  const columns = [['simple question', luna], ['simple question, second reading', luna], ['graph', luna], ['simple question', gemini]]
    .map(([policy, reader]) => ({ policy, reader }));
  const { host, click, pick } = await page({ running: false, studies: [], records: [growth] }, { demo: 'flag', readings: {
    '/api/studies/readings/final-1': { primary_reader: luna, columns, answers: [
      { image_id: 'steady', truth: 'flag', repo_rel_path: 'a.png', said: ['flag', 'no_flag', 'flag', 'flag'] },
      { image_id: 'fixed', truth: 'flag', repo_rel_path: 'b.png', said: ['no_flag', 'no_flag', 'flag', null] },
      { image_id: 'lost', truth: 'no_flag', repo_rel_path: 'c.png', said: ['no_flag', 'no_flag', null, 'flag'] }] } } });
  await click('[data-reading]', { reading: 'final-1', studyId: 'study-1' });
  assert.match(host.innerHTML, /<option value="[^"]*gpt-6-luna-low" selected>gpt-6-luna-low<\/option>/);
  assert.match(host.innerHTML, /Simple question<\/th><td>2<\/td><td>—<\/td><td>—<\/td>/);
  assert.match(host.innerHTML, /Graph<\/th><td>2<\/td><td>1<\/td><td>1<\/td>/);
  // A second reading of the same question is chance, not a policy, so it brings no image to the top.
  assert.doesNotMatch(host.innerHTML, /path=a\.png/);
  assert.match(host.innerHTML, /path=b\.png.*Graph: <b>Flag<\/b>.*path=c\.png.*Graph: <b class="is-off">No answer<\/b>/s);
  assert.doesNotMatch(host.innerHTML, /second reading: <b>/);
  await pick('[data-reading-reader]', {}, gemini);
  assert.match(host.innerHTML, /No policy changed an answer of this reader/);
  await click('[data-reading-every]');
  assert.match(host.innerHTML, /Simple question: <b class="is-off">No answer<\/b>/);
  await pick('[data-reading-reader]', {}, luna);
  assert.match(host.innerHTML, /path=a\.png.*Simple question, second reading: <b class="is-off">No flag<\/b>/s);
});

test('a policy read several times is shown as an average, with what moved most first', async () => {
  const five = { ...comparison, readings: 5, right_before: 871, right_after: 912, n: 1000, fixed: 97, broken: 1 };
  const [, , last] = growth.steps;
  const { host, click } = await page({ running: false, studies: [], records: [{ ...growth, steps: [{ ...last, final: { ...last.final, verdicts: { 'graph against simple question': five } } }],
    results: [{ ...growth.results[0], readings: 5 }] }] }, { demo: 'flag', readings: {
    '/api/studies/readings/final-1': { primary_reader: luna, columns: ['simple question', 'graph'].flatMap((policy) => [1, 2, 3].map((reading) => ({ policy, reader: luna, reading }))), answers: [
      { image_id: 'chance', truth: 'flag', repo_rel_path: 'a.png', said: ['flag', 'flag', 'no_flag', 'flag', 'flag', 'flag'] },
      { image_id: 'fixed', truth: 'flag', repo_rel_path: 'b.png', said: ['no_flag', 'no_flag', null, 'flag', 'flag', 'flag'] },
      { image_id: 'steady', truth: 'no_flag', repo_rel_path: 'c.png', said: Array(6).fill('no_flag') }] } } });
  assert.match(host.innerHTML, /read 1,000 final images that no earlier step had used, 5 times with each policy\./);
  assert.match(host.innerHTML, /871 → 912 of 1,000 right in an average reading\. 97 images right more often, 1 less often\./);
  assert.match(host.innerHTML, /<small>average of 5 readings<\/small>/);
  await click('[data-reading]', { reading: 'final-1', studyId: 'study-1' });
  assert.match(host.innerHTML, /Simple question<small>average of 2, 2, 1<\/small><\/th><td>2<\/td><td>—<\/td>/);
  assert.match(host.innerHTML, /Graph<small>average of 3, 3, 3<\/small><\/th><td>3<\/td><td>2<\/td><td>0<\/td>/);
  assert.match(host.innerHTML, /path=b\.png.*<b class="is-off">No flag<\/b> 2, <b class="is-off">No answer<\/b> 1.*path=a\.png.*<b>Flag<\/b> 2, <b class="is-off">No flag<\/b> 1/s);
  assert.doesNotMatch(host.innerHTML, /path=c\.png/);
});

test('the one method for every model stands first and apart, and never under the side tests', async () => {
  const cost = (drafter) => ({ cost_usd: drafter, spend: { schema: 1, total_usd: drafter, rows: [{ role: 'drafter', cost_usd: drafter }] } });
  const step = (kind, drafter = 0, more = {}) => ({ title: `${kind} step`, area: 'MNIST_Digits', kind, status: 'completed', records: [], ...cost(drafter), ...more });
  const qwen = 'local/qwen4-35b-a3b', method = { experiment: 'one method', learner: qwen };
  const ran = (study_id, learner, steps, more) => ({ ...record, study: study_id, study_id, title: `Record ${study_id}`, learner, status: 'completed', stop_reason: null, spend: undefined, results: [], steps, ...more });
  const plan = (id, more) => ({ ...study, id, title: `Plan ${id}`, steps: [step('judges')], ...more });
  const grew = step('graph', 3, { growth: { steps: 4, kept: 1, second_look: 7947, learned: [{ k: 2, text: 'A 4 can be open.' }], before: { [qwen]: { right: 7792, n: 8210 } }, after: { [qwen]: { right: 8014, n: 8210 } } } });
  const records = [ran('grow', qwen, [grew], method), ran('agreed', 'anthropic/claude-haiku-5-5-low', [step('graph', 2, { growth: { steps: 3, kept: 1 } })]), ran('larger', 'anthropic/claude-opus-5-6-low', [step('judges')])];
  const studies = [plan('grow', { ...method, waits_for: 'the owner’s word' }), plan('agreed', { learner: 'anthropic/claude-haiku-5-5-low' }), plan('larger')];
  const { host } = await page({ day: { spent_usd: 0, limit_usd: 60 }, running: false, studies, records }, { demo: 'mnist' });
  const parts = host.innerHTML.split(/<h2 class="study-results">/).slice(1).map((part) => [part.split('</h2>')[0], [...part.matchAll(/(?:Plan|Record) \w+/g)].map(([name]) => name)]);
  assert.deepEqual(parts, [['One method for every model', ['Record grow', 'Plan grow']], ['The earlier experiment', ['Plan agreed', 'Record agreed']], ['Side tests, outside the agreed experiment', ['Plan larger', 'Record larger']]]);
  assert.match(host.innerHTML, /What a graph or a tree learned counts only for what it adds to similar labeled digits alone\./);
  assert.match(host.innerHTML, /claude-opus-5-6-low labels in place of the cheap models\./, 'only the larger model is a side test');
  assert.match(host.innerHTML, /7,792 → 8,014 of 8,210 validation images right.*<p>Similar labeled digits alone, without what was learned, got 7,947 of them right\.<\/p>/s);
  const empty = step('graph', 3, { growth: { ...grew.growth, learned: [], after: { [qwen]: { right: 7947, n: 8210 } } } });
  assert.match((await page({ day: { spent_usd: 0, limit_usd: 60 }, running: false, studies, records: [ran('grow', qwen, [empty], method)] }, { demo: 'mnist' })).host.innerHTML,
    /Kept no rule in 4 iterations\.<\/p>.*7,792 of 8,210 validation images right.*Similar labeled digits alone, without what was learned, got 7,947 of them right\./s);
  assert.match(host.innerHTML, /One method for every model<\/th><\/tr><tr><th scope="row">Growing graphs<\/th><td>\$0(?:\.00)?<\/td><td>\$3(?:\.00)?<.*The earlier experiment<\/th><\/tr><tr><th scope="row">Growing graphs<\/th><td>\$0(?:\.00)?<\/td><td>\$2(?:\.00)?</s);
  // The other dataset has no such study, and keeps the names it had.
  assert.match((await page({ day: { spent_usd: 0, limit_usd: 60 }, running: false, studies: [], records: records.slice(1) }, { demo: 'mnist' })).host.innerHTML, /<h2 class="study-results">Results<\/h2>/);
});

test('what growing and labeling cost stands apart for the agreed experiment and for larger models', async () => {
  const cost = (judge, drafter) => ({ cost_usd: judge + drafter, spend: { schema: 1, total_usd: judge + drafter, rows: [{ role: 'judge', cost_usd: judge }, { role: 'drafter', cost_usd: drafter }] } });
  const step = (kind, judge, drafter, more = {}) => ({ title: kind, area: 'Generative_AI', kind, status: 'completed', records: [], ...cost(judge, drafter), ...more });
  const ran = (study_id, learner, steps) => ({ ...record, study_id, title: study_id, learner, status: 'completed', stop_reason: null, spend: undefined, steps });
  // A plan that grows nothing names no learner, so its record tells that a larger model labeled.
  const plan = { id: record.study, title: 'What the larger model says', asks: '', steps: [step('judges', 0, 0)], areas: ['Generative_AI'], estimate_usd: 1, ready: true };
  const { host } = await page({ day: { spent_usd: 0, limit_usd: 60 }, running: false, studies: [plan], records: [
    ran('larger', 'anthropic/claude-opus-5-6-low', [step('judges', 9, 0)]),
    { ...ran('agreed', luna, [step('graph', 1, 0), step('graph', 5, 2, { growth: { steps: 3, kept: 1 }, earlier_tries: [{ records: [], ...cost(1, 1) }] }), step('tree', 4, 3), step('final', 2, 0)]), study: 'other' }] });
  const cells = (name) => `${name}</th>`;
  for (const [name, ...usd] of [['Growing graphs', '5', '2', '7'], ['Growing trees', '4', '3', '7'], ['Labeling with the simple question', '1', '0', '1'], ['Tries that broke off', '1', '1', '2'], ['Together', '13', '6', '19'], ['Together', '9', '0', '9']]) {
    assert.match(host.innerHTML, new RegExp(`${cells(name)}${usd.map((n) => `<td>\\$${n}(?:\\.00)?</td>`).join('')}`), `${name} ${usd}`);
  }
  assert.match(host.innerHTML, />Results<.*agreed.*Side tests, outside the agreed experiment<.*claude-opus-5-6-low labels in place of the cheap models\..*What the larger model says.*larger/s);
  // To a computer three drafts of 10 cents are a hair more than 30 cents, and eight of them a hair less than 80.
  for (const [usd, many] of [[0.3, 3], [0.8, 8]]) {
    const rows = Array.from({ length: many }, () => ({ role: 'drafter', cost_usd: 0.1 }));
    const drafts = step('graph', 0, 0, { cost_usd: usd, spend: { schema: 1, total_usd: usd, rows }, growth: { steps: 1, kept: 0 } });
    const shown = (await page({ day: { spent_usd: 0, limit_usd: 60 }, running: false, studies: [], records: [ran('free', luna, [drafts])] }, { demo: 'genai' })).host.innerHTML;
    assert.ok(shown.includes(`Growing graphs</th><td>$0.00</td><td>$${usd.toFixed(2)}</td>`), `${many} drafts and no reading`);
  }
  assert.equal(host.innerHTML.split('What the larger model says').length, 2, 'the plan stands in one place');
});

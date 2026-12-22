'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

const source = (name) => readFileSync(join(__dirname, '../web', name), 'utf8');
const study = { id: 'one', title: 'First <b>study</b>', asks: 'What changes?', cap_usd: 4, estimate_usd: 2.5, steps: ['Read twice'], ready: true };
const spend = { schema: 1, total_usd: 1.5, unattributed_usd: 0, rows: [
  { step: 0, stage: 'start', role: 'judge', model_id: 'openai/gpt-6-luna-low', calls: 2, input_tokens: 9, output_tokens: 1, cost_usd: 1.5 }] };
const record = { study_id: 'study-1', study: 'one', title: 'First study', status: 'stopped', stop_reason: 'cost_cap', started_at: '2026-12-22T19:00:00Z',
  cap_usd: 4, cost_usd_total: 1.5, spend, steps: [{ title: 'Read twice', status: 'completed' }, { title: 'Read again', status: 'waiting' }], results: [
    { area: 'MNIST_Digits', policy: 'simple question', reader: 'panel', reading: 1, n: 1000, right: 970, recall: 0.97, fpr: 0.0033, changed: null },
    { area: 'MNIST_Digits', policy: 'simple question', reader: 'panel', reading: 2, n: 1000, right: 971, recall: 0.971, fpr: 0.0032, changed: 7 },
    { area: 'Generative_AI', policy: 'simple question', reader: 'decisions/gpt-6-luna', reading: 1, n: 1000, right: 900, recall: 0.9, fpr: 0, changed: null }] };

async function page(answer, { code = 'typed', demo = 'genai', readings = {} } = {}) {
  const posts = [], asked = [], events = {};
  const host = { dataset: {}, hidden: true, innerHTML: '', querySelectorAll: () => [], querySelector: () => null,
    addEventListener: (name, run) => { events[name] = run; } };
  const window = {
    rushActiveDemo: () => ({ id: demo }), setTimeout: () => 0, clearTimeout() {},
    rushApiGetJson: async (path) => (path === '/api/studies' ? answer : readings[path] || { jobs: [{ kind: 'study', job_id: 'job-1' }] }),
    rushApiPostJson: async (...args) => { posts.push(args); return {}; },
    rushAskLaunchCode: async (message) => { asked.push(message); return code; },
    rushApiOnReady: (run) => run({ available: true })
  };
  const scope = { window, Intl, document: { getElementById: () => host } };
  runInNewContext(source('spend.js'), scope);
  runInNewContext(source('studies.js'), scope);
  await window.rushStudies;
  const click = async (selector, dataset = {}) => {
    events.click({ target: { closest: (wanted) => (wanted === selector ? { dataset } : null) } });
    await new Promise((resolve) => setImmediate(resolve));
  };
  return { host, posts, asked, click };
}

test('a ready study states its cap and starts with the study name alone', async () => {
  const { host, posts, asked, click } = await page({ running: false, studies: [study], records: [] });
  assert.equal(host.hidden, false);
  assert.match(host.innerHTML, /About \$2\.50\. It stops at \$4\./);
  assert.match(host.innerHTML, /data-start-study="one">Start, up to \$4</);
  assert.doesNotMatch(host.innerHTML, /<b>study/);
  for (let n = 1; n <= 2; n += 1) {
    await click('[data-start-study]', { startStudy: 'one' });
    assert.equal(asked.length, n, 'the password is asked every time');
  }
  assert.match(asked[0], /can spend up to \$4/);
  assert.deepEqual(JSON.parse(JSON.stringify(posts[0])), ['/api/studies/start', { study: 'one', allow_spend: true, launch_pin: 'typed' }]);
});

test('a stopped study can go on with what is left of its cap', async () => {
  const stopped = { ...study, resume: { study_id: 'study-1', left_usd: 2.23 } };
  const { host, posts, asked, click } = await page({ running: false, studies: [stopped], records: [record] });
  assert.match(host.innerHTML, /ui-btn--primary" data-start-study="one" data-resume="study-1">Continue, up to \$2\.23</);
  assert.match(host.innerHTML, /ui-btn" data-start-study="one">Start again, up to \$4</);
  await click('[data-start-study]', { startStudy: 'one', resume: 'study-1' });
  assert.match(asked[0], /can spend up to \$2\.23 more/);
  assert.deepEqual(JSON.parse(JSON.stringify(posts[0][1])), { study: 'one', resume: 'study-1', allow_spend: true, launch_pin: 'typed' });
});

test('a step that started again keeps its first try, with its cost and record', async () => {
  const steps = [{ title: 'Read twice', area: 'Generative_AI', status: 'completed', cost_usd: 1.2, records: [{ kind: 'graph', id: 'exp-2' }],
    earlier_tries: [{ cost_usd: 0.74, records: [{ kind: 'graph', id: 'exp-1' }] }] }];
  const resumed = [{ at: '2026-12-22T21:00:00Z', git_commit: 'b'.repeat(40) }];
  const { host } = await page({ running: false, studies: [], records: [{ ...record, git_commit: 'a'.repeat(40), resumed, steps }] });
  assert.match(host.innerHTML, /run by [^,]*code version <code>aaaaaaa<\/code><\/a>, continued Dec 22, [^<]* by [^,]*code version <code>bbbbbbb<\/code>/);
  assert.match(host.innerHTML, /Read twice<\/b><span>Done · \$1\.20<\/span>/);
  assert.match(host.innerHTML, /An earlier try stopped · \$0\.74<\/span><a href="\?demo=genai&run=exp-1#run-history">/);
});

test('closing the password dialog spends nothing', async () => {
  const { posts, click } = await page({ running: false, studies: [study], records: [] }, { code: '' });
  await click('[data-start-study]', { startStudy: 'one' });
  assert.equal(posts.length, 0);
});

test('no start button while a run is in progress or before the images are there', async () => {
  for (const [answer, words] of [
    [{ running: true, studies: [study], records: [] }, /A run is in progress/],
    [{ running: false, studies: [{ ...study, ready: false }], records: [] }, /not on this server yet/]]) {
    const { host } = await page(answer);
    assert.doesNotMatch(host.innerHTML, /data-start-study/);
    assert.match(host.innerHTML, words);
  }
  assert.equal((await page({ running: false, studies: [], records: [] })).host.hidden, true);
});

test('a record shows one table per dataset, this dataset first, with its spending', async () => {
  const { host } = await page({ running: false, studies: [], records: [record] });
  const html = host.innerHTML;
  assert.ok(html.indexOf('GenAI images · 1,000') < html.indexOf('MNIST digits · 1,000'));
  assert.match(html, /Stopped at its spending cap/);
  assert.match(html, /Read again<\/b><span>Not run/);
  assert.match(html, /\$1\.50 of \$4/);
  assert.match(html, /gpt-6-luna · Decisions API/);
  assert.match(html, /All judges, by majority, <\/span>Reading 2<\/th>/);
  assert.match(html, /<td>970<\/td><td>97%<\/td><td>0\.33%<\/td><td>—<\/td>/);
  assert.match(html, /<td>971<\/td><td>97\.1%<\/td><td>0\.32%<\/td><td>7<\/td>/);
  assert.match(html, /Judges<\/b><span>\$1\.50 · 100%/);
});

test('cancel stops the job that runs the study', async () => {
  const running = { ...record, status: 'running', stop_reason: null, steps: [{ title: 'Read twice', status: 'running' }, record.steps[1]] };
  const { host, posts, click } = await page({ running: true, studies: [study], records: [running] });
  assert.match(host.innerHTML, /Running, step 1 of 2/);
  await click('[data-cancel-study]');
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(posts[0][0], '/api/runs/job-1/cancel');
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
  assert.match(host.innerHTML, /href="\?demo=mnist&run=exp-1#run-history"/);
  assert.match(host.innerHTML, /href="\?demo=mnist&run=exp-1#summary"/);
  assert.match(host.innerHTML, /<code>ffffffffffff<\/code>, image list <code>eeeeeeeeeeee<\/code>/);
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
    '/api/studies/readings/exp-1': { judges: [luna, gemini], answers: [
      { image_id: 'agreed', truth: 'gen_ai', repo_rel_path: 'data/agreed.jpg', judges: { [luna]: said('gen_ai'), [gemini]: said('gen_ai') } },
      { image_id: 'split', truth: 'gen_ai', repo_rel_path: 'data/split.jpg', judges: { [luna]: said('not_gen_ai', 'Natural <light>'), [gemini]: said('gen_ai') } },
      { image_id: 'refused', truth: 'not_gen_ai', repo_rel_path: 'data/refused.jpg', judges: { [luna]: said('not_gen_ai') } }] } } });
  // Nothing was scored, so there is no results page to link to.
  assert.doesNotMatch(host.innerHTML, /#summary/);
  await click('[data-reading]', { reading: 'exp-1', studyId: 'study-1' });
  assert.match(host.innerHTML, /gemini-3\.5-flash-lite left 1 image without an answer\. The step stopped before it scored/);
  assert.match(host.innerHTML, /gpt-6-luna-low<\/th><td>3 of 3<\/td><td>2<\/td>/);
  assert.match(host.innerHTML, /gemini-3\.5-flash-lite<\/th><td>2 of 3<\/td><td>2<\/td>/);
  assert.match(host.innerHTML, /class="is-off">gpt-6-luna-low: <b>Photo<\/b> <i>Natural &lt;light&gt;<\/i>/);
  assert.match(host.innerHTML, /class="is-off">gemini-3\.5-flash-lite: <b>No answer<\/b>/);
  assert.doesNotMatch(host.innerHTML, /data%2Fagreed\.jpg/);
  await click('[data-reading-every]');
  assert.match(host.innerHTML, /data%2Fagreed\.jpg/);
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

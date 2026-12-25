const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const scoped = require('./scope.cjs');

const source = readFileSync(join(__dirname, '..', 'web/experiment.js'), 'utf8');
const scope = {
  modelName: name => name, startName: scoped().rushStartName,
  esc: value => String(value).replaceAll('<', '&lt;')
};
runInNewContext(source.slice(source.indexOf('  function studyRecordHtml'), source.indexOf('  // Who the panel')), scope);

test('history distinguishes submitted limits from actual requests and reported usage', () => {
  const run = {
    judge_models: ['openai/luna', 'google/gemini', 'anthropic/claude'],
    batch_size: 10, batch_size_for: {'google/gemini': 20}, anthropic_prompt_cache: 'off',
    judge_requests: [{
      run_id: 'sample', label: 'Validation <script>', models: {
        'google/gemini': {physical_requests: 2, request_size_histogram: {'20': 1, '4': 1},
          total_cost_usd: 0.07, priced_images: 24, total_cached_input_tokens: 712, total_cache_write_tokens: 0},
        'openai/luna': {physical_requests: null, request_size_histogram: {}}
      }
    }]
  };
  assert.match(scope.studyRecordHtml(run), /openai\/luna × 10.*google\/gemini × 20.*off/);
  const html = scope.requestLedgerHtml(run);
  assert.match(html, /2 requests \(1 × 4 images, 1 × 20 images\)/);
  assert.match(html, /712 cached tokens read · 0 written · \$0.0700 recorded/);
  assert.match(html, /Request count incomplete/);
  assert.doesNotMatch(html, /undefined|NaN|<script>/);
});

test('historical runs never acquire current request limits or inferred calls', () => {
  assert.equal(scope.studyRecordHtml({}), '');
  assert.equal(scope.requestLedgerHtml({}), '');
  const prior = {split_plan: {development_only: true}, judge_models: ['google/gemini'],
    batch_size: 10, batch_size_for: {'google/gemini': 1}};
  assert.match(scope.studyRecordHtml(prior), /gemini × 1\b/);
  assert.equal(scope.requestLedgerHtml(prior), '');
});

function launcher(demo = 'genai') {
  const models = ['openai/gpt-6-luna-low', 'google/gemini-3.5-flash-lite', 'anthropic/claude-haiku-5-5-low'];
  const options = {};
  const sizes = ['openai', 'google', 'anthropic'].map(requestSize => ({dataset: {requestSize}, value: '10'}));
  const fields = {
    '#experimentTestN': {value: '200', dataset: {}},
    '#experimentGateObjective': {value: 'recall_fpr'},
    '#customStudyBatch': {value: '', options: ['16','20','40'].map(value=>({value}))},
    '#experimentStudyBatch': {value: 'custom', dataset: {},
      options: ['custom', '16', '20', '40'].map(value => ({value}))},
    '#experimentStrategy': {value:'majority_first', querySelector: key => options[key] ??= {}},
    '#judgePromptVersion': {value:'kg-label-v1', dataset:{}},

  };
  const $ = id => fields[id] ??= {checked: false, checkValidity: () => true, valueAsNumber: 3};
  const form = {
    $, models, sizes, panels: {default: [...models]}, selectedPanelModels: () => models, selectedCompressedModels: () => [],
    activeDemoId: () => demo, describeRoles() {}, renderPanelSummary() { form.renderRequestCounts(); },
    document: {querySelectorAll: s => s === '[data-request-size]' ? sizes : []},
  };
  runInNewContext(source.slice(source.indexOf('  function judgeTemplate'), source.indexOf('  function filterPanel'))
    + source.slice(source.indexOf('  function imagesPerCall'), source.indexOf('  function renderPanelSummary'))
    + source.slice(source.indexOf('  function studyBatch'), source.indexOf('  async function startExperiment')), form);
  form.renderRequestCounts();
  return form;
}

test('audit separates re-scored images from context and leaves historical groups unknown', () => {
  const audit = readFileSync(join(__dirname, '..', 'web/audit.js'), 'utf8');
  const view = {plural: (n, name) => n + ' ' + name + (n === 1 ? '' : 's')};
  runInNewContext(audit.slice(audit.indexOf('  function reaskKv'), audit.indexOf('  function gateRule'))
    + audit.slice(audit.indexOf('  function idsHtml'), audit.indexOf('  function caseHtml')), view);
  const run = {gate_reask_original_groups: true};
  const cycle = {gate_reask: {grouping: 'original_mixed', context_images_per_pass: 18, scored_images: 2,
    repeats: 2, first_reading: {good: 2, bad: 0}}};
  assert.match(scope.studyRecordHtml(run), /original image groups · on/);
  assert.match(view.idsHtml(scope, run, cycle), /original image groups.*On/);
  assert.match(view.reaskKv(cycle), /2 images scored again.*18 images for context only.*Per judge, per pass/);
  cycle.gate_reask.context_images_per_pass = 0;
  assert.match(view.reaskKv(cycle), /0 images for context only/);
  assert.doesNotMatch(view.idsHtml(scope, {}, {}), /original image groups/);
  assert.doesNotMatch(view.reaskKv({gate_reask: {first_reading: {good: 1, bad: 2}}}), /context|undefined|NaN/);
});

test('the audit separates structural rejections, retries and combined edits', () => {
  const audit = readFileSync(join(__dirname, '..', 'web/audit.js'), 'utf8');
  const view = {};
  runInNewContext(audit.slice(audit.indexOf('  function structureCheck'), audit.indexOf('  // The recall and FPR gate')), view);
  const cycle = {draft_validation: [{passed:false, errors:['metadata_changed']}, {passed:true}]};
  assert.match(view.structureCheck(cycle), /rejected before scoring.*changed node metadata.*Draft 2 passed/);
  assert.equal(view.structureCheck({}), '');
  assert.match(view.structureCheck({stack_gate:{validation_errors:['dangling_link']}}), /Combined edit rejected.*missing node/);
  assert.doesNotMatch(view.structureCheck({draft_validation:[{passed:false,errors:['<secret>']}]}), /secret/);
  assert.equal(view.failure({error:'Draft failed structural validation (duplicate_key)'}).short, 'invalid structure');
});

test('picker and calculator match the three judges on both datasets', () => {
  const catalog = readFileSync(join(__dirname, '..', 'web/run-trigger.js'), 'utf8');
  for (const [id, flash, run, about] of [['genai', '3.5', 4.95, 5.325], ['mnist', '3.5', 4.95, 5.325]]) {
    const window = {rushActiveDemo: () => ({id}), addEventListener() {}};
    runInNewContext(catalog, {window, document: {getElementById() {}}, rushApiOnReady() {}});
    const {panels, models, estimate, inputTokens} = window.RushCatalog;
    const expected = ['openai/gpt-6-luna-low', 'anthropic/claude-haiku-5-5-low', `google/gemini-${flash}-flash-lite`];
    assert.deepEqual([...panels.default], expected);
    assert.deepEqual([...panels.extended.slice(0, 3)], expected);
    assert.deepEqual([...models].filter(m => m.checked).map(m => m.id), expected);
    assert.ok(['3.1', '3.5'].every(v => models.some(m => m.id === `google/gemini-${v}-flash-lite`)));
    assert.equal(expected.reduce((cost, m) => cost + estimate(m), 0), run);
    assert.equal(expected.reduce((cost, m) => cost + estimate(m, inputTokens, 450), 0), about);
  }
});

for (const [demo, sizes, count] of [['genai',[16,20,40],80],['mnist',[40,20],200]]) {
  test(demo+' always starts at the plain question in every schedule',()=>{
    const form=launcher(demo);
    assert.equal(form.experimentSettings(),null);
    form.setStudySchedules(sizes);
    const select=form.$('#experimentStudyBatch');
    assert.equal(select.value,String(sizes[0]));
    for (const n of sizes) {
      select.value=String(n);
      form.syncStudyControls();
      assert.deepEqual({...form.experimentSettings()},{study_batch_n:n,policy_version:'v0.0',
        judge_prompt:'kg-brief-v1',validation_final:false,holdout_final:false});
      assert.match(form.$('#studyLoopSummary').textContent,new RegExp((count/n)+' batches of '+n));
      assert.match(form.$('#studyScheduleHint').textContent,/Then the run looks for rules/);
      assert.match(form.$('#studyJudgeOutput').textContent,/confidence.*25 tokens/);
      assert.match(form.$('#studyDraftSummary').textContent,/one rule.*two attempts/);
      assert.match(form.$('#studyRecheckSummary').textContent,/twice.*original groups/);
    }
    assert.match(form.$('#studyQuestion').textContent,demo==='genai'?/AI-generated/:/digit/);
  });

  test(demo+' customizing the panel and tolerances retains the starting template',()=>{
    const form=launcher(demo);
    form.setStudySchedules(sizes);
    form.$('#experimentStudyBatch').value='custom';
    form.$('#customStudyBatch').value='20';
    form.$('#experimentMaxAnchors').value='8';
    form.$('#experimentMaxAlignedAnchors').value='4';
    form.$('#experimentGateFprTol').valueAsNumber=1;
    form.$('#experimentDrafterModel').value='openai/gpt-6.3-astra-medium';
    form.$('#judgePromptVersion').value='v0.1';
    form.setStudySchedules(sizes);
    const req=form.experimentSettings();
    assert.equal(req.study_custom,true);
    assert.equal(req.study_batch_n,20);
    assert.equal(req.policy_version,'v0.0');
    assert.equal(req.judge_prompt,'kg-brief-v1');
    assert.equal(req.max_anchors,8);
    assert.equal(req.max_aligned_anchors,4);
    assert.equal(req.gate_fpr_tol,.01);
    assert.deepEqual(req.models,form.models);
    assert.equal(req.validation_final,false);
    assert.equal(req.holdout_final,false);
  });

  test(demo+' unavailable or stale plans cannot launch another template',()=>{
    const form=launcher(demo);
    form.setStudySchedules(sizes);
    form.$('#experimentAllowSpend').checked=true;
    form.setStudySchedules([]);
    assert.equal(form.$('#experimentAllowSpend').checked,false);
    assert.equal(form.$('#run-launch').hidden,true);
    assert.equal(form.experimentSettings(),null);
  });
}

test('the audit words follow how the run counted, also when no draft reached the gate', () => {
  const audit = readFileSync(join(__dirname, '..', 'web/audit.js'), 'utf8');
  const view = {window: {}, RushRateAxes: {digits: () => 1}, plural: (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`};
  runInNewContext(audit.slice(audit.indexOf('  const closed = '), audit.indexOf('  // ---- prompt length per version')) + ';this.trainingWords = trainingWords; this.ruleWords = ruleWords', view);
  const settings = {gate_objective: 'recall_fpr', gate_recall_tol: .03, gate_fpr_tol: .03, gate_min_items: 1,
    gate_flip_alpha: .05, gate_mode: 'metric_only', gate_reask: 2, cycles: [{k: 1, status: 'skipped'}]};
  assert.match(view.gateRule({...settings, sum_readings: true}).sentence,
    /by no more than 3 points.*asked 3 times before and after.*p 0.05 or less/);
  assert.match(view.gateRule(settings).sentence, /sign test p 0.05 or less/);

  const draft = {flips_good: 12, flips_bad: 5, gain: 9, readings: 3, first_reading: {good: 14, bad: 8}};
  assert.equal(view.trainingWords(draft), '12 training images right more often, 5 less often, 9 right answers gained over 3 readings. The first reading alone showed 14 and 8.');
  assert.equal(view.trainingWords({flips_good: 1, flips_bad: 0}), '1 training image turned right, 0 turned wrong.');
  assert.equal(view.trainingWords({flips_good: 0, flips_bad: 0, first_reading: {good: 0, bad: 0}}), 'No answer on any training image changed.');
  assert.equal(view.ruleWords('7 training image(s) were right more often and 6 less often, +2 right answers over 3 readings, could be chance on the images its writer was not shown (p 0.409, limit 0.050)'),
    '7 training images right more often, 6 less often, 2 right answers gained over 3 readings. On the images it was not made from, the gain could be chance (p 0.409, limit 0.05).');

  const gate = {objective: 'recall_fpr', flip_alpha: .05, rule: {flip_checked: true, flip_ok: true},
    comparison: {rates_basis: 'positive class gen_ai'},
    flips: {good: 9, bad: 2, gain: 11, readings: 3, requests: 7, sign_p: .012, by_truth: {gen_ai: {good: 8, bad: 1}, not_gen_ai: {good: 1, bad: 1}}}};
  const box = view.flipsKv(gate);
  assert.match(box, /9 right more often.*8 caught more often · 1 flagged less often.*2 right less often.*1 missed more often · 1 flagged more often/);
  assert.match(box, /11 right answers gained over 3 readings, in 7 requests. p 0.012, needs 0.05 or less/);
  assert.doesNotMatch(box, /sign test/);
  const aimed = view.flipsKv({...gate, flips: {...gate.flips, good: 68, bad: 79, gain: -25, sign_p: .0002, about: {label: '0', good: 12, bad: 0, gain: 24}}});
  assert.match(aimed, /p 0\.0002 for the 12 that changed to or from “0”, needs 0\.05 or less .*no gain over all images</);
  assert.doesNotMatch(aimed, />passes</);
  assert.match(view.flipsKv({...gate, flips: {good: 9, bad: 2, sign_p: .03}}), /9 wrong → right.*sign test p 0.03/);

  const why = reason => view.failure({error: `no draft passed the training screen in 3 attempt(s): ${reason}`});
  assert.equal(why('the edit changed no answer on its own training images').long,
    'None of its 3 drafts passed the check on the training images. The last one: it changed no answer there.');
  assert.match(why('3 training image(s) went wrong to right and 5 right to wrong; FPR rose 0.0800, more than its tolerance 0.0300').long,
    /last one: 3 training images went from wrong to right and 5 from right to wrong. False positives rose 8 points/);
  assert.equal(view.ruleWords('FPR rose 0.0400 in the first reading of all images, more than its tolerance 0.0300'),
    'False positives rose 4 points in the first reading of all images, more than its tolerance of 3 points.');
  assert.match(why('2 training image(s) were right more often and 6 less often, -9 right answers over 3 readings').long,
    /last one: 2 training images right more often, 6 less often, 9 right answers lost over 3 readings\.$/);
  assert.match(why('4 answer(s) on its own training images changed, and further readings took every change back').long,
    /last one: 4 answers changed there at first, and further readings took every change back\.$/);
  assert.equal(view.ruleWords('neither rate regressed past its tolerance and at least one improved; 12 image(s) were right more often and 3 less often, +17 right answers over 3 readings (p 0.012)'),
    'Neither rate moved past its tolerance, and at least one improved. 12 images right more often, 3 less often, 17 right answers gained over 3 readings (p 0.012).');
  assert.match(view.ruleWords('could be chance: 5 image(s) were right more often and 4 less often, +2 right answers over 3 readings (p 0.344 > 0.05)'),
    /^Could be chance: 5 images right more often.*\(p 0.344, more than the 0.05 allowed\)\.$/);
  assert.equal(view.ruleWords('of those that changed to or from gen_ai, 27 and 13, +43 (p 0.002)'),
    'Of the images whose answer changed to or from “AI”, 27 got better and 13 worse, +43 right answers (p 0.002).');
  assert.match(view.ruleWords('of those that changed to or from 3, 24 and 11, +39, more than chance on the images its writer was not shown (p 0.013, limit 0.050)'),
    /from “3”, 24 got better and 11 worse, \+39 right answers\. On the images it was not made from, the gain is more than chance \(p 0.013, limit 0.05\)\.$/);
  assert.equal(view.ruleWords('no rule set 3 more answers right than wrong when it was tried out'), 'No rule fixed at least 3 more answers than it broke when it was tried out.');
});

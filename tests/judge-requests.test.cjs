const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');

const source = readFileSync(join(__dirname, '..', 'web/experiment.js'), 'utf8');
const scope = {
  modelName: name => name,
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

function draftLauncher(demo) {
  const form = launcher(demo);
  const html = readFileSync(join(__dirname, '..', 'web/index.html'), 'utf8');
  for (const name of ['DrafterContext', 'DrafterImages', 'EditMode']) {
    const id = 'experiment' + name;
    const options = html.split('id="' + id + '"')[1].split('</select>')[0];
    const field = form.$('#' + id);
    field.value = options.match(/<option value="([^"]+)" selected/)[1];
    field.addEventListener = (_, change) => { field.change = () => change({target: field}); };
  }
  form.state = {};
  form.$('#experimentDrafterContext').querySelector = () => form.imageOption ??= {};
  const model = form.$('#experimentDrafterModel');
  model.addEventListener = (_, change) => { model.change = change; };
  runInNewContext(source.slice(source.indexOf("    if (activeDemoId() === 'genai') {\n      $('#experimentStrategy')"),
    source.indexOf("    $('#genaiSplitsMint')?.addEventListener")), form);
  return form;
}

test('new GenAI custom jobs prioritize mistakes, attach selected examples and isolate one rule', () => {
  const form = draftLauncher('genai');
  const settings = form.experimentSettings();
  assert.equal(settings.judge_prompt, 'kg-label-v1');
  assert.equal(settings.single_rule, true);
  assert.equal(settings.max_changes, 1);
  assert.equal(settings.drafter_context, 'text_and_images');
  assert.equal(settings.drafter_images, 'all');
  assert.equal(form.$('#experimentMaxAnchors').max, '10');
  assert.equal(form.$('#experimentMaxAlignedAnchors').max, '5');
  assert.equal(settings.max_anchors, 10);
  assert.equal(settings.max_aligned_anchors, 5);
  assert.equal(settings.strategy, 'majority_first');
  assert.match(scope.studyRecordHtml(settings), /One rule.*Majority mistakes first.*all selected images/);
  form.$('#experimentDrafterImages').value = 'focused';
  form.$('#experimentDrafterImages').change();
  assert.equal(form.$('#drafterImageChoice').hidden, false);
  assert.equal(form.$('#draftFileLimit').hidden, true);
  assert.match(form.$('#drafterScopeHint').textContent, /majority mistakes.*correct examples.*reference label/);
  assert.match(scope.studyRecordHtml(form.experimentSettings()), /One rule.*four focused images/);
  form.$('#experimentEditMode').value = 'files';
  form.$('#experimentEditMode').change();
  form.$('#experimentMaxChanges').value = '4';
  assert.equal(form.$('#draftFileLimit').hidden, false);
  assert.equal(form.experimentSettings().single_rule, false);
  assert.equal(form.experimentSettings().max_changes, 4);
  assert.equal(form.experimentSettings().drafter_images, 'focused');
  form.$('#experimentDrafterImages').value = 'scaled';
  form.$('#experimentDrafterImages').change();
  assert.equal(form.experimentSettings().drafter_images, 'scaled');
  assert.match(scope.studyRecordHtml(form.experimentSettings()), /scale with batch size, up to eight/);
  assert.match(form.$('#drafterScopeHint').textContent, /six difficult and two correct/);
  form.$('#experimentDrafterImages').value = 'all';
  form.$('#experimentDrafterImages').change();
  assert.equal(form.experimentSettings().drafter_images, 'all');
  assert.match(scope.studyRecordHtml(form.experimentSettings()), /all selected images/);
});

test('text-only and Gemini drafters cannot inherit focused attachments', () => {
  const form = draftLauncher('genai');
  form.$('#experimentDrafterImages').value = 'focused';
  const context = form.$('#experimentDrafterContext');
  const model = form.$('#experimentDrafterModel');
  for (const manual of [false, true]) {
    if (manual) {
      context.value = 'text_only';
      context.change();
    } else {
      model.value = 'google/gemini';
      model.change();
      assert.equal(form.imageOption.disabled, true);
    }
    assert.equal(form.$('#drafterImageChoice').hidden, true);
    assert.match(form.$('#drafterScopeHint').textContent, /No images/);
    const settings = form.experimentSettings();
    assert.equal(settings.drafter_context, 'text_only');
    assert.equal(settings.drafter_images, 'all');
    assert.doesNotMatch(scope.studyRecordHtml(settings), /selected images|focused images/);
    model.value = 'openai/luna';
    model.change();
    assert.equal(form.imageOption.disabled, false);
    assert.equal(form.experimentSettings().drafter_images, manual ? 'all' : 'focused');
  }
});

test('MNIST keeps every selected image, even with a stale focused choice', () => {
  const form = draftLauncher('mnist');
  form.$('#experimentDrafterImages').value = 'focused';
  assert.equal(form.$('#drafterImageChoice').hidden, true);
  assert.equal(form.experimentSettings().drafter_images, 'all');
  assert.equal(form.experimentSettings().drafter_context, 'text_and_images');
  assert.match(form.$('#drafterScopeHint').textContent, /every selected example/);
});

test('no study preset inherits custom draft settings or opens the benchmark', () => {
  const form = draftLauncher('genai');
  for (const size of [16, 20, 40]) {
    form.$('#experimentStudyBatch').value = String(size);
    form.syncStudyControls();
    assert.deepEqual({...form.experimentSettings()},
      {study_batch_n: size, validation_final: false, holdout_final: false});
  }
});

test('custom launcher offers original groups by opt-in and quotes the extra requests separately', () => {
  const form = launcher();
  const checkbox = form.$('#gateReaskOriginalGroups');
  assert.equal(checkbox.disabled, false);
  assert.equal(form.experimentSettings().gate_reask_original_groups, undefined);
  assert.match(form.$('#gateReaskHint').textContent, /4×.*before retries/);
  checkbox.checked = true;
  form.renderRequestCounts();
  assert.match(form.$('#requestTotals').textContent, /60 hosted requests per pass.*240 hosted requests per iteration/);
  assert.equal(form.experimentSettings().gate_reask_original_groups, true);
  form.sizes[2].value = '20';
  form.models.pop(); // Only selected judges determine eligibility.
  assert.equal(form.experimentSettings().gate_reask_original_groups, true);
});

test('switching to a preset or an incompatible panel or gate clears and omits the setting', () => {
  for (const change of [
    f => { f.$('#experimentStudyBatch').value = '40'; f.syncStudyControls(); },
    f => { f.$('#experimentGateObjective').value = 'macro_f1'; },
    f => { f.sizes[1].value = '20'; },
    f => { f.models.push('local/model'); },
    f => { f.models.push(f.models[0]); },
    f => { f.models.length = 1; }
  ]) {
    const form = launcher();
    const checkbox = form.$('#gateReaskOriginalGroups');
    checkbox.checked = true;
    change(form);
    form.renderRequestCounts();
    assert.equal(checkbox.disabled, true);
    assert.equal(checkbox.checked, false);
    checkbox.checked = true; // A stale UI value must never leak through at submission.
    assert.equal(form.experimentSettings().gate_reask_original_groups, undefined);
  }
});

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

test('short instructions use fresh votes, respect custom choices and exclude digit tasks', () => {
  const form = launcher();
  form.$('#experimentLabelCache').checked = true;
  assert.equal(form.experimentSettings().label_cache,false);
  form.models.push('local/test');
  assert.equal(form.experimentSettings().judge_prompt,'v0.1');
  form.models.pop();
  assert.equal(form.experimentSettings().judge_prompt,'kg-label-v1');
  form.$('#judgePromptVersion').value = 'v0.1';
  assert.equal(form.experimentSettings().judge_prompt,'v0.1');
  assert.equal(launcher('mnist').experimentSettings().judge_prompt,undefined);
});

test('picker and calculator share GenAI defaults while MNIST retains Flash-Lite 3.1', () => {
  const catalog = readFileSync(join(__dirname, '..', 'web/run-trigger.js'), 'utf8');
  for (const [id, flash, run, about] of [['genai', '3.5', 4.95, 5.325], ['mnist', '3.1', 4.275, 4.50]]) {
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

test('brief votes support confidence ranking, disallow cached answers and keep the per-run prompt', () => {
  const html = readFileSync(join(__dirname, '..', 'web/index.html'), 'utf8');
  const select = html.split('id="judgePromptVersion"')[1].split('</select>')[0];
  assert.match(select, /value="kg-label-v1" selected/);
  assert.match(select, /value="kg-brief-v1"/);
  const form = launcher();
  const prompt = form.$('#judgePromptVersion');
  const cache = form.$('#experimentLabelCache');
  const strategy = form.$('#experimentStrategy');
  const gradient = strategy.querySelector('[value="top_gradient"]');
  prompt.value = 'kg-brief-v1';
  strategy.value = 'top_gradient';
  cache.checked = true;
  form.$('#anthropicPromptCache').checked = true;
  const brief = form.experimentSettings();
  assert.equal(brief.judge_prompt, 'kg-brief-v1');
  assert.equal(brief.strategy, 'top_gradient');
  assert.equal(gradient.disabled, false);
  assert.equal(brief.label_cache, false);
  assert.equal(brief.anthropic_prompt_cache, true);
  assert.equal(cache.checked, false);
  assert.equal(cache.disabled, true);
  assert.match(form.$('#judgePromptHint').textContent, /confidence.*25 tokens/);
  assert.match(scope.studyRecordHtml(brief), /Short KG, label with confidence.*25 tokens/);
  assert.match(scope.studyRecordHtml({judge_prompt: 'v0.1', area: 'Generative_AI'}), /Detailed/);
  assert.equal(scope.studyRecordHtml({judge_prompt: 'v0.1', area: 'MNIST_Digits'}), '');
  assert.doesNotMatch(scope.studyRecordHtml({judge_models: brief.models}), /Short KG|Detailed/);
  strategy.value = 'impurity_focus';
  assert.equal(form.experimentSettings().strategy, 'majority_first');
  form.models[1] = 'google/gemini-3.1-flash-lite';
  assert.equal(form.experimentSettings().judge_prompt, 'kg-brief-v1');
  form.models.push('local/test');
  assert.equal(form.experimentSettings().judge_prompt, 'v0.1');
  form.models.pop();
  assert.equal(form.experimentSettings().judge_prompt, 'kg-brief-v1');
  prompt.value = 'kg-label-v1';
  strategy.value = 'top_gradient';
  const labels = form.experimentSettings();
  assert.equal(labels.judge_prompt, 'kg-label-v1');
  assert.equal(labels.strategy, 'majority_first');
  assert.equal(gradient.disabled, true);
  prompt.value = 'v0.1';
  assert.equal(form.experimentSettings().judge_prompt, 'v0.1');
  assert.equal(cache.disabled, false);
  assert.equal(gradient.disabled, false);
});


test('empty study defaults only on a capable GenAI server and never replaces a manual choice', () => {
  for (const [demo, schedules, initial] of [
    ['genai', [16, 20, 40], '16'], ['genai', [20, 40], 'custom'],
    ['genai', [], 'custom'], ['genai', undefined, 'custom'], ['mnist', [16, 20, 40], 'custom']
  ]) {
    const form = launcher(demo);
    const select = form.$('#experimentStudyBatch');
    form.setStudySchedules(schedules);
    assert.equal(select.value, initial);
    assert.equal(select.options.find(o => o.value === '16').disabled, initial !== '16');
    assert.equal(form.$('#studySchedule').hidden, demo !== 'genai' || !schedules?.length);
    select.value = 'custom';
    form.setStudySchedules([16, 20, 40]);
    assert.equal(select.value, 'custom');
  }
  const delayed = launcher();
  const field = delayed.$('#experimentStudyBatch');
  field.dataset.edited = 'true';
  delayed.setStudySchedules([16, 20, 40]);
  assert.equal(field.value, 'custom');
});

test('no rules, votes, rechecks and estimated calls agree with the selected schedule', () => {
  const form = launcher();
  const select = form.$('#experimentStudyBatch');
  form.setStudySchedules([16, 20, 40]);
  assert.match(form.$('#studyLoopSummary').textContent, /5 batches of 16.*no rules.*v0.0/);
  assert.match(form.$('#studyJudgeOutput').textContent, /label.*confidence.*25 tokens/);
  assert.match(form.$('#studyDraftSummary').textContent, /one new rule.*two attempts/);
  assert.match(form.$('#studyRecheckSummary').textContent, /twice.*original groups/);
  assert.match(form.$('#studyPassCost').textContent, /240 requests/);
  select.value = '40';
  form.setStudySchedules([16, 20, 40]);
  assert.equal(select.value, '40');
  assert.match(form.$('#studyLoopSummary').textContent, /2 batches of 40.*v0.1/);
  assert.match(form.$('#studyJudgeOutput').textContent, /label only/);
  assert.doesNotMatch(form.$('#studyPassCost').textContent, /240 requests/);
  select.value = '16';
  form.$('#experimentAllowSpend').checked = true;
  form.setStudySchedules([20, 40]);
  assert.equal(select.value, 'custom');
  assert.equal(form.$('#experimentAllowSpend').checked, false);
});

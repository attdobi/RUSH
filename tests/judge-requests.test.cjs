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

function launcher() {
  const models = ['openai/luna', 'google/gemini', 'anthropic/claude'];
  const sizes = ['openai', 'google', 'anthropic'].map(requestSize => ({dataset: {requestSize}, value: '10'}));
  const fields = {
    '#experimentTestN': {value: '200', dataset: {}},
    '#experimentGateObjective': {value: 'recall_fpr'},
    '#experimentStudyBatch': {value: 'custom'},
  };
  const $ = id => fields[id] ??= {checked: false, checkValidity: () => true, valueAsNumber: 3};
  const form = {
    $, models, sizes, selectedPanelModels: () => models, selectedCompressedModels: () => [],
    activeDemoId: () => 'genai', describeRoles() {},
    document: {querySelectorAll: s => s === '[data-request-size]' ? sizes : []},
  };
  runInNewContext(source.slice(source.indexOf('  function imagesPerCall'), source.indexOf('  function renderPanelSummary'))
    + source.slice(source.indexOf('  function studyBatch'), source.indexOf('  async function startExperiment')), form);
  form.renderRequestCounts();
  return form;
}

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

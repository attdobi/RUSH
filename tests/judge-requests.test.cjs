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

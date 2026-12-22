const {test} = require('node:test');
const assert = require('node:assert/strict');
const {existsSync, readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const scoped = require('./scope.cjs');
const read = name => readFileSync(join(__dirname, '..', 'web', name), 'utf8');

class Element {
  events = {};
  dataset = {};
  hidden = true;
  style = {};
  addEventListener(name, listener) { this.events[name] = listener; }
  setAttribute(name, value) { this[name] = value; }
}

// Synthetic rules and counts. Keep these fixtures independent of any future study values.
function comparison() {
  const rows = (caught, false_alarms) => [{model: 'panel', caught, false_alarms}];
  const run = n => ({
    run_number: n, status: 'stopped', area: 'Generative_AI', train_batch: 16, final_version: 'v0.1',
    planned_steps: 5, interrupted: {iteration: n === 18 ? 5 : 3, rule: 'interrupted-sentinel'},
    steps: Array.from({length: n === 18 ? 4 : 2}, (_, i) => ({
      iteration: i + 1, kept: false, reason: 'No edit kept.', invalid_attempts: 0, attempts: 1,
      contrastive_prompt_verified: true, targets_shown: 2, matched_controls_shown: 3,
      feedback_steps: i, anchors: {errors: 4, correct: 5, panel_errors: 1, minority_errors: 3},
      screens: [{attempt: 1, rule: 'Trial ' + n + ' draft ' + (i + 1), added: false, node: 'Surface',
        fixed: i ? 0 : 1, newly_wrong: 0, passed: i === 0, contrasts: {
          targets_shown: 2, matched_controls_shown: 3, targets_fixed: 0, targets_lost: 0, matched_controls_lost: 0
        }}],
      validation: i ? null : {before: rows(80, 3)[0], after: rows(79, 4)[0], fixed: 1, lost: 3, rechecked: 4},
      baseline: i ? [] : rows(80, 3), rows: i ? [] : rows(79, 4)
    }))
  });
  return {schema: 'rush.brief-study/1', area: 'Generative_AI', n: 200, growth: run(17), labels_growth: run(18)};
}

function coldStart() {
  const models = ['openai/gpt-6-luna-low', 'google/gemini-3.5-flash-lite', 'anthropic/claude-haiku-5-5-low'];
  const scores = (caught, false_alarms, changed = false) => ['panel', ...models].map(model => ({
    model, caught, false_alarms, recall: caught / 100, fpr: false_alarms / 100,
    ...(changed ? {fixed: 2, lost: 1} : {})
  }));
  const steps = Array.from({length: 5}, (_, i) => ({
    iteration: i + 1, kept: false, reason: 'Not enough improvement.', invalid_attempts: 0, attempts: 1,
    feedback_steps: i, writer_prompt_verified: true,
    anchors: {errors: 4, correct: 5, panel_errors: 1, minority_errors: 3, images: 9, wrong_votes: 5,
      correct_votes: 22, confidence_scores: 27, cues: 27, shortened: 1, max_tokens: 25},
    screens: [{attempt: 1, rule: 'Proposed rule ' + (i + 1), text: 'Check <shape> against its reflection.',
      polarity: i ? 'negative' : 'positive', added: true, node: 'Reflection', fixed: i ? 0 : 1,
      newly_wrong: 0, passed: i === 0, baseline: scores(60, 5), rows: scores(70, 5, true)}],
    validation: i ? null : {fixed: 2, lost: 1, rechecked: 3}, baseline: i ? [] : scores(80, 3), rows: i ? [] : scores(81, 3)
  }));
  return {schema: 'rush.cold-start/1', area: 'Generative_AI', run_number: 19, status: 'completed', n: 200,
    models, train_batch: 16, start_nodes: 1, start_edges: 0, final_version: 'v0.0', judge_prompt: 'kg-brief-v1',
    prompts: {writer: 'Check <visible> clues only.'}, steps};
}

function wideStart() {
  const d = coldStart();
  d.run_number = 20;
  d.train_batch = 40;
  d.prompts.writer = 'Wide <prompt>';
  d.steps = d.steps.slice(0, 2);
  return d;
}

async function load({demo = 'genai', cold = false, wide = false, expanded = false, published = false, alter = () => {}} = {}) {
  const host = new Element(), button = new Element(), picker = new Element(), summary = new Element();
  const steps = new Element(), record = new Element(), instructions = new Element();
  const pilot = new Element();
  pilot.replaceChildren = () => { pilot.run = null; };
  const items = Array.from({length: 5}, (_, i) => Object.assign(new Element(), {dataset: {iteration: String(i + 1)}}));
  steps.querySelectorAll = () => items.slice(0, steps.innerHTML?.match(/data-iteration=/g)?.length || 0);
  host.querySelector = selector => ({'#draftStudy': picker, '#draftSummary': summary,
    '#draftSteps': steps, '#draftRecord': record, '#draftInstructions': instructions, '#draftMemorySlot': pilot})[selector];
  const requests = [];
  const window = {...scoped('?archive=1'), rushActiveDemo: () => ({id: demo}), rushDrafterMemory: (slot, run) => {slot.run = run.run_number;}};
  const document = {
    getElementById: id => id === 'lab-drafter' ? host : null,
    querySelector: selector => selector.includes('drafter') ? button : null,
    currentScript: {src: 'https://example.org/web/drafter.js?v=test'}
  };
  const fetch = async (url, opts) => {
    const filename = new URL(url).pathname.split('/').pop();
    requests.push([url, opts.mode]);
    if (filename === 'cold-start.json' && !cold && !published) return {ok: false};
    if (filename === 'cold-expanded.json' && !expanded && !published) return {ok:false};
    if (filename === 'cold-wide.json' && !wide && !published) return {ok: false};
    const data = published ? JSON.parse(read(filename)) : filename === 'cold-start.json' ? coldStart()
      : filename === 'cold-expanded.json' ? {...coldStart(),run_number:21,train_batch:40} : filename === 'cold-wide.json' ? wideStart() : filename === 'brief-study.json' ? comparison() : JSON.parse(read(filename));
    alter(data, filename);
    return {ok: true, json: async () => data};
  };
  runInNewContext(read('drafter.js'), {window, document, fetch, URL});
  assert.equal(requests.length, 0);
  await window.rushDrafter?.show();
  return {host, button, picker, items, steps, summary, record, instructions, requests, window, pilot};
}

test('GenAI drafter distinguishes attempted rules, validation and the unchanged policy', async () => {
  const {host, button, picker, items, summary, record, instructions, requests, window} = await load();
  assert.equal(button.hidden, false);
  assert.equal(host.dataset.ready, 'true');
  assert.equal(picker.value, '18');
  assert.match(host.innerHTML, /Metrics alone/);
  assert.match(instructions.innerHTML, /draftContrastive/);
  assert.match(instructions.innerHTML, /training_role/);
  assert.doesNotMatch(instructions.innerHTML, /draftOriginal/);
  assert.match(summary.innerHTML, /Labels only/);
  assert.match(summary.innerHTML, /href="#lab-prompt"/);
  assert.match(record.innerHTML, /Trial 18 draft 1/);
  assert.match(record.innerHTML, /80% → 79%/);
  assert.match(record.innerHTML, /3% → 4%/);
  picker.value = '17';
  picker.events.change();
  assert.match(summary.innerHTML, /confidence/);
  assert.match(record.innerHTML, /Trial 17 draft 1/);
  items[1].events.click();
  assert.match(record.innerHTML, /1 earlier scored draft/);
  assert.match(record.innerHTML, /Trial 17 draft 2/);
  picker.value = '16';
  picker.events.change();
  assert.match(instructions.innerHTML, /draftOriginal/);
  assert.doesNotMatch(instructions.innerHTML, /draftContrastive/);
  assert.match(summary.innerHTML, /Reached validation<\/dt><dd>3/);
  assert.match(summary.innerHTML, /Kept<\/dt><dd>0/);
  assert.match(record.innerHTML, /Waxy skin/);
  assert.match(record.innerHTML, /76% → 74%/);
  assert.match(record.innerHTML, /1% → 1%/);
  items[2].events.click();
  assert.equal(items[2]['aria-pressed'], 'true');
  assert.match(record.innerHTML, /Rigid edges and grids/);
  assert.match(record.innerHTML, /Stopped in training/);
  assert.match(record.innerHTML, /Draft 1 · New rule/);
  assert.match(record.innerHTML, /Draft 2 · Edit/);
  assert.doesNotMatch(record.innerHTML, /After rechecks|undefined|NaN/);
  picker.value = '14';
  picker.events.change();
  assert.match(record.innerHTML, /1 draft failed/);
  assert.match(record.innerHTML, /Waxy skin/);
  items[1].events.click();
  assert.match(record.innerHTML, /74% → 73%/);
  picker.value = '15';
  picker.events.change();
  items[2].events.click();
  assert.match(record.innerHTML, /Luna/);
  await window.rushDrafter.show();
  assert.deepEqual(requests, ['drafter', 'kg-growth', 'focused-batches', 'brief-study', 'cold-start', 'cold-wide', 'cold-expanded'].map(name =>
    ['https://example.org/web/' + name + '.json?v=test', 'same-origin']));
});

test('MNIST does not request or advertise GenAI writer evidence', async () => {
  const {button, requests, window} = await load({demo: 'mnist'});
  assert.equal(button.hidden, true);
  assert.equal(window.rushDrafter, undefined);
  assert.equal(requests.length, 0);
});

test('the lab escapes all template and study text and ignores unreviewed fields', async () => {
  const {picker, instructions, record} = await load({alter(d, file) {
    if (file === 'drafter.json') d.original = '<test>';
    if (file === 'focused-batches.json') {
      const step = d.arms.find(a => a.kind === 'focused').steps[0];
      step.screens[0].rule = '<rule>';
      step.anchors.raw = 'private-sentinel';
    }
  }});
  picker.value = '16';
  picker.events.change();
  assert.match(instructions.innerHTML, /&lt;test&gt;/);
  assert.match(record.innerHTML, /&lt;rule&gt;/);
  assert.doesNotMatch(instructions.innerHTML + record.innerHTML, /private-sentinel|<test>|<rule>/);
});

test('reject mismatched datasets, incomplete panel rows or mismatched run numbers', async () => {
  for (const change of [d => {d.area = 'MNIST_Digits';}, d => {d.arms[0].run_number = 12;},
    d => {d.arms[1].steps[0].baseline[0].caught = null;}]) {
    const {host, picker} = await load({cold: true, alter: (d, file) => {
      if (file === 'focused-batches.json') change(d);
    }});
    assert.match(host.innerHTML, /unavailable/);
    assert.equal(picker.value, '19');
    assert.ok(!host.innerHTML.includes('value="16"') || !host.innerHTML.includes('value="15"'));
    assert.doesNotMatch(host.innerHTML, /Legacy · Run 12/);
  }
});

test('missing or corrupt recent data leaves the earlier complete runs available', async () => {
  for (const alter of [
    () => {throw new Error('Report missing');},
    d => {d.growth = d.labels_growth = null;},
    d => {d.n = 99;},
    d => {d.area = 'MNIST_Digits';},
    d => {d.labels_growth.run_number = 17; d.growth.run_number = 18;}
  ]) {
    const {host, picker, instructions} = await load({alter(d, file) {
      if (file === 'brief-study.json') alter(d);
    }});
    assert.equal(picker.value, '16');
    assert.match(host.innerHTML, /unavailable/);
    assert.match(instructions.innerHTML, /draftOriginal/);
  }
  const {picker, summary, record} = await load({alter(d, file) {
    if (file !== 'brief-study.json') return;
    d.labels_growth.steps[1].screens = null;
    d.growth.steps[0].reason = 'Reject <example>';
    d.growth.steps[0].anchors.raw = 'private-sentinel';
  }});
  assert.equal(picker.value, '17');
  assert.match(summary.innerHTML, /confidence/);
  assert.match(record.innerHTML, /Reject &lt;example&gt;/);
  assert.doesNotMatch(record.innerHTML, /private-sentinel|<example>/);
});

test('early stops list the completed prefix only and keep target corrections separate from overall fixes', async () => {
  const {picker, summary, record, steps} = await load();
  assert.match(summary.innerHTML, /Stopped early by request/);
  assert.match(summary.innerHTML, /4 of 5 steps completed/);
  assert.match(summary.innerHTML, /Policy at stop/);
  assert.doesNotMatch(summary.innerHTML, /Final policy/);
  assert.equal(steps.querySelectorAll('button').length, 4);
  assert.doesNotMatch(summary.innerHTML + record.innerHTML, /interrupted-sentinel/);
  assert.match(record.innerHTML, /2 targets · 3 matched controls/);
  assert.match(record.innerHTML, /Training · 1 fixed/);
  assert.match(record.innerHTML, /Marked targets · 0 fixed/);
  assert.match(record.innerHTML, /1 fixed · 3 newly wrong · 4 rechecked/);
  picker.value = '17';
  picker.events.change();
  assert.equal(steps.querySelectorAll('button').length, 2);
  assert.match(summary.innerHTML, /2 of 5 steps completed/);
  picker.value = '14';
  picker.events.change();
  assert.equal(steps.querySelectorAll('button').length, 5);
  assert.doesNotMatch(summary.innerHTML + record.innerHTML, /Stopped early|Marked targets/);
});

test('an interrupted attempt cannot create a step or a verified prompt', async () => {
  const {instructions, record, steps, picker} = await load({alter(d, file) {
    if (file === 'brief-study.json') {
      d.labels_growth.steps = [];
      d.labels_growth.interrupted.iteration = 1;
    }
  }});
  assert.equal(picker.value, '18');
  assert.equal(steps.querySelectorAll('button').length, 0);
  assert.match(record.innerHTML, /No completed steps/);
  assert.equal(instructions.innerHTML, '');
  for (const invalidate of [
    r => {r.steps[0].contrastive_prompt_verified = false;},
    r => {r.steps[0].targets_shown = -1;},
    r => {r.steps[0].screens[0].contrasts.targets_fixed = 2;},
    r => {r.status = 'completed';},
    r => {r.status = 'running';},
    r => {r.steps.pop();}
  ]) {
    const view = await load({alter(d, file) {
      if (file === 'brief-study.json') invalidate(d.labels_growth);
    }});
    assert.equal(view.picker.value, '17');
    assert.match(view.host.innerHTML, /unavailable/);
  }
});

test('the empty graph starts first and shows the matching prompt, full rule and reader-specific results', async () => {
  const {host, summary, instructions, picker, items, record} = await load({cold: true});
  assert.equal(picker.value, '19');
  assert.match(host.innerHTML, /Run 19 · 5 batches of 16/);
  assert.match(host.innerHTML, /Legacy · Run 18/);
  assert.match(summary.innerHTML, /began with one question and no rules/);
  assert.match(summary.innerHTML, /href="#lab-prompt"/);
  assert.match(instructions.innerHTML, /draftCold/);
  assert.match(instructions.innerHTML, /Check &lt;visible&gt;/);
  assert.doesNotMatch(instructions.innerHTML, /training_role|draftOriginal/);
  assert.match(record.innerHTML, /9 training images/);
  assert.match(record.innerHTML, /5 incorrect and 22 correct votes/);
  assert.match(record.innerHTML, /27 confidence scores · 27 visual cues/);
  assert.match(record.innerHTML, /25 tokens.*1 shortened/);
  assert.match(record.innerHTML, /Exact wording · Favors AI-generated images/);
  assert.match(record.innerHTML, /Check &lt;shape&gt; against its reflection/);
  assert.match(record.innerHTML, /Training by judge/);
  assert.match(record.innerHTML, /Validation by judge/);
  for (const name of ['Claude Haiku', 'Gemini 3.5 Flash-Lite', 'GPT-6 Luna']) {
    assert.equal(record.innerHTML.split(name).length, 3);
  }
  assert.match(record.innerHTML, /Recall 80% → 81%/);
  assert.match(record.innerHTML, /FPR 3% → 3%/);
  assert.match(record.innerHTML, /Recall 60% → 70%/);
  assert.match(record.innerHTML, /2 fixed · 1 newly wrong/);
  assert.doesNotMatch(record.innerHTML, /<shape>|NaN|undefined|Marked targets/);
  items[1].events.click();
  assert.match(record.innerHTML, /Favors real photos/);
  assert.doesNotMatch(record.innerHTML, /Validation by judge/);
  picker.value = '18';
  picker.events.change();
  assert.match(instructions.innerHTML, /draftContrastive/);
  assert.doesNotMatch(record.innerHTML, /draft-rule-text/);
});

test('missing cold-start evidence must never masquerade as verified instructions or a scored rule', async () => {
  for (const bad of [
    d => {d.status = 'running';}, d => {d.n = 100;}, d => {d.run_number = 18;},
    d => {d.prompts.writer = '';}, d => {d.steps[1].writer_prompt_verified = false;},
    d => {d.steps[1].anchors.images++;}, d => {d.steps[0].rows.pop();},
    d => {d.steps[0].screens[0].text = null;}, d => {d.steps[2].screens[0].rows = null;}
  ]) {
    const {picker, instructions} = await load({cold: true, alter(d, file) {
      if (file === 'cold-start.json') bad(d);
    }});
    assert.equal(picker.value, '18');
    assert.doesNotMatch(instructions.innerHTML, /draftCold/);
  }
});

test('the current study owns its instructions even when the legacy archives are offline', async () => {
  const rejectLegacy = (d, file) => {
    if (file !== 'cold-start.json') throw new Error('Archive unavailable');
  };
  const {picker, host, instructions} = await load({cold: true, alter: rejectLegacy});
  assert.equal(picker.value, '19');
  assert.match(instructions.innerHTML, /draftCold/);
  assert.doesNotMatch(host.innerHTML, /Legacy ·/);
  const unavailable = await load({alter: rejectLegacy});
  assert.match(unavailable.host.innerHTML, /unavailable/);
  assert.equal(unavailable.host.dataset.ready, undefined);
});

test('the two 40-image steps open when the larger run is unavailable', async () => {
  const {host, picker, items, steps, instructions, record, pilot} = await load({cold: true, wide: true});
  assert.equal(picker.value, '20');
  assert.match(host.innerHTML, /Run 20 · 2 batches of 40/);
  assert.doesNotMatch(host.innerHTML, /Legacy · Run (19|20)|on 16 images/);
  assert.match(instructions.innerHTML, /Wide &lt;prompt&gt;/);
  assert.equal(steps.querySelectorAll('button').length, 2);
  assert.equal(pilot.hidden, true);
  assert.equal(pilot.run, null);
  assert.match(record.innerHTML, /9 training images with reference labels from a batch of 40/);
  assert.match(record.innerHTML, /Validation by judge/);
  items[1].events.click();
  assert.match(record.innerHTML, /Step 2 · Stopped in training/);
  picker.value = '19';
  picker.events.change();
  assert.match(instructions.innerHTML, /Check &lt;visible&gt;/);
  assert.equal(steps.querySelectorAll('button').length, 5);
  assert.match(record.innerHTML, /from a batch of 16/);
  assert.equal(pilot.hidden, false);
  assert.equal(pilot.run, 19);
  picker.value = '20';
  picker.events.change();
  assert.equal(pilot.run, null);
  assert.equal(pilot.hidden, true);
});

test('an unavailable or malformed 40-image report leaves run 19 and legacy studies intact', async () => {
  for (const invalidate of [
    () => {throw new Error('Missing report');}, d => {d.run_number = 19;}, d => {d.train_batch = 16;},
    d => {d.steps.pop();}, d => {d.steps[1].writer_prompt_verified = false;}, d => {d.steps[1].screens[0].rows.pop();}
  ]) {
    const {picker, host, pilot} = await load({cold: true, wide: true, alter(d, file) {
      if (file === 'cold-wide.json') invalidate(d);
    }});
    assert.equal(picker.value, '19');
    assert.equal(pilot.run, 19);
    assert.doesNotMatch(host.innerHTML, /Run 20/);
    assert.match(host.innerHTML, /Legacy · Run 14/);
  }
});

// The measured reports are generated separately after each development run closes.
test('all available cold starts expose every scored proposal and validation', async () => {
  const wide = existsSync(join(__dirname, '..', 'web', 'cold-wide.json'));
  const {host, picker, instructions, items, record} = await load({published: true});
  const expanded = existsSync(join(__dirname, '..', 'web', 'cold-expanded.json'));
  assert.equal(picker.value, expanded ? '21' : wide ? '20' : '19');
  if (expanded) assert.doesNotMatch(host.innerHTML, /unavailable/);
  for (const file of ['cold-expanded.json','cold-wide.json','cold-start.json'].filter(f => existsSync(join(__dirname,'..','web',f)))) {
    const d = JSON.parse(read(file));
    picker.value = String(d.run_number);
    picker.events.change();
    assert.match(instructions.innerHTML, /draftCold/);
    for (const [i, step] of d.steps.entries()) {
      items[i].events.click();
      assert.equal(record.innerHTML.match(/class="draft-rule-text"/g)?.length || 0, step.screens.length);
      assert.equal(record.innerHTML.includes('Validation by judge'), Boolean(step.validation));
      assert.doesNotMatch(record.innerHTML, /NaN|undefined|dev_golden_|sample_id/);
    }
  }
});


test('the 200-image training report opens ahead of the older runs', async () => {
  const {host, picker, steps} = await load({cold:true,wide:true,expanded:true});
  assert.equal(picker.value, '21');
  assert.equal(steps.querySelectorAll('button').length,5);
  assert.doesNotMatch(host.innerHTML, /unavailable/);
  const broken = await load({cold:true,wide:true,expanded:true,alter(d,file) {
    if (file === 'cold-expanded.json') d.steps.pop();
  }});
  assert.equal(broken.picker.value,'20');
  assert.match(broken.host.innerHTML,/unavailable/);
});

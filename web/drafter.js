// GenAI Prompt lab. Read only the reviewed aggregate studies and static system messages.
(() => {
  'use strict';
  const host = document.getElementById('lab-drafter');
  const button = document.querySelector('#policyMode [data-policy-mode="drafter"]');
  if (!host || !button || window.rushActiveDemo?.()?.id !== 'genai') return;
  button.hidden = false;
  const script = new URL(document.currentScript.src);
  const escape = v => String(v).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const count = v => Number.isSafeInteger(v) && v >= 0;
  const text = v => typeof v === 'string' && !!v.trim();
  const panel = rows => Array.isArray(rows) ? rows.find(row => row?.model === 'panel') : undefined;
  const scored = rows => ['caught', 'false_alarms'].every(key => count(panel(rows)?.[key]) && panel(rows)[key] <= 100);
  const studies = new Map([
    [21, '5 batches of 40'], [20, '2 batches of 40'], [19, '5 batches of 16'],
    [18, 'Labels only'], [17, 'Labels and visual cues'],
    [16, 'Focused batches'], [15, 'Mixed batches'], [14, 'First growth trial']
  ]);

  async function read(name) {
    const url = new URL(name + '.json', script);
    if (script.search) url.search = script.search;
    const response = await fetch(url.href, {mode: 'same-origin'});
    if (!response.ok) throw new Error('Unavailable');
    const data = await response.json();
    const schema = ['cold-wide','cold-expanded'].includes(name) ? 'cold-start' : name;
    if (data?.schema !== `rush.${schema}/1` || data.area !== 'Generative_AI') throw new Error('Wrong report');
    return data;
  }

  const coldStart = number => [19,20,21].includes(number);
  const paired = number => number === 17 || number === 18;
  const judges = new Map([
    ['openai/gpt-6-luna-low', 'GPT-6 Luna (low)'],
    ['google/gemini-3.5-flash-lite', 'Gemini 3.5 Flash-Lite'],
    ['anthropic/claude-haiku-5-5-low', 'Claude Haiku 5.5 (low)']
  ]);
  const rate = v => Number.isFinite(v) && v >= 0 && v <= 1;
  const percent = v => rate(v) ? Number((100 * v).toFixed(1)) + '%' : '—';
  function judgeReadings(rows) {
    return Array.isArray(rows) && [...judges.keys()].every(id => {
      const r = rows.find(item => item?.model === id);
      return r && [r.recall, r.fpr].every(v => v === null || rate(v));
    });
  }

  function validColdStep(s, batchSize) {
    const a = s.anchors;
    return s.writer_prompt_verified === true && a.errors === a.panel_errors + a.minority_errors &&
      a.images === a.errors + a.correct && a.images <= batchSize &&
      [a.correct_votes, a.wrong_votes, a.cues, a.confidence_scores, a.shortened, a.max_tokens].every(count) &&
      a.max_tokens <= 25 && a.correct_votes + a.wrong_votes === a.confidence_scores &&
      a.cues <= a.confidence_scores && s.screens.every(t => t.added && text(t.text)
        && ['positive', 'negative'].includes(t.polarity) && judgeReadings(t.baseline) && judgeReadings(t.rows)) &&
      (s.rows.length ? s.screens.at(-1)?.passed && judgeReadings(s.baseline) && judgeReadings(s.rows)
        && [s.validation?.fixed, s.validation?.lost, s.validation?.rechecked].every(count)
        : !s.validation && !s.screens.some(t => t.passed));
  }

  function judgeBreakdown(record, phase) {
    return `<div class="draft-prompts"><details class="draft-per-judge">
      <summary>${phase} by judge · Current policy → draft</summary>
      ${[...judges].map(([id, name]) => {
        const a = record.baseline.find(row => row.model === id);
        const b = record.rows.find(row => row.model === id);
        const flips = count(b.fixed) && count(b.lost) ? `<br>${b.fixed} fixed · ${b.lost} newly wrong` : '';
        return `<p><b>${name}</b><br>Recall ${percent(a.recall)} → ${percent(b.recall)}
          · FPR ${percent(a.fpr)} → ${percent(b.fpr)}${flips}</p>`;
      }).join('')}
    </details></div>`;
  }

  function coldEvidence(a, batchSize) {
    return `<div class="draft-fit">
      <b>What the drafter received</b>
      <p>${a.images} training images with reference labels from a batch of ${batchSize}. The judges cast ${a.wrong_votes} incorrect and ${a.correct_votes} correct votes.</p>
      <p>${a.confidence_scores} confidence scores · ${a.cues} visual cues · ${a.max_tokens} tokens in the longest cue${a.shortened ? ' · ' + a.shortened + ' shortened' : ''}</p>
    </div>`;
  }

  function validPair(s) {
    const a = s.anchors;
    if (s.contrastive_prompt_verified !== true || !count(s.targets_shown) || !count(s.matched_controls_shown)
        || s.attempts < 1 || s.attempts > 2 || a.errors !== a.panel_errors + a.minority_errors
        || a.errors > 10 || a.correct > 5 || s.matched_controls_shown > a.correct
        || s.targets_shown + s.matched_controls_shown > a.errors + a.correct) return false;
    for (const screen of s.screens) {
      const c = screen.contrasts;
      if (!c || c.targets_shown !== s.targets_shown || c.matched_controls_shown !== s.matched_controls_shown
          || ![c.targets_fixed, c.targets_lost, c.matched_controls_lost].every(count)
          || c.targets_fixed + c.targets_lost > s.targets_shown || c.matched_controls_lost > s.matched_controls_shown
          || c.targets_fixed > screen.fixed || c.targets_lost + c.matched_controls_lost > screen.newly_wrong) return false;
    }
    return s.rows.length
      ? s.screens.at(-1)?.passed && [s.validation?.fixed, s.validation?.lost, s.validation?.rechecked].every(count)
      : !s.validation && !s.screens.some(t => t.passed);
  }

  // A stopped trial can expose its completed prefix only. Missing steps in a
  // finished trial are an incomplete record, never evidence of rejected edits.
  function valid(run, number) {
    const batchSize = number >= 20 ? 40 : 16;
    const stepCount = number === 20 ? 2 : 5;
    if (run?.run_number !== number || run.area !== 'Generative_AI' || run.train_batch !== batchSize
        || !Array.isArray(run.steps) || !text(run.final_version)) return false;
    if (coldStart(number) && (run.status !== 'completed' || run.n !== 200 || !text(run.prompts?.writer)
        || !Array.isArray(run.models) || ![...judges.keys()].every(id => run.models.includes(id))
        || run.judge_prompt !== 'kg-brief-v1' || run.start_nodes !== 1 || run.start_edges !== 0)) return false;
    if (paired(number) && !['completed', 'stopped'].includes(run.status)) return false;
    if (paired(number) && run.status === 'stopped') {
      if (run.planned_steps !== stepCount || run.steps.length >= run.planned_steps
          || run.interrupted?.iteration !== run.steps.length + 1) return false;
    } else if (run.steps.length !== stepCount) return false;
    return run.steps.every((s, i) => {
      const a = s?.anchors;
      return s?.iteration === i + 1 && typeof s.kept === 'boolean' && text(s.reason) &&
        [a?.panel_errors, a?.minority_errors, a?.correct, s.feedback_steps, s.invalid_attempts, s.attempts].every(count) &&
        Array.isArray(s.screens) && s.attempts === s.screens.length + s.invalid_attempts && s.screens.every(t =>
          text(t?.rule) && text(t.node) && count(t.attempt) && count(t.fixed) && count(t.newly_wrong) &&
          typeof t.passed === 'boolean' && typeof t.added === 'boolean') &&
        Array.isArray(s.rows) && (s.rows.length ? scored(s.rows) && scored(s.baseline) : !s.kept) &&
        (!paired(number) || validPair(s)) && (!coldStart(number) || validColdStep(s, batchSize));
    });
  }

  function instructions(prompts, run) {
    const marked = paired(run.run_number), cold = coldStart(run.run_number);
    const title = cold ? 'Learning from scratch' : marked ? 'Marked examples' : 'Original instructions';
    const system = cold ? run.prompts.writer : marked ? prompts.contrastive : prompts.original;
    return `<details id="${cold ? 'draftCold' : marked ? 'draftContrastive' : 'draftOriginal'}">
      <summary>Read the drafter prompt · ${title}</summary>
      <p>${cold
        ? 'The writer starts with a question and no rules. Each draft can add one visual rule with an exception. A rejected rule stays out of the graph.'
        : marked ? 'The instructions ask the writer to compare marked training targets with correct examples. A target comes from a previous run and may already be classified correctly.'
        : 'Runs 14–16 asked for a cue shared by at least three difficult examples. Run 16 grouped two targets per batch without marking the pair. That mismatch could explain why some drafts missed the intended problem.'}</p>
      <p>These are the recorded system instructions. The policy, images, labels, votes and feedback arrived separately. Individual records stay private.</p>
      <pre tabindex="0" aria-label="Recorded system instructions"><code>${escape(system)}</code></pre>
    </details>`;
  }

  function showStudy(run, prompts) {
    const marked = paired(run.run_number);
    const stopped = run.status === 'stopped';
    const cold = coldStart(run.run_number);
    const pilot = host.querySelector('#draftMemorySlot');
    if (pilot) {
      pilot.replaceChildren();
      pilot.hidden = run.run_number !== 19 || !window.rushDrafterMemory;
      if (!pilot.hidden) window.rushDrafterMemory(pilot, run);
    }
    const link = cold || marked ? '#lab-prompt' : run.run_number === 14 ? '#kg-growth' : '#focused-batches';
    const votes = run.run_number === 18 ? 'Labels only' : 'Labels, confidence and brief visual cues';
    host.querySelector('#draftInstructions').innerHTML = run.steps.length ? instructions(prompts, run) : '';
    const steps = run.steps;
    const attempts = steps.reduce((n, s) => n + s.attempts, 0);
    const tested = steps.reduce((n, s) => n + s.screens.length, 0);
    const checked = steps.filter(s => s.rows.length).length;
    const kept = steps.filter(s => s.kept).length;
    const counts = [[attempts, 'Drafts'], [tested, 'Reached training'], [checked, 'Reached validation'], [kept, 'Kept']];
    host.querySelector('#draftSummary').innerHTML = `${stopped
      ? `<p><b>Stopped early by request</b> · ${steps.length} of ${run.planned_steps} steps completed. Counts exclude the interrupted step.</p>` : ''}
      <dl>${counts.map(([n, name]) =>
      `<div><dt>${name}</dt><dd>${n}</dd></div>`).join('')}</dl>
      ${cold ? `<p><b>v0.0</b> began with one question and no rules. ${kept
        ? 'Each kept rule added a node to the graph.'
        : 'No rule passed both training and validation.'}</p>` : ''}
      ${cold || marked ? `<p>Judge feedback · <b>${votes}</b></p>` : ''}
      <p>${stopped ? 'Policy at stop' : 'Final policy'} <b>${escape(run.final_version)}</b> · ${kept ? 'edited' : 'unchanged'} · <a href="${link}">${cold || marked ? 'Compare judge scores' : 'Full study'} →</a></p>`;
    const picker = host.querySelector('#draftSteps');
    picker.style.gridTemplateColumns = steps.length ? `repeat(${steps.length}, minmax(0,1fr))` : '';
    picker.innerHTML = steps.map(s =>
      `<button type="button" data-iteration="${s.iteration}" aria-controls="draftRecord">Step ${s.iteration}</button>`).join('');
    if (!steps.length) {
      host.querySelector('#draftRecord').innerHTML = '<p>No completed steps to inspect.</p>';
      return;
    }
    const select = step => {
      picker.querySelectorAll('button').forEach(el => el.setAttribute('aria-pressed', String(Number(el.dataset.iteration) === step.iteration)));
      host.querySelector('#draftRecord').innerHTML = trace(step, marked, cold, run.train_batch);
    };
    picker.querySelectorAll('button').forEach(el => el.addEventListener('click', () => select(steps[Number(el.dataset.iteration) - 1])));
    select(steps[0]);
  }

  function trace(s, marked, cold, batchSize) {
    const a = s.anchors;
    const before = panel(s.baseline);
    const after = panel(s.rows);
    const outcome = s.kept ? 'Kept' : after ? 'Rejected at validation'
      : s.screens.length ? 'Stopped in training' : 'Stopped before training';
    const history = marked ? 'scored draft' : 'step';
    const result = (cold || marked) && after ? s.validation : null;
    const feedback = s.feedback_steps
      ? `Feedback from ${s.feedback_steps} earlier ${history}${s.feedback_steps === 1 ? '' : 's'}.`
      : s.iteration === 1 ? 'First batch, no earlier feedback.' : 'No earlier feedback included.';
    const marks = marked ? `<p><b>Marked images</b> · ${s.targets_shown} ${s.targets_shown === 1 ? 'target' : 'targets'} · ${s.matched_controls_shown} matched ${s.matched_controls_shown === 1 ? 'control' : 'controls'}.
      Targets were earlier mistakes and could already be correct. The matched controls were correct in this batch.</p>` : '';
    const drafts = s.screens.map(t => `<div class="draft-change">
        <p class="draft-tag">Draft ${t.attempt} · ${t.added ? 'New rule' : 'Edit'} · ${escape(t.node)}</p>
        <p>${escape(t.rule)}</p>
        ${cold ? `<p class="draft-rule-text"><b>Exact wording · Favors ${t.polarity === 'positive' ? 'AI-generated images' : 'real photos'}</b><br>${escape(t.text)}</p>` : ''}
        <p class="draft-training">Training · ${t.fixed} fixed · ${t.newly_wrong} new ${t.newly_wrong === 1 ? 'error' : 'errors'} · ${t.passed ? 'passed' : 'stopped'}</p>
        ${cold ? judgeBreakdown(t, 'Training') : ''}
        ${marked ? `<p>Marked targets · ${t.contrasts.targets_fixed} fixed · ${t.contrasts.targets_lost} newly wrong<br>
          Matched controls · ${t.contrasts.matched_controls_lost} newly wrong</p>` : ''}
      </div>`).join('');
    return `<div class="draft-result">
        <h4>Step ${s.iteration} · ${outcome}</h4>
        <p>${escape(s.reason)}</p>
        ${after ? `<div class="draft-rates"><span>Recall <b>${before.caught}% → ${after.caught}%</b></span>
          <span>False positive rate <b>${before.false_alarms}% → ${after.false_alarms}%</b></span></div>
          ${result ? `<p>${result.fixed} fixed · ${result.lost} newly wrong · ${result.rechecked} rechecked</p>` : ''}
          <p>Development validation${result?.rechecked === 0 ? '' : ' after rechecks'} · 100 AI images and 100 real photos</p>
          ${cold ? judgeBreakdown(s, 'Validation') : ''}` :
          '<p>The judges did not test this change on validation images.</p>'}
      </div>
      <h4>${s.topic ? `Training focus · ${escape(s.topic)}` : 'Training examples'}</h4>
      <p>Images and text · ${a.panel_errors} majority ${a.panel_errors === 1 ? 'error' : 'errors'} ·
        ${a.minority_errors} other ${a.minority_errors === 1 ? 'disagreement' : 'disagreements'} ·
        ${a.correct} correct ${a.correct === 1 ? 'example' : 'examples'}</p>
      ${cold ? coldEvidence(a, batchSize) : marks}
      ${s.writer_excluded?.length ? '<p>Luna gave nearly identical answers across the batch. Its votes counted in scoring but were left out of example selection.</p>' : ''}
      <p>${feedback} ${!marked && s.topic ? 'The drafter did not see the topic or the pair marked.' : ''}</p>
      <h4>Proposed rules${cold ? '' : ' <small>Summaries</small>'}</h4>
      ${s.invalid_attempts ? `<p>${s.invalid_attempts} ${s.invalid_attempts === 1 ? 'draft' : 'drafts'} failed the format checks before scoring.</p>` : ''}
      ${drafts}
      ${s.rule_fit ? `<div class="draft-fit"><b>Did the final draft address the focus?</b><p>${escape(s.rule_fit)}</p><small>Assessment by the study team</small></div>` : ''}`;
  }

  function render(prompts, runs) {
    host.innerHTML = `<div class="draft-wrap">
      <div class="draft-intro"><div><p class="ui-kicker">GenAI · Knowledge graph</p>
        <h3 id="draftTitle">What the drafter tried</h3></div>
        <label>Recorded study<select id="draftStudy">${runs.map(({run_number: n}) =>
          `<option value="${n}">${coldStart(n) ? '' : 'Legacy · '}Run ${n} · ${studies.get(n)}</option>`).join('')}</select></label>
      </div>
      <p>GPT-6.3 Astra (medium) proposed one rule at a time. Metrics alone decided whether to keep it. No reviewer model voted.</p>
      ${runs.length < studies.size ? '<p role="status">Some trials are unavailable. Only verified records are listed.</p>' : ''}
      <div id="draftSummary" role="status"></div>
      <div class="draft-prompts">
        <div id="draftInstructions"></div>
        <details><summary>How the checks worked</summary>
          <p>Each draft had to follow the policy format, then correct more training decisions than it broke across the full batch. The drafter saw a selection of those images. In runs 17–18, a draft could pass without fixing a marked target. The drafter could try twice per step.</p>
          <p>On 200 development images, recall had to rise or the false positive rate had to fall. The other rate could worsen by up to three percentage points. The gate also checked the original policy and required a paired sign test at p ≤ 0.10.</p>
          <p>Judges reread changed cases twice under both policies. The starting score can shift after those rechecks. The protected benchmark stayed closed.</p>
        </details>
      </div>
      <div id="draftSteps" role="group" aria-label="Training iteration"></div>
      <div id="draftRecord" aria-live="polite"></div>
      <div id="draftMemorySlot" hidden></div>
    </div>`;
    const picker = host.querySelector('#draftStudy');
    const select = () => showStudy(runs.find(r => r.run_number === Number(picker.value)), prompts);
    picker.addEventListener('change', select);
    picker.value = String(runs[0].run_number);
    select();
    host.dataset.ready = 'true';
  }

  async function show() {
    if (host.dataset.ready) return;
    host.dataset.ready = 'loading';
    host.innerHTML = '<p role="status">Loading the drafter instructions and training results…</p>';
    try {
      // One unavailable archive must not hide the current study or its own instructions.
      const [prompts, growth, batches, brief, cold, wide, expanded] = await Promise.all(
        ['drafter', 'kg-growth', 'focused-batches', 'brief-study', 'cold-start', 'cold-wide', 'cold-expanded'].map(name => read(name).catch(() => null))
      );
      const arms = Array.isArray(batches?.arms) ? batches.arms : [];
      const runs = [];
      if (valid(expanded, 21)) runs.push(expanded);
      if (valid(wide, 20)) runs.push(wide);
      if (valid(cold, 19)) runs.push(cold);
      if (brief?.n === 200 && text(prompts?.contrastive)) {
        if (valid(brief.labels_growth, 18)) runs.push(brief.labels_growth);
        if (valid(brief.growth, 17)) runs.push(brief.growth);
      }
      if (text(prompts?.original)) {
        const legacy = [arms.find(r => r?.kind === 'focused'), arms.find(r => r?.kind === 'mixed'), growth];
        runs.push(...legacy.filter((r, i) => valid(r, 16 - i)));
      }
      if (!runs.length) throw new Error('No complete records');
      render(prompts, runs);
    } catch {
      delete host.dataset.ready;
      host.innerHTML = '<p role="alert">The drafter records are unavailable. Reopen this tab to try again.</p>';
    }
  }
  window.rushDrafter = {show};
})();

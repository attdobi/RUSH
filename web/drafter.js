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
  const panel = rows => rows?.find(row => row.model === 'panel');
  const scored = rows => ['caught', 'false_alarms'].every(key => count(panel(rows)?.[key]) && panel(rows)[key] <= 100);
  const studies = [
    [16, 'Focused batches'], [15, 'Mixed batches'], [14, 'First growth trial']
  ];

  async function read(name, schema) {
    const url = new URL(name + '.json', script);
    if (script.search) url.search = script.search;
    const response = await fetch(url.href, {mode: 'same-origin'});
    if (!response.ok) throw new Error('Unavailable');
    const data = await response.json();
    if (data?.schema !== schema || data.area !== 'Generative_AI') throw new Error('Wrong report');
    return data;
  }

  // These recordings share the same writer settings and a balanced validation set.
  // Keep the scope fixed even if a different study is published later.
  function valid(run, index) {
    return run?.run_number === studies[index][0] && run.area === 'Generative_AI' &&
      run.train_batch === 16 && run.steps?.length === 5 && text(run.final_version) &&
      run.steps.every((s, i) => {
        const a = s.anchors;
        return s.iteration === i + 1 && typeof s.kept === 'boolean' && text(s.reason) &&
          [a?.panel_errors, a?.minority_errors, a?.correct, s.feedback_steps, s.invalid_attempts, s.attempts].every(count) &&
          s.attempts === s.screens.length + s.invalid_attempts && s.screens.every(t =>
            text(t.rule) && text(t.node) && count(t.attempt) && count(t.fixed) && count(t.newly_wrong) &&
            typeof t.passed === 'boolean' && typeof t.added === 'boolean') &&
          Array.isArray(s.rows) && (s.rows.length ? scored(s.rows) && scored(s.baseline) : !s.kept);
      });
  }

  function showStudy(run) {
    const steps = run.steps;
    const attempts = steps.reduce((n, s) => n + s.attempts, 0);
    const tested = steps.reduce((n, s) => n + s.screens.length, 0);
    const checked = steps.filter(s => s.rows.length).length;
    const kept = steps.filter(s => s.kept).length;
    const counts = [[attempts, 'Drafts'], [tested, 'Reached training'], [checked, 'Reached validation'], [kept, 'Kept']];
    host.querySelector('#draftSummary').innerHTML = `<dl>${counts.map(([n, name]) =>
      `<div><dt>${name}</dt><dd>${n}</dd></div>`).join('')}</dl>
      <p>Final policy <b>${escape(run.final_version)}</b> · ${kept ? 'edited' : 'unchanged'} · <a href="${run.run_number === 14 ? '#kg-growth' : '#focused-batches'}">Full study →</a></p>`;
    const picker = host.querySelector('#draftSteps');
    picker.innerHTML = steps.map(s =>
      `<button type="button" data-iteration="${s.iteration}" aria-controls="draftRecord">Step ${s.iteration}</button>`).join('');
    const select = step => {
      picker.querySelectorAll('button').forEach(el => el.setAttribute('aria-pressed', String(Number(el.dataset.iteration) === step.iteration)));
      host.querySelector('#draftRecord').innerHTML = trace(step);
    };
    picker.querySelectorAll('button').forEach(el => el.addEventListener('click', () => select(steps[Number(el.dataset.iteration) - 1])));
    select(steps[0]);
  }

  function trace(s) {
    const a = s.anchors;
    const before = panel(s.baseline);
    const after = panel(s.rows);
    const outcome = s.kept ? 'Kept' : after ? 'Rejected at validation' : 'Stopped in training';
    const drafts = s.screens.map(t => `<div class="draft-change">
        <p class="draft-tag">Draft ${t.attempt} · ${t.added ? 'New rule' : 'Edit'} · ${escape(t.node)}</p>
        <p>${escape(t.rule)}</p>
        <p class="draft-training">Training · ${t.fixed} fixed · ${t.newly_wrong} new ${t.newly_wrong === 1 ? 'error' : 'errors'} · ${t.passed ? 'passed' : 'stopped'}</p>
      </div>`).join('');
    return `<div class="draft-result">
        <h4>Step ${s.iteration} · ${outcome}</h4>
        <p>${escape(s.reason)}</p>
        ${after ? `<div class="draft-rates"><span>Recall <b>${before.caught}% → ${after.caught}%</b></span>
          <span>False positives <b>${before.false_alarms}% → ${after.false_alarms}%</b></span></div>
          <p>Development validation after rechecks · 100 AI images and 100 real photos</p>` :
          '<p>The judges did not test this change on validation images.</p>'}
      </div>
      <h4>${s.topic ? `Training focus · ${escape(s.topic)}` : 'Training examples'}</h4>
      <p>The drafter saw ${a.panel_errors} majority errors, ${a.minority_errors} disagreements and ${a.correct} correct examples with images and text.</p>
      ${s.writer_excluded?.length ? '<p>Luna gave nearly identical answers across the batch. Its votes counted in scoring but were left out of example selection.</p>' : ''}
      <p>${s.feedback_steps ? `Feedback from ${s.feedback_steps} earlier ${s.feedback_steps === 1 ? 'step' : 'steps'}.` : 'First batch, no earlier feedback.'}
        ${s.topic ? 'The drafter did not see the topic or the pair marked.' : ''}</p>
      <h4>Proposed rules <small>Summaries</small></h4>
      ${s.invalid_attempts ? `<p>${s.invalid_attempts} draft failed the format checks before scoring.</p>` : ''}
      ${drafts}
      ${s.rule_fit ? `<div class="draft-fit"><b>Did the final draft address the focus?</b><p>${escape(s.rule_fit)}</p><small>Assessment by the study team</small></div>` : ''}`;
  }

  function render(prompts, runs) {
    host.innerHTML = `<div class="draft-wrap">
      <div class="draft-intro"><div><p class="ui-kicker">GenAI · Knowledge graph</p>
        <h3 id="draftTitle">What the drafter tried</h3></div>
        <label>Recorded study<select id="draftStudy">${studies.map(([n, name]) =>
          `<option value="${n}">Run ${n} · ${name}</option>`).join('')}</select></label>
      </div>
      <p>GPT-6.3 Astra (medium) proposed one rule at a time. Metrics alone decided whether to keep it. No reviewer model voted.</p>
      <div id="draftSummary" role="status"></div>
      <div class="draft-prompts">
        <details id="draftOriginal"><summary>Read the drafter prompt</summary>
          <p>Runs 14–16 asked for a cue shared by at least three difficult examples. Run 16 grouped two targets per batch without marking the pair. That mismatch could explain why some drafts missed the intended problem.</p>
          <p>These are the exact system instructions. The policy, images, labels, votes and feedback arrived separately. Individual records stay private.</p>
          <pre tabindex="0" aria-label="Recorded system instructions"><code>${escape(prompts.original)}</code></pre>
        </details>
        <details id="draftPreview"><summary>Preview the revised prompt</summary>
          <p>The revised instructions allow a pair to suggest a rule. The drafter receives marked targets and must compare them with the closest correct example. The three recorded runs used the original instructions.</p>
          <pre tabindex="0" aria-label="Proposed system instructions"><code>${escape(prompts.contrastive)}</code></pre>
        </details>
        <details><summary>How the checks worked</summary>
          <p>Each draft had to follow the policy format, then correct more training decisions than it broke on 16 images. The drafter could try twice per step.</p>
          <p>On 200 development images, recall had to rise or the false positive rate had to fall. The other rate could worsen by up to three percentage points. The gate also checked the original policy and required a paired sign test at p ≤ 0.10.</p>
          <p>Judges reread changed cases twice under both policies. The starting score can shift after those rechecks. The protected benchmark stayed closed.</p>
        </details>
      </div>
      <div id="draftSteps" role="group" aria-label="Training iteration"></div>
      <div id="draftRecord" aria-live="polite"></div>
    </div>`;
    const picker = host.querySelector('#draftStudy');
    const select = () => showStudy(runs.find(r => r.run_number === Number(picker.value)));
    picker.addEventListener('change', select);
    picker.value = String(studies[0][0]);
    select();
    host.dataset.ready = 'true';
  }

  async function show() {
    if (host.dataset.ready) return;
    host.dataset.ready = 'loading';
    host.innerHTML = '<p role="status">Loading the drafter instructions and training results…</p>';
    try {
      const [prompts, growth, batches] = await Promise.all([
        read('drafter', 'rush.drafter/1'), read('kg-growth', 'rush.kg-growth/1'), read('focused-batches', 'rush.focused-batches/1')
      ]);
      const runs = [batches.arms.find(r => r.kind === 'focused'), batches.arms.find(r => r.kind === 'mixed'), growth];
      if (!runs.every(valid) || !text(prompts.original) || !text(prompts.contrastive)) throw new Error('Incomplete reports');
      render(prompts, runs);
    } catch {
      delete host.dataset.ready;
      host.innerHTML = '<p role="alert">The drafter records are unavailable. Reopen this tab to try again.</p>';
    }
  }
  window.rushDrafter = {show};
})();

// Render aggregate development results only. Each step compares the same text three ways.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai' || document.getElementById('anchor-study')) return;
  const anchor = document.getElementById('repeatability');
  if (!anchor) return;
  const script = new URL(document.currentScript.src);
  const report = new URL('anchor-study.json', script);
  const build = script.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const host = document.createElement('section');
  host.id = 'anchor-study';
  host.setAttribute('aria-labelledby', 'anchor-study-title');
  anchor.after(host);

  const esc = s => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const labels = {text: 'Text only', focused: 'Focused images', all: 'All selected images'};
  const keys = Object.keys(labels);
  const amount = n => Number.isFinite(n) && n >= 0;
  const count = n => Number.isSafeInteger(n) && n >= 0;
  const usd = n => '$' + n.toFixed(4);
  const pct = n => Number(n.toFixed(2)) + '%';
  const scored = a => [a.caught, a.false_alarms].every(n => amount(n) && n <= 100);
  const unscored = a => a.caught === null && a.false_alarms === null;
  const complete = row => row.arms.every(a => a.valid && scored(a));
  const ordered = arms => keys.map(key => arms.find(a => a.key === key));

  function validate(d) {
    const trio = (arms, valid) => Array.isArray(arms) && arms.length === keys.length && ordered(arms).every(a => a && valid(a));
    const draft = a => typeof a.valid === 'boolean' && (unscored(a) || (a.valid && scored(a)))
      && [a.images, a.majority_errors, a.correct].every(count) && amount(a.cost_usd)
      && Array.isArray(a.issues) && a.issues.every(s => typeof s === 'string');
    const mean = a => count(a.valid) && a.total === d.rows.length
      && a.valid === d.rows.filter(r => r.arms.some(x => x.key === a.key && x.valid)).length
      && amount(a.images_mean) && amount(a.cost_mean) && (d.matched ? scored(a) : unscored(a));
    if (d.schema !== 'rush.anchor-study/1' || d.area !== 'Generative_AI' || !amount(d.cost_usd)
        || typeof d.summary !== 'string' || typeof d.detail !== 'string'
        || !Array.isArray(d.rows) || !d.rows.length
        || !d.rows.every(r => count(r.run) && count(r.step) && trio(r.arms, draft))
        || d.matched !== d.rows.filter(complete).length || !trio(d.arms, mean)
        || !Array.isArray(d.passes) || !d.passes.every(p => typeof p.id === 'string' && typeof p.role === 'string'
          && amount(p.cost_usd) && count(p.completed))) throw new Error('Incomplete anchor study');
  }

  function chart(a, ceiling) {
    const bar = (name, value, max, tone) => `<div class="as-rate">
      <span>${name}</span><strong>${pct(value)}</strong>
      <span class="as-track" aria-hidden="true"><i class="${tone}" style="width:${100 * value / max}%"></i></span>
    </div>`;
    return `<article class="as-arm">
      <h4>${labels[a.key]}</h4>
      <div>${Number(a.images_mean.toFixed(1))} images · ${usd(a.cost_mean)}</div>
      <div>${a.valid} of ${a.total} passed structure checks</div>
      ${scored(a) ? bar('Recall', a.caught, 100, 'as-recall') + bar('False positive rate', a.false_alarms, ceiling, 'as-fpr') : ''}
    </article>`;
  }

  function draft(a) {
    const status = !a.valid ? 'Failed structure checks' : scored(a)
      ? `${pct(a.caught)} recall · ${pct(a.false_alarms)} false positives` : 'Passed structure checks · No score recorded';
    return `<div class="as-draft">
      <h4>${labels[a.key]} · ${usd(a.cost_usd)}</h4>
      ${a.images ? `<div>${a.images} images · ${a.majority_errors} majority errors · ${a.correct} marked correct</div>` : ''}
      <div>${status}</div>
      ${a.issues.length ? `<p class="as-issue">${a.issues.map(s => esc(s.replaceAll('_', ' '))).join(' · ')}</p>` : ''}
    </div>`;
  }

  function step(r) {
    const verdict = complete(r) ? 'Included in rate averages' : 'Excluded from rate averages';
    return `<details class="as-step">
      <summary>Run ${r.run} · Step ${r.step} · ${verdict}</summary>
      <div class="as-grid">${ordered(r.arms).map(draft).join('')}</div>
    </details>`;
  }

  function render(d) {
    validate(d);
    const arms = ordered(d.arms);
    // Same zero-based scale for all three false positive rates. Label the upper limit explicitly.
    const peak = Math.max(...arms.map(a => a.false_alarms));
    const ceiling = [1, 2, 5, 10, 20, 50, 100].find(n => n >= peak);
    const rates = d.matched ? `Rate averages cover ${d.matched} of ${d.rows.length} steps with all three drafts scored.
      Higher recall is better (0–100%). Lower false positive rate is better (0–${ceiling}%).`
      : 'No step has scores for all three drafts yet. Rate averages are unavailable.';
    host.innerHTML = `<div class="as-meta">GenAI · Development validation
      <a href="${esc(report.href)}" download>Download results (JSON)</a></div>
      <h3 id="anchor-study-title">Can the drafter use fewer images?</h3>
      <p class="as-lead">${esc(d.summary)}</p>
      <p>${rates} Image counts and estimated costs are per draft without caching.</p>
      <div class="as-grid">${arms.map(a => chart(a, ceiling)).join('')}</div>
      ${d.controls?.length === 2 && d.controls.every(scored) ? `<p><b>Unchanged starting policy.</b>
        The same judges caught ${d.controls[0].caught} and ${d.controls[1].caught} of 100 AI images.
        False alarms were ${d.controls[0].false_alarms} and ${d.controls[1].false_alarms} per 100 real photos.</p>` : ''}
      <details class="as-method"><summary>How we compared the drafts</summary>
        <p>All three drafts used the same text. The focused selection prioritized cases where most judges got the image wrong.
          It also included correctly classified examples of both real and AI images. The full selection added the remaining examples chosen for that step.</p>
        <p>Only drafts that passed structure checks went to the judges. A step enters the rate averages only when all three drafts have scores.</p>
        <p>${esc(d.detail)}</p>
        ${arms.every(a => amount(a.recorded_mean)) ? `<p>Recorded writer cost per draft, including cache reads and writes. ${arms.map(a => labels[a.key] + ' ' + usd(a.recorded_mean)).join(' · ')}</p>` : ''}
        <p>Step costs use recorded token usage, including any cache discounts. The estimates above use ordinary rates to compare new drafts.</p>
      </details>
      ${d.rows.map(step).join('')}
      ${d.body_check ? `<p><b>Separate format check.</b> With RUSH preserving the node header, ${d.body_check.valid} of ${d.body_check.total} fresh four-image drafts passed structure checks. These drafts were never scored for decision quality.</p>` : ''}
      <details class="as-records"><summary>Run IDs and total cost · ${usd(d.cost_usd)}</summary>
        <p>The total includes writing the drafts and judging them. Each pass below shows its own judging cost.</p>
        ${d.body_check ? `<p>Writing · ${usd(d.writer_usd)}. Judging and controls · ${usd(d.judges_usd)}. Separate format check · ${usd(d.body_check.cost_usd)}.</p>` : ''}
        <ul>${d.passes.map(p => `<li>${esc(p.role)} · ${usd(p.cost_usd)}<br>
          ${p.completed} votes · <code>${esc(p.id)}</code></li>`).join('')}</ul>
      </details>`;
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error('Missing GenAI report');
    return response.json();
  }).then(render).catch(() => {
    host.innerHTML = '<h3 id="anchor-study-title">Drafter image selection</h3><p>The GenAI results are unavailable.</p>';
  });
})();

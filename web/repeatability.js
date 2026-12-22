// GenAI development data. All inputs are public aggregates, never individual votes.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai' || document.getElementById('repeatability')) return;
  const anchor = document.getElementById('kg-schedules');
  if (!anchor) return;

  const script = new URL(document.currentScript.src);
  const report = new URL('repeatability.json', script);
  const build = script.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const host = document.createElement('section');
  host.id = 'repeatability';
  host.setAttribute('aria-labelledby', 'repeatability-title');
  anchor.after(host);

  const esc = s => typeof s === 'string' ? s.replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;') : '';
  const count = (n, max = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(n) && n >= 0 && n <= max;
  const cost = n => Number.isFinite(n) && n >= 0;
  const usd = n => '$' + n.toFixed(4);
  const score = r => count(r?.caught, 100) && count(r?.false_alarms, 100);
  const readings = [
    ['initial', 'First pass'], ['regrouped', 'Regrouped'],
    ['preserved', 'Original groups'], ['full', 'All 200']
  ];
  const formats = [['text', 'Text only'], ['visual', 'Text + images']];

  function validate(data) {
    const pair = r => score(r?.before) && score(r?.after)
      && count(r.fixed, 200) && count(r.newly_wrong, 200 - r.fixed);
    const draft = r => score(r) && cost(r.cost_usd) && cost(r.uncached_usd)
      && cost(r.new_draft_usd) && count(r.input_tokens) && count(r.output_tokens) && count(r.cached_tokens, r.input_tokens);
    const expected = ['12-1', '12-2', '12-3', '12-4', '13-1', '13-2'];
    const complete = data.schema === 'rush.repeatability/1' && data.area === 'Generative_AI'
      && data.control?.changed?.length === 3 && data.control.changed.every(n => count(n, 200))
      && data.rechecks?.length === 2 && [2, 3].every(k => data.rechecks.some(r => r.step === k
        && count(r.groups, 20) && readings.every(([key]) => pair(r[key]))))
      && data.original?.n === expected.length && cost(data.original.cost_usd) && count(data.original.images)
      && data.drafts?.length === expected.length
      && expected.every(key => data.drafts.some(d => count(d.run) && count(d.step)
        && d.run + '-' + d.step === key && count(d.images) && count(d.errors)
        && count(d.correct) && d.images === d.errors + d.correct && draft(d.text) && draft(d.visual)))
      && cost(data.cost_usd) && data.passes?.length
      && data.passes.every(p => typeof p.id === 'string' && typeof p.role === 'string' && cost(p.cost_usd));
    if (!complete) throw new Error('Incomplete GenAI results');
  }

  // Keep a common scale across both steps and both columns. Numbers remain readable without color.
  function bar(value, max, tone) {
    return `<td><span class="rp-bar rp-${tone}">
      <span aria-hidden="true"><i style="width:${100 * value / max}%"></i></span>
      <b>${value}</b></span></td>`;
  }

  function stepPanel(record, max) {
    const counts = readings.map(([key, name]) => `<tr><th scope="row">${name}</th>
      ${bar(record[key].fixed, max, 'fixed')}${bar(record[key].newly_wrong, max, 'errors')}</tr>`);
    const rates = readings.map(([key, name]) => {
      const {before, after} = record[key];
      return `<tr><th scope="row">${name}</th>
        <td>${before.caught} → ${after.caught}</td><td>${before.false_alarms} → ${after.false_alarms}</td></tr>`;
    });
    const rule = record.step === 2 ? 'Physical continuity' : 'Stylized images and renders';
    return `<article class="rp-step">
      <h4>Step ${record.step} · ${rule}</h4>
      <table aria-label="Step ${record.step} · Changes in majority decisions">
        <thead><tr><th scope="col">Reading</th><th scope="col">Fixed</th><th scope="col">New errors</th></tr></thead>
        <tbody>${counts.join('')}</tbody>
      </table>
      <details><summary>Recall and false positive rate</summary>
        <p>Current policy → proposed edit. AI caught per 100 generated images gives recall. False alarms per 100 real photos give the false positive rate.</p>
        <table aria-label="Step ${record.step} · Current policy to proposed edit, per 100">
          <thead><tr><th scope="col">Reading</th><th scope="col">AI caught</th><th scope="col">False alarms</th></tr></thead>
          <tbody>${rates.join('')}</tbody>
        </table>
        <p>The changed cases came from ${record.groups} of the 20 original groups.</p>
        ${cost(record.preserved_subset_usd) ? `<p>Rechecking the original groups would cost about ${usd(record.preserved_subset_usd)}, based on those groups’ share of the full passes. Regrouping cost ${usd(record.regrouped_usd)}.</p>` : ''}
      </details>
    </article>`;
  }

  function checks(data) {
    const steps = [...data.rechecks].sort((a, b) => a.step - b.step);
    const max = Math.max(1, ...steps.flatMap(step => readings.flatMap(([key]) =>
      [step[key].fixed, step[key].newly_wrong])));
    const changed = data.control.changed;
    const low = Math.min(...changed), high = Math.max(...changed);
    return `<section class="rp-checks">
      <h3 id="repeatability-title">Do the edits still help in the original groups of ten?</h3>
      ${data.takeaway ? `<p class="rp-lead">${esc(data.takeaway)}</p>` : ''}
      <p><b>Without any edits</b>, the majority decision changed on
        <b>${low === high ? low : low + '–' + high} of 200 images</b> between readings.</p>
      <details class="rp-method"><summary>How we rechecked run 12</summary>
        <p>Three judges read the same 100 AI images and 100 real photos. Three readings of the unchanged policy gave
          ${changed[0]}, ${changed[1]} and ${changed[2]} disagreements across the three pairs of readings.</p>
        <ul>
          <li><b>First pass.</b> Compare the current policy with the proposed edit on all 200 images.</li>
          <li><b>Regrouped.</b> Put the cases that changed together for rechecking.</li>
          <li><b>Original groups.</b> Keep the same ten images in each call. Update only the cases that changed on the first pass.</li>
          <li><b>All 200.</b> Update every case using the original groups.</li>
        </ul>
        <p>Each recheck uses two more readings of each policy. We take the majority of each judge’s readings, then the majority across judges. The benchmark stayed closed.</p>
      </details>
      <div class="rp-grid">${steps.map(step => stepPanel(step, max)).join('')}</div>
    </section>`;
  }

  function draftTable(drafts) {
    const mean = (mode, key) => drafts.reduce((total, d) => total + d[mode][key], 0) / drafts.length;
    const row = (label, key, format) => `<tr><th scope="row">${label}</th>
      ${formats.map(([mode]) => `<td>${format(mean(mode, key))}</td>`).join('')}</tr>`;
    const scoreFormat = n => drafts.length === 1 ? n : n.toFixed(1);
    return `<table aria-label="${drafts.length === 1 ? 'Draft pair' : 'Average per draft'}">
      <thead><tr><th scope="col">${drafts.length === 1 ? 'Measure' : 'Average'}</th>
        ${formats.map(([, label]) => `<th scope="col">${label}</th>`).join('')}</tr></thead>
      <tbody>
        ${row('New inputs, no cache', 'uncached_usd', usd)}
        ${row('New draft, shared text', 'new_draft_usd', usd)}
        ${row('Replay, with caching', 'cost_usd', usd)}
        ${row('AI caught / 100', 'caught', scoreFormat)}
        ${row('False alarms / 100', 'false_alarms', scoreFormat)}
        ${drafts.length === 1 ? row('Input tokens', 'input_tokens', n => n.toLocaleString('en-US'))
          + row('Cached input tokens', 'cached_tokens', n => n.toLocaleString('en-US'))
          + (formats.every(([mode]) => count(drafts[0][mode].written_tokens))
            ? row('Tokens written to cache', 'written_tokens', n => n.toLocaleString('en-US')) : '')
          + row('Output tokens', 'output_tokens', n => n.toLocaleString('en-US')) : ''}
      </tbody>
    </table>`;
  }

  function readers(drafts) {
    const labels = {
      'openai/gpt-6-luna-low': 'GPT-6 Luna (low)',
      'google/gemini-3.1-flash-lite': 'Gemini 3.1 Flash-Lite',
      'anthropic/claude-haiku-5-5-low': 'Claude Haiku 5.5 (low)'
    };
    if (!drafts.every(d => formats.every(([mode]) => Object.keys(labels).every(id =>
      score(d[mode].judges?.find(j => j.model === id)))))) return '';
    const rate = (id, field) => formats.map(([mode]) => (drafts.reduce((sum, d) =>
      sum + d[mode].judges.find(j => j.model === id)[field], 0) / drafts.length).toFixed(1) + '%').join(' → ');
    return `<details><summary>How each judge responded</summary>
      <p>Text only → text with images, averaged across the same six pairs. Judges always saw the validation images. They read the policy produced by each draft.</p>
      <table aria-label="Mean rates for each judge"><thead><tr><th scope="col">Judge</th>
      <th scope="col">Recall</th><th scope="col">False positives</th></tr></thead><tbody>
      ${Object.entries(labels).map(([id, name]) => `<tr><th scope="row">${name}</th>
      <td>${rate(id, 'caught')}</td><td>${rate(id, 'false_alarms')}</td></tr>`).join('')}
      </tbody></table></details>`;
  }

  function writer(data) {
    const drafts = [...data.drafts].sort((a, b) => a.run - b.run || a.step - b.step);
    const {original} = data;
    const difference = drafts.reduce((sum, d) => sum + d.visual.uncached_usd - d.text.uncached_usd, 0) / drafts.length;
    return `<section class="rp-writer">
      <h3>Is it worth showing the writer the images?</h3>
      ${data.draft_summary ? `<p class="rp-lead">${esc(data.draft_summary)}</p>` : ''}
      ${data.caution ? `<p><b>Interpret with care.</b> ${esc(data.caution)}</p>` : ''}
      <p>In runs 12 and 13, GPT-6.3 Astra (medium) received ${original.images} images across six drafts.
        The writer cost an estimated <b>${usd(original.cost_usd)} total</b>, or <b>${usd(original.cost_usd / original.n)} per draft</b>.</p>
      ${drafts.every(d => count(d.majority_errors) && count(d.training_errors)) ? `<p>Across ${original.distinct_images} distinct training images, the writer saw
        ${drafts.reduce((s,d) => s + d.errors, 0)} challenging examples, including ${drafts.reduce((s,d) => s + d.majority_errors, 0)} majority errors, and
        ${drafts.reduce((s,d) => s + d.correct, 0)} explicitly marked correct examples. Some appeared twice.</p>` : ''}
      <p>We replayed each draft with the same labels, judge explanations and feedback. One version also showed the writer the matching images.</p>
      <div class="rp-grid">
        <div class="rp-box">
          <h4>Estimated writer cost and results per draft</h4>
          ${draftTable(drafts)}
          <p><b>Without caching</b>, ${Math.abs(difference) < .00005 ? 'average writer costs would be within $0.0001.'
            : `drafts with images would cost ${usd(Math.abs(difference))} ${difference > 0 ? 'more' : 'less'} per draft on average.`}
            This includes differences in answer length. Replays can reuse earlier requests with the same images.</p>
          <details class="rp-pricing"><summary>How we priced the drafts</summary>
            <p><b>New inputs, no cache.</b> We priced the recorded input and output tokens at ordinary rates, with no cache discounts or fees.</p>
            <p><b>New draft, shared text.</b> We estimated the cost if each call reused 1,887 tokens of shared instructions.
              We priced three input tokens at the ordinary rate and the rest of the new input at the cache write rate.</p>
            <p><b>Replay, with caching.</b> We used recorded usage, including cache writes. The provider could reuse earlier requests
              with the same images, making replays cheaper than fresh drafts.</p>
          </details>
        </div>
        <div class="rp-box">
          <h4>Compare individual drafts</h4>
          ${readers(drafts)}
          ${drafts.map(d => `<details class="rp-pair"><summary>Run ${d.run} · Step ${d.step} · ${d.images} images</summary>
            <p>${d.errors} challenging examples and ${d.correct} correct examples.</p>
            ${count(d.training_errors) ? `<p>The writer saw ${d.majority_errors} of ${d.training_errors} training cases where the majority was wrong.</p>` : ''}
            ${draftTable([d])}
          </details>`).join('')}
        </div>
      </div>
      <p>Each complete pass covered the same 200 validation images once per draft. This comparison skipped the training check and kept no edits. Six pairs cannot establish a repeatable gain.</p>
    </section>`;
  }

  function render(data) {
    validate(data);
    host.innerHTML = `<div class="rp-meta">GenAI · Development validation
      <a href="${esc(report.href)}" download>Download results (JSON)</a></div>
      ${checks(data)}
      ${writer(data)}
      <details class="rp-records"><summary>Run IDs and estimated cost · ${usd(data.cost_usd)}</summary>
        ${cost(data.writer_usd) && cost(data.judges_usd) ? `<p>12 new drafts · ${usd(data.writer_usd)}. Judging, including incomplete attempts · ${usd(data.judges_usd)}.</p>` : ''}
        ${(data.excluded || []).map(p => `<p>Excluded and repeated in full · ${esc(p.role)} · ${p.completed} of 600 votes · ${usd(p.cost_usd)}<br><code>${esc(p.id)}</code></p>`).join('')}
        <ul>${data.passes.map(p => `<li>${esc(p.role)} · ${usd(p.cost_usd)}<br><code>${esc(p.id)}</code></li>`).join('')}</ul>
      </details>`;
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error('Missing GenAI report');
    return response.json();
  }).then(render).catch(() => {
    host.innerHTML = '<h3 id="repeatability-title">Rechecks and writer costs</h3><p>The GenAI results are unavailable.</p>';
  });
})();

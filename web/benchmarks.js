// Benchmarks tab: the archive of early runs that scored a benchmark. One row per run, with the
// panel's macro F1 under the starting and the final policy on that run's own benchmark images.
// The image set changed between runs, so a row compares with itself only. The studies on the
// Findings page came later, report recall and FPR on validation, and are not listed here.
// Data: GET /api/experiments. Dry runs are excluded.
(() => {
  const $ = (sel) => document.querySelector(sel);

  function activeArea() {
    const demo = typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
    return demo?.policyGraph?.area || 'Generative_AI';
  }

  function esc(value) {
    return String(value ?? '').replace(/[&<>"']/g, (ch) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
    ));
  }

  function fmtPct(value) {
    return (typeof value === 'number' && Number.isFinite(value))
      ? `${(value * 100).toFixed(1)}%` : '—';
  }

  function fmtUsd(value) {
    return (typeof value === 'number' && Number.isFinite(value))
      ? `$${value.toFixed(2)}` : '—';
  }

  function shortModel(id) {
    return String(id || '').split('/').pop() || '—';
  }
  // The Run page's display names ("GPT-5.4 mini (low)"), with the bare id as a fallback.
  const modelName = (id) => (id ? (window.rushRunPicker?.modelName?.(String(id)) || shortModel(id)) : '—');
  const runName = (e) => window.rushRunPicker?.runName?.(e) || `Run #${e.run_number ?? '?'}`;
  // "July 9 to December 20, 2026", from the runs in the table.
  function dateRange(runs) {
    const days = runs.map((e) => new Date(e.started_at)).filter((d) => !Number.isNaN(d.getTime())).sort((a, b) => a - b);
    if (!days.length) return '';
    const day = (d, year) => d.toLocaleDateString('en-US', { month: 'long', day: 'numeric', ...(year ? { year: 'numeric' } : {}) });
    const first = days[0], last = days[days.length - 1];
    if (first.toDateString() === last.toDateString()) return day(last, true);
    return `${day(first, first.getFullYear() !== last.getFullYear())} to ${day(last, true)}`;
  }
  const runDay = (iso) => {
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? String(iso || '').slice(0, 16).replace('T', ' ')
      : d.toLocaleString('en-US', { month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit' });
  };

  const STRATEGY_LABELS = {
    majority_first: 'majority mistakes first',
    random_misalignment: 'random (S1)',
    top_gradient: 'top |g|',
    top_importance: 'top importance',
  };

  const ICON = {
    runs: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 19V5m0 14h16M8 15l3.5-4 3 2.5L19 8"/></svg>',
    offline: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8v5m0 3.5v.5M4.5 19h15a1.5 1.5 0 0 0 1.3-2.25l-7.5-13a1.5 1.5 0 0 0-2.6 0l-7.5 13A1.5 1.5 0 0 0 4.5 19Z"/></svg>'
  };
  const ARROW = '<span class="result-arrow" aria-hidden="true">→</span><span class="results-vh"> to </span>';
  const NONE = '<span class="result-none" title="This run did not score these images">not scored</span>';

  // A designed empty state. `action` is optional trusted markup (a link or button).
  function emptyState(icon, title, text, action = '') {
    return `<div class="ui-empty results-empty">${icon}<strong>${esc(title)}</strong><p>${esc(text)}</p>${action}</div>`;
  }

  // start→final readout with a delta chip; the delta is in percentage points
  // of macro-F1 (final − start), the number the whole crank optimizes.
  function readoutCell(block) {
    if (!block || typeof block.start_macro_f1 !== 'number') return NONE;
    const start = block.start_macro_f1;
    if (typeof block.final_macro_f1 !== 'number') {
      return `<span class="benchmarks-readout"><span class="benchmarks-from">${fmtPct(start)}</span> ${ARROW} <span class="hint">unavailable</span></span>`;
    }
    const final = block.final_macro_f1;
    const deltaPp = (final - start) * 100;
    const cls = deltaPp > 0.05 ? 'up' : (deltaPp < -0.05 ? 'down' : 'flat');
    const sign = deltaPp > 0 ? '+' : '';
    return `<span class="benchmarks-readout" title="system macro-F1 under the START policy (${esc(block.start_version)}) → under the FINAL accepted policy (${esc(block.final_version || block.start_version)}) on this run's ${esc(block.n)} benchmark images">
        <span class="benchmarks-from">${fmtPct(start)}</span> ${ARROW} <strong class="benchmarks-to">${fmtPct(final)}</strong>
        <span class="benchmarks-delta benchmarks-delta--${cls}">${sign}${deltaPp.toFixed(1)}pp</span>
      </span>
      <span class="hint benchmarks-acc"><span>accuracy ${fmtPct(block.start_accuracy)} → ${fmtPct(block.final_accuracy)}</span><span>${esc(block.n)} images</span></span>`;
  }

  const hasScore = (block) => !!block && typeof block.start_macro_f1 === 'number';

  const STATUS_WORD = { completed: 'finished', running: 'running', stopped: 'stopped', failed: 'failed', unfinished: 'unfinished' };
  function statusChip(status) {
    const cls = status === 'completed' ? 'experiment-chip--accepted'
      : (status === 'failed' ? 'experiment-chip--failed' : 'experiment-chip--neutral');
    return `<span class="experiment-chip ${cls}">${esc(STATUS_WORD[status] || status || '?')}</span>`;
  }

  // Protocol A runs (label-noise lab): a seeded fraction of this run's
  // train/test golden labels was flipped in memory, so its numbers measure
  // corruption response — never comparable to a clean baseline.
  function corruptChip(e) {
    if (!(typeof e.corrupt_labels === 'number' && e.corrupt_labels > 0)) return '';
    const mode = e.corrupt_mode === 'anchors' ? 'k=0 misaligned' : 'random';
    const pct = Math.round(e.corrupt_labels * 1000) / 10; // fraction -> percent
    return `<span class="experiment-chip experiment-chip--corrupted"
      title="Protocol A label corruption: ${pct}% of this run's golden labels (${esc(mode)} pool) flipped in memory — ρ=${esc(e.corrupt_labels)}. The label store, adjudication queue, locked benchmark and cross-run benchmark were untouched. This row measures corruption response — do NOT read it as a clean baseline.">corrupted ${pct}% ${esc(mode)}</span>`;
  }

  const fact = (term, value) => `<div><dt>${esc(term)}</dt><dd>${value}</dd></div>`;

  async function render() {
    const host = $('#benchmarksTable');
    const statusLine = $('#benchmarksStatusLine');
    if (!host) return;
    if (!host.firstElementChild) {
      host.innerHTML = `<div class="results-skeleton" role="status"><span class="results-vh">Loading runs</span>${
        '<span class="ui-skeleton" aria-hidden="true"></span>'.repeat(4)}</div>`;
    }
    let payload;
    try {
      payload = await window.rushApiGetJson('/api/experiments');
    } catch (err) {
      if (statusLine) statusLine.textContent = 'Experiments API unavailable.';
      if (!host.querySelector('table')) {
        host.innerHTML = emptyState(ICON.offline, 'Runs could not be loaded',
          'The experiments API did not respond. Select Refresh to try again.');
      }
      return;
    }
    const area = activeArea();
    const nameRuns = window.rushRunPicker?.nameRuns || ((list) => list);
    const runs = nameRuns(payload?.experiments || [])
      .filter((e) => e.area === area && !e.dry_run)
      .map(window.rushRunPicker?.settle || ((e) => e))
      .filter(window.rushRunPicker?.shown || (() => true));
    // Only runs that scored the benchmark have numbers to compare; when none did, the score
    // columns go and one sentence says why.
    const scored = runs.filter((e) => hasScore(e.benchmark) || hasScore(e.holdout)).length;
    const locked = runs.some((e) => hasScore(e.holdout));
    if (statusLine) {
      statusLine.textContent = runs.length
        ? `Archive · ${dateRange(runs)} · ${runs.length} run${runs.length === 1 ? '' : 's'}, ${scored || 'none'} with a benchmark score`
        : 'No runs yet';
    }
    if (!runs.length) {
      host.innerHTML = emptyState(ICON.runs, 'No runs for this dataset yet',
        'Select Benchmark readout on the run form to compare results here.',
        '<a class="ui-btn ui-btn--primary" href="#loop">Open the Run page</a>');
      return;
    }
    // The optimized policy IS the run's product for downstream consumers:
    // every accepted version is a directory of .md node files
    // (policy-graph/<area>/<version>/), served verbatim by
    // /api/policy/render. Link the final version to view + download it.
    function policyArtifactLinks(e) {
      const version = String(e.current_version || '');
      if (!version) return '';
      const base = `/api/policy/render?area=${encodeURIComponent(e.area)}&version=${encodeURIComponent(version)}`;
      return `<span class="result-policy-links"><a href="${base}&render=full" target="_blank" rel="noopener"
           title="View the final policy bundle — the optimized prompt this run produced">View ↗</a>
        <a href="${base}&render=full" download="${esc(e.area)}-${esc(version)}-policy.md"
           title="Download the final policy bundle as one markdown file">Download</a>
        <a href="${base}&render=compressed" target="_blank" rel="noopener"
           title="View the compressed render — the digest lightweight judges label under">Digest ↗</a></span>`;
    }

    const rows = runs.map((e) => {
      const started = runDay(e.started_at);
      // Gate mode first, then the critic model and its persona when a critic reviewed.
      const critic = `${esc(modelName(e.gate_model))}${e.gate_persona ? ` · ${esc(e.gate_persona)}` : ''}`;
      const gate = e.gate_mode === 'off' ? '<strong>Off</strong>'
        : (e.gate_mode === 'metric_only' ? '<strong>Metric rule</strong>'
          : `<strong>${esc(e.gate_mode === 'agent_only' ? 'Critic only' : e.gate_mode === 'agent' ? 'Metric + critic' : e.gate_mode)}</strong><span class="hint">${critic}</span>`);
      // Annotate the drafter's Input mode only when the run recorded one —
      // runs predating the knob attached images implicitly, so a fallback
      // label would misreport them.
      const inputLabel = e.drafter_context === 'text_and_images' ? ', sees the images'
        : (e.drafter_context === 'text_only' ? ', text only' : '');
      const optimizer = `${modelName(e.drafter_model)}${inputLabel}`;
      const anchors = `${esc(e.max_anchors ?? '—')} errors or splits, ${esc(e.max_aligned_anchors ?? '—')} correct · ${STRATEGY_LABELS[e.strategy] || esc(e.strategy || '—')}`;
      const judgeList = (e.judge_models || []).map(modelName).join(', ');
      // policy-rendering × judge-scale: flag judges that labeled under the
      // compressed render so cross-run rows are comparable at a glance.
      const compressed = Array.isArray(e.compressed_models) ? e.compressed_models : [];
      const judgesCell = compressed.length
        ? `<span title="${esc(judgeList)}">${esc((e.judge_models || []).length)} judges</span> <span class="hint" title="labeled under the compressed policy render: ${esc(compressed.map(modelName).join(', '))}">· ${compressed.length} compressed</span>`
        : `<span title="${esc(judgeList)}">${esc((e.judge_models || []).length)} judges</span>`;
      const done = e.cycles_done ?? 0;
      return `<tr class="result-entry ${e.benchmark ? '' : 'benchmarks-row--none'}">
        <td data-field="Run" data-col="run" class="benchmarks-run-cell"><span class="benchmarks-run"><strong>${esc(runName(e))}</strong></span>${corruptChip(e)}<span class="hint">${esc(started)}</span></td>
        <td data-field="Status" data-col="status">${statusChip(e.status)}<span class="hint">${(e.accepted ?? 0) ? `kept an edit in ${esc(e.accepted)} of ${esc(done)} iteration${done === 1 ? '' : 's'}` : `kept no edit in ${esc(done)} iteration${done === 1 ? '' : 's'}`}</span></td>
        <td data-field="Policy" data-col="policy"><span class="benchmarks-policy">${esc(e.base_version)} ${ARROW} ${e.current_version ? `<strong>${esc(e.current_version)}</strong>` : '<span class="result-none">—</span>'}</span>${policyArtifactLinks(e)}<span class="hint">${judgesCell}</span></td>
        <td data-field="Gate" data-col="gate">${gate}</td>
        <td data-field="Settings" data-col="setup"><details class="benchmarks-setup"><summary>Settings</summary>
          <dl class="result-facts">
            ${fact('Judges', esc(judgeList || '—'))}
            ${fact('Drafter', esc(optimizer))}
            ${fact('Examples per edit', anchors)}
            ${fact('Iterations', esc(e.k_max ?? '—'))}${fact('Training batch', esc(e.batch_n ?? '—'))}${fact('Validation images', esc(e.test_n ?? '—'))}${fact('Seed', esc(e.seed ?? '—'))}
          </dl>
        </details></td>
        ${scored ? `<td data-field="Benchmark F1" data-col="benchmark"${hasScore(e.benchmark) ? '' : ' class="benchmarks-score--none"'}>${readoutCell(e.benchmark)}</td>
        ${locked ? `<td data-field="Locked benchmark F1" data-col="holdout"${hasScore(e.holdout) ? '' : ' class="benchmarks-score--none"'}>${readoutCell(e.holdout)}</td>` : ''}` : ''}
        <td data-field="Cost" data-col="cost">${fmtUsd(e.cost_usd_total)}</td>
      </tr>`;
    }).join('');
    const note = scored ? '' : `<p class="benchmarks-note">None of these runs scored benchmark images.</p>`;
    host.innerHTML = `${note}<div class="benchmarks-table-scroll">
      <table class="benchmarks-table" aria-label="Benchmark results by run">
        <thead><tr>
          <th scope="col">Run</th>
          <th scope="col">Status</th>
          <th scope="col">Policy</th>
          <th scope="col" title="Gate mode (and the gate agent's persona when one reviews)">Gate</th>
          <th scope="col" title="Open to see how the run was set up">Settings</th>
          ${scored ? `<th scope="col" title="The panel's macro F1 under the starting and the final policy. Both scores in a row use the same images. Other rows can use a different set.">Benchmark F1</th>
          ${locked ? '<th scope="col" title="The same scores on the locked benchmark, for runs that scored it">Locked benchmark F1</th>' : ''}` : ''}
          <th scope="col" data-col="cost">Cost</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
  }

  function init() {
    if (!$('#benchmarks')) return;
    $('#benchmarksRefresh')?.addEventListener('click', render);
    // Render when the tab becomes active (and once up front so the first
    // switch is instant); the table is cheap — one list fetch.
    window.addEventListener('rush-view-changed', (event) => {
      if (event?.detail?.view === 'benchmarks') render();
    });
    window.addEventListener('rush-api-catalog', render);
    render();
  }

  if (typeof window.rushApiOnReady === 'function') {
    window.rushApiOnReady(init);
  } else {
    document.addEventListener('DOMContentLoaded', init);
  }
})();

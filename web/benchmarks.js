// Benchmarks tab — every live run of the active demo on the same yardstick.
// One row per run: config knobs + start→final SYSTEM macro-F1 on the fixed
// validation benchmark (cross-run comparable), with the locked-holdout
// readout alongside when the run paid for it. Data: GET /api/experiments
// (compact benchmark/holdout readouts included by pipeline.experiment
// .list_experiments). Dry runs are excluded — fake labels fake the numbers.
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

  const STRATEGY_LABELS = {
    random_misalignment: 'random (S1)',
    top_gradient: 'top |g|',
    top_importance: 'top importance',
  };

  // start→final readout with a delta chip; the delta is in percentage points
  // of macro-F1 (final − start), the number the whole crank optimizes.
  function readoutCell(block) {
    if (!block || typeof block.start_macro_f1 !== 'number') {
      return '<span class="hint">—</span>';
    }
    const start = block.start_macro_f1;
    if (typeof block.final_macro_f1 !== 'number') return `<span class="hint">${fmtPct(start)} → unavailable</span>`;
    const final = block.final_macro_f1;
    const deltaPp = (final - start) * 100;
    const cls = deltaPp > 0.05 ? 'up' : (deltaPp < -0.05 ? 'down' : 'flat');
    const sign = deltaPp > 0 ? '+' : '';
    return `<span class="benchmarks-readout" title="system macro-F1 under the START policy (${esc(block.start_version)}) → under the FINAL accepted policy (${esc(block.final_version || block.start_version)}) on the same ${esc(block.n)} images">
        ${fmtPct(start)} → ${fmtPct(final)}
        <span class="benchmarks-delta benchmarks-delta--${cls}">${sign}${deltaPp.toFixed(1)}pp</span>
      </span>
      <span class="hint">accuracy ${fmtPct(block.start_accuracy)} → ${fmtPct(block.final_accuracy)} · n=${esc(block.n)}</span>`;
  }

  function statusChip(status) {
    const cls = status === 'completed' ? 'experiment-chip--accepted'
      : (status === 'failed' ? 'experiment-chip--failed' : 'experiment-chip--neutral');
    return `<span class="experiment-chip ${cls}">${esc(status || '?')}</span>`;
  }

  // Protocol A runs (label-noise lab): a seeded fraction of this run's
  // train/test golden labels was flipped in memory, so its numbers measure
  // corruption response — never comparable to a clean baseline.
  function corruptChip(e) {
    if (!(typeof e.corrupt_labels === 'number' && e.corrupt_labels > 0)) return '';
    const mode = e.corrupt_mode === 'anchors' ? 'k=0 misaligned' : 'random';
    const pct = Math.round(e.corrupt_labels * 1000) / 10; // fraction -> percent
    return `<span class="experiment-chip experiment-chip--corrupted"
      title="Protocol A label corruption: ${pct}% of this run's golden labels (${esc(mode)} pool) flipped in memory — ρ=${esc(e.corrupt_labels)}. The label store, adjudication queue, holdout, and fixed benchmark were untouched. This row measures corruption response — do NOT read it as a clean baseline.">corrupted ${pct}% ${esc(mode)}</span>`;
  }

  async function render() {
    const host = $('#benchmarksTable');
    const statusLine = $('#benchmarksStatusLine');
    if (!host) return;
    let payload;
    try {
      payload = await window.rushApiGetJson('/api/experiments');
    } catch (err) {
      if (statusLine) statusLine.textContent = 'Experiments API unavailable.';
      return;
    }
    const area = activeArea();
    const runs = (payload?.experiments || [])
      .filter((e) => e.area === area && !e.dry_run);
    if (statusLine) {
      const withBench = runs.filter((e) => e.benchmark).length;
      statusLine.textContent = runs.length
        ? `${runs.length} live run${runs.length === 1 ? '' : 's'} · ${withBench} with benchmark scores`
        : '';
    }
    if (!runs.length) {
      host.innerHTML = '<p class="hint">No live runs for this demo yet. Select Benchmark readout on the run form to compare results here.</p>';
      return;
    }
    // The optimized policy IS the run's product for downstream consumers:
    // every accepted version is a directory of .md node files
    // (policy-graph/<area>/<version>/), served verbatim by
    // /api/policy/render. Link the final version to view + download it.
    function policyArtifactLinks(e) {
      const version = String(e.current_version || '');
      if (!version) return '—';
      const base = `/api/policy/render?area=${encodeURIComponent(e.area)}&version=${encodeURIComponent(version)}`;
      return `<strong>${esc(version)}</strong>
        <span class="result-policy-links"><a href="${base}&render=full" target="_blank" rel="noopener"
           title="View the final policy bundle — the optimized prompt this run produced">View ↗</a>
        <a href="${base}&render=full" download="${esc(e.area)}-${esc(version)}-policy.md"
           title="Download the final policy bundle as one markdown file">Download</a>
        <a href="${base}&render=compressed" target="_blank" rel="noopener"
           title="View the compressed render — the digest lightweight judges label under">Digest ↗</a></span>`;
    }

    const rows = runs.map((e) => {
      const started = String(e.started_at || '').slice(0, 16).replace('T', ' ');
      const gate = e.gate_mode === 'off' ? 'OFF'
        : (e.gate_mode === 'metric_only' ? 'metric rule'
          : `${esc(shortModel(e.gate_model))} (${esc(e.gate_mode === 'agent_only' ? 'critic only' : e.gate_mode === 'agent' ? 'metric + critic' : e.gate_mode)}${e.gate_persona ? ` · ${esc(e.gate_persona)}` : ''})`);
      // Annotate the drafter's Input mode only when the run recorded one —
      // runs predating the knob attached images implicitly, so a fallback
      // label would misreport them.
      const inputLabel = e.drafter_context === 'text_and_images' ? ' · images+text'
        : (e.drafter_context === 'text_only' ? ' · text only' : '');
      const optimizer = `${shortModel(e.drafter_model)}${inputLabel}`;
      const anchors = `${STRATEGY_LABELS[e.strategy] || esc(e.strategy || '—')} · ${esc(e.max_anchors ?? '—')}/${esc(e.max_aligned_anchors ?? '—')}`;
      const loop = `${esc(e.k_max ?? '—')} · ${esc(e.batch_n ?? '—')} · ${esc(e.test_n ?? '—')}`;
      // policy-rendering × judge-scale: flag judges that labeled under the
      // compressed render so cross-run rows are comparable at a glance.
      const compressed = Array.isArray(e.compressed_models) ? e.compressed_models : [];
      const judgesCell = compressed.length
        ? `${esc((e.judge_models || []).length)} judges <span class="hint" title="labeled under the compressed policy render: ${esc(compressed.join(', '))}">· ${compressed.length} compressed</span>`
        : `${esc((e.judge_models || []).length)} judges`;
      return `<tr class="result-entry ${e.benchmark ? '' : 'benchmarks-row--none'}">
        <td data-field="Run" class="benchmarks-run-cell">#${esc(e.run_number ?? '?')} · seed ${esc(e.seed)}${corruptChip(e)}<span class="hint">${esc(started)}</span></td>
        <td data-field="Status">${statusChip(e.status)}<span class="hint">${esc(e.accepted ?? 0)} accepted / ${esc(e.cycles_done ?? 0)}</span></td>
        <td data-field="Policy">${esc(e.base_version)} → ${policyArtifactLinks(e)}<span class="hint">${judgesCell}</span></td>
        <td data-field="Gate">${gate}</td>
        <td data-field="Setup"><details><summary>${esc(shortModel(e.drafter_model))}</summary>
          <p>Drafter · ${esc(optimizer)}</p><p>Anchors · ${anchors}</p>
          <p>Cycles, batch, selection set · ${loop}</p>
        </details></td>
        <td data-field="Benchmark F1">${readoutCell(e.benchmark)}</td>
        <td data-field="Holdout F1">${readoutCell(e.holdout)}</td>
        <td data-field="Cost">${fmtUsd(e.cost_usd_total)}</td>
      </tr>`;
    }).join('');
    host.innerHTML = `<div class="benchmarks-table-scroll">
      <table class="benchmarks-table" aria-label="Benchmark results by run">
        <thead><tr>
          <th>Run</th>
          <th>Status</th>
          <th>Policy</th>
          <th title="Gate mode (and the gate agent's persona when one reviews)">Gate</th>
          <th title="Expand the drafter to see run settings">Setup</th>
          <th title="System macro-F1 on the FIXED validation split under the start policy → the final accepted policy. Same images every run — the honest cross-run comparison.">Benchmark F1</th>
          <th title="Same readout on the locked holdout, when the run paid for it (--holdout-final)">Holdout F1</th>
          <th>Cost</th>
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

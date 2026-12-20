// Prompt lab, Audit part: how the selected run grew the policy, and the trail behind each change.
//
// Two blocks, above the net change list that experiment.js renders:
//   growth lanes  one column per cycle: the panel's macro F1 on the test set, the policy version
//                 in force, how many guidelines it has and how long its prompt is, the evidence the
//                 cycle saw, the gate's decision and the cost. A column is a button: it picks the
//                 cycle for the whole lab (graph, net change list and the case file below).
//   case file     the selected cycle, step by step: the training batch, the wrong answers that
//                 became evidence, the drafter's edit with its diff, the gate's decision with its
//                 rationale, the effect on each judge, then review, cost and the record's ids.
//
// The run comes from experiment.js (window.rushRunAudit). Every request here is a GET.
// Nothing starts a run, records a review or posts to the API.
(function () {
  'use strict';

  const host = document.getElementById('labAudit');
  if (!host) return;

  const api = () => window.rushRunAudit || null;
  const MINUS = '\u2212';
  const state = { sig: '', growthSig: '', token: 0, sizes: new Map(), resize: null };

  const DECISION = {
    accept: ['Kept', 'is-kept'],
    skip: ['Not kept', 'is-dropped'],
    reject: ['Rejected', 'is-dropped']
  };
  const METRIC_WORDS = { macro_f1: 'macro F1', accuracy: 'accuracy', macro_fpr: 'false positive rate', macro_fnr: 'false negative rate' };

  // "test_system_macro_f1" in words.
  function metricLabel(name) {
    const text = String(name || '');
    const m = /^(test|train|validation)_(system|[a-z0-9.-]+)_(.+)$/.exec(text);
    if (!m) return text.replace(/_/g, ' ') || 'gate metric';
    const who = m[2] === 'system' ? 'panel' : m[2];
    return `${METRIC_WORDS[m[3]] || m[3].replace(/_/g, ' ')} of the ${who} on the ${m[1]} set`;
  }

  const closed = (exp) => (exp?.cycles || []).filter((c) => typeof c.k === 'number' && c.status !== 'open');
  const versionOf = (generator) => {
    const text = String(generator || '');
    const cut = text.lastIndexOf('.v');
    return cut >= 0 ? text.slice(cut + 1) : '';
  };
  const tokensShort = (n) => (n === null || n === undefined ? '—' : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));
  const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;

  // The panel's metric for the policy in force after a cycle. The run records it as the cycle's
  // "test" scores once the gate has decided (the candidate's when the edit was kept). k=0 is the
  // baseline. A cycle's "before" is therefore the previous cycle's "test".
  function inForce(c, scorer = 'system', metric = 'macro_f1') {
    const value = c?.metrics?.test?.[scorer]?.[metric];
    return typeof value === 'number' ? value : null;
  }
  const candidate = (c, scorer = 'system', metric = 'macro_f1') => {
    const value = c.metrics?.test_candidate?.[scorer]?.[metric];
    return typeof value === 'number' ? value : null;
  };

  function changes(c) {
    const out = { added: 0, modified: 0, removed: 0 };
    (c.edit_summary || []).forEach((e) => { if (out[e.change] !== undefined) out[e.change] += 1; });
    return out;
  }

  function changeMarks(c, { tried = false } = {}) {
    const n = changes(c);
    const parts = [];
    if (n.added) parts.push(`<em class="audit-n-add" title="${plural(n.added, 'guideline')} added">+${n.added}</em>`);
    if (n.modified) parts.push(`<em class="audit-n-edit" title="${plural(n.modified, 'guideline')} edited">~${n.modified}</em>`);
    if (n.removed) parts.push(`<em class="audit-n-del" title="${plural(n.removed, 'guideline')} removed">${MINUS}${n.removed}</em>`);
    if (!parts.length) return '';
    return `<span class="audit-marks${tried ? ' is-tried' : ''}">${parts.join('')}</span>`;
  }

  // ---- policy size per version: guidelines and prompt length ------------------

  function versionSize(area, version) {
    const key = `${area}/${version}`;
    if (state.sizes.has(key)) return state.sizes.get(key);
    const q = `area=${encodeURIComponent(area)}&version=${encodeURIComponent(version)}`;
    const bust = (url) => (window.cacheBust ? window.cacheBust(url) : url);
    const promise = Promise.all([
      window.rushApiGetJson ? window.rushApiGetJson(`/api/policy/graph?${q}`).catch(() => null) : null,
      fetch(bust(`/api/policy/render?${q}&render=full`)).then((r) => (r.ok ? r.text() : '')).catch(() => '')
    ]).then(([graph, text]) => {
      // The render opens with "… · 20367 chars (~5091 tokens)".
      const m = /\(~([\d,]+) tokens\)/.exec(String(text).slice(0, 400));
      const size = {
        nodes: Array.isArray(graph?.nodes) ? graph.nodes.length : null,
        tokens: m ? Number(m[1].replace(/,/g, '')) : (text ? Math.round(text.length / 4) : null)
      };
      if (size.nodes === null && size.tokens === null) state.sizes.delete(key); // retry later
      return size;
    });
    state.sizes.set(key, promise);
    return promise;
  }

  // ---- the head ----------------------------------------------------------------

  function headHtml(a, exp, cycles) {
    const { esc, flowHtml, fmtPct, fmtUsd, deltaChip } = a;
    const edits = cycles.filter((c) => c.k > 0);
    const kept = edits.filter((c) => c.status === 'accepted').length;
    const dropped = edits.filter((c) => ['skipped', 'rejected'].includes(c.status)).length;
    const first = cycles[0];
    const last = cycles[cycles.length - 1];
    const startVersion = exp.base_version || 'v0.1';
    const endVersion = a.versionInForceAfter(last.k);
    const f1Start = inForce(first);
    const f1End = inForce(last);
    const grew = endVersion !== startVersion;
    const title = grew
      ? `The policy <em>grew</em> from ${esc(startVersion)} to ${esc(endVersion)} in ${plural(edits.length, 'cycle')}`
      : `The policy <em>held</em> at ${esc(startVersion)} for ${plural(edits.length, 'cycle')}`;
    const gate = exp.gate_mode === 'off'
      ? 'The gate was off, so every edit was applied.'
      : exp.gate_mode === 'metric_only'
        ? 'An edit was kept only when the gate metric improved.'
        : `An edit was kept when the gate metric improved and ${esc(String(exp.gate_model || 'the gate agent').split('/').pop())} agreed.`;
    const facts = [
      `<span class="audit-fact"><i>Kept</i><b>${kept}</b><small>of ${edits.length}</small></span>`,
      dropped ? `<span class="audit-fact"><i>Not kept</i><b>${dropped}</b></span>` : '',
      f1Start !== null && f1End !== null
        ? `<span class="audit-fact"><i>Panel macro F1</i><b>${flowHtml(fmtPct(f1Start), fmtPct(f1End))}</b>${deltaChip(f1Start, f1End)}</span>` : '',
      typeof exp.cost_usd_total === 'number' ? `<span class="audit-fact"><i>Cost</i><b>${fmtUsd(exp.cost_usd_total)}</b></span>` : ''
    ].join('');
    return `<div class="audit-head">
        <div class="audit-head-copy">
          <p class="ui-kicker">Audit trail · Run #${esc(exp.run_number ?? '')}${exp.dry_run ? ' · dry run' : ''}</p>
          <h3 class="audit-title" id="labAuditTitle">${title}</h3>
          <p class="audit-sub">${gate} Pick a cycle to trace its change back to the images, the votes and the gate's decision.</p>
        </div>
        <div class="audit-head-side">
          <div class="audit-facts">${facts}</div>
          <button type="button" class="ui-btn audit-download" data-audit-download="run" title="Save the run's full record, as this site serves it, as a JSON file">${a.icon('down')}Run record</button>
        </div>
      </div>`;
  }

  // ---- the growth lanes -----------------------------------------------------------

  const LANES = [
    ['policy', 'Policy', 'version in force'],
    ['nodes', 'Guidelines', 'nodes in the graph'],
    ['size', 'Prompt', 'full render, tokens'],
    ['evidence', 'Evidence', 'wrong answers in the batch'],
    ['gate', 'Gate', 'decision'],
    ['cost', 'Cost', 'this cycle']
  ];

  function columnHtml(a, exp, cycles, c, index, selectedK) {
    const { esc, fmtUsd, fmtPct } = a;
    const base = c.k === 0;
    const kept = c.status === 'accepted';
    const version = a.versionInForceAfter(c.k);
    const gate = c.gate || {};
    const [decision, decisionCls] = DECISION[gate.decision] || [c.status === 'stopped' ? 'Stopped' : (base ? '' : '—'), 'is-none'];
    const batch = (c.train_ids || []).length;
    const wrong = c.n_misaligned ?? (c.anchors || []).length;
    const keptCount = (c.aligned_anchors || c.aligned_anchor_ids || []).length;
    const f1 = inForce(c);
    const stop = base ? 'is-base' : kept ? 'is-kept' : 'is-dropped';
    const label = base
      ? `Baseline, policy ${version}`
      : `Cycle ${c.k}, ${decision ? decision.toLowerCase() : c.status}, policy ${version} in force afterwards`;
    const cells = {
      policy: `<span class="audit-stop ${stop}" aria-hidden="true"></span><b>${esc(version)}</b>${!base && !kept ? '<small>unchanged</small>' : ''}`,
      nodes: `<b data-audit-size="nodes" data-version="${esc(version)}">…</b>${base ? '' : changeMarks(c, { tried: !kept })}`,
      size: `<b data-audit-size="tokens" data-version="${esc(version)}">…</b><small data-audit-size="delta" data-version="${esc(version)}" data-prev="${esc(index ? a.versionInForceAfter(cycles[index - 1].k) : '')}"></small>`,
      evidence: base ? '<small>before any edit</small>' : (batch ? `<b>${esc(wrong)}</b><small>of ${esc(batch)}${keptCount ? ` · ${keptCount} agreed kept` : ''}</small>` : '<small>—</small>'),
      gate: base ? '<small>—</small>' : `<b class="audit-decision ${decisionCls}">${esc(decision)}</b><small>${esc(a.DECIDED_BY[gate.decided_by] || '')}</small>`,
      cost: base ? '<small>—</small>' : `<b>${typeof c.cost_usd === 'number' ? fmtUsd(c.cost_usd) : '—'}</b>`
    };
    return `<button type="button" class="audit-col ${stop}" data-audit-k="${esc(c.k)}" aria-pressed="${c.k === selectedK}"
        aria-label="${esc(label)}${f1 !== null ? `, panel macro F1 ${fmtPct(f1)}` : ''}">
        <span class="audit-col-head">${base ? 'Baseline' : `Cycle ${esc(c.k)}`}</span>
        <span class="audit-col-chart"></span>
        ${LANES.map(([key]) => `<span class="audit-cell audit-cell--${key}">${cells[key]}</span>`).join('')}
      </button>`;
  }

  function lanesHtml(a, exp, cycles, selectedK) {
    const labels = LANES.map(([key, name, hint]) => `<span class="audit-cell audit-cell--${key}"><b>${name}</b><small>${hint}</small></span>`).join('');
    return `<div class="audit-lanes" style="--audit-cols:${cycles.length}">
        <div class="audit-labels" aria-hidden="true">
          <span class="audit-col-head"></span>
          <span class="audit-col-chart"><b>Panel F1</b><small>test set</small><i class="audit-axis-hi"></i><i class="audit-axis-lo"></i></span>
          ${labels}
        </div>
        <div class="audit-track" role="group" aria-label="Cycles of run ${a.esc(exp.run_number ?? '')}. Pick one to read its trail.">
          <svg class="audit-chart" aria-hidden="true" focusable="false"></svg>
          ${cycles.map((c, i) => columnHtml(a, exp, cycles, c, i, selectedK)).join('')}
        </div>
      </div>`;
  }

  // The line chart sits over the chart row of the columns, one point per column centre.
  function drawChart() {
    const track = host.querySelector('.audit-track');
    const svg = track?.querySelector('.audit-chart');
    const a = api();
    const exp = a?.run();
    if (!track || !svg || !exp) return;
    const cycles = closed(exp);
    const cols = [...track.querySelectorAll('.audit-col')];
    const band = cols[0]?.querySelector('.audit-col-chart');
    if (!cols.length || !band) return;
    const width = track.scrollWidth;
    const top = band.offsetTop;
    const height = band.offsetHeight;
    svg.setAttribute('width', String(width));
    svg.setAttribute('height', String(top + height));
    svg.setAttribute('viewBox', `0 0 ${width} ${top + height}`);

    const points = cycles.map((c, i) => {
      const col = cols[i];
      return { c, x: col.offsetLeft + col.offsetWidth / 2, y: inForce(c), cand: c.k > 0 && c.status !== 'accepted' ? candidate(c) : null };
    });
    const values = points.flatMap((p) => [p.y, p.cand]).filter((v) => v !== null);
    if (!values.length) { svg.innerHTML = ''; return; }
    let lo = Math.min(...values);
    let hi = Math.max(...values);
    if (hi - lo < 0.02) { const mid = (hi + lo) / 2; lo = mid - 0.01; hi = mid + 0.01; }
    const pad = (hi - lo) * 0.18;
    lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
    const y = (v) => top + 26 + (1 - (v - lo) / (hi - lo || 1)) * (height - 40);
    const f = (n) => Math.round(n * 10) / 10;
    const pct = (v) => `${(v * 100).toFixed(1)}%`;
    const labels = host.querySelector('.audit-labels .audit-col-chart');
    if (labels) {
      labels.querySelector('.audit-axis-hi').textContent = pct(hi);
      labels.querySelector('.audit-axis-lo').textContent = pct(lo);
      labels.querySelector('.audit-axis-hi').style.top = `${f(y(hi) - top - 5)}px`;
      labels.querySelector('.audit-axis-lo').style.top = `${f(y(lo) - top - 5)}px`;
    }
    const known = points.filter((p) => p.y !== null);
    const path = known.map((p, i) => `${i ? 'L' : 'M'}${f(p.x)},${f(y(p.y))}`).join('');
    const area = known.length > 1
      ? `${path}L${f(known[known.length - 1].x)},${f(top + height - 4)}L${f(known[0].x)},${f(top + height - 4)}Z` : '';
    const grid = [hi, lo].map((v) => `<line class="audit-grid" x1="0" x2="${width}" y1="${f(y(v))}" y2="${f(y(v))}"/>`).join('');
    const labelAll = points.length <= 8;
    const selectedK = a.selectedK();
    const marks = points.map((p, i) => {
      if (p.y === null) return '';
      const base = p.c.k === 0;
      const kept = p.c.status === 'accepted';
      const show = labelAll || i === 0 || i === points.length - 1 || p.c.k === selectedK;
      const tried = p.cand !== null
        ? `<line class="audit-leader" x1="${f(p.x)}" x2="${f(p.x)}" y1="${f(y(p.y))}" y2="${f(y(p.cand))}"/><circle class="audit-pt is-tried" cx="${f(p.x)}" cy="${f(y(p.cand))}" r="4.5"><title>Candidate scored ${pct(p.cand)}, not kept</title></circle>` : '';
      return `${tried}<circle class="audit-pt ${base ? 'is-base' : kept ? 'is-kept' : 'is-held'}${p.c.k === selectedK ? ' is-selected' : ''}" cx="${f(p.x)}" cy="${f(y(p.y))}" r="${p.c.k === selectedK ? 6 : 5}"/>`
        + (show ? `<text class="audit-val" x="${f(p.x)}" y="${f(y(p.y) - 11)}" text-anchor="middle">${pct(p.y)}</text>` : '');
    }).join('');
    svg.innerHTML = `<defs><linearGradient id="auditFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="currentColor" stop-opacity=".16"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs>`
      + `${grid}${area ? `<path class="audit-area" d="${area}"/>` : ''}<path class="audit-line" d="${path}"/>${marks}`;
  }

  async function fillSizes(a, token) {
    const exp = a.run();
    const area = exp?.area || a.area();
    const cells = [...host.querySelectorAll('[data-audit-size]')];
    const versions = [...new Set(cells.map((el) => el.dataset.version).filter(Boolean))].slice(0, 24);
    const sizes = new Map(await Promise.all(versions.map(async (v) => [v, await versionSize(area, v)])));
    if (token !== state.token) return;
    cells.forEach((el) => {
      const size = sizes.get(el.dataset.version);
      if (el.dataset.auditSize === 'nodes') el.textContent = size?.nodes ?? '—';
      else if (el.dataset.auditSize === 'tokens') {
        el.textContent = size?.tokens ? tokensShort(size.tokens) : '—';
        if (size?.tokens) el.title = `About ${size.tokens.toLocaleString('en-US')} tokens in the full render of ${el.dataset.version}`;
      } else if (el.dataset.auditSize === 'delta') {
        const prev = el.dataset.prev ? sizes.get(el.dataset.prev) : null;
        const diff = prev?.tokens && size?.tokens ? size.tokens - prev.tokens : 0;
        el.textContent = diff ? `${diff > 0 ? '+' : MINUS}${tokensShort(Math.abs(diff))}` : '';
        el.className = diff > 0 ? 'is-up' : diff < 0 ? 'is-down' : '';
      }
    });
  }

  // ---- the case file ------------------------------------------------------------------

  function duration(c) {
    const start = Date.parse(c.started_at || '');
    const end = Date.parse(c.closed_at || '');
    if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return '';
    const s = Math.round((end - start) / 1000);
    return s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`;
  }

  function when(iso) {
    const t = Date.parse(iso || '');
    if (!Number.isFinite(t)) return '';
    return new Date(t).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC' }) + ' UTC';
  }

  function step(n, key, title, summary, body, tag = '') {
    return `<li class="audit-step audit-step--${key}">
        <span class="audit-step-mark" aria-hidden="true">${n}</span>
        <div class="audit-step-main">
          <div class="audit-step-head"><h4>${title}</h4>${tag}</div>
          ${summary ? `<p class="audit-step-sum">${summary}</p>` : ''}
          ${body}
        </div>
      </li>`;
  }

  function effectHtml(a, c, prev) {
    const { esc, flowHtml, fmtPct, deltaChip } = a;
    const before = prev?.metrics?.test || {};
    const after = c.metrics?.test_candidate || {};
    const scorers = a.runScorers([c]).filter((s) => before[s] || after[s]);
    if (!scorers.length) return '<p class="hint">No test scores were stored for this cycle.</p>';
    const ordered = scorers.filter((s) => s !== 'system');
    const cell = (s, m, lowerBetter) => {
      const b = before[s]?.[m];
      const v = after[s]?.[m];
      if (typeof b !== 'number' && typeof v !== 'number') return '<td>—</td>';
      if (typeof v !== 'number') return `<td>${fmtPct(b)}</td>`;
      return `<td>${flowHtml(fmtPct(b), fmtPct(v))} ${deltaChip(b, v, { lowerBetter })}</td>`;
    };
    const rows = scorers.map((s) => {
      const look = a.seriesLook(s, ordered);
      return `<tr class="${s === 'system' ? 'is-system' : ''}"><th scope="row">${a.seriesKey(look)}${esc(a.seriesName(s))}</th>`
        + `${cell(s, 'macro_f1', false)}${cell(s, 'macro_fpr', true)}${cell(s, 'macro_fnr', true)}</tr>`;
    }).join('');
    // Classes whose panel F1 moved by half a point or more.
    const pcB = before.system?.per_class || {};
    const pcA = after.system?.per_class || {};
    const moved = Object.keys({ ...pcB, ...pcA }).map((cls) => {
      const b = pcB[cls]?.f1;
      const v = pcA[cls]?.f1;
      return typeof b === 'number' && typeof v === 'number' && Math.abs(v - b) >= 0.005 ? [cls, b, v] : null;
    }).filter(Boolean).sort((x, y) => Math.abs(y[2] - y[1]) - Math.abs(x[2] - x[1]));
    const classes = moved.length
      ? `<p class="audit-classes"><span class="ui-kicker">Classes that moved</span>${moved.map(([cls, b, v]) => `<span class="audit-class ${v > b ? 'is-up' : 'is-down'}" title="Panel F1 for ${esc(cls)}: ${fmtPct(b)} before, ${fmtPct(v)} after"><b>${esc(cls)}</b>${deltaChip(b, v)}</span>`).join('')}</p>`
      : '<p class="audit-classes hint">No class moved by half a point or more.</p>';
    return `<div class="audit-table-wrap" tabindex="0" role="region" aria-label="Test scores before and after this edit">
        <table class="audit-table">
          <thead><tr><th scope="col">Judge</th><th scope="col">Macro F1</th><th scope="col">False positives</th><th scope="col">False negatives</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>${classes}`;
  }

  function editHtml(a, c, version) {
    const { esc } = a;
    const files = c.edit_summary || [];
    if (!files.length) return '<p class="hint">The drafter proposed no change in this cycle.</p>';
    const kept = c.status === 'accepted';
    const chips = files.map((e) => {
      const id = String(e.path || '').replace(/\.md$/, '');
      const open = kept && e.change !== 'removed'
        ? `<button type="button" class="audit-node-open" data-audit-node="${esc(id)}" data-version="${esc(version)}" title="Open ${esc(id)} in the graph at ${esc(version)}">Open in graph</button>` : '';
      return `<li class="audit-file is-${esc(e.change)}">${a.changeChip(e.change)}<code>${esc(id)}</code>${open}</li>`;
    }).join('');
    return `<ul class="audit-files">${chips}</ul>
      <details class="audit-diff" data-audit-diff>
        <summary>${a.icon('chevron')}Read the ${files.length === 1 ? 'diff' : `${files.length} diffs`}</summary>
        <div class="audit-diff-body"><p class="hint">Loading the text…</p></div>
      </details>`;
  }

  function gateHtml(a, c) {
    const { esc, fmtPct, deltaChip, flowHtml } = a;
    const g = c.gate;
    if (!g) {
      return `<p class="hint">${c.status === 'stopped' ? 'The run stopped before the gate decided.' : 'No gate record for this cycle.'}</p>`;
    }
    const cmp = g.comparison || {};
    const coverage = cmp.n_expected
      ? `<span class="audit-kv"><i>Compared on</i><b>${esc(cmp.n_common ?? cmp.n_after ?? '—')} of ${esc(cmp.n_expected)} images</b></span>` : '';
    const flags = (g.risk_flags || []).map((flag) => `<span class="ui-chip ui-chip--risk">${esc(String(flag).replace(/[_-]/g, ' '))}</span>`).join('');
    const rationale = g.rationale
      ? `<blockquote class="audit-quote"><p>${esc(g.rationale)}</p><footer>${g.decided_by === 'gate_agent' || g.decided_by === 'gate_agent_veto' ? `Gate agent ${a.modelHtml(g.gate_model || '')}` : 'Recorded by the run'}</footer></blockquote>` : '';
    return `<div class="audit-kvs">
        <span class="audit-kv"><i>Metric</i><b>${esc(metricLabel(g.metric))}</b></span>
        <span class="audit-kv"><i>Before and after</i><b>${flowHtml(fmtPct(g.value_before, 2), fmtPct(g.value_after, 2))} ${deltaChip(g.value_before, g.value_after, { digits: 2 })}</b></span>
        <span class="audit-kv"><i>Needed</i><b>more than +${esc(((g.epsilon || 0) * 100).toFixed(2))} points</b></span>
        ${coverage}
      </div>
      ${rationale}
      ${flags ? `<p class="audit-flags"><span class="ui-kicker">Risk flags</span>${flags}</p>` : ''}`;
  }

  function idsHtml(a, exp, c) {
    const { esc } = a;
    const rows = [
      ['Run', exp.experiment_id],
      ['Cycle seed', c.cycle_seed],
      ['Training run', c.train_run_id],
      ['Candidate run', c.candidate_run_id],
      ['Proposal', c.proposal_id],
      ['Policy before', c.generator_before],
      ['Policy after', c.generator_after]
    ].filter(([, v]) => v !== undefined && v !== null && v !== '');
    return `<dl class="audit-ids">${rows.map(([k, v]) => `<div><dt>${k}</dt><dd><code>${esc(v)}</code></dd></div>`).join('')}</dl>`;
  }

  function caseHtml(a, exp, cycles, c) {
    const { esc, flowHtml, fmtUsd } = a;
    const base = c.k === 0;
    const kept = c.status === 'accepted';
    const prev = cycles[cycles.indexOf(c) - 1] || null;
    const before = a.versionInForceAfter(prev ? prev.k : 0);
    const after = a.versionInForceAfter(c.k);
    const judges = (exp.judge_models || []).map((m) => a.modelHtml(m)).join(', ');
    const times = [when(c.started_at), duration(c) ? `took ${duration(c)}` : ''].filter(Boolean).join(' · ');
    const versionFlow = base ? `<b>${esc(after)}</b>` : kept ? flowHtml(esc(before), esc(after)) : `<b>${esc(after)}</b> <small>unchanged</small>`;
    const head = `<div class="audit-case-head">
        <div>
          <p class="ui-kicker">${base ? 'Baseline' : `Cycle ${esc(c.k)}`} ${base ? '' : a.statusChip(c.status)}</p>
          <h3 class="audit-case-title">${base ? 'The policy as written before the run' : kept ? 'An edit the run kept' : c.status === 'stopped' ? 'A cycle the run stopped in' : 'An edit the run tried and dropped'} <span class="audit-case-version">${versionFlow}</span></h3>
          ${times ? `<p class="audit-case-time">${esc(times)}</p>` : ''}
        </div>
        <div class="audit-case-actions">
          <button type="button" class="ui-btn" data-audit-graph="${esc(after)}">${a.icon('out')}Open ${esc(after)} in graph</button>
          ${base ? '' : `<button type="button" class="ui-btn" data-audit-download="cycle" data-k="${esc(c.k)}" title="Save this cycle's record as a JSON file">${a.icon('down')}Cycle record</button>`}
        </div>
      </div>`;
    if (base) {
      return `${head}<ol class="audit-steps">
        ${step(1, 'effect', 'Baseline scores', `Before any edit, ${judges || 'the judges'} labelled the test set with ${esc(after)}.`, effectBaseline(a, c))}
      </ol>`;
    }
    const batch = (c.train_ids || []).length;
    const wrong = c.n_misaligned ?? (c.anchors || []).length;
    const aligned = c.aligned_anchors || [];
    const drafter = exp.drafter_model ? a.modelHtml(exp.drafter_model) : 'The drafter';
    const proposed = c.n_changes_proposed ?? (c.edit_summary || []).length;
    const applied = c.n_changes_applied ?? proposed;
    const g = c.gate || {};
    const [decision, decisionCls] = DECISION[g.decision] || ['No decision', 'is-none'];
    const gateCost = typeof g.cost_usd === 'number' && g.cost_usd > 0 ? ` The gate's own call cost ${fmtUsd(g.cost_usd)}.` : '';
    const review = c.review
      ? `<p>SME review: <b>${esc(c.review.verdict)}</b>${c.review.reviewer ? ` by ${esc(c.review.reviewer)}` : ''}${c.review.comment ? `. “${esc(c.review.comment)}”` : ''}</p>`
      : '<p>No SME review of this decision yet. Reviews are recorded on the <a href="#run-history">Run page</a>.</p>';
    return `${head}<ol class="audit-steps">
      ${step(1, 'batch', 'Training batch', `${batch ? `${plural(batch, 'training image')}, labelled by ${judges || 'the judges'}.` : 'Training batch.'} <b>${esc(wrong)}</b> ${wrong === 1 ? 'answer disagreed' : 'answers disagreed'} with the SME label.`, '')}
      ${step(2, 'evidence', 'Evidence', 'The wrong answers the edit had to fix. Open a picture for every judge\'s reasoning.',
        `<div class="audit-anchors" data-audit-anchors><p class="hint">Loading the evidence…</p></div>
         ${aligned.length ? `<details class="audit-aligned"><summary>${a.icon('chevron')}${plural(aligned.length, 'agreed example')} kept in view, so the edit would not break them</summary><div class="audit-aligned-body">${a.renderAnchorCards(aligned)}</div></details>` : ''}`)}
      ${step(3, 'edit', 'Edit', `${drafter} proposed ${plural(proposed, 'change')}${applied !== proposed ? `, ${applied} applied` : ''}${c.edit_clipped ? ' (clipped to the size limit)' : ''}.`, editHtml(a, c, after))}
      ${step(4, 'gate', 'Gate', `<b class="audit-decision ${decisionCls}">${esc(decision)}</b> ${esc(a.DECIDED_BY[g.decided_by] || '')}.`, gateHtml(a, c))}
      ${step(5, 'effect', 'Effect on each judge', kept ? 'Test scores of the policy before and after the edit.' : 'What the candidate scored. The panel stayed on the policy before it.', effectHtml(a, c, prev))}
      ${step(6, 'record', 'Review and record', `This cycle cost ${typeof c.cost_usd === 'number' ? fmtUsd(c.cost_usd) : 'an unrecorded amount'}.${gateCost}`, `${review}${idsHtml(a, exp, c)}`)}
    </ol>`;
  }

  function effectBaseline(a, c) {
    const { esc, fmtPct } = a;
    const test = c.metrics?.test || {};
    const scorers = a.runScorers([c]);
    if (!scorers.length) return '<p class="hint">No baseline scores were stored.</p>';
    const ordered = scorers.filter((s) => s !== 'system');
    const rows = scorers.map((s) => `<tr class="${s === 'system' ? 'is-system' : ''}"><th scope="row">${a.seriesKey(a.seriesLook(s, ordered))}${esc(a.seriesName(s))}</th><td>${fmtPct(test[s]?.macro_f1)}</td><td>${fmtPct(test[s]?.macro_fpr)}</td><td>${fmtPct(test[s]?.macro_fnr)}</td></tr>`).join('');
    return `<div class="audit-table-wrap" tabindex="0" role="region" aria-label="Baseline test scores"><table class="audit-table"><thead><tr><th scope="col">Judge</th><th scope="col">Macro F1</th><th scope="col">False positives</th><th scope="col">False negatives</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  async function fillCase(a, c, token) {
    const caseHost = host.querySelector('.audit-case');
    if (!caseHost || c.k === 0) return;
    const anchorsHost = caseHost.querySelector('[data-audit-anchors]');
    if (anchorsHost) {
      const anchors = await a.fetchAnchors(c);
      if (token !== state.token) return;
      anchorsHost.innerHTML = a.renderAnchorCards(anchors);
    }
  }

  async function fillDiff(a, c, details) {
    const body = details.querySelector('.audit-diff-body');
    if (!body || details.dataset.loaded) return;
    details.dataset.loaded = '1';
    const proposal = c.proposal_id ? await a.fetchProposalDiffs(c.proposal_id) : null;
    if (proposal?.diffs?.length) { body.innerHTML = a.renderDiffBlocks(proposal.diffs); return; }
    // No proposal on this server: an accepted edit can be read from the two policy versions.
    const from = versionOf(c.generator_before);
    const to = c.status === 'accepted' ? (c.new_version || versionOf(c.generator_after)) : '';
    if (!from || !to || from === to) {
      body.innerHTML = `<p class="hint">The proposed text was not kept as a policy version, and this server does not hold proposal <code>${a.esc(c.proposal_id || '')}</code>.</p>`;
      return;
    }
    const [before, after] = await Promise.all([a.fetchVersionBundle(from), a.fetchVersionBundle(to)]);
    const blocks = (c.edit_summary || []).map((e) => {
      const id = String(e.path || '').replace(/\.md$/, '');
      const b = before.texts?.[id] ?? '';
      const v = after.texts?.[id] ?? '';
      let lines = a.lineDiff(b || '', v || '');
      if (!b || !v) lines = lines.filter(([tag, line]) => !(tag === (b ? '+' : '-') && line === ''));
      const added = lines.filter(([tag]) => tag === '+').length;
      const removed = lines.filter(([tag]) => tag === '-').length;
      return a.diffBlock(`${a.changeChip(e.change)}${a.flowHtml(a.esc(from), a.esc(to))}<code>${a.esc(e.path)}</code>${a.diffStat(added, removed)}`,
        a.renderCompactDiff(lines), `Diff of ${e.path} from ${from} to ${to}`);
    }).join('');
    body.innerHTML = blocks || '<p class="hint">No diff available.</p>';
  }

  // ---- render and events ----------------------------------------------------------------

  function render({ force = false } = {}) {
    const a = api();
    const exp = a?.run();
    const cycles = closed(exp);
    const ready = window.rushRunContext?.state === 'ready';
    if (!a || !exp || !cycles.length || !ready) {
      if (host.innerHTML) host.innerHTML = '';
      state.sig = '';
      if (a) publishGrowth(a, null, []);
      return;
    }
    publishGrowth(a, exp, cycles);
    const selectedK = a.selectedK() ?? cycles[cycles.length - 1].k;
    const sig = JSON.stringify([exp.experiment_id, exp.status, exp.updated_at, cycles.length, selectedK]);
    if (!force && sig === state.sig) return;
    const sameRun = state.sig && JSON.parse(state.sig)[0] === exp.experiment_id;
    state.sig = sig;
    const token = ++state.token;
    const focused = host.contains(document.activeElement) ? document.activeElement : null;
    const refocus = focused?.dataset.auditK !== undefined ? 'col' : '';
    const openDiff = sameRun && host.querySelector('[data-audit-diff]')?.open;
    const c = cycles.find((x) => x.k === selectedK) || cycles[cycles.length - 1];
    host.innerHTML = `${headHtml(a, exp, cycles)}${lanesHtml(a, exp, cycles, c.k)}<section class="audit-case" aria-label="Trail of the selected cycle">${caseHtml(a, exp, cycles, c)}</section>`;
    const track = host.querySelector('.audit-track');
    const current = host.querySelector('.audit-col[aria-pressed="true"]');
    if (track && current && track.parentElement.scrollWidth > track.parentElement.clientWidth) {
      // The labels stay put on the left, so the cycles scroll in the rest. Show the picked cycle
      // whole, with the one before it when both fit, never half hidden under the labels.
      const lanes = track.parentElement;
      const visible = lanes.clientWidth - track.offsetLeft;
      const width = current.offsetWidth;
      lanes.scrollLeft = Math.max(0, current.offsetLeft - (visible >= 2 * width ? width : 0));
    }
    if (refocus && current) current.focus({ preventScroll: true });
    drawChart();
    fillSizes(a, token);
    fillCase(a, c, token);
    const details = host.querySelector('[data-audit-diff]');
    if (details) {
      details.addEventListener('toggle', () => { if (details.open) fillDiff(a, c, details); });
      if (openDiff) details.open = true;
    }
  }

  // Tells the graph what each kept cycle changed, so it can ring those guidelines.
  function publishGrowth(a, exp, cycles) {
    const sig = exp ? JSON.stringify([exp.experiment_id, exp.updated_at, cycles.length]) : '';
    if (sig === state.growthSig) return;
    state.growthSig = sig;
    const map = new Map();
    cycles.forEach((c, i) => {
      if (c.k === 0 || c.status !== 'accepted' || !c.new_version) return;
      const entry = { added: new Set(), edited: new Set(), removed: [], k: c.k, run: exp.run_number, version: c.new_version, area: exp.area || '', from: a.versionInForceAfter(i ? cycles[i - 1].k : 0) };
      (c.edit_summary || []).forEach((e) => {
        const id = String(e.path || '').replace(/\.md$/, '');
        if (e.change === 'added') entry.added.add(id);
        else if (e.change === 'modified') entry.edited.add(id);
        else if (e.change === 'removed') entry.removed.push(id);
      });
      map.set(c.new_version, entry);
    });
    // The versions this run went through, so Play and a guideline's history follow the run.
    const versions = exp ? [a.versionInForceAfter(-1), ...cycles.filter((c) => c.k > 0 && c.status === 'accepted' && c.new_version).map((c) => c.new_version)] : [];
    const lineage = exp ? { area: exp.area || '', run: exp.run_number, versions: [...new Set(versions)] } : null;
    window.rushPolicyGraph?.setGrowth?.(map, lineage);
  }

  // The cycles of the selected run that touched one guideline, for the graph's details panel.
  function touches(id) {
    const exp = api()?.run();
    if (!exp || window.rushRunContext?.state !== 'ready') return [];
    const file = `${id}.md`;
    return closed(exp).filter((c) => c.k > 0 && (c.edit_summary || []).some((e) => e.path === file)).map((c) => ({
      k: c.k,
      change: (c.edit_summary || []).find((e) => e.path === file).change,
      status: c.status,
      kept: c.status === 'accepted',
      version: c.status === 'accepted' ? c.new_version : '',
      run: exp.run_number
    }));
  }

  // Opens the audit trail at one cycle, from anywhere in the lab.
  function open(k) {
    const a = api();
    if (!a) return;
    window.rushLab?.open('history');
    a.select(k);
  }

  function download(name, data) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  host.addEventListener('click', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const a = api();
    if (!target || !a) return;
    const col = target.closest('[data-audit-k]');
    if (col) { a.select(Number(col.dataset.auditK)); return; }
    const graph = target.closest('[data-audit-graph]');
    if (graph) { a.showVersion(graph.dataset.auditGraph); return; }
    const node = target.closest('[data-audit-node]');
    if (node) { openNode(a, node.dataset.auditNode, node.dataset.version); return; }
    const save = target.closest('[data-audit-download]');
    if (save) {
      const exp = a.run();
      if (!exp) return;
      if (save.dataset.auditDownload === 'run') {
        download(`rush-${exp.experiment_id}.json`, { source: `/api/experiments/${exp.experiment_id}`, saved_at: new Date().toISOString(), experiment: exp });
      } else {
        const c = (exp.cycles || []).find((x) => String(x.k) === save.dataset.k);
        if (!c) return;
        const keys = ['experiment_id', 'run_number', 'area', 'seed', 'base_version', 'judge_models', 'drafter_model', 'gate_mode', 'gate_model', 'epsilon', 'batch_n', 'test_n', 'max_anchors', 'max_changes', 'strategy'];
        const run = Object.fromEntries(keys.filter((k) => exp[k] !== undefined).map((k) => [k, exp[k]]));
        download(`rush-${exp.experiment_id}-k${c.k}.json`, { source: `/api/experiments/${exp.experiment_id}`, saved_at: new Date().toISOString(), run, cycle: c });
      }
    }
  });

  // Arrow keys move along the cycles, as in a tab list.
  host.addEventListener('keydown', (event) => {
    const col = event.target instanceof Element ? event.target.closest('[data-audit-k]') : null;
    if (!col || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    const cols = [...host.querySelectorAll('[data-audit-k]')];
    const at = cols.indexOf(col);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? cols.length - 1
      : Math.min(cols.length - 1, Math.max(0, at + (event.key === 'ArrowRight' ? 1 : -1)));
    event.preventDefault();
    cols[next].focus();
    api()?.select(Number(cols[next].dataset.auditK));
  });

  // Opens one guideline at a version: the graph loads the version first, then selects the node.
  function openNode(a, id, version) {
    const graph = window.rushPolicyGraph;
    if (graph?.version === version && window.rushOpenPolicyNode?.(id)) return;
    const done = () => {
      if (window.rushPolicyGraph?.version !== version) return;
      window.removeEventListener('rush-policy-graph-changed', done);
      window.rushOpenPolicyNode?.(id);
    };
    window.addEventListener('rush-policy-graph-changed', done);
    window.setTimeout(() => window.removeEventListener('rush-policy-graph-changed', done), 8000);
    a.showVersion(version);
  }

  window.addEventListener('rush-audit-refresh', () => render());
  window.addEventListener('rush-run-changed', () => render());
  if ('ResizeObserver' in window) {
    state.resize = new ResizeObserver(() => { if (host.offsetWidth) drawChart(); });
    state.resize.observe(host);
  }
  window.rushAudit = { render: () => render({ force: true }), open, touches };
  render();
})();

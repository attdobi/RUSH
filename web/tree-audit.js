// Prompt lab, Tree part: the split trail of the selected tree run (tree-view.js loads the run).
//
// One row per split a cycle tried: the leaf it tried to split, how many questions the drafter
// proposed and how many passed the split guards, the question chosen with its impurity drop,
// permutation p-value and router agreement, the gate's decision on the gate items, and what the
// cycle cost. Opening a row lists every candidate question with its yes and no counts and the
// reason a rejected one failed, the gate's numbers, the calls and tokens of each role, and a
// button that shows the tree the split made.
//
// Everything here reads the run tree-view.js already fetched. Nothing is sent anywhere.
(function () {
  'use strict';

  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
  const isNum = (value) => typeof value === 'number' && Number.isFinite(value);
  const pct = (value, digits = 1) => (isNum(value) ? `${(value * 100).toFixed(digits)}%` : '—');
  const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;
  const usd = (value) => (isNum(value) ? `$${value.toFixed(value >= 1 ? 2 : 4)}` : '—');
  const count = (value) => (isNum(value) ? Math.round(value).toLocaleString('en-US') : '—');
  const label = (value) => String(value ?? '').replace(/_/g, ' ');
  const open = new Set();
  const state = { run: '' };

  const STATUS = {
    accepted: ['Kept', 'is-kept'],
    skipped: ['Not kept', 'is-dropped'],
    rejected: ['Rejected', 'is-dropped'],
    no_valid_split: ['No valid question', 'is-none'],
    failed: ['Failed', 'is-dropped']
  };

  function rows(experiment) {
    const out = [];
    (experiment.cycles || []).filter((c) => c && c.k).forEach((c) => {
      const splits = c.splits || [];
      splits.forEach((split, index) => out.push({ c, split, index, many: splits.length > 1 }));
      if (!splits.length) out.push({ c, split: null, index: 0, many: false });
    });
    return out;
  }

  function delta(before, after) {
    if (!isNum(before) || !isNum(after)) return '';
    const diff = after - before;
    if (Math.abs(diff) < 0.0005) return '<b class="experiment-delta experiment-delta--flat" title="No change">0.0</b>';
    return `<b class="experiment-delta ${diff > 0 ? 'experiment-delta--up' : 'experiment-delta--down'}" title="${diff > 0 ? 'Better' : 'Worse'} by ${Math.abs(diff * 100).toFixed(1)} percentage points">${diff > 0 ? '+' : '\u2212'}${Math.abs(diff * 100).toFixed(1)}</b>`;
  }

  // The run writes its guard reasons in words ("a child would hold 2 effective images (< min_leaf 3)").
  const reason = (candidate) => String(candidate.reject_reason || '');

  function summaryHtml({ c, split, index, many }, shownName) {
    const k = c.k;
    const id = `${k}:${index}`;
    const [word, cls] = STATUS[split?.status] || [label(split?.status || c.status || 'no split'), 'is-none'];
    const chosen = split?.chosen || null;
    const candidates = split?.candidates || [];
    const valid = candidates.filter((cand) => cand.valid).length;
    const gate = split?.gate || null;
    const made = split?.status === 'accepted' ? split.new_version : '';
    const shown = made && made === shownName;
    return `<li class="tt-row ${cls}${shown ? ' is-shown' : ''}">
        <button type="button" class="tt-sum" data-tt-row="${esc(id)}" aria-expanded="${open.has(id)}" aria-controls="tt-${esc(id.replace(':', '-'))}">
          <span class="tt-k"><b>Cycle ${esc(k)}</b>${many ? `<small>split ${index + 1}</small>` : ''}</span>
          <span class="tt-leaf"><i>Leaf</i><code>${esc(split?.leaf_id || '—')}</code><small>${split ? `${count(split.n_samples)} answers` : 'no split tried'}</small></span>
          <span class="tt-q">${chosen ? `<q>${esc(chosen.question)}</q>` : `<em>${esc(split?.reason ? label(split.reason) : 'No question was chosen.')}</em>`}<small>${candidates.length ? `${valid} of ${plural(candidates.length, 'candidate')} passed the guards` : ''}</small></span>
          <span class="tt-stats">${chosen ? `<span><i>drop</i>${isNum(chosen.gain) ? chosen.gain.toFixed(3) : '—'}</span><span><i>p</i>${isNum(chosen.p_value) ? (chosen.p_value < 0.001 ? '<0.001' : chosen.p_value.toFixed(3)) : '—'}</span>` : ''}</span>
          <span class="tt-gate"><b class="audit-decision ${cls}">${esc(word)}</b>${made ? `<small>became <code>${esc(made)}</code></small>` : ''}${gate ? `<small>${pct(gate.value_before)} → ${pct(gate.value_after)} ${delta(gate.value_before, gate.value_after)}</small>` : ''}</span>
          <span class="tt-cost">${usd(c.cost_usd)}</span>
          <svg class="tt-chev" viewBox="0 0 16 16" aria-hidden="true"><path d="m4 6 4 4 4-4"/></svg>
        </button>
        <div class="tt-detail" id="tt-${esc(id.replace(':', '-'))}"${open.has(id) ? '' : ' hidden'}>${open.has(id) ? detailHtml(c, split) : ''}</div>
      </li>`;
  }

  function candidatesHtml(split) {
    const list = (split?.candidates || []).slice();
    if (!list.length) return '<p class="hint">No candidate questions were recorded.</p>';
    const chosenId = split.chosen?.question_id;
    list.sort((a, b) => (b.question_id === chosenId) - (a.question_id === chosenId) || (b.valid - a.valid) || ((b.gain || 0) - (a.gain || 0)));
    const body = list.map((cand) => {
      const chosen = cand.question_id === chosenId;
      const result = chosen ? '<b class="tt-pick">Chosen</b>' : cand.valid ? 'Passed, lower drop' : esc(reason(cand) || 'Failed a guard');
      return `<tr class="${chosen ? 'is-chosen' : cand.valid ? '' : 'is-invalid'}">
          <th scope="row"><span class="tt-cq">${esc(cand.question)}</span>${cand.rationale ? `<small class="tt-why">${esc(cand.rationale)}</small>` : ''}</th>
          <td><span class="tt-branch is-yes">Yes → ${esc(label(cand.yes_label))}</span><span class="tt-branch is-no">No → ${esc(label(cand.no_label))}</span></td>
          <td>${count(cand.n_yes)} / ${count(cand.n_no)}${cand.n_unknown ? ` <small>· ${count(cand.n_unknown)} unclear</small>` : ''}</td>
          <td>${isNum(cand.gain) ? cand.gain.toFixed(3) : '—'}</td>
          <td>${isNum(cand.p_value) ? (cand.p_value < 0.001 ? '&lt;0.001' : cand.p_value.toFixed(3)) : '—'}</td>
          <td>${pct(cand.router_agreement, 0)}</td>
          <td>${result}</td>
        </tr>`;
    }).join('');
    return `<div class="tt-table-wrap" tabindex="0" role="region" aria-label="Candidate questions for this split">
        <table class="tt-table">
          <thead><tr><th scope="col">Question</th><th scope="col">Branches</th><th scope="col">Yes / no</th><th scope="col" title="Impurity drop">Drop</th><th scope="col" title="Permutation p-value">p</th><th scope="col" title="Routers giving the same answer">Agree</th><th scope="col">Result</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>`;
  }

  function ledgerHtml(c) {
    const ledger = c.ledger || {};
    const roles = [['drafter', 'Drafter'], ['candidates', 'Routing the candidates'], ['gate', 'Gate items']]
      .filter(([key]) => ledger[key])
      .map(([key, name]) => {
        const row = ledger[key];
        return `<tr><th scope="row">${name}</th><td>${count(row.calls)}</td><td>${count(row.input_tokens)} / ${count(row.output_tokens)}</td><td>${count(row.errors)}</td><td>${usd(row.cost_usd)}</td></tr>`;
      }).join('');
    if (!roles) return '';
    return `<div class="tt-table-wrap" tabindex="0" role="region" aria-label="Calls and cost of this cycle by role">
        <table class="tt-table tt-ledger">
          <thead><tr><th scope="col">Role</th><th scope="col">Calls</th><th scope="col">Tokens in / out</th><th scope="col">Errors</th><th scope="col">Cost</th></tr></thead>
          <tbody>${roles}</tbody>
        </table>
      </div>`;
  }

  function detailHtml(c, split) {
    // A cycle can still have spent money (drafting questions that all failed the guards).
    if (!split) return `<p class="hint">This cycle tried no split${c.reason ? `: ${esc(c.reason)}` : ''}.</p>${ledgerHtml(c)}`;
    const gate = split.gate;
    const counts = split.class_counts ? Object.entries(split.class_counts).map(([name, n]) => `${esc(label(name))} ${count(n)}`).join(' · ') : '';
    const drafter = (split.drafter || []).map((d) => `${esc(String(d.model || '').split('/').pop())} (${plural(d.n_calls || 0, 'call')}${d.error ? ', with an error' : ''})`).join(', ');
    const gateBlock = gate ? `<div class="audit-kvs">
        <span class="audit-kv"><i>Gate metric</i><b>${esc(label(gate.metric || 'gate macro F1'))}</b></span>
        <span class="audit-kv"><i>Before and after</i><b>${pct(gate.value_before, 2)} → ${pct(gate.value_after, 2)} ${delta(gate.value_before, gate.value_after)}</b></span>
        ${gate.comparison?.n_expected ? `<span class="audit-kv"><i>Compared on</i><b>${count(gate.comparison.n_common)} of ${count(gate.comparison.n_expected)} items</b></span>` : ''}
        ${isNum(gate.n_changed_decisions) ? `<span class="audit-kv"><i>Decisions changed</i><b>${count(gate.n_changed_decisions)}</b></span>` : ''}
        <span class="audit-kv"><i>Decided</i><b>${esc(label(gate.decision))} ${gate.decided_by ? `<small>${esc(label(gate.decided_by))}</small>` : ''}</b></span>
      </div>` : '<p class="hint">No gate record: the split was not put to the gate.</p>';
    const made = split.status === 'accepted' ? split.new_version : '';
    return `<div class="tt-detail-grid">
        <p class="tt-line">Leaf <code>${esc(split.leaf_id)}</code> at depth ${esc(split.depth ?? '—')} labelled <b>${esc(label(split.leaf_label))}</b>${counts ? `, reference labels ${counts}` : ''}.${drafter ? ` Questions drafted by ${drafter}.` : ''}</p>
        <h5>Candidate questions</h5>
        ${candidatesHtml(split)}
        <h5>Gate</h5>
        ${gateBlock}
        <h5>Calls and cost</h5>
        ${ledgerHtml(c) || '<p class="hint">No call ledger for this cycle.</p>'}
        ${made ? `<p class="tt-actions"><button type="button" class="ui-btn" data-tt-show="${esc(made)}">Show ${esc(made)} in the tree</button></p>` : ''}
      </div>`;
  }

  function render() {
    const host = document.getElementById('tvTrail');
    const view = window.rushTreeView;
    if (!host || !view) return;
    const st = view.state;
    const experiment = st?.detail?.experiment;
    if (st?.example || !experiment || !(experiment.cycles || []).some((c) => c && c.k)) {
      host.innerHTML = '';
      host.hidden = true;
      return;
    }
    host.hidden = false;
    if (state.run !== experiment.experiment_id) { state.run = experiment.experiment_id; open.clear(); }
    const shownName = st.versions?.[st.index]?.name || '';
    const list = rows(experiment);
    const kept = list.filter((r) => r.split?.status === 'accepted').length;
    // A cycle with no split still gets a row, but it is not a try.
    const tried = list.filter((r) => r.split).length;
    const cycles = new Set(list.map((r) => r.c.k)).size;
    const flag = experiment.simulated ? ' <span class="ui-chip ui-chip--risk">Simulated</span>' : experiment.dry_run ? ' <span class="ui-chip ui-chip--risk">Dry run</span>' : '';
    const sig = JSON.stringify([experiment.experiment_id, experiment.updated_at, list.length, shownName, [...open]]);
    if (host.dataset.sig === sig) return;
    host.dataset.sig = sig;
    host.innerHTML = `<div class="tt-head">
        <h4 id="tvTrailTitle">Split trail${flag}</h4>
        <p>${tried
          ? `${plural(tried, 'split')} tried in ${plural(cycles, 'cycle')}, ${kept} kept. Each row is one try: the leaf, the question chosen from the drafter's candidates, and the gate's decision${tried < list.length ? ', or a cycle that tried none' : ''}. Open a row for every candidate and the reason it lost.`
          : `No split tried in ${plural(cycles, 'cycle')}. Open a cycle for what it recorded.`}</p>
      </div>
      <ol class="tt-rows">${list.map((row) => summaryHtml(row, shownName)).join('')}</ol>`;
  }

  document.addEventListener('click', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const host = target?.closest('#tvTrail');
    if (!host) return;
    const row = target.closest('[data-tt-row]');
    if (row) {
      const id = row.dataset.ttRow;
      if (open.has(id)) open.delete(id); else open.add(id);
      host.dataset.sig = '';
      render();
      host.querySelector(`[data-tt-row="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
      return;
    }
    const show = target.closest('[data-tt-show]');
    if (show) {
      const st = window.rushTreeView?.state;
      const index = (st?.versions || []).findIndex((v) => v.name === show.dataset.ttShow);
      if (index >= 0) {
        window.rushTreeView.showVersion(index);
        document.getElementById('tvVersions')?.scrollIntoView({ block: 'start', behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
      }
    }
  });

  window.addEventListener('rush-tree-rendered', render);
})();

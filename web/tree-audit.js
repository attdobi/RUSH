// Prompt lab, Tree part: the split trail of the selected tree run (tree-view.js loads the run).
//
// One row per split a cycle tried: the leaf it tried to split, how many questions the drafter
// proposed and how many passed the split guards, the question chosen with its impurity drop,
// permutation p-value and router agreement, the gate's decision on the gate items, and what the
// cycle cost. Opening a row lists every candidate question with its yes and no counts and the
// reason a rejected one failed, the gate's numbers, the calls and tokens of each role, and a
// button that shows the tree the split made.
//
// A run can also stack the questions of several iterations and judge them together. Each check then
// has a row of its own, after the last question it judged.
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
  const sentence = (text) => { const t = String(text || '').trim(); return t ? `${t[0].toUpperCase()}${t.slice(1)}${/[.!?]$/.test(t) ? '' : '.'}` : ''; };
  // Why no question was picked, and a place in the tree, in plain words.
  const NONE = {
    'the drafter returned no usable question': 'The drafter suggested no usable question.'
  };
  const place = (id) => {
    const steps = String(id || '').split('.').slice(1);
    if (!id) return '—';
    if (!steps.length) return 'the first question';
    // A tree that begins with ten digits names its first branches after them.
    return steps.every((s) => /^[yn\d]$/.test(s)) ? `after ${steps.map((s) => ({ y: 'yes', n: 'no' }[s] || `the answer ${s}`)).join(', ')}` : id;
  };
  const open = new Set();
  const state = { run: '' };

  const STATUS = {
    accepted: ['Kept', 'is-kept'],
    skipped: ['Not kept', 'is-dropped'],
    rejected: ['Rejected', 'is-dropped'],
    no_valid_split: ['None passed', 'is-none'],
    no_split_candidate: ['No split tried', 'is-none'],
    failed: ['Failed', 'is-dropped']
  };
  // What a check decided about the questions it judged together.
  const OUTCOME = {
    kept: ['Kept', 'is-kept'],
    rejected: ['Dropped', 'is-dropped'],
    'on trial': ['On trial', 'is-none'],
    'not gated': ['Not checked', 'is-none']
  };
  // The call ledger's phases, in the order a cycle spends them. Others follow under their own name.
  const PHASES = [
    ['fit', 'Routing the training images'],
    ['drafter', 'Drafter'],
    ['candidates', 'Routing the candidates'],
    ['gate', 'Validation items'],
    ['validation', 'Benchmark (test)'],
    ['repeat', 'Repeat answers'],
    ['document', 'Whole-document judge']
  ];

  function rows(experiment) {
    const out = [];
    (experiment.cycles || []).filter((c) => c && c.k).forEach((c) => {
      const splits = c.splits || [];
      splits.forEach((split, index) => out.push({ c, split, index, many: splits.length > 1 }));
      if (!splits.length) out.push({ c, split: null, index: 0, many: false });
      if (c.gate) out.push({ c, check: true });
    });
    return out;
  }

  const judged = (c) => window.rushTreeView.iterations(c.stack_gate?.cycles || [c.k]);

  function verdict(c, split) {
    const status = split ? split.status : c.status;
    if (status === 'cut') return ['Taken out', 'is-none'];
    // A split with a check of its own does not wait for the others.
    if (split?.chosen && !split.gate && (status === 'stacked' || c.stack)) return OUTCOME[c.stack?.outcome] || ['Waits for validation', 'is-none'];
    return STATUS[status] || [label(status || 'no split'), 'is-none'];
  }

  function delta(before, after, lowerBetter = false) {
    if (!isNum(before) || !isNum(after)) return '';
    const diff = after - before;
    if (Math.abs(diff) < 0.0005) return '<b class="experiment-delta experiment-delta--flat" title="No change">0.0</b>';
    const good = lowerBetter ? diff < 0 : diff > 0;
    return `<b class="experiment-delta ${good ? 'experiment-delta--up' : 'experiment-delta--down'}" title="${good ? 'Better' : 'Worse'} by ${Math.abs(diff * 100).toFixed(1)} percentage points">${diff > 0 ? '+' : '\u2212'}${Math.abs(diff * 100).toFixed(1)}</b>`;
  }

  // The run writes its guard reasons in words, with the setting's name in it ("a child would hold
  // 2 effective images (< min_leaf 3)", "gain 0.0003 below min_gain 0.01"). Say the settings in words.
  function reason({ reject_reason: said }) {
    const training = /^training check: (.+)$/.exec(said || '');
    if (training) return `Failed on its training images. ${window.rushAudit.ruleWords(training[1])}`;
    const chance = /^chance guard: p=([\d.e-]+) above ([\d.e-]+) \(alpha [\d.e-]+ \/ (\d+) candidates\)$/.exec(said || '');
    if (chance) return `Could be chance. p ${Number(chance[1]).toFixed(3)}, and one of ${chance[3]} questions needs ${Number(chance[2]).toFixed(3)} or less.`;
    return settings(said);
  }
  const settings = (said) => String(said || '')
    .replace(/\b1 effective images\b/g, '1 effective image')
    .replace(/\(<\s*min_leaf (\d+)\)/g, '(fewer than the $1 a leaf needs)')
    .replace(/<\s*min_leaf (\d+)/g, 'fewer than the $1 a leaf needs')
    .replace(/below min_gain ([\d.]+)/g, 'below the smallest drop allowed, $1')
    .replace(/\bp(?:-value)? ([\d.e-]+) (?:>|above) alpha(?:\/\w+)? ([\d.e-]+)/g, 'p-value $1, above the level $2')
    .replace(/^carried question: no new samples to retest it on$/, 'carried over, but no new answers to retest it on')
    .replace(/\bmin_leaf\b/g, 'the leaf minimum').replace(/\bmin_gain\b/g, 'the smallest drop allowed');
  // When no question was good enough, the row names the one that came closest.
  function closest(candidates) {
    const net = ({ extra }) => (extra?.training_check ? extra.training_check.flips_good - extra.training_check.flips_bad : -Infinity);
    const best = candidates.reduce((keep, cand) => (net(cand) > net(keep || {}) ? cand : keep), null);
    if (!best) return '';
    const { flips_good: good, flips_bad: bad } = best.extra.training_check;
    return `No question was good enough. Closest: “${best.question}”, ${good} fixed and ${bad} broken in training.`;
  }
  // Why an iteration has no question to check.
  function nothing(c, split) {
    const candidates = split?.candidates || [];
    if (split?.reason) return closest(candidates) || (candidates.length ? `“${candidates[0].question}” did not pass the first checks.` : NONE[label(split.reason)] || label(split.reason));
    return !split && c.note ? sentence(c.note) : closest(candidates) || 'No question was chosen.';
  }
  // A question carried over from an earlier try at the leaf (--carry-over) is retested for chance only
  // on the answers added since (candidate extra.n_test, extra.test_gain).
  const CARRIED = 'Carried over from an earlier try at this leaf. Its chance test used only the answers added since.';
  // An impurity drop, readable however small.
  const drop = (gain) => (!isNum(gain) ? '—' : gain === 0 ? '0' : Math.abs(gain) < 0.001 ? gain.toPrecision(2) : gain.toFixed(3));

  // Since 2026-12-20 the gate weighs recall and false positives (gate.objective "recall_fpr"); older
  // splits were gated on F1, which gate.value_before and value_after still carry.
  const rateGate = (gate) => gate?.objective === 'recall_fpr';
  function gateLine(gate) {
    if (!rateGate(gate)) return `<small>${pct(gate.value_before)} → ${pct(gate.value_after)} ${delta(gate.value_before, gate.value_after)}</small>`;
    return `<small title="Recall: higher is better">recall ${pct(gate.recall_before)} → ${pct(gate.recall_after)} ${delta(gate.recall_before, gate.recall_after)}</small>`
      + `<small title="False positive rate: lower is better">false pos. ${pct(gate.fpr_before)} → ${pct(gate.fpr_after)} ${delta(gate.fpr_before, gate.fpr_after, true)}</small>`;
  }

  const CHEVRON = '<svg class="tt-chev" viewBox="0 0 16 16" aria-hidden="true"><path d="m4 6 4 4 4-4"/></svg>';

  function checkHtml(c, shownName) {
    const id = `${c.k}:check`;
    const made = c.new_version || '';
    const [word, cls] = OUTCOME[made ? 'kept' : c.stack_gate?.outcome] || [label(c.gate.decision), 'is-none'];
    const shown = shownName === (made || `check${c.k}`);
    return `<li class="tt-row tt-check ${cls}${shown ? ' is-shown' : ''}">
        <button type="button" class="tt-sum" data-tt-row="${id}" aria-expanded="${open.has(id)}" aria-controls="tt-${c.k}-check">
          <span class="tt-k"><b>Validation</b><small>iteration ${esc(c.k)}</small></span>
          <span class="tt-q">${c.splits?.length || c.stack_gate ? `The questions of ${esc(judged(c))}, judged together` : esc(nothing(c))}</span>
          <span class="tt-gate"><b class="audit-decision ${cls}">${esc(word)}</b>${gateLine(c.gate)}</span>
          ${CHEVRON}
        </button>
        <div class="tt-detail" id="tt-${c.k}-check"${open.has(id) ? '' : ' hidden'}>${open.has(id) ? `<div class="tt-detail-grid">
          <h5>Check on validation images</h5>
          ${gateHtml(c.gate, c)}
          ${showHtml(made || `check${c.k}`, 'this check')}
        </div>` : ''}</div>
      </li>`;
  }

  // A button to the version, when the run saved it.
  function showHtml(name, words) {
    return name && window.rushTreeView.state.versions.some((v) => v.name === name)
      ? `<p class="tt-actions"><button type="button" class="ui-btn" data-tt-show="${esc(name)}">Show ${esc(words)} in the tree</button></p>` : '';
  }

  function summaryHtml({ c, split, index, many, check }, shownName) {
    if (check) return checkHtml(c, shownName);
    const k = c.k;
    const id = `${k}:${index}`;
    const [word, cls] = verdict(c, split);
    const later = c.stack?.outcome && split?.status !== 'cut' && c.stack.gated_at !== k ? c.stack.gated_at : null;
    const chosen = split?.chosen || null;
    const candidates = split?.candidates || [];
    const valid = candidates.filter((cand) => cand.valid).length;
    const gate = split?.gate || null;
    const made = split?.status === 'accepted' ? split.new_version : '';
    const places = 1 + (chosen?.also_at?.length || 0);
    const shown = shownName && (made || `k${k}`) === shownName;
    return `<li class="tt-row ${cls}${shown ? ' is-shown' : ''}">
        <button type="button" class="tt-sum" data-tt-row="${esc(id)}" aria-expanded="${open.has(id)}" aria-controls="tt-${esc(id.replace(':', '-'))}">
          <span class="tt-k"><b>Iteration ${esc(k)}</b>${many ? `<small>split ${index + 1}</small>` : ''}</span>
          <span class="tt-leaf"><i>Where</i><b>${places > 1 ? `in ${places} branches` : esc(place(split?.leaf_id))}</b><small>${split ? `${places > 1 ? `written for one with ` : ''}${count(split.n_samples)} answers` : c.note && c.status === 'accepted' ? '' : 'none picked'}</small></span>
          <span class="tt-q">${chosen ? `<q>${esc(chosen.question)}</q>` : `<em>${esc(nothing(c, split))}</em>`}<small>${candidates.length ? `${valid} of ${plural(candidates.length, 'suggested question')} passed the first checks` : ''}${chosen?.carried ? `<span class="tt-carried" title="${esc(CARRIED)}">carried over</span>` : ''}</small></span>
          <span class="tt-stats">${chosen ? `<span><i>drop</i>${drop(chosen.gain)}</span><span><i>p</i>${isNum(chosen.p_value) ? (chosen.p_value < 0.001 ? '<0.001' : chosen.p_value.toFixed(3)) : '—'}</span>` : ''}</span>
          <span class="tt-gate"><b class="audit-decision ${cls}">${esc(word)}</b>${later ? `<small>in iteration ${esc(later)}</small>` : ''}${gate ? gateLine(gate) : ''}</span>
          <span class="tt-cost">${usd(c.cost_usd)}</span>
          ${CHEVRON}
        </button>
        <div class="tt-detail" id="tt-${esc(id.replace(':', '-'))}"${open.has(id) ? '' : ' hidden'}>${open.has(id) ? detailHtml(c, split) : ''}</div>
      </li>`;
  }

  // Since 2026-12-22 a question must also help on the training images before it goes to the gate.
  function trainingCheck({ extra, saw }) {
    const check = extra?.training_check;
    return check ? `<small>${window.rushAudit.trainingWords(check)}${saw ? ` The drafter then saw ${count(saw)} of those it broke.` : ''}</small>` : '';
  }

  const total = (rows, key) => rows.reduce((sum, row) => sum + (row[key] || 0), 0);

  function candidatesHtml(split) {
    // counterexample_ids holds one list per question: the images it broke that the drafter saw next.
    const list = (split?.candidates || []).map((cand, at) => ({ ...cand, saw: split.counterexample_ids?.[at]?.length || 0 }));
    if (!list.length) return '<p class="hint">No suggested questions were recorded.</p>';
    const chosenId = split.chosen?.question_id;
    list.sort((a, b) => (b.question_id === chosenId) - (a.question_id === chosenId) || (b.valid - a.valid) || ((b.gain || 0) - (a.gain || 0)));
    const body = list.map((cand) => {
      const chosen = cand.question_id === chosenId;
      const result = chosen ? '<b class="tt-pick">Chosen</b>' : cand.valid ? 'Passed, lower drop' : esc(reason(cand) || 'Failed a first check');
      return `<tr class="${chosen ? 'is-chosen' : cand.valid ? '' : 'is-invalid'}">
          <th scope="row"><span class="tt-cq">${esc(cand.question)}</span>${cand.carried ? `<span class="tt-carried" title="${esc(CARRIED)}">carried over</span>` : ''}${cand.rationale ? `<small class="tt-why">${esc(cand.rationale)}</small>` : ''}</th>
          <td><span class="tt-branch is-yes">Yes → ${esc(label(cand.yes_label))}</span><span class="tt-branch is-no">No → ${esc(label(cand.no_label))}</span></td>
          <td>${count(cand.n_yes)} / ${count(cand.n_no)}${cand.also?.length ? ` <small>and ${count(total(cand.also, 'n_yes'))} / ${count(total(cand.also, 'n_no'))} in ${plural(cand.also.length, 'other branch', 'other branches')}</small>` : ''}${cand.n_unknown ? ` <small title="Answers that were neither yes nor no follow the branch most answers took, so they are counted in the two numbers before.">incl. ${count(cand.n_unknown)} unclear</small>` : ''}</td>
          <td>${drop(cand.gain)}</td>
          <td>${isNum(cand.p_value) ? (cand.p_value < 0.001 ? '&lt;0.001' : cand.p_value.toFixed(3)) : '—'}${isNum(cand.extra?.n_test) ? ` <small title="${esc(`The chance test ran on the ${cand.extra.n_test} answers added since the question was carried over${isNum(cand.extra.test_gain) ? `, where its drop was ${drop(cand.extra.test_gain)}` : ''}.`)}">on ${count(cand.extra.n_test)} new</small>` : ''}</td>
          <td>${pct(cand.router_agreement, 0)}</td>
          <td>${result}${trainingCheck(cand)}</td>
        </tr>`;
    }).join('');
    return `<div class="tt-table-wrap" tabindex="0" role="region" aria-label="Candidate questions for this split">
        <table class="tt-table">
          <thead><tr><th scope="col">Question</th><th scope="col">Branches</th><th scope="col">Yes / no</th><th scope="col" title="Impurity drop">Drop</th><th scope="col" title="Permutation p-value">p</th><th scope="col" title="Routers giving the same answer">Agree</th><th scope="col">Result</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>`;
  }

  // Questions turned down for their wording or as repeats, before any model answered them.
  function refusedHtml({ rejected_questions: refused = [] }) {
    return refused.length ? `<p class="tt-line">Turned down before any model answered:</p>
        <ul class="tt-refused">${refused.map((r) => `<li><q>${esc(r.question)}</q> <small>${esc(r.reason)}</small></li>`).join('')}</ul>` : '';
  }

  // The run can ask for another reasoning effort than the one in the model's id.
  function drafterName({ model, reasoning_effort: sent }) {
    const { modelName, withEffort } = window.rushRunPicker;
    return modelName(withEffort(model, sent?.[0]));
  }

  function ledgerHtml(c) {
    const ledger = c.ledger || {};
    const known = new Set(PHASES.map(([key]) => key));
    const extra = Object.keys(ledger).filter((key) => !known.has(key) && ledger[key] && typeof ledger[key] === 'object')
      .map((key) => [key, label(key).replace(/^./, (ch) => ch.toUpperCase())]);
    const roles = [...PHASES, ...extra]
      .filter(([key]) => ledger[key] && typeof ledger[key] === 'object')
      .map(([key, name]) => {
        const row = ledger[key];
        return `<tr><th scope="row">${name}</th><td>${count(row.calls)}</td><td>${count(row.input_tokens)} / ${count(row.output_tokens)}</td><td>${count(row.errors)}</td><td>${usd(row.cost_usd)}</td></tr>`;
      }).join('');
    if (!roles) return '';
    return `<div class="tt-table-wrap" tabindex="0" role="region" aria-label="Calls and cost of this iteration by role">
        <table class="tt-table tt-ledger">
          <thead><tr><th scope="col">Role</th><th scope="col">Calls</th><th scope="col">Tokens in / out</th><th scope="col">Errors</th><th scope="col">Cost</th></tr></thead>
          <tbody>${roles}</tbody>
        </table>
      </div>`;
  }

  // holder has the gate's second readings: the split it judged, or the iteration that checked a stack.
  function gateHtml(gate, holder) {
    const rule = rateGate(gate) ? gate.rule || {} : null;
    const slack = (v) => (isNum(v) ? `${+(v * 100).toFixed(2)} points` : '—');
    return rule ? `<div class="audit-kvs">
        <span class="audit-kv"><i>Recall</i><b>${pct(gate.recall_before)} → ${pct(gate.recall_after)} ${delta(gate.recall_before, gate.recall_after)}</b><small>may fall ${slack(rule.recall_slack)}${rule.recall_ok === false ? ', outside' : ''}</small></span>
        <span class="audit-kv"><i>False positives</i><b>${pct(gate.fpr_before)} → ${pct(gate.fpr_after)} ${delta(gate.fpr_before, gate.fpr_after, true)}</b><small>may rise ${slack(rule.fpr_slack)}${rule.fpr_ok === false ? ', outside' : ''}</small></span>
        ${gate.comparison?.n_common ? ((gate.basis || gate.comparison.basis) === 'all'
          ? `<span class="audit-kv" title="Every validation item counts. One the routers left undecided counts as not flagged."><i>Counted</i><b>all ${count(gate.comparison.n_common)} items</b></span>`
          : `<span class="audit-kv"><i>Compared on</i><b>${count(gate.comparison.n_common)}${gate.comparison.n_expected ? ` of ${count(gate.comparison.n_expected)}` : ''} items</b></span>`) : ''}
        ${window.rushAudit?.flipsKv ? window.rushAudit.flipsKv(gate, esc).replace(/validation images/g, 'validation items') : ''}
        ${window.rushAudit?.reaskKv ? window.rushAudit.reaskKv(holder, esc) : ''}
        <span class="audit-kv"><i>F1, for information</i><b>${pct(gate.value_before, 2)} → ${pct(gate.value_after, 2)}</b></span>
        <span class="audit-kv"><i>Decided</i><b>${esc(label(gate.decision))}</b></span>
      </div>${rule.reason ? `<p class="tt-line"><b>The rule:</b> ${esc((window.rushAudit?.ruleWords || String)(rule.reason))}</p>` : ''}` : gate ? `<div class="audit-kvs">
        <span class="audit-kv"><i>Gate metric</i><b>${esc(label(gate.metric || 'gate macro F1'))}</b></span>
        <span class="audit-kv"><i>Before and after</i><b>${pct(gate.value_before, 2)} → ${pct(gate.value_after, 2)} ${delta(gate.value_before, gate.value_after)}</b></span>
        ${gate.comparison?.n_expected ? `<span class="audit-kv"><i>Compared on</i><b>${count(gate.comparison.n_common)} of ${count(gate.comparison.n_expected)} items</b></span>` : ''}
        ${isNum(gate.n_changed_decisions) ? `<span class="audit-kv"><i>Decisions changed</i><b>${count(gate.n_changed_decisions)}</b></span>` : ''}
        <span class="audit-kv"><i>Decided</i><b>${esc(label(gate.decision))} ${gate.decided_by ? `<small>${esc(label(gate.decided_by))}</small>` : ''}</b></span>
      </div>` : '';
  }

  function gateNote(c, split) {
    if (split.status === 'cut') return `<p class="tt-line">Taken out again before validation. ${esc(sentence(split.cut_reason))}</p>`;
    if (!split.chosen || !(c.stack || split.status === 'stacked')) return '<p class="hint">It never reached the check on validation images.</p>';
    return `<p class="tt-line">${c.stack?.gated_at ? `Judged together with other questions in iteration ${esc(c.stack.gated_at)}.` : 'Waits for the next validation check.'}</p>`;
  }

  function detailHtml(c, split) {
    const run = window.rushTreeView?.state.detail?.experiment;
    // A cycle can still have spent money (drafting questions that all failed the guards).
    if (!split) {
      return `<div class="tt-detail-grid">
          <p class="tt-line">This iteration tried no split${c.note ? `: ${esc(c.note)}` : ''}.${ledgerHtml(c) ? ' It still routed its images through the tree, so it has calls and a cost.' : ''}</p>
          ${window.rushGrowthMap?.draftList(run, c.k, 'tree') || ''}
          <h5>Calls and cost</h5>
          ${ledgerHtml(c) || '<p class="hint">No call ledger for this iteration.</p>'}
        </div>`;
    }
    const gate = split.gate;
    const counts = split.class_counts ? Object.entries(split.class_counts).map(([name, n]) => `${esc(label(name))}: ${count(n)}`).join(' · ') : '';
    const drafters = {};
    for (const d of split.drafter || []) {
      const row = drafters[drafterName(d)] ??= { calls: 0, thought: 0, failed: false };
      row.calls += d.n_calls || 0;
      row.thought += d.reasoning_tokens || 0;
      row.failed ||= Boolean(d.error);
    }
    const drafter = Object.entries(drafters).map(([name, d]) => `${esc(name)} in ${plural(d.calls, 'call')}${d.thought ? ` with ${count(d.thought)} reasoning tokens` : ''}${d.failed ? ', with an error' : ''}`).join(', ');
    const made = split.status === 'accepted' ? split.new_version : '';
    return `<div class="tt-detail-grid">
        <p class="tt-line">${split.chosen?.also_at?.length ? `Written for one branch and added to ${count(split.chosen.also_at.length)} more, where it helps too: ${split.chosen.also_at.map((id) => esc(place(id))).join('; ')}. One check covered them all. ` : ''}This place in the tree (${esc(place(split.leaf_id))}, depth ${esc(split.depth ?? '—')}) was labelled <b>${esc(label(split.leaf_label))}</b>${counts ? `, reference labels ${counts}` : ''}.${drafter ? ` Questions drafted by ${drafter}.` : ''}${split.repeated_mistakes ? ` ${plural(split.repeated_mistakes.wrong_once, 'training image')} wrong here in the first reading, ${count(split.repeated_mistakes.wrong_every_time)} in all ${count(split.repeated_mistakes.readings)}${isNum(split.repeated_mistakes.in_requests) ? `, spread over ${plural(split.repeated_mistakes.in_requests, 'request')}` : ''}. The drafter saw only mistakes that repeated.` : ''}</p>
        <h5>Questions the drafter suggested</h5>
        ${candidatesHtml(split)}
        ${refusedHtml(split)}
        ${window.rushGrowthMap?.draftList(run, c.k, 'tree') || ''}
        <h5>Check on validation images</h5>
        ${gateHtml(gate, split) || gateNote(c, split)}
        <h5>Calls and cost</h5>
        ${ledgerHtml(c) || '<p class="hint">No call ledger for this iteration.</p>'}
        ${made ? showHtml(made, 'this question') : showHtml(`k${c.k}`, 'this iteration')}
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
    // A run with a pool checks one question several times and can keep several with one check, so there the tree is counted.
    const kept = experiment.pool?.length ? view.learnedCount?.() ?? 0 : list.filter((r) => r.split && verdict(r.c, r.split)[1] === 'is-kept').length;
    const checks = list.filter((r) => r.check).length;
    // A cycle with no split still gets a row, but it is not a try.
    const tried = list.filter((r) => r.split).length;
    const cycles = new Set(list.map((r) => r.c.k)).size;
    // What the cycles spent, against the run's total (the rest is the baseline and the final readouts).
    const cycleCost = (experiment.cycles || []).filter((c) => c && c.k).reduce((sum, c) => sum + (isNum(c.cost_usd) ? c.cost_usd : 0), 0);
    const total = experiment.cost_usd_total;
    const spend = isNum(total) && total - cycleCost > 0.00005
      ? ` The iterations cost ${usd(cycleCost)} of the run's ${usd(total)}; the rest went to scoring the tree before and after growth.` : '';
    const flag = experiment.simulated ? ' <span class="ui-chip ui-chip--risk">Simulated</span>' : experiment.dry_run ? ' <span class="ui-chip ui-chip--risk">Dry run</span>' : '';
    const sig = JSON.stringify([experiment.experiment_id, experiment.updated_at, list.length, shownName, [...open]]);
    if (host.dataset.sig === sig) return;
    host.dataset.sig = sig;
    host.innerHTML = `<div class="tt-head">
        <h4 id="tvTrailTitle"><span class="ui-sr">Every question it tried</span>${flag}</h4>
        <p>${tried
          ? `${experiment.pool?.length ? `${plural(tried, 'check')} in ${plural(cycles, 'iteration')}, ${plural(kept, 'question')} kept` : `${plural(tried, 'try', 'tries')} in ${plural(cycles, 'iteration')}, ${kept} kept`}.${spend}${checks ? ' A question that helped on its training images waits until validation judges several together.' : ''} Open a row for every question the drafter suggested there and why each was kept or refused.`
          : `${experiment.pool?.length ? `${plural(experiment.pool.length, 'question')} written and tried out in ${plural(cycles, 'iteration')}, none good enough for the full check` : `Nothing was tried in ${plural(cycles, 'iteration')}`}.${spend} Open an iteration for what it recorded.`}</p>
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

  window.rushTreeTrail = { place, nothing };
  window.addEventListener('rush-tree-rendered', render);
})();

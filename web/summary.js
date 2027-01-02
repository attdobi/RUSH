// Pick a run, a cycle, and which evaluation
// (train mini-batch / candidate test / baseline test); every image of that
// child run renders with each judge's full response — label, confidence,
// difficulty, justification, policy citations — ranked misaligned-first.
(() => {
  const $ = (sel) => document.querySelector(sel);
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[ch]);

  // A thousand cards make a page nobody scrolls. The wrong answers come first.
  const PAGE = 40;
  const state = {
    limit: PAGE,
    list: [],          // experiment summaries for the active area
    exp: null,         // selected experiment detail
    asked: null,       // the child run asked for last, with its answers on their way
    records: null,     // misalignment records of the selected child run
    recordsRunId: null,
    expanded: new Set(),
    opened: null,      // row opened by the last click, so only it animates in
    loadToken: 0,
    expToken: 0        // orders overlapping /api/experiments/<id> loads
  };

  let askedRun = new URLSearchParams(window.location.search).get('run');

  function activeArea() {
    const demo = typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
    return demo?.policyGraph?.area || 'Generative_AI';
  }

  function setStatus(text) {
    const el = $('#summaryStatusLine');
    if (el) el.textContent = text || '';
  }

  function fmtPct(value, digits = 1) {
    return (value === null || value === undefined) ? '—' : `${(value * 100).toFixed(digits)}%`;
  }

  // ---- presentation helpers -------------------------------------------------

  const ICON = {
    chevron: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>',
    boundary: '<svg class="glyph result-boundary-icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="3.5" width="12" height="12" rx="2.5"/><rect x="8.5" y="8.5" width="12" height="12" rx="2.5"/></svg>',
    runs: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 19V5m0 14h16M8 15l3.5-4 3 2.5L19 8"/></svg>',
    file: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5M9.5 14.5h5"/></svg>',
    filter: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5h16l-6 7.5V19l-4-2v-4.5z"/></svg>',
    pick: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M4 12h10M4 18h7m7-3 2 2-2 2m2-2h-5"/></svg>',
    offline: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8v5m0 3.5v.5M4.5 19h15a1.5 1.5 0 0 0 1.3-2.25l-7.5-13a1.5 1.5 0 0 0-2.6 0l-7.5 13A1.5 1.5 0 0 0 4.5 19Z"/></svg>'
  };

  // A designed empty state. `action` is optional trusted markup (a link or button).
  function emptyState(icon, title, text, action = '') {
    return `<div class="ui-empty results-empty">${icon}<strong>${esc(title)}</strong><p>${esc(text)}</p>${action}</div>`;
  }

  function skeleton(label) {
    return `<div class="results-skeleton" role="status"><span class="results-vh">${esc(label)}</span>${
      '<span class="ui-skeleton" aria-hidden="true"></span>'.repeat(5)}</div>`;
  }

  // A reference or majority label. Labels can be a digit or a longer class name.
  function labelToken(value, tone = '') {
    return `<span class="result-label${tone ? ` result-label--${tone}` : ''}">${esc(value)}</span>`;
  }

  const shortModel = (id) => String(id || '').split('/').pop();
  const judgeName = (id) => (window.rushRunPicker?.modelName ? window.rushRunPicker.modelName(String(id || ''))
    : window.RushCatalog?.displayName ? window.RushCatalog.displayName(String(id || '')) : shortModel(id));
  const CYCLE_WORD = { accepted: 'kept', skipped: 'not kept', no_misalignments: 'nothing to fix', failed: 'failed', stopped: 'stopped', open: 'running', stacked: 'waiting for the gate' };
  // A cycle left open in a run that stopped without finishing did not finish (it is not running).
  // A stacked draft (PR 7 --stack-size) carries its stack's verdict once a later cycle gated it.
  const cycleWord = (c) => {
    const status = c?.status;
    if (status === 'open' && state.exp?.status === 'unfinished') return 'did not finish';
    if (status === 'stacked' && c.stack_outcome) return `in a stack, ${c.stack_outcome}`;
    return CYCLE_WORD[status] || status || '';
  };
  const stackKs = (c) => (Array.isArray(c?.stack_gate?.cycles) ? c.stack_gate.cycles.map(Number).filter(Number.isFinite) : []);
  const listKs = (ks) => (ks.length < 2 ? String(ks[0] ?? '') : `${ks.slice(0, -1).join(', ')} and ${ks[ks.length - 1]}`);

  // ---- pickers --------------------------------------------------------------

  async function loadRuns(preserve = true) {
    let payload;
    const tableHost = $('#summaryTable');
    if (tableHost && !state.records) tableHost.innerHTML = skeleton('Loading runs');
    // The experiment that Prompt lab and Run open on, so a side test never comes first here. It also
    // names the runs.
    const chosen = window.rushArchive ? null : await window.rushLabExperiment;
    try {
      payload = await window.rushApiGetJson('/api/experiments');
    } catch (err) {
      setStatus('Experiments API unavailable.');
      if (tableHost && !state.records) {
        tableHost.innerHTML = emptyState(ICON.offline, 'Runs could not be loaded',
          'The experiments API did not respond. Select Refresh to try again.');
      }
      return;
    }
    const area = activeArea();
    const settle = window.rushRunPicker?.settle || ((e) => e);
    const nameRuns = window.rushRunPicker?.nameRuns || ((list) => list);
    state.list = nameRuns(payload?.experiments || []).filter((e) => e.area === area && window.rushRunPicker.inScope(e)).map(settle)
      .filter(window.rushRunPicker?.shown || (() => true));
    const select = $('#summaryRunSelect');
    const previous = preserve ? select.value : '';
    select.innerHTML = state.list.length
      ? (window.rushRunPicker ? window.rushRunPicker.optionsHtml(state.list, esc) : state.list.map((e) => {
        const label = `Run #${e.run_number ?? '?'} · ${e.status}${e.dry_run ? ' · dry run' : ''}`;
        return `<option value="${esc(e.experiment_id)}">${esc(label)}</option>`;
      }).join(''))
      : '<option value="">No runs yet</option>';
    // A link with ?run=<id> opens that run once, on the first load.
    const wanted = [previous, askedRun, chosen?.graph].find((id) => id && state.list.some((e) => e.experiment_id === id));
    askedRun = null;
    if (wanted) select.value = wanted;
    if (select.value) await loadExperiment(select.value);
    else { state.exp = null; state.records = null; state.recordsRunId = null; renderAll(); }
  }

  async function loadExperiment(experimentId) {
    // Ordering guard: a stale response must never repopulate the pickers
    // for a run the user has already navigated away from.
    const token = ++state.expToken;
    let exp;
    try {
      exp = await window.rushApiGetJson(`/api/experiments/${encodeURIComponent(experimentId)}`);
    } catch (err) {
      if (token === state.expToken) {
        setStatus(`Failed to load ${experimentId}.`);
        const tableHost = $('#summaryTable');
        if (tableHost && !state.records) {
          tableHost.innerHTML = emptyState(ICON.offline, 'This run could not be loaded',
            'The run record did not load. Select Refresh to try again.');
        }
      }
      return;
    }
    if (token !== state.expToken) return; // superseded by a newer selection
    state.exp = window.rushRunPicker?.settle ? window.rushRunPicker.settle(exp) : exp;
    const all = (state.exp.cycles || []).filter((c) => typeof c.k === 'number');
    // Only what has answers to show. A run of one reading needs no choice of iteration.
    const read = all.filter((c) => c.candidate_run_id || c.test_run_id || c.train_run_id);
    const cycles = read.length ? read : all;
    $('#summaryCycleSelect').closest('label').hidden = cycles.length < 2;
    const cycleSelect = $('#summaryCycleSelect');
    cycleSelect.innerHTML = cycles.map((c) => {
      const label = c.k === 0 ? 'Start' : `Iteration ${c.k} · ${cycleWord(c)}`;
      return `<option value="${c.k}">${esc(label)}</option>`;
    }).join('') || '<option value="">—</option>';
    // Open the last cycle that read the validation images. A later one may hold only a training batch.
    const newest = [...cycles].reverse();
    const first = newest.find((c) => c.candidate_run_id || c.test_run_id) || newest.find((c) => c.train_run_id);
    if (first) cycleSelect.value = String(first.k);
    populateEvalSelect();
    await loadRecords();
  }

  function selectedCycle() {
    const k = Number($('#summaryCycleSelect')?.value);
    return (state.exp?.cycles || []).find((c) => c.k === k) || null;
  }

  function populateEvalSelect() {
    const cycle = selectedCycle();
    const select = $('#summaryEvalSelect');
    const options = [];
    if (cycle) {
      // The validation images come first: they decide; the training batch is what the drafter learned from.
      if (cycle.candidate_run_id) options.push([cycle.candidate_run_id, cycle.status === 'accepted' ? 'Validation images · with the edit (kept)' : 'Validation images · with the edit (not kept)']);
      if (cycle.test_run_id) options.push([cycle.test_run_id, cycle.k === 0 ? 'Validation images · at the start' : 'Validation images · policy before the edit']);
      for (const again of cycle.start_readings?.readings || []) {
        options.push([again.run_id, `Validation images · at the start, reading ${again.reading}`]);
      }
      if (cycle.train_run_id) {
        const n = (cycle.train_ids || []).length;
        options.push([cycle.train_run_id, `Training batch${n ? ` · ${n} images` : ''}`]);
      }
    }
    select.innerHTML = options.length
      ? options.map(([id, label]) => `<option value="${esc(id)}">${esc(label)}</option>`).join('')
      : '<option value="">Nothing stored for this iteration</option>';
  }

  // ---- records --------------------------------------------------------------

  // All answers of one run, over 10 MB for 10,000 digits. Null when they cannot be had.
  async function answersOf(runId) {
    try {
      // scoring/ carries the FULL audit trail (web/ exports truncate).
      const url = `/data/runs/${encodeURIComponent(runId)}/scoring/misalignment.json`;
      const response = await fetch(window.cacheBust ? window.cacheBust(url) : url);
      return response.ok ? (await response.json())?.records || [] : null;
    } catch (err) { return null; }
  }

  async function loadRecords() {
    const runId = $('#summaryEvalSelect')?.value || '';
    // The list of runs comes in several times while a page loads. Answers that are on show stay as they are, with
    // their pictures and the rows that a reader has opened.
    if (runId && state.asked?.runId === runId && state.recordsRunId === runId) { renderCycleCard(); return; }
    const token = ++state.loadToken;
    state.expanded.clear();
    state.limit = PAGE;
    if (!runId) {
      state.records = null;
      state.recordsRunId = null;
      renderAll();
      return;
    }
    setStatus('Loading responses…');
    const tableHost = $('#summaryTable');
    if (tableHost) tableHost.innerHTML = skeleton('Loading responses');
    if (state.asked?.runId !== runId) state.asked = { runId, answers: answersOf(runId) };
    const records = await state.asked.answers;
    if (token !== state.loadToken) return;
    state.records = records;
    state.recordsRunId = runId;
    setStatus(records ? '' : 'No answers stored for these images.');
    const statusEl = $('#summaryStatusLine');
    if (statusEl) statusEl.title = runId;
    renderAll();
  }

  // ---- rendering ------------------------------------------------------------

  function degreeOf(row) {
    if (typeof window.rushMisalignmentDegree === 'function') return window.rushMisalignmentDegree(row);
    // Fallback: decisive (non-abstain) votes disagreeing with SME truth.
    const votes = row.votes || [];
    const decisive = votes.filter((v) => v.label && v.label !== 'abstain');
    const wrong = decisive.filter((v) => String(v.label) !== String(row.sme_truth)).length;
    const counts = {};
    decisive.forEach((v) => { counts[v.label] = (counts[v.label] || 0) + 1; });
    const top = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    const majority = top.length && (top.length === 1 || top[0][1] > top[1][1]) ? top[0][0] : null;
    return { wrong, decisive: decisive.length, majorityWrong: majority !== null && String(majority) !== String(row.sme_truth) };
  }

  function majorityLabel(row) {
    const counts = {};
    (row.votes || []).forEach((v) => {
      if (v.label && v.label !== 'abstain') counts[v.label] = (counts[v.label] || 0) + 1;
    });
    const top = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    if (!top.length) return '—';
    if (top.length > 1 && top[0][1] === top[1][1]) return 'tie';
    return top[0][0];
  }

  // Which run this is and how old.
  const runNameInline = (exp) => window.rushRunPicker?.runNameInline?.(exp) || `run #${exp.run_number}`;

  // Shown for a run older than 30 days or one that stopped without finishing.
  function runNote(exp) {
    const rp = window.rushRunPicker;
    const t = Date.parse(exp?.started_at || '');
    if (!rp || !Number.isFinite(t)) return '';
    const unfinished = exp.status === 'unfinished';
    if (!unfinished && !rp.isOld(exp)) return '';
    const last = rp.lastUpdate(exp);
    const judges = rp.judgeNames ? rp.judgeNames(exp.judge_models || []) : '';
    const when = rp.longDate(new Date(t));
    const lead = unfinished
      ? `<b>${esc(rp.runName(exp))} stopped without finishing.</b> ${last && rp.longDate(last) !== when
        ? `It started on ${esc(when)}; its last update was on ${esc(rp.longDate(last))}.` : `It started and stopped on ${esc(when)}.`}`
      : `<b>An older run.</b> ${esc(rp.runName(exp))} ran on ${esc(when)}.`;
    return `<p class="hx-old-note summary-run-note">${lead}${judges ? ` Its judges were ${esc(judges)}.` : ''} The newest runs are at the top of the run picker.</p>`;
  }

  // The picked cycle in one or two sentences (2026-12-20: the tile grid read as a form).
  function renderCycleCard() {
    const host = $('#summaryCycleCard');
    const cycle = selectedCycle();
    const exp = state.exp;
    if (!host) return;
    if (!exp || !cycle) { host.innerHTML = ''; return; }
    const gate = cycle.gate || {};
    const holds = (version) => esc(window.rushRunAudit.policyName(version, exp));
    // A dropped iteration of a graph of pairs doesn't name the policy it met: it is the last one kept before it.
    const last = (exp.cycles || []).filter((c) => c.k < cycle.k && c.status === 'accepted' && c.new_version).at(-1)?.new_version;
    const before = holds(/(v\d+(?:\.\d+)*)$/.exec(String(cycle.generator_before || ''))?.[1] || last || exp.base_version);
    const after = holds(cycle.new_version);
    const num = (x) => typeof x === 'number';
    const pts = (a, b) => {
      if (!num(a) || !num(b)) return '';
      const d = (b - a) * 100;
      return Math.abs(d) < 0.05 ? ' (no change)' : ` (${d > 0 ? '+' : '\u2212'}${Math.abs(d).toFixed(1)} points)`;
    };
    let head;
    if (cycle.k === 0 && (exp.cycles || []).every((c) => !c.k)) head = `<b>The judges got ${esc(window.rushStartName(exp.base_version))} and nothing else.</b> This run learned no rules.`;
    else if (cycle.k === 0) head = `<b>The start of ${esc(runNameInline(exp))}.</b> The judges got ${esc(window.rushStartName(exp.base_version))}.`;
    else if (stackKs(cycle).length > 1 && (cycle.status === 'accepted' || cycle.status === 'skipped')) {
      head = `<b>Iteration ${esc(cycle.k)} took the drafts of iterations ${esc(listKs(stackKs(cycle)))} to the gate together${cycle.status === 'accepted' ? ' and kept them' : '; the gate did not keep them'}.</b> ${cycle.status === 'accepted' ? `The policy went from ${before} to ${after}.` : `The policy still held ${before}.`}`;
    } else if (cycle.status === 'stacked') {
      head = `<b>Iteration ${esc(cycle.k)}’s draft passed its training check and joined a stack.</b> ${cycle.stack_outcome ? `The gate judged the stack${typeof cycle.stack_gated_at === 'number' ? ` in iteration ${esc(cycle.stack_gated_at)}` : ''}: ${esc(cycle.stack_outcome)}.` : 'It waits for the gate with the next drafts.'} The policy still held ${before}.`;
    } else if (cycle.status === 'accepted') head = `<b>Iteration ${esc(cycle.k)} kept its edit.</b> The policy went from ${before} to ${after}.`;
    else if (cycle.status === 'skipped' && !Object.keys(cycle.gate || {}).length) {
      // No gate ran: say why, as the record has it, rather than "did not keep its edit".
      const why = /^drafter_error:/.test(String(cycle.error || '')) ? 'the drafter’s answer could not be read'
        : cycle.draft_screen?.screens && !cycle.draft_screen?.passed ? 'no draft passed the check on the training images'
          : 'the drafter proposed no change';
      head = `<b>Iteration ${esc(cycle.k)} sent nothing to the gate:</b> ${why}. The policy still held ${before}.`;
    } else if (cycle.status === 'skipped') head = `<b>Iteration ${esc(cycle.k)} did not keep its edit.</b> The policy still held ${before}.`;
    else if (cycle.status === 'open' && exp.status === 'unfinished') head = `<b>Iteration ${esc(cycle.k)} did not finish.</b> The run stopped before this iteration ended; these are the answers stored by then.`;
    else head = `<b>Iteration ${esc(cycle.k)}: ${esc(cycleWord(cycle))}.</b>`;
    let scores = '';
    if (gate.objective === 'recall_fpr' && num(gate.recall_before)) {
      scores = ` On the validation images recall went from ${fmtPct(gate.recall_before)} to ${fmtPct(gate.recall_after)}${pts(gate.recall_before, gate.recall_after)} and false positives from ${fmtPct(gate.fpr_before)} to ${fmtPct(gate.fpr_after)}${pts(gate.fpr_before, gate.fpr_after)}.`;
    } else if (num(gate.value_before) && num(gate.value_after)) {
      scores = ` On the validation images macro F1 went from ${fmtPct(gate.value_before)} to ${fmtPct(gate.value_after)}${pts(gate.value_before, gate.value_after)}.`;
    }
    const shown = (cycle.anchor_ids || []).length;
    const wrong = num(cycle.n_misaligned)
      ? ` ${cycle.n_misaligned} training ${cycle.n_misaligned === 1 ? 'image was' : 'images were'} answered wrong${shown ? `; ${shown} went to the drafter` : ''}.` : '';
    const cost = num(cycle.cost_usd) ? ` It cost $${cycle.cost_usd.toFixed(2)}.` : '';
    host.innerHTML = `${runNote(exp)}<p class="summary-cycle-note">${head}${scores}${wrong}${cost}</p>`;
  }

  // A label in words: AI or Photo instead of gen_ai or not_gen_ai.
  const word = (label) => window.rushStudyFormat.label(String(label ?? '—'));

  function voteChip(vote, truth) {
    const label = String(vote.label ?? '—');
    const model = judgeName(vote.model_id || vote.labeler_id);
    let cls = 'summary-vote';
    if (label === 'abstain') cls += ' summary-vote--abstain';
    else cls += String(label) === String(truth) ? ' summary-vote--right' : ' summary-vote--wrong';
    const conf = (vote.confidence === null || vote.confidence === undefined || !Number.isFinite(Number(vote.confidence))) ? '' : `${Math.round(Number(vote.confidence) * 100)}%`;
    const pair = (vote.is_boundary_between || []).map(String).join('↔');
    const title = `${vote.model_id || vote.labeler_id} answered ${word(label)}, ${conf ? `${conf} sure` : 'no confidence given'} · difficulty ${vote.difficulty ?? '—'}`
      + (vote.is_boundary ? ` · marked borderline${pair ? ` between ${pair}` : ''}` : '');
    return `<span class="${cls}" title="${esc(title)}"><span class="result-vote-model">${esc(model)}</span><span class="results-vh">: </span><strong class="result-vote-label">${esc(word(label))}</strong>${
      conf ? `<span class="results-vh"> · </span><span class="result-vote-conf">${esc(conf)}</span>` : ''}${
      vote.is_boundary ? `${ICON.boundary}<span class="results-vh"> boundary</span>` : ''}</span>`;
  }

  // Distinct policy nodes cited by any judge on this image, in first-seen order.
  function citedRules(row) {
    const seen = new Set();
    (row.votes || []).forEach((vote) => (vote.policy_citations || []).forEach((c) => { if (c) seen.add(String(c)); }));
    return [...seen];
  }

  // One dot per decisive vote. Filled dots are votes that differ from the reference.
  function degreeMark(d) {
    if (!d.decisive) return '';
    const dots = Array.from({ length: d.decisive }, (_, i) =>
      `<i class="${i < d.wrong ? 'is-wrong' : ''}"></i>`).join('');
    return `<span class="summary-degree" title="Judges whose answer differs from the expert label, of those that answered"><span class="summary-pips" aria-hidden="true">${dots}</span><span class="summary-degree-count">${d.wrong} of ${d.decisive} wrong</span></span>`;
  }

  // Keys the card lays out explicitly. Anything ELSE the parser kept from the
  // model reply falls through to a trailing "extra fields" strip, so a new
  // field in the output template shows up here without a UI change.
  // prepared_image_* is input provenance, not a model output — suppressed.
  const CARD_KEYS = new Set([
    'label', 'l2_label', 'confidence', 'difficulty', 'is_boundary',
    'is_boundary_between', 'justification', 'policy_citations',
    'policy_quotes', 'justification_too_long', 'input_tokens',
    'output_tokens', 'cost_usd', 'model_id', 'labeler_id'
  ]);

  function extraFields(vote) {
    return Object.entries(vote)
      .filter(([key, value]) => !CARD_KEYS.has(key) && !key.startsWith('prepared_image_')
        && value !== null && value !== undefined && value !== ''
        && !(Array.isArray(value) && !value.length))
      .map(([key, value]) => {
        const shown = Array.isArray(value) ? value.join(', ')
          : (typeof value === 'object' ? JSON.stringify(value) : value);
        return `<span class="summary-extra-field">${esc(key)}: ${esc(shown)}</span>`;
      }).join(' ');
  }

  // Rule and node ids are long dotted names. Offer the browser a place to
  // break after each dot and underscore, so a narrow card wraps them there
  // instead of in the middle of a word.
  function idText(value) {
    return esc(value).replace(/([._])(?=[^\s])/g, '$1<wbr>');
  }

  // A judge's prose names rule ids too. An id-like word (a letter first, at
  // least two dots or underscores inside) becomes one inline block: it moves
  // to the next line whole when it fits there, and only an id wider than the
  // line wraps, after a dot or underscore. Ordinary words, numbers and "e.g."
  // stay plain text. Punctuation that touches the id travels with it, because
  // a line may always break next to an inline block. The text is split first
  // and escaped piece by piece, so every step is linear in its length.
  const ID_LIKE = /^([A-Za-z][A-Za-z0-9]*(?:[._]+[A-Za-z0-9]+){2,})([._]*)$/;
  function proseText(value) {
    const parts = String(value ?? '').split(/([A-Za-z0-9._]+)/);
    for (let i = 1; i < parts.length; i += 2) {
      const match = ID_LIKE.exec(parts[i]);
      if (!match) continue;
      const before = /[(\[`'"*]{1,2}$/.exec(parts[i - 1].slice(-2));
      const after = /^[,;:!?)\]`'"*]{1,3}/.exec(parts[i + 1].slice(0, 3));
      const lead = before ? before[0] : '';
      let trail = match[2] + (after ? after[0] : '');
      if (lead) parts[i - 1] = parts[i - 1].slice(0, -lead.length);
      if (after) parts[i + 1] = parts[i + 1].slice(after[0].length);
      // A full stop after a closing quote or bracket ("`GA.x.y`." or
      // "(GA.x.y).") is a token of its own for the split. Keep it in the
      // block too, or it can stand alone at the start of the next line.
      if (after && parts[i + 1] === '' && /^\.+$/.test(parts[i + 2] || '')) {
        trail += parts[i + 2];
        parts[i + 2] = '';
      }
      parts[i] = { html: `<span class="summary-id-run">${esc(lead)}${idText(match[1])}${esc(trail)}</span>` };
    }
    return parts.map((part) => (typeof part === 'string' ? esc(part) : part.html)).join('');
  }

  function fact(term, value, wide = false) {
    return `<div${wide ? ' class="result-fact--wide"' : ''}><dt>${esc(term)}</dt><dd>${value}</dd></div>`;
  }

  function justificationCards(row) {
    const cards = (row.votes || []).map((vote) => {
      const label = String(vote.label ?? '—');
      const tone = label === 'abstain' ? 'abstain' : (label === String(row.sme_truth) ? 'right' : 'wrong');
      const fullId = String(vote.model_id || vote.labeler_id || 'model');
      const citations = (vote.policy_citations || []).map((c) =>
        `<span class="summary-citation"><span>${idText(c)}</span></span>`).join('');
      const quotes = (vote.policy_quotes || []).map((q) =>
        `<blockquote class="summary-policy-quote">${proseText(q)}</blockquote>`).join('');
      const pair = (vote.is_boundary_between || []).map(String).join(' ↔ ');
      const boundary = vote.is_boundary
        ? `<span class="summary-flag summary-flag--boundary">${ICON.boundary}Boundary ${esc(pair) || 'flagged'}</span>`
        : '<span class="result-quiet">No boundary flagged</span>';
      const conf = Number(vote.confidence);
      const hasConf = vote.confidence !== null && vote.confidence !== undefined && Number.isFinite(conf);
      const tokens = (vote.input_tokens || vote.output_tokens)
        ? `${esc(vote.input_tokens ?? '—')} in / ${esc(vote.output_tokens ?? '—')} out` : null;
      const facts = [
        fact('Confidence', hasConf
          ? `<span class="result-meter result-meter--${tone}" style="--v:${Math.max(0, Math.min(1, conf)).toFixed(3)}" aria-hidden="true"><i></i></span>${esc(vote.confidence)}`
          : esc(vote.confidence ?? '—')),
        fact('Difficulty', esc(vote.difficulty || '—')),
        fact('Boundary', boundary),
        vote.l2_label ? fact('Node', `<code>${idText(vote.l2_label)}</code>`, true) : '',
        tokens ? fact('Tokens', tokens) : '',
        vote.cost_usd ? fact('Cost', `$${Number(vote.cost_usd).toFixed(4)}`) : ''
      ].join('');
      const extras = extraFields(vote);
      return `<article class="summary-justification-card summary-justification-card--${tone}">
        <header>
          <h5 title="${esc(fullId)}">${esc(judgeName(fullId))}</h5>
          <span class="summary-vote summary-vote--${tone}"><span class="result-vote-model">said</span> <strong class="result-vote-label">${esc(word(label))}</strong></span>
        </header>
        <dl class="result-facts">${facts}</dl>
        ${vote.justification ? `<p class="summary-justification-text">${proseText(vote.justification)}</p>` : '<p class="hint">no justification returned</p>'}
        ${vote.justification_too_long ? '<p class="hint">justification_too_long: reply exceeded the ~1500-char budget (shown in full)</p>' : ''}
        ${citations ? `<div class="summary-cited"><span class="ui-kicker">Cited rules</span><div class="summary-cites">${citations}</div></div>` : ''}
        ${quotes}
        ${extras ? `<div class="summary-extra-fields">${extras}</div>` : ''}
      </article>`;
    }).join('');
    return `<div class="summary-justifications">${cards}</div>`;
  }

  const TYPE_LABEL = {
    all_agree: 'all judges right', model_vs_sme: 'some judges wrong',
    model_vs_model: 'judges split', consensus_wrong: 'all judges wrong'
  };
  const TYPE_TONE = { all_agree: 'good', model_vs_sme: 'warm', model_vs_model: 'cool', consensus_wrong: 'risk' };

  // How the loaded images split by agreement type: a thin bar with its counts beside it.
  function agreementBar(records, shown) {
    const order = ['consensus_wrong', 'model_vs_sme', 'model_vs_model', 'all_agree'];
    const counts = {};
    records.forEach((r) => { const t = r.misalignment_type || 'other'; counts[t] = (counts[t] || 0) + 1; });
    const parts = [...order.filter((t) => counts[t]), ...Object.keys(counts).filter((t) => !order.includes(t))];
    const name = (t) => TYPE_LABEL[t] || (t === 'other' ? 'unclassified' : t);
    const segments = parts.map((t) =>
      `<i class="result-seg result-seg--${TYPE_TONE[t] || 'none'}" style="flex-grow:${counts[t]}"></i>`).join('');
    const legend = parts.map((t) =>
      `<li><i class="result-dot result-dot--${TYPE_TONE[t] || 'none'}" aria-hidden="true"></i>${esc(name(t))} <strong>${counts[t]}</strong></li>`).join('');
    const total = records.length;
    const showing = shown === total
      ? `<strong>${total}</strong> image${total === 1 ? '' : 's'}`
      : `Showing <strong>${shown}</strong> of <strong>${total}</strong> images`;
    return `<div class="result-overview">
      <p class="result-count">${showing}</p>
      <div class="result-split">
        <div class="result-segbar" aria-hidden="true">${segments}</div>
        <ul class="result-legend" aria-label="Images by agreement type">${legend}</ul>
      </div>
      <p class="result-howto">Each card shows the right answer, what most judges said, and each judge’s answer with how sure it was. Wrong answers are red. ${ICON.boundary}<span class="results-vh">The square icon</span> marks an answer the judge called borderline. Open Details to read each judge’s reasoning.</p>
    </div>`;
  }

  // The pictures move into the new table. A photo may not be kept, so a new one could be loaded again.
  function draw(host, html) {
    const pictures = () => [...host.querySelectorAll('.result-thumb img')];
    const had = new Map(pictures().map((img) => [img.getAttribute('src'), img]));
    host.innerHTML = html;
    pictures().forEach((img) => img.replaceWith(had.get(img.getAttribute('src')) || img));
  }

  function renderTable() {
    const host = $('#summaryTable');
    if (!host) return;
    if (!state.records) {
      const toRun = '<a class="ui-btn ui-btn--primary" href="#loop">Open the Run page</a>';
      if (!state.list.length) {
        host.innerHTML = emptyState(ICON.runs, 'No runs for this dataset yet',
          'Start a run on the Run page. Each judge’s votes will be listed here for every iteration.', toRun);
      } else if (!state.exp) {
        host.innerHTML = emptyState(ICON.pick, 'Select a run', 'Its answers appear here.');
      } else if (state.recordsRunId) {
        host.innerHTML = emptyState(ICON.file, 'These answers are not on this server',
          'The run names them, but their file is missing. Try another iteration or another set of images.');
      } else {
        host.innerHTML = emptyState(ICON.pick, 'No answers are stored here', 'Pick another iteration or another set of images above.');
      }
      return;
    }
    const onlyMis = $('#summaryOnlyMisaligned')?.checked === true;
    let rows = state.records;
    if (onlyMis) rows = rows.filter((r) => r.misalignment_type && r.misalignment_type !== 'all_agree');
    const ranked = rows.map((r) => ({ r, d: degreeOf(r) })).sort((a, b) => (
      (b.d.majorityWrong - a.d.majorityWrong)
      || ((b.d.decisive ? b.d.wrong / b.d.decisive : 0) - (a.d.decisive ? a.d.wrong / a.d.decisive : 0))
      || String(a.r.image_id).localeCompare(String(b.r.image_id))
    ));
    if (!state.records.length) {
      host.innerHTML = emptyState(ICON.file, 'No images here', 'Pick another iteration or another set of images above.');
      return;
    }
    const overview = agreementBar(state.records, ranked.length);
    if (!ranked.length) {
      host.innerHTML = `${overview}${emptyState(ICON.filter, 'Every judge was right',
        'No judge got any of these images wrong.',
        '<button type="button" class="ui-btn" data-summary-show-all>Show all images</button>')}`;
      host.querySelector('[data-summary-show-all]')?.addEventListener('click', () => {
        const box = $('#summaryOnlyMisaligned');
        if (box) box.checked = false;
        renderTable();
        box?.focus({ preventScroll: true });
      });
      return;
    }
    // A judge can leave an image open, for example when its provider refuses the photo.
    const idOf = (v) => v.model_id || v.labeler_id;
    const asked = [...new Set(state.records.flatMap((r) => (r.votes || []).map(idOf)))];
    const open = (r) => asked.filter((id) => !(r.votes || []).some((v) => idOf(v) === id)).map((id) =>
      `<span class="summary-vote summary-vote--abstain" title="No usable answer to this image"><span class="result-vote-model">${esc(judgeName(id))}</span><span class="results-vh">: </span><strong class="result-vote-label">no answer</strong></span>`);
    const body = ranked.slice(0, state.limit).map(({ r, d }) => {
      const expanded = state.expanded.has(r.image_id);
      const img = r.repo_rel_path
        ? `<button type="button" class="result-thumb" data-summary-evidence="${esc(r.image_id)}" aria-label="Full evidence for ${esc(r.image_id)}" title="Open the full record for this image"><img src="${window.rushStudyFormat.pictureUrl(r.repo_rel_path)}" alt="" loading="lazy" /></button>`
        : '';
      const votes = [...(r.votes || []).map((v) => voteChip(v, r.sme_truth)), ...open(r)].join(' ');
      const rules = citedRules(r);
      const cites = rules.length
        ? `<div class="summary-cites" title="Policy rules cited by the judges"><span class="summary-cites-label">Cites<span class="results-vh"> rules: </span></span>${rules.map((c) => `<span class="summary-citation"><span>${idText(c)}</span></span>`).join(' ')}</div>`
        : '';
      const majority = majorityLabel(r);
      const majorityTone = majority === 'tie' ? 'tie' : (majority === '—' ? 'none' : (String(majority) === String(r.sme_truth) ? '' : 'wrong'));
      const tone = d.majorityWrong ? 'summary-row--majority-wrong' : (d.wrong ? 'summary-row--split' : '');
      const type = r.misalignment_type;
      const row = `<tr class="result-entry ${tone}">
        <td data-field="" data-col="image">${img}<span class="hint result-id">${esc(r.image_id)}</span></td>
        <td data-field="Right answer" data-col="truth">${labelToken(word(r.sme_truth))}</td>
        <td data-field="Majority" data-col="majority">${majorityTone === 'none' ? '<span class="result-none">—</span>' : labelToken(word(majority), majorityTone)}</td>
        <td data-field="Judge responses" data-col="votes"><div class="summary-votes">${votes}</div>${cites}</td>
        <td data-field="Agreement" data-col="type">${type ? `<span class="ui-chip ui-chip--dot summary-type ${type === 'all_agree' ? 'summary-type--agree' : `ui-chip--${TYPE_TONE[type] || 'none'}`}">${esc(TYPE_LABEL[type] || type)}</span>` : ''}${degreeMark(d)}${!type && !d.decisive ? '<span class="result-none">—</span>' : ''}</td>
        <td data-field="" data-col="expand"><button type="button" class="experiment-detail-toggle" data-image="${esc(r.image_id)}" aria-label="Judge responses for ${esc(r.image_id)}" aria-expanded="${expanded}">${expanded ? 'Close' : 'Details'}${ICON.chevron}</button></td>
      </tr>`;
      const detail = expanded
        ? `<tr class="result-detail${state.opened === r.image_id ? ' is-new' : ''}"><td colspan="6">${justificationCards(r)}</td></tr>`
        : '';
      return row + detail;
    }).join('');
    state.opened = null;
    draw(host, `${overview}
      <div class="summary-table-wrap"><table class="summary-table" aria-label="Judge responses by image">
        <thead><tr>
          <th scope="col">Image</th><th scope="col">Right answer</th><th scope="col" title="What most judges answered">Majority</th>
          <th scope="col">What each judge said</th>
          <th scope="col" title="How many judges were wrong">Agreement</th><th scope="col"><span class="results-vh">Details</span></th>
        </tr></thead>
        <tbody>${body}</tbody>
      </table></div>${ranked.length > state.limit ? `<button type="button" class="ui-btn summary-more" data-summary-more>Show ${Math.min(PAGE, ranked.length - state.limit)} more of ${ranked.length - state.limit}</button>` : ''}`);
    host.querySelector('[data-summary-more]')?.addEventListener('click', () => {
      const next = state.limit;
      state.limit += PAGE;
      renderTable();
      host.querySelectorAll('.experiment-detail-toggle[data-image]')[next]?.focus({ preventScroll: true });
    });
    host.querySelectorAll('.experiment-detail-toggle').forEach((button) => {
      button.addEventListener('click', () => {
        const id = button.dataset.image;
        if (state.expanded.has(id)) state.expanded.delete(id);
        else { state.expanded.add(id); state.opened = id; }
        renderTable();
        [...host.querySelectorAll('[data-image]')].find(el => el.dataset.image === id)
          ?.focus({ preventScroll: true });
      });
    });
    // Thumbnail -> the full-evidence drawer, with the same record this row shows.
    host.querySelectorAll('[data-summary-evidence]').forEach((button) => {
      button.addEventListener('click', () => {
        const record = (state.records || []).find((r) => String(r.image_id) === button.dataset.summaryEvidence);
        if (!record || typeof window.rushShowEvidence !== 'function') return;
        window.rushShowEvidence({ ...record, run_id: state.recordsRunId });
      });
    });
  }

  function renderAll() {
    renderCycleCard();
    renderTable();
  }

  // ---- init -----------------------------------------------------------------

  function init() {
    if (!$('#summary')) return;
    $('#summaryRunSelect')?.addEventListener('change', (event) => loadExperiment(event.target.value));
    $('#summaryCycleSelect')?.addEventListener('change', () => { populateEvalSelect(); loadRecords(); });
    $('#summaryEvalSelect')?.addEventListener('change', () => loadRecords());
    $('#summaryOnlyMisaligned')?.addEventListener('change', () => { state.limit = PAGE; renderTable(); });
    $('#summaryRefresh')?.addEventListener('click', () => { state.asked = null; loadRuns(); });
    // Loads the first time the view is opened, never before: the answers of one run can be over 10 MB.
    const open = () => document.body.classList.contains('view-summary');
    window.addEventListener('rush-api-catalog', () => { if (open() || state.list.length) loadRuns(); });
    window.addEventListener('rush-view-changed', (event) => {
      if (event.detail?.view === 'summary' && !state.list.length) loadRuns();
    });
    if (open()) loadRuns();
  }

  if (typeof window.rushApiOnReady === 'function') {
    window.rushApiOnReady(() => init());
  } else {
    document.addEventListener('DOMContentLoaded', init);
  }
})();

// Adjudication queue — the cross-run SME re-adjudication list.
// Ranked by the four-tier importance (see the About tab for the formalism):
//   T1 misaligned + high LLM-consensus  (unanimous & wrong — the worst)
//   T2 misaligned + low  LLM-consensus
//   T3 aligned    + low  LLM-consensus
//   T4 aligned    + high LLM-consensus  (the ideal state)
// Two DISTINCT signals drive it: SME agreement (LLM<->human) and LLM
// consensus (LLM<->LLM, SME-blind). Every column is click-sortable.
// Data: GET /api/adjudication?area=... (live runs only; dry runs excluded).
(() => {
  const $ = (sel) => document.querySelector(sel);
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[ch]);

  // Floating metric tooltip: a fixed-position bubble on any [data-tip] element.
  // Fixed positioning escapes the table's horizontal-scroll container, which
  // (per the overflow spec) would clip a CSS ::after tooltip on both axes.
  (function initTips() {
    let tip = null;
    const show = (el) => {
      const text = el.getAttribute('data-tip');
      if (!text) return;
      if (!tip) { tip = document.createElement('div'); tip.className = 'rush-tip'; document.body.appendChild(tip); }
      tip.textContent = text;
      tip.style.display = 'block';
      const r = el.getBoundingClientRect();
      const w = tip.offsetWidth, h = tip.offsetHeight;
      // Clamp fully on-screen (max after min, so a narrow viewport can't push it negative).
      const left = Math.max(8, Math.min(r.left, window.innerWidth - w - 8));
      let top = r.bottom + 6;
      if (top + h > window.innerHeight - 8) top = r.top - h - 6; // flip above near the bottom edge
      top = Math.max(8, top);
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    };
    const hide = () => { if (tip) tip.style.display = 'none'; };
    document.addEventListener('mouseover', (e) => {
      const el = e.target.closest && e.target.closest('[data-tip]');
      if (el) show(el);
    });
    document.addEventListener('mouseout', (e) => {
      if (e.target.closest && e.target.closest('[data-tip]')) hide();
    });
    document.addEventListener('click', hide, true); // dismiss on any click (e.g. sorting)
  })();

  // One page of rows at a time: every row carries a thumbnail <img>, so an
  // unpaged 500-item queue means 500 image fetches on open. 100/page bounds it.
  // 25 a page.
  const PAGE_SIZE = 25;

  const state = {
    items: null,
    heldOut: 0,            // flagged benchmark images, which stay out of review
    loaded: false,
    loadToken: 0,
    expanded: new Set(),
    opened: null,          // row opened by the last click, so only it animates in
    sortKey: 'importance',
    sortDir: -1,           // -1 desc, +1 asc
    hideResolved: false,
    page: 0,               // 0-based page into the sorted+filtered list
    busy: null             // key currently posting a review
  };

  function activeArea() {
    const demo = typeof window.rushActiveDemo === 'function' ? window.rushActiveDemo() : null;
    return demo?.policyGraph?.area || 'Generative_AI';
  }

  function setStatus(text) {
    const el = $('#adjudicateStatusLine');
    if (el) el.textContent = text || '';
  }

  const fmt = (value, digits = 2) => (
    (value === null || value === undefined || Number.isNaN(value)) ? '—' : Number(value).toFixed(digits)
  );
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

  function difficultyWord(score) {
    if (!isNum(score)) return '—';
    if (score >= 0.75) return 'high';
    if (score >= 0.25) return 'medium';
    return 'low';
  }

  const ICON = {
    chevron: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>',
    boundary: '<svg class="glyph result-boundary-icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="3.5" width="12" height="12" rx="2.5"/><rect x="8.5" y="8.5" width="12" height="12" rx="2.5"/></svg>',
    inbox: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 13.5 6 5.6A2 2 0 0 1 7.9 4h8.2A2 2 0 0 1 18 5.6l2.5 7.9v4.5a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2zm0 0h5l1 2.5h5l1-2.5h5"/></svg>',
    done: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="m8.5 12.2 2.4 2.4 4.7-5"/></svg>',
    offline: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8v5m0 3.5v.5M4.5 19h15a1.5 1.5 0 0 0 1.3-2.25l-7.5-13a1.5 1.5 0 0 0-2.6 0l-7.5 13A1.5 1.5 0 0 0 4.5 19Z"/></svg>',
    expand: '<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 4h6v6m0-6-7 7M10 20H4v-6m0 6 7-7"/></svg>'
  };

  // A designed empty state. `action` is optional trusted markup (a link or button).
  function emptyState(icon, title, text, action = '') {
    return `<div class="ui-empty results-empty">${icon}<strong>${esc(title)}</strong><p>${esc(text)}</p>${action}</div>`;
  }

  // A reference or majority label. Labels can be a digit or a longer class name.
  function labelToken(value, tone = '') {
    return `<span class="result-label${tone ? ` result-label--${tone}` : ''}">${esc(value)}</span>`;
  }

  // The four tiers in words, most doubtful label first.
  const TIER_LABEL = {
    1: 'Most judges disagree with the label', 2: 'Judges split, the label is in doubt',
    3: 'Judges split, the label holds', 4: 'Most judges agree with the label'
  };
  const TIER_WORD = { 1: 'most disagree', 2: 'split, in doubt', 3: 'split, holds', 4: 'most agree' };
  const word = (label) => window.rushStudyFormat.label(String(label ?? '—'));

  function tierBadge(tier) {
    if (!tier) return '—';
    return `<span class="adjudicate-tier adjudicate-tier--${tier}" title="${esc(TIER_LABEL[tier] || '')}">${esc(TIER_WORD[tier] || tier)}</span>`;
  }

  const RESOLUTION_LABEL = {
    open: 'to check', uncertain: 'uncertain',
    confirmed: 'label confirmed', overturned: 'label changed'
  };
  // The chip names the state. What the SMEs did sits on a quiet line beneath
  // it, which may wrap, so a long status never widens the table.
  const RESOLUTION_CHIP = { confirmed: 'label confirmed', overturned: 'label changed' };
  function resolutionBadge(item) {
    const r = item.review || {};
    const res = r.resolution || 'open';
    const m = r.sme_confirmations;
    const notes = [];
    if (res === 'confirmed') notes.push(`by ${esc(m || 1)} expert${(m || 1) === 1 ? '' : 's'}`);
    if (res === 'overturned' && r.overturned_from != null) {
      notes.push(`${esc(r.overturned_from)} <span aria-hidden="true">→</span><span class="results-vh"> to </span> ${esc(r.effective_label ?? '')}`);
    }
    // Resolved = ≥2 SMEs agree; a lone overturn (m=1) still needs a 2nd SME.
    if (!r.resolved && res === 'overturned') notes.push('needs a second expert');
    const cls = res + (r.resolved ? ' adjudicate-res--done' : '');
    return `<span class="adjudicate-res adjudicate-res--${cls}" title="human confidence ${fmt(item.agg?.human_confidence)} · ${m || 1} expert(s)">${RESOLUTION_CHIP[res] || RESOLUTION_LABEL[res] || res}</span>${
      notes.length ? `<span class="adjudicate-res-note">${notes.join(' · ')}</span>` : ''}`;
  }

  // The tier to show: the re-scored tier after an overturn (which may differ
  // from the historical worst_tier), else the worst tier the item ever hit.
  function currentTier(item) {
    return item.agg?.recomputed?.tier ?? item.agg?.worst_tier;
  }

  // Distinct SME-truth / effective labels seen in the queue — the overturn picker.
  function classOptions() {
    const set = new Set();
    (state.items || []).forEach((it) => {
      if (it.sme_truth !== undefined && it.sme_truth !== null) set.add(String(it.sme_truth));
      const eff = it.review?.effective_label;
      if (eff !== undefined && eff !== null) set.add(String(eff));
    });
    return [...set].sort();
  }

  // --- columns: every one is click-sortable ---------------------------------
  // get() returns the sort value (null sorts last); cell() renders the td.
  // dir is the default direction when the column is first clicked.
  const COLUMNS = [
    { key: 'image', label: 'Image', dir: 1, get: (it) => String(it.image_id || ''),
      cell: (it) => {
        const img = it.repo_rel_path
          ? `<button type="button" class="result-thumb" data-evidence-key="${esc(it.key || it.image_id)}" aria-label="Full evidence for ${esc(it.image_id)}" title="Open the full record: each judge’s vote, confidence, difficulty and boundary flag"><img src="/api/thumbnail?path=${encodeURIComponent(it.repo_rel_path)}" alt="" loading="lazy" class="adjudicate-thumb" /></button>` : '';
        return `<td>${img}<span class="result-id"><span class="result-id-name">${esc(it.image_id)}</span></span></td>`;
      } },
    { key: 'tier', label: 'What the judges say', dir: 1, get: (it) => currentTier(it) ?? 9,
      title: 'From the run where the label looked most doubtful, or scored again after an expert changed it',
      cell: (it) => `<td>${tierBadge(currentTier(it))}</td>` },
    { key: 'truth', label: 'Label', dir: 1, get: (it) => String(it.sme_truth || ''),
      title: 'The answer that counts as right today',
      cell: (it) => `<td>${labelToken(word(it.sme_truth))}</td>` },
    { key: 'sme', label: 'Judges who back it', dir: 1, get: (it) => it.agg?.sme_fraction,
      title: 'How many judges gave the same answer as the label',
      cell: (it) => {
        const s = (it.latest || {}).sme_agreement || {};
        const frac = it.agg?.sme_fraction;
        const md = s.decisive ? `${s.n_agree} of ${s.decisive}` : '—';
        return `<td class="${isNum(frac) && frac < 0.5 ? 'adjudicate-misaligned' : ''}"><span class="result-ratio">${md}</span></td>`;
      } },
    { key: 'consensus', label: 'Majority', dir: -1, get: (it) => it.agg?.consensus_fraction,
      title: 'The most common answer and how many judges gave it',
      cell: (it) => {
        const latest = it.latest || {};
        const c = latest.consensus || {};
        const frac = it.agg?.consensus_fraction;
        const md = c.decisive ? `${c.majority_count} of ${c.decisive}${c.tie ? ', tie' : ''}` : '—';
        // The label the panel majority chose in the latest run, beside how many judges chose it.
        const majority = latest.majority_label;
        const hasMajority = majority !== null && majority !== undefined && majority !== '';
        const token = hasMajority
          ? labelToken(word(majority), String(majority) === String(it.sme_truth) ? '' : 'wrong') : '';
        return `<td>${token ? `<span class="results-vh">Most judges said </span>${token} ` : ''}<span class="result-ratio">${md}</span></td>`;
      } },
    { key: 'conf', label: 'Confidence', dir: -1, get: (it) => it.agg?.avg_confidence,
      title: 'How sure the judges said they were, on average',
      cell: (it) => `<td>${fmt(it.agg?.avg_confidence)}</td>` },
    { key: 'difficulty', label: 'Difficulty', dir: -1, get: (it) => it.agg?.difficulty_score,
      title: 'How hard the judges found the image, on average',
      cell: (it) => `<td>${difficultyWord(it.agg?.difficulty_score)} <span class="hint">${fmt(it.agg?.difficulty_score)}</span></td>` },
    { key: 'boundary', label: 'Called borderline', dir: -1, get: (it) => it.agg?.boundary_rate,
      title: 'Share of judges who called the image borderline',
      cell: (it) => `<td>${fmt(it.agg?.boundary_rate)}${it.agg?.any_boundary ? ` <span class="summary-flag summary-flag--boundary" title="≥1 judge flagged a boundary">${ICON.boundary}<span class="results-vh">boundary flagged</span></span>` : ''}</td>` },
    { key: 'grad', label: 'How wrong', dir: -1, get: (it) => it.agg?.grad_magnitude,
      title: 'Near 1 when judges were sure of a wrong answer',
      cell: (it) => `<td>${fmt(it.agg?.grad_magnitude)}</td>` },
    { key: 'importance', label: 'Priority', dir: -1,
      get: (it) => (it.agg?.effective_importance ?? it.agg?.importance),
      title: 'What to check first. A label an expert has confirmed or changed drops down.',
      cell: (it, exp, ctx) => {
        const eff = it.agg?.effective_importance ?? it.agg?.importance;
        const raw = it.agg?.importance;
        const faded = it.review && it.review.resolution !== 'open' && it.review.resolution !== 'uncertain';
        // The bar is the item's importance as a share of the highest importance in the queue.
        const share = isNum(eff) && ctx?.maxImportance > 0 ? Math.max(0, Math.min(1, eff / ctx.maxImportance)) : 0;
        return `<td title="${faded ? `${fmt(raw, 3)} before an expert looked` : ''}"><span class="result-meter" style="--v:${share.toFixed(3)}" aria-hidden="true"><i></i></span><strong class="results-vh">${fmt(eff, 3)}</strong></td>`;
      } },
    { key: 'runs', label: 'Seen in', dir: -1, get: (it) => it.n_runs || 0,
      title: 'The runs in which a judge differed from the label',
      cell: (it) => {
        const runs = it.runs || [];
        const chips = runs.map(runChip).join(' ');
        return runs.length > 1
          ? `<td><details><summary>${runs.length} runs</summary><div class="adjudicate-run-list">${chips}</div></details></td>`
          : `<td>${chips}</td>`;
      } },
    { key: 'status', label: 'Status', dir: 1, get: (it) => it.review?.resolution || 'open',
      title: 'What an expert decided about the label',
      cell: (it) => `<td>${(it.review?.resolution || 'open') === 'open' && !it.review?.count ? '' : resolutionBadge(it)}</td>` },
    { key: 'expand', label: '', sortable: false,
      cell: (it, exp) => `<td><button type="button" class="experiment-detail-toggle" data-key="${esc(it.key || it.image_id)}" aria-label="Review ${esc(it.image_id)}" aria-expanded="${exp}">${exp ? 'Close' : 'Review'}${ICON.chevron}</button></td>` }
  ];

  // July and December each count their runs from 1, so a number alone can name two runs.
  function runName(run) {
    const day = new Date(run.started_at || '');
    const when = Number.isNaN(day.getTime()) ? '' : ` ${day.toLocaleString('en-US', { month: 'short', day: 'numeric' })}`;
    return `#${run.run_number ?? '?'}${when}`;
  }

  function runChip(run) {
    const where = run.kind === 'train' ? (run.k == null ? 'train' : `k${run.k} train`)
      : run.kind === 'test' ? 'test' : run.kind;
    const title = `${run.policy || ''} · ${run.misalignment_type || ''} · majority ${run.majority_label ?? 'tie'}`;
    return `<span class="adjudicate-run-chip" title="${esc(title)}">${esc(runName(run))} · ${esc(where)}</span>`;
  }

  function voteChips(votes, truth) {
    return (votes || []).map((v) => {
      const label = String(v.label ?? '—');
      let cls = 'summary-vote';
      if (label === 'abstain') cls += ' summary-vote--abstain';
      else cls += label === String(truth) ? ' summary-vote--right' : ' summary-vote--wrong';
      const conf = (v.confidence === null || v.confidence === undefined) ? '' : `${Math.round(Number(v.confidence) * 100)}%`;
      const model = window.rushStudyFormat.readerName(v.model);
      const title = `${v.model}${v.difficulty ? ` · difficulty ${v.difficulty}` : ''}${v.is_boundary ? ' · called borderline' : ''}`;
      return `<span class="${cls}" title="${esc(title)}"><span class="result-vote-model">${esc(model)}</span><span class="results-vh">: </span><strong class="result-vote-label">${esc(word(label))}</strong>${
        conf ? `<span class="results-vh"> · </span><span class="result-vote-conf">${esc(conf)}</span>` : ''}${
        v.is_boundary ? `${ICON.boundary}<span class="results-vh"> boundary</span>` : ''}</span>`;
    }).join(' ');
  }

  const fact = (term, value) => `<div><dt>${esc(term)}</dt><dd>${value}</dd></div>`;

  function detailBlock(item) {
    const runs = (item.runs || []).map((run) => {
      const c = run.consensus || {};
      const s = run.sme_agreement || {};
      const grad = run.gradient || {};
      const imp = run.importance || {};
      const where = `${esc(run.kind)}${run.k !== null && run.k !== undefined ? ` · ${run.k ? `iteration ${esc(run.k)}` : 'start'}` : ''}`;
      const facts = [
        fact('The judges had', esc(run.policy === 'v0.0' ? 'the simple question' : /^v0\./.test(run.policy) ? 'rules from an AI draft' : run.policy ? 'learned rules' : '—')),
        fact('Back the label', `${esc(s.n_agree ?? '—')}/${esc(s.decisive ?? '—')}`),
        fact('Same answer', `${esc(c.majority_count ?? '—')}/${esc(c.decisive ?? '—')}${c.tie ? ' tie' : ''}`),
        fact('Confidence', fmt(run.avg_confidence)),
        fact('Difficulty', difficultyWord(run.difficulty_score)),
        fact('How wrong', fmt(grad.avg_magnitude)),
        fact('Priority', fmt(imp.readjudication, 3))
      ].join('');
      return `<article class="adjudicate-detail">
        <header><h5>Run ${esc(runName(run))}</h5><span class="adjudicate-run-chip">${where}</span><span class="hint adjudicate-run-id">${esc(run.run_id ?? '')}</span></header>
        <dl class="result-facts">${facts}</dl>
        <div class="summary-votes">${voteChips(run.votes, item.sme_truth)}</div>
      </article>`;
    }).join('');
    const count = (item.runs || []).length;
    return `<div class="review-panel">
      <section class="review-evidence" aria-label="Votes by run">
        <p class="ui-kicker">${count === 1 ? 'Votes in the run that flagged this image' : `Votes in the ${count} runs that flagged this image`}</p>
        ${runs || '<p class="hint">no per-run evidence recorded</p>'}
      </section>
      ${actionPanel(item)}
    </div>`;
  }

  function actionPanel(item) {
    const key = item.key || item.image_id;
    const busy = state.busy === key;
    const majority = (item.latest || {}).majority_label;
    const opts = classOptions().map((c) =>
      `<option value="${esc(c)}"${String(c) === String(majority) ? ' selected' : ''}>${esc(word(c))}</option>`).join('');
    const r = item.review || {};
    const done = r.count
      ? `<span class="hint">${r.count} decision${r.count === 1 ? '' : 's'} so far, the last one: ${esc(RESOLUTION_LABEL[r.resolution] || r.resolution)}${r.resolution === 'overturned' ? ` (${esc(word(r.overturned_from ?? ''))} → ${esc(word(r.effective_label ?? ''))})` : ''}</span>`
      : '';
    const hasMajority = majority !== null && majority !== undefined && majority !== '';
    const preview = item.repo_rel_path
      ? `<button type="button" class="result-thumb review-preview" data-evidence-key="${esc(key)}" aria-label="Full evidence for ${esc(item.image_id)}" title="Open the full record for this image"><img src="/api/thumbnail?path=${encodeURIComponent(item.repo_rel_path)}" alt="" loading="lazy" />${ICON.expand}</button>`
      : '';
    return `<aside class="adjudicate-action" data-action-key="${esc(key)}" aria-label="Check the label of ${esc(item.image_id)}">
      <div class="review-head">
        ${preview}
        <div class="review-head-copy">
          <strong>Is the label right?</strong>
          <div class="review-compare">
            <span class="review-compare-item"><span class="ui-kicker">Label</span>${labelToken(word(item.sme_truth))}</span>
            <span class="review-compare-item"><span class="ui-kicker">Most judges said</span>${labelToken(hasMajority ? word(majority) : 'tie', hasMajority ? (String(majority) === String(item.sme_truth) ? '' : 'wrong') : 'tie')}</span>
          </div>
        </div>
      </div>
      <div class="adjudicate-action-row">
        <div class="review-choice">
          <button type="button" class="adjudicate-btn adjudicate-btn--confirm" data-verdict="confirm" ${busy ? 'disabled' : ''} title="The label is right.">Keep “${esc(word(item.sme_truth))}”</button>
          <span class="hint">The label is right.</span>
        </div>
        <div class="review-choice">
          <span class="adjudicate-overturn">
            <button type="button" class="adjudicate-btn adjudicate-btn--overturn" data-verdict="overturn" ${busy ? 'disabled' : ''} title="The label is wrong. The judges are scored again.">Change it to</button>
            <select class="adjudicate-newlabel" aria-label="New label">${opts}</select>
          </span>
          <span class="hint">The label is wrong. The judges are scored again.</span>
        </div>
        <div class="review-choice">
          <button type="button" class="adjudicate-btn adjudicate-btn--uncertain" data-verdict="uncertain" ${busy ? 'disabled' : ''} title="Another expert should look. It stays in the list.">Uncertain</button>
          <span class="hint">Another expert should look. It stays in the list.</span>
        </div>
        ${busy ? '<span class="hint review-state" role="status">saving…</span>' : (done ? `<div class="review-state">${done}</div>` : '')}
      </div>
    </aside>`;
  }

  async function postReview(item, verdict, newLabel) {
    const key = item.key || item.image_id;
    state.busy = key;
    render();
    try {
      const payload = {
        area: item.area || activeArea(), key, image_id: item.image_id,
        verdict, prior_truth: item.sme_truth
      };
      if (verdict === 'overturn') payload.new_label = newLabel;
      const res = await window.rushApiPostJson('/api/adjudication/review', payload);
      if (res?.queue?.items) {
        state.items = res.queue.items.filter(inScope);
        setStatus(`${queueSize()} · recorded ${verdict}`);
      } else {
        await loadQueue();
      }
    } catch (err) {
      setStatus(`Review failed: ${err?.message || err}`);
    } finally {
      state.busy = null;
      render();
    }
  }

  // Images that a run of the scope on show put in doubt (demos.js: the current runs, or the archive).
  const inScope = (item) => item.runs.some((run) => window.rushRunPicker.inScope(run));
  const queueSize = () => `${state.items.length} image${state.items.length === 1 ? '' : 's'}`;

  async function loadQueue() {
    // The hidden-rule test sets its labels by a fixed rule, so no answer there questions a label.
    if (window.rushActiveDemo?.().task === 'flag') {
      $('#adjudicateTable').innerHTML = emptyState(ICON.done, 'No labels to review here',
        'A fixed rule sets the labels of this test, so a disagreement is always the judge’s mistake.');
      return;
    }
    const token = ++state.loadToken;
    setStatus('Loading…');
    if (!state.items) render();
    let payload;
    try {
      payload = await window.rushApiGetJson(`/api/adjudication?area=${encodeURIComponent(activeArea())}`);
    } catch (err) {
      if (token === state.loadToken) {
        setStatus('The server did not answer.');
        const host = $('#adjudicateTable');
        if (host && !state.items) {
          host.innerHTML = emptyState(ICON.offline, 'The list could not be loaded',
            'The server did not answer. Press Refresh to try again.');
        }
      }
      return;
    }
    if (token !== state.loadToken) return;
    state.items = (payload?.items || []).filter(inScope);
    state.heldOut = payload?.n_benchmark_held_out || 0;
    state.loaded = true;
    state.expanded.clear();
    state.page = 0;
    setStatus(queueSize());
    render();
  }

  function comparator() {
    const col = COLUMNS.find((c) => c.key === state.sortKey) || COLUMNS.find((c) => c.key === 'importance');
    const dir = state.sortDir;
    return (a, b) => {
      const va = col.get ? col.get(a) : null;
      const vb = col.get ? col.get(b) : null;
      const na = va === null || va === undefined || (typeof va === 'number' && Number.isNaN(va));
      const nb = vb === null || vb === undefined || (typeof vb === 'number' && Number.isNaN(vb));
      if (na && nb) return String(a.image_id).localeCompare(String(b.image_id));
      if (na) return 1;   // nulls always last, both directions
      if (nb) return -1;
      if (va < vb) return -1 * dir;
      if (va > vb) return 1 * dir;
      return String(a.image_id).localeCompare(String(b.image_id));
    };
  }

  // A re-render replaces the table. These two keep the keyboard user on the
  // control they were using instead of dropping focus back to the page.
  function rememberFocus(host) {
    const el = document.activeElement;
    if (!el || el === document.body || !host.contains(el)) return null;
    return {
      id: el.id || '',
      sort: el.dataset.sort || '',
      toggleKey: el.classList.contains('experiment-detail-toggle') ? (el.dataset.key || '') : '',
      evidenceKey: el.dataset.evidenceKey || '',
      preview: el.classList.contains('review-preview'),
      pager: !!el.closest('.adjudicate-pager'),
      page: el.dataset.page,
      pageDelta: el.dataset.pageDelta
    };
  }

  function restoreFocus(host, was) {
    if (!was || host.contains(document.activeElement)) return;
    const all = (selector) => [...host.querySelectorAll(selector)];
    let el = null;
    if (was.id) el = document.getElementById(was.id);
    else if (was.sort) el = all('th[data-sort]').find((th) => th.dataset.sort === was.sort);
    else if (was.toggleKey) el = all('.experiment-detail-toggle').find((b) => b.dataset.key === was.toggleKey);
    else if (was.evidenceKey) {
      el = all('[data-evidence-key]').find((b) => b.dataset.evidenceKey === was.evidenceKey
        && b.classList.contains('review-preview') === was.preview);
    } else if (was.pager) {
      // The view returns to the top of the table, so focus goes to the top pager.
      const pager = host.querySelector('.adjudicate-pager');
      el = (was.pageDelta !== undefined && pager?.querySelector(`[data-page-delta="${was.pageDelta}"]:not(:disabled)`))
        || pager?.querySelector('[aria-current="page"]');
    }
    if (el && host.contains(el)) el.focus({ preventScroll: true });
  }

  function render() {
    const host = $('#adjudicateTable');
    const summaryHost = $('#adjudicateSummary');
    if (!host) return;
    const focusWas = rememberFocus(host);
    try { renderInto(host, summaryHost); } finally { restoreFocus(host, focusWas); }
  }

  function renderInto(host, summaryHost) {
    if (!state.items) {
      host.innerHTML = `<div class="results-skeleton" role="status"><span class="results-vh">Loading…</span>${
        '<span class="ui-skeleton" aria-hidden="true"></span>'.repeat(5)}</div>`;
      return;
    }
    // Resolved = the backend's ≥2-SME flag (a lone overturn stays open).
    const isResolved = (it) => !!(it.review && it.review.resolved);
    if (summaryHost) {
      const byTier = (t) => state.items.filter((it) => currentTier(it) === t && !isResolved(it)).length;
      const resolved = state.items.filter(isResolved).length;
      const open = state.items.length - resolved;
      const tiers = [1, 2, 3, 4].map((t) => [t, byTier(t)]);
      // Open items by tier: a thin bar with each tier's count beside it.
      const tierBar = open
        ? `<div class="result-split adjudicate-tier-split">
            <span class="ui-kicker">What the judges say about these labels</span>
            <div class="result-segbar" aria-hidden="true">${tiers.filter(([, n]) => n).map(([t, n]) =>
              `<i class="result-seg result-seg--tier${t}" style="flex-grow:${n}"></i>`).join('')}</div>
            <ul class="result-legend" aria-label="What the judges say about these labels">${tiers.filter(([, n]) => n).map(([t, n]) =>
              `<li><i class="result-dot result-dot--tier${t}" aria-hidden="true"></i>${esc(TIER_LABEL[t])} <strong>${n}</strong></li>`).join('')}</ul>
          </div>`
        : '';
      // One sentence instead of five tiles; the tier bar below carries the per-tier counts.
      const flagged = state.items.filter((it) => it.agg?.any_boundary && !isResolved(it)).length;
      summaryHost.innerHTML = `<p class="adjudicate-stat-line"><strong>${open}</strong> to check${resolved ? `, <strong>${resolved}</strong> settled by experts` : ''}.`
        + `${flagged ? ` <strong>${flagged}</strong> of them were called borderline by a judge.` : ''}${state.heldOut && window.rushArchive ? ` ${state.heldOut} benchmark images are left out, so that they stay unseen.` : ''}</p>${tierBar}`;
    }
    if (!state.items.length) {
      host.innerHTML = emptyState(ICON.inbox, 'Nothing to check',
        'Images where a judge differs from the label will appear here.',
        '<a class="ui-btn ui-btn--primary" href="#loop">Open the Run page</a>');
      return;
    }
    let items = [...state.items];
    if (state.hideResolved) items = items.filter((it) => !isResolved(it));
    items.sort(comparator());
    if (!items.length) {
      host.innerHTML = emptyState(ICON.done, 'Every label is settled',
        'Clear “Hide settled” to see them.',
        '<button type="button" class="ui-btn" data-show-resolved>Show settled images</button>');
      host.querySelector('[data-show-resolved]')?.addEventListener('click', () => {
        const box = $('#adjudicateHideResolved');
        if (box) box.checked = false;
        state.hideResolved = false;
        state.page = 0;
        render();
        box?.focus({ preventScroll: true });
      });
      return;
    }
    // Page AFTER sort+filter so page 1 is always the current top of the rank.
    const pages = Math.max(1, Math.ceil(items.length / PAGE_SIZE));
    state.page = Math.min(Math.max(0, state.page), pages - 1);
    const first = state.page * PAGE_SIZE;
    const pageItems = items.slice(first, first + PAGE_SIZE);
    const last = first + pageItems.length;
    // The first and last page, the current one and its neighbours; a gap stands for the rest.
    const near = [0, state.page - 1, state.page, state.page + 1, pages - 1];
    const rangeBtns = [...new Set(near)].filter((p) => p >= 0 && p < pages).map((p, i, shown) => {
      const lo = p * PAGE_SIZE + 1;
      const hi = Math.min((p + 1) * PAGE_SIZE, items.length);
      const active = p === state.page;
      const gap = i && p - shown[i - 1] > 1 ? '<span class="adjudicate-page-gap" aria-hidden="true">…</span>' : '';
      return `${gap}<button type="button" class="adjudicate-page-btn${active ? ' adjudicate-page-btn--active' : ''}" data-page="${p}"${active ? ' aria-current="page"' : ''} aria-label="Images ${lo} to ${hi}">${lo}–${hi}</button>`;
    }).join('');
    const count = `<span class="adjudicate-pager-count">${pages > 1 ? `${first + 1}–${last} of ` : ''}${items.length} images</span>`;
    const pager = (where) => pages > 1
      ? `<nav class="adjudicate-pager" aria-label="Queue pages, ${where}">
          <button type="button" class="adjudicate-page-btn" data-page-delta="-1" ${state.page === 0 ? 'disabled' : ''}><span aria-hidden="true">‹</span> Prev</button>
          ${rangeBtns}
          <button type="button" class="adjudicate-page-btn" data-page-delta="1" ${state.page >= pages - 1 ? 'disabled' : ''}>Next <span aria-hidden="true">›</span></button>
          ${count}
        </nav>`
      : `<div class="adjudicate-pager adjudicate-pager--single">${count}</div>`;
    // The importance bars share one scale: the highest importance in the whole queue.
    const ctx = { maxImportance: state.items.reduce((max, it) => {
      const v = it.agg?.effective_importance ?? it.agg?.importance;
      return isNum(v) && v > max ? v : max;
    }, 0) };
    const body = pageItems.map((item) => {
      const key = item.key || item.image_id;
      const expanded = state.expanded.has(key);
      const tier = currentTier(item);
      const row = `<tr class="result-entry${tier ? ` adjudicate-row--t${esc(tier)}` : ''}">${COLUMNS.map(c =>
        c.cell(item, expanded, ctx).replace('<td', `<td data-field="${esc(c.label)}" data-col="${c.key}"`)
      ).join('')}</tr>`;
      const detail = expanded ? `<tr class="result-detail${state.opened === key ? ' is-new' : ''}"><td colspan="${COLUMNS.length}">${detailBlock(item)}</td></tr>` : '';
      return row + detail;
    }).join('');
    state.opened = null;
    const head = COLUMNS.map((c) => {
      if (!c.sortable && c.sortable !== undefined) return `<th scope="col"><span class="results-vh">Review</span></th>`;
      if (c.get === undefined) return `<th scope="col">${esc(c.label)}</th>`;
      const active = state.sortKey === c.key;
      const arrow = `<span class="adjudicate-sort-arrow" aria-hidden="true">${active ? (state.sortDir === -1 ? '▾' : '▴') : ''}</span>`;
      const tip = c.title ? ` data-tip="${esc(c.title)}"` : '';
      return `<th scope="col" class="adjudicate-sortable${active ? ' adjudicate-sorted' : ''}" tabindex="0" aria-sort="${active ? (state.sortDir === 1 ? 'ascending' : 'descending') : 'none'}" data-sort="${c.key}" data-col="${c.key}"${tip}>${esc(c.label)}${arrow}</th>`;
    }).join('');
    // Keep every sort key available when column headers collapse on phones.
    const mobileSort = `<div class="result-sort">
      <label>Sort by<select id="queueSort">${COLUMNS.filter(c => c.get).map(c =>
        `<option value="${c.key}"${c.key === state.sortKey ? ' selected' : ''}>${esc(c.label)}</option>`
      ).join('')}</select></label>
      <button type="button" id="queueOrder" aria-label="Reverse sort direction">${state.sortDir === 1 ? 'Ascending ↑' : 'Descending ↓'}</button>
    </div>`;
    host.innerHTML = `<div class="adjudicate-toolbar">${mobileSort}${pager('top')}</div><div class="adjudicate-table-scroll"><table class="summary-table adjudicate-table" aria-label="Cases for review">
      <thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>${pages > 1 ? `<div class="adjudicate-toolbar adjudicate-toolbar--end">${pager('bottom')}</div>` : ''}`;
    function sortBy(key, focusSelector) {
      const col = COLUMNS.find(c => c.key === key);
      if (state.sortKey === key) state.sortDir = -state.sortDir;
      else { state.sortKey = key; state.sortDir = col.dir; }
      state.page = 0;
      render();
      host.querySelector(focusSelector)?.focus({ preventScroll: true });
    }
    $('#queueSort').addEventListener('change', e => sortBy(e.target.value, '#queueSort'));
    $('#queueOrder').addEventListener('click', () => sortBy(state.sortKey, '#queueOrder'));
    // Headers are focusable cells, so Enter and Space sort. The thumbnails are real buttons.
    host.querySelectorAll('[data-sort]').forEach(el => {
      el.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          el.click();
        }
      });
    });
    host.querySelectorAll('.adjudicate-page-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (btn.dataset.page !== undefined) state.page = Number(btn.dataset.page);
        else state.page += Number(btn.dataset.pageDelta || 0);
        render();
        host.scrollIntoView({ block: 'start' });
      });
    });
    // Thumbnail click -> the full-evidence drawer (per-judge justification,
    // l2_label, boundary pair, difficulty, confidence, quotes, tokens).
    host.querySelectorAll('[data-evidence-key]').forEach((el) => {
      el.addEventListener('click', () => {
        const item = (state.items || []).find(
          (it) => (it.key || it.image_id) === el.dataset.evidenceKey);
        if (!item || typeof window.rushShowEvidence !== 'function') return;
        const latest = item.latest || {};
        window.rushShowEvidence({
          image_id: item.image_id,
          repo_rel_path: item.repo_rel_path,
          sme_truth: item.sme_truth,
          run_id: latest.run_id,
          votes: latest.votes || []
        });
      });
    });
    host.querySelectorAll('.experiment-detail-toggle').forEach((button) => {
      button.addEventListener('click', () => {
        const key = button.dataset.key;
        if (state.expanded.has(key)) state.expanded.delete(key);
        else { state.expanded.add(key); state.opened = key; }
        render();
        [...host.querySelectorAll('.experiment-detail-toggle[data-key]')].find(el => el.dataset.key === key)
          ?.focus({ preventScroll: true });
      });
    });
    host.querySelectorAll('.adjudicate-sortable').forEach(th => {
      th.addEventListener('click', () => sortBy(th.dataset.sort, `[data-sort="${th.dataset.sort}"]`));
    });
    host.querySelectorAll('.adjudicate-action').forEach((panel) => {
      const key = panel.dataset.actionKey;
      const item = (state.items || []).find((it) => (it.key || it.image_id) === key);
      if (!item) return;
      panel.querySelectorAll('[data-verdict]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const verdict = btn.dataset.verdict;
          const newLabel = panel.querySelector('.adjudicate-newlabel')?.value;
          postReview(item, verdict, newLabel);
        });
      });
    });
  }

  function init() {
    if (!$('#adjudicate')) return;
    $('#adjudicateRefresh')?.addEventListener('click', () => loadQueue());
    $('#adjudicateHideResolved')?.addEventListener('change', (e) => {
      state.hideResolved = e.target.checked; state.page = 0; render();
    });
    window.addEventListener('rush-api-catalog', () => { if (state.loaded) loadQueue(); });
    window.addEventListener('rush-view-changed', (event) => {
      if (event.detail?.view === 'adjudicate' && !state.loaded) loadQueue();
    });
    if (document.body.classList.contains('view-adjudicate')) loadQueue();
  }

  if (typeof window.rushApiOnReady === 'function') window.rushApiOnReady(() => init());
  else document.addEventListener('DOMContentLoaded', init);
})();

// Per-image evidence drawer: the full LLM response per judge (justification,
// l2_label / sub-category, boundary flag + pair, difficulty, confidence,
// citations, verbatim policy quotes, tokens, cost). Loaded from index.html
// after policy-graph.js. Remounted r53: thumbnails on the
// Adjudicate queue and the gate-ledger anchor evidence open it via
// window.rushShowEvidence(record).
(() => {
  const DRAWER_ID = 'justificationsDrawer';
  // Styles live in results.css (.justifications-*). This file renders markup only.

  const esc = value => String(value ?? '').replace(/[&<>'"]/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[char]));
  const attr = esc;
  const isNumber = value => typeof value === 'number' && Number.isFinite(value);

  function recordsFromBorderline(groups) {
    if (Array.isArray(groups)) return groups.flatMap(group => Array.isArray(group?.items) ? group.items : []);
    if (groups && typeof groups === 'object') return Object.values(groups).flatMap(items => Array.isArray(items) ? items : []);
    return [];
  }

  function findRecord(imageId) {
    const state = window.runState || {};
    const id = String(imageId || '');
    const candidates = [];
    candidates.push(...(Array.isArray(state.misalignment?.rows) ? state.misalignment.rows : []));
    candidates.push(...(Array.isArray(state.misalignment?.records) ? state.misalignment.records : []));
    candidates.push(...recordsFromBorderline(state.borderline?.groups));
    candidates.push(...(Array.isArray(state.consensus?.records) ? state.consensus.records : []));

    const merged = {};
    for (const record of candidates) {
      const recordId = record?.image_id || record?.sample_id;
      if (String(recordId || '') !== id) continue;
      Object.assign(merged, record);
      if (Array.isArray(record.votes) && record.votes.length) merged.votes = record.votes;
      if (!merged.votes && Array.isArray(record.voters) && record.voters.length) merged.votes = record.voters;
      if (!merged.repo_rel_path && record.repo_rel_path) merged.repo_rel_path = record.repo_rel_path;
      if (!merged.sme_truth && (record.sme_truth || record.truth)) merged.sme_truth = record.sme_truth || record.truth;
    }
    return Object.keys(merged).length ? merged : { image_id: id };
  }

  function sourceImageSrc(record) {
    const path = String(record.repo_rel_path || record.synthetic_repo_rel_path || '').replace(/^\.\//, '').replace(/^\/+/, '');
    if (!path) return '';
    return window.RUSH_API?.available ? window.rushStudyFormat.pictureUrl(path) : `../${path}`;
  }

  function tokenValue(vote, ...keys) {
    for (const key of keys) {
      const value = vote?.[key];
      if (isNumber(value)) return value;
      const coerced = Number(value);
      if (Number.isFinite(coerced)) return coerced;
    }
    return null;
  }

  const judgeOf = vote => String(vote.labeler_id || vote.model_id || vote.model || 'unknown model');
  function voteStats(vote) {
    const input = tokenValue(vote, 'input_tokens', 'prompt_tokens');
    const output = tokenValue(vote, 'output_tokens', 'completion_tokens');
    const total = tokenValue(vote, 'total_tokens') ?? ((input ?? 0) + (output ?? 0) || null);
    const cost = tokenValue(vote, 'cost_usd', 'total_cost_usd');
    return { input, output, total, cost };
  }

  function formatCost(value) {
    return isNumber(value) ? `$${value.toFixed(5)}` : '—';
  }

  function boundaryPairChip(record) {
    const pair = record?.is_boundary === true && Array.isArray(record?.is_boundary_between) && record.is_boundary_between.length === 2
      ? record.is_boundary_between
      : null;
    if (!pair) return '';
    return ` <span class="ui-chip ui-chip--warm" title="The two answers it wavered between">${esc(word(pair[0]))} ↔ ${esc(word(pair[1]))}</span>`;
  }

  const word = (label) => window.rushStudyFormat?.label(String(label)) || String(label);
  const fact = (term, value) => `<div><dt>${esc(term)}</dt><dd>${value}</dd></div>`;
  const hasValue = value => value !== null && value !== undefined && value !== '';
  const reasonHtml = (vote) => (vote.justification ? `<p class="justifications-text">${esc(vote.justification)}</p>`
    : vote.probabilities ? `<p class="justifications-text">This model gives no reason, only how likely each answer is: ${esc(window.rushStudyFormat.chances(vote.probabilities))}.</p>`
      : '<p class="justifications-muted">No justification text available for this vote.</p>');

  // `was`: the same judge's answer before a change that was tried on this image.
  function renderVote(vote, truth, was, citedRule) {
    const stats = voteStats(vote);
    const model = judgeOf(vote);
    const provider = model.includes('/') ? model.split('/')[0] : '';
    const name = model.includes('/') ? model.split('/').slice(1).join('/') : model;
    const label = hasValue(vote.label) ? String(vote.label) : '—';
    const tone = label === 'abstain' || label === '—' || !hasValue(truth) ? 'plain'
      : (label === String(truth) ? 'good' : 'risk');
    const conf = isNumber(vote.confidence) ? vote.confidence.toFixed(2) : '—';
    const boundary = vote.is_boundary ? 'yes' : (vote.is_boundary === false ? 'no' : '—');
    const citations = Array.isArray(vote.policy_citations) ? vote.policy_citations.filter(Boolean) : [];
    const quotes = Array.isArray(vote.policy_quotes) ? vote.policy_quotes.filter(Boolean) : [];
    const hasTokens = stats.total !== null || stats.input !== null || stats.output !== null;
    const facts = [
      fact('confidence', isNumber(vote.confidence)
        ? `<span class="result-meter result-meter--${tone}" style="--v:${Math.max(0, Math.min(1, vote.confidence)).toFixed(3)}" aria-hidden="true"><i></i></span>${esc(conf)}`
        : esc(conf)),
      hasValue(vote.difficulty) ? fact('difficulty', esc(vote.difficulty)) : '',
      fact('called borderline', `${esc(boundary)}${boundaryPairChip(vote)}`),
      hasValue(vote.l2_label) ? fact('node', `<code>${esc(vote.l2_label)}</code>`) : '',
      hasTokens ? fact('tokens', `${esc(stats.total ?? '—')} total (${esc(stats.input ?? '—')} in / ${esc(stats.output ?? '—')} out)`) : '',
      isNumber(stats.cost) ? fact('cost', formatCost(stats.cost)) : ''
    ].join('');
    return `<article class="justifications-vote justifications-vote--${tone}">
      ${citedRule && citations.includes(citedRule) ? '<p class="ui-kicker">Cited this exception</p>' : ''}
      <header>
        <h3>${provider ? `<span class="result-provider">${esc(provider)}</span>` : ''}${esc(name)}</h3>
        <span class="ui-chip${tone === 'plain' ? '' : ` ui-chip--${tone}`}"><span class="justifications-vote-kicker">said</span> <strong>${esc(word(label))}</strong></span>
      </header>
      <dl class="result-facts">${facts}</dl>
      ${reasonHtml(vote)}
      ${was ? `<details class="justifications-before"><summary>${was.label === vote.label ? 'It said the same before the change' : `Before the change it said <strong>${esc(hasValue(was.label) ? word(was.label) : 'nothing')}</strong>`}</summary>
        ${reasonHtml(was)}</details>` : ''}
      ${citations.length ? `<div class="justifications-cited"><span class="ui-kicker">Cited rules</span><div class="justifications-citations">${citations.map(id => `<button type="button" class="justifications-citation" data-policy-node-id="${attr(id)}">${esc(id)}</button>`).join('')}</div></div>` : ''}
      ${quotes.map(quote => `<blockquote class="justifications-quote">${esc(quote)}</blockquote>`).join('')}
    </article>`;
  }

  function totals(votes) {
    return votes.reduce((acc, vote) => {
      const stats = voteStats(vote);
      acc.input += stats.input ?? 0;
      acc.output += stats.output ?? 0;
      acc.cost += stats.cost ?? 0;
      return acc;
    }, { input: 0, output: 0, cost: 0 });
  }

  // The element that opened the drawer. Focus returns to it on close.
  let opener = null;

  function renderDrawer(record) {
    const previous = opener || (document.activeElement instanceof HTMLElement ? document.activeElement : null);
    closeDrawer({ restoreFocus: false });
    opener = previous;
    const imageId = record.image_id || record.sample_id || '';
    const votes = Array.isArray(record.votes) ? [...record.votes] : (Array.isArray(record.voters) ? [...record.voters] : []);
    if (record.citedRule) {
      const cited = vote => Number(Boolean(vote.policy_citations?.includes(record.citedRule)));
      votes.sort((a, b) => cited(b) - cited(a));
    }
    const before = Array.isArray(record.before) ? record.before : [];
    const total = totals(votes);
    const image = sourceImageSrc(record);
    const runId = record.run_id || window.runState?.selectedRunId || '';
    const truth = hasValue(record.sme_truth) ? record.sme_truth : record.truth;
    const anyUsage = Boolean(total.input || total.output || total.cost);

    const backdrop = document.createElement('div');
    backdrop.className = 'justifications-backdrop';
    backdrop.dataset.justificationsClose = 'true';

    const drawer = document.createElement('aside');
    drawer.id = DRAWER_ID;
    drawer.className = 'justifications-drawer';
    drawer.setAttribute('role', 'dialog');
    drawer.setAttribute('aria-modal', 'true');
    drawer.setAttribute('aria-label', `Evidence for ${imageId}`);
    drawer.tabIndex = -1;
    drawer.innerHTML = `
      <header class="justifications-head">
        <div><span class="ui-kicker">${esc(record.reading || 'One image, every answer')}</span><h2><code>${esc(imageId)}</code></h2></div>
        <button class="justifications-close ui-btn" type="button" data-justifications-close="true" aria-label="Close" title="Close (Esc)"><svg class="glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
      </header>
      <div class="justifications-body">
        <div class="justifications-hero">
          <div class="justifications-image">${image ? `<img src="${attr(image)}" alt="${attr(imageId)}" title="${attr(record.repo_rel_path || imageId)}" loading="lazy" decoding="async" />` : '<span class="justifications-muted">No source image path available.</span>'}</div>
          <dl class="justifications-meta">
            <div><dt class="ui-kicker">Right answer</dt><dd><span class="result-label">${esc(hasValue(truth) ? word(truth) : '—')}</span></dd></div>
            <div><dt class="ui-kicker">Run</dt><dd><code>${esc(runId || '—')}</code></dd></div>
          </dl>
        </div>
        ${anyUsage ? `<section class="justifications-cost" aria-label="Token and cost breakdown">
          <div><span>input tokens</span><strong>${esc(total.input || '—')}</strong></div>
          <div><span>output tokens</span><strong>${esc(total.output || '—')}</strong></div>
          <div><span>total cost</span><strong>${formatCost(total.cost || null)}</strong></div>
        </section>` : ''}
        <section class="justifications-votes" aria-label="What each judge said">
          <h3 class="ui-kicker">What each judge said${before.length ? ' after the change' : ''}</h3>
          ${votes.length ? votes.map(vote => renderVote(vote, truth, before.find(one => judgeOf(one) === judgeOf(vote)), record.citedRule)).join('') : `<div class="justifications-vote justifications-muted">${esc(record.note || 'No per-model vote details available for this row.')}</div>`}
        </section>
      </div>
    `;
    document.body.append(backdrop, drawer);
    document.documentElement.classList.add('justifications-open');
    drawer.querySelector('.justifications-close')?.focus();
  }

  function closeDrawer({ restoreFocus = true } = {}) {
    const drawer = document.getElementById(DRAWER_ID);
    drawer?.remove();
    document.querySelector('.justifications-backdrop')?.remove();
    document.documentElement.classList.remove('justifications-open');
    const target = opener;
    opener = null;
    if (drawer && restoreFocus && target && target.isConnected) target.focus({ preventScroll: true });
  }

  document.addEventListener('click', event => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const close = target.closest('[data-justifications-close]');
    if (close) {
      closeDrawer();
      return;
    }
    const policyNode = target.closest('[data-policy-node-id]');
    if (policyNode) {
      const opened = typeof window.rushOpenPolicyNode === 'function' && window.rushOpenPolicyNode(policyNode.dataset.policyNodeId || '');
      if (opened) closeDrawer({ restoreFocus: false });
      return;
    }
    const explicitOpen = target.closest('[data-open-justifications]');
    if (explicitOpen) {
      renderDrawer(findRecord(explicitOpen.dataset.openJustifications));
      return;
    }
    if (target.closest('a, button, input, select, textarea')) return;
    const row = target.closest('#misalignmentTable [data-image-id], #consensusTable [data-image-id], #borderlineGroups [data-image-id], #scoreInsightSme [data-image-id], #scoreInsightModel [data-image-id]');
    if (!row) return;
    renderDrawer(findRecord(row.dataset.imageId));
  });

  document.addEventListener('keydown', event => {
    const drawer = document.getElementById(DRAWER_ID);
    if (!drawer) return;
    if (event.key === 'Escape') {
      closeDrawer();
      return;
    }
    if (event.key !== 'Tab') return;
    // Keep keyboard focus inside the dialog while it is open.
    const stops = [...drawer.querySelectorAll('a[href], button:not([disabled]), select, input, textarea, [tabindex]:not([tabindex="-1"])')];
    if (!stops.length) { event.preventDefault(); drawer.focus(); return; }
    const first = stops[0];
    const last = stops[stops.length - 1];
    const active = document.activeElement;
    if (!drawer.contains(active)) { event.preventDefault(); first.focus(); }
    else if (event.shiftKey && active === first) { event.preventDefault(); last.focus(); }
    else if (!event.shiftKey && active === last) { event.preventDefault(); first.focus(); }
  });

  // Public entry point: pass a full record ({image_id, repo_rel_path,
  // sme_truth, run_id, votes:[...]}) — no window.runState needed.
  window.rushShowEvidence = (record) => renderDrawer(record || {});
})();

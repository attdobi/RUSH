// Where a run's money went: each agent, and each model within it. Reads the `spend` block that
// graph, tree and forest runs share: {total_usd, unattributed_usd, rows: [{step, stage, role,
// model_id, calls, input_tokens, output_tokens, cost_usd}]}. Totals here are sums of its rows.
(() => {
  'use strict';
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  // A decider answers one question at a time, on its own or in a tree.
  const ROLES = {
    judge: 'Judges', router: 'Deciders', drafter: 'Drafter',
    gate_reviewer: 'Gate reviewer', merge: 'Tree merge'
  };
  const roleName = (role) => ROLES[role] || String(role || 'Other').replace(/_/g, ' ');
  // A model answers on its standard API and on its Decisions API at different prices.
  const modelName = (id) => window.rushStudyFormat?.readerName(id) || String(id || '').split('/').pop();
  const amount = (n) => (Number.isFinite(n) && n > 0 ? n : 0);
  // One precision per list, so its figures line up. A cent is too coarse for the smallest runs.
  function money(n, total = n) {
    const digits = total >= 0.5 ? 2 : 3;
    const least = 10 ** -digits;
    if (n > 0 && n < least / 2) return `<$${least.toFixed(digits)}`;
    return `$${n.toFixed(digits)}`;
  }
  const compact = (n) => new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 }).format(n);
  const plural = (n, word) => `${n.toLocaleString('en-US')} ${word}${n === 1 ? '' : 's'}`;

  // Agents in the order a step uses them; models within an agent, dearest first.
  const rank = (role) => { const at = Object.keys(ROLES).indexOf(role); return at < 0 ? 99 : at; };
  function summarize(blocks) {
    const roles = new Map();
    // Calls whose tokens were not recorded, so that nothing is known of their cost.
    const lost = new Map();
    let total = 0, unknown = 0;
    for (const block of blocks) {
      if (!block) continue;
      total += amount(block.total_usd);
      unknown += amount(block.unattributed_usd);
      for (const row of block.rows || []) {
        const cost = amount(row.cost_usd);
        if (!cost && amount(row.calls) && !amount(row.input_tokens) && !amount(row.output_tokens) && !amount(row.cached_input_tokens)) lost.set(row.model_id, (lost.get(row.model_id) || 0) + row.calls);
        if (!cost) continue;
        const role = roles.get(row.role) || { role: row.role, cost: 0, models: new Map() };
        const model = role.models.get(row.model_id) || { id: row.model_id, cost: 0, calls: 0, tokens: 0 };
        model.cost += cost;
        model.calls += amount(row.calls);
        model.tokens += amount(row.input_tokens) + amount(row.output_tokens);
        role.cost += cost;
        role.models.set(row.model_id, model);
        roles.set(row.role, role);
      }
    }
    return {
      total, unknown: unknown > 0.0005 ? unknown : 0, lost: [...lost].map(([id, calls]) => ({ id, calls })),
      roles: [...roles.values()].sort((a, b) => rank(a.role) - rank(b.role))
        .map((r) => ({ ...r, models: [...r.models.values()].sort((a, b) => b.cost - a.cost) }))
    };
  }

  function steps(block, total) {
    const names = [...new Set((block.rows || []).filter((r) => amount(r.cost_usd)).map((r) => r.role))]
      .sort((a, b) => rank(a) - rank(b));
    const table = new Map();
    for (const row of block.rows || []) {
      if (!amount(row.cost_usd)) continue;
      // A final test is no step of a run. Its rows carry step 0, like the start.
      const step = row.stage === 'final' ? Infinity : Number(row.step);
      const line = table.get(step) || {};
      line[row.role] = (line[row.role] || 0) + row.cost_usd;
      table.set(step, line);
    }
    if (table.size < 2) return '';
    const cell = (n) => `<td>${n ? money(n, total) : '—'}</td>`;
    const body = [...table].sort((a, b) => a[0] - b[0]).map(([step, line]) => `<tr>
      <th scope="row">${step === 0 ? 'Start' : step === Infinity ? 'Final test' : `Step ${esc(step)}`}</th>${names.map((r) => cell(line[r])).join('')}
      ${names.length > 1 ? cell(names.reduce((sum, r) => sum + (line[r] || 0), 0)) : ''}</tr>`).join('');
    return `<details class="spend-steps"><summary data-keep="spend">Spending by step</summary>
      <table><thead><tr><th scope="col">Step</th>${names.map((r) => `<th scope="col">${esc(roleName(r))}</th>`).join('')}
        ${names.length > 1 ? '<th scope="col">Total</th>' : ''}</tr></thead><tbody>${body}</tbody></table></details>`;
  }

  // `block` is one run's spend block, or a list of them to add up.
  function html(block, { title = 'Spending', level = 4 } = {}) {
    const many = Array.isArray(block);
    const sums = summarize(many ? block : [block]);
    if (!sums.total && !sums.roles.length) return '';
    const total = sums.total || sums.roles.reduce((sum, r) => sum + r.cost, 0);
    const share = (n) => { const part = Math.round((n / total) * 100); return part ? `${part}%` : 'under 1%'; };
    const groups = sums.roles.map((role) => `<div class="spend-role">
      <header><b>${esc(roleName(role.role))}</b><span>${money(role.cost, total)} · ${share(role.cost)}</span></header>
      <ul>${role.models.map((m) => `<li>
        <span class="spend-model">${esc(modelName(m.id))}</span><span class="spend-cost">${money(m.cost, total)}</span>
        <span class="spend-bar" aria-hidden="true"><i style="width:${Math.max(1, (m.cost / total) * 100).toFixed(1)}%"></i></span>
        ${m.calls ? `<small>${plural(m.calls, 'call')}${m.tokens ? ` · ${compact(m.tokens)} tokens` : ''}</small>` : ''}
      </li>`).join('')}</ul></div>`).join('');
    const rest = sums.unknown
      ? `<p class="spend-note">${money(sums.unknown, total)} has no record of which model spent it.</p>` : '';
    const missing = sums.lost.length ? `<p class="spend-note">Not in this total: ${sums.lost.map((m) => `${plural(m.calls, 'call')} to ${esc(modelName(m.id))}`).join(', ')}. The run did not record what they cost.</p>` : '';
    return `<div class="spend"><h${level}>${esc(title)} <span>${money(total, total)}</span></h${level}>
      <div class="spend-roles">${groups}</div>${rest}${missing}${many ? '' : steps(block, total)}</div>`;
  }

  window.rushSpend = {
    html, money, summarize,
    render(host, block, options) {
      if (!host) return;
      const markup = block ? html(block, options) : '';
      if (host.dataset.shown !== markup) { host.innerHTML = markup; host.dataset.shown = markup; }
      host.hidden = !markup;
    }
  };
})();

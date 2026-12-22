// Aggregate comparisons only. No links to sample records or provider payloads.
(function () {
  'use strict';
  const direct = document.querySelector('#findingsContent > .fx-direct');
  if (!direct || document.getElementById('apo-comparison')) return;
  const current = new URL(document.currentScript.src);
  const report = new URL('apo-comparison.json', current);
  const build = current.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const digits = window.rushActiveDemo?.()?.id === 'mnist';
  const area = digits ? 'MNIST_Digits' : 'Generative_AI';
  const card = document.createElement('section');
  card.id = 'apo-comparison';
  card.setAttribute('aria-labelledby', 'apo-title');
  direct.after(card);

  const esc = value => String(value ?? '—').replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const num = n => Number.isFinite(n) ? n.toLocaleString('en-US') : '—';
  const pct = n => Number.isFinite(n) ? Number((100 * n).toFixed(digits ? 2 : 1)) + '%' : '—';
  const judge = id => ({
    'openai/gpt-6-luna-low': 'GPT-6 Luna (low)',
    'google/gemini-3.1-flash-lite': 'Gemini 3.1 Flash-Lite',
    'anthropic/claude-haiku-5-5-low': 'Claude Haiku 5.5 (low)',
    panel: 'Majority vote'
  })[id] || id;
  const delta = n => !Number.isFinite(n) ? '—' : n > 0 ? '+' + num(n) : num(n);
  const label = r => 'Run ' + num(r.run_number) + ' · ' + r.base_version + ' → ' + r.final_version;

  // This is a separate fixed-policy comparison on development images. It has its
  // own input and picker and must never change with the historical KG run.
  const batching = new URL('image-batching.json', current);
  batching.search = report.search;
  const judgeAudit = new URL('luna-audit.json', current);
  judgeAudit.search = report.search;
  const dollars = n => Number.isFinite(n) ? '$' + n.toFixed(4) : '—';
  const duration = n => Number.isFinite(n) ? num(Number(n.toFixed(1))) + ' s' : '—';
  const rate = (count, total) => Number.isFinite(count) && total > 0 ? pct(count / total) : '—';

  function requestComparison(data, repeat) {
    const rounds = data.passes.filter(pass => pass.repeat === repeat);
    const passes = [10, 20].map(size => rounds.find(pass => pass.size === size));
    const changes = data.paired?.find(pair => pair.repeat === repeat)?.rows || [];
    const models = new Set(rounds.flatMap(pass => pass.rows.map(row => row.model)));
    return [...models].sort((a, b) => Number(b === 'panel') - Number(a === 'panel')).map(model => {
      const panel = model === 'panel';
      const rows = passes.map(pass => {
        const row = pass?.rows.find(r => r.model === model);
        if (!row || !panel) return row;
        // Voting itself adds no API call. Show whole-pass time, cost and reported requests.
        const counts = pass.rows.filter(r => r.model !== 'panel').map(r => r.requests);
        const requests = counts.length && counts.every(Number.isFinite)
          ? counts.reduce((a,b) => a + b, 0) : null;
        return {...row, requests, cost_usd: pass.cost_usd, seconds: pass.seconds};
      });
      const metric = (name, value) => `<tr><th scope="row">${name}</th>${rows.map(row =>
        `<td>${row ? value(row) : '—'}</td>`).join('')}</tr>`;
      const pair = changes.find(row => row.model === model);
      const common = pair?.common;
      const sensitivity = common && pair.both_answered < data.n
        ? `<p>Among ${num(common.positives)} AI images answered both ways, batches of 10 caught ${num(common.at_10.caught)} and batches of 20 caught ${num(common.at_20.caught)}. Of ${num(common.negatives)} real photos answered both ways, ${num(common.at_10.false_alarms)} and ${num(common.at_20.false_alarms)} were flagged in error, respectively.</p>` : '';
      const paired = pair && [pair.both_answered, pair.fixed, pair.broken].every(Number.isFinite)
        ? `<p>At 20 per request, <b>${num(pair.fixed)} corrected</b> and <b>${num(pair.broken)} newly wrong</b> among ${num(pair.both_answered)} answered both ways.</p>` : '';
      return `<div class="batch-judge"><table>
        <caption>${esc(judge(model))}</caption>
        <thead><tr><th scope="col">Images / call</th><th scope="col">10</th><th scope="col">20</th></tr></thead>
        <tbody>${metric('Correct / ' + num(data.n), r => num(r.correct))}
          ${metric('AI caught', r => rate(r.caught, data.positives))}
          ${metric('False alarms', r => rate(r.false_alarms, data.negatives))}
          ${metric('Unanswered', r => num(r.unanswered))}
          ${metric(panel ? 'All requests' : 'Requests', r => num(r.requests))}
          ${metric(panel ? 'Total est. cost' : 'Est. cost', r => dollars(r.cost_usd))}
          ${metric(panel ? 'Total time' : 'Time', r => duration(r.seconds))}
        </tbody></table>${paired}${sensitivity}</div>`;
    }).join('');
  }

  function requestAudit(pass) {
    const rows = pass.rows.filter(r => r.model !== 'panel').map(r =>
      `<tr><th scope="row">${esc(judge(r.model))}</th><td>${num(r.cached_tokens)}</td><td>${num(r.write_tokens)}</td></tr>`).join('');
    return `<div><table>
      <caption>Round ${num(pass.repeat)} · ${num(pass.size)} images per request</caption>
      <thead><tr><th scope="col">Judge</th><th scope="col">Read</th><th scope="col">Written</th></tr></thead>
      <tbody>${rows}</tbody></table>
      <p>Full pass · ${dollars(pass.cost_usd)} estimated · ${duration(pass.seconds)}<br>Run <code>${esc(pass.run_id)}</code></p></div>`;
  }

  function cacheCheck(probe) {
    if (!probe?.groups?.length) return '';
    const [first, ...rest] = probe.groups;
    return `<p><b>Separate Luna cache check.</b> After the four passes we marked the end of the shared policy. The first request wrote ${num(first.cache_creation_input_tokens)} tokens. The next two read ${rest.map(g => num(g.cached_input_tokens)).join(' and ')} tokens from the cache with different images. This check did not count toward accuracy.</p>
      <p>Three sequential requests · ${dollars(probe.cost_usd)} estimated · <code>${esc(probe.run_id)}</code></p>`;
  }

  function renderBatching(host, data) {
    if (data.schema !== 'rush.image-batching/1' || data.area !== area || !data.passes?.length) {
      throw new Error('No GenAI request comparison');
    }
    const rounds = [...new Set(data.passes.map(pass => pass.repeat))].sort((a,b) => a - b);
    const options = rounds.map(round => {
      const order = data.passes.filter(p => p.repeat === round).map(p => num(p.size)).join(' then ');
      return `<option value="${num(round)}">Round ${num(round)} · ${order}</option>`;
    }).join('');
    host.innerHTML = `<div class="batch-meta">GenAI · Development validation
      <a href="${esc(batching.href)}" download>Download results (JSON)</a></div>
      <h3 id="batching-title">10 or 20 images per API request?</h3>
      <p>These runs used the detailed prompt. <a href="#lab-prompt">Compare the short prompt on the same images →</a></p>
      <p>Each judge saw the same ${num(data.n)} images in the same order. Each request included one copy of the knowledge graph ${esc(data.policy)}. The policy stayed fixed and the benchmark stayed closed.</p>
      ${data.takeaway ? `<p class="batch-takeaway">${esc(data.takeaway)}</p>` : ''}
      <div class="batch-meta"><label>Compare <select class="ui-field">${options}</select></label></div>
      <div class="batch-results" aria-live="polite">${requestComparison(data, rounds[0])}</div>
      <p>“AI caught” shows how many of the ${num(data.positives)} generated images the judges identified. “False alarms” shows how many of the ${num(data.negatives)} real photos they flagged as AI. Two matching votes decide the panel result. Without a majority the image counts as unanswered. The rates use all scheduled images, including unanswered cases.</p>
      <details><summary>Run IDs, total costs and cached tokens</summary>
        <p>Prompt caching can reuse the policy text. Judges made fresh decisions on each pass. Counts show tokens the provider reported reading from or writing to its cache. A dash means no figure was reported.</p>
        <div class="batch-audit">${data.passes.map(requestAudit).join('')}</div>
        ${cacheCheck(data.cache_check)}
      </details>`;
    host.querySelector('select')?.addEventListener('change', e => {
      host.querySelector('.batch-results').innerHTML = requestComparison(data, Number(e.target.value));
    });
  }

  if (!digits) {
    const host = document.createElement('section');
    host.id = 'image-batching';
    host.setAttribute('aria-labelledby', 'batching-title');
    direct.after(host);
    fetch(batching.href, {mode: 'same-origin'}).then(response => {
      if (!response.ok) throw new Error('Request comparison unavailable');
      return response.json();
    }).then(data => renderBatching(host, data)).catch(() => {
      host.innerHTML = '<h3 id="batching-title">Images per API request</h3><p>The GenAI development comparison is unavailable.</p>';
    });
  }

  function rates(r) {
    const title = digits ? 'Macro recall / false positive rate' : 'AI recall / false alarm rate';
    const cell = m => `${pct(m?.recall)} / ${pct(m?.fpr)}`;
    return `<table class="apo-rates"><caption>${title}${digits ? ' · Each digit has equal weight' : ' · On the same benchmark'}</caption>
      <thead><tr><th scope="col">Standard API judge</th><th scope="col">No policy</th>
        <th scope="col">Starting policy</th><th scope="col">Kept policy</th></tr></thead>
      <tbody>${r.judges.map(j => `<tr><th scope="row">${esc(judge(j.model))}</th>
        <td data-col="No policy">${cell(j.plain)}</td>
        <td data-col="Starting policy">${cell(j.before)}</td>
        <td data-col="Kept policy">${cell(j.after)}</td></tr>`).join('')}</tbody></table>`;
  }

  function treeMemo(tree, feedback = false) {
    if (digits || tree?.area !== area || !tree.cycles?.length) return '';
    const sum = fn => tree.cycles.reduce((n,c) => n + (fn(c) || 0), 0);
    const reasons = [
      ['small_child', 'too few examples on one branch'], ['low_gain', 'too little improvement'],
      ['chance', 'failed the chance check'], ['same_label', 'both branches gave the same label'],
      ['not_chosen', 'not selected'], ['gate_skipped', 'skipped at validation'], ['kept', 'kept']
    ].map(([key,text]) => [sum(c => c.reasons?.[key]), text]).filter(([n]) => n);
    const mode = feedback ? 'Decision tree with split guidance' : 'Separate decision tree run';
    const description = feedback ? '<p>The drafter saw the minimum branch size and other split requirements. The numerical checks stayed the same.</p>' : '';
    const kept = tree.accepted_cycles?.length;
    const readers = {'decisions/gpt-6-luna': 'GPT-6 Luna', 'decisions/gemini-decision-2': 'Gemini Decision 2'};
    const result = (tree.before || []).map(start => {
      const end = tree.after?.find(row => row.model === start.model);
      if (!end) return '';
      return `<p>${esc(readers[start.model] || start.model)} · Decisions API · ${num(start.right)}/${num(start.n)} correct at the start → ${num(end.right)}/${num(end.n)} at the end</p>`;
    }).join('');
    const quality = tree.drafter_quality;
    const candidates = quality ? `<p>${num(quality.n_hits)} of ${num(quality.n_candidates)} questions met both targets for the draft, at least ${pct(quality.min_abs_separation)} class separation and ${pct(quality.min_router_agreement)} agreement between models.</p>` : '';
    const cost = Number.isFinite(tree.cost_usd) ? ` · $${tree.cost_usd.toFixed(4)} run cost` : '';
    return `<details class="apo-tree"><summary>${mode} · ${num(kept)} edit${kept === 1 ? '' : 's'} kept in ${num(tree.cycles.length)} iterations</summary>${description}
      <p>${num(sum(c => c.candidates))} candidate splits${reasons.map(([n,text]) => ` · ${num(n)} ${text}`).join('')}</p>
      ${candidates}${result}<p>Tree run <code>${esc(tree.experiment_id)}</code>${cost}</p></details>`;
  }

  function gateRule(r) {
    const rule = r.gate_objective === 'recall_fpr' ? 'recall and false positive rate' : 'the recorded validation metric';
    const mode = {
      metric_only: `The metric rule checked ${rule}. No reviewer voted.`,
      agent: `The validation gate checked ${rule}. A reviewer could veto a passing edit.`,
      agent_only: 'The reviewer decided whether to accept each edit.',
      off: 'The validation gate was off.'
    }[r.gate_mode] || 'No validation rule was recorded.';
    const check = r.historical_gate ? ' This earlier run had no paired change check.' :
      r.gate_alpha > 0 && r.gate_alpha < 1 ? ` The paired change check required p ≤ ${num(r.gate_alpha)}.` : '';
    return `<p><b>Validation gate</b> · ${mode}${check}</p>`;
  }

  function gateEvidence(gate) {
    const decision = {
      metric_rule: 'Metric rule', override_guard: 'Override guard', gate_agent: 'Reviewer',
      gate_agent_veto: 'Reviewer veto'
    }[gate.decided_by];
    const facts = [];
    if (decision) facts.push('Decision by ' + decision.toLowerCase());
    if (typeof gate.metric_passed === 'boolean') facts.push('Metric check ' + (gate.metric_passed ? 'passed' : 'failed'));
    if (gate.reviewer_decision) {
      const reviewer = gate.reviewer_model === 'openai/gpt-5.5' ? 'GPT-5.5' : esc(gate.reviewer_model || 'Reviewer');
      facts.push(reviewer + ' voted to ' + esc(gate.reviewer_decision));
    }
    if (gate.reason) facts.push(esc(gate.reason));
    return facts;
  }

  function trainingScreen(c) {
    if (!Number.isFinite(c.training_gained) || !Number.isFinite(c.training_lost)) return '';
    const verdict = c.screen_passed === true ? 'passed' : c.screen_passed === false ? 'failed' : '';
    return `<p><b>Training screen ${verdict}</b> · ${num(c.training_gained)} corrected · ${num(c.training_lost)} newly wrong</p>`;
  }

  function evidence(c) {
    const gate = c.gate;
    const outcome = {
      kept: 'Kept', rejected: 'Rejected', screen_failed: 'Failed training screen', skipped: 'Skipped'
    }[c.outcome] || 'No recorded outcome';
    const joint = c.stack?.length > 1 && c.screen_passed !== false ? ' · Joint edit from iterations ' + c.stack.map(num).join(', ') : '';
    const later = c.gated_at && c.gated_at !== c.k ? ' · Evaluated at iteration ' + num(c.gated_at) : '';
    const parts = [
      num(c.misaligned) + ' misaligned examples',
      num(c.aligned) + ' aligned examples',
      num(c.images) + ' images attached' + (c.image_source === 'redacted' ? ' (recorded count)' : ''),
      num(c.drafter_calls) + (c.drafter_calls === 1 ? ' drafter call' : ' drafter calls')
    ];
    if (c.misaligned > 0 && c.both_wrong + c.split_votes === c.misaligned) {
      parts[0] += ' (' + num(c.both_wrong) + ' both wrong, ' + num(c.split_votes) + ' split votes)';
    }
    if (Number.isFinite(c.aligned_gen_ai) && Number.isFinite(c.aligned_not_gen_ai)) {
      parts[1] += ' (' + num(c.aligned_gen_ai) + ' AI, ' + num(c.aligned_not_gen_ai) + ' real)';
    }
    if (c.single_vote > 0) parts.push(num(c.single_vote) + ' examples with one recorded vote');
    const details = [];
    if (gate) {
      if (c.screen_passed === false) {
        const members = (c.stack || []).filter(i => i !== c.k);
        details.push(members.length ? 'Validation covered edits from iterations ' + members.map(num).join(', ') + '.' :
          'Validation covered earlier edits in the stack.');
      }
      details.push(...gateEvidence(gate));
      if (gate.rechecks > 0) details.push(num(gate.rechecks) + ' repeat checks');
      if (Number.isFinite(gate.before_recall)) details.push('Validation recall ' + pct(gate.before_recall) + ' → ' + pct(gate.after_recall));
      if (Number.isFinite(gate.before_fpr)) details.push('False positive rate ' + pct(gate.before_fpr) + ' → ' + pct(gate.after_fpr));
      if (Number.isFinite(gate.gained) && Number.isFinite(gate.lost)) details.push(num(gate.gained) + ' corrected, ' + num(gate.lost) + ' newly wrong');
      if (Number.isFinite(gate.p)) details.push(gate.p < 0.001 ? 'p &lt; 0.001' : 'p = ' + Number(gate.p.toFixed(3)));
    } else if (c.screen_passed === false) {
      details.push('The draft did not pass the training screen, so it skipped validation.');
    }
    const readers = (gate?.judges || []).map(j =>
      `<p class="apo-individual"><b>${esc(judge(j.model))}</b> · AI caught ${num(j.before.tp)} → ${num(j.after.tp)} of 50 · Real photos falsely flagged ${num(j.before.fp)} → ${num(j.after.fp)} of 50</p>`
    ).join('');
    return `<li><b>Iteration ${num(c.k)} · ${outcome}</b>${joint}${later}
      <p>${parts.join(' · ')}</p>${trainingScreen(c)}${details.length ? `<p>${details.join(' · ')}</p>` : ''}${readers}</li>`;
  }

  function development(records) {
    if (digits || !Array.isArray(records)) return '';
    const r = records.find(item => item?.area === area && item.run_number === 8);
    if (!r) return '';
    const cycles = r.cycles || [];
    const kept = r.accepted_cycles || cycles.filter(c => c.outcome === 'kept').map(c => c.k);
    const passed = cycles.filter(c => c.screen_passed).length;
    const gates = cycles.map(c => c.gate).filter(Boolean);
    const review = gates.length && gates.every(g => g.decided_by === 'metric_rule' && g.metric_passed === false && g.reviewer_decision === 'skip')
      ? `<p>The metric rule rejected all ${num(gates.length)} edits that reached validation. The reviewer also recommended skipping each one.</p>` : '';
    const result = kept.length ? 'Kept edits from iteration' + (kept.length > 1 ? 's ' : ' ') + kept.map(num).join(', ') : 'No edits kept';
    const cost = Number.isFinite(r.cost_usd) ? ' · $' + r.cost_usd.toFixed(4) : '';
    const overlap = Number.isFinite(r.overlap_count) && Number.isFinite(r.overlap_fit)
      ? `<p>Across runs, ${num(r.overlap_count)} earlier training images appeared in validation and ${num(r.overlap_fit)} earlier validation images appeared in training.</p>` : '';
    return `<details class="apo-development">
      <summary>Development results · Run ${num(r.run_number)} · ${num(passed)} of ${num(cycles.length)} passed training · ${result}</summary>
      ${review}
      <p><b>Why check each reader?</b> At iteration 5, panel recall stayed at 44%. Luna caught two more AI images. Gemini caught two fewer and falsely flagged two more real photos. Each comparison includes repeat readings on cases where the panel changed.</p>
      <p><b>Training and validation only.</b> The run stopped before benchmark scoring. The earlier benchmark now serves as development data. The protected test is reserved for the final evaluation.</p>
      <p><b>${esc(r.base_version)} → ${esc(r.final_version)}</b> · ${num(r.training_n)} training images · ${num(r.gate_n)} validation images${cost}</p>
      ${overlap}
      <p>The training batch covers ${num(r.batch_n)} images per iteration. Each standard API call contains 10 images for GPT-6 Luna and 1 for Gemini 3.1 Flash-Lite.</p>
      <p>Each draft can use up to ${num(r.draft_max_errors)} misaligned and ${num(r.draft_max_correct)} correct examples. The training screen checks how many answers the draft fixes or breaks before validation.</p>
      ${gateRule(r)}
      ${cycles.length ? `<ol>${cycles.map(evidence).join('')}</ol>` : '<p>No iteration details are available yet.</p>'}
      <p>Run ID <code>${esc(r.experiment_id)}</code>${r.revision ? ` · Revision <code>${esc(r.revision)}</code>` : ''}</p>
    </details>`;
  }

  function historicalTakeaway(r) {
    if (r.same_read) return 'No edit was kept. The starting predictions were reused without a second evaluation.';
    const shifts = r.judges.map(j => j.after_vs_before?.delta);
    const kept = r.accepted_cycles || [];
    if (!kept.length) return 'No edit was kept.';
    const change = shifts.every(n => n < 0) ? 'Both judges got fewer answers right.' :
      shifts.every(n => n > 0) ? 'Both judges got more answers right.' :
      shifts.every(n => n === 0) ? 'Both scores stayed the same.' : 'The effect varied by judge.';
    return `${change} The gate kept the edit${kept.length > 1 ? 's' : ''} from iteration${kept.length > 1 ? 's' : ''} ${kept.map(num).join(', ')}.`;
  }

  function scores(r) {
    const cycles = r.cycles || [];
    const mismatched = r.judges.filter(j => Number.isFinite(j.plain_batch) && Number.isFinite(j.before_batch) &&
      (j.plain_batch !== j.before_batch || j.before_batch !== j.after_batch));
    const note = mismatched.map(j => `<p class="apo-note"><b>${esc(judge(j.model))}</b> used ${num(j.plain_batch)} image${j.plain_batch === 1 ? '' : 's'} per call without a policy, ${num(j.before_batch)} at the start and ${num(j.after_batch)} with the kept policy. This comparison changes both the rules and the number of images per standard API call.</p>`).join('');
    const cost = Number.isFinite(r.cost_usd) ? ' · $' + r.cost_usd.toFixed(4) + ' run cost' : '';
    const scored = m => `<b>${num(m?.right)}</b>${m?.unanswered ? `<small>${num(m.unanswered)} unanswered</small>` : ''}`;
    const rows = r.judges.map(j => `<tr>
      <th scope="row">${esc(judge(j.model))}</th>
      <td data-col="No policy">${scored(j.plain)}</td>
      <td data-col="Starting policy">${scored(j.before)}</td>
      <td data-col="Kept policy">${scored(j.after)}</td>
      <td data-col="Kept vs. start">${delta(j.after_vs_before?.delta)}</td>
      <td data-col="Kept vs. no policy">${delta(j.after_vs_plain?.delta)}</td>
    </tr>`).join('');
    const pairs = r.judges.map(j => {
      const pair = j.after_vs_before;
      if (r.same_read || !Number.isFinite(pair?.gained) || !Number.isFinite(pair?.lost)) return '';
      return `<p><b>${esc(judge(j.model))}</b> · The kept policy corrected ${num(pair.gained)} starting errors and introduced ${num(pair.lost)} new errors.</p>`;
    }).join('');
    const context = r.drafter_context === 'text_only' ? 'text only' :
      r.drafter_context === 'text_and_images' ? 'text and images requested' : 'input setting unavailable';
    return `<p><b>${historicalTakeaway(r)}</b></p>
      <p>Exploratory results on the working benchmark · Correct answers out of ${num(r.benchmark_n)} ${digits ? 'digits' : 'images'}.</p>
      <table aria-label="Correct answers and changes for each policy">
        <thead><tr><th scope="col">Standard API judge</th><th scope="col">No policy</th>
          <th scope="col">Starting policy</th><th scope="col">Kept policy</th>
          <th scope="col">Kept vs. start</th><th scope="col">Kept vs. no policy</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      ${note}
      <details class="apo-evidence"><summary>Review ${num(cycles.length)} iterations and validation decisions</summary>
        ${rates(r)}${pairs}
        <p>Run ${num(r.run_number)} · ${num(r.training_n)} training examples · ${num(r.gate_n)} validation examples · ${esc(r.drafter_model)} · ${context}${cost}</p>
        ${gateRule(r)}
        <p>Misaligned examples show where a judge disagreed with the reference label. Aligned examples show correct calls to preserve. Each iteration lists the images attached to its draft, counted once even on retries.</p>
        ${cycles.length ? `<ol>${cycles.map(evidence).join('')}</ol>` : '<p>No iteration details are available for this run.</p>'}
        <p>Run ID <code>${esc(r.experiment_id)}</code></p>
      </details>`;
  }

  // A dated inventory of the hosted site. Keep logged attempts separate from scored runs.
  function coverage(data, url) {
    if (data.schema !== 'rush.audit-coverage/1' || !data[area]) throw new Error('Unknown inventory');
    const {full, summaries, notes, stopped, one_offs} = data[area];
    const demo = digits ? 'mnist' : 'genai';
    const source = 'https://github.com/attdobi/RUSH/blob/main/';
    const decisions = new URL('decisions-audit.json', current);
    decisions.search = report.search;
    const schedules = new URL('kg-schedules.json', current);
    schedules.search = report.search;
    const repeatability = new URL('repeatability.json', current);
    repeatability.search = report.search;
    const anchors = new URL('anchor-study.json', current);
    anchors.search = report.search;
    const rules = new URL('rule-study.json', current);
    rules.search = report.search;
    const growth = new URL('kg-growth.json', current);
    growth.search = report.search;
    const focused = new URL('focused-batches.json', current);
    focused.search = report.search;
    const brief = new URL('brief-study.json', current);
    brief.search = report.search;
    const asset = name => new URL(name + report.search, current).href;
    const ledgers = {
      ...(digits ? {digitExpanded: ['MNIST run 15 · 200 training images (JSON)', asset('digit-expanded.json')],
                   digit: ['MNIST run 14 · Learning from the digit question (JSON)', asset('digit-start.json')]}
        : {treeStudy: ['GenAI · Growing trees and choosing examples (JSON)', asset('tree-study.json')],
           expanded: ['GenAI run 21 · 200 training images (JSON)', asset('cold-expanded.json')],
           wide: ['GenAI run 20 · 40 training images per step (JSON)', asset('cold-wide.json')]}),
      ...(!digits && {
        cold: ['Run 19 · GenAI cold start (JSON)', asset('cold-start.json')],
        gemini: ['Simple base prompt · Gemini 3.1 and 3.5 Flash-Lite (JSON)', asset('cold-gemini.json')],
        memory: ['Drafter–gate feedback loop (JSON)', asset('drafter-memory.json')]
      }),
      ...(!digits && {brief: ['GenAI runs 17 and 18 · Plain question, KG and prompt optimization (JSON)', brief.href]}),
      ...(!digits && {focused: ['GenAI runs 15 and 16 · Mixed and focused training (JSON)', focused.href]}),
      ...(!digits && {growth: ['GenAI run 14 · Five steps of graph optimization (JSON)', growth.href]}),
      ...(!digits && {rules: ['GenAI one-rule study and repeat scores (JSON)', rules.href]}),
      ...(!digits && {anchors: ['GenAI drafter image selection and structural checks (JSON)', anchors.href]}),
      ...(!digits && {repeatability: ['Rechecks and drafter images (JSON)', repeatability.href]}),
      ...(!digits && {schedules: ['KG training schedules and Haiku check (JSON)', schedules.href]}),
      apo: ['Policy edits and direct questions (JSON)', report.href],
      ...(!digits && {judges: ['Three GenAI judges · Prompt and cache checks (JSON)', judgeAudit.href]}),
      ...(!digits && {batching: ['Images per API request (JSON)', batching.href]}),
      baseline: ['Zero-shot questions and tree scores', source + 'docs/zero-shot-baseline.md'],
      decisions: ['Decisions follow-up (JSON)', decisions.href]
    };
    const list = rows => `<ul>${rows.map(row =>
      `<li><span>${esc(row.label)}</span><span>${row.ids.map(id => `<code>${esc(id)}</code>`).join('')}</span></li>`
    ).join('')}</ul>`;
    const links = full.map(({id, label}) => {
      const graph = id.startsWith('exp-');
      const path = graph ? `run=${encodeURIComponent(id)}#run-history` : `tree=${encodeURIComponent(id)}#policy-tree`;
      return `<li><a href="?demo=${demo}&amp;${path}">${esc(label)}</a><code>${esc(id)}</code></li>`;
    }).join('');
    const groups = Object.entries(ledgers).map(([key, [name, href]]) =>
      `<a href="${esc(href)}">${name}</a>${list(summaries.filter(r => r.source === key))}`
    ).join('');
    const count = summaries.reduce((n, row) => n + row.ids.length, 0);
    const date = new Date(data.checked_on + 'T00:00:00Z').toLocaleDateString('en-GB', {dateStyle: 'long', timeZone: 'UTC'});
    return `<details class="apo-coverage">
      <summary>December records · ${digits ? 'MNIST digits' : 'GenAI images'}</summary>
      <p>Checked on the hosted site on ${esc(date)}. Counts refer to records. A shared run may include several models.</p>
      <details><summary>${num(full.length)} full run records</summary>
        <p>Open a knowledge graph in Run history or a tree in Prompt lab.</p><ul>${links}</ul>
      </details>
      <details><summary>${num(count)} runs with summaries only</summary>
        <p>Each link opens the source for the IDs below it. Development runs are exploratory.</p>${groups}
      </details>
      <details><summary>Checks with incomplete records</summary>
        <p>The <a href="${source}EXPERIMENTS-AND-LEARNINGS.md">study log</a> identifies these earlier checks. They have no separate run page or results file here.</p>
        ${list(notes)}
        ${stopped.length ? `<p><b>Stopped attempts</b> · Excluded from model results.</p>${list(stopped)}` : ''}
        <p><b>One-off checks without a run ID</b> · ${one_offs.map(esc).join(' · ')}</p>
        <p>${esc(data.unassigned)}</p>
      </details>
      <a href="${esc(url)}">Record list for both datasets (JSON)</a>
    </details>`;
  }

  function render(data) {
    if (data.schema !== 'rush.apo-comparison/1' || !Array.isArray(data.runs)) throw new Error('Missing comparison');
    const runs = data.runs.filter(r => r?.area === area && [2, 6, 13].includes(r.run_number) && Array.isArray(r.judges) && r.judges.length);
    if (!runs.length) throw new Error('No comparison for this dataset');
    const menu = runs.length > 1 ? `<label>Historical run <select id="apo-run" class="ui-field">${runs.map((r,i) =>
      `<option value="${i}">${esc(label(r))}</option>`).join('')}</select></label>` : `<span>Historical · ${esc(label(runs[0]))}</span>`;
    card.innerHTML = `<div class="apo-meta">${menu}<a href="${esc(report.href)}">Aggregate data (JSON)</a></div>
      <h3 id="apo-title">Did editing the knowledge graph improve the score?</h3>
      <p><a href="#coldGraph">${digits ? 'MNIST runs 14 and 15 · Proposed rules and digit errors' : 'GenAI runs 19–21 · Proposed rules and validation results'} →</a></p>
      ${digits ? '' : '<p><a href="#treeReportMount">Compare the learned trees and low-confidence examples →</a></p><p><a href="#briefStudy">Compare Gemini versions and inspect the simple base prompt →</a></p>'}
      <div class="apo-results" aria-live="polite">${scores(runs[0])}</div>
      ${development(data.development)}
      ${treeMemo(data.tree)}${treeMemo(data.tree_with_feedback, true)}`;
    const index = new URL('audit-coverage.json', current);
    index.search = report.search;
    fetch(index.href, {mode: 'same-origin'}).then(response => {
      if (!response.ok) throw new Error('Inventory unavailable');
      return response.json();
    }).then(data => {
      card.insertAdjacentHTML('beforeend', coverage(data, index.href));
    }).catch(() => {
      card.insertAdjacentHTML('beforeend', '<p>The December record list is unavailable.</p>');
    });
    card.querySelector('#apo-run')?.addEventListener('change', e => {
      card.querySelector('.apo-results').innerHTML = scores(runs[Number(e.target.value)]);
    });
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error('Comparison unavailable');
    return response.json();
  }).then(render).catch(() => {
    card.innerHTML = '<h3 id="apo-title">Knowledge graph edits</h3><p>No recorded comparison is available for this dataset.</p>';
  });
})();

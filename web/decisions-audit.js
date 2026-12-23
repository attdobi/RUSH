// Aggregate results only. Load after findings.js and resolve the report beside this script.
(() => {
  'use strict';
  const tiles = document.querySelector('#findingsContent > .fx-tiles');
  if (!tiles || document.getElementById('decisions-audit')) return;

  const script = new URL(document.currentScript.src);
  const report = new URL('decisions-audit.json', script);
  const build = script.searchParams.get('v') || document.querySelector('meta[name="build-id"]')?.content;
  if (build) report.searchParams.set('v', build);
  const digits = window.rushActiveDemo?.()?.id === 'mnist';
  const area = digits ? 'MNIST_Digits' : 'Generative_AI';
  const name = digits ? 'MNIST digits' : 'GenAI images';
  const audit = document.createElement('section');
  audit.id = 'decisions-audit';
  audit.setAttribute('aria-labelledby', 'da-title');
  audit.innerHTML = `<h3 id="da-title">Follow-up on ${name}</h3><p>Loading the recorded results…</p>`;
  tiles.before(audit);

  const esc = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const count = n => n.toLocaleString('en-US');
  const money = n => `$${n.toFixed(4)}`;
  const pct = (n, places = 1) => `${Number((100 * n).toFixed(places))}%`;
  const code = s => `<code>${esc(s)}</code>`;
  const models = {
    'decisions/gpt-6-luna': 'GPT-6 Luna',
    'decisions/gemini-decision-2': 'Gemini Decision 2',
    'openai/gpt-6-luna-low': 'GPT-6 Luna (low)',
    'google/gemini-3.1-flash-lite': 'Gemini 3.1 Flash-Lite',
    'two_judges': 'GPT-6 Luna (low) and Gemini 3.1 Flash-Lite',
    'anthropic/claude-haiku-5-5-low': 'Claude Haiku 5.5'
  };
  const modelLabel = id => `${models[id]} · ${id.startsWith('decisions/') ? 'Decisions API' : 'standard API'}`;
  const methods = {
    direct: 'Direct question', tuned: 'Direct question, tuned cutoff', tree: 'Fixed tree',
    tree_tuned: 'Tree probability, tuned cutoff', full: 'Full graph', subgraph: 'Routed graph',
    consensus: 'Agreement on the full graph', tie_break: 'Full graph with a third vote'
  };

  function comparison(rows, graph) {
    const pairs = graph ? [['full', 'subgraph']] : [['direct', 'tree']];
    if (!graph && !digits) pairs.push(['tuned', 'tree_tuned']);
    const lines = rows.filter(r => r.method === pairs[0][0]).map(({model}) => pairs.map(([left, right]) => {
      const score = method => rows.find(r => r.method === method && r.model === model).benchmark.right;
      const mode = pairs.length === 1 ? '' : ` <span>${left === 'direct' ? '50% cutoff' : 'Cutoff tuned'}</span>`;
      return `<tr><th scope="row">${esc(models[model])}${mode}</th><td>${score(left)}</td><td>${score(right)}</td></tr>`;
    }).join('')).join('');
    const columns = graph ? ['Standard API', 'Full KG', 'Routed KG'] : ['Decisions API', 'Direct', 'Tree'];
    return `<table><caption>${graph ? 'Knowledge graph (KG)' : 'Direct question or fixed tree'}</caption>
      <thead><tr>${columns.map(c => `<th scope="col">${c}</th>`).join('')}</tr></thead><tbody>${lines}</tbody></table>`;
  }

  function highlights(rows, runs) {
    const direct = comparison(rows, false);
    if (digits) {
      const luna = rows.find(r => r.method === 'tree' && r.model === 'decisions/gpt-6-luna').benchmark;
      return `<div class="da-panes"><div>${direct}</div>
        <div><h4>When the tree had no answer</h4>
          <p>Luna refused a question on ${luna.refusals} test digits. Its tree returned ${luna.answered} labels. We counted the missing labels as wrong. Both direct runs and Gemini’s tree answered all ${luna.n}.</p>
          <p>This follow-up tested only the Decisions APIs on digits. The graph results below come from round one.</p>
        </div></div>`;
    }
    const graph = runs.find(r => r.kind === 'graph').settings;
    const third = runs.find(r => r.kind === 'tie_break');
    const ties = third.settings;
    const median = ties.median_call_ms?.[ties.tiebreaker];
    const before = rows.find(r => r.method === 'consensus').benchmark;
    const after = rows.find(r => r.method === 'tie_break').benchmark;
    const base = rows.find(r => r.model === 'decisions/gpt-6-luna' && r.method === 'direct').benchmark;
    const tuned = rows.find(r => r.model === 'decisions/gpt-6-luna' && r.method === 'tuned').benchmark;
    return `<div class="da-panes">
      <div>${direct}<p><b>Cutoff tuned</b> means we picked a score threshold on 100 validation images. The prompts and rules stayed fixed. Policy or prompt optimization (APO) changes the instructions themselves.</p><p>Lowering Luna’s direct cutoff from 50% to 12% caught ${tuned.tp - base.tp} more AI images and wrongly flagged ${tuned.fp - base.fp} more real photos.</p></div>
      <div>${comparison(rows, true)}
        <p>The standard API judges read either all the rules or a subset that Gemini Decision 2 selected for each image. Together the judges cost ${money(graph.full_pair_cost_usd)} for the full graph and ${money(graph.subgraph_pair_cost_usd)} with routing included.</p>
        <p>Gemini 3.1 Flash-Lite missed one answer in each graph test. The APIs and prompts differ from the tree test, so compare each model across its own row.</p>
      </div></div>
      <div class="da-vote"><h4>Haiku broke ties on the full graph</h4>
        <p>The judges agreed on ${before.answered} images. Asking Haiku on ${ties.ties} disagreements raised the score from <b>${before.right} to ${after.right} of ${after.n}</b>. The team caught ${after.tp} of ${after.positives} AI images and wrongly flagged ${after.fp} real photo. Unresolved cases counted as real photos in both scores, including ${after.unanswered} left after Haiku.</p>
        <p>Haiku returned ${ties.ties - ties.unresolved_ties} usable votes in ${third.calls} calls for ${money(third.cost_usd)} extra.${median == null ? '' : ` Median response time was ${(median / 1000).toFixed(1)} seconds per call.`} The two primary judges ran on every image.</p>
      </div>`;
  }

  function errors(rows) {
    if (digits) return '';
    const nameOf = r => r.method === 'consensus' ? 'Two judges' : r.method === 'tie_break' ? 'With Haiku' : modelLabel(r.model);
    return `<details class="da-errors"><summary>Compare AI images caught and real photos wrongly flagged</summary>
      <p>Each column counts images out of 100. Higher recall catches more AI images. A lower false positive rate protects more real photos.</p>
      <table><thead><tr><th scope="col">Model and method</th><th scope="col">AI caught</th><th scope="col">False alarms</th></tr></thead>
      <tbody>${rows.map(r => `<tr><th scope="row">${esc(nameOf(r))}<br><span>${methods[r.method]}</span></th><td>${r.benchmark.tp}</td><td>${r.benchmark.fp}</td></tr>`).join('')}</tbody></table>
      <p>Gemini 3.1 Flash-Lite left one photo unanswered in each graph test. A missing answer earns no credit for an individual judge. Both voting rules leave unresolved images unflagged.</p>
    </details>`;
  }

  function explanation(split, tree) {
    return `<details><summary>How we tested and counted answers</summary>
      <p>Each Decisions API received one image per call. It answered ${digits ? 'one ten-way digit question' : 'one yes or no question'} directly or answered all ${tree.questions_per_image} questions in a fixed tree. We followed the yes branch at 50% or higher. A missing answer stopped a path only if it reached that question.</p>
      ${digits ? `<p>For the direct question we used the digit the provider chose, including on ties. Precision, recall and false positive rates below average the ten digits equally.</p>` :
        `<p>We flag an image when its probability of being AI-generated reaches the cutoff. At 20% probability, a 50% cutoff leaves it unflagged and a 12% cutoff flags it. Confidence in the preferred answer can be 80% for “real” in both cases.</p><p>The 50% cutoff applies to the direct score or to each branch of the fixed tree. For the tuned tree cutoff we combined probabilities across all paths into one score for “AI”. For each model and method, we tried every distinct score on ${split.validation_n} validation images. We kept the cutoff with the most correct answers. For ties, we took the upper middle of the first longest stretch of equally good cutoffs. We froze it before scoring the ${split.benchmark_n} benchmark images. Rescoring used the original calls.</p>
         <p>The standard API judges generated a label and a short reason for each image. Luna used low reasoning effort. The full graph supplied every rule. For the routed graph, Gemini Decision 2 picked relevant rules and kept required context. For the vote, both full-graph judges had to agree to flag an image. Haiku voted only when two valid answers differed.</p>
         <p>Recall measures the share of AI images caught. Precision measures how many flagged images were AI. The false positive rate measures the share of real photos flagged.</p>`}
      <p>Coverage counts images with an answer. Missing answers count as wrong${digits ? '' : ', except in the two voting scores where unresolved cases count as real photos'}. The runs below show scores for all images and for answered images alone.</p>
      <p>Split fingerprint for ${split.validation_n} validation and ${split.benchmark_n} test images</p>${code(split.fingerprint)}
    </details>`;
  }

  function score(row) {
    const b = row.benchmark;
    const v = row.validation;
    const cut = row.threshold == null ? '' : ` · ${row.method === 'subgraph' ? 'Routing cutoff' : 'Cutoff'} ${pct(row.threshold, 5)}`;
    return `<div class="da-score">
      <h5>${methods[row.method]} · ${esc(modelLabel(row.model))}${cut}</h5>
      <p><b>${b.right}/${b.n} correct (${pct(b.accuracy)})</b> · ${b.answered}/${b.n} answered (${pct(b.coverage)}) · ${b.valid_right}/${b.answered} correct among answers</p>
      <p>Precision ${pct(b.precision)} · Recall ${pct(b.recall)} · False positive rate ${pct(b.fpr)}</p>
      <p>Test cost ${money(b.cost_usd)} · ${money(b.usd_per_1000)} per 1,000 images</p>
      ${v ? `<p>Validation · ${v.right}/${v.n} correct · ${v.answered}/${v.n} answered</p>` : ''}
    </div>`;
  }

  function runDetails(run, rows) {
    const s = run.settings;
    const title = run.kind === 'direct' ? `Direct question · ${modelLabel(s.model)}` : {
      tree: 'Fixed decision tree',
      graph: 'Full and routed knowledge graph', tie_break: 'Haiku on disagreements'}[run.kind];
    const settings = [];
    if (s.model) settings.push(['Model', code(s.model)]);
    if (s.models || s.judges) settings.push([s.models ? 'Models' : 'Judges', (s.models || s.judges).map(code).join(', ')]);
    if (s.questions_per_image) settings.push(['Questions per image', s.questions_per_image]);
    if (run.kind === 'tree') settings.push(['Scope', `Whole tree · ${s.k_max} growth steps`], ['Tree fingerprint', code(s.tree_fingerprint)]);
    if (run.kind === 'graph') settings.push(['Policy', code(s.policy_version)], ['Router', code(s.router)],
      ['Routing', `${pct(s.threshold)} cutoff · ${count(s.router_questions)} questions in ${s.router_calls} calls · ${money(s.router_cost_usd)}`]);
    if (run.kind === 'tie_break') settings.push(['Source run', code(s.source)], ['Third judge', code(s.tiebreaker)],
      ['Coverage', `${s.invalid_primary} missing primary vote · ${s.unresolved_ties} of ${s.ties} ties unresolved`],
      ['Change', `${s.gained} more AI images caught · ${s.lost} more real photo flagged`]);
    if (s.concurrency) settings.push(['Parallel calls', s.concurrency]);
    settings.push(['Cost limit', `$${s.max_cost_usd.toFixed(2)}`],
      ['Failures', `${run.errors} call errors · ${run.question_errors} question errors (including ${run.refusals} refusals) · ${run.safety_blocks} safety blocks`]);
    const provenance = {run_metadata: 'Run metadata', run_batch: 'Run batch', runner_commit: 'Scoring code'};
    return `<details class="da-run">
      <summary>${esc(title)} <span>${count(run.calls)} calls · ${money(run.cost_usd)}</span></summary>
      <dl>${[['Run ID', code(run.run_id)], ['Local revision', `${code(run.revision)} · ${provenance[run.revision_source]}`], ...settings]
        .map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join('')}</dl>
      <div class="da-scores">${rows.filter(r => r.run_id === run.run_id).map(score).join('')}</div>
    </details>`;
  }

  function render(data) {
    if (data.schema !== 'rush.decisions-audit/1') throw new Error('Unknown report format');
    const split = data.splits[area];
    const rows = data.rows.filter(r => r.area === area);
    const runs = data.runs.filter(r => r.area === area);
    const total = field => runs.reduce((sum, r) => sum + r[field], 0);
    const tree = runs.find(r => r.kind === 'tree').settings;
    return `<div class="da-meta"><span>Follow-up · 21 December 2026</span>
        <a href="${esc(report.href)}">Aggregate data (JSON)</a>
        <a href="https://github.com/attdobi/RUSH/blob/main/docs/decisions-audit.md" target="_blank" rel="noopener">Methods and source code</a></div>
      <h3 id="da-title">Asking directly beat the fixed tree on ${name}</h3>
      <p>Each score counts correct answers on the same <b>${split.benchmark_n} ${name}</b> used in round one. These follow-up runs are exploratory.</p>
      ${highlights(rows, runs)}
      ${errors(rows)}
      ${explanation(split, tree)}
      <details class="da-runs"><summary>Inspect ${runs.length} runs <span>${count(total('calls'))} calls · ${money(total('cost_usd'))}</span></summary>
        <p>Run totals count each call once, including validation. ${digits ? 'The tree run includes both models. Each score shows its test cost separately.' : 'Row costs overlap. Changing the cutoff reuses the same answers. Each routed score includes the router, shared across judges. The Haiku run adds only the third votes. Its score includes both original judges.'}</p>
        ${runs.map(r => runDetails(r, rows)).join('')}
      </details>`;
  }

  fetch(report.href, {mode: 'same-origin'}).then(response => {
    if (!response.ok) throw new Error('No report');
    return response.json();
  }).then(data => {
    audit.innerHTML = render(data);
    const earlier = document.createElement('h3');
    earlier.className = 'da-earlier';
    earlier.textContent = `Round one · Earlier results on ${name}`;
    tiles.before(earlier);
  }).catch(() => {
    audit.innerHTML = `<h3 id="da-title">Follow-up on ${name}</h3><p>The follow-up report is unavailable. The results below are from round one.</p>`;
  });
})();

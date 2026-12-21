// Findings: what round one of the tree versus knowledge graph study found (18 to 20 December 2026).
// The numbers are copied from docs/FINDINGS-round-one.md (PR 14), which cites every run id and
// commit. Each experiment links to its run on this site when the site has its record; the links
// are checked against the site's own run lists, so a run that is not on the site says so.
// No API call here can start a job or spend money: GET requests only.
(() => {
  const host = document.querySelector('#findingsContent');
  if (!host) return;

  const icon = d => `<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="${d}"/></svg>`;
  const right = icon('M4 12h16m-6-6 6 6-6 6');
  const external = icon('M6 18 18 6M7 6h11v11');

  // Four headline numbers.
  const TILES = [
    ['173', 'of 200', 'Best so far: the hand-written knowledge graph, read by Gemini 3.1 Flash-Lite. The decision trees got 158 and 152.'],
    ['3% to 36%', '', 'False alarms on real photos when the old F1 gate accepted a grown tree. The recall and false-positive gates now refuse it.'],
    ['23', 'of 200', 'Luna answers that change between two identical reads. Edits moved 0 to 5 images, so the gate rightly kept none.'],
    ['46 to 62', 'of 100', 'AI images the panel finds once a third judge (Haiku 5.5) votes, with no real photo flagged.']
  ];

  // Right answers on the 200 benchmark images (100 AI images, 100 real photos), GenAI.
  const BENCH = [
    { name: 'Knowledge graph, Gemini', kind: 'graph', right: 173, meta: '83% of AI images found, 9% of real photos flagged, $1.31 per 1,000 images' },
    { name: 'Seed tree (4 questions), Gemini', kind: 'tree', right: 158, meta: '61% found, 3% flagged' },
    { name: 'Grown tree, old F1 gate, Gemini', kind: 'tree', right: 152, meta: '88% found, 36% flagged' },
    { name: 'Seed tree, Decisions API, tuned cut', kind: 'tree', right: 152, meta: '81% found, 29% flagged, $0.15 to $0.18 per 1,000' },
    { name: 'Knowledge graph, Luna, 10 images a call', kind: 'graph', right: 144, shown: '144 to 150', meta: '45% found, 1% flagged, about $0.29 per 1,000' },
    { name: 'Seed tree, Luna', kind: 'tree', right: 108, meta: '2% flagged' },
    { name: 'Seed tree, Decisions API, default cut', kind: 'tree', right: 105, meta: 'calls almost every image real' }
  ];

  // Each experiment: verdict group, title, the one-line result, the details, and its runs.
  // run: [kind, id, area]; kind "graph" opens the Run page, "tree" opens the Prompt lab tree.
  const GENAI = 'Generative_AI';
  const MNIST = 'MNIST_Digits';
  const EXPERIMENTS = [
    { group: 'held', title: 'Knowledge graph against decision tree', result: 'The graph got 173 of 200 benchmark images right, the seed tree 158 and the grown tree 152.',
      body: [
        'The graph’s lead over both trees is beyond chance (paired tests, p 0.013 and 0.009).',
        'Trees starve: with 100 training images, a leaf three or four questions down sees a handful of images, and one wrong yes or no sends an image down the wrong branch for good. The graph lets the judge weigh every cue at once.',
        'A tree takes more calls: one question per call along each image’s path, where the graph is one call per image.'
      ], runs: [['tree', 'texp-20261220T043111-6391ea', GENAI]] },
    { group: 'held', title: 'Recall and false-positive gates instead of F1', result: 'F1 accepted a tree that raised false alarms from 3% to 36%. The new gate refuses it.',
      body: [
        'Recall and false-positive rate are two separate gates. One may slip by at most 0.03 while the other improves, never both.',
        'Every validation image counts, flipped images are read again twice, and a sign test must show more images flipped right than wrong beyond chance.'
      ], runs: [['tree', 'texp-20261220T043111-6391ea', GENAI]], untracked: 'The replay under the new gate was a one-off check with no run record.',
      more: ['#about-gate', 'How the gate works'] },
    { group: 'held', title: 'A third judge', result: 'Gemini, Luna and Haiku 5.5 by majority found 62 to 63 of 100 AI images, against 46 for two judges, with no real photo flagged.',
      body: [
        'With two judges a disagreement is a tie, and a tie counts as not flagged, so the panel flags an AI image only when both judges do.',
        'Terra as the third judge found 60 but costs four times as much as Haiku ($2.65 against $0.66 per 1,000 images).',
        'Not yet read on validation.'
      ], untracked: 'A one-off test on 200 development images, with no run record.' },
    { group: 'held', title: 'Images per call', result: 'Gemini is best at one image per call. Luna is best at ten, at a quarter of the cost.',
      table: {
        head: ['Images per call', '1', '10', '25', '50'],
        rows: [['Gemini, right of 200', '168', '154', '140', '125'], ['Luna, right of 200', '118', '153', '155', '144'],
          ['Gemini, $ per 1,000', '1.31', '0.55', '0.46', '0.57'], ['Luna, $ per 1,000', '1.14', '0.29', '0.22', '0.19']]
      },
      body: ['Batches now mix AI images and real photos in every call. Batches sorted by class had flattered almost every batched result.'],
      untracked: 'One-off tests on 200 development images, with no run record.' },
    { group: 'held', title: 'A shortcut in the data, caught', result: '249 of 250 AI images are square, against 171 of 250 real photos. A tree question “are width and height equal?” passed every training check; only the gate refused it.',
      body: ['Images are never cropped. A shortcut check now decides whether a rule like this really helps to classify.'],
      runs: [['tree', 'texp-20261220T063458-d47958', GENAI]] },

    { group: 'not', title: 'Drafter fixes', result: 'Drafts stopped doing harm but stayed too small: 0 of 5 edits kept, all within chance.',
      body: [
        'Feedback with the gate rule, contrast examples and a training screen with one redraft. Each gated edit held or raised recall with false positives flat, but moved a net 0 to 5 of 200 images.',
        'The drafter barely reasons: 70 reasoning tokens over 8 calls. Cost $5.01.'
      ], runs: [['graph', 'exp-20261220T162612-9bb68d', GENAI]] },
    { group: 'not', title: 'Several drafts gated together, GenAI images', result: 'Cheaper ($3.87 against $5.01), but both stacks were rejected as chance.',
      body: [
        'Iterations 1, 3 and 4 together: 4 images flipped right and 7 wrong after the re-reads. Iterations 5 and 6: 5 right, 5 wrong.',
        'Two identical reads of the same 200 images differ on 23 of Luna’s answers, as many as the edits move.'
      ], runs: [['graph', 'exp-20261220T203715-1b5796', GENAI]] },
    { group: 'not', title: 'Several drafts gated together, MNIST digits', result: 'Training mistakes fell from 5 to 2, but only 1 validation digit flipped right, so the gate called it chance.',
      body: ['The flip check needs at least 4 right flips and none wrong. Cost $2.22.'],
      runs: [['graph', 'exp-20261220T210144-9cc0f1', MNIST]] },
    { group: 'not', title: 'Knowledge graph on MNIST digits', result: 'Near the ceiling: Luna gets 194 of 200 benchmark digits and Gemini 185, so there is little for an edit to fix.',
      body: [
        'The first run drafted no edit ($0.79). The second drafted two real edits that passed the screen, and the gate kept neither ($1.55).',
        'With two judges, every disagreement on ten classes is a tie, so the two-judge panel (179 or 180) scores below Luna alone.'
      ], runs: [['graph', 'exp-20261220T182042-03c0a1', MNIST], ['graph', 'exp-20261220T184803-5751ee', MNIST]] },
    { group: 'not', title: 'Cheaper routes: sub-graph, cascade, Decisions API', result: 'Cost levers, not quality gains yet.',
      body: [
        'Sending each image only the relevant part of the graph got 177 of 200, within noise of the whole graph, but the router cost more than it saved.',
        'A cascade (tree first, unsure images to Gemini with the whole graph) kept quality at $1.00 instead of $1.30 per 1,000, on 80 images.',
        'The Decisions API on the seed tree got 152 at $0.15 per 1,000 once its cut was tuned, and 105 with the default cut.'
      ], untracked: 'The sub-graph router and the cascade were one-off tests with no run record, and the Decisions API read-out (texp-20261220T051030-63c5f0) has no iteration, which the site does not show yet.' },

    { group: 'running', id: 'forest', title: 'Five MNIST trees and their merge', result: 'Rerun started 3:40 PM Pacific on 20 December. Its trees open in Prompt lab when it finishes.',
      body: [
        'The first attempt stopped at $2.87: a rule kept a one-leaf tree from ever taking its first split. Tree 1 still grew three questions (closed oval: 0; one straight stroke: 1; closed loop: 8), raising validation accuracy from 0.10 to 0.41.',
        'On digits the drafter does far better than on generated images: 34% to 45% of its questions are useful, against 3 in 18.'
      ], more: ['?demo=mnist#policy-tree', 'MNIST trees in Prompt lab'] }
  ];

  const GROUPS = [
    ['held', 'What held up', 'is-good'],
    ['not', 'What did not work yet', 'is-risk'],
    ['running', 'Still running', 'is-cool']
  ];

  const NEXT = [
    'A bigger validation set, 500 to 1,000 images, so the gate can confirm small edits.',
    'A third judge or a confidence tie-break, so ties stop hiding AI images.',
    'Judges with reasoning off or at its lowest, and a lane of calls for each judge, for much faster runs.',
    'A drafter that reasons more and tests its cues as yes or no questions before writing a rule.',
    'Our bet on priors, tested: does a graph that states the fundamental rule learn from fewer examples than a tree?',
    'Five trees on GenAI images too, a paid run that waits for a go-ahead.',
    'Final numbers on the 200 benchmark images no arm has read yet.'
  ];

  const max = 200;
  const bar = (row) => `
    <li class="fx-bar is-${row.kind}">
      <p class="fx-bar-name">${row.name}<small>${row.meta}</small></p>
      <div class="fx-bar-track" aria-hidden="true"><i style="width:${(row.right / max * 100).toFixed(1)}%"></i></div>
      <p class="fx-bar-value"><b>${row.shown || row.right}</b><span class="ov-sr"> of 200 right</span></p>
    </li>`;

  const runLink = ([kind, id, area]) => {
    const demo = area === MNIST ? 'mnist' : 'genai';
    const href = kind === 'graph' ? `?demo=${demo}&run=${encodeURIComponent(id)}#run-history`
      : `?demo=${demo}&tree=${encodeURIComponent(id)}#policy-tree`;
    const label = kind === 'graph' ? 'Open the run' : 'Open the tree run';
    return `<a class="fx-run" data-run-kind="${kind}" data-run-id="${id}" href="${href}">${label} ${right}</a>`;
  };

  // Whether a finding can be traced to its run on this site. Settled once the run lists load;
  // a finding with no run at all says so from the start.
  const traceChip = (e) => e.id === 'forest' ? '<span class="fx-trace is-wait">On the site when it finishes</span>'
    : e.runs ? '<span class="fx-trace" data-trace></span>'
      : '<span class="fx-trace is-none">Not yet traceable on the site</span>';
  const experiment = (e) => `
    <details class="fx-exp"${e.id ? ` data-fx="${e.id}"` : ''}${e.untracked ? ' data-untracked' : ''}>
      <summary><span class="fx-exp-title">${e.title}</span><span class="fx-exp-result">${e.result}</span>${traceChip(e)}</summary>
      <div class="fx-exp-body">
        ${e.table ? `<div class="fx-table-wrap"><table class="fx-table"><thead><tr>${e.table.head.map((h, i) => `<th${i ? '' : ' scope="col"'}>${h}</th>`).join('')}</tr></thead>
          <tbody>${e.table.rows.map(r => `<tr>${r.map((c, i) => i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`).join('')}</tr>`).join('')}</tbody></table></div>` : ''}
        ${(e.body || []).map(p => `<p>${p}</p>`).join('')}
        ${e.untracked ? `<p class="fx-untracked">Not yet traceable on the site: ${e.untracked.charAt(0).toLowerCase() + e.untracked.slice(1)}</p>` : ''}
        ${e.runs || e.more ? `<p class="fx-links">${(e.runs || []).map(runLink).join('')}${e.more ? `<a class="fx-run" href="${e.more[0]}">${e.more[1]} ${right}</a>` : ''}</p>` : ''}
      </div>
    </details>`;

  host.innerHTML = `
    <div class="section-head compact">
      <p class="eyebrow">Findings, round one: 18 to 20 December 2026</p>
      <h2 id="findings-title">What the experiments <em>found</em></h2>
      <p>We grew a written policy two ways, as a knowledge graph and as a decision tree, on GenAI images and MNIST digits, with two low-cost AI judges (Gemini 3.1 Flash-Lite and GPT-6 Luna) and a strict gate on recall and false positives. Here is what held up, what did not, and what comes next.</p>
      <p>Each finding says whether its run is on this site, where every step can be audited. Findings from one-off tests are marked as not yet traceable; from the next round, every experiment runs through this site.</p>
    </div>
    <ul class="fx-tiles">
      ${TILES.map(([big, unit, text]) => `<li class="fx-tile"><p class="fx-big"><b>${big}</b>${unit ? ` <span>${unit}</span>` : ''}</p><p>${text}</p></li>`).join('')}
    </ul>
    <figure class="fx-chart">
      <figcaption><b>Right answers on 200 benchmark images</b> <span>GenAI images, 100 AI-made and 100 real photos. The line at 100 is what calling every image real would score.</span></figcaption>
      <p class="fx-legend"><span class="is-graph">Knowledge graph</span><span class="is-tree">Decision tree</span></p>
      <ol class="fx-bars" style="--chance:50%">${BENCH.map(bar).join('')}</ol>
    </figure>
    <div class="fx-groups">
      ${GROUPS.map(([key, title, tone]) => `
        <section class="fx-group ${tone}" aria-label="${title}">
          <h3 class="fx-group-title">${title}</h3>
          ${EXPERIMENTS.filter(e => e.group === key).map(experiment).join('')}
        </section>`).join('')}
    </div>
    <div class="fx-next">
      <h3>What comes next</h3>
      <ol>${NEXT.map(n => `<li>${n}</li>`).join('')}</ol>
      <p class="fx-foot">Round one cost about $29 in API calls through 20 December, plus up to $14 for the five-tree MNIST rerun. Every run id, commit and caveat is in the <a href="https://github.com/attdobi/RUSH/pull/14" target="_blank" rel="noopener">full write-up on GitHub ${external}</a></p>
    </div>`;

  // Check each run link against the site's own lists: say so when a run is not on this site,
  // and name the run by its number when it is.
  async function checkRuns() {
    if (typeof window.rushApiGetJson !== 'function') return;
    const [graphs, trees, forests] = await Promise.allSettled([
      window.rushApiGetJson('/api/experiments'),
      window.rushApiGetJson('/api/tree-experiments'),
      window.rushApiGetJson(`/api/tree-forests?area=${MNIST}`)
    ]);
    const graphList = graphs.status === 'fulfilled' ? (graphs.value?.experiments || []) : null;
    const treeList = trees.status === 'fulfilled' ? (trees.value?.experiments || []) : null;
    host.querySelectorAll('[data-run-id]').forEach((link) => {
      const list = link.dataset.runKind === 'graph' ? graphList : treeList;
      if (!list) return;
      const found = list.find(e => e.experiment_id === link.dataset.runId);
      if (!found) {
        const note = document.createElement('span');
        note.className = 'fx-missing';
        note.textContent = 'Its record is not on this site';
        link.replaceWith(note);
        return;
      }
      const area = found.area === MNIST ? 'MNIST' : 'GenAI';
      const number = Number.isFinite(Number(found.run_number)) && found.run_number !== null ? ` #${Number(found.run_number)}` : '';
      link.innerHTML = `${link.dataset.runKind === 'graph' ? `Open ${area} run${number}` : `Open the ${area} tree run`} ${right}`;
    });
    host.querySelectorAll('.fx-links').forEach((links) => {
      const notes = links.querySelectorAll('.fx-missing');
      if (notes.length > 1) {
        notes.forEach((n, i) => { if (i) n.remove(); });
        notes[0].textContent = 'Their records are not on this site';
      }
    });
    if (graphList && treeList) {
      host.querySelectorAll('.fx-exp').forEach((card) => {
        const chip = card.querySelector('[data-trace]');
        if (!chip) return;
        const found = card.querySelectorAll('.fx-links [data-run-id]').length;
        const missing = card.querySelectorAll('.fx-links .fx-missing').length;
        const all = found && !missing && !card.hasAttribute('data-untracked');
        chip.textContent = all ? 'Traceable on this site' : found ? 'Partly traceable on this site' : 'Not yet traceable on the site';
        chip.classList.add(all ? 'is-ok' : found ? 'is-part' : 'is-none');
      });
    }
    // When the five MNIST trees are on the site, the last experiment points at them.
    const forestList = forests.status === 'fulfilled' ? (forests.value?.forests || []) : [];
    const done = forestList.find(f => f.live && (f.status === 'completed' || f.status === 'readout_incomplete') && f.n_trees >= 2);
    const card = host.querySelector('[data-fx="forest"]');
    if (done && card) {
      card.querySelector('.fx-exp-result').textContent = `Finished: ${Number(done.n_trees)} trees and their merge are on the site.`;
      const chip = card.querySelector('.fx-trace');
      if (chip) { chip.textContent = 'Traceable on this site'; chip.className = 'fx-trace is-ok'; }
      const link = card.querySelector('.fx-links a');
      if (link) {
        link.href = `?demo=mnist&tree=${encodeURIComponent(done.forest_id)}#policy-tree`;
        link.innerHTML = `Open the MNIST trees ${right}`;
      }
      const group = card.closest('.fx-group');
      if (group && !group.querySelector('.fx-exp:not([data-fx="forest"])')) {
        group.querySelector('.fx-group-title').textContent = 'Just finished';
        group.classList.replace('is-cool', 'is-good');
        group.setAttribute('aria-label', 'Just finished');
      }
    }
  }
  checkRuns().catch(() => {});
})();

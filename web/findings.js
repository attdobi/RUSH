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
    ['174', 'of 200', 'GenAI images right with the hand-written knowledge graph read by Gemini. The same Gemini asked one plain question with no policy gets 162, a Decisions API 172 to 174; the trees 151 to 157.'],
    ['3% to 36%', '', 'False alarms on real photos when the old F1 gate accepted a grown tree. The recall and false-positive gates now refuse it.'],
    ['23', 'of 200', 'Luna answers that change between two identical reads. Edits moved 0 to 5 images, so the gate rightly kept none.'],
    ['46 to 62', 'of 100', 'AI images the panel finds once a third judge (Haiku 5.5) votes, with no real photo flagged.']
  ];

  // Each experiment: verdict group, title, the one-line result, the details, and its runs.
  // run: [kind, id, area]; kind "graph" opens the Run page, "tree" opens the Prompt lab tree.
  const GENAI = 'Generative_AI';
  const MNIST = 'MNIST_Digits';
  const EXPERIMENTS = [
    { group: 'held', title: 'One plain question, no policy', result: 'Asked once per image with no policy, a Decisions API got 172 to 174 of 200 GenAI images and 169 to 185 of 200 digits right: as good as the graph and better than every tree grown from labels, for $0.02 to $0.13 per 1,000 images.',
      body: [
        'The control we should have run first. The model already knows what a digit is and roughly what an AI image looks like, so a written policy has to beat its own judgment, not only the other policy.',
        'The fair test of the graph keeps the reader fixed: the same two chat judges, in the same call shapes, with the policy text replaced by the one question. On GenAI the graph helps Gemini (174 against 162, mostly fewer false alarms) and hurts Luna (137 to 150 against 167, it calls far fewer images AI). On MNIST it adds nothing for either (Gemini 185 against 187, Luna 192 to 194 against 194).',
        'The rest of the labeler instructions stayed in the prompt, so this isolates the policy text, not the whole prompt. A tree grown from the plain question then accepted no rule (see “Growing from the plain question”).'
      ], untracked: 'zero-shot runs zs-20261221T040654-7acf94, zs-20261221T040705-f5a1b6, zs-20261221T040719-308bcf and zs-20261221T040725-519bbf (Decisions API) and 20261221T042653-41a64db9 and 20261221T042849-2a14a703 (chat judges) are not shown on the site yet.' },
    { group: 'held', title: 'Knowledge graph against decision tree', result: 'The graph read by Gemini got 174 of 200 GenAI benchmark images right, the seed tree 157 and the grown tree 151.',
      body: [
        'The graph’s lead over both trees is beyond chance (paired tests, p 0.013 and 0.009).',
        'Trees starve: with 100 training images, a leaf three or four questions down sees a handful of images, and one wrong yes or no sends an image down the wrong branch for good. The graph lets the judge weigh every cue at once.',
        'A tree takes more calls: one question per call along each image’s path, where the graph is one call per image.'
      ], runs: [['tree', 'texp-20261220T043111-6391ea', GENAI]] },
    { group: 'held', title: 'Five MNIST trees and their merge', result: 'The model-written merge of five trees got 71.8% of the benchmark answers right (200 digits, each sent down the tree by both judges), against 43.3% for the best single tree.',
      body: [
        'Five trees grew 1 to 4 questions each. Two merges passed the validation gate against the best single tree: the model-written merge (11 leaves covering all ten digits, 63.5% on validation) and a fitted merge (52.0%). Cost $9.85.',
        'Nine distinct rules came up across the five trees, two of them in more than one tree: an early sign of the convergence the merge builds on.',
        'Still below the knowledge graph on the same 200 digits: Luna reading the graph gets 194 right (97%) and Gemini 185 (92.5%).',
        'A first attempt stopped at $2.87 on a rule that kept a one-leaf tree from taking its first split; it is not shown.'
      ], runs: [['forest', 'fexp-mnist5-20261220T234013', MNIST]] },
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

    { group: 'not', title: 'Growing from the plain question', result: 'A tree that starts from the plain question, asked as nine yes or no digit steps, accepted no rule in 15 iterations on 1,000 validation images. It got 177 of 200 benchmark digits; the same API asked “which digit?” once gets 185.',
      body: [
        'The tree version of the stove: keep the fundamental rule, learn the exceptions. The reader was Google’s Decisions API (gemini-decision-2), the drafter gpt-6.3-astra; 500 training and 1,000 validation images, so the gate could see a gain of about one point. $3.07 and under 10 minutes for 15 iterations, against about 32 minutes per tree for the chat-judge forest.',
        'Size was not the limit. The start tree is right so often that a leaf holds only 2 to 12 wrong training images, and of 189 candidate rules, 118 changed no label or left a side with fewer than 3 images. At the gate, 6 of 7 candidates moved about as many validation digits the wrong way as the right way.',
        'One rule looked real (“a single unbranched stroke from top to bottom” at the leaf for 1): it fixed 5 digits and broke 1, a flip test p of 0.109 against the 0.10 bar. A looser bar would have let it in; that trade of safety for growth is an open choice.',
        'Splitting the one question into nine steps already costs 8 digits (177 against 185).'
      ], runs: [['tree', 'texp-20261221T043529-a24860', MNIST]] },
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
        'The Decisions API on the seed tree got 152 at $0.164 per 1,000 once its cut was tuned, and 105 with the default cut.'
      ], untracked: 'The sub-graph router and the cascade were one-off tests with no run record, and the Decisions API read-out (texp-20261220T051030-63c5f0) has no iteration, which the site does not show yet.' },

  ];

  const GROUPS = [
    ['held', 'What held up', 'is-good'],
    ['not', 'What did not work yet', 'is-risk']
  ];

  // Tree against knowledge graph against one plain question: quality, cost and time on the same 200
  // benchmark images per area. Copied from docs/data/tree-vs-graph.comparison.json (PR 16, made
  // 2026-12-21 04:11 UTC from the stored run records and checked by a second reader).
  // group: 'question' (no policy), 'graph' or 'tree'. est: the value is an estimate.
  const NOT_SHOWN_ZS = 'Decisions API plain-question runs are not shown on the site yet';
  const NOT_SHOWN_ZSC = 'chat-judge plain-question runs 20261221T042653-41a64db9 and 20261221T042849-2a14a703 are not shown on the site yet';
  // The exact model behind each reader, with its provider page (checked 21 December 2026).
  const M = {
    gdec: 'gemini-decision-2',
    odec: 'gpt-6-luna (Decisions API)',
    gem: 'gemini-3.1-flash-lite',
    luna: 'gpt-6-luna, reasoning low'
  };
  const MODELS = [
    ['Google Decisions API reader', 'gemini-decision-2', [['https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/', 'launch post'], ['https://aistudio.google.com/docs/decisions-api', 'API docs']], 'Newest; no model card published'],
    ['OpenAI Decisions API reader', 'gpt-6-luna, through the Decisions API', [['https://developers.openai.com/api/docs/guides/decisions', 'Decisions guide'], ['https://developers.openai.com/api/docs/models/gpt-6-luna', 'model page']], 'The only model that API accepts'],
    ['Chat judge', 'gemini-3.1-flash-lite', [['https://deepmind.google/models/model-cards/gemini-3-1-flash-lite/', 'model card']], 'Chosen over the newer 3.5 Flash-Lite'],
    ['Chat judge', 'gpt-6-luna, reasoning low', [['https://developers.openai.com/api/docs/models/gpt-6-luna', 'model page']], 'Newest'],
    ['Drafter (writes tree questions and graph edits)', 'gpt-6.3-astra, reasoning medium', [['https://developers.openai.com/api/docs/models/gpt-6.3-astra', 'model page']], 'Newest']
  ];
  const NOT_SHOWN_DEC = 'Decisions API walks are not shown on the site yet';
  const LABELING = [
    { area: 'GenAI images', note: 'Is this image AI-generated? 100 AI-made images and 100 real photos.', rows: [
      { name: 'One plain question, Google Decisions API', model: M.gdec, group: 'question', right: 172, rightNote: 'no policy, no tree', usd: 0.118, wall: 7.4, untracked: NOT_SHOWN_ZS },
      { name: 'One plain question, OpenAI Decisions API', model: M.odec, group: 'question', right: 174, rightNote: '186 at a cut picked on validation', usd: 0.107, wall: 7.1, untracked: NOT_SHOWN_ZS },
      { name: 'One plain question, asked of Gemini', model: M.gem, group: 'question', right: 162, rightNote: 'no policy, 1 image a call', usd: 0.893, wall: 109.5, untracked: NOT_SHOWN_ZSC },
      { name: 'One plain question, asked of Luna', model: M.luna, group: 'question', right: 167, rightNote: 'no policy, 10 images a call', usd: 0.199, wall: 54.4, untracked: NOT_SHOWN_ZSC },
      { name: 'Knowledge graph, read by Gemini', model: M.gem, group: 'graph', right: 174, rightNote: 'the whole policy, 1 image a call', usd: 1.31, wall: 115.7, run: ['graph', 'exp-20261220T162612-9bb68d', GENAI], short: 'Graph' },
      { name: 'Knowledge graph, read by Luna', model: M.luna, group: 'graph', right: 144, rightNote: '10 images a call', usd: 0.29, wall: 74.2, run: ['graph', 'exp-20261220T162612-9bb68d', GENAI], short: 'Graph' },
      { name: 'Best tree, walked by Gemini', model: M.gem, group: 'tree', right: 157, rightNote: 'seed tree, one question a call', usd: 1.67, wall: 531.1, run: ['tree', 'texp-20261220T043111-6391ea', GENAI], short: 'Tree' },
      { name: 'Best tree, walked by Luna', model: M.luna, group: 'tree', right: 119, rightNote: 'grown tree', usd: 1.01, wall: 736.3, run: ['tree', 'texp-20261220T043111-6391ea', GENAI], short: 'Tree' },
      { name: 'Best tree, Google Decisions API', model: M.gdec, group: 'tree', right: 152, rightNote: 'at a cut picked on validation; 114 at 0.5', usd: 0.141, wall: 12.7, untracked: NOT_SHOWN_DEC },
      { name: 'Best tree, OpenAI Decisions API', model: M.odec, group: 'tree', right: 152, rightNote: 'at a cut picked on validation; 105 at 0.5', usd: 0.164, wall: 21.7, untracked: NOT_SHOWN_DEC }
    ] },
    { area: 'MNIST digits', note: 'Which digit, 0 to 9? 20 images of each digit.', rows: [
      { name: 'One plain question, Google Decisions API', model: M.gdec, group: 'question', right: 185, rightNote: 'no policy, no tree', usd: 0.131, wall: 4.0, untracked: NOT_SHOWN_ZS },
      { name: 'One plain question, OpenAI Decisions API', model: M.odec, group: 'question', right: 169, usd: 0.024, wall: 2.9, untracked: NOT_SHOWN_ZS },
      { name: 'One plain question, asked of Gemini', model: M.gem, group: 'question', right: 187, rightNote: 'no policy, 1 image a call', usd: 0.83, wall: 91.9, untracked: NOT_SHOWN_ZSC },
      { name: 'One plain question, asked of Luna', model: M.luna, group: 'question', right: 194, rightNote: 'no policy, 10 images a call', usd: 0.082, wall: 41.9, untracked: NOT_SHOWN_ZSC },
      { name: 'Knowledge graph, read by Gemini', model: M.gem, group: 'graph', right: 185, rightNote: '1 image a call', usd: 1.22, wall: 84.8, run: ['graph', 'exp-20261220T184803-5751ee', MNIST], short: 'Graph' },
      { name: 'Knowledge graph, read by Luna', model: M.luna, group: 'graph', right: 194, rightNote: '10 images a call', usd: 0.14, wall: 54.8, run: ['graph', 'exp-20261220T184803-5751ee', MNIST], short: 'Graph' },
      { name: 'Five trees merged, walked by Gemini', model: M.gem, group: 'tree', right: 153, rightNote: 'the model-written merge, the best of the five trees and two merges', usd: 1.04, wall: 482.7, est: true, run: ['forest', 'fexp-mnist5-20261220T234013', MNIST], short: 'Trees' },
      { name: 'Five trees merged, walked by Luna', model: M.luna, group: 'tree', right: 134, rightNote: 'the same merge', usd: 0.50, wall: 482.7, est: true, run: ['forest', 'fexp-mnist5-20261220T234013', MNIST], short: 'Trees' },
      { name: 'Five trees merged, Google Decisions API', model: M.gdec, group: 'tree', right: 120, rightNote: 'the same merge', usd: 0.161, wall: 9.2, untracked: NOT_SHOWN_DEC },
      { name: 'Five trees merged, OpenAI Decisions API', model: M.odec, group: 'tree', right: 48, rightNote: 'the fitted merge, its best; 34 on the model-written one', usd: 0.084, wall: 12.5, untracked: NOT_SHOWN_DEC },
      { name: 'Tree grown from the plain question, Google Decisions API', model: M.gdec, group: 'tree', right: 177, rightNote: 'nine yes or no steps, no rule accepted; its time is inside the 9.4 min run', usd: 0.155, wall: null, run: ['tree', 'texp-20261221T043529-a24860', MNIST], short: 'Tree from the plain question' }
    ] }
  ];
  const GROWING = [
    { name: 'Graph, GenAI, 5 iterations', group: 'graph', cost: 5.01, wall: 1472, kept: 'kept 0 edits', run: ['graph', 'exp-20261220T162612-9bb68d', GENAI], short: 'Graph' },
    { name: 'Graph, GenAI, 6 iterations, stacked', group: 'graph', cost: 3.87, wall: 956, kept: 'kept 0 edits', run: ['graph', 'exp-20261220T203715-1b5796', GENAI], short: 'Graph, stacked' },
    { name: 'Graph, GenAI, 5 iterations, 100 validation', group: 'graph', cost: 2.53, wall: 729, kept: 'kept 1 edit (v2.3)', run: ['graph', 'exp-20261220T053027-ae3254', GENAI], short: 'Graph, kept v2.3' },
    { name: 'Tree, GenAI, 5 iterations', group: 'tree', cost: 2.80, wall: 2945, kept: 'kept 0 splits', run: ['tree', 'texp-20261220T063458-d47958', GENAI], short: 'Tree' },
    { name: 'Tree, GenAI, 5 iterations, 100 validation', group: 'tree', cost: 2.04, wall: 1951, kept: 'kept 2 splits (old F1 gate)', run: ['tree', 'texp-20261220T043111-6391ea', GENAI], short: 'Tree, 2 splits' },
    { name: 'Graph, MNIST, 5 iterations', group: 'graph', cost: 0.79, wall: 236, kept: 'no edit drafted', run: ['graph', 'exp-20261220T182042-03c0a1', MNIST], short: 'MNIST graph' },
    { name: 'Graph, MNIST, 2 iterations', group: 'graph', cost: 1.55, wall: 500, kept: 'kept 0 edits', run: ['graph', 'exp-20261220T184803-5751ee', MNIST], short: 'MNIST graph' },
    { name: 'Graph, MNIST, 3 iterations, stacked', group: 'graph', cost: 2.22, wall: 629, kept: 'kept 0 edits', run: ['graph', 'exp-20261220T210144-9cc0f1', MNIST], short: 'MNIST graph, stacked' },
    { name: 'Five trees and two merges, MNIST', group: 'tree', cost: 9.85, wall: 12751, kept: '12 splits in 39 iterations', run: ['forest', 'fexp-mnist5-20261220T234013', MNIST], short: 'Five trees' },
    { name: 'Tree from the plain question, MNIST, 15 iterations, 1,000 validation', group: 'tree', cost: 3.07, wall: 566.3, kept: 'kept 0 splits (Google Decisions API reader)', run: ['tree', 'texp-20261221T043529-a24860', MNIST], short: 'Tree from the plain question' }
  ];
  const money = (v) => `$${v.toFixed(v < 1 ? 3 : 2).replace(/0$/, '')}`;
  const duration = (s) => s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`;
  const METRICS_LABEL = [
    ['right', 'Right of 200', 'higher is better', (v) => String(v), 200, 'Right of 200'],
    ['usd', 'Cost per 1,000 images', 'lower is better', money, null, 'Per 1,000'],
    ['wall', 'Time for the 200', 'lower is better', duration, null, 'Time for 200']
  ];
  const METRICS_GROW = [
    ['cost', 'Cost of the run', 'lower is better', (v) => `$${v.toFixed(2)}`, null, 'Run cost'],
    ['wall', 'Time of the run', 'lower is better', duration, null, 'Run time']
  ];
  const STORY = [
    ['Graph against tree', 'The hand-written graph read by Gemini got 174 of 200 GenAI images right; trees got 151 to 157. On MNIST the graph read by Luna got 194; trees grown from labels got 153 at best, and 177 when started from the plain question.'],
    ['Can either one learn?', 'Barely: six graph runs kept 1 edit in 26 iterations, two GenAI tree runs 2 splits in 10. With 100 to 200 validation images the gate cannot tell a small gain from reading noise.'],
    ['Cost and speed of labeling', 'A tree is not cheaper to use. Walked by the chat judges it is the slowest and dearest way to label; walked by a Decisions API it costs $0.14 to $0.16 per 1,000 images: about what Luna reading the whole MNIST graph does ($0.14), half of Luna on the GenAI graph ($0.29).'],
    ['The control: one plain question', 'Asked once per image with no policy, a Decisions API matches the graph and beats every tree grown from labels, at the lowest cost and in seconds. With the reader held fixed, the graph helps Gemini on GenAI (174 against 162), hurts Luna (137 to 150 against 167) and adds nothing on MNIST.'],
    ['Grow from the prior', 'A tree that starts from the plain question (nine yes or no digit steps, 1,000 validation images) accepted no rule in 15 iterations: 177 of 200 against 185 for the one question. The model’s own judgment left little for a narrow visual rule to fix.']
  ];
  // A small-multiples table: one row per method, one bar cell per measure, each measure on its own
  // scale from zero. On a phone each row becomes a card with its measures two by two.
  const versusBlock = (rows, metrics) => {
    const max = Object.fromEntries(metrics.map(([key, , , , fixed]) => [key, fixed || Math.max(...rows.map(r => r[key] ?? 0)) || 1]));
    return `
    <div class="fx-vs-table" role="table" style="--cols:${metrics.length}">
      <div class="fx-vs-row fx-vs-headrow" role="row">
        <span role="columnheader"><span class="ov-sr">Method</span></span>
        ${metrics.map(([, title, better]) => `<span role="columnheader"><b>${title}</b><small>${better}</small></span>`).join('')}
      </div>
      ${rows.map(r => `
      <div class="fx-vs-row is-${r.group}" role="row">
        <span class="fx-vs-name" role="rowheader"><b>${r.name}</b>${r.model ? `<code class="fx-vs-model">${r.model}</code>` : ''}${r.rightNote ? `<small>${r.rightNote}</small>` : r.kept ? `<small>${r.kept}</small>` : ''}</span>
        ${metrics.map(([key, title, , format, , short]) => `
        <span class="fx-vs-cell" role="cell" aria-label="${title}"><small class="fx-vs-label" aria-hidden="true">${short || title}</small>
          <span class="fx-bar-track" aria-hidden="true"><i style="width:${r[key] == null ? 0 : Math.max(1.5, r[key] / max[key] * 100).toFixed(1)}%"></i></span>
          <span class="fx-vs-value">${r[key] == null ? '<small>not timed</small>' : `${r.est && key !== 'right' ? '≈ ' : ''}${format(r[key])}`}</span>
        </span>`).join('')}
      </div>`).join('')}
    </div>
    <p class="fx-links fx-vs-links">${[...new Map(rows.filter(r => r.run).map(r => [r.run[1], r])).values()].map(r => runLink(r.run, `${r.short}: `)).join('')}</p>
    ${rows.some(r => !r.run) ? `<p class="fx-untracked">Not yet traceable on the site: ${[...new Set(rows.filter(r => !r.run).map(r => r.untracked))].join('; ')}. Their records are on the Mac mini and in the write-up.</p>` : ''}`;
  };

  const NEXT = [
    'A bigger validation set, 500 to 1,000 images, so the gate can confirm small edits.',
    'A third judge or a confidence tie-break, so ties stop hiding AI images.',
    'Judges with reasoning off or at its lowest, and a lane of calls for each judge, for much faster runs.',
    'A drafter that reasons more and tests its cues as yes or no questions before writing a rule.',
    'Our bet on priors, tested: does a graph that states the fundamental rule learn from fewer examples than a tree?',
    'Five trees on GenAI images too, a paid run that waits for a go-ahead.',
    'Final numbers on the spare test set, 200 images per area that no run has read yet.'
  ];

  const runLink = ([kind, id, area], prefix = '') => {
    const demo = area === MNIST ? 'mnist' : 'genai';
    const href = kind === 'graph' ? `?demo=${demo}&run=${encodeURIComponent(id)}#run-history`
      : `?demo=${demo}&tree=${encodeURIComponent(id)}#policy-tree`;
    const label = kind === 'graph' ? 'Open the run' : kind === 'forest' ? 'Open the trees' : 'Open the tree run';
    return `<a class="fx-run" data-run-kind="${kind}" data-run-id="${id}"${prefix ? ` data-prefix="${prefix}"` : ''} href="${href}">${prefix}${label} ${right}</a>`;
  };

  // Whether a finding can be traced to its run on this site. Settled once the run lists load;
  // a finding with no run at all says so from the start.
  const traceChip = (e) => e.runs ? '<span class="fx-trace" data-trace></span>'
      : '<span class="fx-trace is-none">Not yet traceable on the site</span>';
  const experiment = (e) => `
    <details class="fx-exp"${e.id ? ` data-fx="${e.id}"` : ''}${e.untracked ? ' data-untracked' : ''}>
      <summary><span class="fx-exp-title">${e.title}</span><span class="fx-exp-result">${e.result}</span>${traceChip(e)}</summary>
      <div class="fx-exp-body">
        ${e.table ? `<div class="fx-table-wrap"><table class="fx-table"><thead><tr>${e.table.head.map((h, i) => `<th${i ? '' : ' scope="col"'}>${h}</th>`).join('')}</tr></thead>
          <tbody>${e.table.rows.map(r => `<tr>${r.map((c, i) => i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`).join('')}</tr>`).join('')}</tbody></table></div>` : ''}
        ${(e.body || []).map(p => `<p>${p}</p>`).join('')}
        ${e.untracked ? `<p class="fx-untracked">Not yet traceable on the site: ${e.untracked.charAt(0).toLowerCase() + e.untracked.slice(1)}</p>` : ''}
        ${e.runs || e.more ? `<p class="fx-links">${(e.runs || []).map((run) => runLink(run)).join('')}${e.more ? `<a class="fx-run" href="${e.more[0]}">${e.more[1]} ${right}</a>` : ''}</p>` : ''}
      </div>
    </details>`;

  host.innerHTML = `
    <div class="section-head compact">
      <p class="eyebrow">Findings, round one: 18 to 21 December 2026</p>
      <h2 id="findings-title">What the experiments <em>found</em></h2>
      <p>We grew a written policy two ways, as a knowledge graph and as a decision tree, on GenAI images and MNIST digits, with two low-cost AI judges (Gemini 3.1 Flash-Lite and GPT-6 Luna) and a strict gate on recall and false positives. Here is what held up, what did not, and what comes next.</p>
      <p>Each finding says whether its run is on this site, where every step can be audited. Findings from one-off tests are marked as not yet traceable; from the next round, every experiment runs through this site.</p>
    </div>
    <ul class="fx-tiles">
      ${TILES.map(([big, unit, text]) => `<li class="fx-tile"><p class="fx-big"><b>${big}</b>${unit ? ` <span>${unit}</span>` : ''}</p><p>${text}</p></li>`).join('')}
    </ul>
    <section class="fx-story" aria-labelledby="findings-story">
      <h3 id="findings-story">The story so far</h3>
      <ol>${STORY.map(([t, d]) => `<li><b>${/[.?!]$/.test(t) ? t : `${t}.`}</b> ${d}</li>`).join('')}</ol>
    </section>
    <figure class="fx-chart fx-vs" id="findings-versus">
      <figcaption><b>Tree, knowledge graph or one plain question: quality, cost and time</b> <span>The same 200 benchmark images for every row of an area. Readers differ between rows, so compare rows with the same reader to see what a method adds.</span></figcaption>
      <p class="fx-legend"><span class="is-question">One plain question, no policy</span><span class="is-graph">Knowledge graph</span><span class="is-tree">Decision tree</span></p>
      ${LABELING.map(block => `<h3 class="fx-vs-title">${block.area} <small>${block.note}</small></h3>${versusBlock(block.rows, METRICS_LABEL)}`).join('')}
      <h3 class="fx-vs-title">Growing the policy, per run <small>What each learning run cost and how long it took.</small></h3>
      ${versusBlock(GROWING, METRICS_GROW)}
      <details class="fx-method">
        <summary>How this was measured</summary>
        <div>
          <p><b>Same images.</b> Every row of an area is scored on the same 200 benchmark images from frozen split plans; training and validation images never overlap them, and the spare test sets were not read.</p>
          <p><b>Methods.</b> One plain question: each image asked once, “Is this image AI-generated rather than a real photograph?” or “Which handwritten digit, 0 to 9?”, with no policy, through a Decisions API or of a chat judge. For the chat judges the policy text was replaced by the one question in the same call shapes as their graph readings; the rest of the labeler instructions stayed in the prompt. Knowledge graph: the hand-written policy v0.1 sent whole with each image to a chat judge, Gemini (1 image a call) or Luna (10 a call). Tree: yes or no questions asked one per call down each image’s path by a chat judge, or all at once per image by a Decisions API.</p>
          <div class="fx-table-wrap"><table class="fx-table fx-models"><caption>The exact models, checked on 21 December 2026</caption><thead><tr><th scope="col">Role</th><th>Model</th><th>Provider pages</th><th>Newest of its kind?</th></tr></thead>
          <tbody>${MODELS.map(([role, id, links, note]) => `<tr><th scope="row">${role}</th><td><code>${id}</code></td><td>${links.map(([href, text]) => `<a href="${href}" target="_blank" rel="noopener">${text} ${external}</a>`).join(' ')}</td><td>${note}</td></tr>`).join('')}</tbody></table></div>
          <p><b>Right of 200.</b> An unanswered image counts as wrong. “At a cut picked on validation” applies a probability threshold chosen on the 100 validation images, unchanged, to the benchmark. The best tree for each reader was picked on the benchmark itself, which flatters the trees.</p>
          <p><b>Cost</b> is list price times the tokens each API returned, per 1,000 images; the providers’ billing pages are the invoice. Gemini’s graph cost relies on cache reads. <b>Time</b> is first request to last answer for the 200 images, as run; the Decisions API runs of 21 December (every Decisions API row but OpenAI’s GenAI tree walk) read 100 validation and 200 benchmark images in one go, so their time is that whole run’s, scaled to 200. Calls in flight: 4 for the chat judges, plain question included, and 16 for the Decisions API runs (4 for OpenAI’s GenAI tree walks), so compare times within the same setting. ≈ marks an estimate: the forest read all its questions together, so a single tree’s own walk was never timed or priced.</p>
          <p><b>Growing.</b> Whole learning runs as recorded, benchmark reading included. Runs differ in iterations and set size; the forest grew five trees one after another.</p>
          <p>Tables and every run id: <a href="https://github.com/attdobi/RUSH/pull/16" target="_blank" rel="noopener">the comparison and its write-up on GitHub ${external}</a></p>
        </div>
      </details>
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
      <p class="fx-foot">Round one cost about $39 in API calls, the five MNIST trees ($9.85) included. Every run id, commit and caveat is in the <a href="https://github.com/attdobi/RUSH/pull/14" target="_blank" rel="noopener">full write-up on GitHub ${external}</a></p>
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
    const forestList = forests.status === 'fulfilled'
      ? (forests.value?.forests || []).map(f => ({ ...f, experiment_id: f.forest_id })) : null;
    host.querySelectorAll('[data-run-id]').forEach((link) => {
      const kind = link.dataset.runKind;
      const list = kind === 'graph' ? graphList : kind === 'forest' ? forestList : treeList;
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
      link.innerHTML = `${link.dataset.prefix || ''}${kind === 'graph' ? `Open ${area} run${number}` : kind === 'forest' ? `Open the ${area} trees` : `Open the ${area} tree run`} ${right}`;
    });
    host.querySelectorAll('.fx-links').forEach((links) => {
      const notes = links.querySelectorAll('.fx-missing');
      if (notes.length > 1) {
        notes.forEach((n, i) => { if (i) n.remove(); });
        notes[0].textContent = 'Their records are not on this site';
      }
    });
    if (graphList && treeList && forestList) {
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
  }
  checkRuns().catch(() => {});
})();

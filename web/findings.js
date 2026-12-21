// Findings: what round one of the tree versus knowledge graph study found (18 to 21 December 2026).
// One page per area: it follows the area picker (GenAI images or MNIST digits), and a short summary
// of what both areas showed opens each. Split the two experiments, say what
// each variant means for a general audience, keep the text large enough to read.
// GenAI Decisions tree thresholds use the matched replay in docs/zero-shot-baseline.md.
// Other numbers come from docs/FINDINGS-round-one.md (PR 14) and
// docs/data/tree-vs-graph.comparison.json (PR 16), which cite every run id and commit. Each
// experiment links to its run on this site when the site has its record; the links are checked
// against the site's own run lists, so a run that is not on the site says so.
// No API call here can start a job or spend money: GET requests only.
(() => {
  const host = document.querySelector('#findingsContent');
  if (!host) return;

  const icon = d => `<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="${d}"/></svg>`;
  const right = icon('M4 12h16m-6-6 6 6-6 6');
  const external = icon('M6 18 18 6M7 6h11v11');

  const GENAI = 'Generative_AI';
  const MNIST = 'MNIST_Digits';
  const activeId = (typeof window.rushActiveDemo === 'function' && window.rushActiveDemo()?.id) || 'genai';
  const AREA = activeId === 'mnist' ? 'mnist' : 'genai';
  const OTHER = AREA === 'mnist' ? 'genai' : 'mnist';
  const AREA_NAME = { genai: 'GenAI images', mnist: 'MNIST digits' };
  const AREA_ASK = {
    genai: 'Is this image made by AI, or is it a real photo?',
    mnist: 'Which handwritten digit is this, 0 to 9?'
  };

  // The three ways of labeling, in plain words. The tone keys match the bars in the figure.
  const WAYS = [
    ['question', 'Ask directly', 'The model gets the image and one question, with no rules. This shows what the model already knows.'],
    ['graph', 'Knowledge graph, our rulebook', 'Rules we wrote by hand about what to look for, linked as a graph. The model reads all of them with each image. A learning run may edit them.'],
    ['tree', 'Decision tree, a flowchart', 'A chain of yes or no questions. Each answer picks the next question until the chart reaches a label. A learning run grows it one question at a time from labeled examples.']
  ];
  // Who answers: the exact model behind each row, with its provider page (checked 21 December 2026).
  const READERS = {
    gdec: { name: 'Gemini Decision 2 · Decisions API', id: 'gemini-decision-2', plain: 'Google returns a yes probability or a probability for each possible digit.' },
    odec: { name: 'GPT-6 Luna · Decisions API', id: 'gpt-6-luna', plain: 'OpenAI returns a yes probability or a digit choice. Confidence can differ from the highest digit probability.' },
    gem: { name: 'Gemini 3.1 Flash-Lite · standard API', id: 'gemini-3.1-flash-lite', plain: 'Google’s model reads the image and generates a label with a short explanation.' },
    luna: { name: 'GPT-6 Luna · standard API (low)', id: 'gpt-6-luna, reasoning low', plain: 'OpenAI’s model generates a label and a reason. We set its reasoning effort to low.' }
  };
  const TERMS = [
    ['Test images', 'The 200 images used to compare finished runs. Repeated comparisons make these results exploratory.'],
    ['Validation images', 'Separate labeled images a learning run uses to decide whether to keep a change.'],
    ['Iteration', 'One step of a learning run: draft a change, try it on training images, then let the gate keep or refuse it.'],
    ['The gate', 'The research gate checks recall and false alarms separately on validation images. It limits how far either can slip and checks whether the changes helped more often than they hurt.'],
    ['Judges', 'The standard API judges are Gemini 3.1 Flash-Lite and GPT-6 Luna with low reasoning effort. When they disagree, the image counts as not flagged.'],
    AREA === 'genai'
      ? ['Threshold', 'A direct answer counts as yes when its probability reaches 50%. We also test thresholds chosen on validation images and then held fixed.']
      : ['Digit choice', 'The direct question has ten options. Round one used the digit with the highest stored probability. A tree asks a series of yes or no questions.']
  ];
  const MODELS = [
    [READERS.gdec.name, 'gemini-decision-2', [['https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/', 'launch post'], ['https://aistudio.google.com/docs/decisions-api', 'API docs']], 'Newest; no model card published'],
    [READERS.odec.name, 'gpt-6-luna, through the Decisions API', [['https://developers.openai.com/api/docs/guides/decisions', 'Decisions guide'], ['https://developers.openai.com/api/docs/models/gpt-6-luna', 'model page']], 'The only model that API accepts'],
    [READERS.gem.name, 'gemini-3.1-flash-lite', [['https://deepmind.google/models/model-cards/gemini-3-1-flash-lite/', 'model card']], 'Chosen over the newer 3.5 Flash-Lite'],
    [READERS.luna.name, 'gpt-6-luna, reasoning low', [['https://developers.openai.com/api/docs/models/gpt-6-luna', 'model page']], 'Newest'],
    ['Drafter (writes tree questions and graph edits)', 'gpt-6.3-astra, reasoning medium', [['https://developers.openai.com/api/docs/models/gpt-6.3-astra', 'model page']], 'Newest']
  ];

  // What both areas showed.
  const COMMON = [
    'Asking directly, with no rules, did as well as our hand-written knowledge graph and better than every decision tree grown from labeled examples. The models already know what a digit is and roughly what an AI image looks like.',
    'With the same model answering, the knowledge graph helped Gemini on GenAI images (174 against 162 right), hurt Luna (144 against 167) and changed nothing on digits.',
    'Starting from a good policy, learning barely changed it: the knowledge graph kept 1 edit in 26 iterations, and the tree that starts from asking directly kept none in 15. Trees grown from nothing do grow, but stay well below asking directly.',
    'Following a tree through the standard APIs was the slowest, most expensive way to label images. Using a Decisions API for the tree cost about as much as Luna reading the full graph through the standard API.',
    'The Decisions APIs are the cheapest and fastest way to ask: $0.02 to $0.16 per 1,000 images, and seconds for 200.'
  ];

  // Headline numbers per area.
  const TILES = {
    genai: [
      ['174', 'of 200', 'Right with our hand-written knowledge graph read by Gemini. Asked directly with no rules, Gemini gets 162 and the Decisions APIs 172 to 174; the best decision tree 157.'],
      ['3% to 36%', '', 'Real photos wrongly flagged once the old F1 gate let a grown tree in. The gate now judges catches and false alarms separately, and refuses it.'],
      ['23', 'of 200', 'Luna answers that change between two identical reads of the same images. Edits moved 0 to 5 images, so the gate rightly kept none.'],
      ['46 to 62', 'of 100', 'AI images the two judges catch together once a third judge (Haiku 5.5) votes, with no real photo flagged.']
    ],
    mnist: [
      ['194', 'of 200', 'Digits right for Luna, asked directly with no rules, and the same with our knowledge graph. Gemini gets 187 asked directly and 185 with the graph.'],
      ['153', 'of 200', 'Digits correct when Gemini read the merged tree. The best single tree got 86.'],
      ['177', 'of 200', 'A decision tree that starts from asking directly, as nine yes or no steps. In 15 iterations on 1,000 validation digits it accepted no new question.'],
      ['$9.85', '3.5 hours', 'To grow five trees and merge them, one question at a time. The Decisions API ran 15 iterations of the direct-question tree in under 10 minutes, for $3.07.']
    ]
  };

  // The story per area, told in order.
  const STORY = {
    genai: [
      ['Knowledge graph against decision tree', 'Our hand-written graph read by Gemini got 174 of 200 right; decision trees got 151 to 157. The graph’s lead over both trees is beyond chance.'],
      ['Can either one learn?', 'Barely. Three graph runs kept 1 edit in 16 iterations, and two tree runs kept 2 questions in 10, which raised false alarms to 36% under the old F1 gate. Two identical reads of the same images differ on 23 of Luna’s answers, as many as an edit moves, so the gate cannot see a small gain.'],
      ['Cost and speed', 'A tree is not cheaper to use. Walked by Gemini or Luna it costs $0.73 to $2.11 per 1,000 images and takes 9 to 12 minutes for 200; walked by a Decisions API, $0.12 to $0.16 and seconds, about half of Luna reading the whole graph ($0.29).'],
      ['Asking directly', 'With no rules at all, the Decisions APIs got 172 and 174 right, and OpenAI’s 186 after tuning the threshold. With the same model answering, the graph helps Gemini (174 against 162, mostly fewer false alarms) and hurts Luna (144 against 167: it calls far fewer images AI).'],
      ['What it means', 'Here the model already knows roughly what an AI image looks like, so a written policy has to beat that, not only the other policy. A policy should matter most where the label is a local rule the model cannot know.']
    ],
    mnist: [
      ['Knowledge graph against decision tree', 'Luna reading our graph got 194 of 200 digits right and Gemini 185. The best decision tree grown from labeled digits, five trees merged into one, got 153.'],
      ['Can either one learn?', 'The graph is near the ceiling: three runs kept no edit in 10 iterations. Five trees grew 1 to 4 questions each in 39 iterations ($9.85, 3.5 hours); merging them lifted the test score from 43% to 72% of answers right.'],
      ['Asking directly', 'With no rules, the standard APIs scored 194 for Luna and 187 for Gemini Flash-Lite. The Decisions APIs scored 185 for Gemini Decision 2 and 169 for Luna. We saw no gain from adding the graph in this comparison.'],
      ['Grow from asking directly', 'A tree that starts from the direct question, as nine yes or no steps, accepted no new question in 15 iterations on 1,000 validation digits: 177 against 185 for asking once. Splitting the question into steps costs 8 digits, and the errors left were too scattered for a narrow rule to fix.'],
      ['Speed', 'Gemini Decision 2 ran those 15 iterations in under 10 minutes for $3.07. With the standard APIs, one tree took about 32 minutes.']
    ]
  };

  // Each experiment: area, verdict group, title, the one-line result, the details, and its runs.
  // run: [kind, id, area]; kind "graph" opens the Run page, "tree" and "forest" the Prompt lab tree.
  const EXPERIMENTS = [
    { area: 'genai', group: 'held', title: 'Asking directly, with no rules', result: 'The Decisions APIs got 172 and 174 of 200 right with no rules: as good as the knowledge graph and better than every decision tree, for about $0.11 per 1,000 images.',
      body: [
        'The control we should have run first. A written policy has to beat the model’s own judgment, not only the other policy.',
        'We compared each standard API judge with and without the graph. Gemini 3.1 Flash-Lite got 174 right with the graph and 162 without, mostly due to fewer false alarms. GPT-6 Luna got 144 and 167, respectively, because it flagged fewer AI images.',
        'The rest of the labeling instructions stayed in the prompt, so this isolates the rules, not the whole prompt.'
      ], untracked: 'the runs zs-20261221T040654-7acf94 and zs-20261221T040705-f5a1b6 (Decisions APIs) and 20261221T042653-41a64db9 (standard API judges) are not shown on the site yet.' },
    { area: 'genai', group: 'held', title: 'Knowledge graph against decision tree', result: 'The graph read by Gemini got 174 of 200 test images right, the starting tree 157 and the grown tree 151.',
      body: [
        'The graph’s lead over both trees is beyond chance (paired tests, p 0.013 and 0.009).',
        'Trees starve: with 100 training images, a leaf three or four questions down sees a handful of images, and one wrong yes or no sends an image down the wrong branch for good. The graph lets the judge weigh every cue at once.',
        'Standard API judges made one call per question on a path. Each Decisions API answered a batch of questions in one call per image. The software then followed the branches.'
      ], runs: [['tree', 'texp-20261220T043111-6391ea', GENAI]] },
    { area: 'genai', group: 'held', title: 'Two gates, catches and false alarms, instead of F1', result: 'The old F1 score let in a tree that raised false alarms on real photos from 3% to 36%. The new gates refuse it.',
      body: [
        'Catching AI images (recall) and wrongly flagging real photos (false-positive rate) are two separate gates. One may slip by at most 3 points while the other improves, never both.',
        'Every validation image counts, flipped images are read again twice, and a sign test must show more images flipped right than wrong beyond chance.'
      ], runs: [['tree', 'texp-20261220T043111-6391ea', GENAI]], untracked: 'the replay under the new gate was a one-off check with no run record.',
      more: ['#about-gate', 'How the gate works'] },
    { area: 'genai', group: 'held', title: 'A third judge', result: 'Gemini, Luna and Haiku 5.5 voting by majority caught 62 to 63 of 100 AI images, against 46 for two judges, with no real photo flagged.',
      body: [
        'With two judges a disagreement is a tie, and a tie counts as not flagged, so two judges flag an AI image only when both do.',
        'Terra as the third judge caught 60 but costs four times as much as Haiku ($2.65 against $0.66 per 1,000 images).',
        'Not yet read on validation images.'
      ], untracked: 'a one-off test on 200 development images, with no run record.' },
    { area: 'genai', group: 'held', title: 'Images per call', result: 'Gemini is best at one image per call. Luna is best at ten, at a quarter of the cost.',
      table: {
        head: ['Images per call', '1', '10', '25', '50'],
        rows: [['Gemini, right of 200', '168', '154', '140', '125'], ['Luna, right of 200', '118', '153', '155', '144'],
          ['Gemini, $ per 1,000', '1.31', '0.55', '0.46', '0.57'], ['Luna, $ per 1,000', '1.14', '0.29', '0.22', '0.19']]
      },
      body: ['Batches now mix AI images and real photos in every call. Batches sorted by class had flattered almost every batched result.'],
      untracked: 'one-off tests on 200 development images, with no run record.' },
    { area: 'genai', group: 'held', title: 'A shortcut in the data, caught', result: '249 of 250 AI images are square, against 171 of 250 real photos. A tree question “are width and height equal?” passed every training check; only the gate refused it.',
      body: ['Images are never cropped. A shortcut check now decides whether a rule like this really helps to tell AI images from photos.'],
      runs: [['tree', 'texp-20261220T063458-d47958', GENAI]] },
    { area: 'genai', group: 'not', title: 'Better drafts of graph edits', result: 'Drafts stopped doing harm but stayed too small: 0 of 5 edits kept, all within chance.',
      body: [
        'The drafter got the gate’s rule as feedback, contrasting examples and a test on training images with one redraft. Each edit sent to the gate held or raised catches with false alarms flat, but moved a net 0 to 5 of 200 images.',
        'The drafter barely reasons: 70 reasoning tokens over 8 calls. Cost $5.01.'
      ], runs: [['graph', 'exp-20261220T162612-9bb68d', GENAI]] },
    { area: 'genai', group: 'not', title: 'Several drafts tested together', result: 'Cheaper ($3.87 against $5.01), but both stacks of edits were rejected as chance.',
      body: [
        'Iterations 1, 3 and 4 together: 4 images flipped right and 7 wrong after the re-reads. Iterations 5 and 6: 5 right, 5 wrong.',
        'Two identical reads of the same 200 images differ on 23 of Luna’s answers, as many as the edits move.'
      ], runs: [['graph', 'exp-20261220T203715-1b5796', GENAI]] },
    { area: 'genai', group: 'not', title: 'Cheaper routes: part of the graph, a cascade, a Decisions API', result: 'Ways to cut cost, not to gain quality yet.',
      body: [
        'Sending each image only the relevant part of the graph got 177 of 200, within noise of the whole graph, but choosing the part cost more than it saved.',
        'A cascade (the tree first, unsure images to Gemini with the whole graph) kept quality at $1.00 instead of $1.30 per 1,000, on 80 images.',
        'OpenAI got 105 on the starting tree with the default branch rule. Its soft score gave 152 with the original threshold search and 154 with the same search as the direct question.'
      ], untracked: 'the part-of-the-graph router and the cascade were one-off tests with no run record, and the Decisions API read-out (texp-20261220T051030-63c5f0) has no iteration, which the site does not show yet.' },

    { area: 'mnist', group: 'held', title: 'Asking directly, with no rules', result: 'On the standard APIs, Luna got 194 of 200 digits right and Gemini Flash-Lite got 187. Gemini Decision 2 got 185. The knowledge graph gave no gain, and every grown tree scored lower.',
      body: [
        'The control we should have run first. The model already knows what a digit is, so a written policy has to beat its own judgment.',
        'With the same model answering, the graph changes nothing: Gemini 185 against 187, Luna 192 to 194 against 194.',
        'The rest of the labeling instructions, including hints on strokes, stayed in the prompt, so this isolates the rules, not the whole prompt.'
      ], untracked: 'the runs zs-20261221T040719-308bcf and zs-20261221T040725-519bbf (Decisions APIs) and 20261221T042849-2a14a703 (standard API judges) are not shown on the site yet.' },
    { area: 'mnist', group: 'held', title: 'Five decision trees and their merge', result: 'GPT-6.3 Astra’s merge of five trees got 71.8% of the test answers right (200 digits, each sent down the tree by both judges), against 43.3% for the best single tree.',
      body: [
        'Five trees grew 1 to 4 questions each. Two merges passed the validation gate against the best single tree: Astra’s merge (11 leaves covering all ten digits, 63.5% on validation) and a merge fitted to the training digits (52.0%). Cost $9.85.',
        'Only two of the nine distinct questions appeared in multiple trees. Better accuracy after merging leaves open whether independent trees converge on the same rules.',
        'Still below the knowledge graph on the same 200 digits: Luna reading the graph gets 194 right (97%) and Gemini 185 (92.5%).',
        'A first attempt stopped at $2.87 on a rule that kept a one-leaf tree from taking its first question; it is not shown.'
      ], runs: [['forest', 'fexp-mnist5-20261220T234013', MNIST]] },
    { area: 'mnist', group: 'not', title: 'Growing a tree from asking directly', result: 'A tree that starts from asking directly, as nine yes or no digit steps, accepted no new question in 15 iterations on 1,000 validation digits. It got 177 of 200 test digits; asking once gets 185.',
      body: [
        'The tree version of the stove: keep the fundamental rule, learn the exceptions. Google’s Decisions API answered, GPT-6.3 Astra drafted; 500 training and 1,000 validation digits, so the gate could see a gain of about one point. $3.07 and under 10 minutes for 15 iterations.',
        'Size was not the limit. The start is right so often that a leaf holds only 2 to 12 wrong training digits, and of 189 candidate questions, 118 changed no label or left a branch with fewer than 3 digits. At the gate, 6 of 7 candidates moved about as many validation digits the wrong way as the right way.',
        'One question looked real (“a single unbranched stroke from top to bottom” at the leaf for 1): it fixed 5 digits and broke 1, a flip test p of 0.109 against the 0.10 bar. A looser bar would have let it in; that trade of safety for growth is an open choice.',
        'Splitting the one question into nine steps already costs 8 digits (177 against 185).'
      ], runs: [['tree', 'texp-20261221T043529-a24860', MNIST]] },
    { area: 'mnist', group: 'not', title: 'Several drafts tested together', result: 'Training mistakes fell from 5 to 2, but only 1 validation digit flipped right, so the gate called it chance.',
      body: ['The flip check needs at least 4 right flips and none wrong. Cost $2.22.'],
      runs: [['graph', 'exp-20261220T210144-9cc0f1', MNIST]] },
    { area: 'mnist', group: 'not', title: 'Editing the knowledge graph', result: 'Near the ceiling: Luna gets 194 of 200 test digits and Gemini 185, so there is little for an edit to fix.',
      body: [
        'The first run drafted no edit ($0.79). The second drafted two real edits that passed the training test, and the gate kept neither ($1.55).',
        'With two judges, every disagreement on ten digits is a tie, so the two judges together (179 or 180) score below Luna alone.'
      ], runs: [['graph', 'exp-20261220T182042-03c0a1', MNIST], ['graph', 'exp-20261220T184803-5751ee', MNIST]] }
  ];

  const GROUPS = [
    ['held', 'What held up', 'is-good'],
    ['not', 'What did not work yet', 'is-risk']
  ];

  // Ask directly, knowledge graph or decision tree: quality, cost and time on the same 200 test
  // images per area, grouped by way, one row per model that answers. Copied from
  // docs/data/tree-vs-graph.comparison.json (PR 16, checked by a second reader). est: an estimate.
  const DEC_WALK = 'the Decisions API walks of the trees are not shown on the site yet';
  const run = (kind, id, area) => [kind, id, area];
  const FIGURE = {
    genai: {
      note: '100 AI-made images and 100 real photos.',
      groups: [
        { way: 'question', title: 'Ask directly, no rules', note: 'Each image sent once with the question “Is this image AI-generated rather than a real photograph?”', rows: [
          { reader: 'gdec', right: 172, caught: 79, flagged: 7, usd: 0.118, wall: 7.4, note: '50% threshold · 171 at a 26.12% cutoff (85% recall, 14% false positives)' },
          { reader: 'odec', right: 174, caught: 74, flagged: 0, usd: 0.107, wall: 7.1, note: '50% threshold · 186 at 12% (99% recall, 13% false positives)' },
          { reader: 'gem', right: 162, caught: 88, flagged: 25, usd: 0.893, wall: 109.5, note: 'one image a call' },
          { reader: 'luna', right: 167, caught: 70, flagged: 3, usd: 0.199, wall: 54.4, note: 'ten images a call' }
        ] },
        { way: 'graph', title: 'Knowledge graph: the model reads our rulebook', note: 'The hand-written graph (version 0.1) sent whole with each image.', rows: [
          { reader: 'gem', right: 174, caught: 84, flagged: 9, usd: 1.31, wall: 115.7, note: 'one image a call', run: run('graph', 'exp-20261220T162612-9bb68d', GENAI), short: 'Graph' },
          { reader: 'luna', right: 144, caught: 45, flagged: 1, usd: 0.29, wall: 74.2, note: 'ten images a call', run: run('graph', 'exp-20261220T162612-9bb68d', GENAI), short: 'Graph' }
        ] },
        { way: 'tree', title: 'Decision tree: a flowchart of yes or no questions', note: 'The better of two trees for each model: the starting tree, written from the graph (4 questions), or the tree grown from it (2 more). Picked on these test images, which flatters the trees.', rows: [
          { reader: 'gem', right: 157, caught: 61, flagged: 3, usd: 1.67, wall: 531.1, note: 'the starting tree, one question a call', run: run('tree', 'texp-20261220T043111-6391ea', GENAI), short: 'Trees' },
          { reader: 'luna', right: 119, caught: 42, flagged: 23, usd: 1.01, wall: 736.3, note: 'the grown tree, one question a call', run: run('tree', 'texp-20261220T043111-6391ea', GENAI), short: 'Trees' },
          { reader: 'gdec', right: 156, caught: 64, flagged: 8, usd: 0.141, wall: 12.7, note: 'seed tree, tuned cutoff · 114 with hard branches', untracked: DEC_WALK },
          { reader: 'odec', right: 154, caught: 81, flagged: 27, usd: 0.164, wall: 21.7, note: 'seed tree, tuned cutoff · 105 with hard branches', untracked: DEC_WALK }
        ] }
      ]
    },
    mnist: {
      note: '20 images of each digit.',
      groups: [
        { way: 'question', title: 'Ask directly, no rules', note: 'Each image sent once with the question “Which handwritten digit is this, 0 to 9?”', rows: [
          { reader: 'gdec', right: 185, usd: 0.131, wall: 4.0 },
          { reader: 'odec', right: 169, usd: 0.024, wall: 2.9 },
          { reader: 'gem', right: 187, usd: 0.83, wall: 91.9, note: 'one image a call' },
          { reader: 'luna', right: 194, usd: 0.082, wall: 41.9, note: 'ten images a call' }
        ] },
        { way: 'graph', title: 'Knowledge graph: the model reads our rulebook', note: 'The hand-written description of each digit (version 0.1), sent whole with each image.', rows: [
          { reader: 'gem', right: 185, usd: 1.22, wall: 84.8, note: 'one image a call', run: run('graph', 'exp-20261220T184803-5751ee', MNIST), short: 'Graph' },
          { reader: 'luna', right: 194, usd: 0.14, wall: 54.8, note: 'ten images a call', run: run('graph', 'exp-20261220T184803-5751ee', MNIST), short: 'Graph' }
        ] },
        { way: 'tree', title: 'Decision tree grown from labeled digits', note: 'Five trees, each grown from 100 labeled digits, merged into one by GPT-6.3 Astra (10 questions, 11 leaves).', rows: [
          { reader: 'gem', right: 153, usd: 1.04, wall: 482.7, est: true, note: 'Astra’s merge; the best single tree got 86', run: run('forest', 'fexp-mnist5-20261220T234013', MNIST), short: 'Five trees' },
          { reader: 'luna', right: 134, usd: 0.50, wall: 482.7, est: true, note: 'Astra’s merge; the best single tree got 87', run: run('forest', 'fexp-mnist5-20261220T234013', MNIST), short: 'Five trees' },
          { reader: 'gdec', right: 120, usd: 0.161, wall: 9.2, note: 'Astra’s merge', untracked: DEC_WALK },
          { reader: 'odec', right: 48, usd: 0.084, wall: 12.5, note: 'the merge fitted to the training digits, its best; 34 on Astra’s merge', untracked: DEC_WALK }
        ] },
        { way: 'tree', title: 'Decision tree that starts from asking directly', note: 'Nine yes or no steps (“Is it a 0?”, then 1, and so on), then 15 iterations to add questions where it errs, on 1,000 validation digits.', rows: [
          { reader: 'gdec', right: 177, usd: 0.155, wall: null, note: 'no new question accepted; its time is inside the 9.4 min run', run: run('tree', 'texp-20261221T043529-a24860', MNIST), short: 'Tree from asking directly' }
        ] }
      ]
    }
  };
  // Cost and time of each learning run, per area.
  const GROWING = {
    genai: [
      { name: 'Knowledge graph, 5 iterations', way: 'graph', cost: 5.01, wall: 1472, note: 'kept 0 edits; 200 validation images', run: run('graph', 'exp-20261220T162612-9bb68d', GENAI), short: 'Graph' },
      { name: 'Knowledge graph, 6 iterations, drafts tested together', way: 'graph', cost: 3.87, wall: 956, note: 'kept 0 edits; 200 validation images', run: run('graph', 'exp-20261220T203715-1b5796', GENAI), short: 'Graph, drafts together' },
      { name: 'Knowledge graph, 5 iterations', way: 'graph', cost: 2.53, wall: 729, note: 'kept 1 edit (version 2.3); 100 validation images', run: run('graph', 'exp-20261220T053027-ae3254', GENAI), short: 'Graph, kept version 2.3' },
      { name: 'Decision tree, 5 iterations', way: 'tree', cost: 2.80, wall: 2945, note: 'kept 0 questions; 200 validation images', run: run('tree', 'texp-20261220T063458-d47958', GENAI), short: 'Tree' },
      { name: 'Decision tree, 5 iterations', way: 'tree', cost: 2.04, wall: 1951, note: 'kept 2 questions under the old F1 gate; 100 validation images', run: run('tree', 'texp-20261220T043111-6391ea', GENAI), short: 'Tree, 2 questions' }
    ],
    mnist: [
      { name: 'Knowledge graph, 5 iterations', way: 'graph', cost: 0.79, wall: 236, note: 'no edit drafted; 100 validation digits', run: run('graph', 'exp-20261220T182042-03c0a1', MNIST), short: 'Graph' },
      { name: 'Knowledge graph, 2 iterations', way: 'graph', cost: 1.55, wall: 500, note: 'kept 0 edits; 100 validation digits', run: run('graph', 'exp-20261220T184803-5751ee', MNIST), short: 'Graph' },
      { name: 'Knowledge graph, 3 iterations, drafts tested together', way: 'graph', cost: 2.22, wall: 629, note: 'kept 0 edits; 100 validation digits', run: run('graph', 'exp-20261220T210144-9cc0f1', MNIST), short: 'Graph, drafts together' },
      { name: 'Five decision trees and two merges', way: 'tree', cost: 9.85, wall: 12751, note: '12 questions in 39 iterations; 100 validation digits', run: run('forest', 'fexp-mnist5-20261220T234013', MNIST), short: 'Five trees' },
      { name: 'Decision tree that starts from asking directly, 15 iterations', way: 'tree', cost: 3.07, wall: 566.3, note: 'kept 0 questions; Google Decisions API; 1,000 validation digits', run: run('tree', 'texp-20261221T043529-a24860', MNIST), short: 'Tree from asking directly' }
    ]
  };

  const money = (v) => `$${v.toFixed(v < 1 ? 3 : 2).replace(/0$/, '')}`;
  const duration = (s) => s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`;
  // [key, column title, its hint, format, fixed scale or null for the column's largest, short label on phones]
  const RIGHT = ['right', 'Right of 200', 'higher is better', (v) => String(v), 200, 'Right of 200'];
  const CAUGHT = ['caught', 'AI images caught', 'of the 100 AI-made, higher is better', (v) => `${v}%`, 100, 'AI images caught'];
  const FLAGGED = ['flagged', 'Real photos wrongly flagged', 'of the 100 real, lower is better', (v) => `${v}%`, 100, 'Real photos flagged'];
  const COST = ['usd', 'Cost per 1,000 images', 'lower is better', money, null, 'Cost per 1,000'];
  const TIME = ['wall', 'Time for 200 images', 'lower is better', duration, null, 'Time for 200'];
  const METRICS = { genai: [RIGHT, CAUGHT, FLAGGED, COST, TIME], mnist: [RIGHT, COST, TIME] };
  const METRICS_GROW = [
    ['cost', 'Cost of the run', 'lower is better', (v) => `$${v.toFixed(2)}`, null, 'Run cost'],
    ['wall', 'Time of the run', 'lower is better', duration, null, 'Run time']
  ];

  const NEXT = [
    'A bigger validation set, 500 to 1,000 images, so the gate can confirm small edits.',
    'A third judge or a confidence tie-break, so ties stop hiding AI images.',
    'Faster runs: judges with reasoning at its lowest, and a separate lane of calls for each judge.',
    'A drafter that reasons more and tests its cues as yes or no questions before writing a rule.',
    'Our bet on priors, tested: does a knowledge graph that states the fundamental rule learn from fewer examples than a tree?',
    'An area where the label is a local policy rather than common knowledge, such as adult or racy content under one platform’s rules, where a written policy should matter.',
    'Freeze the rules and thresholds before opening a fresh final evaluation set.',
    'Every experiment started and recorded through this site, so each finding can be traced here.'
  ];

  const runLink = ([kind, id, area], prefix = '') => {
    const demo = area === MNIST ? 'mnist' : 'genai';
    const href = kind === 'graph' ? `?demo=${demo}&run=${encodeURIComponent(id)}#run-history`
      : `?demo=${demo}&tree=${encodeURIComponent(id)}#policy-tree`;
    const label = kind === 'graph' ? 'Open the run' : kind === 'forest' ? 'Open the trees' : 'Open the tree run';
    return `<a class="fx-run" data-run-kind="${kind}" data-run-id="${id}"${prefix ? ` data-prefix="${prefix}"` : ''} href="${href}">${prefix}${label} ${right}</a>`;
  };

  // One table for the figure: rows grouped under a heading for each way, one bar cell per measure,
  // each measure on its own scale from zero. On a phone each row becomes a card.
  const nameCell = (r) => {
    const reader = r.reader ? READERS[r.reader] : null;
    return `<span class="fx-vs-name" role="rowheader"><b>${reader ? reader.name : r.name}</b>${reader ? `<code class="fx-vs-model">${reader.id}</code>` : ''}${r.note ? `<small>${r.note}</small>` : ''}</span>`;
  };
  const versusTable = (groups, metrics) => {
    const rows = groups.flatMap(g => g.rows);
    const max = Object.fromEntries(metrics.map(([key, , , , fixed]) => [key, fixed || Math.max(...rows.map(r => r[key] ?? 0)) || 1]));
    const cells = (r) => metrics.map(([key, title, , format, , short]) => `
        <span class="fx-vs-cell" role="cell" aria-label="${title}"><small class="fx-vs-label" aria-hidden="true">${short || title}</small>
          <span class="fx-vs-value">${r[key] == null ? '<small>not timed</small>' : `${r.est && key !== 'right' ? '≈ ' : ''}${format(r[key])}`}</span>
          <span class="fx-bar-track" aria-hidden="true"><i style="width:${r[key] == null ? 0 : Math.max(1.5, r[key] / max[key] * 100).toFixed(1)}%"></i></span>
        </span>`).join('');
    const linked = rows.filter(r => r.run);
    const untracked = [...new Set(rows.filter(r => !r.run && r.untracked).map(r => r.untracked))];
    return `
    <div class="fx-vs-table" role="table" style="--cols:${metrics.length}">
      <div class="fx-vs-row fx-vs-headrow" role="row">
        <span role="columnheader"><span class="ov-sr">Model</span></span>
        ${metrics.map(([, title, better]) => `<span role="columnheader"><b>${title}</b><small>${better}</small></span>`).join('')}
      </div>
      ${groups.map(g => `
      ${g.title ? `<div class="fx-vs-group is-${g.way}" role="row"><span role="rowheader"><b>${g.title}</b>${g.note ? `<small>${g.note}</small>` : ''}</span></div>` : ''}
      ${g.rows.map(r => `
      <div class="fx-vs-row is-${r.way || g.way}" role="row">${nameCell(r)}${cells(r)}
      </div>`).join('')}`).join('')}
    </div>
    ${linked.length ? `<p class="fx-links fx-vs-links">${[...new Map(linked.map(r => [r.run[1], r])).values()].map(r => runLink(r.run, `${r.short}: `)).join('')}</p>` : ''}
    ${untracked.length ? `<p class="fx-untracked">Not yet traceable on the site: ${untracked.join('; ')}. See the round-one write-up for the available evidence.</p>` : ''}`;
  };

  // Whether a finding can be traced to its run on this site. Settled once the run lists load;
  // a finding with no run at all says so from the start.
  const traceChip = (e) => e.runs ? '<span class="fx-trace" data-trace></span>'
      : '<span class="fx-trace is-none">Not yet traceable on the site</span>';
  const experiment = (e) => `
    <details class="fx-exp"${e.untracked ? ' data-untracked' : ''}>
      <summary><span class="fx-exp-title">${e.title}</span><span class="fx-exp-result">${e.result}</span>${traceChip(e)}</summary>
      <div class="fx-exp-body">
        ${e.table ? `<div class="fx-table-wrap"><table class="fx-table"><thead><tr>${e.table.head.map((h, i) => `<th${i ? '' : ' scope="col"'}>${h}</th>`).join('')}</tr></thead>
          <tbody>${e.table.rows.map(r => `<tr>${r.map((c, i) => i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`).join('')}</tr>`).join('')}</tbody></table></div>` : ''}
        ${(e.body || []).map(p => `<p>${p}</p>`).join('')}
        ${e.untracked ? `<p class="fx-untracked">Not yet traceable on the site: ${e.untracked}</p>` : ''}
        ${e.runs || e.more ? `<p class="fx-links">${(e.runs || []).map((r) => runLink(r)).join('')}${e.more ? `<a class="fx-run" href="${e.more[0]}">${e.more[1]} ${right}</a>` : ''}</p>` : ''}
      </div>
    </details>`;
  const storyTitle = (t) => /[.?!]$/.test(t) ? t : `${t}.`;
  const figure = FIGURE[AREA];

  // The four one-question controls use the round-one totals in FIGURE.
  const controlIds = AREA === 'genai'
    ? ['zs-20261221T040654-7acf94', 'zs-20261221T040705-f5a1b6', '20261221T042653-41a64db9']
    : ['zs-20261221T040719-308bcf', 'zs-20261221T040725-519bbf', '20261221T042849-2a14a703'];
  const controlRows = figure.groups.find(group => group.way === 'question').rows;
  const controlRuns = {gdec: controlIds[0], odec: controlIds[1], gem: controlIds[2], luna: controlIds[2]};

  host.innerHTML = `
    <div class="section-head compact">
      <p class="eyebrow">Findings · 18 to 21 December 2026</p>
      <h2 id="findings-title">What we found on <em>${AREA_NAME[AREA]}</em></h2>
      <p>${AREA_ASK[AREA]} On the same 200 images, we compared a direct question, a rulebook (knowledge graph) and a sequence of yes or no questions (decision tree).</p>
      <p><b>What did the edits add?</b> ${AREA === 'genai'
        ? 'In run 8, four edits helped on training images. None cleared validation. The protected test remains reserved for the end.'
        : 'Run 13 kept the starting policy. The scores below describe the original rules and the direct question.'}</p>
      <p class="fx-area-switch"><a href="?demo=${OTHER}#findings">See the findings for ${AREA_NAME[OTHER]} ${right}</a></p>
      <p class="fx-trace-note">These are exploratory results on a reused benchmark. Follow a run link to inspect its steps. One-off results are marked when their records are unavailable here.</p>
    </div>
    <section class="fx-direct" aria-labelledby="direct-title">
      <h3 id="direct-title">One question, no policy</h3>
      <p>Round one · Correct answers out of 200 ${AREA_NAME[AREA]}. ${AREA === 'genai' ? 'Both Decisions APIs used a 50% cutoff.' : 'For the Decisions APIs, we used the digit with the highest stored probability.'}</p>
      <p>With the <b>standard API</b>, each judge writes a label and a short reason. The <b>Decisions API</b> returns the probability of “yes” or a digit choice with scores. We tested GPT-6 Luna through both APIs.</p>
      <ul>${controlRows.map(r => `<li><span>${READERS[r.reader].name}</span><span class="fx-direct-track" aria-hidden="true"><i style="width:${r.right/2}%"></i></span><b>${r.right}</b></li>`).join('')}</ul>
      <details><summary>See models and run IDs</summary>
        <p>The standard API judges shared a run and used the same batch sizes as in their graph comparisons. Luna used low reasoning effort. The two Gemini rows use different models.</p>
        ${controlRows.map(r => `<p><b>${READERS[r.reader].name}</b> · ${READERS[r.reader].id}<br><code>${controlRuns[r.reader]}</code></p>`).join('')}
      </details>
    </section>
    <ul class="fx-tiles">
      ${TILES[AREA].map(([big, unit, text]) => `<li class="fx-tile"><p class="fx-big"><b>${big}</b>${unit ? ` <span>${unit}</span>` : ''}</p><p>${text}</p></li>`).join('')}
    </ul>
    <section class="fx-common" aria-labelledby="findings-common">
      <h3 id="findings-common">What both areas showed</h3>
      <ul>${COMMON.map(c => `<li>${c}</li>`).join('')}</ul>
    </section>
    <section class="fx-key" aria-labelledby="findings-key">
      <h3 id="findings-key">How to read this page</h3>
      <div class="fx-key-grid">
        <div>
          <h4>Three ways to label</h4>
          <dl>${WAYS.map(([way, name, text]) => `<div class="is-${way}"><dt>${name}</dt><dd>${text}</dd></div>`).join('')}</dl>
        </div>
        <div>
          <h4>Who answers</h4>
          <dl>${Object.values(READERS).map(r => `<div><dt>${r.name} <code>${r.id}</code></dt><dd>${r.plain}</dd></div>`).join('')}</dl>
        </div>
        <div>
          <h4>Words we use</h4>
          <dl>${TERMS.map(([t, d]) => `<div><dt>${t}</dt><dd>${d}</dd></div>`).join('')}</dl>
        </div>
      </div>
    </section>
    <figure class="fx-chart fx-vs" id="findings-versus">
      <figcaption><b>How each way did on the 200 test images</b> <span>${AREA_NAME[AREA]}: ${figure.note} Compare rows with the same model to see what the knowledge graph or the decision tree adds.</span></figcaption>
      ${versusTable(figure.groups, METRICS[AREA])}
      ${AREA === 'genai' ? `<p class="fx-trace-note"><b>What the threshold changes.</b> Lowering OpenAI’s direct threshold from 50% to 12% caught 25 more AI images and flagged 13 more real photos. The tree rows for Decisions use a cutoff chosen on validation images. The direct rows show the 50% default, with the alternative cutoff underneath. Both use fixed prompts.</p>` : ''}
      <h3 class="fx-vs-title">What each learning run cost <small>Whole runs as recorded, the reading of the test images included.</small></h3>
      ${versusTable([{ way: 'graph', rows: GROWING[AREA] }], METRICS_GROW)}
      <details class="fx-method">
        <summary>How this was measured</summary>
        <div>
          <p><b>Same images.</b> Every row is scored on the same 200 test images from frozen split plans; training and validation images never overlap them, and the spare test set was not read.</p>
          <p><b>How we asked.</b> For the direct test we asked one question per image. For the standard API judges we replaced the rules with that question and kept the other labeling instructions. The graph test supplied the full hand-written graph (version 0.1) with one image per call for Gemini 3.1 Flash-Lite and ten for GPT-6 Luna. For a tree the standard APIs answered one question per call along each path. The Decisions APIs answered the tree questions together in one call per image.</p>
          <div class="fx-table-wrap"><table class="fx-table fx-models"><caption>The exact models, checked on 21 December 2026</caption><thead><tr><th scope="col">Role</th><th>Model</th><th>Provider pages</th><th>Newest of its kind?</th></tr></thead>
          <tbody>${MODELS.map(([role, id, links, note]) => `<tr><th scope="row">${role}</th><td><code>${id}</code></td><td>${links.map(([href, text]) => `<a href="${href}" target="_blank" rel="noopener">${text} ${external}</a>`).join(' ')}</td><td>${note}</td></tr>`).join('')}</tbody></table></div>
          <p><b>Right of 200.</b> An unanswered image counts as wrong.${AREA === 'genai' ? ' AI images caught is recall on the 100 AI-made images; real photos wrongly flagged is the false-positive rate on the 100 real photos.' : ''} Choosing the better tree on these images favors trees.</p>
          ${AREA === 'genai' ? `<p><b>Matched replay.</b> We selected the accuracy-maximizing threshold on 100 separate validation images, then froze it for the 200-image comparison. The direct score is the probability of yes. The tree score sums the probabilities of paths ending in an AI label. The original grid search scored both seed trees at 152. Using the same threshold search as the direct question gives Google 156 and OpenAI 154. Hard branches use a 50% threshold at each question.</p>` : `<p><b>Choice and confidence.</b> The original digit runs recorded the highest-scoring digit. OpenAI’s confidence differed from the largest class probability on 196 of 200 digits. One item tied for first place and both options were wrong.</p>`}
          <p><b>Cost</b> is list price times the tokens each API returned, per 1,000 images; the providers’ billing pages are the invoice. Gemini’s graph cost relies on cache reads. <b>Time</b> is first request to last answer for the 200 images, as run; the Decisions API runs of 21 December${AREA === 'genai' ? ' (every Decisions API row but OpenAI’s tree walk)' : ''} read 100 validation and 200 test images in one go, so their time is that whole run’s, scaled to 200. We ran 4 calls in parallel for the standard API judges and 16 for the Decisions APIs${AREA === 'genai' ? ' (4 for OpenAI’s tree walk)' : ''}, so compare times within the same setting. ≈ marks an estimate: the five trees were read together, so one tree’s own walk was never timed or priced.</p>
          <p><b>Learning runs.</b> Whole runs as recorded, the reading of the test images included. Runs differ in iterations and set size${AREA === 'mnist' ? '; the five trees grew one after another' : ''}.</p>
          <p>Tables and every run id: <a href="https://github.com/attdobi/RUSH/pull/16" target="_blank" rel="noopener">the comparison and its write-up on GitHub ${external}</a></p>
        </div>
      </details>
    </figure>
    <section class="fx-story" aria-labelledby="findings-story">
      <h3 id="findings-story">The story so far, ${AREA_NAME[AREA]}</h3>
      <ol>${STORY[AREA].map(([t, d]) => `<li><b>${storyTitle(t)}</b> ${d}</li>`).join('')}</ol>
    </section>
    <div class="fx-groups">
      ${GROUPS.map(([key, title, tone]) => `
        <section class="fx-group ${tone}" aria-label="${title}">
          <h3 class="fx-group-title">${title}</h3>
          ${EXPERIMENTS.filter(e => e.area === AREA && e.group === key).map(experiment).join('')}
        </section>`).join('')}
    </div>
    <div class="fx-next">
      <h3>What comes next</h3>
      <ol>${NEXT.map(n => `<li>${n}</li>`).join('')}</ol>
      <p class="fx-foot">Round one cost about $43.50 across both areas, including $9.85 for the five MNIST trees. See the <a href="https://github.com/attdobi/RUSH/blob/main/EXPERIMENTS-AND-LEARNINGS.md" target="_blank" rel="noopener">full write-up on GitHub ${external}</a></p>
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

// What a study found: its result tables, what its growth steps kept and which policy won its final
// reading. Reads the study's `results` rows and two parts of a step: `growth` {steps, kept, before,
// after} with validation scores per reader, for a tree also its `depth` and the `grown` {kept, depth}
// one that validation judged, and `final`, which is about the primary reader except for
// `other_comparisons`. The rule for a verdict is in docs/graph-vs-tree-rule.md.
// It weighs recall against FPR. Digits have ten labels, so there right answers alone decide.
(() => {
  'use strict';
  const { esc, count, plural, pct, capital, area: areaName, readerName, picturesHtml, inWords, titled } = window.rushStudyFormat;
  // What each verdict is called, and its chip colour.
  const WORDS = {
    better: ['Better', 'good'], worse: ['Worse', 'risk'],
    'better, not proven': ['Better, not proven', 'cool'], 'worse, not proven': ['Worse, not proven', 'warm'],
    'no answer': ['No clear answer'], 'did not grow': ['Did not grow']
  };
  const chip = (verdict) => {
    const [word, tone] = WORDS[verdict] || [];
    return word ? `<span class="ui-chip${tone ? ` ui-chip--${tone}` : ''}">${word}</span>` : '';
  };
  // The controls: changes that learn nothing. They are read like the learned policies and named so
  // that both a title and a sentence can use the name.
  const TUNED = 'simple question, tuned cutoff', NEUTRAL = 'simple question with a neutral rule', TWICE = 'simple question asked twice, one yes is enough';
  const CONTROLS = { [TUNED]: 'a tuned cutoff', [TWICE]: 'asking twice and counting either yes', [NEUTRAL]: 'a neutral rule', 'simple question, asked again where the tree asks': 'asking the question again' };
  const SIMPLE = ' against simple question';
  // Labeled pictures help a judge even when nobody grew a graph to choose them. So a graph that shows some
  // also stands beside as many that were chosen more simply.
  const PICTURES = { against_surest_pictures: 'as many pictures of its surest mistakes', against_random_pictures: 'as many pictures drawn by chance' };
  const SUREST = 'as many pictures: its surest mistakes';
  // A graph and a tree that grew on a second look (pipeline/experiment/pair_growth.py) share that look. Their
  // lines and questions count only for what they add to it.
  const LOOKS = { against_second_look: 'the same second look without its words', against_overruled: 'overruling that look where it was mostly wrong', against_vote: 'the vote of the seven most similar digits' };
  const points = (n) => {
    const value = Number((n * 100).toFixed(1));
    return `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value)}`;
  };
  const chance = (p) => (p < 0.001 ? 'p &lt; 0.001' : `p = ${p.toFixed(3)}`);
  // [comparison, numbers, reader]. The first digit studies got no verdicts. A tree there had other
  // readers than the primary one, so their comparisons stand beside the primary reader's and every
  // row names its reader.
  function compared(step) {
    const { final } = step;
    if (!final) return [];
    if (final.verdicts) return Object.entries(final.verdicts).filter(([, v]) => heard(step, v));
    const own = Object.entries(final.comparisons || {}).map(([name, v]) => [name, v, final.primary_reader]), read = new Set(own.map(([name]) => name));
    return [...own, ...others(final).filter(([name]) => name.endsWith(SIMPLE) && !read.has(name))].filter(([, v]) => heard(step, v));
  }
  // Answers that a test never asked for are no wrong answers. Until it is finished, a comparison
  // needs nine of ten answers on both sides, and one without any answer never counts.
  const heard = (step, { n, missing_before: a = 0, missing_after: b = 0 }) => !n || Math.max(a, b) < (unfinished(step) ? n / 10 : n);
  const others = ({ other_comparisons: more }) => Object.entries(more || {}).flatMap(([reader, rows]) => Object.entries(rows).map(([name, v]) => [name, v, reader]));
  // The simple question should not differ from itself. If it does, whole readings drift.
  const drifts = (step) => step.final?.same_question_twice?.p <= 0.05;
  // A final test that stopped part of the way has numbers from its first readings. They decide nothing
  // until the model that learns has read everything as often as agreed. Other readers may be missing.
  function unfinished({ final, status }) {
    if (!final || !['stopped', 'running', 'failed'].includes(status)) return false;
    const read = Object.values(final.verdicts || {}).map((v) => v.readings).filter(Boolean);
    // Where nothing grew there is no policy to compare. The simple question was read all the same.
    if (!read.length && final.same_question_twice?.readings) read.push(final.same_question_twice.readings);
    return !final.readings_due || !read.length || read.some((n) => n < final.readings_due);
  }
  // The model that learns has read every final image as often as agreed. Other models still have to.
  const tested = ({ status, steps }) => { const last = steps.filter((s) => s.kind === 'final'); return status === 'stopped' && last.some((s) => s.status === 'stopped') && last.every((s) => s.final && !unfinished(s)); };
  // Nothing of what a study grew was kept, so it ended before a final test: there was nothing to test.
  function nothingToTest({ stop_reason: how, steps }) {
    const grew = steps.filter((s) => s.kind === 'graph' || s.kind === 'tree');
    return how === 'canceled' && grew.length > 0 && !steps.some((s) => s.final) && grew.every((s) => s.status === 'completed' && s.growth && !s.growth.kept);
  }
  // Two final steps can read the same images. The later one takes over the answers of the first and adds
  // a model or a policy. Together they are one test, and what the first compared keeps its verdict.
  const alike = (a, b) => a.kind === 'final' && b.kind === 'final' && a.area === b.area && (a.group || '') === (b.group || '')
    && Boolean(a.split_fingerprint) && a.split_fingerprint === b.split_fingerprint;
  function joined(steps) {
    const tests = [];
    for (const step of steps) {
      const at = tests.findIndex((one) => alike(one, step));
      if (at < 0) tests.push(step);
      // Until the later step is done, the first one stands alone.
      else if (step.final && !(tests[at].final && unfinished(step))) tests[at] = tests[at].final ? { ...tests[at], final: bothOf(tests[at].final, step.final) } : step;
    }
    // A graph can hold labeled pictures and a tree cannot, which a comparison of the two has to say. A question that
    // sits in several branches of a tree counts once, as in the list of what the tree learned.
    const grew = (test) => steps.filter((s) => s.area === test.area && (s.group || '') === (test.group || '') && s.growth?.learned);
    return tests.map((test) => (!test.final ? test : { ...test, kept: Object.fromEntries(grew(test).map((s) => [s.kind, s.growth.learned.length])),
      ...(grew(test).some((s) => s.kind === 'graph' && s.growth.learned.some((rule) => rule.examples?.length)) && { pictures: true }) }));
  }
  const isTable = (value) => Boolean(value) && typeof value === 'object' && !Array.isArray(value);
  const bothOf = (first, later) => Object.fromEntries(Object.entries({ ...first, ...later }).map(([key, value]) => [key,
    ['verdicts', 'comparisons', 'controls_against_simple', 'against_control', 'against_tuned_cutoff', 'against_asked_twice', 'against_best_start', 'against_level_0', 'level_0_against', ...Object.keys(PICTURES), ...Object.keys(LOOKS)].includes(key) && isTable(value) && isTable(first[key]) ? { ...value, ...first[key] } : value ?? first[key]]));
  // A study can read a second set of final images, such as photos of other generators. The first
  // final test gives the verdict. Those after it stand beside it and change nothing.
  const beside = (steps) => steps.filter((s, at) => s.kind === 'final' && steps.slice(0, at).some((o) => o.kind === 'final' && o.area === s.area && (o.group || '') === (s.group || '')));
  const besideHtml = (step, results) => (step.final ? `<h3>${esc(step.title)}</h3><p>A second final test, on other images. It stands beside the verdict and does not change it.</p>${final(step, results)}` : '');

  // The learned policies whose comparison with the simple question holds up, for each reader shown.
  function against(step, holds) {
    if (unfinished(step)) return [];
    const rows = compared(step).filter(([name]) => name.endsWith(SIMPLE));
    return drifts(step) ? [] : [...new Set(rows.map(([name]) => name))]
      .filter((name) => rows.every(([other, v]) => other !== name || holds(v))).map((name) => name.slice(0, -SIMPLE.length))
      // What an earlier study tested on the same images has counted there.
      .filter((arm) => !step.tested_before?.includes(arm));
  }

  // The learned policies that beat the simple question. Without a verdict, more digits must be right
  // than chance explains, with the usual 5% shared by all the comparisons that were made.
  function winners(step) {
    const tried = compared(step).filter(([name]) => name.endsWith(SIMPLE)).length;
    return against(step, (v) => (v.verdict ? v.verdict === 'better' : v.right_after > v.right_before && v.p < 0.05 / tried));
  }
  // Those with a gain inside the tolerance that the strict test did not prove.
  const gains = (step) => against(step, (v) => v.verdict === 'better, not proven');

  // Those that surely got more images right, but only with more false alarms.
  const trades = (step) => against(step, (v) => v.verdict === 'no answer' && v.right_after > v.right_before && v.fpr?.change > 0 && (v.p_adjusted ?? v.p) <= 0.05);
  // A graph and a tree that were tested together: the one that beat the other, and by how much. A tree
  // that starts from the graph's answers is no rival of it.
  const UNLIKE = 'The graph could also show the judges labeled pictures, which the tree could not.';
  function duel({ final, pictures }) {
    const v = armName({ final }, 'tree') === 'tree' && final.verdicts?.['graph against tree'], ahead = { better: 'graph', worse: 'tree' }[v?.verdict];
    return ahead && { ahead, behind: ahead === 'graph' ? 'tree' : 'graph', other: ahead === 'graph' ? v.right_before : v.right_after, unlike: pictures ? UNLIKE : '' };
  }
  // The judge that did best with the simple question alone, when it still beats what `arm` taught another.
  function ahead({ final }, arm) {
    const v = final.against_best_start?.[arm];
    return v?.right_before > v?.right_after ? final.best_start : null;
  }

  // The comparison behind the study's headline: the learned policy with the largest gain, among those
  // that won, or else those whose gain is not proven, or else those that cost false alarms.
  function best(step) {
    const kind = ['proven', 'unproven', 'trade'].find((_, at) => [winners, gains, trades][at](step).length);
    const named = kind ? { proven: winners, unproven: gains, trade: trades }[kind](step) : [];
    return compared(step).map(([name, v, reader = step.final.primary_reader]) => ({ arm: name.slice(0, -SIMPLE.length), v, reader, kind }))
      .filter(({ arm }) => named.includes(arm)).sort((a, b) => (b.v.right_after - b.v.right_before) - (a.v.right_after - a.v.right_before))[0];
  }

  // The graph and the tree against one control. A cutoff and a second try are held against both, a
  // neutral rule against the graph and a repeated question against the tree.
  const rivals = ({ against_tuned_cutoff: tuned, against_asked_twice: twice, against_control: own }, control) => (control === TUNED ? tuned || {}
    : control === TWICE ? twice || {} : Object.fromEntries(Object.entries(own || {}).filter(([arm]) => (arm === 'graph') === (control === NEUTRAL))));
  // The controls that may explain a gain: one that a winner did not beat, or one that got better as well
  // and that a gain which is not proven does not go beyond.
  function doubts({ final }, arm) {
    const { verdict, right_before: simple } = final.verdicts?.[arm + SIMPLE] || {};
    const explains = (rival, gained) => rival && (verdict === 'better' ? rival.verdict !== 'better'
      : verdict === 'better, not proven' && !rival.verdict.startsWith('better') && gained);
    return [
      ...Object.keys(CONTROLS).filter((control) => explains(rivals(final, control)[arm], final.controls_against_simple?.[control]?.verdict?.startsWith('better'))).map((control) => CONTROLS[control]),
      ...Object.entries({ ...PICTURES, ...LOOKS }).filter(([key]) => explains(final[key]?.[arm], final[key]?.[arm]?.right_before > simple)).map(([, name]) => name)];
  }

  // "graph against simple question" → "Graph against the simple question"
  // A tree that starts from a graph's answers is scored together with that graph.
  const armName = ({ final }, arm) => (final.policies?.find?.(({ name }) => name === arm)?.start_policy ? 'graph and tree together' : arm);
  function question(step, name) {
    const [arm, other] = name.split(' against ').map((part) => armName(step, part));
    return `${capital(arm)} against the ${other}`;
  }
  const change = (name, rate) => `${name} ${points(rate.change)} points (95% interval ${points(rate.low)} to ${points(rate.high)})`;
  const list = (items, last = 'or') => (items.length > 1 ? `${items.slice(0, -1).join(', ')} ${last} ${items.at(-1)}` : items.join(''));

  // What moved and how sure that is.
  function factsHtml(v) {
    const p = v.p_adjusted ?? v.p;
    // Digits have no false alarms to weigh. There the share of right answers says it all.
    const rates = v.recall ? [change('Recall', v.recall), v.fpr && change('FPR', v.fpr)] : [v.accuracy && change('Right answers', v.accuracy)];
    const numbers = [...rates, Number.isFinite(p) && chance(p)].filter(Boolean).join(', ');
    const facts = [v.why && esc(capital(v.why)), numbers].filter(Boolean);
    return facts.length ? `<small>${facts.join('. ')}.</small>` : '';
  }
  // One comparison and its result.
  function rowHtml(title, v, more = []) {
    const read = Number.isInteger(v.right_before);
    const often = v.readings > 1;
    return `<li><b>${title}</b>${chip(v.verdict)}
      ${read ? `<p>${count(v.right_before)} → ${count(v.right_after)} of ${count(v.n)} right${often ? ' in an average reading' : ''}. ${
        often ? `${plural(v.fixed, 'image')} right more often, ${count(v.broken)} less often.` : `${count(v.fixed)} fixed, ${count(v.broken)} newly wrong.`}</p>` : ''}
      ${more.filter(Boolean).map((text) => `<p>${text}</p>`).join('')}
      ${factsHtml(v)}</li>`;
  }
  // Learning is worth it only if it does better than simply choosing the best model.
  function bestStart(step) {
    const { best_start: id, against_best_start: found, primary_reader: learner, best_start_later: later, best_start_readings: own } = step.final;
    const rows = Object.entries(found || {}).filter(([, v]) => heard(step, v));
    if (!rows.length) return '';
    const [[, { right_before: right, n, readings }]] = rows;
    return `<h4>Against the best model without any learning</h4>
      <p>${later ? 'A later study asked this. ' : ''}${esc(readerName(id))} did best with the simple question alone. On these images it got ${count(right)} of ${count(n)} right.${
        own && own < readings ? ` It read them ${own === 1 ? 'once' : `${count(own)} times`}, which stands beside ${count(readings)} readings of the graph and the tree.` : readings > 1 ? ` It read them ${count(readings)} times, so as many readings of the graph and the tree count here.` : ''}</p>
      <ul>${rows.map(([arm, v]) => `<li><b>The ${esc(armName(step, arm))}, read by ${esc(readerName(learner))}</b>${chip(v.verdict)}
        <p>${count(v.right_after)} right, against ${count(v.right_before)}.</p>${factsHtml(v)}</li>`).join('')}</ul>`;
  }
  // As many labeled pictures as the graph shows, without a graph, and which ones they were.
  function samePictures(step) {
    const { against_surest_pictures: surest, against_random_pictures: random, picture_sets: sets, primary_reader: learner } = step.final;
    const rows = [['The graph, against pictures of its surest mistakes', surest?.graph], ['The graph, against pictures drawn by chance', random?.graph],
      ['Its surest mistakes, against pictures drawn by chance', random?.[SUREST]]].filter(([, v]) => v && heard(step, v));
    if (!rows.length) return '';
    // How sure it was is what it says itself, or how short it thought (rule_pool.sureness).
    const byThought = step.final.policies?.some?.(({ sure_by: by }) => by === 'thinking');
    const own = sets?.[SUREST]?.[0] || [], drawn = Object.entries(sets || {}).flatMap(([name, found]) => (name === SUREST ? [] : found));
    const shown = [['Its surest mistakes', own], ...drawn.map((one, at) => [`Drawn by chance, set ${at + 1}`, one])].filter(([, one]) => one.length);
    return `<h4>Against as many labeled pictures, chosen more simply</h4>
      <p>The graph shows ${own.length ? count(own.length) : 'some'} labeled training images. ${esc(readerName(learner))} also saw as many without any rule: once the images it got wrong while it was most sure${byThought ? ', which here means after the shortest thought' : ''}, and ${
        drawn.length > 1 ? `${count(drawn.length)} sets` : 'one set'} drawn by chance. A graph is worth growing only if it beats both.</p>
      <ul>${rows.map(([title, v]) => rowHtml(title, v)).join('')}</ul>${
        shown.length ? fold('pictures', step, 'The pictures it saw instead', shown.map(([title, one]) => picturesHtml(one, `${title}, each with its right answer`)).join('')) : ''}`;
  }
  // Every model is compared in the same four ways, on the same digits (docs/COORDINATION.md, "frozen-method"). Similar
  // labeled digits alone are the control: what a graph or a tree learned counts only for what it adds to them.
  const ALIKE = 'second look, six similar digits';
  const FOUR = { 'simple question': ['The simple question', 'the baseline'], [ALIKE]: ['Six similar labeled digits alone', 'what a graph or a tree has to beat'], graph: ['The graph on top'], tree: ['The tree on top'] };
  // rows: [way, its right answers, how it does against the control, a note].
  function waysTable(caption, n, rows, below) {
    const tried = rows.filter(([, , v]) => v).length, against = tried > 0;
    const note = against ? `Fixed / lost: digits that became right or wrong against similar digits alone. p: how likely chance alone is to do that${tried > 1 ? ', corrected for two comparisons, the graph’s and the tree’s' : ''}.` : below;
    return `<div class="study-table"><table><caption>${caption}</caption><thead><tr><th scope="col">Way to ask</th><th scope="col">Right</th>${against ? '<th scope="col">Fixed / lost</th><th scope="col">p</th>' : ''}</tr></thead><tbody>${
      rows.map(([way, right, v, said = FOUR[way][1]]) => `<tr><th scope="row">${FOUR[way][0]}${v ? ` ${chip(v.verdict)}` : ''}<small>${said}</small></th><td>${Number.isInteger(right) ? `${count(right)}<small>${pct(right / n)}</small>` : '—'}</td>${
        !against ? '' : v ? `<td>${count(v.fixed)} / ${count(v.broken)}</td><td>${chance(v.p_adjusted ?? v.p).replace(/^p =? ?/, '')}</td>` : '<td></td><td></td>'}</tr>`).join('')}</tbody></table>${note ? `<p>${note}</p>` : ''}</div>`;
  }
  // The graph and the tree of such a comparison, and whether each beat similar digits alone. One that kept nothing is
  // not read. It answers like them, and its comparison counts in the correction all the same.
  const grownOf = ({ final: { policies, against_level_0: beside } }) => ['graph', 'tree'].map((arm) => policies?.find?.(({ name }) => name === arm)).filter(Boolean)
    .map(({ name, learned }) => ({ arm: name, learned, v: beside?.[name] }));
  const WORD = { graph: 'rule', tree: 'question' };
  // What needs no words can explain a gain just as well.
  const unsure = ({ final }, arm) => ['against_overruled', 'against_vote'].filter((key) => final[key]?.[arm] && final[key][arm].verdict !== 'better')
    .map((key) => `${LOOKS[key]} (${count(final[key][arm].right_before)} right)`);
  function fourWays(step) {
    const { comparisons } = step.final, base = comparisons?.[ALIKE + SIMPLE];
    if (!step.final.level_0_against || !base) return '';
    const grew = grownOf(step), open = grew.filter(({ arm, v }) => v?.verdict === 'better' && unsure(step, arm).length);
    const rivals = [...new Set(open.map(({ arm }) => list(unsure(step, arm))))];
    return `${waysTable(`Four ways to ask about the same ${count(base.n)} digits`, base.n, [['simple question', base.right_before], [ALIKE, base.right_after],
      ...grew.map(({ arm, learned, v }) => (learned ? [arm, v?.right_after, v, `${plural(step.kept?.[arm] || learned, WORD[arm])} kept${v ? '' : ', not read yet'}`]
        : [arm, base.right_after, v && { ...v, verdict: 'did not grow' }, `it kept no ${WORD[arm]}, so it answers like similar digits alone`]))])}${
      rivals.map((rival) => [rival, open.filter(({ arm }) => list(unsure(step, arm)) === rival)]).map(([rival, some]) => `<p>The ${some.map(({ arm }) => arm).join(' and the ')} did not surely beat ${rival}, so that may explain ${some.length > 1 ? 'both gains' : 'the gain'}.</p>`).join('')}`;
  }
  // What that says about one model, in one sentence.
  function method(step) {
    const grew = grownOf(step), who = `With ${readerName(step.final.primary_reader)}`, kept = grew.filter(({ learned }) => learned), won = kept.filter(({ v }) => v?.verdict === 'better');
    const the = (some, word = 'the') => some.map(({ arm }) => `${word} ${arm}`).join(' and ');
    if (unfinished(step)) return `${who} the final test is not finished`;
    if (won.length) return `${who} ${won.length < grew.length ? 'only ' : ''}${the(won)} beat similar digits alone${won.every(({ arm }) => unsure(step, arm).length) ? ', but a simpler change may explain it' : ''}`;
    const none = grew.filter((one) => !kept.includes(one)).map(({ arm }) => `the ${arm} kept no ${WORD[arm]}`).join(' and ');
    if (!kept.length) return `${who} ${none}`;
    return `${who} ${kept.length > 1 ? 'neither the graph nor the tree surely beat' : `${the(kept)} did not surely beat`} similar digits alone${none ? `, and ${none}` : ''}`;
  }
  // Before the final test there are the digits that a graph and a tree learn from and are checked on. `record` is the
  // study that grows them, once it has begun.
  function waysSoFar({ looks: found }, record) {
    const { first, ways } = found || {};
    if (!ways?.nearest) return '';
    const far = (kind) => {
      const step = record?.steps.find((s) => s.kind === kind), n = step?.growth?.learned?.length || 0;
      if (step?.status === 'running') return step.progress?.of ? `growing now, ${window.rushStudyFormat.soFar(step)}` : 'growing now';
      return step?.status === 'stopped' ? 'stopped early' : step?.growth?.steps ? `${n ? `${plural(n, kind === 'tree' ? 'question' : 'rule')} kept` : 'it kept nothing'}, final test still to come` : 'not grown yet';
    };
    return waysTable(`${count(first.images)} digits to learn from`, first.images, [['simple question', first.images - first.wrong], [ALIKE, ways.nearest.right_of_all],
      ...['graph', 'tree'].map((kind) => [kind, null, null, far(kind)])], 'A graph and a tree learn from these digits and are checked on them. What counts is the final test, on other digits.');
  }
  // What the second look does by itself, and what the graph's lines and the tree's questions add to it.
  function secondLook(step) {
    const { against_second_look: words, against_overruled: turned, against_vote: vote, against_level_0: beyond, level_0_against: alone, in_doubt: doubts, out_of_reach: lost, primary_reader: learner } = step.final;
    const said = (rows) => rows.filter(([, v]) => v && heard(step, v)).map(([title, v]) => rowHtml(title, v)).join('');
    // A graph or tree that kept nothing has no words. Its comparison is there only for the correction.
    const own = (arm) => (step.final.policies?.find?.(({ name }) => name === arm)?.learned === 0 ? null : words?.[arm]);
    const VOTE = 'its first answer, outvoted by the seven most similar digits', HARD = 'second look, six similar digits and hard cases';
    const ALONE = { 'most similar digit, without a model': 'the most similar labeled digit, without a model', 'simple question, outvoted by seven similar digits': VOTE,
      'second look, told only the two labels': 'a second question that only names the two labels', 'second look, six digits drawn by chance': 'six labeled digits drawn by chance' };
    const added = said([['The graph, against the same look without its lines', own('graph')], ['The tree, against the same look without its questions', own('tree')],
      ['The graph, against overruling that look where it was mostly wrong in training', turned?.graph], ['The tree, against overruling that look where it was mostly wrong in training', turned?.tree],
      [`The graph, against ${VOTE}`, vote?.graph], [`The tree, against ${VOTE}`, vote?.tree]]);
    const itself = said([...Object.entries(ALONE).map(([name, title]) => [`Six similar digits, against ${title}`, alone?.[name]]),
      ['Hard cases on top, against the six similar digits alone', beyond?.[HARD]], [`Hard cases on top, against ${VOTE}`, vote?.[HARD]]]);
    if (!added && !itself) return '';
    const { n } = Object.values(words || alone).find((v) => v.n) || {};
    return `<h4>What the words add to the second look</h4>
      <p>${esc(readerName(learner))} was asked again only about digits in doubt${doubts && n ? `, ${count(doubts)} of ${count(n)}` : ''}: those where the most similar labeled digit has another label than its answer. It then saw labeled digits of both kinds. That can repair answers without any graph or tree, so a line or a question counts only for what it adds.${lost ? ` For ${count(lost)} of these digits the right answer is neither of the two labels in doubt, so no line or question about the two can repair them.` : ''}</p>
      ${added ? `<ul>${added}</ul>` : ''}${itself ? fold('look', step, 'What the second look does by itself', `<ul>${itself}</ul>`) : ''}`;
  }
  // A study that only looks again has no final test. It says how each way did where the first answer was in doubt
  // (pipeline/experiment/look_results.py), and how each does beside the way that graph and tree start from.
  const WAYS = { lookup: 'the most similar labeled digit, without a model', vote: 'the first answer, outvoted by the seven most similar digits', nearest: 'six similar digits',
    named: 'told only the two labels', told: 'six similar digits and words', hard: 'six similar digits and hard cases', more: 'twelve similar digits', random: 'six digits drawn by chance' };
  function looks({ looks: found }) {
    if (!found?.first.in_doubt) return '';
    const { first, ways, against } = found, named = Object.keys(ways), LEVEL_0 = 'nearest';
    const row = (way, [before, after, fixed, lost, p], more = '') => `<tr><th scope="row">${esc(capital(WAYS[way] || way))}${more && `<small>${more}</small>`}</th><td>${count(before)} → ${count(after)}</td><td>${
      count(fixed)} / ${count(lost)}</td><td>${p < 0.001 ? '&lt; 0.001' : p.toFixed(p < 0.1 ? 3 : 2)}</td></tr>`;
    const right = (v) => [v.images - v.wrong_before, v.images - v.wrong_after, v.repaired, v.spoiled, v.p];
    // The record holds each two ways once, the later one in place of the earlier.
    const beside = (way) => {
      if (against[`${way} in place of ${LEVEL_0}`]) return right(against[`${way} in place of ${LEVEL_0}`]);
      const [before, after, fixed, lost, p] = right(against[`${LEVEL_0} in place of ${way}`]);
      return [after, before, lost, fixed, p];
    };
    const table = (caption, head, rows, note = '') => `<div class="study-table"><table><caption>${caption}</caption><thead><tr><th scope="col">${head}</th><th scope="col">Right</th><th scope="col">Fixed / lost</th><th scope="col">p</th></tr></thead><tbody>${rows.join('')}</tbody></table>${note ? `<p>${note}</p>` : ''}</div>`;
    return `<h4>What a second look changes</h4>
      <p>${count(first.in_doubt)} of ${count(first.images)} digits were in doubt: the labeled digit that looks most like each has another label than the first answer. They hold ${count(first.wrong_in_doubt)} of the ${plural(first.wrong, 'mistake')}. For ${count(first.in_reach)} of these the right answer is one of the two labels in doubt. A line of a graph or a question of a tree about the two can repair no others.</p>
      ${table(`The ${count(first.in_doubt)} digits in doubt`, 'In place of the first answer', named.map((way) => row(way, right(ways[way]), `${count(ways[way].in_reach)} left for words, ${pct(ways[way].in_reach / first.in_doubt)}`)),
        'Left for words: mistakes that are left where the right answer is one of the two labels, and their share of the digits in doubt.')}
      ${named.includes(LEVEL_0) && named.length > 1 ? table('The same digits, against the second look with six similar digits', 'In place of the six', named.filter((way) => way !== LEVEL_0).map((way) => row(way, beside(way)))) : ''}`;
  }
  function verdict(step, [name, v, reader]) {
    const arm = name.endsWith(SIMPLE) && name.slice(0, -SIMPLE.length);
    const doubt = arm ? doubts(step, arm) : [];
    return rowHtml(esc(question(step, name)) + (reader ? `, read by ${esc(readerName(reader))}` : ''), v, [name === 'graph against tree' && step.pictures && `${UNLIKE} So this compares more than their shape.`, arm && step.tested_before?.includes(arm) && 'An earlier study tested this on the same images, and it counts there.', arm && step.remarks?.[arm] && esc(step.remarks[arm]), doubt.length && (v.verdict === 'better'
      ? `It did not surely beat ${list(doubt)}, so that may explain the gain.` : `${capital(list(doubt))} gets this far too, so the gain is no sign of learning.`)]);
  }

  // The other readers read each policy once and the simple question twice. A comparison is with its first
  // reading. The second one shows how far that model moves by itself. One that lost answers says nothing.
  function askedAgain(results, reader, v) {
    const mine = (results || []).filter((r) => r.images === 'final' && r.policy === 'simple question' && r.reader === reader);
    const first = mine.find((r) => r.reading === 1 && r.right === v.right_before);
    return mine.find((r) => first && r.reading === 2 && r.step === first.step && r.unanswered * 200 < r.n);
  }
  const between = (v, again) => Boolean(again) && v.right_after >= Math.min(v.right_before, again.right) && v.right_after <= Math.max(v.right_before, again.right);

  // Models that took no part in the learning can read a grown policy later, in a study of their own. Its
  // step holds the comparisons as `readers_final`. They tell how far the policy carries, never whether
  // learning works, so Findings names them apart and no headline or count takes them in. No verdict was
  // planned for them, so p alone decides, shared by all comparisons.
  function carried(step, results) {
    const { readers_final: read } = step;
    if (!read) return '';
    const rows = Object.values(read.other_comparisons || {}).flatMap(Object.values).length;
    const word = (v) => (!(v.p < 0.05 / rows) ? 'no answer' : v.right_after > v.right_before ? 'better' : 'worse');
    const other_comparisons = Object.fromEntries(Object.entries(read.other_comparisons || {}).map(([reader, found]) => [reader,
      Object.fromEntries(Object.entries(found).map(([name, v]) => [name, { ...v, verdict: v.verdict || word(v) }]))]));
    return final({ ...step, final: { ...read, other_comparisons } }, results);
  }

  // A policy can harm a model that did not learn it. That belongs beside the verdict, not in a closed part.
  function harmed(step, results) {
    if (unfinished(step) || !step.final.verdicts) return '';
    const rows = others(step.final).filter(([name, v]) => name.endsWith(SIMPLE) && !Object.keys(CONTROLS).includes(name.slice(0, -SIMPLE.length)) && heard(step, v)), worse = rows.filter(([, v, reader]) => v.right_after < v.right_before && !between(v, askedAgain(results, reader, v)) && v.p < 0.05 / rows.length);
    const said = [...new Set(worse.map(([, , reader]) => reader))].map((reader) => {
      const mine = worse.filter((row) => row[2] === reader);
      return `${esc(readerName(reader))} got worse: ${count(mine[0][1].right_before)} right with the simple question, ${
        list(mine.map(([name, v]) => `${count(v.right_after)} with the ${esc(armName(step, name.slice(0, -SIMPLE.length)))}`), 'and')}.`;
    });
    return said.length ? `<p><b>${winners(step).length || gains(step).length ? 'It did not help every model.' : 'Some models got worse.'}</b> ${said.join(' ')}</p>` : '';
  }

  // What can take the edge off a verdict. A control learned nothing: how far does it get, and does the
  // graph or tree beat it? The true rule, which only the hidden-rule test has, shows the best this
  // reader can do.
  function checks(step) {
    const { comparisons, controls_against_simple: alone, same_question_twice: twice, cutoff, written } = step.final;
    const said = (name) => (written?.[name] ? `“${esc(written[name])}”` : '');
    const tried = Object.entries(CONTROLS).filter(([name]) => alone?.[name] && heard(step, alone[name])).map(([name, short]) => rowHtml(
      name !== TUNED ? capital(short) : cutoff.cutoff === 0.5 ? 'A tuned cutoff, which stayed at 0.5' : `A cutoff of ${Number(cutoff.cutoff.toFixed(3))} in place of 0.5`, alone[name], [said(name),
        Object.entries(rivals(step.final, name)).map(([arm, v]) => `${capital(arm)} against it: ${WORDS[v.verdict][0].toLowerCase()}, ${chance(v.p_adjusted)}.`).join(' ')]));
    const told = Object.entries(comparisons || {}).find(([name]) => name.startsWith('the true rule'));
    const facts = [
      told && `Told the true rule, ${said(told[0].slice(0, -SIMPLE.length))}: ${count(told[1].right_after)} right.`,
      twice && `The simple question against itself: ${count(twice.right_before)} → ${count(twice.right_after)} right, ${chance(twice.p)}. ${
        drifts(step) ? 'Whole readings drift, so none of these results is safe.' : 'No sign that whole readings drift.'}`
    ].filter(Boolean);
    return `${tried.length ? `<h4>Controls that learned nothing, against the simple question</h4><ul>${tried.join('')}</ul>` : ''}${
      facts.length ? `<h4>Checks</h4><ul class="study-checks">${facts.map((text) => `<li>${text}</li>`).join('')}</ul>` : ''}`;
  }

  // Every other comparison on record: the other readers, and policies that no verdict was planned for.
  function secondary(step, results) {
    const { final } = step;
    const shown = new Set(compared(step).map(([name, , reader = final.primary_reader]) => `${reader} ${name}`));
    const rows = [...Object.entries(final.comparisons || {}).map(([name, v]) => [name, v, final.primary_reader]), ...others(final)]
      .filter(([name, v, reader]) => heard(step, v) && !shown.has(`${reader} ${name}`) && !name.startsWith('the true rule') && !Object.keys(CONTROLS).includes(name.slice(0, -SIMPLE.length)));
    if (!rows.length) return '';
    return fold('others', step, 'Other readers and policies', `<div class="study-table"><table><caption>Each policy against the first reading of the simple question. No verdict was planned for these.</caption>
        <thead><tr><th scope="col">Reader and policy</th><th scope="col">Right</th><th scope="col">Fixed / lost</th><th scope="col">p</th></tr></thead>
        ${[...new Set(rows.map(([, , reader]) => reader))].map((reader) => `<tbody><tr class="is-reader"><th scope="rowgroup" colspan="4">${esc(readerName(reader))}${bothReadings(reader, rows, results)}</th></tr>${
          rows.filter((row) => row[2] === reader).map(([name, v]) => `<tr><th scope="row">${esc(capital(name.endsWith(SIMPLE) ? name.slice(0, -SIMPLE.length) : name))}${
            name.endsWith(SIMPLE) && v.p < 0.05 && between(v, askedAgain(results, reader, v)) ? '<small>No clear change: the simple question asked again gets this far too</small>' : ''}</th><td>${
            count(v.right_before)} → ${count(v.right_after)}</td><td>${count(v.fixed)} / ${count(v.broken)}</td><td>${v.p < 0.001 ? '&lt; 0.001' : v.p.toFixed(v.p < 0.1 ? 3 : 2)}</td></tr>`).join('')}</tbody>`).join('')}
      </table></div>`);
  }
  function bothReadings(reader, rows, results) {
    const v = rows.find((row) => row[2] === reader && row[0].endsWith(SIMPLE))?.[1], again = v && askedAgain(results, reader, v);
    return again ? `<small>The simple question got ${count(v.right_before)}, and ${count(again.right)} when asked again</small>` : '';
  }
  const fold = (key, step, title, inner) => `<details class="study-fold"><summary data-keep="${esc(`${key} ${step.group || ''} ${step.title || ''}`)}">${title}</summary>${inner}</details>`;

  function final(step, results) {
    if (!step.final) return '';
    const found = compared(step);
    const { n, readings } = found.map(([, v]) => v).find((v) => v.n) || {};
    const intro = !found.length ? !unfinished(step) && 'No run kept a rule, so the final images were read with the simple question alone.'
      : n && `${step.final.verdicts ? `${esc(readerName(step.final.primary_reader))} read ${count(n)} final images` : `The readers answered ${count(n)} final images`}${step.read_before ? '' : !step.used_before ? ' that no earlier step had used' : step.used_before < n ? `, ${count(n - step.used_before)} of them never used before` : ', all of them known from earlier tests'}${
        readings > 1 ? `, ${count(readings)} times with each policy` : ''}.${step.read_before ? ' An earlier final test had read the same images.' : ''}`;
    const checked = checks(step), four = fourWays(step);
    const every = `${found.length ? `<ul>${found.map((row) => verdict(step, row)).join('')}</ul>` : ''}${harmed(step, results)}${secondLook(step)}${samePictures(step)}${bestStart(step)}
      ${checked ? fold('checks', step, 'Controls and checks', checked) : ''}${secondary(step, results)}`;
    return `<div class="study-verdicts">${unfinished(step) ? '<p><b>This test is not finished.</b> The numbers below come from the readings it has so far and decide nothing yet.</p>' : ''}${intro ? `<p>${intro}</p>` : ''}
      ${drifts(step) ? '<p>The simple question differs from itself between two readings, so none of these results is safe.</p>' : ''}
      ${four ? `${four}${fold('every', step, 'Against the simple question, and every other comparison', every)}` : every}</div>`;
  }

  // The two labels in doubt that a line or a question was written for, where it is about two of them.
  const inDoubt = (between) => (between?.length ? `<b>${esc(between.map((pair) => pair.map((one) => window.rushStudyFormat.label(one)).join(' or ')).join(', '))}:</b> ` : '');
  // What a growth step kept, or has kept so far, in the drafter's words.
  const words = (step, shown = Infinity) => {
    const { learned = [] } = step.growth || step.progress || {};
    return learned.length ? `<ul class="study-words">${learned.slice(0, shown).map(({ text, title, branches, examples, between }) => `<li>${inDoubt(between)}<q>${esc(examples && title ? `${titled(title)}. ${inWords(text)}` : text)}</q>${branches > 1 ? ` Asked in ${count(branches)} branches.` : ''}${picturesHtml(examples)}</li>`).join('')}</ul>${
      learned.length > shown ? `<p>And ${count(learned.length - shown)} more.</p>` : ''}` : '';
  };

  // told: the verdict above already carries the remark on this step.
  function growth(step, told = false) {
    const { steps, kept: nodes, learned, before, after, depth, grown, second_look: alike } = step.growth || {};
    if (!steps) return words(step);
    const word = step.kind === 'tree' ? 'question' : 'rule';
    // One question can sit in several branches of a tree, and counts once. What grows on a second look keeps that look
    // first, which is no rule.
    const kept = learned?.length || (alike && learned ? 0 : nodes);
    const size = [kept && depth ? ` The tree is ${plural(depth, 'question')} deep.` : '',
      grown?.kept > nodes ? ` The largest tree on the way had ${plural(grown.questions || grown.kept, 'question')}${grown.depth ? ` and was ${grown.depth} deep` : ''}. ${kept ? 'The rest was not' : 'None of it was'} confirmed on validation images.` : ''].join('');
    const rows = Object.entries(before || {}).map(([reader, a]) => {
      const b = after?.[reader] || a;
      return `<li>${esc(readerName(reader))}: ${kept
        ? `${count(a.right)} → ${count(b.right)} of ${count(a.n)} validation images right, recall ${pct(a.recall)} → ${pct(b.recall)}, FPR ${pct(a.fpr)} → ${pct(b.fpr)}`
        : `${count(a.right)} of ${count(a.n)} validation images right, recall ${pct(a.recall)}, FPR ${pct(a.fpr)}`}</li>`;
    }).join('');
    return `<div class="study-growth"><p>${kept ? `Kept ${plural(kept, word)} in ${plural(steps, 'iteration')}.` : `Kept no ${word} in ${plural(steps, 'iteration')}.`}${size}</p>
      ${words(step)}${!told && step.remarks?.[step.kind] ? `<p>${esc(step.remarks[step.kind])}</p>` : ''}
      ${rows ? `<ul>${rows}</ul>` : ''}${alike ? `<p>Similar labeled digits alone, without what was learned, got ${count(alike)} of them right.</p>` : ''}</div>`;
  }

  const rate = (value, range) => `${pct(value)}${range ? `<small>${range.map((end) => pct(end).slice(0, -1)).join('–')}</small>` : ''}`;

  const RATES = {
    Generative_AI: 'Recall: how many of the AI images the reader caught. FPR, the false positive rate: how many real photos it wrongly called AI.',
    MNIST_Digits: 'Recall: how often a digit was read as what it is. FPR, the false positive rate: how often it was seen where another digit stood. Both are averages over the ten digits.',
    other: 'Recall: how many of the images to flag were flagged. FPR, the false positive rate: how many others were flagged by mistake.'
  };
  // One table per dataset and image set, `here` first. The final images, read once, come before the rest.
  // Of two final tests each has its own table, named after its step.
  function tables(results, here, steps = []) {
    // Two steps that read the same images share one table. What the later one took over stands there once.
    const testOf = (r) => (steps[r.step] ? steps.findIndex((s) => s === steps[r.step] || alike(s, steps[r.step])) : r.step ?? '');
    const isFinal = (r) => r.images === 'final';
    results = results.filter((r) => !isFinal(r) || !results.some((o) => isFinal(o) && o.step > r.step && testOf(o) === testOf(r) && ['policy', 'reader', 'reading'].every((key) => o[key] === r[key])));
    const setOf = (r) => [r.area, r.images || 'validation', isFinal(r) ? testOf(r) : ''].join('|');
    const sets = [...new Set(results.map(setOf))].map((key) => key.split('|'))
      .sort(([a, x], [b, y]) => (b === here) - (a === here) || (y === 'final') - (x === 'final'));
    return sets.map(([area, images, at]) => {
      const mine = results.filter((r) => setOf(r) === [area, images, at].join('|'));
      const test = sets.filter(([where, kind]) => where === area && kind === images).length > 1 && steps[at]?.title;
      // A policy that nobody has read yet has no score. Nor has a reading that broke off: the images it
      // was never sent would count as wrong.
      const partly = (r) => r.unanswered * 10 >= r.n && r.unanswered < r.n && ['stopped', 'running', 'failed'].includes(steps[r.step]?.status);
      const found = mine.filter((r) => !(r.unanswered >= r.n) && !partly(r)), begun = mine.filter(partly), some = [...found, ...begun];
      const unread = [...new Set(mine.map((r) => r.policy))].filter((name) => !some.some((r) => r.policy === name));
      // Nor has a model that answered nothing. Its rows would look like a score of 0.
      const silent = [...new Set(mine.map((r) => r.reader))].filter((reader) => !some.some((r) => r.reader === reader));
      // The best model that a test asks for can have no row at all. One that a later study asked has its answers there.
      const best = images === 'final' && !steps[at]?.final?.best_start_later && steps[at]?.final?.best_start;
      if (best && !mine.some((r) => r.reader === best)) silent.push(best);
      const broken = begun.map((r) => `<p>No score, because the reading has not reached the end: ${esc(readerName(r.reader))}, ${esc(CONTROLS[r.policy] || r.policy)}. It answered ${count(r.n - r.unanswered)} of ${count(r.n)} images, ${count(r.right)} of them right.</p>`).join('');
      if (!found.length) return broken && `<div class="study-table">${broken}</div>`;
      const policies = [...new Set(found.map((r) => r.policy))];
      const several = policies.length > 1;
      const ranged = found.some((r) => r.fpr_range);
      // With several policies each reader heads its own rows. The same question asked again sits
      // under its first answers.
      const name = (r) => esc(several ? capital(CONTROLS[r.policy] || r.policy) : readerName(r.reader));
      const notes = (r) => [r.readings > 1 ? `average of ${count(r.readings)} readings` : Number.isInteger(r.changed) && `${plural(r.changed, 'answer')} changed`,
        r.unanswered && (r.reader === 'panel' ? plural(r.unanswered, 'tie') : `${count(r.unanswered)} not answered`)].filter(Boolean).join(', ');
      const row = (r) => `<tr${r.reading > 1 ? ' class="is-again"' : ''}><th scope="row">${r.reading > 1 ? `<span class="ui-sr">${name(r)}, </span>Asked again` : name(r)}${
        notes(r) ? `<small>${notes(r)}</small>` : ''}</th><td>${esc(r.right)}</td><td>${rate(r.recall, r.recall_range)}</td><td>${rate(r.fpr, r.fpr_range)}</td></tr>`;
      const readers = [...new Set(found.map((r) => r.reader))].sort((a, b) => (b === 'panel') - (a === 'panel'));
      const body = readers.map((reader) => `<tbody>${several ? `<tr class="is-reader"><th scope="rowgroup" colspan="4">${esc(readerName(reader))}</th></tr>` : ''}${
        found.filter((r) => r.reader === reader).sort((x, y) => policies.indexOf(x.policy) - policies.indexOf(y.policy) || x.reading - y.reading).map(row).join('')}</tbody>`).join('');
      return `<div class="study-table"><table><caption>${esc(areaName(area))} · ${count(found[0].n)} ${esc(images)} images${test ? `: ${esc(test)}` : ''}</caption>
        <thead><tr><th scope="col">${several ? 'Reader and policy' : 'Reader'}</th><th scope="col">Right</th><th scope="col">Recall</th><th scope="col">FPR</th></tr></thead>
        ${body}</table><p>${RATES[area] || RATES.other}</p>${ranged ? '<p>Below each rate stands its 95% range in percent: where the true rate probably lies, given this many images.</p>' : ''}${
        found.some((r) => r.unanswered) ? '<p>A tie or a missing answer is never counted as right.</p>' : ''}${broken}${
        unread.length ? `<p>Not read on these images: ${unread.map(esc).join(', ')}.</p>` : ''}${
        silent.length ? `<p>Has not read these images: ${silent.map((reader) => esc(readerName(reader))).join(', ')}.</p>` : ''}</div>`;
    }).join('');
  }

  window.rushStudyVerdicts = { final, growth, words, tables, looks, method, waysSoFar, winners, gains, trades, doubts, duel, ahead, best, unfinished, tested, nothingToTest, joined, beside, besideHtml, carried, armName, word: (verdict) => WORDS[verdict]?.[0].toLowerCase() };
})();

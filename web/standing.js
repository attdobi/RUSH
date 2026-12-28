// Where the experiments stand, read from the studies on record (GET /api/studies, see studies.js):
// what the simple question gets right and whether a learned graph or tree has beaten it. The Overview
// shows both datasets, Findings the one that is open. Both change with every final reading. Without a
// server they stay empty.
(() => {
  'use strict';
  const demo = window.rushActiveDemo?.();
  if (!demo || !['genai', 'mnist'].includes(demo.id) || !window.rushStudies) return;
  const here = demo.policyGraph.area;
  const { esc, count, day, pct, area: areaName, readerName, simpleQuestion, soFar, learners, toBeat, refill, agreed, oneMethod, aside, METHOD, labelers, keepHeights } = window.rushStudyFormat;
  const noun = here === 'Generative_AI' ? 'images' : 'digits';

  // The newest study that read validation images with the simple question alone. A growth study can
  // begin with such a reading, which counts as soon as its own steps are done.
  function baseline(data, area) {
    const { records = [] } = data;
    for (const record of records) {
      const rows = (record.results || []).filter((r) => r.area === area && r.policy === 'simple question' && (r.images || 'validation') === 'validation');
      const panel = rows.find((r) => r.reader === 'panel' && r.reading === 1);
      const own = record.steps.filter((s) => s.area === area && (s.group || '') === (panel?.group || ''));
      if (panel && (record.status === 'completed' || (own.length && own.every((s) => s.status === 'completed')))) {
        const same = rows.filter((r) => (r.group || '') === (panel.group || ''));
        const numbers = toBeat(learners(data, area), same);
        if (numbers.length) return { record, rows: same, panel, numbers };
      }
    }
    return null;
  }
  // The studies with a final reading of this dataset, newest first. One that still runs shows the
  // readings it has.
  const growth = (records, area) => records.map((record) => {
    const tests = window.rushStudyVerdicts.joined(record.steps), beside = window.rushStudyVerdicts.beside(tests), tested = tests.filter((s) => s.area === area && s.final);
    return { record, steps: tested.filter((s) => !beside.includes(s)), beside: tested.filter((s) => beside.includes(s)) };
  }).filter(({ steps }) => steps.length);
  // Each study's newest reading. An area has one study for each model that learns there.
  const newest = (grown) => grown.filter((one, at) => grown.findIndex((other) => other.record.study === one.record.study) === at);
  // The study that grows something from this dataset's simple question right now, and the steps it is at.
  function growing({ records = [], studies = [] }, area) {
    const record = records.find((r) => r.status === 'running' && r.steps.some((s) => s.area === area && (s.kind === 'tree' || s.growth || s.progress?.of)));
    return record && { record, learner: record.learner, steps: record.steps.filter((s) => s.area === area && s.status === 'running') };
  }
  // A tree can start from the answers of a graph that an earlier study grew.
  const startOf = (record) => (record.steps.some((s) => s.policy) ? 'the answers of a learned graph' : 'this question');
  const nowHtml = ({ record, steps, learner }) => steps.map((s) => (s.progress ? `${learner ? `${esc(readerName(learner))} is growing a ${s.kind}` : `A ${s.kind} is growing`} from ${startOf(record)} now: ${soFar(s)}.` : `Running now: ${esc(s.title)}.`)).join(' ');
  // How many images the judges got at once can matter more than any rule. This says it when the same
  // model began two studies differently, each with the simple question alone.
  function togetherHtml(records, area) {
    const starts = records.flatMap((r) => {
      // A study that starts from an earlier graph began with its rules, too.
      const v = r.per_request && !r.steps.some((s) => s.policy) && r.steps.map((s) => s.area === area && s.growth?.before?.[r.learner]).find(Boolean);
      return v ? [{ ...v, reader: r.learner, at_once: r.per_request }] : [];
    });
    const [single, more] = starts.filter((s) => s.at_once === 1).map((s) => [s, starts.find((o) => o.at_once > 1 && o.reader === s.reader)]).find(([, o]) => o) || [];
    if (!more) return '';
    const share = ({ right, n }) => `<b>${pct(right / n)}</b> (${count(right)} of ${count(n)})`;
    return `<p>Asked about one image at a time, ${esc(readerName(single.reader))} gets ${share(single)} of the validation images right with the question alone. With ${count(more.at_once)} at a time it was ${share(more)}.</p>`;
  }
  const alone = (record) => (record.per_request === 1 ? ', one image per request' : '');
  const partly = (record) => (record.status === 'completed' ? '' : `, ${record.status === 'running' ? 'still running' : window.rushStudyVerdicts.tested(record) ? 'not read by every model' : 'stopped early'}`);
  // The learned policies that `pick` names, and what they `did`. A study with several hidden rules
  // says on how many of them.
  function learned(steps, pick, did) {
    const named = steps.map((s) => pick(s).map((arm) => window.rushStudyVerdicts.armName(s, arm))), arms = [...new Set(named.flat())];
    if (!arms.length) return '';
    if (steps.length === 1) return `A learned ${arms.join(', a learned ').replace(/, (?=[^,]*$)/, ' and ')} ${did}`;
    return `A learned ${arms.map((arm, at) => `${arm}${at ? '' : ` ${did}`} on ${named.filter((n) => n.includes(arm)).length} of ${steps.length} rules`).join(', a learned ')}`;
  }
  const beaten = (steps, it) => learned(steps, window.rushStudyVerdicts.winners, `beat ${it}`);
  const gained = (steps, it) => learned(steps, window.rushStudyVerdicts.gains, `did better than ${it}`);
  const traded = (steps) => learned(steps, window.rushStudyVerdicts.trades, 'got more right');
  // A change that learned nothing, such as a tuned cutoff, may explain every win.
  const doubted = (steps) => steps.every((s) => window.rushStudyVerdicts.winners(s).every((arm) => window.rushStudyVerdicts.doubts(s, arm).length));
  // What takes the edge off a win: a better model that learned nothing, or a simpler change.
  function but(steps) {
    const ahead = steps.flatMap((s) => window.rushStudyVerdicts.winners(s).map((arm) => window.rushStudyVerdicts.ahead(s, arm)));
    return ahead.length && ahead.every(Boolean) ? `, but ${readerName(ahead[0])} is still ahead without any learning` : doubted(steps) ? ', but a simpler change may explain it' : '';
  }

  // Whether the graph beat the tree of the same test, or the other way round.
  const beat = (steps) => { const won = steps.length === 1 && window.rushStudyVerdicts.duel(steps[0]); return won && window.rushStudyVerdicts.winners(steps[0]).includes(won.ahead) ? `, and the ${won.ahead} beat the ${won.behind}` : ''; };
  const rival = ({ arm, kind, step }) => { const won = window.rushStudyVerdicts.duel(step); return kind === 'proven' && won?.ahead === arm ? ` and beat the learned ${won.behind}, which got ${count(won.other)}` : ''; };

  // The numbers to beat in one sentence.
  function scoresLine({ numbers: [{ row: first }, ...more] }) {
    return `With the simple question alone, ${esc(readerName(first.reader))} gets <b>${count(first.right)} of ${count(first.n)}</b> new ${noun} right${
      more.map(({ row, best }) => (best ? ` and ${esc(readerName(row.reader))}, the best model, <b>${count(row.right)}</b>` : `, ${esc(readerName(row.reader))} <b>${count(row.right)}</b>`)).join('')}.`;
  }

  const BOTH_ARMS = 'graph and tree together';
  // Every study tests what it learned once, on fresh images. Of several, all count.
  function outcome(tests, find, pick, did) {
    const good = tests.filter(({ steps }) => find(steps, 'the simple question'));
    if (!good.length) return '';
    if (tests.length === 1) return `${find(good[0].steps, 'the simple question')} in the newest test`;
    const several = { graph: 'graphs', tree: 'trees', [BOTH_ARMS]: 'graphs with a tree below them' };
    const kindOf = (s, arm) => (window.rushStudyVerdicts.armName(s, arm) === arm ? arm.split(' ')[0] : BOTH_ARMS);
    const kinds = [...new Set(good.flatMap(({ steps }) => steps.flatMap((s) => pick(s).map((arm) => kindOf(s, arm)))))];
    const named = kinds.length > 1 ? `Learned ${kinds.map((kind) => several[kind] || kind).join(', ').replace(/, (?=[^,]*$)/, ' and ')}` : `A learned ${kinds[0]}`;
    return `${named} ${did} in ${good.length === 1 ? 'one' : count(good.length)} of ${count(tests.length)} final tests`;
  }
  const finished = (tests) => tests.map((one) => ({ ...one, steps: one.steps.filter((s) => !window.rushStudyVerdicts.unfinished(s)) })).filter(({ steps }) => steps.length);
  function lineHtml(base, tests, now) {
    if (!base && !tests.length) return '';
    const open = tests.length;
    tests = finished(tests);
    const { winners, gains, trades } = window.rushStudyVerdicts, it = 'the simple question';
    const [won, gain, trade] = [[beaten, winners, `beat ${it}`], [gained, gains, `did better than ${it}`], [traded, trades, 'got more right']].map((how) => outcome(tests, ...how));
    return `${base ? `${scoresLine(base)} ` : ''}${
      won ? `${won}${esc(but(tests.filter(({ steps }) => beaten(steps, it)).flatMap(({ steps }) => steps)))}.` : gain ? `${gain}, but that is not proven.` : trade ? `${trade}, but with more false alarms.` : tests.length ? `No learned rule has beaten ${it} yet.` : now ? nowHtml(now) : open ? 'No final test of a learned rule is finished yet.' : 'No graph or tree has been grown from this question yet.'}`;
  }

  // The policies of a final reading and the growth step behind each: the same rule, the same method. It
  // can also read what an earlier study grew, and then names that run.
  const armsOf = ({ final }) => (final.policies?.length ? final.policies.map(({ name }) => name) : ['graph', 'tree']);
  const grownBy = (record, final, arm) => record.steps.find((s) => s.kind === arm && s.area === final.area && s.group === final.group);
  function grownBefore(records, { final }, arm) {
    const run = final.policies?.find(({ name }) => name === arm)?.record;
    return run && records.flatMap((r) => r.steps).find((s) => s.records?.some(({ id }) => id === run));
  }

  // The two experiments side by side: the question each starts from, what it gets right today and what
  // was learned from it since. The Overview opens with these.
  const BOTH = ['MNIST_Digits', 'Generative_AI'];
  function experimentHtml(area, data, question, every) {
    const base = baseline(data, area), grown = newest(growth(data.records, area)), now = growing(data, area);
    // One sentence for each model that learned here, with the best of its final tests.
    const done = finished(grown), tests = done.flatMap(({ steps }) => steps), models = [...new Set(tests.map((s) => s.final.primary_reader))];
    const said = models.map((reader) => {
      const steps = tests.filter((s) => s.final.primary_reader === reader), top = best(steps);
      // Two models may have read other images, so each result then names its study.
      const study = top && models.length > 1 ? `In “${esc(done.find((one) => one.steps.includes(top.step)).record.title)}”, a` : 'A';
      return top ? `${study} learned ${esc(window.rushStudyVerdicts.armName(top.step, top.arm))} took ${esc(readerName(top.reader))} from ${count(top.v.right_before)} to <b>${count(top.v.right_after)} of ${count(top.v.n)}</b> right${rival(top)}${
      { unproven: ', which is not proven', trade: ', but with more false alarms' }[top.kind] ?? esc(but([top.step]))}.${steps.length > 1 ? ` That is the best of ${count(steps.length)} final tests.` : ''}${rival(top) ? ` ${window.rushStudyVerdicts.duel(top.step).unlike}`.trimEnd() : ''}`
        : `No learned graph or tree has beaten the simple question yet${models.length > 1 ? ` with ${esc(readerName(reader))}` : ''}${steps.length > 1 ? `, in ${count(steps.length)} final tests` : ''}.`;
    });
    if (!tests.length && !now) said.push(grown.length ? 'No final test of a learned graph or tree is finished yet.' : 'No graph or tree has been grown from this question yet.');
    return `<article class="standing-experiment"><h3>${esc(areaName(area))}</h3>
      ${question ? `<p>The judges get one question:</p><blockquote>${esc(question)}</blockquote>` : ''}
      ${base ? scoreHtml(base) : ''}${togetherHtml(data.records, area)}
      ${said.map((text) => `<p>${text}</p>`).join('')}${now ? `<p>${nowHtml(now)}</p>` : ''}${methodLines(every, area)}
      <p><a href="?${window.rushAreaQuery(area)}#lab">Open in Prompt lab <span aria-hidden="true">→</span></a></p></article>`;
  }
  function scoreHtml({ numbers, record }) {
    return `<div class="standing-scores">${numbers.map(({ row, role }) => `<p class="standing-score"><b>${count(row.right)}</b> of ${count(row.n)} right<small>${esc(readerName(row.reader))}, ${role}</small></p>`).join('')}</div>
      <p class="standing-asked">With this question alone${record.per_request > 1 ? ` and ${count(record.per_request)} images per request` : ''}, ${esc(day(record.started_at))}.</p>`;
  }
  // The largest gain over the simple question in these final readings. One that is proven comes first.
  function best(steps) {
    const share = ({ v }) => (v.right_after - v.right_before) / v.n, order = ['proven', 'unproven', 'trade'];
    return steps.map((step) => { const top = window.rushStudyVerdicts.best(step); return top && { ...top, step }; }).filter(Boolean).sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind) || share(b) - share(a))[0];
  }

  const learnedHtml = (step, record, records) => armsOf(step).map((arm) => [arm, grownBy(record, step, arm), grownBefore(records, step, arm)]).filter(([, own, before]) => (own || before) && window.rushStudyVerdicts.words(own || before))
    .map(([arm, own, before]) => `<div class="standing-words"><b>What the ${esc(arm)} learned${own ? '' : ' in an earlier experiment'}</b>${window.rushStudyVerdicts.words(own || before)}</div>`).join('');
  function growthHtml({ record, steps, beside }, records) {
    const [won, gain, trade] = [beaten, gained, traded].map((find) => find(steps, 'the simple question'));
    // A study with several rules has no single outcome, so its question stands above them.
    const title = steps.some((s) => s.group) ? record.title : oneMethod(record) ? window.rushStudyVerdicts.method(steps[0]) : steps.every(window.rushStudyVerdicts.unfinished) ? `${record.title}, final test not finished` : won ? `${won}${beat(steps)}${but(steps)}` : gain ? `${gain}, not proven`
      : trade ? `${trade}, but with more false alarms` : 'No learned rule beat the simple question';
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(record.started_at))}${partly(record)}${alone(record)}${aside(record) ? `, labeled by ${esc(labelers([record]))}` : ''}</div>
        <h2>${esc(title)}</h2></header>
      ${steps.map((s) => `${s.group ? `<h3>${esc(s.group)}</h3>` : ''}${learnedHtml(s, record, records)}${window.rushStudyVerdicts.final(s, record.results)}`).join('')}${beside.map((s) => window.rushStudyVerdicts.besideHtml(s, record.results)).join('')}
      <p><a href="#agreedStudies">Every step, answer and cost <span aria-hidden="true">→</span></a></p>`;
  }

  // Models that did not learn, reading a policy that an earlier study grew.
  const carriedHtml = ({ record, steps }) => `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(record.started_at))}${partly(record)}</div>
        <h2>${esc(record.title)}</h2></header>
      <p>These models took no part in the learning, so this counts neither for nor against it.</p>
      ${steps.map((s) => window.rushStudyVerdicts.carried(s, record.results)).join('')}
      <p><a href="#agreedStudies">Every step, answer and cost <span aria-hidden="true">→</span></a></p>`;

  // What a study grew before it was stopped. It has no final test, and never will.
  const why = ({ steps }) => (new Set(steps.map((s) => s.kind)).size > 1 ? 'Nothing grew' : `The ${steps[0].kind} did not grow`);
  function stoppedHtml({ record, steps }) {
    return `<details class="results-folder"><summary data-keep="${esc(record.study_id)}">${window.rushStudyVerdicts.nothingToTest(record) ? `${why({ steps })}, so there was no final test` : 'Stopped before a final test'}, ${esc(day(record.started_at))}: ${esc(record.title)}</summary><article>
      ${steps.map((s) => `<h3>The ${s.kind}</h3>${window.rushStudyVerdicts.growth(s)}`).join('')}
      <p><a href="#agreedStudies">Every step, answer and cost <span aria-hidden="true">→</span></a></p></article></details>`;
  }

  function growingHtml(now) {
    const [step] = now.steps.filter((s) => s.progress);
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(now.record.started_at))}, running${alone(now.record)}</div>
        <h2>${step ? `A ${step.kind} is growing now` : 'A study is running now'}</h2></header>
      ${now.steps.map((s) => `<p>${esc(s.title)}${s.progress ? `: ${soFar(s)}` : ''}.</p>${window.rushStudyVerdicts.words(s)}`).join('')}
      ${now.record.steps.filter((s) => s.area === here && s.growth).map((s) => `<h3>The ${s.kind} is finished</h3>${window.rushStudyVerdicts.growth(s)}`).join('')}
      <p><a href="?${window.rushAreaQuery(here)}&amp;now=1#${now.record.steps.some((s) => s.area === here && s.kind === 'graph') ? 'lab' : 'policy-tree'}">See it in Prompt lab <span aria-hidden="true">→</span></a></p>`;
  }

  function baselineHtml({ record, rows, panel, numbers }) {
    const got = (r) => {
      const again = rows.find((other) => other.reader === r.reader && other.reading === 2);
      return `${count(r.right)}${again ? ` (${count(again.right)} when asked again)` : ''}`;
    };
    const right = numbers.map(({ row }) => count(row.right));
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(record.started_at))}</div>
        <h2>The ${right.length > 1 ? `numbers to beat are ${right.slice(0, -1).join(', ')} and ${right.at(-1)}` : `number to beat is ${right[0]}`} of ${count(panel.n)}</h2></header>
      <p>That is how many new ${noun} the models got right with the simple question alone.</p>
      <ul>${numbers.map(({ row, role, best }) => `<li><b>${esc(readerName(row.reader))}</b>, ${role}, got ${got(row)}. ${
        best ? 'Learning is only worth it if it does better than that.' : 'What it learns has to beat that first.'}</li>`).join('')}
        <li><b>All judges together</b>, by majority, got ${got(panel)}.</li></ul>
      ${window.rushStudyVerdicts.tables(rows, here)}
      <p><a href="#agreedStudies">Every answer and what it cost <span aria-hidden="true">→</span></a></p>`;
  }

  // Since December 28 every model takes one frozen method. What a graph or a tree learned counts there only beyond
  // similar labeled digits alone, so these studies have a place of their own, with one part for each model.
  const inMethod = (records, area) => records.filter((r) => oneMethod(r) && r.steps.some((s) => s.area === area));
  const modelsOf = (records) => [...new Set(records.map((r) => r.learner))].map((learner) => records.filter((r) => r.learner === learner));
  // Where one model stands: its newest final reading, its newest second looks, and the study that is on its way to a
  // final reading. One that stopped on the way counts only until there is a final reading.
  function stands(records, area) {
    const [top] = growth(records, area), begun = records.find((r) => r.steps.some((s) => s.area === area && ['graph', 'tree'].includes(s.kind) && s.status !== 'waiting'));
    return { top, seen: records.find((r) => r.looks), way: begun && !begun.steps.some((s) => s.final) && (begun.status === 'running' || !top) ? begun : null };
  }
  function saysHtml({ way, top }, learner) {
    const name = readerName(learner), at = way?.steps.find((s) => s.status === 'running');
    return esc(!way ? (top ? window.rushStudyVerdicts.method(top.steps[0]) : `With ${name} no graph or tree has grown yet`)
      : way.status !== 'running' ? `With ${name} the growth stopped before its final test` : at?.kind === 'final' ? `With ${name} the final test is running now` : `${name} is growing ${at ? `a ${at.kind}` : 'from its mistakes'} now`);
  }
  const methodLines = (every, area) => modelsOf(inMethod(every, area)).map((records) => `<p><b>${METHOD}:</b> ${saysHtml(stands(records, area), records[0].learner)}. <a href="?${window.rushAreaQuery(area)}#findings">See how <span aria-hidden="true">→</span></a></p>`).join('');
  function modelHtml(records, every) {
    const { way, top, seen } = stands(records, here), { learner } = records[0], shown = way || top?.record, first = shown || seen, steps = '<p><a href="#agreedStudies">Every step, answer and cost <span aria-hidden="true">→</span></a></p>';
    const { waysSoFar, looks, tables, words, final } = window.rushStudyVerdicts;
    const main = way || !top ? `${seen ? waysSoFar(seen, way) : ''}${way ? way.steps.filter((s) => s.area === here && words(s)).map((s) => `<div class="standing-words"><b>What the ${s.kind} learned${s.status === 'running' ? ' so far' : ''}</b>${words(s)}</div>`).join('') : ''}`
      : top.steps.map((s) => `${final(s, top.record.results)}${learnedHtml(s, top.record, every)}`).join('');
    // What led up to it waits behind its title: the first reading of the simple question, the second looks, an earlier try.
    const before = records.filter((r) => r !== shown).map((r) => {
      const [tested] = growth([r], here), grew = r.steps.filter((s) => s.area === here && s.growth?.steps);
      return !tested && grew.length ? stoppedHtml({ record: r, steps: grew }) : `<details class="results-folder"><summary data-keep="${esc(r.study_id)}">${r.status === 'running' ? 'Running now' : 'Before that'}, ${esc(day(r.started_at))}: ${esc(r.title)}</summary><article>${
        tested ? growthHtml(tested, every) : `${looks(r) || tables((r.results || []).filter((row) => row.area === here), here, r.steps)}${steps}`}</article></details>`;
    }).join('');
    return `<article><header class="sr-head"><div class="sr-meta">${esc(areaName(here))}${first ? ` · ${esc(day(first.started_at))}${partly(first)}${alone(first)}` : ''}</div><h3>${saysHtml({ way, top }, learner)}</h3></header>${main}${steps}</article>${before}`;
  }
  function methodHtml(every) {
    const mine = inMethod(every, here);
    return mine.length ? `<section class="standing-method"><h2>${METHOD}</h2>
      <p>Each model gets the same simple question, the same digits and the same steps. Where its answer is in doubt, it looks again beside six similar labeled digits. A graph and a tree start empty and grow from the mistakes that are left. They count only for what they add to the similar digits alone.</p>
      ${modelsOf(mine).map((records) => modelHtml(records, every)).join('')}</section>` : '';
  }

  const EARLIER = `<header class="standing-earlier"><h2>The earlier experiment</h2>
      <p>These studies began before December 28. Their graphs and trees grew in other ways and were held against the simple question, not against similar labeled digits. So their numbers do not compare with the ones above.</p></header>`;

  const asked = window.rushSideTest ? [] : BOTH.map(simpleQuestion);
  // Studies in which a larger model labels. They answer another question, so they wait below, by name.
  function asideHtml(records) {
    const outside = records.filter((r) => aside(r) && r.steps.some((s) => s.area === here)), grown = growth(outside, here);
    const said = (record) => grown.filter((one) => one.record === record).map((one) => growthHtml(one, records)).join('')
      || `<p>${esc(labelers([record]))} answered the simple question. No graph or tree was tested.</p><p><a href="#agreedStudies">Every step, answer and cost <span aria-hidden="true">→</span></a></p>`;
    return outside.length ? `<section class="standing-aside"><h2>Side tests, outside the agreed experiment</h2>
      <p>In these studies ${esc(labelers(outside))} labels in place of the cheap models. They do not count for the question whether a learned graph or tree beats the simple question.</p>
      ${outside.map((record) => `<details class="results-folder"><summary data-keep="${esc(record.study_id)}">Side test, ${esc(day(record.started_at))}: ${esc(record.title)}</summary><article>${said(record)}</article></details>`).join('')}</section>` : '';
  }

  async function show(found) {
    // The request also breaks off when the reader leaves the page. Nothing may move then: Back returns to that place.
    if (!found) await new Promise((resolve) => window.setTimeout(resolve, 1000));
    const every = found?.records || [], records = every.filter(agreed), data = found && { ...found, records, studies: (found.studies || []).filter(agreed) };
    const base = baseline(data || {}, here), grown = growth(records, here), now = growing(data || {}, here);
    // What comes in above the reader's place, or changes its height there, must not push that place away.
    const fill = (id, html) => {
      const el = document.getElementById(id);
      if (!el) return;
      const below = () => el.nextElementSibling?.getBoundingClientRect().top || 0, before = below();
      refill(el, html);
      el.hidden = !html;
      const pushed = below() - before;
      if (pushed && before < parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--topbar-h'))) window.scrollBy({ top: pushed, behavior: 'instant' });
    };
    const stopped = records.filter((r) => r.status === 'stopped').map((record) => ({ record, steps: record.steps.filter((s) => s.area === here && s.growth?.steps) }))
      .filter(({ record, steps }) => steps.length && !grown.some((one) => one.record === record));
    const last = newest(grown), older = grown.filter((one) => !last.includes(one));
    const carried = records.map((record) => ({ record, steps: record.steps.filter((s) => s.area === here && Object.keys(s.readers_final?.other_comparisons || {}).length) })).filter(({ steps }) => steps.length);
    const [first, ...rest] = last.map((one) => growthHtml(one, records));
    fill('introStanding', lineHtml(base, last, now));
    // Older studies wait behind their titles.
    const method = methodHtml(every), agreedHtml = [now && !now.record.steps.some((s) => s.final) && growingHtml(now), first, ...carried.map(carriedHtml), ...rest, base && baselineHtml(base)].filter(Boolean)
      .map((part) => `<article>${part}</article>`).join('') + older.map((one) => `<details class="results-folder">
        <summary data-keep="${esc(one.record.study_id)}">Earlier study, ${esc(day(one.record.started_at))}: ${esc(one.record.title)}</summary><article>${growthHtml(one, records)}</article></details>`).join('') + stopped.map(stoppedHtml).join('');
    fill('studyStanding', method + (method && agreedHtml ? EARLIER : '') + agreedHtml + asideHtml(every)
      || `<p>${data ? `No study has finished on ${esc(areaName(here))} yet.` : 'The studies could not be loaded. Reload the page to try again.'}</p>`);
    if (!records.length || window.rushSideTest) { fill('introExperiments', ''); return; }
    const questions = await Promise.all(asked);
    fill('introExperiments', `<h2 class="ui-kicker">Two experiments, each on its own</h2><div>${BOTH.map((area, at) => experimentHtml(area, data, questions[at], every)).join('')}</div>`);
  }
  // All of Findings comes in after the page has loaded, the studies and what stands below them. The side test is the
  // same dataset with a page of its own, so the heights go by area.
  const findings = document.getElementById('findings');
  if (findings) {
    const heights = keepHeights(`rush-findings-late-${here}`, ['findingsParts', 'studyStanding', 'otherWays', 'escalation'].map((id) => document.getElementById(id)));
    window.rushFindingsReturn = heights.returning;
    new ResizeObserver(() => { if (findings.querySelector('#studyStanding article')?.offsetHeight) heights.note(); }).observe(findings);
  }
  window.rushStudies.then(show);
  // While something runs, studies.js asks the server again and again.
  window.addEventListener('rush-studies-changed', ({ detail }) => { if (detail) show(detail); });
})();

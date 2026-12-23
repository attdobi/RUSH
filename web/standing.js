// Where the experiments stand, read from the studies on record (GET /api/studies, see studies.js):
// what the simple question gets right and whether a learned graph or tree has beaten it. The Overview
// shows both datasets, Findings the one that is open. Both change with every final reading. Without a
// server they stay empty.
(() => {
  'use strict';
  const demo = window.rushActiveDemo?.();
  if (!demo || !['genai', 'mnist'].includes(demo.id) || !window.rushStudies) return;
  const here = demo.policyGraph.area;
  const { esc, count, plural, day, area: areaName, readerName, simpleQuestion, soFar, refill } = window.rushStudyFormat;
  const noun = here === 'Generative_AI' ? 'images' : 'digits';

  // The newest study that read validation images with the simple question alone. A growth study can
  // begin with such a reading, which counts as soon as its own steps are done.
  function baseline(records, area) {
    for (const record of records) {
      const rows = (record.results || []).filter((r) => r.area === area && r.policy === 'simple question' && (r.images || 'validation') === 'validation');
      const panel = rows.find((r) => r.reader === 'panel' && r.reading === 1);
      const judges = new Set(rows.map((r) => r.reader).filter((id) => id !== 'panel' && !id.startsWith('decisions/'))).size;
      const own = record.steps.filter((s) => s.area === area && (s.group || '') === (panel?.group || ''));
      if (panel && (record.status === 'completed' || (own.length && own.every((s) => s.status === 'completed')))) return { record, rows, panel, judges };
    }
    return null;
  }
  // The studies with a final reading of this dataset, newest first. One that still runs shows the
  // readings it has.
  const growth = (records, area) => records.map((record) => ({ record, steps: record.steps.filter((s) => s.area === area && s.final) }))
    .filter(({ steps }) => steps.length);
  // The study that grows something from this dataset's simple question right now, and the steps it is at.
  function growing(records, area) {
    const record = records.find((r) => r.status === 'running' && r.steps.some((s) => s.area === area && s.kind === 'tree'));
    return record && { record, steps: record.steps.filter((s) => s.area === area && s.status === 'running') };
  }
  const nowHtml = ({ steps }) => steps.map((s) => (s.progress ? `A ${s.kind} is growing from it now: ${soFar(s)}.` : `Running now: ${esc(s.title)}.`)).join(' ');
  const partly = (record) => (record.status === 'completed' ? '' : `, ${record.status === 'running' ? 'still running' : 'stopped early'}`);
  // The learned policies that `pick` names, and what they `did`. A study with several hidden rules
  // says on how many of them.
  function learned(steps, pick, did) {
    const named = steps.map(pick), arms = [...new Set(named.flat())];
    if (!arms.length) return '';
    if (steps.length === 1) return `A learned ${arms.join(' and a learned ')} ${did}`;
    return `A learned ${arms.map((arm, at) => `${arm}${at ? '' : ` ${did}`} on ${named.filter((n) => n.includes(arm)).length} of ${steps.length} rules`).join(', a learned ')}`;
  }
  const beaten = (steps, it) => learned(steps, window.rushStudyVerdicts.winners, `beat ${it}`);
  const gained = (steps, it) => learned(steps, window.rushStudyVerdicts.gains, `did better than ${it}`);
  const traded = (steps) => learned(steps, window.rushStudyVerdicts.trades, 'got more right');
  // A change that learned nothing, such as a tuned cutoff, may explain every win.
  const doubted = (steps) => steps.every((s) => window.rushStudyVerdicts.winners(s).every((arm) => window.rushStudyVerdicts.doubts(s, arm).length));
  // What takes the edge off a win: a better model that learned nothing, or a simpler change.
  function but(steps) {
    const ahead = steps.length === 1 && window.rushStudyVerdicts.winners(steps[0]).map((arm) => window.rushStudyVerdicts.ahead(steps[0], arm));
    return ahead && ahead.every(Boolean) ? `, but ${readerName(ahead[0])} is still ahead without any learning` : doubted(steps) ? ', but a simpler change may explain it' : '';
  }

  function lineHtml(base, grown, now) {
    if (!base && !grown) return '';
    const it = base ? 'it' : 'the simple question';
    const [won, gain, trade] = [beaten, gained, traded].map((find) => find(grown?.steps || [], it));
    return `${base ? `The simple question gets <b>${count(base.panel.right)} of ${count(base.panel.n)}</b> new ${noun} right. ` : ''}${
      won ? `${won} in the newest test${esc(but(grown.steps))}.` : gain ? `${gain} in the newest test, but that is not proven.` : trade ? `${trade} in the newest test, but with more false alarms.` : grown ? `No learned rule has beaten ${it} yet.` : now ? nowHtml(now) : 'No graph or tree has been grown from it yet.'}`;
  }

  // The growth step behind a final reading: the same rule, the same method.
  const grownBy = (record, final, arm) => record.steps.find((s) => s.kind === arm && s.area === final.area && s.group === final.group);

  // The two experiments side by side: the question each starts from, what it gets right today and what
  // was learned from it since. The Overview opens with these.
  const BOTH = ['MNIST_Digits', 'Generative_AI'];
  function experimentHtml(area, records, question) {
    const base = baseline(records, area), [grown] = growth(records, area), now = growing(records, area);
    const top = grown && best(grown.steps);
    const said = top ? `A learned ${esc(top.arm)} took ${esc(readerName(top.reader))} from ${count(top.v.right_before)} to <b>${count(top.v.right_after)} of ${count(top.v.n)}</b> right${
      { unproven: ', which is not proven', trade: ', but with more false alarms' }[top.kind] ?? esc(but(grown.steps))}.`
      : grown ? 'No learned graph or tree has beaten it yet.' : now ? '' : 'No graph or tree has been grown from it yet.';
    return `<article class="standing-experiment"><h3>${esc(areaName(area))}</h3>
      ${question ? `<p>The judges get one question:</p><blockquote>${esc(question)}</blockquote>` : ''}
      ${base ? `<p class="standing-score"><b>${count(base.panel.right)}</b> of ${count(base.panel.n)} right<small>${plural(base.judges, 'judge')} by majority, ${esc(day(base.record.started_at))}</small></p>` : ''}
      ${said ? `<p>${said}</p>` : ''}${now ? `<p>${nowHtml(now)}</p>` : ''}
      <p><a href="?${window.rushAreaQuery(area)}#lab">Open in Prompt lab <span aria-hidden="true">→</span></a></p></article>`;
  }
  // The largest gain over the simple question in these final readings.
  function best(steps) {
    const share = ({ v }) => (v.right_after - v.right_before) / v.n;
    return steps.map((s) => window.rushStudyVerdicts.best(s)).filter(Boolean).sort((a, b) => share(b) - share(a))[0];
  }

  function growthHtml({ record, steps }) {
    const [won, gain, trade] = [beaten, gained, traded].map((find) => find(steps, 'the simple question'));
    // A study with several rules has no single outcome, so its question stands above them.
    const title = steps.some((s) => s.group) ? record.title : won ? `${won}${but(steps)}` : gain ? `${gain}, not proven`
      : trade ? `${trade}, but with more false alarms` : 'No learned rule beat the simple question';
    const learnedHtml = (step) => ['graph', 'tree'].map((arm) => [arm, grownBy(record, step, arm)]).filter(([, s]) => s && window.rushStudyVerdicts.words(s))
      .map(([arm, s]) => `<div class="standing-words"><b>What the ${arm} learned</b>${window.rushStudyVerdicts.words(s)}</div>`).join('');
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(record.started_at))}${partly(record)}</div>
        <h2>${esc(title)}</h2></header>
      ${steps.map((s) => `${s.group ? `<h3>${esc(s.group)}</h3>` : ''}${learnedHtml(s)}${window.rushStudyVerdicts.final(s)}`).join('')}
      <p><a href="#agreedStudies">Every step, answer and cost <span aria-hidden="true">→</span></a></p>`;
  }

  function growingHtml(now) {
    const [step] = now.steps.filter((s) => s.progress);
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(now.record.started_at))}, running</div>
        <h2>${step ? `A ${step.kind} is growing now` : 'A study is running now'}</h2></header>
      ${now.steps.map((s) => `<p>${esc(s.title)}${s.progress ? `: ${soFar(s)}` : ''}.</p>${window.rushStudyVerdicts.words(s)}`).join('')}
      ${now.record.steps.filter((s) => s.area === here && s.growth).map((s) => `<h3>The ${s.kind} is finished</h3>${window.rushStudyVerdicts.growth(s)}`).join('')}
      <p><a href="#lab">See it in Prompt lab <span aria-hidden="true">→</span></a></p>`;
  }

  function baselineHtml({ record, rows, panel }) {
    const [best] = rows.filter((r) => r.reader !== 'panel' && r.reading === 1).sort((a, b) => b.right - a.right);
    const again = rows.find((r) => r.reader === 'panel' && r.reading === 2);
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(record.started_at))}</div>
        <h2>The number to beat is ${count(panel.right)} of ${count(panel.n)}</h2></header>
      <p>That is how many new ${noun} the judges got right by majority, asked only the simple question.${
        again ? ` Asked again, they got ${count(again.right)}, and ${plural(again.changed, 'answer')} changed.` : ''}${
        best ? ` The best single reader was ${esc(readerName(best.reader))} with ${count(best.right)}.` : ''}</p>
      ${window.rushStudyVerdicts.tables(rows, here)}
      <p><a href="#agreedStudies">Every answer and what it cost <span aria-hidden="true">→</span></a></p>`;
  }

  const asked = window.rushSideTest ? [] : BOTH.map(simpleQuestion);
  async function show(data) {
    const records = data?.records || [];
    const base = baseline(records, here), grown = growth(records, here), now = growing(records, here);
    const fill = (id, html) => {
      const el = document.getElementById(id);
      if (el) { refill(el, html); el.hidden = !html; }
    };
    const [first, ...older] = grown;
    fill('introStanding', lineHtml(base, first, now));
    // Older studies wait behind their titles.
    fill('studyStanding', ([now && !now.record.steps.some((s) => s.final) && growingHtml(now), first && growthHtml(first), base && baselineHtml(base)].filter(Boolean)
      .map((part) => `<article>${part}</article>`).join('') + older.map((one) => `<details class="results-folder">
        <summary data-keep="${esc(one.record.study_id)}">Earlier study, ${esc(day(one.record.started_at))}: ${esc(one.record.title)}</summary><article>${growthHtml(one)}</article></details>`).join(''))
      || `<p>${data ? `No study has finished on ${esc(areaName(here))} yet.` : 'The studies could not be loaded. Reload the page to try again.'}</p>`);
    if (!records.length || window.rushSideTest) return;
    const questions = await Promise.all(asked);
    fill('introExperiments', `<h2 class="ui-kicker">Two experiments, each on its own</h2><div>${BOTH.map((area, at) => experimentHtml(area, records, questions[at])).join('')}</div>`);
  }
  window.rushStudies.then(show);
  // While something runs, studies.js asks the server again and again.
  window.addEventListener('rush-studies-changed', ({ detail }) => { if (detail) show(detail); });
})();

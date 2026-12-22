// Where the experiments stand, read from the studies on record (GET /api/studies, see studies.js):
// what the simple question gets right on this dataset, whether a learned graph or tree has beaten
// it, and the newest result of any dataset with the learned rule in its own words. Fills the Overview
// and the top of Findings, so both change with every final reading. Without a server they stay empty.
(() => {
  'use strict';
  const demo = window.rushActiveDemo?.();
  if (!demo || !['genai', 'mnist'].includes(demo.id) || !window.rushStudies) return;
  const here = demo.policyGraph.area;
  const { esc, count, plural, day, area: areaName, readerName } = window.rushStudyFormat;
  const nounOf = (area) => (area === 'Generative_AI' ? 'images' : 'digits');
  const noun = nounOf(here);

  // The newest study that read validation images with the simple question alone.
  function baseline(records) {
    for (const record of records) {
      const rows = (record.results || []).filter((r) => r.area === here && r.policy === 'simple question' && (r.images || 'validation') === 'validation');
      const panel = rows.find((r) => r.reader === 'panel' && r.reading === 1);
      if (panel) return { record, rows, panel };
    }
    return null;
  }
  // The studies with a final reading of this dataset, newest first. One that still runs shows the
  // readings it has.
  const growth = (records) => records.map((record) => ({ record, steps: record.steps.filter((s) => s.area === here && s.final) }))
    .filter(({ steps }) => steps.length);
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
  // A change that learned nothing, such as a tuned cutoff, may explain every win.
  const doubted = (steps) => steps.every((s) => window.rushStudyVerdicts.winners(s).every((arm) => window.rushStudyVerdicts.doubts(s, arm).length));

  function lineHtml(base, grown) {
    if (!base && !grown) return '';
    const it = base ? 'it' : 'the simple question';
    const won = beaten(grown?.steps || [], it), gain = gained(grown?.steps || [], it);
    return `${base ? `The simple question gets <b>${count(base.panel.right)} of ${count(base.panel.n)}</b> new ${noun} right. ` : ''}${
      won ? `${won} in the newest test${doubted(grown.steps) ? ', but a simpler change may explain it' : ''}.` : gain ? `${gain} in the newest test, but that is not proven.` : `No learned rule has beaten ${it} yet.`}`;
  }

  // The growth step behind a final reading: the same rule, the same method.
  const grownBy = (record, final, arm) => record.steps.find((s) => s.kind === arm && s.area === final.area && s.group === final.group);

  // The newest study with a final reading, of any dataset, and its largest gain.
  function newest(record) {
    const steps = record.steps.filter((s) => s.final);
    const [top] = steps.map((step) => ({ step, best: window.rushStudyVerdicts.best(step) })).filter(({ best }) => best)
      .sort((a, b) => (b.best.v.right_after - b.best.v.right_before) / b.best.v.n - (a.best.v.right_after - a.best.v.right_before) / a.best.v.n);
    const { step, best } = top || { step: steps[0] };
    const edge = best && doubted([step]) ? ', but a simpler change may explain it' : best?.proven === false ? ', which is not proven' : '';
    return { record, step, arm: best?.arm, href: `?${window.rushAreaQuery(step.area)}#findings`,
      title: best ? `A learned ${best.arm} took <span class="standing-name">${esc(readerName(best.reader))}</span> from ${count(best.v.right_before)} to ${count(best.v.right_after)} of ${count(best.v.n)} ${nounOf(step.area)} right${edge}`
        : 'No learned graph or tree beat the simple question' };
  }
  const latestHtml = ({ step, title, href }) => `<span class="intro-latest">Newest result (${esc(areaName(step.area))}): <a href="${href}">${title} <span aria-hidden="true">→</span></a></span>`;
  // The same with the words behind the gain.
  function newestHtml({ record, step, arm, title, href }, asks) {
    const rule = arm && grownBy(record, step, arm);
    const words = rule ? window.rushStudyVerdicts.words(rule, 2) : '';
    return `<article class="standing-newest">
      <div class="sr-meta">Newest result · ${esc(day(record.started_at))}${partly(record)}</div>
      <h2>${title}</h2>
      <p>${esc(asks[record.study] || record.title)}</p>
      ${words ? `<div class="standing-words"><b>What it learned${step.group ? `, for ${esc(step.group.replace(/^Rule/, 'rule'))}` : ''}</b>${words}</div>` : ''}
      <p><a href="${href}">See the whole result <span aria-hidden="true">→</span></a></p></article>`;
  }

  function growthHtml({ record, steps }) {
    // A study with several rules has no single outcome, so its question stands above them.
    const title = steps.some((s) => s.group) ? record.title
      : beaten(steps, 'the simple question') ? `${beaten(steps, 'the simple question')}${doubted(steps) ? ', but a simpler change may explain it' : ''}` : (gained(steps, 'the simple question') ? `${gained(steps, 'the simple question')}, not proven` : 'No learned rule beat the simple question');
    const learnedHtml = (step) => ['graph', 'tree'].map((arm) => [arm, grownBy(record, step, arm)]).filter(([, s]) => s && window.rushStudyVerdicts.words(s))
      .map(([arm, s]) => `<div class="standing-words"><b>What the ${arm} learned</b>${window.rushStudyVerdicts.words(s)}</div>`).join('');
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(record.started_at))}${partly(record)}</div>
        <h2>${esc(title)}</h2></header>
      ${steps.map((s) => `${s.group ? `<h3>${esc(s.group)}</h3>` : ''}${learnedHtml(s)}${window.rushStudyVerdicts.final(s)}`).join('')}
      <p><a href="#agreedStudies">Every step, answer and cost <span aria-hidden="true">→</span></a></p>`;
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

  window.rushStudies.then((data) => {
    const records = data?.records || [];
    const base = baseline(records.filter((r) => r.status === 'completed')), grown = growth(records);
    const latest = records.find((r) => r.steps.some((s) => s.final)), found = latest && newest(latest);
    const card = found ? newestHtml(found, Object.fromEntries((data?.studies || []).map((s) => [s.id, s.asks]))) : '';
    const fill = (id, html) => {
      const el = document.getElementById(id);
      if (el) { el.innerHTML = html; el.hidden = !html; }
    };
    const [first, ...older] = grown;
    // On its own dataset the first line tells the newest result already, and Findings tells it in full.
    const elsewhere = found && first?.record !== latest;
    fill('introStanding', lineHtml(base, first) + (elsewhere ? latestHtml(found) : ''));
    fill('introNewest', card);
    // Older studies wait behind their titles.
    fill('studyStanding', (elsewhere ? card : '') + [first && growthHtml(first), base && baselineHtml(base)].filter(Boolean)
      .map((part) => `<article>${part}</article>`).join('') + older.map((one) => `<details class="results-folder">
        <summary>Earlier study, ${esc(day(one.record.started_at))}: ${esc(one.record.title)}</summary><article>${growthHtml(one)}</article></details>`).join(''));
  });
})();

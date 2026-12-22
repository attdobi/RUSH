// Where the experiments stand for this dataset, read from the finished studies on record
// (GET /api/studies, see studies.js): what the simple question gets right, and whether a learned
// graph or tree has beaten it. Fills one line on the Overview and the top of Findings, so both
// change when a study ends. Without a server they stay empty.
(() => {
  'use strict';
  const demo = window.rushActiveDemo?.();
  if (!demo || !['genai', 'mnist'].includes(demo.id) || !window.rushStudies) return;
  const here = demo.policyGraph.area;
  const { esc, count, plural, day, area: areaName, readerName } = window.rushStudyFormat;
  const noun = here === 'Generative_AI' ? 'images' : 'digits';

  // The newest study that read validation images with the simple question alone.
  function baseline(records) {
    for (const record of records) {
      const rows = (record.results || []).filter((r) => r.area === here && r.policy === 'simple question' && (r.images || 'validation') === 'validation');
      const panel = rows.find((r) => r.reader === 'panel' && r.reading === 1);
      if (panel) return { record, rows, panel };
    }
    return null;
  }
  // The newest study with a final reading of this dataset.
  function growth(records) {
    const of = (r) => r.steps.filter((s) => s.area === here && s.final);
    const record = records.find((r) => of(r).length);
    return record && { record, steps: of(record) };
  }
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

  // The newest final reading can belong to another dataset. It is named here, so it is not missed.
  function elsewhereHtml(records) {
    const record = records.find((r) => r.steps.some((s) => s.final));
    const areas = (record?.steps || []).filter((s) => s.final).map((s) => s.area);
    return !areas.length || areas.includes(here) ? ''
      : `<p class="standing-elsewhere">Newest study, ${esc(day(record.started_at))}: <a href="?${window.rushAreaQuery(areas[0])}#findings">${esc(record.title)} <span aria-hidden="true">→</span></a></p>`;
  }

  function growthHtml({ record, steps }) {
    // A study with several rules has no single outcome, so its question stands above them.
    const title = steps.some((s) => s.group) ? record.title
      : beaten(steps, 'the simple question') ? `${beaten(steps, 'the simple question')}${doubted(steps) ? ', but a simpler change may explain it' : ''}` : (gained(steps, 'the simple question') ? `${gained(steps, 'the simple question')}, not proven` : 'No learned rule beat the simple question');
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(here))} · ${esc(day(record.started_at))}</div>
        <h2>${esc(title)}</h2></header>
      ${steps.map((s) => `${s.group ? `<h3>${esc(s.group)}</h3>` : ''}${window.rushStudyVerdicts.final(s)}`).join('')}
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
    const done = (data?.records || []).filter((r) => r.status === 'completed');
    const base = baseline(done), grown = growth(done);
    const line = document.getElementById('introStanding'), top = document.getElementById('studyStanding');
    if (line) { line.innerHTML = lineHtml(base, grown); line.hidden = !line.innerHTML; }
    if (!top) return;
    top.innerHTML = elsewhereHtml(done) + [grown && growthHtml(grown), base && baselineHtml(base)].filter(Boolean)
      .map((part) => `<article>${part}</article>`).join('');
    top.hidden = !top.innerHTML;
  });
})();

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
  // The newest study with a final reading of this dataset, and what beat the simple question in it.
  function growth(records) {
    const of = (r) => r.steps.filter((s) => s.area === here && s.final);
    const record = records.find((r) => of(r).length);
    return record && { record, steps: of(record), won: [...new Set(of(record).flatMap(window.rushStudyVerdicts.winners))] };
  }
  const beaten = (won) => (won.length ? `A learned ${won.join(' and a learned ')} beat it in the newest test.` : 'No learned rule has beaten it yet.');

  function lineHtml(base, grown) {
    if (!base) return grown ? (grown.won.length ? `A learned ${grown.won.join(' and a learned ')} beat the simple question in the newest test.` : 'No learned rule has beaten the simple question yet.') : '';
    const { right, n } = base.panel;
    return `The simple question gets <b>${count(right)} of ${count(n)}</b> new ${noun} right. ${beaten(grown ? grown.won : [])}`;
  }

  // The newest final reading can belong to another dataset. It is named here, so it is not missed.
  function elsewhereHtml(records) {
    const record = records.find((r) => r.steps.some((s) => s.final));
    const areas = (record?.steps || []).filter((s) => s.final).map((s) => s.area);
    return !areas.length || areas.includes(here) ? ''
      : `<p class="standing-elsewhere">Newest study, ${esc(day(record.started_at))}: <a href="?${window.rushAreaQuery(areas[0])}#findings">${esc(record.title)} <span aria-hidden="true">→</span></a></p>`;
  }

  function growthHtml({ record, steps, won }) {
    // A study with several rules has no single outcome, so its question stands above them.
    const title = steps.some((s) => s.group) ? record.title
      : won.length ? `A learned ${won.join(' and a learned ')} beat the simple question` : 'No learned rule beat the simple question';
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

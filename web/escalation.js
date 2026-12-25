// Graduation & Escalation, the topic beside Learning: a stronger judge decides only where a cheap one is unsure. It was
// tested outside the studies (escalation.json). Findings shows it below them, under the address #escalation.
(() => {
  'use strict';
  const host = document.getElementById('escalation');
  const area = window.rushActiveDemo?.()?.policyGraph?.area;
  const src = document.currentScript?.src;
  if (!host || !area || !src || window.rushSideTest || window.rushArchive) return;
  const { esc, count, day, dollars, area: areaName } = window.rushStudyFormat;

  function html({ title, lead, idea }, test) {
    const most = (key) => Math.max(...test.ways.map((way) => way[key]));
    const bar = (value, top, text) => `<span class="es-bar" style="--share:${(value / top).toFixed(4)}"><i aria-hidden="true"></i><b>${text}</b></span>`;
    const row = ({ who, mistakes, cost_usd: usd, tested }) => `<tr${tested ? ' class="is-tested"' : ''}><th scope="row">${esc(who)}</th>
      <td data-name="Mistakes">${bar(mistakes, most('mistakes'), count(Math.round(mistakes)))}</td>
      <td data-name="Cost">${bar(usd, most('cost_usd'), dollars(usd))}</td></tr>`;
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(area))} · ${esc(day(`${test.read_on}T12:00`))}</div><h2>${esc(title)}</h2><p class="es-lead">${esc(lead)}</p></header>
      <p>${esc(idea)}</p>
      <h3>${esc(test.title)}</h3>
      <p>${esc(test.how)}</p>
      <table class="ow-table es-table"><thead><tr><th scope="col">Who decides</th><th scope="col">Mistakes in ${count(test.n)} ${esc(test.images)}</th><th scope="col">Cost of reading them</th></tr></thead>
        <tbody>${test.ways.map(row).join('')}</tbody></table>
      <ul>${test.points.map(([strong, more]) => `<li><b>${esc(strong)}</b> ${esc(more)}</li>`).join('')}</ul>
      <p class="results-report"><a class="ui-btn" href="${esc(test.report.url)}" target="_blank" rel="noopener noreferrer">${esc(test.report.title)} ↗</a><span>${esc(test.report.note)}</span></p>`;
  }

  // Each row's bars grow when the reader first sees them.
  function grow() {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const seen = new IntersectionObserver((rows) => rows.filter((row) => row.isIntersecting).forEach(({ target }) => {
      target.classList.remove('is-waiting');
      seen.unobserve(target);
    }), { threshold: .5 });
    host.querySelectorAll('tbody tr').forEach((row) => { row.classList.add('is-waiting'); seen.observe(row); });
  }

  // Under its address the part keeps its place while the studies come in above it, until the reader moves the page.
  let kept = false;
  const stay = () => { if (kept) host.scrollIntoView({ block: 'start', behavior: 'instant' }); };
  const jump = () => { kept = window.location.hash === '#escalation'; stay(); };
  for (const sign of ['wheel', 'touchstart', 'pointerdown', 'keydown']) window.addEventListener(sign, () => { kept = false; }, { capture: true, passive: true });

  fetch(new URL('escalation.json' + new URL(src).search, src), { mode: 'same-origin' })
    .then((answer) => (answer.ok ? answer.json() : null))
    .then((data) => {
      const test = data?.areas?.[area];
      if (!test) return;
      host.innerHTML = html(data, test);
      host.hidden = false;
      document.getElementById('findingsParts').hidden = false;
      grow();
      if (!window.rushFindingsReturn) jump(); // Else the browser itself goes back to the reader's place.
      window.addEventListener('hashchange', jump);
      new ResizeObserver(stay).observe(host.parentElement);
    })
    .catch(() => {});
})();

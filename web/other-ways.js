// Other ways to read the same images, measured outside the studies (other-ways.json). Each line stands
// for itself, next to the simple question on the same images. Findings shows them below the studies.
(() => {
  'use strict';
  const host = document.getElementById('otherWays');
  const area = window.rushActiveDemo?.()?.policyGraph?.area;
  const src = document.currentScript?.src;
  if (!host || !area || !src || window.rushSideTest || window.rushArchive) return;
  const { esc, count, day, dollars, area: areaName } = window.rushStudyFormat;
  const share = (part, whole) => `${(100 * part / whole).toFixed(1)}%`;

  function html({ title, read_at: at, n, images, note, lines, published }) {
    const row = ({ way, name, learned_from: from, right, how, cost_usd: usd, runs }) => `<tr>
      <th scope="row"><small>${esc(way)}</small><b>${esc(name)}</b>${how ? `<p>${esc(how)}</p>` : ''}${usd || runs ? `<p class="ow-trace">${[usd && `Cost ${dollars(usd)}`, runs && `${runs.length === 1 ? 'Run' : 'Runs'} ${runs.join(', ')}`].filter(Boolean).map(esc).join(' · ')}</p>` : ''}</th>
      <td data-name="Labeled digits it learned from">${from ? count(from) : 'none'}</td>
      <td data-name="Right"><span>${count(right)} <small>${share(right, n)}</small></span></td>
      <td data-name="Mistakes">${count(n - right)}</td></tr>`;
    return `<header class="sr-head"><div class="sr-meta">${esc(areaName(area))} · ${esc(day(at))}</div><h2>${esc(title)}</h2></header>
      <p>${esc(note)}</p>
      <table class="ow-table"><thead><tr><th scope="col">What reads them</th><th scope="col">Labeled digits it learned from</th><th scope="col">Right of ${count(n)}</th><th scope="col">Mistakes</th></tr></thead>
        <tbody>${lines.map(row).join('')}</tbody></table>
      ${published ? `<p>${esc(published.note)}</p><ul>${published.lines.map(({ name, share: s, url }) => `<li>${url ? `<a href="${esc(url)}" rel="noopener" target="_blank">${esc(name)}</a>` : esc(name)}: ${s}%</li>`).join('')}</ul>` : ''}`;
  }

  fetch(new URL('other-ways.json' + new URL(src).search, src), { mode: 'same-origin' })
    .then((answer) => (answer.ok ? answer.json() : null))
    .then((data) => {
      const found = data?.areas?.[area];
      if (!found) return;
      host.innerHTML = html(found);
      host.hidden = false;
    })
    .catch(() => {});
})();

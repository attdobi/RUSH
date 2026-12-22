// The answers behind one reading of a study, image by image. GET /api/studies/readings/<id> serves
// three kinds: a direct reading (one model, one answer per image), judges' answers, and a final
// reading (every reader under every policy). studies.js opens them and owns what is on screen:
// {id, study, stopped, run, error, every, shown}.
(() => {
  'use strict';
  const { esc, count, plural, pct, clock, label, readerName } = window.rushStudyFormat;
  const PAGE = 40;

  // The model's own probability for its answer. A service's separate confidence value can be on
  // another scale: OpenAI's says how far the probability is above a guess.
  const sure = (a) => a.probabilities?.[a.answer];
  const picture = (a) => (a.repo_rel_path ? `<img src="/api/thumbnail?path=${encodeURIComponent(a.repo_rel_path)}" alt="" loading="lazy">` : '');

  // The images that matter most, or all of them with those first, a page at a time.
  function listHtml(reading, { matters, only, all, none, kind = '' }, card) {
    const { run, id, every, shown } = reading;
    const first = run.answers.filter(matters);
    const list = every ? [...first, ...run.answers.filter((a) => !matters(a))] : first;
    return `<div class="reading-tools"><button type="button" class="ui-btn ui-btn--sm" data-reading-every aria-pressed="${every}">${every ? only : `Show all ${plural(run.answers.length, all)}`}</button>
        <a href="/api/studies/readings/${esc(id)}" download="${esc(id)}.json">Download as JSON</a></div>
      ${list.length ? `<ul class="reading-answers${kind}">${list.slice(0, shown).map((a) => `<li${matters(a) ? ' class="is-wrong"' : ''}>${picture(a)}
        ${card(a)}<small>${esc(a.image_id)}</small></li>`).join('')}</ul>` : `<p>${none}</p>`}
      ${list.length > shown ? `<button type="button" class="ui-btn" data-reading-more>Show ${count(Math.min(PAGE, list.length - shown))} more of ${count(list.length)}</button>` : ''}`;
  }

  // How far each judge got, then every image with each judge's words.
  function judged(reading) {
    const { answers, judges } = reading.run;
    const right = (a, judge) => a.judges[judge]?.label === a.truth;
    const missing = judges.map((judge) => [judge, answers.filter((a) => !a.judges[judge]).length]).filter(([, n]) => n);
    const notes = [...missing.map(([judge, n]) => `${esc(readerName(judge))} left ${plural(n, 'image')} without an answer.`),
      ...(reading.stopped ? ['The step stopped before it scored this reading, so it has no result for the panel.'] : [])];
    return `${notes.length ? `<p>${notes.join(' ')}</p>` : ''}
      <div class="study-table"><table><thead><tr><th scope="col">Judge</th><th scope="col">Answered</th><th scope="col">Right</th></tr></thead>
        <tbody>${judges.map((judge) => `<tr><th scope="row">${esc(readerName(judge))}</th><td>${count(answers.filter((a) => a.judges[judge]).length)} of ${count(answers.length)}</td><td>${
          count(answers.filter((a) => right(a, judge)).length)}</td></tr>`).join('')}</tbody></table></div>
      ${listHtml(reading, { matters: (a) => !judges.every((judge) => right(a, judge)), only: 'Show only wrong answers', all: 'image', none: 'Every answer is right.', kind: ' is-judged' },
        (a) => `<span>Label <b>${esc(label(a.truth))}</b></span>
        ${judges.map((judge) => {
          const vote = a.judges[judge];
          return `<p${right(a, judge) ? '' : ' class="is-off"'}>${esc(readerName(judge))}: <b>${vote ? esc(label(vote.label)) : 'No answer'}</b>${vote?.justification ? ` <i>${esc(vote.justification)}</i>` : ''}</p>`;
        }).join('')}`)}`;
  }

  function direct(reading) {
    const { run, id } = reading;
    const wrong = run.answers.filter((a) => a.answer !== a.truth);
    const unanswered = wrong.filter((a) => a.answer === null).length;
    const facts = [
      ['Model', run.provider_model], ['Asked', run.started_at && `${clock(run.started_at)} to ${clock(run.finished_at)}`],
      ['Calls', Number.isInteger(run.calls) && `${count(run.calls)}, one image each`],
      ['Cost', Number.isFinite(run.known_cost_usd) && `${window.rushSpend.money(run.known_cost_usd)} at $${run.price_input_per_mtok_usd} per million input tokens`],
      ['Rule', run.plain_rule], ['Record', id]
    ].filter(([, value]) => value);
    return `<p>${count(run.answers.length - wrong.length)} right, ${count(wrong.length - unanswered)} wrong${unanswered ? `, ${count(unanswered)} without an answer` : ''}.</p>
      <dl>${facts.map(([name, value]) => `<div><dt>${name}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>
      ${run.question ? `<details><summary>The exact question</summary><p>${esc(run.question.instructions)}</p>
        <ul>${(run.question.choices || []).map((c) => `<li><b>${esc(c.value)}</b> ${esc(c.description)}</li>`).join('')}</ul></details>` : ''}
      ${listHtml(reading, { matters: (a) => a.answer !== a.truth, only: 'Show only wrong answers', all: 'answer', none: 'Every answer is right.' },
        (a) => `<span>${a.answer === null ? `No answer${a.error ? ` (${esc(String(a.error).replace(/_/g, ' '))})` : ''}` : `Said <b>${esc(label(a.answer))}</b>${Number.isFinite(sure(a)) ? `, probability ${pct(sure(a))}` : ''}`}</span>
        <span>Label <b>${esc(label(a.truth))}</b></span>`)}`;
  }

  // Every reader under every policy. First come the images where a policy changed the answer of the
  // reader that decides, because those are what the policy fixed or broke.
  function final(reading) {
    const { policies, readers, primary_reader: primary } = reading.run;
    const said = (a, policy, reader) => a.said[policies.indexOf(policy) * readers.length + readers.indexOf(reader)];
    const changed = (a) => policies.some((policy) => said(a, policy, primary) !== said(a, policies[0], primary));
    return `<p>Images where a policy changed the answer of ${esc(readerName(primary))} come first.</p>
      ${listHtml(reading, { matters: changed, only: 'Show only changed answers', all: 'image', none: 'No policy changed an answer.', kind: ' is-final' },
        (a) => `<span>Label <b>${esc(label(a.truth))}</b></span>
        <table><thead><tr><th scope="col">Reader</th>${policies.map((policy) => `<th scope="col">${esc(policy)}</th>`).join('')}</tr></thead>
          <tbody>${readers.map((reader) => `<tr><th scope="row">${esc(readerName(reader))}</th>${policies.map((policy) => {
            const answer = said(a, policy, reader);
            return `<td${answer === a.truth ? '' : ' class="is-off"'}>${answer === null ? '—' : esc(label(answer))}</td>`;
          }).join('')}</tr>`).join('')}</tbody></table>`)}`;
  }

  window.rushStudyReadings = {
    PAGE,
    html: (reading) => (reading.run.judges ? judged : reading.run.policies ? final : direct)(reading)
  };
})();

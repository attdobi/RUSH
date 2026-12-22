// The answers behind one reading of a study, image by image. GET /api/studies/readings/<id> serves
// three kinds: a direct reading (one model, one answer per image), judges' answers, and a final
// reading (every reader under every policy). studies.js opens them and owns what is on screen:
// {id, study, stopped, run, error, every, shown, reader}.
(() => {
  'use strict';
  const { esc, count, plural, pct, clock, label, capital, readerName } = window.rushStudyFormat;
  const PAGE = 40;
  // What a growth run was reading when it stopped.
  const PASSES = {
    training: 'the training images', draft_check: 'a draft on training images', validation: 'a draft on the validation images',
    recheck: 'images whose answer had changed, once more'
  };

  // The model's own probability for its answer. A service's separate confidence value can be on
  // another scale: OpenAI's says how far the probability is above a guess.
  const sure = (a) => a.probabilities?.[a.answer];
  const picture = (a) => (a.repo_rel_path ? `<img src="/api/thumbnail?path=${encodeURIComponent(a.repo_rel_path)}" alt="" loading="lazy">` : '');

  // The images that matter most, or all of them with those first, a page at a time.
  function listHtml(reading, { matters, only, all, none, kind = '', wrong = matters }, card) {
    const { run, id, every, shown } = reading;
    const first = run.answers.filter(matters);
    const list = every ? [...first, ...run.answers.filter((a) => !matters(a))] : first;
    return `<div class="reading-tools"><button type="button" class="ui-btn ui-btn--sm" data-reading-every aria-pressed="${every}">${every ? only : `Show all ${plural(run.answers.length, all)}`}</button>
        <a href="/api/studies/readings/${esc(id)}" download="${esc(id)}.json">Download as JSON</a></div>
      ${list.length ? `<ul class="reading-answers${kind}">${list.slice(0, shown).map((a) => `<li${wrong(a) ? ' class="is-wrong"' : ''}>${picture(a)}
        ${card(a)}<small>${esc(a.image_id)}</small></li>`).join('')}</ul>` : `<p>${none}</p>`}
      ${list.length > shown ? `<button type="button" class="ui-btn" data-reading-more>Show ${count(Math.min(PAGE, list.length - shown))} more of ${count(list.length)}</button>` : ''}`;
  }

  // How far each judge got, then every image with each judge's words.
  function judged(reading) {
    const { answers, judges } = reading.run;
    const right = (a, judge) => a.judges[judge]?.label === a.truth;
    const missing = judges.map((judge) => [judge, answers.filter((a) => !a.judges[judge]).length]).filter(([, n]) => n);
    const { step, stage } = reading.run.last_pass || {};
    const notes = [...missing.map(([judge, n]) => `${esc(readerName(judge))} left ${plural(n, 'image')} without an answer.`),
      ...(reading.stopped ? [`${step && PASSES[stage] ? `In step ${step} the judges were reading ${PASSES[stage]}. ` : ''}The run stopped before it scored this reading, so it has no result for the panel.`] : [])];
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
      ${run.question ? `<details><summary data-keep="question">The exact question</summary><p>${esc(run.question.instructions)}</p>
        <ul>${(run.question.choices || []).map((c) => `<li><b>${esc(c.value)}</b> ${esc(c.description)}</li>`).join('')}</ul></details>` : ''}
      ${listHtml(reading, { matters: (a) => a.answer !== a.truth, only: 'Show only wrong answers', all: 'answer', none: 'Every answer is right.' },
        (a) => `<span>${a.answer === null ? `No answer${a.error ? ` (${esc(String(a.error).replace(/_/g, ' '))})` : ''}` : `Said <b>${esc(label(a.answer))}</b>${Number.isFinite(sure(a)) ? `, probability ${pct(sure(a))}` : ''}`}</span>
        <span>Label <b>${esc(label(a.truth))}</b></span>`)}`;
  }

  // What one reader answered under every policy. The images where a policy changed that answer come
  // first, because those are what the policy fixed or broke.
  function final(reading) {
    const { columns, answers, primary_reader: primary } = reading.run;
    const readers = [...new Set(columns.map((c) => c.reader))];
    const reader = readers.includes(reading.reader) ? reading.reader : primary;
    const mine = columns.map((c, at) => ({ ...c, at })).filter((c) => c.reader === reader);
    const [simple, ...others] = mine;
    const again = (c) => c !== simple && c.policy.startsWith(simple.policy);
    const policies = others.filter((c) => !again(c));
    const sum = (test) => count(answers.filter(test).length);
    const right = (a, c) => a.said[c.at] === a.truth;
    return `<label class="reading-reader">Reader <select class="ui-select" data-reading-reader>${readers.map((r) => `<option value="${esc(r)}"${r === reader ? ' selected' : ''}>${esc(readerName(r))}</option>`).join('')}</select></label>
      <div class="study-table"><table><thead><tr><th scope="col">Policy</th><th scope="col">Right</th><th scope="col">Fixed</th><th scope="col">Newly wrong</th></tr></thead>
        <tbody>${mine.map((c) => `<tr><th scope="row">${esc(capital(c.policy))}</th><td>${sum((a) => right(a, c))}</td>${c === simple ? '<td>—</td><td>—</td>'
          : `<td>${sum((a) => right(a, c) && !right(a, simple))}</td><td>${sum((a) => !right(a, c) && right(a, simple))}</td>`}</tr>`).join('')}</tbody></table></div>
      ${listHtml(reading, { matters: (a) => policies.some((c) => a.said[c.at] !== a.said[simple.at]), only: 'Show only changed answers', all: 'image', none: 'No policy changed an answer of this reader.', wrong: () => false },
        (a) => `<span>Label <b>${esc(label(a.truth))}</b></span>
        ${mine.filter((c) => !again(c) || a.said[c.at] !== a.said[simple.at]).map((c) => `<p${right(a, c) ? '' : ' class="is-off"'}>${esc(capital(c.policy))}: <b>${a.said[c.at] === null ? 'No answer' : esc(label(a.said[c.at]))}</b></p>`).join('')}`)}`;
  }

  window.rushStudyReadings = {
    PAGE,
    html: (reading) => (reading.run.judges ? judged : reading.run.columns ? final : direct)(reading)
  };
})();

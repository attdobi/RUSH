// The answers behind one reading of a study, image by image. GET /api/studies/readings/<id> serves
// three kinds: a direct reading (one model, one answer per image), judges' answers, and a final
// reading (every reader under every policy). studies.js opens them and owns what is on screen:
// {id, study, stopped, run, error, every, shown, reader}.
(() => {
  'use strict';
  const { esc, count, plural, pct, clock, label, chances, capital, readerName, pictureUrl } = window.rushStudyFormat;
  const PAGE = 40;
  // What a growth run was reading when it stopped.
  const PASSES = {
    training: 'the training images', draft_check: 'a draft on training images', validation: 'a draft on the validation images',
    recheck: 'images whose answer had changed, once more'
  };

  // The model's own probability for its answer. A service's separate confidence value can be on
  // another scale: OpenAI's says how far the probability is above a guess.
  const sure = (a) => a.probabilities?.[a.answer];
  const picture = (a) => (a.repo_rel_path ? `<img src="${pictureUrl(a.repo_rel_path)}" alt="" loading="lazy">` : '');

  // The images that matter, most first, or all of them after those, a page at a time.
  function listHtml(reading, { matters, only, all, none, kind = '', wrong = matters }, card) {
    const { run, id, every, shown } = reading;
    const first = run.answers.filter(matters).sort((a, b) => matters(b) - matters(a));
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
          return `<p${right(a, judge) ? '' : ' class="is-off"'}>${esc(readerName(judge))}: <b>${vote ? esc(label(vote.label)) : 'No answer'}</b>${vote?.justification ? ` <i>${esc(vote.justification)}</i>` : vote?.probabilities ? ` <i>${esc(chances(vote.probabilities))}</i>` : ''}</p>`;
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

  // What one reader answered under every policy, once or several times. The images whose answers a
  // policy moved most come first, because those are what the policy fixed or broke.
  function final(reading) {
    const { columns, answers, primary_reader: primary } = reading.run;
    const readers = [...new Set(columns.map((c) => c.reader))];
    // Where nothing learned, no reader comes first.
    const reader = [reading.reader, primary].find((r) => readers.includes(r)) || readers[0];
    const mine = columns.map((c, at) => ({ ...c, at })).filter((c) => c.reader === reader);
    const policies = [...new Set(mine.map((c) => c.policy))].map((name) => ({ name, at: mine.filter((c) => c.policy === name).map((c) => c.at) }));
    const [simple, ...others] = policies;
    // A second reading of the simple question is chance, not a policy.
    const again = (p) => p !== simple && p.name.startsWith(simple.name);
    const often = mine.length > policies.length;
    const right = (a, p) => p.at.filter((at) => a.said[at] === a.truth).length / p.at.length;
    const gain = (a, p) => right(a, p) - right(a, simple);
    const moved = (a) => Math.max(...others.filter((p) => !again(p)).map((p) => Math.abs(gain(a, p))), 0);
    const sum = (value) => answers.reduce((total, a) => total + value(a), 0);
    const each = (p) => p.at.map((at) => count(answers.filter((a) => a.said[at] === a.truth).length)).join(', ');
    // Each answer once, with how often it was given when that varies.
    const said = (a, p) => {
      const words = p.at.map((at) => a.said[at]), kinds = [...new Set(words)];
      return kinds.map((word) => [word, words.filter((w) => w === word).length]).sort((x, y) => y[1] - x[1])
        .map(([word, n]) => `<b${word === a.truth ? '' : ' class="is-off"'}>${word === null ? 'No answer' : esc(label(word))}</b>${kinds.length > 1 ? ` ${n}` : ''}`).join(', ');
    };
    return `<label class="reading-reader">Reader <select class="ui-select" data-reading-reader>${readers.map((r) => `<option value="${esc(r)}"${r === reader ? ' selected' : ''}>${esc(readerName(r))}</option>`).join('')}</select></label>
      <div class="study-table"><table><thead><tr><th scope="col">Policy</th><th scope="col">Right</th><th scope="col">${often ? 'More often right' : 'Fixed'}</th><th scope="col">${often ? 'Less often' : 'Newly wrong'}</th></tr></thead>
        <tbody>${policies.map((p) => `<tr><th scope="row">${esc(capital(p.name))}${p.at.length > 1 ? `<small>average of ${each(p)}</small>` : ''}</th><td>${count(Math.round(sum((a) => right(a, p))))}</td>${p === simple ? '<td>—</td><td>—</td>'
          : `<td>${count(sum((a) => gain(a, p) > 0))}</td><td>${count(sum((a) => gain(a, p) < 0))}</td>`}</tr>`).join('')}</tbody></table></div>
      ${listHtml(reading, { matters: moved, only: 'Show only changed answers', all: 'image', none: 'No policy changed an answer of this reader.', wrong: () => false },
        (a) => `<span>Label <b>${esc(label(a.truth))}</b></span>
        ${policies.filter((p) => !again(p) || gain(a, p)).map((p) => `<p>${esc(capital(p.name))}: ${said(a, p)}</p>`).join('')}`)}`;
  }

  window.rushStudyReadings = {
    PAGE,
    html: (reading) => (reading.run.judges ? judged : reading.run.columns ? final : direct)(reading)
  };
})();

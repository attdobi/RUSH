// A graph or tree while it grows, drawn from its first minute. The question is in the middle, and
// each iteration has its own direction, clockwise. A dot is a rule or question the run tried. It is
// faint when dropped and solid, with a line to the question, when kept. Selecting a dot says why.
// Since the second round, a run has many writers per iteration and keeps their drafts in a pool.
// Nothing here is learned unless the record says so. Used by lab-experiments.js.
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const make = (name, attrs = {}, parent = null) => {
    const el = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    parent?.append(el);
    return el;
  };
  const esc = (value) => String(value ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const plural = (n, word) => `${n.toLocaleString('en-US')} ${word}${n === 1 ? '' : 's'}`;
  const wordsOf = (draft) => esc(window.rushStudyFormat?.inWords(draft.text) || draft.text || 'Its text was not recorded.');
  const titled = (title) => window.rushStudyFormat?.titled(title) ?? (title || '');
  const pictures = (draft) => window.rushStudyFormat?.picturesHtml(draft.examples) || '';
  const words = (text) => { const said = text ? window.rushAudit?.ruleWords?.(text) || text : ''; return /[.!?]$/.test(said) || !said ? said : `${said}.`; };

  // What came of a draft in a pool. A question that is kept at one branch can be refused at another.
  const cameTo = (draft, end) => (draft.tried || []).find((t) => t.outcome === end) || (draft.status === end ? {} : null);
  // One that waits is in the tree already, and counts once a question below it is accepted.
  const isOpen = (c) => ['open', 'running'].includes(c.status);
  const hasEnded = (run) => Boolean(run.status) && run.status !== 'running';
  const GONE = 'It was in the tree while the tree grew, but validation did not confirm it in the end.';
  function fromPool(run, { id, text, title, trial, reason, origin, dry, learned, written }) {
    const cycles = (run.cycles || []).filter((c) => c.k > 0);
    const settled = Math.max(0, ...cycles.filter((c) => c.status === 'accepted').map((c) => c.k));
    // Without that list, it counts when a question went in below it while no other one stood in its place.
    const accepted = cycles.flatMap((c) => (c.splits || []).filter((s) => s.status === 'accepted').map((s) => ({ k: c.k, at: s.leaf_id })));
    const stands = (leaf, k) => run.pool.flatMap((d) => (d.tried || []).filter((t) => t.leaf_id === leaf && t.step <= k && ['waits', 'kept'].includes(t.outcome)).map((t) => ({ d, k: t.step }))).sort((a, b) => b.k - a.k)[0]?.d;
    const carries = (d, t) => accepted.some(({ k, at }) => k >= t.step && at?.startsWith(`${t.leaf_id}.`) && stands(t.leaf_id, k) === d);
    const ended = hasEnded(run);
    // A question can wait at one branch and be refused at another later, so every place it was tried at counts.
    const asked = (d) => learned.some((q) => q.text === text(d));
    const waited = (d) => (d.tried || []).find((t) => t.outcome === 'waits' && t.step <= settled && ((learned && asked(d)) || ((!learned || ended) && carries(d, t)))) || null;
    const named = (draft) => `“${title(draft) || text(draft)}”`;
    // What a run held for a while and dropped in the end is not kept.
    const held = (d) => cameTo(d, 'kept') || waited(d);
    const keptAt = (d) => (ended && learned && !asked(d) ? null : held(d));
    const byId = new Map(run.pool.map((d) => [id(d), d]));
    return cycles.map((c) => {
      // A draft stands at the iteration that kept it, or else at the one that wrote it. In a list all stand where they were written.
      const drafts = run.pool.filter((d) => (written ? d.step : keptAt(d)?.step ?? d.step) === c.k).map((d) => {
        const kept = keptAt(d), gone = !kept && held(d), unsure = gone || cameTo(d, 'refused at validation') || (d.status === 'waits' ? {} : null), refused = cameTo(d, 'refused in training') || cameTo(d, 'refused with a second question');
        const checked = Boolean(kept || unsure || refused), out = trial(d);
        const why = kept ? (d.step < c.k ? `Written in iteration ${d.step}.` : kept.step > c.k ? `Kept in iteration ${kept.step}.` : '')
          : gone ? GONE
          : d.status === 'waits' ? ended ? 'It changed no answer by itself, and no question below it did either.' : 'It waits until a question below it changes an answer.'
          : unsure ? words(reason(d, unsure.step)) || 'It did not pass the check on validation images.'
            : refused ? words(reason(d, refused.step)) || 'It did not pass the check on training images.'
              : d.status === 'invalid' ? 'It could not be used.'
                : out.short ? 'It broke about as many answers as it fixed, or more, so it got no full check.' : 'Other drafts did better when they were tried out, so it has had no full check.';
        const { from, words: made } = origin(d, kept, (key) => byId.get(key) && { ...byId.get(key), named: named(byId.get(key)) });
        return { id: id(d), ...(d.examples && { examples: d.examples }), ...(from && { from }), ...(made && { made }), title: title(d), text: text(d), kept: Boolean(kept), passed: Boolean(kept || unsure), checked, merit: out.merit, tryout: out.tryout, why };
      });
      const again = run.pool.filter((d) => d.step < c.k && (d.tried || []).some((t) => t.step === c.k));
      const note = drafts.length ? '' : again.length ? again.map((d) => `The run checked ${named(d)} from iteration ${d.step}: ${d.tried.find((t) => t.step === c.k).outcome.replace(/^waits$/, 'it waits for a question below it')}.`).join(' ')
        : isOpen(c) && !ended ? 'This iteration is running now.'
          : words(c.error || c.note) || (c.pool?.sheets?.length && (isOpen(c) || c.status === 'stopped') ? 'The run ended before what was written here was tried out.' : dry);
      return { k: c.k, drafts, note, ...(isOpen(c) && !ended && { open: true }) };
    });
  }

  // What a graph's run tried in each iteration, from its record.
  function graphSteps(run, { written } = {}) {
    if (run?.pool?.length) {
      const cycle = (k) => run.cycles.find((c) => c.k === k);
      return fromPool(run, { written, id: (d) => d.rule_id, text: (d) => d.rule, title: (d) => titled(d.title), dry: 'No usable draft was written.',
        origin: (d, kept, find) => { const older = find(d.improves); return d.by_count ? { words: 'No model wrote it. The program counted on the training images how sure a judge should be.' } : d.by_example ? { words: 'No model wrote it. The program picked labeled training images around mistakes that repeat.' } : older ? { from: d.improves, words: `A rewrite of ${older.named} from iteration ${older.step}.` } : {}; },
        // All mistakes were read again, but only a sample of the right answers, so the loss is counted up to all of them.
        trial: ({ trial: t }) => (t ? { merit: t.net, short: t.net < (run.pool_min_net || 1), tryout: `Tried out on ${plural(t.n_images, 'training image')}: ${plural(t.fixed, 'mistake')} fixed and ${t.broke ? `about ${plural(Math.round(t.broke_in_all ?? t.broke), 'right answer')}` : 'no right answer'} lost.` } : {}),
        reason: (d, k) => (cameTo(d, 'refused at validation') ? cycle(k)?.gate?.rule?.reason : (cycle(k)?.draft_screen?.screens || []).find((s) => s.rule_id === d.rule_id)?.reason) });
    }
    return (run?.cycles || []).filter((c) => c.k > 0).map((c) => {
      const kept = c.status === 'accepted', screens = c.draft_screen?.screens || [];
      const drafts = screens.map((s, i) => {
        const [rule = {}] = s.learned || [], last = s.pass && i === screens.length - 1;
        return { title: titled(rule.title), text: rule.rule, kept: kept && last, passed: Boolean(s.pass),
          why: kept && last ? '' : s.pass ? words(c.gate?.rule?.reason || c.error) || 'It did not pass the check on validation images.' : words(s.reason) };
      });
      if (!drafts.length && c.learned?.length) drafts.push({ title: titled(c.learned[0].title), text: c.learned[0].rule, kept, passed: true, why: kept ? '' : words(c.gate?.rule?.reason || c.error) });
      return { k: c.k, drafts, note: drafts.length ? '' : isOpen(c) ? 'This iteration is running now.' : 'No usable draft was written.', ...(isOpen(c) && { open: true }) };
    });
  }
  // The same for a tree. A question can be tried at several branches of one iteration.
  // `learned` is what the tree in force asks, when the page knows it.
  function treeSteps(run, learned = null, { written } = {}) {
    if (run?.pool?.length) {
      const split = (d, k) => (run.cycles.find((c) => c.k === k)?.splits || []).find((s) => s.from_pool?.question_id === d.question_id);
      const first = (d, k) => (run.cycles.find((c) => c.k === k)?.splits || []).find((s) => s.status === 'accepted' && s.from_pool?.question_id === d.question_id && s.from_pool.after)?.from_pool.after;
      return fromPool(run, { learned, written, id: (d) => d.question_id, text: (d) => d.question, title: () => '', dry: 'No usable question was written.',
        // Two questions can be checked as one change, when the first alone changes no answer.
        origin: (d, kept, find) => {
          const pair = kept && first(d, kept.step), over = pair || d.below, older = over && find(over.question_id);
          if (!older) return /^Was the judge at least \d+% sure of its first answer\?$/.test(d.question) ? { words: 'Nobody has to be asked: the judge gave its confidence with its first answer.' } : {};
          return { from: over.question_id, words: `${pair ? 'Checked as one change with' : 'Written to follow'} ${older.named}${pair ? ': it is asked' : ''} when the answer is ${over.answer}.` };
        },
        // A question can sort the images well before it changes an answer, so its gain says how good it is.
        trial: (d) => (d.gain == null ? {} : { merit: d.gain, tryout: `Tried out on training images: ${d.net > 0 ? `${Math.round(d.net)} more answers right than before` : 'on its own it changed no answer for the better'}.` }),
        reason: (d, k) => { const s = split(d, k); return s?.gate?.rule?.reason || s?.candidates?.find((q) => q.question === d.question)?.extra?.training_check?.reason || s?.reason; } });
    }
    return (run?.cycles || []).filter((c) => c.k > 0).map((c) => {
      const drafts = (c.splits || []).flatMap((s) => (s.candidates || []).map((q) => {
        const chosen = s.chosen?.question === q.question, held = chosen && ['accepted', 'stacked'].includes(s.status);
        const kept = held && !(hasEnded(run) && learned && !learned.some((own) => own.text === q.question));
        return { title: '', text: q.question, kept, passed: chosen,
          why: kept ? '' : held ? GONE : words((chosen && (c.gate?.rule?.reason || s.reason)) || q.extra?.training_check?.reason || q.reject_reason || s.reason) };
      }));
      return { k: c.k, drafts, note: drafts.length ? '' : isOpen(c) ? 'This iteration is running now.' : words(c.note) || 'No usable question was written.', ...(isOpen(c) && { open: true }) };
    });
  }

  const rank = (d) => (d.kept ? 4e5 : d.passed ? 3e5 : d.checked ? 2e5 : 0) + (d.merit || 0);
  const fateOf = (d, pooled) => (d.kept ? 'Kept' : d.why?.startsWith('It waits') ? 'Waits' : d.passed ? 'Not confirmed' : pooled && !d.checked ? 'Only tried out' : 'Dropped');

  // The same drafts as a list, best first, for the pages that follow a run step by step.
  // Only a run with a pool has more drafts than its record of checks shows.
  function draftList(run, k, kind) {
    const step = run?.pool?.length && (kind === 'tree' ? treeSteps(run, null, { written: true }) : graphSteps(run, { written: true })).find((s) => s.k === k);
    if (!step) return '';
    if (!step.drafts.length) return step.note ? `<p class="gm-none">${esc(step.note)}</p>` : '';
    const word = kind === 'tree' ? 'question' : 'draft';
    return `<details class="gm-list"><summary>${step.drafts.length === 1 ? `The ${word}` : `All ${step.drafts.length} ${word}s`} written here, best first</summary><ol>${[...step.drafts].sort((a, b) => rank(b) - rank(a)).map((d) =>
      `<li${d.kept ? ' class="is-kept"' : ''}><small>${fateOf(d, true)}</small>${d.title ? `<b>${esc(d.title)}</b>` : ''}<p>${wordsOf(d)}</p>${pictures(d)}${d.made || d.tryout || d.why ? `<p class="gm-why">${esc([d.made, d.tryout, d.why].filter(Boolean).join(' '))}</p>` : ''}</li>`).join('')}</ol></details>`;
  }

  // How many iterations the circle has room for. A run may go on much longer than most do, and with a
  // place for each iteration it could make, its dots would crowd into a thin line. So the circle starts
  // with 20 and grows with the run. When the run is over, its iterations fill the circle.
  const dial = (done, of, over) => (over ? Math.max(3, done) : Math.min(of, Math.max(20, 10 * Math.ceil((done + 2) * 0.13))));

  // On a smaller stage no dot has a place.
  const SMALLEST = 80;

  // Where each dot goes. Every iteration has a slice, and its dots fill the slice from the inside out.
  // The drafts of a pool are placed by what came of them, the best ones next to the question.
  function layout(steps, of, width, height) {
    const cx = width / 2, cy = height / 2, far = Math.min(width, height) / 2 - 26, near = Math.min(74, far * 0.44);
    const slice = (2 * Math.PI) / Math.max(of, steps.length, 1), most = Math.max(3, ...steps.map((s) => s.drafts.length));
    const angle = (k, shift = 0) => -Math.PI / 2 + (k - 0.5 + shift) * slice;
    const at = (k, r, shift = 0) => [cx + r * Math.cos(angle(k, shift)), cy + r * Math.sin(angle(k, shift))];
    // The rows of a slice get wider towards the rim. Take the widest gap at which all dots find a place.
    let gap = 45, rows = [];
    do {
      gap -= 1;
      rows = Array.from({ length: Math.floor((far - near) / gap + 0.5) }, (_, m) => near + gap * (m + 0.35))
        .map((r) => ({ r, room: Math.max(1, Math.floor((r * slice * 0.86) / Math.min(13, gap))) }));
    } while (gap > 6 && rows.reduce((n, row) => n + row.room, 0) < most);
    const places = rows.flatMap(({ r, room }) => Array.from({ length: room }, (_, c) => ({ r, room, c })));
    const size = Math.max(2.2, Math.min(6.5, gap * 0.3, near * slice * 0.4));
    const dots = steps.flatMap((step, i) => {
      const order = step.drafts.map((draft, j) => ({ draft, j }));
      if (step.drafts.some((d) => d.merit != null)) order.sort((a, b) => rank(b.draft) - rank(a.draft) || a.j - b.j);
      return order.map(({ draft, j }, n) => {
        const { r, room, c } = places[Math.min(n, places.length - 1)], left = Math.min(room, order.length - (n - c));
        const [x, y] = at(step.k, r, ((c + 0.5) / left - 0.5) * 0.86 * (left / room));
        return { ...draft, x, y, i, j, k: step.k };
      }).sort((a, b) => a.j - b.j);
    });
    return { cx, cy, far, near, slice, dots, at, size };
  }

  // `state` is 'running', 'waiting' before the first iteration of a later step, 'over', or 'loading'
  // until the run's record is here. `titled` heads the map that stays below a finished graph or tree.
  // `start` says what the run began from when that is more than the question.
  function mount(host, { kind, question, steps, done, of, state, titled = false, start = '' }) {
    const running = state === 'running';
    const word = kind === 'tree' ? 'question' : 'rule';
    const tried = steps.reduce((n, s) => n + s.drafts.length, 0), kept = steps.flatMap((s) => s.drafts).filter((d) => d.kept);
    const merits = steps.flatMap((s) => s.drafts.map((d) => d.merit)).filter((m) => m != null), pooled = merits.length > 0;
    const [worst, best] = [Math.min(...merits), Math.max(...merits)], good = (d) => (d.merit == null || best === worst ? 0.5 : (d.merit - worst) / (best - worst));
    const places = dial(steps.length, of, state === 'over');
    const now = running ? steps.find((s) => s.open)?.k ?? done + 1 : 0;
    const key = JSON.stringify([kind, question, titled, done, of, state, tried, now, kept.length, steps.flatMap((s) => s.drafts).filter((d) => d.checked).length]);
    if (host.dataset.grown === key) return;
    host.dataset.grown = key;
    const about = state === 'loading' ? `Loading the ${word}s` : `${plural(tried, word)} tried in ${done} of ${of} iterations, ${kept.length} kept`;
    host.innerHTML = `${titled ? `<h3 class="gm-title">${state === 'loading' ? `Every ${word} it tried` : `${plural(tried, word)} tried, ${kept.length || 'none'} kept`}</h3>` : ''}<div class="gm-stage"><svg role="group" aria-label="${esc(about)}"></svg></div>
      <ul class="gm-key"><li><i class="is-kept"></i>kept</li><li><i class="is-passed"></i>helped on training, not confirmed</li><li><i></i>${pooled ? 'tried out, a bigger dot did better' : 'dropped'}</li></ul>
      <div class="gm-said" aria-live="polite"></div>`;
    const svg = host.querySelector('svg'), stage = host.querySelector('.gm-stage'), said = host.querySelector('.gm-said');
    let placed = null, picked = null;

    const nothing = running ? `The first ${word}s appear here when the first iteration is done.`
      : state === 'waiting' ? `It starts from this question when the step before it is done.` : `It wrote no ${word} that could be tried in ${plural(done, 'iteration')}.`;
    // A draft can be a better version of an earlier one, or a question for below another. The picked dot
    // is tied to the one it came from and to those that came from it.
    function tie(dot) {
      svg.querySelectorAll('.gm-kin').forEach((el) => el.remove());
      const kin = dot?.id ? placed.dots.filter((d) => d !== dot && (d.id === dot.from || d.from === dot.id)) : [];
      kin.forEach((d) => {
        // Bent towards the middle, so that it does not run through the dots in between.
        const [mx, my] = [(dot.x + d.x) / 2, (dot.y + d.y) / 2], [bx, by] = [mx + (placed.cx - mx) * 0.35, my + (placed.cy - my) * 0.35];
        svg.insertBefore(make('path', { class: 'gm-kin', d: `M${dot.x} ${dot.y}Q${bx} ${by} ${d.x} ${d.y}` }), svg.querySelector('.gm-root-glow'));
      });
      svg.querySelectorAll('.gm-dot').forEach((el) => el.classList.toggle('is-kin', kin.some((d) => +el.dataset.i === d.i && +el.dataset.j === d.j)));
    }
    // `dot` is one draft, `bare` an iteration that wrote none.
    function say(dot, bare = -1) {
      picked = dot;
      const step = dot && steps[dot.i];
      tie(dot);
      svg.querySelectorAll('.gm-dot').forEach((el) => el.classList.toggle('is-picked', Boolean(dot) && +el.dataset.i === dot.i && +el.dataset.j === dot.j));
      svg.querySelectorAll('.gm-slice').forEach((el) => el.classList.toggle('is-picked', +el.dataset.i === (dot ? dot.i : bare)));
      if (bare >= 0) {
        said.innerHTML = `<p class="ui-kicker">Iteration ${steps[bare].k} · no ${word} tried</p><p>${esc(steps[bare].note)}</p>`;
        return;
      }
      if (!dot && state === 'loading') { said.innerHTML = `<p role="status">Loading every ${word} it tried…</p>`; return; }
      if (!dot) {
        said.innerHTML = `<p><b>${tried ? `${plural(tried, word)} tried, ${kept.length || 'none'} kept` : running ? 'Nothing tried yet' : state === 'waiting' ? 'Not started' : 'Nothing tried'}.</b> ${tried ? 'Select a dot to see what it said and why it was kept or dropped.' : nothing}${start ? ` ${esc(start)}` : ''}</p>`;
        return;
      }
      const fate = fateOf(dot, pooled);
      said.innerHTML = `<p class="ui-kicker">Iteration ${step.k} · ${pooled ? '' : `${word} ${dot.j + 1} of ${step.drafts.length} · `}${fate}</p>
        ${dot.title ? `<h4>${esc(dot.title)}</h4>` : ''}<p class="gm-rule">${wordsOf(dot)}</p>${pictures(dot)}${dot.made || dot.tryout ? `<p class="gm-why">${esc([dot.made, dot.tryout].filter(Boolean).join(' '))}</p>` : ''}${dot.why ? `<p class="gm-why">${dot.kept ? '' : '<b>Why:</b> '}${esc(dot.why)}</p>` : ''}`;
    }

    function draw() {
      const { width, height } = stage.getBoundingClientRect();
      if (Math.min(width, height) < SMALLEST) return; // While the view opens. The observer calls again.
      placed = layout(steps, places, width, height);
      const { cx, cy, far, near, slice, dots, at, size } = placed;
      svg.replaceChildren();
      make('defs', {}, svg).innerHTML = '<radialGradient id="gmGlow"><stop offset=".25" stop-color="#36dfb2" stop-opacity=".75"/><stop offset="1" stop-color="#36dfb2" stop-opacity="0"/></radialGradient>';
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      make('circle', { class: 'gm-ring', cx, cy, r: near }, svg);
      make('circle', { class: 'gm-ring', cx, cy, r: far }, svg);
      // One mark per iteration: how far the run has come, like a clock.
      for (let k = 1; k <= places; k += 1) {
        const [x1, y1] = at(k, far + 5), [x2, y2] = at(k, far + 11);
        make('line', { class: `gm-tick${k === now ? ' is-now' : k <= done ? ' is-done' : ''}`, x1, y1, x2, y2 }, svg);
        if (k === 1 || k % 5 === 0 || places <= 12) {
          const [x, y] = at(k, far + 19);
          make('text', { class: 'gm-count', x, y, 'text-anchor': 'middle', dy: '.35em' }, svg).textContent = k;
        }
      }
      steps.forEach((step, i) => {
        const a = -Math.PI / 2 + (step.k - 1) * slice, b = a + slice, [r, R] = [near - 6, far + 3];
        const p = (radius, angle) => `${cx + radius * Math.cos(angle)} ${cy + radius * Math.sin(angle)}`;
        make('path', { class: 'gm-slice', 'data-i': i, d: `M${p(r, a)}L${p(R, a)}A${R} ${R} 0 0 1 ${p(R, b)}L${p(r, b)}A${r} ${r} 0 0 0 ${p(r, a)}Z` }, svg);
      });
      dots.filter((d) => d.passed).forEach((d) => make('line', { class: `gm-link${d.kept ? ' is-kept' : ''}`, x1: cx, y1: cy, x2: d.x, y2: d.y }, svg));
      dots.filter((d) => d.kept).forEach((d) => {
        make('line', { class: 'gm-spark', x1: cx, y1: cy, x2: d.x, y2: d.y }, svg);
        make('circle', { class: 'gm-halo', cx: d.x, cy: d.y, r: 24 }, svg).style.fill = 'url(#gmGlow)';
      });
      make('circle', { class: 'gm-root-glow', cx, cy, r: near * 0.62 }, svg);
      make('circle', { class: 'gm-root', cx, cy, r: Math.min(25, near * 0.42) }, svg);
      make('text', { class: 'gm-root-id', x: cx, y: cy, 'text-anchor': 'middle', dy: '.36em' }, svg).textContent = 'Q';
      dots.forEach((d, n) => {
        const el = make('circle', { class: `gm-dot${d.kept ? ' is-kept' : d.passed ? ' is-passed' : ''}`, 'data-i': d.i, 'data-j': d.j, cx: d.x, cy: d.y,
          r: (d.kept ? Math.max(9, size * 1.6) : d.merit != null && !d.passed ? size * (0.5 + 0.8 * good(d) ** 2) : size).toFixed(1), tabindex: n ? -1 : 0, role: 'button',
          'aria-label': `Iteration ${d.k}, ${word} ${d.j + 1}, ${d.kept ? 'kept' : 'dropped'}: ${d.title || d.text || ''}` }, svg);
        el.style.setProperty('--gm-delay', `${Math.min(n * 18, 900)}ms`);
      });
      if (picked) say(dots.find((d) => d.i === picked.i && d.j === picked.j) || null);
    }
    // The dots can be small, so a tap takes the nearest one.
    svg.addEventListener('click', (event) => {
      if (!placed) return;
      const box = svg.getBoundingClientRect(), [x, y] = [event.clientX - box.left, event.clientY - box.top];
      const near = placed.dots.map((d) => [Math.hypot(d.x - x, d.y - y), d]).sort((a, b) => a[0] - b[0])[0];
      if (near && near[0] < 30) { say(near[1]); return; }
      const [dx, dy] = [x - placed.cx, y - placed.cy], turn = (Math.atan2(dy, dx) + 2.5 * Math.PI) % (2 * Math.PI);
      const k = Math.floor(turn / placed.slice) + 1, bare = Math.hypot(dx, dy) < placed.near * 0.6 ? -1 : steps.findIndex((s) => s.k === k && !s.drafts.length);
      say(null, bare);
    });
    svg.addEventListener('keydown', (event) => {
      const now = placed?.dots.findIndex((d) => +event.target.dataset.i === d.i && +event.target.dataset.j === d.j) ?? -1;
      if (now < 0) return;
      const next = { ArrowRight: now + 1, ArrowDown: now + 1, ArrowLeft: now - 1, ArrowUp: now - 1, Home: 0, End: placed.dots.length - 1 }[event.key];
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); say(placed.dots[now]); return; }
      const el = svg.querySelectorAll('.gm-dot')[next];
      if (!el) return;
      event.preventDefault();
      event.target.setAttribute('tabindex', -1);
      el.setAttribute('tabindex', 0);
      el.focus();
      say(placed.dots[next]);
    });
    host.growthWatch?.disconnect();
    if (typeof ResizeObserver === 'function') { host.growthWatch = new ResizeObserver(draw); host.growthWatch.observe(stage); }
    draw();
    // A kept rule is the news, so the newest one is open at first.
    say(placed?.dots.filter((d) => d.kept).pop() || null);
  }

  window.rushGrowthMap = { mount, graphSteps, treeSteps, draftList, layout, dial, SMALLEST };
})();

// Words and numbers the study pages share (studies.js, study-readings.js, study-verdicts.js).
(() => {
  'use strict';
  const LABELS = { gen_ai: 'AI', not_gen_ai: 'Photo', flag: 'Flag', no_flag: 'No flag' };
  const AREAS = { Generative_AI: 'GenAI images', MNIST_Digits: 'MNIST digits', Flagged_Digits: 'Digits with made-up labels' };
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const count = (n) => Number(n).toLocaleString('en-US');
  // The smallest and the largest number of a list.
  const ends = (numbers) => [Math.min(...numbers), Math.max(...numbers)].map(count);
  // The question in everything a judge reads: it stands under "Question", before any learned rules.
  const questionIn = (text) => /\nQuestion\n\n([\s\S]+?)\s*(?:\n\nRules\n|$)/.exec(text)?.[1].trim() || '';
  const questions = new Map();
  // The address of a picture. The image sets of the studies are small already, so the page asks for their files
  // themselves, and the edge of the network can keep the digits. Of an older photo the server knows a small copy.
  const pictureUrl = (path) => (/^data\/images\/(genai|mnist)-classification\/(study|hidden-rule)-[\w-]+\/[\w-]+\.(jpg|png)$/.test(path)
    ? window.cacheBust(`/${path}`) : `/api/thumbnail?path=${encodeURIComponent(path)}`);
  // A rule can come with labeled training pictures. The judges see them before the image to judge.
  // Its file lists them in the header, each as the correct label and the path of the picture.
  const picturesIn = (markdown) => [...new Map([...String(markdown || '').matchAll(/^canonical_examples:\r?\n((?:  - .+(?:\r?\n|$))+)/gm)]
    .flatMap(([, listed]) => listed.trim().split(/\r?\n/)).map((line) => /^\s*- (\S+) (.+?)\s*$/.exec(line)).filter(Boolean).map(([, label, src]) => [src, { label, src }])).values()];
  const picturesHtml = (examples, caption) => (examples?.length ? `<figure class="rule-pictures"><figcaption>${caption || `${examples.length === 1 ? 'An example picture' : `${count(examples.length)} example pictures`} the judges see with this rule, each with its right answer`}</figcaption><ul>${
    examples.map(({ label, src }) => `<li>${src ? `<img src="${pictureUrl(src)}" alt="" loading="lazy" decoding="async">` : '<i></i>'}<b>${esc(LABELS[label] || label)}</b></li>`).join('')}</ul></figure>` : '');
  // A rule that only shows has this text on record. Judges do not get it, only the pictures
  // (kg_label.BY_EXAMPLE).
  const BY_EXAMPLE = 'Compare the image with the labeled examples of this rule.';
  const inWords = (text) => (String(text ?? '').includes(BY_EXAMPLE) ? text.replace(BY_EXAMPLE, 'It has no words. The judges see only its pictures.') : text);
  // The program names a rule without a writer after the answers as the data spells them, such as
  // "gen_ai or not_gen_ai by example". Titles say them in words. The text of a rule stays as judges read it.
  const titled = (title) => String(title ?? '').replace(/labeled images of (?:not_gen_ai and gen_ai|gen_ai and not_gen_ai)\b/, 'labeled AI images and real photos').replace(/\b(not_)?gen_ai\b/g, (_, real, at) => (real ? `${at ? 'r' : 'R'}eal photo` : 'AI image'));
  const wordless = (markdown) => String(markdown || '').split(BY_EXAMPLE).length - 1;
  // In the agreed experiment of December a cheap model labels, and a graph or a tree is grown for it. A study in
  // which a larger model labels stands outside of it: it stays on record, but no headline may count it.
  // Since December 28 every model takes one frozen method. That is an experiment of its own (`experiment` in
  // scripts/studies.json). It counts, in a place of its own, because its graphs and trees grow another way.
  const CHEAP = /^(?:panel$|decisions\/)|haiku|luna|flash-lite/;
  const oneMethod = ({ experiment }) => experiment === 'one method';
  const agreed = (study) => !oneMethod(study) && (!study.learner || CHEAP.test(study.learner));
  const aside = (study) => !oneMethod(study) && !agreed(study);
  const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;
  // A control on a page that is written anew is known by its study, its kind and its data.
  const nameOf = (el) => [el.closest('[data-study]')?.dataset.study, el.tagName, el.getAttribute('href'), JSON.stringify({ ...el.dataset })].join(' ');
  // Why a result proves less than it seems to. The last words say what to do with it, and the link tells the whole story.
  const caution = ({ text, act, more }) => `<p class="ui-caution">${esc(text)} <b>${esc(act)}</b> <a href="${esc(more)}" target="_blank" rel="noopener">What happened&nbsp;↗</a></p>`;
  window.rushStudyFormat = {
    esc, count, ends, caution, pictureUrl, questionIn, picturesIn, picturesHtml, inWords, titled, wordless, agreed, oneMethod, aside,
    METHOD: 'One method for every model',
    // What a prompt holds beside the question: the first file is the question, and some rules are pictures without words.
    promptGuidance({ body, files }) {
      const pictures = picturesIn(body), written = files - 1 - wordless(body);
      return { pictures, summary: [written > 0 && plural(written, 'written rule'), pictures.length && plural(pictures.length, 'labeled example')].filter(Boolean).join(' and ') };
    },
    // The models that labeled in these studies, in place of the agreed ones.
    labelers: (records) => [...new Set(records.map((r) => window.rushStudyFormat.readerName(r.learner).replace(/ \(.*\)$/, '')))].reverse().join(' or '),
    // The simple question of a dataset in the exact words the judges get. Learned rules come after it
    // and never change it.
    simpleQuestion(area) {
      if (!questions.has(area)) {
        questions.set(area, fetch(`/api/policy/render?area=${encodeURIComponent(area)}&version=v0.0&render=judge`, { cache: 'no-store' })
          .then((r) => (r.ok ? r.text() : '')).then(questionIn).catch(() => ''));
      }
      return questions.get(area);
    },
    plural,
    // How far a graph or tree that is still growing has come.
    soFar({ kind, progress: { done, of, learned = [] } }) {
      return `iteration ${count(done)} of ${count(of)}, ${learned.length ? `${plural(learned.length, kind === 'tree' ? 'question' : 'rule')} kept so far` : 'nothing kept yet'}`;
    },
    // The models that learn from the simple question of an area, by its studies so far. Before the first
    // one starts it is the learner of the planned one.
    learners({ records, studies }, area) {
      const names = (list) => [...new Set((list || []).filter((s) => s.learner && agreed(s) && s.steps.some((step) => step.area === area)).map((s) => s.learner))];
      const begun = names(records);
      return begun.length ? begun : names(studies).slice(0, 1);
    },
    // What learned rules are held against: what each learner gets right with the simple question alone,
    // and last what the area's best model gets, which can be a learner itself. All read the same images.
    toBeat(learners, rows) {
      const models = rows.filter((r) => r.reader !== 'panel' && r.reading === 1).sort((a, b) => b.right - a.right);
      const [best] = models, others = models.filter((r) => r !== best && learners.includes(r.reader)), also = learners.includes(best?.reader);
      return best ? [...others.map((row) => ({ row, role: also ? 'a model that learns' : 'the model that learns' })),
        { row: best, best: true, role: !also ? 'the best model' : others.length ? 'the best model, which learns too' : 'the model that learns, and the best one' }] : [];
    },
    // Writes a page anew only when it changed. What was open and the control in use are put back.
    refill(host, markup) {
      if (host.dataset.shown === markup) return;
      const folds = () => [...host.querySelectorAll('summary[data-keep]')];
      const open = new Map(folds().map((el) => [nameOf(el), el.parentElement.open]));
      const used = host.contains(document.activeElement) ? nameOf(document.activeElement) : '';
      host.innerHTML = markup;
      host.dataset.shown = markup;
      for (const el of folds()) if (open.has(nameOf(el))) el.parentElement.open = open.get(nameOf(el));
      if (used) [...host.querySelectorAll('a, button, select, summary, [tabindex]')].find((el) => nameOf(el) === used)?.focus({ preventScroll: true });
    },
    // Parts that come in after the page has loaded push everything below them down. A tab that has shown them before
    // keeps their heights free (--late), so that Back and Reload come out where the reader was.
    keepHeights(name, parts) {
      const width = () => document.documentElement.clientWidth;
      let returning = false;
      try {
        const known = JSON.parse(window.sessionStorage.getItem(name));
        if (known?.width === width()) {
          parts.forEach((part, i) => { if (known.heights[i]) { part.hidden = false; part.style.setProperty('--late', `${known.heights[i]}px`); } });
          returning = ['back_forward', 'reload'].includes(performance.getEntriesByType('navigation')[0]?.type);
        }
      } catch { /* Without storage they come in as on a first visit. */ }
      return {
        returning,
        note() {
          const heights = parts.map((part) => part.getBoundingClientRect().height);
          try { window.sessionStorage.setItem(name, JSON.stringify({ width: width(), heights })); } catch { /* see above */ }
        }
      };
    },
    // The results in a file beside these scripts. Without an answer there are none, a moment later: the request also
    // breaks off when the reader leaves the page, and nothing may move then.
    beside: (name, src) => fetch(new URL(name + new URL(src).search, src), { mode: 'same-origin' })
      .then((answer) => (answer.ok ? answer.json() : null))
      .catch(() => null)
      .then((data) => data || new Promise((resolve) => window.setTimeout(resolve, 1000))),
    dollars: (n) => `$${Number(n).toFixed(Number.isInteger(n) ? 0 : 2)}`,
    // A false alarm rate of 0.02% must not read as 0%.
    pct: (n) => (Number.isFinite(n) ? `${Number((n * 100).toFixed(n < 0.01 ? 2 : 1))}%` : '—'),
    // The 95% range of a share counted on n images (Wilson), the same as rate_range in pipeline/experiment/verdict.py.
    range(k, n) {
      const z = 1.959964, p = k / n, scale = 1 + z * z / n, middle = p + z * z / (2 * n), half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n));
      return [Math.max(0, (middle - half) / scale), Math.min(1, (middle + half) / scale)];
    },
    day: (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }),
    clock: (iso) => new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }),
    label: (value) => LABELS[value] || value,
    // A Decisions model gives no reason, only how likely each answer is.
    chances: (found) => Object.entries(found).sort(([, a], [, b]) => b - a).filter(([, p], at) => !at || p >= 0.01)
      .map(([name, p]) => `${LABELS[name] || name} ${Math.round(p * 100)}%`).join(', '),
    capital: (text) => text.charAt(0).toUpperCase() + text.slice(1),
    area: (id) => AREAS[id] || id,
    readerName(id) {
      if (id === 'panel') return 'All judges, by majority';
      const name = window.rushRunPicker?.modelName?.(id) || String(id).split('/').pop();
      // A decision model can also run on a computer of our own, at no charge.
      return String(id).startsWith('decisions/') ? `${name} · ${String(id).startsWith('decisions/local/') ? 'own computer' : 'Decisions API'}` : name;
    }
  };
})();

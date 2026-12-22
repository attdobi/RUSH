// Words and numbers the study pages share (studies.js, study-readings.js, study-verdicts.js).
(() => {
  'use strict';
  const LABELS = { gen_ai: 'AI', not_gen_ai: 'Photo', flag: 'Flag', no_flag: 'No flag' };
  const AREAS = { Generative_AI: 'GenAI images', MNIST_Digits: 'MNIST digits', Flagged_Digits: 'Digits with made-up labels' };
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const count = (n) => Number(n).toLocaleString('en-US');
  // The question in everything a judge reads: it stands under "Question", before any learned rules.
  const questionIn = (text) => /\nQuestion\n\n([\s\S]+?)\s*(?:\n\nRules\n|$)/.exec(text)?.[1].trim() || '';
  const questions = new Map();
  window.rushStudyFormat = {
    esc, count, questionIn,
    // The simple question of a dataset in the exact words the judges get.
    simpleQuestion(area) {
      if (!questions.has(area)) {
        questions.set(area, fetch(`/api/policy/render?area=${encodeURIComponent(area)}&version=v0.0&render=judge`, { cache: 'no-store' })
          .then((r) => (r.ok ? r.text() : '')).then(questionIn).catch(() => ''));
      }
      return questions.get(area);
    },
    plural: (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`,
    dollars: (n) => `$${Number(n).toFixed(Number.isInteger(n) ? 0 : 2)}`,
    // A false alarm rate of 0.02% must not read as 0%.
    pct: (n) => (Number.isFinite(n) ? `${Number((n * 100).toFixed(n < 0.01 ? 2 : 1))}%` : '—'),
    day: (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }),
    clock: (iso) => new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }),
    label: (value) => LABELS[value] || value,
    capital: (text) => text.charAt(0).toUpperCase() + text.slice(1),
    area: (id) => AREAS[id] || id,
    readerName(id) {
      if (id === 'panel') return 'All judges, by majority';
      const name = window.rushRunPicker?.modelName?.(id) || String(id).split('/').pop();
      return String(id).startsWith('decisions/') ? `${name} · Decisions API` : name;
    }
  };
})();

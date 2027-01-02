// Matched development panels, 1 January 2027. Aggregates only.
// Rows contain model, MNIST misses for 0–9, generated photos found, real photos flagged.
// A pending row has no measurements. Never display it as a row of zeroes.
(() => {
  'use strict';
  const groups = [
    ["Frontier · Low",[
      ["Opus 5.6",[1,3,0,0,0,0,0,0,1,0],190,1],
      ["Gemini 4 Carbon",[2,2,0,0,0,0,0,0,3,0],177,68],
      ["Sonnet 5.6",[1,0,0,0,0,1,0,0,3,0],172,3],
      ["GPT-6.2 Sol",[2,0,0,0,0,0,0,1,4,1],115,7],
      ["GPT-6.3 Astra",[1,0,0,0,0,0,0,1,4,0],81,3]
    ]],
    ["Local · Low",[
      ["Qwen 4",[3,0,1,0,0,1,1,3,7,1],150,75],
      ["Glimmer 1.5",[10,1,3,0,1,1,1,3,6,3],135,9],
      ["Inkling 2 Mini Q4",[3,2,9,4,3,2,0,1,13,2],114,26]
    ]],
    ["Local · Off",[
      ["Gemma 4 31B",[1,0,0,1,1,1,1,0,3,0],169,128],
      ["Gemma 4 26B",[1,0,0,1,1,0,2,0,3,2],49,18],
      ["Nano Omni Q8",[6,0,12,0,1,3,4,0,3,13],145,95]
    ]],
    ["API · Off or default",[
      ["Haiku 5.5 · Off",[2,1,4,3,2,0,0,0,13,1],167,11],
      ["Flash-Lite · default",[1,0,0,2,2,1,0,4,13,5],96,9],
      ["Luna · Off",[5,0,1,2,2,4,1,4,9,4],78,16]
    ]],
    ["Native decisions · local",[
      ["D3 Flash",[3,0,0,0,1,0,1,1,3,1],28,1],
      ["Clef 2",[2,1,0,0,1,0,0,2,6,1],132,46],
      ["D3 27B",[2,1,0,1,1,3,0,1,5,1],49,7],
      ["H2O",[4,11,3,1,0,1,1,0,7,0],18,1]
    ]],
    ["Native decisions · API",[
      ["Gemini Decision 2",[5,0,3,2,0,0,0,2,4,2],66,3],
      ["OpenAI Decisions",[10,0,1,6,1,5,0,7,9,4],104,21]
    ]]
  ];

  // These are the matched entries in Run history. Qwen Off is a separate run.
  const runKeys = {
    'Opus 5.6': 'opus', 'Gemini 4 Carbon': 'carbon', 'Sonnet 5.6': 'sonnet',
    'GPT-6.2 Sol': 'sol', 'GPT-6.3 Astra': 'gpt63', 'Qwen 4': 'qwen',
    'Glimmer 1.5': 'glimmer', 'Inkling 2 Mini Q4': 'inkling', 'Gemma 4 31B': 'gemma31',
    'Gemma 4 26B': 'gemma26', 'Nano Omni Q8': 'nemotron', 'Haiku 5.5 · Off': 'haiku',
    'Flash-Lite · default': 'lite', 'Luna · Off': 'luna', 'D3 Flash': 'flash',
    'Clef 2': 'clef', 'D3 27B': 'd3', 'H2O': 'h2o', 'Gemini Decision 2': 'gdec',
    'OpenAI Decisions': 'odec'
  };

  const panels = {
    mnist: {
      finding: 'Opus and Sonnet each missed 5 digits. The best local model, Gemma 4 31B, missed 8. Three digits are too few to establish a clear winner.',
      prompt: 'Review the image and return the digit in the image (0–9).',
      method: 'Each 28 × 28 digit was enlarged to a 280 × 280 JPEG. Every digit appears 50 times, so accuracy equals average recall across digits. This is a development sample from MNIST. The standard test set contains 10,000 images.',
      scope: '500 digits · 50 of each',
      legend: 'Misses by true digit. A dot means zero. The percentage shows accuracy.',
      coverage: 'Misses include 6 unanswered digits for Qwen and 2 for Inkling.',
      columns: ['Reader', '0','1','2','3','4','5','6','7','8','9','Misses']
    },
    genai: {
      finding: 'The 20 models found between 18 and 190 of the 200 AI images and flagged between 1 and 128 of the 200 real photos.',
      prompt: 'Is this image AI-generated (made by a generative image model) rather than a real photograph?',
      method: 'Each scene pairs one AI image with a real photograph. GPT-6 Luna had sorted the collection before: a pair stayed only if it called both pictures photographs. The 200 pairs cover five generators equally. Every reader saw the same 512 × 512 JPEGs. Each missed detection or false alarm changes its rate by half a percentage point.',
      scope: '400 photos · 200 AI and 200 real',
      legend: 'Blue shows recall on AI images. Orange shows false alarms on real photos. Both use a 0–100% scale.',
      coverage: 'Misses include 2 unanswered AI images for Inkling and 1 for Gemini Decision 2.',
      columns: ['Reader', 'AI found ↑', 'Real flagged ↓']
    }
  };

  const byId = id => document.getElementById(id);
  function append(parent, tag, text = '', className = '') {
    const el = document.createElement(tag);
    el.textContent = text;
    el.className = className;
    parent.append(el);
    return el;
  }

  function renderDigits(row, errors) {
    for (const n of errors) {
      const value = append(append(row, 'td', '', 'misses'), 'span', n || '·', n ? '' : 'empty');
      value.style.setProperty('--n', n);
      if (!n) value.setAttribute('aria-label', 'Zero');
    }
    const total = errors.reduce((sum, n) => sum + n, 0);
    const cell = append(row, 'td', total, 'total');
    append(cell, 'small', ((500 - total) / 5).toFixed(1) + '%');
  }

  function renderRate(row, n) {
    const cell = append(row, 'td', n);
    append(cell, 'span', ' · ' + (n / 2).toFixed(1) + '%', 'rate');
    const track = append(cell, 'span', '', 'track');
    track.setAttribute('aria-hidden', 'true');
    append(track, 'span').style.width = n / 2 + '%';
  }

  function comparison(key) {
    const table = document.createElement('table');
    table.className = key === 'mnist' ? 'digits' : 'photos';
    table.setAttribute('aria-labelledby', 'scope');
    table.setAttribute('aria-describedby', 'legend coverage');
    const header = table.createTHead().insertRow();
    const columns = panels[key].columns;
    columns.forEach((label, i) => {
      const style = i === 0 ? 'reader' : label === 'Misses' ? 'total' : '';
      append(header, 'th', label, style).scope = 'col';
    });
    for (const [group, readers] of groups) {
      const body = table.createTBody();
      const heading = append(body.insertRow(), 'th', group);
      heading.colSpan = columns.length;
      heading.scope = 'rowgroup';
      for (const [name, errors, found, flags] of readers) {
        const row = body.insertRow();
        const heading = append(row, 'th');
        heading.scope = 'row';
        if (errors && runKeys[name]) {
          const link = append(heading, 'a', name, 'run-link');
          link.href = '/?demo=' + key + '#baseline-' + runKeys[name];
          link.setAttribute('aria-label', name + ' — open ' + (key === 'mnist' ? 'MNIST' : 'GenAI') + ' run details');
        } else {
          heading.textContent = name;
        }
        if (!errors) {
          append(row, 'td', 'Pending', 'pending').colSpan = columns.length - 1;
        } else if (key === 'mnist') {
          renderDigits(row, errors);
        } else {
          renderRate(row, found);
          renderRate(row, flags);
        }
      }
    }
    return table;
  }

  function show() {
    const requested = location.hash.slice(1) || new URLSearchParams(location.search).get('demo');
    const key = requested === 'genai' ? 'genai' : 'mnist';
    for (const id of ['finding', 'method', 'prompt', 'scope', 'legend', 'coverage']) {
      byId(id).textContent = panels[key][id];
    }
    byId('caution').hidden = key !== 'genai';
    for (const dataset of Object.keys(panels)) {
      const link = byId(dataset + '-link');
      if (dataset === key) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    for (const link of document.querySelectorAll('[data-view]')) link.href = '/?demo=' + key + '#' + link.dataset.view;
    byId('chart').href = '/?demo=' + key + '#baselineRuns';
    byId('comparison').replaceChildren(comparison(key));
  }
  window.addEventListener('hashchange', show);
  show();
})();

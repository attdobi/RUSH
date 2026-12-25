// How the knowledge graph differs from the decision tree, for the Overview (about.js): one real digit read
// both ways, side by side. The graph goes to the model whole, in one request. The tree asks one question
// per request, and each answer picks the next one.
//
// Nothing here is made up, and nothing here is a score. The digit is val1k_9679 of the digit study of
// December 23, 2026 (study-20261223T094113-3a4e0b). The question, the rule, the labeled digits and the answers of
// Claude Haiku 5.5 are the recorded ones: with the finished graph from the run 20261223T123751-dd8c4337, with the
// finished tree from texp-20261223T095940-f4b462 (gate-t12), with the question alone from seven readings.
// The pictures in graph-or-tree/ are that digit, the 27 labeled digits in the order Haiku gets them, and the two
// drawings of Prompt lab, the tree with this digit's path in amber. No API calls.
(() => {
  'use strict';
  const PICTURES = 'graph-or-tree/';
  const LABELS = '882286580446880554497754977';
  const QUESTION = 'Review the image and return the digit in the image (0–9).';
  const RULE = 'At the top of the lower loop, trace both strokes away from the junction. Choose 8 if they outline opposite sides of an upper loop, even if their tips don’t meet. Choose 2 if only one rises into an arch and the other trails rightward or downward as a free foot.';
  // What each request holds, the answers it can get, the answer Haiku gave, and what the other one leads to.
  const REQUESTS = [
    ['Request 1', '', QUESTION, [...'0123456789'], '2', ''],
    ['Request 2,', ' asked because Haiku said 2', 'Does the white shape widen out below a narrow waist and then narrow again toward the bottom, forming a rounded lower bulge?', ['yes', 'no'], 'yes', 'A no would end at 2'],
    ['Request 3,', ' asked because Haiku said yes', 'Does the upper half of the digit contain a dark pocket completely enclosed by the white stroke?', ['yes', 'no'], 'yes', 'A no would lead to another question']
  ];
  const digit = (alt) => `<img class="gt-digit" src="${PICTURES}digit.png" width="224" height="224" loading="lazy" alt="${alt}">`;
  const go = '<span aria-hidden="true">→</span>';
  // `at` is the second at which a part comes in when the page plays the reading.
  const at = (second) => `style="--at:${second}"`;
  const wire = (second) => `<i class="gt-wire gt-part" ${at(second)} aria-hidden="true"></i>`;
  const answer = (second, title, words) => `<div class="gt-answer gt-part" ${at(second)}><b>8</b><p><strong>${title}</strong>${words}</p></div>`;
  const labeled = [...LABELS].map((label, i) => `<i style="--col:${i % 9};--row:${Math.floor(i / 9)}">${label}</i>`).join('');
  const again = '<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="M5 7a8 8 0 1 1-1 8M5 3v5h5"/></svg>';
  const side = (kind, title, lead, night, caption, drawing, links) => `
        <article class="gt-side is-${kind}" data-gt-side>
          <h3>${title}</h3>
          <div class="gt-night">
            <div class="gt-lead"><p>${lead}</p><button type="button" class="gt-play" aria-label="Play again: the reading with the ${kind}">${again}<span>Play again</span></button></div>
            ${night}
          </div>
          <p class="gt-caption">${caption}</p>
          <div class="gt-drawing">
            <a href="${links[0][0]}" tabindex="-1" aria-hidden="true"><img src="${PICTURES}${kind}.svg" width="681" height="578" loading="lazy" alt=""></a>
            <div><p>${drawing}</p>${links.map(([to, words]) => `<a href="${to}">${words} ${go}</a>`).join('')}</div>
          </div>
        </article>`;

  const graph = side('graph', 'Knowledge graph: everything at once',
    '<b>One request:</b> the digit and the whole sheet.',
    `<div class="gt-in">
              <figure class="gt-part" ${at(0.1)}>${digit('A handwritten 8')}<figcaption>The digit</figcaption></figure>
              <div class="gt-sheet gt-part" ${at(0.7)}>
                <div><h4>The question</h4><q>${QUESTION}</q></div>
                <div><h4>One rule in words</h4><q>${RULE}</q></div>
                <div><h4>27 labeled digits, most once misread by Haiku</h4><div class="gt-labeled" role="img" aria-label="27 small pictures of handwritten digits, each with its right answer">${labeled}</div></div>
              </div>
            </div>
            ${wire(1.6)}
            ${answer(1.9, 'One answer, and it is done', '“Upper loop and lower loop both present, strokes outline opposite sides of the upper loop.”')}`,
    'No steps, and no yes or no questions. Haiku looks at the digit with the sheet beside it, uses what fits and answers once. The whole sheet comes along with every digit.',
    '<b>The same sheet in Prompt lab.</b> The lines help people see what belongs together. They are not steps, and Haiku does not get them.',
    [['?demo=mnist#lab', 'Open the graph'], ['?demo=mnist#lab-prompt', 'Everything Haiku gets, word for word']]);

  const tree = side('tree', 'Decision tree: one question at a time',
    '<b>Three requests,</b> each with one question.',
    `<ol class="gt-asked" role="list">${REQUESTS.map(([name, why, question, options, said, other], i) => `
              <li>
                <div class="gt-ask gt-part" ${at(0.1 + i * 1.5)}>${digit('')}<div><p><b>${name}</b>${why}</p><q>${question}</q></div></div>
                <p class="gt-options gt-part" ${at(0.8 + i * 1.5)}>${options.map((one) => (one === said ? `<b class="is-said"><span class="ov-sr">Haiku’s answer: </span>${one}</b>` : `<b aria-hidden="true">${one}</b>`)).join('')}${other ? `<span>${other}</span>` : ''}</p>
                ${wire(1.1 + i * 1.5)}
              </li>`).join('')}
            </ol>
            ${answer(4.6, 'This branch ends at 8', 'Haiku’s answers on the way: 2, yes, yes.')}`,
    'Each answer picks the next question. Haiku gets one question per request and never sees the rest of the tree. Depending on the digit, this takes one to six requests.',
    '<b>The whole tree in Prompt lab.</b> The lines are the path from each answer to the next question. This 8 took the amber one.',
    [['?demo=mnist#policy-tree', 'Open the tree']]);

  const html = `
      <p class="topic-lede" data-reveal>Both start from the same simple question. What differs is how the model gets the rest. Here is one real digit, read both ways. It is an 8, but with the simple question alone Claude Haiku 5.5 took it for a 2 in all seven readings.</p>
      <div class="gt" data-reveal>${graph}${tree}
      </div>`;

  // Each side plays once when it comes into view, and again on its button. With reduced motion, or without
  // the observer, the finished picture stands there from the start.
  function mount(host) {
    const play = (one) => {
      one.classList.remove('is-waiting', 'is-playing');
      void one.offsetWidth; // Without this the browser sees no change and does not begin again.
      one.classList.add('is-playing');
    };
    host.addEventListener('click', (event) => {
      const button = event.target.closest?.('.gt-play');
      if (button) play(button.closest('[data-gt-side]'));
    });
    if (window.rushShell?.still() !== false || !('IntersectionObserver' in window)) return;
    const seen = new IntersectionObserver((entries) => {
      for (const { isIntersecting, target } of entries) {
        if (!isIntersecting) continue;
        seen.unobserve(target);
        play(target);
      }
    }, { rootMargin: '0px 0px -30% 0px' });
    host.querySelectorAll('[data-gt-side]').forEach((one) => {
      one.classList.add('is-waiting');
      seen.observe(one);
    });
  }

  window.rushGraphOrTree = { html, mount };
})();

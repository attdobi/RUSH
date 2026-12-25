// How the knowledge graph differs from the decision tree, for the Overview (about.js): one real digit read
// both ways, side by side. With the graph Haiku gets one message and answers once. With the tree it gets one
// question at a time, and each answer picks the next one.
//
// Nothing here is made up, and nothing here is a score. The digit is val1k_9679 of the digit study of
// December 23, 2026 (study-20261223T094113-3a4e0b). The answers of Claude Haiku 5.5 are the recorded ones: with the
// finished graph from the run 20261223T123751-dd8c4337, with the finished tree from texp-20261223T095940-f4b462
// (gate-t12), with the question alone from seven readings. The two pictures shorten the questions and say so,
// and draw the rule as grey lines. The exact words stand below them, behind a tap.
// The files in graph-or-tree/ are that digit, the 27 labeled digits in the order Haiku gets them, and the two
// drawings of Prompt lab, the tree with this digit's path in amber. No API calls.
(() => {
  'use strict';
  const PICTURES = 'graph-or-tree/';
  const LABELS = '882286580446880554497754977';
  const RULE = 'At the top of the lower loop, trace both strokes away from the junction. Choose 8 if they outline opposite sides of an upper loop, even if their tips don’t meet. Choose 2 if only one rises into an arch and the other trails rightward or downward as a free foot.';
  // The three questions: in short, in the exact words, what Haiku answered, and what another answer leads to.
  const ASKED = [
    ['Which digit is this?', 'Review the image and return the digit in the image (0–9).', '2', ''],
    ['A rounded bulge at the bottom?', 'Does the white shape widen out below a narrow waist and then narrow again toward the bottom, forming a rounded lower bulge?', 'yes', 'A no would end at 2.'],
    ['A closed loop at the top?', 'Does the upper half of the digit contain a dark pocket completely enclosed by the white stroke?', 'yes', 'A no would lead to another question.']
  ];
  const go = '<span aria-hidden="true">→</span>';
  // `at` is the second at which a part comes in when the page plays the reading.
  const at = (second) => `style="--at:${second}"`;
  const digit = (alt) => `<img class="gt-digit" src="${PICTURES}digit.png" width="224" height="224" loading="lazy" alt="${alt}">`;
  const labeled = `<div class="gt-labeled" role="img" aria-label="27 small pictures of handwritten digits, each with its right answer">${[...LABELS].map((label, i) => `<i style="--col:${i % 9};--row:${Math.floor(i / 9)}">${label}</i>`).join('')}</div>`;
  const said = (words) => `<span class="ov-sr">Haiku’s answer: </span>${words}`;
  const side = (kind, title, count, night, caption, to) => `
        <article class="gt-side is-${kind}">
          <h3>${title} <span>${count}</span></h3>
          <div class="gt-night">
            ${night}
          </div>
          <p class="gt-caption">${caption}</p>
          <a class="gt-open" href="${to}"><img src="${PICTURES}${kind}.svg" width="681" height="578" loading="lazy" alt=""><span>See the ${kind}&nbsp;${go}</span></a>
        </article>`;

  const graph = side('graph', 'Knowledge graph', '1 message',
    `<div class="gt-ask has-sheet gt-part" ${at(0.1)}>
              ${digit('A handwritten 8')}<p>${ASKED[0][0]}</p>
              <div class="gt-sheet">
                <h4>Cheat sheet</h4>
                <div class="gt-rule"><b>1 rule</b><i></i><i></i><i></i><i></i><i></i></div>
                <div><b>27 examples</b>${labeled}</div>
              </div>
            </div>
            <p class="gt-end gt-part" ${at(1.2)}>${said('<b>8</b>')}</p>`,
    'Haiku gets everything at once and answers once.', '?demo=mnist#lab');

  const tree = side('tree', 'Decision tree', '3 messages',
    `<ol class="gt-turns" role="list">${ASKED.map(([short, , answer], i) => `
              <li ${at(0.1 + i * 1.4)}><div class="gt-ask">${digit('')}<p>${short}</p></div><b class="gt-said">${said(answer)}</b></li>`).join('')}
            </ol>
            <p class="gt-end gt-part" ${at(4.3)}><span class="ov-sr">This branch ends at </span><b>8</b></p>`,
    'Each answer picks the next question.', '?demo=mnist#policy-tree');

  const words = `
      <details class="gt-words">
        <summary><span>The questions are shortened.</span> Show the exact words</summary>
        <div>
          <section>
            <h4>The whole message with the graph</h4>
            <p><q>${ASKED[0][1]}</q></p>
            <p><b>The rule.</b> <q>${RULE}</q></p>
            <p><b>The 27 examples,</b> most of them once misread by Haiku:</p>
            ${labeled}
            <p><b>Haiku said 8:</b> “Upper loop and lower loop both present, strokes outline opposite sides of the upper loop.”</p>
            <p>The lines in the drawing help people see what belongs together. Haiku does not get them. <a href="?demo=mnist#lab-prompt">Everything Haiku gets, word for word ${go}</a></p>
          </section>
          <section>
            <h4>The three messages with the tree</h4>
            <ol>${ASKED.map(([, exact, answer, other]) => `
              <li><q>${exact}</q><p><b>Haiku said ${answer}.</b>${other ? ` ${other}` : ''}</p></li>`).join('')}
            </ol>
            <p>This branch ends at 8. Each question goes out in a message of its own, with the picture. Haiku never sees the rest of the tree. Depending on the digit it takes one to six messages.</p>
          </section>
        </div>
      </details>`;

  const again = '<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="M5 7a8 8 0 1 1-1 8M5 3v5h5"/></svg>';
  const html = `
      <p class="topic-lede" data-reveal>Claude Haiku 5.5 reads one real handwritten 8 both ways. Without help, it saw a 2.</p>
      <div class="gt" data-reveal>${graph}${tree}
      </div>
      <div class="gt-foot" data-reveal><button type="button" class="gt-play">${again}<span>Play again</span></button>${words}
      </div>`;

  // Both sides play together once when they come into view, and again on the button. With reduced motion, or
  // without the observer, the finished pictures stand there from the start.
  function mount(host) {
    const pair = host.querySelector('.gt');
    const play = () => {
      pair.classList.remove('is-waiting', 'is-playing');
      void pair.offsetWidth; // Without this the browser sees no change and does not begin again.
      pair.classList.add('is-playing');
    };
    host.querySelector('.gt-play').addEventListener('click', play);
    if (window.rushShell?.still() !== false || !('IntersectionObserver' in window)) return;
    pair.classList.add('is-waiting');
    const seen = new IntersectionObserver((entries) => {
      if (!entries.some((one) => one.isIntersecting)) return;
      seen.disconnect();
      play();
    }, { rootMargin: '0px 0px -35% 0px' });
    seen.observe(pair);
  }

  window.rushGraphOrTree = { html, mount };
})();

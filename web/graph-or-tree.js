// How the knowledge graph differs from the decision tree, for the Overview (about.js): one real digit read
// both ways, side by side. With the graph Haiku gets one message and answers once. With the tree it gets one
// question at a time, and each answer picks the next one. What Haiku reads lights up: the whole cheat sheet in
// the same moment, but only one question of the tree, from which the digit travels on to the next.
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
  // When things happen, in milliseconds: the first question, how long one is read, the way from one to the next,
  // the end of the tree, the one answer to the sheet, and the whole round.
  const FIRST = 300, READ = 860, STEP = 1440, LAST = FIRST + 3 * STEP, ONCE = 1900, ROUND = LAST + 5400;
  const go = '<span aria-hidden="true">→</span>';
  // The moment at which a part comes in when the page plays the reading.
  const at = (moment) => `style="--at:${moment / 1000}"`;
  const digit = (alt) => `<img class="gt-digit" src="${PICTURES}digit.png" width="224" height="224" loading="lazy" alt="${alt}">`;
  const labeled = `<div class="gt-labeled" role="img" aria-label="27 small pictures of handwritten digits, each with its right answer">${[...LABELS].map((label, i) => `<i style="--col:${i % 9};--row:${Math.floor(i / 9)}">${label}</i>`).join('')}</div>`;
  const said = (words) => `<span class="ov-sr">Haiku’s answer: </span>${words}`;
  const side = (kind, title, count, night, caption, to) => `
        <article class="gt-side is-${kind}">
          <h3>${title} ${count}</h3>
          <div class="gt-night">
            ${night}
          </div>
          <p class="gt-caption">${caption}</p>
          <a class="gt-open" href="${to}"><img src="${PICTURES}${kind}.svg" width="681" height="578" loading="lazy" alt=""><span>See the ${kind}&nbsp;${go}</span></a>
        </article>`;

  const graph = side('graph', 'Knowledge graph', '<span class="gt-count">1 message</span>',
    `<div class="gt-ask has-sheet gt-part" ${at(FIRST)}>
              ${digit('A handwritten 8')}<p>${ASKED[0][0]}</p>
              <div class="gt-sheet">
                <h4>Cheat sheet</h4>
                <div class="gt-rule"><b>1 rule</b><i></i><i></i><i></i><i></i><i></i></div>
                <div><b>27 examples</b>${labeled}</div>
              </div>
            </div>
            <p class="gt-end gt-part" ${at(ONCE)}>${said('<b>8</b>')}</p>`,
    'Haiku gets everything at once and answers once.', '?demo=mnist#lab');

  // While the page plays, the number counts along.
  const tree = side('tree', 'Decision tree', '<span class="gt-count" data-first="1 message" data-then="2 messages">3 messages</span>',
    `<ol class="gt-turns" role="list">${ASKED.map(([short, , answer], i) => `
              <li ${at(FIRST + i * STEP)}><div class="gt-ask">${digit('')}<p>${short}</p></div><b class="gt-said">${said(answer)}</b></li>`).join('')}
            </ol>
            <p class="gt-end gt-part" ${at(LAST)}><span class="ov-sr">This branch ends at </span><b>8</b></p>`,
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

  // ---- the lights ---------------------------------------------------------------

  const VIOLET = '151,135,255', INK = '98,76,255', AMBER = '255,186,105', MINT = '70,238,190';
  const clamp = (v) => Math.max(0, Math.min(1, v));
  const smooth = (u) => { const v = clamp(u); return v * v * (3 - 2 * v); };
  // Comes up within `rise` and is gone at `to`.
  const swell = (t, from, rise, to, fall) => smooth(Math.min((t - from) / rise, (to - t) / fall));

  // Where a part stands in its picture, whatever moves at the moment.
  function place(night, part) {
    let x = 0, y = 0;
    for (let one = part; one && one !== night; one = one.offsetParent) {
      x += one.offsetLeft + (one === part ? 0 : one.clientLeft);
      y += one.offsetTop + (one === part ? 0 : one.clientTop);
    }
    const w = part.offsetWidth, h = part.offsetHeight, look = getComputedStyle(part);
    return { x, y, w, h, cx: x + w / 2, cy: y + h / 2, r: parseFloat(look.borderTopLeftRadius) || 0, edge: parseFloat(look.borderTopWidth) || 0 };
  }
  // A way as points, so that a light can follow it without asking for it again.
  const POINTS = 48;
  function way(d) {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', d);
    const length = path.getTotalLength();
    return Array.from({ length: POINTS + 1 }, (_, i) => { const p = path.getPointAtLength(length * i / POINTS); return [p.x, p.y]; });
  }
  function on(points, u) {
    const f = clamp(u) * POINTS, i = Math.min(POINTS - 1, Math.floor(f)), [a, b] = [points[i], points[i + 1]];
    return [a[0] + (b[0] - a[0]) * (f - i), a[1] + (b[1] - a[1]) * (f - i)];
  }

  function spot(pen, [x, y], r, rgb, bright) {
    const glow = pen.createRadialGradient(x, y, 0, x, y, r);
    glow.addColorStop(0, `rgba(${rgb},${bright})`);
    glow.addColorStop(1, `rgba(${rgb},0)`);
    pen.fillStyle = glow;
    pen.fillRect(x - r, y - r, r * 2, r * 2);
  }
  // A light at u on its way, with a tail behind it that still arrives after the light did.
  function light(pen, points, u, tail, r, colour) {
    if (u <= 0 || u >= 1 + tail) return;
    for (let s = 16; s > 0; s -= 1) {
      const f = 1 - s / 17, from = u - tail * s / 16, to = from + tail / 16;
      if (to <= 0 || from >= 1) continue;
      const a = on(points, from), b = on(points, to);
      pen.beginPath();
      pen.moveTo(a[0], a[1]);
      pen.lineTo(b[0], b[1]);
      pen.lineWidth = r * 2 * f + 0.4;
      pen.strokeStyle = `rgba(${colour(b[1])},${0.95 * f * f})`;
      pen.stroke();
    }
    if (u < 1) { const head = on(points, u); spot(pen, head, r * 6, colour(head[1]), 0.6); }
  }
  function outline(pen, { x, y, w, h, r }, rgb, bright) {
    if (!bright) return;
    for (const [wide, much] of [[16, 0.1], [8, 0.18], [2.5, 1]]) {
      pen.beginPath();
      pen.roundRect(x, y, w, h, r);
      pen.lineWidth = wide;
      pen.strokeStyle = `rgba(${rgb},${much * bright})`;
      pen.stroke();
    }
  }
  // An answer lands: a ring goes out from it, and with the last one some sparks.
  function burst(pen, { x, y, w, h, cx, cy }, f, rgb, sparks = 0) {
    if (f <= 0 || f >= 1) return;
    const far = 1 - (1 - f) ** 3, left = 1 - f, grow = (sparks ? 26 : 15) * far;
    pen.beginPath();
    pen.roundRect(x - grow, y - grow, w + grow * 2, h + grow * 2, h / 2 + grow);
    pen.lineWidth = 3 * left + 0.2;
    pen.strokeStyle = `rgba(${rgb},${0.9 * left})`;
    pen.stroke();
    for (let i = 0; i < sparks; i += 1) {
      const turn = i * 2.4, out = h / 2 + (20 + (i * 17) % 44) * far, long = 9 * left;
      pen.beginPath();
      pen.moveTo(cx + Math.cos(turn) * out, cy + Math.sin(turn) * out);
      pen.lineTo(cx + Math.cos(turn) * (out - long), cy + Math.sin(turn) * (out - long));
      pen.lineWidth = 1 + (i % 3) * 0.8;
      pen.strokeStyle = `rgba(${i % 3 ? rgb : '255,255,255'},${left})`;
      pen.stroke();
    }
  }

  // The graph: everything on the sheet lights up in the same moment and falls into one answer.
  function planGraph(night) {
    const box = place(night, night.querySelector('.gt-ask')), end = place(night, night.querySelector('.gt-end b'));
    // The label stands under its picture, in the same part.
    const pictures = [night.querySelector('.gt-digit'), ...night.querySelectorAll('.gt-labeled i')].map((one) => place(night, one)).map((one) => ({ ...one, h: one.w, cy: one.y + one.w / 2, r: one.r || 4 }));
    const lines = [...night.querySelectorAll('.gt-rule i')].filter((one) => one.offsetWidth).map((one) => place(night, one));
    const sheet = place(night, night.querySelector('.gt-sheet')), foot = box.y + box.h;
    const ways = [...pictures, ...lines].map((one) => way(`M${one.cx} ${one.cy}C${one.cx} ${foot + 8} ${end.cx} ${foot - 14} ${end.cx} ${end.y + 6}`));
    return { box, end, pictures, lines, ways, paper: sheet.y + sheet.h };
  }
  function paintGraph(pen, t, { box, end, pictures, lines, ways, paper }) {
    const lit = swell(t, FIRST + 340, 260, FIRST + 1500, 520);
    if (lit) {
      outline(pen, box, VIOLET, lit);
      for (const one of pictures) {
        pen.beginPath();
        pen.roundRect(one.x, one.y, one.w, one.h, one.r);
        pen.fillStyle = `rgba(${VIOLET},${0.28 * lit})`;
        pen.fill();
        for (const [wide, much] of [[6, 0.3], [2.2, 1]]) {
          pen.lineWidth = wide;
          pen.strokeStyle = `rgba(${INK},${much * lit})`;
          pen.stroke();
        }
      }
      pen.fillStyle = `rgba(${INK},${lit})`;
      for (const { x, y, w, h } of lines) { pen.beginPath(); pen.roundRect(x, y, w, h, h / 2); pen.fill(); }
    }
    const colour = (y) => (y < paper ? INK : MINT);
    ways.forEach((points, i) => light(pen, points, ((t - ONCE + 860 - (i * 53) % 150) / 760) ** 1.5 || 0, 0.42, 2.2, colour));
    burst(pen, end, (t - ONCE - 40) / 1000, MINT, 22);
  }

  // The digit on its way, with its frame and its glow in one picture. So it fades as a whole over the digit that
  // stands in the next question. Painted layer by layer, the black ground shines through and dims the white.
  const GLOW = 24;
  function traveler(picture, { w, r, edge }, rgb, k) {
    const canvas = document.createElement('canvas'), pen = canvas.getContext('2d');
    canvas.width = canvas.height = Math.ceil((w + GLOW * 2) * k);
    pen.setTransform(k, 0, 0, k, GLOW * k, GLOW * k);
    pen.beginPath();
    pen.roundRect(0, 0, w, w, r);
    pen.shadowColor = `rgba(${rgb},.9)`;
    pen.shadowBlur = 15 * k;
    pen.fill();
    pen.shadowBlur = 0;
    pen.imageSmoothingQuality = 'high';
    pen.drawImage(picture, edge, edge, w - edge * 2, w - edge * 2);
    pen.beginPath();
    pen.roundRect(edge / 2, edge / 2, w - edge, w - edge, r - edge / 2);
    pen.lineWidth = edge;
    pen.strokeStyle = '#e4dfff';
    pen.stroke();
    return canvas;
  }

  // The tree: one question is read, its answer lands, and the digit travels on to the next question.
  function planTree(night, k) {
    const end = place(night, night.querySelector('.gt-end b')), picture = night.querySelector('.gt-digit');
    const steps = [...night.querySelectorAll('.gt-turns li')].map((li) => ({ ask: place(night, li.querySelector('.gt-ask')), digit: place(night, li.querySelector('.gt-digit')), said: place(night, li.querySelector('.gt-said')) }));
    steps.forEach((one, i) => {
      const { ask, said } = one, to = steps[i + 1]?.digit || end, foot = ask.y + ask.h, below = said.y >= foot;
      one.answer = way(below ? `M${said.cx} ${foot}V${said.cy}` : `M${ask.x + ask.w} ${said.cy}H${said.cx}`);
      // Down out of the answer and back to the left, or on a phone straight to the left. Then into the next picture.
      const turn = below ? said.cy : (foot + (steps[i + 1]?.ask.y || end.y)) / 2, r = 13;
      const out = below ? `M${said.x} ${said.cy}` : `M${said.cx} ${said.y + said.h}V${turn - r}Q${said.cx} ${turn} ${said.cx - r} ${turn}`;
      one.on = way(`${out}H${to.cx + r}Q${to.cx} ${turn} ${to.cx} ${turn + r}V${to === end ? end.y + 9 : to.cy}`);
    });
    // Painted when it is first needed, because the picture itself can come in later.
    const painted = {}, flying = (rgb) => (picture.naturalWidth ? painted[rgb] ||= traveler(picture, steps[0].digit, rgb, k) : null);
    return { steps, end, flying };
  }
  function paintTree(pen, t, { steps, end, flying }) {
    steps.forEach(({ ask, digit, said, answer, on: next }, i) => {
      const since = t - FIRST - i * STEP, last = i === steps.length - 1;
      if (since < -200 || since > STEP + 600) return;
      outline(pen, ask, VIOLET, swell(since, -120, 220, READ + 420, 420));
      const read = since / (READ * 0.8);
      if (read > 0 && read < 1) {
        const words = digit.x + digit.w + 4, wide = ask.x + ask.w - words, x = words + wide * read, r = 54, sweep = pen.createLinearGradient(x - r, 0, x + r, 0);
        sweep.addColorStop(0, `rgba(${VIOLET},0)`);
        sweep.addColorStop(0.62, `rgba(${VIOLET},${0.55 * Math.sin(Math.PI * read)})`);
        sweep.addColorStop(1, `rgba(${VIOLET},0)`);
        pen.save();
        pen.beginPath();
        pen.roundRect(words, ask.y, wide, ask.h, ask.r);
        pen.clip();
        pen.fillStyle = sweep;
        pen.fillRect(x - r, ask.y, r * 2, ask.h);
        pen.restore();
      }
      light(pen, answer, (since - READ * 0.74) / (READ * 0.24), 0.7, 3, () => VIOLET);
      burst(pen, said, (since - READ) / 620, AMBER);
      const go = (since - READ - 70) / (STEP - READ - 70), head = smooth(go), rgb = last ? MINT : AMBER;
      if (go <= 0 || go >= 1.4) return;
      light(pen, next, go < 1 ? head : 1 + (go - 1), 0.4, 4, () => rgb);
      const picture = flying(rgb), [x, y] = on(next, head), size = (digit.w + GLOW * 2) * (last ? 0.72 - 0.36 * head : 0.5 + 0.5 * head);
      // The picture in the next question takes over from it.
      pen.globalAlpha = clamp(last ? (1 - go) / 0.12 : (1.36 - go) / 0.3) * clamp(go / 0.1);
      if (picture) pen.drawImage(picture, x - size / 2, y - size / 2, size, size);
      pen.globalAlpha = 1;
    });
    burst(pen, end, (t - LAST) / 1000, MINT, 22);
  }

  // One canvas over each picture. They paint only while someone can see them.
  function lights(pair) {
    const still = () => window.rushShell.still();
    const pictures = [...pair.querySelectorAll('.gt-night')].map((night, i) => {
      const canvas = document.createElement('canvas');
      canvas.className = 'gt-lights';
      canvas.setAttribute('aria-hidden', 'true');
      night.append(canvas);
      return { night, canvas, pen: canvas.getContext('2d'), k: 1, plan: null, make: i ? planTree : planGraph, paint: i ? paintTree : paintGraph };
    }).filter((one) => one.pen?.roundRect); // An older browser plays the reading without the lights.
    let began = 0, seen = false, frame = 0;
    const clear = ({ canvas, pen }) => { pen.setTransform(1, 0, 0, 1, 0, 0); pen.clearRect(0, 0, canvas.width, canvas.height); };
    const fit = () => pictures.forEach((one) => {
      const w = one.night.clientWidth, h = one.night.clientHeight;
      one.k = Math.min(2, window.devicePixelRatio || 1);
      one.canvas.width = Math.round(w * one.k);
      one.canvas.height = Math.round(h * one.k);
      one.plan = w ? one.make(one.night, one.k) : null;
    });
    function draw() {
      frame = 0;
      pictures.forEach(clear);
      if (!seen || still()) return;
      const t = (performance.now() - began) % ROUND;
      for (const { pen, k, plan, paint } of pictures) {
        if (!plan) continue;
        pen.setTransform(k, 0, 0, k, 0, 0);
        paint(pen, t, plan);
      }
      frame = window.requestAnimationFrame(draw);
    }
    const wake = () => { if (!frame && seen) frame = window.requestAnimationFrame(draw); };
    new ResizeObserver(fit).observe(pair);
    return { start() { fit(); began = performance.now(); wake(); }, see(now) { seen = now; wake(); } };
  }

  // Both sides play together when they first come into view, and again on the button. After that the finished
  // pictures stay, and only the lights go round. With reduced motion, or without the observers, there are no
  // lights and the finished pictures stand there from the start.
  function mount(host) {
    const pair = host.querySelector('.gt');
    if (window.rushShell?.still() !== false || !window.IntersectionObserver || !window.ResizeObserver) return;
    const glow = lights(pair);
    let played = false;
    const play = () => {
      played = true;
      pair.classList.remove('is-waiting', 'is-playing');
      void pair.offsetWidth; // Without this the browser sees no change and does not begin again.
      pair.classList.add('is-playing');
      glow.start();
    };
    host.querySelector('.gt-play').addEventListener('click', play);
    pair.classList.add('is-waiting');
    new IntersectionObserver((entries) => {
      const seen = entries.at(-1).isIntersecting;
      glow.see(seen);
      if (seen && !played) play();
    }, { rootMargin: '0px 0px -35% 0px' }).observe(pair);
  }

  window.rushGraphOrTree = { html, mount };
})();

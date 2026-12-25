// Browser check of the two pictures under "Graph or tree" on the Overview while they play. The graph has its
// one answer before the tree has its second, each part of the tree comes after the one that leads to it, and
// nothing goes dark again, not even for a moment when the digit on its way lands on the one in the next question.
// The lights are painted only while someone can see them, and never when motion is reduced.
// Run against a local server. Every request other than a GET to this server is refused.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/graph-or-tree-film.cjs
'use strict';
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);
const PARTS = '.gt-ask.has-sheet, .gt-turns li, .gt-said, .gt-end';

// Runs before the page: counts how often the lights are painted, and lets `landing` hold their clock.
function prepare() {
  const clear = CanvasRenderingContext2D.prototype.clearRect, now = performance.now.bind(performance);
  window.paints = 0;
  window.held = null;
  performance.now = () => window.held ?? now();
  CanvasRenderingContext2D.prototype.clearRect = function count(...box) {
    if (this.canvas.className === 'gt-lights') window.paints += 1;
    return clear.apply(this, box);
  };
}

// Runs in the page. Plays once, and says for each part when it was all there and how often it went dark again.
function film(parts) {
  return new Promise(done => {
    const pair = document.querySelector('.gt'), all = [...pair.querySelectorAll(parts)];
    const seen = all.map(() => ({ at: 0, dark: 0, light: 0 })), lit = new Set();
    document.querySelector('.gt-play').click();
    const began = performance.now();
    const read = () => {
      const now = performance.now() - began;
      all.forEach((part, i) => {
        const light = Number(getComputedStyle(part).opacity), one = seen[i];
        if (light < one.light - 0.02) one.dark += 1;
        if (light > 0.99 && !one.at) one.at = now;
        one.light = light;
      });
      pair.querySelectorAll('.gt-lights').forEach((canvas, i) => {
        if (!lit.has(i) && canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data.some((v, j) => j % 4 === 3 && v > 120)) lit.add(i);
      });
      if (now < 5600) requestAnimationFrame(read);
      else done({ seen, lit: lit.size, moving: pair.getAnimations({ subtree: true }).filter(one => one.playState === 'running').length });
    };
    requestAnimationFrame(read);
  });
}

// Runs in the page, with the clock of the lights held. The digit lands on the second and on the third question
// at the times that `lands` names, and fades there. How bright do the white strokes of the picture below it stay
// at their darkest moment? 1 is as bright as without it.
async function landing(lands) {
  const night = document.querySelector('.is-tree .gt-night'), home = night.getBoundingClientRect(), lights = night.querySelector('.gt-lights'), k = lights.width / home.width;
  const drawn = () => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
  const below = [...night.querySelectorAll('.gt-digit')].slice(1).map(picture => {
    const box = picture.getBoundingClientRect(), edge = parseFloat(getComputedStyle(picture).borderTopWidth), size = Math.round((box.width - edge * 2) * k);
    const pen = Object.assign(document.createElement('canvas'), { width: size, height: size }).getContext('2d');
    pen.imageSmoothingQuality = 'high';
    pen.drawImage(picture, 0, 0, size, size);
    return { at: [(box.left + edge - home.left) * k, (box.top + edge - home.top) * k, size, size].map(Math.round), own: pen.getImageData(0, 0, size, size).data };
  });
  window.held = 0;
  document.querySelector('.gt-play').click();
  const darkest = [];
  for (const [i, { at, own }] of below.entries()) {
    let least = 1;
    for (let t = lands[i]; t <= lands[i] + 240; t += 10) {
      window.held = t;
      await drawn();
      const over = lights.getContext('2d').getImageData(...at).data;
      let all = 0, left = 0;
      for (let j = 0; j < own.length; j += 4) {
        const a = over[j + 3] / 255;
        all += own[j] ** 2;
        left += own[j] * (over[j + 2] * a + own[j] * (1 - a)); // Blue, which the amber light has the least of.
      }
      least = Math.min(least, left / all);
    }
    darkest.push(least);
  }
  window.held = null;
  return darkest;
}

(async () => {
  const browser = await chromium.launch();
  const open = async (width, reducedMotion) => {
    const phone = width < 600, errors = [];
    const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, isMobile: phone, hasTouch: phone, deviceScaleFactor: phone ? 3 : 1, reducedMotion });
    await context.addInitScript(prepare);
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => (route.request().method() === 'GET' && new URL(route.request().url()).origin === origin ? route.continue() : route.abort()));
    await page.goto(`${origin}/web/?demo=mnist#about-graph-tree`, { waitUntil: 'load' });
    await page.locator('#about-graph-tree .gt').waitFor({ timeout: 30000 });
    return { page, errors, close: () => context.close() };
  };
  try {
    await Promise.all([390, 1366].map(async width => {
      const { page, errors, close } = await open(width, 'no-preference');
      await page.locator('.gt.is-playing').waitFor();
      const { seen, lit, moving } = await page.evaluate(film, PARTS);
      const [sheet, graphEnd, q1, a1, q2, a2, q3, a3, treeEnd] = seen.map(one => one.at);
      assert.ok(seen.every(one => one.at), `${width}: every part comes in`);
      assert.deepEqual([q1, a1, q2, a2, q3, a3, treeEnd].map((at, i, all) => !i || at > all[i - 1]), Array(7).fill(true), `${width}: question, answer, question, in turn`);
      assert.ok(sheet < graphEnd && graphEnd < a2 && graphEnd < treeEnd, `${width}: one answer to the whole sheet, long before the tree is done`);
      assert.equal(seen.reduce((sum, one) => sum + one.dark, 0), 0, `${width}: what is there stays there`);
      assert.equal(moving, 0, `${width}: the parts come to rest`);
      assert.equal(lit, 2, `${width}: both pictures have their lights`);
      const darkest = Math.min(...await page.evaluate(landing, [1740, 3180]));
      assert.ok(darkest > 0.85, `${width}: the 8 in the next question does not blink when the digit lands on it (${Math.round(darkest * 100)}% as bright)`);
      const painted = async () => { const before = await page.evaluate(() => window.paints); await page.waitForTimeout(500); return (await page.evaluate(() => window.paints)) - before; };
      assert.ok(await painted() > 10, `${width}: the lights go round`);
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.waitForTimeout(400);
      assert.equal(await painted(), 0, `${width}: and rest out of sight`);
      assert.deepEqual(errors, []);
      console.log(`${width}: one answer after ${(graphEnd / 1000).toFixed(1)} s, the tree's after ${(treeEnd / 1000).toFixed(1)} s, nothing goes dark, and the 8 stays ${Math.round(darkest * 100)}% as bright through a landing`);
      await close();
    }));
    const { page, errors, close } = await open(390, 'reduce');
    await page.waitForTimeout(800);
    assert.deepEqual(await page.locator('.gt').evaluate((pair, parts) => [pair.querySelectorAll('.gt-lights').length, pair.getAnimations({ subtree: true }).length, [...pair.querySelectorAll(parts)].filter(part => getComputedStyle(part).opacity !== '1').length], PARTS), [0, 0, 0]);
    assert.equal(await page.locator('.gt-play').isVisible(), false);
    assert.deepEqual(errors, []);
    console.log('reduced motion: the finished pictures, no lights');
    await close();
  } finally { await browser.close(); }
})().catch(error => { console.error(error.message); process.exitCode = 1; });

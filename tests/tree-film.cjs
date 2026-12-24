// Browser check that "Watch it grow" of the decision tree is one smooth film. Until 24 December 2026 every
// step switched the whole tree off and faded it in again, and its size changed at once.
// Run against a local server that has the trees Prompt lab opens on. It reads every frame that is drawn.
// Every request other than a GET to this server is refused.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/tree-film.cjs
'use strict';
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);

// Runs in the page. One entry for each frame: the step, and for each node its light and its place on the screen.
function film() {
  return new Promise(done => {
    const play = document.querySelector('#tvPlay'), steps = document.querySelector('#tvSteps'), canvas = document.querySelector('#policy-tree .tv-canvas');
    const frames = [];
    let still = 0;
    const read = now => {
      const box = canvas.getBoundingClientRect(), nodes = {};
      canvas.querySelectorAll('g.tv-node:not(.is-leaving)').forEach(group => {
        const at = group.querySelector('.tv-node-shape').getBoundingClientRect();
        nodes[group.__data__.id] = [Number(getComputedStyle(group).opacity), at.left + at.width / 2 - box.left, at.top + at.height / 2 - box.top];
      });
      frames.push({ now, step: Number(steps.value), height: box.height, nodes });
      // Half a second after the last step it is over.
      still = play.getAttribute('aria-pressed') === 'true' ? now : still;
      if (now - still > 700) done(frames); else requestAnimationFrame(read);
    };
    play.click();
    still = performance.now();
    requestAnimationFrame(read);
  });
}

(async () => {
  const browser = await chromium.launch();
  try {
    await Promise.all([['mnist', 390], ['mnist', 1366], ['genai', 390], ['genai', 1366]].map(async ([demo, width]) => {
      const phone = width < 600, name = `${demo} at ${width}`;
      const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, isMobile: phone, hasTouch: phone, reducedMotion: 'no-preference' });
      const page = await context.newPage(), errors = [];
      page.on('pageerror', error => errors.push(error.message));
      await page.route('**/*', route => (route.request().method() === 'GET' && new URL(route.request().url()).origin === origin ? route.continue() : route.abort()));
      await page.goto(`${origin}/web/?demo=${demo}#policy-tree`, { waitUntil: 'load' });
      await page.locator('#tvSvg g.tv-node').first().waitFor({ timeout: 30000 });
      await page.waitForTimeout(1500);
      const last = await page.locator('#tvSvg g.tv-node').count();
      const frames = await page.evaluate(film), steps = new Set(frames.map(frame => frame.step));
      assert.ok(steps.size >= 3, `${name}: the film has at least three steps`);
      let dark = 0, jumps = 0;
      for (let i = 1; i < frames.length; i += 1) {
        const [a, b] = [frames[i - 1], frames[i]], stay = Object.keys(b.nodes).filter(id => a.nodes[id]);
        if (!stay.length) continue;
        if (stay.some(id => b.nodes[id][0] < a.nodes[id][0] - 0.02)) dark += 1;
        // A step begins slowly. If its first frame already moves half of the nodes far, the picture jumped.
        const far = stay.map(id => Math.hypot(b.nodes[id][1] - a.nodes[id][1], b.nodes[id][2] - a.nodes[id][2])).sort((x, y) => x - y)[stay.length >> 1];
        if (b.step !== a.step && b.now - a.now < 40 && far > 8) jumps += 1;
      }
      assert.equal(dark, 0, `${name}: what stays on the screen keeps its light`);
      assert.equal(jumps, 0, `${name}: no step begins with a jump`);
      const heights = new Set(frames.map(frame => Math.round(frame.height)));
      assert.equal(heights.size, 1, `${name}: the stage keeps its height`);
      assert.equal(await page.locator('#tvSvg g.tv-node').count(), last, `${name}: the film ends on the whole tree, and nothing left out stays behind`);
      assert.equal(await page.locator('#tvSvg [opacity]').count(), 0, `${name}: nothing stays half visible`);
      assert.deepEqual(errors, []);
      console.log(`${name}: ${steps.size} steps, ${frames.length} frames, smooth`);
      await context.close();
    }));
  } finally { await browser.close(); }
})().catch(error => { console.error(error.message); process.exitCode = 1; });

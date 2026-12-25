// Browser check that the reader keeps the place on the Overview. Where the experiments stand comes in after the page
// has loaded, above most of it. The address of a part, a reader who scrolls on before that, and the browser's Back
// from a drawing all have to come out right. After Back the Run form still has its own drafter.
// Run against a local server. Every request other than a GET to this server is refused.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/overview-place.cjs
'use strict';
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);
const PART = '#about-graph-tree';
const place = page => page.locator(PART).evaluate(part => part.getBoundingClientRect().top);
const near = (now, then, what) => assert.ok(Math.abs(now - then) <= 4, `${what}: at ${now.toFixed(0)}, not at ${then.toFixed(0)}`);

(async () => {
  const browser = await chromium.launch();
  // Each page waits for the answer about the studies until the test lets it in. A page that is left again is opened with
  // motion, as for most readers: the browser stops emulating less motion while it leaves, and that alone moves the page.
  const open = async (width, reducedMotion = 'reduce') => {
    const phone = width < 600, errors = [], waiting = [];
    const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, isMobile: phone, hasTouch: phone, reducedMotion });
    // Where the part stood when its link was tapped. The browser of the test can scroll a little to reach the link.
    await context.addInitScript(part => addEventListener('click', () => sessionStorage.setItem('left', document.querySelector(part).getBoundingClientRect().top), true), PART);
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => {
      const { origin: from, pathname } = new URL(route.request().url());
      if (route.request().method() !== 'GET' || from !== origin) return route.abort();
      if (pathname === '/api/studies') return waiting.push(route);
      return route.continue();
    });
    return {
      page,
      // A page slides in by a few pixels when it opens. What counts is where it stands after that.
      async loaded(way) {
        await way();
        await page.waitForTimeout(400);
        await page.waitForFunction(() => document.getAnimations().every(one => one.animationName !== 'ui-view-in' || one.playState === 'finished'));
        return place(page);
      },
      async listed() {
        await Promise.all(waiting.splice(0).map(route => route.continue().catch(() => {}))); // One can be of a page that is gone.
        await page.waitForFunction(() => document.querySelector('#introExperiments').childElementCount);
        await page.waitForTimeout(300);
        return place(page);
      },
      async close() { assert.deepEqual(errors, []); await context.close(); }
    };
  };
  try {
    for (const width of [320, 390, 1440]) {
      const to = (page, address) => () => page.goto(origin + address, { waitUntil: 'load' });
      // By its address, for a reader who stays and for two who scroll on before the list is in.
      for (const move of [null, page => page.mouse.wheel(0, 500), page => page.keyboard.press('PageDown')]) {
        const { page, loaded, listed, close } = await open(width), stood = await loaded(to(page, '/web/?demo=mnist' + PART));
        await page.mouse.move(150, 300);
        const read = move ? await loaded(() => move(page)) : stood;
        assert.ok(!move || read < stood - 200, `${width}: the page scrolls`);
        near(await listed(), read, `${width}: ${move ? 'a reader who scrolled on' : 'the part that the address names'} stays`);
        await close();
      }
      // Back from a drawing. Without a dataset in its address the page then shows that of the drawing.
      for (const [address, drawing] of [['/web/', '#lab'], ['/web/?demo=mnist', '#policy-tree'], ['/web/?demo=mnist' + PART, '#lab']]) {
        const { page, loaded, listed, close } = await open(width, 'no-preference'), what = `${width}: Back from ${drawing} to ${address}`;
        await loaded(to(page, address));
        await listed();
        await page.locator(`.gt-open[href="?demo=mnist${drawing}"]`).click();
        await page.locator('body.view-lab #labWay:visible').waitFor();
        const back = await loaded(() => page.goBack({ waitUntil: 'load' })), left = Number(await page.evaluate(() => sessionStorage.getItem('left')));
        near(back, left, what);
        near(await listed(), left, `${what}, with the list`);
        assert.equal(await page.locator('#experimentDrafterModel').inputValue(), 'openai/gpt-6.3-astra-medium', `${what}: the Run form has its own drafter`);
        await close();
      }
      // From one drawing to the other before the list is in again. The request for it breaks off, and nothing may move then.
      for (const address of ['/web/', '/web/?demo=genai']) {
        const { page, loaded, listed, close } = await open(width, 'no-preference'), what = `${width}: Back twice in a hurry to ${address}`;
        await loaded(to(page, address));
        await listed();
        for (const drawing of ['#lab', '#policy-tree']) {
          await page.locator(`.gt-open[href="?demo=mnist${drawing}"]`).click();
          await page.locator('body.view-lab #labWay:visible').waitFor();
          near(await loaded(() => page.goBack({ waitUntil: 'load' })), Number(await page.evaluate(() => sessionStorage.getItem('left'))), `${what}, from ${drawing}`);
        }
        near(await listed(), Number(await page.evaluate(() => sessionStorage.getItem('left'))), `${what}, with the list`);
        await close();
      }
      // Nothing moves a page that is at its top.
      const { page, loaded, listed, close } = await open(width);
      await loaded(to(page, '/web/?demo=mnist#findings'));
      await listed();
      assert.equal(await page.evaluate(() => window.scrollY), 0, `${width}: Findings opens at its top`);
      await close();
      console.log(`${width}: the address, a reader who scrolls on early, Back from both drawings, twice in a hurry too, and Findings keep their place`);
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error.message); process.exitCode = 1; });

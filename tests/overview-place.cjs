// Browser check that the reader keeps the place on the Overview. Where the experiments stand comes in after the page
// has loaded, above most of it. The address of a part, a reader who scrolls on before that, and the browser's Back
// from a drawing all have to come out right. After Back the Run form still has its own drafter. The same goes for
// Findings, where everything comes in late: its last part by its address and its link, Back and Reload, and Back from the
// archived side test, which is the same dataset with a Findings page of its own. A slide or a slow machine changes nothing.
// Run against a local server. Every request other than a GET to this server is refused.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/overview-place.cjs
'use strict';
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);
const PART = '#about-graph-tree', LAST = '#escalation';
const place = (page, part = PART) => page.locator(part).evaluate(el => el.getBoundingClientRect().top);
const near = (now, then, what) => assert.ok(Math.abs(now - then) <= 4, `${what}: at ${now.toFixed(0)}, not at ${then.toFixed(0)}`);

(async () => {
  const browser = await chromium.launch();
  // Each page waits for the answer about the studies until the test lets it in. A page that is left again is opened with
  // motion, as for most readers: the browser stops emulating less motion while it leaves, and that alone moves the page.
  const open = async (width, reducedMotion = 'reduce', safari = false) => {
    const phone = width < 600, errors = [], waiting = [];
    const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, isMobile: phone, hasTouch: phone, reducedMotion });
    // Where the part stood when its link was tapped. The browser of the test can scroll a little to reach the link.
    await context.addInitScript(part => addEventListener('click', () => sessionStorage.setItem('left', document.querySelector(part).getBoundingClientRect().top), true), PART);
    // Safari does not move along by itself when something comes in above the reader's place.
    if (safari) await context.addInitScript(() => { const css = new CSSStyleSheet(); css.replaceSync('* {overflow-anchor:none !important}'); document.adoptedStyleSheets = [css]; });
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
      async loaded(way, part) {
        await way();
        await page.waitForTimeout(400);
        await page.waitForFunction(() => document.getAnimations().every(one => one.animationName !== 'ui-view-in' || one.playState === 'finished'));
        return place(page, part);
      },
      async listed(part, area) {
        for (let turn = 0; turn < 100 && !waiting.length; turn++) await page.waitForTimeout(50); // The page asks about when it has loaded.
        await Promise.all(waiting.splice(0).map(async route => { // One can be of a page that is gone.
          if (!area) return route.continue().catch(() => {});
          const answer = await route.fetch(), text = await answer.text();
          return route.fulfill({ response: answer, body: text.includes(area) ? text : text.replaceAll('MNIST_Digits', area) });
        }));
        await page.waitForFunction(area => area ? !document.querySelector('#studyStanding > [role=status]') : document.querySelector('#introExperiments').childElementCount, area);
        await page.waitForTimeout(300);
        return place(page, part);
      },
      async close() { assert.deepEqual(errors, []); await context.close(); }
    };
  };
  try {
    await Promise.all([320, 390, 1440].map(async width => {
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
      // Back from a drawing. The page shows its own dataset again, not that of the drawing, also when it was opened without one in its address.
      for (const [address, drawing] of [['/web/', '#lab'], ['/web/?demo=mnist', '#policy-tree'], ['/web/?demo=mnist' + PART, '#lab']]) {
        const { page, loaded, listed, close } = await open(width, 'no-preference'), what = `${width}: Back from ${drawing} to ${address}`;
        const dataset = () => page.locator('[data-demo-id][aria-pressed=true]').first().getAttribute('data-demo-id');
        await loaded(to(page, address));
        await listed();
        const first = await dataset();
        await page.locator(`.gt-open[href="?demo=mnist${drawing}"]`).click();
        await page.locator('body.view-lab #labWay:visible').waitFor();
        const back = await loaded(() => page.goBack({ waitUntil: 'load' })), left = Number(await page.evaluate(() => sessionStorage.getItem('left')));
        assert.equal(await dataset(), first, `${what}: the same dataset`);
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
      // On Findings all studies come in above the last part. It stays for a reader who came by its address, and lets go of one who moves on.
      for (const move of [null, page => page.mouse.wheel(0, -300)]) {
        const { page, loaded, listed, close } = await open(width, 'reduce', true), stood = await loaded(to(page, '/web/?demo=mnist' + LAST), LAST);
        assert.ok(stood > 0 && stood < 160, `${width}: the address opens the last part of Findings, at ${stood.toFixed(0)}`);
        await page.mouse.move(150, 300);
        const read = move ? await loaded(() => move(page), LAST) : stood;
        near(await listed(LAST), read, `${width}: ${move ? 'a reader who scrolled back from the last part' : 'the last part of Findings'} stays`);
        if (!move) {
          await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
          near(await loaded(() => page.locator(`#findingsParts a[href="${LAST}"]`).click(), LAST), stood, `${width}: the link at the top leads there`);
        }
        await close();
      }
      // Reload, and Back from the other dataset, come out where the reader was: in the middle of Findings and at its end.
      for (const top of [600, 1e6]) {
        const { page, loaded, listed, close } = await open(width, 'no-preference'), spot = () => page.evaluate(() => window.scrollY);
        await loaded(to(page, '/web/?demo=mnist#findings'));
        await listed();
        await page.evaluate(to => window.scrollTo({ top: to, behavior: 'instant' }), top);
        const left = await spot();
        for (const [way, go] of [['Reload', () => page.reload()], ['Back', async () => { await page.goto(origin + '/web/?demo=genai#findings'); await page.goBack(); }]]) {
          await loaded(go);
          near(await spot(), left, `${width}: ${way} on Findings`);
          await listed();
          near(await spot(), left, `${width}: ${way} on Findings, with the studies`);
        }
        await close();
      }
      // The browser must not go by an element that still slides in, but by the plain height. Here a slide takes a minute,
      // so that a reader always comes back during one.
      for (const [address, top] of [['/web/?demo=mnist#findings', 300], ['/web/?demo=mnist', 4000], ['/web/?demo=mnist', 6400]]) {
        const { page, listed, close } = await open(width, 'no-preference'), spot = () => page.evaluate(() => window.scrollY);
        const over = async () => { await page.waitForTimeout(300); await page.evaluate(() => document.getAnimations().filter(one => one.effect.getComputedTiming().endTime < 1e6).forEach(one => one.finish())); };
        await page.addInitScript(() => { const css = new CSSStyleSheet(); css.replaceSync(':root {--slow:60s !important}'); document.adoptedStyleSheets = [css]; });
        await page.goto(origin + address);
        await listed();
        await page.evaluate(to => window.scrollTo({ top: to, behavior: 'instant' }), top);
        await over();
        const left = await spot(), back = async () => { await page.goto(origin + '/web/?demo=genai#findings'); await page.goBack(); };
        for (const [way, go] of [['Reload', () => page.reload()], ['Back', back], ['Back for one who left during it, too,', async () => { await page.reload(); await listed(); await back(); }]]) {
          await go();
          await over();
          near(await spot(), left, `${width}: ${way} during a slide on ${address}`);
          await listed();
        }
        await page.waitForFunction(() => !document.documentElement.style.overflowAnchor); // The text holds its place again.
        await close();
      }
      // A machine eight times slower shows the last part of Findings before the page has loaded. One Reload in three went
      // wrong there on the host.
      if (width === 390) {
        const { page, listed, close } = await open(width, 'no-preference'), spot = () => page.evaluate(() => window.scrollY);
        await page.goto(origin + '/web/?demo=mnist#findings');
        await listed();
        await page.evaluate(() => window.scrollTo({ top: 1e6, behavior: 'instant' }));
        const left = await spot();
        await (await page.context().newCDPSession(page)).send('Emulation.setCPUThrottlingRate', { rate: 8 });
        for (let turn = 1; turn <= 5; turn++) {
          await page.reload();
          await listed();
          near(await spot(), left, `${width}: Reload ${turn} at the end of Findings on a slow machine`);
        }
        await close();
      }
      // The side test shows its own result alone, with no room kept free for the parts of the digits. A server without its
      // records gets some here, or the page would say no more than that nothing has finished.
      {
        const { page, loaded, listed, close } = await open(width, 'no-preference'), spot = () => page.evaluate(() => window.scrollY);
        await loaded(to(page, '/web/?demo=mnist#findings'));
        await listed();
        await page.evaluate(() => window.scrollTo({ top: 1e6, behavior: 'instant' }));
        const left = await spot();
        await loaded(() => page.goto(origin + '/web/?demo=mnist&task=flag#findings'));
        await listed('#findings', 'Flagged_Digits');
        assert.deepEqual(await page.evaluate(() => ['findingsParts', 'otherWays', 'escalation'].filter(id => document.getElementById(id).offsetHeight)), [], `${width}: the side test shows nothing of the digits' other parts`);
        assert.ok(await page.locator('#studyStanding > article').count(), `${width}: the side test shows its own result`);
        await loaded(() => page.goBack());
        near(await spot(), left, `${width}: Back from the side test to Findings`);
        await listed();
        near(await spot(), left, `${width}: Back from the side test to Findings, with the studies`);
        await close();
      }
      // Nothing moves a page that is at its top.
      const { page, loaded, listed, close } = await open(width);
      await loaded(to(page, '/web/?demo=mnist#findings'));
      await listed();
      assert.equal(await page.evaluate(() => window.scrollY), 0, `${width}: Findings opens at its top`);
      await close();
      console.log(`${width}: the address, a reader who scrolls on early, Back from both drawings, twice in a hurry too, Findings and its last part, Reload and Back there keep their place`);
    }));
  } finally { await browser.close(); }
})().catch(error => { console.error(error.message); process.exitCode = 1; });

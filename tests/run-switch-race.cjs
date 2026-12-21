// Browser check that a fast switch between runs ends on the run picked last. The page used to show
// whichever run's record arrived last, so a slow answer for the first pick replaced the second.
// Run against a local server with the MNIST runs of a clone. It never starts a job: every request
// other than a GET to this server is refused.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/run-switch-race.cjs
'use strict';
const assert = require('node:assert/strict');
let playwright;
try { playwright = require('playwright'); }
catch { playwright = require(process.env.HOME + '/.npm/_npx/bbb8a2c4738e2b0c/node_modules/playwright'); }
const { chromium } = playwright;

const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 } })).newPage();
    let slow = '';
    await page.route('**/*', async route => {
      const request = route.request();
      const url = new URL(request.url());
      if (request.method() !== 'GET' || url.origin !== origin) return route.abort();
      if (slow && url.pathname === '/api/experiments/' + slow) await new Promise(resolve => setTimeout(resolve, 1500));
      return route.continue();
    });
    await page.goto(origin + '/web/?demo=mnist#lab-history', { waitUntil: 'load' });
    await page.waitForFunction(() => window.rushRunAudit?.run(), null, { timeout: 15000 });
    const ids = await page.evaluate(() => [...document.querySelectorAll('#experimentSelect option')].map(o => o.value).filter(Boolean));
    const current = await page.evaluate(() => window.rushRunAudit.run().experiment_id);
    const others = ids.filter(id => id !== current);
    if (others.length < 2) {
      console.log('skipped: needs three runs in the picker, found', ids.length);
      return;
    }
    const [first, last] = others;
    slow = first;
    await page.evaluate(([a, b]) => {
      const select = document.querySelector('#experimentSelect');
      for (const id of [a, b]) {
        select.value = id;
        select.dispatchEvent(new Event('change'));
      }
    }, [first, last]);
    await page.waitForTimeout(3000);
    const seen = await page.evaluate(() => ({ run: window.rushRunAudit.run().experiment_id, field: document.querySelector('#experimentSelect').value }));
    assert.equal(seen.field, last);
    assert.equal(seen.run, last, `picked ${last} last, the page shows ${seen.run} (the slow first pick was ${first})`);
    console.log(`fast switch ${first} then ${last}: the page shows ${seen.run}`);
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});

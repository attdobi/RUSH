// Browser check that the Prompt lab's graph opens on the picked run's own policy version, even when
// that run's final version is not the area's newest and the version list arrives late. The page used
// to load the newest version once the catalog came in, under a ledger that named an older one.
// Run against a local server with the MNIST runs of a clone. It never starts a job: every request
// other than a GET to this server is refused.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/graph-follows-run.cjs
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
    for (const hash of ['lab-history', 'loop', 'lab']) {
      const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 } })).newPage();
      let dropped = '';
      await page.route('**/*', async route => {
        const request = route.request();
        const url = new URL(request.url());
        if (request.method() !== 'GET' || url.origin !== origin) return route.abort();
        // Leave out the newest MNIST run (in a clone it ends on the newest version), so the run
        // the page picks by default ends on an older one.
        if (/^\/api\/experiments$/.test(url.pathname)) {
          const response = await route.fetch();
          const body = await response.json();
          const runs = Array.isArray(body) ? body : body.experiments || body.items || [];
          const newest = runs.find(run => !run.area || run.area === 'MNIST_Digits');
          dropped = newest ? String(newest.experiment_id || newest.id || '') : '';
          const rest = list => list.filter(run => String(run.experiment_id || run.id || '') !== dropped);
          if (Array.isArray(body)) return route.fulfill({ response, json: rest(body) });
          for (const key of Object.keys(body)) if (Array.isArray(body[key])) body[key] = rest(body[key]);
          return route.fulfill({ response, json: body });
        }
        // Hold the version list back, so the run's version is set before the graph starts.
        if (url.pathname === '/api/policy/versions') await new Promise(resolve => setTimeout(resolve, 1500));
        return route.continue();
      });
      await page.goto(origin + '/web/?archive=1&demo=mnist#' + hash, { waitUntil: 'load' });
      await page.waitForFunction(() => window.rushRunAudit?.run() && window.rushPolicyGraph?.version, null, { timeout: 15000 });
      await page.waitForTimeout(4000);
      const seen = await page.evaluate(() => {
        const run = window.rushRunAudit.run();
        const cycles = (run.cycles || []).filter(c => typeof c.k === 'number' && c.status !== 'open');
        let final = run.base_version || 'v0.1';
        cycles.forEach(c => { if (c.status === 'accepted' && c.new_version) final = c.new_version; });
        const options = [...document.querySelectorAll('#policyGraphVersion option')].map(o => o.value);
        return { run: run.run_number, final, shown: window.rushPolicyGraph.version, field: document.querySelector('#policyGraphVersion').value, newest: options[options.length - 1] };
      });
      if (seen.final === seen.newest) {
        console.log(hash, 'skipped: the default run after', dropped, 'also ends on the newest version', seen.newest);
        continue;
      }
      assert.equal(seen.shown, seen.final, `${hash}: run #${seen.run} ends on ${seen.final}, the graph shows ${seen.shown}`);
      assert.equal(seen.field, seen.final);
      console.log(hash, `run #${seen.run}: the graph shows ${seen.shown}, not the newest ${seen.newest}`);
      // The page asks for the list of runs again and again, so one answer can still be on its way.
      await page.unrouteAll({ behavior: 'ignoreErrors' });
      await page.context().close();
    }
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});

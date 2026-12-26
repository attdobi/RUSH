// Opens the site while the network loses the first turn of every script, style, reading request and picture, and
// compares the pages with the same ones without a loss. Needs a server with the site's data.
//
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/lost-requests.cjs
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;

(async () => {
  const browser = await chromium.launch();
  // What a reader finds on the page once it has come to rest.
  const visit = async (address, losing) => {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
    const page = await context.newPage(), turns = new Map(), errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.route('**/*', async (route) => {
      const request = route.request(), url = new URL(request.url());
      if (request.method() !== 'GET') return route.abort();
      const turn = (turns.get(request.url()) || 0) + 1;
      turns.set(request.url(), turn);
      if (!losing || turn > 1 || request.resourceType() === 'document') return route.continue();
      // Half of them end with an answer of the network, the others with none.
      return url.href.length % 2 ? route.fulfill({ status: 502, contentType: 'text/html', body: 'Bad gateway' }) : route.abort('connectionreset');
    });
    await page.goto(origin + address, { waitUntil: 'load' });
    await page.waitForTimeout(losing ? 9000 : 3000);
    // Pictures further down load when a reader comes near.
    await page.evaluate(async () => {
      for (let y = 0; y < document.documentElement.scrollHeight; y += 600) { window.scrollTo(0, y); await new Promise((go) => { setTimeout(go, 60); }); }
    });
    await page.waitForTimeout(losing ? 4000 : 1000);
    const found = await page.evaluate(() => {
      const shown = [...document.images].filter((image) => image.checkVisibility() && image.getAttribute('src'));
      return {
        offline: document.body.classList.contains('rush-api-unavailable'),
        words: document.body.innerText.replace(/\s+/g, ' '),
        pictures: shown.length,
        missing: shown.filter((image) => !image.naturalWidth).map((image) => image.src),
        drawn: [...document.querySelectorAll('svg image')].map((image) => new URL(image.href.baseVal, document.baseURI).href)
      };
    });
    await context.close();
    // A drawing does not say which of its pictures came, so the turns have to: the second one always comes.
    const came = found.drawn.filter((picture) => !losing || turns.get(picture) > 1).length;
    return { ...found, drawn: found.drawn.length, came, errors, repeated: [...turns.values()].filter((n) => n > 1).length };
  };
  for (const address of ['/?demo=mnist', '/?demo=genai', '/?demo=mnist#lab-audit', '/?demo=genai#lab-audit', '/?demo=mnist#findings', '/?demo=mnist#adjudicate']) {
    const whole = await visit(address, false), patched = await visit(address, true);
    assert.equal(patched.offline, whole.offline, `${address} says that the server is away`);
    // A copy of the data may lack some pictures. Those stay missing, and no other.
    assert.deepEqual([patched.missing, patched.errors, patched.came], [whole.missing, whole.errors, patched.drawn], address);
    assert.deepEqual([patched.pictures, patched.drawn], [whole.pictures, whole.drawn], address);
    assert.equal(patched.words, whole.words, address);
    console.log(`${address}: the same page after ${patched.repeated} lost requests, with ${patched.pictures} pictures and ${patched.drawn} in a drawing`);
  }
  // How often the page loads when a script never comes.
  const tab = async () => {
    const page = await browser.newPage();
    let loads = 0;
    page.on('domcontentloaded', () => { loads += 1; });
    return { page, open: async (address, wait) => { await page.goto(origin + address, { waitUntil: 'load' }); await page.waitForTimeout(wait); return loads; } };
  };
  // A script of somebody else, such as the statistics that the network in front of the server adds. Many visitors block it.
  const blocker = await tab();
  let refused = 0;
  await blocker.page.route('https://statistics.example/**', (route) => { refused += 1; return route.abort(); });
  await blocker.page.route((url) => url.origin === origin && url.pathname === '/', async (route) => {
    const answer = await route.fetch(), body = await answer.text();
    return route.fulfill({ response: answer, body: body.replace('</body>', '<script defer src="https://statistics.example/beacon.js?v=1"></script></body>') });
  });
  assert.equal(await blocker.open('/?demo=mnist', 3000), 1);
  assert.equal(refused, 1);
  console.log('Without the script of somebody else the page loads once');
  // One of its own: it loads four times in all and then stays as it is. The tab stops trying, so its next page loads once.
  const loser = await tab();
  await loser.page.route('**/graph-or-tree.js*', (route) => route.fulfill({ status: 502, body: '' }));
  assert.equal(await loser.open('/?demo=mnist', 25000), 4);
  assert.equal(await loser.open('/?demo=genai', 3000), 5);
  console.log('Without one of its own scripts it loads four times and then stays, and the next page of that tab loads once');
  await browser.close();
})().catch((error) => { console.error(error); process.exit(1); });

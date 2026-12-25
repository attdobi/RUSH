// How the page asks the server for its data and pictures.
//
// When many people open the site at the same moment, some requests never reach the server: its machine drops the
// connections that do not fit into a short line, and the network in front of it answers with an error of its own.
// The page then asks again, up to three times, each time later and never all at once. What the server itself says
// stands, also "not found", and only reading is repeated, never something that writes or starts a run.
(() => {
  const TURNS = 3;
  const isLost = (status) => status === 502 || status === 504 || (status >= 520 && status <= 530);
  const pause = (turn) => new Promise((go) => { setTimeout(go, 500 * 3 ** turn * (1 + Math.random())); });

  const ask = window.fetch.bind(window);
  window.fetch = async (what, how) => {
    const turns = (how?.method || what?.method || 'GET').toUpperCase() === 'GET' ? TURNS : 0;
    for (let turn = 0; ; turn += 1) {
      try {
        const answer = await ask(what, how);
        if (turn === turns || !isLost(answer.status)) return answer;
      } catch (error) {
        if (turn === turns || how?.signal?.aborted) throw error;
      }
      await pause(turn);
    }
  };

  // A picture has no code that could ask again, so this listens for all of them. What the page shows in place of a
  // missing picture waits for the last turn. The browser's list of what it loaded says how an answer went, but it
  // ends after 250, which is less than one page.
  performance.setResourceTimingBufferSize(5000);
  const asked = new WeakMap();
  document.addEventListener('error', async (event) => {
    const picture = event.target, drawn = picture instanceof SVGImageElement;
    if (!drawn && !(picture instanceof HTMLImageElement)) return;
    const address = drawn ? picture.href.baseVal : picture.src, before = asked.get(picture);
    const turn = before?.address === address ? before.turn : 0;
    const status = performance.getEntriesByName(new URL(address, document.baseURI).href).at(-1)?.responseStatus;
    if (turn === TURNS || (status && !isLost(status))) return;
    asked.set(picture, { address, turn: turn + 1 });
    event.stopImmediatePropagation();
    await pause(turn);
    if (drawn) picture.setAttribute('href', address);
    else if (picture.src === address) picture.src = address;
  }, true);
})();

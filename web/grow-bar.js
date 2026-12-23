// The bar under a drawing of Prompt lab: "Watch it grow", a track that can be dragged through the steps
// of the growth, and the full screen. policy-graph.js and tree-view.js each have one and stay the owners
// of their versions. The bar only says what the visitor asked for.
(() => {
  'use strict';
  const glyph = (path) => `<svg class="glyph" viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`;
  const PLAY = glyph('<path d="M8 5.5v13l10-6.5z"/>'), PAUSE = glyph('<path d="M9 6v12M15 6v12"/>');
  const OPEN = glyph('<path d="M14 5h5v5M19 5l-6 6M10 19H5v-5M5 19l6-6"/>'), CLOSE = glyph('<path d="M19 11h-6V5M13 11l6-6M5 13h6v6M11 13l-6 6"/>');

  const label = (playing) => (playing ? `${PAUSE}<span>Pause</span>` : `${PLAY}<span>Watch it grow</span>`);

  // `what` is graph or tree. `id` names the parts, so that a test or a link can find them.
  function mount(host, { what, id, onPlay, onPick, onFull }) {
    host.classList.add('grow-bar');
    host.innerHTML = `<button type="button" class="grow-play" id="${id}Play" aria-pressed="false">${label(false)}</button>
      <span class="grow-track"><i aria-hidden="true"></i><input type="range" id="${id}Steps" min="0" max="1" step="1" value="0" aria-label="Step through the growth of the ${what}"></span>
      <button type="button" class="grow-full" id="${id}Full"></button>`;
    const [play, track, full] = host.children, input = track.lastElementChild;
    play.addEventListener('click', () => onPlay());
    input.addEventListener('input', () => onPick(Number(input.value)));
    full.addEventListener('click', () => onFull());
    let last = '';
    return {
      // steps: how many there are. index: the one on show. name: what a screen reader calls it.
      show({ steps, index, playing, name = '' }) {
        const now = [steps, index, playing, name].join('|');
        if (now === last) return;
        last = now;
        host.classList.toggle('is-still', steps < 2);
        host.classList.toggle('is-many', steps > 18);
        host.style.setProperty('--grow-n', String(Math.max(1, steps)));
        host.style.setProperty('--grow-at', String(index + 1));
        input.max = String(Math.max(1, steps - 1));
        input.value = String(Math.max(0, index));
        input.setAttribute('aria-valuetext', name || `Step ${index + 1} of ${steps}`);
        play.setAttribute('aria-pressed', String(Boolean(playing)));
        play.innerHTML = label(playing);
      },
      full(on) {
        full.innerHTML = on ? CLOSE : OPEN;
        full.title = on ? 'Leave the full screen (Escape)' : 'Full screen';
        full.setAttribute('aria-label', on ? 'Leave the full screen' : `Open the ${what} in the full screen`);
        full.setAttribute('aria-pressed', String(on));
      },
      focusFull() { full.focus({ preventScroll: true }); }
    };
  }

  // While a drawing covers the page, the Tab key stays inside it and Escape closes it.
  function hold(event, block, close) {
    if (event.key === 'Escape' && !event.defaultPrevented) { event.preventDefault(); close(); return; }
    if (event.key !== 'Tab') return;
    const stops = [...block.querySelectorAll('a[href], button:not(:disabled), select:not(:disabled), input:not(:disabled), summary, [tabindex="0"]')]
      .filter((item) => item.getClientRects().length);
    if (!stops.length) return;
    const [first, last] = [stops[0], stops.at(-1)], active = document.activeElement;
    const to = !block.contains(active) ? first : event.shiftKey && active === first ? last : !event.shiftKey && active === last ? first : null;
    if (to) { event.preventDefault(); to.focus(); }
  }

  // Where the bar at the top of the page ends once the page has scrolled. On a phone only its menu stays,
  // so its place before the scroll says too much.
  function barEnd() {
    const bar = document.querySelector('.topbar');
    return bar ? bar.offsetHeight + (parseFloat(getComputedStyle(bar).top) || 0) : 0;
  }

  window.rushGrowBar = { mount, hold, barEnd };
})();

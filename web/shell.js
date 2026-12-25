// Page shell helpers shared by every view: footer details and scroll reveal.
// Decoration only. Every view works without this file.
(() => {
  const root = document.documentElement;
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');

  // Fade blocks in as they enter the viewport. Mark a block with data-reveal.
  // Blocks are revealed at once when motion is reduced or the observer is missing.
  function startReveal() {
    if (still.matches || !('IntersectionObserver' in window)) return;
    root.classList.add('ui-reveal');
    const seen = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add('is-in');
        seen.unobserve(entry.target);
      }
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.06 });
    const watch = scope => {
      if (scope.nodeType !== 1) return;
      if (scope.matches('[data-reveal]:not(.is-in)')) seen.observe(scope);
      scope.querySelectorAll('[data-reveal]:not(.is-in)').forEach(node => seen.observe(node));
    };
    watch(document.body);
    new MutationObserver(changes => {
      for (const change of changes) change.addedNodes.forEach(watch);
    }).observe(document.body, { childList: true, subtree: true });
    still.addEventListener?.('change', () => {
      if (!still.matches) return;
      root.classList.remove('ui-reveal');
      seen.disconnect();
    });
  }

  function fillFooter() {
    const meta = document.getElementById('footMeta');
    if (!meta) return;
    const build = document.querySelector('meta[name="build-id"]')?.content;
    const parts = build ? ['Build ' + build] : [];
    meta.replaceChildren(...parts.map(text => Object.assign(document.createElement('span'), { textContent: text })));
  }

  // The footer stands above this script. Filled at once, it gives the page its full height early, so that a reader who
  // comes back to the end is there early, too.
  fillFooter();
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', startReveal);
  else startReveal();

  window.rushShell = { still: () => still.matches };
})();

// What has to stand before the first paint. Light is the default, and a saved dark theme is set here.
// Storage may be blocked in private windows.
(() => {
  const root = document.documentElement;
  const meta = document.querySelector('meta[name="theme-color"]');
  function apply(mode) {
    root.dataset.theme = mode;
    meta.content = mode === 'dark' ? '#090e14' : '#f7f5f0';
    const button = document.getElementById('themeToggle');
    if (button) {
      button.title = 'Switch to ' + (mode === 'dark' ? 'light' : 'dark') + ' mode';
      button.setAttribute('aria-label', button.title);
    }
  }
  try { if (localStorage.getItem('rush-theme') === 'dark') apply('dark'); } catch {}
  // After Back and Reload the browser goes by an element that the reader had in view, wherever it is at that moment.
  // The page still comes together and slides in then, so it came out up to 23 pixels off. Now it goes by the plain
  // height until the page has loaded. Parts that come in late keep their heights free (keepHeights in study-format.js).
  if (['back_forward', 'reload'].includes(performance.getEntriesByType('navigation')[0]?.type)) {
    root.style.overflowAnchor = 'none';
    window.addEventListener('load', () => window.setTimeout(() => { root.style.overflowAnchor = ''; }, 1000));
  }
  document.addEventListener('DOMContentLoaded', () => {
    apply(root.dataset.theme);
    document.getElementById('themeToggle').addEventListener('click', () => {
      apply(root.dataset.theme === 'light' ? 'dark' : 'light');
      try { localStorage.setItem('rush-theme', root.dataset.theme); } catch {}
    });
  });
})();

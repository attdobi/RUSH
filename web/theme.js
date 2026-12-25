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
  // After Back and Reload the browser puts the reader back to a part of the page, wherever that part is at the moment.
  // One that still slides in would leave the page some pixels off, so until then the parts only fade in.
  if (['back_forward', 'reload'].includes(performance.getEntriesByType('navigation')[0]?.type)) {
    root.style.setProperty('--slide', 0);
    window.addEventListener('load', () => window.setTimeout(() => root.style.removeProperty('--slide'), 1000));
  }
  document.addEventListener('DOMContentLoaded', () => {
    apply(root.dataset.theme);
    document.getElementById('themeToggle').addEventListener('click', () => {
      apply(root.dataset.theme === 'light' ? 'dark' : 'light');
      try { localStorage.setItem('rush-theme', root.dataset.theme); } catch {}
    });
  });
})();

// Light is the default. Set a saved dark theme before first paint. Storage may be blocked
// in private windows.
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
  document.addEventListener('DOMContentLoaded', () => {
    apply(root.dataset.theme);
    document.getElementById('themeToggle').addEventListener('click', () => {
      apply(root.dataset.theme === 'light' ? 'dark' : 'light');
      try { localStorage.setItem('rush-theme', root.dataset.theme); } catch {}
    });
  });
})();

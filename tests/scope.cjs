// The helpers demos.js gives every page (which runs are archived, what a run began with, addresses),
// for tests that load one script without it. `search` is the address the page was opened with.
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');

module.exports = function scope(search = '') {
  const window = { location: { search, href: `http://localhost/${search}` }, localStorage: { getItem: () => null, setItem() {} } };
  runInNewContext(readFileSync(join(__dirname, '../web/demos.js'), 'utf8'), { window, URL, URLSearchParams });
  const { rushArchive, rushSideTest, rushIsArchived, rushStartName, rushScopeUrl, rushAreaQuery } = window;
  return { rushArchive, rushSideTest, rushIsArchived, rushStartName, rushScopeUrl, rushAreaQuery };
};

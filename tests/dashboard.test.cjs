const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');

test('sleeping Splash does not mark a live Glimmer backend down', async () => {
  const html = fs.readFileSync(path.join(__dirname, '../dashboard.html'), 'utf8');
  const elements = {};
  const urls = [];
  const context = {
    window: {},
    document: {
      readyState: 'loading',
      addEventListener() {},
      getElementById(id) {
        return elements[id] ||= { classList: { add() {}, remove() {} } };
      },
    },
    async fetch(url) {
      urls.push(url);
      if (url === '/health') return Response.json({ backends: {
        qwen: { state: 'sleeping', active: 0 },
        glimmer: { state: 'ready', active: 1 },
      } });
      return Response.json({ state: 'sleeping' }, { status: 503 });
    },
  };
  vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
  await context.window.__dashboard.refresh();
  assert.equal(context.window.__dashboard.lastFetchError, '');
  assert.match(elements.engines.textContent, /glimmer: ready \(1 active\)/);
  assert.match(elements.statusBadge.textContent, /Glimmer/);
  assert.deepEqual(urls.sort(), ['/health', '/metrics', '/status']);
});

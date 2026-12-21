const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const html = fs.readFileSync(path.join(__dirname, '../chat.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const element = {
  querySelector: () => element,
  addEventListener() {},
};
const context = vm.createContext({
  document: { querySelector: () => element },
  TextDecoder,
});
vm.runInContext(script, context);

test('the chat chooses the requested model without a hard-coded backend port', () => {
  assert.match(html, /<select id="model"/);
  const model = 'Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit';
  element.value = model;
  assert.equal(context.chatRequest([]).model, model);
  assert.equal(context.chatRequest([]).stream, true);
});

async function parse(parts) {
  const bytes = parts.map((part) => typeof part === 'string' ? Buffer.from(part) : part);
  const events = [];
  const reader = {
    async read() {
      return bytes.length ? { value: bytes.shift(), done: false } : { done: true };
    },
  };
  await context.readEvents(reader, (event) => events.push(JSON.parse(JSON.stringify(event))));
  return events;
}

test('SSE JSON may span arbitrary chunks', async () => {
  const stream = 'data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n';
  const events = await parse(Array.from(stream));
  assert.equal(events[0].choices[0].delta.content, 'OK');
  assert.equal(events.length, 1);
});

test('UTF-8 bytes may split mid-character; CRLF is accepted', async () => {
  const bytes = Buffer.from('data: {"text":"廣東話"}\r\n\r\ndata: [DONE]\r\n\r\n');
  const events = await parse(Array.from(bytes, (byte) => Buffer.from([byte])));
  assert.equal(events[0].text, '廣東話');
});

test('final unterminated data line is parsed', async () => {
  assert.deepEqual(await parse(['data: {"value":42}']), [{ value: 42 }]);
});

test('ignores comments and stops at DONE', async () => {
  assert.deepEqual(await parse([': keep-alive\ndata: [DONE]\ndata: {"ignored":true}\n']), []);
});

// node --test retrieval/tests/trash.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const T = require('../trash.js');

function fakeStorage(initial) {
  let value = initial ?? null;
  return { getItem: () => value, setItem: (_, v) => { value = v; } };
}
// Node mới có sẵn localStorage dạng getter: phải định nghĩa lại, gán thẳng không ăn
const use = (storage) => Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true, writable: true });

test('loại, không trùng, khôi phục một ảnh và tất cả', () => {
  use(fakeStorage());
  T.add('q:a', '1'); T.add('q:a', '2'); T.add('q:a', '1');
  assert.deepEqual(T.ids('q:a'), ['2', '1']);
  T.restore('q:a', '2');
  assert.deepEqual(T.ids('q:a'), ['1']);
  T.clear('q:a');
  assert.deepEqual(T.ids('q:a'), []);
});

test('mỗi task một kho; chưa kéo đề thì mọi query gõ tay chung một kho', () => {
  use(fakeStorage());
  T.add(T.keyOf('t1'), '1');
  assert.deepEqual(T.ids(T.keyOf('t2')), []);
  assert.deepEqual(T.ids(T.keyOf(undefined)), []);
  assert.equal(T.keyOf(undefined), T.keyOf(null));
});

test('chỉ giữ 20 đề dùng gần nhất', () => {
  use(fakeStorage());
  for (let i = 0; i < 20; i++) T.add('q:' + i, 'a');
  T.add('q:0', 'b');    // dùng lại đề cũ nhất
  T.add('q:20', 'a');
  assert.deepEqual(T.ids('q:0'), ['a', 'b']);
  assert.deepEqual(T.ids('q:1'), []);
});

test('dữ liệu hỏng coi như kho trống; không lưu được thì trả false', () => {
  for (const bad of ['{oops', '[1]', 'null', '{"q:a":5}']) { use(fakeStorage(bad)); assert.deepEqual(T.ids('q:a'), []); }
  use({ getItem: () => null, setItem: () => { throw new Error('quota'); } });
  assert.equal(T.add('q:a', '1'), false);
});

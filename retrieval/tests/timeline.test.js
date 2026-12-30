// node --test retrieval/tests/timeline.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const T = require('../timeline.js');

test('vị trí con trỏ ra đúng frame, kéo quá mép thì dừng ở frame đầu/cuối', () => {
  assert.equal(T.frameAt(0, 56, 60), 0);
  assert.equal(T.frameAt(55.9, 56, 60), 0);
  assert.equal(T.frameAt(56, 56, 60), 1);
  assert.equal(T.frameAt(-300, 56, 60), 0);
  assert.equal(T.frameAt(99999, 56, 60), 59);
});

test('mọi mức zoom: ảnh nhỏ và số trên thước không chồng nhau', () => {
  for (const w of T.ZOOMS) {
    const { tile, tick } = T.layout(w);
    assert.ok(tile * w >= 96, `tile ${w}`);
    assert.ok(tick * w >= 56, `tick ${w}`);
  }
  assert.equal(T.layout(112).tile, 1);   // mức mặc định: mỗi frame một ảnh
});

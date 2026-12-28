// Phép tính của timeline trong ảnh chi tiết (thuần, không đụng DOM). Mỗi frame rộng w px, xếp liền nhau.
(function (root) {
  const ZOOMS = [6, 14, 28, 56, 112, 176];   // px mỗi frame
  const TILE_MIN = 96, LABEL_MIN = 56;       // px tối thiểu của một ảnh nhỏ / khoảng cách hai số trên thước
  const TICKS = [1, 2, 5, 10, 20, 50, 100];

  // Thu nhỏ: một ảnh nhỏ đại diện cho `tile` frame liên tiếp, thước chỉ ghi số mỗi `tick` frame
  const layout = (w) => ({
    tile: Math.max(1, Math.ceil(TILE_MIN / w)),
    tick: TICKS.find((t) => t * w >= LABEL_MIN) || TICKS[TICKS.length - 1],
  });
  const frameAt = (x, w, n) => Math.min(n - 1, Math.max(0, Math.floor(x / w)));

  const api = { ZOOMS, layout, frameAt };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Timeline = api;
})(typeof window !== 'undefined' ? window : globalThis);

// Kho ảnh bị loại của trang tìm ảnh: chỉ lưu ID theo từng đề vào localStorage, không đụng file ảnh nên khôi phục được.
(function (root) {
  const STORE = 'castle-search-trash';
  const KEEP = 20;   // giữ 20 đề gần nhất

  // Một task DRES một kho: đổi level hay tự gõ query khác vẫn ẩn ảnh đã xem; sang task mới thì kho trống.
  // Chưa kéo đề nào: mọi query gõ tay chung một kho, tới khi người dùng khôi phục.
  const keyOf = (taskId) => (taskId ? 'task:' + taskId : 'manual');

  function read() {
    try {
      const v = JSON.parse(root.localStorage.getItem(STORE));
      return v && typeof v === 'object' && !Array.isArray(v) ? v : {};
    } catch { return {}; }
  }
  function ids(key) {
    const v = read()[key];
    return Array.isArray(v) ? v : [];
  }
  // Trả về false khi trình duyệt không cho lưu
  function write(key, list) {
    const all = read();
    delete all[key];   // ghi lại ở cuối = đề dùng gần nhất
    if (list.length) all[key] = list;
    for (const k of Object.keys(all).slice(0, -KEEP)) delete all[k];
    try { root.localStorage.setItem(STORE, JSON.stringify(all)); return true; } catch { return false; }
  }
  const add = (key, id) => write(key, [...ids(key).filter((x) => x !== id), id]);
  const restore = (key, id) => write(key, ids(key).filter((x) => x !== id));
  const clear = (key) => write(key, []);

  const api = { keyOf, ids, add, restore, clear };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Trash = api;
})(typeof window !== 'undefined' ? window : globalThis);

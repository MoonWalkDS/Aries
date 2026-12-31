// Trang tìm ảnh Castle5000 + nộp DRES. Setting cá nhân: settings.js. Thiết kế: docs/search-settings-design.md
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const S = window.Settings;
S.load();

const st = {
  all: [], trashKey: '',                              // all = kết quả server trả về; results = all trừ ảnh trong kho
  results: [], page: 0, why: {}, current: null,      // current = id ảnh đang mở trong dialog
  anchor: null, frames: [], shown: null,              // anchor = kết quả gốc khi tua; frames = mọi ảnh cùng giờ; shown = ảnh đã hiện xong
  undo: [], undoToast: null,                          // các lần loại gần đây, để phím Z hoàn tác
  zoom: 4, want: null, scrubbing: false,              // timeline: mức Timeline.ZOOMS, frame đích khi kéo
  task: null, levels: [], level: null,                // level đang dùng (index) hoặc null khi gõ tay
  seen: null, pending: null,                          // seen = {taskId, n} lần kéo gần nhất; pending = task mới chưa tìm
  parsed: null, edited: false, labels: [], edBase: '', edForce: false,   // ed* = form sửa biến
  names: [], lastQuery: '',
  timeLeft: null, tick: null, poll: null, polling: false, searching: 0,
};

// ---------------------------------------------------------------- tiện ích
async function api(url, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(url, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok && data.error) throw new Error(data.error);
  return data;
}

function toast(text, kind = '', ms = 4500) {
  const t = document.createElement('div');
  t.className = 'toast ' + kind;
  t.setAttribute('role', kind === 'bad' ? 'alert' : 'status');
  t.innerHTML = `<span>${esc(text)}</span><button aria-label="Đóng thông báo">OK</button>`;
  const kill = () => t.remove();
  t.querySelector('button').onclick = kill;
  $('toasts').append(t);
  if ($('toasts').matches(':popover-open')) $('toasts').hidePopover();   // mở lại để nổi trên popup đang mở
  $('toasts').showPopover();
  if (ms) setTimeout(kill, ms);
  return t;
}

function beep() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.value = 880; g.gain.value = 0.08;
    o.connect(g).connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.18);
    o.onended = () => ctx.close();
  } catch { /* trình duyệt chặn âm thanh: bỏ qua */ }
}

const imgUrl = (id, thumb) => `/api/image?id=${encodeURIComponent(id)}${thumb ? '&thumb=1' : ''}`;
const perPage = () => S.get('grid.perPage');
const anyDialogOpen = () => [...document.querySelectorAll('dialog')].some((d) => d.open);

// ---------------------------------------------------------------- ảnh đã nộp (localStorage, theo task)
const SUB_KEY = 'castle-search-submitted';
function readSubmitted() {
  try { const v = JSON.parse(localStorage.getItem(SUB_KEY) || '{}'); return v && typeof v === 'object' ? v : {}; } catch { return {}; }
}
const taskKey = () => st.task?.taskId || 'none';
function submittedOf(id) {
  return (readSubmitted()[taskKey()] || []).find((x) => x.id === id);
}
function markSubmitted(id, ok) {
  const all = readSubmitted(), key = taskKey();
  all[key] = [...(all[key] || []).filter((x) => x.id !== id), { id, ok }];
  const keys = Object.keys(all);
  for (const k of keys.slice(0, Math.max(0, keys.length - 20))) delete all[k];   // giữ 20 task gần nhất
  try { localStorage.setItem(SUB_KEY, JSON.stringify(all)); } catch { /* không lưu được: chỉ mất đánh dấu */ }
}

// ---------------------------------------------------------------- áp setting lên giao diện
function applyLook() {
  const root = document.documentElement;
  const theme = S.get('ui.theme');
  if (theme === 'system') delete root.dataset.theme; else root.dataset.theme = theme;
  root.dataset.font = S.get('ui.fontSize');
  document.body.classList.toggle('compact', S.get('ui.compact'));
  $('compact').textContent = S.get('ui.compact') ? 'Hiện form' : 'Ẩn form';
  $('noconfirm').hidden = S.get('submit.confirm');
  measureHeader();
}

function measureHeader() {
  document.documentElement.style.setProperty('--header-h', $('hdr').offsetHeight + 'px');
}

function onSetting(key) {
  if (key.startsWith('ui.') || key === 'submit.confirm') applyLook();
  if (key === 'grid.perPage') st.page = Math.floor(st.page / perPage()) * perPage();
  if (key.startsWith('grid.') || key === 'submit.mark') render();
  if (key.startsWith('parse.')) { showEditor(); renderInfo(); }
  if (key.startsWith('level.')) renderLevels();
  if (key.startsWith('poll.')) startPoll();
  if (key.startsWith('detail.') && $('dlg').open) openDetail(st.current, st.anchor);
  measureHeader();
}

// ---------------------------------------------------------------- level đề
function levelsOf(query) {
  return String(query || '').split('\n').map((l) => l.trim()).filter((l) => l && !/^\[(IMAGE|VIDEO)\b/.test(l));
}

function pickLevel(n) {
  if (!n) return null;
  const mode = S.get('level.default');
  if (mode === 'first') return 0;
  if (mode === 'fixed') return Math.min(S.get('level.fixedN'), n) - 1;
  return n - 1;
}

function renderLevels() {
  const nav = $('levels');
  nav.hidden = !S.get('level.bar') || st.levels.length < 2;
  nav.replaceChildren(...st.levels.map((text, i) => {
    const b = document.createElement('button');
    b.textContent = 'L' + (i + 1);
    b.title = text;
    b.setAttribute('aria-pressed', String(i === st.level));
    b.onclick = () => useLevel(i);
    return b;
  }));
  measureHeader();
}

function useLevel(i) {
  st.level = i;
  $('q').value = st.levels[i];
  renderLevels();
  search();
}

// ---------------------------------------------------------------- tìm
async function search(parsed) {
  const q = $('q').value.trim();
  if (!q) { $('q').focus(); return; }
  if (!parsed) { st.edited = false; }
  const my = ++st.searching;
  const trashKey = Trash.keyOf(st.task?.taskId);
  $('info').textContent = 'Đang tìm...';
  $('grid').innerHTML = Array.from({ length: Math.min(perPage(), 4) }, () => '<div class="skeleton"></div>').join('');
  let r;
  try {
    r = await api('/api/search', { q, top: S.get('search.top'), ...(parsed ? { parsed } : {}) });
    await namesReady;
  } catch (e) {
    if (my === st.searching) { $('info').textContent = ''; render(); toast(e.message || 'Lỗi tìm kiếm', 'bad'); }
    return;
  }
  if (my !== st.searching) return;   // đã có lần tìm mới hơn
  st.lastQuery = q;
  st.parsed = r.parsed || null; st.edited = !!parsed; st.english = r.english || []; st.layers = r.layers || [];
  st.all = r.results || []; st.page = 0; st.trashKey = trashKey;
  applyTrash();
  st.why = Object.fromEntries(st.all.map((x) => [x.id, x.explain || {}]));
  renderEditor(); renderInfo(); render(); warnFallback();
}

// Nút "Tách đề": chỉ tách đề để sửa trước; xong bấm "Tìm lại" (hoặc Tìm để tách lại từ đầu).
async function parseOnly() {
  const q = $('q').value.trim();
  if (!q) { $('q').focus(); return; }
  let r;
  try { r = await api('/api/parse', { q }); await namesReady; } catch (e) { toast(e.message || 'Lỗi tách đề', 'bad'); return; }
  st.lastQuery = q; st.parsed = r.parsed || null; st.edited = false; st.english = []; st.layers = [];
  $('info').textContent = '';
  if (S.get('ui.compact')) { S.set('ui.compact', false); applyLook(); }   // đang thu gọn thì không thấy form sửa
  renderEditor(true); renderInfo(); warnFallback();
  toast('Đã tách đề. Sửa nếu cần rồi bấm "Tìm lại".', '', 3500);
}

function countBounds(parsed) {
  return parsed.count_filter ?? [parsed.count ?? (parsed.count_min || null), parsed.count ?? parsed.count_max ?? null];
}

// Mô hình tách đề hỏng thì máy chủ tự tách theo luật: báo một lần, tới khi mô hình chạy lại được mới báo tiếp.
function warnFallback() {
  const failed = (st.parsed?.parser_fallback || []).some((x) => x === 'server' || x === 'response');
  if (failed && !st.parserFailed) toast('Mô hình tách đề không phản hồi. Đề này được tách theo luật.', 'bad', 8000);
  if (!st.edited) st.parserFailed = failed;
}

function renderInfo() {
  const pq = st.parsed;
  if (!pq) return;
  const parts = [], clauses = S.get('parse.showClauses') && $('editor').hidden;   // form đang hiện thì nó đã là phần tóm tắt
  if (st.edited && $('editor').hidden) parts.push('<span class="edited">Đang dùng bản đã sửa tay</span>');
  if (S.get('parse.showEnglish') && st.english.length) parts.push(`<div><b>EN:</b> ${esc(st.english.join(' '))}</div>`);
  const head = [];
  if (S.get('parse.showLayers') && st.layers.length) head.push(`<b>Lớp:</b> ${st.layers.join(' → ')} ảnh`);
  if (clauses) {
    const [min, max] = countBounds(pq);
    const bounds = min === max ? min : min === null ? '≤' + max : max === null ? '≥' + min : min + '–' + max;
    if (bounds !== null) head.push(`<b>số người:</b> ${bounds}`);
    if (pq.hour_filter) head.push(`<b>giờ:</b> ${esc(pq.hour_filter)}`);
    if (pq.names?.length) head.push(`<b>tên:</b> ${esc(pq.names.join(', '))}`);
  }
  if (head.length) parts.push(`<div>${head.join(' · ')}</div>`);
  if (clauses) {
    (pq.people || []).forEach((p, i) => parts.push(`<div>người ${i + 1}${p.gender ? ' (' + (p.gender === 'male' ? 'nam' : 'nữ') + ')' : ''}${p.name ? ' [' + esc(p.name) + ']' : ''}: ${esc(p.text)}</div>`));
    if (pq.group) parts.push(`<div>nhóm ×${pq.group.n}: ${esc(pq.group.text)}</div>`);
    if (pq.scene?.length) parts.push(`<div>cảnh: ${esc(pq.scene.join(' · '))}</div>`);
  }
  $('info').innerHTML = parts.join('') || ($('editor').hidden ? `<div>${st.results.length} kết quả</div>` : '');
  measureHeader();
}

// ---------------------------------------------------------------- form sửa biến: chính là phần tóm tắt đề, sửa tại chỗ
const GENDERS = [['', 'Không rõ'], ['male', 'Nam'], ['female', 'Nữ']];
const optionsOf = (list, selected) => list.map(([v, text]) => `<option value="${esc(v)}"${v === (selected || '') ? ' selected' : ''}>${esc(text)}</option>`).join('');
const DEL = '<button type="button" class="icon ghost" data-del><svg class="i"><use href="#i-x"/></svg></button>';
const edNames = () => [...$('ed-names').children].map((el) => el.dataset.name);

function showEditor(force) {
  $('editor').hidden = !st.parsed || !(force || (S.get('parse.editor') === 'on' && S.get('parse.showClauses')));
  measureHeader();
}

// Một dòng = một cụm. kind: person | group | scene
function edRow(kind, v = {}) {
  const el = document.createElement('div');
  el.className = 'ed-item ' + kind;
  el.innerHTML = '<b></b>'
    + (kind === 'person' ? `<select data-f="gender">${optionsOf(GENDERS, v.gender)}</select>` : '')
    + (kind === 'group' ? `<input data-f="n" type="number" min="1" max="20" required inputmode="numeric" value="${v.n ?? 2}">` : '')
    + `<textarea data-f="text" rows="1" maxlength="500">${esc(v.text)}</textarea>`
    + (kind === 'person' ? `<select data-f="name" title="Nhãn của riêng người này">${optionsOf([['', 'Gán tên…'], ...st.labels.map((n) => [n, n])], v.name)}</select>` : '')
    + DEL;
  return el;
}

// Đánh số lại sau khi thêm/xoá, và báo có thay đổi chưa tìm hay không
function edRefresh() {
  for (const kind of ['person', 'group', 'scene']) {
    const rows = $('ed-rows').querySelectorAll('.' + kind);
    rows.forEach((el, i) => {
      const name = { person: 'Người', group: 'Nhóm', scene: 'Cảnh' }[kind] + (kind === 'person' || rows.length > 1 ? ` ${i + 1}` : '');
      el.querySelector('b').textContent = name;
      const labels = { gender: 'Giới tính', n: 'Số người', text: 'Mô tả', name: 'Tên' };
      for (const f of el.querySelectorAll('[data-f]')) f.setAttribute('aria-label', `${labels[f.dataset.f]}, ${name}`);
      el.querySelector('[data-del]').setAttribute('aria-label', 'Xoá ' + name);
    });
  }
  $('ed-add-group').hidden = !!$('ed-rows').querySelector('.group');
  const dirty = JSON.stringify(collectEdits()) !== st.edBase;
  $('ed-run').disabled = !dirty && !st.edForce;
  $('ed-restore').disabled = !dirty && !st.edited;
  $('ed-state').textContent = dirty ? 'Có thay đổi chưa tìm' : st.edited ? 'Đang dùng bản đã sửa' : '';
  measureHeader();
}

function addName(name) {
  if (!name || edNames().includes(name)) return;
  const chip = document.createElement('span');
  chip.className = 'chip'; chip.dataset.name = name;
  chip.innerHTML = `${esc(name)}${DEL}`;
  chip.querySelector('button').setAttribute('aria-label', 'Bỏ ' + name);
  $('ed-names').append(chip);
}

// force: vừa bấm "Tách đề", chưa tìm lần nào nên nút Tìm lại luôn bấm được
function renderEditor(force = false) {
  showEditor(force);
  const pq = st.parsed;
  if (!pq) return;
  st.edForce = force;
  st.labels = [...new Set([...st.names, ...(pq.names || []), ...(pq.people || []).map((p) => p.name).filter(Boolean)])];
  const [min, max] = countBounds(pq);
  $('ed-min').value = min ?? ''; $('ed-max').value = max ?? ''; $('ed-hour').value = pq.hour_filter ?? '';
  $('ed-add-name').innerHTML = optionsOf([['', '+ tên'], ...st.labels.map((n) => [n, n])]);
  $('ed-names').replaceChildren();
  (pq.required_names ?? pq.names ?? []).forEach(addName);
  $('ed-rows').replaceChildren(...(pq.people || []).map((p) => edRow('person', p)), ...(pq.group ? [edRow('group', pq.group)] : []),
    ...(pq.scene || []).map((text) => edRow('scene', { text })));
  st.edBase = JSON.stringify(collectEdits());
  edRefresh();
}

function collectEdits() {
  const val = (el, f) => el.querySelector(`[data-f="${f}"]`).value.trim();
  const rows = (kind) => [...$('ed-rows').querySelectorAll('.' + kind)];
  const num = (id) => ($(id).value === '' ? null : $(id).valueAsNumber);
  const g = rows('group')[0];
  return {
    hour_filter: $('ed-hour').value.trim(), count_min: num('ed-min'), count_max: num('ed-max'), names: edNames(),
    people: rows('person').map((el) => ({ text: val(el, 'text'), gender: val(el, 'gender') || null, name: val(el, 'name') || null })),
    group: g ? { text: val(g, 'text'), n: Number(val(g, 'n')) } : null,
    scene: rows('scene').map((el) => val(el, 'text')),
  };
}

function runEdits() {
  if ($('ed-run').disabled) return;
  const e = collectEdits();
  $('ed-max').setCustomValidity(e.count_min !== null && e.count_max !== null && e.count_min > e.count_max ? 'Số người tối đa phải lớn hơn hoặc bằng số người tối thiểu.' : '');
  if ($('editor').reportValidity()) { document.activeElement.blur(); search(e); }
}

function addRow(kind) {
  const el = edRow(kind), rows = $('ed-rows');
  const after = { person: '.person', group: '.person, .group', scene: '.ed-item' }[kind];   // giữ thứ tự người, nhóm, cảnh
  const last = [...rows.querySelectorAll(after)].at(-1);
  if (last) last.after(el); else rows.prepend(el);
  edRefresh();
  el.querySelector('textarea').focus();
}

$('editor').onsubmit = (e) => { e.preventDefault(); runEdits(); };
$('editor').oninput = () => { $('ed-max').setCustomValidity(''); edRefresh(); };
$('editor').onkeydown = (e) => {   // mô tả là một câu: Enter tìm lại chứ không xuống dòng (đang gõ dấu bằng IME thì bỏ qua)
  if (e.key === 'Enter' && !e.isComposing && e.target.matches('textarea, input')) { e.preventDefault(); runEdits(); }
};
$('editor').onclick = (e) => {
  const del = e.target.closest('[data-del]');
  if (!del) return;
  const isRow = !!del.closest('.ed-item');
  del.closest('.ed-item, .chip').remove();
  edRefresh();
  $(isRow ? 'ed-add-person' : 'ed-add-name').focus();   // nút vừa bấm đã mất: giữ focus trong form
};
$('ed-add-name').onchange = (e) => { addName(e.target.value); e.target.value = ''; edRefresh(); };
$('ed-add-person').onclick = () => addRow('person');
$('ed-add-group').onclick = () => addRow('group');
$('ed-add-scene').onclick = () => addRow('scene');
$('ed-restore').onclick = () => (st.edited ? search() : renderEditor(st.edForce));

// ---------------------------------------------------------------- kho ảnh bị loại (trash.js), theo đề đang tìm
function applyTrash() {
  const out = new Set(Trash.ids(st.trashKey));
  st.results = st.all.filter((x) => !out.has(x.id));
  const last = Math.max(0, Math.floor((st.results.length - 1) / perPage()) * perPage());
  st.page = Math.min(st.page, last);
}

function changeTrash(saved) {
  if (!saved) toast('Trình duyệt không cho lưu kho ảnh loại.', 'bad');
  applyTrash(); render();
  return saved;
}

function reject(id) {
  if (!changeTrash(Trash.add(st.trashKey, id))) return false;
  st.undo.push({ key: st.trashKey, id });
  st.undoToast?.remove();   // loại liên tiếp: chỉ giữ một thông báo
  st.undoToast = toast(`Đã loại ${id}. Bấm Z để hoàn tác.`, '', 3000);
  st.undoToast.querySelector('button').remove();   // tự tắt; không có nút để khỏi che nút Nộp bên dưới
  st.undoToast.style.pointerEvents = 'none';
  return true;
}

function undoReject() {
  const last = st.undo.pop();
  st.undoToast?.remove();
  if (!last || last.key !== st.trashKey || !Trash.ids(last.key).includes(last.id)) { st.undo = []; toast('Không có gì để hoàn tác.', '', 2000); return; }
  if (!changeTrash(Trash.restore(last.key, last.id))) return;
  const k = st.results.findIndex((x) => x.id === last.id);
  if (k >= 0) { st.page = Math.floor(k / perPage()) * perPage(); render(); }
  if ($('dlg').open) openDetail(last.id, k >= 0 ? last.id : st.anchor);
}

function rejectFromGrid(id, k) {
  if (!reject(id)) return;
  const cells = $('grid').children;   // giữ focus tại chỗ để loại tiếp bằng bàn phím
  (cells[Math.min(k, cells.length - 1)]?.querySelector('.reject') || $('open-trash')).focus();
}

function toggleCurrent() {
  const id = st.current, k = st.results.findIndex((x) => x.id === id);
  if (Trash.ids(st.trashKey).includes(id)) { if (changeTrash(Trash.restore(st.trashKey, id))) openDetail(id, st.anchor); return; }
  if (!reject(id)) return;
  if (k < 0 || id !== st.anchor) { openDetail(id, st.anchor); return; }   // đang tua frame: ở yên tại chỗ
  const next = Math.min(k, st.results.length - 1);
  if (next < 0) { $('dlg').close(); return; }
  st.page = Math.floor(next / perPage()) * perPage(); render();
  openDetail(st.results[next].id);
}

function renderTrash() {
  const list = Trash.ids(st.trashKey);
  $('t-title').textContent = `Kho ảnh loại (${list.length})`;
  $('t-all').disabled = !list.length;
  if (!list.length) { $('t-grid').innerHTML = '<div class="empty">Kho trống.</div>'; return; }
  $('t-grid').replaceChildren(...list.map((id) => {
    const d = document.createElement('div');
    d.className = 'trash-item';
    d.innerHTML = `<img alt="${esc(id)}" loading="lazy" src="${imgUrl(id, true)}"><span>${esc(id)}</span><button aria-label="Khôi phục ${esc(id)}">Khôi phục</button>`;
    d.querySelector('button').onclick = () => {
      changeTrash(Trash.restore(st.trashKey, id)); renderTrash();
      ($('t-grid').querySelector('button') || $('trash').querySelector('[data-close]')).focus();
    };
    return d;
  }));
}

// ---------------------------------------------------------------- lưới kết quả
function render() {
  const per = perPage(), grid = $('grid');
  const cols = S.get('grid.columns');
  if (cols === 'auto') { delete grid.dataset.cols; grid.style.removeProperty('--cols'); }
  else { grid.dataset.cols = cols; grid.style.setProperty('--cols', cols); }
  $('pager').hidden = !st.all.length;
  $('trash-n').textContent = `Kho ảnh loại (${Trash.ids(st.trashKey).length})`;
  if (!st.results.length) {
    $('pos').textContent = '0 / 0'; $('prev').disabled = $('next').disabled = true;
    grid.innerHTML = st.all.length ? '<div class="empty">Đã loại hết kết quả. Mở "Kho ảnh loại" để khôi phục.</div>' : st.parsed ? '<div class="empty">Không có kết quả. Thử sửa đề hoặc chọn level khác.</div>' : '';
    return;
  }
  const shown = st.results.slice(st.page, st.page + per);
  const gone = st.all.length - st.results.length;
  $('pos').textContent = `${st.page + 1}–${st.page + shown.length} / ${st.results.length}${gone ? ` · ẩn ${gone}` : ''}`;
  $('prev').disabled = st.page === 0;
  $('next').disabled = st.page + per >= st.results.length;
  const thumbs = S.get('grid.thumbs');
  grid.replaceChildren(...shown.map((x, k) => {
    const d = document.createElement('div');
    const done = S.get('submit.mark') && submittedOf(x.id);
    d.className = 'cell' + (done ? (done.ok ? ' sub-ok' : ' sub-bad') : '');
    const pairs = (x.explain?.pairs || []).map((p, i) => `${i + 1}:${p.tag || (p.person ? '?' : '—')}`).join(' · ');
    d.innerHTML = `<button class="open" aria-label="Mở ảnh ${st.page + k + 1}: ${esc(x.id)}"><img alt="" loading="lazy" decoding="async" src="${imgUrl(x.id, thumbs)}"></button>`
      + `<span class="tag id">${k < 9 ? `<kbd>${k + 1}</kbd> ` : ''}#${st.page + k + 1} · ${esc(x.id)}</span>`
      + (S.get('grid.showScore') ? `<span class="tag score">${x.score}</span>` : '')
      + (done ? `<span class="tag done ${done.ok ? 'ok' : 'bad'}">đã nộp · ${done.ok ? 'đúng' : 'sai'}</span>` : '')
      + (S.get('grid.showPairs') && pairs ? `<span class="tag why" title="${esc(pairs)}">${esc(pairs)}</span>` : '')
      + `<div class="acts"><button class="reject" aria-label="Loại ${esc(x.id)}"><svg class="i"><use href="#i-trash"/></svg>Loại</button>`
      + `<button class="submit" aria-label="Nộp ${esc(x.id)}"><svg class="i"><use href="#i-send"/></svg>Nộp</button></div>`;
    d.querySelector('.open').onclick = () => openDetail(x.id);
    d.querySelector('.reject').onclick = () => rejectFromGrid(x.id, k);
    d.querySelector('.submit').onclick = () => submitId(x.id);
    return d;
  }));
  st.results.slice(st.page + per, st.page + 2 * per).forEach((x) => { new Image().src = imgUrl(x.id, thumbs); });  // tải trước trang sau
}

function move(step) {
  const p = st.page + step * perPage();
  if (p < 0 || p >= st.results.length) return;
  st.page = p; render();
  window.scrollTo({ top: 0, behavior: 'instant' });
}

// ---------------------------------------------------------------- task DRES: kéo đề, đồng hồ, báo gợi ý mới
function showTask(t) {
  const chip = $('task-chip'), inDetail = $('d-task');
  clearInterval(st.tick);
  inDetail.hidden = !t.running;
  if (!t.running) {
    chip.className = 'chip';
    chip.textContent = `Không có task chạy (${t.taskStatus || '?'})${t.query ? ' · đề gần nhất' : ''}`;
    return;
  }
  st.timeLeft = { ms: t.timeLeftMs || 0, at: Date.now() };
  const draw = () => {
    const left = Math.max(0, Math.round((st.timeLeft.ms - (Date.now() - st.timeLeft.at)) / 1000));
    chip.className = 'chip live' + (left <= 30 ? ' low' : '');
    const clock = `còn ${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
    chip.textContent = `Task ${t.taskId || '?'} · ${clock}`;
    inDetail.className = chip.className; inDetail.textContent = clock;
    if (!left) clearInterval(st.tick);
  };
  draw();
  st.tick = setInterval(draw, 1000);
}

function adopt(t) {
  st.task = t;
  st.levels = levelsOf(t.query);
  st.seen = { taskId: t.taskId, n: st.levels.length };
  st.pending = null;
  showPending();
  st.level = pickLevel(st.levels.length);
  $('q').value = st.level === null ? '' : st.levels[st.level];
  renderLevels();
  measureHeader();
}

async function fetchTask() {
  const t = await api('/api/task');
  if (t.error) throw new Error(t.error);
  showTask(t);
  autoMode(t);
  return t;
}

// ---------------------------------------------------------------- nộp ảnh (KIS) hay nộp chữ (QA)
// Tự chọn theo loại task DRES (taskType / taskGroup) mỗi khi sang task mới; người dùng đổi tay thì giữ tới task sau.
function setMode(mode, focus) {
  st.mode = mode;
  for (const b of $('mode').querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
  $('qa').hidden = mode !== 'qa';
  document.body.classList.toggle('qa-mode', mode === 'qa');
  measureHeader();
  if (focus && mode === 'qa') $('qa-text').focus();
}
function autoMode(t) {
  if (!t.running || !t.taskId || t.taskId === st.modeTask) return;
  st.modeTask = t.taskId;
  const kind = `${t.taskType || ''} ${t.taskGroup || ''}`;
  $('mode').title = `Loại task DRES: ${kind.trim() || 'không rõ'}. Bấm để đổi tay.`;
  if (kind.trim()) setMode(/\bqa\b|question|answer|text/i.test(kind) ? 'qa' : 'kis');
}
async function submitText(answer) {
  answer = answer.trim().replace(/\s+/g, ' ');
  if (!answer) return toast('Gõ câu trả lời trước khi nộp.', 'bad');
  if (S.get('submit.confirm') && !confirm(`Nộp câu trả lời QA lên DRES?\n\n"${answer}"`)) return;
  toast('Đang nộp câu trả lời...', '', 2000);
  let r;
  try { r = await api('/api/submit', { text: answer }); } catch (e) { return toast(e.message, 'bad', 0); }
  const ok = !!(r.raw && r.raw.includes('CORRECT') && !r.raw.includes('WRONG'));
  toast(`"${answer}": ${r.status} · ${r.message}`, ok ? 'ok' : 'bad', ok ? 6000 : 0);
  checkTask();
}

async function pull() {
  $('task').disabled = true;
  try {
    const t = await fetchTask();
    if (!t.query) { toast(`Chưa có đề (task: ${t.taskStatus || '?'}).`); return; }
    adopt(t);
    await search();
  } catch (e) {
    toast(e.message || 'Lỗi kéo đề', 'bad');
  } finally {
    $('task').disabled = false;
  }
}

// Chỉ báo, không đổi ô đề hay kết quả đang xem
async function checkTask() {   // trả về true khi DRES có trả lời
  if (st.polling) return false;
  st.polling = true;
  try {
    const t = await fetchTask();
    if (!t.query) return true;
    const n = levelsOf(t.query).length;
    if (!st.seen) { st.seen = { taskId: t.taskId, n }; return true; }
    const newTask = t.taskId !== st.seen.taskId, more = !newTask && n > st.seen.n;
    if (!newTask && !more) return true;
    if (st.pending && st.pending.taskId === t.taskId && levelsOf(st.pending.query).length === n) return true;
    st.pending = t;
    st.pendingText = newTask ? `Có task mới (${t.taskId || '?'}), ${n} level` : `Có gợi ý mới (L${n})`;
    showPending();
    if (S.get('poll.sound')) beep();
    return true;
  } catch (e) {
    $('task-chip').title = 'Lần kiểm tra gần nhất lỗi: ' + (e.message || e);
    return false;
  } finally {
    st.polling = false;
  }
}

function startPoll() {
  clearInterval(st.poll);
  const sec = S.get('poll.seconds');
  if (sec) st.poll = setInterval(() => { if (!document.hidden) checkTask(); }, sec * 1000);
}

function showPending() {
  $('banner').hidden = $('d-hint').hidden = !st.pending;
  $('banner-text').textContent = st.pendingText || '';
  $('d-hint').textContent = `${st.pendingText || ''} (N)`;
  measureHeader();
}
function usePending() {
  if (!st.pending) return;
  if ($('dlg').open) $('dlg').close();
  adopt(st.pending); search();
}
async function hintKey() {   // phím N
  if (st.pending) { usePending(); return; }
  if (!st.seen) { pull(); return; }
  const asked = await checkTask();
  if (!st.pending) toast(asked ? 'Chưa có gợi ý mới.' : 'Chưa hỏi được DRES. Thử lại sau giây lát.', asked ? '' : 'bad', 2500);
}
$('banner-go').onclick = $('d-hint').onclick = usePending;
$('banner-skip').onclick = () => {   // bỏ qua: coi như đã thấy, chỉ báo lại khi có thay đổi tiếp
  if (st.pending) st.seen = { taskId: st.pending.taskId, n: levelsOf(st.pending.query).length };
  st.pending = null; showPending();
};

// ---------------------------------------------------------------- nộp
function askConfirm(id) {
  return new Promise((resolve) => {
    const d = $('confirm');
    $('c-img').src = imgUrl(id, true);
    $('c-img').alt = id;
    $('c-id').textContent = id;
    const prev = submittedOf(id);
    $('c-prev').textContent = prev ? `Ảnh này đã nộp trước đó (${prev.ok ? 'đúng' : 'sai'}).` : '';
    d.returnValue = '';
    d.onclose = () => resolve(d.returnValue === 'yes');
    $('c-yes').onclick = () => d.close('yes');
    d.showModal();
    $('c-yes').focus();
  });
}

async function submitId(id) {
  if (!id) return;
  if (st.mode === 'qa') return toast('Đang ở chế độ Nộp QA. Bấm "Nộp ảnh" (hoặc phím Q) để nộp ảnh.', 'bad');
  if (S.get('submit.confirm') && !(await askConfirm(id))) return;
  toast(`Đang nộp ${id}...`, '', 2000);
  let r;
  try {
    r = await api('/api/submit', { id });
  } catch (e) {
    toast(`${id}: ${e.message}`, 'bad', 0);
    return;
  }
  const ok = !!(r.raw && r.raw.includes('CORRECT') && !r.raw.includes('WRONG'));
  toast(`${id}: ${r.status} · ${r.message}`, ok ? 'ok' : 'bad', ok ? 6000 : 0);
  if (r.status && r.status < 400) markSubmitted(id, ok);
  if ($('dlg').open) $('dlg').close();
  render();
  checkTask();   // chỉ cập nhật đồng hồ + banner, không tự tìm lại
}

// ---------------------------------------------------------------- ảnh chi tiết
async function openDetail(id, anchor = id) {
  if (!id) return;
  Object.assign(st, { current: id, anchor });
  const q = encodeURIComponent(id);
  const [r, frames] = await Promise.all([api(`/api/detail?id=${q}`), st.frames.includes(id) ? st.frames : api(`/api/frames?id=${q}`)])
    .catch((e) => { if (st.current === id) toast(e.message, 'bad'); return []; });
  if (!r && st.current === id) Object.assign(st, st.shown);   // lỗi tải: ảnh cũ vẫn trên màn hình, nộp/loại phải trỏ vào nó
  if (!r || st.current !== id) return;
  const big = new Image();
  big.src = imgUrl(id);
  await big.decode().catch(() => {});   // tải xong mới đổi ảnh: tua không nháy đen
  if (st.current !== id) return;
  st.shown = { current: id, anchor };
  const k = st.results.findIndex((x) => x.id === anchor);
  $('title').textContent = id;
  $('d-pos').textContent = k >= 0 ? `#${k + 1} / ${st.results.length}` : 'ảnh lân cận';
  $('d-prev').disabled = k <= 0; $('d-next').disabled = k < 0 || k >= st.results.length - 1;
  $('d-trash').innerHTML = `<svg class="i"><use href="#i-trash"/></svg>${Trash.ids(st.trashKey).includes(id) ? 'Khôi phục' : 'Loại'}`;
  const done = submittedOf(id);
  $('sub').innerHTML = `<svg class="i"><use href="#i-send"/></svg>${done ? 'Nộp lại' : 'Nộp'}`;
  if (frames !== st.frames) { st.frames = frames; $('tl-clips').replaceChildren(); }   // sang giờ khác: vẽ lại timeline
  const at = frames.indexOf(id), off = at - frames.indexOf(anchor);
  $('f-prev').disabled = at <= 0; $('f-next').disabled = at >= frames.length - 1; $('f-home').disabled = id === anchor;
  $('f-pos').textContent = `Frame ${at + 1} / ${frames.length} · ` + (off ? `${off < 0 ? 'trước' : 'sau'} ảnh gốc ${Math.abs(off)} frame` : 'ảnh gốc');
  st.preload = [at - 1, at + 1, at + 2].map((i) => frames[i]).filter(Boolean).map((n) => { const im = new Image(); im.src = imgUrl(n); return im; });
  // box người: toạ độ pixel ảnh gốc 1280x720; xanh = người được ghép với một cụm trong đề
  const hits = new Set(((st.why[id] || {}).pairs || []).map((p) => p.person).filter(Boolean));
  const mode = S.get('detail.boxes');
  const boxes = mode === 'off' ? [] : r.people.map((p, i) => ({ p, i })).filter(({ p }) => mode === 'all' || hits.has(p.id));
  $('big').innerHTML = `<div class="frame"><img alt="${esc(id)}" src="${imgUrl(id)}">` + boxes.map(({ p, i }) =>
    `<div class="box${hits.has(p.id) ? ' hit' : ''}" style="left:${p.box[0] / 12.8}%;top:${p.box[1] / 7.2}%;width:${(p.box[2] - p.box[0]) / 12.8}%;height:${(p.box[3] - p.box[1]) / 7.2}%"><b>p${i + 1}</b></div>`).join('') + '</div>';
  $('meta').hidden = !S.get('detail.meta');
  $('meta').innerHTML = '<ul>' + r.people.map((p, i) => `<li>p${i + 1}: <b>${esc(p.name || '?')}</b> · ${esc(p.action || '')} · ${esc(p.look)}</li>`).join('') + '</ul>'
    + (r.rois.length ? `<div>Vùng: ${esc(r.rois.join(' · '))}</div>` : '') + `<div>Vật: ${esc(r.objects.join(', '))}</div>`;
  if (!$('dlg').open) { $('dlg').showModal(); $('dlg').scrollTop = 0; }   // showModal tự focus d-body, kéo khuất đầu ảnh
  fitFrame();   // sau showModal: dialog đóng thì clientWidth = 0
  drawTimeline();
}

// Box tính theo % khung ảnh: khung phải ôm sát ảnh khi ảnh bị co theo chiều cao (object-fit: contain)
function fitFrame() {
  const frame = $('big').querySelector('.frame'), img = frame?.querySelector('img');
  if (!img) return;
  const fit = () => {
    const maxH = parseFloat(getComputedStyle(img).maxHeight) || Infinity;
    const w = Math.min($('big').clientWidth, maxH * 16 / 9);
    frame.style.width = w + 'px';
  };
  if (img.complete) fit(); else img.onload = fit;
}

// ---------------------------------------------------------------- timeline kiểu trình dựng video (timeline.js)
const frameW = () => Timeline.ZOOMS[st.zoom];

function drawTimeline(center) {
  const w = frameW(), { tile, tick } = Timeline.layout(w), frames = st.frames;
  if (!$('tl-clips').childElementCount) {
    $('tl-in').style.width = frames.length * w + 'px';
    $('tl-clips').replaceChildren(...frames.filter((_, i) => i % tile === 0).map((id, t) => {
      const im = document.createElement('img');
      im.loading = 'lazy'; im.alt = ''; im.draggable = false;
      im.style.width = Math.min(tile, frames.length - t * tile) * w + 'px';
      im.src = imgUrl(id, true);
      return im;
    }));
    center = true;
  }
  const at = new Map(frames.map((id, i) => [id, i]));
  $('tl-ruler').innerHTML = frames.map((id, i) => (i % tick ? '' : `<span style="left:${i * w}px">${esc(id.split('_')[1])}</span>`)).join('')
    + st.results.map((x, k) => (at.has(x.id) ? `<i class="${x.id === st.anchor ? 'anchor' : ''}" style="left:${(at.get(x.id) + 0.5) * w}px" title="Kết quả #${k + 1} · ${esc(x.id)}"></i>` : '')).join('');
  if (!st.scrubbing) placeHead(at.get(st.current), center);   // đang kéo: con trỏ theo chuột, không giật về frame vừa tải xong
}

function placeHead(i, center) {
  const w = frameW(), tl = $('tl'), x = i * w;
  $('tl-head').style.width = w + 'px';
  $('tl-head').style.transform = `translateX(${x}px)`;
  if (center || (!st.scrubbing && (x < tl.scrollLeft || x + w > tl.scrollLeft + tl.clientWidth))) tl.scrollLeft = x + w / 2 - tl.clientWidth / 2;
}

function zoomTimeline(step) {
  const z = Math.min(Timeline.ZOOMS.length - 1, Math.max(0, st.zoom + step));
  $('z-out').disabled = z === 0; $('z-in').disabled = z === Timeline.ZOOMS.length - 1;
  if (z === st.zoom) return;
  st.zoom = z;
  $('tl-clips').replaceChildren();
  drawTimeline();
}

// Kéo nhanh hơn tốc độ tải: chỉ tải frame mới nhất dưới con trỏ, bỏ các frame ở giữa
async function scrubTo(i) {
  const busy = st.want !== null;
  st.want = i;
  if (busy) return;
  let done = -1;
  while (st.want !== done) { done = st.want; await goFrame(st.frames[done]); }
  st.want = null;
}

function scrub(e) {
  const tl = $('tl'), box = tl.getBoundingClientRect();
  if (e.clientX > box.right - 24) tl.scrollLeft += 16;   // kéo tới mép thì cuộn tiếp
  else if (e.clientX < box.left + 24) tl.scrollLeft -= 16;
  const i = Timeline.frameAt(e.clientX - $('tl-in').getBoundingClientRect().left, frameW(), st.frames.length);
  placeHead(i); scrubTo(i);
}
$('tl-in').onpointerdown = (e) => {
  if (e.button || !st.frames.length) return;
  $('tl-in').setPointerCapture(e.pointerId);
  st.scrubbing = true; scrub(e);
};
$('tl-in').onpointermove = (e) => { if (st.scrubbing) scrub(e); };
$('tl-in').onpointerup = $('tl-in').onpointercancel = () => {
  st.scrubbing = false;
  if (detailReady()) placeHead(st.frames.indexOf(st.current));
};
$('tl').addEventListener('wheel', (e) => {   // chuột thường không có cuộn ngang
  if (e.ctrlKey || e.shiftKey || !e.deltaY) return;
  e.preventDefault(); $('tl').scrollLeft += e.deltaY;
}, { passive: false });

const goFrame = (id) => (id && id !== st.current ? openDetail(id, st.anchor) : undefined);   // giữ nguyên kết quả gốc để quay về
const stepFrame = (step) => {
  const at = st.frames.indexOf(st.current);
  return at < 0 ? undefined : goFrame(st.frames[Math.min(st.frames.length - 1, Math.max(0, at + step))]);
};
const goHome = () => { if (st.current !== st.anchor) openDetail(st.anchor); };
const detailReady = () => st.shown?.current === st.current;   // ảnh trên màn hình đúng là ảnh sắp nộp/loại

function stepDetail(step) {
  const k = st.results.findIndex((x) => x.id === st.anchor);
  const n = st.results[k + step];
  if (k >= 0 && n) {
    openDetail(n.id);
    const page = Math.floor((k + step) / perPage()) * perPage();
    if (page !== st.page) { st.page = page; render(); }
  }
}

// ---------------------------------------------------------------- popup chung
document.querySelectorAll('dialog').forEach((d) => {
  d.addEventListener('click', (e) => {
    if (e.target.closest('[data-close]')) d.close(e.target.closest('[data-close]').value || '');
    else if (e.target === d) d.close();   // bấm nền ngoài popup
  });
});

$('open-set').onclick = () => { S.renderPanel($('set-panel'), onSetting); $('settings').showModal(); };
$('open-keys').onclick = () => $('keys').showModal();
$('open-cfg').onclick = () => { loadConfig(); $('cfg').showModal(); };
$('s-contest').onclick = () => {
  S.useContest(); S.renderPanel($('set-panel'), onSetting); S.SCHEMA.forEach((s) => onSetting(s.key));
  toast('Đã bật cấu hình thi. Chỉnh lại từng mục ở trên nếu cần.', 'ok');
};
$('s-reset').onclick = () => {
  if (!confirm('Khôi phục toàn bộ setting về mặc định?')) return;
  S.reset(); S.renderPanel($('set-panel'), onSetting); S.SCHEMA.forEach((s) => onSetting(s.key));
  toast('Đã khôi phục mặc định', 'ok');
};
$('s-export').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([S.exportJson()], { type: 'application/json' }));
  a.download = 'castle-search-settings.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$('s-import').onclick = () => $('s-file').click();
$('s-file').onchange = async () => {
  const f = $('s-file').files[0];
  $('s-file').value = '';
  if (!f) return;
  try {
    const skipped = S.importJson(await f.text());
    S.renderPanel($('set-panel'), onSetting); S.SCHEMA.forEach((s) => onSetting(s.key));
    toast(skipped ? `Đã nhập; bỏ qua ${skipped} khoá không hợp lệ` : 'Đã nhập setting', skipped ? '' : 'ok');
  } catch (e) {
    toast(e.message, 'bad');
  }
};

// ---------------------------------------------------------------- phím tắt
$('go').onclick = () => search();
$('task').onclick = () => pull();
$('prev').onclick = () => move(-1);
$('next').onclick = () => move(1);
$('d-prev').onclick = () => stepDetail(-1);
$('d-next').onclick = () => stepDetail(1);
$('sub').onclick = () => { if (detailReady()) submitId(st.current); };
$('f-prev').onclick = (e) => stepFrame(e.shiftKey ? -10 : -1);
$('f-next').onclick = (e) => stepFrame(e.shiftKey ? 10 : 1);
$('f-home').onclick = goHome;
$('dlg').addEventListener('close', () => { st.current = st.shown = null; });   // ảnh đang tải dở không được mở lại popup
$('z-out').onclick = () => zoomTimeline(-1);
$('z-in').onclick = () => zoomTimeline(1);
const toggleCompact = () => { S.set('ui.compact', !S.get('ui.compact')); onSetting('ui.compact'); };
$('compact').onclick = toggleCompact;
$('d-trash').onclick = () => { if (detailReady()) toggleCurrent(); };
$('open-trash').onclick = () => { renderTrash(); $('trash').showModal(); };
$('t-all').onclick = () => { changeTrash(Trash.clear(st.trashKey)); renderTrash(); };
$('parse').onclick = parseOnly;
for (const b of $('mode').querySelectorAll('button')) b.onclick = () => setMode(b.dataset.mode, true);
$('qa').onsubmit = (e) => { e.preventDefault(); submitText($('qa-text').value); };
st.mode = 'kis';
$('q').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); e.target.blur(); search(); } });   // rời ô nhập để phím Delete, 1–9 dùng được ngay
$('q').addEventListener('input', () => { if (st.level !== null) { st.level = null; renderLevels(); } });

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches?.('input, textarea, select')) return;
  const letter = e.repeat || $('confirm').open ? '' : e.key.toLowerCase();
  if ($('dlg').open && !$('confirm').open) {
    if (letter === 'z') undoReject();
    if (letter === 'n') hintKey();
    if (e.key === 'ArrowRight') { e.preventDefault(); stepDetail(1); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); stepDetail(-1); }
    if (e.key === '-' || e.key === '+' || e.key === '=') { zoomTimeline(e.key === '-' ? -1 : 1); return; }
    if (e.key === 'Home' || e.key === 'End') { e.preventDefault(); goFrame(st.frames.at(e.key === 'Home' ? 0 : -1)); }
    const step = { ',': -1, '.': 1, '<': -10, '>': 10 }[e.key];
    if (step && (!e.repeat || detailReady())) stepFrame(step);   // giữ phím: chờ frame hiện xong mới đi tiếp
    if (e.key === '/') { e.preventDefault(); goHome(); }
    if ((letter === 'x' || letter === 'delete') && detailReady()) toggleCurrent();
    if (e.key === 'Enter' && !e.target.closest('button')) { e.preventDefault(); if (detailReady()) submitId(st.current); }
    return;
  }
  if (anyDialogOpen()) return;
  if (e.key === 'ArrowRight') move(1);
  else if (e.key === 'ArrowLeft') move(-1);
  else if (e.key === '/') { e.preventDefault(); $('q').focus(); }
  else if (e.key === '?') $('keys').showModal();
  else if (letter === 'z') undoReject();
  else if (letter === 'n') hintKey();
  else if (letter === 'f') toggleCompact();
  else if (letter === 'x' || letter === 'delete') ($('grid').querySelector('.cell:hover') || $('grid').querySelector('.cell:focus-within'))?.querySelector('.reject').click();
  else if (e.key === 'q' || e.key === 'Q') setMode(st.mode === 'qa' ? 'kis' : 'qa', true);
  else if (/^[1-9]$/.test(e.key)) { const x = st.results[st.page + Number(e.key) - 1]; if (x && Number(e.key) <= perPage()) openDetail(x.id); }
});

// ---------------------------------------------------------------- cấu hình DRES
async function loadConfig() {
  const c = await api('/api/config').catch(() => ({}));
  for (const el of $('cfgForm').elements) if (el.name) el.value = c[el.name] ?? '';
  $('cfgForm').elements.DRES_PASSWORD.placeholder = c.hasPassword ? 'đã lưu, để trống = giữ nguyên' : 'chưa có';
  return c;
}
$('cfgForm').onsubmit = async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData($('cfgForm')));
  try {
    await api('/api/config', body);
    $('cfgMsg').textContent = 'Đã lưu vào .env';
    toast('Đã lưu cấu hình DRES', 'ok');
    loadConfig();
  } catch (err) {
    $('cfgMsg').textContent = 'Lỗi: ' + err.message;
  }
};

// ---------------------------------------------------------------- khởi động
window.addEventListener('resize', () => { measureHeader(); fitFrame(); });
applyLook();
startPoll();
const namesReady = api('/api/names').then((n) => { st.names = Array.isArray(n) ? n : []; }).catch(() => {});
loadConfig().then((c) => { if (!c.DRES_USERNAME || !c.hasPassword) $('cfg').showModal(); });

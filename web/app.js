/* app.js: the tool, in the grower's words. Every number, every disease name and every sentence about a disease comes
   from the API at runtime: GET /api/meta, GET /api/weather, POST /api/diagnose, POST /api/batch.
   The photograph says what the tree has; the grower's answers and the weather say why. A field the server does not
   send leaves its line out: nothing technical stands in for it.
   Every section is one pair: the words on the left, the photograph, the chart or the tool's panel on the right.
   No block scrolls inside itself: charts are drawn at the size of their box and long lists are paged. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const LS_REGION = 'cdsr.region';
const state = { meta: null, region: null, file: null, sample: null, result: null, weather: null, url: null, answers: {}, trust: false };

/* ---------------------------------------------------------------- numbers and text, Vietnamese format */
const nf = d => new Intl.NumberFormat('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });
const ok = x => typeof x === 'number' && isFinite(x);
const fnum = (x, d = 0) => (ok(x) ? nf(d).format(x) : '–');
const fpct = (x, d = 1) => (ok(x) ? nf(d).format(x * 100) + '%' : '–');
const fprob = p => (!ok(p) ? '–' : p > 0 && p < 0.001 ? '<0,1%' : fpct(p, 1));
const lowerFirst = s => (s ? s.charAt(0).toLowerCase() + s.slice(1) : '');
const fold = s => String(s ?? '').normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/đ/g, 'd').replace(/Đ/g, 'D').toLowerCase();
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const getPath = (o, p) => p.split('.').reduce((a, k) => (a == null ? a : a[k]), o);
const fmtBy = (v, f) => (f === 'pct1' ? fpct(v, 1) : f === 'pct0' ? fpct(v, 0) : f === 'int' ? fnum(v, 0) : String(v));
const txt = v => (typeof v === 'string' ? v.trim() : '');
const arr = v => (Array.isArray(v) ? v : []);
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const phone = () => matchMedia('(max-width: 639px)').matches;
const narrow = () => matchMedia('(max-width: 1023px)').matches;
const fixedLayout = () => matchMedia('(min-width: 1280px) and (min-height: 860px)').matches;   /* the sections are fixed screens */

function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'svg') n.innerHTML = v;   // charts and icons only: built from numbers and escaped labels
    else if (k === 'style') n.style.cssText = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat(Infinity)) if (k != null && k !== false) n.append(k.nodeType ? k : document.createTextNode(String(k)));
  return n;
}
const note = t => el('p', { class: 'note', text: t });
const fill = (node, ...kids) => { node.replaceChildren(...kids.flat(Infinity).filter(k => k != null && k !== false)); return node; };
const errBox = (msg, retry) => el('p', { class: 'err', role: 'alert' }, msg, retry && el('button', { class: 'lk', type: 'button', onclick: retry }, 'Thử lại'));

async function api(path, opts) {
  let res;
  try { res = await fetch(path, opts); }
  catch (e) { if (e.name === 'AbortError') throw e; throw new Error('Không kết nối được với công cụ. Bà con kiểm tra mạng rồi thử lại.'); }
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    const d = body && body.detail;
    throw new Error(typeof d === 'string' && d ? d : 'Công cụ đang gặp trục trặc. Bà con thử lại sau.');
  }
  if (body == null) throw new Error('Công cụ trả lời không đọc được. Bà con thử lại.');
  return body;
}

/* a chart draws itself at the width and height its box really has (also when its tab opens or the screen turns) */
const charts = new WeakMap();
function paint(box) {
  const st = charts.get(box);
  if (!st || !st.draw) return;
  const w = Math.floor(box.clientWidth), h = Math.floor(box.clientHeight);
  if (w < 60 || h < 60 || (w === st.w && h === st.h)) return;
  st.w = w; st.h = h;
  box.innerHTML = st.draw(w, h);
}
function chart(box, draw) {
  box.classList.add('chartbox');
  let st = charts.get(box);
  if (!st) {
    st = { w: 0, h: 0, draw: null };
    charts.set(box, st);
    if (typeof ResizeObserver === 'function') new ResizeObserver(() => paint(box)).observe(box);
  }
  st.draw = draw; st.w = 0; st.h = 0;
  paint(box);
  return box;
}
const unchart = (box, ...kids) => { const st = charts.get(box); if (st) st.draw = null; return fill(box, ...kids); };
const levelTone = l => { const s = fold(l); return s.startsWith('cao') ? 'bad' : s.startsWith('trung') ? 'warn' : 'ok'; };
const meter = (v, tone) => el('div', { class: `meter${tone ? ' meter--' + tone : ''}`, 'aria-hidden': 'true' }, el('i', { style: `width:${Math.max(0, Math.min(1, v || 0)) * 100}%` }));

/* a list that never scrolls inside itself: on a fixed screen it shows the items that fit its height, in a growing
   section a set number, and pages the rest */
const pagers = new Map();
function paged(list, bar, items, render, { per = 3, empty = null } = {}) {
  const st = { page: 0, starts: [0] };
  const draw = () => {
    list.replaceChildren();
    if (!items.length) { if (empty) list.append(empty()); bar.hidden = true; return; }
    bar.hidden = false;
    if (!bar.firstChild) bar.append(el('span', { text: ' ' }));
    const start = st.starts[st.page] ?? 0;
    const measured = fixedLayout() && list.clientHeight > 40;
    let i = start;
    for (; i < items.length; i++) {
      const node = render(items[i], i);
      list.append(node);
      if (i > start && (measured ? list.scrollHeight > list.clientHeight + 1 : i - start >= per)) { node.remove(); break; }
    }
    st.starts[st.page + 1] = i;
    const more = i < items.length;
    if (st.page === 0 && !more) { bar.hidden = true; return; }
    fill(bar,
      el('button', { class: 'lk', type: 'button', disabled: st.page === 0, onclick: () => { st.page--; draw(); } }, 'Trước'),
      el('button', { class: 'lk', type: 'button', disabled: !more, onclick: () => { st.page++; draw(); } }, 'Sau'),
      el('span', { text: `${fnum(start + 1)} - ${fnum(i)} / ${fnum(items.length)}` }));
  };
  const p = { redraw: () => { st.page = 0; st.starts = [0]; draw(); } };
  pagers.set(list, p);
  draw();
  return p;
}

/* ---------------------------------------------------------------- meta: figures, regions, sample photos, questions, diseases */
function fillMeta(meta) {
  $$('[data-fill]').forEach(n => {
    let v = getPath(meta, n.dataset.fill);
    if (v === undefined) v = getPath(meta.model || {}, n.dataset.fill);
    if (v == null) return;
    const t = fmtBy(v, n.dataset.fmt);
    if (n.textContent !== t) n.textContent = t;
  });
  // a figure the server does not send takes its sentence with it
  $$('[data-need]').forEach(n => { let v = getPath(meta, n.dataset.need); if (v === undefined) v = getPath(meta.model || {}, n.dataset.need); n.hidden = !ok(v); });
}
function setRegions(regions) {
  let saved = null;
  try { saved = localStorage.getItem(LS_REGION); } catch { /* storage off */ }
  state.region = regions.some(r => r.key === saved) ? saved : regions[0]?.key ?? null;
  $$('select[data-region]').forEach(sel => {
    sel.replaceChildren(...regions.map(r => el('option', { value: r.key, text: txt(r.note) ? `${r.name} (${r.note})` : r.name })));
    sel.value = state.region;
    sel.disabled = false;
    sel.addEventListener('change', () => changeRegion(sel.value));
  });
}
function changeRegion(key) {
  if (!key || key === state.region) return;
  state.region = key;
  try { localStorage.setItem(LS_REGION, key); } catch { /* storage off */ }
  $$('select[data-region]').forEach(s => { s.value = key; });
  loadWeather();
  if (state.file) diagnose(state.file, { sample: state.sample, user: false, keep: true });
}
/* the sample tiles: as many columns as the window allows, every row full or nearly full */
function layoutThumbs() {
  const box = $('#samples');
  const n = [...box.children].filter(c => getComputedStyle(c).display !== 'none').length;
  if (!n) return;
  const mc = parseInt(getComputedStyle(box).getPropertyValue('--max-cols'), 10) || 8;
  box.style.setProperty('--cols', String(Math.ceil(n / Math.ceil(n / mc))));
}
function setSamples(samples) {
  $('#samples').replaceChildren(...samples.map((s, i) => el('button', {
    class: 'thumb', type: 'button', 'aria-pressed': 'false', 'data-file': s.file, 'aria-label': `Ảnh mẫu ${i + 1}: ${s.name_vi}`, title: s.name_vi,
    onclick: () => runSample(s, true),
  }, el('img', { src: s.file, alt: '', loading: 'lazy' }))));
  layoutThumbs();
}
async function sampleFile(s) {
  const r = await fetch(s.file);
  if (!r.ok) throw new Error('Không tải được ảnh mẫu.');
  const b = await r.blob();
  return new File([b], s.file.split('/').pop(), { type: b.type || 'image/jpeg' });
}
async function runSample(s, user) {
  try { await diagnose(await sampleFile(s), { sample: s, user }); }
  catch (e) { showToolError(e.message); }
}

/* ---------------------------------------------------------------- what the grower tells the tool */
/* one row of choices per question, none required; a second press takes an answer back; an answer runs the analysis again */
let ansT = 0;
function answer(key, value, input) {
  if (state.answers[key] === value) { delete state.answers[key]; input.checked = false; }
  else state.answers[key] = value;
  clearTimeout(ansT);
  ansT = setTimeout(() => { if (state.file) diagnose(state.file, { sample: state.sample, user: false, keep: true }); }, 350);
}
function setQuestions(qs) {
  const box = $('#qs');
  if (!qs.length) { fill(box, note('Chưa có câu hỏi nào. Công cụ phân tích theo thời tiết của vùng.')); return; }
  fill(box, qs.map(q => el('fieldset', { class: 'q' },
    el('legend', { class: 'q__t', text: q.text }),
    el('div', { class: 'q__o' }, arr(q.options).map(o => el('label', { class: 'opt' },
      el('input', { type: 'radio', name: `q-${q.key}`, value: o.value, onclick: e => answer(q.key, o.value, e.currentTarget) }),
      el('span', { text: o.label })))))));
  layoutQuestions();
}
/* as many questions at a time as the panel holds: a wide screen all of them where they fit, a phone at least three.
   "Thêm câu hỏi" brings the next ones (an answer given stays given); the last page slides back so it is as full */
let qPage = 0, qPer = 0;
function layoutQuestions(step = 0) {
  const qs = $$('#qs .q'), btn = $('#qs-more'), at = $('#qs-at'), box = $('#ask');
  if (!qs.length) return;
  const show = (per, move) => {
    const pages = Math.ceil(qs.length / per);
    qPage = pages > 1 ? (qPage + move) % pages : 0;
    const from = Math.min(qPage * per, Math.max(0, qs.length - per));
    qs.forEach((q, i) => { q.hidden = i < from || i >= from + per; });
    btn.hidden = pages < 2;
    btn.textContent = qPage === pages - 1 ? 'Về câu hỏi đầu' : 'Thêm câu hỏi';
    at.textContent = pages < 2 ? '' : `Câu ${fnum(from + 1)} - ${fnum(Math.min(qs.length, from + per))} / ${fnum(qs.length)}`;
  };
  if (step && qPer) { show(qPer, step); return; }
  const sec = box.closest('section'), cap = phone() ? parseFloat(getComputedStyle(sec).minHeight) || 0 : 0;
  const fits = () => box.scrollHeight <= box.clientHeight + 1 && (!cap || sec.getBoundingClientRect().height <= cap + 1);
  const tries = (phone() ? [qs.length, 7, 6, 5, 4, 3] : fixedLayout() ? [qs.length, 6, 4, 2] : [qs.length]).filter((n, i) => i === 0 || n < qs.length);
  for (const per of tries) { qPer = per; show(per, 0); if (fits()) break; }
}
const answersJson = () => (Object.keys(state.answers).length ? JSON.stringify(state.answers) : '');

/* ---------------------------------------------------------------- one photograph */
let seq = 0, ctrl = null;
function showToolError(msg) {
  const box = $('#tool-error');
  box.textContent = msg || '';
  box.hidden = !msg;
}
function setPhoto(file, sample) {
  if (state.url) URL.revokeObjectURL(state.url);
  state.trust = false;
  state.url = sample ? null : URL.createObjectURL(file);
  const src = sample ? sample.file : state.url;
  for (const img of [$('#hero-photo'), $('#res-photo'), $('#qa-photo'), $('#do-photo')]) {
    img.hidden = false;
    img.onerror = () => { img.hidden = true; };   // a file that is no picture: the frame stays, without a broken icon
    img.src = src;
  }
  $('#res-overlay').hidden = true;
  $('#res-overlay').removeAttribute('src');
  setView('orig');
  $('#view-attn').disabled = true;
  $$('#samples .thumb').forEach(b => b.setAttribute('aria-pressed', String(!!sample && b.dataset.file === sample.file)));
}
function setView(v) {
  $('#view-orig').setAttribute('aria-pressed', String(v === 'orig'));
  $('#view-attn').setAttribute('aria-pressed', String(v === 'attn'));
  $('#res-overlay').hidden = v !== 'attn' || !$('#res-overlay').getAttribute('src');
}
function busy(on) {
  for (const id of ['#result', '#why', '#todo']) $(id).setAttribute('aria-busy', String(on));
  for (const id of ['#result', '#vc', '#why-list', '#do-box']) $(id).classList.toggle('is-busy', on);
  $('#tool-status').textContent = on ? 'Đang xem ảnh…' : '';
}
const goResult = () => $('#ket-qua').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth' });
/* after a photo the user chose: a phone always goes to the result; a wide screen only when the
   tool on the first screen (which shows the verdict itself) is out of view */
function showResult() {
  const r = $('#ket-qua').getBoundingClientRect();
  if (r.top < innerHeight * 0.5 && r.bottom > innerHeight * 0.5) return;
  if (phone() || scrollY > innerHeight * 0.5) goResult();
}
/* keep: the same photograph read again (another region, another answer): the pictures stay as they are */
async function diagnose(file, { sample = null, user = true, keep = false } = {}) {
  // a file that is too heavy or that the browser cannot read as a picture never leaves the device:
  // the result on the page stays as it is
  showToolError('');
  const max = state.meta?.limits?.max_upload_mb;
  if (ok(max) && file.size > max * 1048576) {
    showToolError(`Ảnh nặng ${fnum(file.size / 1048576, 1)} MB, quá mức ${fnum(max)} MB. Bà con chọn ảnh nhẹ hơn.`);
    return;
  }
  if (!sample && !keep && typeof createImageBitmap === 'function') {
    try { (await createImageBitmap(file)).close?.(); }
    catch { showToolError('Không đọc được tệp này thành ảnh. Bà con chọn tệp ảnh JPG, PNG hoặc WebP.'); return; }
  }
  const my = ++seq;
  if (ctrl) ctrl.abort();
  ctrl = new AbortController();
  state.file = file; state.sample = sample;
  if (!keep) setPhoto(file, sample);
  busy(true);
  try {
    const fd = new FormData();
    fd.append('file', file, file.name || 'anh.jpg');
    fd.append('region', state.region || '');
    if (answersJson()) fd.append('answers', answersJson());
    if (state.trust) fd.append('trust', '1');
    const r = await api('/api/diagnose', { method: 'POST', body: fd, signal: ctrl.signal });
    if (my !== seq) return;
    state.result = r;
    renderResult(r, sample);
    if (r.weather && r.weather.available !== false && r.weather.region?.key === state.region) useWeather(r.weather);
    else followPressure();
    if (user) showResult();
  } catch (e) {
    if (e.name === 'AbortError' || my !== seq) return;
    state.result = null;
    renderFailure(e.message);
    if (user) showResult();
  } finally {
    if (my === seq) busy(false);
  }
}
const setVc = (k, t) => { const n = $(`#vc [data-v="${k}"]`); if (n) { n.textContent = t || ''; n.hidden = !t; } };
function renderFailure(msg) {
  showToolError(msg);
  $('#vc').classList.add('is-fail');
  setVc('name', 'Chưa có kết quả'); setVc('sub', ''); setVc('prob', ''); setVc('adv', 'Bà con chọn ảnh khác để thử lại.');
  const c = $('#vc [data-v="chip"]'); c.className = 'chip chip--bad'; c.textContent = 'Lỗi';
  fill($('#verdict'), errBox(msg));
  const act = $('#action'); act.className = 'act';
  fill(act, note('Chưa có kết quả. Bà con chọn ảnh khác để thử lại.'));
  fill($('#why-list'), note('Chưa có kết quả nên chưa phân tích được vì sao cây bị.'));
  fill($('#do-box'), note('Chưa có kết quả. Bà con chọn ảnh khác để thử lại.'));
  $$('#flow .flow__s').forEach(li => {
    li.classList.remove('is-ok', 'is-no');
    const r = $('[data-step-result]', li); if (r) r.textContent = 'Chưa xét được ảnh này';
    const x = $('[data-step-x]', li); if (x) x.replaceChildren();
  });
  $('#file-meta').textContent = '';
  $('#live').textContent = `Lỗi: ${msg}`;
}

/* ---- the grower's words are the server's own: a disease in /api/meta carries the same fields as a prediction */
const classOf = key => (state.meta?.classes || []).find(c => c.key === key) || null;
const certChip = p => `chip ${p?.confident ? 'chip--ok' : 'chip--warn'}`;
const grp = (label, body, cls) => el('div', { class: `act__g${cls ? ' ' + cls : ''}` }, el('p', { class: 'act__l', text: label }), body);
/* on a fixed screen a column holds its text: tighter steps until it does */
function fit(box, steps = ['is-tight', 'is-tighter', 'is-min']) {
  if (!box) return;
  box.classList.remove(...steps);
  if (!fixedLayout()) return;
  for (const c of steps) { if (box.scrollHeight <= box.clientHeight + 1) break; box.classList.add(c); }
}

/* the five questions (#quy-trinh): the server's question, its answer for this photograph and its criterion */
function renderSteps(r) {
  const p = r.prediction || {}, q = r.quality || {}, tr = arr(r.trace), checks = arr(q.checks);
  const bad = checks.filter(c => c.ok === false), second = arr(r.top).find(t => t.key !== p.key && t.probability >= 0.01);
  const extra = {
    1: () => (bad.length ? bad.map(c => el('p', { class: 'x-note is-no', text: txt(c.hint) || `${c.label}: ${c.value}.` }))
      : checks.length ? el('p', { class: 'x-note', text: `${checks.map(c => `${c.label}: ${c.value}`).join('; ')}.` }) : null),
    2: () => (second ? el('p', { class: 'x-note', text: `Cũng có thể là ${lowerFirst(second.name_vi)} (${fprob(second.probability)}).` }) : null),
    3: () => (ok(p.probability) && ok(p.threshold) ? el('div', { class: 'meter-th', role: 'img', 'aria-label': `Độ chắc ${fprob(p.probability)}, cần từ ${fpct(p.threshold, 0)}` },
      meter(p.probability, p.confident ? 'ok' : 'warn'), el('b', { style: `left:${p.threshold * 100}%` })) : null),
  };
  $$('#flow .flow__s').forEach(li => {
    const n = Number(li.dataset.step), t = tr.find(x => x.step === n);
    if (!t) return;
    li.classList.toggle('is-ok', t.ok !== false); li.classList.toggle('is-no', t.ok === false);
    if (txt(t.title)) $('.flow__h', li).textContent = t.title;
    fill($('[data-step-result]', li), el('span', { class: 'sr-only', text: t.ok === false ? 'Cần chú ý: ' : 'Ổn: ' }), t.result);
    if (txt(t.criterion)) $('[data-crit]', li).textContent = t.criterion;
    fill($('[data-step-x]', li), extra[n]?.());
  });
  fit($('#flow'));
}

/* why (#vi-sao): what the analysis used, then the usual reasons, the likeliest first, each with a check in the orchard */
const CHEV = '<svg viewBox="0 0 12 12" width="14" height="14" aria-hidden="true"><path d="M3 4.5l3 3 3-3" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
function reasonRow(x) {
  const d = el('details', { class: `rsn${x.likely ? ' is-likely' : x.unlikely ? ' is-unlikely' : ''}` },
    el('summary', {}, el('span', { class: 'rsn__t', text: x.title }),
      x.likely ? el('span', { class: 'chip chip--ok', text: 'Hợp nhất' }) : x.unlikely ? el('span', { class: 'chip', text: 'Ít khả năng' }) : null,
      el('span', { class: 'rsn__i', svg: CHEV })),
    el('div', { class: 'rsn__b' },
      txt(x.likely_text) && el('p', { class: 'rsn__fit', text: x.likely_text }),
      txt(x.text) && el('p', { text: x.text }),
      txt(x.check) && el('p', {}, el('b', { text: 'Cách tự kiểm tra: ' }), x.check)));
  // a reason opened on a fixed screen: the ones under it give it room
  d.addEventListener('toggle', () => {
    const box = $('#why-list');
    if (!d.open || !fixedLayout()) return;
    const ds = $$('.rsn', box);
    for (let i = ds.length - 1; i >= 0 && box.scrollHeight > box.clientHeight + 1; i--) if (ds[i] !== d) ds[i].open = false;
  });
  return d;
}
/* every reason open where the screen holds them; a phone opens the likeliest and leaves the rest one tap away */
function openReasons() {
  const box = $('#why-list'), ds = $$('.rsn', box);
  box.classList.remove('is-tight', 'is-tighter');
  if (!ds.length) return;
  if (phone()) { ds.forEach((d, i) => { d.open = i === 0; }); return; }
  ds.forEach(d => { d.open = true; });
  if (!fixedLayout()) return;
  const over = () => box.scrollHeight > box.clientHeight + 1;
  if (over()) box.classList.add('is-tight');
  for (let i = ds.length - 1; i > 0 && over(); i--) ds[i].open = false;
  if (over()) box.classList.add('is-tighter');
  if (over()) ds[0].open = false;
}
function renderWhy(r) {
  const p = r.prediction || {}, box = $('#why-list'), sure = !!p.confident, reasons = arr(p.reasons), facts = arr(r.facts_used);
  const head = (title, say) => el('div', { class: 'wy__head' },
    el('div', {}, el('p', { class: 'wy__n', text: title }), txt(say) && el('p', { class: 'wy__say', text: say })),
    el('img', { class: 'wy__thumb', src: $('#res-photo').getAttribute('src'), alt: 'Ảnh đang phân tích' }));
  if (!sure) {
    const bad = arr(r.quality?.checks).filter(c => c.ok === false && txt(c.hint));
    fill(box, head('Chưa phân tích được vì sao', p.certainty_text),
      bad.length > 0 && el('ul', { class: 'dots' }, bad.map(c => el('li', { text: c.hint }))),
      note('Khi ảnh đủ rõ và công cụ đủ chắc, phần này nêu các lý do thường gặp và cách tự kiểm tra ngoài vườn.'));
    layoutQuestions();
    return;
  }
  const by = new Map();
  facts.forEach(f => { const k = txt(f.source) || 'Dữ kiện'; by.set(k, [...(by.get(k) || []), f.text]); });
  fill(box, head(p.name_vi || '–', p.analysis_text),
    facts.length > 0 && el('div', { class: 'used' }, el('p', { class: 'used__l', text: 'Dữ kiện đã dùng' }),
      [...by].map(([src, list]) => el('p', { class: 'used__r' }, el('span', { class: 'used__s', text: `${src}:` }), list.map(t => el('span', { class: 'chip', text: t }))))),
    reasons.length > 0 && txt(p.reasons_note) && el('p', { class: 'wy__note', text: p.reasons_note }),
    reasons.length ? el('div', { class: 'rsns' }, reasons.map(reasonRow)) : txt(p.cause) && el('p', { class: 'act__t', text: p.cause }));
  openReasons();
  layoutQuestions();
}

/* what to do (#nen-lam): how soon, the steps in order, the signs to compare on the tree, a photograph to compare with */
function renderTodo(r, sample) {
  const p = r.prediction || {}, adv = r.advice || {}, sure = !!p.confident, pri = ok(adv.priority) ? adv.priority : 0, acts = arr(adv.actions);
  fill($('#do-box'),
    el('div', { class: `act act--p${pri}` }, el('div', { class: 'act__pri' }, txt(adv.label) && el('b', { text: adv.label }), txt(adv.urgency_text) && el('span', { text: adv.urgency_text }))),
    sure && txt(adv.weather_text) && el('p', { class: 'dn__wx' }, adv.weather_text, txt(adv.weather_source) && el('span', { class: 'dn__src', text: ` ${adv.weather_source}.` })),
    acts.length > 0 && el('div', { class: 'act__g' }, el('p', { class: 'ph-h', text: sure ? 'Việc nên làm, theo thứ tự' : 'Cách chụp lại ảnh' }), el('ol', { class: 'dn__ol' }, acts.map(a => el('li', { text: a })))),
    sure && txt(p.signs) && el('div', { class: 'act__g dn__signs' }, el('p', { class: 'ph-h', text: 'Dấu hiệu để đối chiếu trên cây' }), el('p', { class: 'act__t', text: p.signs })));
  // beside it: the sample photograph of this disease to compare with; when that is the very photograph in hand
  // (or the tool is not sure), the photograph in hand with the places the tool looked at
  const ref = sure ? (state.meta?.samples || []).find(s => s.key === p.key) : null, img = $('#do-photo');
  const useRef = !!ref && !(sample && sample.file === ref.file);
  img.hidden = false;
  if (useRef) { img.src = ref.file; img.alt = `Ảnh mẫu của ${lowerFirst(p.name_vi)} để đối chiếu`; }
  else { if (r.overlay) img.src = r.overlay; img.alt = 'Ảnh đang chẩn đoán, tô sáng chỗ công cụ nhìn kỹ nhất'; }
  fit($('#do-box'));
}

function renderResult(r, sample) {
  const p = r.prediction || {}, adv = r.advice || {};
  const sure = !!p.confident, name = p.name_vi || '–', pri = ok(adv.priority) ? adv.priority : 0;
  const pct = ok(p.probability) && !p.trusted ? fprob(p.probability) : '';

  // the window on the first screen
  setVc('name', name); setVc('prob', pct && `độ chắc ${pct}`); setVc('adv', txt(adv.urgency_text)); setVc('sub', sure ? txt(p.analysis_text) || txt(adv.weather_text) : '');
  const c = $('#vc [data-v="chip"]'); c.className = certChip(p); c.textContent = txt(p.certainty_short) || (sure ? 'Khá chắc' : 'Chưa chắc');
  $('#vc').classList.remove('is-fail');

  // 1. what the tree has; the first words on why
  const others = sure ? [] : arr(r.top).filter(t => t.key !== p.key && t.probability >= 0.01).slice(0, 3);
  fill($('#verdict'),
    el('p', { class: 'vd__name', text: name }),
    el('p', { class: 'vd__top' }, el('span', { class: certChip(p), text: c.textContent }), pct && el('span', { class: 'vd__pct', text: `Độ chắc ${pct}` })),
    txt(p.certainty_text) && el('p', { class: 'vd__why', text: p.certainty_text }),
    // the photograph shows no plant: no disease is named; the grower may still say it is a durian
    p.in_scope === false && !p.trusted && el('button', { class: 'lk', type: 'button', text: 'Đúng là sầu riêng, vẫn xem', onclick: () => { state.trust = true; diagnose(state.file, { sample: state.sample, user: false, keep: true }); } }),
    sure && txt(p.harm_text) && el('p', { class: 'vd__harm', text: p.harm_text }),
    sure && txt(p.cause) && grp('Vì sao cây bị', el('p', { class: 'act__t', text: p.cause })),
    sure && txt(p.analysis_text) && el('p', { class: 'vd__say', text: p.analysis_text }),
    others.length > 0 && grp('Cũng có thể là', el('ul', { class: 'dots' }, others.map(t => el('li', { text: `${t.name_vi} (${fprob(t.probability)})` })))),
    sample && sure && el('p', { class: 'vd__true' }, 'Ảnh mẫu này được ghi là ', el('b', { text: lowerFirst(sample.name_vi) }), sample.key === p.key ? '. Công cụ gọi đúng tên.' : '. Công cụ gọi tên khác.'),
  );
  // how soon, in one line; the steps are in #nen-lam
  const act = $('#action');
  act.className = `act act--p${pri}`;
  fill(act,
    el('div', { class: 'act__pri' }, txt(adv.label) && el('b', { text: adv.label }), txt(adv.urgency_text) && el('span', { text: adv.urgency_text })),
    el('p', { class: 'act__go' }, sure && arr(p.reasons).length ? el('a', { class: 'lk', href: '#vi-sao', text: 'Xem từng lý do' }) : null, el('a', { class: 'lk', href: '#nen-lam', text: sure ? 'Xem việc nên làm' : 'Xem cách chụp lại' })));
  fit($('.rs__side'));

  if (r.overlay) { $('#res-overlay').src = r.overlay; $('#view-attn').disabled = false; $('#qa-photo').src = r.overlay; }
  renderWhy(r);
  renderTodo(r, sample);
  renderSteps(r);
  $('#file-meta').textContent = !sample && r.filename ? `Ảnh đang xem: ${r.filename}.` : '';
  $('#live').textContent = `Kết quả: ${name}, ${lowerFirst(c.textContent)}. ${txt(adv.urgency_text)}`;
}

/* ---------------------------------------------------------------- weather */
function weatherChart(days, W, H) {
  const n = days.length, L = 30, R = 6, cw = (W - L - R) / n, x = i => L + cw * (i + 0.5);
  const base = [58, 44, 44, 40], pad = 26, foot = 18;
  const k = Math.max(0.6, (H - foot - pad * base.length) / base.reduce((a, b) => a + b, 0));
  const bands = [
    { label: 'Nhiệt độ, °C', h: base[0] * k, kind: 'temp' },
    { label: 'Mưa, mm', h: base[1] * k, kind: 'bar', get: d => d.rain_mm, color: 'var(--accent)' },
    { label: 'Độ ẩm, %', h: base[2] * k, kind: 'line', get: d => d.humidity_mean, color: 'var(--ok)' },
    { label: 'Số giờ lá bị ướt mỗi ngày', h: base[3] * k, kind: 'bar', get: d => d.wet_hours, color: 'var(--muted)' },
  ];
  const f0 = days.findIndex(d => d.is_forecast);
  let y = 0, out = '';
  if (f0 > -1) out += `<rect x="${(L + cw * f0).toFixed(1)}" y="0" width="${(cw * (n - f0)).toFixed(1)}" height="${(H - foot).toFixed(1)}" fill="currentColor" opacity=".07" rx="4"/><text x="${(W - R - 4).toFixed(1)}" y="11" text-anchor="end">Dự báo</text>`;
  for (const b of bands) {
    const top = y + 18, bot = top + b.h;
    out += `<text class="lbl" x="0" y="${(y + 11).toFixed(1)}">${b.label}</text>`;
    let vals, lo, hi;
    if (b.kind === 'temp') { vals = days.map(d => d.temp_mean); lo = Math.min(...days.map(d => d.temp_min ?? d.temp_mean)); hi = Math.max(...days.map(d => d.temp_max ?? d.temp_mean)); }
    else { vals = days.map(b.get); lo = b.kind === 'bar' ? 0 : Math.min(...vals); hi = Math.max(...vals, b.kind === 'bar' ? 1 : -Infinity); }
    if (!(hi > lo)) hi = lo + 1;
    const sy = v => bot - ((v - lo) / (hi - lo)) * b.h;
    out += `<text x="${L - 6}" y="${(top + 9).toFixed(1)}" text-anchor="end">${fnum(hi, 0)}</text><text x="${L - 6}" y="${bot.toFixed(1)}" text-anchor="end">${fnum(lo, 0)}</text>`;
    out += `<line x1="${L}" x2="${W - R}" y1="${(bot + 0.5).toFixed(1)}" y2="${(bot + 0.5).toFixed(1)}" stroke="currentColor" opacity=".25"/>`;
    if (b.kind === 'bar') {
      vals.forEach((v, i) => { const h = Math.max(ok(v) && v > 0 ? 1.5 : 0, bot - sy(v || 0)); out += `<rect x="${(x(i) - cw * 0.32).toFixed(1)}" y="${(bot - h).toFixed(1)}" width="${(cw * 0.64).toFixed(1)}" height="${h.toFixed(1)}" rx="2" style="fill:${b.color}"${days[i].is_forecast ? ' opacity=".6"' : ''}/>`; });
    } else {
      if (b.kind === 'temp') {
        const up = days.map((d, i) => `${x(i).toFixed(1)},${sy(d.temp_max ?? d.temp_mean).toFixed(1)}`), dn = days.map((d, i) => `${x(i).toFixed(1)},${sy(d.temp_min ?? d.temp_mean).toFixed(1)}`).reverse();
        out += `<polygon points="${up.concat(dn).join(' ')}" style="fill:var(--warn)" opacity=".22"/>`;
      }
      const color = b.kind === 'temp' ? 'var(--warn)' : b.color;
      out += `<polyline points="${vals.map((v, i) => `${x(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ')}" fill="none" style="stroke:${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    }
    y = bot + 8;
  }
  const step = Math.max(1, Math.ceil(36 / cw));
  days.forEach((d, i) => { if (i % step === 0 || i === n - 1 && (n - 1) % step > step / 2) { const [, m, dd] = String(d.date).split('-'); out += `<text x="${x(i).toFixed(1)}" y="${H - 4}" text-anchor="middle">${Number(dd)}/${Number(m)}</text>`; } });
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Nhiệt độ, mưa, độ ẩm và số giờ lá bị ướt của ${fnum(n)} ngày">${out}</svg>`;
}
function useWeather(w) { state.weather = w; renderWeather(w); }
async function loadWeather() {
  const key = state.region;
  $('#wx').setAttribute('aria-busy', 'true');
  $('#pr').setAttribute('aria-busy', 'true');
  try {
    const w = await api(`/api/weather?region=${encodeURIComponent(key || '')}`);
    if (key === state.region) useWeather(w);
  } catch (e) {
    if (key !== state.region) return;
    state.weather = null;
    noWeather(errBox(e.message, loadWeather));
  } finally { $('#wx').setAttribute('aria-busy', 'false'); $('#pr').setAttribute('aria-busy', 'false'); }
}
function noWeather(msg) {
  unchart($('#wx-chart'));
  fill($('#wx-now'), msg, el('p', { text: 'Thiếu thời tiết thì công cụ vẫn chẩn đoán được ảnh.' }));
  fill($('#wx-facts')); fill($('#wx-next'));
  $('#wx-src').textContent = '';
  renderPressure(null);
}
/* the weather of the region in the server's words: a headline, a sentence, four plain figures, the days ahead */
function renderWeather(w) {
  if (!w || w.available === false) { noWeather(errBox('Chưa lấy được thời tiết của vùng này.', loadWeather)); return; }
  const days = arr(w.days), o = w.outlook || {};
  fill($('#wx-now'), txt(w.headline) && el('p', { class: 'wx__say', text: w.headline }), txt(w.text) && el('p', { text: w.text }));
  fill($('#wx-facts'), arr(w.facts).map(f => el('div', {}, el('dt', { text: f.label }), el('dd', { text: f.value }))));
  fill($('#wx-next'), txt(o.text) && [el('p', { class: 'ph-h', text: 'Mấy ngày tới' }), el('p', { text: o.text })]);
  $('#wx-src').textContent = `Nguồn thời tiết: ${w.source || '–'}${w.region?.name ? '. ' + w.region.name : ''}.`;
  if (days.length) chart($('#wx-chart'), (W, H) => weatherChart(days, W, H));
  else unchart($('#wx-chart'), note('Chưa có thời tiết từng ngày.'));
  renderPressure(w);
  fit($('.wx__side'));
}

/* ---------------------------------------------------------------- which disease the weather favours now: one bar each */
/* a chart's legend: a swatch and its words, one after the other, on a new line where the chart is narrow */
function legend(items, W) {
  let x = 0, y = 0, s = '';
  for (const it of items) {
    const w = 15 + it.label.length * 6.8;
    if (x > 0 && x + w > W) { x = 0; y += 18; }
    s += it.bar ? `<rect x="${x + 3}" y="${y + 1}" width="2.5" height="14" rx="1" style="fill:var(--ink)"/>` : `<rect x="${x}" y="${y + 3}" width="10" height="10" rx="2" style="fill:var(--${it.tone})"/>`;
    s += `<text class="big" x="${x + 15}" y="${y + 12}">${esc(it.label)}</text>`;
    x += w + 14;
  }
  return { s, h: y + 18 };
}
const pr = { rows: [], next: new Map(), days: null, key: null, manual: false };
function pressureChart(W, H) {
  const rows = pr.rows, n = rows.length, narrow = W < 520;
  const seen = new Map();
  rows.forEach(p => { const t = levelTone(p.level); if (!seen.has(t) && txt(p.level_text)) seen.set(t, p.level_text); });
  const lg = legend([...['ok', 'warn', 'bad'].filter(t => seen.has(t)).map(t => ({ tone: t, label: seen.get(t) })),
    ...(pr.next.size ? [{ bar: true, label: `Dự báo${ok(pr.days) ? ' ' + fnum(pr.days) + ' ngày tới' : ''}` }] : [])], W);
  const top = lg.h + 12, rh = Math.max(narrow ? 34 : 22, (H - top - 2) / n);
  let s = lg.s;
  const nameW = Math.min(250, W * 0.36), bx = narrow ? 4 : nameW + 12, bw = narrow ? W - 8 : W - bx - 116;
  rows.forEach((p, i) => {
    const y = top + i * rh, tone = levelTone(p.level), on = p.key === pr.key, o = pr.next.get(p.key);
    const sc = Math.max(0, Math.min(100, p.score || 0));
    const by = narrow ? y + 20 : y + rh / 2 - 5, bh = narrow ? 8 : 10;
    const ty = narrow ? y + 14 : y + rh / 2 + 4.5;
    s += `<g class="row" data-key="${esc(p.key)}">`;
    s += `<rect x="0" y="${y.toFixed(1)}" width="${W}" height="${(rh - 2).toFixed(1)}" rx="6" fill="currentColor" opacity="${on ? '.08' : '0'}"/>`;
    s += `<text x="${narrow ? 4 : 8}" y="${ty.toFixed(1)}" style="fill:var(--ink);font-size:13px;font-weight:${on ? 600 : 400}">${esc(p.name_vi)}</text>`;
    s += `<rect x="${bx}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh}" rx="${bh / 2}" fill="currentColor" opacity=".12"/>`;
    s += `<rect x="${bx}" y="${by.toFixed(1)}" width="${(bw * sc / 100).toFixed(1)}" height="${bh}" rx="${bh / 2}" style="fill:var(--${tone})"/>`;
    if (o && ok(o.score)) s += `<rect x="${(bx + bw * Math.max(0, Math.min(100, o.score)) / 100 - 1.2).toFixed(1)}" y="${(by - 4).toFixed(1)}" width="2.5" height="${bh + 8}" rx="1" style="fill:var(--ink)"/>`;
    s += `<text x="${W - (narrow ? 4 : 8)}" y="${ty.toFixed(1)}" text-anchor="end" style="fill:var(--ink);font-size:13px;font-weight:500">${esc(txt(p.level_text))}</text>`;
    s += '</g>';
  });
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Mức dễ lan theo thời tiết của ${fnum(n)} bệnh, xếp từ cao xuống thấp">${s}</svg>`;
}
function renderPressureDetail() {
  const box = $('#pr-detail'), p = pr.rows.find(x => x.key === pr.key);
  if (!p) { box.replaceChildren(); return; }
  const o = pr.next.get(p.key), tone = levelTone(p.level), signs = txt(classOf(p.key)?.signs);
  fill(box,
    el('p', { class: 'pr__n', text: p.name_vi }),
    el('p', { class: 'pr__lv' }, txt(p.level_text) && el('span', { class: `chip chip--${tone}`, text: p.level_text }),
      o && txt(o.level_text) ? `${ok(pr.days) ? fnum(pr.days) + ' ngày tới' : 'Mấy ngày tới'}: ${lowerFirst(o.level_text)}` : ''),
    meter((p.score || 0) / 100, tone),
    txt(p.text) && el('p', { text: p.text }),
    signs && el('div', { class: 'act__g' }, el('p', { class: 'act__l', text: 'Dấu hiệu để bà con thăm vườn' }), el('p', { text: signs })),
  );
  fit($('.pr__side'));
}
function selectPressure(key, manual) {
  if (!pr.rows.some(p => p.key === key)) return;
  pr.key = key;
  if (manual) pr.manual = true;
  $('#pr-sel').value = key;
  const st = charts.get($('#pr-chart'));
  if (st) { st.w = 0; st.h = 0; }
  paint($('#pr-chart'));
  renderPressureDetail();
}
/* until the user picks a disease, the panel follows the disease of the photograph just diagnosed */
function followPressure() {
  const k = state.result?.prediction?.key;
  if (!pr.manual && k && pr.rows.some(p => p.key === k)) selectPressure(k, false);
}
function renderPressure(w) {
  const sel = $('#pr-sel'), box = $('#pr-chart');
  const rows = w && w.available !== false ? [...(w.pressures || [])].sort((a, b) => (b.score || 0) - (a.score || 0)) : [];
  pr.rows = rows;
  pr.next = new Map((w?.outlook?.pressures || []).map(p => [p.key, p]));
  pr.days = w?.outlook?.summary?.days ?? null;
  if (!rows.length) {
    unchart(box, note('Chưa có thời tiết của vùng này nên chưa biết bệnh nào dễ lan. Công cụ vẫn chẩn đoán được ảnh.'));
    sel.replaceChildren(el('option', { text: 'Chưa có thời tiết' })); sel.disabled = true;
    $('#pr-detail').replaceChildren();
    return;
  }
  sel.replaceChildren(...rows.map(p => el('option', { value: p.key, text: `${p.name_vi}${txt(p.level_text) ? ' - ' + lowerFirst(p.level_text) : ''}` })));
  sel.disabled = false;
  const k = state.result?.prediction?.key;
  if (!pr.manual || !rows.some(p => p.key === pr.key)) pr.key = rows.some(p => p.key === k) ? k : rows[0].key;
  sel.value = pr.key;
  chart(box, (W, H) => pressureChart(W, H));
  renderPressureDetail();
}

/* ---------------------------------------------------------------- orchard scan */
const batch = { rows: [], sums: [], running: false, ctrl: null, t0: 0, page: 0 };
function tile(it) {
  if (it.sample) {
    const s = it.sample, nm = s.name_vi;
    return el('li', { class: 'shot' }, el('button', { class: 'shot__b', type: 'button', 'aria-label': `Ảnh mẫu: ${nm}. Mở chẩn đoán ảnh này`, onclick: () => { runSample(s, false); goResult(); } },
      el('img', { src: s.file, alt: '', loading: 'lazy' }), el('span', { class: 'shot__o' }, el('i', { text: 'Ảnh mẫu' }), el('b', { text: nm }))));
  }
  const r = it.row, p = r.item?.prediction || {}, nm = p.name_vi || '–', cs = txt(p.certainty_short) || (p.confident ? 'Khá chắc' : 'Chưa chắc');
  const lines = r.state === 'ok' ? [el('b', { text: nm }), el('i', { text: ok(p.probability) ? `${cs} · ${fprob(p.probability)}` : cs })]
    : r.state === 'err' ? [el('b', { text: 'Không xem được' }), el('i', { text: r.error || '' })]
    : [el('b', { text: r.file.name }), el('i', { text: r.state === 'run' ? 'Đang xem…' : 'Đang chờ' })];
  return el('li', { class: `shot is-${r.state}` }, el('button', { class: 'shot__b', type: 'button', title: r.file.name, disabled: r.state !== 'ok',
    'aria-label': r.state === 'ok' ? `${r.file.name}: ${nm}, ${lowerFirst(cs)}. Mở chi tiết` : `${r.file.name}: ${r.state === 'err' ? r.error : 'đang chờ'}`,
    onclick: () => { diagnose(r.file, { user: false }); goResult(); } },
    el('img', { src: r.url, alt: '', loading: 'lazy' }), el('span', { class: 'shot__o' }, lines)));
}
function renderSheet() {
  const items = batch.rows.length ? batch.rows.map(row => ({ row })) : (state.meta?.samples || []).map(sample => ({ sample }));
  const box = $('#bt-sheet'), bar = $('#bt-pager');
  const per = narrow() ? 8 : 12, pages = Math.max(1, Math.ceil(items.length / per));
  batch.page = Math.max(0, Math.min(batch.page, pages - 1));
  const from = batch.page * per, part = items.slice(from, from + per), m = part.length;
  let c = 4, r = Math.max(1, Math.ceil(m / 4));
  if (narrow()) { c = 2; r = Math.ceil(m / 2); }
  else if (fixedLayout()) {
    r = 3;
    if (m <= 1) { c = 1; r = 1; } else if (m <= 2) { c = 2; r = 1; } else if (m <= 4) { c = 2; r = 2; } else if (m <= 6) { c = 3; r = 2; } else if (m <= 9) { c = 3; r = 3; }
  }
  box.style.setProperty('--c', String(c)); box.style.setProperty('--r', String(r));
  fill(box, part.map(tile));
  bar.hidden = pages < 2;
  if (!bar.hidden) fill(bar,
    el('button', { class: 'lk', type: 'button', disabled: batch.page === 0, onclick: () => { batch.page--; renderSheet(); } }, 'Trước'),
    el('button', { class: 'lk', type: 'button', disabled: batch.page >= pages - 1, onclick: () => { batch.page++; renderSheet(); } }, 'Sau'),
    el('span', { text: `Ảnh ${fnum(from + 1)} - ${fnum(from + m)} / ${fnum(items.length)}` }));
}
function mergeSums(sums) {
  const out = { total: 0, confident: 0, need_review: 0, healthy: 0, diseased: 0, strange: 0 }, tasks = new Map();
  for (const s of sums) {
    if (!s) continue;
    for (const k of Object.keys(out)) out[k] += s[k] || 0;
    for (const t of s.tasks || []) {
      const id = `${t.key}|${t.priority}`, cur = tasks.get(id);
      if (cur) { cur.count += t.count || 0; cur.files.push(...(t.files || [])); }
      else tasks.set(id, { ...t, count: t.count || 0, files: [...(t.files || [])] });
    }
  }
  const rank = p => (p === 0 ? 99 : p);
  out.tasks = [...tasks.values()].sort((a, b) => rank(a.priority) - rank(b.priority) || b.count - a.count);
  return out;
}
function renderBatch() {
  const done = batch.rows.filter(r => r.state === 'ok' || r.state === 'err').length, n = batch.rows.length;
  renderSheet();
  $('#bt-prog-i').style.width = `${n ? (done / n) * 100 : 0}%`;
  const s = mergeSums(batch.sums), bad = batch.rows.filter(r => r.state === 'err').length, any = n > 0;
  // the pass in one sentence, every figure the server's own
  const sum = $('#bt-sum');
  sum.hidden = !(any && s.total > 0);
  sum.textContent = sum.hidden ? '' : `Đã xem ${fnum(s.total)} ảnh: ${fnum(s.confident)} ảnh khá chắc, ${fnum(s.need_review - s.strange)} ảnh chưa chắc${s.strange ? `, ${fnum(s.strange)} ảnh không nhận ra cây` : ''}. Có bệnh ${fnum(s.diseased)} ảnh, cây khỏe ${fnum(s.healthy)} ảnh${bad ? `, không xem được ${fnum(bad)} ảnh` : ''}.`;
  // one line per disease, the most urgent first: how soon, then the first thing to do
  paged($('#bt-tasks'), $('#bt-tasks-pager'), s.tasks, t => { const first = t.priority === 0 ? txt(t.urgency_text) : arr(t.actions)[0] || txt(t.urgency_text); return el('li', { class: 'task' },
    el('p', { class: 'task__n' }, el('i', { class: `dot dot--p${ok(t.priority) ? t.priority : 0}`, 'aria-hidden': 'true' }), t.name_vi), el('span', { class: 'task__c', text: `${fnum(t.count)} ảnh` }),
    (txt(t.label) || first) && el('p', { class: 'task__a' }, txt(t.label) ? el('b', { text: `${t.label}. ` }) : null, first)); },
  { per: phone() ? 2 : 3, empty: () => el('li', { class: 'note', text: !any ? 'Công cụ gom các ảnh cùng bệnh lại và xếp việc gấp lên trước.' : done ? 'Chưa có việc nào từ các ảnh đã xem.' : 'Đang chờ kết quả đầu tiên…' }) });
  return { done, n };
}
async function runBatch(files) {
  if (batch.running) return;
  const box = $('#bt-error');
  box.hidden = true;
  files = [...files];
  if (!files.length) return;
  const max = state.meta?.limits?.max_batch_files, mb = state.meta?.limits?.max_upload_mb;
  let msg = '';
  if (ok(max) && files.length > max) { msg = `Mỗi lượt xem được ${fnum(max)} ảnh. Công cụ lấy ${fnum(max)} ảnh đầu, còn ${fnum(files.length - max)} ảnh bà con để lượt sau.`; files = files.slice(0, max); }
  batch.rows.forEach(r => URL.revokeObjectURL(r.url));
  batch.rows = files.map(f => ({ file: f, url: URL.createObjectURL(f), state: 'wait' }));
  batch.sums = []; batch.page = 0;
  batch.running = true; batch.ctrl = new AbortController(); batch.t0 = performance.now();
  $('#bt-stop').hidden = false; $('#bt-csv').hidden = true; $('#bt-samples').disabled = true; $('#bt-pick').disabled = true;
  $('#batch').setAttribute('aria-busy', 'true');
  const say = t => { $('#bt-prog-t').textContent = t; };
  let stopped = false;
  const CH = 4;
  for (let i = 0; i < batch.rows.length && !stopped; i += CH) {
    const part = batch.rows.slice(i, i + CH);
    const send = part.filter(r => { if (ok(mb) && r.file.size > mb * 1048576) { r.state = 'err'; r.error = `Ảnh nặng hơn ${fnum(mb)} MB.`; return false; } r.state = 'run'; return true; });
    const { done, n } = renderBatch();
    say(`Đã xem ${fnum(done)}/${fnum(n)} ảnh…`);
    if (!send.length) continue;
    try {
      const fd = new FormData();
      send.forEach(r => fd.append('files', r.file, r.file.name));
      fd.append('region', state.region || '');
      if (answersJson()) fd.append('answers', answersJson());
      const res = await api('/api/batch', { method: 'POST', body: fd, signal: batch.ctrl.signal });
      const items = [...(res.items || [])], errs = [...(res.errors || [])];
      for (const r of send) {
        const ii = items.findIndex(x => x.filename === r.file.name), ei = errs.findIndex(x => x.filename === r.file.name);
        if (ii > -1) { r.item = items.splice(ii, 1)[0]; r.state = 'ok'; }
        else if (ei > -1) { r.error = errs.splice(ei, 1)[0].error || 'Không xem được ảnh này.'; r.state = 'err'; }
        else { r.error = 'Chưa có kết quả cho ảnh này.'; r.state = 'err'; }
      }
      batch.sums.push(res.summary);
    } catch (e) {
      if (e.name === 'AbortError') { stopped = true; send.forEach(r => { r.state = 'wait'; }); }
      else send.forEach(r => { r.state = 'err'; r.error = e.message; });
    }
  }
  batch.running = false;
  const { done, n } = renderBatch();
  const secs = (performance.now() - batch.t0) / 1000;
  say(`${stopped ? 'Đã dừng' : 'Xong'}: ${fnum(done)}/${fnum(n)} ảnh trong ${fnum(secs, 1)} giây.`);
  if (msg) { box.textContent = msg; box.hidden = false; }
  $('#bt-stop').hidden = true; $('#bt-samples').disabled = false; $('#bt-pick').disabled = false; $('#bt-csv').hidden = !done;
  $('#batch').setAttribute('aria-busy', 'false');
  pagers.get($('#bt-tasks'))?.redraw();
}
function downloadCsv() {
  const cell = v => { let s = String(v ?? ''); if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`; return `"${s.replace(/"/g, '""')}"`; };
  const head = ['Tên ảnh', 'Kết quả', 'Tình trạng', 'Bộ phận cây', 'Độ chắc (%)', 'Mức gấp', 'Việc nên làm', 'Vì sao cây bị', 'Ảnh đủ rõ', 'Lỗi'];
  const rows = batch.rows.filter(r => r.state === 'ok' || r.state === 'err').map(r => {
    if (r.state === 'err') return [r.file.name, 'Không xem được', '', '', '', '', '', '', '', r.error];
    const p = r.item.prediction || {}, a = r.item.advice || {};
    return [r.file.name, txt(p.certainty_short), p.name_vi, p.part, ok(p.probability) ? fnum(p.probability * 100, 1) : '', txt(a.label),
      arr(a.actions).join(' '), p.confident ? txt(p.analysis_text) || txt(p.cause) : '', r.item.quality?.ok === false ? 'Không' : 'Có', ''];
  });
  const text = '\ufeff' + [head, ...rows].map(r => r.map(cell).join(',')).join('\r\n') + '\r\n';
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }));
  const a = el('a', { href: url, download: `ca-vuon-${new Date().toISOString().slice(0, 10)}.csv` });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/* ---------------------------------------------------------------- how right the tool is: 100 test photographs as squares */
function trustChart(W, H, right) {
  const lg = legend([{ tone: 'accent', label: `Gọi đúng tên: ${fnum(right)} ảnh` }, { tone: 'warn', label: `Gọi sai: ${fnum(100 - right)} ảnh` }], W);
  const top = lg.h + 12, g = Math.max(3, Math.min(W, H - top) / 10 * 0.1), cw = (W + g) / 10, ch = (H - top + g) / 10;
  let s = lg.s;
  const r = Math.min(8, (ch - g) / 4);
  for (let i = 0; i < 100; i++) s += `<rect x="${((i % 10) * cw).toFixed(1)}" y="${(top + Math.floor(i / 10) * ch).toFixed(1)}" width="${(cw - g).toFixed(1)}" height="${(ch - g).toFixed(1)}" rx="${r.toFixed(1)}" style="fill:var(--${i < right ? 'accent' : 'warn'})"/>`;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Trong 100 ảnh thử, công cụ gọi đúng tên bệnh khoảng ${fnum(right)} ảnh">${s}</svg>`;
}
/* the server's own sentences: what was tested, the figures in plain words, what the grower should know */
function renderTrust(meta) {
  const t = meta?.model?.trust, box = $('#tr-chart'), lim = arr(meta?.model?.limits);
  if (lim.length) fill($('#tr-notes'), lim.map(x => el('li', { text: x })));
  if (!t) { unchart(box, note('Chưa có số liệu thử của công cụ.')); fill($('#tr-stats')); return; }
  if (txt(t.note)) $('#tr-note').textContent = t.note;
  fill($('#tr-stats'), arr(t.items).map(i => el('div', {}, el('dt', { text: i.text }), el('dd', { class: 't-stat', text: i.value }))));
  if (ok(t.correct_per_100)) { const right = Math.max(0, Math.min(100, Math.round(t.correct_per_100))); chart(box, (W, H) => trustChart(W, H, right)); }
  else unchart(box, note('Chưa có số liệu thử của công cụ.'));
  fit($('.tr__side'));
}

/* ---------------------------------------------------------------- the diseases the tool knows */
const cls = { part: '', key: null };
const partsOf = c => String(c.part || '').split(',').map(s => s.trim().split(' ')[0]).filter(Boolean);
function renderClassDetail() {
  const c = classOf(cls.key), box = $('#cls-detail'), img = $('#cls-photo'), frame = img.parentElement;
  $('.note', frame)?.remove();
  if (!c) { box.replaceChildren(); return; }
  const s = (state.meta?.samples || []).find(x => x.key === c.key), nm = c.name_vi, why = arr(c.reasons).map(x => txt(x.title)).filter(Boolean);
  if (s) { img.hidden = false; img.src = s.file; img.alt = `Ảnh mẫu: ${nm}`; }
  else { img.hidden = true; frame.append(el('p', { class: 'note', text: 'Chưa có ảnh mẫu của bệnh này.' })); }
  fill(box,
    el('p', { class: 'cls__n', text: nm }),
    (txt(c.group) || txt(c.harm) || txt(c.part)) && el('p', { class: 'cls__en', text: [txt(c.group), txt(c.harm), txt(c.part) && `Thường thấy trên ${c.part}`].filter(Boolean).join('. ') + '.' }),
    txt(c.cause) && grp('Vì sao cây bị', el('p', { text: c.cause })),
    txt(c.signs) && grp('Dấu hiệu nhận biết', el('p', { text: c.signs })),
    why.length > 0 && grp('Lý do thường gặp', el('ul', { class: 'dots cls__why' }, why.map(x => el('li', { text: x })))),
  );
  fit($('.cls__side'));
}
function pickClass(key) {
  cls.key = key;
  $('#cls-sel').value = key;
  renderClassDetail();
}
function renderClassList() {
  const all = state.meta?.classes || [];
  const rows = all.filter(c => !cls.part || partsOf(c).includes(cls.part));
  if (!rows.some(c => c.key === cls.key)) cls.key = rows[0]?.key ?? null;
  const sel = $('#cls-sel');
  sel.replaceChildren(...rows.map(c => el('option', { value: c.key, text: c.name_vi })));
  if (cls.key) sel.value = cls.key;
  renderClassDetail();
}
function setClasses(classes) {
  const parts = [...new Set(classes.flatMap(partsOf))];
  const chip = (label, value) => el('button', { class: 'chipb', type: 'button', 'aria-pressed': String(cls.part === value), text: label,
    onclick: e => { cls.part = value; $$('#cls-parts .chipb').forEach(b => b.setAttribute('aria-pressed', String(b === e.currentTarget))); renderClassList(); } });
  $('#cls-parts').replaceChildren(chip('Tất cả', ''), ...parts.map(p => chip(p.charAt(0).toUpperCase() + p.slice(1), p)));
  $('#cls-sel').addEventListener('change', e => pickClass(e.target.value));
  renderClassList();
}

/* ---------------------------------------------------------------- moments: mounted once the figures are on the page */
let momentsOn = false;
async function startMoments() {
  if (momentsOn) return;
  momentsOn = true;
  try { const m = await import('./assets/moments/moments.js'); await m.mountAll(document); }
  catch (e) { console.warn('moments', e); }
}

/* ---------------------------------------------------------------- wiring */
/* a framed photograph is never drawn larger than its own pixels allow: its real size goes on it */
const sized = img => { if (img.naturalWidth) { img.style.setProperty('--nw', String(img.naturalWidth)); img.style.setProperty('--nh', String(img.naturalHeight)); } };
function wire() {
  const fi = $('#file-input'), ci2 = $('#cam-input'), art = $('#cong-cu');
  document.addEventListener('load', e => { const t = e.target; if (t instanceof HTMLImageElement && t.parentElement?.classList.contains('ph')) sized(t); }, true);
  $$('.ph > img').forEach(i => { if (i.complete) sized(i); });
  $('#cam-btn').addEventListener('click', () => ci2.click());
  for (const inp of [fi, ci2]) inp.addEventListener('change', () => { const f = inp.files?.[0]; inp.value = ''; if (f) diagnose(f); });
  $$('[data-act="pick"]').forEach(a => a.addEventListener('click', e => { e.preventDefault(); fi.click(); }));
  $('#view-orig').addEventListener('click', () => setView('orig'));
  $('#view-attn').addEventListener('click', () => setView('attn'));
  // a file dropped anywhere on the page never navigates away; the hero tool and the scan sheet take it
  addEventListener('dragover', e => e.preventDefault());
  addEventListener('drop', e => e.preventDefault());
  const hot = (node, on) => { let d = 0; node.addEventListener('dragenter', () => { d++; node.classList.add('is-drag'); }); node.addEventListener('dragleave', () => { if (--d <= 0) { d = 0; node.classList.remove('is-drag'); } }); node.addEventListener('drop', e => { d = 0; node.classList.remove('is-drag'); const fs = [...(e.dataTransfer?.files || [])]; if (fs.length) on(fs); }); };
  hot(art, fs => diagnose(fs[0]));
  hot($('#bt-drop'), fs => runBatch(fs));
  const bi = $('#bt-input');
  bi.addEventListener('change', () => { const fs = [...(bi.files || [])]; bi.value = ''; runBatch(fs); });
  $('#bt-pick').addEventListener('click', () => bi.click());
  $('#bt-stop').addEventListener('click', () => batch.ctrl?.abort());
  $('#bt-csv').addEventListener('click', downloadCsv);
  $('#bt-samples').addEventListener('click', async () => {
    try { runBatch(await Promise.all((state.meta?.samples || []).map(sampleFile))); }
    catch (e) { const b = $('#bt-error'); b.textContent = e.message; b.hidden = false; }
  });
  $('#qs-more').addEventListener('click', () => layoutQuestions(1));
  $('#pr-sel').addEventListener('change', e => selectPressure(e.target.value, true));
  $('#pr-chart').addEventListener('click', e => { const g = e.target.closest?.('[data-key]'); if (g) selectPressure(g.dataset.key, true); });
  let rz = 0;
  addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => {
    layoutThumbs(); renderSheet(); layoutQuestions(); openReasons();
    for (const b of ['.rs__side', '#do-box', '#flow', '.wx__side', '.pr__side', '.tr__side', '.cls__side']) fit($(b));
    pagers.forEach((p, list) => { if (list.isConnected) p.redraw(); else pagers.delete(list); });
  }, 160); });
}
async function loadMeta() {
  try {
    const meta = await api('/api/meta');
    state.meta = meta;
    fillMeta(meta);
    setRegions(meta.regions || []);
    setSamples(meta.samples || []);
    setQuestions(meta.questions || []);
    setClasses(meta.classes || []);
  } catch (e) {
    showToolError(`Chưa tải được công cụ. ${e.message}`);
    $$('[data-need]').forEach(n => { n.hidden = true; });   // no figure about the tool is shown that the tool did not send
    fill($('#verdict'), errBox(e.message, () => location.reload()));
    fill($('#cls-detail'), note('Chưa tải được danh sách bệnh.'));
    fill($('#qs'), note('Chưa tải được các câu hỏi.'));
    fill($('#why-list'), note('Chưa có kết quả.')); fill($('#do-box'), note('Chưa có kết quả.'));
    busy(false);
    setVc('name', 'Chưa kết nối được');
    const c = $('#vc [data-v="chip"]'); c.textContent = 'Lỗi'; c.className = 'chip chip--bad';
  }
  renderBatch();
  renderTrust(state.meta);
  startMoments();
  if (!state.meta) { $('#wx').setAttribute('aria-busy', 'false'); $('#pr').setAttribute('aria-busy', 'false'); noWeather(note('Chưa có vùng trồng để lấy thời tiết.')); return; }
  loadWeather();
  const ss = state.meta.samples || [];
  const first = ss.find(s => $('#hero-photo').getAttribute('src') === s.file) || ss[0];
  if (first) runSample(first, false); else busy(false);
}
setTimeout(startMoments, 1600);
wire();
loadMeta();

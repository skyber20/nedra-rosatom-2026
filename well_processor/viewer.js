'use strict';

const byId = id => document.getElementById(id);
const stageButtons = [...document.querySelectorAll('[data-step]')];
const number = (value, digits = 2) => value.toLocaleString('ru-RU', {maximumFractionDigits: digits});
const sectionName = (s, index) => s.line ? 'Линия ' + s.line : 'Разрез ' + (index + 1);
const wellName = (w, index) => w.id || ('Без номера · ' + (index + 1));

function make(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== null) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function plural(n, forms) {
  const tail = n % 100;
  const ending = tail >= 11 && tail <= 14 ? 2 : n % 10 === 1 ? 0 : n % 10 >= 2 && n % 10 <= 4 ? 1 : 2;
  return n + ' ' + forms[ending];
}
const sectionsLabel = n => plural(n, ['разрез', 'разреза', 'разрезов']);
const wellsLabel = n => plural(n, ['скважина', 'скважины', 'скважин']);

let stage = 'upload';
let file = null;
let busy = false;
let workspace = null;
let sectionIndex = -1;
let activeWell = -1;
let detailVersion = 0;
let fitScale = 1;
let scale = 1;
const viewport = byId('viewport');
const fileInput = byId('drawing');

function navigation() {
  for (const b of stageButtons) {
    const name = b.dataset.step;
    b.disabled = busy || (name === 'sections' && !workspace) || (name === 'wells' && sectionIndex < 0);
    if (stage === name) b.setAttribute('aria-current', 'step');
    else b.removeAttribute('aria-current');
  }
}

function showStage(next) {
  stage = next;
  for (const name of ['upload', 'sections', 'wells']) byId(name + '-view').hidden = name !== next;
  navigation();
  const title = {upload: 'upload-title', sections: 'sections-title', wells: 'well-title'}[next];
  byId(title).focus({preventScroll: true});
  window.scrollTo(0, 0);
}
stageButtons.forEach(b => b.addEventListener('click', () => {
  if (b.dataset.step === 'wells') openSection(sectionIndex);
  else showStage(b.dataset.step);
}));
byId('back-sections').onclick = () => showStage('sections');

function message(text = '', kind = '') {
  byId('status').className = 'status ' + kind;
  byId('status').textContent = text;
}

function setBusy(value) {
  busy = value;
  for (const id of ['drawing', 'page', 'raster', 'series', 'include-wells', 'run', 'workbook', 'open-example']) byId(id).disabled = value;
  byId('upload').setAttribute('aria-busy', String(value));
  navigation();
}

function releaseWorkspace() {
  detailVersion++;
  if (workspace) {
    for (const url of workspace.urls.values()) URL.revokeObjectURL(url);
    URL.revokeObjectURL(workspace.zipUrl);
  }
  workspace = null;
  sectionIndex = activeWell = -1;
  byId('profile').removeAttribute('src');
  byId('markers').replaceChildren();
  byId('sections').replaceChildren();
  document.querySelectorAll('.archive').forEach(a => a.removeAttribute('href'));
  navigation();
}

function selectFile(candidate) {
  if (busy) return;
  releaseWorkspace();
  message();
  file = candidate || null;
  byId('file-title').textContent = file ? file.name : 'Перетащите файл сюда';
  byId('file-info').textContent = file ? number(file.size / 1048576, 1) + ' МиБ' : 'PNG, JPEG, TIFF или PDF · до 512 МиБ';
  byId('file-action').textContent = file ? 'Выбрать другой файл' : 'Выбрать файл';
  const multipage = file && (/\.(pdf|tiff?)$/i.test(file.name) || ['application/pdf','image/tiff'].includes(file.type));
  byId('page-field').hidden = !multipage;
  byId('raster-field').hidden = !file || !(/\.pdf$/i.test(file.name) || file.type === 'application/pdf');
  byId('raster').value = '1';
  byId('series-field').hidden = !file;
  byId('series').value = '';
  byId('workbook').hidden = !file;
  byId('page').value = '1';
  byId('run').hidden = !file;
}
fileInput.addEventListener('change', () => selectFile(fileInput.files[0]));
const drop = byId('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); if (!busy) drop.classList.add('dragging'); });
drop.addEventListener('dragleave', e => { if (!drop.contains(e.relatedTarget)) drop.classList.remove('dragging'); });
drop.addEventListener('drop', e => {
  e.preventDefault(); drop.classList.remove('dragging');
  if (!busy && e.dataTransfer.files.length) { fileInput.value = ''; selectFile(e.dataTransfer.files[0]); }
});

function zipSlice(zip, range, type) {
  if (!Array.isArray(range) || range.length !== 2 || !range.every(Number.isSafeInteger) ||
      range[0] < 0 || range[1] <= 0 || range[0] + range[1] > zip.size) {
    throw new Error('Не удалось прочитать данные из архива.');
  }
  return zip.slice(range[0], range[0] + range[1], type);
}

function assetUrl(name, type) {
  if (!Object.hasOwn(workspace.index.files, name)) return null;
  if (!workspace.urls.has(name)) {
    workspace.urls.set(name, URL.createObjectURL(zipSlice(workspace.zip, workspace.index.files[name], type)));
  }
  return workspace.urls.get(name);
}

async function load(request, isExample) {
  setBusy(true);
  message(isExample ? 'Открываем обработанный лист…' : 'Читаем чертёж, выделяем разрезы и находим устья скважин…', 'busy');
  try {
    const response = await request();
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(body?.error || 'Не удалось обработать файл.');
    }
    const header = response.headers.get('X-Viewer-Index');
    if (!header) throw new Error('Сервер вернул архив без данных для просмотра.');
    const zip = await response.blob();
    const index = JSON.parse(await zipSlice(zip, header.split(',').map(Number)).text());
    const manifest = JSON.parse(await zipSlice(zip, index.files['manifest.json']).text());
    releaseWorkspace();
    workspace = {zip, index, manifest, urls: new Map(), zipUrl: URL.createObjectURL(zip), isExample};
    for (const link of document.querySelectorAll('.archive')) {
      link.href = workspace.zipUrl;
      link.download = (manifest.source.filename || 'разрезы').replace(/\.[^.]+$/, '') + '-лист-' + manifest.source.page + '.zip';
    }
    message();
    overview();
  } catch (error) {
    showStage('upload');
    message(error instanceof TypeError ? 'Не удалось связаться с обработчиком. Можно повторить загрузку.' : error.message, 'error');
  } finally {
    setBusy(false);
  }
}

async function downloadWorkbook(query) {
  const series = byId('series');
  if (!series.value) {
    message('Выберите папку с условными обозначениями этого чертежа.', 'error');
    series.focus();
    return;
  }
  query.set('series', series.value);
  query.set('raster', byId('raster').value || '1');
  setBusy(true);
  message('Распознаём скважины и слои. Excel скачается автоматически.');
  try {
    const response = await fetch('/api/workbook?' + query, {method: 'POST', body: file});
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.error || 'Сервер не смог сформировать Excel.');
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = url;
    link.download = file.name.replace(/\.[^.]+$/, '') + '.xlsx';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    message('Excel готов. Файл передан на скачивание.');
  } catch (error) {
    message(error instanceof TypeError ? 'Не удалось связаться с сервером.' : error.message, 'error');
  } finally {
    setBusy(false);
  }
}

byId('upload').addEventListener('submit', e => {
  e.preventDefault();
  if (!file || busy || !byId('upload').reportValidity()) return;
  if (file.size > 512 * 1024 ** 2) { message('Выберите файл размером до 512 МиБ.', 'error'); return; }
  const query = new URLSearchParams({name: file.name, page: byId('page').value, include_wells: byId('include-wells').checked ? '1' : '0'});
  if (e.submitter && e.submitter.id === 'workbook') {
    downloadWorkbook(query);
    return;
  }
  load(() => fetch('/api/view?' + query, {method: 'POST', body: file}), false);
});
byId('open-example').onclick = () => { if (!busy) load(() => fetch('/api/example'), true); };
fetch('/api/example/info').then(r => r.json()).then(info => {
  if (!info) return;
  byId('example-info').textContent = 'Лист ' + info.page + ' · ' + sectionsLabel(info.sections);
  byId('example-image').src = '/api/example/preview.jpg';
  byId('example-card').hidden = false;
}).catch(() => { /* Uploads work independently of the optional local example. */ });

function sourceCaption() {
  const {source} = workspace.manifest;
  return (workspace.isExample ? 'Пример · ' : '') + source.filename +
    (source.page_count > 1 || source.page > 1 || /\.pdf$/i.test(source.filename) ? ' · лист ' + source.page : '');
}

function overview() {
  const {sections, sources} = workspace.manifest;
  const total = sections.reduce((count, s) => count + s.wells.length, 0);
  byId('overview-file').textContent = sourceCaption();
  byId('overview-summary').textContent = sections.length
    ? sectionsLabel(sections.length) + ' · ' + wellsLabel(total) + '. Выберите разрез, чтобы увидеть метки устьев.'
    : 'Обработка листа завершена.';
  const grid = byId('sections'); grid.replaceChildren();
  sections.forEach((s, i) => {
    const card = make('button', null, 'section-card');
    card.type = 'button';
    card.setAttribute('aria-label', 'Открыть разрез ' + (i + 1) + (s.line ? ', линия ' + s.line : ''));
    const preview = make('img', null, 'card-picture'); preview.alt = ''; preview.loading = 'lazy';
    preview.src = assetUrl(workspace.index.previews[s.id], 'image/jpeg');
    const caption = make('span', null, 'card-caption');
    const text = make('span', null);
    const meta = (s.line ? 'Разрез ' + (i + 1) + ' · ' : '') + wellsLabel(s.wells.length);
    text.append(make('strong', sectionName(s, i)), make('span', meta, 'card-meta'));
    const arrow = make('span', null, 'open-arrow'); arrow.setAttribute('aria-hidden', 'true');
    caption.append(text, arrow); card.append(preview, caption);
    card.onclick = () => openSection(i);
    grid.append(card);
  });
  byId('no-sections').hidden = sections.length !== 0;
  byId('no-sections').textContent = sources.some(s => s.kind === 'legend')
    ? 'На листе распознана легенда условных обозначений. Архив содержит исходный лист.'
    : 'На этом листе разрезы не найдены. Можно выбрать другую страницу или загрузить более чёткий чертёж.';
  showStage('sections');
}

const currentSection = () => workspace.manifest.sections[sectionIndex];

function dataCell(parent, label, value) {
  const pair = make('div', null); pair.append(make('dt', label), make('dd', value)); parent.append(pair);
  return pair;
}

const scaleMethods = {scale_bar: 'По линейке', elevation_marks: 'По высотным отметкам',
                      part_horizon_and_collars: 'По горизонту и отметкам устьев этой части',
                      pdf_size_and_printed_scale: 'По размеру листа в PDF', image_density_and_printed_scale: 'По плотности изображения'};
function scalePanel(s) {
  const panel = byId('scales'); panel.replaceChildren();
  for (const [axis, label] of [['horizontal','По горизонтали'],['vertical','По вертикали']]) {
    const denominator = s.scale_denominators?.[axis];
    const pitch = s.pixel_scale?.metres_per_pixel?.[axis];
    const values = [];
    if (denominator) values.push('1:' + denominator);
    if (Number.isFinite(pitch)) values.push(number(pitch, 5) + ' м/пикс.');
    const cell = dataCell(panel, label, values.join(' · ') || 'Не определено');
    const method = scaleMethods[s.pixel_scale?.sources?.[axis]];
    if (method) cell.append(make('small', method));
  }
  if (s.pixel_scale?.warnings?.length) {
    const row = make('div', null, 'scale-warning');
    row.append(make('dt', 'Калибровка'), make('dd', 'Требует проверки по чертежу'));
    panel.append(row);
  }
}

function mouthPoint(w, s) {
  const p = w.mouth_in_section_px;
  return Array.isArray(p) && p.length === 2 && p.every((v, i) => Number.isFinite(v) && v >= 0 && v < s.image_size_px[i]) ? p : null;
}

function openSection(index) {
  if (!workspace?.manifest.sections[index]) return;
  sectionIndex = index; activeWell = -1; detailVersion++;
  const s = currentSection();
  byId('well-title').textContent = sectionName(s, index);
  byId('well-subtitle').textContent = sourceCaption() + ' · разрез ' + (index + 1) + ' из ' + workspace.manifest.sections.length;
  byId('pixel-size').textContent = s.image_size_px.join(' × ') + ' пикс.';
  const url = assetUrl(s.image, 'image/png');
  const img = byId('profile'), loading = byId('render-status'), scene = byId('scene');
  scene.style.visibility = 'hidden'; loading.textContent = 'Открываем полноразмерный разрез…'; loading.hidden = false;
  img.src = url; img.alt = 'Полный геологический разрез ' + (index + 1);
  img.decode().then(() => {
    if (img.src === url) { loading.hidden = true; scene.style.visibility = ''; }
  }).catch(() => {
    if (img.src === url) loading.textContent = 'Браузеру не удалось показать изображение. Разрез можно скачать в PNG.';
  });
  byId('section-image').href = url; byId('section-image').download = s.image.split('/').pop();
  const list = byId('well-list'), markers = byId('markers');
  list.replaceChildren(); markers.replaceChildren();
  byId('well-count').textContent = s.wells.length;
  byId('show-marks').checked = true;
  byId('show-marks').disabled = !s.wells.length; markers.hidden = false;
  s.wells.forEach((well, i) => {
    const label = wellName(well, i);
    const row = make('button', label, 'well-row'); row.type = 'button';
    row.setAttribute('aria-pressed', 'false');
    row.onclick = () => selectWell(i, true); list.append(row);
    const p = mouthPoint(well, s);
    if (!p) return;
    const marker = make('button', null, 'pin'); marker.type = 'button';
    marker.dataset.index = i; marker.setAttribute('aria-label', 'Устье скважины ' + label);
    marker.title = label;
    marker.style.left = (100 * p[0] / s.image_size_px[0]) + '%';
    marker.style.top = (100 * p[1] / s.image_size_px[1]) + '%';
    marker.append(make('span', well.id || '?'));
    marker.onclick = () => selectWell(i, false);
    markers.append(marker);
  });
  if (!s.wells.length) list.append(make('p', 'Устья скважин не найдены.'));
  byId('well-detail').hidden = !s.wells.length;
  byId('well-detail').replaceChildren(make('p', 'Выберите скважину на чертеже или в списке.'));
  scalePanel(s); showStage('wells');
  fitScene();
}

async function selectWell(index, fromList) {
  const s = currentSection(), w = s.wells[index];
  const revision = ++detailVersion;
  activeWell = index;
  const p = mouthPoint(w, s);
  [...byId('well-list').children].forEach((row, i) => row.setAttribute('aria-pressed', String(i === index)));
  byId('markers').querySelectorAll('.pin').forEach(pin => {
    const selected = Number(pin.dataset.index) === index;
    pin.classList.toggle('selected', selected);
    pin.setAttribute('aria-pressed', String(selected));
  });
  if (fromList && p) {
    byId('show-marks').checked = true; byId('markers').hidden = false;
    setScale(Math.max(scale, Math.min(1, fitScale * 3)), p);
  } else if (!fromList) {
    arrangePinLabels();
    const list = byId('well-list');
    const row = list.children[index].getBoundingClientRect(), bounds = list.getBoundingClientRect();
    if (row.top < bounds.top) list.scrollTop += row.top - bounds.top;
    else if (row.bottom > bounds.bottom) list.scrollTop += row.bottom - bounds.bottom;
  }
  const detail = byId('well-detail');
  let record = null;
  const range = w.record && workspace.index.files[w.record];
  if (range) {
    try { record = JSON.parse(await zipSlice(workspace.zip, range).text()); }
    catch { /* The marker in the section passport is still usable. */ }
  }
  if (revision !== detailVersion) return;
  detail.replaceChildren(make('h3', w.id ? 'Скважина ' + w.id : 'Номер не прочитан'));
  const data = make('dl', null, 'well-data');
  if (p) dataCell(data, 'Устье на разрезе', 'X ' + p[0] + ' · Y ' + p[1] + ' пикс.');
  const elevation = record?.printed_collar_elevation_m ?? w.printed_collar_elevation_m;
  if (Number.isFinite(elevation)) dataCell(data, 'Отметка устья', number(elevation) + ' м');
  const delta = (record?.collar_check ?? w.collar_check)?.minus_printed_m;
  if (Number.isFinite(delta)) dataCell(data, 'Расхождение со шкалой', (delta > 0 ? '+' : '') + number(delta) + ' м');
  detail.append(data);
  if (w.triangle_similarity == null) detail.append(make('p', 'Положение устья оценено по подписи и вертикальному штриху.'));
  else detail.append(make('p', 'Устье найдено по треугольному знаку на поверхности.'));
  if (record) {
    for (const [name, title, type] of [[record.image, 'PNG скважины', 'image/png'], [w.record, 'Паспорт JSON', 'application/json']]) {
      const url = name && assetUrl(name, type);
      if (url) { const a = make('a', title); a.href = url; a.download = name.split('/').pop(); detail.append(a); }
    }
  }
}

function measureFit() {
  const [width, height] = currentSection().image_size_px;
  const view = viewport.getBoundingClientRect();
  return Math.min(1, Math.max(1, view.width - 32) / width, Math.max(1, view.height - 32) / height);
}

function arrangePinLabels() {
  const layer = byId('markers');
  if (layer.hidden) return;
  const labels = Array.from(layer.children, pin => ({
    pin, bounds: pin.firstElementChild.getBoundingClientRect(), selected: pin.classList.contains('selected'),
  }));
  // Reserve space for the selected number first. The collar markers keep their original positions.
  labels.sort((a, b) => Number(b.selected) - Number(a.selected));
  const placed = [];
  for (const {pin, bounds} of labels) {
    const overlaps = placed.some(other => bounds.left < other.right + 3 && bounds.right + 3 > other.left &&
      bounds.top < other.bottom + 2 && bounds.bottom + 2 > other.top);
    pin.classList.toggle('label-hidden', overlaps);
    if (!overlaps) placed.push(bounds);
  }
}

function setScale(value, point) {
  const [width, height] = currentSection().image_size_px;
  scale = Math.max(fitScale, Math.min(Math.max(1, fitScale * 8), value));
  const scene = byId('scene');
  scene.style.width = width * scale + 'px'; scene.style.height = height * scale + 'px';
  arrangePinLabels();
  byId('zoom-level').value = number(100 * scale, 1) + '%';
  byId('zoom-out').disabled = scale <= fitScale + .00001;
  byId('zoom-in').disabled = scale >= Math.max(1, fitScale * 8) - .00001;
  if (point) {
    const bounds = scene.getBoundingClientRect(), view = viewport.getBoundingClientRect();
    viewport.scrollLeft += bounds.left + point[0] * scale - view.left - viewport.clientWidth / 2;
    viewport.scrollTop += bounds.top + point[1] * scale - view.top - viewport.clientHeight / 2;
  }
}

function fitScene() {
  fitScale = measureFit();
  setScale(fitScale);
  viewport.scrollTo(0, 0);
}

function zoomTo(value) {
  const [w, h] = currentSection().image_size_px;
  const scene = byId('scene').getBoundingClientRect(), view = viewport.getBoundingClientRect();
  const focus = activeWell < 0 ? null : mouthPoint(currentSection().wells[activeWell], currentSection());
  setScale(value, focus || [Math.min(w, Math.max(0, (view.left + viewport.clientWidth / 2 - scene.left) / scale)),
                            Math.min(h, Math.max(0, (view.top + viewport.clientHeight / 2 - scene.top) / scale))]);
}
byId('zoom-in').onclick = () => zoomTo(scale * 1.6);
byId('zoom-out').onclick = () => zoomTo(scale / 1.6);
byId('fit').onclick = fitScene;
byId('native').onclick = () => zoomTo(1);
byId('show-marks').onchange = e => { byId('markers').hidden = !e.target.checked; arrangePinLabels(); };
new ResizeObserver(() => {
  if (stage !== 'wells' || sectionIndex < 0) return;
  const fitted = Math.abs(scale - fitScale) < .00001;
  fitScale = measureFit();
  setScale(fitted ? fitScale : scale);
}).observe(viewport);

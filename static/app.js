'use strict';
const $ = id => document.getElementById(id);
const STORAGE = 'agroai.history.v2';
const CLASS_LABELS = ['Pepper__bell___Bacterial_spot','Pepper__bell___healthy','Potato___Early_blight','Potato___Late_blight','Potato___healthy','Tomato_Bacterial_spot','Tomato_Early_blight','Tomato_Late_blight','Tomato_Leaf_Mold','Tomato_Septoria_leaf_spot','Tomato_Spider_mites_Two_spotted_spider_mite','Tomato__Target_Spot','Tomato__Tomato_YellowLeaf__Curl_Virus','Tomato__Tomato_mosaic_virus','Tomato_healthy'];
let photo = null, previewUrl = null, report = null, busy = false, controller = null, status = null, toastTimer;
function element(tag, text, className) { const node = document.createElement(tag); if (text !== undefined) node.textContent = text; if (className) node.className = className; return node; }
function toast(message) { $('toast').textContent = message; $('toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').hidden = true, 5000); }
function describe(label) {
  const crop = label.startsWith('Pepper') ? 'Bell pepper' : label.startsWith('Potato') ? 'Potato' : label.startsWith('Tomato') ? 'Tomato' : 'Unknown crop';
  let condition = label.replace(/^(Pepper__bell|Potato|Tomato)_*/, '').replace(/_+/g, ' ').trim();
  condition = condition.charAt(0).toUpperCase() + condition.slice(1);
  if (condition.toLowerCase() === 'healthy') condition = 'Healthy leaf';
  return {crop, condition};
}
function history() {
  try {
    const entries = JSON.parse(localStorage.getItem(STORAGE) || '[]');
    return Array.isArray(entries) ? entries.filter(e => e && typeof e.date === 'string' && typeof e.filename === 'string' && e.result && Array.isArray(e.result.predictions) && e.result.predictions.length && e.result.predictions.every(p => typeof p.label === 'string' && Number.isFinite(p.confidence))).slice(0, 50) : [];
  } catch { return []; }
}
function persist(result, filename) {
  const entries = history(); entries.unshift({date: new Date().toISOString(), filename: filename.slice(0, 150), result});
  try { localStorage.setItem(STORAGE, JSON.stringify(entries.slice(0, 50))); } catch { toast('Analysis complete. Browser storage is unavailable; download a report to keep it.'); }
  renderHistory();
}
function download(data, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'}));
  const link = element('a'); link.href = url; link.download = name; document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function showView(name) {
  const titles = {analyze: 'Leaf analysis', history: 'Scan history', library: 'Crop library', about: 'How it works'};
  if (!titles[name]) return;
  document.querySelectorAll('.view').forEach(node => node.hidden = node.id !== 'view-' + name);
  document.querySelectorAll('[data-view]').forEach(button => { button.classList.toggle('active', button.dataset.view === name); if (button.dataset.view === name) button.setAttribute('aria-current', 'page'); else button.removeAttribute('aria-current'); });
  $('page-label').textContent = titles[name];
  if (name === 'history') renderHistory();
  location.hash = name; window.scrollTo({top: 0, behavior: 'instant'});
}
function showError(message) { $('upload-error').textContent = message; $('upload-error').hidden = !message; }
function updateButton() { $('analyze-button').disabled = !photo || busy; $('analyze-button').textContent = busy ? 'Analyzing your leaf…' : 'Analyze leaf'; $('remove-photo').disabled = busy; }
function selectPhoto(file) {
  if (busy) return toast('Wait for this analysis, or cancel the request before choosing another photo.');
  if (!file) return;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) return showError('Choose a JPEG, PNG or WebP photo. Convert HEIC photos to JPEG first.');
  if (file.size > 8 * 1024 * 1024 || !file.size) return showError('Choose an image smaller than 8 MB.');
  showError(''); photo = file; if (previewUrl) URL.revokeObjectURL(previewUrl); previewUrl = URL.createObjectURL(file);
  $('preview-image').src = previewUrl; $('photo-name').textContent = file.name; $('photo-size').textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · Ready to analyze`;
  $('photo-preview').hidden = false; $('dropzone').hidden = true; report = null; $('result-content').hidden = true; $('result-empty').hidden = false; $('result-state').textContent = 'Ready to analyze'; updateButton();
}
function removePhoto() {
  if (busy) return;
  photo = null; if (previewUrl) URL.revokeObjectURL(previewUrl); previewUrl = null; $('preview-image').removeAttribute('src');
  $('file-input').value = ''; $('camera-input').value = ''; $('photo-preview').hidden = true; $('dropzone').hidden = false; report = null; $('result-content').hidden = true; $('result-empty').hidden = false; $('result-state').textContent = 'Awaiting photo'; showError(''); updateButton();
}
function validResult(data) { return data && Array.isArray(data.predictions) && data.predictions.length > 0 && data.predictions.every(p => typeof p.label === 'string' && Number.isFinite(p.confidence) && p.confidence >= 0 && p.confidence <= 1) && Number.isFinite(data.took); }
function renderResult(data) {
  report = data; $('result-empty').hidden = true; $('result-loading').hidden = true; $('result-content').hidden = false; $('result-state').textContent = data.uncertain ? 'Review carefully' : 'Analysis complete';
  const top = data.predictions[0], description = describe(top.label);
  $('match-name').textContent = description.condition; $('match-crop').textContent = description.crop; $('match-score').textContent = (top.confidence * 100).toFixed(1) + '%';
  $('ranked-results').replaceChildren(...data.predictions.map(item => {
    const li = element('li'), row = element('div', undefined, 'ranked-label'); row.append(element('span', describe(item.label).crop + ' · ' + describe(item.label).condition), element('strong', (item.confidence * 100).toFixed(1) + '%'));
    const bar = element('progress'); bar.max = 1; bar.value = item.confidence; bar.setAttribute('aria-label', describe(item.label).crop + ' ' + describe(item.label).condition + ' model score'); li.append(row, bar); return li;
  }));
  $('result-guidance').textContent = data.uncertain ? 'The leading score is low. Take a sharper photo in natural light, compare other leaves and ask a local crop specialist before deciding on treatment.' : top.label.toLowerCase().endsWith('healthy') ? 'The closest match is a healthy leaf. Keep checking the plant: this photo cannot rule out pests, nutrient issues or conditions outside the model’s training.' : 'Inspect other leaves and the whole plant. Similar symptoms can have different causes; confirm the suggested condition with a crop specialist before treatment.';
  $('analysis-time').textContent = `${data.took.toFixed(2)}s · ${data.pipeline === 'dl' ? 'Leaf CNN' : 'MobileNet + SVM'}`;
}
async function analyze() {
  if (!photo || busy) return;
  const selected = photo; const form = new FormData(); form.append('file', selected); form.append('pipeline', $('pipeline').value); form.append('top_k', $('top-k').value);
  controller = new AbortController(); busy = true; updateButton(); showError(''); $('result-empty').hidden = true; $('result-content').hidden = true; $('result-loading').hidden = false; $('result-state').textContent = 'In progress';
  const requestController = controller;
  const timeout = setTimeout(() => requestController.abort('timeout'), 120000);
  try {
    const response = await fetch('/predict', {method: 'POST', body: form, signal: requestController.signal, credentials: 'same-origin'});
    let data; try { data = await response.json(); } catch { throw new Error('The analysis service returned an unreadable response. Please try again shortly.'); }
    if (!response.ok) throw new Error(typeof data.error === 'string' ? data.error : 'Analysis could not finish. Please try again.');
    if (!validResult(data)) throw new Error('The service returned an incomplete result. Try another photo.');
    renderResult(data); persist(data, selected.name);
  } catch (error) {
    const message = requestController.signal.aborted ? (requestController.signal.reason === 'timeout' ? 'The analysis timed out. The server may still be finishing; try again shortly.' : 'Request canceled. A running server analysis may need a moment to finish.') : error.message || 'Connection failed. Check your internet connection and try again.';
    showError(message); $('result-empty').hidden = false; $('result-state').textContent = 'No new result';
  } finally { clearTimeout(timeout); busy = false; controller = null; $('result-loading').hidden = true; updateButton(); }
}
function renderHistory() {
  const entries = history(); $('history-count').textContent = entries.length;
  if (!entries.length) return $('history-list').replaceChildren(element('div', 'Your growing journey starts with a photo. Completed analyses will appear here on this device.', 'history-empty'));
  $('history-list').replaceChildren(...entries.map(entry => {
    const row = element('article', undefined, 'history-row'), details = element('div'), top = entry.result.predictions[0], d = describe(top.label);
    details.append(element('h3', d.crop + ' · ' + d.condition), element('p', `${(top.confidence * 100).toFixed(1)}% model score · ${new Date(entry.date).toLocaleString()} · ${entry.filename}`));
    const view = element('button', 'View result', 'text-button'); view.addEventListener('click', () => { if (busy) return toast('Wait for the current analysis before opening a saved result.'); showView('analyze'); removePhoto(); renderResult(entry.result); $('result-state').textContent = 'Saved analysis'; $('result-title').scrollIntoView({block: 'center', behavior: 'smooth'}); });
    row.append(element('span', '♧', 'history-icon'), details, view); return row;
  }));
}
function renderLibrary(crop = 'all') {
  $('library-grid').replaceChildren(...CLASS_LABELS.filter(label => crop === 'all' || describe(label).crop === crop).map(label => {
    const d = describe(label), card = element('article', undefined, 'panel crop-card'); card.append(element('span', '♧', 'crop-icon'), element('small', d.crop), element('h3', d.condition)); return card;
  }));
  document.querySelectorAll('[data-crop]').forEach(button => { const active = button.dataset.crop === crop; button.classList.toggle('active', active); button.setAttribute('aria-pressed', String(active)); });
}
async function checkStatus() {
  try {
    const response = await fetch('/api/status', {signal: AbortSignal.timeout(10000)}); if (!response.ok) throw new Error(); status = await response.json();
    const available = status.pipelines?.dl?.available;
    $('status-pill').textContent = available ? 'CNN available' : 'Model setup pending'; $('status-pill').classList.toggle('ready', !!available);
    $('about-status').textContent = available ? 'Leaf CNN model installed. Loaded on the first analysis to keep the workspace fast.' : 'The inference model is not yet installed on this deployment. No placeholder predictions are generated.';
    const classical = $('pipeline').querySelector('[value="classical"]'); classical.disabled = !status.pipelines?.classical?.available; classical.textContent = classical.disabled ? 'MobileNet + SVM · Not configured' : 'MobileNet + SVM';
  } catch { $('status-pill').textContent = 'Service unavailable'; $('status-pill').classList.remove('ready'); $('about-status').textContent = 'The analysis service could not be reached. Results are available only when the real inference service is connected.'; }
}
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => showView(button.dataset.view)));
document.querySelectorAll('[data-crop]').forEach(button => button.addEventListener('click', () => renderLibrary(button.dataset.crop)));
for (const id of ['hero-upload', 'browse-button', 'dropzone']) $(id).addEventListener('click', () => { if (id === 'hero-upload') $('upload-title').scrollIntoView({behavior: 'smooth', block: 'center'}); $('file-input').click(); });
$('camera-button').addEventListener('click', () => $('camera-input').click());
for (const id of ['file-input', 'camera-input']) $(id).addEventListener('change', event => selectPhoto(event.target.files[0]));
$('dropzone').addEventListener('dragover', event => { event.preventDefault(); $('dropzone').classList.add('dragging'); });
$('dropzone').addEventListener('dragleave', () => $('dropzone').classList.remove('dragging'));
$('dropzone').addEventListener('drop', event => { event.preventDefault(); $('dropzone').classList.remove('dragging'); selectPhoto(event.dataTransfer.files[0]); });
$('remove-photo').addEventListener('click', removePhoto); $('analyze-button').addEventListener('click', analyze);
$('cancel-analysis').addEventListener('click', () => controller?.abort('user'));
$('download-result').addEventListener('click', () => { if (report) download({application: 'AgroAI', exported_at: new Date().toISOString(), ...report}, 'agroai-analysis.json'); });
$('export-history').addEventListener('click', () => { const entries = history(); if (!entries.length) return toast('Run a leaf analysis before exporting history.'); download({application: 'AgroAI', notice: 'Model scores are not confirmed diagnoses.', analyses: entries}, 'agroai-history.json'); });
function setTheme(dark) { document.documentElement.classList.toggle('dark', dark); $('theme-toggle').textContent = dark ? '☼' : '☾'; $('theme-toggle').setAttribute('aria-label', dark ? 'Switch to light appearance' : 'Switch to dark appearance'); }
let savedTheme; try { savedTheme = localStorage.getItem('agroai.theme'); } catch {}
setTheme(savedTheme ? savedTheme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches);
$('theme-toggle').addEventListener('click', () => { const dark = !document.documentElement.classList.contains('dark'); setTheme(dark); try { localStorage.setItem('agroai.theme', dark ? 'dark' : 'light'); } catch {} });
window.addEventListener('hashchange', () => showView(location.hash.slice(1)));
renderHistory(); renderLibrary(); showView(location.hash.slice(1) || 'analyze'); checkStatus();

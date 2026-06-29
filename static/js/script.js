/* UrbanScope — Neo Geo Intelligence Pro JS */
'use strict';

// ── State ──────────────────────────────────────────────────────────────────
const App = {
  featureNames: [],
  accuracies:   {},
  bestModel:    '',
  uploadedPath: '',
  uploadedHasClass: false,
  charts:       { acc: null, feat: null },
};

// ── Navigation ─────────────────────────────────────────────────────────────
function nav(id) {
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('sec-' + id).classList.add('active');
  document.querySelector(`[onclick="nav('${id}')"]`).classList.add('active');
  document.getElementById('topbarTitle').textContent = {
    dashboard: 'Dashboard', upload: 'Upload Dataset',
    train: 'Train Models', compare: 'Compare Models',
    predict: 'Predict', insights: 'Insights',
  }[id] || id;
}

// ── Loading ────────────────────────────────────────────────────────────────
function showLoading(msg = 'Processing…') {
  document.getElementById('loadingText').textContent = msg;
  document.getElementById('loadingOverlay').classList.add('active');
}
function hideLoading() {
  document.getElementById('loadingOverlay').classList.remove('active');
}

// ── Alerts ─────────────────────────────────────────────────────────────────
function showAlert(id, msg, type = 'success') {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = `alert alert-${type} show`;
  el.innerHTML = `<i class="fas fa-${type === 'success' ? 'check-circle' : 'circle-exclamation'}"></i> ${msg}`;
}
function hideAlert(id) {
  const el = document.getElementById(id);
  if (el) el.className = 'alert';
}

// ── Mode Toggle ────────────────────────────────────────────────────────────
function switchMode(mode) {
  ['manual', 'eval', 'pred', 'change'].forEach(m => {
    document.getElementById(`panel-${m}`).classList.toggle('active', m === mode);
    document.getElementById(`mode${m.charAt(0).toUpperCase() + m.slice(1)}Btn`).classList.toggle('active', m === mode);
  });
}

// ── Upload ─────────────────────────────────────────────────────────────────
const uploadZone = document.getElementById('uploadZone');
uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault(); uploadZone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) processUpload(e.dataTransfer.files[0]);
});

function handleUpload(input) { if (input.files[0]) processUpload(input.files[0]); }

async function processUpload(file) {
  hideAlert('upload-ok'); hideAlert('upload-err');
  showLoading('Uploading dataset…');
  const fd = new FormData();
  fd.append('file', file);
  try {
    const res  = await fetch('/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.success) {
      App.uploadedPath     = data.saved_path;
      App.uploadedHasClass = data.has_class;
      const tag = data.has_class
        ? '<span class="badge badge-green"><i class="fas fa-check"></i> Has class column</span>'
        : '<span class="badge badge-orange"><i class="fas fa-minus"></i> No class column</span>';
      showAlert('upload-ok', `Uploaded <strong>${data.filename}</strong> — ${data.rows} rows, ${data.columns.length} columns`);
      renderPreview(data, tag);
    } else {
      showAlert('upload-err', data.error, 'error');
    }
  } catch (e) { showAlert('upload-err', e.message, 'error'); }
  finally { hideLoading(); }
}

function renderPreview(data, classBadge) {
  document.getElementById('previewCard').style.display = 'block';
  document.getElementById('prev-name').textContent = data.filename;
  document.getElementById('prev-rows').textContent = data.rows;
  document.getElementById('prev-cols').textContent = data.columns.length;
  document.getElementById('prev-class-badge').innerHTML = classBadge || '';

  const cols = data.columns;
  const thead = `<thead><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead>`;
  const tbody = `<tbody>${data.preview.map(r =>
    `<tr>${cols.map(c => `<td>${r[c] ?? ''}</td>`).join('')}</tr>`
  ).join('')}</tbody>`;
  document.getElementById('previewTable').innerHTML = thead + tbody;

  // Show relevant action buttons
  document.getElementById('btnTrainUploaded').style.display  = data.has_class ? 'inline-flex' : 'none';
  document.getElementById('btnEvalUploaded').style.display   = data.has_class ? 'inline-flex' : 'none';
  document.getElementById('btnPredictUploaded').style.display = 'inline-flex';
}

function trainWithUploaded() {
  if (!App.uploadedPath) return;
  nav('train');
  setTimeout(() => trainModels(App.uploadedPath), 200);
}

function goEvaluate() { nav('predict'); setTimeout(() => switchMode('eval'), 100); }
function goPredict()   { nav('predict'); setTimeout(() => switchMode('pred'), 100); }

// ── Training ───────────────────────────────────────────────────────────────
async function trainModels(csvPath = '') {
  showLoading('Training 4 ML models…');
  hideAlert('train-ok'); hideAlert('train-err');
  try {
    const body = csvPath ? { csv_path: csvPath } : {};
    const res  = await fetch('/train', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!data.success) { showAlert('train-err', data.error, 'error'); return; }

    App.featureNames = data.feature_names;
    App.accuracies   = data.accuracies;
    App.bestModel    = data.best_model;

    document.getElementById('trainedBadge').textContent = 'Trained ✓';
    document.getElementById('trainedBadge').style.background = 'rgba(0,229,195,.15)';

    updateStats(data);
    renderTrainResults(data.accuracies, data.best_model);
    renderCompareTable(data.accuracies, data.best_model);
    buildFeatureInputs(data.feature_names);
    populateModelSelects(Object.keys(data.accuracies));
    renderAccChart(data.accuracies);
    renderFeatChart(data.feature_importance);
    updateBestBadge(data.best_model, data.accuracies);
    loadInsights();

    showAlert('train-ok', `All 4 models trained. Best: <strong>${data.best_model}</strong> (${data.accuracies[data.best_model]}%)`);
  } catch (e) { showAlert('train-err', e.message, 'error'); }
  finally { hideLoading(); }
}

// ── Stats ──────────────────────────────────────────────────────────────────
function updateStats(data) {
  document.getElementById('st-samples').textContent = data.total_data;
  document.getElementById('st-best').textContent    = data.best_model;
  document.getElementById('st-acc').textContent     = data.accuracies[data.best_model] + '%';
}

// ── Best Badge ─────────────────────────────────────────────────────────────
function updateBestBadge(best, accs) {
  const el = document.getElementById('bestBadge');
  if (!el) return;
  el.style.display = 'inline-flex';
  document.getElementById('bestBadgeText').textContent =
    `Recommended Model: ${best} — ${accs[best]}% accuracy`;
}

// ── Train Results Grid ─────────────────────────────────────────────────────
function renderTrainResults(accs, best) {
  const colors = { 'Decision Tree': '#FFB7C5', 'Random Forest': '#e8748a', 'KNN': '#D5F3D8', 'SVM': '#F2C7C7' };
  document.getElementById('trainResultsGrid').innerHTML = Object.entries(accs)
    .sort((a, b) => b[1] - a[1])
    .map(([name, acc]) => `
      <div class="card" style="margin-bottom:0;${name === best ? 'border-color:var(--accent)' : ''}">
        <div style="font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px;">${name}</div>
        <div style="font-size:26px;font-weight:700;color:${colors[name] || 'var(--accent)'};">${acc}%</div>
        ${name === best ? '<div style="font-size:11px;color:var(--accent);margin-top:4px;"><i class="fas fa-trophy"></i> Best Model</div>' : ''}
      </div>`).join('');
}

// ── Compare Table ──────────────────────────────────────────────────────────
function renderCompareTable(accs, best) {
  const sorted = Object.entries(accs).sort((a, b) => b[1] - a[1]);
  const rows = sorted.map(([name, acc], i) => `
    <tr>
      <td style="color:var(--muted)">${i + 1}</td>
      <td><strong>${name}</strong></td>
      <td>
        <div class="acc-bar-wrap">
          <div class="acc-bar"><div class="acc-bar-fill" style="width:${acc}%"></div></div>
          <span class="acc-text">${acc}%</span>
        </div>
      </td>
      <td>${name === best
        ? '<span class="badge badge-green"><i class="fas fa-trophy"></i> Best</span>'
        : '<span class="badge badge-muted">—</span>'}</td>
    </tr>`).join('');
  document.getElementById('compareTable').innerHTML = `
    <table>
      <thead><tr><th>#</th><th>Model</th><th>Accuracy</th><th>Status</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ── Charts ─────────────────────────────────────────────────────────────────
const CHART_COLORS = ['#FFB7C5', '#F2C7C7', '#D5F3D8', '#e8748a'];

function chartDefaults() {
  return {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      legend: { labels: { color: '#a07880', font: { size: 11 } } },
      datalabels: false,
    },
    scales: {
      x: { ticks: { color: '#a07880' }, grid: { color: 'rgba(242,199,199,.3)' } },
      y: { ticks: { color: '#a07880' }, grid: { color: 'rgba(242,199,199,.3)' } },
    },
  };
}

function renderAccChart(accs) {
  const ctx = document.getElementById('accChart').getContext('2d');
  if (App.charts.acc) App.charts.acc.destroy();
  App.charts.acc = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: Object.keys(accs),
      datasets: [{
        label: 'Accuracy (%)',
        data: Object.values(accs),
        backgroundColor: CHART_COLORS.map(c => c + '33'),
        borderColor: CHART_COLORS,
        borderWidth: 2, borderRadius: 6,
      }],
    },
    options: {
      ...chartDefaults(),
      plugins: {
        ...chartDefaults().plugins,
        tooltip: { callbacks: { label: ctx => ` ${ctx.parsed.y}%` } },
      },
      scales: {
        ...chartDefaults().scales,
        y: { ...chartDefaults().scales.y, min: 0, max: 100,
          ticks: { color: '#64748b', callback: v => v + '%' } },
      },
    },
  });
}

function renderFeatChart(featImp) {
  const rfImp = featImp['Random Forest'];
  if (!rfImp) return;
  // Top 10 only
  const sorted = Object.entries(rfImp).sort((a, b) => b[1] - a[1]).slice(0, 10);
  const ctx = document.getElementById('featChart').getContext('2d');
  if (App.charts.feat) App.charts.feat.destroy();
  App.charts.feat = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: sorted.map(([f]) => f),
      datasets: [{
        label: 'Importance (%)',
        data: sorted.map(([, v]) => v),
        backgroundColor: '#00e5c333', borderColor: '#00e5c3',
        borderWidth: 2, borderRadius: 6,
      }],
    },
    options: {
      ...chartDefaults(), indexAxis: 'y',
      plugins: {
        ...chartDefaults().plugins,
        tooltip: { callbacks: { label: ctx => ` ${ctx.parsed.x.toFixed(1)}%` } },
      },
    },
  });
}

// ── Confusion Matrix ───────────────────────────────────────────────────────
async function loadCM(selectId, outputId) {
  const model = document.getElementById(selectId).value;
  if (!model) return;
  try {
    const res  = await fetch(`/confusion_matrix/${encodeURIComponent(model)}`);
    const data = await res.json();
    if (data.success) renderCM(data.matrix, data.labels, outputId);
  } catch (_) {}
}

function renderCM(matrix, labels, outputId) {
  const header = `<tr><td class="cm-head">↓ Actual / Predicted →</td>${labels.map(l => `<td class="cm-head">${l}</td>`).join('')}</tr>`;
  const rows = matrix.map((row, i) =>
    `<tr><td class="cm-head">${labels[i]}</td>${row.map((v, j) => {
      const cls = v === 0 ? 'cm-zero' : i === j ? 'cm-diag' : 'cm-off';
      return `<td class="${cls}">${v}</td>`;
    }).join('')}</tr>`).join('');
  document.getElementById(outputId).innerHTML = `<table class="cm-table">${header}${rows}</table>`;
}

// ── Feature Inputs ─────────────────────────────────────────────────────────
function buildFeatureInputs(features) {
  document.getElementById('featureInputs').innerHTML = features.map(f => `
    <div class="form-group">
      <label class="form-label">${f}</label>
      <input type="number" step="any" class="form-input" id="fi_${f}" placeholder="0.00">
    </div>`).join('');
}

function getFeatureValues() {
  return App.featureNames.map(f => parseFloat(document.getElementById('fi_' + f)?.value) || 0);
}

// ── Model Selects ──────────────────────────────────────────────────────────
function populateModelSelects(models) {
  const opts = '<option value="">Select model…</option>' + models.map(m => `<option value="${m}">${m}</option>`).join('');
  ['modelSelect', 'evalModelSelect', 'predCsvModelSelect', 'cdModelSelect', 'dash-cm-select', 'cmp-cm-select'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = opts;
  });
  // Pre-select best model
  ['evalModelSelect', 'predCsvModelSelect'].forEach(id => {
    const el = document.getElementById(id);
    if (el && App.bestModel) el.value = App.bestModel;
  });
}

// ── Manual Predict ─────────────────────────────────────────────────────────
async function runPredict() {
  const model = document.getElementById('modelSelect').value;
  if (!model) { alert('Select a model first.'); return; }
  const features = getFeatureValues();
  try {
    const res  = await fetch('/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, features }),
    });
    const data = await res.json();
    if (data.success) {
      document.getElementById('singleValue').textContent = data.prediction;
      document.getElementById('singleModel').textContent = `via ${data.model_used}`;
      document.getElementById('singleResult').classList.add('visible');
      document.getElementById('allResultsWrap').style.display = 'none';
    }
  } catch (e) { console.error(e); }
}

async function runPredictAll() {
  const features = getFeatureValues();
  try {
    const res  = await fetch('/predict_all', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features }),
    });
    const data = await res.json();
    if (data.success) {
      document.getElementById('singleResult').classList.remove('visible');
      document.getElementById('allResultsWrap').style.display = 'block';
      document.getElementById('allResultsGrid').innerHTML = Object.entries(data.predictions)
        .map(([model, pred]) => `
          <div class="pred-model-card ${model === data.best_model ? 'is-best' : ''}">
            <h4>${model}${model === data.best_model ? ' <i class="fas fa-trophy" style="color:var(--accent2)"></i>' : ''}</h4>
            <div class="val">${pred}</div>
          </div>`).join('');
    }
  } catch (e) { console.error(e); }
}

// ── Evaluation Mode ────────────────────────────────────────────────────────
async function runEvalCSV() {
  if (!App.uploadedPath) { showAlert('eval-err', 'Upload a CSV first (via Upload Dataset)', 'error'); return; }
  if (!App.uploadedHasClass) { showAlert('eval-err', 'Evaluation requires a CSV with a "class" column', 'error'); return; }
  hideAlert('eval-err');
  const model = document.getElementById('evalModelSelect').value || App.bestModel;
  showLoading('Evaluating…');
  try {
    const res  = await fetch('/evaluate_csv', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ csv_path: App.uploadedPath, model }),
    });
    const data = await res.json();
    if (!data.success) { showAlert('eval-err', data.error, 'error'); return; }

    // Model accuracy cards
    const colors = { 'Decision Tree': '#FFB7C5', 'Random Forest': '#e8748a', 'KNN': '#D5F3D8', 'SVM': '#F2C7C7' };
    const bestEval = Object.entries(data.results).sort((a, b) => b[1].accuracy - a[1].accuracy)[0][0];
    document.getElementById('evalModelGrid').innerHTML = Object.entries(data.results)
      .sort((a, b) => b[1].accuracy - a[1].accuracy)
      .map(([name, r]) => `
        <div class="eval-model-card ${name === bestEval ? 'is-best' : ''}">
          <div class="em-name">${name}</div>
          <div class="em-acc" style="color:${colors[name] || 'var(--accent)'};">${r.accuracy}%</div>
          ${name === bestEval ? '<div class="em-badge"><i class="fas fa-trophy"></i> Best on this data</div>' : ''}
        </div>`).join('');

    // Confusion matrix for selected model
    document.getElementById('evalCMModelName').textContent = data.model;
    const r = data.results[data.model];
    renderCM(r.cm, r.labels, 'eval-cm-out');

    // Actual vs Predicted table
    document.getElementById('avpTableBody').innerHTML = data.table.map(row => `
      <tr>
        <td style="color:var(--muted)">${row.index}</td>
        <td>${row.actual}</td>
        <td class="${row.match ? 'match-yes' : 'match-no'}">${row.predicted}</td>
        <td>${row.match
          ? '<span class="badge badge-green"><i class="fas fa-check"></i> Match</span>'
          : '<span class="badge badge-orange"><i class="fas fa-xmark"></i> Mismatch</span>'}</td>
      </tr>`).join('');

    document.getElementById('evalResults').style.display = 'block';
  } catch (e) { showAlert('eval-err', e.message, 'error'); }
  finally { hideLoading(); }
}

// ── Prediction Mode (CSV) ──────────────────────────────────────────────────
async function runPredictCSV() {
  if (!App.uploadedPath) { showAlert('pred-csv-err', 'Upload a CSV first (via Upload Dataset)', 'error'); return; }
  hideAlert('pred-csv-err');
  const model = document.getElementById('predCsvModelSelect').value || App.bestModel;
  showLoading('Running predictions…');
  try {
    const res  = await fetch('/predict_csv', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ csv_path: App.uploadedPath, model }),
    });
    const data = await res.json();
    if (!data.success) { showAlert('pred-csv-err', data.error, 'error'); return; }

    // Distribution chips
    document.getElementById('distGrid').innerHTML = Object.entries(data.distribution)
      .sort((a, b) => b[1] - a[1])
      .map(([cls, cnt]) => `<div class="dist-chip">${cls}<span>${cnt}</span></div>`).join('');

    // Predictions table (first 50)
    document.getElementById('predCsvTableBody').innerHTML = data.table.slice(0, 50).map(row => `
      <tr>
        <td style="color:var(--muted)">${row.index}</td>
        <td><span class="badge badge-green">${row.predicted}</span></td>
      </tr>`).join('');

    document.getElementById('predCsvResults').style.display = 'block';
  } catch (e) { showAlert('pred-csv-err', e.message, 'error'); }
  finally { hideLoading(); }
}

// ── Insights ───────────────────────────────────────────────────────────────
async function loadInsights() {
  try {
    const res  = await fetch('/insights');
    const data = await res.json();
    if (!data.success || !data.insights.length) return;
    const html = data.insights.map(ins => `
      <div class="insight-item">
        <div class="insight-icon ${ins.type}"><i class="fas ${ins.icon}"></i></div>
        <div>
          <div class="insight-title">${ins.title}</div>
          <div class="insight-body">${ins.body}</div>
        </div>
      </div>`).join('');
    document.getElementById('insightsList').innerHTML = html;
    document.getElementById('dash-insights').innerHTML = html;
  } catch (_) {}
}

// ── Init ───────────────────────────────────────────────────────────────────
(async function init() {
  try {
    const res  = await fetch('/model_info');
    const data = await res.json();
    if (data.trained) {
      App.featureNames = data.feature_names;
      App.accuracies   = data.accuracies;
      App.bestModel    = data.best_model;
      populateModelSelects(data.models);
      buildFeatureInputs(data.feature_names);
      updateBestBadge(data.best_model, data.accuracies);
      document.getElementById('trainedBadge').textContent = 'Trained ✓';
    }
  } catch (_) {}
})();


// ── Change Detection ───────────────────────────────────────────────────────

// Paths stored after upload
const CD = { pastPath: '', currentPath: '' };
let cdCompareChart = null;

// Per-slot upload handler
async function handleCDUpload(input, slot) {
  if (!input.files[0]) return;
  const file = input.files[0];
  showLoading('Uploading…');
  const fd = new FormData();
  fd.append('file', file);
  try {
    const res  = await fetch('/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.success) {
      if (slot === 'past') {
        CD.pastPath = data.saved_path;
        const zone = document.getElementById('cdPastZone');
        zone.classList.add('ready');
        document.getElementById('cdPastLabel').textContent = `✓ ${data.filename} (${data.rows} rows)`;
      } else {
        CD.currentPath = data.saved_path;
        const zone = document.getElementById('cdCurrentZone');
        zone.classList.add('ready');
        document.getElementById('cdCurrentLabel').textContent = `✓ ${data.filename} (${data.rows} rows)`;
      }
    } else {
      alert('Upload failed: ' + data.error);
    }
  } catch (e) { alert(e.message); }
  finally { hideLoading(); }
}

// Drag-and-drop for both CD zones
['cdPastZone', 'cdCurrentZone'].forEach(zoneId => {
  const zone = document.getElementById(zoneId);
  const slot = zoneId.includes('Past') ? 'past' : 'current';
  const inputId = zoneId.includes('Past') ? 'cdPastInput' : 'cdCurrentInput';
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault(); zone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (!file) return;
    const dt = new DataTransfer();
    dt.items.add(file);
    document.getElementById(inputId).files = dt.files;
    handleCDUpload(document.getElementById(inputId), slot);
  });
});

async function runChangeDetection() {
  hideAlert('cd-err');
  if (!CD.pastPath)    { showAlert('cd-err', 'Upload the Past dataset first', 'error'); return; }
  if (!CD.currentPath) { showAlert('cd-err', 'Upload the Current dataset first', 'error'); return; }
  const model = document.getElementById('cdModelSelect').value || App.bestModel;
  showLoading('Analysing land cover change…');
  try {
    const res  = await fetch('/change_detection', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ past_path: CD.pastPath, current_path: CD.currentPath, model }),
    });
    const data = await res.json();
    if (!data.success) { showAlert('cd-err', data.error, 'error'); return; }
    renderChangeResults(data);
  } catch (e) { showAlert('cd-err', e.message, 'error'); }
  finally { hideLoading(); }
}

function renderChangeResults(data) {
  const { growth, all_classes, past_dist, current_dist, insights,
          past_total, current_total, model } = data;

  // ── Summary cards ──────────────────────────────────────────────────────
  document.getElementById('cdSummaryCards').innerHTML = all_classes.map(cls => {
    const g    = growth[cls];
    const sign = g.diff > 0 ? '+' : (g.diff < 0 ? '' : '→ ');
    const cls2 = g.trend === 'increase' ? 'up' : (g.trend === 'decrease' ? 'down' : 'flat');
    const icon = g.diff > 0 ? '↑' : (g.diff < 0 ? '↓' : '→');
    return `
      <div class="cd-summary-card ${cls2}">
        <div class="cd-cls">${cls}</div>
        <div class="cd-diff">${icon} ${sign}${g.diff}</div>
      </div>`;
  }).join('');

  // ── Past distribution ──────────────────────────────────────────────────
  document.getElementById('cdPastDist').innerHTML = `
    <p style="font-size:12px;color:var(--muted);margin-bottom:10px;">Total: <strong style="color:var(--text)">${past_total}</strong> samples</p>
    <table class="cd-dist-table">
      ${all_classes.map(cls => `
        <tr>
          <td>${cls}</td>
          <td class="cd-count">${past_dist[cls] || 0}</td>
        </tr>`).join('')}
    </table>`;

  // ── Current distribution ───────────────────────────────────────────────
  document.getElementById('cdCurrentDist').innerHTML = `
    <p style="font-size:12px;color:var(--muted);margin-bottom:10px;">Total: <strong style="color:var(--text)">${current_total}</strong> samples</p>
    <table class="cd-dist-table">
      ${all_classes.map(cls => `
        <tr>
          <td>${cls}</td>
          <td class="cd-count" style="color:var(--accent)">${current_dist[cls] || 0}</td>
        </tr>`).join('')}
    </table>`;

  // ── Comparison chart ───────────────────────────────────────────────────
  const ctx = document.getElementById('cdCompareChart').getContext('2d');
  if (cdCompareChart) cdCompareChart.destroy();
  cdCompareChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: all_classes,
      datasets: [
        {
          label: 'Past',
          data: all_classes.map(c => past_dist[c] || 0),
          backgroundColor: 'rgba(242,199,199,.5)',
          borderColor: '#F2C7C7',
          borderWidth: 2, borderRadius: 4,
        },
        {
          label: 'Current',
          data: all_classes.map(c => current_dist[c] || 0),
          backgroundColor: 'rgba(255,183,197,.45)',
          borderColor: '#FFB7C5',
          borderWidth: 2, borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#a07880', font: { size: 11 } } },
        tooltip: { callbacks: { label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y}` } },
      },
      scales: {
        x: { ticks: { color: '#a07880' }, grid: { color: 'rgba(242,199,199,.3)' } },
        y: { ticks: { color: '#a07880' }, grid: { color: 'rgba(242,199,199,.3)' }, beginAtZero: true },
      },
    },
  });

  // ── Growth table ───────────────────────────────────────────────────────
  document.getElementById('cdGrowthTable').innerHTML = all_classes
    .sort((a, b) => growth[b].diff - growth[a].diff)
    .map(cls => {
      const g    = growth[cls];
      const sign = g.diff > 0 ? '+' : '';
      const tCls = g.trend === 'increase' ? 'trend-up' : (g.trend === 'decrease' ? 'trend-down' : 'trend-flat');
      const icon = g.diff > 0 ? '↑' : (g.diff < 0 ? '↓' : '→');
      const badge = g.trend === 'increase'
        ? '<span class="badge badge-green">Growing</span>'
        : g.trend === 'decrease'
          ? '<span class="badge" style="background:rgba(239,68,68,.12);color:#f87171;">Declining</span>'
          : '<span class="badge badge-muted">Stable</span>';
      return `
        <tr>
          <td><strong>${cls}</strong></td>
          <td>${g.past}</td>
          <td>${g.current}</td>
          <td class="${tCls}">${icon} ${sign}${g.diff}</td>
          <td>${badge}</td>
        </tr>`;
    }).join('');

  // ── Insights ───────────────────────────────────────────────────────────
  document.getElementById('cdInsightsList').innerHTML = insights.length
    ? insights.map(ins => `
        <div class="insight-item">
          <div class="insight-icon ${ins.type}"><i class="fas ${ins.icon}"></i></div>
          <div>
            <div class="insight-title">${ins.title}</div>
            <div class="insight-body">${ins.body}</div>
          </div>
        </div>`).join('')
    : '<div style="color:var(--muted);font-size:13px;">No significant changes detected.</div>';

  document.getElementById('cdResults').style.display = 'block';
}

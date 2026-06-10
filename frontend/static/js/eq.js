/* ── eq.js ─ equalizer sliders & band management ─── */

function renderEQ() {
  const container = document.getElementById('eqContainer');
  container.innerHTML = '';
  const bands = activeBands();

  bands.forEach((band, i) => {
    const div = document.createElement('div');
    div.className = 'slider-group';
    div.innerHTML = `
      <div class="slider-label">${band.label || 'Band ' + (i+1)}</div>
      <input type="range" class="v-slider" min="0" max="2" step="0.01"
             value="${band.gain}" data-idx="${i}" oninput="onSliderInput(this)">
      <span class="slider-value">${Number(band.gain).toFixed(2)}×</span>
    `;
    container.appendChild(div);
  });

  if (S.mode === 'generic') {
    const add = document.createElement('div');
    add.className = 'slider-group add-band-btn';
    add.innerHTML = '<span style="font-size:1.6rem">＋</span><span style="font-size:.52rem;letter-spacing:1px">ADD BAND</span>';
    add.onclick = addGenericBand;
    container.appendChild(add);
  }
}

function onSliderInput(el) {
  const i = parseInt(el.dataset.idx);
  const v = parseFloat(el.value);
  activeBands()[i].gain = v;
  el.nextElementSibling.textContent = v.toFixed(2) + '×';
  scheduleEQ();
}

let _eqTimer = null;
function scheduleEQ() {
  clearTimeout(_eqTimer);
  _eqTimer = setTimeout(runEqualize, 100);
}

async function runEqualize() {
  if (!S.inputSignal) return;
  try {
    S.outputSignal = await apiEqualize(S.inputSignal, S.sampleRate, activeBands(), S.wavelet);
    await renderOutputOnly();
  } catch(e) { console.error('EQ error:', e); }
}

function resetAllGains() {
  activeBands().forEach(b => b.gain = 1);
  renderEQ();
  runEqualize();
}

/* ── Generic Mode ────────────────────────────────── */
function addGenericBand() {
  const idx = S.genericBands.length + 1;
  S.genericBands.push({ label: `Band ${idx}`, gain: 1, ranges: [{lo:100, hi:1000}] });
  renderGenericEditor();
  renderEQ();
  runEqualize();
}

function removeGenericBand(i) {
  S.genericBands.splice(i, 1);
  renderGenericEditor();
  renderEQ();
  runEqualize();
}

function updateGenericBandField(i, field, val) {
  if (field === 'label') S.genericBands[i].label = val;
  else if (field === 'gain') S.genericBands[i].gain = parseFloat(val);
  renderEQ();
  scheduleEQ();
}

function addRangeToBand(bandIdx) {
  S.genericBands[bandIdx].ranges.push({lo:1000, hi:5000});
  renderGenericEditor();
}

function removeRange(bandIdx, rangeIdx) {
  S.genericBands[bandIdx].ranges.splice(rangeIdx, 1);
  if (S.genericBands[bandIdx].ranges.length === 0)
    S.genericBands[bandIdx].ranges.push({lo:100, hi:1000});
  renderGenericEditor();
  runEqualize();
}

function updateRange(bandIdx, rangeIdx, field, val) {
  S.genericBands[bandIdx].ranges[rangeIdx][field] = parseFloat(val);
  scheduleEQ();
}

function renderGenericEditor() {
  const el = document.getElementById('genericBandEditor');
  el.innerHTML = '';
  S.genericBands.forEach((b, bi) => {
    const wrap = document.createElement('div');
    wrap.className = 'band-editor-wrap';
    let rangesHtml = b.ranges.map((r, ri) => `
      <div class="range-row">
        <label>Lo:</label>
        <input type="number" class="band-input" value="${r.lo}" min="0"
               oninput="updateRange(${bi},${ri},'lo',this.value)">
        <label>Hi:</label>
        <input type="number" class="band-input" value="${r.hi}" min="0"
               oninput="updateRange(${bi},${ri},'hi',this.value)">
        <button class="rm-btn" onclick="removeRange(${bi},${ri})">✕</button>
      </div>`).join('');
    wrap.innerHTML = `
      <div class="band-row">
        <label>Label:</label>
        <input class="band-input band-label-inp" value="${b.label}"
               oninput="updateGenericBandField(${bi},'label',this.value)">
        <button class="mini-btn" onclick="addRangeToBand(${bi})">＋ Range</button>
        <button class="rm-btn" onclick="removeGenericBand(${bi})">🗑</button>
      </div>
      <div class="ranges-list">${rangesHtml}</div>`;
    el.appendChild(wrap);
  });
}

/* ── Settings Save / Load ────────────────────────── */
function saveSettings() {
  const payload = { mode: S.mode, wavelet: S.wavelet, bands: JSON.parse(JSON.stringify(activeBands())) };
  const a = document.createElement('a');
  a.href     = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type:'application/json'}));
  a.download = 'eq_settings.json';
  a.click();
}

function loadSettings(input) {
  const file = input.files[0]; if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    try {
      const cfg = JSON.parse(e.target.result);
      if (cfg.mode)    switchMode(cfg.mode, true);
      if (cfg.wavelet) { S.wavelet = cfg.wavelet; document.getElementById('waveletSelect').value = cfg.wavelet; }
      if (cfg.bands) {
        if (cfg.mode === 'generic') S.genericBands = cfg.bands;
        else if (MODES[cfg.mode])  MODES[cfg.mode].bands = cfg.bands;
      }
      renderGenericEditor();
      renderEQ();
      runEqualize();
    } catch { alert('Invalid settings file.'); }
  };
  reader.readAsText(file);
  input.value = '';
}
/**
 * ضبط السلايدرات تلقائياً بناءً على تحليل الطاقة القادم من السيرفر
 * @param {Array} suggestions - مصفوفة القيم (مثلاً [2.0, 0.5, 1.2])
 */
function applySmartGains(suggestions) {
  if (!suggestions || suggestions.length === 0) return;

  const bands = activeBands();

  // نأخذ فقط الـ slider-group اللي فيها input[type=range] فعلي (مش ADD BAND button)
  const sliderGroups = Array.from(
    document.querySelectorAll('.slider-group')
  ).filter(g => g.querySelector('input[type="range"]'));

  suggestions.forEach((gain, index) => {
    // تحديث الـ state أولاً
    if (bands[index]) bands[index].gain = gain;

    // ثم تحديث الـ DOM
    const group = sliderGroups[index];
    if (!group) return;
    const slider     = group.querySelector('input[type="range"]');
    const valueLabel = group.querySelector('.slider-value');
    if (slider) slider.value = gain;
    if (valueLabel) valueLabel.textContent = Number(gain).toFixed(2) + '×';
  });

  // إعادة تشغيل المعالجة لتطبيق التغييرات فوراً
  runEqualize();
}
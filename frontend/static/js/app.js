/* ── app.js ─ main controller ───────────────────── */

/* ── Mode switching ─────────────────────────────── */
function switchMode(mode, updateSelect = true) {
  S.mode = mode;
  const cfg = MODES[mode] || MODES.generic;
  document.body.className = cfg.theme;
  if (updateSelect) document.getElementById('modeSelect').value = mode;

  /* Update sampleRate when switching modes (e.g. ECG = 250 Hz) */
  if (!S.inputSignal) S.sampleRate = cfg.sampleRate || 44100;

  const isGeneric = mode === 'generic';
  document.getElementById('genericToolbar').style.display    = isGeneric ? 'flex' : 'none';
  document.getElementById('presetToolbar').style.display     = isGeneric ? 'none' : 'flex';
  document.getElementById('genericBandEditor').style.display = isGeneric ? 'block' : 'none';
  document.getElementById('wavComparePanel').style.display   = 'none';

  if (isGeneric && S.genericBands.length === 0) {
    S.genericBands = [
      { label: 'Low',  gain: 1, ranges: [{lo:20,   hi:300}]   },
      { label: 'Mid',  gain: 1, ranges: [{lo:300,  hi:4000}]  },
      { label: 'High', gain: 1, ranges: [{lo:4000, hi:20000}] },
    ];
  }
  if (isGeneric) renderGenericEditor();

  /* ✅ Apply recommended wavelet for this mode */
  const recWavelet = (typeof MODE_WAVELET_DEFAULTS !== 'undefined' && MODE_WAVELET_DEFAULTS[mode])
    || 'fourier';
  S.wavelet = recWavelet;
  const wavSel = document.getElementById('waveletSelect');
  if (wavSel) wavSel.value = recWavelet;

  /* ✅ Show wavelet recommendation reason */
  const wavReason = typeof MODE_WAVELET_REASON !== 'undefined' ? MODE_WAVELET_REASON[mode] : null;
  const wavReasonEl = document.getElementById('waveletReason');
  if (wavReasonEl && wavReason) {
    wavReasonEl.textContent = '💡 ' + wavReason;
    wavReasonEl.style.display = 'block';
  }



  /* ✅ Clear stale AI results when mode changes */
  const aiResult  = document.getElementById('aiResultArea');
  const aiCompare = document.getElementById('aiCompareArea');
  const aiStatus  = document.getElementById('aiStatus');
  const aiLabel   = document.getElementById('aiModelLabel');
  if (aiResult)  aiResult.innerHTML = '<div style="color:var(--muted);font-size:0.75rem;letter-spacing:1px;text-align:center;padding:24px 0">Load a signal then click ▶ Run AI</div>';
  if (aiCompare) aiCompare.style.display = 'none';
  if (aiStatus)  { aiStatus.textContent = 'idle'; aiStatus.style.color = 'var(--muted)'; }
  if (aiLabel)   aiLabel.textContent = (typeof AI_MODEL_NAMES !== 'undefined' ? AI_MODEL_NAMES[mode] : null) || '—';
  window._aiStems = {};
}

/* ── Wavelet change ──────────────────────────────── */
function onWaveletChange() {
  S.wavelet = document.getElementById('waveletSelect').value;
  updateStatus();
  runEqualize();
}

/* ── Wavelet Comparison ──────────────────────────── */
async function runWaveletCompare() {
  if (!S.inputSignal) { alert('Load a signal first.'); return; }
  const panel = document.getElementById('wavComparePanel');
  panel.style.display = 'block';
  panel.innerHTML = '<div style="color:var(--accent);font-size:.8rem;letter-spacing:2px">COMPUTING…</div>';

  const wavelets = ['fourier', 'haar', 'db4', 'sym4'];
  const labels   = ['Fourier FFT', 'Haar Wavelet', 'Daubechies-4', 'Symlet-4'];

  const results = await Promise.all(
    wavelets.map(w => apiEqualize(S.inputSignal, S.sampleRate, activeBands(), w))
  );

  panel.innerHTML = '<div class="wc-title">WAVELET COMPARISON — click to apply</div>';
  results.forEach((out, i) => {
    let diffEnergy = 0, totalEnergy = 0;
    for (let k = 0; k < out.length; k++) {
      diffEnergy  += (out[k] - S.inputSignal[k]) ** 2;
      totalEnergy += S.inputSignal[k] ** 2;
    }
    const ratio = totalEnergy > 0 ? (10 * Math.log10(totalEnergy / (diffEnergy + 1e-9))).toFixed(1) : '—';
    const div   = document.createElement('div');
    div.className = 'wc-item' + (wavelets[i] === S.wavelet ? ' wc-active' : '');
    div.innerHTML = `<span class="wc-name">${labels[i]}</span><span class="wc-snr">Δ: ${ratio} dB</span>`;
    div.onclick = () => {
      document.getElementById('waveletSelect').value = wavelets[i];
      onWaveletChange();
      panel.querySelectorAll('.wc-item').forEach((el,j) =>
        el.classList.toggle('wc-active', j === i));
    };
    panel.appendChild(div);
  });
}

/* ── Scale (Linear ↔ Audiogram) ──────────────────── */
function toggleScale() {
  S.audiogram = document.getElementById('scaleToggle').checked;
  if (S.inputSignal)  drawSpectrum('inputSpectrum',  S.inputSignal);
  if (S.outputSignal) drawSpectrum('outputSpectrum', S.outputSignal);
}

/* ── Spectrogram toggle ──────────────────────────── */
function toggleSpectrograms(btn) {
  S.spectrogramOn = !S.spectrogramOn;
  document.getElementById('spectrogramContent').style.display = S.spectrogramOn ? 'grid' : 'none';
  btn.textContent = S.spectrogramOn ? 'Hide' : 'Show';
  if (S.spectrogramOn && S.inputSignal) {
    drawSpectrogram('inputSpectrogram',  S.inputSignal);
    drawSpectrogram('outputSpectrogram', S.outputSignal || S.inputSignal);
  }
}

/* ── Upload file ─────────────────────────────────── */
async function uploadFile(input) {
  const file = input.files[0];
  if (!file) return;

  showLoading();
  try {
    const res = await apiUpload(file, S.mode);
    S.inputSignal    = res.signal;
    S.originalSignal = res.signal.slice();  // ← نسخة أصلية للـ AI
    S.sampleRate     = res.sampleRate;
    S.outputSignal   = null;
    S.playPos        = 0;
    S.panOffset      = 0;
    document.getElementById('panSlider').value = 0;
    document.getElementById('fileName').textContent = file.name;

    updateStatus();

    // ✅ نرسم الـ sliders أولاً في الـ DOM
    renderEQ();

    // ✅ ECG: Normal=1 دايماً، الباقي من الـ suggestions
    if (S.mode === 'ecg') {
      const gains = (res.suggestions && res.suggestions.length)
        ? [1.0, ...res.suggestions.slice(1)]
        : [1.0, 0.0, 0.0, 0.0];
      applySmartGains(gains);
    } else if (res.suggestions && res.suggestions.length > 0) {
      applySmartGains(res.suggestions);
    }

    S.outputSignal = await apiEqualize(S.inputSignal, S.sampleRate, activeBands(), S.wavelet, S.mode);
    await renderAll();
  } catch (err) {
    alert('❌ ' + err.message);
    console.error(err);
  } finally {
    hideLoading();
  }
}

/* ── Drag & Drop ─────────────────────────────────── */
function handleDrop(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  const fi = document.getElementById('fileInput');
  fi.files = dt.files;
  uploadFile(fi);
}

/* ── Synthetic signal ────────────────────────────── */
async function loadSynthetic() {
  showLoading();
  try {
    const sr  = MODES[S.mode]?.sampleRate || 44100;
    const res = S.mode === 'generic'
      ? await apiSynthetic(sr, 3)
      : await apiSyntheticMode(S.mode, sr, 4);
    S.inputSignal    = res.signal;
    S.originalSignal = res.signal.slice();  // ← نسخة أصلية للـ AI
    S.sampleRate     = res.sampleRate;
    S.outputSignal   = null;
    S.playPos        = 0;
    S.panOffset      = 0;
    document.getElementById('panSlider').value = 0;
    document.getElementById('fileName').textContent =
      S.mode === 'generic' ? 'synthetic_signal.wav' : `synthetic_${S.mode}.wav`;
    updateStatus();

    // ✅ ECG synthetic: Normal=1 فقط، الـ arrhythmias = 0
    if (S.mode === 'ecg') {
      renderEQ();
      applySmartGains([1.0, 0.0, 0.0, 0.0]);
    }

    S.outputSignal = await apiEqualize(S.inputSignal, S.sampleRate, activeBands(), S.wavelet, S.mode);
    await renderAll();
  } catch (err) {
    alert('❌ ' + err.message);
    console.error(err);
  } finally {
    hideLoading();
  }
}

/* ── Window resize ───────────────────────────────── */
let _resizeTimer = null;
window.addEventListener('resize', () => {
  clearTimeout(_resizeTimer);
  _resizeTimer = setTimeout(() => {
    if (S.inputSignal) {
      drawWaveform('inputCanvas',  S.inputSignal);
      drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
    }
  }, 150);
});

/* ── Init ────────────────────────────────────────── */
window.addEventListener('load', () => {
  switchMode('generic', false);
  loadSynthetic();
});

/* ── Particles ───────────────────────────────────── */
const particleIcons = {
  generic: ['·', '•', '*'],
  musical: ['♪', '♫', '♬'],
  animals: ['🐾', '🐦', '🦋', '🐘'],
  voices:  ['🗣️', '👤', '💭'],
  ecg:     ['⚡', '❤️', '〰️'],
};

function startParticles() {
  setInterval(() => {
    const container = document.getElementById('particles-container');
    if (!container) return;
    const icons = particleIcons[S.mode] || particleIcons.generic;
    const p = document.createElement('div');
    p.className = 'particle';
    p.innerText = icons[Math.floor(Math.random() * icons.length)];
    const sideMargin = Math.random() < 0.5 ? Math.random() * 20 : 80 + Math.random() * 20;
    p.style.left = sideMargin + 'vw';
    const duration = 5 + Math.random() * 10;
    p.style.animationDuration = duration + 's';
    p.style.fontSize = (15 + Math.random() * 20) + 'px';
    container.appendChild(p);
    setTimeout(() => p.remove(), duration * 1000);
  }, 400);
}

window.addEventListener('load', startParticles);
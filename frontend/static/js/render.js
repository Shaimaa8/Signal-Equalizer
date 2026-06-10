/* ── render.js ─────────────────────────────────────── */

function accent(canvasId) {
  const style = getComputedStyle(document.body);
  if (canvasId === 'outputCanvas' || canvasId === 'outputSpectrum' || canvasId === 'outputSpectrogram') {
    return style.getPropertyValue('--accent2').trim() || style.getPropertyValue('--accent').trim() || '#00d4ff';
  }
  return style.getPropertyValue('--accent').trim() || '#00ff88';
}

/* ══════════════════════════════════════════════════
   CINE VIEWER  — true ECG-style scrolling
   • Signal stays fixed; a vertical line sweeps L→R
   • Only the window around the playhead is shown
   • pan / zoom shift what part of the signal is visible
══════════════════════════════════════════════════ */
function drawWaveform(canvasId, signal) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !signal || signal.length === 0) return;

  const dpr = window.devicePixelRatio || 1;
  const W   = canvas.offsetWidth  || 600;
  const H   = canvas.offsetHeight || 130;
  canvas.width  = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  /* ── background ── */
  ctx.fillStyle = '#060606';
  ctx.fillRect(0, 0, W, H);

  /* ── grid ── */
  ctx.strokeStyle = 'rgba(255,255,255,0.045)';
  ctx.lineWidth   = 1;
  for (let y = 0; y < H; y += 24) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(W,y); ctx.stroke(); }
  for (let x = 0; x < W; x += 48) { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); }
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.beginPath(); ctx.moveTo(0,H/2); ctx.lineTo(W,H/2); ctx.stroke();

  const total = signal.length;

  /* ── window of samples to display ──
     zoom=1  → show all samples
     zoom=4  → show 25% of samples
     pan shifts the window start                   */
  const viewFrac  = 1 / S.zoom;                        // fraction of signal visible
  const maxStart  = Math.max(0, 1 - viewFrac);
  const startFrac = S.panOffset * maxStart;             // 0..maxStart
  const iStart    = Math.floor(startFrac * total);
  const iEnd      = Math.min(total, iStart + Math.ceil(viewFrac * total));
  const span      = iEnd - iStart;

  /* ── amplitude normalise over whole signal ── */
  let maxAmp = 0;
  for (let i = 0; i < total; i++) maxAmp = Math.max(maxAmp, Math.abs(signal[i]));
  if (maxAmp === 0) maxAmp = 1;

  const ac = accent(canvasId);

  /* ── draw signal in window ── */
  ctx.beginPath();
  ctx.strokeStyle = ac;
  ctx.lineWidth   = 1.5;
  ctx.shadowColor = ac;
  ctx.shadowBlur  = 5;
  for (let px = 0; px < W; px++) {
    const si  = iStart + Math.floor((px / W) * span);
    const val = signal[Math.min(si, total-1)] / maxAmp;
    const y   = H/2 - val * H * 0.42;
    px === 0 ? ctx.moveTo(px, y) : ctx.lineTo(px, y);
  }
  ctx.stroke();
  ctx.shadowBlur = 0;

  /* ── sweep cursor (only while playing) ── */
  if (S.isPlaying) {
    // Where is playPos inside the current window?
    const playFrac = S.playPos;                         // 0..1 of whole signal
    const relFrac  = (playFrac - startFrac) / viewFrac; // 0..1 inside window
    const cx       = relFrac * W;

    if (cx >= 0 && cx <= W) {
      /* dark overlay to the right of cursor — "erases" future */
      ctx.fillStyle = 'rgba(6,6,6,0.55)';
      ctx.fillRect(cx, 0, W - cx, H);

      /* cursor line */
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth   = 1.5;
      ctx.shadowColor = ac;
      ctx.shadowBlur  = 10;
      ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, H); ctx.stroke();
      ctx.shadowBlur  = 0;

      /* glow dot on signal */
      const si  = iStart + Math.floor(relFrac * span);
      const val = signal[Math.min(si, total-1)] / maxAmp;
      const cy  = H/2 - val * H * 0.42;
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI*2);
      ctx.fillStyle   = ac;
      ctx.shadowColor = ac;
      ctx.shadowBlur  = 16;
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }
}

/* ══════════════════════════════════════════════════
   SPECTRUM
══════════════════════════════════════════════════ */
async function drawSpectrum(canvasId, signal) {
  if (!signal || signal.length === 0) return;
  const { freqs, mags } = await apiSpectrum(signal, S.sampleRate, S.audiogram);
  _paintSpectrum(canvasId, freqs, mags);
}

function _paintSpectrum(canvasId, freqs, mags) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const W   = canvas.offsetWidth  || 600;
  const H   = canvas.offsetHeight || 160;
  canvas.width  = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  ctx.fillStyle = '#060606';
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  ctx.lineWidth = 1;
  for (let y = 0; y <= H; y += H/5) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(W,y); ctx.stroke(); }

  if (!freqs || freqs.length === 0) return;
  const ac = accent(canvasId);
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, ac + 'bb'); grad.addColorStop(1, ac + '11');

  ctx.beginPath(); ctx.moveTo(0, H);
  for (let i = 0; i < freqs.length; i++) {
    const x = (i / (freqs.length-1)) * W;
    const y = H - mags[i] * H * 0.88;
    ctx.lineTo(x, y);
  }
  ctx.lineTo(W, H); ctx.closePath();
  ctx.fillStyle = grad; ctx.fill();

  ctx.beginPath();
  ctx.strokeStyle = ac; ctx.lineWidth = 1.8;
  ctx.shadowColor = ac; ctx.shadowBlur = 6;
  for (let i = 0; i < freqs.length; i++) {
    const x = (i / (freqs.length-1)) * W;
    const y = H - mags[i] * H * 0.88;
    i === 0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
  }
  ctx.stroke(); ctx.shadowBlur = 0;

  ctx.fillStyle = 'rgba(255,255,255,0.22)';
  ctx.font = '10px Rajdhani';
  const ticks = S.audiogram ? [125,250,500,1000,2000,4000,8000] : [100,500,1000,5000,10000,20000];
  const maxF  = freqs[freqs.length-1] || 1;
  for (const tf of ticks) {
    const lx = (tf / maxF) * W;
    if (lx > 8 && lx < W-8) {
      ctx.fillText(tf >= 1000 ? tf/1000+'k' : tf, lx-8, H-4);
      ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(lx,0); ctx.lineTo(lx,H-14); ctx.stroke();
    }
  }
}

/* ══════════════════════════════════════════════════
   SPECTROGRAM
══════════════════════════════════════════════════ */
async function drawSpectrogram(canvasId, signal) {
  if (!signal || signal.length === 0) return;
  const data = await apiSpectrogram(signal, S.sampleRate);
  _paintSpectrogram(canvasId, data);
}

function _paintSpectrogram(canvasId, data) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const { matrix } = data;
  if (!matrix || matrix.length === 0) return;
  const nFreqs = matrix.length, nTimes = matrix[0].length;
  const dpr = window.devicePixelRatio || 1;
  const W   = canvas.offsetWidth  || 600;
  const H   = canvas.offsetHeight || 120;
  canvas.width  = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#060606'; ctx.fillRect(0,0,W,H);

  const ac = accent(canvasId);
  const r  = parseInt(ac.slice(1,3),16)||0;
  const g  = parseInt(ac.slice(3,5),16)||255;
  const b  = parseInt(ac.slice(5,7),16)||100;

  const img = ctx.createImageData(W, H);
  for (let tx = 0; tx < W; tx++) {
    const ti = Math.floor(tx/W * nTimes);
    for (let fy = 0; fy < H; fy++) {
      const fi  = Math.floor((1 - fy/H) * nFreqs);
      const val = matrix[Math.min(fi,nFreqs-1)][Math.min(ti,nTimes-1)];
      const idx = (fy*W+tx)*4;
      img.data[idx]   = r*val;
      img.data[idx+1] = g*val;
      img.data[idx+2] = b*val;
      img.data[idx+3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/* ══════════════════════════════════════════════════
   RENDER HELPERS
══════════════════════════════════════════════════ */
async function renderAll() {
  drawWaveform('inputCanvas',  S.inputSignal);
  drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
  await drawSpectrum('inputSpectrum',  S.inputSignal);
  await drawSpectrum('outputSpectrum', S.outputSignal || S.inputSignal);
  if (S.spectrogramOn) {
    await drawSpectrogram('inputSpectrogram',  S.inputSignal);
    await drawSpectrogram('outputSpectrogram', S.outputSignal || S.inputSignal);
  }
}

async function renderOutputOnly() {
  drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
  await drawSpectrum('outputSpectrum', S.outputSignal || S.inputSignal);
  if (S.spectrogramOn)
    await drawSpectrogram('outputSpectrogram', S.outputSignal || S.inputSignal);
}

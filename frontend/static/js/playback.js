/* ── playback.js ───────────────────────────────────── */

let _lastTs = null;

function animFrame(ts) {
  if (!S.isPlaying) { _lastTs = null; return; }
  if (_lastTs === null) _lastTs = ts;

  const dt  = (ts - _lastTs) / 1000;
  _lastTs   = ts;
  const dur = S.inputSignal ? S.inputSignal.length / S.sampleRate : 1;
  const next = S.playPos + (dt * S.speed) / dur;

  /* Stop at end (boundary condition) */
  if (next >= 1) {
    S.playPos   = 1;
    S.isPlaying = false;
    document.getElementById('playBtn').textContent = '▶';
    document.getElementById('playBtn').classList.remove('active');
    drawWaveform('inputCanvas',  S.inputSignal);
    drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
    return;
  }
  S.playPos = next;

  /* Auto-pan: keep cursor inside the visible window */
  const viewFrac  = 1 / S.zoom;
  const maxStart  = Math.max(0, 1 - viewFrac);
  const startFrac = S.panOffset * maxStart;
  const endFrac   = startFrac + viewFrac;
  if (S.playPos > endFrac) {
    S.panOffset = maxStart > 0 ? Math.min(1, S.playPos / maxStart) : 0;
    const slider = document.getElementById('panSlider');
    if (slider) slider.value = S.panOffset * 100;
  }

  drawWaveform('inputCanvas',  S.inputSignal);
  drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
  S.animId = requestAnimationFrame(animFrame);
}

/* ── Play / Pause ────────────────────────────────── */
function togglePlay() {
  if (!S.inputSignal) { loadSynthetic(); return; }
  /* If reached end, restart */
  if (!S.isPlaying && S.playPos >= 1) S.playPos = 0;

  S.isPlaying = !S.isPlaying;
  const btn   = document.getElementById('playBtn');
  if (S.isPlaying) {
    btn.textContent = '⏸'; btn.classList.add('active');
    _lastTs  = null;
    S.animId = requestAnimationFrame(animFrame);
  } else {
    cancelAnimationFrame(S.animId);
    btn.textContent = '▶'; btn.classList.remove('active');
    drawWaveform('inputCanvas',  S.inputSignal);
    drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
  }
}

/* ── Stop ────────────────────────────────────────── */
function stopPlayback() {
  S.isPlaying = false;
  S.playPos   = 0;
  _lastTs     = null;
  cancelAnimationFrame(S.animId);
  document.getElementById('playBtn').textContent = '▶';
  document.getElementById('playBtn').classList.remove('active');
  drawWaveform('inputCanvas',  S.inputSignal);
  drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
}

/* ── Reset view (zoom/pan only, keep play state) ─── */
function resetView() {
  S.zoom      = 1;
  S.panOffset = 0;
  const slider = document.getElementById('panSlider');
  if (slider) slider.value = 0;
  drawWaveform('inputCanvas',  S.inputSignal);
  drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
}

/* ── Speed / Zoom / Pan — all update BOTH viewers (fully linked) ── */
function setSpeed(v) { S.speed = parseFloat(v); }

function zoomIn() {
  S.zoom = Math.min(32, S.zoom * 1.6);
  _redrawBoth();
  _syncPanSlider();
}
function zoomOut() {
  S.zoom = Math.max(1, S.zoom / 1.6);
  _redrawBoth();
  _syncPanSlider();
}
function onPanChange() {
  S.panOffset = document.getElementById('panSlider').value / 100;
  _redrawBoth();
}
function _syncPanSlider() {
  const slider = document.getElementById('panSlider');
  if (slider) slider.value = S.panOffset * 100;
}
function _redrawBoth() {
  drawWaveform('inputCanvas',  S.inputSignal);
  drawWaveform('outputCanvas', S.outputSignal || S.inputSignal);
}

/* ── Audio playback ──────────────────────────────── */
function playAudio(type) {
  const sig = type === 'input' ? S.inputSignal : S.outputSignal;
  if (!sig) return;
  if (!S.audioCtx) S.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (S.audioCtx.state === 'suspended') S.audioCtx.resume();
  if (S.audioSrc) { try { S.audioSrc.stop(); } catch(_) {} }

  const buf = S.audioCtx.createBuffer(1, sig.length, S.sampleRate);
  buf.copyToChannel(sig instanceof Float32Array ? sig : Float32Array.from(sig), 0);
  const src = S.audioCtx.createBufferSource();
  src.buffer             = buf;
  src.playbackRate.value = S.speed;
  src.connect(S.audioCtx.destination);
  src.start();
  S.audioSrc = src;
}
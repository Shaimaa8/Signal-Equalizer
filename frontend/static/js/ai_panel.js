/* ── ai_panel.js ─ AI Models panel ──────────────────────────────────────────
   Supports stem separation for musical, animals, and voices modes.
─────────────────────────────────────────────────────────────────────────── */

function _injectAIPanel() {
  if (document.getElementById('aiPanel')) return;
  const html = `
  <div class="panel" id="aiPanel" style="margin-top:14px">
    <div class="panel-title">
      🤖 AI MODEL ANALYSIS
      <div class="panel-title-actions">
        <button class="mini-btn" id="aiRunBtn" onclick="runAIAnalysis()">▶ Run AI</button>
        <button class="mini-btn" onclick="toggleAIPanel(this)">Hide</button>
      </div>
    </div>
    <div id="aiPanelContent">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap">
        <span class="sub-label" style="margin-bottom:0">ACTIVE MODEL:</span>
        <span id="aiModelLabel" style="color:var(--accent);font-size:0.75rem;letter-spacing:1px">—</span>
        <span class="sub-label" style="margin-bottom:0;margin-left:auto">STATUS:</span>
        <span id="aiStatus" style="font-size:0.72rem;color:var(--muted)">idle</span>
      </div>
      <div id="aiResultArea" style="min-height:80px">
        <div style="color:var(--muted);font-size:0.75rem;letter-spacing:1px;text-align:center;padding:24px 0">
          Load a signal then click ▶ Run AI
        </div>
      </div>
      <div id="aiCompareArea" style="display:none;margin-top:14px">
        <div class="sub-label">EQ vs AI — COMPARISON</div>
        <canvas id="aiCompareCanvas" style="width:100%;height:80px;border-radius:8px;background:rgba(0,0,0,0.3)"></canvas>
        <div id="aiCompareText" style="font-size:0.72rem;color:var(--muted);margin-top:6px;display:flex;gap:16px;flex-wrap:wrap"></div>
      </div>
    </div>
  </div>`;
  const container = document.querySelector('.main-container');
  if (container) {
    const div = document.createElement('div');
    div.innerHTML = html;
    container.appendChild(div.firstElementChild);
  }
}

function toggleAIPanel(btn) {
  const content = document.getElementById('aiPanelContent');
  if (!content) return;
  const hidden = content.style.display === 'none';
  content.style.display = hidden ? 'block' : 'none';
  btn.textContent = hidden ? 'Hide' : 'Show';
}

function _aiSetStatus(msg, color) {
  const el = document.getElementById('aiStatus');
  if (el) { el.textContent = msg; el.style.color = color || 'var(--muted)'; }
}

const AI_MODEL_NAMES = {
  musical: 'Open-Unmix UMX-HQ — Bi-LSTM (MUSDB18-HQ)',
  animals: 'YAMNet — Google 521-class + Bandpass Separation',
  voices:  'pyannote/speaker-diarization-3.1 + Bandpass Separation',
  ecg:     'Random Forest on MIT-BIH PhysioNet',
  generic: 'pyloudnorm EBU R128 + Librosa spectral analysis',
};

async function runAIAnalysis() {
  if (!S.inputSignal) { alert('Load a signal first.'); return; }
  const mode = S.mode;
  document.getElementById('aiModelLabel').textContent = AI_MODEL_NAMES[mode] || mode;
  _aiSetStatus('running…', 'var(--accent)');
  document.getElementById('aiResultArea').innerHTML =
    `<div style="color:var(--accent);font-size:0.75rem;letter-spacing:2px;text-align:center;padding:20px 0">COMPUTING…</div>`;
  document.getElementById('aiCompareArea').style.display = 'none';
  try {
    const res  = await fetch(`/api/ai/${mode}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ signal: encodeSignal(S.originalSignal || S.inputSignal), sampleRate: S.sampleRate }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    _aiSetStatus('done ✓', '#00ff88');
    _renderAIResult(mode, data);

    // عرض أول stem في الـ output viewer فوراً
    if (data.stems && Object.keys(data.stems).length > 0) {
      const firstStem = Object.values(data.stems)[0];
      if (firstStem?.signal) {
        S.outputSignal = decodeSignal(firstStem.signal);
        renderOutputOnly();
      }
    }

    if (S.outputSignal) _runCompare(data);
  } catch (err) {
    _aiSetStatus('error ✗', '#ff3355');
    document.getElementById('aiResultArea').innerHTML =
      `<div style="color:#ff3355;font-size:0.75rem;padding:12px">⚠ ${err.message}</div>`;
  }
}

function _renderAIResult(mode, data) {
  const area = document.getElementById('aiResultArea');
  const renderers = { musical: _renderMusical, animals: _renderAnimals,
                      voices: _renderVoices, ecg: _renderECG, generic: _renderGeneric };
  area.innerHTML = (renderers[mode] || _renderGeneric)(data);
}

function _barRow(label, score, labelWidth = '90px', color = 'var(--accent)') {
  const pct = Math.round(Math.min(1, Math.max(0, score)) * 100);
  return `
    <div style="display:flex;align-items:center;gap:10px;padding:4px 0">
      <span style="width:${labelWidth};font-size:.72rem;color:var(--text);white-space:nowrap">${label}</span>
      <div style="flex:1;height:8px;background:rgba(255,255,255,0.08);border-radius:4px;overflow:hidden">
        <div style="height:100%;width:${pct}%;background:${color};border-radius:4px;transition:width .5s"></div>
      </div>
      <span style="font-size:.68rem;color:var(--muted);min-width:36px;text-align:right">${pct}%</span>
    </div>`;
}

/* ── Shared stems renderer ──────────────────────────────────────────────── */
function _renderStems(stems, modelName, scores) {
  if (!stems || Object.keys(stems).length === 0)
    return '<div style="color:var(--muted);font-size:.75rem">No stems returned.</div>';
  window._aiStems = stems;
  const rows = Object.entries(stems).map(([name, info]) => {
    const snr   = info.snr_vs_original ?? 0;
    const score = info.score ?? (scores ? (scores[name] ?? 0) : 0);
    const pct   = Math.round(Math.min(1, Math.max(0, score)) * 100);
    return `
      <div style="display:flex;align-items:center;gap:8px;padding:5px 0;
                  border-bottom:1px solid rgba(255,255,255,0.05);flex-wrap:wrap">
        <span style="width:90px;color:var(--accent);font-size:.72rem;
                     text-transform:uppercase;flex-shrink:0">${name}</span>
        <div style="width:40px;height:5px;background:rgba(255,255,255,0.08);
                    border-radius:3px;overflow:hidden;flex-shrink:0">
          <div style="height:100%;width:${pct}%;background:var(--accent);border-radius:3px"></div>
        </div>
        <input type="range" min="0" max="2" step="0.01" value="1"
               style="flex:1;min-width:80px;accent-color:var(--accent)"
               oninput="onAIStemGain('${name}', this.value)">
        <span style="font-size:.65rem;color:var(--muted);min-width:36px"
              id="stemVal_${name}">1.00×</span>
        <span style="font-size:.62rem;color:var(--muted);min-width:55px">SNR:${snr}dB</span>
        <button class="mini-btn" onclick="playAIStem('${name}')"
                style="font-size:.62rem;padding:2px 8px;flex-shrink:0">▶ play</button>
      </div>`;
  }).join('');
  return `
    <div style="font-size:.7rem;color:var(--muted);margin-bottom:8px">
      Separated via <strong style="color:var(--accent)">${modelName}</strong>
      — adjust sliders then ▶ play to hear the mix
    </div>${rows}`;
}

/* ── Musical ────────────────────────────────────────────────────────────── */
function _renderMusical(data) {
  if (data.stems && Object.keys(data.stems).length > 0)
    return _renderStems(data.stems, data.model || 'Open-Unmix', null);
  if (data.scores) {
    const rows = Object.entries(data.scores).sort((a,b)=>b[1]-a[1])
      .map(([n,s])=>_barRow(n,s)).join('');
    return `<div style="font-size:.7rem;color:#ffaa00;margin-bottom:8px">
      ⚠ Spectral fallback — install openunmix for full stem separation.<br>
      Model: ${data.model||'Spectral detection'}</div>${rows}`;
  }
  return '<div style="color:var(--muted);font-size:.75rem">No result returned.</div>';
}

/* ── Animals ────────────────────────────────────────────────────────────── */
function _renderAnimals(data) {
  const detectionHtml = data.scores
    ? `<div style="margin-bottom:10px">
         <div class="sub-label" style="margin-bottom:4px">DETECTION SCORES</div>
         <div style="font-size:.7rem;color:var(--muted);margin-bottom:6px">
           Top: <span style="color:var(--accent)">${data.top_detected}</span>
           (${Math.round((data.confidence||0)*100)}%) — ${data.model||''}
         </div>
         ${Object.entries(data.scores).sort((a,b)=>b[1]-a[1]).map(([n,s])=>_barRow(n,s,'80px')).join('')}
       </div>` : '';

  const stemsHtml = data.stems && Object.keys(data.stems).length > 0
    ? `<div class="sub-label" style="margin-bottom:4px;margin-top:8px">FREQUENCY SEPARATION</div>
       ${_renderStems(data.stems, 'Bandpass Filter Separation', data.scores)}` : '';

  return detectionHtml + stemsHtml ||
    '<div style="color:var(--muted);font-size:.75rem">No data returned.</div>';
}

/* ── Voices ─────────────────────────────────────────────────────────────── */
function _renderVoices(data) {
  const source = data.speaker_ratios || data.scores;
  const detectionHtml = source
    ? `<div style="margin-bottom:10px">
         <div class="sub-label" style="margin-bottom:4px">VOICE DETECTION</div>
         <div style="font-size:.7rem;color:var(--muted);margin-bottom:6px">
           ${data.method === 'pyannote'
             ? `pyannote — ${data.num_speakers||'?'} speaker(s), ${data.segments?.length||0} turns`
             : `YIN pitch — detected: <span style="color:var(--accent)">${data.top_detected||'?'}</span>${data.mean_f0 ? ` @ ${data.mean_f0} Hz`:''}`}
         </div>
         ${Object.entries(source).sort((a,b)=>b[1]-a[1]).map(([sp,r])=>_barRow(sp,r,'110px')).join('')}
       </div>` : '';

  const stemsHtml = data.stems && Object.keys(data.stems).length > 0
    ? `<div class="sub-label" style="margin-bottom:4px;margin-top:8px">FREQUENCY SEPARATION</div>
       ${_renderStems(data.stems, 'Bandpass Filter Separation', source)}` : '';

  return detectionHtml + stemsHtml ||
    '<div style="color:var(--muted);font-size:.75rem">No data returned.</div>';
}

/* ── ECG ────────────────────────────────────────────────────────────────── */
function _renderECG(data) {
  if (!data.prediction)
    return '<div style="color:var(--muted);font-size:.75rem">No prediction returned.</div>';
  const bars = Object.entries(data.probabilities || {}).map(([label, p]) =>
    _barRow(label, p, '120px', label === data.prediction ? 'var(--accent)' : 'rgba(255,255,255,.25)')
  ).join('');
  return `
    <div style="display:flex;gap:20px;margin-bottom:10px;flex-wrap:wrap">
      <div><div class="sub-label">DIAGNOSIS</div>
           <div style="color:var(--accent);font-size:.9rem;font-weight:700">${data.prediction}</div></div>
      <div><div class="sub-label">BPM</div>
           <div style="color:var(--text);font-size:.9rem">${data.bpm}</div></div>
      <div><div class="sub-label">SDNN (ms)</div>
           <div style="color:var(--text);font-size:.9rem">${data.sdnn_ms}</div></div>
      <div><div class="sub-label">CONFIDENCE</div>
           <div style="color:var(--text);font-size:.9rem">${Math.round((data.confidence||0)*100)}%</div></div>
    </div>
    <div style="font-size:.65rem;color:var(--muted);margin-bottom:6px">${data.model||''}</div>
    ${bars}`;
}

/* ── Generic ────────────────────────────────────────────────────────────── */
function _renderGeneric(data) {
  const bars = Object.entries(data.eq_suggestions || {}).map(([name, gain]) => {
    const color = gain > 1.2 ? '#00ff88' : gain < 0.8 ? '#ff3355' : 'var(--muted)';
    return `
      <div style="display:flex;align-items:center;gap:8px;padding:3px 0">
        <span style="width:80px;font-size:.68rem;color:var(--muted);text-transform:uppercase">${name.replace('_',' ')}</span>
        <div style="flex:1;height:6px;background:rgba(255,255,255,0.08);border-radius:3px;overflow:hidden">
          <div style="height:100%;width:${Math.min(100,gain*50)}%;background:${color};border-radius:3px"></div>
        </div>
        <span style="font-size:.65rem;min-width:36px;text-align:right;color:${color}">${gain}×</span>
      </div>`;
  }).join('');
  return `
    <div style="display:flex;gap:20px;margin-bottom:10px;flex-wrap:wrap">
      <div><div class="sub-label">CENTROID</div><div style="color:var(--text);font-size:.82rem">${data.spectral_centroid||'—'} Hz</div></div>
      <div><div class="sub-label">BANDWIDTH</div><div style="color:var(--text);font-size:.82rem">${data.spectral_bandwidth||'—'} Hz</div></div>
      <div><div class="sub-label">ROLLOFF</div><div style="color:var(--text);font-size:.82rem">${data.spectral_rolloff||'—'} Hz</div></div>
      <div><div class="sub-label">RMS</div><div style="color:var(--text);font-size:.82rem">${data.rms||'—'}</div></div>
      <div><div class="sub-label">LOUDNESS</div><div style="color:var(--text);font-size:.82rem">${data.loudness_lufs||'—'} LUFS</div></div>
    </div>
    <div style="font-size:.65rem;color:var(--muted);margin-bottom:6px">${data.model||''}</div>
    <div class="sub-label" style="margin-bottom:6px">AI EQ SUGGESTIONS</div>${bars}`;
}

/* ── Stem gain ──────────────────────────────────────────────────────────── */
function onAIStemGain(name, val) {
  const label = document.getElementById('stemVal_' + name);
  if (label) label.textContent = parseFloat(val).toFixed(2) + '×';
  if (window._aiStems && window._aiStems[name])
    window._aiStems[name].gain = parseFloat(val);
  _playMixedStems();
}

function _playMixedStems() {
  if (!window._aiStems || Object.keys(window._aiStems).length === 0) return;
  let mix = null;
  for (const [, info] of Object.entries(window._aiStems)) {
    if (!info.signal) continue;
    const sig = decodeSignal(info.signal);
    const gain = info.gain ?? 1.0;
    if (!mix) mix = new Float32Array(sig.length);
    const n = Math.min(sig.length, mix.length);
    for (let i = 0; i < n; i++) mix[i] += sig[i] * gain;
  }
  if (!mix) return;
  let mx = 0;
  for (let i = 0; i < mix.length; i++) mx = Math.max(mx, Math.abs(mix[i]));
  if (mx > 0) for (let i = 0; i < mix.length; i++) mix[i] /= mx;
  if (!S.audioCtx) S.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (S.audioCtx.state === 'suspended') S.audioCtx.resume();
  if (S.audioSrc) { try { S.audioSrc.stop(); } catch(_) {} }
  const buf = S.audioCtx.createBuffer(1, mix.length, S.sampleRate);
  buf.copyToChannel(mix, 0);
  const src = S.audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(S.audioCtx.destination);
  src.start();
  S.audioSrc = src;
}

window._aiStems = {};

function playAIStem(name) {
  const stemInfo = window._aiStems[name];
  if (!stemInfo || !stemInfo.signal) { alert('Stem not available. Run AI first.'); return; }
  const sig = decodeSignal(stemInfo.signal);
  if (!S.audioCtx) S.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (S.audioCtx.state === 'suspended') S.audioCtx.resume();
  if (S.audioSrc) { try { S.audioSrc.stop(); } catch(_) {} }
  const buf = S.audioCtx.createBuffer(1, sig.length, S.sampleRate);
  buf.copyToChannel(sig instanceof Float32Array ? sig : Float32Array.from(sig), 0);
  const src = S.audioCtx.createBufferSource();
  src.buffer = buf; src.playbackRate.value = S.speed;
  src.connect(S.audioCtx.destination); src.start();
  S.audioSrc = src;
}

/* ── EQ vs AI Comparison ────────────────────────────────────────────────── */
async function _runCompare(aiData) {
  let aiSignal = null;
  if (aiData.stems) {
    const stemKey = Object.keys(aiData.stems)[0];
    if (stemKey && aiData.stems[stemKey]?.signal)
      aiSignal = decodeSignal(aiData.stems[stemKey].signal);
  }
  if (!aiSignal || !S.outputSignal) return;
  try {
    const res = await fetch('/api/ai/compare', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        original: encodeSignal(S.inputSignal), eq_output: encodeSignal(S.outputSignal),
        ai_output: encodeSignal(aiSignal), sampleRate: S.sampleRate,
      }),
    });
    const data = await res.json();
    if (data.error) return;
    _drawCompareChart(data); _renderCompareText(data);
    document.getElementById('aiCompareArea').style.display = 'block';
  } catch (_) {}
}

function _drawCompareChart(data) {
  const canvas = document.getElementById('aiCompareCanvas');
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.offsetWidth || 400, H = canvas.offsetHeight || 80;
  canvas.width = W*dpr; canvas.height = H*dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = 'rgba(0,0,0,0.3)'; ctx.fillRect(0,0,W,H);
  const metrics = [
    { label:'EQ SNR',  val:Math.max(0,Math.min(60,data.eq_snr_db+30)), max:60,  color:'#ffaa00', raw:`${data.eq_snr_db}dB` },
    { label:'AI SNR',  val:Math.max(0,Math.min(60,data.ai_snr_db+30)), max:60,  color:'#00d4ff', raw:`${data.ai_snr_db}dB` },
    { label:'EQ Dist', val:Math.max(0,(1-data.eq_spectral_dist)*100),  max:100, color:'#ffaa00', raw:data.eq_spectral_dist },
    { label:'AI Dist', val:Math.max(0,(1-data.ai_spectral_dist)*100),  max:100, color:'#00d4ff', raw:data.ai_spectral_dist },
  ];
  const barW = Math.floor((W-60)/metrics.length)-6;
  ctx.font = '10px Rajdhani'; ctx.textAlign = 'center';
  metrics.forEach((m,i) => {
    const x = 30+i*(barW+6), pH = Math.max(4,(m.val/m.max)*(H-30));
    ctx.fillStyle = m.color+'33'; ctx.fillRect(x,H-20-pH,barW,pH);
    ctx.fillStyle = m.color;      ctx.fillRect(x,H-22,barW,2);
    ctx.fillStyle = 'rgba(255,255,255,0.5)';
    ctx.fillText(m.label, x+barW/2, H-4);
    ctx.fillText(m.raw,   x+barW/2, H-24-pH);
  });
}

function _renderCompareText(data) {
  const el = document.getElementById('aiCompareText');
  if (!el) return;
  const snrW  = data.winner_snr  === 'eq' ? 'Your EQ' : 'AI Model';
  const distW = data.winner_dist === 'eq' ? 'Your EQ' : 'AI Model';
  el.innerHTML = `
    <span>SNR winner: <strong style="color:var(--accent)">${snrW}</strong> (${data.eq_snr_db}dB vs ${data.ai_snr_db}dB)</span>
    <span>Spectral dist: <strong style="color:var(--accent)">${distW}</strong> (${data.eq_spectral_dist} vs ${data.ai_spectral_dist})</span>`;
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', _injectAIPanel);
} else {
  _injectAIPanel();
}
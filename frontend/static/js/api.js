/* ── api.js ─ backend + full browser DSP fallback ── */

const API_BASE = '';

/* ── Encode / Decode ─────────────────────────────── */
function encodeSignal(f32) {
  const bytes = new Uint8Array(f32.buffer);
  let bin = '';
  for (let i = 0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}
function decodeSignal(b64) {
  const bin = atob(b64);
  const buf = new ArrayBuffer(bin.length);
  const u8  = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(buf);
}

/* ── Backend health (non-blocking, silent) ───────── */
let _backendAlive = null;
async function checkBackend() {
  if (_backendAlive !== null) return _backendAlive;
  try {
    const r = await fetch('/api/synthetic', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sampleRate: 44100, duration: 0.01 }),
      signal: AbortSignal.timeout(1500)
    });
    _backendAlive = r.ok;
  } catch { _backendAlive = false; }
  return _backendAlive;
}

/* ── Safe JSON (only used when backend IS alive) ─── */
async function safeJson(res) {
  const text = await res.text();
  try { return JSON.parse(text); }
  catch { throw new Error('Server returned invalid JSON'); }
}

/* ══════════════════════════════════════════════════
   BROWSER DSP  — runs when Flask is offline
══════════════════════════════════════════════════ */
function _nextPow2(n) { let p = 1; while (p < n) p <<= 1; return p; }

function _fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cRe = 1, cIm = 0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i+j], uIm = im[i+j];
        const vRe = re[i+j+len/2]*cRe - im[i+j+len/2]*cIm;
        const vIm = re[i+j+len/2]*cIm + im[i+j+len/2]*cRe;
        re[i+j] = uRe+vRe; im[i+j] = uIm+vIm;
        re[i+j+len/2] = uRe-vRe; im[i+j+len/2] = uIm-vIm;
        const t = cRe*wRe - cIm*wIm; cIm = cRe*wIm + cIm*wRe; cRe = t;
      }
    }
  }
}
function _ifft(re, im) {
  for (let i = 0; i < im.length; i++) im[i] = -im[i];
  _fft(re, im);
  const n = re.length;
  for (let i = 0; i < n; i++) { re[i] /= n; im[i] = -im[i] / n; }
}

function _applyGains(re, im, halfN, sr, bands) {
  for (const band of bands) {
    const g = band.gain ?? 1;
    if (g === 1) continue;
    const ranges = band.ranges || (band.freqLow != null ? [{lo:band.freqLow, hi:band.freqHigh}] : []);
    for (const r of ranges) {
      const kLo = Math.max(0,       Math.floor(r.lo * (2*halfN) / sr));
      const kHi = Math.min(halfN-1, Math.ceil( r.hi * (2*halfN) / sr));
      for (let k = kLo; k <= kHi; k++) {
        re[k] *= g; im[k] *= g;
        const km = (2*halfN) - k;
        if (km < 2*halfN && km !== k) { re[km] *= g; im[km] *= g; }
      }
    }
  }
}

function _browserFFTEQ(signal, sr, bands) {
  const n  = signal.length;
  const N  = _nextPow2(n);
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let i = 0; i < n; i++) re[i] = signal[i];
  _fft(re, im);
  _applyGains(re, im, N/2, sr, bands);
  _ifft(re, im);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = re[i];
  return out;
}

/* ── ECG browser fallback: band-isolation (mirrors reconstruct_ecg_from_gains) ── */
function _browserECGEQ(signal, sr, bands) {
  const ECG_COMPONENTS = [
    { label: 'Normal Sinus Rhythm',     lo: 0.8,  hi: 2.5  },
    { label: 'AFib (f-waves)',           lo: 3.0,  hi: 12.0 },
    { label: 'Ventricular Tachycardia', lo: 3.0,  hi: 7.0  },
    { label: 'Bradycardia',             lo: 0.3,  hi: 0.9  },
  ];

  const n  = signal.length;
  const N  = _nextPow2(n);
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let i = 0; i < n; i++) re[i] = signal[i];
  _fft(re, im);

  // Build label→gain map
  const labelGain = {};
  for (const band of bands) labelGain[band.label] = band.gain ?? 1.0;

  // Apply per-band gain to frequency range
  for (const comp of ECG_COMPONENTS) {
    const gain = labelGain[comp.label] ?? 1.0;
    if (gain === 1.0) continue;
    const kLo = Math.max(0,     Math.floor(comp.lo * N / sr));
    const kHi = Math.min(N/2-1, Math.ceil( comp.hi * N / sr));
    for (let k = kLo; k <= kHi; k++) {
      re[k] *= gain; im[k] *= gain;
      const km = N - k;
      if (km < N && km !== k) { re[km] *= gain; im[km] *= gain; }
    }
  }

  _ifft(re, im);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = re[i];
  return out;
}

function _haarFwd(s) {
  const n = s.length, out = Float64Array.from(s);
  for (let len = n; len > 1; len >>= 1) {
    const h = len>>1, tmp = new Float64Array(len);
    for (let i = 0; i < h; i++) {
      tmp[i]   = (out[2*i] + out[2*i+1]) / Math.SQRT2;
      tmp[i+h] = (out[2*i] - out[2*i+1]) / Math.SQRT2;
    }
    out.set(tmp);
  }
  return out;
}
function _haarInv(c) {
  const n = c.length, out = Float64Array.from(c);
  for (let len = 2; len <= n; len <<= 1) {
    const h = len>>1, tmp = new Float64Array(len);
    for (let i = 0; i < h; i++) {
      tmp[2*i]   = (out[i] + out[i+h]) / Math.SQRT2;
      tmp[2*i+1] = (out[i] - out[i+h]) / Math.SQRT2;
    }
    out.set(tmp.subarray(0, len));
  }
  return out;
}
function _getGainForFreq(fc, bands) {
  for (const band of bands) {
    const ranges = band.ranges || (band.freqLow!=null ? [{lo:band.freqLow,hi:band.freqHigh}] : []);
    for (const r of ranges) if (fc >= r.lo && fc <= r.hi) return band.gain ?? 1;
  }
  return 1;
}
function _browserHaarEQ(signal, sr, bands) {
  const n = signal.length, N = _nextPow2(n);
  const padded = new Float64Array(N);
  for (let i = 0; i < n; i++) padded[i] = signal[i];
  const c = _haarFwd(padded);
  const levels = Math.log2(N);
  for (let lv = 0; lv < levels; lv++) {
    const start = N>>>(lv+1), end = N>>>lv;
    const fc = sr / (1 << (lv+1));
    const g  = _getGainForFreq(fc, bands);
    if (g !== 1) for (let i = start; i < end; i++) c[i] *= g;
  }
  const rec = _haarInv(c);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = rec[i];
  return out;
}

function _browserSpectrum(signal, sr, audiogram) {
  const nfft = _nextPow2(Math.min(signal.length, 8192));
  const re   = new Float64Array(nfft);
  const im   = new Float64Array(nfft);
  for (let i = 0; i < nfft; i++) {
    const w = 0.5*(1-Math.cos(2*Math.PI*i/nfft));
    re[i]   = (signal[i]||0)*w;
  }
  _fft(re, im);
  const half = nfft/2;
  let mx = 0;
  const mags = new Float32Array(half);
  for (let i = 0; i < half; i++) {
    mags[i] = Math.sqrt(re[i]*re[i]+im[i]*im[i]);
    if (mags[i] > mx) mx = mags[i];
  }
  if (mx === 0) mx = 1;
  let dbMax = -Infinity;
  const db = new Float32Array(half);
  for (let i = 0; i < half; i++) { db[i]=20*Math.log10(mags[i]/mx+1e-9); if(db[i]>dbMax) dbMax=db[i]; }
  const dbMin = dbMax-80;
  const norm  = new Float32Array(half);
  for (let i = 0; i < half; i++) norm[i] = Math.max(0,(db[i]-dbMin)/(dbMax-dbMin));
  if (audiogram) {
    const targets=[125,250,500,750,1000,1500,2000,3000,4000,6000,8000];
    const freqs=[],mout=[];
    for (const tf of targets) { const k=Math.round(tf*nfft/sr); if(k<half){freqs.push(tf);mout.push(norm[k]);} }
    return {freqs, mags:mout};
  }
  const step=Math.max(1,Math.floor(half/512));
  const freqs=[],mout=[];
  for (let i=0;i<half;i+=step){freqs.push(i*sr/nfft);mout.push(norm[i]);}
  return {freqs, mags:mout};
}

function _browserSpectrogram(signal, sr) {
  const frameSize=256, hop=128;
  const sig=signal.slice(0,Math.min(signal.length,sr*10));
  const nFrames=Math.max(1,Math.floor((sig.length-frameSize)/hop));
  const nFreqs=frameSize/2;
  const colStep=Math.max(1,Math.floor(nFrames/150));
  const rowStep=Math.max(1,Math.floor(nFreqs/60));
  const nT=Math.ceil(nFrames/colStep), nF=Math.ceil(nFreqs/rowStep);
  const matrix=Array.from({length:nF},()=>new Array(nT).fill(0));
  const times=[], freqs=[];
  for (let i=0;i<nFreqs;i+=rowStep) freqs.push(i*sr/frameSize);
  let ti=0;
  for (let fr=0;fr<nFrames;fr+=colStep,ti++) {
    const start=fr*hop;
    const re=new Float64Array(frameSize), im=new Float64Array(frameSize);
    for (let i=0;i<frameSize;i++){const w=0.5*(1-Math.cos(2*Math.PI*i/frameSize));re[i]=(sig[start+i]||0)*w;}
    _fft(re,im);
    let mx=0; const rm=new Float32Array(nFreqs);
    for (let i=0;i<nFreqs;i++){rm[i]=Math.sqrt(re[i]*re[i]+im[i]*im[i]);if(rm[i]>mx)mx=rm[i];}
    if(mx===0)mx=1;
    let fi=0;
    for (let i=0;i<nFreqs;i+=rowStep,fi++) if(fi<nF&&ti<nT) matrix[fi][ti]=rm[i]/mx;
    times.push(start/sr);
  }
  return {matrix, freqs, times};
}

/* ── Decode audio file in browser via Web Audio API ─ */
function _decodeAudioBrowser(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = async e => {
      try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const buf = await ctx.decodeAudioData(e.target.result.slice(0));
        const raw = buf.getChannelData(0);
        const sig = new Float32Array(raw.length);
        let mx = 0;
        for (let i = 0; i < raw.length; i++) mx = Math.max(mx, Math.abs(raw[i]));
        const scale = mx > 0 ? 1/mx : 1;
        for (let i = 0; i < raw.length; i++) sig[i] = raw[i] * scale;
        ctx.close();
        resolve({ signal: sig, sampleRate: buf.sampleRate });
      } catch(err) {
        reject(new Error('Audio decode failed: ' + err.message));
      }
    };
    reader.onerror = () => reject(new Error('File read error'));
    reader.readAsArrayBuffer(file);
  });
}

/* ── Parse CSV/TXT in browser ────────────────────── */
function _decodeCSVBrowser(file, mode) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = e => {
      const lines = e.target.result.trim().split('\n');
      const nums  = [];
      for (const ln of lines) {
        const parts = ln.trim().split(/[,\t]+/).map(p => p.trim()).filter(Boolean);
        if (!parts.length) continue;

        if (mode === 'ecg' && parts.length > 1) {
          // ECG multi-channel CSV: average all numeric columns (all leads)
          const vals = parts.map(parseFloat).filter(v => !isNaN(v));
          if (vals.length) {
            const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
            nums.push(avg);
          }
        } else {
          // Other modes: take last numeric column
          for (let p = parts.length - 1; p >= 0; p--) {
            const v = parseFloat(parts[p]);
            if (!isNaN(v)) { nums.push(v); break; }
          }
        }
      }
      if (!nums.length) { reject(new Error('No numeric data found')); return; }
      const sig = new Float32Array(nums);
      // Normalize ECG to [-1, 1], others only if range is large
      const mx = Math.max(...sig.map(Math.abs));
      if (mx > 10 || mode === 'ecg') {
        if (mx > 0) for (let i = 0; i < sig.length; i++) sig[i] /= mx;
      }
      resolve({ signal: sig, sampleRate: mode === 'ecg' ? 250 : 250 });
    };
    reader.onerror = () => reject(new Error('File read error'));
    reader.readAsText(file);
  });
}

/* ══════════════════════════════════════════════════
   PUBLIC API  — backend first, browser fallback
══════════════════════════════════════════════════ */

/* ── Equalize: ECG uses band-isolation, others use FFT/wavelet ── */
async function apiEqualize(signal, sr, bands, wavelet, mode) {
  if (await checkBackend()) {
    try {
      const res  = await fetch('/api/equalize', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({
          signal: encodeSignal(signal),
          sampleRate: sr,
          bands,
          wavelet,
          mode: mode || 'generic'   // ← ECG backend uses reconstruct_ecg_from_gains
        })
      });
      const data = await safeJson(res);
      return decodeSignal(data.signal);
    } catch { _backendAlive = false; }
  }
  // Browser fallback
  if (mode === 'ecg')          return _browserECGEQ(signal, sr, bands);
  if (wavelet === 'haar')      return _browserHaarEQ(signal, sr, bands);
  return _browserFFTEQ(signal, sr, bands);
}

async function apiSpectrum(signal, sr, audiogram) {
  if (await checkBackend()) {
    try {
      const res = await fetch('/api/spectrum', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({signal:encodeSignal(signal), sampleRate:sr, audiogram})
      });
      return safeJson(res);
    } catch { _backendAlive = false; }
  }
  return _browserSpectrum(signal, sr, audiogram);
}

async function apiSpectrogram(signal, sr) {
  if (await checkBackend()) {
    try {
      const res = await fetch('/api/spectrogram', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({signal:encodeSignal(signal), sampleRate:sr})
      });
      return safeJson(res);
    } catch { _backendAlive = false; }
  }
  return _browserSpectrogram(signal, sr);
}

async function apiSynthetic(sr=44100, duration=3) {
  if (await checkBackend()) {
    try {
      const res  = await fetch('/api/synthetic', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({sampleRate:sr, duration})
      });
      const data = await safeJson(res);
      return {signal: decodeSignal(data.signal), sampleRate: data.sampleRate};
    } catch { _backendAlive = false; }
  }
  const freqs=[100,440,880,1500,3000,6000,10000];
  const n=Math.round(sr*duration);
  const sig=new Float32Array(n);
  for(let i=0;i<n;i++){let v=0;for(const f of freqs)v+=Math.sin(2*Math.PI*f*i/sr);sig[i]=v/freqs.length;}
  return {signal:sig, sampleRate:sr};
}

/* ── Upload: returns originalSignal separate from processedSignal ── */
async function apiUpload(file, mode) {
  if (await checkBackend()) {
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('mode', mode || 'generic');

      const res  = await fetch('/api/upload', { method: 'POST', body: form });
      const data = await safeJson(res);
      if (data.error) throw new Error(data.error);

      const signal = decodeSignal(data.signal);
      return {
        signal,
        originalSignal: signal.slice(),   // ← نسخة أصلية للـ AI، منفصلة عن الـ EQ
        sampleRate:     data.sampleRate,
        suggestions:    data.suggestions    || [],
        suggestedWavelet: data.suggestedWavelet || 'fourier',
        defaultGains:   data.defaultGains   || null,
      };
    } catch (err) {
      console.error('Upload failed:', err);
      _backendAlive = false;
      throw err;
    }
  }

  // Browser fallback
  const name = file.name.toLowerCase();
  let decoded;
  if (name.endsWith('.csv') || name.endsWith('.txt')) {
    decoded = await _decodeCSVBrowser(file, mode);
  } else {
    decoded = await _decodeAudioBrowser(file);
  }
  return {
    signal:          decoded.signal,
    originalSignal:  decoded.signal.slice(),
    sampleRate:      decoded.sampleRate,
    suggestions:     [],
    suggestedWavelet: mode === 'ecg' ? 'sym4' : 'fourier',
    defaultGains:    mode === 'ecg' ? [1.0, 0.0, 0.0, 0.0] : null,
  };
}

/* ── AI ECG: always uses originalSignal, not the EQ'd output ── */
async function apiAiEcg(originalSignal, sr) {
  if (!await checkBackend()) throw new Error('Backend not available for AI analysis');
  const res  = await fetch('/api/ai/ecg', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ signal: encodeSignal(originalSignal), sampleRate: sr })
  });
  return safeJson(res);
}

/* ── Mode synthetic ──────────────────────────────── */
const MODE_COMPONENTS_JS = {
  musical: [
    {label:'Bass Guitar',freqs:[41,82,110,165],  harmonics:3},
    {label:'Drums',      freqs:[60,120,200,8000],harmonics:1},
    {label:'Piano',      freqs:[262,330,392,523],harmonics:4},
    {label:'Violin',     freqs:[659,880,1047,1319],harmonics:3},
    {label:'Vocals',     freqs:[200,250,300,350],harmonics:2},
    {label:'Hi-Hat',     freqs:[8000,10000,12000,14000],harmonics:1},
    {label:'Brass',      freqs:[116,174,233,349],harmonics:3},
    {label:'Synth',      freqs:[440,550,660,880],harmonics:2},
  ],
  animals: [
    {label:'Dog Bark',  freqs:[400,600,800,1200], harmonics:2},
    {label:'Cat Meow',  freqs:[700,900,1400,2000],harmonics:2},
    {label:'Bird Chirp',freqs:[3000,4000,5000,6000],harmonics:1},
    {label:'Frog Croak',freqs:[150,200,300,500],  harmonics:2},
    {label:'Wolf Howl', freqs:[250,350,500,700],  harmonics:3},
    {label:'Elephant',  freqs:[20,30,40,60],      harmonics:2},
  ],
  voices: [
    {label:'Male Deep',   freqs:[85,170,255,340],  harmonics:4},
    {label:'Male Mid',    freqs:[130,260,390,520],  harmonics:3},
    {label:'Female Young',freqs:[220,440,660,880],  harmonics:3},
    {label:'Female Old',  freqs:[180,360,540,720],  harmonics:3},
    {label:'Child Voice', freqs:[300,600,900,1200], harmonics:2},
    {label:'Sibilance',   freqs:[5000,6000,7000,8000],harmonics:1},
  ],
  ecg: [
    {label:'Normal Sinus Rhythm',    freqs:[1.0,1.2,1.4,1.6],harmonics:4},
    {label:'AFib (f-waves)',          freqs:[5.0,6.5,8.0,10.0],harmonics:3},
    {label:'Ventricular Tachycardia',freqs:[3.5,4.5,5.5,6.5], harmonics:3},
    {label:'Bradycardia',            freqs:[0.5,0.6,0.7,0.8], harmonics:3},
  ],
};

function _makeComponent(freqs, harmonics, sr, duration) {
  const n=Math.round(sr*duration), sig=new Float64Array(n);
  for(const f of freqs)
    for(let h=1;h<=harmonics;h++){
      const a=1/(h*freqs.length);
      for(let i=0;i<n;i++) sig[i]+=a*Math.sin(2*Math.PI*f*h*i/sr);
    }
  return sig;
}

async function apiSyntheticMode(mode, sr, duration=4) {
  if (await checkBackend()) {
    try {
      const res  = await fetch('/api/synthetic_mode', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({mode, sampleRate:sr, duration})
      });
      const data = await safeJson(res);
      return {
        signal:           decodeSignal(data.signal),
        originalSignal:   decodeSignal(data.signal),  // ← نسخة أصلية للـ AI
        sampleRate:       data.sampleRate,
        labels:           data.labels        || [],
        colors:           data.colors        || [],
        descriptions:     data.descriptions  || [],
        suggestedWavelet: data.suggestedWavelet || 'fourier',
        defaultGains:     data.defaultGains  || null,
      };
    } catch { _backendAlive = false; }
  }
  // Browser fallback
  const ecgSr = mode === 'ecg' ? 250 : sr;
  const comps  = MODE_COMPONENTS_JS[mode];
  if (!comps) return apiSynthetic(ecgSr, duration);
  const n=Math.round(ecgSr*duration), mix=new Float64Array(n);
  // ECG fallback: only Normal Sinus by default (gain=1), arrhythmias off
  for(let ci=0; ci<comps.length; ci++){
    if (mode === 'ecg' && ci !== 0) continue;   // skip arrhythmia components
    const s=_makeComponent(comps[ci].freqs, comps[ci].harmonics, ecgSr, duration);
    for(let i=0;i<n;i++) mix[i]+=s[i];
  }
  let mx=0; for(let i=0;i<n;i++) mx=Math.max(mx,Math.abs(mix[i]));
  const out=new Float32Array(n);
  if(mx>0) for(let i=0;i<n;i++) out[i]=mix[i]/mx;
  return {
    signal:           out,
    originalSignal:   out.slice(),
    sampleRate:       ecgSr,
    labels:           comps.map(c=>c.label),
    suggestedWavelet: mode === 'ecg' ? 'sym4' : 'fourier',
    defaultGains:     mode === 'ecg' ? [1.0, 0.0, 0.0, 0.0] : null,
  };
}
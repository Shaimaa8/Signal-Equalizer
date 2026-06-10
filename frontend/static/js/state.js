/* ── state.js ─ global state + mode configs ──────── */

/*
 * WAVELET RECOMMENDATIONS per mode:
 * generic → fourier : best for arbitrary stationary signals
 * musical → db4     : Daubechies-4 captures instrument transients & harmonics
 * animals → sym4    : Symlet-4 — near-symmetric, good for short animal bursts
 * voices  → db4     : Daubechies-4 tracks speech formants and pitch harmonics
 * ecg     → haar    : Haar matches sharp QRS complex edges precisely
 */
const MODE_WAVELET_DEFAULTS = {
  generic: 'fourier',
  musical: 'db4',
  animals: 'sym4',
  voices:  'db4',
  ecg:     'haar',
};

const MODE_WAVELET_REASON = {
  generic: 'Fourier FFT — best for stationary or arbitrary signals',
  musical: 'Daubechies-4 — captures instrument transients and harmonic structure',
  animals: 'Symlet-4 — near-symmetric, handles short impulsive bursts well',
  voices:  'Daubechies-4 — tracks speech formants and pitch harmonics',
  ecg:     'Haar — matches sharp QRS complex edges (piecewise-constant basis)',
};

// Each band can have MULTIPLE frequency ranges (ranges:[{lo,hi},...])
const MODES = {
  generic: {
    theme: 'generic-theme', label: 'Generic',
    sampleRate: 44100,
    bands: []
  },
  voices: {
    theme: 'voices-theme', label: 'Human Voices',
    sampleRate: 44100,
    bands: [
      { label: 'Male (Deep)',    gain: 1, ranges: [{lo:70,  hi:150}, {lo:150, hi:300}]  },
      { label: 'Male (Mid)',     gain: 1, ranges: [{lo:130, hi:260}, {lo:260, hi:520}]  },
      { label: 'Female (Young)', gain: 1, ranges: [{lo:220, hi:440}, {lo:440, hi:880}]  },
      { label: 'Female (Old)',   gain: 1, ranges: [{lo:180, hi:360}, {lo:360, hi:720}]  },
      { label: 'Child Voice',    gain: 1, ranges: [{lo:300, hi:600}, {lo:1200,hi:3000}] },
      { label: 'Sibilance',      gain: 1, ranges: [{lo:4500,hi:8500}]                   },
    ]
  },

  musical: {
    theme: 'musical-theme', label: 'Musical Instruments',
    sampleRate: 44100,
    bands: [
      { label: 'Bass Guitar', gain: 1, ranges: [{lo:30,   hi:120}]  },
      { label: 'Drums',       gain: 1, ranges: [{lo:120,  hi:300}]  },
      { label: 'Piano',       gain: 1, ranges: [{lo:300,  hi:800}]  },
      { label: 'Violin',      gain: 1, ranges: [{lo:800,  hi:3000}] },
      { label: 'Vocals',      gain: 1, ranges: [{lo:3000, hi:6000}] },
      { label: 'Hi-Hat',      gain: 1, ranges: [{lo:6000, hi:15000}]},
    ]
  },

  animals: {
    theme: 'animals-theme', label: 'Animal Sounds',
    sampleRate: 44100,
    bands: [
      { label: 'Elephant',   gain: 1, ranges: [{lo:10,   hi:100}]  },
      { label: 'Sheep Baa',  gain: 1, ranges: [{lo:200,  hi:900}]  },
      { label: 'Cow Moo',    gain: 1, ranges: [{lo:80,   hi:400}]  },
      { label: 'Frog Croak', gain: 1, ranges: [{lo:100,  hi:400}]  },
      { label: 'Dog Bark',   gain: 1, ranges: [{lo:400,  hi:1200}] },
      { label: 'Cat Meow',   gain: 1, ranges: [{lo:1200, hi:3000}] },
      { label: 'Wolf Howl',  gain: 1, ranges: [{lo:3000, hi:5000}] },
      { label: 'Bird Chirp', gain: 1, ranges: [{lo:5000, hi:12000}]},
    ]
  },

  ecg: {
    theme: 'ecg-theme', label: 'ECG Abnormalities',
    sampleRate: 250,
  bands: [
    { label: 'Normal Sinus Rhythm',     gain: 1, ranges: [{lo:0.8, hi:2.5}] },
    { label: 'AFib (f-waves)',           gain: 1, ranges: [{lo:3.0, hi:12.0}] },
    { label: 'Ventricular Tachycardia', gain: 1, ranges: [{lo:3.0, hi:7.0}] },
    { label: 'Bradycardia',             gain: 1, ranges: [{lo:0.3, hi:1.5}] }
    ]

}
};

const S = {
  mode:          'generic',
  inputSignal:   null,
  outputSignal:  null,
  sampleRate:    44100,
  wavelet:       'fourier',
  audiogram:     false,
  genericBands:  [],
  zoom:          1,
  panOffset:     0,
  playPos:       0,
  isPlaying:     false,
  speed:         1,
  audioCtx:      null,
  audioSrc:      null,
  animId:        null,
  spectrogramOn: true,
};

function activeBands() {
  return S.mode === 'generic' ? S.genericBands : MODES[S.mode].bands;
}


/* ── Loading overlay ─────────────────────────────── */
function showLoading() {
  document.getElementById('loadingOverlay').classList.add('visible');
}
function hideLoading() {
  document.getElementById('loadingOverlay').classList.remove('visible');
}

/* ── Status pills ────────────────────────────────── */
function updateStatus() {
  const dur = S.inputSignal ? (S.inputSignal.length / S.sampleRate).toFixed(2) : '—';
  const n   = S.inputSignal ? S.inputSignal.length.toLocaleString() : '—';
  document.getElementById('sPillSR').textContent   = `SR: ${S.sampleRate}`;
  document.getElementById('sPillDur').textContent  = `DUR: ${dur}s`;
  document.getElementById('sPillN').textContent    = `N: ${n}`;
  document.getElementById('sPillMode').textContent = MODES[S.mode]?.label || S.mode;
  document.getElementById('sPillWav').textContent  = S.wavelet.toUpperCase();
}
"""
train_ecg.py  —  Run ONCE to produce ecg_model.pkl
══════════════════════════════════════════════════════
Usage:
    python train_ecg.py

What it does:
  1. Downloads MIT-BIH Arrhythmia Database from PhysioNet (free, ~100 MB)
  2. Extracts HRV + morphology features from every beat
  3. Trains a Random Forest classifier  (Normal / AFib / VTach / Bradycardia)
  4. Saves ecg_model.pkl  →  loaded by ai_models.py at runtime

  If wfdb / internet is unavailable, falls back to synthetic ECG generation.

Requirements:
    pip install wfdb biosppy scikit-learn joblib numpy
"""



import numpy as np
try:
    import wfdb
    WFDB_AVAILABLE = True
except ImportError:
    WFDB_AVAILABLE = False
    print('[WARNING] wfdb not installed. Will use synthetic ECG fallback.')

try:
    import biosppy.signals.ecg as bsp_ecg
    BIOSPPY_AVAILABLE = True
except ImportError:
    BIOSPPY_AVAILABLE = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib, os

# ── MIT-BIH record lists per arrhythmia class ─────────────────────────────
# Records chosen so each class has clear dominant rhythm
RECORD_MAP = {
    'Normal Rhythm': ['100', '101', '103', '105', '106', '108',
                      '112', '113', '115', '116', '117', '121'],
    'AFib':          ['201', '202', '203', '205', '210', '219',
                      '221', '232'],
    'VTach':         ['200', '207', '208', '209', '214', '215',
                      '217', '220'],
    'Bradycardia':   ['118', '119', '122', '123', '124'],
}

SAVE_PATH  = os.path.join(os.path.dirname(__file__), 'ecg_model.pkl')
DB_PATH    = os.path.join(os.path.dirname(__file__), 'mit-bih-data')
PHYSIONET  = 'mitdb'
SR         = 360   # MIT-BIH sample rate

os.makedirs(DB_PATH, exist_ok=True)

# ── Feature extraction (same function used in ai_models.py) ───────────────

def _find_rpeaks_scipy(signal, sr):
    from scipy.signal import find_peaks, butter, filtfilt
    nyq  = sr / 2.0
    low, high = 5.0 / nyq, min(15.0 / nyq, 0.99)
    b, a = butter(2, [low, high], btype='band')
    filtered = filtfilt(b, a, signal.astype(float))
    squared  = filtered ** 2
    min_dist = int(sr * 0.3)
    threshold = 0.3 * np.max(squared)
    rpeaks, _ = find_peaks(squared, distance=min_dist, height=threshold)
    return rpeaks


def extract_features(signal, sr):
    try:
        try:
            out    = bsp_ecg.ecg(signal=signal.astype(float), sampling_rate=sr, show=False)
            rpeaks = out['rpeaks']
        except Exception:
            rpeaks = _find_rpeaks_scipy(signal, sr)
        rr     = np.diff(rpeaks) / sr * 1000   # ms

        if len(rr) < 4:
            return None

        # Time-domain HRV features
        mean_rr  = np.mean(rr)
        sdnn     = np.std(rr)
        rmssd    = np.sqrt(np.mean(np.diff(rr)**2))
        bpm      = len(rpeaks) / (len(signal) / sr) * 60
        rr_range = np.max(rr) - np.min(rr)
        pnn50    = np.sum(np.abs(np.diff(rr)) > 50) / max(len(rr)-1, 1)
        cv       = sdnn / (mean_rr + 1e-9)          # coefficient of variation

        # Spectral HRV (LF/HF ratio proxy via FFT of RR series)
        rr_interp = np.interp(
            np.linspace(0, len(rr), 256),
            np.arange(len(rr)), rr
        )
        rr_fft  = np.abs(np.fft.rfft(rr_interp - rr_interp.mean()))
        freqs   = np.fft.rfftfreq(256, d=1.0/4.0)   # 4 Hz resample
        lf_mask = (freqs >= 0.04) & (freqs < 0.15)
        hf_mask = (freqs >= 0.15) & (freqs < 0.40)
        lf_pow  = np.sum(rr_fft[lf_mask]**2) + 1e-9
        hf_pow  = np.sum(rr_fft[hf_mask]**2) + 1e-9
        lf_hf   = lf_pow / hf_pow

        return np.array([mean_rr, sdnn, rmssd, bpm, rr_range,
                         pnn50, cv, lf_hf, lf_pow, hf_pow], dtype=np.float32)
    except Exception:
        return None


# ── Download + process (or synthetic fallback) ────────────────────────────

X, y = [], []
label_map = {name: i for i, name in enumerate(RECORD_MAP)}

def _synthetic_ecg_segment(label_name, sr=360, duration=10):
    """Generate a synthetic ECG-like signal for a given arrhythmia class."""
    n = sr * duration
    t = np.linspace(0, duration, n)
    if label_name == 'Normal Rhythm':
        bpm = 75; noise = 0.03
    elif label_name == 'AFib':
        bpm = 110 + 30 * np.random.randn(); noise = 0.12
    elif label_name == 'VTach':
        bpm = 160; noise = 0.05
    else:  # Bradycardia
        bpm = 45; noise = 0.03

    period = 60.0 / abs(bpm)
    sig = np.zeros(n, dtype=np.float32)
    t_beat = 0.0
    while t_beat < duration:
        idx = int(t_beat * sr)
        if idx < n:
            # QRS complex
            for di in range(-int(0.02*sr), int(0.06*sr)):
                ii = idx + di
                if 0 <= ii < n:
                    sig[ii] += np.exp(-0.5*(di/(0.01*sr))**2)
        # P wave
        p_idx = int((t_beat - 0.15) * sr)
        for di in range(-int(0.04*sr), int(0.04*sr)):
            ii = p_idx + di
            if 0 <= ii < n:
                sig[ii] += 0.2 * np.exp(-0.5*(di/(0.02*sr))**2)
        t_beat += period + (noise * np.random.randn() * period if label_name == 'AFib' else 0)

    sig += noise * np.random.randn(n).astype(np.float32)
    return sig, sr

if WFDB_AVAILABLE:
    print('Downloading MIT-BIH records from PhysioNet…')
    for label, records in RECORD_MAP.items():
        for rec_id in records:
            try:
                rec_path = os.path.join(DB_PATH, rec_id)
                if not os.path.exists(rec_path + '.hea'):
                    wfdb.dl_database(PHYSIONET, dl_dir=DB_PATH,
                                     records=[rec_id], annotators=['atr'])
                record    = wfdb.rdrecord(rec_path)
                signal    = record.p_signal[:, 0].astype(np.float32)
                signal_sr = record.fs
                win = signal_sr * 10
                for start in range(0, len(signal) - win, win // 2):
                    seg  = signal[start: start + win]
                    feat = extract_features(seg, signal_sr)
                    if feat is not None:
                        X.append(feat); y.append(label_map[label])
                print(f'  [{label}] record {rec_id}: {len(X)} samples so far')
            except Exception as e:
                print(f'  SKIP {rec_id}: {e}')
else:
    print('[FALLBACK] Generating synthetic ECG training data (wfdb not available)…')
    for label in RECORD_MAP:
        for _ in range(60):   # 60 synthetic windows per class
            sig, sig_sr = _synthetic_ecg_segment(label)
            feat = extract_features(sig, sig_sr)
            if feat is not None:
                X.append(feat); y.append(label_map[label])
        print(f'  [synthetic] {label}: {len(X)} samples so far')

X = np.array(X)
y = np.array(y)
print(f'\nTotal samples: {len(X)}  |  Classes: {np.unique(y, return_counts=True)}')

# ── Train ─────────────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
clf.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────

label_names = list(RECORD_MAP.keys())
y_pred = clf.predict(X_test)
print('\n── Test set performance ──────────────────────────')
print(classification_report(y_test, y_pred, target_names=label_names))

# ── Save ──────────────────────────────────────────────────────────────────

joblib.dump({
    'model':       clf,
    'label_names': label_names,
    'feature_names': ['mean_rr','sdnn','rmssd','bpm','rr_range',
                      'pnn50','cv','lf_hf','lf_pow','hf_pow'],
    'sr':          SR,
}, SAVE_PATH)

print(f'\nModel saved → {SAVE_PATH}')
print('Now restart app.py — ai_models.py will load this file automatically.')
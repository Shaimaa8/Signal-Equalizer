"""
ai_models.py  —  Pretrained AI models for all modes
INSTALL:  pip install openunmix torch torchaudio librosa soundfile pyloudnorm
          pip install scikit-learn joblib   # ECG
          pip install tensorflow tensorflow-hub  # Animals YAMNet (optional)
"""

from flask import request, jsonify
import numpy as np
import base64, os, warnings, threading
from scipy.signal import butter, filtfilt
warnings.filterwarnings('ignore')

# ── Shared helpers ─────────────────────────────────────────────────────────

def _decode(data):
    raw = base64.b64decode(data['signal'])
    return np.frombuffer(raw, dtype=np.float32).copy(), int(data.get('sampleRate', 44100))

def _encode(signal):
    return base64.b64encode(signal.astype(np.float32).tobytes()).decode()

def _snr_db(original, processed):
    n     = min(len(original), len(processed))
    s_pow = float(np.mean(original[:n] ** 2)) + 1e-12
    n_pow = float(np.mean((processed[:n] - original[:n]) ** 2)) + 1e-12
    result = 10 * np.log10(s_pow / n_pow)
    return round(float(result) if np.isfinite(result) else 0.0, 2)

def _spectral_distance(sig_a, sig_b, sr):
    n  = min(len(sig_a), len(sig_b), 8192)
    Sa = np.abs(np.fft.rfft(sig_a[:n]))
    Sb = np.abs(np.fft.rfft(sig_b[:n]))
    mx = max(Sa.max(), Sb.max(), 1e-9)
    return round(float(np.mean(np.abs(Sa/mx - Sb/mx))), 4)

def _band_energy(mags, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs <= hi)
    return float(np.mean(mags[mask])) if np.any(mask) else 0.0

def _get_spectrum(signal, sr):
    n = min(len(signal), 8192)
    mags  = np.abs(np.fft.rfft(signal[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0/sr)
    return mags, freqs

def _resample(signal, sr, target_sr):
    if sr == target_sr:
        return signal
    try:
        import librosa
        return librosa.resample(signal, orig_sr=sr, target_sr=target_sr)
    except Exception:
        factor  = target_sr / sr
        new_len = int(len(signal) * factor)
        return np.interp(np.linspace(0, len(signal)-1, new_len),
                         np.arange(len(signal)), signal).astype(np.float32)


# ── Bandpass separation helper ─────────────────────────────────────────────
def _bandpass_stem(signal, sr, lo, hi):
    """Extract a frequency band from signal using butterworth bandpass filter."""
    nyq = sr / 2.0
    lo_norm = max(lo / nyq, 0.001)
    hi_norm = min(hi / nyq, 0.999)
    if lo_norm >= hi_norm:
        return np.zeros_like(signal)
    try:
        b, a = butter(4, [lo_norm, hi_norm], btype='band')
        filtered = filtfilt(b, a, signal.astype(np.float64))
        result = filtered.astype(np.float32)
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        return result
    except Exception:
        return np.zeros_like(signal)

def _normalize_stem(sig):
    mx = np.abs(sig).max()
    return sig / mx if mx > 0 else sig


# ── NMF Source Separation ─────────────────────────────────────────────────
def _nmf_separate(signal, sr, n_sources=2):
    """
    فصل حقيقي للمصادر: NMF + KMeans clustering + Wiener mask + WOLA صح.
    بيرجع dict بـ {Speaker A: array, Speaker B: array, ...} وفلاج نجاح.
    """
    try:
        from sklearn.decomposition import NMF
        from sklearn.cluster import KMeans

        # n_fft صغير للكلام + 75% overlap للـ WOLA المثالي
        n_fft = 512
        hop   = n_fft // 4

        # padding عشان نغطي كل الصوت
        pad_len  = (n_fft - (len(signal) % n_fft)) % n_fft
        sig_pad  = np.pad(signal.astype(np.float64), (0, pad_len + n_fft))
        n_frames = 1 + (len(sig_pad) - n_fft) // hop

        # sqrt-hann window — ضروري للـ WOLA الصح (مش مكتوم)
        win      = np.sqrt(np.hanning(n_fft))
        freq_bins = n_fft // 2 + 1

        # STFT
        S = np.zeros((freq_bins, n_frames), dtype=np.float64)
        P = np.zeros((freq_bins, n_frames), dtype=np.float64)
        for i in range(n_frames):
            frame      = sig_pad[i*hop : i*hop+n_fft] * win
            spec       = np.fft.rfft(frame, n=n_fft)
            S[:, i]    = np.abs(spec)
            P[:, i]    = np.angle(spec)
        S = np.maximum(S, 1e-9)

        # NMF بـ n_comp أكبر من n_sources
        n_comp = max(n_sources * 6, 12)
        model  = NMF(n_components=n_comp, max_iter=500,
                     random_state=0, init='nndsvda', tol=1e-4)
        W = model.fit_transform(S)   # (freq_bins, n_comp)
        H = model.components_        # (n_comp, time_frames)

        # KMeans على الـ activation patterns — بيلاقي مين اتكلم امتى
        H_norm    = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-9)
        km        = KMeans(n_clusters=n_sources, random_state=0, n_init=10)
        labels_km = km.fit_predict(H_norm)   # (n_comp,)

        # بناء spectrogram لكل مصدر
        S_sources = []
        for src in range(n_sources):
            idx = np.where(labels_km == src)[0]
            S_sources.append((W[:, idx] @ H[idx, :]) if len(idx) > 0
                             else np.full_like(S, 1e-9))
        S_total = np.sum(S_sources, axis=0) + 1e-9

        stems_raw    = {}
        labels_out   = [f'Speaker {chr(65+i)}' for i in range(n_sources)]
        out_len      = len(signal)

        for src, name in enumerate(labels_out):
            # Wiener mask (squared) — أنظف من mask بسيط
            mask     = (S_sources[src] ** 2) / (S_total ** 2 + 1e-9)
            S_masked = mask * S

            # ISTFT مع WOLA normalization الصحيح
            out     = np.zeros(len(sig_pad), dtype=np.float64)
            win_sum = np.zeros(len(sig_pad), dtype=np.float64)
            for i in range(n_frames):
                frame_td              = np.fft.irfft(
                    S_masked[:, i] * np.exp(1j * P[:, i]), n=n_fft).real
                out[i*hop:i*hop+n_fft]     += frame_td * win
                win_sum[i*hop:i*hop+n_fft] += win ** 2   # sum of squares للـ WOLA

            out = (out / np.maximum(win_sum, 1e-9))[:out_len].astype(np.float32)
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            mx  = np.abs(out).max()
            stems_raw[name] = out / mx if mx > 0 else out

        return stems_raw, True

    except ImportError:
        return {}, False
    except Exception as e:
        print(f'[NMF] Error: {e}')
        import traceback; traceback.print_exc()
        return {}, False


# ── F0-Guided Speaker Separation (YIN + Harmonic Masking) ───────────────
def _classify_voice_type(hz):
    if hz <= 0:   return 'Unknown'
    if hz < 100:  return 'Male Deep'
    if hz < 155:  return 'Male Mid'
    if hz < 210:  return 'Male'
    if hz < 255:  return 'Female'
    if hz < 330:  return 'Female Young'
    return 'Child Voice'

def _yin_f0(signal, sr, fmin=60, fmax=500, threshold=0.12):
    """YIN pitch detection — أدق من autocorrelation للأصوات الحقيقية."""
    hop = max(1, int(sr * 0.010))   # 10ms hop
    win = max(2, int(sr * 0.025))   # 25ms window
    results = []
    for s in range(0, len(signal) - win, hop):
        frame = signal[s:s+win].astype(np.float64)
        frame -= frame.mean()
        if np.abs(frame).max() < 1e-4:
            results.append(0.0); continue
        W = len(frame) // 2
        d = np.array([np.sum((frame[:W] - frame[t:t+W])**2) for t in range(W)])
        cmnd = np.zeros(W); cmnd[0] = 1.0; rs = 0.0
        for t in range(1, W):
            rs += d[t]; cmnd[t] = d[t]*t/rs if rs > 0 else 1.0
        t_lo = max(1, int(sr/fmax)); t_hi = min(W-1, int(sr/fmin))
        f0 = 0.0
        for t in range(t_lo, t_hi):
            if cmnd[t] < threshold:
                if 0 < t < W-1:
                    a, b, c = cmnd[t-1], cmnd[t], cmnd[t+1]
                    tr = t + (c-a)/(2*(2*b-a-c)) if (2*b-a-c) != 0 else t
                else:
                    tr = float(t)
                f0 = sr/tr if tr > 0 else 0.0; break
        results.append(f0)
    return np.array(results, dtype=np.float32), hop

def _f0_separate(signal, sr):
    """
    يفصل المتحدثين باستخدام:
    1. YIN pitch detection (أدق للأصوات الحقيقية)
    2. KMeans لاكتشاف عدد المتحدثين تلقائياً (2-5)
    3. Harmonic Masking في الـ STFT domain
       (كل متحدث بياخد الـ harmonics بتاعته بس)
    بيشتغل على الأصوات الحقيقية المتداخلة.
    """
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score as sil_score

        # ── 1. YIN F0 ─────────────────────────────────────────────────
        f0_arr, f0_hop = _yin_f0(signal, sr)
        voiced_mask = (f0_arr > 60) & (f0_arr < 500)
        voiced_f0   = f0_arr[voiced_mask]

        if len(voiced_f0) < 10:
            return {}, False, {}

        # ── 2. KMeans على F0 → عدد المتحدثين ─────────────────────────
        X = voiced_f0.reshape(-1, 1)
        best_k=2; best_score=-1; best_km=None
        MIN_FRAC = 0.08

        for k in range(2, min(6, len(X)//5+1)):
            km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(X)
            counts = np.bincount(km.labels_)
            if np.any(counts < len(X)*MIN_FRAC): continue
            score = float(sil_score(X, km.labels_))
            if score > best_score:
                best_score, best_k, best_km = score, k, km

        if best_km is None:
            best_km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X)
            best_k  = 2

        centers = sorted(best_km.cluster_centers_.flatten())
        print(f'[F0-Sep] k={best_k}, score={best_score:.3f}, '
              f'centers={[f"{c:.0f}Hz" for c in centers]}')

        # ── 3. Time-domain separation + concatenation ─────────────────
        # لكل sample: بيروح للمتحدث اللي بيتكلم في تلك اللحظة
        # ثم نعمل concatenate للـ segments بدون zeros

        # per-sample label
        sample_labels = np.full(len(signal), -1, dtype=np.int8)
        for smp in range(len(signal)):
            fi  = min(int(smp / f0_hop), len(f0_arr)-1)
            lbl = int(f0_arr[fi] > 60 and f0_arr[fi] < 500 and
                      np.argmin([abs(f0_arr[fi]-c) for c in centers]))
            if f0_arr[fi] > 60 and f0_arr[fi] < 500:
                sample_labels[smp] = int(np.argmin([abs(f0_arr[fi]-c) for c in centers]))

        # smoothing: majority vote 200ms
        sw = max(1, int(sr * 0.2)); half = sw // 2
        smooth = sample_labels.copy()
        for i in range(0, len(sample_labels)-sw, half):
            seg = sample_labels[i:i+sw]; v = seg[seg>=0]
            if len(v) > len(seg)*0.3:
                smooth[i:i+sw] = int(np.round(np.mean(v)))

        stems = {}
        durs  = {}

        for src_i, f0_c in enumerate(centers):
            # استخراج الـ segments الخاصة بهذا المتحدث
            segs = []
            in_s = False; seg_start = 0
            for smp in range(len(signal)):
                lbl = int(smooth[smp])
                if lbl == src_i and not in_s:
                    in_s = True; seg_start = smp
                elif lbl != src_i and in_s:
                    in_s = False
                    seg = signal[seg_start:smp]
                    if len(seg) > int(sr * 0.02):   # > 20ms
                        segs.append(seg)
            if in_s:
                seg = signal[seg_start:]
                if len(seg) > int(sr * 0.02):
                    segs.append(seg)

            if segs:
                # 50ms silence بين الـ segments
                sil = np.zeros(int(sr * 0.05), dtype=np.float32)
                parts = []
                for s in segs: parts.append(s); parts.append(sil)
                concat = np.concatenate(parts[:-1])
            else:
                concat = np.zeros(int(sr * 0.1), dtype=np.float32)

            mx  = np.abs(concat).max()
            out = (concat / mx).astype(np.float32) if mx > 0 else concat

            vtype  = _classify_voice_type(float(f0_c))
            name   = vtype
            suffix = 2
            while name in stems:
                name = f'{vtype} {suffix}'; suffix += 1

            stems[name] = out
            durs[name]  = float(len(concat)) / sr

        return stems, True, durs

    except Exception as e:
        print(f'[F0-Sep] Error: {e}')
        import traceback; traceback.print_exc()
        return {}, False, {}

# ═══════════════════════════════════════════════════════════════════════
# 1. ANIMALS  —  YAMNet (Google TF Hub) + bandpass separation
# ═══════════════════════════════════════════════════════════════════════
YAMNET_CACHE = os.path.join(os.path.dirname(__file__), 'yamnet_cache')
os.makedirs(YAMNET_CACHE, exist_ok=True)

YAMNET_ANIMAL_MAP = {
    'Dog':      [74, 75, 76, 77],
    'Cat':      [78, 79, 80, 81],
    'Bird':     [105,106,107,108,109,110],
    'Frog':     [134],
    'Wolf':     [76],
    'Elephant': [127],
    'Lion':     [128],
}
_yamnet_model = None

# Animal frequency bands for separation
_ANIMAL_BANDS = {
    'Elephant':   (10,   100),
    'Frog':       (100,  400),
    'Dog':        (400,  1200),
    'Wolf':       (220,  780),
    'Cat':        (650,  2100),
    'Bird':       (2800, 8000),
    'Lion':       (40,   250),
    'Sheep':      (200,  900),
}

_ANIMAL_TEMPLATES = [
    ('Dog',      [(350,700,1.0),(700,1300,0.8),(80,350,0.3)]),
    ('Cat',      [(650,1200,1.0),(1200,2100,0.8),(350,650,0.2)]),
    ('Bird',     [(2800,5000,1.0),(5000,8000,0.8),(1000,2800,0.3)]),
    ('Frog',     [(120,300,1.0),(300,550,0.9),(50,120,0.3)]),
    ('Wolf',     [(220,500,1.0),(500,780,0.7),(100,220,0.4)]),
    ('Elephant', [(10,60,1.0),(60,120,0.6),(120,200,0.2)]),
    ('Lion',     [(40,120,1.0),(120,250,0.8),(20,40,0.4)]),
]

def _load_yamnet():
    global _yamnet_model
    if _yamnet_model is not None:
        return _yamnet_model
    import tensorflow_hub as hub
    os.environ['TFHUB_CACHE_DIR'] = YAMNET_CACHE
    print('[YAMNet] Loading…')
    _yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')
    return _yamnet_model

def _run_yamnet(signal, sr):
    model = _load_yamnet()
    import tensorflow as tf
    y16 = _resample(signal, sr, 16000).astype(np.float32)
    scores, _, _ = model(y16)
    ms = tf.reduce_mean(scores, axis=0).numpy()
    cat = {c: float(np.max([ms[i] for i in idx if i < len(ms)]))
           for c, idx in YAMNET_ANIMAL_MAP.items()}
    mx = max(cat.values()) or 1.0
    return {k: round(v/mx, 3) for k,v in sorted(cat.items(), key=lambda x:-x[1])}

def _animals_spectral_scores(signal, sr):
    mags, freqs = _get_spectrum(signal, sr)
    total_e = float(np.mean(mags)) + 1e-12
    scores  = {n: float(sum((_band_energy(mags,freqs,lo,hi)/total_e)*w for lo,hi,w in b))
               for n,b in _ANIMAL_TEMPLATES}
    mx = max(scores.values()) or 1.0
    return {k: round(v/mx,3) for k,v in sorted(scores.items(), key=lambda x:-x[1])}

def route_animals_ai(app):
    @app.route('/api/ai/animals', methods=['POST'])
    def ai_animals():
        try:
            data = request.get_json()
            signal, sr = _decode(data)

            # Detection scores
            try:
                scores     = _run_yamnet(signal, sr)
                model_name = 'YAMNet (Google, 521 classes, pretrained on AudioSet)'
            except (ImportError, Exception):
                scores     = _animals_spectral_scores(signal, sr)
                model_name = 'Spectral template matching (install tensorflow for YAMNet)'

            top = max(scores, key=scores.get)

            # Bandpass separation — one stem per animal band
            stems = {}
            for animal, (lo, hi) in _ANIMAL_BANDS.items():
                stem = _bandpass_stem(signal, sr, lo, hi)
                norm = _normalize_stem(stem)
                n    = min(len(signal), len(norm))
                stems[animal] = {
                    'signal':          _encode(norm),
                    'length':          len(norm),
                    'snr_vs_original': _snr_db(signal[:n], norm[:n]),
                    'spectral_dist':   _spectral_distance(signal[:n], norm[:n], sr),
                    'score':           scores.get(animal, 0.0),
                }

            return jsonify({
                'mode':         'animals',
                'model':        model_name,
                'scores':       scores,
                'stems':        stems,
                'top_detected': top,
                'confidence':   scores[top],
            })
        except Exception as e:
            import traceback
            return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


# ═══════════════════════════════════════════════════════════════════════
# 2. ECG  —  Random Forest on MIT-BIH PhysioNet (ecg_model.pkl)
# ═══════════════════════════════════════════════════════════════════════
ECG_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ecg_model.pkl')
_ecg_bundle = None

def _load_ecg_model():
    global _ecg_bundle
    if _ecg_bundle is not None: return _ecg_bundle
    import joblib
    if not os.path.exists(ECG_MODEL_PATH):
        raise FileNotFoundError('ecg_model.pkl not found. Run: python train_ecg.py')
    _ecg_bundle = joblib.load(ECG_MODEL_PATH)
    return _ecg_bundle

def _find_rpeaks_scipy(signal, sr):
    from scipy.signal import find_peaks
    nyq = sr/2.0
    b,a = butter(2, [5.0/nyq, min(15.0/nyq,0.99)], btype='band')
    sq  = filtfilt(b,a,signal.astype(float))**2
    rpeaks,_ = find_peaks(sq, distance=int(sr*0.3), height=0.3*np.max(sq))
    return rpeaks

def _extract_ecg_features(signal, sr):
    try:
        import biosppy.signals.ecg as bsp
        rpeaks = bsp.ecg(signal=signal.astype(float), sampling_rate=sr, show=False)['rpeaks']
    except Exception:
        rpeaks = _find_rpeaks_scipy(signal, sr)
    rr = np.diff(rpeaks)/sr*1000
    if len(rr) < 4: return None, None
    mean_rr = float(np.mean(rr)); sdnn = float(np.std(rr))
    rmssd   = float(np.sqrt(np.mean(np.diff(rr)**2)))
    bpm     = float(len(rpeaks)/(len(signal)/sr)*60)
    pnn50   = float(np.sum(np.abs(np.diff(rr))>50)/max(len(rr)-1,1))
    rr_i = np.interp(np.linspace(0,len(rr),256), np.arange(len(rr)), rr)
    rr_f = np.abs(np.fft.rfft(rr_i - rr_i.mean()))
    fq   = np.fft.rfftfreq(256, d=1.0/4.0)
    lf   = np.sum(rr_f[(fq>=0.04)&(fq<0.15)]**2)+1e-9
    hf   = np.sum(rr_f[(fq>=0.15)&(fq<0.40)]**2)+1e-9
    feat = np.array([mean_rr,sdnn,rmssd,bpm,float(np.max(rr)-np.min(rr)),
                     pnn50,sdnn/(mean_rr+1e-9),lf/hf,float(lf),float(hf)],
                    dtype=np.float32).reshape(1,-1)
    return feat, rpeaks

def _ecg_rule_classify(features):
    _,sdnn,_,bpm,_,pnn50,*_ = features[0]
    LABELS = ['Normal Rhythm','AFib','VTach','Bradycardia']
    if   bpm < 60:                   pred,p = 'Bradycardia',  [0.05,0.05,0.05,0.85]
    elif bpm>150 and sdnn<20:        pred,p = 'VTach',        [0.05,0.05,0.85,0.05]
    elif pnn50>0.15 and sdnn>50:     pred,p = 'AFib',         [0.05,0.80,0.10,0.05]
    else:                            pred,p = 'Normal Rhythm', [0.80,0.07,0.07,0.06]
    return pred, {l:round(v,3) for l,v in zip(LABELS,p)}

def route_ecg_ai(app):
    @app.route('/api/ai/ecg', methods=['POST'])
    def ai_ecg():
        try:
            data = request.get_json(); signal,sr = _decode(data)
# ← أضف السطرين دول
            mx = np.abs(signal).max()
            if mx > 0:
                    signal = signal / mx
            try:
                bundle       = _load_ecg_model()
                feat, rpeaks = _extract_ecg_features(signal, sr)
                if feat is None: return jsonify({'error':'Could not detect R-peaks.'}),400
                pred   = bundle['model'].predict(feat)[0]
                proba  = bundle['model'].predict_proba(feat)[0]
                labels = bundle['label_names']
                mname  = 'Random Forest on MIT-BIH PhysioNet (pretrained)'
            except FileNotFoundError as e:
                feat, rpeaks = _extract_ecg_features(signal, sr)
                if feat is None: return jsonify({'error':'Could not detect R-peaks.'}),400
                pred, pd2 = _ecg_rule_classify(feat)
                labels = list(pd2.keys()); proba = np.array(list(pd2.values()))
                mname  = f'Rule-based fallback ({e})'
            proba_dict = {l:round(float(p),3) for l,p in zip(labels,proba)}
            return jsonify({'mode':'ecg','model':mname,'prediction':str(pred),
                            'confidence':round(float(np.max(proba)),3),
                            'probabilities':proba_dict,'bpm':round(float(feat[0][3]),1),
                            'sdnn_ms':round(float(feat[0][1]),1),
                            'r_peaks':rpeaks.tolist()[:100] if rpeaks is not None else []})
        except Exception as e:
            import traceback
            return jsonify({'error':str(e),'traceback':traceback.format_exc()}),500


# ═══════════════════════════════════════════════════════════════════════
# 3. MUSICAL  —  Open-Unmix UMX-HQ (Bi-LSTM, MUSDB18-HQ)
# ═══════════════════════════════════════════════════════════════════════
_umx_separator = None
_umx_lock      = threading.Lock()

def _load_umx():
    global _umx_separator
    if _umx_separator is not None:
        return _umx_separator
    with _umx_lock:
        if _umx_separator is not None:
            return _umx_separator
        import openunmix  # noqa
        print('[UMX] Open-Unmix package found.')
        _umx_separator = True
    return _umx_separator

def _run_umx(signal, sr):
    import torch
    from openunmix.predict import separate
    TARGET_SR = 44100
    y = _resample(signal, sr, TARGET_SR)
    y = y[:TARGET_SR * 60]
    audio_tensor = (torch.tensor(y, dtype=torch.float32)
                    .unsqueeze(0).unsqueeze(0)
                    .expand(-1, 2, -1))
    estimates = separate(
        audio=audio_tensor, rate=TARGET_SR,
        model_str_or_path='umxhq',
        targets=['vocals', 'drums', 'bass', 'other'],
        device='cpu', residual=False, niter=0,
    )
    stems = {}
    for name, tensor in estimates.items():
        mono = tensor[0].mean(dim=0).cpu().numpy().astype(np.float32)
        mx   = np.abs(mono).max()
        stems[name] = mono / mx if mx > 0 else mono
    return stems, TARGET_SR

_INSTRUMENT_TEMPLATES = [
    ('Bass Guitar', [(30,100,1.0),(100,180,0.8)]),
    ('Drums',       [(50,120,0.7),(120,220,0.8),(7000,9000,0.5)]),
    ('Piano',       [(240,400,1.0),(400,560,0.8),(560,900,0.4)]),
    ('Violin',      [(620,1000,1.0),(1000,1400,0.9),(1400,2000,0.4)]),
    ('Vocals',      [(180,380,1.0),(380,600,0.6)]),
    ('Hi-Hat',      [(7500,12000,1.0),(12000,16000,0.7)]),
    ('Brass',       [(100,250,1.0),(250,380,0.7)]),
    ('Synth',       [(400,700,1.0),(700,920,0.8)]),
]

def _musical_spectral_fallback(signal, sr):
    mags, freqs = _get_spectrum(signal, sr)
    total_e = float(np.mean(mags)) + 1e-12
    scores  = {n: float(sum((_band_energy(mags,freqs,lo,hi)/total_e)*w for lo,hi,w in b))
               for n,b in _INSTRUMENT_TEMPLATES}
    mx = max(scores.values()) or 1.0
    return {k: round(v/mx,3) for k,v in scores.items()}

def route_musical_ai(app):
    @app.route('/api/ai/musical', methods=['POST'])
    def ai_musical():
        try:
            data = request.get_json(); signal, sr = _decode(data)
            try:
                raw_stems, out_sr = _run_umx(signal, sr)
                y_ref = _resample(signal, sr, out_sr)[:out_sr * 60]
                stems = {}
                for name, s in raw_stems.items():
                    n = min(len(y_ref), len(s))
                    stems[name] = {
                        'signal':          _encode(s),
                        'length':          len(s),
                        'snr_vs_original': _snr_db(y_ref[:n], s[:n]),
                        'spectral_dist':   _spectral_distance(y_ref[:n], s[:n], out_sr),
                    }
                return jsonify({
                    'mode':'musical', 'method':'open-unmix',
                    'model':'Open-Unmix UMX-HQ — Bi-LSTM pretrained on MUSDB18-HQ (4 stems)',
                    'stems':stems, 'labels':list(stems.keys()),
                })
            except ImportError:
                scores = _musical_spectral_fallback(signal, sr)
                return jsonify({
                    'mode':'musical', 'method':'spectral',
                    'model':'Spectral detection — run: pip install openunmix torch torchaudio',
                    'scores': dict(sorted(scores.items(), key=lambda x:-x[1])),
                })
            except Exception as umx_err:
                import traceback
                scores = _musical_spectral_fallback(signal, sr)
                return jsonify({
                    'mode':'musical', 'method':'spectral',
                    'model': f'Spectral fallback (UMX error: {umx_err})',
                    'scores': dict(sorted(scores.items(), key=lambda x:-x[1])),
                    'umx_error': traceback.format_exc(),
                })
        except Exception as e:
            import traceback
            return jsonify({'error':str(e), 'traceback':traceback.format_exc()}), 500


# ═══════════════════════════════════════════════════════════════════════
# 4. VOICES  —  pyannote OR SepFormer OR NMF OR YIN fallback
# ═══════════════════════════════════════════════════════════════════════
_pyannote_pipe = None

# Voice frequency bands for separation
_VOICE_BANDS = {
    'Male Deep':    (70,  150),
    'Male Mid':     (150, 300),
    'Female Old':   (300, 500),
    'Female Young': (500, 1000),
    'Child Voice':  (1000,3000),
    'Sibilance':    (4500,8500),
}

def _load_pyannote():
    global _pyannote_pipe
    if _pyannote_pipe is not None: return _pyannote_pipe
    from pyannote.audio import Pipeline
    token = os.environ.get('HUGGINGFACE_TOKEN', '')
    print('[pyannote] Loading...')
    for kwargs in [{'token': token}, {'use_auth_token': token}]:
        try:
            _pyannote_pipe = Pipeline.from_pretrained(
                'pyannote/speaker-diarization-3.1', **kwargs)
            print('[pyannote] Loaded OK')
            return _pyannote_pipe
        except TypeError:
            continue
        except Exception:
            raise
    raise RuntimeError('[pyannote] Could not load pipeline')

def _voices_yin_fallback(signal, sr):
    try:
        import librosa
        f0 = librosa.yin(signal, fmin=50, fmax=1200, sr=sr)
        f0_valid = f0[(f0>60)&(f0<1100)]
        mean_f0  = float(np.median(f0_valid)) if len(f0_valid)>10 else 0.0
    except Exception:
        mean_f0 = 0.0
    TYPES = list(_VOICE_BANDS.keys())
    if   mean_f0==0:    vt='Male Deep'
    elif mean_f0<130:   vt='Male Deep'
    elif mean_f0<185:   vt='Male Mid'
    elif mean_f0<260:   vt='Female Old'
    elif mean_f0<400:   vt='Female Young'
    else:               vt='Child Voice'
    scores = {t:(1.0 if t==vt else round(0.05+0.1*np.random.rand(),3)) for t in TYPES}
    return scores, vt, round(mean_f0, 1)

def _diarize_to_stems(diarization, signal, sr):
    """
    يحول مخرجات pyannote لـ {speaker: audio_array}
    يدعم Annotation (itertracks) و DiarizeOutput الجديد
    """
    stems = {}

    def _fill(name, t_start, t_end):
        if name not in stems:
            stems[name] = np.zeros(len(signal), dtype=np.float32)
        si = int(t_start * sr)
        ei = min(int(t_end * sr), len(signal))
        if ei > si:
            stems[name][si:ei] = signal[si:ei]

    # طريقة 1: itertracks — pyannote.core.Annotation
    try:
        for turn, _, spk in diarization.itertracks(yield_label=True):
            _fill(str(spk).replace('SPEAKER_', 'Speaker '), turn.start, turn.end)
        if stems: return stems, True
    except AttributeError:
        pass

    # طريقة 2: .annotation — DiarizeOutput يحمل Annotation داخله
    try:
        ann = diarization.annotation
        for turn, _, spk in ann.itertracks(yield_label=True):
            _fill(str(spk).replace('SPEAKER_', 'Speaker '), turn.start, turn.end)
        if stems: return stems, True
    except Exception:
        pass

    # طريقة 3: iteration مع .segment و .label
    try:
        for item in diarization:
            seg = item.segment if hasattr(item, 'segment') else item[0]
            spk = item.label   if hasattr(item, 'label')   else item[-1]
            _fill(str(spk).replace('SPEAKER_', 'Speaker '), float(seg.start), float(seg.end))
        if stems: return stems, True
    except Exception:
        pass

    # طريقة 4: __str__ regex
    import re
    pattern = r"\[\s*([\d:.]+)\s*(?:-->|-)\s*([\d:.]+)\s*\]\s*\w*\s*(\w+)"
    def to_sec(s):
        p = s.split(':')
        return float(p[-2])*60 + float(p[-1]) if ':' in s else float(s)
    for ss, es, spk in re.findall(pattern, str(diarization)):
        _fill(spk.replace('SPEAKER_', 'Speaker '), to_sec(ss), to_sec(es))
    return stems, bool(stems)


def _parse_diarization(diarization):
    """
    يقرأ مخرج pyannote بأي صيغة ويرجع list من (speaker_id, t_start, t_end).
    الـ timestamp parser بيدعم HH:MM:SS.mmm و SS.mmm و SS
    """
    import re

    def to_sec(s):
        s = s.strip().rstrip(']').lstrip('[')
        parts = s.split(':')
        try:
            if len(parts) == 3:
                return int(parts[0])*3600 + int(parts[1])*60 + float(parts[2])
            elif len(parts) == 2:
                return int(parts[0])*60 + float(parts[1])
            else:
                return float(parts[0])
        except Exception:
            return 0.0

    segments = []

    # طريقة 1: itertracks المباشرة
    try:
        src = diarization.annotation if hasattr(diarization, 'annotation') else diarization
        for turn, _, spk in src.itertracks(yield_label=True):
            segments.append((str(spk), float(turn.start), float(turn.end)))
        if segments:
            return segments
    except Exception:
        pass

    # طريقة 2: parse النص — يشتغل مع أي إصدار pyannote
    # صيغة السطر:  [ 00:00:01.234 -->  00:00:03.456] X speaker SPEAKER_00
    pattern = re.compile(
        r'\[\s*([\d:\.]+)\s*-->\s*([\d:\.]+)\s*\].*?(\w+)\s*$'
    )
    for line in str(diarization).split('\n'):
        m = pattern.search(line.strip())
        if m:
            t_s = to_sec(m.group(1))
            t_e = to_sec(m.group(2))
            spk = m.group(3)
            if t_e > t_s:
                segments.append((spk, t_s, t_e))

    return segments


def route_voices_ai(app):
    @app.route('/api/ai/voices', methods=['POST'])
    def ai_voices():
        import torch
        try:
            data   = request.get_json()
            signal, sr = _decode(data)

            # ── SepFormer pretrained models (بيجرب 3 بالترتيب) ────────────
            try:
                import torch
                from speechbrain.inference.separation import SepformerSeparation as separator
                import tempfile

                # قائمة models مرتبة: الأحدث أولاً
                MODELS_TO_TRY = [
                    ('speechbrain/resepformer-wsj02mix',  8000,  'RE-SepFormer WSJ0-2mix (18.6dB SI-SNR)'),
                    ('speechbrain/sepformer-whamr16k',    16000, 'SepFormer WHAMR-16k (13.5dB SI-SNRi)'),
                    ('speechbrain/sepformer-whamr',       8000,  'SepFormer WHAMR-8k (13.7dB SI-SNRi)'),
                ]

                sep_model = None; sep_sr = None; sep_name = None
                for model_id, model_sr, model_name in MODELS_TO_TRY:
                    try:
                        save_dir = os.path.join(
                            os.path.dirname(os.path.abspath(__file__)),
                            'pretrained_models',
                            model_id.replace('/', '_')
                        )
                        os.makedirs(save_dir, exist_ok=True)
                        sep_model = separator.from_hparams(
                            source=model_id, savedir=save_dir,
                            run_opts={'device': 'cpu'},
                        )
                        sep_sr   = model_sr
                        sep_name = model_name
                        print(f'[SepFormer] Loaded: {model_id}')
                        break
                    except Exception as me:
                        print(f'[SepFormer] {model_id} failed: {me}')
                        continue

                if sep_model is None:
                    raise RuntimeError('All SepFormer models failed')

                # resample للـ SR المطلوب من الـ model
                y_in = _resample(signal, sr, sep_sr).astype(np.float32)
                mx   = np.abs(y_in).max()
                if mx > 0: y_in /= mx

                with torch.no_grad():
                    est = sep_model.separate_batch(
                        torch.tensor(y_in).unsqueeze(0)
                    )

                y_ref  = _resample(signal, sr, sep_sr)
                labels = ['Speaker A', 'Speaker B', 'Speaker C', 'Speaker D']
                stems  = {}; segments = []

                for i in range(est.shape[2]):
                    s   = est[0, :, i].cpu().numpy().astype(np.float32)
                    sm  = np.abs(s).max()
                    s   = s / sm if sm > 0 else s
                    nm  = labels[i] if i < len(labels) else f'Speaker {i+1}'
                    n   = min(len(y_ref), len(s))
                    dur = round(len(s) / sep_sr, 2)
                    stems[nm] = {
                        'signal':          _encode(s),
                        'length':          len(s),
                        'ratio':           round(100 / est.shape[2], 1),
                        'snr_vs_original': _snr_db(y_ref[:n], s[:n]),
                        'spectral_dist':   _spectral_distance(y_ref[:n], s[:n], sep_sr),
                    }
                    segments.append({'speaker': nm, 'start': 0,
                                     'end': dur, 'duration': dur})

                return jsonify({
                    'mode': 'voices', 'method': 'sepformer', 'sampleRate': sr,
                    'model': sep_name,
                    'stems': stems, 'labels': list(stems.keys()),
                    'num_speakers': len(stems), 'segments': segments,
                })

            except Exception as sep_err:
                print(f'[Voices] SepFormer failed ({sep_err}), trying pyannote...')

            # ── pyannote diarization ───────────────────────────────────────
            try:
                pipe = _load_pyannote()
                diarization = pipe(
                    {'waveform': torch.from_numpy(signal).unsqueeze(0).float(),
                     'sample_rate': sr},
                    min_speakers=2,
                    max_speakers=8,
                )

                segments_raw = _parse_diarization(diarization)
                print(f'[pyannote] parsed {len(segments_raw)} segments: {segments_raw[:5]}')

                # ── بناء stems من الـ segments ─────────────────────────────
                stems_audio = {}   # speaker_id -> numpy array
                durations   = {}

                for spk, t_s, t_e in segments_raw:
                    label = spk.replace('SPEAKER_', 'Speaker ').strip()
                    if label not in stems_audio:
                        stems_audio[label] = np.zeros(len(signal), dtype=np.float32)
                    si = int(t_s * sr)
                    ei = min(int(t_e * sr), len(signal))
                    if ei > si:
                        stems_audio[label][si:ei] = signal[si:ei]
                        durations[label] = durations.get(label, 0.0) + (t_e - t_s)

                # لو pyannote لاقى متحدث واحد بس — جرب F0 separation
                if len(stems_audio) <= 1:
                    print('[pyannote] single speaker → trying F0 separation')
                    raise ValueError('single speaker only')

                total_dur = sum(durations.values()) or 1.0
                result_stems = {}
                result_segs  = []

                for label, s in stems_audio.items():
                    n = min(len(signal), len(s))
                    result_stems[label] = {
                        'signal':          _encode(s),
                        'length':          len(s),
                        'ratio':           round(durations.get(label, 0) / total_dur * 100, 1),
                        'snr_vs_original': _snr_db(signal[:n], s[:n]),
                        'spectral_dist':   _spectral_distance(signal[:n], s[:n], sr),
                    }
                    result_segs.append({
                        'speaker':  label,
                        'duration': round(durations.get(label, 0), 2),
                    })

                return jsonify({
                    'mode':         'voices',
                    'method':       'pyannote',
                    'model':        'pyannote/speaker-diarization-3.1',
                    'stems':        result_stems,
                    'labels':       list(result_stems.keys()),
                    'num_speakers': len(result_stems),
                    'segments':     result_segs,
                })

            except Exception as pya_err:
                print(f'[Voices] pyannote path failed: {pya_err} → F0 sep')

            # ── F0-guided separation ───────────────────────────────────────
            f0_stems, f0_ok, f0_durs = _f0_separate(signal, sr)
            if f0_ok:
                total_dur = sum(f0_durs.values()) or 1.0
                stems, segs = {}, []
                for name, s in f0_stems.items():
                    n = min(len(signal), len(s))
                    stems[name] = {
                        'signal':          _encode(s),
                        'length':          len(s),
                        'ratio':           round(f0_durs.get(name,0)/total_dur*100, 1),
                        'snr_vs_original': _snr_db(signal[:n], s[:n]),
                        'spectral_dist':   _spectral_distance(signal[:n], s[:n], sr),
                    }
                    segs.append({'speaker': name,
                                 'duration': round(f0_durs.get(name,0), 2)})
                return jsonify({
                    'mode': 'voices', 'method': 'f0_separation', 'sampleRate': sr,
                    'model': 'F0-Guided Pitch Separation (autocorrelation)',
                    'stems': stems, 'labels': list(stems.keys()),
                    'num_speakers': len(stems), 'segments': segs,
                })

            # ── NMF fallback ────────────────────────────────────────────────
            nmf_stems, nmf_ok = _nmf_separate(signal, sr, n_sources=2)
            if nmf_ok:
                stems, segs = {}, []
                for name, s in nmf_stems.items():
                    n = min(len(signal), len(s))
                    stems[name] = {
                        'signal':          _encode(s),
                        'length':          len(s),
                        'ratio':           round(100 / len(nmf_stems), 1),
                        'snr_vs_original': _snr_db(signal[:n], s[:n]),
                        'spectral_dist':   _spectral_distance(signal[:n], s[:n], sr),
                    }
                    segs.append({'speaker': name, 'duration': round(len(s)/sr, 2)})
                return jsonify({
                    'mode': 'voices', 'method': 'nmf', 'sampleRate': sr,
                    'model': 'NMF Source Separation (sklearn)',
                    'stems': stems, 'labels': list(stems.keys()),
                    'num_speakers': len(stems), 'segments': segs,
                })

            # ── YIN آخر حاجة ──────────────────────────────────────────────
            scores, top, f0 = _voices_yin_fallback(signal, sr)
            stems = {}
            for vtype, (lo, hi) in _VOICE_BANDS.items():
                stem = _normalize_stem(_bandpass_stem(signal, sr, lo, hi))
                n    = min(len(signal), len(stem))
                stems[vtype] = {
                    'signal':          _encode(stem),
                    'length':          len(stem),
                    'snr_vs_original': _snr_db(signal[:n], stem[:n]),
                    'spectral_dist':   _spectral_distance(signal[:n], stem[:n], sr),
                    'score':           scores.get(vtype, 0.0),
                }
            return jsonify({
                'mode': 'voices', 'method': 'yin', 'sampleRate': sr,
                'model': 'Librosa YIN pitch estimation',
                'stems': stems, 'scores': scores,
                'top_detected': top, 'mean_f0': f0,
            })

        except Exception as e:
            import traceback
            return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500

# ═══════════════════════════════════════════════════════════════════════
# 5. GENERIC  —  pyloudnorm EBU R128 + Librosa
# ═══════════════════════════════════════════════════════════════════════
def route_generic_ai(app):
    @app.route('/api/ai/generic', methods=['POST'])
    def ai_generic():
        try:
            import librosa
            data = request.get_json(); signal, sr = _decode(data)
            y = signal.astype(np.float32)
            try:
                import pyloudnorm as pyln
                meter      = pyln.Meter(sr)
                loudness   = float(meter.integrated_loudness(y.astype(np.float64)))
                normalized = pyln.normalize.loudness(y.astype(np.float64),loudness,-23.0).astype(np.float32)
                lufs_model = 'pyloudnorm EBU R128 (K-weighted loudness standard)'
            except ImportError:
                loudness   = float(20*np.log10(np.sqrt(np.mean(y**2))+1e-9))
                normalized = y/(np.max(np.abs(y))+1e-9)
                lufs_model = 'RMS normalization (install pyloudnorm for EBU R128)'
            spec_centroid  = float(np.mean(librosa.feature.spectral_centroid(y=y,  sr=sr)))
            spec_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
            spec_rolloff   = float(np.mean(librosa.feature.spectral_rolloff(y=y,   sr=sr)))
            zcr  = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
            rms  = float(np.mean(librosa.feature.rms(y=y)))
            mfcc_mean = [round(float(v),3) for v in np.mean(
                librosa.feature.mfcc(y=y,sr=sr,n_mfcc=13),axis=1)]
            mags, freqs = _get_spectrum(signal, sr)
            total_e = float(np.mean(mags)) + 1e-12
            band_defs = [('sub_bass',20,80),('bass',80,300),('low_mid',300,800),
                         ('mid',800,2500),('high_mid',2500,6000),
                         ('presence',6000,12000),('air',12000,20000)]
            band_energies  = {k:_band_energy(mags,freqs,lo,hi) for k,lo,hi in band_defs}
            avg = total_e / len(band_energies)
            eq_suggestions = {k:round(float(min(2.0,max(0.0,avg/(v+1e-9)))),2)
                               for k,v in band_energies.items()}
            return jsonify({'mode':'generic','model':lufs_model,
                            'loudness_lufs':round(loudness,2),'normalized_signal':_encode(normalized),
                            'spectral_centroid':round(spec_centroid,1),
                            'spectral_bandwidth':round(spec_bandwidth,1),
                            'spectral_rolloff':round(spec_rolloff,1),
                            'zcr':round(zcr,4),'rms':round(rms,4),'mfcc_mean':mfcc_mean,
                            'band_energies':{k:round(float(v/total_e),4) for k,v in band_energies.items()},
                            'eq_suggestions':eq_suggestions,
                            'snr_after_norm':_snr_db(signal,normalized)})
        except Exception as e:
            import traceback
            return jsonify({'error':str(e),'traceback':traceback.format_exc()}),500


# ═══════════════════════════════════════════════════════════════════════
# 6. COMPARE  —  EQ vs AI output metrics
# ═══════════════════════════════════════════════════════════════════════
def route_compare(app):
    @app.route('/api/ai/compare', methods=['POST'])
    def ai_compare():
        try:
            data = request.get_json()
            sr   = int(data.get('sampleRate', 44100))
            original = np.frombuffer(base64.b64decode(data['original']),  dtype=np.float32)
            eq_out   = np.frombuffer(base64.b64decode(data['eq_output']),  dtype=np.float32)
            ai_out   = np.frombuffer(base64.b64decode(data['ai_output']),  dtype=np.float32)
            n = min(len(original), len(eq_out), len(ai_out))
            eq_snr  = _snr_db(original[:n], eq_out[:n])
            ai_snr  = _snr_db(original[:n], ai_out[:n])
            eq_dist = _spectral_distance(original[:n], eq_out[:n], sr)
            ai_dist = _spectral_distance(original[:n], ai_out[:n], sr)
            return jsonify({'eq_snr_db':eq_snr,'ai_snr_db':ai_snr,
                            'eq_spectral_dist':eq_dist,'ai_spectral_dist':ai_dist,
                            'winner_snr':'eq' if eq_snr>=ai_snr else 'ai',
                            'winner_dist':'eq' if eq_dist<=ai_dist else 'ai'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════
# REGISTER ALL ROUTES
# ═══════════════════════════════════════════════════════════════════════
def register_ai_routes(app):
    route_animals_ai(app)
    route_musical_ai(app)
    route_voices_ai(app)
    route_ecg_ai(app)
    route_generic_ai(app)
    route_compare(app)
    print('[AI] Routes: /api/ai/{animals,musical,voices,ecg,generic,compare}')
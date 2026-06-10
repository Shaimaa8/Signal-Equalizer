from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import scipy.signal as sp_signal
import scipy.io.wavfile as wavfile
import pywt
import io, base64, os, subprocess, tempfile
from ai_models import register_ai_routes

app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), '..', 'frontend', 'static'),
    template_folder=os.path.join(os.path.dirname(__file__), '..', 'frontend', 'templates')
)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')

def decode_signal(data):
    raw    = base64.b64decode(data['signal'])
    signal = np.frombuffer(raw, dtype=np.float32).copy()
    sr     = int(data.get('sampleRate', 44100))
    return signal, sr

def encode_signal(signal):
    return base64.b64encode(signal.astype(np.float32).tobytes()).decode()

def build_gain_curve(freqs, bands):
    curve = np.ones(len(freqs))
    for band in bands:
        gain   = float(band.get('gain', 1.0))
        ranges = band.get('ranges', [])
        if not ranges and 'freqLow' in band:
            ranges = [{'lo': band['freqLow'], 'hi': band['freqHigh']}]
        for r in ranges:
            mask = (freqs >= float(r['lo'])) & (freqs <= float(r['hi']))
            curve[mask] = gain
    return curve

def apply_fft_eq(signal, sr, bands):
    n = len(signal)
    N = int(2 ** np.ceil(np.log2(n)))
    padded = np.zeros(N, dtype=np.float64)
    padded[:n] = signal
    spectrum = np.fft.rfft(padded)
    freqs    = np.fft.rfftfreq(N, d=1.0 / sr)
    curve    = build_gain_curve(freqs, bands)
    spectrum *= curve
    result   = np.fft.irfft(spectrum)[:n]
    return result.astype(np.float32)

def apply_wavelet_eq(signal, sr, bands, wavelet_name):
    try:
        wt         = wavelet_name if wavelet_name != 'fourier' else 'db4'
        is_musical = (wt in ('db4', 'coif3'))
        max_level = pywt.dwt_max_level(len(signal), wt)
        level     = min(8, max_level)
        coeffs    = pywt.wavedec(signal, wt, level=level)
        for i, c in enumerate(coeffs):
            freq_center = sr / (2 ** (level - i + 1)) if i > 0 else sr / (2 ** level)
            gain = 1.0
            for band in bands:
                ranges = band.get('ranges', [])
                if not ranges and 'freqLow' in band:
                    ranges = [{'lo': band['freqLow'], 'hi': band['freqHigh']}]
                for r in ranges:
                    if float(r['lo']) <= freq_center <= float(r['hi']):
                        gain = float(band.get('gain', 1.0))
                        break
            if is_musical and i > 0:
                gain = min(gain, 2.0)
                gain = max(gain, 0.1)
            coeffs[i] = c * gain
        result = pywt.waverec(coeffs, wt)
        return result[:len(signal)].astype(np.float32)
    except Exception:
        return apply_fft_eq(signal, sr, bands)

def read_audio_ffmpeg(file_bytes, ext):
    import uuid
    uid          = uuid.uuid4().hex
    tmp_in_path  = os.path.join(tempfile.gettempdir(), f'eq_in_{uid}{ext}')
    tmp_out_path = os.path.join(tempfile.gettempdir(), f'eq_out_{uid}.wav')
    try:
        with open(tmp_in_path, 'wb') as f:
            f.write(file_bytes)
        BASE_DIR   = os.path.dirname(os.path.dirname(__file__))
        ffmpeg_exe = os.path.join(BASE_DIR, "bin", "ffmpeg.exe")
        command = [
            ffmpeg_exe, '-y',
            '-i', tmp_in_path,
            '-ac', '1',
            '-ar', '44100',
            '-sample_fmt', 's16',
            tmp_out_path
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg Error: {result.stderr}")
        sr, data = wavfile.read(tmp_out_path)
        if data.ndim > 1: data = data[:, 0]
        signal = data.astype(np.float32) / 32768.0
        return signal, sr
    finally:
        for p in [tmp_in_path, tmp_out_path]:
            if os.path.exists(p):
                try: os.unlink(p)
                except: pass

MODE_COMPONENTS = {
    'musical': [
        {'label': 'Bass Guitar', 'freqs': [41,  82,  110, 165],     'lo': 30,   'hi': 120,   'harmonics': 4},
        {'label': 'Drums',       'freqs': [60,  120, 200, 8000],    'lo': 120,  'hi': 300,   'harmonics': 3},
        {'label': 'Piano',       'freqs': [262, 330, 392, 523],     'lo': 300,  'hi': 800,   'harmonics': 5},
        {'label': 'Violin',      'freqs': [659, 880, 1047, 1319],   'lo': 800,  'hi': 3000,  'harmonics': 5},
        {'label': 'Vocals',      'freqs': [200, 300, 400, 600],     'lo': 3000, 'hi': 6000,  'harmonics': 4},
        {'label': 'Hi-Hat',      'freqs': [8000, 10000, 12000],     'lo': 6000, 'hi': 15000, 'harmonics': 2},
    ],
    'animals': [
        {'label': 'Elephant',   'freqs': [20,  40,  60,  80],    'lo': 10,   'hi': 100,   'harmonics': 3},
        {'label': 'Sheep Baa',  'freqs': [200, 400, 600, 900],   'lo': 200,  'hi': 900,   'harmonics': 3},
        {'label': 'Cow Moo',    'freqs': [80,  160, 240, 400],   'lo': 80,   'hi': 400,   'harmonics': 4},
        {'label': 'Frog Croak', 'freqs': [150, 250, 350, 500],   'lo': 100,  'hi': 400,   'harmonics': 3},
        {'label': 'Dog Bark',   'freqs': [400, 600, 800, 1200],  'lo': 400,  'hi': 1200,  'harmonics': 4},
        {'label': 'Cat Meow',   'freqs': [700, 900, 1400, 2000], 'lo': 1200, 'hi': 3000,  'harmonics': 4},
        {'label': 'Wolf Howl',  'freqs': [250, 500, 750, 1000],  'lo': 3000, 'hi': 5000,  'harmonics': 3},
        {'label': 'Bird Chirp', 'freqs': [5000,6000,8000,10000], 'lo': 5000, 'hi': 12000, 'harmonics': 2},
    ],
    'voices': [
        {'label': 'Male (Deep)',    'freqs': [85,  170, 255, 340],  'lo': 70,   'hi': 300,  'harmonics': 5},
        {'label': 'Male (Mid)',     'freqs': [130, 260, 390, 520],  'lo': 130,  'hi': 520,  'harmonics': 5},
        {'label': 'Female (Young)', 'freqs': [220, 440, 660, 880],  'lo': 220,  'hi': 880,  'harmonics': 5},
        {'label': 'Female (Old)',   'freqs': [180, 360, 540, 720],  'lo': 180,  'hi': 720,  'harmonics': 5},
        {'label': 'Child Voice',    'freqs': [300, 600, 900, 1200], 'lo': 300,  'hi': 3000, 'harmonics': 4},
        {'label': 'Sibilance',      'freqs': [5000,6000,7000,8000], 'lo': 4500, 'hi': 8500, 'harmonics': 2},
    ],
    'ecg': [
        {
            'label': 'Normal Sinus Rhythm',
            'freqs': [1.0, 1.2, 1.4, 1.6],
            'lo': 0.8, 'hi': 2.5,
            'harmonics': 4,
            'color': '#00e676',
            'description': 'Normal P-QRS-T, 60-100 bpm'
        },
        {
            'label': 'AFib (f-waves)',
            'freqs': [5.0, 6.5, 8.0, 10.0],
            'lo': 3.0, 'hi': 12.0,
            'harmonics': 3,
            'color': '#ff9800',
            'description': 'Irregular, no P-waves, 3-12 Hz fibrillatory'
        },
        {
            'label': 'Ventricular Tachycardia',
            'freqs': [3.5, 4.5, 5.5, 6.5],
            'lo': 3.0, 'hi': 7.0,
            'harmonics': 3,
            'color': '#f44336',
            'description': 'Wide QRS, fast rate 100-250 bpm'
        },
        {
            'label': 'Bradycardia',
            'freqs': [0.5, 0.6, 0.7, 0.8],
            'lo': 0.3, 'hi': 0.9,
            'harmonics': 3,
            'color': '#2196f3',
            'description': 'Slow rate <60 bpm, long R-R interval'
        },
    ],
}

MODE_WAVELETS = {
    'musical': 'coif3',
    'animals': 'haar',
    'voices':  'db4',
    'ecg':     'sym4',
    'generic': 'fourier',
}

# ── ECG: decompose signal into arrhythmia components ────────────
def decompose_ecg_components(signal, sr):
    """
    Decompose ECG signal into 4 frequency bands matching MODE_COMPONENTS['ecg'].
    Returns dict: { label -> component_signal }
    """
    n = len(signal)
    N = int(2 ** np.ceil(np.log2(n)))
    padded = np.zeros(N, dtype=np.float64)
    padded[:n] = signal

    spectrum = np.fft.rfft(padded)
    freqs    = np.fft.rfftfreq(N, d=1.0 / sr)

    components_out = {}
    for comp in MODE_COMPONENTS['ecg']:
        lo, hi = float(comp['lo']), float(comp['hi'])
        mask   = (freqs >= lo) & (freqs <= hi)
        band_spectrum = np.zeros_like(spectrum)
        band_spectrum[mask] = spectrum[mask]
        band_signal = np.fft.irfft(band_spectrum)[:n]
        components_out[comp['label']] = band_signal.astype(np.float32)

    return components_out

# ── ECG: reconstruct signal from components with gains ──────────
def reconstruct_ecg_from_gains(signal, sr, bands):
    """
    ECG-specific equalization:
    Instead of multiplying the whole spectrum by a gain curve,
    we isolate each arrhythmia band, scale it by its gain,
    then sum all bands back.

    band gain=0   → component fully suppressed (arrhythmia removed)
    band gain=1   → component unchanged
    band gain=2   → component boosted (arrhythmia more visible)
    """
    n = len(signal)
    N = int(2 ** np.ceil(np.log2(n)))
    padded = np.zeros(N, dtype=np.float64)
    padded[:n] = signal

    spectrum = np.fft.rfft(padded)
    freqs    = np.fft.rfftfreq(N, d=1.0 / sr)

    # Build per-band gain curve
    gain_curve = np.ones(len(freqs))

    # Map band label → gain from request
    label_to_gain = {}
    for band in bands:
        label_to_gain[band.get('label', '')] = float(band.get('gain', 1.0))

    # For each ECG component, apply its gain to its frequency range
    # Frequencies NOT covered by any band keep gain=1.0
    covered = np.zeros(len(freqs), dtype=bool)
    for comp in MODE_COMPONENTS['ecg']:
        lo, hi = float(comp['lo']), float(comp['hi'])
        mask   = (freqs >= lo) & (freqs <= hi)
        gain   = label_to_gain.get(comp['label'], 1.0)
        gain_curve[mask] = gain
        covered[mask] = True

    spectrum_out = spectrum * gain_curve
    result = np.fft.irfft(spectrum_out)[:n]
    return result.astype(np.float32)

# ── API: Equalize ────────────────────────────────────
@app.route('/api/equalize', methods=['POST'])
def equalize():
    data       = request.get_json()
    signal, sr = decode_signal(data)
    bands      = data.get('bands', [])
    wavelet    = data.get('wavelet', 'fourier')
    mode       = data.get('mode', 'generic')

    # ECG mode: use band-isolation reconstruction
    if mode == 'ecg':
        output = reconstruct_ecg_from_gains(signal, sr, bands)
        return jsonify({'signal': encode_signal(output), 'length': len(output)})

    # All other modes: standard FFT or wavelet EQ
    output = apply_fft_eq(signal, sr, bands) if wavelet == 'fourier' \
             else apply_wavelet_eq(signal, sr, bands, wavelet)
    return jsonify({'signal': encode_signal(output), 'length': len(output)})

# ── API: Spectrum ────────────────────────────────────
@app.route('/api/spectrum', methods=['POST'])
def spectrum():
    data       = request.get_json()
    signal, sr = decode_signal(data)
    audiogram  = data.get('audiogram', False)
    n_fft      = min(len(signal), 8192)
    window     = np.hanning(n_fft)
    S_mag      = np.abs(np.fft.rfft(signal[:n_fft] * window))
    freqs      = np.fft.rfftfreq(n_fft, d=1.0/sr)
    S_db       = 20 * np.log10(S_mag + 1e-9)
    S_db      -= S_db.min()
    if S_db.max() > 0: S_db /= S_db.max()
    if audiogram:
        targets = [125,250,500,750,1000,1500,2000,3000,4000,6000,8000]
        idxs    = [int(np.argmin(np.abs(freqs - f))) for f in targets]
        return jsonify({'freqs': [float(freqs[i]) for i in idxs],
                        'mags':  [float(S_db[i])   for i in idxs]})
    step = max(1, len(freqs) // 512)
    return jsonify({'freqs': freqs[::step].tolist(), 'mags': S_db[::step].tolist()})

# ── API: Spectrogram ─────────────────────────────────
@app.route('/api/spectrogram', methods=['POST'])
def spectrogram():
    data       = request.get_json()
    signal, sr = decode_signal(data)
    n_fft, hop = 512, 128
    sig        = signal[:min(len(signal), sr * 10)]
    f, t, Sxx  = sp_signal.spectrogram(sig, fs=sr, nperseg=n_fft, noverlap=n_fft-hop)
    Sxx_db     = 10 * np.log10(Sxx + 1e-10)
    vmin, vmax = Sxx_db.min(), Sxx_db.max()
    Sxx_n      = (Sxx_db - vmin) / (vmax - vmin) if vmax > vmin else Sxx_db * 0
    if Sxx_n.shape[1] > 200:
        s = Sxx_n.shape[1] // 200; Sxx_n = Sxx_n[:, ::s]; t = t[::s]
    if Sxx_n.shape[0] > 80:
        s = Sxx_n.shape[0] // 80;  Sxx_n = Sxx_n[::s, :]; f = f[::s]
    return jsonify({'matrix': Sxx_n.tolist(), 'freqs': f.tolist(), 'times': t.tolist()})

# ── API: Synthetic ───────────────────────────────────
@app.route('/api/synthetic', methods=['POST'])
def synthetic():
    data     = request.get_json() or {}
    sr       = int(data.get('sampleRate', 44100))
    duration = float(data.get('duration', 3.0))
    freqs    = data.get('freqs', [100, 440, 880, 1500, 3000, 6000, 10000])
    t        = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal   = sum(np.sin(2 * np.pi * f * t) for f in freqs)
    signal   = (signal / len(freqs)).astype(np.float32)
    return jsonify({'signal': encode_signal(signal), 'sampleRate': sr})

# ── API: Upload ──────────────────────────────────────
@app.route('/api/upload', methods=['POST'])
def upload():
    try:
        f    = request.files.get('file')
        mode = request.form.get('mode', 'generic')
        if not f:
            return jsonify({'error': 'No file uploaded'}), 400

        name = f.filename.lower()
        raw  = f.read()

        if name.endswith('.wav'):
            sr, data = wavfile.read(io.BytesIO(raw))
            if data.ndim > 1: data = data[:, 0]
            signal = data.astype(np.float32)
            if np.abs(signal).max() > 1.0:
                signal /= 32768.0
        elif any(name.endswith(x) for x in ['.mp3', '.m4a', '.ogg', '.flac']):
            signal, sr = read_audio_ffmpeg(raw, '.' + name.rsplit('.', 1)[-1])
        elif name.endswith('.csv') or name.endswith('.txt'):
            lines = raw.decode('utf-8', errors='ignore').strip().split('\n')
            nums  = []
            for line in lines:
                try:
                    # ECG CSV: take all columns if ecg mode, else last column
                    parts = [v.strip() for v in line.split(',') if v.strip()]
                    if mode == 'ecg' and len(parts) > 1:
                        # average all numeric columns (all leads)
                        vals = [float(p) for p in parts]
                        nums.append(np.mean(vals))
                    else:
                        val = float(parts[-1])
                        nums.append(val)
                except (ValueError, IndexError):
                    continue
            signal = np.array(nums, dtype=np.float32)
            sr     = 250
        else:
            return jsonify({'error': 'Unsupported format'}), 400

        if len(signal) == 0:
            return jsonify({'error': 'File contains no valid data'}), 400

        # Normalize ECG signal to [-1, 1]
        if mode == 'ecg':
            mx = np.abs(signal).max()
            if mx > 0:
                signal = signal / mx

        suggestions = []
        if mode != 'generic':
            suggestions = calculate_suggested_gains(signal, sr, mode)

        return jsonify({
            'signal':           encode_signal(signal),
            'sampleRate':       sr,
            'length':           len(signal),
            'suggestions':      suggestions,
            'suggestedWavelet': MODE_WAVELETS.get(mode, 'fourier'),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Helpers ──────────────────────────────────────────
def make_component(freqs, harmonics, sr, duration):
    n   = int(sr * duration)
    t   = np.linspace(0, duration, n, endpoint=False)
    sig = np.zeros(n, dtype=np.float64)
    for f in freqs:
        for h in range(1, harmonics + 1):
            amp  = 1.0 / (h * len(freqs))
            sig += amp * np.sin(2 * np.pi * f * h * t)
    return sig

# ── ECG synthetic: realistic-looking waveform ────────
def make_ecg_synthetic(sr, duration, arrhythmia_gains=None):
    """
    Generate a synthetic ECG signal as a mix of arrhythmia components.
    arrhythmia_gains: dict { label -> gain }, default all 1.0 except arrhythmias=0
    Normal component always present at gain=1.0.
    """
    if arrhythmia_gains is None:
        # Default: normal sinus only, arrhythmias off
        arrhythmia_gains = {
            'Normal Sinus Rhythm':     1.0,
            'AFib (f-waves)':          0.0,
            'Ventricular Tachycardia': 0.0,
            'Bradycardia':             0.0,
        }

    n   = int(sr * duration)
    t   = np.linspace(0, duration, n, endpoint=False)
    mix = np.zeros(n, dtype=np.float64)

    for comp in MODE_COMPONENTS['ecg']:
        gain = arrhythmia_gains.get(comp['label'], 0.0)
        if gain == 0.0:
            continue
        component = make_component(comp['freqs'], comp['harmonics'], sr, duration)
        mix += gain * component

    mx = np.abs(mix).max()
    if mx > 0:
        mix /= mx
    return mix.astype(np.float32)

# ── API: Synthetic Mode ──────────────────────────────
@app.route('/api/synthetic_mode', methods=['POST'])
def synthetic_mode():
    data       = request.get_json() or {}
    mode       = data.get('mode', 'musical')
    sr         = int(data.get('sampleRate', 44100))
    duration   = float(data.get('duration', 4.0))

    # ECG mode: generate normal sinus synthetic signal
    if mode == 'ecg':
        sr_ecg = 250  # standard ECG sample rate
        signal = make_ecg_synthetic(sr_ecg, duration)
        return jsonify({
            'signal':           encode_signal(signal),
            'sampleRate':       sr_ecg,
            'labels':           [c['label'] for c in MODE_COMPONENTS['ecg']],
            'colors':           [c['color'] for c in MODE_COMPONENTS['ecg']],
            'descriptions':     [c['description'] for c in MODE_COMPONENTS['ecg']],
            'suggestedWavelet': MODE_WAVELETS['ecg'],
            'defaultGains':     [1.0, 0.0, 0.0, 0.0],  # Normal=1, rest=0
        })

    components = MODE_COMPONENTS.get(mode)
    if not components:
        t      = np.linspace(0, duration, int(sr * duration), endpoint=False)
        signal = sum(np.sin(2 * np.pi * f * t) for f in [100,440,880,1500,3000])
        signal = (signal / 5).astype(np.float32)
        return jsonify({'signal': encode_signal(signal), 'sampleRate': sr, 'labels': [],
                        'suggestedWavelet': MODE_WAVELETS.get(mode, 'fourier')})

    n   = int(sr * duration)
    mix = np.zeros(n, dtype=np.float64)
    for comp in components:
        mix += make_component(comp['freqs'], comp['harmonics'], sr, duration)
    mx = np.abs(mix).max()
    if mx > 0: mix /= mx
    return jsonify({
        'signal':           encode_signal(mix.astype(np.float32)),
        'sampleRate':       sr,
        'labels':           [c['label'] for c in components],
        'suggestedWavelet': MODE_WAVELETS.get(mode, 'fourier'),
    })

# ── Calculate suggested gains ────────────────────────
def calculate_suggested_gains(signal, sr, mode_name):
    n     = len(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mags  = np.abs(np.fft.rfft(signal))

    components = MODE_COMPONENTS.get(mode_name, [])
    if not components:
        return []

    band_energies = []
    for comp in components:
        lo, hi = float(comp['lo']), float(comp['hi'])
        mask   = (freqs >= lo) & (freqs <= hi)
        energy = float(np.mean(mags[mask])) if np.any(mask) else 0.0
        band_energies.append(energy)

    max_e = max(band_energies) if band_energies else 1.0
    if max_e == 0:
        return [0.0] * len(band_energies)

    suggestions = []
    for i, e in enumerate(band_energies):
        ratio = e / max_e
        if mode_name == 'ecg':
            if i == 0:
                # Normal Sinus: always 1.0
                suggestions.append(1.0)
            else:
                # Arrhythmia bands: reflect actual energy in signal
                # High energy = arrhythmia present → suggest gain=1 to show it
                # Low energy  = not present        → suggest gain=0
                if ratio < 0.1:
                    suggestions.append(0.0)
                elif ratio < 0.4:
                    suggestions.append(round(ratio * 2.0, 2))
                else:
                    suggestions.append(1.0)
        else:
            if ratio < 0.05:
                gain = 0.0
            elif ratio < 0.25:
                gain = round(ratio * 2.0, 2)
            else:
                gain = round(0.5 + ratio * 1.5, 2)
            suggestions.append(float(min(2.0, gain)))

    return suggestions

register_ai_routes(app)

if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)
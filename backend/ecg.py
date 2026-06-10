import wfdb
import numpy as np
import pandas as pd
from scipy.signal import resample

# ── تحميل الـ 4 records من PhysioNet ──────────────
RECORDS = {
    'Normal Sinus Rhythm':     '100',
    'AFib (f-waves)':          '202',
    'Ventricular Tachycardia': '119',
    'Bradycardia':             '118',
}

SR_ORIG = 360   # MIT-BIH sample rate
SR_OUT  = 250   # الـ sample rate اللي بيتوقعه الكود بتاعك
DURATION = 10   # ثواني

signals = {}
for label, rec_id in RECORDS.items():# بعد ✅
    record = wfdb.rdrecord(
    rec_id,
    pn_dir='mitdb',       # ← pb_dir اتغير لـ pn_dir في الـ versions الجديدة
    sampfrom=0,
    sampto=SR_ORIG * DURATION

    )
    sig = record.p_signal[:, 0].astype(np.float32)

    # Resample 360 → 250 Hz
    n_out = int(len(sig) * SR_OUT / SR_ORIG)
    sig   = resample(sig, n_out).astype(np.float32)

    # Normalize كل signal لـ [-1, 1]
    mx = np.abs(sig).max()
    if mx > 0:
        sig /= mx

    signals[label] = sig
    print(f"✅ {label}: {len(sig)} samples")

# ── Mix الـ 4 signals مع بعض ──────────────────────
# Normal دايماً موجود بـ gain=1
# الـ arrhythmias بـ gain صغير عشان يكونوا latent
n = min(len(s) for s in signals.values())

GAINS = {
    'Normal Sinus Rhythm':     1.0,
    'AFib (f-waves)':          0.5,  # ← أكبر
    'Ventricular Tachycardia': 0.5,
    'Bradycardia':             0.5,
}

mixed = np.zeros(n, dtype=np.float32)
for label, sig in signals.items():
    mixed += GAINS[label] * sig[:n]

# Normalize الـ mix النهائي
mx = np.abs(mixed).max()
if mx > 0:
    mixed /= mx

# ── Save كـ CSV ───────────────────────────────────
df = pd.DataFrame({'ecg_mixed': mixed})
df.to_csv('ecg_mixed.csv', index=False, header=False)
print(f"\n✅ Saved ecg_mixed.csv")
print(f"   Samples : {len(mixed)}")
print(f"   Duration: {len(mixed)/SR_OUT:.1f} seconds @ {SR_OUT} Hz")
print(f"\nComponents mixed:")
for label, gain in GAINS.items():
    print(f"   {label:30s} gain={gain}")

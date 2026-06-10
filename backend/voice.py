import torch
import librosa
from pyannote.audio import Pipeline
import os

# 1. تحميل الموديل
# ضع الـ token في متغير بيئي: set HF_TOKEN=hf_xxxx  (Windows)
# أو: export HF_TOKEN=hf_xxxx  (Linux/Mac)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    raise EnvironmentError(
        "HF_TOKEN environment variable is not set.\n"
        "Set it with: set HF_TOKEN=hf_... (Windows) or export HF_TOKEN=hf_... (Linux/Mac)"
    )

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=HF_TOKEN
)

# 2. قراءة الملف صوتياً يدوياً (لتجنب خطأ AudioDecoder)
path = r"C:\Users\LOQ\PycharmProjects\PythonProject17\human_0.wav"
waveform, sample_rate = librosa.load(path, sr=16000) # pyannote يفضل 16kHz

# 3. تحويل البيانات لتنسيق يفهمه الموديل مباشرة في الذاكرة
audio_in_memory = {
    "waveform": torch.from_numpy(waveform).unsqueeze(0), 
    "sample_rate": sample_rate
}

# 4. تشغيل الموديل (لن يحتاج لـ AudioDecoder الآن)
diarization = pipeline(audio_in_memory)

# طباعة النتائج للتأكد
# بدلاً من itertracks، الإصدار الجديد بيستخدم .labels و .segments
print("--- Separation Results ---")

# تحويل المخرجات لشكل نقدر نقصه
# استبدلي الجزء الذي يسبب الخطأ بهذا الكود المضمون:
print("--- Separation Results ---")

# الطريقة دي بتشتغل مع DiarizeOutput في كل الإصدارات
# كود "الجوكر" في حالة فشل كل الطرق:
results = str(diarization).split('\n')
for line in results:
    if '-->' in line:
        # السطر بيبقى شكله كده: [ 00:00:01.100 -->  00:00:03.500] A speaker_0
        parts = line.split()
        start_time = parts[1].replace('[', '')
        end_time = parts[3].replace(']', '')
        speaker = parts[5]
        print(f"Speaker {speaker}: {start_time} to {end_time}")
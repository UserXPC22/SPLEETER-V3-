import tensorflow as tf
import librosa
import soundfile as sf
import numpy as np
import os

# Paths
MODEL_DIR = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\exported_model\1759145858"
AUDIO_PATH = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\music_testing\thescriptman.mp3"
OUTPUT_DIR = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\separated_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"🔍 Loading model from: {MODEL_DIR}")
model = tf.saved_model.load(MODEL_DIR)
print("✅ Model loaded successfully!")

# Load audio
print(f"🎵 Loading audio file: {AUDIO_PATH}")
waveform, sr = librosa.load(AUDIO_PATH, sr=44100, mono=False)

# Ensure shape is (samples, 2)
if waveform.ndim == 1:
    waveform = np.stack([waveform, waveform], axis=-1)
else:
    waveform = waveform.T

print(f"✅ Audio loaded — Shape: {waveform.shape}, Sample Rate: {sr}")

# ---- Compute STFT & spectrogram ----
print("🎧 Computing STFT and spectrogram...")

# STFT
stft_left = librosa.stft(waveform[:, 0], n_fft=4096, hop_length=1024)
stft_right = librosa.stft(waveform[:, 1], n_fft=4096, hop_length=1024)
mix_stft = np.stack([stft_left, stft_right], axis=-1)  # (freq, time, 2)

# Magnitude spectrogram
magnitude = np.abs(mix_stft)
phase = np.angle(mix_stft)
mix_spectrogram = np.stack([magnitude.real, magnitude.imag], axis=-1)  # (freq, time, 2)

print(f"✅ STFT shape: {mix_stft.shape}")
print(f"✅ Spectrogram shape: {mix_spectrogram.shape}")

# ---- Run model inference ----
try:
    infer = model.signatures["serving_default"]

    inputs = {
        "audio_id": tf.convert_to_tensor(["test_audio"]),
        "waveform": tf.convert_to_tensor([waveform], dtype=tf.float32),
        "mix_stft": tf.convert_to_tensor([mix_stft], dtype=tf.complex64),
        "mix_spectrogram": tf.convert_to_tensor([mix_spectrogram], dtype=tf.float32)
    }

    print("🧠 Running model inference...")
    outputs = infer(**inputs)

    # ---- Save results ----
    for stem_name in ["vocals", "bass", "drums", "other"]:
        if stem_name in outputs:
            audio_out = outputs[stem_name].numpy()[0]
            out_path = os.path.join(OUTPUT_DIR, f"{stem_name}.wav")
            sf.write(out_path, audio_out, sr)
            print(f"💾 Saved {stem_name} → {out_path} (Shape: {audio_out.shape})")

    print("✅ Separation completed successfully!")

except Exception as e:
    raise RuntimeError(f"❌ Model inference failed: {e}")

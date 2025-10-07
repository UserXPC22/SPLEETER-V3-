import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf


def compute_sdr(original, estimated):
    original = original.flatten()
    estimated = estimated.flatten()
    N = min(len(original), len(estimated))
    original = original[:N]
    estimated = estimated[:N]
    signal_energy = np.sum(original**2)
    error_energy = np.sum((original - estimated)**2)
    return float('inf') if error_energy == 0 else 10 * np.log10(signal_energy / error_energy)

# === USER CONFIGURATION ===
# Path to your full-mix audio (MP4 or WAV)
mix_path = r"C:\Users\tuf\Documents\Coding\dataset\al_james.mp4"

# Path to your MUSDB18 ground-truth vocals stem
# Replace <Artist - TrackName> with the actual folder name under C:\MUSDB18\train
original_path = r"C:\MUSDB18\test\Al James - Schoolboy Facination\vocals.wav"
# ===========================

# 1) Load mixture and extract HPSS-based vocal estimate
print(f"Loading mix from: {mix_path}")
y_mix, sr = librosa.load(mix_path, sr=None)
y_harmonic, _ = librosa.effects.hpss(y_mix)
estimated_path = os.path.splitext(mix_path)[0] + "_hpss_vocals.wav"
sf.write(estimated_path, y_harmonic, sr)
print(f"[HPSS] wrote estimated vocals to: {estimated_path}")

# 2) Verify existence of ground-truth stem
if not os.path.exists(original_path):
    raise FileNotFoundError(f"Ground-truth vocals not found at: {original_path}")

# 3) Load ground-truth and estimated vocals
print(f"Loading ground-truth vocals from: {original_path}")
original, sr = librosa.load(original_path, sr=None)
estimated, sr = librosa.load(estimated_path, sr=None)

# 4) Compute SDR
sdr_value = compute_sdr(original, estimated)
print(f"Computed SDR: {sdr_value:.2f} dB")

# 5) Plot results
time = np.arange(len(original)) / sr
plt.figure(figsize=(10, 6))
plt.plot(time, original,  label="Ground-truth Vocals", alpha=0.7)
plt.plot(time, estimated, label="Estimated Vocals", alpha=0.7)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title(f"Signal-to-Distortion Ratio (SDR): {sdr_value:.2f} dB")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save and show plot
plot_path = os.path.join(os.getcwd(), "SDR_Plot.png")
plt.savefig(plot_path)
print(f"Plot saved to: {plot_path}")
plt.show()

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import musdb
import numpy as np
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import librosa
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

def compute_sdr(reference, estimation):
    min_len = min(len(reference), len(estimation))
    signal_energy = np.sum(reference[:min_len] ** 2) + 1e-12
    error_energy = np.sum((reference[:min_len] - estimation[:min_len]) ** 2) + 1e-12
    return 10 * np.log10(signal_energy / error_energy)

def compute_energy_ratio(stem, mixture):
    min_len = min(len(stem), len(mixture))
    stem_energy = np.sum(stem[:min_len] ** 2)
    mix_energy = np.sum(mixture[:min_len] ** 2)
    return stem_energy / (mix_energy + 1e-12) * 100  # Percentage contribution

def main():
    musdb_dataset = musdb.DB(
        root=r"C:\MUSDB18 - HQ", 
        is_wav=True,
        subsets='train'
    )

    if len(musdb_dataset.tracks) == 0:
        print("ERROR: No tracks found.")
        return

    separator = Separator('spleeter:4stems')
    track = musdb_dataset.tracks[5]  # Example track
    track_name = os.path.splitext(os.path.basename(track.path))[0]
    output_folder = r"C:\separated_stems"
    stems = ['vocals', 'drums', 'bass', 'other']

    # Load original mixture
    mixture, _ = librosa.load(track.path, sr=track.rate, mono=True)

    # Separate stems with Spleeter
    separator.separate_to_file(track.path, output_folder)
    separated_path = os.path.join(output_folder, track_name)

    # Load estimated stems
    estimated_stems = {}
    for stem in stems:
        est_path = os.path.join(separated_path, f"{stem}.wav")
        estimated, _ = librosa.load(est_path, sr=track.rate, mono=True)
        estimated_stems[stem] = estimated

    # Load ground truth stems
    gt_stems = {}
    for stem in stems:
        gt_stem = track.targets[stem].audio.mean(axis=1)  # Convert to mono
        gt_stems[stem] = gt_stem

    # =====================================================================
    # 1. Compare Mixture vs. Sum of Ground Truth Stems (Sanity Check)
    # =====================================================================
    sum_gt = np.sum([gt_stems[stem] for stem in stems], axis=0)
    min_len = min(len(mixture), len(sum_gt))
    sdr_gt_vs_mix = compute_sdr(mixture[:min_len], sum_gt[:min_len])
    print(f"\n[Ground Truth] SDR between Mixture and Sum of GT Stems: {sdr_gt_vs_mix:.2f} dB")

    # =====================================================================
    # 2. Compare Mixture vs. Sum of Spleeter's Stems (Reconstruction Fidelity)
    # =====================================================================
    sum_spleeter = np.sum([estimated_stems[stem] for stem in stems], axis=0)
    min_len = min(len(mixture), len(sum_spleeter))
    sdr_spleeter_vs_mix = compute_sdr(mixture[:min_len], sum_spleeter[:min_len])
    print(f"[Spleeter] SDR between Mixture and Sum of Separated Stems: {sdr_spleeter_vs_mix:.2f} dB")

    # =====================================================================
    # 3. Compute Energy Contribution of Each Stem to Mixture
    # =====================================================================
    print("\nEnergy Contribution of Stems to Mixture:")
    for stem in stems:
        # Ground Truth Contribution
        gt_contribution = compute_energy_ratio(gt_stems[stem], mixture)
        # Spleeter Contribution
        spleeter_contribution = compute_energy_ratio(estimated_stems[stem], mixture)
        print(
            f"{stem.upper():<8} | "
            f"GT: {gt_contribution:.1f}% | "
            f"Spleeter: {spleeter_contribution:.1f}%"
        )

    # =====================================================================
    # 4. Plot Mixture vs. Reconstructed Signals
    # =====================================================================
    plt.figure(figsize=(12, 6))
    time = np.arange(len(mixture)) / track.rate

    plt.plot(time[:min_len], mixture[:min_len], label="Original Mixture", alpha=0.7)
    plt.plot(time[:min_len], sum_gt[:min_len], label="Sum of GT Stems", linestyle="--", alpha=0.7)
    plt.plot(time[:min_len], sum_spleeter[:min_len], label="Sum of Spleeter Stems", linestyle="-.", alpha=0.7)
    
    plt.title("Mixture vs. Reconstructed Signals", fontsize=14)
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Amplitude", fontsize=12)
    plt.legend()
    plt.grid(linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{track.name}_mixture_comparison.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
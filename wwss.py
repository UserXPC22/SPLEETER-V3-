import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import shutil
from pathlib import Path

def compute_sdr(reference, estimated):
    """Signal-to-Distortion Ratio"""
    noise = reference - estimated
    return 10 * np.log10(np.sum(reference * 2) / (np.sum(noise * 2) + 1e-10))

def compute_sir(signal_energy, interference_energy):
    """Signal-to-Interference Ratio"""
    return 10 * np.log10(signal_energy / (interference_energy + 1e-10))

def compute_sar(estimated, artifacts):
    """Signal-to-Artifacts Ratio"""
    return 10 * np.log10(np.sum(estimated * 2) / (np.sum(artifacts * 2) + 1e-10))

def main():
    # Load MUSDB18 dataset
    musdb_dataset = musdb.DB(
        root=r"C:\MUSDB18 - HQ",  # Adjust to your dataset path
        is_wav=True,
        subsets='train'
    )

    print(f"Loaded {len(musdb_dataset.tracks)} tracks from dataset.")
    if len(musdb_dataset.tracks) == 0:
        print("ERROR: No tracks found. Check dataset path and structure.")
        return

    # Initialize separator (spleeter 4 stems: vocals, drums, bass, other)
    separator = Separator('spleeter:4stems')

    # Select one track to analyze
    track_index = 0  # Change to 1, 2, etc., to process different songs
    track = musdb_dataset.tracks[track_index]
    track_name = os.path.splitext(os.path.basename(track.path))[0]
    output_folder = r"C:\separated_stems"

    stems = ['vocals', 'drums', 'bass', 'other']
    metrics = ['SDR', 'SIR', 'SAR']
    results = {stem: {metric: [] for metric in metrics} for stem in stems}

    print(f"\nSeparating {track.name}...")
    separator.separate_to_file(track.path, output_folder)
    separated_path = os.path.join(output_folder, track_name)

    # Load estimated stems
    estimated_stems = {}
    for stem in stems:
        est_path = os.path.join(separated_path, f"{stem}.wav")
        estimated, _ = librosa.load(est_path, sr=track.rate, mono=True)
        estimated_stems[stem] = estimated

    # Evaluate each stem
    for stem in stems:
        print(f"\nProcessing {stem}...")

        reference = track.targets[stem].audio.mean(axis=1)
        estimated = estimated_stems[stem]

        min_len = min(len(reference), len(estimated))
        reference = reference[:min_len]
        estimated = estimated[:min_len]

        # Compute interference (sum of all other ground truth stems)
        interference = np.zeros_like(reference)
        for other_stem in stems:
            if other_stem != stem:
                other_ref = track.targets[other_stem].audio.mean(axis=1)[:min_len]
                interference += other_ref

        artifacts = estimated - reference

        sdr = compute_sdr(reference, estimated)
        sir = compute_sir(np.sum(reference * 2), np.sum(interference * 2))
        sar = compute_sar(estimated, artifacts)

        results[stem]['SDR'].append(sdr)
        results[stem]['SIR'].append(sir)
        results[stem]['SAR'].append(sar)

    # Compute average for each stem
    averages = {
        stem: {m: np.mean(results[stem][m]) for m in metrics}
        for stem in stems
    }

    # Display metrics
    print(f"\n{'='*40}")
    print(f"Results for '{track.name}':")
    print(f"{'STEM':<8} | {'SDR (dB)':<10} | {'SIR (dB)':<10} | {'SAR (dB)':<10}")
    for stem in stems:
        print(f"{stem.upper():<8} | {averages[stem]['SDR']:.2f}      | {averages[stem]['SIR']:.2f}      | {averages[stem]['SAR']:.2f}")

    # Plot the results
    plt.figure(figsize=(12, 7))
    x = np.arange(len(metrics))
    width = 0.2
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for idx, (stem, color) in enumerate(zip(stems, colors)):
        values = [averages[stem][metric] for metric in metrics]
        plt.bar(x + idx * width, values, width, label=stem.upper(), color=color)

    plt.title(f"Separation Metrics for '{track.name}'", fontsize=14)
    plt.xlabel('Metrics', fontsize=12)
    plt.ylabel('Decibels (dB)', fontsize=12)
    plt.xticks(x + width * 1.5, metrics, fontsize=10)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plot_file = f"{track.name}_metrics.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print("\nPlot saved as:", plot_file)
    plt.show()

    # ====== Save stems to Downloads folder ======
    downloads_folder = Path.home() / "Downloads" / "Separated_Stems"
    downloads_folder.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        src = os.path.join(separated_path, f"{stem}.wav")
        dst = downloads_folder / f"{track_name}_{stem}.wav"
        shutil.copy(src, dst)

    print(f"\n✅ Separated stems copied to: {downloads_folder}")

if __name__ == "_main_":
    main()
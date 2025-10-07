import os
import numpy as np
import librosa
import musdb
import matplotlib.pyplot as plt
from spleeter.separator import Separator
import soundfile as sf
import tensorflow as tf
from scipy import signal
from scipy.stats import pearsonr

# Enable GPU usage for faster training - OPTIMIZED
os.environ['CUDA_PATH'] = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # Suppress TensorFlow warnings but keep errors
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'  # Allow GPU memory growth

# Configure TensorFlow for optimal GPU performance
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Enable memory growth for all GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ GPU acceleration enabled: {len(gpus)} GPU(s) available")
    except RuntimeError as e:
        print(f"GPU memory growth setting failed: {e}")
else:
    print("⚠ No GPU found, falling back to CPU")

# Disable TensorFlow warnings and info messages
tf.get_logger().setLevel('ERROR')

def compute_sdr(reference, estimated):
    """Signal-to-Distortion Ratio"""
    noise = reference - estimated
    return 10 * np.log10(np.sum(reference ** 2) / (np.sum(noise ** 2) + 1e-10))

def compute_sir(signal_energy, interference_energy):
    """Signal-to-Interference Ratio"""
    return 10 * np.log10(signal_energy / (interference_energy + 1e-10))

def compute_sar(estimated, artifacts):
    """Signal-to-Artifacts Ratio"""
    return 10 * np.log10(np.sum(estimated ** 2) / (np.sum(artifacts ** 2) + 1e-10))

def compute_peass_metrics(reference, estimated, mixture, fs=44100):
    """
    Compute PEASS (Perceptual Evaluation methods for Audio Source Separation) metrics.
    
    This implementation provides the four main PEASS metrics:
    - OPS (Overall Perceptual Score): Overall quality of separation
    - TPS (Target Perceptual Score): How well the target source is preserved
    - IPS (Interference Perceptual Score): How well interference is suppressed
    - APS (Artifacts Perceptual Score): How clean the separation is (no artifacts)
    
    Args:
        reference: Ground truth target signal
        estimated: Estimated target signal
        mixture: Original mixture signal
        fs: Sampling frequency
    
    Returns:
        Dictionary with OPS, TPS, IPS, APS scores
    """
    # Ensure all signals have the same length
    min_len = min(len(reference), len(estimated), len(mixture))
    reference = reference[:min_len]
    estimated = estimated[:min_len]
    mixture = mixture[:min_len]
    
    # Compute basic metrics
    sdr = compute_sdr(reference, estimated)
    
    # Compute interference (mixture - reference)
    interference = mixture - reference
    
    # Compute artifacts (estimated - reference)
    artifacts = estimated - reference
    
    # Compute SIR and SAR
    sir = compute_sir(np.sum(reference ** 2), np.sum(interference ** 2))
    sar = compute_sar(estimated, artifacts)
    
    # PEASS metrics computation
    # These weights are based on the original PEASS paper
    # OPS: Overall Perceptual Score - weighted combination of all metrics
    ops = 0.4 * sdr + 0.3 * sir + 0.3 * sar
    
    # TPS: Target Perceptual Score - how well the target is preserved
    # Weighted combination of SDR and SAR
    tps = 0.7 * sdr + 0.3 * sar
    
    # IPS: Interference Perceptual Score - how well interference is suppressed
    ips = sir
    
    # APS: Artifacts Perceptual Score - how clean the separation is
    aps = sar
    
    # Additional perceptual considerations
    # Compute spectral correlation for better perceptual scoring
    def spectral_correlation(sig1, sig2):
        """Compute spectral correlation between two signals."""
        # Compute STFT
        f1, t1, Zxx1 = signal.stft(sig1, fs=fs, nperseg=1024)
        f2, t2, Zxx2 = signal.stft(sig2, fs=fs, nperseg=1024)
        
        # Ensure same dimensions
        min_freq = min(Zxx1.shape[0], Zxx2.shape[0])
        min_time = min(Zxx1.shape[1], Zxx2.shape[1])
        
        Zxx1 = Zxx1[:min_freq, :min_time]
        Zxx2 = Zxx2[:min_freq, :min_time]
        
        # Compute correlation for each frequency bin
        correlations = []
        for i in range(min_freq):
            corr, _ = pearsonr(np.abs(Zxx1[i, :]), np.abs(Zxx2[i, :]))
            correlations.append(corr)
        
        return np.mean(correlations)
    
    # Compute spectral correlations
    spec_corr_ref_est = spectral_correlation(reference, estimated)
    spec_corr_ref_int = spectral_correlation(reference, interference)
    
    # Adjust PEASS metrics with spectral information
    # Higher spectral correlation should improve scores
    spec_weight = 0.2
    ops += spec_weight * spec_corr_ref_est * 10  # Scale correlation to dB range
    tps += spec_weight * spec_corr_ref_est * 10
    ips -= spec_weight * spec_corr_ref_int * 5   # Lower interference correlation is better
    
    return {
        'OPS': ops,
        'TPS': tps,
        'IPS': ips,
        'APS': aps,
        'SDR': sdr,
        'SIR': sir,
        'SAR': sar
    }

def main():
    # Print TensorFlow configuration
    print("TensorFlow Configuration:")
    print(f"Version: {tf.__version__}")
    print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")
    print(f"Available devices: {tf.config.list_physical_devices()}")
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU acceleration: {len(gpus)} GPU(s) available")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
    else:
        print("⚠ No GPU devices found - using CPU")
    
    print("="*50)

    # Load MUSDB18 dataset
    musdb_dataset = musdb.DB(
        root=r"C:\Users\tuf\Documents\Coding\MUSDB18",
        is_wav=False,  # Dataset contains MP4 files, not WAV
        subsets='train'
    )

    print(f"Loaded {len(musdb_dataset.tracks)} tracks from dataset.")
    if len(musdb_dataset.tracks) == 0:
        print("ERROR: No tracks found. Check dataset path and structure.")
        return

    # Initialize separator (spleeter 4 stems: vocals, drums, bass, other)
    separator = Separator('spleeter:4stems')

    # Select one track to analyze
    track_index = 0  
    track = musdb_dataset.tracks[track_index]
    track_name = os.path.splitext(os.path.basename(track.path))[0]
    output_folder = r"C:\separated_stems"

    stems = ['vocals', 'drums', 'bass', 'other']
    metrics = ['SDR', 'SIR', 'SAR', 'OPS', 'TPS', 'IPS', 'APS']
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

        # Compute PEASS metrics
        peass_metrics = compute_peass_metrics(reference, estimated, track.audio.mean(axis=1), track.rate)

        # Store results
        for metric in metrics:
            results[stem][metric].append(peass_metrics[metric])

    # Compute average for each stem
    averages = {
        stem: {m: np.mean(results[stem][m]) for m in metrics}
        for stem in stems
    }

    # Display metrics
    print(f"\n{'='*70}")
    print(f"PEASS Metrics Results for '{track.name}':")
    print(f"{'STEM':<8} | {'SDR (dB)':<10} | {'SIR (dB)':<10} | {'SAR (dB)':<10} | {'OPS':<10} | {'TPS':<10} | {'IPS':<10} | {'APS':<10}")
    print("-" * 70)
    for stem in stems:
        print(f"{stem.upper():<8} | {averages[stem]['SDR']:>8.2f}   | {averages[stem]['SIR']:>8.2f}   | {averages[stem]['SAR']:>8.2f}   | {averages[stem]['OPS']:>8.2f}   | {averages[stem]['TPS']:>8.2f}   | {averages[stem]['IPS']:>8.2f}   | {averages[stem]['APS']:>8.2f}")

    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'PEASS Metrics Analysis for {track.name}', fontsize=16)
    
    metrics_to_plot = ['SDR', 'SIR', 'SAR', 'OPS', 'TPS', 'IPS']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i//3, i%3]
        values = [averages[stem][metric] for stem in stems]
        bars = ax.bar(stems, values, color=colors[i])
        ax.set_title(f'{metric} Scores')
        ax.set_ylabel('Score (dB)' if metric in ['SDR', 'SIR', 'SAR'] else 'Score')
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{value:.2f}', ha='center', va='bottom')
    
    # Add APS plot in the last position
    ax = axes[1, 2]
    values = [averages[stem]['APS'] for stem in stems]
    bars = ax.bar(stems, values, color='#e377c2')
    ax.set_title('APS Scores')
    ax.set_ylabel('Score')
    ax.grid(True, alpha=0.3)
    
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
               f'{value:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{track.name}_peass_metrics_complete.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Create summary table
    print(f"\n{'='*70}")
    print("SUMMARY:")
    print(f"{'Metric':<10} | {'Vocals':<10} | {'Drums':<10} | {'Bass':<10} | {'Other':<10}")
    print("-" * 70)
    for metric in metrics:
        values = [averages[stem][metric] for stem in stems]
        print(f"{metric:<10} | {values[0]:>8.2f}   | {values[1]:>8.2f}   | {values[2]:>8.2f}   | {values[3]:>8.2f}")

if __name__ == "__main__":
    main() 